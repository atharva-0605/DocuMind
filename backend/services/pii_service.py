"""Stage 2 PII model lifecycle management, bounded CPU concurrency, and API execution service."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar

from fastapi import UploadFile

from backend.config import Settings
from backend.schemas import (
    CONFIDENCE_DISCLAIMER,
    PII_REQUIRED_WARNINGS,
    DocumentClassificationSummary,
    DocumentFamiliaritySchema,
    DocumentPIIMaskingSummary,
    DocumentProcessResponse,
    PIIDetectResponse,
    PIIMaskResponse,
)
from backend.services.classification_service import (
    _predict_with_active_bundle,
    _require_verified_bundle,
    _resolve_review_status,
)
from backend.services.document_service import stream_and_extract_upload
from backend.services.model_service import ModelService
from backend.utils.exceptions import (
    APIError,
    CapacityExceededError,
    InvalidDocumentError,
    PayloadTooLargeError,
    ProcessingTimeoutError,
    ServiceUnavailableError,
)
from ml.pii.config import PII_MODELS_DIR
from ml.pii.error_analysis import assert_privacy_safe_payload
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG, HybridPIIConfig, predict_pii_hybrid, predict_pii_neural
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, sha256_file_stream
from ml.pii.masking import (
    ALLOWED_SELECTIVE_CATEGORIES,
    INDIAN_SUBTYPES,
    VALID_MASKING_MODES,
    CachedPIIBundle,
    DetectionExecutionError,
    MaskingMode,
    PIIMaskingService,
    SpanValidationError,
    _merge_covered_intervals,
    _validate_and_normalize_span,
    get_cached_pii_model,
)
from ml.pii.schema import PII_ENTITY_TYPES

_logger = logging.getLogger("docusafe.api.pii")
_T = TypeVar("_T")

DEFAULT_PII_MODEL_VERSION = "distilbert-base-cased-pii-hybrid-v1"


_REQUIRED_PII_FILES: tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "label_mappings.json",
)


class PIIService:
    """Manages startup verification, optional lazy loading, and reuse of Stage 2 DistilBERT."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._load_lock = threading.Lock()
        self.bundle: CachedPIIBundle | None = None
        self.masking_service: PIIMaskingService | None = None
        self.default_profile_masking_service: PIIMaskingService | None = None
        self.model_loaded: bool = False
        self.artifacts_verified: bool = False
        self.integrity_verified: bool = False
        self.startup_error: str | None = None
        self.model_load_time_ms: float | None = None
        self.model_version: str = DEFAULT_PII_MODEL_VERSION

    def _resolve_checkpoint_dir(self) -> Path:
        if self.settings.pii_model_dir is not None:
            return self.settings.pii_model_dir.resolve()
        return (PII_MODELS_DIR / "full/best_model").resolve()

    def verify_pii_artifacts_without_loading(self) -> None:
        """Verify Stage 2 PII artifacts and SHA-256 checksum without allocating PyTorch weights."""
        t0 = time.perf_counter()
        with self._load_lock:
            self.bundle = None
            self.masking_service = None
            self.default_profile_masking_service = None
            self.model_loaded = False
            self.artifacts_verified = False
            self.integrity_verified = False
            self.startup_error = None
            try:
                ckpt_dir = self._resolve_checkpoint_dir()
                for fname in _REQUIRED_PII_FILES:
                    if not (ckpt_dir / fname).is_file():
                        raise FileNotFoundError(fname)
                weights_sha = sha256_file_stream(ckpt_dir / "model.safetensors")
                expected_sha = self.settings.pii_expected_weights_sha256
                if expected_sha and weights_sha != expected_sha:
                    raise ValueError(
                        f"Imported weights SHA-256 mismatch: {weights_sha} != {expected_sha}"
                    )
                self.artifacts_verified = True
                self.integrity_verified = True
            except FileNotFoundError:
                self.startup_error = "Required Stage 2 PII model artifacts could not be found."
            except ValueError as exc:
                self.startup_error = f"Stage 2 PII model integrity verification failed: {exc}"
            except Exception:
                self.startup_error = "Unexpected failure while verifying Stage 2 PII model artifacts."
            finally:
                self.model_load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _load_pii_model_eager_locked(self) -> None:
        t0 = time.perf_counter()
        self.bundle = None
        self.masking_service = None
        self.default_profile_masking_service = None
        self.model_loaded = False
        self.integrity_verified = False
        self.startup_error = None
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        try:
            model_dir_str = str(self.settings.pii_model_dir) if self.settings.pii_model_dir else None
            bundle = get_cached_pii_model(
                model_dir=model_dir_str,
                cpu_threads=self.settings.pii_cpu_threads,
                expected_weights_sha256=self.settings.pii_expected_weights_sha256,
            )
            self.bundle = bundle
            self.masking_service = PIIMaskingService(bundle, hybrid_config=DOCUMENT_AWARE_PII_CONFIG)
            self.default_profile_masking_service = PIIMaskingService(bundle, hybrid_config=HybridPIIConfig())
            self.artifacts_verified = True
            self.model_loaded = True
            self.integrity_verified = True
        except FileNotFoundError:
            self.startup_error = "Required Stage 2 PII model artifacts could not be found."
        except ValueError as exc:
            self.startup_error = f"Stage 2 PII model integrity verification failed: {exc}"
        except Exception:
            self.startup_error = "Unexpected failure while loading Stage 2 PII model artifacts."
        finally:
            self.model_load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def load_pii_model(self) -> None:
        """Verify Stage 2 DistilBERT at startup, deferring RAM allocation when lazy loading is enabled."""
        if self.settings.lazy_model_loading:
            self.verify_pii_artifacts_without_loading()
            return
        with self._load_lock:
            self._load_pii_model_eager_locked()

    def ensure_loaded(self) -> CachedPIIBundle | None:
        """Thread-safely load Stage 2 DistilBERT on first use when lazy loading is enabled."""
        if self.model_loaded and self.integrity_verified and self.bundle is not None and self.masking_service is not None:
            return self.bundle
        with self._load_lock:
            if not (
                self.model_loaded
                and self.integrity_verified
                and self.bundle is not None
                and self.masking_service is not None
            ):
                self._load_pii_model_eager_locked()
                if self.settings.gc_after_heavy_inference or self.settings.lazy_model_loading:
                    gc.collect()
            return self.bundle

    @property
    def is_ready(self) -> bool:
        if self.model_loaded and self.integrity_verified and self.masking_service is not None:
            return True
        return (
            bool(self.settings.lazy_model_loading)
            and self.artifacts_verified
            and self.integrity_verified
            and self.startup_error is None
        )

    def get_readiness_status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "model_loaded": self.model_loaded,
            "integrity_verified": self.integrity_verified,
            "model_version": self.model_version if self.is_ready else None,
            "detection_mode": "hybrid_document_aware",
            "available_detection_profiles": ["hybrid_document_aware", "hybrid_default", "neural_fallback"],
            "device": "cpu",
            "cpu_threads": int(
                self.bundle.metadata.get("cpu_threads", self.settings.pii_cpu_threads)
                if self.bundle is not None
                else self.settings.pii_cpu_threads
            ),
            "max_concurrent_pii": self.settings.max_concurrent_pii,
            "supported_entity_categories": list(PII_ENTITY_TYPES),
            "supported_indian_subtypes": sorted(INDIAN_SUBTYPES),
            "supported_masking_modes": sorted(VALID_MASKING_MODES),
            "production_approved": False,
            "reason": None if self.is_ready else (self.startup_error or "Stage 2 PII model is unavailable."),
        }


def _require_ready_pii_service(pii_service: PIIService) -> CachedPIIBundle:
    if not pii_service.is_ready:
        raise ServiceUnavailableError(
            "PII_MODEL_NOT_READY",
            pii_service.startup_error or "Stage 2 PII detection model is currently unavailable.",
        )
    if pii_service.bundle is None or pii_service.masking_service is None:
        pii_service.ensure_loaded()
    if (
        not pii_service.model_loaded
        or not pii_service.integrity_verified
        or pii_service.bundle is None
        or pii_service.masking_service is None
    ):
        raise ServiceUnavailableError(
            "PII_MODEL_NOT_READY",
            pii_service.startup_error or "Stage 2 PII detection model is currently unavailable.",
        )
    return pii_service.bundle


async def _await_worker_release_semaphore(
    worker_task: asyncio.Task[Any],
    semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None,
) -> None:
    """Hold PII semaphore capacity until an interrupted/timed-out worker thread actually finishes."""
    current = asyncio.current_task()
    try:
        try:
            await asyncio.shield(worker_task)
        except BaseException:
            pass
    finally:
        semaphore.release()
        if active_workers is not None and current is not None:
            active_workers.discard(current)


async def run_pii_bounded(
    fn: Callable[[], _T],
    *,
    settings: Settings,
    pii_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> _T:
    """Run synchronous CPU PII work on a worker thread with single-slot capacity & timeout safety."""
    try:
        await asyncio.wait_for(
            pii_semaphore.acquire(),
            timeout=settings.pii_acquire_timeout_seconds,
        )
    except TimeoutError as exc:
        raise CapacityExceededError(
            "PII inference capacity is currently busy. Please retry shortly."
        ) from exc

    worker_task: asyncio.Task[_T] = asyncio.create_task(asyncio.to_thread(fn))
    sem_released = False
    try:
        result = await asyncio.wait_for(
            asyncio.shield(worker_task),
            timeout=float(settings.max_processing_seconds) + 0.5,
        )
        return result
    except TimeoutError as exc:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_worker_release_semaphore(worker_task, pii_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise ProcessingTimeoutError("PII inference exceeded configured timeout.") from exc
    except asyncio.CancelledError:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_worker_release_semaphore(worker_task, pii_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise
    finally:
        if not sem_released:
            pii_semaphore.release()
        if settings.gc_after_heavy_inference or settings.lazy_model_loading:
            gc.collect()


def _validate_text_and_options(
    text: str,
    *,
    settings: Settings,
    categories: Sequence[str] | None = None,
    mode: str | None = None,
) -> tuple[MaskingMode, list[str] | None]:
    if not text or not text.strip():
        raise InvalidDocumentError("EMPTY_TEXT", "Submitted text cannot be empty or whitespace-only.")
    if len(text) > settings.max_extracted_text_chars:
        raise PayloadTooLargeError(
            "TEXT_LENGTH_LIMIT_EXCEEDED",
            f"Submitted text exceeds maximum {settings.max_extracted_text_chars:,} characters.",
        )

    eff_mode: MaskingMode = "entity_replacement"
    if mode is not None:
        norm_mode = str(mode).strip().lower()
        if norm_mode not in VALID_MASKING_MODES:
            raise InvalidDocumentError(
                "INVALID_MASKING_MODE",
                f"Unsupported masking mode {mode!r}; expected one of {sorted(VALID_MASKING_MODES)}.",
            )
        eff_mode = norm_mode  # type: ignore[assignment]

    norm_categories: list[str] | None = None
    if categories is not None:
        norm_categories = [str(c).strip().upper() for c in categories if str(c).strip()]
        unknown = set(norm_categories) - ALLOWED_SELECTIVE_CATEGORIES
        if unknown:
            raise InvalidDocumentError(
                "INVALID_ENTITY_CATEGORY",
                f"Unsupported entity category filter(s): {sorted(unknown)}.",
            )

    return eff_mode, norm_categories


def _detect_sync(
    bundle: CachedPIIBundle,
    *,
    text: str,
    categories: Sequence[str] | None,
    include_indian_pii: bool,
    detection_profile: str,
    use_neural_fallback: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    selected_filter = set(categories) if categories is not None else None
    detector_notes: list[str] = []

    if use_neural_fallback:
        canon = predict_pii_neural(text, model=bundle.model, tokenizer=bundle.tokenizer)
        supp: list[Mapping[str, Any]] = []
        detection_mode = "neural_fallback"
    else:
        is_doc_aware = detection_profile != "hybrid_default"
        cfg = HybridPIIConfig(
            enable_indian_pii=include_indian_pii,
            enable_contextual_field_rules=is_doc_aware,
            enable_conservative_fp_suppression=is_doc_aware,
        )
        det_out = predict_pii_hybrid(
            text,
            model=bundle.model,
            tokenizer=bundle.tokenizer,
            config=cfg,
        )
        canon = det_out.get("entities", [])
        supp = det_out.get("supplemental_entities", []) if include_indian_pii else []
        detector_notes = [str(n) for n in det_out.get("review_notes", []) if str(n)]
        detection_mode = "hybrid_document_aware" if is_doc_aware else "hybrid_default"

    entities_meta: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    indian_counts: Counter[str] = Counter()
    uncertain = 0

    raw_candidates: list[dict[str, Any]] = []
    for sp in list(canon) + list(supp):
        lbl = str(sp["label"])
        sub = sp.get("subtype")
        if selected_filter is not None:
            if not (lbl in selected_filter or (sub and sub in selected_filter)):
                continue
        st = int(sp["start"])
        en = int(sp["end"])
        if st < 0 or en > len(text) or st >= en:
            continue
        raw_candidates.append(_validate_and_normalize_span(sp, len(text), source_kind="detected"))

    resolved_spans = _merge_covered_intervals(raw_candidates)
    for sp in resolved_spans:
        lbl = str(sp["label"])
        sub = sp.get("subtype")
        st = int(sp["start"])
        en = int(sp["end"])
        is_uncertain = bool(sp.get("review_required", False))
        if is_uncertain:
            uncertain += 1
        count_key = "UPI_ID" if (lbl == "UPI_ID" or sub == "UPI_ID") else lbl
        cat_counts[count_key] += 1
        if sub in INDIAN_SUBTYPES:
            indian_counts[str(sub)] += 1
        elif lbl == "UPI_ID":
            indian_counts["UPI_ID"] += 1

        entities_meta.append(
            {
                "label": lbl,
                "subtype": sub,
                "start": st,
                "end": en,
                "confidence": round(float(sp.get("confidence", 1.0)), 6),
                "confidence_is_calibrated": False,
                "detection_method": str(sp.get("detection_method", "unknown")),
                "review_required": is_uncertain,
            }
        )

    entities_meta.sort(key=lambda item: (item["start"], item["end"], item["label"]))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    review_reasons: list[str] = []
    if uncertain > 0:
        review_reasons.append("uncertain_or_low_confidence_detections")
    if use_neural_fallback:
        review_reasons.append("neural_only_fallback_mode")
    for n in detector_notes:
        if n not in review_reasons:
            review_reasons.append(n)

    return {
        "detection_mode": detection_mode,
        "total_detected_entities": len(entities_meta),
        "entity_counts_by_category": dict(sorted(cat_counts.items())),
        "supplemental_indian_pii_counts": {k: int(indian_counts.get(k, 0)) for k in ("AADHAAR", "PAN", "UPI_ID")},
        "uncertain_detections": uncertain,
        "review_required": bool(review_reasons),
        "review_reasons": review_reasons,
        "entities": entities_meta,
        "processing_time_ms": elapsed_ms,
    }


async def detect_pii_in_text(
    *,
    text: str,
    categories: Sequence[str] | None,
    include_indian_pii: bool,
    detection_profile: str = "hybrid_document_aware",
    use_neural_fallback: bool,
    request_id: str,
    pii_service: PIIService,
    settings: Settings,
    pii_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> PIIDetectResponse:
    """Detect PII entities in raw text without exposing raw entity substrings."""
    bundle = _require_ready_pii_service(pii_service)
    _, norm_cats = _validate_text_and_options(text, settings=settings, categories=categories)

    try:
        out = await run_pii_bounded(
            lambda: _detect_sync(
                bundle,
                text=text,
                categories=norm_cats,
                include_indian_pii=include_indian_pii,
                detection_profile=detection_profile,
                use_neural_fallback=use_neural_fallback,
            ),
            settings=settings,
            pii_semaphore=pii_semaphore,
            active_workers=active_workers,
        )
    except APIError:
        raise
    except Exception as exc:
        raise ServiceUnavailableError(
            "PII_DETECTION_FAILED",
            "PII detection failed cleanly without returning unsafe output.",
        ) from exc

    payload = {
        "request_id": request_id,
        "status": "success",
        "model_version": pii_service.model_version,
        "production_approved": False,
        "pii_warnings": list(PII_REQUIRED_WARNINGS),
        **out,
    }
    assert_privacy_safe_payload(payload, "api_pii_detect")
    _logger.info(
        "PII detect completed request_id=%s mode=%s entities=%d uncertain=%d elapsed_ms=%.2f",
        request_id,
        out["detection_mode"],
        out["total_detected_entities"],
        out["uncertain_detections"],
        out["processing_time_ms"],
    )
    return PIIDetectResponse(**payload)


async def mask_pii_in_text(
    *,
    text: str,
    mode: str,
    categories: Sequence[str] | None,
    include_indian_pii: bool,
    preserve_subtype_placeholders: bool,
    reviewed_spans: Sequence[Mapping[str, Any]] | None,
    detection_profile: str = "hybrid_document_aware",
    use_neural_fallback: bool,
    request_id: str,
    pii_service: PIIService,
    settings: Settings,
    pii_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> PIIMaskResponse:
    """Mask PII entities in raw text reusing cached DistilBERT model under bounded concurrency."""
    _require_ready_pii_service(pii_service)
    target_svc = (
        pii_service.default_profile_masking_service
        if detection_profile == "hybrid_default" and pii_service.default_profile_masking_service is not None
        else pii_service.masking_service
    )
    assert target_svc is not None
    eff_mode, norm_cats = _validate_text_and_options(
        text, settings=settings, categories=categories, mode=mode
    )

    try:
        out = await run_pii_bounded(
            lambda: target_svc.mask_text(
                text,
                mode=eff_mode,
                categories=norm_cats,
                include_indian_pii=include_indian_pii,
                preserve_subtype_placeholders=preserve_subtype_placeholders,
                reviewed_spans=reviewed_spans,
                use_neural_fallback=use_neural_fallback,
            ),
            settings=settings,
            pii_semaphore=pii_semaphore,
            active_workers=active_workers,
        )
    except SpanValidationError as exc:
        raise InvalidDocumentError("INVALID_REVIEWED_SPANS", str(exc)) from exc
    except ValueError as exc:
        raise InvalidDocumentError("INVALID_MASKING_REQUEST", str(exc)) from exc
    except DetectionExecutionError as exc:
        raise ServiceUnavailableError(
            "PII_DETECTION_FAILED",
            "PII detection failed cleanly without returning unmasked text.",
        ) from exc
    except APIError:
        raise
    except Exception as exc:
        raise ServiceUnavailableError(
            "PII_MASKING_FAILED",
            "PII masking failed cleanly without returning unmasked text.",
        ) from exc

    payload = {
        "request_id": request_id,
        "status": "success",
        "model_version": pii_service.model_version,
        "production_approved": False,
        "pii_warnings": list(PII_REQUIRED_WARNINGS),
        **out,
    }
    assert_privacy_safe_payload(payload, "api_pii_mask")
    _logger.info(
        "PII mask completed request_id=%s mode=%s masked=%d elapsed_ms=%.2f",
        request_id,
        eff_mode,
        out["total_masked_entities"],
        out["processing_time_ms"],
    )
    return PIIMaskResponse(**payload)


def parse_process_form_options(
    *,
    mode: str,
    categories_raw: str | None,
    reviewed_spans_raw: str | None,
    detection_profile_raw: str | None = None,
) -> tuple[MaskingMode, list[str] | None, list[dict[str, Any]] | None, str]:
    """Parse and validate multipart form options for /documents/process."""
    norm_mode = str(mode or "entity_replacement").strip().lower()
    if norm_mode not in VALID_MASKING_MODES:
        raise InvalidDocumentError(
            "INVALID_MASKING_MODE",
            f"Unsupported masking mode {mode!r}; expected one of {sorted(VALID_MASKING_MODES)}.",
        )

    eff_profile = str(detection_profile_raw or "hybrid_document_aware").strip().lower()
    if eff_profile not in ("hybrid_document_aware", "hybrid_default"):
        raise InvalidDocumentError(
            "INVALID_DETECTION_PROFILE",
            f"Unsupported detection_profile {detection_profile_raw!r}; expected 'hybrid_document_aware' or 'hybrid_default'.",
        )

    parsed_cats: list[str] | None = None
    if categories_raw is not None and categories_raw.strip():
        stripped = categories_raw.strip()
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InvalidDocumentError(
                    "INVALID_ENTITY_CATEGORY",
                    "categories JSON array could not be parsed.",
                ) from exc
            if not isinstance(loaded, list):
                raise InvalidDocumentError(
                    "INVALID_ENTITY_CATEGORY",
                    "categories must be a comma-separated string or JSON array of strings.",
                )
            parsed_cats = [str(c).strip().upper() for c in loaded if str(c).strip()]
        else:
            parsed_cats = [part.strip().upper() for part in stripped.split(",") if part.strip()]

        unknown = set(parsed_cats) - ALLOWED_SELECTIVE_CATEGORIES
        if unknown:
            raise InvalidDocumentError(
                "INVALID_ENTITY_CATEGORY",
                f"Unsupported entity category filter(s): {sorted(unknown)}.",
            )

    parsed_spans: list[dict[str, Any]] | None = None
    if reviewed_spans_raw is not None and reviewed_spans_raw.strip():
        try:
            loaded_spans = json.loads(reviewed_spans_raw)
        except json.JSONDecodeError as exc:
            raise InvalidDocumentError(
                "INVALID_REVIEWED_SPANS",
                "reviewed_spans JSON payload could not be parsed.",
            ) from exc
        if not isinstance(loaded_spans, list):
            raise InvalidDocumentError(
                "INVALID_REVIEWED_SPANS",
                "reviewed_spans must be a JSON array of span objects.",
            )
        parsed_spans = loaded_spans

    return norm_mode, parsed_cats, parsed_spans, eff_profile  # type: ignore[return-value]


async def process_uploaded_document(
    *,
    upload: UploadFile,
    mode: MaskingMode,
    categories: Sequence[str] | None,
    include_indian_pii: bool,
    preserve_subtype_placeholders: bool,
    reviewed_spans: Sequence[Mapping[str, Any]] | None,
    detection_profile: str = "hybrid_document_aware",
    use_neural_fallback: bool,
    include_extracted_text: bool = False,
    request_id: str,
    model_service: ModelService,
    pii_service: PIIService,
    settings: Settings,
    ocr_semaphore: asyncio.Semaphore,
    pii_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> DocumentProcessResponse:
    """Unified upload workflow: validate -> extract/OCR -> Stage 1 classify -> Stage 2 PII mask."""
    t_total = time.perf_counter()

    # Check Stage 1 & Stage 2 readiness cleanly before extracting upload
    stage1_bundle = _require_verified_bundle(model_service)
    if not model_service.is_ready:
        raise ServiceUnavailableError(
            "OCR_UNAVAILABLE",
            "OCR service (Tesseract with English traineddata) is unavailable.",
        )
    _require_ready_pii_service(pii_service)
    assert pii_service.masking_service is not None

    # 1-2. Stream upload, validate signature/limits, extract raw + cleaned text, and clean up temp file
    extracted, _ = await stream_and_extract_upload(
        upload, settings, ocr_semaphore, active_workers=active_workers
    )
    if not extracted.raw_text.strip():
        raise InvalidDocumentError(
            "EMPTY_DOCUMENT_TEXT",
            "No readable text could be extracted from the uploaded document.",
        )

    # 3. Stage 1 classification on Stage-1-cleaned text (Unknown never blocks Stage 2 PII masking!)
    t_cls = time.perf_counter()
    pred = await asyncio.to_thread(_predict_with_active_bundle, stage1_bundle, extracted.cleaned_text)
    cls_ms = round((time.perf_counter() - t_cls) * 1000.0, 2)

    fam_raw = pred.get("document_familiarity")
    fam_schema = DocumentFamiliaritySchema(**fam_raw) if fam_raw is not None else None
    accepted = bool(pred["accepted"])
    manual_review_cls = bool(pred["manual_review_recommended"])
    conf_val = pred["estimated_confidence"]
    margin_val = pred["probability_margin"]

    classification_summary = DocumentClassificationSummary(
        predicted_label=str(pred["final_label"]),
        candidate_known_class=pred["candidate_known_class"],
        confidence=float(conf_val) if pred["candidate_known_class"] is not None else None,
        probability_margin=float(margin_val) if pred["candidate_known_class"] is not None else None,
        document_familiarity=fam_schema if pred["candidate_known_class"] is not None else None,
        accepted=accepted,
        rejection_reasons=list(pred["rejection_reasons"]),
        manual_review_recommended=manual_review_cls,
        review_status=_resolve_review_status(accepted, manual_review_cls),
        model_version=str(pred["model_version"]),
        confidence_disclaimer=CONFIDENCE_DISCLAIMER,
        structural_conflict_detected=bool(pred.get("structural_conflict_detected", False)),
        conflicting_evidence=list(pred.get("conflicting_evidence") or []),
        structural_advisory_note=pred.get("structural_advisory_note"),
        structural_assessment=pred.get("structural_assessment"),
    )

    # 4-5. Stage 2 PII detection + masking on ORIGINAL raw_text inside bounded CPU worker
    doc_extra_reasons: list[str] = list(extracted.extraction_quality_flags)
    if not accepted:
        doc_extra_reasons.append("unknown_document_classification")

    target_svc = (
        pii_service.default_profile_masking_service
        if detection_profile == "hybrid_default" and pii_service.default_profile_masking_service is not None
        else pii_service.masking_service
    )
    assert target_svc is not None

    try:
        mask_out = await run_pii_bounded(
            lambda: target_svc.mask_text(
                extracted.raw_text,
                mode=mode,
                categories=categories,
                include_indian_pii=include_indian_pii,
                preserve_subtype_placeholders=preserve_subtype_placeholders,
                reviewed_spans=reviewed_spans,
                use_neural_fallback=use_neural_fallback,
                extra_review_reasons=doc_extra_reasons,
            ),
            settings=settings,
            pii_semaphore=pii_semaphore,
            active_workers=active_workers,
        )
    except SpanValidationError as exc:
        raise InvalidDocumentError("INVALID_REVIEWED_SPANS", str(exc)) from exc
    except ValueError as exc:
        raise InvalidDocumentError("INVALID_MASKING_REQUEST", str(exc)) from exc
    except DetectionExecutionError as exc:
        raise ServiceUnavailableError(
            "PII_DETECTION_FAILED",
            "PII detection failed cleanly without returning unmasked text.",
        ) from exc
    except APIError:
        raise
    except Exception as exc:
        raise ServiceUnavailableError(
            "PII_MASKING_FAILED",
            "Document PII masking failed cleanly without returning unmasked text.",
        ) from exc

    pii_summary = DocumentPIIMaskingSummary(
        model_version=pii_service.model_version,
        pii_warnings=list(PII_REQUIRED_WARNINGS),
        **mask_out,
    )

    doc_review_reasons: list[str] = list(mask_out.get("review_reasons", []))
    if manual_review_cls and "stage1_classification_manual_review" not in doc_review_reasons:
        doc_review_reasons.append("stage1_classification_manual_review")

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    resp = DocumentProcessResponse(
        request_id=request_id,
        status="success",
        filename=extracted.filename,
        file_format=extracted.file_format,
        extraction_method=extracted.extraction_method,
        page_count=extracted.page_count,
        classification=classification_summary,
        pii_masking=pii_summary,
        review_required=bool(manual_review_cls or mask_out["review_required"] or doc_review_reasons),
        manual_review_recommended=True,
        review_reasons=doc_review_reasons,
        text_redaction_only=True,
        production_approved=False,
        extraction_quality_flags=list(extracted.extraction_quality_flags),
        ocr_quality_report=extracted.ocr_quality_report,
        extracted_text=(extracted.raw_text if include_extracted_text else None),
        processing_time_ms=total_ms,
        classification_time_ms=cls_ms,
        pii_processing_time_ms=float(mask_out["processing_time_ms"]),
    )
    assert_privacy_safe_payload(resp.model_dump(), "api_document_process")
    _logger.info(
        "Unified document process completed request_id=%s cls=%s accepted=%s masked=%d elapsed_ms=%.2f",
        request_id,
        classification_summary.predicted_label,
        accepted,
        mask_out["total_masked_entities"],
        total_ms,
    )
    return resp
