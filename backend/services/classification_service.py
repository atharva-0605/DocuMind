"""Classification service integrating verified Version 2 prediction and rejection logic."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import UploadFile

from backend.config import Settings
from backend.schemas import (
    CONFIDENCE_DISCLAIMER,
    BatchClassificationResponse,
    BatchDocumentResult,
    ClassificationResponse,
    DocumentFamiliaritySchema,
    ReviewStatusType,
)
from backend.services.document_service import stream_and_extract_upload
from backend.services.model_service import ModelService
from backend.utils.exceptions import (
    APIError,
    InvalidDocumentError,
    PayloadTooLargeError,
    ServiceUnavailableError,
)
from backend.utils.file_validation import sanitize_filename
from ml.preprocess import clean_and_mask_text
from ml.predict_v3 import predict_v3
from ml.rejection import predict_documents

_logger = logging.getLogger("docusafe.api.classification")


def _predict_with_active_bundle(bundle: dict[str, Any], cleaned_text: str) -> dict[str, Any]:
    """Run verified V2 or V3 prediction and normalize keys for response assembly."""
    cfg = bundle["config"]
    if str(getattr(cfg, "model_version", "v2")) == "v3":
        res = predict_v3(bundle, cleaned_text, logger=_logger)
        return {
            "final_label": res["predicted_label"],
            "candidate_known_class": res["candidate_known_class"],
            "estimated_confidence": res["calibrated_confidence"],
            "probability_margin": res["probability_margin"],
            "document_familiarity": res["document_familiarity"],
            "accepted": res["accepted"],
            "rejection_reasons": res["rejection_reasons"],
            "manual_review_recommended": res["manual_review_recommended"],
            "model_version": res["model_version"],
            "probabilities": res["probabilities"],
        }
    return predict_documents(bundle, [cleaned_text], logger=_logger)[0]


def _resolve_review_status(accepted: bool, manual_review: bool) -> ReviewStatusType:
    if not accepted:
        return "Unknown or unsupported document"
    if manual_review:
        return "Manual review recommended"
    return "Classification suggested"


def _build_classification_response(
    *,
    request_id: str,
    filename: str | None,
    pred: dict[str, Any],
    extraction_method: str,
    page_count: int | None,
    processing_time_ms: float,
    extraction_quality_flags: list[str] | None = None,
    ocr_quality_report: dict[str, Any] | None = None,
) -> ClassificationResponse:
    fam_raw = pred.get("document_familiarity")
    fam_schema = DocumentFamiliaritySchema(**fam_raw) if fam_raw is not None else None
    accepted = bool(pred["accepted"])
    manual_review = bool(pred["manual_review_recommended"])
    conf_val = pred["estimated_confidence"]
    margin_val = pred["probability_margin"]

    return ClassificationResponse(
        request_id=request_id,
        status="success",
        filename=filename,
        predicted_label=str(pred["final_label"]),
        candidate_known_class=pred["candidate_known_class"],
        confidence=float(conf_val) if pred["candidate_known_class"] is not None else None,
        probability_margin=float(margin_val) if pred["candidate_known_class"] is not None else None,
        document_familiarity=fam_schema if pred["candidate_known_class"] is not None else None,
        accepted=accepted,
        rejection_reasons=list(pred["rejection_reasons"]),
        manual_review_recommended=manual_review,
        review_status=_resolve_review_status(accepted, manual_review),
        model_version=str(pred["model_version"]),
        extraction_method=extraction_method,
        page_count=page_count,
        processing_time_ms=round(processing_time_ms, 2),
        confidence_disclaimer=CONFIDENCE_DISCLAIMER,
        structural_conflict_detected=bool(pred.get("structural_conflict_detected", False)),
        conflicting_evidence=list(pred.get("conflicting_evidence") or []),
        structural_advisory_note=pred.get("structural_advisory_note"),
        structural_assessment=pred.get("structural_assessment"),
        extraction_quality_flags=list(extraction_quality_flags or []),
        ocr_quality_report=ocr_quality_report,
    )


def _require_verified_bundle(model_service: ModelService) -> dict[str, Any]:
    if not model_service.model_loaded or not model_service.integrity_verified or model_service.predictor_bundle is None:
        raise ServiceUnavailableError(
            "MODEL_NOT_READY",
            model_service.startup_error or "Verified active model is not available.",
        )
    return model_service.predictor_bundle


def classify_raw_text(
    *,
    raw_text: str,
    request_id: str,
    model_service: ModelService,
    settings: Settings,
) -> ClassificationResponse:
    """Normalize, mask PII, and classify JSON-submitted document text via predict_documents()."""
    t0 = time.perf_counter()
    bundle = _require_verified_bundle(model_service)

    if len(raw_text) > settings.max_extracted_text_chars:
        raise PayloadTooLargeError(
            "TEXT_LENGTH_LIMIT_EXCEEDED",
            f"Submitted text exceeds maximum {settings.max_extracted_text_chars:,} characters.",
        )

    cleaned = clean_and_mask_text(raw_text)
    pred = _predict_with_active_bundle(bundle, cleaned)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _build_classification_response(
        request_id=request_id,
        filename=None,
        pred=pred,
        extraction_method="raw_text",
        page_count=None,
        processing_time_ms=elapsed_ms,
    )


async def classify_uploaded_document(
    *,
    upload: UploadFile,
    request_id: str,
    model_service: ModelService,
    settings: Settings,
    ocr_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> ClassificationResponse:
    """Validate, extract/OCR, mask, and classify a single uploaded PDF/image document."""
    t0 = time.perf_counter()
    bundle = _require_verified_bundle(model_service)
    if not model_service.is_ready:
        raise ServiceUnavailableError(
            "OCR_UNAVAILABLE",
            "OCR service (Tesseract with English traineddata) is unavailable.",
        )

    extracted, _ = await stream_and_extract_upload(
        upload, settings, ocr_semaphore, active_workers=active_workers
    )
    pred = _predict_with_active_bundle(bundle, extracted.cleaned_text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _build_classification_response(
        request_id=request_id,
        filename=extracted.filename,
        pred=pred,
        extraction_method=extracted.extraction_method,
        page_count=extracted.page_count,
        processing_time_ms=elapsed_ms,
        extraction_quality_flags=list(extracted.extraction_quality_flags),
        ocr_quality_report=extracted.ocr_quality_report,
    )


async def classify_uploaded_batch(
    *,
    uploads: list[UploadFile],
    request_id: str,
    model_service: ModelService,
    settings: Settings,
    ocr_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> BatchClassificationResponse:
    """Sequentially validate, extract, and classify a bounded batch of uploaded documents."""
    t0 = time.perf_counter()
    bundle = _require_verified_bundle(model_service)
    if not model_service.is_ready:
        raise ServiceUnavailableError(
            "OCR_UNAVAILABLE",
            "OCR service (Tesseract with English traineddata) is unavailable.",
        )

    if not uploads:
        raise InvalidDocumentError("EMPTY_BATCH", "At least one file is required for batch classification.")
    if len(uploads) > settings.max_batch_files:
        for up in uploads:
            await up.close()
        raise PayloadTooLargeError(
            "BATCH_COUNT_LIMIT_EXCEEDED",
            f"Batch contains {len(uploads)} files, exceeding maximum limit of {settings.max_batch_files}.",
        )

    model_version = str(bundle["config"].model_version)
    remaining_bytes = settings.max_batch_size_bytes
    results: list[BatchDocumentResult] = []
    accepted_count = 0
    unknown_count = 0
    failed_count = 0

    for idx, up in enumerate(uploads):
        item_t0 = time.perf_counter()
        safe_name = sanitize_filename(up.filename)
        try:
            extracted, read_len = await stream_and_extract_upload(
                up,
                settings,
                ocr_semaphore,
                remaining_batch_bytes=remaining_bytes,
                active_workers=active_workers,
            )
            remaining_bytes -= read_len
            pred = _predict_with_active_bundle(bundle, extracted.cleaned_text)
            item_ms = (time.perf_counter() - item_t0) * 1000.0

            single_res = _build_classification_response(
                request_id=request_id,
                filename=extracted.filename,
                pred=pred,
                extraction_method=extracted.extraction_method,
                page_count=extracted.page_count,
                processing_time_ms=item_ms,
                extraction_quality_flags=list(extracted.extraction_quality_flags),
                ocr_quality_report=extracted.ocr_quality_report,
            )
            if single_res.accepted:
                accepted_count += 1
            else:
                unknown_count += 1

            results.append(
                BatchDocumentResult(
                    index=idx,
                    filename=single_res.filename,
                    status="success",
                    predicted_label=single_res.predicted_label,
                    candidate_known_class=single_res.candidate_known_class,
                    confidence=single_res.confidence,
                    probability_margin=single_res.probability_margin,
                    document_familiarity=single_res.document_familiarity,
                    accepted=single_res.accepted,
                    rejection_reasons=single_res.rejection_reasons,
                    manual_review_recommended=single_res.manual_review_recommended,
                    review_status=single_res.review_status,
                    model_version=single_res.model_version,
                    extraction_method=single_res.extraction_method,
                    page_count=single_res.page_count,
                    processing_time_ms=single_res.processing_time_ms,
                    confidence_disclaimer=single_res.confidence_disclaimer,
                    structural_conflict_detected=single_res.structural_conflict_detected,
                    conflicting_evidence=single_res.conflicting_evidence,
                    structural_advisory_note=single_res.structural_advisory_note,
                    extraction_quality_flags=single_res.extraction_quality_flags,
                    ocr_quality_report=single_res.ocr_quality_report,
                )
            )
        except PayloadTooLargeError as exc:
            if exc.error_code == "BATCH_SIZE_LIMIT_EXCEEDED":
                for rem_up in uploads[idx + 1 :]:
                    await rem_up.close()
                raise
            failed_count += 1
            results.append(
                BatchDocumentResult(
                    index=idx,
                    filename=safe_name,
                    status="failed",
                    manual_review_recommended=True,
                    review_status="Processing failed",
                    model_version=model_version,
                    processing_time_ms=round((time.perf_counter() - item_t0) * 1000.0, 2),
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
            )
        except APIError as exc:
            failed_count += 1
            results.append(
                BatchDocumentResult(
                    index=idx,
                    filename=safe_name,
                    status="failed",
                    manual_review_recommended=True,
                    review_status="Processing failed",
                    model_version=model_version,
                    processing_time_ms=round((time.perf_counter() - item_t0) * 1000.0, 2),
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
            )
        except Exception:
            failed_count += 1
            results.append(
                BatchDocumentResult(
                    index=idx,
                    filename=safe_name,
                    status="failed",
                    manual_review_recommended=True,
                    review_status="Processing failed",
                    model_version=model_version,
                    processing_time_ms=round((time.perf_counter() - item_t0) * 1000.0, 2),
                    error_code="INTERNAL_PROCESSING_ERROR",
                    error_message="Unexpected error while processing document.",
                )
            )

    succ_count = accepted_count + unknown_count
    if failed_count == 0:
        batch_status: str = "completed"
    elif succ_count > 0:
        batch_status = "partial_failure"
    else:
        batch_status = "failed"

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchClassificationResponse(
        request_id=request_id,
        status=batch_status,  # type: ignore[arg-type]
        total_documents=len(uploads),
        successfully_processed_count=succ_count,
        accepted_count=accepted_count,
        unknown_count=unknown_count,
        failed_count=failed_count,
        total_processing_time_ms=total_ms,
        results=results,
    )
