"""Stage 2 Phase 2.6 sensitive information masking and text-level redaction service.

Connects the frozen hybrid PII detector (`ml/pii/hybrid.py`) and pure neural fallback
(`predict_pii_neural`) to three deterministic text-level masking modes:
  - entity_replacement: [PERSON], [EMAIL], ..., [AADHAAR], [PAN], [UPI_ID]
  - partial_masking: limited character preservation where appropriate (NOT anonymization)
  - complete_redaction: [REDACTED] text-level replacement

Strictly preserves surrounding non-sensitive text, never mutates input text in place,
never persists raw PII in metadata, and never reloads DistilBERT weights per request.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from ml.pii.config import PII_MODELS_DIR
from ml.pii.error_analysis import assert_privacy_safe_payload
from ml.pii.hybrid import HybridPIIConfig, predict_pii_hybrid, predict_pii_neural
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, load_verified_imported_pii_model
from ml.pii.schema import PII_ENTITY_TYPES

MaskingMode = Literal["entity_replacement", "partial_masking", "complete_redaction"]

VALID_MASKING_MODES: frozenset[str] = frozenset(
    {"entity_replacement", "partial_masking", "complete_redaction"}
)
INDIAN_SUBTYPES: frozenset[str] = frozenset({"AADHAAR", "PAN", "UPI_ID"})
ALLOWED_SELECTIVE_CATEGORIES: frozenset[str] = frozenset(PII_ENTITY_TYPES) | INDIAN_SUBTYPES

# Partial masking preserves limited suffixes/domains only where lower-risk; full replacement otherwise.
_FULL_REPLACEMENT_ONLY_IN_PARTIAL: frozenset[str] = frozenset(
    {"PERSON", "ADDRESS", "DOB", "PASSPORT", "BANK_ACCOUNT"}
)

_PRIORITY_RANK: dict[str, int] = {
    "CREDIT_CARD": 95,
    "BANK_ACCOUNT": 90,
    "AADHAAR": 88,
    "PAN": 86,
    "UPI_ID": 85,
    "EMAIL": 84,
    "PASSPORT": 80,
    "ID_NUMBER": 75,
    "PHONE": 70,
    "DOB": 65,
    "ADDRESS": 60,
    "PERSON": 55,
}


class SpanValidationError(ValueError):
    """Raised when detected or manually supplied character spans fail bounds/type validation."""


class DetectionExecutionError(RuntimeError):
    """Raised when PII detection fails so unmasked text is never silently returned."""


@dataclass(frozen=True)
class CachedPIIBundle:
    """Reusable verified DistilBERT model and fast tokenizer handle."""

    model: torch.nn.Module
    tokenizer: Tokenizer
    metadata: Mapping[str, Any]


@lru_cache(maxsize=2)
def get_cached_pii_model(
    model_dir: str | None = None,
    cpu_threads: int = 2,
    expected_weights_sha256: str | None = EXPECTED_FULL_WEIGHTS_SHA256,
) -> CachedPIIBundle:
    """Load the verified local DistilBERT PII checkpoint once and reuse it across calls."""
    ckpt = Path(model_dir) if model_dir else (PII_MODELS_DIR / "full/best_model")
    loaded = load_verified_imported_pii_model(
        ckpt,
        cpu_threads=cpu_threads,
        expected_weights_sha256=expected_weights_sha256,
    )
    return CachedPIIBundle(
        model=loaded["model"],
        tokenizer=loaded["tokenizer"],
        metadata=loaded["metadata"],
    )


def _partial_mask_value(raw: str, label: str, subtype: str | None) -> str:
    """Apply conservative format-specific partial masking without persisting raw input."""
    eff = subtype if subtype in ("AADHAAR", "PAN", "UPI_ID") else label
    if eff in _FULL_REPLACEMENT_ONLY_IN_PARTIAL:
        return f"[{label}]"

    if eff == "EMAIL":
        if "@" in raw:
            local, domain = raw.split("@", 1)
            if domain and "." in domain:
                prefix = f"{local[0]}***" if len(local) >= 2 else "***"
                return f"{prefix}@{domain}"
        return "[EMAIL]"

    if eff == "UPI_ID":
        if "@" in raw:
            local, handle = raw.split("@", 1)
            if handle:
                prefix = f"{local[0]}***" if len(local) >= 2 else "***"
                return f"{prefix}@{handle}"
        return "[UPI_ID]"

    if eff == "PHONE":
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 6:
            return "[PHONE]"
        return ("*" * max(4, len(digits) - 4)) + digits[-4:]

    if eff == "CREDIT_CARD":
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 8:
            return "[CREDIT_CARD]"
        return ("*" * max(8, len(digits) - 4)) + digits[-4:]

    if eff == "AADHAAR":
        digits = re.sub(r"\D", "", raw)
        if len(digits) == 12:
            return "********" + digits[-4:]
        return f"[{label}]"

    if eff == "PAN":
        compact = re.sub(r"\s+", "", raw)
        if len(compact) == 10:
            return "******" + compact[6:]
        return f"[{label}]"

    # Generic ID_NUMBER or unrecognized subtype -> complete category replacement
    return f"[{label}]"


def _format_replacement(
    raw: str,
    *,
    label: str,
    subtype: str | None,
    mode: MaskingMode,
    preserve_subtype_placeholders: bool,
) -> str:
    if mode == "complete_redaction":
        return "[REDACTED]"
    if mode == "entity_replacement":
        if preserve_subtype_placeholders and subtype in INDIAN_SUBTYPES:
            return f"[{subtype}]"
        return f"[{label}]"
    if mode == "partial_masking":
        return _partial_mask_value(raw, label, subtype)
    raise ValueError(f"Unsupported masking mode: {mode!r}")


def _validate_and_normalize_span(
    span: Mapping[str, Any],
    text_len: int,
    *,
    source_kind: str,
) -> dict[str, Any]:
    if not isinstance(span, Mapping):
        raise SpanValidationError(f"{source_kind} span must be a mapping.")
    start = span.get("start")
    end = span.get("end")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise SpanValidationError(f"{source_kind} span start/end must be integers.")
    if start < 0 or end > text_len or start >= end:
        raise SpanValidationError(
            f"{source_kind} span [{start}, {end}) is out of range for text length {text_len}."
        )

    action = str(span.get("action", "add")).lower()
    if action not in ("add", "replace", "relabel", "suppress", "reject"):
        raise SpanValidationError(f"Unsupported reviewed span action: {action!r}")

    raw_lbl = str(span.get("label", "")).upper()
    raw_sub = str(span.get("subtype", "")).upper() if span.get("subtype") else None

    if action in ("suppress", "reject"):
        if raw_lbl and raw_lbl not in ALLOWED_SELECTIVE_CATEGORIES:
            raise SpanValidationError(f"Unknown label {raw_lbl!r} in {source_kind} span.")
        return {
            "action": "suppress",
            "label": raw_lbl,
            "subtype": raw_sub,
            "start": start,
            "end": end,
        }

    if raw_lbl not in ALLOWED_SELECTIVE_CATEGORIES:
        raise SpanValidationError(f"Unsupported entity label {raw_lbl!r} in {source_kind} span.")

    # Normalize AADHAAR / PAN passed directly as label into ID_NUMBER + subtype cleanly
    canonical_lbl = "ID_NUMBER" if raw_lbl in ("AADHAAR", "PAN") else raw_lbl
    subtype = raw_lbl if raw_lbl in ("AADHAAR", "PAN", "UPI_ID") else raw_sub
    conf_val = span.get("confidence", span.get("mean_conf", 1.0))
    if conf_val is None:
        conf = 1.0
    else:
        conf = float(conf_val)
    return {
        "action": action,
        "label": canonical_lbl,
        "subtype": subtype,
        "start": start,
        "end": end,
        "confidence": round(max(0.0, min(1.0, conf)), 6),
        "detection_method": str(span.get("detection_method", "manual_review" if source_kind == "reviewed" else "unknown")),
        "review_required": bool(span.get("review_required", False)),
    }


def _apply_reviewed_spans(
    detected_spans: Sequence[Mapping[str, Any]],
    reviewed_spans: Sequence[Mapping[str, Any]],
    text_len: int,
) -> list[dict[str, Any]]:
    """Validate manual review corrections/additions and merge them deterministically."""
    normalized_detected = [
        _validate_and_normalize_span(sp, text_len, source_kind="detected") for sp in detected_spans
    ]
    normalized_reviewed = [
        _validate_and_normalize_span(sp, text_len, source_kind="reviewed") for sp in reviewed_spans
    ]

    suppress_boxes: list[tuple[int, int, str]] = []
    add_or_replace: list[dict[str, Any]] = []
    for rv in normalized_reviewed:
        if rv["action"] == "suppress":
            suppress_boxes.append((rv["start"], rv["end"], rv["label"]))
        else:
            rv["review_required"] = bool(rv.get("review_required", False))
            add_or_replace.append(rv)

    kept: list[dict[str, Any]] = []
    for sp in normalized_detected:
        s_st, s_en, s_lbl = sp["start"], sp["end"], sp["label"]
        # Drop detected spans matching an explicit reviewer suppress/reject or replace/relabel
        is_suppressed = any(
            max(s_st, b_st) < min(s_en, b_en) and (not b_lbl or b_lbl == s_lbl)
            for b_st, b_en, b_lbl in suppress_boxes
        )
        is_replaced = any(
            rv["action"] in ("replace", "relabel") and max(s_st, rv["start"]) < min(s_en, rv["end"])
            for rv in add_or_replace
        )
        if not is_suppressed and not is_replaced:
            kept.append(sp)

    kept.extend(add_or_replace)
    return kept


def _merge_covered_intervals(spans: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Merge overlapping or duplicate spans so zero overlapping sensitive text is left exposed."""
    if not spans:
        return []
    ordered = sorted((dict(s) for s in spans), key=lambda x: (x["start"], -x["end"]))
    merged: list[dict[str, Any]] = []

    for cur in ordered:
        c_st, c_en = int(cur["start"]), int(cur["end"])
        if not merged:
            merged.append(cur)
            continue
        prev = merged[-1]
        p_st, p_en = int(prev["start"]), int(prev["end"])
        if c_st == p_st and c_en == p_en and cur["label"] == prev["label"]:
            # Exact duplicate -> retain stronger/higher-confidence record
            if float(cur.get("confidence", 0.0)) > float(prev.get("confidence", 0.0)):
                merged[-1] = cur
            continue
        if c_st < p_en:
            # Overlap: union [p_st, max(p_en, c_en)) choosing higher-priority label/subtype
            prev_key = prev.get("subtype") if prev.get("subtype") in INDIAN_SUBTYPES else prev["label"]
            cur_key = cur.get("subtype") if cur.get("subtype") in INDIAN_SUBTYPES else cur["label"]
            win = (
                cur
                if (_PRIORITY_RANK.get(cur_key, 50), float(cur.get("confidence", 0.0)))
                > (_PRIORITY_RANK.get(prev_key, 50), float(prev.get("confidence", 0.0)))
                else prev
            )
            merged[-1] = {
                **win,
                "start": p_st,
                "end": max(p_en, c_en),
                "confidence": min(float(prev.get("confidence", 1.0)), float(cur.get("confidence", 1.0))),
                "review_required": bool(prev.get("review_required") or cur.get("review_required")),
            }
        else:
            merged.append(cur)
    return merged


def _build_disclaimer(mode: MaskingMode) -> str:
    base_msg = (
        "Automated PII detection relies on uncalibrated neural confidence scores and deterministic "
        "patterns; sensitive entities may be missed or misclassified, and manual review is "
        "recommended before sharing documents. Text-level redaction does not perform irreversible "
        "PDF binary or raster image redaction."
    )
    if mode == "partial_masking":
        return (
            f"{base_msg} Partial masking is NOT anonymization and preserves trailing characters "
            "or email/UPI domains that may identify individuals."
        )
    return base_msg


def mask_sensitive_text(
    text: str,
    *,
    mode: MaskingMode = "entity_replacement",
    categories: Sequence[str] | None = None,
    include_indian_pii: bool = True,
    preserve_subtype_placeholders: bool = True,
    reviewed_spans: Sequence[Mapping[str, Any]] | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Tokenizer | None = None,
    precomputed_neural_spans: Sequence[Mapping[str, Any]] | None = None,
    use_neural_fallback: bool = False,
    hybrid_config: HybridPIIConfig | None = None,
    skip_automated_detection: bool = False,
    extra_review_reasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Detect and mask sensitive information in `text` without modifying input in place."""
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}")
    if mode not in VALID_MASKING_MODES:
        raise ValueError(f"Invalid masking mode {mode!r}; expected one of {sorted(VALID_MASKING_MODES)}")

    t0 = time.perf_counter()
    selected_filter: set[str] | None = None
    if categories is not None:
        selected_filter = {str(c).upper() for c in categories}
        unknown = selected_filter - ALLOWED_SELECTIVE_CATEGORIES
        if unknown:
            raise ValueError(f"Unsupported category filter(s): {sorted(unknown)}")

    # 1. Automated detection (unless caller explicitly runs manual-span-only mode)
    detected_canon: list[Mapping[str, Any]] = []
    detected_supp: list[Mapping[str, Any]] = []
    detector_notes: list[str] = []
    base_cfg = hybrid_config or HybridPIIConfig()
    is_doc_aware = bool(
        base_cfg.enable_contextual_field_rules or base_cfg.enable_conservative_fp_suppression
    )
    if skip_automated_detection:
        detection_mode = "manual_only"
    elif use_neural_fallback:
        detection_mode = "neural_fallback"
    elif is_doc_aware:
        detection_mode = "hybrid_document_aware"
    else:
        detection_mode = "hybrid_default"

    if not skip_automated_detection and text.strip():
        try:
            if use_neural_fallback:
                if precomputed_neural_spans is not None:
                    detected_canon = list(precomputed_neural_spans)
                elif model is not None and tokenizer is not None:
                    detected_canon = predict_pii_neural(text, model=model, tokenizer=tokenizer)
                else:
                    raise DetectionExecutionError(
                        "Neural fallback requested without model/tokenizer or precomputed_neural_spans."
                    )
            else:
                eff_cfg = (
                    base_cfg
                    if base_cfg.enable_indian_pii == include_indian_pii
                    else HybridPIIConfig(**{**base_cfg.__dict__, "enable_indian_pii": include_indian_pii})
                )
                det_out = predict_pii_hybrid(
                    text,
                    model=model,
                    tokenizer=tokenizer,
                    precomputed_neural_spans=precomputed_neural_spans,
                    config=eff_cfg,
                )
                detected_canon = det_out.get("entities", [])
                if include_indian_pii:
                    detected_supp = det_out.get("supplemental_entities", [])
                detector_notes = [str(n) for n in det_out.get("review_notes", []) if str(n)]
        except SpanValidationError:
            raise
        except Exception as exc:
            raise DetectionExecutionError(f"PII detection failed cleanly without returning unmasked text: {exc}") from exc

    all_detected = list(detected_canon) + list(detected_supp)
    resolved_detected = (
        _merge_covered_intervals(
            [_validate_and_normalize_span(sp, len(text), source_kind="detected") for sp in all_detected]
        )
        if all_detected
        else []
    )

    # 2. Validate & apply optional manual review spans cleanly
    merged_candidates = _apply_reviewed_spans(all_detected, reviewed_spans or (), len(text))

    # 3. Apply selective category filtering (default masks uncertain entities too!)
    selected_spans: list[dict[str, Any]] = []
    for sp in merged_candidates:
        if selected_filter is not None:
            lbl_match = sp["label"] in selected_filter
            sub_match = bool(sp.get("subtype") and sp["subtype"] in selected_filter)
            if not (lbl_match or sub_match):
                continue
        selected_spans.append(sp)

    final_intervals = _merge_covered_intervals(selected_spans)

    # 4. Deterministic non-mutating text replacement tracking original vs output offsets
    parts: list[str] = []
    cursor = 0
    out_cursor = 0
    entities_meta: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    indian_counts: Counter[str] = Counter()
    uncertain_count = 0

    for sp in final_intervals:
        st, en = int(sp["start"]), int(sp["end"])
        lbl = str(sp["label"])
        sub = sp.get("subtype")
        if st > cursor:
            plain = text[cursor:st]
            parts.append(plain)
            out_cursor += len(plain)

        repl = _format_replacement(
            text[st:en],
            label=lbl,
            subtype=sub,
            mode=mode,
            preserve_subtype_placeholders=preserve_subtype_placeholders,
        )
        m_start = out_cursor
        parts.append(repl)
        out_cursor += len(repl)
        m_end = out_cursor
        cursor = en

        count_key = "UPI_ID" if (lbl == "UPI_ID" or sub == "UPI_ID") else lbl
        cat_counts[count_key] += 1
        if sub in INDIAN_SUBTYPES:
            indian_counts[sub] += 1
        elif lbl == "UPI_ID":
            indian_counts["UPI_ID"] += 1

        is_uncertain = bool(sp.get("review_required", False))
        if is_uncertain:
            uncertain_count += 1

        entities_meta.append(
            {
                "label": lbl,
                "subtype": sub,
                "original_start": st,
                "original_end": en,
                "masked_start": m_start,
                "masked_end": m_end,
                "confidence": round(float(sp.get("confidence", 1.0)), 6),
                "confidence_is_calibrated": False,
                "detection_method": str(sp.get("detection_method", "unknown")),
                "review_required": is_uncertain,
            }
        )

    if cursor < len(text):
        parts.append(text[cursor:])
    masked_text = "".join(parts)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    review_reasons: list[str] = []
    if uncertain_count > 0:
        review_reasons.append("uncertain_or_low_confidence_detections")
    if use_neural_fallback:
        review_reasons.append("neural_only_fallback_mode")
    if mode == "partial_masking":
        review_reasons.append("partial_masking_not_anonymization")
    for note in list(detector_notes) + list(extra_review_reasons or ()):
        if note and note not in review_reasons:
            review_reasons.append(str(note))

    result: dict[str, Any] = {
        "masked_text": masked_text,
        "mode": mode,
        "detection_mode": detection_mode,
        "total_detected_entities": len(resolved_detected),
        "total_masked_entities": len(final_intervals),
        "entity_counts_by_category": dict(sorted(cat_counts.items())),
        "supplemental_indian_pii_counts": {k: int(indian_counts.get(k, 0)) for k in ("AADHAAR", "PAN", "UPI_ID")},
        "uncertain_detections": uncertain_count,
        "review_required": bool(review_reasons),
        "review_reasons": review_reasons,
        "processing_time_ms": elapsed_ms,
        "entities_metadata": entities_meta,
        "disclaimer": _build_disclaimer(mode),
    }
    assert_privacy_safe_payload(result, "mask_sensitive_text")
    return result


class PIIMaskingService:
    """Reusable Stage 2 masking service holding a single cached DistilBERT model handle."""

    def __init__(
        self,
        bundle: CachedPIIBundle,
        *,
        hybrid_config: HybridPIIConfig | None = None,
    ) -> None:
        self._bundle = bundle
        self._hybrid_config = hybrid_config or HybridPIIConfig()

    @classmethod
    def from_local_checkpoint(
        cls,
        model_dir: Path | str | None = None,
        *,
        cpu_threads: int = 2,
        expected_weights_sha256: str | None = EXPECTED_FULL_WEIGHTS_SHA256,
        hybrid_config: HybridPIIConfig | None = None,
    ) -> "PIIMaskingService":
        bundle = get_cached_pii_model(
            model_dir=str(model_dir) if model_dir else None,
            cpu_threads=cpu_threads,
            expected_weights_sha256=expected_weights_sha256,
        )
        return cls(bundle, hybrid_config=hybrid_config)

    def mask_text(
        self,
        text: str,
        *,
        mode: MaskingMode = "entity_replacement",
        categories: Sequence[str] | None = None,
        include_indian_pii: bool = True,
        preserve_subtype_placeholders: bool = True,
        reviewed_spans: Sequence[Mapping[str, Any]] | None = None,
        use_neural_fallback: bool = False,
        extra_review_reasons: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Mask sensitive text reusing the cached DistilBERT model without reloading."""
        return mask_sensitive_text(
            text,
            mode=mode,
            categories=categories,
            include_indian_pii=include_indian_pii,
            preserve_subtype_placeholders=preserve_subtype_placeholders,
            reviewed_spans=reviewed_spans,
            model=self._bundle.model,
            tokenizer=self._bundle.tokenizer,
            use_neural_fallback=use_neural_fallback,
            hybrid_config=self._hybrid_config,
            extra_review_reasons=extra_review_reasons,
        )
