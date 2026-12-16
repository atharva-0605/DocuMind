"""Privacy-aware external AI input preparation and mandatory transmission authorization gate.

Strictly separate from Stage 2 local PII evaluation (ml/pii/hybrid.py), so frozen local
benchmarks remain untouched. Applies Stage 2 complete entity replacement plus bounded
document/payment/application reference sanitization, optional caller quasi-identifier masking,
and cryptographic SHA-256 authorization binding before any external GenAI call.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG
from ml.pii.masking import DetectionExecutionError, mask_sensitive_text


class PrivacyPreparationError(RuntimeError):
    """Raised when local PII sanitization cannot be completed safely."""


class PrivacyAuthorizationError(PermissionError):
    """Raised when external AI transmission lacks valid authorization or privacy safety checks."""


_BINARY_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"%PDF",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"II*\x00",
    b"MM\x00*",
)

# Bounded field-labeled reference patterns for external AI sanitization ONLY.
# Preserves fee descriptions, amounts, and document headings cleanly.
_EXTERNAL_REF_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PAYMENT_REF",
        re.compile(
            r"(?P<prefix>\b(?:"
            r"(?:utr|neft|rtgs|imps|upi)\s*(?:no\.?|number|id|ref(?:erence)?|#)?|"
            r"(?:transaction|txn|payment|cheque|chq|dd|draft|bank\s*ref)\s*(?:no\.?|number|id|ref(?:erence)?|#)|"
            r"ifsc(?:\s*code)?|micr(?:\s*code)?|swift(?:\s*code)?"
            r")\s*[:=\-#]*\s*)"
            r"(?P<val>(?=[A-Za-z0-9/_-]*\d)[A-Za-z0-9][A-Za-z0-9/_-]{3,31})",
            re.IGNORECASE,
        ),
    ),
    (
        "DOCUMENT_REF",
        re.compile(
            r"(?P<prefix>\b(?:"
            r"vouc(?:her|ier)\s*(?:no\.?|number|id|#)|"
            r"rec(?:ei|ie)pt\s*(?:no\.?|number|id|#)|"
            r"challan\s*(?:no\.?|number|id|#)|"
            r"bill\s*(?:no\.?|number|id|#)|"
            r"invoice\s*(?:no\.?|number|id|#)|"
            r"ref(?:erence)?\s*(?:no\.?|number|code|id|#)|"
            r"folio\s*(?:no\.?|number|#)"
            r")\s*[:=\-#]*\s*)"
            r"(?P<val>(?=[A-Za-z0-9/_-]*\d)[A-Za-z0-9][A-Za-z0-9/_-]{2,31})",
            re.IGNORECASE,
        ),
    ),
    (
        "ACCOUNT_REF",
        re.compile(
            r"(?P<prefix>\b(?:"
            r"account\s*(?:ref(?:erence)?|no\.?|number|#)|"
            r"acct\s*(?:ref(?:erence)?|no\.?|number|#)|"
            r"(?:application|admission|candidate)\s*(?:no\.?|number|id|ref|#)"
            r")\s*[:=\-#]*\s*)"
            r"(?P<val>(?=[A-Za-z0-9/_-]*\d)[A-Za-z0-9][A-Za-z0-9/_-]{3,31})",
            re.IGNORECASE,
        ),
    ),
)

_QUASI_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)

_INSTITUTION_HEADER_RE = re.compile(
    r"(?im)^[^\n|]*(?:\b(?:college\s+of|institute\s+of|university(?:\s+of)?|"
    r"polytechnic|vidyalaya|academy|pvt\.?\s*ltd\.?|limited|llp|inc\.?)\b)[^\n|]*$"
)

_ALREADY_PLACEHOLDER_RE = re.compile(r"^\[[A-Z0-9_]+\]$")


@dataclass(frozen=True)
class PreparedExternalText:
    """Result of local Stage 2 masking + external-sharing reference sanitization."""

    sanitized_text: str = field(repr=False)
    payload_sha256: str
    stage2_detection_mode: str
    stage2_masked_count: int
    external_reference_masked_count: int
    caller_masked_count: int
    external_reference_counts_by_type: dict[str, int]
    unresolved_fields: list[str]
    blocking_privacy_concerns: list[str]
    privacy_warnings: list[str]
    review_required: bool
    stage2_detected_count: int | None = None
    stage2_uncertain_count: int = 0


@dataclass(frozen=True)
class ExternalTransmissionAuthorization:
    """Explicit caller approval cryptographically bound to the reviewed outbound payload."""

    authorized: bool
    payload_sha256: str
    reviewed_text: str = field(repr=False)
    reviewer_confirmed: bool
    warnings_acknowledged: tuple[str, ...]


def compute_payload_sha256(text: str) -> str:
    """Compute exact SHA-256 hex digest of UTF-8 outbound text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_text_only_outbound(payload: object) -> None:
    """Reject binary PDF/image content or non-text objects from external GenAI calls."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raise PrivacyAuthorizationError(
            "Binary document payloads are strictly forbidden from external GenAI transmission."
        )
    if not isinstance(payload, str):
        raise PrivacyAuthorizationError("External GenAI payload must be sanitized UTF-8 text.")
    head = payload.lstrip().encode("utf-8", errors="ignore")[:16]
    if any(head.startswith(sig) for sig in _BINARY_MAGIC_PREFIXES):
        raise PrivacyAuthorizationError(
            "Binary file headers detected inside text payload; external transmission blocked."
        )


def sanitize_external_references(
    text: str,
    *,
    mask_dates: bool = False,
    mask_institution_names: bool = False,
    caller_redactions: Sequence[str] | None = None,
) -> tuple[str, dict[str, int], int]:
    """Mask voucher/receipt/payment/application references for external AI without masking money."""
    counts: dict[str, int] = {}
    working = text

    for placeholder, pattern in _EXTERNAL_REF_RULES:
        def _repl(match: re.Match[str], tag: str = placeholder) -> str:
            val = match.group("val")
            if _ALREADY_PLACEHOLDER_RE.fullmatch(val):
                return match.group(0)
            counts[tag] = counts.get(tag, 0) + 1
            return f"{match.group('prefix')}[{tag}]"

        working = pattern.sub(_repl, working)

    if mask_dates:
        date_hits = 0

        def _date_repl(m: re.Match[str]) -> str:
            nonlocal date_hits
            date_hits += 1
            return "[DATE]"

        working = _QUASI_DATE_RE.sub(_date_repl, working)
        if date_hits:
            counts["DATE"] = date_hits

    if mask_institution_names:
        inst_hits = 0

        def _inst_repl(m: re.Match[str]) -> str:
            nonlocal inst_hits
            inst_hits += 1
            return "[INSTITUTION]"

        working = _INSTITUTION_HEADER_RE.sub(_inst_repl, working)
        if inst_hits:
            counts["INSTITUTION"] = inst_hits

    caller_hits = 0
    for term in caller_redactions or ():
        clean_term = str(term)
        if not clean_term or len(clean_term.strip()) < 2:
            continue
        occurrences = working.count(clean_term)
        if occurrences > 0:
            working = working.replace(clean_term, "[CALLER_REDACTED]")
            caller_hits += occurrences
    if caller_hits:
        counts["CALLER_REDACTED"] = caller_hits

    total_ext_refs = sum(v for k, v in counts.items() if k != "CALLER_REDACTED")
    return working, counts, caller_hits


def prepare_text_for_external_genai(
    raw_text: str,
    *,
    model: object | None = None,
    tokenizer: object | None = None,
    precomputed_neural_spans: Sequence[Mapping[str, Any]] | None = None,
    skip_stage2_model: bool = False,
    mask_dates: bool = False,
    mask_institution_names: bool = False,
    caller_redactions: Sequence[str] | None = None,
    additional_privacy_notes: Sequence[str] | None = None,
) -> PreparedExternalText:
    """Run Stage 2 entity_replacement plus external-reference sanitization prior to review.

    Never returns partially masked text; complete entity replacement is always enforced.
    Raises PrivacyPreparationError cleanly if automated Stage 2 sanitization fails.
    """
    assert_text_only_outbound(raw_text)
    if not raw_text.strip():
        raise PrivacyPreparationError("Cannot prepare empty or whitespace-only text for external AI.")

    try:
        stage2_res = mask_sensitive_text(
            raw_text,
            mode="entity_replacement",
            include_indian_pii=True,
            preserve_subtype_placeholders=True,
            model=model,  # type: ignore[arg-type]
            tokenizer=tokenizer,  # type: ignore[arg-type]
            precomputed_neural_spans=precomputed_neural_spans,
            hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
            skip_automated_detection=skip_stage2_model,
        )
    except DetectionExecutionError as exc:
        raise PrivacyPreparationError(
            "Local PII sanitization failed; external transmission preparation blocked."
        ) from exc
    except Exception as exc:
        raise PrivacyPreparationError(
            f"Unexpected privacy sanitization failure: {type(exc).__name__}"
        ) from exc

    stage2_text = str(stage2_res["masked_text"])
    sanitized, ref_counts, caller_hits = sanitize_external_references(
        stage2_text,
        mask_dates=mask_dates,
        mask_institution_names=mask_institution_names,
        caller_redactions=caller_redactions,
    )

    stage2_reasons = [str(r) for r in stage2_res.get("review_reasons", [])]
    unresolved = [r for r in stage2_reasons if "unresolved" in r]
    blocking: list[str] = list(unresolved)

    warnings: list[str] = [
        "Automated masking and reference sanitization are NOT proof of anonymization.",
        "Explicit caller review and authorization of the exact sanitized text are required before sending to Gemini.",
    ]
    if not mask_dates and _QUASI_DATE_RE.search(sanitized):
        warnings.append(
            "Document dates remain in sanitized text and may combine with other fields to identify individuals."
        )
    if not mask_institution_names and _INSTITUTION_HEADER_RE.search(sanitized):
        warnings.append(
            "Institution or organization headers remain in sanitized text; use mask_institution_names=True or caller_redactions if needed."
        )
    for note in list(stage2_reasons) + list(additional_privacy_notes or ()):
        if note not in warnings:
            warnings.append(str(note))

    ext_ref_total = sum(v for k, v in ref_counts.items() if k != "CALLER_REDACTED")
    return PreparedExternalText(
        sanitized_text=sanitized,
        payload_sha256=compute_payload_sha256(sanitized),
        stage2_detection_mode=str(stage2_res["detection_mode"]),
        stage2_masked_count=int(stage2_res["total_masked_entities"]),
        stage2_detected_count=int(stage2_res["total_detected_entities"]),
        stage2_uncertain_count=int(stage2_res.get("uncertain_detections", 0)),
        external_reference_masked_count=ext_ref_total,
        caller_masked_count=caller_hits,
        external_reference_counts_by_type=ref_counts,
        unresolved_fields=unresolved,
        blocking_privacy_concerns=blocking,
        privacy_warnings=warnings,
        review_required=True,
    )


def authorize_external_payload(
    prepared: PreparedExternalText,
    *,
    reviewed_text: str | None = None,
    reviewer_confirmed: bool = False,
    unresolved_resolved_by_reviewer: bool = False,
) -> ExternalTransmissionAuthorization:
    """Bind caller confirmation cryptographically to the exact reviewed sanitized payload."""
    if not reviewer_confirmed:
        raise PrivacyAuthorizationError(
            "Explicit caller authorization (reviewer_confirmed=True) is required before external AI transmission."
        )

    outbound = prepared.sanitized_text if reviewed_text is None else reviewed_text
    assert_text_only_outbound(outbound)
    if not outbound.strip():
        raise PrivacyAuthorizationError("Authorized outbound text cannot be empty.")

    if prepared.blocking_privacy_concerns and not unresolved_resolved_by_reviewer:
        raise PrivacyAuthorizationError(
            "External transmission blocked due to unresolved sensitive fields or privacy concerns: "
            + ", ".join(prepared.blocking_privacy_concerns)
        )

    digest = compute_payload_sha256(outbound)
    return ExternalTransmissionAuthorization(
        authorized=True,
        payload_sha256=digest,
        reviewed_text=outbound,
        reviewer_confirmed=True,
        warnings_acknowledged=tuple(prepared.privacy_warnings),
    )


def verify_transmission_authorization(
    outbound_text: str,
    authorization: ExternalTransmissionAuthorization | None,
) -> str:
    """Verify non-null, un-tampered, SHA-256-matched authorization right before Gemini API execution."""
    assert_text_only_outbound(outbound_text)
    if authorization is None or not authorization.authorized or not authorization.reviewer_confirmed:
        raise PrivacyAuthorizationError(
            "External AI request blocked: missing caller transmission authorization."
        )
    actual_sha = compute_payload_sha256(outbound_text)
    if actual_sha != authorization.payload_sha256:
        raise PrivacyAuthorizationError(
            "External AI request blocked: outbound text was modified after caller authorization."
        )
    return actual_sha
