"""Unit, edge-case, privacy-safety, and end-to-end model tests for Phase 2.6 PII masking."""

from __future__ import annotations

import json
import re

import pytest

from ml.pii.masking import (
    DetectionExecutionError,
    PIIMaskingService,
    SpanValidationError,
    get_cached_pii_model,
    mask_sensitive_text,
)
from ml.pii.schema import PII_ENTITY_TYPES


def _assert_no_raw_pii_in_metadata(result: dict, raw_secrets: list[str], *, check_full_payload: bool) -> None:
    meta_json = json.dumps(result["entities_metadata"])
    for secret in raw_secrets:
        assert secret not in meta_json, f"Raw secret leaked in entities_metadata: {secret!r}"
    if check_full_payload:
        full_json = json.dumps(result)
        for secret in raw_secrets:
            assert secret not in full_json, f"Raw secret leaked in output payload: {secret!r}"


def test_all_canonical_categories_and_indian_subtypes_three_modes() -> None:
    """All 9 canonical categories + Aadhaar/PAN/UPI work across all three masking modes."""
    text = (
        "Name: Aarav Verma | Email: aarav.verma@example.com | Phone: +91-9811101234 | "
        "Address: 14 MG Road, Bengaluru | DOB: 1994-05-12 | ID: CUST-8899 | "
        "Passport: P9988776 | Bank: 112233445566 | Card: 4111-2222-3333-4444 | "
        "Aadhaar: 2341 2341 2346 | PAN: ABCPK1234F | UPI: meera.k@okicici."
    )
    specs = [
        ("Aarav Verma", "PERSON", None),
        ("aarav.verma@example.com", "EMAIL", None),
        ("+91-9811101234", "PHONE", None),
        ("14 MG Road, Bengaluru", "ADDRESS", None),
        ("1994-05-12", "DOB", None),
        ("CUST-8899", "ID_NUMBER", None),
        ("P9988776", "PASSPORT", None),
        ("112233445566", "BANK_ACCOUNT", None),
        ("4111-2222-3333-4444", "CREDIT_CARD", None),
        ("2341 2341 2346", "ID_NUMBER", "AADHAAR"),
        ("ABCPK1234F", "ID_NUMBER", "PAN"),
        ("meera.k@okicici", "UPI_ID", "UPI_ID"),
    ]
    precomputed = []
    for raw, lbl, sub in specs:
        idx = text.index(raw)
        precomputed.append(
            {
                "label": lbl,
                "subtype": sub,
                "start": idx,
                "end": idx + len(raw),
                "confidence": 0.94,
                "detection_method": "synthetic_fixture",
                "review_required": False,
            }
        )

    raw_secrets = [s[0] for s in specs]

    # 1. Entity replacement
    res_ent = mask_sensitive_text(
        text,
        mode="entity_replacement",
        skip_automated_detection=True,
        reviewed_spans=[{**sp, "action": "add"} for sp in precomputed],
    )
    assert res_ent["total_masked_entities"] == 12
    for canonical in PII_ENTITY_TYPES:
        assert canonical in res_ent["entity_counts_by_category"]
    assert res_ent["entity_counts_by_category"]["UPI_ID"] == 1
    assert res_ent["supplemental_indian_pii_counts"] == {"AADHAAR": 1, "PAN": 1, "UPI_ID": 1}
    for ph in [
        "[PERSON]",
        "[EMAIL]",
        "[PHONE]",
        "[ADDRESS]",
        "[DOB]",
        "[ID_NUMBER]",
        "[PASSPORT]",
        "[BANK_ACCOUNT]",
        "[CREDIT_CARD]",
        "[AADHAAR]",
        "[PAN]",
        "[UPI_ID]",
    ]:
        assert ph in res_ent["masked_text"]
    _assert_no_raw_pii_in_metadata(res_ent, raw_secrets, check_full_payload=True)

    # Check exact masked_start / masked_end alignment
    for meta in res_ent["entities_metadata"]:
        piece = res_ent["masked_text"][meta["masked_start"] : meta["masked_end"]]
        assert piece.startswith("[") and piece.endswith("]")
        assert meta["confidence_is_calibrated"] is False

    # 2. Entity replacement without subtype preservation
    res_nosub = mask_sensitive_text(
        text,
        mode="entity_replacement",
        preserve_subtype_placeholders=False,
        skip_automated_detection=True,
        reviewed_spans=[{**sp, "action": "add"} for sp in precomputed],
    )
    assert "[AADHAAR]" not in res_nosub["masked_text"]
    assert "[PAN]" not in res_nosub["masked_text"]
    assert res_nosub["masked_text"].count("[ID_NUMBER]") == 3

    # 3. Partial masking
    res_part = mask_sensitive_text(
        text,
        mode="partial_masking",
        skip_automated_detection=True,
        reviewed_spans=[{**sp, "action": "add"} for sp in precomputed],
    )
    mt = res_part["masked_text"]
    assert "a***@example.com" in mt
    assert "********1234" in mt
    assert "************4444" in mt
    assert "********2346" in mt
    assert "******234F" in mt
    assert "m***@okicici" in mt
    # Sensitive non-partial types remain fully category-replaced
    for full_only in ["[PERSON]", "[ADDRESS]", "[DOB]", "[PASSPORT]", "[BANK_ACCOUNT]", "[ID_NUMBER]"]:
        assert full_only in mt
    assert res_part["review_required"] is True
    assert "NOT anonymization" in res_part["disclaimer"]
    _assert_no_raw_pii_in_metadata(res_part, raw_secrets, check_full_payload=False)

    # 4. Complete redaction
    res_red = mask_sensitive_text(
        text,
        mode="complete_redaction",
        skip_automated_detection=True,
        reviewed_spans=[{**sp, "action": "add"} for sp in precomputed],
    )
    assert res_red["masked_text"].count("[REDACTED]") == 12
    assert res_red["masked_text"].startswith("Name: [REDACTED] | Email: [REDACTED]")
    _assert_no_raw_pii_in_metadata(res_red, raw_secrets, check_full_payload=True)


def test_selective_category_filtering_and_indian_toggle() -> None:
    text = "Contact: Priya Nair, priya.n@example.org, Aadhaar 2341 2341 2346, PAN ABCPK1234F."
    spans = [
        {"label": "PERSON", "start": 9, "end": 19},
        {"label": "EMAIL", "start": 21, "end": 40},
        {"label": "ID_NUMBER", "subtype": "AADHAAR", "start": 50, "end": 64},
        {"label": "ID_NUMBER", "subtype": "PAN", "start": 70, "end": 80},
    ]

    filtered = mask_sensitive_text(
        text,
        categories=["EMAIL", "AADHAAR"],
        skip_automated_detection=True,
        reviewed_spans=[{**s, "action": "add"} for s in spans],
    )
    assert filtered["masked_text"] == (
        "Contact: Priya Nair, [EMAIL], Aadhaar [AADHAAR], PAN ABCPK1234F."
    )
    assert filtered["total_masked_entities"] == 2
    assert filtered["entity_counts_by_category"] == {"EMAIL": 1, "ID_NUMBER": 1}


def test_repeated_adjacent_duplicate_and_overlapping_spans() -> None:
    """Repeated occurrences, duplicates, adjacent spans, and overlaps leave zero exposed overlap text."""
    text = "User: Ananya Rao. Email: ananya@example.com | Again: ananya@example.com. Card: 4111222233334444"
    # Simulate hybrid returning overlapping BANK_ACCOUNT + CREDIT_CARD, duplicate EMAIL, adjacent check
    neural = [
        {"label": "PERSON", "start": 6, "end": 16, "confidence": 0.91, "detection_method": "neural", "review_required": False},
        {"label": "EMAIL", "start": 25, "end": 43, "confidence": 0.88, "detection_method": "neural", "review_required": False},
        # Exact duplicate lower confidence:
        {"label": "EMAIL", "start": 25, "end": 43, "confidence": 0.72, "detection_method": "rule", "review_required": False},
        # Second occurrence:
        {"label": "EMAIL", "start": 53, "end": 71, "confidence": 0.95, "detection_method": "neural", "review_required": False},
        # Overlapping BANK_ACCOUNT vs CREDIT_CARD:
        {"label": "BANK_ACCOUNT", "start": 79, "end": 95, "confidence": 0.70, "detection_method": "neural", "review_required": True},
        {"label": "CREDIT_CARD", "start": 83, "end": 95, "confidence": 0.96, "detection_method": "rule", "review_required": False},
    ]
    original_copy = str(text)
    res = mask_sensitive_text(
        text,
        mode="entity_replacement",
        precomputed_neural_spans=neural,
        use_neural_fallback=True,
    )
    assert text == original_copy
    assert res["masked_text"] == "User: [PERSON]. Email: [EMAIL] | Again: [EMAIL]. Card: [CREDIT_CARD]"
    assert res["total_masked_entities"] == 4
    # Uncertain BANK_ACCOUNT overlap flag propagates safely so review_required stays True
    assert res["uncertain_detections"] == 1
    assert res["review_required"] is True
    _assert_no_raw_pii_in_metadata(
        res,
        ["Ananya Rao", "ananya@example.com", "4111222233334444"],
        check_full_payload=True,
    )


def test_uncertain_spans_masked_by_default_and_manual_review_actions() -> None:
    """Uncertain predictions are masked by default; reviewed_spans can add, relabel, and suppress."""
    text = "Reviewer note: Call Rohan Verma at 9820012345 or internal code ORDER-7788."
    neural = [
        {
            "label": "PERSON",
            "start": text.index("Rohan Verma"),
            "end": text.index("Rohan Verma") + len("Rohan Verma"),
            "confidence": 0.51,
            "detection_method": "neural",
            "review_required": True,
        },
        {
            "label": "ID_NUMBER",
            "start": text.index("ORDER-7788"),
            "end": text.index("ORDER-7788") + len("ORDER-7788"),
            "confidence": 0.62,
            "detection_method": "neural",
            "review_required": True,
        },
    ]

    # Default masks BOTH uncertain spans and marks review_required=True
    res_default = mask_sensitive_text(
        text,
        precomputed_neural_spans=neural,
        use_neural_fallback=True,
    )
    assert "[PERSON]" in res_default["masked_text"]
    assert "[ID_NUMBER]" in res_default["masked_text"]
    assert "Rohan Verma" not in res_default["masked_text"]
    assert res_default["uncertain_detections"] == 2
    assert res_default["review_required"] is True

    # Manual review in hybrid mode: suppress ORDER-7788 false positive, relabel Rohan Verma confidence resolved, add PHONE
    res_reviewed = mask_sensitive_text(
        text,
        precomputed_neural_spans=neural,
        use_neural_fallback=False,
        reviewed_spans=[
            {
                "action": "suppress",
                "label": "ID_NUMBER",
                "start": text.index("ORDER-7788"),
                "end": text.index("ORDER-7788") + len("ORDER-7788"),
            },
            {
                "action": "relabel",
                "label": "PERSON",
                "start": text.index("Rohan Verma"),
                "end": text.index("Rohan Verma") + len("Rohan Verma"),
                "review_required": False,
            },
            {
                "action": "add",
                "label": "PHONE",
                "start": text.index("9820012345"),
                "end": text.index("9820012345") + len("9820012345"),
            },
        ],
    )
    assert res_reviewed["masked_text"] == "Reviewer note: Call [PERSON] at [PHONE] or internal code ORDER-7788."
    assert res_reviewed["uncertain_detections"] == 0
    assert res_reviewed["review_required"] is False

    # Neural fallback always preserves review_required=True even after span review
    res_reviewed_neural = mask_sensitive_text(
        text,
        precomputed_neural_spans=neural,
        use_neural_fallback=True,
        reviewed_spans=[
            {
                "action": "suppress",
                "label": "ID_NUMBER",
                "start": text.index("ORDER-7788"),
                "end": text.index("ORDER-7788") + len("ORDER-7788"),
            },
            {
                "action": "relabel",
                "label": "PERSON",
                "start": text.index("Rohan Verma"),
                "end": text.index("Rohan Verma") + len("Rohan Verma"),
                "review_required": False,
            },
        ],
    )
    assert res_reviewed_neural["uncertain_detections"] == 0
    assert res_reviewed_neural["review_required"] is True


def test_multiline_unicode_empty_negative_and_error_handling() -> None:
    """Multiline Unicode preservation, clean empty/negative inputs, and strict fail-closed errors."""
    empty_res = mask_sensitive_text("   \n\t  ", skip_automated_detection=True)
    assert empty_res["masked_text"] == "   \n\t  "
    assert empty_res["total_masked_entities"] == 0

    negative_text = "Quarterly budget review: ₹50,000 approved for cloud storage infrastructure."
    neg_res = mask_sensitive_text(negative_text, skip_automated_detection=True)
    assert neg_res["masked_text"] == negative_text
    assert neg_res["total_masked_entities"] == 0

    uni_text = "नाम / Name:\n  Kavita Iyer\nEmail: kavita.iyer@example.in — Verified ✓"
    uni_res = mask_sensitive_text(
        uni_text,
        mode="entity_replacement",
        skip_automated_detection=True,
        reviewed_spans=[
            {"action": "add", "label": "PERSON", "start": uni_text.index("Kavita Iyer"), "end": uni_text.index("Kavita Iyer") + 11},
            {"action": "add", "label": "EMAIL", "start": uni_text.index("kavita.iyer@example.in"), "end": uni_text.index("kavita.iyer@example.in") + 22},
        ],
    )
    assert uni_res["masked_text"] == "नाम / Name:\n  [PERSON]\nEmail: [EMAIL] — Verified ✓"

    with pytest.raises(TypeError):
        mask_sensitive_text(12345, skip_automated_detection=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid masking mode"):
        mask_sensitive_text("hello", mode="hash_it", skip_automated_detection=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported category"):
        mask_sensitive_text("hello", categories=["UNKNOWN_TYPE"], skip_automated_detection=True)

    with pytest.raises(SpanValidationError):
        mask_sensitive_text("short", skip_automated_detection=True, reviewed_spans=[{"action": "add", "label": "EMAIL", "start": 0, "end": 50}])

    with pytest.raises(SpanValidationError):
        mask_sensitive_text("short", skip_automated_detection=True, reviewed_spans=[{"action": "add", "label": "EMAIL", "start": 3, "end": 2}])

    # Detection failure MUST raise DetectionExecutionError rather than leaking unmasked input
    with pytest.raises(DetectionExecutionError):
        mask_sensitive_text("Contains sensitive data", model=None, tokenizer=None)


def test_end_to_end_local_distilbert_service_and_caching_smoke() -> None:
    """Verify singleton model caching and real local hybrid + neural fallback masking."""
    b1 = get_cached_pii_model()
    b2 = get_cached_pii_model()
    assert b1 is b2

    service = PIIMaskingService.from_local_checkpoint()
    fictional_doc = (
        "Applicant: Riya Sharma\n"
        "Email: riya.sharma@example.com\n"
        "Mobile: +91 9822011223\n"
        "Aadhaar: 2341 2341 2346\n"
        "PAN: ABCPK1234F\n"
        "UPI: riya.s@okaxis\n"
    )

    out_ent = service.mask_text(fictional_doc, mode="entity_replacement")
    out_part = service.mask_text(fictional_doc, mode="partial_masking")
    out_red = service.mask_text(fictional_doc, mode="complete_redaction")
    out_neural = service.mask_text(fictional_doc, mode="entity_replacement", use_neural_fallback=True)

    assert out_ent["detection_mode"] == "hybrid_default"
    assert out_neural["detection_mode"] == "neural_fallback"

    # Hybrid detector must mask synthetic email, Aadhaar, PAN, UPI cleanly across all 3 modes
    for sensitive in ["riya.sharma@example.com", "2341 2341 2346", "ABCPK1234F", "riya.s@okaxis"]:
        assert sensitive not in out_ent["masked_text"]
        assert sensitive not in out_red["masked_text"]
        assert sensitive not in out_part["masked_text"]

    assert "[AADHAAR]" in out_ent["masked_text"]
    assert "[PAN]" in out_ent["masked_text"]
    assert "[UPI_ID]" in out_ent["masked_text"]
    assert "********2346" in out_part["masked_text"]
    assert "******234F" in out_part["masked_text"]
    assert "r***@okaxis" in out_part["masked_text"]
    assert "[REDACTED]" in out_red["masked_text"]
    assert out_ent["processing_time_ms"] > 0
    _assert_no_raw_pii_in_metadata(
        out_ent,
        ["riya.sharma@example.com", "2341 2341 2346", "ABCPK1234F", "riya.s@okaxis", "9822011223"],
        check_full_payload=True,
    )
