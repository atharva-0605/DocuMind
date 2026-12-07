"""Phase 2.8 reliability tests: scrambled multi-column PDF layout, contextual PII, FP suppression, and review safety."""

from __future__ import annotations

import pymupdf
from fastapi.testclient import TestClient

from backend.main import create_app
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG, HybridPIIConfig, predict_pii_hybrid
from ml.pii.masking import mask_sensitive_text


def _make_scrambled_two_column_receipt_pdf() -> bytes:
    """Create a realistic fictional 2-column fee receipt PDF whose internal stream order is scrambled."""
    doc = pymupdf.open()
    pg = doc.new_page()
    # Insert bottom / right items FIRST so unsorted page.get_text("text") scrambles reading order!
    pg.insert_text((340, 260), "Student-ID : ENR20260491")
    pg.insert_text((340, 280), "Course : Bachelor of Engineering")
    pg.insert_text((340, 520), "Name Of User: kiran_op")
    pg.insert_text((45, 520), "Mode of Payment: Online")
    pg.insert_text((45, 420), "Scheme-Samagra Fees/26-27")
    pg.insert_text((420, 420), "1,250.00")
    pg.insert_text((45, 440), "Yuva Kalyan/26-27")
    pg.insert_text((420, 440), "150.00")
    pg.insert_text((45, 460), "Total Fees Paid")
    pg.insert_text((420, 460), "48,900.00")
    pg.insert_text((45, 380), "Tuition Fees/26-27")
    pg.insert_text((420, 380), "47,500.00")
    pg.insert_text((45, 550), "Bank Name: Zenith Co-op Bank")
    pg.insert_text((340, 235), "Date : 18-09-2026")
    pg.insert_text((45, 235), "Voucher No : ZIT/2627/1042")
    pg.insert_text((45, 260), "Received Frcm : Aarav N. Deshmukh")
    pg.insert_text((110, 70), "NORTHBRIDGE COLLEGE OF ENGINEERING")
    pg.insert_text((240, 92), "Pune")
    pg.insert_text((220, 140), "FEE RECEIPT")
    raw = doc.tobytes()
    doc.close()
    return raw


def test_scrambled_fictional_receipt_pdf_end_to_end_process() -> None:
    """Layout extraction + contextual rules mask student name, ID, operator, while preserving fees/dates."""
    app = create_app()
    pdf_bytes = _make_scrambled_two_column_receipt_pdf()
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/documents/process",
            files={"file": ("fictional_receipt.pdf", pdf_bytes, "application/pdf")},
            data={"mode": "entity_replacement"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["extraction_method"] == "native_pdf"
        assert body["manual_review_recommended"] is True
        assert body["review_required"] is True
        assert "pdf_stream_reading_order_repaired" in body["review_reasons"]

        pm = body["pii_masking"]
        assert pm["detection_mode"] == "hybrid_document_aware"
        masked = pm["masked_text"]

        # Sensitive entities masked cleanly
        assert "Aarav N. Deshmukh" not in masked
        assert "ENR20260491" not in masked
        assert "kiran_op" not in masked
        assert "[PERSON]" in masked
        assert "[ID_NUMBER]" in masked

        # Non-sensitive fee descriptions, scheme text, amounts, and dates remain intact
        assert "Tuition Fees/26-27" in masked
        assert "Total Fees Paid" in masked
        assert "Scheme-Samagra" in masked
        assert "47,500.00" in masked
        assert "48,900.00" in masked
        assert "18-09-2026" in masked
        assert "COLLEGE OF ENGINEERING" in masked


def test_fictional_educational_employment_and_general_document_layouts() -> None:
    """Test contextual field variants, bounded stopping, offset fidelity, and Indian PII together."""
    fixtures = [
        (
            "Student Name: Meera Krishnan   Enrollment Number: EN20250987   Date of Birth: 2004-03-11   Academic Year: 2025-26",
            ["Meera Krishnan", "EN20250987", "2004-03-11"],
            ["Date of Birth", "Academic Year: 2025-26"],
        ),
        (
            "Name of the Student - Rohan Kulkarni\nRegistration Number - REG9900412\nCourse: Computer Science",
            ["Rohan Kulkarni", "REG9900412"],
            ["Computer Science"],
        ),
        (
            "Employee Name: Devika Nair | Employee ID: EMP-44821\nDepartment: Finance Operations",
            ["Devika Nair", "EMP-44821"],
            ["Finance Operations"],
        ),
        (
            "Applicant Name: Vikram Joshi\nRoll Number: RN2026CS088\nPAN: ABCPK1234F\nUPI: vikram.j@okicici",
            ["Vikram Joshi", "RN2026CS088", "ABCPK1234F", "vikram.j@okicici"],
            [],
        ),
        (
            "Customer Name: Sunita Rao; Roll Number: ROLL-7712; Amount Due: INR 2500.00",
            ["Sunita Rao", "ROLL-7712"],
            ["INR 2500.00"],
        ),
    ]

    app = create_app()
    with TestClient(app) as client:
        for text, must_mask, must_keep in fixtures:
            r = client.post("/api/v1/pii/mask", json={"text": text, "mode": "entity_replacement"})
            assert r.status_code == 200
            rj = r.json()
            assert rj["detection_mode"] == "hybrid_document_aware"
            for secret in must_mask:
                assert secret not in rj["masked_text"], f"Missed sensitive value {secret!r} in {text!r}"
            for safe_txt in must_keep:
                assert safe_txt in rj["masked_text"], f"Over-masked safe value {safe_txt!r}"
            for meta in rj["entities_metadata"]:
                piece = rj["masked_text"][meta["masked_start"] : meta["masked_end"]]
                assert piece.startswith("[") and piece.endswith("]")


def test_false_positive_suppression_ambiguity_and_negative_fixtures() -> None:
    """Distinguish fee/scheme/institution terms from personal names; flag ambiguous/conflict/unresolved states."""
    # 1. Negative academic/fee document with simulated neural false positives on fee/scheme/college text
    neg_text = (
        "CRESTVIEW INSTITUTE OF TECHNOLOGY\n"
        "Bengaluru\n"
        "FEE RECEIPT\n"
        "Tuition Fees/26-27 | 45,000.00\n"
        "Scheme-Vidyarthi Benefits/26-27 | 500.00\n"
        "Total Fees Paid | 45,500.00\n"
        "Amount in Words: INR Forty Five Thousand Only\n"
        "Bank Name: Metro National Bank"
    )
    fake_neural_fps = [
        {"label": "PERSON", "start": neg_text.index("CRESTVIEW"), "end": neg_text.index("CRESTVIEW") + 9, "mean_conf": 0.81},
        {"label": "PERSON", "start": neg_text.index("Bengaluru"), "end": neg_text.index("Bengaluru") + 9, "mean_conf": 0.75},
        {"label": "PERSON", "start": neg_text.index("Vidyarthi"), "end": neg_text.index("Vidyarthi") + 9, "mean_conf": 0.84},
        {"label": "PERSON", "start": neg_text.index("Total Fees Paid"), "end": neg_text.index("Total Fees Paid") + 15, "mean_conf": 0.78},
    ]

    # Frozen hybrid_default keeps neural predictions as-is
    out_frozen = predict_pii_hybrid(
        neg_text, precomputed_neural_spans=fake_neural_fps, config=HybridPIIConfig()
    )
    assert len(out_frozen["entities"]) == 4

    # Document-aware suppresses clear scheme / institution header / fee terminology FPs
    out_aware = mask_sensitive_text(
        neg_text,
        precomputed_neural_spans=fake_neural_fps,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    assert out_aware["total_masked_entities"] == 0
    assert out_aware["masked_text"] == neg_text

    # 2. Ambiguous token near fee context without clear suppression cue MUST be retained + flagged
    ambig_text = "Tuition Receipt Note: K. Verma balance settled."
    ambig_neural = [
        {
            "label": "PERSON",
            "start": ambig_text.index("K. Verma"),
            "end": ambig_text.index("K. Verma") + 8,
            "mean_conf": 0.88,
        }
    ]
    out_ambig = mask_sensitive_text(
        ambig_text,
        precomputed_neural_spans=ambig_neural,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    assert out_ambig["total_masked_entities"] == 1
    assert "[PERSON]" in out_ambig["masked_text"]
    assert out_ambig["review_required"] is True
    assert "ambiguous_person_near_fee_context_retained" in out_ambig["review_reasons"]

    # 3. Unresolved sensitive field label & contextual-neural conflict trigger review_required=True
    conflict_text = "Student Name: ---\nEnrollment Number: AB-NOTDIGIT\nStudent-ID: EN20260011"
    conflict_neural = [
        {
            "label": "BANK_ACCOUNT",
            "start": conflict_text.index("EN20260011"),
            "end": conflict_text.index("EN20260011") + 10,
            "mean_conf": 0.85,
        }
    ]
    out_conf = mask_sensitive_text(
        conflict_text,
        precomputed_neural_spans=conflict_neural,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    assert "[ID_NUMBER]" in out_conf["masked_text"]
    assert out_conf["review_required"] is True
    assert "contextual_neural_conflict" in out_conf["review_reasons"]
    assert "unresolved_sensitive_field_label" in out_conf["review_reasons"]
