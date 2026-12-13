"""Integration tests for Phase 2.7 FastAPI PII endpoints and unified document processing."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.main import create_app
from backend.services.pii_service import run_pii_bounded
from backend.utils.exceptions import CapacityExceededError, ProcessingTimeoutError
from ml.config import DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS
from ml.pii.schema import PII_ENTITY_TYPES
from ml.preprocess import clean_and_mask_text
from ml.rejection import load_verified_predictor, predict_documents


def _docusafe_temp_files() -> set[str]:
    tmp = Path(tempfile.gettempdir())
    return {p.name for p in tmp.glob("docusafe_*")}


def _make_digital_pdf_bytes(text: str, pages: int = 1) -> bytes:
    doc = pymupdf.open()
    for p in range(pages):
        page = doc.new_page()
        page.insert_text((60, 72), f"Page {p + 1}\n{text}")
    buf = doc.tobytes()
    doc.close()
    return buf


def _make_raster_image_bytes(text: str, fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (900, 420), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((36, 40), text, fill="black")
    from io import BytesIO

    out = BytesIO()
    img.save(out, format=fmt)
    return out.getvalue()


def _assert_required_warnings_present(warnings: list[str]) -> None:
    joined = " ".join(warnings).lower()
    assert "uncalibrated" in joined
    assert "manual review" in joined
    assert "review_required=false" in joined
    assert "partial masking" in joined and "not anonymization" in joined
    assert "does not permanently redact" in joined


def test_pii_readiness_openapi_swagger_and_model_reuse() -> None:
    """Verify /api/v1/pii/ready, OpenAPI Swagger documentation, no-store headers, and singleton reuse."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        r1 = client.get("/api/v1/pii/ready")
        assert r1.status_code == 200
        assert r1.headers.get("cache-control") == "no-store"
        pj = r1.json()
        assert pj["ready"] is True
        assert pj["model_loaded"] is True
        assert pj["integrity_verified"] is True
        assert pj["detection_mode"] == "hybrid_document_aware"
        assert set(pj["available_detection_profiles"]) == {
            "hybrid_document_aware",
            "hybrid_default",
            "neural_fallback",
        }
        assert pj["device"] == "cpu"
        assert pj["cpu_threads"] == 2
        assert pj["max_concurrent_pii"] == 1
        assert pj["production_approved"] is False
        assert pj["supported_entity_categories"] == list(PII_ENTITY_TYPES)
        assert set(pj["supported_indian_subtypes"]) == {"AADHAAR", "PAN", "UPI_ID"}
        assert set(pj["supported_masking_modes"]) == {
            "entity_replacement",
            "partial_masking",
            "complete_redaction",
        }

        b1 = id(app.state.pii_service.bundle)
        r2 = client.get("/api/v1/pii/ready")
        assert r2.status_code == 200
        b2 = id(app.state.pii_service.bundle)
        assert b1 == b2

        docs = client.get("/docs")
        assert docs.status_code == 200
        openapi = client.get("/openapi.json").json()
        paths = openapi["paths"]
        assert "/api/v1/pii/ready" in paths
        assert "/api/v1/pii/detect" in paths
        assert "/api/v1/pii/mask" in paths
        assert "/api/v1/documents/process" in paths


def test_pii_detect_and_mask_modes_selective_indian_reviewed_and_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify /pii/detect and /pii/mask across modes, Indian subtypes, reviewed_spans, and privacy safety."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    fictional_text = (
        "Applicant: Riya Sharma\n"
        "Email: riya.sharma@example.com\n"
        "Mobile: +91 9822011223\n"
        "Aadhaar: 2341 2341 2346\n"
        "PAN: ABCPK1234F\n"
        "UPI: riya.s@okaxis\n"
        "RefCode: ORDER-7788"
    )
    raw_secrets = [
        "Riya Sharma",
        "riya.sharma@example.com",
        "9822011223",
        "2341 2341 2346",
        "ABCPK1234F",
        "riya.s@okaxis",
    ]

    with TestClient(app) as client:
        with caplog.at_level(logging.INFO, logger="docusafe"):
            # 1. Detect endpoint (metadata only, zero raw values!)
            det = client.post("/api/v1/pii/detect", json={"text": fictional_text})
            assert det.status_code == 200
            assert det.headers.get("cache-control") == "no-store"
            dj = det.json()
            assert dj["detection_mode"] == "hybrid_document_aware"
            assert dj["total_detected_entities"] >= 5

            det_legacy = client.post(
                "/api/v1/pii/detect",
                json={"text": fictional_text, "detection_profile": "hybrid_default"},
            )
            assert det_legacy.status_code == 200
            assert det_legacy.json()["detection_mode"] == "hybrid_default"
            assert dj["supplemental_indian_pii_counts"] == {"AADHAAR": 1, "PAN": 1, "UPI_ID": 1}
            assert dj["production_approved"] is False
            _assert_required_warnings_present(dj["pii_warnings"])
            for sp in dj["entities"]:
                assert sp["confidence_is_calibrated"] is False
                assert 0 <= sp["start"] < sp["end"] <= len(fictional_text)
            det_json_str = json.dumps(dj)
            for s in raw_secrets:
                assert s not in det_json_str, f"Raw PII leaked in /pii/detect response: {s}"

            # 2. All 3 masking modes
            for mode in ("entity_replacement", "partial_masking", "complete_redaction"):
                mr = client.post("/api/v1/pii/mask", json={"text": fictional_text, "mode": mode})
                assert mr.status_code == 200
                assert mr.headers.get("cache-control") == "no-store"
                mj = mr.json()
                assert mj["mode"] == mode
                assert mj["production_approved"] is False
                _assert_required_warnings_present(mj["pii_warnings"])
                for s in ["riya.sharma@example.com", "2341 2341 2346", "ABCPK1234F", "riya.s@okaxis"]:
                    assert s not in mj["masked_text"]
                meta_str = json.dumps(mj["entities_metadata"])
                for s in raw_secrets:
                    assert s not in meta_str

                if mode == "partial_masking":
                    assert "********2346" in mj["masked_text"]
                    assert "******234F" in mj["masked_text"]
                    assert "r***@okaxis" in mj["masked_text"]
                    assert mj["review_required"] is True
                elif mode == "complete_redaction":
                    assert "[REDACTED]" in mj["masked_text"]
                else:
                    assert "[AADHAAR]" in mj["masked_text"]
                    assert "[PAN]" in mj["masked_text"]
                    assert "[UPI_ID]" in mj["masked_text"]

            # 3. Selective categories + include_indian_pii=False + reviewed_spans
            sel = client.post(
                "/api/v1/pii/mask",
                json={
                    "text": fictional_text,
                    "mode": "entity_replacement",
                    "categories": ["EMAIL", "ID_NUMBER"],
                    "include_indian_pii": False,
                    "reviewed_spans": [
                        {
                            "action": "add",
                            "label": "ID_NUMBER",
                            "start": fictional_text.index("ORDER-7788"),
                            "end": fictional_text.index("ORDER-7788") + len("ORDER-7788"),
                        }
                    ],
                },
            )
            assert sel.status_code == 200
            sj = sel.json()
            assert "[EMAIL]" in sj["masked_text"]
            assert "[ID_NUMBER]" in sj["masked_text"]
            assert "Riya Sharma" in sj["masked_text"]
            assert "9822011223" in sj["masked_text"]
            # With include_indian_pii=False + subtype rules off, Aadhaar & PAN rules are disabled
            assert "2341 2341 2346" in sj["masked_text"]
            assert "ABCPK1234F" in sj["masked_text"]
            assert sj["supplemental_indian_pii_counts"] == {"AADHAAR": 0, "PAN": 0, "UPI_ID": 0}

            # 4. Invalid reviewed_spans -> HTTP 400 without leaking input text
            bad_rev = client.post(
                "/api/v1/pii/mask",
                json={
                    "text": fictional_text,
                    "reviewed_spans": [{"action": "add", "label": "EMAIL", "start": 10, "end": 5000}],
                },
            )
            assert bad_rev.status_code == 400
            assert bad_rev.json()["error_code"] == "INVALID_REVIEWED_SPANS"

    logs = " ".join(rec.getMessage() for rec in caplog.records)
    for s in raw_secrets:
        assert s not in logs


def test_unified_document_process_pdf_ocr_image_and_unknown_handling() -> None:
    """Verify /documents/process handles native PDF, OCR image, Unknown docs, and temp cleanup."""
    before_temps = _docusafe_temp_files()
    app = create_app(Settings(allow_legacy_dev_sessions=True))

    invoice_pii = (
        "INVOICE #INV-2026-8844\n"
        "Vendor: Northwind Logistics LLC\n"
        "Bill To: Riya Sharma\n"
        "Email: riya.sharma@example.com\n"
        "Aadhaar: 2341 2341 2346\n"
        "PAN: ABCPK1234F\n"
        "Subtotal: $420.00  Tax: $30.00  Total Amount Due: $450.00 Net 30."
    )
    unknown_with_pii = (
        "zzzzqxwv randomunseenboilerplate xyzzy alpha beta\n"
        "Contact: ananya.k@example.org  UPI: ananya.k@okicici"
    )

    with TestClient(app) as client:
        v2_bundle = load_verified_predictor(MODELS_DIR / "v2")
        # 1. Native PDF -> Stage 1 parity on cleaned text + Stage 2 masks raw uncleaned entities cleanly
        pdf_res = client.post(
            "/api/v1/documents/process",
            files={"file": ("invoice_pii.pdf", _make_digital_pdf_bytes(invoice_pii), "application/pdf")},
            data={"mode": "entity_replacement"},
        )
        assert pdf_res.status_code == 200
        assert pdf_res.headers.get("cache-control") == "no-store"
        pj = pdf_res.json()
        assert pj["extraction_method"] == "native_pdf"
        assert pj["page_count"] == 1
        assert pj["classification"]["model_version"] == "v2"
        assert pj["classification"]["predicted_label"] in set(DOCUMENT_CLASSES) | {UNKNOWN_CLASS}
        assert pj["classification"]["candidate_known_class"] in DOCUMENT_CLASSES
        direct_s1 = predict_documents(v2_bundle, [clean_and_mask_text(f"Page 1\n{invoice_pii}")])[0]
        assert pj["classification"]["predicted_label"] == direct_s1["final_label"]
        assert pj["pii_masking"]["mode"] == "entity_replacement"
        assert "riya.sharma@example.com" not in pj["pii_masking"]["masked_text"]
        assert "2341 2341 2346" not in pj["pii_masking"]["masked_text"]
        assert "ABCPK1234F" not in pj["pii_masking"]["masked_text"]
        assert "[AADHAAR]" in pj["pii_masking"]["masked_text"]
        assert "[PAN]" in pj["pii_masking"]["masked_text"]
        assert pj["text_redaction_only"] is True
        assert pj["production_approved"] is False

        # 2. Scanned PNG image (OCR) -> Stage 1 classify + Stage 2 partial_masking
        ocr_img = _make_raster_image_bytes(
            "GROCERY STORE RECEIPT\n"
            "Email: meera.rao@example.com\n"
            "PAN: ABCPK1234F\n"
            "SUBTOTAL 40.00 TOTAL PAID 44.00\nTHANK YOU"
        )
        img_res = client.post(
            "/api/v1/documents/process",
            files={"file": ("receipt_pii.png", ocr_img, "image/png")},
            data={"mode": "partial_masking"},
        )
        assert img_res.status_code == 200
        ij = img_res.json()
        assert ij["extraction_method"] == "ocr_image"
        assert ij["page_count"] == 1
        assert ij["pii_masking"]["mode"] == "partial_masking"
        assert ij["pii_masking"]["review_required"] is True
        assert "meera.rao@example.com" not in ij["pii_masking"]["masked_text"]
        assert "ABCPK1234F" not in ij["pii_masking"]["masked_text"]

        # 3. Unknown Stage 1 document must STILL run Stage 2 PII masking!
        unk_res = client.post(
            "/api/v1/documents/process",
            files={"file": ("odd_doc.pdf", _make_digital_pdf_bytes(unknown_with_pii), "application/pdf")},
            data={"mode": "complete_redaction"},
        )
        assert unk_res.status_code == 200
        uj = unk_res.json()
        assert uj["classification"]["predicted_label"] == UNKNOWN_CLASS
        assert uj["classification"]["accepted"] is False
        assert "ananya.k@example.org" not in uj["pii_masking"]["masked_text"]
        assert "ananya.k@okicici" not in uj["pii_masking"]["masked_text"]
        assert "[REDACTED]" in uj["pii_masking"]["masked_text"]

    assert _docusafe_temp_files() == before_temps


def test_validation_errors_stage2_failure_isolation_and_stage1_preservation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify input validation limits, mid-request failure handling, and Stage 1 isolation when Stage 2 fails."""
    # A. Validation limits on PII & unified upload endpoints
    tight = Settings(max_file_size_bytes=20_000, max_extracted_text_chars=500, allow_legacy_dev_sessions=True)
    app = create_app(tight)
    with TestClient(app) as client:
        assert client.post("/api/v1/pii/detect", json={"text": "   "}).json()["error_code"] == "EMPTY_TEXT"
        assert client.post("/api/v1/pii/mask", json={"text": "A" * 600}).status_code == 413
        assert client.post("/api/v1/pii/mask", json={"text": "Hi there", "mode": "bad"}).status_code == 422
        assert (
            client.post("/api/v1/pii/detect", json={"text": "Hi there", "categories": ["NOPE"]}).status_code
            == 400
        )

        # Empty PDF / unsupported ZIP / empty extracted white image
        assert (
            client.post("/api/v1/documents/process", files={"file": ("e.pdf", b"", "application/pdf")}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/documents/process",
                files={"file": ("a.zip", b"PK\x03\x04dummy", "application/zip")},
            ).status_code
            == 415
        )
        big_pdf = b"%PDF-1.4\n" + os.urandom(25_000)
        assert (
            client.post(
                "/api/v1/documents/process",
                files={"file": ("big.pdf", big_pdf, "application/pdf")},
            ).status_code
            == 413
        )
        blank_img = _make_raster_image_bytes("")
        r_blank = client.post(
            "/api/v1/documents/process",
            files={"file": ("blank.png", blank_img, "image/png")},
        )
        assert r_blank.status_code == 400
        assert r_blank.json()["error_code"] == "EMPTY_DOCUMENT_TEXT"

        # Simulated mid-request detection failure returns 503 without returning unmasked text
        def _boom(*args, **kwargs):
            raise RuntimeError("simulated runtime error")

        monkeypatch.setattr("backend.services.pii_service.predict_pii_hybrid", _boom)
        fail_res = client.post("/api/v1/pii/detect", json={"text": "Email: fail@example.com"})
        assert fail_res.status_code == 503
        assert fail_res.json()["error_code"] == "PII_DETECTION_FAILED"
        assert "fail@example.com" not in fail_res.text

    # B. Broken Stage 2 PII model dir MUST return 503 for Stage 2, while Stage 1 stays 200 & functional!
    bad_pii_dir = tmp_path / "missing_pii_weights"
    bad_pii_dir.mkdir(parents=True, exist_ok=True)
    isolated_settings = Settings(pii_model_dir=bad_pii_dir, allow_legacy_dev_sessions=True)
    app_iso = create_app(isolated_settings)
    with TestClient(app_iso) as client_iso:
        s1_ready = client_iso.get("/api/v1/ready")
        assert s1_ready.status_code == 200
        assert s1_ready.json()["active_model_version"] == "v2"

        s1_cls = client_iso.post(
            "/api/v1/classify/text",
            json={"text": "INVOICE #100 Vendor Acme Corp Subtotal $100 Total Due $110 Net 30."},
        )
        assert s1_cls.status_code == 200

        s2_ready = client_iso.get("/api/v1/pii/ready")
        assert s2_ready.status_code == 503
        assert s2_ready.json()["ready"] is False

        assert client_iso.post("/api/v1/pii/detect", json={"text": "Email: a@example.com"}).status_code == 503
        assert client_iso.post("/api/v1/pii/mask", json={"text": "Email: a@example.com"}).status_code == 503


@pytest.mark.anyio
async def test_concurrent_pii_requests_and_timeout_reaper_capacity_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify timeouts/cancellations keep PII semaphore locked until worker finishes, then recover cleanly."""
    sem = asyncio.Semaphore(1)
    workers: set[asyncio.Task] = set()
    cfg = Settings(max_processing_seconds=0.15, pii_acquire_timeout_seconds=0.05)

    worker_started = threading.Event()
    allow_worker_exit = threading.Event()

    def _slow_sync() -> str:
        worker_started.set()
        allow_worker_exit.wait(timeout=5.0)
        return "done"

    with pytest.raises(ProcessingTimeoutError):
        await run_pii_bounded(
            _slow_sync,
            settings=cfg,
            pii_semaphore=sem,
            active_workers=workers,
        )

    assert worker_started.is_set()
    # Underlying slow worker is still running -> semaphore MUST still be locked -> 429 CapacityExceededError
    assert sem.locked() is True
    with pytest.raises(CapacityExceededError):
        await run_pii_bounded(
            lambda: "fast",
            settings=cfg,
            pii_semaphore=sem,
            active_workers=workers,
        )

    # Release slow worker and let reaper complete cleanup -> capacity recovers cleanly!
    allow_worker_exit.set()
    if workers:
        await asyncio.gather(*list(workers), return_exceptions=True)

    assert sem.locked() is False
    recovered = await run_pii_bounded(
        lambda: "ok_after_recovery",
        settings=cfg,
        pii_semaphore=sem,
        active_workers=workers,
    )
    assert recovered == "ok_after_recovery"

    # Also verify concurrent async ASGI HTTP requests reuse model safely without crashing
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            res_a, res_b = await asyncio.gather(
                ac.post("/api/v1/pii/mask", json={"text": "Email: one@example.com"}),
                ac.post("/api/v1/pii/detect", json={"text": "Email: two@example.com"}),
            )
            assert res_a.status_code == 200
            assert res_b.status_code == 200
            assert "[EMAIL]" in res_a.json()["masked_text"]
