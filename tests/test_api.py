"""API, document extraction, model integrity, and security tests for Phase 1.6 FastAPI backend."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import shutil
import tempfile
import uuid
from pathlib import Path

import httpx
import pymupdf
import pytest
import pytesseract
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.main import create_app
from ml.config import DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS
from ml.preprocess import clean_and_mask_text
from ml.rejection import load_verified_predictor, predict_documents


def _make_digital_pdf_bytes(text: str, pages: int = 1, encrypt: bool = False) -> bytes:
    doc = pymupdf.open()
    for p in range(pages):
        page = doc.new_page()
        page.insert_text((60, 72), f"Page {p + 1}\n{text}")
    if encrypt:
        buf = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner_secret",
            user_pw="user_secret",
        )
    else:
        buf = doc.tobytes()
    doc.close()
    return buf


def _make_scanned_pdf_bytes(text: str) -> bytes:
    img = _make_raster_image_bytes(text, fmt="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=300)
    page.insert_image(pymupdf.Rect(0, 0, 800, 300), stream=img)
    buf = doc.tobytes()
    doc.close()
    return buf


def _make_raster_image_bytes(
    text: str,
    fmt: str = "PNG",
    size: tuple[int, int] = (900, 300),
) -> bytes:
    img = Image.new("RGB", size, color="white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in text.splitlines():
        draw.text((30, y), line, fill="black")
        y += 30
    out = io.BytesIO()
    img.save(out, format=fmt)
    return out.getvalue()


def _make_multipage_tiff_bytes(pages_text: list[str]) -> bytes:
    frames = []
    for txt in pages_text:
        img = Image.new("RGB", (900, 260), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((30, 60), txt, fill="black")
        frames.append(img)
    out = io.BytesIO()
    frames[0].save(out, format="TIFF", save_all=True, append_images=frames[1:])
    return out.getvalue()


def _docusafe_temp_files() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob("docusafe_*")}


def test_health_ready_model_info_and_openapi_routes() -> None:
    """Verify startup loading once, health/ready/model info payloads, CORS, and OpenAPI routes."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        svc_first = app.state.model_service
        assert svc_first.is_ready is True
        assert svc_first.model_loaded is True
        assert svc_first.integrity_verified is True

        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok" and h.json()["running"] is True

        r = client.get("/api/v1/ready")
        assert r.status_code == 200
        rj = r.json()
        assert rj["ready"] is True and rj["active_model_version"] == "v2"

        # Confirm model service stays the same singleton across requests
        assert client.app.state.model_service is svc_first  # type: ignore[attr-defined]

        info = client.get("/api/v1/model/info")
        assert info.status_code == 200
        ij = info.json()
        assert ij["active_model_version"] == "v2"
        assert ij["supported_document_classes"] == list(DOCUMENT_CLASSES)
        assert ij["unknown_outcome_label"] == UNKNOWN_CLASS
        assert ij["fresh_independent_evaluation_available"] is False
        assert "max_prob_threshold" in ij["rejection_thresholds"]
        raw_info = json.dumps(ij)
        assert "Users\\" not in raw_info and "E:/" not in raw_info and "E:\\" not in raw_info

        # CORS check (explicit origin allowed, no wildcard credentials)
        cors_resp = client.options(
            "/api/v1/health",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
        )
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert cors_resp.headers.get("access-control-allow-credentials") != "true"

        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_model_startup_failure_modes_without_v1_fallback(tmp_path: Path) -> None:
    """Verify missing, tampered, or V1-mismatch artifacts yield HTTP 503 without falling back to V1."""
    # 1. Missing artifacts directory
    missing_dir = tmp_path / "empty_models"
    missing_dir.mkdir()
    app_missing = create_app(Settings(models_dir=missing_dir, allow_legacy_dev_sessions=True))
    with TestClient(app_missing) as client:
        assert client.get("/api/v1/health").status_code == 200
        r = client.get("/api/v1/ready")
        assert r.status_code == 503
        assert r.json()["ready"] is False
        assert client.get("/api/v1/model/info").status_code == 503
        txt_r = client.post("/api/v1/classify/text", json={"text": "Invoice Total $100 Net 30"})
        assert txt_r.status_code == 503
        assert txt_r.json()["error_code"] == "MODEL_NOT_READY"

    # 2. Tampered rejection_config hash (even if V1 files exist alongside!)
    copied_models = tmp_path / "models_copy"
    copied_models.mkdir()
    shutil.copy2(MODELS_DIR / "active_model.json", copied_models / "active_model.json")
    v2_copy = copied_models / "v2"
    v2_copy.mkdir()
    for fname in (
        "logistic_regression_ts_pipeline.joblib",
        "similarity_index.joblib",
        "rejection_config.json",
    ):
        shutil.copy2(MODELS_DIR / "v2" / fname, v2_copy / fname)

    cfg_data = json.loads((v2_copy / "rejection_config.json").read_text(encoding="utf-8"))
    cfg_data["max_prob_threshold"] = 0.99
    (v2_copy / "rejection_config.json").write_text(json.dumps(cfg_data), encoding="utf-8")

    # Point active_model.json to relative temp dir? No, copy into isolated root or set active_model_version=v1 check
    manifest = json.loads((copied_models / "active_model.json").read_text(encoding="utf-8"))
    manifest["artifact_dir"] = f"{copied_models.name}/v2"
    (copied_models / "active_model.json").write_text(json.dumps(manifest), encoding="utf-8")

    app_tampered = create_app(Settings(models_dir=copied_models))
    with TestClient(app_tampered) as client:
        r = client.get("/api/v1/ready")
        assert r.status_code == 503
        assert r.json()["model_integrity_verified"] is False

    # 3. Active manifest pointing to v1 when v2 is expected -> fails readiness (no silent fallback)
    manifest["active_model_version"] = "v1"
    (copied_models / "active_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    app_v1_mismatch = create_app(Settings(models_dir=copied_models, expected_active_version="v2"))
    with TestClient(app_v1_mismatch) as client:
        r = client.get("/api/v1/ready")
        assert r.status_code == 503


def test_supported_document_formats_and_temp_cleanup() -> None:
    """Verify digital PDF, scanned PDF, PNG, JPG, and multi-page TIFF uploads + temp file cleanup."""
    before_temps = _docusafe_temp_files()
    app = create_app(Settings(allow_legacy_dev_sessions=True))

    invoice_text = (
        "INVOICE #INV-2026-4412\nVendor: Northwind Logistics LLC\n"
        "Subtotal: $420.00\nVAT Tax: $30.00\nTotal Amount Due: $450.00 Net 30."
    )
    letter_text = (
        "Dear Sir or Madam,\n"
        "Securities and Exchange Commission Division of Corporation Finance.\n"
        "Please find enclosed our formal response regarding your comment letter."
    )

    with TestClient(app) as client:
        # 1. Digital PDF
        pdf_res = client.post(
            "/api/v1/classify",
            files={"file": ("../evil_path/invoice_sample.pdf", _make_digital_pdf_bytes(invoice_text, pages=2), "application/pdf")},
        )
        assert pdf_res.status_code == 200
        pj = pdf_res.json()
        assert pj["status"] == "success"
        assert pj["filename"] == "invoice_sample.pdf"
        assert pj["extraction_method"] == "native_pdf"
        assert pj["page_count"] == 2
        assert pj["predicted_label"] in set(DOCUMENT_CLASSES) | {UNKNOWN_CLASS}
        assert pj["candidate_known_class"] in DOCUMENT_CLASSES
        assert 0.0 <= pj["confidence"] <= 1.0
        assert pj["model_version"] == "v2"
        assert "text" not in pj and "raw_text" not in pj

        # 2. Scanned PDF (image inside PDF -> OCR)
        spdf_res = client.post(
            "/api/v1/classify",
            files={"file": ("scanned_letter.pdf", _make_scanned_pdf_bytes(letter_text), "application/pdf")},
        )
        assert spdf_res.status_code == 200
        assert spdf_res.json()["extraction_method"] == "ocr_pdf"
        assert spdf_res.json()["page_count"] == 1

        # 3. PNG & JPEG
        for fname, fmt in (("receipt_scan.png", "PNG"), ("receipt_photo.jpg", "JPEG")):
            img_bytes = _make_raster_image_bytes(
                "GROCERY STORE RECEIPT\nCASHIER 04\nSUBTOTAL 24.00\nTOTAL PAID 26.50\nTHANK YOU",
                fmt=fmt,
            )
            ir = client.post("/api/v1/classify", files={"file": (fname, img_bytes, f"image/{fmt.lower()}")})
            assert ir.status_code == 200
            assert ir.json()["extraction_method"] == "ocr_image"
            assert ir.json()["page_count"] == 1

        # 4. Multi-page TIFF
        tiff_bytes = _make_multipage_tiff_bytes([
            "RESUME SUMMARY\nSenior Software Engineer Python Experience",
            "EDUCATION\nBachelor of Science Computer Science Skills Projects",
        ])
        tr = client.post(
            "/api/v1/classify",
            files={"file": ("resume_scan.tiff", tiff_bytes, "image/tiff")},
        )
        assert tr.status_code == 200
        assert tr.json()["extraction_method"] == "ocr_tiff"
        assert tr.json()["page_count"] == 2

    after_temps = _docusafe_temp_files()
    assert after_temps == before_temps


def test_text_classification_consistency_unknown_and_privacy_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify raw text endpoint matches direct V2 predict_documents(), handles Unknown, and logs no PII."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    v2_bundle = load_verified_predictor(MODELS_DIR / "v2")
    secret_str = "CONFIDENTIAL_TAX_ID_776655 john.private@hidden.example"
    raw_doc = (
        f"OFFICIAL RECEIPT MERCHANT STORE\nContact: {secret_str}\n"
        "Subtotal: $18.00  Tax: $1.50  Total Paid Cash: $19.50  Thank you!"
    )

    with TestClient(app) as client:
        with caplog.at_level(logging.INFO, logger="docusafe"):
            api_resp = client.post("/api/v1/classify/text", json={"text": raw_doc})
            assert api_resp.status_code == 200
            aj = api_resp.json()

            # Direct V2 inference with identical clean_and_mask_text must match exactly
            direct_pred = predict_documents(v2_bundle, [clean_and_mask_text(raw_doc)])[0]
            assert aj["predicted_label"] == direct_pred["final_label"]
            assert aj["candidate_known_class"] == direct_pred["candidate_known_class"]
            assert aj["confidence"] == pytest.approx(direct_pred["estimated_confidence"], abs=1e-6)
            assert aj["probability_margin"] == pytest.approx(direct_pred["probability_margin"], abs=1e-6)
            assert aj["accepted"] == direct_pred["accepted"]
            assert aj["manual_review_recommended"] == direct_pred["manual_review_recommended"]

            # Empty / insufficient / zero-feature / OOD inputs -> HTTP 200 with Unknown outcome
            empty_res = client.post("/api/v1/classify/text", json={"text": "   "})
            assert empty_res.status_code == 200
            assert empty_res.json()["predicted_label"] == UNKNOWN_CLASS
            assert empty_res.json()["review_status"] == "Unknown or unsupported document"
            assert empty_res.json()["rejection_reasons"] == ["empty_text"]
            assert empty_res.json()["confidence"] is None

            zf_res = client.post(
                "/api/v1/classify/text",
                json={"text": "zzzzqxwv nonvocabtokenalpha randomstringbeta unknowntokengamma"},
            )
            assert zf_res.status_code == 200
            assert zf_res.json()["predicted_label"] == UNKNOWN_CLASS
            assert "no_usable_tfidf_features" in zf_res.json()["rejection_reasons"]

    logs = " ".join(rec.getMessage() for rec in caplog.records)
    assert secret_str not in logs
    assert "CONFIDENTIAL_TAX_ID_776655" not in logs
    assert "john.private@hidden.example" not in logs


def test_upload_validation_limits_errors_and_batch_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HTTP 400/413/415/422/504 error codes, mixed batch resilience, and cleanup."""
    before_temps = _docusafe_temp_files()
    tight_settings = Settings(
        max_file_size_bytes=50_000,
        max_batch_files=3,
        max_batch_size_bytes=80_000,
        max_document_pages=2,
        max_image_pixels=200_000,
        allow_legacy_dev_sessions=True,
    )
    app = create_app(tight_settings)

    with TestClient(app) as client:
        # 1. Empty upload -> 400
        r_empty = client.post("/api/v1/classify", files={"file": ("empty.pdf", b"", "application/pdf")})
        assert r_empty.status_code == 400
        assert r_empty.json()["error_code"] == "EMPTY_FILE"
        assert "request_id" in r_empty.json()

        # 2. Unsupported ZIP & EXE -> 415
        r_zip = client.post("/api/v1/classify", files={"file": ("bundle.zip", b"PK\x03\x04dummy", "application/zip")})
        assert r_zip.status_code == 415
        r_txt = client.post("/api/v1/classify", files={"file": ("notes.txt", b"hello world text", "text/plain")})
        assert r_txt.status_code == 415

        # 3. Extension vs magic-byte mismatch -> 400
        png_bytes = _make_raster_image_bytes("Invoice Total 100", fmt="PNG", size=(300, 120))
        r_mis = client.post("/api/v1/classify", files={"file": ("spoofed.pdf", png_bytes, "application/pdf")})
        assert r_mis.status_code == 400
        assert r_mis.json()["error_code"] == "FILE_EXTENSION_CONTENT_MISMATCH"

        # 4. Corrupt PDF -> 400
        r_cor = client.post("/api/v1/classify", files={"file": ("bad.pdf", b"%PDF-1.4 corrupt garbage", "application/pdf")})
        assert r_cor.status_code == 400
        assert r_cor.json()["error_code"] == "CORRUPT_OR_UNREADABLE_PDF"

        # 5. Encrypted PDF -> 400
        enc_pdf = _make_digital_pdf_bytes("Secret Invoice Total $500", encrypt=True)
        r_enc = client.post("/api/v1/classify", files={"file": ("locked.pdf", enc_pdf, "application/pdf")})
        assert r_enc.status_code == 400
        assert r_enc.json()["error_code"] == "ENCRYPTED_PDF_NOT_SUPPORTED"

        # 6. Oversized upload -> 413 (non-compressible bytes after valid %PDF header)
        import os as _os
        big_pdf = b"%PDF-1.4\n" + _os.urandom(55_000)
        assert len(big_pdf) > 50_000
        r_big = client.post("/api/v1/classify", files={"file": ("huge.pdf", big_pdf, "application/pdf")})
        assert r_big.status_code == 413
        assert r_big.json()["error_code"] == "FILE_SIZE_LIMIT_EXCEEDED"

        # 7. Excessive pages -> 400
        pdf_3p = _make_digital_pdf_bytes("Invoice Tax Net 30 Total Due $100", pages=3)
        r_pages = client.post("/api/v1/classify", files={"file": ("three_pages.pdf", pdf_3p, "application/pdf")})
        assert r_pages.status_code == 400
        assert r_pages.json()["error_code"] == "EXCESSIVE_PAGE_COUNT"

        # 8. Excessive image pixels -> 400 (600x500 = 300,000 > 200,000)
        huge_img = _make_raster_image_bytes("Receipt", fmt="PNG", size=(600, 500))
        r_px = client.post("/api/v1/classify", files={"file": ("big_img.png", huge_img, "image/png")})
        assert r_px.status_code == 400
        assert r_px.json()["error_code"] == "EXCESSIVE_IMAGE_PIXELS"

        # 9. Batch with mixed valid PDF + corrupted PDF -> partial_failure, valid sibling succeeds!
        valid_pdf = _make_digital_pdf_bytes("INVOICE #888 Vendor Subtotal $200 Net 30 Amount Due", pages=1)
        b_res = client.post(
            "/api/v1/classify/batch",
            files=[
                ("files", ("good.pdf", valid_pdf, "application/pdf")),
                ("files", ("bad.pdf", b"%PDF-1.4 broken", "application/pdf")),
            ],
        )
        assert b_res.status_code == 200
        bj = b_res.json()
        assert bj["status"] == "partial_failure"
        assert bj["total_documents"] == 2
        assert bj["successfully_processed_count"] == 1
        assert bj["failed_count"] == 1
        assert bj["accepted_count"] + bj["unknown_count"] == bj["successfully_processed_count"]
        assert bj["results"][0]["status"] == "success"
        assert bj["results"][1]["status"] == "failed" and bj["results"][1]["error_code"] == "CORRUPT_OR_UNREADABLE_PDF"

        # 10. Batch count limit exceeded -> 413
        b_over = client.post(
            "/api/v1/classify/batch",
            files=[("files", (f"f{i}.pdf", valid_pdf, "application/pdf")) for i in range(4)],
        )
        assert b_over.status_code == 413
        assert b_over.json()["error_code"] == "BATCH_COUNT_LIMIT_EXCEEDED"

        # 11. Request schema validation (422) on text endpoint
        r_422 = client.post("/api/v1/classify/text", json={})
        assert r_422.status_code == 422
        assert r_422.json()["error_code"] == "REQUEST_VALIDATION_ERROR"

        # 12. Simulated OCR timeout -> 504 & TesseractError -> 400
        def _raise_timeout(*args, **kwargs):
            raise RuntimeError("Tesseract process timeout")

        monkeypatch.setattr("backend.services.document_service._run_tesseract", _raise_timeout)
        r_504 = client.post("/api/v1/classify", files={"file": ("small.png", png_bytes, "image/png")})
        assert r_504.status_code == 504
        assert r_504.json()["error_code"] == "PROCESSING_TIMEOUT"

        def _raise_tess_err(*args, **kwargs):
            raise pytesseract.TesseractError(1, "ocr failure")

        monkeypatch.setattr("backend.services.document_service._run_tesseract", _raise_tess_err)
        r_ocr_err = client.post("/api/v1/classify", files={"file": ("small.png", png_bytes, "image/png")})
        assert r_ocr_err.status_code == 400
        assert r_ocr_err.json()["error_code"] == "OCR_PROCESSING_FAILED"

    assert _docusafe_temp_files() == before_temps


@pytest.mark.anyio
async def test_concurrent_ocr_capacity_backpressure() -> None:
    """Verify bounded OCR concurrency returns HTTP 429 when semaphore slots are exhausted."""
    cap_settings = Settings(max_concurrent_ocr=1, ocr_acquire_timeout_seconds=0.05, allow_legacy_dev_sessions=True)
    app = create_app(cap_settings)
    pdf_bytes = _make_digital_pdf_bytes("Invoice #100 Total Due $50.00 Net 30", pages=1)

    with TestClient(app):
        # Hold the single OCR semaphore slot across an async ASGI request
        await app.state.ocr_semaphore.acquire()
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                resp = await ac.post(
                    "/api/v1/classify",
                    files={"file": ("busy.pdf", pdf_bytes, "application/pdf")},
                )
            assert resp.status_code == 429
            assert resp.json()["error_code"] == "PROCESSING_CAPACITY_EXCEEDED"
        finally:
            app.state.ocr_semaphore.release()
