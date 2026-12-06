"""Tests for Phase 1.7.4 API hardening: V3 integration, ASGI pre-parser body limits, and OCR worker cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.main import create_app
from backend.services.document_service import _run_tesseract_cancellable
from backend.utils.exceptions import ProcessingTimeoutError
from ml.config import MODELS_DIR
from ml.manage_active_model import switch_active_model
from ml.preprocess import clean_and_mask_text
from ml.predict_v3 import load_verified_v3_predictor, predict_v3


def _make_png_bytes(text: str = "INVOICE TOTAL $100 NET 30") -> bytes:
    img = Image.new("RGB", (500, 180), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill="black")
    from io import BytesIO

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_v3_manifest_api_parity_and_integrity_checks(tmp_path: Path) -> None:
    """Verify FastAPI loads verified V3 via manifest, rejects missing/tampered files with 503, and matches predict_v3."""
    iso_models = tmp_path / "models"
    shutil.copytree(MODELS_DIR / "v2", iso_models / "v2")
    shutil.copytree(MODELS_DIR / "v3", iso_models / "v3")
    shutil.copy2(MODELS_DIR / "active_model.json", iso_models / "active_model.json")
    (iso_models / "final_evaluation").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        MODELS_DIR / "final_evaluation" / "fresh_evaluation_results.json",
        iso_models / "final_evaluation" / "fresh_evaluation_results.json",
    )
    switch_active_model("v3", models_dir=iso_models)

    v3_settings = Settings(models_dir=iso_models, expected_active_version="v3")
    app = create_app(v3_settings)
    v3_bundle = load_verified_v3_predictor(iso_models / "v3")
    raw_doc = (
        "INVOICE #88412\nVendor: Pacific Office Supplies\nSubtotal: $400.00\n"
        "Tax: $32.00\nTotal Due: $432.00\nPayment Terms: Net 30"
    )

    with TestClient(app) as client:
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        assert ready.json()["active_model_version"] == "v3"

        info = client.get("/api/v1/model/info")
        assert info.status_code == 200
        assert info.json()["active_model_version"] == "v3"
        assert info.json()["fresh_independent_evaluation_available"] is True

        resp = client.post("/api/v1/classify/text", json={"text": raw_doc})
        assert resp.status_code == 200
        rj = resp.json()
        direct = predict_v3(v3_bundle, clean_and_mask_text(raw_doc))
        assert rj["model_version"] == "v3"
        assert rj["predicted_label"] == direct["predicted_label"]
        assert rj["candidate_known_class"] == direct["candidate_known_class"]
        assert rj["confidence"] == pytest.approx(direct["calibrated_confidence"], abs=1e-6)
        assert rj["accepted"] == direct["accepted"]

    # Missing similarity index -> 503
    sim_name = v3_bundle["config"].similarity_reference_artifact
    (iso_models / "v3" / sim_name).unlink()
    with TestClient(create_app(v3_settings)) as client:
        r_bad = client.get("/api/v1/ready")
        assert r_bad.status_code == 503
        assert r_bad.json()["model_integrity_verified"] is False


@pytest.mark.anyio
async def test_pre_parser_asgi_body_limits_and_multipart_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Content-Length, invalid headers, chunked unknown length, JSON cap, and multipart bomb bounds."""
    tight_settings = Settings(
        max_file_size_bytes=5_000,
        max_multipart_overhead_bytes=512,  # single ASGI cap = 5,512
        max_batch_files=2,
        max_batch_size_bytes=12_000,
        max_batch_multipart_overhead_bytes=512,  # batch ASGI cap = 12,512
        max_text_request_bytes=1_024,  # text ASGI cap = 1,024
    )
    app = create_app(tight_settings)

    # Track whether route multipart parser or service is ever entered on pre-parser rejection
    entered_route = False

    async def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal entered_route
        entered_route = True
        raise AssertionError("Endpoint handler must not be called when ASGI limit triggers.")

    with TestClient(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # 1. Oversized Content-Length rejected immediately before reading body
            monkeypatch.setattr(
                "backend.services.classification_service.classify_uploaded_document",
                _fail_if_called,
            )
            r_cl = await ac.post(
                "/api/v1/classify",
                headers={"Content-Length": "99999999", "Content-Type": "multipart/form-data; boundary=abc"},
                content=b"",
            )
            assert r_cl.status_code == 413
            assert r_cl.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"
            assert "X-Request-ID" in r_cl.headers
            assert entered_route is False

            # 2. Invalid Content-Length rejected 400
            r_bad_cl = await ac.post(
                "/api/v1/classify",
                headers={"Content-Length": "-5", "Content-Type": "multipart/form-data; boundary=abc"},
                content=b"",
            )
            assert r_bad_cl.status_code == 400
            assert r_bad_cl.json()["error_code"] == "INVALID_CONTENT_LENGTH"

            # 3. Streaming body WITHOUT Content-Length (chunked-style generator) cut off mid-stream at ASGI layer
            boundary = "----docusafetestboundary"
            payload_chunk = b"X" * 2048

            async def _gen_oversized_single():
                yield f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.pdf\"\r\nContent-Type: application/pdf\r\n\r\n%PDF-1.4\n".encode()
                for _ in range(5):  # > 10 KB total without Content-Length header
                    yield payload_chunk
                yield f"\r\n--{boundary}--\r\n".encode()

            r_stream = await ac.post(
                "/api/v1/classify",
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                content=_gen_oversized_single(),
            )
            assert r_stream.status_code == 413
            assert r_stream.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"
            assert entered_route is False

            # 4. Batch streaming body without Content-Length exceeding batch ASGI cap -> 413
            async def _gen_oversized_batch():
                yield f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"b.pdf\"\r\n\r\n%PDF-1.4\n".encode()
                for _ in range(8):  # > 16 KB > 12,512 limit
                    yield payload_chunk
                yield f"\r\n--{boundary}--\r\n".encode()

            r_bstream = await ac.post(
                "/api/v1/classify/batch",
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                content=_gen_oversized_batch(),
            )
            assert r_bstream.status_code == 413
            assert r_bstream.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"

            # 5. Oversized JSON payload on /classify/text -> 413 before JSON decoding
            huge_json = json.dumps({"text": "invoice total " * 120}).encode("utf-8")
            assert len(huge_json) > 1_024
            r_text_big = await ac.post(
                "/api/v1/classify/text",
                headers={"Content-Type": "application/json"},
                content=huge_json,
            )
            assert r_text_big.status_code == 413
            assert r_text_big.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"

            # 6. Excessive multipart form fields (< byte limit) rejected by bounded MultiPartParser
            body_fields = "".join(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"f{i}\"\r\n\r\nv\r\n"
                for i in range(25)
            ) + f"--{boundary}--\r\n"
            r_fields = await ac.post(
                "/api/v1/classify",
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                content=body_fields.encode("utf-8"),
            )
            assert r_fields.status_code == 413
            assert r_fields.json()["error_code"] == "MULTIPART_LIMIT_EXCEEDED"


@pytest.mark.anyio
async def test_ocr_timeout_holds_semaphore_and_cleans_up_after_worker_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify slow/uncooperative OCR worker cannot release semaphore or delete active temp file prematurely."""
    settings = Settings(
        max_processing_seconds=0.2,
        max_concurrent_ocr=1,
        ocr_acquire_timeout_seconds=0.05,
    )
    app = create_app(settings)
    png_bytes = _make_png_bytes()

    worker_started = threading.Event()
    worker_finished = threading.Event()

    def _slow_uncooperative_ocr(*args: Any, **kwargs: Any) -> str:
        worker_started.set()
        time.sleep(1.3)
        worker_finished.set()
        return "Invoice Total $100"

    monkeypatch.setattr("backend.services.document_service._run_tesseract", _slow_uncooperative_ocr)

    def _temps() -> set[str]:
        tdir = Path(tempfile.gettempdir())
        return {p.name for p in tdir.glob("docusafe_*")}

    before_temps = _temps()

    with TestClient(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            r1 = await ac.post(
                "/api/v1/classify",
                files={"file": ("slow.png", png_bytes, "image/png")},
            )
            assert r1.status_code == 504
            assert r1.json()["error_code"] == "PROCESSING_TIMEOUT"
            assert worker_started.is_set()

            # While worker is still running, semaphore MUST stay locked & 2nd request MUST get 429!
            if not worker_finished.is_set():
                assert app.state.ocr_semaphore.locked() is True
                r2 = await ac.post(
                    "/api/v1/classify",
                    files={"file": ("concurrent.png", png_bytes, "image/png")},
                )
                assert r2.status_code == 429
                assert r2.json()["error_code"] == "PROCESSING_CAPACITY_EXCEEDED"

            # Wait for worker + background reaper task to finish cleanly
            for _ in range(40):
                if worker_finished.is_set() and not app.state.active_workers:
                    break
                await asyncio.sleep(0.05)

            assert worker_finished.is_set()
            assert app.state.ocr_semaphore.locked() is False
            assert _temps() == before_temps


def test_real_ocr_subprocess_killed_on_cancel_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _run_tesseract_cancellable terminates & reaps an actual running OS subprocess immediately."""
    spawned_pids: list[int] = []
    orig_popen = subprocess.Popen

    def _sleep_subprocess(cmd: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        proc = orig_popen([sys.executable, "-c", "import time; time.sleep(15)"], **kwargs)
        spawned_pids.append(proc.pid)
        return proc

    monkeypatch.setattr("backend.services.document_service.subprocess.Popen", _sleep_subprocess)

    img = Image.new("L", (100, 50), color=255)
    cancel_evt = threading.Event()
    timer = threading.Timer(0.2, cancel_evt.set)
    timer.start()
    t0 = time.perf_counter()
    try:
        with pytest.raises(ProcessingTimeoutError):
            _run_tesseract_cancellable(
                img,
                timeout_sec=10.0,
                cancel_event=cancel_evt,
                settings=Settings(),
            )
    finally:
        timer.cancel()

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Cancelled subprocess took too long to terminate: {elapsed:.2f}s"
    assert len(spawned_pids) == 1
    assert not psutil.pid_exists(spawned_pids[0]), "Cancelled OCR child process stayed alive!"
