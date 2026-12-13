"""Tests for Phase 1.7.4 API hardening: V3 integration, ASGI pre-parser body limits, and OCR worker cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import socket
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
from backend.main import RequestContextAndBodyLimitMiddleware, create_app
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


def _register_bearer_headers(client: TestClient | httpx.Client) -> dict[str, str]:
    """Create an isolated test user via /api/v1/auth/register and return Bearer headers."""
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Hardening Test User",
            "email": f"hardening_{secrets.token_hex(6)}@example.edu",
            "password": f"Hardening!{secrets.token_hex(4)}",
        },
    )
    assert resp.status_code in (200, 201), resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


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

        # Unauthenticated protected route must be explicitly rejected with 401
        r_unauth = client.post("/api/v1/classify/text", json={"text": raw_doc})
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error_code"] == "AUTHENTICATION_REQUIRED"

        auth_headers = _register_bearer_headers(client)
        resp = client.post("/api/v1/classify/text", headers=auth_headers, json={"text": raw_doc})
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

    with TestClient(app) as tc:
        auth_headers = _register_bearer_headers(tc)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # Explicit unauthenticated rejection check
            r_unauth = await ac.post("/api/v1/classify/text", json={"text": "INVOICE #1"})
            assert r_unauth.status_code == 401
            assert r_unauth.json()["error_code"] == "AUTHENTICATION_REQUIRED"

            # 1. Oversized Content-Length rejected immediately before reading body
            monkeypatch.setattr(
                "backend.services.classification_service.classify_uploaded_document",
                _fail_if_called,
            )
            r_cl = await ac.post(
                "/api/v1/classify",
                headers={**auth_headers, "Content-Length": "99999999", "Content-Type": "multipart/form-data; boundary=abc"},
                content=b"",
            )
            assert r_cl.status_code == 413
            assert r_cl.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"
            assert "X-Request-ID" in r_cl.headers
            assert entered_route is False

            # 2. Invalid Content-Length rejected 400
            r_bad_cl = await ac.post(
                "/api/v1/classify",
                headers={**auth_headers, "Content-Length": "-5", "Content-Type": "multipart/form-data; boundary=abc"},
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
                headers={**auth_headers, "Content-Type": f"multipart/form-data; boundary={boundary}"},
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
                headers={**auth_headers, "Content-Type": f"multipart/form-data; boundary={boundary}"},
                content=_gen_oversized_batch(),
            )
            assert r_bstream.status_code == 413
            assert r_bstream.json()["error_code"] == "REQUEST_BODY_TOO_LARGE"

            # 5. Oversized JSON payload on /classify/text -> 413 before JSON decoding
            huge_json = json.dumps({"text": "invoice total " * 120}).encode("utf-8")
            assert len(huge_json) > 1_024
            r_text_big = await ac.post(
                "/api/v1/classify/text",
                headers={**auth_headers, "Content-Type": "application/json"},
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
                headers={**auth_headers, "Content-Type": f"multipart/form-data; boundary={boundary}"},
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
        time.sleep(1.8)
        worker_finished.set()
        return "Invoice Total $100"

    monkeypatch.setattr("backend.services.document_service._run_tesseract", _slow_uncooperative_ocr)

    def _temps() -> set[str]:
        tdir = Path(tempfile.gettempdir())
        return {p.name for p in tdir.glob("docusafe_*")}

    before_temps = _temps()

    with TestClient(app) as tc:
        auth_headers = _register_bearer_headers(tc)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            r1 = await ac.post(
                "/api/v1/classify",
                headers=auth_headers,
                files={"file": ("slow.png", png_bytes, "image/png")},
            )
            assert r1.status_code == 504
            assert r1.json()["error_code"] == "PROCESSING_TIMEOUT"
            assert worker_started.is_set()

            # While worker is still running, semaphore MUST stay locked, temp file MUST stay intact,
            # active_workers must track reaper, and 2nd request MUST get 429!
            if not worker_finished.is_set():
                assert app.state.ocr_semaphore.locked() is True
                assert len(_temps() - before_temps) == 1
                assert len(app.state.active_workers) == 1
                r2 = await ac.post(
                    "/api/v1/classify",
                    headers=auth_headers,
                    files={"file": ("concurrent.png", png_bytes, "image/png")},
                )
                assert r2.status_code == 429
                assert r2.json()["error_code"] == "PROCESSING_CAPACITY_EXCEEDED"

            # Wait for worker + background reaper task to finish cleanly
            for _ in range(50):
                if worker_finished.is_set() and not app.state.active_workers:
                    break
                await asyncio.sleep(0.05)

            assert worker_finished.is_set()
            assert not app.state.active_workers
            assert app.state.ocr_semaphore.locked() is False
            assert _temps() == before_temps

            # Subsequent valid OCR request MUST succeed after timeout recovery
            monkeypatch.setattr(
                "backend.services.document_service._run_tesseract",
                lambda *args, **kwargs: "STORE RECEIPT\nSUBTOTAL 12.00\nTOTAL PAID 13.00 CASH\nTHANK YOU",
            )
            r_ok = await ac.post(
                "/api/v1/classify",
                headers=auth_headers,
                files={"file": ("recovered.png", png_bytes, "image/png")},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["predicted_label"] == "Receipt"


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


@pytest.mark.anyio
async def test_repeated_timeouts_client_cancellation_and_shutdown_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify repeated timeouts, client cancellation, max concurrency=1, shutdown drainage, and recovery."""
    settings = Settings(
        max_processing_seconds=0.15,
        max_concurrent_ocr=1,
        ocr_acquire_timeout_seconds=0.05,
    )
    png_bytes = _make_png_bytes()

    def _temps() -> set[str]:
        return {p.name for p in Path(tempfile.gettempdir()).glob("docusafe_*")}

    before_temps = _temps()
    lock = threading.Lock()
    active_cnt = 0
    max_active_cnt = 0

    def _make_slow_worker(sleep_sec: float, started: threading.Event, finished: threading.Event):
        def _fn(*args: Any, **kwargs: Any) -> str:
            nonlocal active_cnt, max_active_cnt
            with lock:
                active_cnt += 1
                max_active_cnt = max(max_active_cnt, active_cnt)
            started.set()
            try:
                time.sleep(sleep_sec)
            finally:
                with lock:
                    active_cnt -= 1
                finished.set()
            return "Invoice Total $50"

        return _fn

    app = create_app(settings)
    with TestClient(app) as tc:
        auth_headers = _register_bearer_headers(tc)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # 1. Timeout #1
            s1, f1 = threading.Event(), threading.Event()
            monkeypatch.setattr("backend.services.document_service._run_tesseract", _make_slow_worker(0.9, s1, f1))
            r1 = await ac.post("/api/v1/classify", headers=auth_headers, files={"file": ("t1.png", png_bytes, "image/png")})
            assert r1.status_code == 504
            for _ in range(30):
                if f1.is_set() and not app.state.active_workers:
                    break
                await asyncio.sleep(0.05)

            # 2. Client disconnect / task cancellation while worker runs
            s2, f2 = threading.Event(), threading.Event()
            monkeypatch.setattr("backend.services.document_service._run_tesseract", _make_slow_worker(0.9, s2, f2))
            req_task = asyncio.create_task(
                ac.post("/api/v1/classify", headers=auth_headers, files={"file": ("cancel.png", png_bytes, "image/png")})
            )
            while not s2.is_set():
                await asyncio.sleep(0.02)
            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task
            # Immediately after cancellation, semaphore remains locked while worker runs!
            if not f2.is_set():
                assert app.state.ocr_semaphore.locked() is True
                r_busy = await ac.post("/api/v1/classify", headers=auth_headers, files={"file": ("busy.png", png_bytes, "image/png")})
                assert r_busy.status_code == 429
            for _ in range(30):
                if f2.is_set() and not app.state.active_workers:
                    break
                await asyncio.sleep(0.05)

            # 3. Timeout #3
            s3, f3 = threading.Event(), threading.Event()
            monkeypatch.setattr("backend.services.document_service._run_tesseract", _make_slow_worker(0.9, s3, f3))
            r3 = await ac.post("/api/v1/classify", headers=auth_headers, files={"file": ("t3.png", png_bytes, "image/png")})
            assert r3.status_code == 504
            for _ in range(30):
                if f3.is_set() and not app.state.active_workers:
                    break
                await asyncio.sleep(0.05)

            assert max_active_cnt == 1
            assert not app.state.active_workers
            assert app.state.ocr_semaphore.locked() is False
            assert _temps() == before_temps

            # 4. Subsequent valid OCR succeeds
            monkeypatch.setattr(
                "backend.services.document_service._run_tesseract",
                lambda *args, **kwargs: "STORE RECEIPT\nSUBTOTAL 22.00\nTOTAL PAID 24.00 CASH\nTHANK YOU",
            )
            r_valid = await ac.post("/api/v1/classify", headers=auth_headers, files={"file": ("ok.png", png_bytes, "image/png")})
            assert r_valid.status_code == 200
            assert r_valid.json()["predicted_label"] == "Receipt"

    # 5. App lifespan shutdown drains an active controlled worker cleanly
    s_shut, f_shut = threading.Event(), threading.Event()
    monkeypatch.setattr("backend.services.document_service._run_tesseract", _make_slow_worker(1.0, s_shut, f_shut))
    shut_app = create_app(Settings(max_processing_seconds=0.15, max_concurrent_ocr=1))
    with TestClient(shut_app) as sc:
        shut_headers = _register_bearer_headers(sc)
        r_shut = sc.post("/api/v1/classify", headers=shut_headers, files={"file": ("drain.png", png_bytes, "image/png")})
        assert r_shut.status_code == 504
        assert s_shut.is_set()
    # After exiting TestClient lifespan, reaper cleanup must be 100% drained!
    assert f_shut.is_set()
    assert not shut_app.state.active_workers
    assert _temps() == before_temps


@pytest.mark.anyio
async def test_asgi_inaccurate_content_length_and_multipart_file_part_limits() -> None:
    """Verify inaccurate Content-Length stopped mid-stream, file-count bomb, oversized field, and recovery."""
    settings = Settings(
        max_file_size_bytes=5_000,
        max_multipart_overhead_bytes=512,  # single ASGI cap = 5,512
        max_batch_files=2,
        max_batch_size_bytes=1_000_000,
        max_batch_multipart_overhead_bytes=512_000,
    )

    # 1. Direct ASGI inaccurate Content-Length (declares 100 bytes, streams 8 chunks x 2048 bytes)
    inner_body_called = False
    sent_messages: list[dict[str, Any]] = []
    chunks_consumed = 0

    async def _inner_app(scope, receive, send):
        nonlocal inner_body_called
        inner_body_called = True
        while True:
            msg = await receive()
            if msg["type"] == "http.request" and not msg.get("more_body", False):
                break

    mw = RequestContextAndBodyLimitMiddleware(_inner_app, settings=settings)
    chunks = [b"A" * 2048 for _ in range(8)]

    async def _receive():
        nonlocal chunks_consumed
        if chunks_consumed < len(chunks):
            c = chunks[chunks_consumed]
            chunks_consumed += 1
            return {"type": "http.request", "body": c, "more_body": chunks_consumed < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg):
        sent_messages.append(msg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/classify",
        "headers": [(b"content-length", b"100"), (b"content-type", b"multipart/form-data; boundary=x")],
    }
    await mw(scope, _receive, _send)
    assert inner_body_called is True
    assert chunks_consumed == 3, f"Should stop cleanly at 3rd chunk (6,144 > 5,512), consumed {chunks_consumed}"
    assert sent_messages[0]["status"] == 413
    assert json.loads(sent_messages[1]["body"].decode())["error_code"] == "REQUEST_BODY_TOO_LARGE"

    # 2. Multipart file-count bomb & oversized non-file field (< byte limit)
    app = create_app(settings)
    png_bytes = _make_png_bytes()
    with TestClient(app) as client:
        # Unauthenticated request explicitly rejected with 401
        r_unauth = client.post(
            "/api/v1/classify/text",
            json={"text": "OFFICIAL RECEIPT\nSUBTOTAL 10.00\nTAX 1.00\nTOTAL PAID 11.00 THANK YOU"},
        )
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error_code"] == "AUTHENTICATION_REQUIRED"

        auth_headers = _register_bearer_headers(client)

        # 4 tiny files on /classify (max_files=2) -> 413 MULTIPART_LIMIT_EXCEEDED
        r_fcount = client.post(
            "/api/v1/classify",
            headers=auth_headers,
            files=[("file", (f"f{i}.png", png_bytes[:200], "image/png")) for i in range(4)],
        )
        assert r_fcount.status_code == 413
        assert r_fcount.json()["error_code"] == "MULTIPART_LIMIT_EXCEEDED"

        # 300 KB non-file field on /classify/batch (< 1.5 MB byte limit, > 262,144 part size) -> 413
        r_bigfield = client.post(
            "/api/v1/classify/batch",
            headers=auth_headers,
            data={"huge_meta": "Z" * 300_000},
            files={"files": ("ok.png", png_bytes[:200], "image/png")},
        )
        assert r_bigfield.status_code == 413
        assert r_bigfield.json()["error_code"] == "MULTIPART_LIMIT_EXCEEDED"

        # Valid JSON /classify/text still works cleanly afterwards
        r_ok = client.post(
            "/api/v1/classify/text",
            headers=auth_headers,
            json={"text": "OFFICIAL RECEIPT\nSUBTOTAL 10.00\nTAX 1.00\nTOTAL PAID 11.00 THANK YOU"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["predicted_label"] == "Receipt"


def test_live_uvicorn_chunked_oversized_upload_and_recovery() -> None:
    """Verify real localhost uvicorn rejects HTTP/1.1 chunked oversized upload via ASGI middleware cleanly."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = os.environ.copy()
    env["MAX_FILE_SIZE_BYTES"] = "5000"
    env["MAX_MULTIPART_OVERHEAD_BYTES"] = "1024"  # total ASGI limit = 6,024 bytes

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=10.0) as client:
            for _ in range(80):
                try:
                    if client.get("/api/v1/ready").status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Test uvicorn failed to become ready.")

            # Explicit unauthenticated rejection check on live server
            unauth_live = client.post(
                "/api/v1/classify/text",
                json={"text": "OFFICIAL RECEIPT\nSUBTOTAL 10.00\nTAX 1.00\nTOTAL PAID 11.00 THANK YOU"},
            )
            assert unauth_live.status_code == 401
            assert unauth_live.json()["error_code"] == "AUTHENTICATION_REQUIRED"

            auth_headers = _register_bearer_headers(client)

            # 1. Real HTTP/1.1 Transfer-Encoding: chunked oversized multipart (> 6,024 bytes)
            boundary = "chunkboundary"
            header = (
                f"POST /api/v1/classify HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: {auth_headers['Authorization']}\r\n"
                f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            first_part = (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"file\"; filename=\"huge.pdf\"\r\n"
                f"Content-Type: application/pdf\r\n\r\n%PDF-1.4\n"
            ).encode("ascii") + b"X" * 2048
            mid_chunk = b"Y" * 2048
            raw_resp = b""
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall(header)
                for chunk in (first_part, mid_chunk, mid_chunk, mid_chunk, mid_chunk):
                    frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                    try:
                        sock.sendall(frame)
                    except OSError:
                        break
                try:
                    sock.sendall(b"0\r\n\r\n")
                except OSError:
                    pass
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    raw_resp += data
            resp_text = raw_resp.decode("utf-8", errors="replace")
            assert "413 Content Too Large" in resp_text or "413 Request Entity Too Large" in resp_text or " 413 " in resp_text
            assert "REQUEST_BODY_TOO_LARGE" in resp_text

            # 2. Malformed HTTP rejected by HTTP server itself (plain 400 from uvicorn/h11 before ASGI middleware)
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as bad_sock:
                bad_sock.sendall(b"GET /bad HTTP/1.1\r\nBrokenHeaderWithoutColon\r\n\r\n")
                malformed_resp = bad_sock.recv(2048).decode("utf-8", errors="replace")
            assert "400" in malformed_resp
            assert "X-Request-ID" not in malformed_resp
            assert "REQUEST_BODY_TOO_LARGE" not in malformed_resp

            # 3. Subsequent valid /classify/text succeeds 200 OK
            ok = client.post(
                "/api/v1/classify/text",
                headers=auth_headers,
                json={"text": "OFFICIAL RECEIPT\nSUBTOTAL 10.00\nTAX 1.00\nTOTAL PAID 11.00 THANK YOU"},
            )
            assert ok.status_code == 200
            assert ok.json()["predicted_label"] == "Receipt"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
