# DocuSafe AI — API Hardening, Verification & Smoke Testing Report (Phase 1.7.4)

> **Scope:** Hardened FastAPI backend (`backend/`) verified for active `v2` (default) and opt-in `v3` manifest switching (`models/active_model.json`).

---

## 1. Hardening Fixes Implemented

### A. Verified V2/V3 Manifest-Driven Integration & Rollback
- **[backend/services/model_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/model_service.py):** Updated `ModelService.load_active_model()` and `get_model_info()` to load and SHA-256-verify either `v2` (`load_verified_predictor`) or `v3` (`load_verified_v3_predictor`) strictly matching `Settings.expected_active_version`. Added explicit manifest-level verification for `config_sha256`, `pipeline_sha256`, and `similarity_reference_sha256` when declared, returning HTTP `503` on missing/tampered artifacts without ever falling back to `v1` or another unverified model.
- **[backend/services/classification_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/classification_service.py):** Unified inference via `_predict_with_active_bundle()` normalizing `v2` (`predict_documents`) and `v3` (`predict_v3`) outputs cleanly with identical NFKC/PII masking (`clean_and_mask_text`).
- **[ml/manage_active_model.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/manage_active_model.py):** Added local administrative `verify`, `activate`, and `rollback` CLI/API verifying target SHA-256 checksums before atomically swapping `models/active_model.json`.

### B. OCR Timeout, Subprocess Termination & Semaphore/Temp Lifecycle
- **Confirmed Defect Fixed:** Previously, `asyncio.wait_for(asyncio.to_thread(...))` only cancelled the awaiting coroutine while the OCR thread (`_run_tesseract`) and open handle to `tmp_path` kept running — causing premature `ocr_semaphore.release()` (concurrency bypass) and `PermissionError` temp cleanup races on timeout or client disconnect.
- **Implementation in [backend/services/document_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py) & [backend/main.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/main.py):**
  - Replaced production Tesseract invocations with `_run_tesseract_cancellable()` driving `subprocess.Popen` (`stdout=PIPE, stderr=PIPE`, `CREATE_NO_WINDOW` on Windows) polled at `50ms` intervals against both `cancel_event` and remaining deadline, calling `_kill_and_reap_process()` immediately on timeout/cancellation while retaining monkeypatch compatibility with `_run_tesseract` for tests.
  - Added `cancel_event` checks across PDF page and TIFF frame loops (`_extract_from_temp_file_sync`).
  - Added shielded background cleanup reaper `_await_worker_then_cleanup()` on `TimeoutError` or `asyncio.CancelledError`: sets `cancel_event`, waits up to `0.5s` grace, and **if the thread has still not exited, withholds BOTH `ocr_semaphore.release()` and `tmp_path.unlink()` until the underlying worker thread actually returns**.
  - Registered active cleanup tasks in `app.state.active_workers` (`get_active_workers` in [backend/dependencies.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/dependencies.py)) and awaited full drainage in FastAPI lifespan shutdown (`backend/main.py`).

### C. Pre-Multipart ASGI Request-Body Size Limits & Multipart Boundaries
- **Confirmed Defect Fixed:** Starlette's `UploadFile = File(...)` previously ran `MultiPartParser.parse()` before route size checks, buffering/spooling oversized multipart uploads on disk before rejecting them.
- **Implementation in [backend/main.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/main.py), [backend/config.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/config.py) & [backend/routes/classification.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/classification.py):**
  - Added pure ASGI middleware `RequestContextAndBodyLimitMiddleware` (positioned inside `CORSMiddleware` so early `413` responses preserve `X-Request-ID` and CORS headers) replacing `BaseHTTPMiddleware` overhead.
  - Enforces hard pre-parser route caps on `POST` calls:
    - `/api/v1/classify`: `max_file_size_bytes + max_multipart_overhead_bytes` (`10 MiB + 1 MiB = 11 MiB`)
    - `/api/v1/classify/batch`: `max_batch_size_bytes + max_batch_multipart_overhead_bytes` (`30 MiB + 2 MiB = 32 MiB`)
    - `/api/v1/classify/text`: `max_text_request_bytes` (`1 MiB`)
  - Validates `Content-Length` upfront (`400 INVALID_CONTENT_LENGTH` if malformed/negative, `413 REQUEST_BODY_TOO_LARGE` before reading body if `> limit`) AND wraps ASGI `receive()` with a streaming chunk byte counter (`limited_receive()`), stopping chunked or inaccurate-length uploads mid-stream without buffering.
  - Replaced implicit `File(...)` form parsing with explicit `_parse_bounded_multipart()` passing tight `max_files`, `max_fields`, and `max_part_size` bounds (`262,144` bytes per non-file form field), catching `MultiPartException` and `starlette.exceptions.HTTPException` so multipart field/part bombs fail cleanly with HTTP `413 MULTIPART_LIMIT_EXCEEDED`.
  - Standardized `StarletteHTTPException` handler in `backend/main.py` so all FastAPI/Starlette HTTP errors emit `ErrorResponse` JSON consistently.

---

## 2. Automated Test Suite Results

Executed `.\.venv\Scripts\python.exe -m pytest -v` cleanly after final edits: **`55 passed in 35.49s`** (0 failures, 0 skipped), including:
- `tests/test_phase174_eval.py` (`3` tests): frozen V1/V2/V3 SHA-256 verification & evaluation plots, optimized V3 predictor outputs, isolated V2 <-> V3 switching & rollback while preserving `v2` active.
- `tests/test_api_hardening.py` (`4` tests): verified V3 manifest loading/parity & missing similarity 503 failure, ASGI `Content-Length` / invalid header / chunked stream / JSON cap / multipart bomb rejections, slow-worker OCR timeout holding semaphore (`429` backpressure) until worker exits with zero temp leaks, and real OS `subprocess.Popen` process termination (`psutil.pid_exists == False`).
- Existing `tests/test_api.py`, `tests/test_dataset.py`, `tests/test_environment.py`, `tests/test_evaluation.py`, `tests/test_preprocessing.py`, `tests/test_training.py`, `tests/test_v2_reliability.py`, `tests/test_v3_dataset.py`, `tests/test_v3_model.py`: all `48` existing tests passed without regression.

---

## 3. Real Local `uvicorn` Server Verification (`v2` Active)

Command executed: `uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1`

- **Startup Readiness Time (`GET /api/v1/ready` 200 OK):** `6,499.17 ms` (`model_loaded=true`, `model_integrity_verified=true`, `ocr_available=true`, `active_model_version="v2"`).
- **Peak Worker Process RSS Memory:** `206.48 MiB`.
- **Warm `/api/v1/classify/text` HTTP Latency (10 calls):** `13.69 ms` avg, `15.29 ms` P95.
- **OpenAPI Endpoints:** `/docs`, `/redoc`, `/openapi.json` all returned HTTP `200`.
- **Authorized Development File & Text Parity (`E:/DocuSafe_Data_V3`):**
  - `inv_00061.jpg` (`Invoice`, `ocr_image`): API=`Invoice`, Direct=`Invoice`, `conf=1.0`, `1,503.97 ms`
  - `rec_00253.jpg` (`Receipt`, `ocr_image`): API=`Receipt`, Direct=`Receipt`, `conf=0.999813`, `862.68 ms`
  - `res_00675.jpg` (`Resume`, `ocr_image`): API=`Resume`, Direct=`Resume`, `conf=1.0`, `3,322.59 ms`
  - `let_00795.pdf` (`Letter`, `native_pdf`): API=`Letter`, Direct=`Letter`, `conf=1.0`, `50.29 ms`
  - `for_01006.pdf` (`Form`, `native_pdf`): API=`Form`, Direct=`Form`, `conf=1.0`, `264.93 ms`
  - `unk_01256.pdf` (`Unknown`, `native_pdf`): API=`Unknown`, Direct=`Unknown`, `accepted=False`, `conf=0.616417`, `43.42 ms`
- **Multi-Page TIFF (`2 pages`), Mixed Batch & Error Handling:** `ocr_tiff` `200 OK` (`page_count=2`), mixed batch returned `partial_failure` (`succ=1, fail=1`), `.txt` rejected `415`, corrupt PDF rejected `400`, invalid text schema rejected `422`, and `12 MiB` multipart payload rejected at ASGI pre-parser with `413 REQUEST_BODY_TOO_LARGE`.
- **Resource Cleanliness:** `0` leftover `docusafe_*` temporary files and `0` surviving `tesseract.exe` subprocesses after shutdown.
