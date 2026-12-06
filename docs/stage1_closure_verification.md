# DocuSafe AI — Stage 1 Final Closure Verification Report

> **Stage 1 Closure Decision:** **`PARTIAL GO` (Official Stage 1 Closure Approved with Version 2 Active Default)**
> **Basis:** All critical backend integrity, activation/rollback, concurrency, OCR subprocess termination, and ASGI request-body safety checks **PASS**. The `PARTIAL GO` reflects two honestly documented ML model/dataset limitations verified below: (1) Version 3 still fails to recognize the original genuine institutional college fee receipt (`Receipt` -> candidate `Form`, safely rejected as `Unknown`), and (2) Version 3 regressed by `36.02 pp` on unseen degraded `drew-ipp` historical synthetic invoices (failing Promotion Gate #8), keeping Version 2 active. Stage 2 may proceed cleanly with no unresolved integrity or security blocker.

---

## 1. Original College Fee Receipt Diagnostic Retest (`fee receipt te (1).pdf`)

- **Availability & Privacy Handling:** Located locally at `C:\Users\DELL\Downloads\fee receipt te (1).pdf` (`353,255` bytes). Evaluated purely in-memory using frozen backend extraction (`native_pdf`, `1` page, `47.48 ms`) and frozen V2/V3 prediction interfaces (`predict_documents`, `predict_v3`). No raw text, PII, or copy of the receipt was printed, persisted, added to datasets/Git, or transmitted externally.

| Diagnostic Metric | Version 2 (`v2`) | Version 3 (`v3`, Optimized Inference) |
| --- | --- | --- |
| **Expected Class** | `Receipt` | `Receipt` |
| **Candidate Known Class** | `Form` | `Form` |
| **Final Predicted Label** | `Unknown` | `Unknown` |
| **Calibrated Confidence** | `0.750615` | `0.497466` |
| **Probability Margin** | `0.590330` | `0.022132` |
| **Max Training Similarity** | `0.076791` | `0.141341` |
| **Centroid Similarity** | `0.121230` | `0.190065` |
| **Accepted Status** | `false` | `false` |
| **Rejection Reasons** | `low_confidence_and_low_training_similarity` | `below_confidence_threshold`, `below_margin_threshold`, `low_confidence_and_low_class_familiarity` |
| **Manual Review Recommended** | `true` | `true` |
| **Extraction Method** | `native_pdf` (`1` page) | `native_pdf` (`1` page) |
| **Model Prediction Latency** | `33.83 ms` | `16.61 ms` |
| **Total Processing Latency** | `81.32 ms` | `64.09 ms` |

**Interpretation:** Version 3 does **not** recognize this institutional fee receipt as `Receipt` — its closed-set argmax candidate remains `Form` because zero educational/institutional fee vouchers exist in Stage 1 training corpora. However, V3 exhibits healthier epistemic uncertainty (`0.750615 -> 0.497466` confidence, `0.590330 -> 0.022132` margin) and triggers all three independent rejection gates cleanly instead of relying solely on familiarity similarity. No retraining or threshold adjustment was performed.

---

## 2. Controlled Live Model Activation & Rollback (`v2` -> `v3` -> `v2`)

Verified against live `uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1` (`Settings.api_host = "127.0.0.1"`, localhost-restricted) using authorized development sample `let_00795.pdf` (`Letter`):

1. **Pre-Checks:**
   - V2 pipeline SHA-256: `58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da` (`verified`).
   - V3 pipeline SHA-256: `929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c` (`verified`).
   - Initial `models/active_model.json` SHA-256: `247ec7ab2fa48b0b23c05ab1779ba38c2d1451cab2992af58817fc19fe2e31e5`.
2. **Step A — Initial Version 2 Live Verification:**
   - `GET /api/v1/ready` -> `200 OK` (`active_model_version: "v2"`), `GET /api/v1/model/info` -> `200 OK` (`"v2"`), `POST /api/v1/classify` (`let_00795.pdf`) -> `"Letter"` (`model_version: "v2"`, confidence `1.0`). Stopped safely.
3. **Step B — Temporary Version 3 Activation (`ml.manage_active_model activate --version v3` + `EXPECTED_ACTIVE_VERSION=v3`):**
   - `GET /api/v1/ready` -> `200 OK` (`active_model_version: "v3"`, `model_integrity_verified: true`), `GET /api/v1/model/info` -> `200 OK` (`"v3"`).
   - `POST /api/v1/classify` (`let_00795.pdf`) -> `"Letter"` (`confidence: 0.998646`, `model_version: "v3"`), matching direct `ml.predict_v3.predict_v3()` (`"Letter"`, `0.998646`) across all 17 response schema keys. Stopped safely.
4. **Step C — Rollback & Exact Manifest Restoration (`ml.manage_active_model rollback --version v2` + byte-exact backup restore + `EXPECTED_ACTIVE_VERSION=v2`):**
   - `rollback` returned `active_model_version: "v2"`; exact backup restored `models/active_model.json` SHA-256 to `247ec7ab2fa48b0b23c05ab1779ba38c2d1451cab2992af58817fc19fe2e31e5` (`exact match = true`).
   - Restarted live server: `GET /api/v1/ready` -> `200 OK` (`"v2"`), `POST /api/v1/classify` -> `"Letter"` (`"v2"`).
5. **Isolated Failure Scenarios (Temp Copies Only):**
   - Missing `v3_similarity_index.joblib` blocked `switch_active_model("v3")` with `FileNotFoundError`, keeping temp `v2` manifest byte-identical.
   - Corrupted V2 pipeline caused `/api/v1/ready` to return HTTP `503` (`model_integrity_verified: false`).

---

## 3. API Hardening Verification Summary

Verified across automated tests (`tests/test_api.py`, `tests/test_api_hardening.py`) and real `uvicorn` subprocess tests with **zero implementation defects discovered**:
- **OCR Timeout & Subprocess Lifecycle:** Slow worker (`max_processing_seconds=0.2`) returned `504 PROCESSING_TIMEOUT` while keeping `ocr_semaphore.locked() is True`, retaining the active temp file cleanly (`1` temp file present while running), returning `429 PROCESSING_CAPACITY_EXCEEDED` to concurrent requests, clearing `app.state.active_workers` (`0` remaining) and temp files once finished, and succeeding with `200 OK` on a subsequent OCR request. Real `subprocess.Popen` cancellation terminated the child PID within `< 2.0s` (`psutil.pid_exists == False`).
- **Repeated Timeouts, Cancellation & Shutdown Drain:** Bounded 3-step sequence (timeout #1 -> in-flight client `asyncio.CancelledError` -> timeout #3) maintained `max_active_worker_count == 1`, preserved semaphore lock across client cancellation (`429` backpressure), exited cleanly with `0` leaked workers/temp files, recovered to `200 OK`, and confirmed lifespan shutdown drains active `app.state.active_workers` before closing.
- **Pre-Multipart ASGI Body & Part Limits:** Verified HTTP `413` early rejection (`REQUEST_BODY_TOO_LARGE` / `MULTIPART_LIMIT_EXCEEDED`) across valid boundary vs. oversized `Content-Length`, invalid `-5` `Content-Length` (`400`), missing `Content-Length` stream, ASGI inaccurate `Content-Length` (`100` declared / stopped cleanly at `3` chunks = `6,144 > 5,512`), live `uvicorn` HTTP/1.1 `Transfer-Encoding: chunked` oversized upload, `400` malformed HTTP rejected by `uvicorn`/`h11` (without `X-Request-ID` / JSON body), excessive file count, excessive field count, `300 KB` field part, oversized file, oversized batch, oversized `/classify/text` JSON, partial temp cleanup, and subsequent `200 OK` recovery.

---

## 4. Frozen Evaluation Protocol & Git Chronology Evidence

- **Protocol Commit (`95d8ca5ba75c6aab407842b3122184afa3cd8271`):** `2026-12-06 16:30:06 +0530` — committed [docs/v3_final_evaluation_protocol.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/v3_final_evaluation_protocol.md) (`git diff 95d8ca5 -- docs/v3_final_evaluation_protocol.md` is empty; unchanged since freeze).
- **Pre-Freeze Frozen Model Commit (`84a97e2d289eb61f28a524646c03ef393426c897`):** `2026-12-06 16:24:43 +0530` (`models/v3/` weights & thresholds frozen at `16:21:16–17`, `models/v2/` unchanged since `13:08:31`, `fresh_eval_manifest.json` unchanged since `14:36:57`).
- **Post-Freeze Evaluation Artifacts (`models/final_evaluation/`):** Written at `2026-12-06 16:37:10–13 +0530` (**7 minutes after `95d8ca5`**).
- **Gate #8 Confirmation:** V2 historical synthetic E2E = `86.02%` (`160/186`) vs V3 = `50.00%` (`93/186`, `-36.02 pp`), violating maximum permitted regression (`<= 5.0 pp`). Retaining `v2` follows frozen Promotion Criterion #8 strictly without threshold adjustment or retraining.

---

## 5. Final Verification Status

- Automated suite (`.\.venv\Scripts\python.exe -m pytest -v`): `58 passed`, `0 failed`, `0 skipped`.
- Dependency check (`.\.venv\Scripts\python.exe -m pip check`): `No broken requirements found.`
- Final active model: **`v2`** ([models/active_model.json](file:///c:/Users/DELL/Desktop/RAG%20Project/models/active_model.json), `247ec7ab...`); all `v1`, `v2`, `v3`, and `E:/DocuSafe_Data_V2`/`V3` files preserved untouched.
- Live readiness: `GET /api/v1/ready` `HTTP 200`, `0` leaked temporary files, `0` orphaned OCR processes.
- **Stage 1 Closed (`PARTIAL GO`) — Ready to proceed to Stage 2 (DistilBERT PII Detection).**
