# DocuSafe AI — Stage 2 Final Closure Report (`PARTIAL GO`)

## 1. Stage 2 Decision & Scope Summary

- **Final Stage 2 Decision:** **`PARTIAL GO`** (`production_approved = false`).
- **Scope Delivered:** End-to-end local Stage 2 PII detection, deterministic/hybrid refinement (`hybrid_default`), three text-level masking modes (`entity_replacement`, `partial_masking`, `complete_redaction`), and FastAPI backend integration alongside Stage 1 (`v2`) classification.
- **Stage 1 Preservation:** Stage 1 remains active on verified **Version 2** (`v2`), `/api/v1/ready` returns `HTTP 200`, and all Stage 1 classification routes and contracts remain unchanged. Stage 2 startup or model failure (`503`) does not disable Stage 1.

---

## 2. Architecture & Endpoints Integrated (Phase 2.7)

Implemented in [`backend/main.py`](../backend/main.py), [`backend/routes/pii.py`](../backend/routes/pii.py), [`backend/routes/documents.py`](../backend/routes/documents.py), [`backend/services/pii_service.py`](../backend/services/pii_service.py), [`backend/services/document_service.py`](../backend/services/document_service.py), [`backend/schemas.py`](../backend/schemas.py), and [`backend/config.py`](../backend/config.py):

1. **`GET /api/v1/pii/ready`**
   - Verifies cached DistilBERT model readiness and SHA-256 weight integrity, reporting `device="cpu"`, `cpu_threads=2`, `max_concurrent_pii=1`, `detection_mode="hybrid_default"`, supported canonical entity categories (`9`), Indian subtypes (`AADHAAR`, `PAN`, `UPI_ID`), masking modes (`3`), and `production_approved=false`. Returns `HTTP 503` independently if Stage 2 artifacts are unavailable.
2. **`POST /api/v1/pii/detect`**
   - Scans submitted text (max `100,000` chars / `1 MiB` JSON body cap) and returns character offsets (`start`, `end`), labels/subtypes, uncalibrated confidence (`confidence_is_calibrated=false`), detection method, entity/subtype counts, `review_required`, and required warnings — **without returning raw sensitive strings**.
3. **`POST /api/v1/pii/mask`**
   - Masks submitted text using `entity_replacement`, `partial_masking`, or `complete_redaction`, with optional `categories` filtering, `include_indian_pii`, `preserve_subtype_placeholders`, `use_neural_fallback`, and manual `reviewed_spans` (`add`/`replace`/`relabel`/`suppress`/`reject`).
4. **`POST /api/v1/documents/process`**
   - Unified `multipart/form-data` workflow accepting PDF, PNG, JPG, JPEG, and TIFF uploads (`10 MiB` file / `20` pages / `25 MP` pixel limits) with strict temporary-file cleanup:
     1. Extracts raw document text (PyMuPDF native text or cancellable Tesseract OCR subprocess) into transient memory while also computing Stage-1-cleaned text (`ExtractedDocument.raw_text` vs `ExtractedDocument.cleaned_text`).
     2. Runs Stage 1 active `v2` classification on `cleaned_text` (`Unknown` classification never blocks Stage 2 PII scanning).
     3. Runs Stage 2 DistilBERT + `hybrid_default` detection and selected masking mode on original `raw_text`.
     4. Returns unified classification, entity metadata, `masked_text`, stage timings, and privacy disclaimers.

---

## 3. Lifecycle, Concurrency & Privacy Safeguards

- **Singleton Model Cache & CPU Bounds:** Loaded once during FastAPI lifespan via `get_cached_pii_model()` (`torch.set_num_threads(2)`, CPU FP32), wrapped in `asyncio.Semaphore(1)` (`max_concurrent_pii=1`) and `asyncio.to_thread` workers.
- **Timeout & Cancellation Reaper Safety:** If a request times out (`504`) or disconnects while CPU inference is still executing, `run_pii_bounded(...)` hands semaphore release to an `active_workers` reaper task so capacity cannot be reused until the worker thread exits (`429 PROCESSING_CAPACITY_EXCEEDED` while saturated).
- **Privacy & Header Protections:** Raw text stays transient in memory with zero unrestricted raw-text cache; `Cache-Control: no-store` and `Pragma: no-cache` headers are enforced on all `/api/v1/pii/*` and `/api/v1/documents/process` responses; all payloads pass `assert_privacy_safe_payload()` with zero raw PII logged or echoed in errors.

---

## 4. Independent Evaluation Summary & Live API Verification

- **Frozen Phase 2.5 Test Evaluation (`6,214` docs, `7,883` windows, `21,873` gold entities):**
  - `hybrid_default` outperformed untouched `original_distilbert`: **`81.25%` combined micro-F1** (`78.82%` precision, `83.83%` recall; `test_in_domain=93.35%`, `test_template_heldout=80.85%`, `test_source_heldout=59.21%` exact / `83.89%` partial, `test_indian_stress=34.35%` canonical + `100.00%` `UPI_ID` F1 `31/31`, `6.52%` reliable negative FPR, `1.39 ms/doc` hybrid overhead).
- **Live Uvicorn Smoke Verification (`2026-12-07`):**
  - `/docs` → `HTTP 200`; `/api/v1/ready` → `200` (`v2`); `/api/v1/pii/ready` → `200` (`ready=true`).
  - `/api/v1/pii/detect` (fictional applicant text, `7` entities): `110.43 ms`.
  - `/api/v1/pii/mask` (`partial_masking`): `139.64 ms`.
  - `/api/v1/documents/process` (native PDF): `228.09 ms` total (`27.11 ms` Stage 1 + `160.46 ms` Stage 2, `7` entities masked).
  - `/api/v1/documents/process` (OCR PNG): `708.27 ms` total (`ocr_image`, `2` entities masked).
  - Loaded single-worker process RSS (`TestClient` with Stage 1 V2 + Stage 2 DistilBERT FP32): **`928.83 MiB`** (`930.05 MiB` peak).

---

## 5. Known Limitations & Non-Production Posture (`PARTIAL GO`)

1. **`production_approved` Remains `false`:** Trained & evaluated purely on synthetic/template English and rule-augmented Indian stress datasets (`E:/DocuSafe_PII_Data`); real-world OCR noise, cross-domain Hinglish/multilingual text, non-Verhoeff Aadhaar variants, and un-cued PAN values show reduced recall.
2. **Text-Level Redaction Only:** `/api/v1/documents/process` produces character-level redacted text (`text_redaction_only: true`); it does **not** perform irreversible PDF binary object/font-stream scrubbing or raster pixel blackout.
3. **Uncalibrated Confidence & Review Flag Interpretation:** `confidence_is_calibrated` is `false`, `review_required=false` is **not** proof that zero sensitive entities remain, and `partial_masking` preserves linkage identifiers and is **not** anonymization.
4. **Local Single-Worker Posture:** No authentication/TLS/distributed queuing; configured strictly for `127.0.0.1` single-worker (`--workers 1`) academic/portfolio operation.
