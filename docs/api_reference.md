# DocuMind — FastAPI Reference

All endpoints are served under `/api/v1` by the single-worker FastAPI application (`backend/main.py`).

- **Interactive OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI Schema JSON:** `http://127.0.0.1:8000/openapi.json`

---

## 1. Common Headers, Upload Limits & Error Contract

### Authentication & Cache Headers
- **Bearer Authentication:** Protected endpoints require `Authorization: Bearer <access_token>` (issued by `/api/v1/auth/register` or `/api/v1/auth/login`) when `ALLOW_LEGACY_DEV_SESSIONS=false` (default).
- **Scoped Workflow Token:** Stage 3 (`/api/v1/analysis/*`) additionally requires `X-Workflow-Token` returned once by `POST /api/v1/analysis/start`.
- **No-Store Caching:** All `/auth`, `/classify`, `/pii`, `/documents/process`, `/genai`, `/analysis`, `/rag`, and `/agents` responses emit `Cache-Control: no-store` and `Pragma: no-cache`, plus `X-Request-ID`.

### Upload & Request Size Limits (`backend/config.py`, `backend/main.py`)
Enforced pre-parser via `RequestContextAndBodyLimitMiddleware` and bounded multipart parsing:
- **Supported Formats:** `PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`/`TIF` (verified by magic bytes).
- **Single Upload Limit:** `10 MiB` (`10,485,760` bytes) file + `1 MiB` multipart framing (`11 MiB` ASGI body limit).
- **Batch Upload Limit:** Up to `5` files, `30 MiB` (`31,457,280` bytes) combined + `2 MiB` multipart framing (`32 MiB` ASGI body limit).
- **JSON Text Payload Limit:** `1 MiB` (`1,048,576` bytes); extracted text cap `100,000` chars; max `20` pages; max `25,000,000` image pixels; max `60s` processing timeout.

### Standardized Error Codes (`ErrorResponse`)
All errors return `{"request_id": "...", "error_code": "...", "message": "..."}` (never leaking raw PII or API keys):
- `400` (`INVALID_CONTENT_LENGTH`, `INVALID_MULTIPART_PAYLOAD`, `INVALID_JSON_BODY`, `INVALID_REDACTION_ID`, invalid/corrupt/encrypted document)
- `401` (`AUTHENTICATION_REQUIRED`, `INVALID_CREDENTIALS`, expired/revoked Bearer token)
- `403` (`FORBIDDEN`, `LEGACY_DEV_SESSIONS_DISABLED`, cross-user ownership denial)
- `404` (`WORKFLOW_NOT_FOUND`, `AGENT_WORKFLOW_NOT_FOUND`, missing document/session)
- `409` (`CONFLICT`, duplicate email, `STALE_REDACTION_APPROVAL`, `DUPLICATE_REDACTION_REGION`, concurrent authorization/resume lock, SHA-256 mismatch)
- `410` (`GONE`, `STAGE3_CHILD_WORKFLOW_EXPIRED`, expired TTL session/workflow)
- `413` (`REQUEST_BODY_TOO_LARGE`, `MULTIPART_LIMIT_EXCEEDED`, file/batch size exceeded)
- `415` (`UNSUPPORTED_MEDIA_TYPE`)
- `422` (`REQUEST_VALIDATION_ERROR`, `REDACTION_VERIFICATION_FAILED`)
- `429` (`AUTH_RATE_LIMITED`, `PROCESSING_CAPACITY_EXCEEDED`)
- `503` (`MODEL_NOT_READY`, service/database/external AI disabled or unavailable)
- `504` (`PROCESSING_TIMEOUT`)

---

## 2. Health, Readiness & Model Metadata

| Method & Path | Auth | Purpose | Key Response / Error Behavior |
|---|---|---|---|
| `GET /api/v1/health` | Public | Basic process liveness check | `200 OK`: `{"status": "ok", "service": "docusafe-ai", "app_version": "0.2.0", "running": true}` |
| `GET /api/v1/ready` | Public | Stage 1 active model SHA-256 + Tesseract `eng` readiness | `200 OK` when verified (`active_model_version: "v2"`); `503` if model or OCR unavailable |
| `GET /api/v1/model/info` | Public | Active classifier metadata, calibration, rejection thresholds, formats, and limitations | `200 OK` with `ModelInfoResponse`; `503` if active model unavailable |
| `GET /api/v1/pii/ready` | Public | Stage 2 DistilBERT + hybrid PII detector readiness & supported categories/modes | `200 OK` (`detection_mode: "hybrid_document_aware"`, `production_approved: false`); `503` if weights missing/tampered |
| `GET /api/v1/genai/ready` | Public | Sanitized Stage 3 GenAI & workflow readiness (no secrets exposed) | `200 OK` even when `GENAI_ENABLED=false` (reports `genai_enabled`, `api_key_configured`, session caps) |
| `GET /api/v1/rag/ready` | Public | Sanitized Stage 4 RAG, MiniLM, and PostgreSQL/pgvector readiness | `200 OK` (`status: "disabled"` when `RAG_ENABLED=false`); `503` if enabled and DB/embeddings degraded |
| `GET /api/v1/agents/ready` | Public | Sanitized Stage 5 LangGraph, ADK, and Stage 1–4 readiness | `200 OK` (`status: "disabled"` when `AGENT_ENABLED=false`); `503` if enabled and dependencies degraded |

---

## 3. Stage 6 Authentication & Dashboard (`backend/routes/auth.py`)

| Method & Path | Auth | Request Format | Purpose & Notes |
|---|---|---|---|
| `POST /api/v1/auth/register` | Public | JSON: `{"full_name", "email", "password"}` | Hashes password with Argon2id, creates PostgreSQL user & session, returns `201 Created` (`AuthSessionResponse` with `access_token`). `409` on duplicate email. |
| `POST /api/v1/auth/login` | Public | JSON: `{"email", "password"}` | Rate-limited (`5` failures / `60s` -> `429`). Returns `200` `AuthSessionResponse` or `401 INVALID_CREDENTIALS`. |
| `POST /api/v1/auth/logout` | Bearer | Empty body | Revokes session digest in PostgreSQL and purges transient Stage 3/4/5/redaction sessions (`200`). |
| `GET /api/v1/auth/me` | Bearer | — | Returns `AuthUserProfileSchema` (`user_id`, `full_name`, `email`, `preferences`). |
| `PATCH /api/v1/auth/me` | Bearer | JSON: `{"full_name"?, "preferences"?}` | Updates display name and privacy preferences in PostgreSQL (`default_masking_mode`, `include_indian_pii`, `detection_profile`, `always_require_human_approval`, `ui_density`). |
| `POST /api/v1/auth/change-password` | Bearer | JSON: `{"current_password", "new_password"}` | Verifies current password, updates Argon2id hash, and revokes all active sessions for the user. |
| `GET /api/v1/auth/dashboard` | Bearer | — | Returns user-scoped PostgreSQL counts (`total_documents`, `total_chunks`, `total_pii_entities_masked`, category breakdown, recent documents, `document_history`). |

---

## 4. Stage 1 Classification & Unified Processing

| Method & Path | Auth | Request Format | Purpose & Notes |
|---|---|---|---|
| `POST /api/v1/classify` | Bearer* | `multipart/form-data`: `file` | Extracts text (layout-aware PDF or quality-aware OCR), classifies via `v2` + structural checks (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, or `Unknown`). |
| `POST /api/v1/classify/batch` | Bearer* | `multipart/form-data`: `files` (`1–5` files) | Classifies up to `5` files (`30 MiB` total) with per-item success/error isolation (`partial_failure` supported). |
| `POST /api/v1/classify/text` | Bearer* | JSON: `{"text": "..."}` | Classifies raw text directly (`<= 100,000` chars). |
| `POST /api/v1/documents/process` | Bearer* | `multipart/form-data`: `file`, `mode`?, `categories`?, `include_indian_pii`?, `preserve_subtype_placeholders`?, `reviewed_spans`?, `detection_profile`?, `use_neural_fallback`? | Runs Stage 1 classification on cleaned text and Stage 2 PII masking on raw text (`Unknown` still receives PII masking). Returns `text_redaction_only: true`. |

*\*Requires Bearer token when `ALLOW_LEGACY_DEV_SESSIONS=false` (default).*

---

## 5. Stage 2 Text PII & Stage 6 Permanent Redaction (`backend/routes/pii.py`)

### Text PII Endpoints
| Method & Path | Auth | Request Format | Purpose & Notes |
|---|---|---|---|
| `POST /api/v1/pii/detect` | Bearer* | JSON: `{"text", "categories"?, "include_indian_pii"?, "detection_profile"?, "use_neural_fallback"?}` | Returns character offsets, labels/subtypes, uncalibrated confidence, counts, and `review_required` **without returning raw PII substrings**. |
| `POST /api/v1/pii/mask` | Bearer* | JSON: `PIIDetectRequest` fields + `"mode"` (`entity_replacement` \| `partial_masking` \| `complete_redaction`), `"preserve_subtype_placeholders"?, "reviewed_spans"?` | Returns `masked_text` plus `[original_start, original_end)` and `[masked_start, masked_end)` metadata. |

### Permanent PDF & Image Redaction Endpoints
| Method & Path | Auth | Request / Query Format | Purpose & Notes |
|---|---|---|---|
| `POST /api/v1/pii/redaction/prepare` | Bearer | `multipart/form-data`: `file` + optional `categories`, `include_indian_pii`, `detection_profile`, `use_neural_fallback` | Extracts word boxes, runs local PII detection, maps entities to normalized `[x0, y0, x1, y1]` boxes, returns `redaction_id`, `original_sha256`, and `plan_sha256`. |
| `GET /api/v1/pii/redaction/{redaction_id}` | Bearer | Path: `redaction_id` (`red_*`) | Returns current localized/manual regions and hashes (`403` cross-user blocked). |
| `PATCH /api/v1/pii/redaction/{redaction_id}/regions` | Bearer | JSON: `{"selected_region_ids"?, "select_all"?, "add_manual_boxes"?, "remove_region_ids"?}` | Updates selection or adds/removes manual boxes; returns `409 DUPLICATE_REDACTION_REGION` on duplicate boxes and updates `plan_sha256`. |
| `GET /api/v1/pii/redaction/{redaction_id}/preview` | Bearer | Query: `page` (`>=1`), `kind` (`original` \| `proposed`), `show_boxes` (`bool`) | Returns `image/png` preview of the page with overlay boxes or proposed blackouts. |
| `POST /api/v1/pii/redaction/{redaction_id}/generate` | Bearer | JSON: `{"confirmed": true, "expected_original_sha256", "expected_plan_sha256", "export_format"?}` | Verifies `confirmed=true` and SHA-256 hashes (`409 STALE_REDACTION_APPROVAL`), applies permanent PDF/raster scrubbing, runs automated verification (`422` if failed). |
| `GET /api/v1/pii/redaction/{redaction_id}/download` | Bearer | Path: `redaction_id` | Streams verified redacted file (`application/pdf`, `image/png`, or `image/tiff`) with `Content-Disposition: attachment`. |
| `DELETE /api/v1/pii/redaction/{redaction_id}` | Bearer | Path: `redaction_id` | Purges transient redaction buffers from memory. |

---

## 6. Stage 3 Resumable Document Analysis (`backend/routes/analysis.py`)

All `/api/v1/analysis/{workflow_id}*` calls require `X-Workflow-Token` (plus Bearer auth when `ALLOW_LEGACY_DEV_SESSIONS=false`).

| Method & Path | Request Format | Purpose & Notes |
|---|---|---|
| `POST /api/v1/analysis/start` | `multipart/form-data`: `file`, `masking_mode`?, `mask_dates`?, `mask_institution_names`?, `caller_redactions`? | Runs Stage 1 & Stage 2 once, drops raw text, returns `workflow_id` & single-disclosure `workflow_access_token`, pauses at Checkpoint A. |
| `GET /api/v1/analysis/{workflow_id}` | Path: `workflow_id` | Returns current status, completed steps, extraction, validation, and summary status (`410` on TTL expiry). |
| `GET /api/v1/analysis/{workflow_id}/review` | Path: `workflow_id` | Returns exact sanitized outbound payload (`Checkpoint A` or `Checkpoint B`), `payload_sha256`, `permitted_operation`, and warnings. |
| `POST /api/v1/analysis/{workflow_id}/authorize` | JSON: `{"approved", "expected_payload_sha256", "checkpoint"?, "expected_operation"?, "additional_redactions"?, "manual_document_type"?, "confirm_semantic_suggestion"?}` | Verifies exact SHA-256 (`409` mismatch/concurrent lock). `additional_redactions` mutates payload and requires fresh `/review`. Rejection returns `partial_success`. |
| `POST /api/v1/analysis/{workflow_id}/confirm-classification` | JSON: `{"confirm_suggested_label", "manual_document_type"?}` | Confirms semantic fallback suggestion or supplies manual category when `workflow_status == "awaiting_classification_confirmation"`. |
| `DELETE /api/v1/analysis/{workflow_id}` | Path: `workflow_id` | Purges transient session memory (`external_transmission_recallable=false`). |

---

## 7. Stage 4 RAG Indexing, Search & Grounded Q&A (`backend/routes/rag.py`)

Requires `RAG_ENABLED=true`. Owner scope derives from Bearer `auth.user_id` (legacy `POST /api/v1/rag/session` returns `403 LEGACY_DEV_SESSIONS_DISABLED` when `ALLOW_LEGACY_DEV_SESSIONS=false`).

| Method & Path | Request Format | Purpose & Notes |
|---|---|---|
| `POST /api/v1/rag/session` | JSON (optional) | Disabled by default (`403` when `ALLOW_LEGACY_DEV_SESSIONS=false`). |
| `POST /api/v1/rag/documents` | `multipart/form-data`: `file`, `document_category`? | Extracts, classifies, PII-masks per page, chunks, embeds (384-D MiniLM), and indexes in PostgreSQL/pgvector (`is_duplicate` reported). |
| `GET /api/v1/rag/documents` | — | Lists indexed documents strictly within the caller's owner scope. |
| `GET /api/v1/rag/documents/{document_id}` | Path: `document_id` | Returns document metadata (`404` if missing or owned by another user). |
| `DELETE /api/v1/rag/documents/{document_id}` | Path: `document_id` | Deletes document + cascaded `document_chunks` and invalidates affected pending Q&A preparations. |
| `POST /api/v1/rag/search` | JSON: `{"query", "top_k"?, "min_score"?, "max_context_chars"?, "document_id"?, "document_category"?}` | Runs owner-scoped exact pgvector cosine search (`<=>`) with zero LLM calls (`scores_calibrated: false`). |
| `POST /api/v1/rag/qa/prepare` | JSON: `{"question", "top_k"?, "min_score"?, "max_context_chars"?, "document_id"?, "document_category"?, "caller_redactions"?}` | Masks question, retrieves masked chunks, strips filenames, returns `preparation_id` & `payload_sha256` (or local `insufficient_evidence`). |
| `POST /api/v1/rag/qa/{preparation_id}/authorize` | JSON: `{"approved", "expected_payload_sha256"}` | Single-use SHA-256 + live DB integrity check -> grounded Gemini Q&A (`GENAI_ENABLED=true`) + citation verification. |
| `DELETE /api/v1/rag/qa/{preparation_id}` | Path: `preparation_id` | Cancels a pending Q&A preparation (`409` if in flight). |

---

## 8. Stage 5 Agentic Workflows (`backend/routes/agents.py`)

Requires `AGENT_ENABLED=true`. Owner scope derives from Bearer `auth.user_id` (`POST /api/v1/agents/session` returns `403` when `ALLOW_LEGACY_DEV_SESSIONS=false`).

| Method & Path | Request Format | Purpose & Notes |
|---|---|---|
| `POST /api/v1/agents/session` | JSON (optional) | Disabled by default (`403` when `ALLOW_LEGACY_DEV_SESSIONS=false`). |
| `POST /api/v1/agents/workflows` | `application/json` (`AgentWorkflowStartRequest`) **or** `multipart/form-data` (`file` + form options) | Starts bounded 9-node LangGraph workflow across 9 intents; pauses at `awaiting_approval` before any ADK or Gemini transmission. |
| `GET /api/v1/agents/workflows/{workflow_id}` | Path: `workflow_id` | Returns owner-scoped workflow status and privacy-safe results (`response_model_exclude_none=True`). |
| `GET /api/v1/agents/workflows/{workflow_id}/review` | Path: `workflow_id` | Inspects exact pending outbound payload, `payload_sha256`, `checkpoint_id`, `gate_type`, and TTL before approval. |
| `POST /api/v1/agents/workflows/{workflow_id}/resume` | JSON: `{"approved", "expected_payload_sha256", "manual_category_override"?, "confirm_semantic_suggestion"?, "additional_redactions"?}` | Verifies SHA-256 (`409` mismatch), concurrency lock (`409`), and TTL (`410`); `additional_redactions` requires fresh `/review`. |
| `DELETE /api/v1/agents/workflows/{workflow_id}` | Path: `workflow_id` | Cancels workflow and scrubs LangGraph checkpoints, Stage 3 child sessions, and transient artifacts immediately. |
