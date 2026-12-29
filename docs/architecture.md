# DocuMind — System Architecture

> Open [architecture.html](architecture.html) in a web browser for the interactive, zoomable system diagram (themes, component details, and export controls). Static image: [assets/architecture/system_architecture.png](assets/architecture/system_architecture.png).

---

## 1. High-Level Design

DocuMind uses a decoupled three-tier architecture running a single-worker FastAPI backend, a Streamlit frontend, and PostgreSQL 16 + `pgvector`:

1. **Frontend (`frontend/`):** Modular Streamlit (`1.68.0`) web app with 9 pages communicating solely with FastAPI over Bearer-authenticated `httpx` requests (`DocuSafeAPIClient`). It performs zero ML inference, DB access, or direct Gemini API calls.
2. **Backend & ML (`backend/`, `ml/`):** Single-worker FastAPI (`0.165.2`) server with pre-parser ASGI body-limit middleware, bounded `asyncio.Semaphore` concurrency pools (`ocr=1`, `pii=1`, `genai=2`, `rag=2`, `agent=2`), background worker reaping, and isolated model caches.
3. **Storage & External Services:**
   - **PostgreSQL 16 + `pgvector`:** Stores user accounts (`users`), SHA-256 session digests (`auth_sessions`), sanitized activity logs (`document_history`), masked documents (`documents`), and 384-D vectors (`document_chunks`).
   - **Local Model Store (`models/`):** Classification models (`models/v2/` active, `models/v3/` experimental), fine-tuned DistilBERT PII weights (`models/pii/full/best_model/`), and `all-MiniLM-L6-v2` embeddings (`models/embeddings/all-MiniLM-L6-v2/`).
   - **Google Gemini API (`gemini-3.5-flash-lite`, optional):** Disabled by default (`GENAI_ENABLED=false`, `ADK_ENABLED=false`) and called only after explicit user approval of the sanitized SHA-256 payload.

Model and database lifecycles are isolated so a PostgreSQL or external AI outage does not stop local classification or PII endpoints from working (aside from the known offline startup bug noted in [model_evaluation.md](model_evaluation.md)).

---

## 2. API Limits, Authentication & Security Controls

Interactive endpoint docs are served by FastAPI at `/docs` (Swagger UI), `/redoc`, and `/openapi.json` under the `/api/v1` prefix. Key shared requirements:

- **Upload & Request Caps (`backend/main.py`, `backend/config.py`):**
  - Formats: `PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`/`TIF` (verified by magic bytes).
  - Limits: `10 MiB` per file (`11 MiB` ASGI cap), batch up to `5` files / `30 MiB` (`32 MiB` ASGI cap), `1 MiB` JSON text cap, `100,000` extracted characters, `20` pages, `25,000,000` image pixels, `60s` processing timeout.
- **Standardized Errors:** JSON `{"request_id", "error_code", "message"}` without raw PII or API keys. Common codes: `400` invalid file/payload, `401` auth required/invalid, `403` forbidden/cross-user/legacy dev disabled, `404` missing or non-owned, `409` duplicate box or stale SHA-256 approval/lock, `410` expired workflow TTL, `413` size exceeded, `415` unsupported media, `422` validation or failed redaction verification, `429` rate/capacity limit, `503` service/model unavailable, `504` timeout.
- **Authentication & Isolation (`backend/services/auth_service.py`):**
  - Argon2id password hashing (`argon2-cffi==25.1.0`), constant-time dummy verification for unknown emails, login rate limiting (`5` attempts / `60s` → `429`), opaque Bearer tokens stored only as SHA-256 digests (`3600s` TTL).
  - `ALLOW_LEGACY_DEV_SESSIONS=false` by default. Server-side ownership uses `auth.user_id` (`extra="forbid"` rejects caller-supplied `owner_id`).
  - Password rotation or logout revokes active sessions and clears transient analysis, Q&A, agent, and redaction buffers without deleting indexed library documents.
- **Secrets, Caching & Temp Hygiene:**
  - `GOOGLE_API_KEY` and `RAG_DATABASE_URL` use Pydantic `SecretStr` and are scrubbed from error messages (`AIza...`, Bearer tokens, DSNs). External tracing (`LANGCHAIN_TRACING_V2`, `LANGSMITH_TRACING`, `OTEL_SDK_DISABLED`) is forcibly disabled.
  - Sensitive routes return `Cache-Control: no-store` and `Pragma: no-cache`, plus `X-Request-ID`.
  - Temporary uploads (`tempfile.mkstemp(prefix="docusafe_")`) are unlinked on exit or by the shielded `active_workers` reaper after worker cancellation/timeout.
  - Frontend restricts backend URL overrides via `is_trusted_backend_url()` and HTML-escapes untrusted text before highlighting PII spans.

---

## 3. Document Processing, OCR & Classification

Implemented in `backend/services/document_service.py`, `ml/ocr_quality.py`, `ml/preprocess.py`, `ml/structural.py`, and `ml/rejection.py`:

- **Native Digital PDFs:** PyMuPDF (`pymupdf`) word-level baseline clustering (`±4.5 pt`) and column-gutter splitting (`>12.0 pt`) repairs scrambled internal PDF reading order while preserving exact character offsets and per-page text (`pdf_stream_reading_order_repaired`).
- **Quality-Aware OCR:** Scanned PDFs and images run single-pass Tesseract TSV (`--psm 3 tsv`) via cancellable `subprocess.Popen`. `assess_image_quality()` checks resolution, blur, contrast, brightness, skew, and noise. Clean scans do `0` retries; degraded scans run **at most 1 bounded retry** with only indicated transforms (`upscale`, `deskew`, `denoise`, `illumination_normalize`, `contrast_stretch`, `sharpen`), accepting the retry only if composite quality improves.
- **Dual Outputs:** Unmasked `raw_text` feeds PII detection and coordinate localization; NFKC-normalized and regex-masked `cleaned_text` feeds document classification.
- **Classification & Structural Guards (`models/v2/` active, `models/v3/` optional):** Word TF-IDF (1,2-grams, 20k features) + temperature-scaled Logistic Regression (`T=0.1202`), cosine similarity thresholds (`max_prob=0.70`, `margin=0.05`, `soft_prob=0.95`, `min_max_train_similarity=0.12`), and `evaluate_structural_conflict()`, which rejects strong contradictions (e.g., correspondence structure predicted as `Form`) to `Unknown` with `manual_review_recommended=True`.

---

## 4. PII Detection, Masking & Permanent Redaction

- **Text Detection & Masking (`ml/pii/masking.py`, `ml/pii/hybrid.py`, `ml/pii/contextual.py`):**
  - Fine-tuned `distilbert-base-cased` (FP32, `max_length=384`, `stride=64`) detects 9 canonical categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`).
  - `hybrid_default` adds deterministic repairs/validators (`EMAIL` boundaries, Luhn `CREDIT_CARD`, IBAN Mod-97, Verhoeff `AADHAAR`, `PAN`, `UPI_ID`).
  - `hybrid_document_aware` (API default) adds layout-aware contextual rules and conservative fee/scheme/institution false-positive suppression while flagging ambiguous cases for manual review.
  - Supports `entity_replacement`, `partial_masking` (retains partial linkage characters; not anonymization), and `complete_redaction`. Metadata endpoints (`/api/v1/pii/detect`) never return raw sensitive substrings.
- **Permanent PDF & Image Redaction (`ml/pii/redaction.py`, `backend/services/redaction_service.py`):**
  - Maps detected spans to normalized `[x0, y0, x1, y1]` boxes (with inverse OCR transform mapping for preprocessed scans). Users review/toggle boxes or draw manual boxes via the Streamlit Custom Components v2 canvas (`frontend/components/redaction_canvas.py`), with duplicate rejection (`409 DUPLICATE_REDACTION_REGION`, `DUPLICATE_RECT_COORD_TOLERANCE=0.004`, `DUPLICATE_RECT_MIN_IOU=0.92`, allowing intentional partial overlaps).
  - **Digital PDFs:** PyMuPDF permanently removes text glyphs, overlapping images, annotations, widgets, URI links, Info metadata, XMP XML, and attachments (`garbage=4, deflate=True, clean=True`).
  - **Scanned PDFs & Images:** Normalizes EXIF orientation, burns opaque black pixels directly into RGB frames, and strips EXIF/PNG metadata chunks.
  - **Fail-Closed Verification:** `verify_redacted_document()` checks page count, metadata removal, extractable text/links inside approved boxes, solid black pixels, and targeted OCR spot-checks. Residual exposure escalates affected PDF pages to rasterized sanitization; unresolved failures block download (`422 REDACTION_VERIFICATION_FAILED`). Output explicitly states **"Verification Passed (Selected Regions)"** (`all_document_pii_guaranteed_removed=false`).

---

## 5. Generative AI Analysis, RAG & Agent Orchestration

- **Structured Analysis (`ml/genai/`):** Single-pass local extraction, classification, and `entity_replacement` masking plus secondary reference sanitization (`[DOCUMENT_REF]`, `[PAYMENT_REF]`, `[ACCOUNT_REF]`). Pauses for **User Approval** (`X-Workflow-Token` + SHA-256 digest) before optional semantic fallback, category-specific Pydantic extraction, deterministic Python `Decimal` arithmetic/date/evidence validation, and optional summary generation (`is_deterministic_validation_overridden=False`). Supplying `additional_redactions` mutates the payload and requires a fresh review.
- **RAG & Cited Q&A (`ml/rag/`):** Masks PII per page, splits with `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`, max `256` chunks/doc, `max_seq_length=256` token guard), embeds locally via offline 384-D `all-MiniLM-L6-v2`, and stores owner-scoped vectors in PostgreSQL + `pgvector`. Retrieval uses exact cosine search (`<=>`, `top_k=5`, `min_score=0.30`). Q&A strips filenames, wraps context in `<RETRIEVED_CONTEXT_UNTRUSTED>`, requires single-use SHA-256 user approval plus live DB integrity check, and deterministically downgrades fabricated citations to `insufficient_evidence`.
- **Agent Workflows (`ml/agents/`):** Registers 9 non-destructive tools inside a 9-node compiled LangGraph `StateGraph` with `InMemorySaver` (metadata-only checkpoints; text stays in bounded RAM `AgentArtifactStore`). Limits: `max_tool_executions=8`, `120s` execution budget, `900s` approval TTL. Clear keyword requests route deterministically (`0` LLM calls); only ambiguous requests pause for optional recommend-only Google ADK intent interpretation (`tools=[]`, `max_adk_attempts=1`, `HttpRetryOptions(attempts=1)`).
- **Resilient Fallbacks (`ml/genai/client.py`):** SDK retries are pinned to `1` (`attempts=1`) to prevent retry multiplication. Application-level retries cap at `1 + min(genai_max_retries, 3)` with exponential backoff, jitter, and bounded `Retry-After` handling for transient errors only (`rate_limited`, `service_unavailable`, `connection_error`). Invalid keys/models, exhausted quotas, or outages degrade cleanly to `partial_success` or `unavailable` while keeping local outputs and retrieved masked evidence intact.

---

## 6. Database Schema & Migrations

Managed non-destructively in `ml/rag/database.py` via `schema_migrations`:
- `v1`: `documents`, `document_chunks` (`VECTOR(384)`, `ON DELETE CASCADE`).
- `v2`: `users` (UUID PK, Argon2id hash, JSONB preferences), `auth_sessions` (SHA-256 `token_digest`, `expires_at`, `revoked_at`), `document_history` (sanitized operation telemetry).

---

## 7. Security & Privacy Limitations

1. **Not guaranteed anonymization:** Automated PII detection has false negatives; `review_required=false` does not guarantee zero remaining PII, and `partial_masking` retains partial identifiers.
2. **Selected-region redaction boundary:** Verification guarantees removal only inside **approved bounding boxes** plus document-level metadata/attachments; unboxed regions remain untouched.
3. **Not certified for regulated production:** `production_approved = false` (not certified for HIPAA, GDPR, PCI-DSS, or FERPA).
4. **Irreversible external calls:** Once a user approves an outbound SHA-256 payload, the sanitized text is transmitted to Google Gemini (`external_transmission_recallable=false`).
5. **Single-worker local posture:** In-memory workflow/redaction buffers do not survive process restarts; TLS termination and distributed session stores are left to hosting infrastructure (optional Streamlit Community Cloud + Neon TLS via `DOCUSAFE_EMBEDDED_BACKEND=true`, `RAG_DB_SSLMODE=require`).
