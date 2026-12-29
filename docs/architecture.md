# DocuMind — System Architecture

> **Interactive & Static Architecture Diagrams:** Open [architecture.html](../architecture.html) directly in a web browser for the interactive, zoomable system architecture diagram (generated with Archify), featuring Light/Dark themes, Semantic Lens filtering, component details, and export controls. A high-resolution static preview is also available at [assets/architecture/system_architecture.png](assets/architecture/system_architecture.png).

---

## 1. Overall System Architecture

DocuMind is structured as a decoupled three-tier local architecture running on a single-worker FastAPI backend, a Streamlit frontend client, and a PostgreSQL 16 + `pgvector` database, backed by locally cached ML/DL/embedding artifacts and optional outbound calls to Google Gemini:

1. **Presentation Tier (`frontend/`):** A modular Streamlit (`1.68.0`) web application communicating exclusively with FastAPI over Bearer-authenticated `httpx` requests (`DocuSafeAPIClient`). The frontend performs **zero** local ML inference, model loading, database access, or direct Gemini API calls.
2. **Application & AI Service Tier (`backend/` and `ml/`):** A single-worker FastAPI (`0.165.2`) server with pure ASGI pre-parser body-limit middleware, bounded `asyncio.Semaphore` concurrency pools (`ocr`, `pii`, `genai`, `rag`, `agent`), background worker drainage/reaping, and lazy/singleton CPU model caches.
3. **Persistence & External Tier:**
   - **PostgreSQL 16.16 + `pgvector 0.8.6`:** Stores authenticated user accounts (`users`), hashed session tokens (`auth_sessions`), audit activity ledgers (`document_history`), masked document metadata (`documents`), and 384-D vector chunks (`document_chunks`).
   - **Local Model & Artifact Store (`models/`):** Stores Stage 1 `v2` (`models/v2/`, active) and `v3` (`models/v3/`, experimental candidate) pipelines, Stage 2 DistilBERT PII weights (`models/pii/full/best_model/`), and Stage 4 `all-MiniLM-L6-v2` embeddings (`models/embeddings/all-MiniLM-L6-v2/`).
   - **Google Gemini API (`gemini-3.5-flash-lite`, optional):** Accessed only when `GENAI_ENABLED=true` (or `ADK_ENABLED=true` for ADK intent interpretation) and only after explicit server-verified human SHA-256 authorization.

---

## 2. Frontend and Backend Responsibilities

### Frontend (`frontend/`)
- **Entry & Shell (`frontend/app.py`, `frontend/components/layout.py`, `frontend/config.py`):** Manages page routing across 9 views (`dashboard`, `classification`, `privacy`, `analysis`, `library`, `chatbot`, `agent`, `settings`, `auth`), validates active Bearer sessions against `GET /api/v1/auth/me` on render, enforces route gating before rendering workspace views, and renders the collapsible `254px <-> 74px` icon-rail sidebar.
- **API Client (`frontend/services/api_client.py`):** Attaches `Authorization: Bearer <token>` and workflow/session headers, parses structured `ErrorResponse` JSON, restricts backend URL overrides via `is_trusted_backend_url` (localhost/configured origin only), and never auto-retries state-changing `POST`/`PATCH`/`DELETE` or Gemini-triggering endpoints.
- **Interactive Redaction Canvas (`frontend/components/redaction_canvas.py`):** Streamlit Custom Component v2 (`st.components.v2.component`, `isolate_styles=True`) overlaying an HTML5 canvas 1:1 over page preview PNGs using Pointer Events and `ResizeObserver` to capture normalized `[x0, y0, x1, y1]` manual redaction boxes.

### Backend (`backend/`)
- **ASGI Middleware (`backend/main.py` — `RequestContextAndBodyLimitMiddleware`):** Attaches `X-Request-ID`, enforces `Cache-Control: no-store` and `Pragma: no-cache` on sensitive prefixes (`/auth`, `/classify`, `/pii`, `/documents/process`, `/genai`, `/analysis`, `/rag`, `/agents`), and checks `Content-Length` plus streaming chunk byte counts **before** multipart disk spooling (`11 MiB` single upload, `32 MiB` batch, `1 MiB` JSON).
- **Bounded Execution & Worker Safety:** Runs CPU-bound OCR, DistilBERT, embedding, and Gemini/ADK calls via `asyncio.to_thread` guarded by semaphores (`max_concurrent_ocr=1`, `max_concurrent_pii=1`, `max_concurrent_genai=2`, `max_concurrent_rag=2`, `max_concurrent_agents=2`). On `TimeoutError` or `CancelledError`, a shielded reaper task (`active_workers`) withholds semaphore release and temp-file deletion until the underlying worker thread exits.

---

## 3. ML and DL Model Integration

| Component | Module | Artifact Path & Integrity | Runtime Behavior |
|---|---|---|---|
| **Stage 1 Classifier (`v2` active)** | `backend/services/model_service.py`, `ml/rejection.py` | `models/active_model.json` -> `models/v2/` (SHA-256 verified at startup) | Loaded once in lifespan; word TF-IDF (1,2-grams, 20k features) + temperature-scaled Logistic Regression (`T=0.1202`) + cosine similarity index + `ml/structural.py` conflict checks. |
| **Stage 1 Candidate (`v3`, inactive)** | `ml/predict_v3.py`, `ml/manage_active_model.py` | `models/v3/` | Opt-in via `EXPECTED_ACTIVE_VERSION=v3` and manifest activation; preserved for comparison/rollback. |
| **Stage 2 PII Detector** | `backend/services/pii_service.py`, `ml/pii/masking.py`, `ml/pii/hybrid.py`, `ml/pii/contextual.py` | `models/pii/full/best_model/` (FP32 `model.safetensors`, SHA-256 `a350ac38...`) | Singleton CPU cache (`torch.set_num_threads(2)`), sliding windows (`max_length=384`, `stride=64`), default `hybrid_document_aware` profile (with `hybrid_default` & `neural_fallback` options). |
| **Stage 4 Local Embeddings** | `ml/rag/embeddings.py` | `models/embeddings/all-MiniLM-L6-v2/` (rev `1110a243...`) | Offline `SentenceTransformer` (`local_files_only=True`, `384`-D L2-normalized vectors, `max_seq_length=256`, `batch_size=8`, `cpu_threads=2`). |

Stage 1, Stage 2, and Stage 4 model lifecycles are isolated: a PostgreSQL or Stage 4/5 failure never prevents Stage 1 or Stage 2 endpoints from serving requests.

---

## 4. Document Processing, OCR, and Classification Pipeline

Implemented in `backend/services/document_service.py`, `ml/ocr_quality.py`, `ml/preprocess.py`, `ml/structural.py`, and `ml/rejection.py`:

1. **Upload Validation (`backend/utils/file_validation.py`):** Streams uploads into a transient `tempfile` while enforcing extension allowlists (`pdf`, `png`, `jpg`, `jpeg`, `tiff`, `tif`), magic-byte signatures, single-file size (`10 MiB`), page cap (`20` pages), and image pixel cap (`25,000,000` pixels).
2. **Native PDF Layout Extraction:** Digital PDF pages with usable text use PyMuPDF (`pymupdf`) word-level baseline clustering (`±4.5 pt`) and column-gutter splitting (`>12.0 pt`) to repair scrambled internal PDF stream order (`pdf_stream_reading_order_repaired`) while preserving exact character offsets and per-page `raw_page_texts`.
3. **Quality-Aware OCR & Bounded Retry (`ml/ocr_quality.py`):**
   - Scanned PDF pages and raster images (`PNG`, `JPG`, `TIFF`) run single-pass Tesseract TSV (`--psm 3 tsv`) via cancellable `subprocess.Popen` (`_run_tesseract_cancellable`, polled every `50 ms` for timeout/cancellation).
   - `assess_image_quality()` evaluates resolution, blur (Laplacian variance), contrast, brightness, projection skew, and noise. Clean scans perform `0` retries. Degraded or low-confidence scans execute **at most 1 bounded retry** using only indicated transforms (`upscale`, `deskew`, `denoise`, `illumination_normalize`, `contrast_stretch`, `sharpen`), accepting the retry only if composite confidence/token/structure metrics improve (`should_accept_enhanced_ocr`).
4. **Dual Text Products (`ExtractedDocument`):** Produces `raw_text` (and `raw_page_texts` + `page_localization_data`) for Stage 2 PII detection/redaction, and `cleaned_text` (`NFKC` + conservative regex masking via `clean_and_mask_text()`) for Stage 1 classification.
5. **Classification & Structural Guard (`ml/rejection.py`, `ml/structural.py`):** Evaluates calibrated probabilities, probability margin (`0.05`), soft threshold (`0.95`), and cosine training similarity (`0.12`). `evaluate_structural_conflict()` detects strong structural contradictions (e.g., `Letter` correspondence structure predicted as `Form` or `Resume`, or CV section hierarchy predicted as `Letter`), converting conflicting predictions to `Unknown` with `manual_review_recommended=True`.

---

## 5. PII Detection, Text Masking, and Permanent Redaction Workflow

### Text-Level PII Detection & Masking (`ml/pii/masking.py`)
1. `PIIMaskingService` runs DistilBERT + `hybrid_document_aware` (or `hybrid_default` / `neural_fallback`) on unmasked `raw_text`, detecting 9 canonical categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) plus Indian extensions (`AADHAAR` via Verhoeff checksum, `PAN`, `UPI_ID`).
2. Overlapping spans are deterministically merged (`_merge_covered_intervals`) by category specificity, and optional `reviewed_spans` overrides (`add`, `replace`, `relabel`, `suppress`, `reject`) are applied.
3. Supports `entity_replacement` (`[PERSON]`), `partial_masking` (`r***@example.com`, `********1223`), and `complete_redaction` (`[REDACTED]`). Metadata outputs pass `assert_privacy_safe_payload()` so raw PII substrings are never logged or returned in `/detect` metadata.

### Permanent PDF & Image Redaction (`ml/pii/redaction.py`, `backend/services/redaction_service.py`)
1. **Prepare (`POST /api/v1/pii/redaction/prepare`):** Extracts page text and word coordinates (PyMuPDF word spans for native PDFs; EXIF-transposed canonical coordinates + `map_box_from_ocr_to_original` inverse transforms for preprocessed OCR pages). `localize_pii_entities()` maps character spans to normalized `[x0, y0, x1, y1]` rectangles (`unresolved_regions` surfaced if unmappable). Computes `original_sha256` and `plan_sha256`.
2. **Review & Edit (`PATCH .../regions`, `GET .../preview`):** Users toggle auto-detected regions, add/undo manual boxes (with duplicate-rectangle rejection `409 DUPLICATE_REDACTION_REGION`, `DUPLICATE_RECT_COORD_TOLERANCE=0.004`, `DUPLICATE_RECT_MIN_IOU=0.92`, allowing intentional partial overlaps), and inspect on-demand `original` vs `proposed` PNG previews (`render_page_preview_png`).
3. **Permanent Scrubbing & Verification (`POST .../generate`, `GET .../download`):**
   - *Digital PDFs:* Applies PyMuPDF `add_redact_annot` + `apply_redactions` (purging underlying text glyphs, overlapping image pixels, line art, annotations, widgets, and URI links) and strips Info metadata, XMP XML, and attachments (`garbage=4, deflate=True, clean=True`).
   - *Scanned PDFs & Images:* Burns solid opaque black rectangles directly into RGB pixels, strips EXIF/PNG metadata chunks (preserving structural TIFF tags), and writes `sanitized_rasterized_pdf` or sanitized PNG/TIFF/PDF.
   - *Fail-Closed Verifier (`verify_redacted_document`):* Verifies page counts, metadata removal, zero extractable text or links inside approved PDF regions, solid black pixels, and targeted OCR spot-checks. Residual PDF exposure automatically escalates affected pages to rasterized sanitization (`hybrid_native_and_raster_pdf`); if verification still fails, generation blocks with HTTP `422 REDACTION_VERIFICATION_FAILED`.

---

## 6. Generative AI Analysis Workflow (Stage 3)

Implemented in `ml/genai/` and `backend/services/genai_service.py` via `DocumentAnalysisService`:

1. **Single-Pass Local Preparation (`POST /api/v1/analysis/start`):** Extracts text once, runs Stage 1 `v2` and Stage 2 `hybrid_document_aware` masking (`entity_replacement`), applies secondary external-reference sanitization (`sanitize_external_references` -> `[DOCUMENT_REF]`, `[PAYMENT_REF]`, `[ACCOUNT_REF]`), drops raw text from memory, and pauses at **Checkpoint A** (`awaiting_privacy_review`).
2. **Checkpoint A Authorization (`GET /review` -> `POST /authorize`):** Caller inspects the exact sanitized text and `payload_sha256`. Supplying `additional_redactions` mutates the payload and forces a fresh `GET /review` (`fresh_review_required=True`). Declining preserves local Stage 1+2 outputs as `partial_success`.
3. **Optional Semantic Fallback (`ml/genai/classifier.py`):** If Stage 1 accepted a category, Gemini classification is bypassed (`0` calls). If Stage 1 returned `Unknown`, `GeminiStructuredClient` classifies inside `<DOCUMENT_DATA_UNTRUSTED>` tags and pauses at `awaiting_classification_confirmation` for explicit user confirmation or `manual_document_type` override.
4. **Structured Extraction & Deterministic Validation (`ml/genai/extractor.py`, `ml/genai/validator.py`):** Extracts into category-specific Pydantic schemas (`InvoiceExtraction`, `ReceiptExtraction`, `ResumeExtraction`, `LetterExtraction`, `FormExtraction`) preserving masked placeholders and verifying `supporting_evidence` verbatim substrings. `DocumentValidationService` runs deterministic Python `Decimal` arithmetic (currency-aware tolerances), chronological date checks, and form completeness checks (`consistent`, `incomplete`, `inconsistent`, `unsupported`).
5. **Checkpoint B & Summarization (`ml/genai/summarizer.py`):** Assembles the combined payload (`sanitized_text` + `extracted_fields` + `validation_report`), binds a fresh SHA-256 hash (blocking Checkpoint A hash reuse), and pauses at **Checkpoint B** (`awaiting_summary_authorization`) before generating `GeminiSummaryOutput` (`is_deterministic_validation_overridden=False`).

---

## 7. RAG Indexing and Retrieval Workflow (Stage 4)

Implemented in `ml/rag/` and `backend/services/rag_service.py`:

1. **Privacy-Safe Chunking (`ml/rag/chunking.py`):** `DocumentChunker` runs Stage 2 `hybrid_document_aware` masking per page (`ExtractedDocument.raw_page_texts`), splits with `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`, `min_chunk_chars=20`, `max_chunks_per_document=256`), enforces the `max_seq_length=256` token guard (`EmbeddingTokenLimitError` instead of silent truncation), and preserves authentic `page_number` and character offsets.
2. **Local Embedding & Persistence (`ml/rag/embeddings.py`, `ml/rag/indexing.py`, `ml/rag/repository.py`):** Generates 384-D L2-normalized vectors locally on CPU via `all-MiniLM-L6-v2` and stores masked documents/chunks in PostgreSQL (`documents` + `document_chunks` `VECTOR(384)`) with owner-scoped `(owner_id, content_hash)` deduplication and `ON DELETE CASCADE`.
3. **Semantic Retrieval (`ml/rag/retrieval.py`):** Executes owner-scoped exact pgvector cosine similarity search (`<=>`, no approximate HNSW/IVFFlat index) with `top_k=5` and `min_score=0.30` (explicitly marked `scores_calibrated=False`).
4. **Two-Step Grounded Q&A (`ml/rag/qa.py`):**
   - `POST /api/v1/rag/qa/prepare`: Masks PII in the user question, retrieves owner-scoped chunks, strips identifying filenames from the outbound payload, wraps chunks in `<RETRIEVED_CONTEXT_UNTRUSTED>`, computes `payload_sha256`, and creates a `900s` TTL preparation. If evidence is insufficient (`< min_score` or 0 chunks), it short-circuits cleanly without calling Gemini.
   - `POST /api/v1/rag/qa/{preparation_id}/authorize`: Performs constant-time single-use SHA-256 verification and live PostgreSQL document-integrity re-checks (invalidating if documents were deleted/modified). Calls `gemini-3.5-flash-lite` (when `GENAI_ENABLED=true`), verifies every returned `chunk_id`, `document_id`, and quote against retrieved evidence, downgrades fabricated citations to `insufficient_evidence`, and surfaces `conflicting_evidence` or `unavailable` fallback (preserving `sanitized_context`).

---

## 8. Agentic Orchestration: LangGraph & Google ADK (Stage 5)

Implemented in `ml/agents/` and `backend/services/agent_service.py`:

- **Controlled Tool Registry (`ml/agents/registry.py`, `ml/agents/tools.py`):** Registers 9 non-destructive Stage 1–4 tools (`classify_document`, `detect_pii`, `mask_pii`, `prepare_document_analysis`, `validate_document`, `index_document`, `search_documents`, `prepare_document_qa`, `list_documents`). Requests derive `owner_id` solely from server-verified `trusted_scope` (`extra="forbid"` rejects caller-supplied `owner_id`). Destructive deletion, shell, SQL, file I/O, and direct un-gated Gemini calls are excluded.
- **Transient Artifact Store (`AgentArtifactStore`):** Keeps raw/masked document text in bounded RAM so LangGraph's `InMemorySaver` checkpoints store only metadata, status, and SHA-256 hashes (never `sanitized_preview` or raw PII).
- **9-Node Compiled LangGraph `StateGraph` (`ml/agents/graph.py`, `ml/agents/nodes.py`, `ml/agents/router.py`, `ml/agents/workflow.py`):**
  - Nodes: `initialize_workflow` -> `determine_intent` -> `validate_request_and_permissions` -> `execute_selected_tools` -> `handle_classification_uncertainty` -> `prepare_human_approval` -> `resume_authorized_operations` -> `assemble_final_response` / `handle_errors_and_cleanup`.
  - Supports 9 canonical intent modes (`document_classification`, `privacy_inspection`, `privacy_masking`, `privacy_inspection_and_masking`, `document_analysis_and_validation`, `document_indexing`, `document_search`, `grounded_question_answering`, `combined_document_analysis`).
  - Uses `langgraph.types.interrupt(...)` and `Command(resume=...)` across up to 5 independent gates (`adk_intent_interpretation`, `stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`), enforcing `max_tool_executions=8`, `120s` active execution budget, `900s` approval TTL, daemon expiration reaper, and `checkpointer.delete_thread` cleanup.
- **Bounded Google ADK Intent Handling (`ml/agents/adk_agent.py`, `ml/agents/intent_service.py`):**
  - Explicit operations and clear keyword requests route deterministically in `router.py` with `0` ADK calls.
  - Only unresolved natural-language requests (when `ADK_ENABLED=true`) pause at `adk_intent_interpretation` after stripping PII, filenames, owner IDs, credentials, and document bodies.
  - `DocuSafeADKIntentAgent` wraps a single recommend-only `google.adk.agents.LlmAgent` (`tools=[]`, ephemeral `InMemorySessionService`, `OTEL_SDK_DISABLED=true`, `HttpRetryOptions(attempts=1)`), limited to `max_adk_attempts=1` per workflow. Outputs are strictly validated against `AgentToolRegistry` allowlists, never auto-authorize Stage 3/4 gates, and fall back cleanly to `clarification_required` on error/timeout.

---

## 9. PostgreSQL, Authentication, and Session Lifecycle

Implemented in `ml/rag/database.py` and `backend/services/auth_service.py`:

- **Versioned Non-Destructive Migrations (`schema_migrations`):**
  - `v1` (`stage4_documents_and_chunks`): `documents`, `document_chunks` (`VECTOR(384)`, `ON DELETE CASCADE`).
  - `v2` (`stage6_auth_users_sessions_and_history`): `users` (UUID PK, Argon2id `password_hash`, JSONB `preferences`), `auth_sessions` (SHA-256 `token_digest`, `expires_at`, `revoked_at`), and `document_history` (sanitized operation telemetry, `pii_entities_masked`, `chunk_count`).
- **Authentication & Isolation:** Argon2id hashing (`argon2-cffi==25.1.0`), constant-time dummy verification on unknown emails, sliding-window login rate limiting (`5` attempts / `60s` -> `429`), opaque Bearer tokens stored only as SHA-256 digests, and `ALLOW_LEGACY_DEV_SESSIONS=false` default.
- **Session Teardown:** Logging out (`POST /api/v1/auth/logout`) or rotating passwords (`POST /api/v1/auth/change-password`) revokes active sessions and fires registered callbacks to purge transient Stage 3 analysis, Stage 4 Q&A preparations, Stage 5 agent workflows, and Stage 6 redaction buffers without deleting persistent indexed `documents`.

---

## 10. External Dependencies & Local Fallback Mechanisms

- **External API Dependency:** Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai` for Stage 3/4 and `google-adk` for Stage 5 ADK) using `GOOGLE_API_KEY`. External LangChain/LangSmith/OTEL tracing is forcibly disabled (`LANGCHAIN_TRACING_V2=false`, `LANGSMITH_TRACING=false`, `OTEL_SDK_DISABLED=true`).
- **Resilient Retry & Failure Classification (`ml/genai/client.py`):** SDK retries are fixed at `1` (`attempts=1`) to prevent retry multiplication; application-level retry loops apply bounded exponential backoff + jitter (capped at `1 + min(genai_max_retries, 3)` total attempts) only to retryable transient errors (`rate_limited`, `service_unavailable`, `connection_error`) within `GENAI_TIMEOUT_SECONDS` while honoring bounded `Retry-After` headers and immediately failing non-retryable `configuration_error`, `quota_exhausted`, and `invalid_response` errors.
- **Local Fallbacks:** When `GENAI_ENABLED=false`, `ADK_ENABLED=false`, or upstream Gemini returns `401`/`403`/`404`/`429`/`503`/`504`, DocuMind degrades gracefully to `partial_success` or `unavailable` while preserving all local Stage 1 classification, Stage 2 PII masking, Stage 3 deterministic validation, Stage 4 retrieved masked chunks (`sanitized_context`), and Stage 5 explicit operation routing.
