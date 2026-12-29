# DocuMind — Security & Privacy Architecture

DocuMind is engineered around local-first processing, explicit human authorization before any external AI transmission, strict owner isolation, and defense-in-depth safeguards. **However, DocuMind is a non-commercial academic/portfolio system (`production_approved = false`) and does not claim regulatory compliance or guaranteed 100% anonymization.**

---

## 1. Implemented Security & Privacy Mechanisms

### Authentication & Password Protection (`backend/services/auth_service.py`)
- **Argon2id Password Hashing:** Passwords are hashed using `argon2-cffi==25.1.0` (`PasswordHasher`), supporting long passphrases (>100 characters) without truncation.
- **Constant-Time & Rate-Limited Login:** Failed logins trigger sliding-window rate limiting (`5` attempts per `60s` -> `429 AUTH_RATE_LIMITED`). Non-existent emails execute dummy Argon2 verification to mitigate timing user-enumeration and return generic `401 INVALID_CREDENTIALS`.
- **Token Digest Storage:** Opaque Bearer session tokens are never persisted in plaintext; PostgreSQL `auth_sessions` stores only SHA-256 `token_digest` values (`expires_at` default `3600s`).
- **Password Rotation Revocation:** `POST /api/v1/auth/change-password` revokes all active sessions for the user and triggers invalidation callbacks across Stage 3, Stage 4, Stage 5, and Stage 6 redaction stores.

### User & Session Isolation
- **Authenticated Ownership (`ALLOW_LEGACY_DEV_SESSIONS=false` default):** Legacy ephemeral `dev_owner_*` sessions are disabled by default (`403 LEGACY_DEV_SESSIONS_DISABLED`). All Stage 1–6 endpoints require Bearer auth when disabled, and Stage 3–6 endpoints resolve `owner_id = str(auth.user_id)` server-side (`extra="forbid"` rejects caller-supplied `owner_id`).
- **Cross-User Blocking:** Accessing another user's document, redaction session, Q&A preparation, or agent workflow returns `403` / owner-scoped `404`.
- **Frontend URL & XSS Controls:** `frontend/config.py` (`is_trusted_backend_url`) restricts backend URL overrides to localhost or configured origins; `frontend/utils/formatting.py` (`build_highlighted_pii_html`) HTML-escapes untrusted text before wrapping verified spans in `<mark>` tags; tokens/passwords are never placed in URLs, rendered HTML, or logs.

### Local PII Detection, Masking & Permanent Redaction
- **Local-Only Execution:** All text extraction (`PyMuPDF`, `Tesseract`), Stage 2 DistilBERT + hybrid/contextual PII detection, text masking (`entity_replacement`, `partial_masking`, `complete_redaction`), coordinate localization, and binary scrubbing run 100% locally with zero external API calls.
- **Metadata-Only `/detect`:** `POST /api/v1/pii/detect` returns offsets, categories, counts, and `review_required` flags—never raw sensitive substrings. All Stage 2–5 responses pass `assert_privacy_safe_payload()`.
- **Permanent Binary Redaction & Verification (`ml/pii/redaction.py`):**
  - Digital PDFs purge underlying glyphs, overlapping image pixels, line art, annotations, widgets, URI links, Info metadata, XMP streams, and embedded attachments (`garbage=4, deflate=True, clean=True`).
  - Scanned PDFs and images normalize EXIF orientation, burn solid opaque black pixels over RGB frames, and strip EXIF/PNG metadata chunks.
  - **Fail-Closed Selected-Region Verifier (`verify_redacted_document`):** Checks page counts, metadata removal, extractable text/links inside approved PDF rectangles, solid black pixels, and targeted OCR spot-checks. Residual PDF exposure automatically triggers raster escalation (`hybrid_native_and_raster_pdf`); unresolved failure blocks download with HTTP `422 REDACTION_VERIFICATION_FAILED`.
  - **Honest Verification Scope:** UI and API responses explicitly report **"Verification Passed (Selected Regions)"** (`all_document_pii_guaranteed_removed=false`).

### Human-in-the-Loop Approval & SHA-256 Authorization
- **Two-Stage External Sanitization (`ml/genai/privacy.py`):** Before external Gemini calls, text undergoes Stage 2 `entity_replacement` masking plus secondary reference sanitization (`[DOCUMENT_REF]`, `[PAYMENT_REF]`, `[ACCOUNT_REF]`), and identifying filenames are omitted from RAG Q&A and ADK payloads.
- **Explicit SHA-256 Checkpoints:** Every external AI path—`stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`, and `adk_intent_interpretation`—pauses (`awaiting_approval` / `awaiting_privacy_review`) and requires server-side constant-time (`hmac.compare_digest`) verification against the exact `payload_sha256` inspected at `/review`.
- **Single-Use & Anti-Tamper Guards:** Authorizations are single-use, non-transferable across checkpoints (Checkpoint A's hash is rejected at Checkpoint B), protected by per-workflow concurrency locks (`409`), and invalidated immediately if `additional_redactions` mutate the payload (`fresh_review_required=True`) or if indexed source documents are modified/deleted.
- **Prompt Injection Defense:** Untrusted document text and retrieved RAG chunks are wrapped in `<DOCUMENT_DATA_UNTRUSTED>` / `<RETRIEVED_CONTEXT_UNTRUSTED>` delimiters with closing-tag escaping, and external citations are deterministically verified against retrieved chunks (`chunk_id`, `document_id`, quote).

### API Key Protection, Cache Hygiene & Resource Limits
- **Secret Handling:** `GOOGLE_API_KEY` and `RAG_DATABASE_URL` use Pydantic `SecretStr` in gitignored `.env`, never serialized into API responses or frontend code (`test_stage6_frontend.py` enforces zero secret tokens in `frontend/`), and scrubbed from exception messages (`AIza...`, Bearer tokens, PostgreSQL DSNs). External tracing (`LANGCHAIN_TRACING_V2`, `LANGSMITH_TRACING`, `OTEL_SDK_DISABLED`) is forcibly disabled.
- **No-Store Caching & Temporary File Cleanup:** Sensitive endpoints emit `Cache-Control: no-store` and `Pragma: no-cache`. Temporary upload files use `tempfile.mkstemp(prefix="docusafe_")` and are unlinked on exit or by the shielded `active_workers` reaper after OCR/worker termination. Logout, `Clear & Purge`, TTL expiration (`900s`), and FastAPI shutdown wipe transient in-memory workflow buffers.
- **Rate Limits, Retries & Local Fallback:** Pre-parser ASGI byte limits (`11 MiB` single, `32 MiB` batch, `1 MiB` JSON), bounded semaphores (`ocr=1`, `pii=1`, `genai=2`, `rag=2`, `agent=2`), SDK retry suppression (`attempts=1`) with bounded deadline-aware backoff (`ml/genai/client.py`), and graceful local fallback (`partial_success` / `unavailable`) preserving Stage 1, Stage 2, and retrieved masked chunks when external AI is disabled or unavailable.

---

## 2. Residual Risks & Explicit Non-Claims

1. **Not Guaranteed Anonymization:** Automated DistilBERT + hybrid PII detection (`81.25%` combined micro-F1 on frozen synthetic benchmarks; lower on unseen noisy scans or non-Verhoeff synthetic IDs) can miss sensitive entities (false negatives). `review_required=false` does **not** prove zero remaining PII, and `partial_masking` retains linkage identifiers.
2. **Selected-Region Redaction Boundary:** Permanent redaction verification confirms removal of the **approved bounding boxes** and document-level metadata/attachments; any PII outside detected or manually drawn boxes remains untouched unless selected by the reviewer.
3. **Not Certified for Regulated Production Workloads:** `production_approved` is `false`. DocuMind is not certified for HIPAA, GDPR, PCI-DSS, or FERPA compliance.
4. **Local Transport & Storage Posture:** Default configuration targets `127.0.0.1` single-worker execution without built-in TLS termination or distributed Redis session/rate-limit stores. Optional Streamlit Community Cloud + Neon PostgreSQL deployment uses `DOCUSAFE_EMBEDDED_BACKEND=true`, `RAG_DB_SSLMODE=require`, and Streamlit Secrets, while preserving `DOCUSAFE_*` variable names and `docusafe_` temp prefixes for compatibility.
5. **External Gemini Data Processing:** Once a human explicitly approves an outbound SHA-256 payload, the sanitized payload is transmitted to Google's Gemini API (`external_transmission_recallable=false`).
