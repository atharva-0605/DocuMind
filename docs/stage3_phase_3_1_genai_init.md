# DocuSafe AI — Stage 3, Phase 3.1: Gemini and LangChain Initialization (`PARTIAL GO`)

## 1. Phase Overview & Status

- **Decision:** **`PARTIAL GO`** (`production_approved = false`).
- **Why Partial:** Local GenAI initialization, LangChain + Gemini structured output client (`langchain==1.5.2`, `langchain-google-genai==4.5.4`), external-sharing reference sanitization, SHA-256 authorization binding, semantic classification fallback, and `5` comprehensive mocked/local unit & integration test suites are complete and passing. **Live Gemini API calls could not be verified** in this environment because local `GOOGLE_API_KEY` is unset and `GENAI_ENABLED` defaults to `false`.

---

## 2. Gemini & LangChain Configuration ([`ml/genai/config.py`](../ml/genai/config.py), [`ml/genai/client.py`](../ml/genai/client.py))

- **Installed Verified Packages:** `langchain==1.5.2`, `langchain-google-genai==4.5.4`, `google-genai==3.7.0`, `langchain-core==1.9.2` (`pip check` clean).
- **Environment Controls (`.env` / [`.env.example`](../.env.example)):**
  - `GENAI_ENABLED=false` (disabled by default; external calls strictly opt-in)
  - `GEMINI_MODEL=gemini-2.5-flash` (configurable Gemini Flash model identifier)
  - `GENAI_TIMEOUT_SECONDS=20.0` (bounded timeout `0.5–120.0s`)
  - `GOOGLE_API_KEY=` (stored via `SecretStr`, read from local `.env` only, never logged or committed to Git)
- **Tracing Disabled:** `disable_external_tracing_env()` forces `LANGCHAIN_TRACING_V2=false` and `LANGSMITH_TRACING=false` and strips tracing keys before client initialization or invocation.
- **Reusable Client (`GeminiStructuredClient`):** Uses `ChatGoogleGenerativeAI(..., temperature=0.0, timeout=..., max_retries=1)` with `.with_structured_output(...)` and wall-clock timeout enforcement, returning sanitized error strings (`GenAIDisabledError`, `GenAIConfigurationError`, `GeminiInvocationError`).

---

## 3. Privacy Preparation & Authorization Gate ([`ml/genai/privacy.py`](../ml/genai/privacy.py))

1. **Two-Layer Local Sanitization (`prepare_text_for_external_genai`):**
   - Runs Stage 2 `hybrid_document_aware` masking with **complete `entity_replacement`** (partial masking forbidden for external AI).
   - Applies a dedicated external-reference sanitizer (`sanitize_external_references`) masking `Voucher No` / `Receipt No` / `Challan No` / `Invoice No` / `Ref No` (`[DOCUMENT_REF]`), `Transaction ID` / `UTR` / `Payment Ref` / `Cheque No` / `IFSC` (`[PAYMENT_REF]`), and `Account Ref` / `Application No` (`[ACCOUNT_REF]`) while preserving document headings, fee descriptions (`Tuition Fees/26-27`), and monetary amounts (`47,500.00`).
   - Supports caller controls (`mask_dates=True`, `mask_institution_names=True`, `caller_redactions`) and warns explicitly if dates or institutional headers remain unmasked.
2. **Mandatory SHA-256 Authorization Binding (`authorize_external_payload`, `verify_transmission_authorization`):**
   - Blocks binary file payloads (`%PDF`, image magic bytes), missing caller confirmation (`reviewer_confirmed=True`), unresolved sensitive field concerns, and any post-authorization modification (`payload_sha256` mismatch raises `PrivacyAuthorizationError` prior to calling Gemini).

---

## 4. Semantic Classification Fallback ([`ml/genai/classifier.py`](../ml/genai/classifier.py))

- **Trigger Policy:** Invoked only when Stage 1 returns `Unknown`, Stage 1 rejects its candidate, or `force_semantic_review=True`. Accepted Stage 1 predictions bypass Gemini cleanly (`result_source="stage1_ml_accepted"`, `0` API calls).
- **Structured Output & Untrusted Data Guard (`GeminiSemanticOutput`):**
  - Canonical labels: `Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, `Unknown` (recognizing institutional fee receipts and payment vouchers as `Receipt` from document purpose without hardcoded layout rules or invented confidence percentages).
  - Wraps outbound text inside `<DOCUMENT_DATA_UNTRUSTED>...</DOCUMENT_DATA_UNTRUSTED>` (escaping closing tags) and validates non-empty `supporting_evidence`; invalid/empty/failing calls retain `Unknown` and preserve original Stage 1 labels & rejection reasons unchanged.

---

## 5. Verification Results & Limitations

- **Mocked / Local Functional Tests ([`tests/test_stage3_genai_init.py`](../tests/test_stage3_genai_init.py)):** `5 passed in 22.51s` (defaults/tracing/missing-key, privacy prep & caller controls, authorization gate & tampering/binary/unresolved blocking, all 7 fictional document types + accepted bypass + prompt-injection breakout resistance, and schema/evidence/timeout failures retaining `Unknown`).
- **Live Gemini Verification Status:** **Blocked** — `GOOGLE_API_KEY` is not configured in local `.env` and `GENAI_ENABLED=false` (no fabricated live Gemini claims).
- **Local Configuration Reminder (Never Paste Keys in Chat or Git):** To run live Gemini tests on fictional text, set `GOOGLE_API_KEY=<your-local-key>` and `GENAI_ENABLED=true` in local gitignored `.env`. Review Google Gemini API data-handling / paid vs. free-tier retention terms before ever enabling real-document processing.
