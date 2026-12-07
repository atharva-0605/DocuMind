# DocuSafe AI — Stage 3, Phase 3.1: Gemini and LangChain Initialization (`GO`)

## 1. Phase Overview & Status

- **Decision:** **`GO`** for Phase 3.1 (`production_approved = false`).
- **Scope Verified:** Local GenAI initialization, LangChain + Gemini structured output (`langchain==1.5.2`, `langchain-google-genai==4.5.4`), two-layer external privacy sanitization + SHA-256 authorization gate, mocked edge-case suites (`5/5`), AND **live Gemini API semantic classification across 3 fictional documents plus Stage 1 accepted bypass**.

---

## 2. Gemini & LangChain Configuration ([`ml/genai/config.py`](../ml/genai/config.py), [`ml/genai/client.py`](../ml/genai/client.py))

- **Installed Verified Packages:** `langchain==1.5.2`, `langchain-google-genai==4.5.4`, `google-genai==3.7.0`, `langchain-core==1.9.2` (`pip check` clean).
- **Model Availability Discovery & Update:**
  - Initial default `gemini-2.5-flash` (and `gemini-2.5-flash-lite`) returned `404 NOT_FOUND` for new accounts (`no longer available to new users`), recommending `models/gemini-3.5-flash-lite`.
  - Verified live Flash availability (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`) and updated `DEFAULT_GEMINI_MODEL`, [`.env.example`](../.env.example), and local `.env` to **`gemini-3.5-flash-lite`**.
- **Environment Controls (`.env` / [`.env.example`](../.env.example)):**
  - `GENAI_ENABLED=false` (external AI disabled by default; restored to `false` locally after live verification)
  - `GEMINI_MODEL=gemini-3.5-flash-lite`
  - `GENAI_TIMEOUT_SECONDS=20.0`
  - `GOOGLE_API_KEY=` (stored via `SecretStr` in gitignored `.env`, never logged or committed)
- **External Tracing Disabled:** `disable_external_tracing_env()` forces `LANGCHAIN_TRACING_V2=false` and `LANGSMITH_TRACING=false`.

---

## 3. Privacy Preparation & Authorization Gate ([`ml/genai/privacy.py`](../ml/genai/privacy.py))

1. **Two-Layer Local Sanitization (`prepare_text_for_external_genai`):**
   - Stage 2 `hybrid_document_aware` masking with **complete `entity_replacement`** (`[PERSON]`, `[ID_NUMBER]`, etc.; partial masking forbidden).
   - Dedicated external-reference sanitizer (`sanitize_external_references`) masking `Voucher No` / `Receipt No` / `Invoice No` / `Challan No` (`[DOCUMENT_REF]`), `Payment Ref` / `UTR` / `Cheque No` / `IFSC` (`[PAYMENT_REF]`), and `Account Ref` (`[ACCOUNT_REF]`), while keeping fee descriptions (`Tuition Fees/26-27`) and monetary amounts (`47,500.00`, `$450.00`) readable.
2. **Mandatory SHA-256 Authorization Gate:** Rejects binary files (`%PDF`/images), requires `reviewer_confirmed=True` and resolved blocking concerns, and locks outbound text to its SHA-256 digest before Gemini execution.

---

## 4. Semantic Classification Fallback ([`ml/genai/classifier.py`](../ml/genai/classifier.py))

- Triggers only when Stage 1 returns `Unknown`, rejects its candidate, or `force_semantic_review=True`; bypasses Gemini when Stage 1 accepts (`result_source="stage1_ml_accepted"`, `0` API calls).
- Constrains output via `GeminiSemanticOutput` (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, `Unknown`), wraps document text inside `<DOCUMENT_DATA_UNTRUSTED>` (escaping closing tags), avoids invented confidence percentages, enforces `manual_review_required=True` on fallback results, and retains `Unknown` cleanly on invalid outputs or errors.

---

## 5. Actual Live Gemini Verification Results (`gemini-3.5-flash-lite`, `2026-12-07`)

All live requests ran strictly on sanitized + authorized fictional documents (never real user receipts), with zero leaked PII or API credentials across all `9` captured log lines:

| Check | Stage 1 ML Outcome | Gemini Output (`gemini-3.5-flash-lite`) | Supporting Evidence Returned | Observed Latency |
| --- | --- | --- | --- | --- |
| **Bypass Check** (Accepted Letter) | `Letter` (`accepted=true`) | **Bypassed** (`stage1_ml_accepted`, `0` calls) | — | `0.03 ms` |
| **Educational Fee Receipt** (`Receipt`) | `Receipt` (forced fallback test) | **`Receipt`** (`ambiguity=false`, `manual_review=true`) | `FEE RECEIPT`, `Voucher No`, `Received From`, `Total Fees Paid`, `Mode of Payment: Online` | `3,545.54 ms` |
| **Commercial Invoice** (`Invoice`) | `Invoice` (forced fallback test) | **`Invoice`** (`ambiguity=false`, `manual_review=true`) | `COMMERCIAL INVOICE`, `Invoice No:`, `Bill To:`, `Amount Due:`, `Please remit payment before due date.` | `1,546.24 ms` |
| **Unsupported Scientific Doc** (`Unknown`) | `Unknown` (cand `Receipt`, `accepted=false`) | **`Unknown`** (`ambiguity=false`, `manual_review=true`) | `Quantum Harmonic Oscillator Lecture Notes`, `Hamiltonian operator`, `energy eigenvalues` | `1,354.88 ms` |

- Mocked/deterministic unit suite ([`tests/test_stage3_genai_init.py`](../tests/test_stage3_genai_init.py)) also verified all failure paths (disabled config, missing key, missing/tampered auth, binary rejection, invalid schema, missing evidence, timeout, and prompt-injection tag escape).

---

## 6. Remaining Limitations
- `production_approved` remains `false`; live Gemini verification covered `3` fictional documents only (no statistical benchmark over full real datasets).
- No structured document field extraction (`Phase 3.2`), FastAPI GenAI endpoints, RAG, or agent workflows are implemented yet.
