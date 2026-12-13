# DocuMind — Stage 6 Phase 6.5.3.3: AI Service Reliability & Failure Handling

## 1. Objective & Scope

Phase 6.5.3.3 audited external Gemini integrations across Stages 3–6 (`ml/genai/*`, `ml/rag/qa.py`, `ml/agents/*`, `backend/services/*`, and `frontend/*`) to verify deterministic error handling, bounded retries/timeouts, local fallbacks, workflow recovery, SHA-256 authorization integrity, and honest UI error states without changing models, schemas, or deployment configuration.

---

## 2. Genuine Gaps Identified & Fixes Applied

1. **SDK vs Application Retry Misalignment & Missing Structured Classification (`ml/genai/client.py`)**:
   - Inspection of `langchain_google_genai` + `google-genai` showed `ChatGoogleGenerativeAI(..., max_retries=max_retries)` maps `max_retries` to `HttpRetryOptions(attempts=max_retries)`, where `attempts=1` actually disables retries (0 retries), while `attempts>=2` lets SDK `tenacity` retry blindly without distinguishing exhausted quotas or respecting `Retry-After` headers against request deadlines.
   - Kept SDK retries strictly at 1 total attempt (`max_retries=1` in `ChatGoogleGenerativeAI`) so zero SDK-vs-app retry multiplication can occur, and implemented application-level `classify_genai_exception(...)` + `_compute_retry_delay(...)` + bounded retry loop inside `GeminiStructuredClient.invoke_structured(...)`:
     - Separates `configuration_error` (`401`/`403`/invalid key/`404` unavailable model -> `GenAIConfigurationError`, zero retries), `quota_exhausted` (zero retries), `invalid_response` (`None` / `ValidationError`, zero retries), `timeout`, and retryable transient errors (`rate_limited`, `service_unavailable` `500/502/503/504`, `connection_error`).
     - Bounds total attempts to `1 + min(genai_max_retries, 3)` within wall-clock `genai_timeout_seconds`.
     - Parses numeric/HTTP-date `Retry-After` headers, aborting immediately without sleeping when `Retry-After` exceeds the remaining deadline, and uses bounded exponential backoff with jitter otherwise.
     - Extends secret scrubbing (`AIza...`, Bearer tokens, PostgreSQL DSNs).
2. **Stage 5 Google ADK SDK Retry Guard & Failure Alignment (`ml/agents/adk_agent.py`)**:
   - Explicitly set `retry_options=types.HttpRetryOptions(attempts=1)` on ADK's `Gemini` client `HttpOptions` so `max_adk_attempts_per_workflow=1` stays strict.
   - Unified `_classify_adk_exception` across both live ADK and injected `runner_override` paths to distinguish `quota_exhausted`, `rate_limited`, `configuration_error`, `connection_error`, `timeout`, and `unavailable` while guiding users cleanly to Explicit Operation Selection.
3. **Semantic Fallback Blocker Classification Gap (`ml/genai/workflow.py`) & Stage 3/4 Status Clarity (`ml/genai/extractor.py`, `ml/genai/summarizer.py`, `ml/rag/qa.py`)**:
   - Expanded `_is_genai_unavailable_blocker` to recognize `401`/`403`/`404`/`500`/`502`/`504`, `configuration`, `connection`, `not found`, and `exhausted` so invalid credentials/models or upstream connection errors preserve local Stage 1+2 results cleanly as `"partial_success"` instead of defaulting to `"unsupported_document"`.
   - Aligned `extractor.py`, `summarizer.py`, and `qa.py` to inspect `failure_category` and return honest, user-safe explanations while preserving existing status contracts (`failed_unavailable`, `failed_timeout`, `failed_invalid_output`, `unavailable`).
4. **Frontend Partial-Result Clarity & RAG Local Evidence Preservation (`frontend/views/chatbot.py`, `frontend/views/analysis.py`, `frontend/views/agent.py`, `frontend/services/api_client.py`)**:
   - Preserved `sanitized_context` (`local_evidence`) on failed Q&A assistant turns in `frontend/views/chatbot.py` inside an expandable `"Inspect Retrieved Local Evidence"` section whenever `answer_status == "unavailable"`, without fabricating citations.
   - Separated `"Local Processing Completed — External AI Step Incomplete"` / `"AI Extraction Unavailable"` cards in `frontend/views/analysis.py` and `frontend/views/agent.py` and refined `429`/`500`/`502`/`503`/`504` messages in `frontend/services/api_client.py`.

---

## 3. Verification Results

- **Focused Reliability & Stage 3–6 Suite** (`tests/test_stage6_ai_reliability.py`, `tests/test_stage3_genai_init.py`, `tests/test_stage4_rag_qa.py`, `tests/test_stage5_adk.py`, `tests/test_stage6_frontend.py`, `tests/test_stage6_integration.py`): **`28 passed` in `121.85s`**.
- **Dependency Check (`pip check`)**: `No broken requirements found.`
- **Single Authenticated Live Gemini Smoke Test** (`GENAI_ENABLED=true` process-only override, `fictional_invoice.pdf` through `/api/v1/analysis/start` -> Checkpoint A `/authorize`):
  - Observed upstream live `gemini-3.5-flash-lite` response: HTTP `200` cleanly returning `workflow_status="partial_success"`, `extraction_status="failed_timeout"`, and redacted user-safe blocker (`AI request timed out cleanly (504 DEADLINE_EXCEEDED...)`), confirming real-world graceful timeout recovery with local Stage 1 & Stage 2 results preserved and `GENAI_ENABLED=false` retained in config.
