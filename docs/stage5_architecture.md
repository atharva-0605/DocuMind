# DocuSafe AI — Stage 5 Agentic Architecture (Phase 5.1)

**Phase 5.1 Decision:** `GO` *(Controlled Stage 1–4 tool layer, typed shared state, registry permissions, and Phase 5.2 framework preparation verified; autonomous routing, LangGraph graph execution, Google ADK runtime agents, and public `/api/v1/agents/*` endpoints deferred to Phases 5.2–5.3 with `AGENT_ENABLED=false` by default)*

---

## 1. Architecture Overview

Stage 5 introduces [`ml/agents/`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/__init__.py) atop the verified Stage 1–4 services without duplicating ML models, PII detectors, extractors, or database clients:

- **Config ([config.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/config.py)):** `AgentSettings` (`AGENT_ENABLED=false`, `AGENT_MAX_TOOL_EXECUTIONS=8`, `AGENT_MAX_WORKFLOW_DURATION_SECONDS=120.0`, `AGENT_REQUIRE_HUMAN_APPROVAL=true`, `AGENT_ALLOW_MANUAL_CATEGORY_CORRECTION=true`, external tracing disabled).
- **Shared State & Contracts ([schemas.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/schemas.py)):** Privacy-safe JSON `AgentWorkflowState` paired with strictly typed `extra="forbid"` Pydantic inputs/outputs.
- **Tool Wrappers & Transient Artifacts ([tools.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/tools.py)):** `AgentServiceContainer` (lazy singleton reuse of cached models with per-stage fault isolation) and `AgentArtifactStore` (transient RAM working memory keeping raw/masked text out of logs and persisted workflow state while avoiding repeated OCR/Stage-1/Stage-2 runs).
- **Registry ([registry.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/registry.py)):** `AgentToolRegistry` handling registration, intent allow-list checks, Pydantic validation, execution/duration limits, structured error capture, and schema export (`export_framework_tool_specs()`).

---

## 2. Central Tool Registry & Controlled Tools

All 9 registered tools derive owner scope solely from `state.trusted_scope.owner_id` (any caller/LLM attempt to inject `owner_id` fails Pydantic `extra="forbid"` validation):

| Tool Name | Stage Reused | Permission | Reuses Prepared Artifacts | Human Approval Pause |
|---|---|---|---|---|
| `classify_document` | Stage 1 V2 (`ml/rejection.py`) | `local_read` | Cached cleaned text & Stage 1 output | Preserves `Unknown`/uncertainty + manual override |
| `detect_pii` | Stage 2 DistilBERT + `hybrid_document_aware` | `local_read` | Cached raw text (`reused_prepared_data`) | Metadata/offsets only (zero raw PII returned) |
| `mask_pii` | Stage 2 `mask_sensitive_text` | `local_transform` | Caches masked text in `AgentArtifactStore` | `review_required=true` |
| `prepare_document_analysis` | Stage 3 `DocumentAnalysisService.start_analysis` | `external_prepare_only` | Reuses cleaned text + Stage 1/2 bundles | Pauses `status="awaiting_approval"` at Checkpoint A |
| `validate_document` | Stage 3 `DocumentValidationService.validate` | `local_read` | Reuses cached extraction/masked text | Deterministic checks; `manual_review_required=true` |
| `index_document` | Stage 4 `DocumentRAGIndexService` | `local_transform` | Reuses masked text via `index_prepared_document` | Owner-scoped PostgreSQL/pgvector storage |
| `search_documents` | Stage 4 `RetrievalService.retrieve` | `local_read` | — | Owner-scoped `<=>` retrieval (`scores_calibrated=False`) |
| `prepare_document_qa` | Stage 4 `RAGQuestionAnsweringService.prepare_qa_request` | `external_prepare_only` | Stage 2 question masking | Pauses `status="awaiting_approval"` for human SHA-256 auth |
| `list_documents` | Stage 4 `DocumentRAGIndexService.list_documents` | `local_read` | — | Owner-scoped metadata listing |

**Explicitly Excluded Capabilities:** No document deletion (`delete_document`), arbitrary filesystem I/O, shell commands, raw SQL execution, or direct `GeminiStructuredClient.invoke_structured` calls are exposed as agent tools.

---

## 3. Shared Workflow State (`AgentWorkflowState`)

- **Identity & Scope:** `workflow_id`, server-injected `trusted_scope` (`owner_id`, `session_id`, `auth_verified`, `human_approval_granted=False`, `manual_category_override`).
- **Routing & Lifecycle:** `user_intent` (`document_classification`, `privacy_inspection_and_masking`, `document_analysis_and_validation`, `document_indexing`, `document_search`, `grounded_question_answering`, `combined_document_analysis`), `selected_operation`, `status` (`pending`, `running`, `awaiting_approval`, `completed`, `partial_success`, `failed`).
- **Sanitized Audit Metadata:** `document_references`, `classification_result`, `privacy_review_status`, `tool_execution_history` (stores `input_sha256` & timing metadata only), `pending_human_approval`, `final_result`, `errors`, `warnings`, `tool_execution_count` / `max_tool_executions`, and `production_approved=False`.

---

## 4. LangGraph & Google ADK Integration Design (Deferred to Phases 5.2–5.3)

Both frameworks share **one** orchestration architecture over `AgentToolRegistry` (never two duplicate pipelines):
- **LangGraph (Primary State & Checkpoint Engine):** Installed locally at `langgraph==1.2.25` (`langgraph-checkpoint==4.3.2`, `langgraph-prebuilt==1.1.3`). Manages `AgentWorkflowState` transitions, conditional edges (e.g., routing uncertain Stage 1 `Unknown` classifications to manual review or authorized fallback, fast-pathing `insufficient_evidence` without Gemini), retry/error recovery (`partial_success`), and deterministic interrupt checkpoints at `awaiting_approval`.
- **Google ADK (Bounded Intent & Tool Selector):** Checked via `pip install --dry-run google-adk` on Python 3.12 (`google-adk==2.16.0` resolves cleanly against `pydantic==2.14.4`, `google-genai==3.7.0`, `fastapi==0.165.2`; installation deferred until Phase 5.2/5.3). Wraps `registry.export_framework_tool_specs()` into bounded `FunctionTool` declarations for intent interpretation and argument drafting **inside** the LangGraph node permissions rather than running an unconstrained autonomous loop.

---

## 5. Privacy Boundaries & Known Limitations

- Agents can **only prepare** external Gemini payloads (`prepare_document_analysis`, `prepare_document_qa`), transitioning state to `awaiting_approval`; human SHA-256 authorization gates remain mandatory and external to agent tools.
- Raw document text and PII are restricted to in-memory `AgentArtifactStore` handles and excluded from `AgentWorkflowState` serialization and Python logs.
- Unavailable services (e.g., offline PostgreSQL) fail only the dependent Stage tool cleanly (`SERVICE_UNAVAILABLE`) without crashing Stage 1–3 tools.

---

## 6. Phase 5.2 LangGraph Orchestration & Conditional Routing

Phase 5.2 adds executable workflow orchestration via LangGraph `1.2.25` ([router.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/router.py), [nodes.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/nodes.py), [graph.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/graph.py), [workflow.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/workflow.py)):

- **Compiled 9-Node `StateGraph` (`build_agent_workflow_graph`):**
  1. `initialize_workflow` -> checks `AGENT_ENABLED=true`, scope & active budget
  2. `determine_intent` -> hybrid intent router across the seven core workflow intents (`document_classification`, Stage 2 `privacy_inspection`/`privacy_masking`/`privacy_inspection_and_masking`, `document_analysis_and_validation`, `document_indexing`, `document_search`, `grounded_question_answering`, and `combined_document_analysis`); explicit & clear requests route locally, destructive requests clarify safely, and unresolved requests pause for privacy-gated Google ADK fallback when `ADK_ENABLED=true`
  3. `validate_request_and_permissions` -> verifies `auth_verified` for owner-scoped RAG intents, tool allow-lists, and budgets
  4. `execute_selected_tools` -> runs Stage 1–4 tools sequentially reusing `AgentArtifactStore` artifacts (`reused_prepared_data=True`), preserving `partial_success` when later tools degrade
  5. `handle_classification_uncertainty` -> preserves Stage 1 `Unknown`/rejection warnings and supports `manual_category_override`
  6. `prepare_human_approval` -> invokes `langgraph.types.interrupt(...)` presenting exact sanitized payload, `payload_sha256`, and `gate_type` (`adk_intent_interpretation`, `stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`)
  7. `resume_authorized_operations` -> never trusts resume value alone; verifies owner match, expiry (`approval_expiration_seconds=900s`), active budget (`120s`), single-use `consumed_gates`, and `hmac.compare_digest` over `payload_sha256` before invoking ADK or delegating to Stage 3/4 services; supports multi-checkpoint loops (ADK -> Stage 3 Checkpoint A -> classification confirmation -> Checkpoint B) and clean rejection
  8. `assemble_final_response` -> emits `AgentWorkflowResult` (`production_approved=False`)
  9. `handle_errors_and_cleanup` -> scrubs transient working memory (`AgentWorkflowOrchestrator` also deletes `InMemorySaver` checkpoint threads via `checkpointer.delete_thread` on completion, rejection, expiry, cancellation, or failure)
- **Privacy Guarantee in Checkpoints:** `LangGraphWorkflowState` stores only workflow IDs, owner IDs, intent/tool metadata, gate types, and status codes; raw text, PII values, search queries, and credentials stay strictly in `TransientRuntimeStore` RAM and are wiped on exit.

---

## 7. Phase 5.3 Bounded Google ADK Integration (`google-adk==2.16.0`)

Phase 5.3 adds [adk_agent.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/adk_agent.py) and [intent_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/intent_service.py) inside the single LangGraph orchestration pipeline:

- **Role Separation (No Duplicate Pipelines):** LangGraph owns workflow state, tool execution, interrupts, budgets, and cleanup; Google ADK (`LlmAgent`, `Runner`, ephemeral per-call `InMemorySessionService`, `tools=[]`, `OTEL_SDK_DISABLED=true`) operates strictly as a recommend-only natural-language intent & tool suggester (`ADK_ENABLED=false` default).
- **Hybrid 5-Step Routing Strategy:** (1) Explicit intent -> deterministic local plan; (2) Clear keyword match -> deterministic local plan (`0` ADK calls); (3) Unresolved request -> `ADKIntentService.prepare_request` strips PII, filenames, owner IDs, credentials, and raw document content and pauses at `adk_intent_interpretation` (`payload_sha256`); (4) After explicit SHA-256 authorization (max `1` attempt per workflow, counted toward workflow tool budget), invoke ADK and strictly validate recommended intent/tools against `AgentToolRegistry` & `INTENT_ALLOWED_TOOLS`; (5) Invalid/unauthorized recommendations, timeouts, disabled ADK/GenAI, or missing inputs fall back gracefully to `clarification_required`.
- **Downstream Gate Independence:** Authorizing `adk_intent_interpretation` NEVER authorizes subsequent Stage 3 (`stage3_checkpoint_a`/`b`) or Stage 4 (`stage4_rag_qa`) external Gemini calls.
- **Schema & Telemetry Safeguards:** `ADKIntentRecommendationOutput` omits `"additionalProperties"` from its JSON schema for Gemini `response_schema` compatibility while strictly rejecting unexpected keys in Python post-parse validation; ephemeral ADK sessions clear immediately after each call.
- **Known Stage 5 Limits:** Public agent FastAPI endpoints, Stage 6 persistent multi-user auth, and frontend UI integration remain outside Stage 5 (`ADK_ENABLED=false`, `AGENT_ENABLED=false`, `RAG_ENABLED=false`, `GENAI_ENABLED=false`, `production_approved=false`).

## 8. Phase 5.4 HITL Verification & Audited Defect Fixes

Phase 5.4 ([tests/test_stage5_agent_integration.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_agent_integration.py)) verifies the integrated LangGraph + Google ADK + Stage 1–4 pipeline across human approvals, privacy isolation, execution bounds, concurrency, and failure recovery:

- **Checkpoint & Single-Use Isolation:** Every external call (`adk_intent_interpretation`, `stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`) requires independent single-use SHA-256 authorization bound to `(workflow_id, owner_id, gate_type, exact_outbound_payload)`. Rejections preserve Stage 1 classification, Stage 2 PII masks, and Stage 4 retrieval results cleanly without calling external LLMs.
- **Defect 1 Fixed (ADK Full-Package Pre-Transmission Verification):** [intent_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/intent_service.py) and [adk_agent.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/adk_agent.py) (`build_adk_full_outbound_package`) bind SHA-256 over the exact canonical system instruction + serialized `AgentToolRegistry` specs + sanitized prompt, and `DocuSafeADKIntentAgent.interpret_sanitized_request` re-verifies the digest right before invocation (`status="unauthorized"` on mismatch).
- **Defect 2 Fixed (Metadata-Only Checkpoints):** Removed `sanitized_preview` from [nodes.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/nodes.py) interrupt payloads so LangGraph's `InMemorySaver` checkpoint tuple and pending writes retain only non-sensitive metadata and hashes.
- **Defect 3 Fixed (Abandoned Workflow Reaper & Bounded ADK Worker Slots):** Added a daemon reaper in [workflow.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/workflow.py) (`cleanup_expired`, `shutdown`) to purge expired `awaiting_approval` workflows/checkpoints automatically without requiring another caller request, and switched `DocuSafeADKIntentAgent._run_with_held_slot` to release its `BoundedSemaphore` only via `Future.add_done_callback` once the underlying worker thread finishes (preventing capacity leaks on ADK timeouts).
- **Execution Budgets & Fault Degradation:** Enforced `max_tool_executions_per_workflow=8` (including ADK + continuations), `120s` active execution ceiling separate from `900s` approval TTL, `1` max ADK attempt, concurrent resume lock (`CONCURRENT_RESUME_CONFLICT`), cross-owner blocking, and graceful degradation for PostgreSQL unavailability, Gemini HTTP `503`/timeouts (`failed_unavailable`/`failed_timeout`), and malformed ADK outputs (`clarification_required`).

## 9. Phase 5.5 FastAPI Integration & Stage 5 Closure

Phase 5.5 ([backend/routes/agents.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/agents.py), [backend/services/agent_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/agent_service.py), [tests/test_stage5_agent_api.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_agent_api.py), [docs/stage5_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage5_closure.md)) exposes the complete Stage 5 workflow via seven Swagger-documented `/api/v1/agents/*` endpoints (`ready`, `session`, `workflows`, `workflows/{id}`, `workflows/{id}/review`, `workflows/{id}/resume`, `DELETE /workflows/{id}`), sharing bounded local-dev sessions and PostgreSQL `dev_owner_*` document ownership cleanly with Stage 4 while tying FastAPI lifespan startup/shutdown to orchestrator cleanup and session expiration purges (`AGENT_ENABLED=false`, `ADK_ENABLED=false`, `RAG_ENABLED=false`, `GENAI_ENABLED=false`, `production_approved=false`).
