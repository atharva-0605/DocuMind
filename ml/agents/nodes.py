"""LangGraph node implementations and transient runtime store for Stage 5 Phase 5.2."""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.types import interrupt

from ml.genai.privacy import PrivacyAuthorizationError
from ml.genai.workflow import InvalidWorkflowTransitionError, WorkflowSessionExpiredError
from ml.rag import PreparedRAGAnswerRequest
from ml.rag.database import DatabaseConfigurationError, DatabaseConnectionError
from psycopg import Error as PsycopgError

from ml.agents.config import AgentSettings, resolve_agent_settings
from ml.agents.intent_service import ADKIntentService, PreparedADKIntentRequest
from ml.agents.registry import AgentToolRegistry
from ml.agents.router import determine_workflow_intent
from ml.agents.schemas import (
    AgentWorkflowResult,
    AgentWorkflowState,
    MaskingModeLiteral,
    PendingHumanApprovalState,
    WorkflowIntentLiteral,
    WorkflowSecurityError,
)
from ml.agents.tools import AgentArtifactStore

_logger = logging.getLogger("docusafe.agents.nodes")
_DB_ERRORS = (PsycopgError, DatabaseConnectionError, DatabaseConfigurationError)
_TERMINAL_STATUSES = frozenset(
    {"completed", "partial_success", "failed", "clarification_required", "cancelled"}
)


class LangGraphWorkflowState(TypedDict, total=False):
    """Minimal privacy-safe LangGraph checkpoint state (zero raw document text, PII, or secrets)."""

    workflow_id: str
    owner_id: str
    explicit_intent: str | None
    resolved_intent: str | None
    planned_tools: list[str]
    executed_tools: list[str]
    status: str
    clarification_required: bool
    clarification_message: str | None
    needs_uncertainty_handling: bool
    needs_human_approval: bool
    approval_gate: str | None
    error_code: str | None
    error_message: str | None
    cleaned_up: bool


@dataclass
class TransientWorkflowRuntime:
    """Server-side transient working memory bound to a single workflow_id."""

    workflow_id: str
    thread_id: str
    owner_id: str
    session_id: str | None
    auth_verified: bool
    agent_state: AgentWorkflowState
    artifacts: AgentArtifactStore = field(default_factory=AgentArtifactStore)
    lock: threading.Lock = field(default_factory=threading.Lock)

    # Raw inputs kept solely in transient RAM (never saved in LangGraph checkpoints)
    user_request: str | None = None
    explicit_intent: str | None = None
    text: str | None = None
    pages: list[str] | None = None
    query: str | None = None
    document_name: str | None = None
    document_id: str | None = None
    document_category: str | None = None
    manual_category_override: str | None = None
    masking_mode: MaskingModeLiteral = "entity_replacement"
    caller_redactions: tuple[str, ...] = ()
    include_summary_checkpoint: bool = False

    # Active pending approval bindings & single-use consumption tracking
    approval_expires_at_monotonic: float | None = None
    stage3_analysis_workflow_id: str | None = None
    stage4_qa_preparation: PreparedRAGAnswerRequest | None = None
    adk_prepared_request: PreparedADKIntentRequest | None = None
    adk_attempts: int = 0
    consumed_gates: set[str] = field(default_factory=set)
    doc_ref_id: str | None = None

    # Collected sanitized operation results
    operation_outputs: dict[str, Any] = field(default_factory=dict)
    verified_citations: list[dict[str, Any]] = field(default_factory=list)
    clarification_message: str | None = None

    # Active execution budget tracking (human pause wait does not drain active CPU budget)
    active_execution_ms: float = 0.0
    final_result: AgentWorkflowResult | None = None
    cancelled: bool = False


class TransientRuntimeStore:
    """Bounded server-side container holding active workflow runtimes and completed summaries."""

    def __init__(self, max_workflows: int = 32) -> None:
        self._max = max(1, int(max_workflows))
        self._runtimes: OrderedDict[str, TransientWorkflowRuntime] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, rt: TransientWorkflowRuntime) -> list[TransientWorkflowRuntime]:
        evicted: list[TransientWorkflowRuntime] = []
        with self._lock:
            while len(self._runtimes) >= self._max:
                victim_key = next(
                    (
                        k
                        for k, existing in self._runtimes.items()
                        if existing.agent_state.status != "awaiting_approval"
                    ),
                    None,
                )
                if victim_key is not None:
                    old = self._runtimes.pop(victim_key)
                else:
                    _, old = self._runtimes.popitem(last=False)
                evicted.append(old)
            self._runtimes[rt.workflow_id] = rt
        return evicted

    def get(self, workflow_id: str) -> TransientWorkflowRuntime | None:
        with self._lock:
            return self._runtimes.get(workflow_id)

    def scrub_sensitive_working_memory(self, rt: TransientWorkflowRuntime) -> None:
        """Drop raw inputs, cached artifacts, and Stage 3/4/5 pending payloads cleanly."""
        rt.text = None
        rt.pages = None
        rt.query = None
        rt.user_request = None
        rt.artifacts.clear_workflow(rt.workflow_id)
        rt.stage4_qa_preparation = None
        rt.adk_prepared_request = None

    def remove(self, workflow_id: str) -> TransientWorkflowRuntime | None:
        with self._lock:
            rt = self._runtimes.pop(workflow_id, None)
        if rt is not None:
            self.scrub_sensitive_working_memory(rt)
        return rt

    def all_runtimes(self) -> list[TransientWorkflowRuntime]:
        with self._lock:
            return list(self._runtimes.values())


def _safe_error_transition(
    lg_state: LangGraphWorkflowState,
    rt: TransientWorkflowRuntime,
    *,
    code: str,
    message: str,
    status: str = "failed",
) -> LangGraphWorkflowState:
    if f"{code}:{message}" not in rt.agent_state.errors:
        rt.agent_state.errors.append(f"{code}:{message}")
    rt.agent_state.status = status  # type: ignore[assignment]
    return {
        **lg_state,
        "status": status,
        "error_code": code,
        "error_message": message,
        "needs_human_approval": False,
    }


def make_graph_nodes(
    *,
    registry: AgentToolRegistry,
    runtime_store: TransientRuntimeStore,
    settings: AgentSettings | None = None,
    adk_intent_service: ADKIntentService | None = None,
) -> dict[str, Any]:
    """Build the 9 LangGraph node callables bound cleanly to registry, ADK service & runtime store."""
    eff_adk_svc = adk_intent_service or ADKIntentService(agent_settings=settings)

    def _cfg() -> AgentSettings:
        return settings or resolve_agent_settings()

    def _require_rt(lg_state: LangGraphWorkflowState) -> TransientWorkflowRuntime:
        wid = str(lg_state["workflow_id"])
        rt = runtime_store.get(wid)
        if rt is None:
            raise KeyError(f"Transient runtime missing or expired for workflow {wid!r}.")
        return rt

    def _check_active_budget(rt: TransientWorkflowRuntime, cfg: AgentSettings) -> bool:
        return (rt.active_execution_ms / 1000.0) <= float(cfg.max_workflow_duration_seconds)

    # 1. Initialize workflow
    def initialize_workflow(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cfg = _cfg()
        if not cfg.agent_enabled:
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state,
                rt,
                code="AGENT_DISABLED",
                message="Stage 5 agent workflow execution is disabled (AGENT_ENABLED=false).",
                status="failed",
            )
        if rt.cancelled:
            rt.agent_state.status = "cancelled"
            return {**lg_state, "status": "cancelled"}
        rt.agent_state.status = "running"
        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        return {
            **lg_state,
            "status": "running",
            "clarification_required": False,
            "needs_uncertainty_handling": False,
            "needs_human_approval": False,
            "executed_tools": list(lg_state.get("executed_tools", [])),
        }

    # 2. Determine intent (hybrid: explicit -> local deterministic -> privacy-gated ADK fallback)
    def determine_intent(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cfg = _cfg()
        if lg_state.get("status") in _TERMINAL_STATUSES:
            return lg_state

        has_doc = bool((rt.text and rt.text.strip()) or rt.pages or rt.doc_ref_id)
        has_q = bool(rt.query and rt.query.strip())
        decision = determine_workflow_intent(
            explicit_intent=rt.explicit_intent,
            user_request=rt.user_request,
            has_document_input=has_doc,
            has_query_or_question=has_q,
        )

        # Unresolved natural language request -> prepare privacy-gated ADK fallback if enabled
        if (
            (decision.clarification_required or decision.resolved_intent is None)
            and not decision.unsupported
            and not rt.explicit_intent
            and (rt.user_request and rt.user_request.strip())
            and decision.routing_reason in ("no_deterministic_match", "ambiguous_multiple_intents")
            and cfg.adk_enabled
            and rt.adk_attempts < cfg.max_adk_attempts_per_workflow
        ):
            try:
                adk_prep = eff_adk_svc.prepare_request(
                    workflow_id=rt.workflow_id,
                    owner_id=rt.owner_id,
                    user_request=rt.user_request,
                    has_document_input=has_doc,
                    has_query_or_question=has_q,
                    tool_specs=registry.export_framework_tool_specs(),
                    skip_stage2_model=bool(registry.services._disable_stage2),
                )
            except Exception as exc:
                rt.agent_state.warnings.append(
                    f"ADK intent preparation unavailable ({type(exc).__name__}); falling back to clarification."
                )
            else:
                rt.adk_prepared_request = adk_prep
                rt.approval_expires_at_monotonic = adk_prep.expires_at_monotonic
                rt.agent_state.privacy_review_status.pii_inspected = True
                rt.agent_state.privacy_review_status.pii_masked = True
                rt.agent_state.privacy_review_status.privacy_scope = "adk_intent_only"
                rt.agent_state.privacy_review_status.external_payload_prepared = True
                rt.agent_state.privacy_review_status.external_payload_sha256 = adk_prep.payload_sha256
                rt.agent_state.privacy_review_status.human_approval_granted = False
                rt.agent_state.privacy_review_status.approval_gate = "adk_intent_interpretation"
                rt.agent_state.pending_human_approval = PendingHumanApprovalState(
                    gate_type="adk_intent_interpretation",
                    reference_id=adk_prep.preparation_id,
                    permitted_operation="adk_intent_interpretation",
                    payload_sha256=adk_prep.payload_sha256,
                    sanitized_preview=adk_prep.proposed_outbound_payload,
                    privacy_warnings=list(adk_prep.privacy_warnings),
                    expires_in_seconds=max(
                        0.0, round(adk_prep.expires_at_monotonic - time.monotonic(), 2)
                    ),
                    reason=(
                        "Explicit human privacy authorization required before transmitting the sanitized "
                        "natural language request to Google ADK for intent interpretation."
                    ),
                )
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return {
                    **lg_state,
                    "needs_human_approval": True,
                    "approval_gate": "adk_intent_interpretation",
                    "clarification_required": False,
                    "status": "awaiting_approval",
                }

        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        if decision.clarification_required or decision.resolved_intent is None:
            rt.clarification_message = decision.clarification_message
            rt.agent_state.status = "clarification_required"
            return {
                **lg_state,
                "resolved_intent": decision.resolved_intent,
                "planned_tools": [],
                "clarification_required": True,
                "clarification_message": decision.clarification_message,
                "status": "clarification_required",
            }

        rt.agent_state.user_intent = decision.resolved_intent
        return {
            **lg_state,
            "resolved_intent": decision.resolved_intent,
            "planned_tools": list(decision.planned_tools),
            "clarification_required": False,
            "clarification_message": None,
        }

    # 3. Validate request and permissions
    def validate_request_and_permissions(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cfg = _cfg()
        if lg_state.get("status") in _TERMINAL_STATUSES or lg_state.get("clarification_required"):
            return lg_state

        intent = str(lg_state.get("resolved_intent") or "")
        planned = list(lg_state.get("planned_tools", []))
        if not intent or not planned:
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state, rt, code="INVALID_WORKFLOW_PLAN", message="No valid tools resolved for intent."
            )

        # Enforce trusted owner scope upfront for Stage 4 workflows
        if intent in ("document_indexing", "document_search", "grounded_question_answering"):
            if not rt.auth_verified or not rt.owner_id.strip():
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state,
                    rt,
                    code="UNVERIFIED_SESSION_SCOPE",
                    message="Owner-scoped RAG workflows require a verified server-side owner scope.",
                )

        allowed = set(registry.allowed_tools_for_intent(intent))  # type: ignore[arg-type]
        for tname in planned:
            if tname not in allowed:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state,
                    rt,
                    code="TOOL_NOT_PERMITTED_FOR_INTENT",
                    message=f"Planned tool {tname!r} violates intent allow-list.",
                )

        if not _check_active_budget(rt, cfg):
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state, rt, code="WORKFLOW_DURATION_EXCEEDED", message="Active workflow budget exceeded."
            )

        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        return lg_state

    # 4. Execute selected tools
    def execute_selected_tools(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cfg = _cfg()
        if lg_state.get("status") in _TERMINAL_STATUSES:
            return lg_state

        executed = list(lg_state.get("executed_tools", []))
        planned = list(lg_state.get("planned_tools", []))
        needs_uncertainty = False
        needs_approval = False
        approval_gate: str | None = None

        for tname in planned:
            if not _check_active_budget(rt, cfg):
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state, rt, code="WORKFLOW_DURATION_EXCEEDED", message="Active execution budget exceeded."
                )

            args: dict[str, Any] = {}
            if tname == "classify_document":
                if rt.doc_ref_id:
                    args["document_ref_id"] = rt.doc_ref_id
                elif rt.text:
                    args["text"] = rt.text
                if rt.document_name:
                    args["document_name"] = rt.document_name
                if rt.manual_category_override:
                    args["manual_category_override"] = rt.manual_category_override
            elif tname == "detect_pii":
                if rt.doc_ref_id:
                    args["document_ref_id"] = rt.doc_ref_id
                elif rt.text:
                    args["text"] = rt.text
            elif tname == "mask_pii":
                if rt.doc_ref_id:
                    args["document_ref_id"] = rt.doc_ref_id
                elif rt.text:
                    args["text"] = rt.text
                args["mode"] = rt.masking_mode
            elif tname == "prepare_document_analysis":
                if rt.doc_ref_id:
                    args["document_ref_id"] = rt.doc_ref_id
                elif rt.text:
                    args["text"] = rt.text
                args["masking_mode"] = rt.masking_mode
                args["caller_redactions"] = list(rt.caller_redactions)
            elif tname == "index_document":
                if rt.doc_ref_id:
                    args["document_ref_id"] = rt.doc_ref_id
                elif rt.pages:
                    args["pages"] = rt.pages
                elif rt.text:
                    args["text"] = rt.text
                if rt.document_name:
                    args["document_name"] = rt.document_name
                if rt.document_category:
                    args["document_category"] = rt.document_category
            elif tname == "search_documents":
                args["query"] = rt.query or ""
                if rt.document_id:
                    args["document_id"] = rt.document_id
                if rt.document_category:
                    args["document_category"] = rt.document_category
            elif tname == "prepare_document_qa":
                args["question"] = rt.query or ""
                if rt.document_id:
                    args["document_id"] = rt.document_id
                if rt.document_category:
                    args["document_category"] = rt.document_category
                args["caller_redactions"] = list(rt.caller_redactions)

            env = registry.execute_tool(
                tname,
                args,
                state=rt.agent_state,
                artifacts=rt.artifacts,
                require_agent_enabled=False,  # Checked centrally in initialize_workflow
            )
            if not env.success:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                # Preserve partial results if earlier local steps succeeded cleanly!
                fail_status = "partial_success" if executed else "failed"
                return _safe_error_transition(
                    lg_state,
                    rt,
                    code=env.error_code or "TOOL_ERROR",
                    message=env.error_message or f"Tool {tname!r} failed.",
                    status=fail_status,
                )

            executed.append(tname)
            out = env.output or {}
            if "document_ref_id" in out and out["document_ref_id"]:
                rt.doc_ref_id = str(out["document_ref_id"])

            if tname in ("detect_pii", "mask_pii"):
                rt.operation_outputs["pii_result"] = out
            elif tname == "classify_document":
                if not out.get("accepted") and not rt.manual_category_override:
                    needs_uncertainty = True
            elif tname == "index_document":
                rt.operation_outputs["indexing_result"] = out
            elif tname == "search_documents":
                rt.operation_outputs["search_result"] = out
            elif tname == "prepare_document_analysis":
                rt.stage3_analysis_workflow_id = str(out["analysis_workflow_id"])
                rt.operation_outputs["stage3_prepared"] = out
                needs_approval = True
                approval_gate = "stage3_checkpoint_a"
            elif tname == "prepare_document_qa":
                qa_svc = registry.services.get_rag_qa_service()
                prep_id = str(out["preparation_id"])
                rt.stage4_qa_preparation = qa_svc._pending.get(prep_id)
                rt.operation_outputs["stage4_qa_prepared"] = out
                needs_approval = True
                approval_gate = "stage4_rag_qa"

        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        final_status = "awaiting_approval" if needs_approval else "completed"
        rt.agent_state.status = final_status  # type: ignore[assignment]
        return {
            **lg_state,
            "executed_tools": executed,
            "needs_uncertainty_handling": needs_uncertainty,
            "needs_human_approval": needs_approval,
            "approval_gate": approval_gate,
            "status": final_status,
        }

    # 5. Handle classification uncertainty
    def handle_classification_uncertainty(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cls_res = rt.agent_state.classification_result
        if cls_res is not None and not cls_res.accepted and not cls_res.manual_category_override:
            msg = (
                "Stage 1 classifier reported uncertainty/Unknown; uncertainty preserved and "
                "manual_category_override remains supported before irreversible steps."
            )
            if msg not in rt.agent_state.warnings:
                rt.agent_state.warnings.append(msg)
        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        return {**lg_state, "needs_uncertainty_handling": False}

    # 6. Prepare human approval & pause cleanly via LangGraph interrupt()
    def prepare_human_approval(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        rt = _require_rt(lg_state)
        cfg = _cfg()
        pend = rt.agent_state.pending_human_approval
        if pend is None:
            return _safe_error_transition(
                lg_state, rt, code="MISSING_APPROVAL_STATE", message="No pending human approval checkpoint found."
            )

        if rt.approval_expires_at_monotonic is None:
            rt.approval_expires_at_monotonic = time.monotonic() + float(cfg.approval_expiration_seconds)
        pend.expires_in_seconds = max(0.0, round(rt.approval_expires_at_monotonic - time.monotonic(), 2))

        rt.agent_state.status = "awaiting_approval"
        # NEVER store sanitized_preview or raw text inside LangGraph interrupt checkpoints!
        interrupt_payload = {
            "workflow_id": rt.workflow_id,
            "gate_type": pend.gate_type,
            "reference_id": pend.reference_id,
            "permitted_operation": pend.permitted_operation,
            "payload_sha256": pend.payload_sha256,
            "suggested_label": pend.suggested_label,
            "privacy_warnings": list(pend.privacy_warnings),
            "blocking_concerns": list(pend.blocking_concerns),
            "expires_in_seconds": pend.expires_in_seconds,
            "transient_preview_ref": f"transient://{rt.workflow_id}/{pend.reference_id}",
            "reason": pend.reason,
        }
        # LangGraph interrupt pauses graph execution cleanly and returns Command(resume=...) on resume
        resume_data = interrupt(interrupt_payload)
        rt.operation_outputs["_last_resume_payload"] = resume_data
        return {
            **lg_state,
            "status": "running",
            "approval_gate": pend.gate_type,
        }

    # 7. Resume authorized operations (strictly server-verified; never trusts resume alone!)
    def resume_authorized_operations(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        cfg = _cfg()
        pend = rt.agent_state.pending_human_approval
        resume_data = rt.operation_outputs.pop("_last_resume_payload", None)

        if pend is None or not isinstance(resume_data, dict):
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state, rt, code="INVALID_RESUME_PAYLOAD", message="Missing server pending gate or resume dictionary."
            )

        # Reject expired approval window cleanly
        if rt.approval_expires_at_monotonic is not None and time.monotonic() > rt.approval_expires_at_monotonic:
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state,
                rt,
                code="APPROVAL_EXPIRED",
                message="Human approval checkpoint expired before authorization was received.",
                status="failed",
            )

        if not _check_active_budget(rt, cfg):
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state, rt, code="WORKFLOW_DURATION_EXCEEDED", message="Active execution budget exceeded."
            )

        # Enforce owner match, single-use gate token, and exact SHA-256 verification
        caller_owner = str(resume_data.get("caller_owner_id", "")).strip()
        if caller_owner != rt.owner_id:
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state,
                rt,
                code="CROSS_OWNER_RESUME_FORBIDDEN",
                message="Resume owner_id does not match workflow trusted owner scope.",
                status="partial_success" if lg_state.get("executed_tools") else "failed",
            )

        gate_token = f"{pend.gate_type}:{pend.reference_id}:{pend.payload_sha256}"
        if gate_token in rt.consumed_gates:
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state,
                rt,
                code="DUPLICATE_AUTHORIZATION_ATTEMPT",
                message="Checkpoint authorization is single-use and was already consumed.",
                status="partial_success",
            )

        supplied_sha = str(resume_data.get("expected_payload_sha256", "")).strip()
        if not hmac.compare_digest(supplied_sha, pend.payload_sha256):
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return _safe_error_transition(
                lg_state,
                rt,
                code="PAYLOAD_SHA256_MISMATCH",
                message="Tampered or mismatched expected_payload_sha256 rejected; external transmission blocked.",
                status="partial_success" if lg_state.get("executed_tools") else "failed",
            )

        # Mark single-use checkpoint consumed strictly before external dispatch
        rt.consumed_gates.add(gate_token)
        approved = bool(resume_data.get("approved", False))
        manual_cat = resume_data.get("manual_category_override")
        raw_confirm = resume_data.get("confirm_semantic_suggestion")
        confirm_sem = bool(raw_confirm) if raw_confirm is not None else False

        executed = list(lg_state.get("executed_tools", []))

        # --- Route by active checkpoint gate ---
        if pend.gate_type == "adk_intent_interpretation":
            adk_prep = rt.adk_prepared_request
            if adk_prep is None:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state, rt, code="PREPARATION_MISSING", message="ADK intent preparation missing or expired."
                )

            if approved:
                if rt.adk_attempts >= cfg.max_adk_attempts_per_workflow:
                    rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                    return _safe_error_transition(
                        lg_state,
                        rt,
                        code="ADK_ATTEMPT_LIMIT_EXCEEDED",
                        message="Maximum of 1 ADK intent interpretation attempt per workflow exceeded.",
                        status="failed",
                    )
                if rt.agent_state.tool_execution_count >= min(
                    rt.agent_state.max_tool_executions, cfg.max_tool_executions_per_workflow
                ):
                    rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                    return _safe_error_transition(
                        lg_state,
                        rt,
                        code="TOOL_EXECUTION_LIMIT_EXCEEDED",
                        message="Workflow tool execution budget reached before ADK invocation.",
                        status="failed",
                    )
                rt.adk_attempts += 1
                rt.agent_state.tool_execution_count += 1

            outcome = eff_adk_svc.authorize_and_interpret(
                prepared=adk_prep,
                caller_owner_id=caller_owner,
                approved=approved,
                expected_payload_sha256=supplied_sha,
                tool_registry=registry,
            )
            rt.operation_outputs["adk_recommendation"] = outcome.model_dump()
            rt.agent_state.warnings.extend(w for w in outcome.warnings if w not in rt.agent_state.warnings)
            rt.agent_state.pending_human_approval = None
            rt.approval_expires_at_monotonic = None
            rt.adk_prepared_request = None

            # ADK authorization never grants downstream Stage 3/4 transmission approval!
            rt.agent_state.privacy_review_status.human_approval_granted = False

            if (
                not outcome.authorized
                or outcome.clarification_needed
                or outcome.resolved_intent is None
                or not outcome.validated_tools
            ):
                rt.clarification_message = outcome.clarification_message
                rt.agent_state.status = "clarification_required"
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return {
                    **lg_state,
                    "resolved_intent": outcome.resolved_intent,
                    "planned_tools": [],
                    "clarification_required": True,
                    "clarification_message": outcome.clarification_message,
                    "needs_human_approval": False,
                    "approval_gate": None,
                    "status": "clarification_required",
                }

            rt.agent_state.user_intent = outcome.resolved_intent
            rt.agent_state.status = "running"
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return {
                **lg_state,
                "resolved_intent": outcome.resolved_intent,
                "planned_tools": list(outcome.validated_tools),
                "executed_tools": executed + ["adk_interpret_intent"],
                "clarification_required": False,
                "clarification_message": None,
                "needs_human_approval": False,
                "approval_gate": None,
                "status": "running",
            }

        def _call_child_stage3(action_fn: Any) -> Any:
            try:
                return action_fn()
            except WorkflowSessionExpiredError as exc:
                rt.stage3_analysis_workflow_id = None
                rt.agent_state.pending_human_approval = None
                rt.agent_state.privacy_review_status.human_approval_granted = False
                raise WorkflowSecurityError(
                    "STAGE3_CHILD_WORKFLOW_EXPIRED",
                    "Associated Stage 3 analysis session has expired; please launch a new workflow.",
                ) from exc
            except KeyError as exc:
                rt.stage3_analysis_workflow_id = None
                rt.agent_state.pending_human_approval = None
                rt.agent_state.privacy_review_status.human_approval_granted = False
                raise WorkflowSecurityError(
                    "STAGE3_CHILD_WORKFLOW_MISSING",
                    "Associated Stage 3 analysis session could not be found or was evicted.",
                ) from exc
            except InvalidWorkflowTransitionError as exc:
                raise WorkflowSecurityError(
                    "INVALID_CHILD_WORKFLOW_STATE",
                    str(exc),
                ) from exc

        if pend.gate_type == "stage3_checkpoint_a":
            analysis_svc = registry.services.get_analysis_service()
            wf_id = rt.stage3_analysis_workflow_id or pend.reference_id
            if not approved:
                wf_resp = _call_child_stage3(lambda: analysis_svc.decline_privacy_authorization(wf_id))
                rt.agent_state.privacy_review_status.human_approval_granted = False
                rt.agent_state.pending_human_approval = None
                rt.approval_expires_at_monotonic = None
                rt.agent_state.warnings.extend(
                    w for w in wf_resp.warnings if w not in rt.agent_state.warnings
                )
                rt.agent_state.status = "partial_success"
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return {**lg_state, "needs_human_approval": False, "status": "partial_success"}

            wf_resp = _call_child_stage3(
                lambda: analysis_svc.resume_after_privacy_authorization(
                    wf_id,
                    reviewer_confirmed=True,
                    manual_document_type=manual_cat or rt.manual_category_override,
                    confirm_semantic_suggestion=confirm_sem,
                )
            )
            return _handle_stage3_response(
                lg_state, rt, cfg, wf_resp, analysis_svc, executed, t0
            )

        if pend.gate_type == "stage3_classification_confirmation":
            analysis_svc = registry.services.get_analysis_service()
            wf_id = rt.stage3_analysis_workflow_id or pend.reference_id
            if not approved:
                wf_resp = _call_child_stage3(
                    lambda: analysis_svc.confirm_classification(wf_id, confirm_suggested_label=False)
                )
            else:
                eff_confirm = (
                    bool(raw_confirm)
                    if raw_confirm is not None
                    else (False if (manual_cat or rt.manual_category_override) else True)
                )
                wf_resp = _call_child_stage3(
                    lambda: analysis_svc.confirm_classification(
                        wf_id,
                        confirm_suggested_label=eff_confirm,
                        manual_document_type=manual_cat or rt.manual_category_override,
                    )
                )
            return _handle_stage3_response(
                lg_state, rt, cfg, wf_resp, analysis_svc, executed, t0
            )

        if pend.gate_type == "stage3_checkpoint_b":
            analysis_svc = registry.services.get_analysis_service()
            wf_id = rt.stage3_analysis_workflow_id or pend.reference_id
            if not approved:
                wf_resp = _call_child_stage3(lambda: analysis_svc.decline_summary_authorization(wf_id))
                rt.agent_state.pending_human_approval = None
                rt.approval_expires_at_monotonic = None
                rt.agent_state.warnings.extend(
                    w for w in wf_resp.warnings if w not in rt.agent_state.warnings
                )
                rt.agent_state.status = "partial_success"
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return {**lg_state, "needs_human_approval": False, "status": "partial_success"}

            wf_resp = _call_child_stage3(
                lambda: analysis_svc.resume_for_summary(wf_id, reviewer_confirmed=True)
            )
            rt.operation_outputs["summary_result"] = (
                wf_resp.document_summary.model_dump() if wf_resp.document_summary else None
            )
            rt.agent_state.privacy_review_status.human_approval_granted = True
            rt.agent_state.pending_human_approval = None
            rt.approval_expires_at_monotonic = None
            rt.agent_state.warnings.extend(w for w in wf_resp.warnings if w not in rt.agent_state.warnings)
            final_st = "completed" if wf_resp.workflow_status == "completed" else "partial_success"
            rt.agent_state.status = final_st  # type: ignore[assignment]
            new_executed = list(executed) + ["authorize_checkpoint_b"]
            if rt.operation_outputs.get("summary_result") is not None:
                new_executed.append("generate_summary")
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return {
                **lg_state,
                "executed_tools": new_executed,
                "needs_human_approval": False,
                "status": final_st,
            }

        if pend.gate_type == "stage4_rag_qa":
            prep = rt.stage4_qa_preparation
            if prep is None:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state, rt, code="PREPARATION_MISSING", message="Stage 4 Q&A preparation expired or missing."
                )

            if not approved:
                rt.agent_state.privacy_review_status.human_approval_granted = False
                rt.agent_state.pending_human_approval = None
                rt.operation_outputs["qa_result"] = {
                    "answer_status": "rejected",
                    "answer": "External RAG Q&A transmission rejected by reviewer; no Gemini API call made.",
                    "citations": [],
                    "privacy_authorization_status": "rejected_by_reviewer",
                }
                rt.agent_state.status = "partial_success"
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return {**lg_state, "needs_human_approval": False, "status": "partial_success"}

            try:
                qa_svc = registry.services.get_rag_qa_service()
                tok = qa_svc.authorize_qa_request(prep, reviewer_confirmed=True)
                qa_resp = qa_svc.answer_authorized_question(prep, authorization=tok)
            except PrivacyAuthorizationError as exc:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state,
                    rt,
                    code="RAG_AUTHORIZATION_INVALIDATED",
                    message=str(exc),
                    status="partial_success",
                )
            except _DB_ERRORS as exc:
                rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
                return _safe_error_transition(
                    lg_state,
                    rt,
                    code="SERVICE_UNAVAILABLE",
                    message=f"PostgreSQL unavailable during RAG authorization ({type(exc).__name__}).",
                    status="partial_success",
                )

            rt.agent_state.privacy_review_status.human_approval_granted = True
            rt.agent_state.pending_human_approval = None
            rt.operation_outputs["qa_result"] = qa_resp.model_dump()
            rt.verified_citations = [c.model_dump() for c in qa_resp.citations]
            rt.agent_state.warnings.extend(w for w in qa_resp.warnings if w not in rt.agent_state.warnings)
            final_st = "partial_success" if qa_resp.answer_status == "unavailable" else "completed"
            rt.agent_state.status = final_st  # type: ignore[assignment]
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return {
                **lg_state,
                "executed_tools": executed + ["authorize_rag_qa"],
                "needs_human_approval": False,
                "status": final_st,
            }

        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        return _safe_error_transition(lg_state, rt, code="UNKNOWN_GATE", message=f"Unsupported gate {pend.gate_type!r}.")

    def _handle_stage3_response(
        lg_state: LangGraphWorkflowState,
        rt: TransientWorkflowRuntime,
        cfg: AgentSettings,
        wf_resp: Any,
        analysis_svc: Any,
        executed: list[str],
        t0: float,
    ) -> LangGraphWorkflowState:
        rt.agent_state.privacy_review_status.human_approval_granted = True
        rt.agent_state.warnings.extend(w for w in wf_resp.warnings if w not in rt.agent_state.warnings)

        if wf_resp.structured_extraction is not None:
            rt.operation_outputs["extraction_result"] = wf_resp.structured_extraction.model_dump()
        if wf_resp.validation_result is not None:
            rt.operation_outputs["validation_result"] = wf_resp.validation_result.model_dump()

        if wf_resp.workflow_status == "awaiting_classification_confirmation":
            try:
                internal = analysis_svc._resolve_state(rt.stage3_analysis_workflow_id)
            except (WorkflowSessionExpiredError, KeyError) as exc:
                raise WorkflowSecurityError(
                    "STAGE3_CHILD_WORKFLOW_EXPIRED",
                    "Associated Stage 3 analysis session expired or could not be found.",
                ) from exc
            sugg = wf_resp.semantic_classification.suggested_label if wf_resp.semantic_classification else None
            base_sha = internal.prepared_external.payload_sha256 if internal.prepared_external else ("0" * 64)
            base_preview = (
                internal.prepared_external.sanitized_text
                if internal.prepared_external is not None
                else f"Semantic suggestion: {sugg or 'Unknown'}"
            )
            rt.approval_expires_at_monotonic = time.monotonic() + float(cfg.approval_expiration_seconds)
            rt.agent_state.pending_human_approval = PendingHumanApprovalState(
                gate_type="stage3_classification_confirmation",
                reference_id=str(rt.stage3_analysis_workflow_id),
                permitted_operation="confirm_classification_category",
                payload_sha256=base_sha,
                sanitized_preview=base_preview,
                suggested_label=sugg,
                privacy_warnings=list(wf_resp.warnings),
                expires_in_seconds=float(cfg.approval_expiration_seconds),
                reason=f"Confirm suggested category {sugg!r} or provide manual_category_override.",
            )
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return {
                **lg_state,
                "executed_tools": executed + ["authorize_checkpoint_a"],
                "needs_human_approval": True,
                "approval_gate": "stage3_classification_confirmation",
                "status": "awaiting_approval",
            }

        if wf_resp.workflow_status == "awaiting_summary_authorization" and rt.include_summary_checkpoint:
            try:
                internal = analysis_svc._resolve_state(rt.stage3_analysis_workflow_id)
            except (WorkflowSessionExpiredError, KeyError) as exc:
                raise WorkflowSecurityError(
                    "STAGE3_CHILD_WORKFLOW_EXPIRED",
                    "Associated Stage 3 analysis session expired before Checkpoint B preparation.",
                ) from exc
            ps = internal.prepared_summary
            if ps is None:
                raise WorkflowSecurityError(
                    "INVALID_CHILD_WORKFLOW_STATE",
                    "Checkpoint B summary payload was not prepared cleanly.",
                )
            rt.approval_expires_at_monotonic = time.monotonic() + float(cfg.approval_expiration_seconds)
            rt.agent_state.pending_human_approval = PendingHumanApprovalState(
                gate_type="stage3_checkpoint_b",
                reference_id=str(rt.stage3_analysis_workflow_id),
                permitted_operation="summarization",
                payload_sha256=ps.payload_sha256,
                sanitized_preview=ps.combined_payload_text,
                privacy_warnings=list(ps.privacy_warnings),
                blocking_concerns=list(ps.blocking_privacy_concerns),
                expires_in_seconds=float(cfg.approval_expiration_seconds),
                reason="Fresh Checkpoint B approval required for derived summary payload.",
            )
            rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
            return {
                **lg_state,
                "executed_tools": executed + ["authorize_checkpoint_a", "extract_and_validate"],
                "needs_human_approval": True,
                "approval_gate": "stage3_checkpoint_b",
                "status": "awaiting_approval",
            }

        rt.agent_state.pending_human_approval = None
        rt.approval_expires_at_monotonic = None
        if wf_resp.workflow_status in ("completed", "awaiting_summary_authorization") and wf_resp.validation_result is not None:
            final_st = "completed"
        elif wf_resp.workflow_status in ("partial_success", "unsupported_document", "paused_external_unavailable"):
            final_st = "partial_success"
        else:
            final_st = "failed"
        rt.agent_state.status = final_st  # type: ignore[assignment]
        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        return {
            **lg_state,
            "executed_tools": executed + ["authorize_checkpoint_a", "extract_and_validate"],
            "needs_human_approval": False,
            "status": final_st,
        }

    # 8. Assemble final response
    def assemble_final_response(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        t0 = time.perf_counter()
        rt = _require_rt(lg_state)
        rt.active_execution_ms += (time.perf_counter() - t0) * 1000.0
        status_str = str(lg_state.get("status", rt.agent_state.status))
        if status_str == "running":
            status_str = "completed"
        rt.agent_state.status = status_str  # type: ignore[assignment]

        res = AgentWorkflowResult(
            workflow_id=rt.workflow_id,
            detected_intent=lg_state.get("resolved_intent"),
            status=status_str,  # type: ignore[arg-type]
            executed_tools=list(lg_state.get("executed_tools", [])),
            classification_result=rt.agent_state.classification_result,
            privacy_review_status=rt.agent_state.privacy_review_status,
            pii_result=rt.operation_outputs.get("pii_result"),
            extraction_result=rt.operation_outputs.get("extraction_result"),
            validation_result=rt.operation_outputs.get("validation_result"),
            summary_result=rt.operation_outputs.get("summary_result"),
            indexing_result=rt.operation_outputs.get("indexing_result"),
            search_result=rt.operation_outputs.get("search_result"),
            qa_result=rt.operation_outputs.get("qa_result"),
            adk_recommendation=rt.operation_outputs.get("adk_recommendation"),
            verified_citations=list(rt.verified_citations),
            pending_approval=(
                rt.agent_state.pending_human_approval if status_str == "awaiting_approval" else None
            ),
            clarification_required=bool(lg_state.get("clarification_required", False)),
            clarification_message=lg_state.get("clarification_message"),
            processing_time_ms=round(rt.active_execution_ms, 2),
            warnings=list(rt.agent_state.warnings),
            errors=list(rt.agent_state.errors),
            checkpoint_cleaned_up=False,
        )
        rt.final_result = res
        return {**lg_state, "status": status_str}

    # 9. Handle errors and cleanup
    def handle_errors_and_cleanup(lg_state: LangGraphWorkflowState) -> LangGraphWorkflowState:
        rt = _require_rt(lg_state)
        runtime_store.scrub_sensitive_working_memory(rt)
        return {**lg_state, "cleaned_up": True}

    return {
        "initialize_workflow": initialize_workflow,
        "determine_intent": determine_intent,
        "validate_request_and_permissions": validate_request_and_permissions,
        "execute_selected_tools": execute_selected_tools,
        "handle_classification_uncertainty": handle_classification_uncertainty,
        "prepare_human_approval": prepare_human_approval,
        "resume_authorized_operations": resume_authorized_operations,
        "assemble_final_response": assemble_final_response,
        "handle_errors_and_cleanup": handle_errors_and_cleanup,
    }
