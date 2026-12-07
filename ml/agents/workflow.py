"""Public Stage 5 Phase 5.2 LangGraph workflow orchestrator with security, cleanup, and worker bounds."""

from __future__ import annotations

import atexit
import logging
import secrets
import threading
import time
import weakref
from collections.abc import Sequence
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from ml.genai.config import disable_external_tracing_env

from ml.agents.config import AgentSettings, resolve_agent_settings
from ml.agents.graph import build_agent_workflow_graph
from ml.agents.intent_service import ADKIntentService
from ml.agents.nodes import (
    LangGraphWorkflowState,
    TransientRuntimeStore,
    TransientWorkflowRuntime,
)
from ml.agents.registry import AgentToolRegistry, build_default_tool_registry
from ml.agents.schemas import (
    AgentWorkflowResult,
    MaskingModeLiteral,
    PendingHumanApprovalState,
)
from ml.agents.tools import AgentServiceContainer

_logger = logging.getLogger("docusafe.agents.workflow")
_TERMINAL_STATUSES = frozenset(
    {"completed", "partial_success", "failed", "clarification_required", "cancelled"}
)


class WorkflowSecurityError(PermissionError):
    """Raised on unauthorized cross-owner, missing-scope, or invalid-workflow access."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(message)


class WorkflowCapacityError(RuntimeError):
    """Raised when bounded concurrent workflow worker slots are saturated."""


class AgentWorkflowOrchestrator:
    """Thread-bounded orchestrator managing LangGraph execution, interrupts, security, and cleanup."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        services: AgentServiceContainer | None = None,
        registry: AgentToolRegistry | None = None,
        adk_intent_service: ADKIntentService | None = None,
        checkpointer: InMemorySaver | None = None,
        max_concurrent_workers: int = 2,
        worker_acquire_timeout_seconds: float = 5.0,
        reaper_interval_seconds: float = 15.0,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings
        self.services = services or AgentServiceContainer()
        self.registry = registry or build_default_tool_registry(settings=settings, services=self.services)
        self.adk_intent_service = adk_intent_service or ADKIntentService(agent_settings=settings)
        self.checkpointer = checkpointer or InMemorySaver()
        self.runtime_store = TransientRuntimeStore(
            max_workflows=(settings.max_active_workflows if settings else 32)
        )
        self.graph = build_agent_workflow_graph(
            registry=self.registry,
            runtime_store=self.runtime_store,
            checkpointer=self.checkpointer,
            settings=settings,
            adk_intent_service=self.adk_intent_service,
        )
        self._worker_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_workers)))
        self._acquire_timeout = max(0.1, float(worker_acquire_timeout_seconds))
        self._stop_reaper = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        if reaper_interval_seconds > 0:
            self_ref = weakref.ref(self)
            stop_ev = self._stop_reaper
            interval = float(reaper_interval_seconds)

            def _reaper_loop() -> None:
                while not stop_ev.wait(timeout=interval):
                    obj = self_ref()
                    if obj is None:
                        break
                    try:
                        obj.cleanup_expired()
                    except Exception:
                        pass

            self._reaper_thread = threading.Thread(
                target=_reaper_loop,
                name="docusafe-agent-reaper",
                daemon=True,
            )
            self._reaper_thread.start()
            atexit.register(stop_ev.set)

    def shutdown(self) -> None:
        """Stop background cleanup reaper and purge all transient workflow runtimes/checkpoints."""
        self._stop_reaper.set()
        for rt in self.runtime_store.all_runtimes():
            if rt.stage3_analysis_workflow_id:
                try:
                    self.services.get_analysis_service().delete_session(rt.stage3_analysis_workflow_id)
                except Exception:
                    pass
            self._delete_checkpoint_thread(rt.thread_id)
            self.runtime_store.remove(rt.workflow_id)

    def _effective_settings(self) -> AgentSettings:
        return self.settings or resolve_agent_settings()

    def _acquire_worker_slot(self) -> None:
        if not self._worker_sem.acquire(timeout=self._acquire_timeout):
            raise WorkflowCapacityError("Agent workflow execution slots are busy; retry shortly.")

    def _delete_checkpoint_thread(self, thread_id: str) -> None:
        try:
            self.checkpointer.delete_thread(thread_id)
        except Exception:
            pass

    def cleanup_expired(self) -> int:
        """Purge expired awaiting-approval workflows, artifacts, and LangGraph checkpoints."""
        now = time.monotonic()
        removed = 0
        for rt in self.runtime_store.all_runtimes():
            if (
                rt.agent_state.status == "awaiting_approval"
                and rt.approval_expires_at_monotonic is not None
                and now > rt.approval_expires_at_monotonic
            ):
                if rt.stage3_analysis_workflow_id:
                    try:
                        self.services.get_analysis_service().delete_session(rt.stage3_analysis_workflow_id)
                    except Exception:
                        pass
                self._delete_checkpoint_thread(rt.thread_id)
                self.runtime_store.remove(rt.workflow_id)
                removed += 1
        return removed

    def _extract_result_from_invoke(
        self,
        rt: TransientWorkflowRuntime,
        out_state: dict[str, Any],
    ) -> AgentWorkflowResult:
        interrupts = out_state.get("__interrupt__")
        if interrupts:
            intr = interrupts[0]
            ival = intr.value if hasattr(intr, "value") else intr
            pend = rt.agent_state.pending_human_approval
            if pend is None and isinstance(ival, dict):
                pend = PendingHumanApprovalState(
                    gate_type=ival["gate_type"],
                    reference_id=ival["reference_id"],
                    permitted_operation=ival["permitted_operation"],
                    payload_sha256=ival["payload_sha256"],
                    sanitized_preview=ival.get("sanitized_preview", ""),
                    suggested_label=ival.get("suggested_label"),
                    privacy_warnings=list(ival.get("privacy_warnings", [])),
                    blocking_concerns=list(ival.get("blocking_concerns", [])),
                    expires_in_seconds=ival.get("expires_in_seconds"),
                    reason=ival.get("reason", "Human privacy authorization required."),
                )
            res = AgentWorkflowResult(
                workflow_id=rt.workflow_id,
                detected_intent=out_state.get("resolved_intent"),
                status="awaiting_approval",
                executed_tools=list(out_state.get("executed_tools", [])),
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
                pending_approval=pend,
                processing_time_ms=round(rt.active_execution_ms, 2),
                warnings=list(rt.agent_state.warnings),
                errors=list(rt.agent_state.errors),
                checkpoint_cleaned_up=False,
            )
            rt.final_result = res
            return res

        res = rt.final_result
        assert res is not None
        if res.status in _TERMINAL_STATUSES:
            # Purge Stage 3 session and LangGraph checkpoint cleanly after terminal completion
            if rt.stage3_analysis_workflow_id:
                try:
                    self.services.get_analysis_service().delete_session(rt.stage3_analysis_workflow_id)
                except Exception:
                    pass
            self._delete_checkpoint_thread(rt.thread_id)
            self.runtime_store.scrub_sensitive_working_memory(rt)
            res = res.model_copy(update={"checkpoint_cleaned_up": True})
            rt.final_result = res
        return res

    def start_workflow(
        self,
        *,
        owner_id: str,
        user_request: str | None = None,
        explicit_intent: str | None = None,
        text: str | None = None,
        pages: list[str] | None = None,
        query: str | None = None,
        document_name: str | None = None,
        document_id: str | None = None,
        document_category: str | None = None,
        manual_category_override: str | None = None,
        masking_mode: MaskingModeLiteral = "entity_replacement",
        caller_redactions: Sequence[str] = (),
        session_id: str | None = None,
        auth_verified: bool = True,
        include_summary_checkpoint: bool = False,
    ) -> AgentWorkflowResult:
        """Start a bounded, privacy-safe LangGraph workflow up to completion, clarification, or interrupt."""
        self.cleanup_expired()
        if not owner_id or not owner_id.strip():
            raise WorkflowSecurityError("MISSING_OWNER_SCOPE", "Trusted owner_id is required.")

        wid = f"lgwf_{secrets.token_hex(10)}"
        thread_id = f"thread_{wid}"
        agent_state = self.registry.create_workflow_state(
            owner_id=owner_id.strip(),
            user_intent="combined_document_analysis",
            session_id=session_id,
            auth_verified=auth_verified,
            manual_category_override=manual_category_override,
            workflow_id=wid,
        )
        rt = TransientWorkflowRuntime(
            workflow_id=wid,
            thread_id=thread_id,
            owner_id=owner_id.strip(),
            session_id=session_id,
            auth_verified=auth_verified,
            agent_state=agent_state,
            user_request=user_request,
            explicit_intent=explicit_intent,
            text=text,
            pages=list(pages) if pages is not None else None,
            query=query,
            document_name=document_name,
            document_id=document_id,
            document_category=document_category,
            manual_category_override=manual_category_override,
            masking_mode=masking_mode,
            caller_redactions=tuple(str(r) for r in caller_redactions if str(r).strip()),
            include_summary_checkpoint=include_summary_checkpoint,
        )
        evicted = self.runtime_store.put(rt)
        for old_rt in evicted:
            self._delete_checkpoint_thread(old_rt.thread_id)
            self.runtime_store.scrub_sensitive_working_memory(old_rt)

        self._acquire_worker_slot()
        try:
            with rt.lock:
                init_state: LangGraphWorkflowState = {
                    "workflow_id": wid,
                    "owner_id": rt.owner_id,
                    "explicit_intent": explicit_intent,
                    "executed_tools": [],
                    "status": "pending",
                }
                out_state = self.graph.invoke(
                    init_state,
                    config={"configurable": {"thread_id": thread_id}},
                )
                return self._extract_result_from_invoke(rt, out_state)
        finally:
            self._worker_sem.release()

    def resume_workflow(
        self,
        *,
        workflow_id: str,
        owner_id: str,
        approved: bool,
        expected_payload_sha256: str,
        manual_category_override: str | None = None,
        confirm_semantic_suggestion: bool = True,
    ) -> AgentWorkflowResult:
        """Resume an awaiting_approval workflow only after strict owner, TTL, and SHA-256 checks."""
        rt = self.runtime_store.get(workflow_id)
        if rt is None:
            raise WorkflowSecurityError("WORKFLOW_NOT_FOUND", "Workflow not found or already purged.")
        if rt.owner_id != owner_id.strip():
            raise WorkflowSecurityError("CROSS_OWNER_ACCESS", "Cross-owner workflow resume denied.")
        if rt.cancelled:
            raise WorkflowSecurityError("WORKFLOW_CANCELLED", "Cancelled workflow cannot be resumed.")
        if rt.agent_state.status != "awaiting_approval":
            raise WorkflowSecurityError(
                "WORKFLOW_NOT_AWAITING_APPROVAL",
                f"Cannot resume workflow in status={rt.agent_state.status!r}.",
            )

        if not rt.lock.acquire(blocking=False):
            raise WorkflowSecurityError(
                "CONCURRENT_RESUME_CONFLICT",
                "Another resume operation is already in progress for this workflow.",
            )
        try:
            self._acquire_worker_slot()
            try:
                out_state = self.graph.invoke(
                    Command(
                        resume={
                            "caller_owner_id": owner_id.strip(),
                            "approved": bool(approved),
                            "expected_payload_sha256": expected_payload_sha256.strip(),
                            "manual_category_override": manual_category_override,
                            "confirm_semantic_suggestion": bool(confirm_semantic_suggestion),
                        }
                    ),
                    config={"configurable": {"thread_id": rt.thread_id}},
                )
                return self._extract_result_from_invoke(rt, out_state)
            finally:
                self._worker_sem.release()
        finally:
            rt.lock.release()

    def cancel_workflow(self, *, workflow_id: str, owner_id: str) -> AgentWorkflowResult:
        """Cancel workflow and clean up transient artifacts and LangGraph checkpoint immediately."""
        rt = self.runtime_store.get(workflow_id)
        if rt is None:
            raise WorkflowSecurityError("WORKFLOW_NOT_FOUND", "Workflow not found.")
        if rt.owner_id != owner_id.strip():
            raise WorkflowSecurityError("CROSS_OWNER_ACCESS", "Cross-owner workflow cancellation denied.")

        with rt.lock:
            rt.cancelled = True
            rt.agent_state.status = "cancelled"
            rt.agent_state.pending_human_approval = None
            if rt.stage3_analysis_workflow_id:
                try:
                    self.services.get_analysis_service().delete_session(rt.stage3_analysis_workflow_id)
                except Exception:
                    pass
            self._delete_checkpoint_thread(rt.thread_id)
            self.runtime_store.scrub_sensitive_working_memory(rt)
            res = AgentWorkflowResult(
                workflow_id=rt.workflow_id,
                detected_intent=rt.agent_state.user_intent,
                status="cancelled",
                executed_tools=[rec.tool_name for rec in rt.agent_state.tool_execution_history if rec.success],
                classification_result=rt.agent_state.classification_result,
                privacy_review_status=rt.agent_state.privacy_review_status,
                pending_approval=None,
                processing_time_ms=round(rt.active_execution_ms, 2),
                warnings=list(rt.agent_state.warnings),
                errors=list(rt.agent_state.errors),
                checkpoint_cleaned_up=True,
            )
            rt.final_result = res
            return res

    def get_workflow_status(self, *, workflow_id: str, owner_id: str) -> AgentWorkflowResult:
        rt = self.runtime_store.get(workflow_id)
        if rt is None:
            raise WorkflowSecurityError("WORKFLOW_NOT_FOUND", "Workflow not found.")
        if rt.owner_id != owner_id.strip():
            raise WorkflowSecurityError("CROSS_OWNER_ACCESS", "Cross-owner workflow access denied.")
        if rt.final_result is not None:
            return rt.final_result
        return AgentWorkflowResult(
            workflow_id=rt.workflow_id,
            detected_intent=rt.agent_state.user_intent,
            status=rt.agent_state.status,
            executed_tools=[rec.tool_name for rec in rt.agent_state.tool_execution_history if rec.success],
            classification_result=rt.agent_state.classification_result,
            privacy_review_status=rt.agent_state.privacy_review_status,
            pending_approval=rt.agent_state.pending_human_approval,
            processing_time_ms=round(rt.active_execution_ms, 2),
            warnings=list(rt.agent_state.warnings),
            errors=list(rt.agent_state.errors),
            checkpoint_cleaned_up=False,
        )

    def inspect_checkpoint_state(self, workflow_id: str) -> dict[str, Any] | None:
        """Inspect persisted LangGraph checkpoint snapshot (verifies absence of raw sensitive text)."""
        cfg = {"configurable": {"thread_id": f"thread_{workflow_id}"}}
        snap = self.graph.get_state(cfg)
        if not snap or not snap.values:
            return None
        return dict(snap.values)
