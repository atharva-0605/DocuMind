"""Stage 5 Phase 5.5 FastAPI service integrating LangGraph + Google ADK orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
import asyncio
import hashlib
import hmac
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from fastapi import UploadFile

from backend.config import Settings
from backend.schemas import (
    PRIVACY_REVIEW_DISCLAIMER,
    AgentPendingApprovalSchema,
    AgentReadyResponse,
    AgentSessionCreateRequest,
    AgentSessionCreateResponse,
    AgentWorkflowCancelResponse,
    AgentWorkflowResponse,
    AgentWorkflowResumeRequest,
    AgentWorkflowReviewResponse,
    AgentWorkflowStartRequest,
)
from backend.services.classification_service import _require_verified_bundle
from backend.services.document_service import stream_and_extract_upload
from backend.services.model_service import ModelService
from backend.services.pii_service import PIIService, _require_ready_pii_service
from backend.services.rag_service import _SESSION_POLICY_NOTE, RAGAPIService
from backend.utils.exceptions import (
    APIError,
    CapacityExceededError,
    InvalidDocumentError,
    ProcessingTimeoutError,
)
from ml.agents import (
    ADKIntentService,
    AgentServiceContainer,
    AgentSettings,
    AgentWorkflowOrchestrator,
    AgentWorkflowResult,
    DocuSafeADKIntentAgent,
    WorkflowCapacityError,
    WorkflowSecurityError,
    resolve_agent_settings,
)
from ml.agents.nodes import TransientWorkflowRuntime
from ml.agents.schemas import MaskingModeLiteral
from ml.config import UNKNOWN_CLASS
from ml.genai.client import GeminiStructuredClient
from ml.genai.config import disable_external_tracing_env, resolve_genai_settings
from ml.genai.privacy import compute_payload_sha256, sanitize_external_references
from ml.genai.workflow import (
    DocumentAnalysisService,
    InvalidWorkflowTransitionError,
    WorkflowSessionExpiredError,
)
from ml.pii.masking import get_cached_pii_model
from ml.rag import RAGSettings, resolve_rag_settings
from ml.rag.config import RAG_SUPPORTED_CATEGORIES
from ml.rag.retrieval import format_retrieved_chunk_block

_logger = logging.getLogger("docusafe.api.agents")
_T = TypeVar("_T")

_WORKFLOW_ID_RE = re.compile(r"^lgwf_[A-Za-z0-9_-]{8,64}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,96}$")
_VALID_INTENTS: frozenset[str] = frozenset(
    {
        "document_classification",
        "privacy_inspection",
        "privacy_masking",
        "privacy_inspection_and_masking",
        "document_analysis_and_validation",
        "document_indexing",
        "document_search",
        "grounded_question_answering",
        "combined_document_analysis",
    }
)
_VALID_MASKING_MODES: frozenset[str] = frozenset(
    {"entity_replacement", "partial_masking", "complete_redaction"}
)
_VALID_OVERRIDE_CATEGORIES: frozenset[str] = frozenset(RAG_SUPPORTED_CATEGORIES) | {UNKNOWN_CLASS}


async def _await_agent_worker_release(
    worker_task: asyncio.Task[Any],
    semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None,
) -> None:
    """Ensure semaphore slot is held until the underlying thread genuinely finishes."""
    current = asyncio.current_task()
    try:
        try:
            await asyncio.shield(worker_task)
        except BaseException:
            pass
    finally:
        semaphore.release()
        if active_workers is not None and current is not None:
            active_workers.discard(current)


async def run_agent_bounded(
    fn: Callable[[], _T],
    *,
    settings: Settings,
    agent_cfg: AgentSettings,
    agent_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> _T:
    """Offload synchronous LangGraph/ADK calls cleanly without early semaphore release."""
    try:
        await asyncio.wait_for(
            agent_semaphore.acquire(),
            timeout=settings.agent_acquire_timeout_seconds,
        )
    except TimeoutError as exc:
        raise CapacityExceededError(
            "Stage 5 agent concurrency capacity is busy. Please retry shortly."
        ) from exc

    worker_task: asyncio.Task[_T] = asyncio.create_task(asyncio.to_thread(fn))
    sem_released = False
    wall_timeout = float(agent_cfg.max_workflow_duration_seconds) + 15.0
    try:
        return await asyncio.wait_for(asyncio.shield(worker_task), timeout=wall_timeout)
    except TimeoutError as exc:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_agent_worker_release(worker_task, agent_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise ProcessingTimeoutError("Stage 5 agent workflow request timed out.") from exc
    except asyncio.CancelledError:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_agent_worker_release(worker_task, agent_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise
    finally:
        if not sem_released:
            agent_semaphore.release()


def _parse_bool_flag(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise InvalidDocumentError("INVALID_BOOLEAN_PARAM", f"Invalid boolean form parameter {raw!r}.")


def _parse_redactions(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return []
    import json

    txt = raw.strip()
    if txt.startswith("["):
        try:
            parsed = json.loads(txt)
        except json.JSONDecodeError as exc:
            raise InvalidDocumentError("INVALID_CALLER_REDACTIONS", "Malformed JSON array for caller_redactions.") from exc
        if not isinstance(parsed, list):
            raise InvalidDocumentError("INVALID_CALLER_REDACTIONS", "caller_redactions must be a JSON array.")
        items = [str(x).strip() for x in parsed if str(x).strip()]
    else:
        items = [seg.strip() for seg in txt.split(",") if seg.strip()]
    if len(items) > 32:
        raise InvalidDocumentError("TOO_MANY_REDACTIONS", "caller_redactions supports at most 32 items.")
    return items


def parse_agent_workflow_form(form_fields: Mapping[str, str]) -> AgentWorkflowStartRequest:
    """Validate multipart form fields into a strict AgentWorkflowStartRequest."""
    allowed_fields = {
        "user_request",
        "explicit_intent",
        "text",
        "query",
        "document_id",
        "document_name",
        "document_category",
        "manual_category_override",
        "masking_mode",
        "caller_redactions",
        "include_summary_checkpoint",
    }
    unknown = sorted(set(form_fields.keys()) - allowed_fields)
    if unknown:
        raise InvalidDocumentError(
            "UNEXPECTED_FORM_FIELDS",
            f"Unsupported multipart field(s): {', '.join(unknown)}.",
        )

    explicit_intent = (form_fields.get("explicit_intent") or "").strip() or None
    if explicit_intent is not None and explicit_intent not in _VALID_INTENTS:
        raise InvalidDocumentError("INVALID_INTENT", f"Unsupported explicit_intent {explicit_intent!r}.")

    doc_cat = (form_fields.get("document_category") or "").strip() or None
    if doc_cat is not None and doc_cat not in _VALID_OVERRIDE_CATEGORIES:
        raise InvalidDocumentError("INVALID_DOCUMENT_CATEGORY", f"Unsupported document_category {doc_cat!r}.")

    manual_cat = (form_fields.get("manual_category_override") or "").strip() or None
    if manual_cat is not None and manual_cat not in _VALID_OVERRIDE_CATEGORIES:
        raise InvalidDocumentError(
            "INVALID_CATEGORY_OVERRIDE", f"Unsupported manual_category_override {manual_cat!r}."
        )

    mask_mode = (form_fields.get("masking_mode") or "entity_replacement").strip()
    if mask_mode not in _VALID_MASKING_MODES:
        raise InvalidDocumentError("INVALID_MASKING_MODE", f"Unsupported masking_mode {mask_mode!r}.")

    doc_id = (form_fields.get("document_id") or "").strip() or None
    if doc_id is not None and not _DOC_ID_RE.match(doc_id):
        raise InvalidDocumentError("INVALID_DOCUMENT_ID", "Invalid document_id format.")

    return AgentWorkflowStartRequest(
        user_request=(form_fields.get("user_request") or "").strip() or None,
        explicit_intent=explicit_intent,  # type: ignore[arg-type]
        text=form_fields.get("text") or None,
        query=(form_fields.get("query") or "").strip() or None,
        document_id=doc_id,
        document_name=(form_fields.get("document_name") or "").strip() or None,
        document_category=doc_cat,  # type: ignore[arg-type]
        manual_category_override=manual_cat,  # type: ignore[arg-type]
        masking_mode=mask_mode,  # type: ignore[arg-type]
        caller_redactions=_parse_redactions(form_fields.get("caller_redactions")),
        include_summary_checkpoint=_parse_bool_flag(form_fields.get("include_summary_checkpoint"), default=False),
    )


def _map_security_error(exc: WorkflowSecurityError) -> APIError:
    code = exc.error_code
    if code == "WORKFLOW_NOT_FOUND":
        return APIError(404, code, str(exc))
    if code in {"CROSS_OWNER_ACCESS", "CROSS_OWNER_RESUME_FORBIDDEN", "MISSING_OWNER_SCOPE"}:
        return APIError(403, code, str(exc))
    if code in {
        "WORKFLOW_CANCELLED",
        "APPROVAL_EXPIRED",
        "PREPARATION_MISSING",
        "STAGE3_CHILD_WORKFLOW_EXPIRED",
        "STAGE3_CHILD_WORKFLOW_MISSING",
    }:
        return APIError(410, code, str(exc))
    if code in {
        "WORKFLOW_NOT_AWAITING_APPROVAL",
        "CONCURRENT_RESUME_CONFLICT",
        "DUPLICATE_AUTHORIZATION_ATTEMPT",
        "PAYLOAD_SHA256_MISMATCH",
        "INVALID_CHILD_WORKFLOW_STATE",
    }:
        return APIError(409, code, str(exc))
    return APIError(400, code, str(exc))


class AgentAPIService:
    """FastAPI orchestration adapter sharing Stage 1-4 services, sessions, and privacy controls."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_service: ModelService,
        pii_service: PIIService,
        rag_api_service: RAGAPIService,
        auth_service: Any | None = None,
        agent_settings_override: AgentSettings | None = None,
        rag_settings_override: RAGSettings | None = None,
        genai_client_override: GeminiStructuredClient | None = None,
        adk_runner_override: Any = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings
        self.model_service = model_service
        self.pii_service = pii_service
        self.rag_api_service = rag_api_service
        self.auth_service = auth_service
        self._agent_settings_override = agent_settings_override
        self._rag_settings_override = rag_settings_override
        self._genai_client_override = genai_client_override
        self._adk_runner_override = adk_runner_override

        self._container = AgentServiceContainer(disable_stage4=True)
        self._orchestrator: AgentWorkflowOrchestrator | None = None
        self._last_genai_key: tuple[Any, ...] | None = None
        self._last_rag_key: tuple[Any, ...] | None = None
        self._ocr_meta_by_workflow: dict[str, tuple[list[str], dict[str, Any] | None]] = {}

        self.rag_api_service.register_session_invalidation_callback(self._on_dev_session_invalidated)

    def _effective_agent_settings(self) -> AgentSettings:
        return self._agent_settings_override or resolve_agent_settings()

    def _effective_rag_settings(self) -> RAGSettings:
        return self._rag_settings_override or self.rag_api_service._effective_rag_settings()

    def _effective_genai_client(self) -> GeminiStructuredClient:
        if self._genai_client_override is not None:
            return self._genai_client_override
        return self.rag_api_service._effective_genai_client()

    def _sync_container_and_orchestrator(self) -> AgentWorkflowOrchestrator:
        """Keep shared Stage 1-4 handles synchronized cleanly without wiping active workflows."""
        if self.model_service.is_ready and self.model_service.predictor_bundle is not None:
            self._container._stage1_bundle = self.model_service.predictor_bundle
        if self.pii_service.bundle is not None:
            self._container._pii_bundle = self.pii_service.bundle

        ag_cfg = self._effective_agent_settings()
        ge_client = self._effective_genai_client()
        raw_api_key = (
            ge_client.settings.google_api_key.get_secret_value().strip()
            if ge_client.settings.google_api_key is not None
            else ""
        )
        key_fp = hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()[:16] if raw_api_key else ""
        override_id = id(self._genai_client_override) if self._genai_client_override is not None else 0
        ge_key = (
            override_id,
            ge_client.settings.genai_enabled,
            ge_client.settings.gemini_model,
            ge_client.settings.genai_timeout_seconds,
            key_fp,
        )
        if self._container._analysis_service is None:
            child_cap = max(int(self.settings.max_analysis_sessions), int(ag_cfg.max_active_workflows))
            child_ttl = max(float(self.settings.analysis_session_ttl_seconds), float(ag_cfg.approval_expiration_seconds))
            self._container._analysis_service = DocumentAnalysisService(
                settings=self.settings,
                stage1_bundle=self._container._stage1_bundle,
                pii_bundle=self._container._pii_bundle,
                genai_client=ge_client,
                max_transient_sessions=child_cap,
                session_ttl_seconds=child_ttl,
            )
            self._last_genai_key = ge_key
        else:
            if self._container._stage1_bundle is not None:
                self._container._analysis_service._stage1_bundle = self._container._stage1_bundle
            if self._container._pii_bundle is not None:
                self._container._analysis_service._pii_bundle = self._container._pii_bundle
            if self._last_genai_key != ge_key:
                # Update client in place so active child Stage 3 sessions are NEVER wiped!
                self._container._analysis_service._genai_client = ge_client
                self._last_genai_key = ge_key

        rag_cfg = self._effective_rag_settings()
        dsn_val = rag_cfg.database_url.get_secret_value() if rag_cfg.database_url is not None else ""
        rag_key = (rag_cfg.rag_enabled, dsn_val, rag_cfg.db_schema, override_id)
        if self._last_rag_key != rag_key:
            if rag_cfg.rag_enabled and rag_cfg.database_url is not None:
                try:
                    idx, ret, qa = self.rag_api_service._ensure_rag_stack(rag_cfg)
                    qa._genai_client = ge_client
                    self._container._disable_stage4 = False
                    self._container._rag_settings = rag_cfg
                    self._container._rag_index_service = idx
                    self._container._rag_retrieval_service = ret
                    self._container._rag_qa_service = qa
                except Exception:
                    self._container._disable_stage4 = True
            else:
                self._container._disable_stage4 = True
                self._container._rag_settings = rag_cfg
                self._container._rag_index_service = None
                self._container._rag_retrieval_service = None
                self._container._rag_qa_service = None
            self._last_rag_key = rag_key
        elif self._container._rag_qa_service is not None:
            self._container._rag_qa_service._genai_client = ge_client

        if self._orchestrator is None:
            adk_svc = ADKIntentService(
                agent_settings=self._agent_settings_override,
                adk_agent=DocuSafeADKIntentAgent(
                    agent_settings=self._agent_settings_override,
                    runner_override=self._adk_runner_override,
                ),
            )
            self._orchestrator = AgentWorkflowOrchestrator(
                settings=self._agent_settings_override,
                services=self._container,
                adk_intent_service=adk_svc,
                max_concurrent_workers=self.settings.max_concurrent_agents,
                worker_acquire_timeout_seconds=self.settings.agent_acquire_timeout_seconds,
            )
        elif self._adk_runner_override is not None:
            self._orchestrator.adk_intent_service.adk_agent._runner_override = self._adk_runner_override

        return self._orchestrator

    def initialize_startup(self) -> None:
        """Instantiate orchestrator + reaper once at FastAPI startup safely."""
        self._sync_container_and_orchestrator()

    def _on_dev_session_invalidated(self, session_id: str, _owner_id: str) -> None:
        """Cancel and purge all agent workflows tied to an expired or evicted dev session."""
        if self._orchestrator is None:
            return
        purged = 0
        for rt in self._orchestrator.runtime_store.all_runtimes():
            if rt.session_id == session_id:
                self._orchestrator._discard_child_stage3(rt.stage3_analysis_workflow_id)
                self._orchestrator._delete_checkpoint_thread(rt.thread_id)
                self._orchestrator.runtime_store.scrub_sensitive_working_memory(rt)
                self._orchestrator.runtime_store.remove(rt.workflow_id)
                purged += 1
        if purged > 0:
            _logger.info("Purged %d agent workflow(s) after session invalidation session=%s", purged, session_id)

    def invalidate_auth_session(self, session_id: str, user_id: str) -> None:
        """Purge transient agent workflows belonging to a logged-out, expired, or revoked auth session."""
        self._on_dev_session_invalidated(session_id, user_id)

    def _require_agent_enabled(self) -> tuple[AgentSettings, AgentWorkflowOrchestrator]:
        ag_cfg = self._effective_agent_settings()
        if not ag_cfg.agent_enabled:
            raise APIError(
                503,
                "AGENT_DISABLED",
                "Stage 5 agent workflows are disabled by default (AGENT_ENABLED=false).",
            )
        orch = self._sync_container_and_orchestrator()
        return ag_cfg, orch

    def _authorize_dev_session(
        self,
        *,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None = None,
        rag_session_token: str | None = None,
    ) -> tuple[str, str, float]:
        eff_id = agent_session_id or rag_session_id
        eff_tok = agent_session_token or rag_session_token
        if not eff_id or not eff_id.strip() or not eff_tok or not eff_tok.strip():
            raise APIError(
                401,
                "MISSING_AGENT_SESSION_HEADERS",
                "Protected session headers (X-Agent-Session-ID and X-Agent-Session-Token) are required.",
            )
        return self.rag_api_service.authorize_shared_session(eff_id, eff_tok)

    def _authorize_actor(
        self,
        *,
        auth_session: Any | None,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None = None,
        rag_session_token: str | None = None,
    ) -> tuple[str, str, float]:
        if auth_session is not None:
            ttl_rem = max(
                0.0,
                (auth_session.expires_at - datetime.now(timezone.utc)).total_seconds(),
            )
            return str(auth_session.session_id), str(auth_session.user_id), ttl_rem
        if not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                401,
                "AUTHENTICATION_REQUIRED",
                "Authentication is required. Sign in and pass Authorization: Bearer <token>.",
            )
        return self._authorize_dev_session(
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )

    def _resolve_session_workflow(
        self,
        *,
        orch: AgentWorkflowOrchestrator,
        workflow_id: str,
        session_id: str,
        owner_id: str,
    ) -> TransientWorkflowRuntime:
        wid = workflow_id.strip()
        if not _WORKFLOW_ID_RE.match(wid):
            raise InvalidDocumentError("INVALID_WORKFLOW_ID", "Invalid agent workflow_id format.")
        orch.cleanup_expired()
        rt = orch.runtime_store.get(wid)
        if rt is None:
            raise APIError(
                404,
                "AGENT_WORKFLOW_NOT_FOUND",
                "Agent workflow not found, expired, or interrupted by server restart.",
            )
        if rt.session_id != session_id or rt.owner_id != owner_id:
            raise APIError(
                403,
                "CROSS_SESSION_WORKFLOW_ACCESS",
                "Workflow belongs to a different protected session; access denied.",
            )
        if rt.cancelled:
            raise APIError(410, "WORKFLOW_CANCELLED", "Agent workflow was cancelled.")
        return rt

    def _to_workflow_response(
        self,
        res: AgentWorkflowResult,
        *,
        request_id: str,
        fresh_review_required: bool | None = None,
    ) -> AgentWorkflowResponse:
        pend = None
        if res.pending_approval is not None:
            p = res.pending_approval
            pend = AgentPendingApprovalSchema(
                gate_type=p.gate_type,
                reference_id=p.reference_id,
                permitted_operation=p.permitted_operation,
                payload_sha256=p.payload_sha256,
                suggested_label=p.suggested_label,
                privacy_warnings=list(p.privacy_warnings),
                blocking_concerns=list(p.blocking_concerns),
                expires_in_seconds=p.expires_in_seconds,
                reason=p.reason,
            )

        cls_dict = res.classification_result.model_dump() if res.classification_result is not None else None
        priv_dict: dict[str, Any] | None = None
        if (
            res.privacy_review_status.pii_inspected
            or res.privacy_review_status.external_payload_prepared
            or res.pii_result is not None
        ):
            priv_dict = res.privacy_review_status.model_dump()

        cites = list(res.verified_citations) if res.verified_citations else None
        clar_req = True if res.clarification_required else None
        clar_msg = res.clarification_message if res.clarification_required else None
        ext_flags, ocr_rep = self._ocr_meta_by_workflow.get(res.workflow_id, ([], None))

        return AgentWorkflowResponse(
            request_id=request_id,
            workflow_id=res.workflow_id,
            status=res.status,
            detected_intent=res.detected_intent,
            executed_tools=list(res.executed_tools),
            fresh_review_required=fresh_review_required,
            classification_result=cls_dict,
            privacy_review_status=priv_dict,
            pii_result=res.pii_result,
            extraction_result=res.extraction_result,
            validation_result=res.validation_result,
            summary_result=res.summary_result,
            indexing_result=res.indexing_result,
            search_result=res.search_result,
            qa_result=res.qa_result,
            adk_recommendation=res.adk_recommendation,
            verified_citations=cites,
            pending_approval=pend,
            clarification_required=clar_req,
            clarification_message=clar_msg,
            processing_time_ms=res.processing_time_ms,
            warnings=list(res.warnings),
            errors=list(res.errors),
            checkpoint_cleaned_up=res.checkpoint_cleaned_up,
            extraction_quality_flags=list(ext_flags),
            ocr_quality_report=ocr_rep,
        )

    @staticmethod
    def _extract_history_metrics(res: Any) -> tuple[str, int, int, str | None]:
        """Extract sanitized category, masked PII count, chunk count, and document ID for PostgreSQL logging."""
        cls_obj = getattr(res, "classification_result", None)
        if isinstance(cls_obj, Mapping):
            cls_label = str(cls_obj.get("predicted_label") or UNKNOWN_CLASS)
        elif cls_obj is not None:
            cls_label = str(getattr(cls_obj, "predicted_label", UNKNOWN_CLASS) or UNKNOWN_CLASS)
        else:
            cls_label = UNKNOWN_CLASS

        pii_obj = getattr(res, "pii_result", None)
        if isinstance(pii_obj, Mapping):
            masked_cnt = int(pii_obj.get("total_masked_entities", 0) or 0)
        elif pii_obj is not None:
            masked_cnt = int(getattr(pii_obj, "total_masked_entities", 0) or 0)
        else:
            prs = getattr(res, "privacy_review_status", None)
            masked_cnt = int(getattr(prs, "total_entities_masked", 0) or 0) if prs is not None else 0

        idx_obj = getattr(res, "indexing_result", None)
        chunk_cnt = int(idx_obj.get("chunk_count", 0) or 0) if isinstance(idx_obj, Mapping) else 0
        raw_doc_id = idx_obj.get("document_id") if isinstance(idx_obj, Mapping) else None
        doc_id = str(raw_doc_id) if raw_doc_id else None
        return cls_label, masked_cnt, chunk_cnt, doc_id

    def get_readiness_status(self) -> tuple[int, AgentReadyResponse]:
        """Return sanitized Stage 5 + dependency readiness without exposing keys or DSNs."""
        if self._orchestrator is not None:
            self._orchestrator.cleanup_expired()
        ag_cfg = self._effective_agent_settings()
        rag_cfg = self._effective_rag_settings()
        ge_san = self._effective_genai_client().settings.sanitized_summary()
        active_sessions = self.rag_api_service.active_session_count(purge_db=False)
        active_wfs = (
            len(self._orchestrator.runtime_store.all_runtimes())
            if self._orchestrator is not None
            else 0
        )

        s1_ready = bool(self.model_service.is_ready)
        s2_ready = bool(self.pii_service.is_ready)
        s3_ready = bool(s1_ready and s2_ready)
        s4_ready = False
        if rag_cfg.rag_enabled:
            try:
                rag_http, _ = self.rag_api_service.get_readiness_status()
                s4_ready = rag_http == 200
            except Exception:
                s4_ready = False

        orch_ready = self._orchestrator is not None
        if not ag_cfg.agent_enabled:
            api_status = "disabled"
            http_code = 200
            reason = (
                "AGENT_ENABLED is false; local Stage 1-4 diagnostics reported cleanly "
                "while agent workflow endpoints remain disabled."
            )
        elif s1_ready and s2_ready and orch_ready:
            api_status = "ready"
            http_code = 200
            reason = None
            if ag_cfg.adk_enabled and not ge_san["genai_enabled"]:
                reason = "Agent workflows ready; ADK_ENABLED=true while GENAI_ENABLED=false keeps external ADK calls disabled."
            elif ag_cfg.adk_enabled and not ge_san["api_key_configured"]:
                reason = "Agent workflows ready; ADK_ENABLED=true while Gemini API key is missing keeps external ADK calls unavailable."
        else:
            api_status = "degraded"
            http_code = 503
            reason = "Required local Stage 1/2 model or orchestrator dependency unavailable."

        payload = AgentReadyResponse(
            status=api_status,  # type: ignore[arg-type]
            agent_enabled=bool(ag_cfg.agent_enabled),
            adk_enabled=bool(ag_cfg.adk_enabled),
            orchestrator_ready=orch_ready,
            stage1_ready=s1_ready,
            stage2_ready=s2_ready,
            stage3_ready=s3_ready,
            stage4_ready=s4_ready,
            rag_enabled=bool(rag_cfg.rag_enabled),
            genai_enabled=bool(ge_san["genai_enabled"]),
            api_key_configured=bool(ge_san["api_key_configured"]),
            configured_gemini_model=str(ge_san["gemini_model"]),
            max_tool_executions=int(ag_cfg.max_tool_executions_per_workflow),
            max_workflow_duration_seconds=float(ag_cfg.max_workflow_duration_seconds),
            approval_expiration_seconds=float(ag_cfg.approval_expiration_seconds),
            max_adk_attempts=int(ag_cfg.max_adk_attempts_per_workflow),
            active_workflows=active_wfs,
            active_sessions=active_sessions,
            max_sessions=self.settings.max_rag_sessions,
            session_ttl_seconds=self.settings.rag_session_ttl_seconds,
            reason=reason,
        )
        return http_code, payload

    def create_session(
        self,
        *,
        body: AgentSessionCreateRequest | None,
        api_request_id: str,
    ) -> AgentSessionCreateResponse:
        """Issue a shared local-dev session bound to server-generated owner_id."""
        if not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                403,
                "LEGACY_DEV_SESSIONS_DISABLED",
                "Anonymous local-dev sessions are disabled (ALLOW_LEGACY_DEV_SESSIONS=false). Use POST /api/v1/auth/login.",
            )
        self._require_agent_enabled()
        shared = self.rag_api_service.create_shared_session(
            ttl_seconds=(body.ttl_seconds if body is not None else None),
            api_request_id=api_request_id,
            require_rag_enabled=False,
        )
        return AgentSessionCreateResponse(
            request_id=api_request_id,
            session_id=shared.session_id,
            owner_id=shared.owner_id,
            session_access_token=shared.session_access_token,
            expires_in_seconds=shared.expires_in_seconds,
            session_policy_note=_SESSION_POLICY_NOTE,
        )

    async def start_workflow_from_json(
        self,
        *,
        body: AgentWorkflowStartRequest,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        agent_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None,
    ) -> AgentWorkflowResponse:
        """Start an agent workflow from JSON input inside bounded worker capacity."""
        ag_cfg, orch = self._require_agent_enabled()
        _require_verified_bundle(self.model_service)
        _require_ready_pii_service(self.pii_service)
        self._sync_container_and_orchestrator()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        if body.document_id is not None and not _DOC_ID_RE.match(body.document_id.strip()):
            raise InvalidDocumentError("INVALID_DOCUMENT_ID", "Invalid document_id format.")

        def _run() -> AgentWorkflowResult:
            return orch.start_workflow(
                owner_id=owner_id,
                session_id=sid,
                auth_verified=True,
                user_request=body.user_request,
                explicit_intent=body.explicit_intent,
                text=body.text,
                query=body.query,
                document_name=body.document_name,
                document_id=body.document_id,
                document_category=body.document_category,
                manual_category_override=body.manual_category_override,
                masking_mode=body.masking_mode,
                caller_redactions=body.caller_redactions,
                include_summary_checkpoint=body.include_summary_checkpoint,
            )

        try:
            res = await run_agent_bounded(
                _run,
                settings=self.settings,
                agent_cfg=ag_cfg,
                agent_semaphore=agent_semaphore,
                active_workers=active_workers,
            )
        except WorkflowCapacityError as exc:
            raise CapacityExceededError(str(exc)) from exc
        except WorkflowSecurityError as exc:
            raise _map_security_error(exc) from exc

        if self.auth_service is not None:
            cls_label, masked_cnt, chunk_cnt, doc_id = self._extract_history_metrics(res)
            self.auth_service.record_document_history(
                owner_id=owner_id,
                document_id=doc_id,
                document_name=(body.document_name or "agent_text_request"),
                operation_type="agent_workflow",
                document_category=cls_label,
                processing_status=res.status,
                pii_entities_masked=masked_cnt,
                chunk_count=chunk_cnt,
            )

        return self._to_workflow_response(res, request_id=api_request_id)

    async def start_workflow_from_upload(
        self,
        *,
        upload: UploadFile,
        form_fields: Mapping[str, str],
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        ocr_semaphore: asyncio.Semaphore,
        agent_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None,
    ) -> AgentWorkflowResponse:
        """Validate/extract uploaded file once cleanly via Stage 1-2 OCR and execute LangGraph workflow."""
        ag_cfg, orch = self._require_agent_enabled()
        _require_verified_bundle(self.model_service)
        _require_ready_pii_service(self.pii_service)
        self._sync_container_and_orchestrator()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        req_model = parse_agent_workflow_form(form_fields)

        extracted, _ = await stream_and_extract_upload(
            upload,
            settings=self.settings,
            ocr_semaphore=ocr_semaphore,
            active_workers=active_workers,
        )
        doc_pages = (
            [p for p in extracted.raw_page_texts if p and p.strip()]
            if extracted.raw_page_texts
            else [extracted.raw_text]
        )

        def _run() -> AgentWorkflowResult:
            return orch.start_workflow(
                owner_id=owner_id,
                session_id=sid,
                auth_verified=True,
                user_request=req_model.user_request,
                explicit_intent=req_model.explicit_intent,
                text=extracted.raw_text,
                pages=doc_pages,
                query=req_model.query,
                document_name=req_model.document_name or extracted.filename,
                document_id=req_model.document_id,
                document_category=req_model.document_category,
                manual_category_override=req_model.manual_category_override,
                masking_mode=req_model.masking_mode,
                caller_redactions=req_model.caller_redactions,
                include_summary_checkpoint=req_model.include_summary_checkpoint,
            )

        try:
            res = await run_agent_bounded(
                _run,
                settings=self.settings,
                agent_cfg=ag_cfg,
                agent_semaphore=agent_semaphore,
                active_workers=active_workers,
            )
        except WorkflowCapacityError as exc:
            raise CapacityExceededError(str(exc)) from exc
        except WorkflowSecurityError as exc:
            raise _map_security_error(exc) from exc

        if self.auth_service is not None:
            cls_label, masked_cnt, chunk_cnt, doc_id = self._extract_history_metrics(res)
            self.auth_service.record_document_history(
                owner_id=owner_id,
                document_id=doc_id,
                document_name=(req_model.document_name or extracted.filename),
                operation_type="agent_workflow",
                document_category=cls_label,
                processing_status=res.status,
                pii_entities_masked=masked_cnt,
                chunk_count=chunk_cnt,
            )

        self._ocr_meta_by_workflow[res.workflow_id] = (
            list(extracted.extraction_quality_flags),
            extracted.ocr_quality_report,
        )
        return self._to_workflow_response(res, request_id=api_request_id)

    def get_workflow_status(
        self,
        *,
        workflow_id: str,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> AgentWorkflowResponse:
        _, orch = self._require_agent_enabled()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        self._resolve_session_workflow(
            orch=orch, workflow_id=workflow_id, session_id=sid, owner_id=owner_id
        )
        try:
            res = orch.get_workflow_status(workflow_id=workflow_id.strip(), owner_id=owner_id)
        except WorkflowSecurityError as exc:
            raise _map_security_error(exc) from exc
        return self._to_workflow_response(res, request_id=api_request_id)

    def get_workflow_review(
        self,
        *,
        workflow_id: str,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> AgentWorkflowReviewResponse:
        """Return exact authorized outbound preview, SHA-256, checkpoint ID, and privacy warnings."""
        _, orch = self._require_agent_enabled()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        rt = self._resolve_session_workflow(
            orch=orch, workflow_id=workflow_id, session_id=sid, owner_id=owner_id
        )
        if rt.agent_state.status != "awaiting_approval" or rt.agent_state.pending_human_approval is None:
            raise APIError(
                409,
                "WORKFLOW_NOT_AWAITING_APPROVAL",
                f"Workflow is in status={rt.agent_state.status!r} with no pending review checkpoint.",
            )
        pend = rt.agent_state.pending_human_approval
        preview_text = str(pend.sanitized_preview or "")

        if pend.gate_type in ("stage3_checkpoint_a", "stage3_checkpoint_b"):
            cp_lit: Any = "A" if pend.gate_type == "stage3_checkpoint_a" else "B"
            wf_child_id = rt.stage3_analysis_workflow_id or pend.reference_id
            analysis_svc = orch.services.get_analysis_service()
            try:
                live_payload = analysis_svc.get_review_payload(wf_child_id, checkpoint=cp_lit)
            except (WorkflowSessionExpiredError, KeyError, ValueError) as exc:
                orch._delete_checkpoint_thread(rt.thread_id)
                orch.runtime_store.remove(rt.workflow_id)
                raise APIError(
                    410,
                    "STAGE3_CHILD_WORKFLOW_EXPIRED",
                    "Associated Stage 3 analysis session expired or could not be found; start a new workflow.",
                ) from exc
            if live_payload:
                preview_text = live_payload
                if preview_text != pend.sanitized_preview:
                    rt.agent_state.pending_human_approval = pend.model_copy(
                        update={"sanitized_preview": preview_text}
                    )
        elif pend.gate_type == "stage3_classification_confirmation":
            if not preview_text:
                wf_child_id = rt.stage3_analysis_workflow_id or pend.reference_id
                analysis_svc = orch.services.get_analysis_service()
                try:
                    preview_text = analysis_svc.get_review_payload(wf_child_id, checkpoint="A")
                except (WorkflowSessionExpiredError, KeyError, ValueError) as exc:
                    orch._delete_checkpoint_thread(rt.thread_id)
                    orch.runtime_store.remove(rt.workflow_id)
                    raise APIError(
                        410,
                        "STAGE3_CHILD_WORKFLOW_EXPIRED",
                        "Associated Stage 3 analysis session expired; start a new workflow.",
                    ) from exc
        elif pend.gate_type == "stage4_rag_qa" and not preview_text:
            if rt.stage4_qa_preparation is None:
                orch._delete_checkpoint_thread(rt.thread_id)
                orch.runtime_store.remove(rt.workflow_id)
                raise APIError(410, "PREPARATION_MISSING", "Stage 4 Q&A preparation expired or is missing.")
            preview_text = str(rt.stage4_qa_preparation.proposed_outbound_payload or "")
        elif pend.gate_type == "adk_intent_interpretation" and not preview_text:
            if rt.adk_prepared_request is None:
                orch._delete_checkpoint_thread(rt.thread_id)
                orch.runtime_store.remove(rt.workflow_id)
                raise APIError(410, "PREPARATION_MISSING", "ADK intent preparation expired or is missing.")
            preview_text = str(rt.adk_prepared_request.proposed_outbound_payload or "")

        if pend.gate_type in (
            "stage3_checkpoint_a",
            "stage3_checkpoint_b",
            "stage4_rag_qa",
            "adk_intent_interpretation",
        ) and not preview_text.strip():
            raise APIError(
                410,
                "PREPARATION_MISSING",
                "Exact sanitized outbound payload is unavailable; external authorization blocked cleanly.",
            )

        remaining = (
            max(0.0, rt.approval_expires_at_monotonic - time.monotonic())
            if rt.approval_expires_at_monotonic is not None
            else pend.expires_in_seconds
        )
        return AgentWorkflowReviewResponse(
            request_id=api_request_id,
            workflow_id=rt.workflow_id,
            gate_type=pend.gate_type,
            checkpoint_id=pend.reference_id,
            permitted_operation=pend.permitted_operation,
            payload_sha256=pend.payload_sha256,
            proposed_outbound_payload=preview_text,
            suggested_label=pend.suggested_label,
            privacy_warnings=list(pend.privacy_warnings),
            blocking_concerns=list(pend.blocking_concerns),
            expires_in_seconds=(round(remaining, 2) if remaining is not None else None),
            reason=pend.reason,
        )

    def _apply_redactions_if_changed(
        self,
        *,
        orch: AgentWorkflowOrchestrator,
        rt: TransientWorkflowRuntime,
        ag_cfg: AgentSettings,
        redactions: Sequence[str],
    ) -> bool:
        """Apply literal caller redactions before external dispatch; return True if outbound payload changed."""
        pend = rt.agent_state.pending_human_approval
        if pend is None:
            return False

        if pend.gate_type in ("stage3_checkpoint_a", "stage3_checkpoint_b"):
            analysis_svc = orch.services.get_analysis_service()
            wf_id = rt.stage3_analysis_workflow_id or pend.reference_id
            try:
                _, changed = analysis_svc.apply_additional_redactions(wf_id, caller_redactions=redactions)
                if not changed:
                    return False
                internal = analysis_svc._resolve_state(wf_id)
            except (WorkflowSessionExpiredError, KeyError) as exc:
                orch._delete_checkpoint_thread(rt.thread_id)
                orch.runtime_store.remove(rt.workflow_id)
                raise WorkflowSecurityError(
                    "STAGE3_CHILD_WORKFLOW_EXPIRED",
                    "Associated Stage 3 analysis session expired or could not be found.",
                ) from exc
            except InvalidWorkflowTransitionError as exc:
                raise WorkflowSecurityError("INVALID_CHILD_WORKFLOW_STATE", str(exc)) from exc
            if pend.gate_type == "stage3_checkpoint_a" and internal.prepared_external is not None:
                pe = internal.prepared_external
                rt.agent_state.pending_human_approval = pend.model_copy(
                    update={
                        "payload_sha256": pe.payload_sha256,
                        "sanitized_preview": pe.sanitized_text,
                        "privacy_warnings": list(pe.privacy_warnings),
                        "blocking_concerns": list(pe.blocking_privacy_concerns),
                    }
                )
            elif pend.gate_type == "stage3_checkpoint_b" and internal.prepared_summary is not None:
                ps = internal.prepared_summary
                rt.agent_state.pending_human_approval = pend.model_copy(
                    update={
                        "payload_sha256": ps.payload_sha256,
                        "sanitized_preview": ps.combined_payload_text,
                        "privacy_warnings": list(ps.privacy_warnings),
                        "blocking_concerns": list(ps.blocking_privacy_concerns),
                    }
                )
            rt.approval_expires_at_monotonic = time.monotonic() + float(ag_cfg.approval_expiration_seconds)
            return True

        if pend.gate_type == "stage4_rag_qa" and rt.stage4_qa_preparation is not None:
            prep = rt.stage4_qa_preparation
            qa_svc = orch.services.get_rag_qa_service()
            new_q, _, q_hits = sanitize_external_references(
                prep.sanitized_question,
                mask_dates=False,
                mask_institution_names=False,
                caller_redactions=redactions,
            )
            new_chunks = []
            new_blocks = []
            total_c_hits = 0
            for chunk in prep.retrieved_chunks:
                c_san, _, c_hits = sanitize_external_references(
                    chunk.chunk_text,
                    mask_dates=False,
                    mask_institution_names=False,
                    caller_redactions=redactions,
                )
                total_c_hits += c_hits
                c_up = chunk.model_copy(update={"chunk_text": c_san})
                new_chunks.append(c_up)
                new_blocks.append(format_retrieved_chunk_block(c_up))

            new_ctx = "\n\n".join(new_blocks)
            if (q_hits + total_c_hits) == 0 and new_q == prep.sanitized_question and new_ctx == prep.sanitized_context:
                return False
            new_outbound = qa_svc._build_outbound_payload(new_q, new_ctx)
            new_sha = compute_payload_sha256(new_outbound)
            if hmac.compare_digest(new_sha, prep.payload_sha256):
                return False
            new_prep = prep.model_copy(
                update={
                    "sanitized_question": new_q,
                    "sanitized_context": new_ctx,
                    "proposed_outbound_payload": new_outbound,
                    "question_sha256": compute_payload_sha256(new_q),
                    "context_sha256": compute_payload_sha256(new_ctx),
                    "payload_sha256": new_sha,
                    "retrieved_chunks": new_chunks,
                    "expires_at_monotonic": time.monotonic() + float(ag_cfg.approval_expiration_seconds),
                }
            )
            qa_svc._pending[new_prep.preparation_id] = new_prep
            rt.stage4_qa_preparation = new_prep
            rt.agent_state.pending_human_approval = pend.model_copy(
                update={
                    "payload_sha256": new_sha,
                    "sanitized_preview": new_outbound,
                }
            )
            rt.approval_expires_at_monotonic = time.monotonic() + float(ag_cfg.approval_expiration_seconds)
            return True

        raise InvalidDocumentError(
            "REDACTIONS_UNSUPPORTED_FOR_GATE",
            f"additional_redactions are not supported for checkpoint gate {pend.gate_type!r}.",
        )

    async def resume_workflow(
        self,
        *,
        workflow_id: str,
        body: AgentWorkflowResumeRequest,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        agent_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None,
    ) -> AgentWorkflowResponse:
        """Verify ownership, SHA-256 hash, concurrency, and execute approved or declined step."""
        ag_cfg, orch = self._require_agent_enabled()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        rt = self._resolve_session_workflow(
            orch=orch, workflow_id=workflow_id, session_id=sid, owner_id=owner_id
        )
        pend = rt.agent_state.pending_human_approval
        if rt.agent_state.status != "awaiting_approval" or pend is None:
            raise APIError(
                409,
                "WORKFLOW_NOT_AWAITING_APPROVAL",
                f"Workflow is in status={rt.agent_state.status!r} and cannot be resumed.",
            )
        if rt.approval_expires_at_monotonic is not None and time.monotonic() > rt.approval_expires_at_monotonic:
            orch.cleanup_expired()
            raise APIError(410, "APPROVAL_EXPIRED", "Human approval checkpoint has expired.")
        if rt.lock.locked():
            raise APIError(
                409,
                "CONCURRENT_RESUME_CONFLICT",
                "Another resume operation is already in progress for this workflow.",
            )

        if not hmac.compare_digest(body.expected_payload_sha256.strip().lower(), pend.payload_sha256.lower()):
            raise APIError(
                409,
                "PAYLOAD_SHA256_MISMATCH",
                "expected_payload_sha256 does not match the current pending checkpoint payload; inspect GET /review.",
            )

        if body.manual_category_override is not None and not ag_cfg.allow_manual_category_correction:
            raise APIError(
                403,
                "MANUAL_CATEGORY_CORRECTION_DISABLED",
                "Manual document category correction is disabled by configuration.",
            )

        if body.additional_redactions:
            def _apply_red() -> bool:
                if not rt.lock.acquire(blocking=False):
                    raise WorkflowSecurityError(
                        "CONCURRENT_RESUME_CONFLICT",
                        "Another resume operation is already in progress for this workflow.",
                    )
                try:
                    return self._apply_redactions_if_changed(
                        orch=orch, rt=rt, ag_cfg=ag_cfg, redactions=body.additional_redactions
                    )
                finally:
                    rt.lock.release()

            try:
                changed = await run_agent_bounded(
                    _apply_red,
                    settings=self.settings,
                    agent_cfg=ag_cfg,
                    agent_semaphore=agent_semaphore,
                    active_workers=active_workers,
                )
            except WorkflowSecurityError as exc:
                raise _map_security_error(exc) from exc

            if changed:
                current_res = orch.get_workflow_status(workflow_id=rt.workflow_id, owner_id=owner_id)
                return self._to_workflow_response(
                    current_res, request_id=api_request_id, fresh_review_required=True
                )

        if body.manual_category_override is not None and not body.approved:
            if rt.agent_state.classification_result is not None:
                rt.agent_state.classification_result.manual_category_override = body.manual_category_override

        def _resume() -> AgentWorkflowResult:
            return orch.resume_workflow(
                workflow_id=rt.workflow_id,
                owner_id=owner_id,
                approved=body.approved,
                expected_payload_sha256=body.expected_payload_sha256.strip(),
                manual_category_override=body.manual_category_override,
                confirm_semantic_suggestion=body.confirm_semantic_suggestion,
            )

        try:
            res = await run_agent_bounded(
                _resume,
                settings=self.settings,
                agent_cfg=ag_cfg,
                agent_semaphore=agent_semaphore,
                active_workers=active_workers,
            )
        except WorkflowCapacityError as exc:
            raise CapacityExceededError(str(exc)) from exc
        except WorkflowSecurityError as exc:
            raise _map_security_error(exc) from exc

        if self.auth_service is not None and res.status in (
            "completed",
            "partial_success",
            "rejected",
            "cancelled",
            "failed",
        ):
            cls_label, masked_cnt, chunk_cnt, doc_id = self._extract_history_metrics(res)
            self.auth_service.record_document_history(
                owner_id=owner_id,
                document_id=doc_id,
                document_name=rt.document_name or "agent_workflow",
                operation_type="agent_workflow",
                document_category=cls_label,
                processing_status=res.status,
                pii_entities_masked=masked_cnt,
                chunk_count=chunk_cnt,
            )

        return self._to_workflow_response(res, request_id=api_request_id)

    def cancel_workflow(
        self,
        *,
        workflow_id: str,
        agent_session_id: str | None,
        agent_session_token: str | None,
        rag_session_id: str | None,
        rag_session_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> AgentWorkflowCancelResponse:
        _, orch = self._require_agent_enabled()
        sid, owner_id, _ = self._authorize_actor(
            auth_session=auth_session,
            agent_session_id=agent_session_id,
            agent_session_token=agent_session_token,
            rag_session_id=rag_session_id,
            rag_session_token=rag_session_token,
        )
        rt = self._resolve_session_workflow(
            orch=orch, workflow_id=workflow_id, session_id=sid, owner_id=owner_id
        )
        try:
            res = orch.cancel_workflow(workflow_id=rt.workflow_id, owner_id=owner_id)
        except WorkflowSecurityError as exc:
            raise _map_security_error(exc) from exc

        return AgentWorkflowCancelResponse(
            request_id=api_request_id,
            workflow_id=res.workflow_id,
            cancelled=True,
            checkpoint_cleaned_up=res.checkpoint_cleaned_up,
            message="Agent workflow cancelled and transient artifacts/checkpoints removed cleanly.",
        )

    def shutdown_cleanup(self) -> None:
        """Stop background reaper and scrub all transient agent workflows and checkpoints."""
        if self._orchestrator is not None:
            try:
                self._orchestrator.shutdown()
            except Exception:
                pass
