"""Stage 3 Phase 3.5 FastAPI workflow, concurrency, and privacy-gate integration service."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, TypeVar

from fastapi import UploadFile

from backend.config import Settings
from backend.schemas import (
    AuthorizeWorkflowRequest,
    ConfirmClassificationRequest,
    GenAIReadyResponse,
    Stage3SupportedCategoryLiteral,
    WorkflowDeleteResponse,
    WorkflowReviewPayloadResponse,
    WorkflowStartResponse,
    WorkflowStatusResponse,
)
from backend.services.classification_service import _require_verified_bundle
from backend.services.document_service import stream_and_extract_upload
from backend.services.model_service import ModelService
from backend.services.pii_service import PIIService, _require_ready_pii_service, run_pii_bounded
from backend.utils.exceptions import (
    APIError,
    CapacityExceededError,
    InvalidDocumentError,
    ProcessingTimeoutError,
)
from ml.config import DOCUMENT_CLASSES
from ml.genai.client import GeminiStructuredClient
from ml.genai.config import disable_external_tracing_env, resolve_genai_settings
from ml.genai.privacy import (
    PrivacyAuthorizationError,
    PrivacyPreparationError,
    authorize_external_payload,
)
from ml.genai.summarizer import authorize_summary_payload
from ml.genai.workflow import (
    DocumentAnalysisResponse,
    DocumentAnalysisService,
    InvalidWorkflowTransitionError,
    WorkflowSessionExpiredError,
)
from ml.pii.masking import VALID_MASKING_MODES, MaskingMode

_logger = logging.getLogger("docusafe.api.genai")
_T = TypeVar("_T")

_WORKFLOW_ID_RE = re.compile(r"^wf_[A-Za-z0-9_-]{12,64}$")
_VALID_START_CATEGORIES: frozenset[str] = frozenset(DOCUMENT_CLASSES)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class _SessionSecurityMeta:
    """Server-only workflow access-token digest, user ownership, and single-flight concurrency lock."""

    token_sha256: str
    owner_id: str | None = None
    auth_session_id: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    extraction_quality_flags: list[str] = field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None
    in_flight: bool = False
    cancelled: bool = False


def parse_analysis_start_form(
    form_fields: Mapping[str, str],
) -> tuple[MaskingMode, bool, bool, tuple[str, ...]]:
    """Validate optional multipart form controls for POST /api/v1/analysis/start."""
    raw_mode = form_fields.get("masking_mode")
    eff_mode: MaskingMode = "entity_replacement"
    if raw_mode is not None and raw_mode.strip():
        cand = raw_mode.strip().lower()
        if cand not in VALID_MASKING_MODES:
            raise InvalidDocumentError(
                "INVALID_MASKING_MODE",
                f"Unsupported masking_mode {raw_mode!r}; expected one of {sorted(VALID_MASKING_MODES)}.",
            )
        eff_mode = cand  # type: ignore[assignment]

    def _parse_bool(key: str, default: bool) -> bool:
        val = form_fields.get(key)
        if val is None or not val.strip():
            return default
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise InvalidDocumentError(
            "INVALID_FORM_BOOLEAN",
            f"Form field {key!r} must be a boolean ('true' or 'false').",
        )

    mask_dates = _parse_bool("mask_dates", False)
    mask_inst = _parse_bool("mask_institution_names", False)

    caller_reds: tuple[str, ...] = ()
    raw_reds = form_fields.get("caller_redactions")
    if raw_reds is not None and raw_reds.strip():
        txt = raw_reds.strip()
        if txt.startswith("["):
            try:
                loaded = json.loads(txt)
            except Exception as exc:
                raise InvalidDocumentError(
                    "INVALID_CALLER_REDACTIONS",
                    "caller_redactions JSON array could not be parsed.",
                ) from exc
            if not isinstance(loaded, list):
                raise InvalidDocumentError(
                    "INVALID_CALLER_REDACTIONS",
                    "caller_redactions must be a JSON array or comma-separated list.",
                )
            caller_reds = tuple(str(x).strip() for x in loaded if str(x).strip())
        else:
            caller_reds = tuple(x.strip() for x in txt.split(",") if x.strip())
        if len(caller_reds) > 32:
            raise InvalidDocumentError(
                "TOO_MANY_CALLER_REDACTIONS",
                "Maximum 32 caller_redactions allowed per request.",
            )

    return eff_mode, mask_dates, mask_inst, caller_reds


async def _await_worker_release_semaphore(
    worker_task: asyncio.Task[Any],
    semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None,
) -> None:
    """Hold GenAI concurrency slot until an interrupted/timed-out worker thread finishes."""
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


async def run_genai_bounded(
    fn: Callable[[], _T],
    *,
    settings: Settings,
    genai_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> _T:
    """Execute synchronous workflow/Gemini call off event loop with bounded concurrency."""
    try:
        await asyncio.wait_for(
            genai_semaphore.acquire(),
            timeout=settings.genai_acquire_timeout_seconds,
        )
    except TimeoutError as exc:
        raise CapacityExceededError(
            "Stage 3 GenAI analysis capacity is currently busy. Please retry shortly."
        ) from exc

    worker_task: asyncio.Task[_T] = asyncio.create_task(asyncio.to_thread(fn))
    sem_released = False
    try:
        return await asyncio.wait_for(
            asyncio.shield(worker_task),
            timeout=float(settings.max_processing_seconds) + 15.0,
        )
    except TimeoutError as exc:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_worker_release_semaphore(worker_task, genai_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise ProcessingTimeoutError("Stage 3 analysis operation timed out.") from exc
    except asyncio.CancelledError:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_worker_release_semaphore(worker_task, genai_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise
    finally:
        if not sem_released:
            genai_semaphore.release()


class GenAIWorkflowService:
    """FastAPI orchestration adapter adding token auth, concurrency protection, and error mapping."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_service: ModelService,
        pii_service: PIIService,
        auth_service: Any | None = None,
        genai_client_override: GeminiStructuredClient | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings
        self.model_service = model_service
        self.pii_service = pii_service
        self.auth_service = auth_service
        self._genai_client_override = genai_client_override
        self._meta: dict[str, _SessionSecurityMeta] = {}
        self._workflow = DocumentAnalysisService(
            settings=settings,
            genai_client=genai_client_override,
            max_transient_sessions=settings.max_analysis_sessions,
            session_ttl_seconds=settings.analysis_session_ttl_seconds,
        )

    def _sync_dependencies(self) -> None:
        """Bind already-loaded Stage 1 & Stage 2 bundles and resolve fresh GenAI config."""
        if self.model_service.predictor_bundle is not None and self._workflow._stage1_bundle is None:
            self._workflow._stage1_bundle = self.model_service.predictor_bundle
        if self.pii_service.bundle is not None and self._workflow._pii_bundle is None:
            self._workflow._pii_bundle = self.pii_service.bundle
        if self._genai_client_override is not None:
            self._workflow._genai_client = self._genai_client_override
        else:
            # Re-read runtime settings without making any paid Gemini network call
            self._workflow._genai_client = GeminiStructuredClient(resolve_genai_settings())

    def _prune_security_meta(self) -> None:
        self._workflow.prune_expired_sessions()
        live_ids = set(self._workflow._sessions.keys())
        stale = [wid for wid in self._meta if wid not in live_ids]
        for wid in stale:
            self._meta.pop(wid, None)

    def get_readiness_status(self) -> GenAIReadyResponse:
        """Return sanitized Stage 3 readiness status without touching external Gemini APIs."""
        self._prune_security_meta()
        genai_cfg = (
            self._genai_client_override.settings
            if self._genai_client_override is not None
            else resolve_genai_settings()
        )
        san = genai_cfg.sanitized_summary()
        deps_ready = self.model_service.is_ready and self.pii_service.is_ready
        reason: str | None = None
        if not self.model_service.is_ready:
            reason = self.model_service.startup_error or "Stage 1 classification model/OCR is unavailable."
        elif not self.pii_service.is_ready:
            reason = self.pii_service.startup_error or "Stage 2 PII model is unavailable."
        elif not san["genai_enabled"]:
            reason = "GENAI_ENABLED is false; local Stage 1 & Stage 2 checkpoints remain usable, external Gemini calls disabled."
        elif not san["api_key_configured"]:
            reason = "GOOGLE_API_KEY is not configured; external Gemini calls unavailable."

        return GenAIReadyResponse(
            genai_enabled=bool(san["genai_enabled"]),
            api_key_configured=bool(san["api_key_configured"]),
            configured_model=str(san["gemini_model"]),
            workflow_service_ready=deps_ready,
            supported_document_categories=sorted(_VALID_START_CATEGORIES),
            external_tracing_enabled=False,
            active_sessions=self._workflow.active_session_count,
            max_sessions=self.settings.max_analysis_sessions,
            session_ttl_seconds=self.settings.analysis_session_ttl_seconds,
            production_approved=False,
            reason=reason,
        )

    def _validate_and_authorize_session(
        self,
        workflow_id: str,
        workflow_token: str | None,
        *,
        auth_session: Any | None = None,
    ) -> tuple[_SessionSecurityMeta, Any]:
        if not _WORKFLOW_ID_RE.match(str(workflow_id or "")):
            raise InvalidDocumentError("INVALID_WORKFLOW_ID", "Invalid workflow identifier format.")
        if auth_session is None and not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                401,
                "AUTHENTICATION_REQUIRED",
                "Authentication is required to access workflow sessions.",
            )
        try:
            state = self._workflow._resolve_state(workflow_id)
        except WorkflowSessionExpiredError as exc:
            self._meta.pop(workflow_id, None)
            self._prune_security_meta()
            raise APIError(410, "WORKFLOW_EXPIRED", "Workflow session has expired and was purged.") from exc
        except KeyError as exc:
            self._meta.pop(workflow_id, None)
            self._prune_security_meta()
            raise APIError(404, "WORKFLOW_NOT_FOUND", "Workflow session not found.") from exc
        self._prune_security_meta()

        meta = self._meta.get(workflow_id)
        if meta is None or meta.cancelled:
            raise APIError(404, "WORKFLOW_NOT_FOUND", "Workflow session not found.")
        if meta.owner_id is not None:
            if auth_session is None:
                raise APIError(
                    401,
                    "AUTHENTICATION_REQUIRED",
                    "Authentication is required to access this workflow.",
                )
            if str(auth_session.user_id) != meta.owner_id:
                raise APIError(
                    403,
                    "CROSS_USER_WORKFLOW_ACCESS",
                    "Workflow belongs to a different authenticated user; access denied.",
                )
        if not workflow_token or not workflow_token.strip():
            raise APIError(401, "MISSING_WORKFLOW_TOKEN", "X-Workflow-Token header is required.")
        if not hmac.compare_digest(_hash_token(workflow_token.strip()), meta.token_sha256):
            raise APIError(403, "INVALID_WORKFLOW_TOKEN", "Invalid workflow access token.")
        return meta, state

    def invalidate_auth_session(self, session_id: str, _user_id: str) -> int:
        """Purge transient Stage 3 workflows associated with an expired or revoked auth session."""
        removed = 0
        for wid, meta in list(self._meta.items()):
            if meta.auth_session_id == session_id:
                meta.cancelled = True
                if not meta.in_flight:
                    self._workflow.discard_session(wid)
                    self._meta.pop(wid, None)
                removed += 1
        return removed

    def _to_http_status(
        self,
        api_request_id: str,
        wf_resp: DocumentAnalysisResponse,
        *,
        fresh_review_required: bool = False,
    ) -> WorkflowStatusResponse:
        d = wf_resp.model_dump(mode="json")
        try:
            ttl_rem = self._workflow.get_session_expires_in_seconds(wf_resp.request_id)
        except Exception:
            ttl_rem = 0.0
        meta = self._meta.get(wf_resp.request_id)
        return WorkflowStatusResponse(
            api_request_id=api_request_id,
            workflow_id=d["request_id"],
            workflow_status=d["workflow_status"],
            current_step=d["current_step"],
            fresh_review_required=fresh_review_required,
            original_classification=d.get("original_classification"),
            semantic_classification=d.get("semantic_classification"),
            selected_document_type=d["selected_document_type"],
            classification_source=d["classification_source"],
            pii_masking_result=d.get("pii_masking_result"),
            privacy_review_status=d.get("privacy_review_status"),
            structured_extraction=d.get("structured_extraction"),
            validation_result=d.get("validation_result"),
            document_summary=d.get("document_summary"),
            completed_steps=d.get("completed_steps", []),
            pending_actions=d.get("pending_actions", []),
            warnings=d.get("warnings", []),
            processing_times=d.get("processing_times", {}),
            expires_in_seconds=ttl_rem,
            manual_review_required=True,
            production_approved=False,
            extraction_quality_flags=(list(meta.extraction_quality_flags) if meta else []),
            ocr_quality_report=(meta.ocr_quality_report if meta else None),
        )

    async def start_workflow_upload(
        self,
        *,
        upload: UploadFile,
        form_fields: Mapping[str, str],
        api_request_id: str,
        ocr_semaphore: asyncio.Semaphore,
        pii_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> WorkflowStartResponse:
        """Ingest multipart document upload, extract/classify/mask locally, and pause at Checkpoint A."""
        if auth_session is None and not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                401,
                "AUTHENTICATION_REQUIRED",
                "Authentication is required to start document analysis workflows.",
            )
        _require_verified_bundle(self.model_service)
        if not self.model_service.is_ready:
            raise APIError(503, "OCR_UNAVAILABLE", "OCR service (Tesseract eng) is unavailable.")
        _require_ready_pii_service(self.pii_service)
        self._sync_dependencies()

        masking_mode, mask_dates, mask_inst, caller_redactions = parse_analysis_start_form(form_fields)

        # Stream & extract upload via bounded OCR semaphore; temp file wiped before returning
        extracted, ext_ms = await stream_and_extract_upload(
            upload, self.settings, ocr_semaphore, active_workers=active_workers
        )
        if not extracted.raw_text.strip():
            raise InvalidDocumentError(
                "EMPTY_DOCUMENT_TEXT",
                "No readable text could be extracted from the uploaded document.",
            )

        raw_text = extracted.raw_text
        cleaned_text = extracted.cleaned_text
        quality_flags = list(extracted.extraction_quality_flags)

        try:
            wf_resp = await run_pii_bounded(
                lambda: self._workflow.start_analysis(
                    raw_text=raw_text,
                    precomputed_cleaned_text=cleaned_text,
                    extraction_quality_flags=quality_flags,
                    extraction_time_ms=ext_ms,
                    masking_mode=masking_mode,
                    mask_dates=mask_dates,
                    mask_institution_names=mask_inst,
                    caller_redactions=caller_redactions,
                ),
                settings=self.settings,
                pii_semaphore=pii_semaphore,
                active_workers=active_workers,
            )
        except PrivacyPreparationError as exc:
            raise APIError(422, "PRIVACY_PREPARATION_FAILED", str(exc)) from exc

        token = secrets.token_urlsafe(32)
        self._prune_security_meta()
        self._meta[wf_resp.request_id] = _SessionSecurityMeta(
            token_sha256=_hash_token(token),
            owner_id=(str(auth_session.user_id) if auth_session is not None else None),
            auth_session_id=(str(auth_session.session_id) if auth_session is not None else None),
            extraction_quality_flags=list(extracted.extraction_quality_flags),
            ocr_quality_report=extracted.ocr_quality_report,
        )
        base = self._to_http_status(api_request_id, wf_resp)
        if self.auth_service is not None and auth_session is not None:
            masked_cnt = 0
            if base.pii_masking_result:
                masked_cnt = int(base.pii_masking_result.get("total_masked_entities", 0))
            self.auth_service.record_document_history(
                owner_id=str(auth_session.user_id),
                document_name=extracted.filename,
                operation_type="analysis",
                document_category=base.selected_document_type,
                processing_status=base.workflow_status,
                pii_entities_masked=masked_cnt,
            )
        _logger.info(
            "API workflow started request_id=%s workflow_id=%s status=%s",
            api_request_id,
            wf_resp.request_id,
            wf_resp.workflow_status,
        )
        return WorkflowStartResponse(
            **base.model_dump(),
            workflow_access_token=token,
        )

    def get_workflow_status(
        self,
        *,
        workflow_id: str,
        workflow_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> WorkflowStatusResponse:
        """Return current workflow state, completed steps, pending actions, and safe intermediate results."""
        _, state = self._validate_and_authorize_session(
            workflow_id, workflow_token, auth_session=auth_session
        )
        wf_resp = self._workflow._build_response(state)
        return self._to_http_status(api_request_id, wf_resp)

    def get_review_payload(
        self,
        *,
        workflow_id: str,
        workflow_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> WorkflowReviewPayloadResponse:
        """Return exact proposed outbound payload and fingerprint for the active privacy checkpoint."""
        _, state = self._validate_and_authorize_session(
            workflow_id, workflow_token, auth_session=auth_session
        )

        if state.workflow_status == "awaiting_privacy_review":
            assert state.prepared_external is not None
            pe = state.prepared_external
            return WorkflowReviewPayloadResponse(
                request_id=api_request_id,
                workflow_id=workflow_id,
                checkpoint="checkpoint_a",
                permitted_operation="semantic_fallback_or_extraction",
                payload_sha256=pe.payload_sha256,
                proposed_outbound_payload=pe.sanitized_text,
                blocking_privacy_concerns=list(pe.blocking_privacy_concerns),
                privacy_warnings=list(pe.privacy_warnings),
                unresolved_fields=list(pe.unresolved_fields),
            )

        if state.workflow_status == "awaiting_summary_authorization":
            assert state.prepared_summary is not None
            ps = state.prepared_summary
            return WorkflowReviewPayloadResponse(
                request_id=api_request_id,
                workflow_id=workflow_id,
                checkpoint="checkpoint_b",
                permitted_operation="summarization",
                payload_sha256=ps.payload_sha256,
                proposed_outbound_payload=ps.combined_payload_text,
                blocking_privacy_concerns=list(ps.blocking_privacy_concerns),
                privacy_warnings=list(ps.privacy_warnings),
                unresolved_fields=[],
            )

        raise APIError(
            409,
            "INVALID_WORKFLOW_STATE",
            f"No privacy review checkpoint is active while workflow_status={state.workflow_status!r}.",
        )

    async def authorize_checkpoint(
        self,
        *,
        workflow_id: str,
        workflow_token: str | None,
        body: AuthorizeWorkflowRequest,
        api_request_id: str,
        genai_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> WorkflowStatusResponse:
        """Server-side authorization and non-blocking execution for Checkpoint A or Checkpoint B."""
        meta, _ = self._validate_and_authorize_session(
            workflow_id, workflow_token, auth_session=auth_session
        )
        if meta.in_flight or meta.lock.locked():
            raise APIError(
                409,
                "WORKFLOW_CONCURRENT_REQUEST",
                "Another operation is already in progress for this workflow session.",
            )

        async with meta.lock:
            if meta.in_flight:
                raise APIError(
                    409,
                    "WORKFLOW_CONCURRENT_REQUEST",
                    "Another operation is already in progress for this workflow session.",
                )
            meta.in_flight = True
            try:
                _, state = self._validate_and_authorize_session(
                    workflow_id, workflow_token, auth_session=auth_session
                )
                self._sync_dependencies()

                if state.workflow_status == "awaiting_privacy_review":
                    active_cp = "checkpoint_a"
                    active_op = "semantic_fallback_or_extraction"
                    assert state.prepared_external is not None
                    current_sha = state.prepared_external.payload_sha256
                elif state.workflow_status == "awaiting_summary_authorization":
                    active_cp = "checkpoint_b"
                    active_op = "summarization"
                    assert state.prepared_summary is not None
                    current_sha = state.prepared_summary.payload_sha256
                else:
                    raise APIError(
                        409,
                        "INVALID_WORKFLOW_STATE",
                        f"Cannot authorize checkpoint while workflow_status={state.workflow_status!r}.",
                    )

                if body.checkpoint is not None and body.checkpoint != active_cp:
                    raise APIError(
                        409,
                        "CHECKPOINT_MISMATCH",
                        f"Requested checkpoint {body.checkpoint!r} does not match active {active_cp!r}.",
                    )
                if body.expected_operation is not None and body.expected_operation != active_op:
                    raise APIError(
                        409,
                        "OPERATION_MISMATCH",
                        f"Requested operation {body.expected_operation!r} does not match permitted {active_op!r}.",
                    )
                if not hmac.compare_digest(body.expected_payload_sha256.strip().lower(), current_sha.lower()):
                    raise APIError(
                        409,
                        "PAYLOAD_HASH_MISMATCH",
                        "expected_payload_sha256 does not match the current checkpoint payload; review GET /review again.",
                    )

                # Apply caller redactions first; any change forces fresh /review + /authorize before Gemini transmission
                if body.additional_redactions:
                    red_resp, changed = self._workflow.apply_additional_redactions(
                        workflow_id,
                        caller_redactions=body.additional_redactions,
                    )
                    if changed:
                        return self._to_http_status(api_request_id, red_resp, fresh_review_required=True)

                if not body.approved:
                    if active_cp == "checkpoint_a":
                        declined = self._workflow.decline_privacy_authorization(workflow_id)
                    else:
                        declined = self._workflow.decline_summary_authorization(workflow_id)
                    return self._to_http_status(api_request_id, declined)

                # Generate authorization strictly server-side from exact reviewed payload
                if active_cp == "checkpoint_a":
                    assert state.prepared_external is not None
                    auth_a = authorize_external_payload(
                        state.prepared_external,
                        reviewed_text=state.prepared_external.sanitized_text,
                        reviewer_confirmed=True,
                        unresolved_resolved_by_reviewer=bool(state.prepared_external.unresolved_fields),
                    )
                    wf_resp = await run_genai_bounded(
                        lambda: self._workflow.resume_after_privacy_authorization(
                            workflow_id,
                            authorization=auth_a,
                            manual_document_type=body.manual_document_type,
                            confirm_semantic_suggestion=body.confirm_semantic_suggestion,
                        ),
                        settings=self.settings,
                        genai_semaphore=genai_semaphore,
                        active_workers=active_workers,
                    )
                else:
                    assert state.prepared_summary is not None
                    auth_b = authorize_summary_payload(
                        state.prepared_summary,
                        reviewed_payload_text=state.prepared_summary.combined_payload_text,
                        reviewer_confirmed=True,
                    )
                    wf_resp = await run_genai_bounded(
                        lambda: self._workflow.resume_for_summary(
                            workflow_id,
                            authorization=auth_b,
                        ),
                        settings=self.settings,
                        genai_semaphore=genai_semaphore,
                        active_workers=active_workers,
                    )

                if meta.cancelled:
                    self._workflow.discard_session(workflow_id)
                    self._meta.pop(workflow_id, None)
                    raise APIError(409, "WORKFLOW_CANCELLED", "Workflow was cancelled during execution.")

                return self._to_http_status(api_request_id, wf_resp)
            except PrivacyAuthorizationError as exc:
                raise APIError(403, "AUTHORIZATION_REJECTED", str(exc)) from exc
            except InvalidWorkflowTransitionError as exc:
                raise APIError(409, "INVALID_WORKFLOW_STATE", str(exc)) from exc
            except ValueError as exc:
                raise InvalidDocumentError("INVALID_WORKFLOW_REQUEST", str(exc)) from exc
            finally:
                meta.in_flight = False

    async def confirm_classification(
        self,
        *,
        workflow_id: str,
        workflow_token: str | None,
        body: ConfirmClassificationRequest,
        api_request_id: str,
        genai_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> WorkflowStatusResponse:
        """Confirm semantic fallback suggestion or set manual category before structured extraction."""
        meta, _ = self._validate_and_authorize_session(
            workflow_id, workflow_token, auth_session=auth_session
        )
        if meta.in_flight or meta.lock.locked():
            raise APIError(
                409,
                "WORKFLOW_CONCURRENT_REQUEST",
                "Another operation is already in progress for this workflow session.",
            )

        async with meta.lock:
            if meta.in_flight:
                raise APIError(
                    409,
                    "WORKFLOW_CONCURRENT_REQUEST",
                    "Another operation is already in progress for this workflow session.",
                )
            meta.in_flight = True
            try:
                _, state = self._validate_and_authorize_session(
                    workflow_id, workflow_token, auth_session=auth_session
                )
                self._sync_dependencies()
                if state.workflow_status != "awaiting_classification_confirmation":
                    raise APIError(
                        409,
                        "INVALID_WORKFLOW_STATE",
                        f"Classification confirmation is only valid in awaiting_classification_confirmation, got {state.workflow_status!r}.",
                    )

                wf_resp = await run_genai_bounded(
                    lambda: self._workflow.confirm_classification(
                        workflow_id,
                        confirm_suggested_label=body.confirm_suggested_label,
                        manual_document_type=body.manual_document_type,
                    ),
                    settings=self.settings,
                    genai_semaphore=genai_semaphore,
                    active_workers=active_workers,
                )
                if meta.cancelled:
                    self._workflow.discard_session(workflow_id)
                    self._meta.pop(workflow_id, None)
                    raise APIError(409, "WORKFLOW_CANCELLED", "Workflow was cancelled during execution.")
                return self._to_http_status(api_request_id, wf_resp)
            except PrivacyAuthorizationError as exc:
                raise APIError(403, "AUTHORIZATION_REJECTED", str(exc)) from exc
            except InvalidWorkflowTransitionError as exc:
                raise APIError(409, "INVALID_WORKFLOW_STATE", str(exc)) from exc
            except ValueError as exc:
                raise InvalidDocumentError("INVALID_CLASSIFICATION_SELECTION", str(exc)) from exc
            finally:
                meta.in_flight = False

    def delete_workflow(
        self,
        *,
        workflow_id: str,
        workflow_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> WorkflowDeleteResponse:
        """Safely cancel and purge transient workflow state from process memory."""
        meta, _ = self._validate_and_authorize_session(
            workflow_id, workflow_token, auth_session=auth_session
        )
        meta.cancelled = True
        self._workflow.discard_session(workflow_id)
        self._meta.pop(workflow_id, None)
        _logger.info("API workflow deleted request_id=%s workflow_id=%s", api_request_id, workflow_id)
        return WorkflowDeleteResponse(
            request_id=api_request_id,
            workflow_id=workflow_id,
            deleted=True,
            external_transmission_recallable=False,
            message=(
                "Transient workflow session and intermediate data deleted from memory. "
                "Any external Gemini API request already transmitted before cancellation cannot be recalled."
            ),
            production_approved=False,
        )

    def shutdown_cleanup(self) -> int:
        """Release all transient sessions cleanly on FastAPI shutdown."""
        self._meta.clear()
        return self._workflow.discard_all_sessions()
