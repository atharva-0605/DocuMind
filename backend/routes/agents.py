"""Stage 5 Phase 5.5 FastAPI endpoints for LangGraph + Google ADK agent workflows."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Body, Depends, Header, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_agent_api_service,
    get_agent_semaphore,
    get_app_settings,
    get_ocr_semaphore,
    get_optional_auth_session,
    get_request_id,
)
from backend.services.auth_service import AuthenticatedSession
from backend.routes.classification import _parse_bounded_multipart
from backend.schemas import (
    AgentReadyResponse,
    AgentSessionCreateRequest,
    AgentSessionCreateResponse,
    AgentWorkflowCancelResponse,
    AgentWorkflowResponse,
    AgentWorkflowResumeRequest,
    AgentWorkflowReviewResponse,
    AgentWorkflowStartRequest,
    ErrorResponse,
)
from backend.services.agent_service import AgentAPIService
from backend.utils.exceptions import InvalidDocumentError, PayloadTooLargeError

router = APIRouter(prefix="/agents", tags=["Stage 5 Agentic Workflows"])

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
}

_AGENT_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
    status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
    status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
    status.HTTP_409_CONFLICT: {"model": ErrorResponse},
    status.HTTP_410_GONE: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    status.HTTP_504_GATEWAY_TIMEOUT: {"model": ErrorResponse},
}

_START_WORKFLOW_RESPONSES = {
    **_AGENT_ERROR_RESPONSES,
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
}


@router.get(
    "/ready",
    response_model=AgentReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Stage 5 Agentic Orchestrator & Dependency Readiness",
    description=(
        "Returns sanitized readiness metadata for LangGraph orchestration, Google ADK flag status, "
        "Stage 1-4 dependency availability, execution budgets, and active session counts without exposing "
        "secrets or PostgreSQL DSNs."
    ),
)
def agent_readiness_check(
    agent_service: AgentAPIService = Depends(get_agent_api_service),
) -> JSONResponse:
    code, payload = agent_service.get_readiness_status()
    return JSONResponse(status_code=code, content=payload.model_dump(), headers=_NO_STORE_HEADERS)


@router.post(
    "/session",
    response_model=AgentSessionCreateResponse,
    responses=_AGENT_ERROR_RESPONSES,
    summary="Create a protected localhost-dev session for Stage 5 agent workflows",
    description=(
        "Issues a bounded local-development session with a server-generated owner_id shared across Stage 4 RAG "
        "and a single-disclosure access token (stored server-side only as SHA-256 digest). "
        "Not production multi-user authentication."
    ),
)
def create_agent_session(
    response: Response,
    body: AgentSessionCreateRequest | None = Body(default=None),
    request_id: str = Depends(get_request_id),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
) -> AgentSessionCreateResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return agent_service.create_session(body=body, api_request_id=request_id)


@router.post(
    "/workflows",
    response_model=AgentWorkflowResponse,
    response_model_exclude_none=True,
    responses=_START_WORKFLOW_RESPONSES,
    summary="Start a bounded LangGraph + optional Google ADK agent workflow",
    description=(
        "Accepts either application/json (natural language request, explicit intent, text, query, or indexed "
        "document_id) or multipart/form-data (bounded PDF/image file upload with optional form parameters). "
        "Reuses Stage 1-4 extraction/models cleanly and pauses before any external ADK or Gemini transmission."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": AgentWorkflowStartRequest.model_json_schema(),
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "user_request": {"type": "string"},
                            "explicit_intent": {
                                "type": "string",
                                "enum": [
                                    "document_classification",
                                    "privacy_inspection",
                                    "privacy_masking",
                                    "privacy_inspection_and_masking",
                                    "document_analysis_and_validation",
                                    "document_indexing",
                                    "document_search",
                                    "grounded_question_answering",
                                    "combined_document_analysis",
                                ],
                            },
                            "query": {"type": "string"},
                            "document_category": {
                                "type": "string",
                                "enum": ["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"],
                            },
                            "manual_category_override": {
                                "type": "string",
                                "enum": ["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"],
                            },
                            "masking_mode": {
                                "type": "string",
                                "enum": ["entity_replacement", "partial_masking", "complete_redaction"],
                            },
                            "include_summary_checkpoint": {"type": "boolean"},
                        },
                    }
                },
            },
        }
    },
)
async def start_agent_workflow(
    request: Request,
    response: Response,
    x_agent_session_id: str | None = Header(default=None, alias="X-Agent-Session-ID"),
    x_agent_session_token: str | None = Header(default=None, alias="X-Agent-Session-Token"),
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    agent_semaphore: asyncio.Semaphore = Depends(get_agent_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> AgentWorkflowResponse:
    response.headers.update(_NO_STORE_HEADERS)
    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()

    if ctype == "multipart/form-data":
        items = await _parse_bounded_multipart(
            request,
            max_files=1,
            max_fields=12,
            max_part_size=settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
        )
        target: UploadFile | None = None
        extras: list[UploadFile] = []
        form_fields: dict[str, str] = {}
        for k, v in items:
            if isinstance(v, UploadFile):
                if k == "file" and target is None:
                    target = v
                else:
                    extras.append(v)
            else:
                form_fields[str(k)] = str(v)

        for ex in extras:
            await ex.close()

        if target is None:
            raise RequestValidationError(
                [{"loc": ("body", "file"), "msg": "Field required in multipart mode", "type": "missing"}]
            )
        if extras:
            await target.close()
            raise PayloadTooLargeError(
                "MULTIPART_LIMIT_EXCEEDED",
                "Upload must contain at most one 'file' part.",
            )

        return await agent_service.start_workflow_from_upload(
            upload=target,
            form_fields=form_fields,
            agent_session_id=x_agent_session_id,
            agent_session_token=x_agent_session_token,
            rag_session_id=x_rag_session_id,
            rag_session_token=x_rag_session_token,
            api_request_id=request_id,
            ocr_semaphore=ocr_semaphore,
            agent_semaphore=agent_semaphore,
            auth_session=auth_session,
            active_workers=active_workers,
        )

    if ctype == "application/json":
        raw_bytes = await request.body()
        if len(raw_bytes) > settings.max_text_request_bytes:
            raise PayloadTooLargeError(
                "REQUEST_BODY_TOO_LARGE",
                f"JSON body exceeds limit ({settings.max_text_request_bytes:,} bytes).",
            )
        try:
            parsed_json = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise InvalidDocumentError("INVALID_JSON_BODY", "Malformed JSON request body.") from exc
        try:
            body_model = AgentWorkflowStartRequest.model_validate(parsed_json)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc

        return await agent_service.start_workflow_from_json(
            body=body_model,
            agent_session_id=x_agent_session_id,
            agent_session_token=x_agent_session_token,
            rag_session_id=x_rag_session_id,
            rag_session_token=x_rag_session_token,
            api_request_id=request_id,
            agent_semaphore=agent_semaphore,
            auth_session=auth_session,
            active_workers=active_workers,
        )

    return JSONResponse(  # type: ignore[return-value]
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        content=ErrorResponse(
            request_id=request_id,
            error_code="UNSUPPORTED_MEDIA_TYPE",
            message="Content-Type must be application/json or multipart/form-data.",
        ).model_dump(),
        headers=_NO_STORE_HEADERS,
    )


@router.get(
    "/workflows/{workflow_id}",
    response_model=AgentWorkflowResponse,
    response_model_exclude_none=True,
    responses=_AGENT_ERROR_RESPONSES,
    summary="Retrieve agent workflow status and privacy-safe outputs",
)
def get_agent_workflow_status(
    workflow_id: str,
    response: Response,
    x_agent_session_id: str | None = Header(default=None, alias="X-Agent-Session-ID"),
    x_agent_session_token: str | None = Header(default=None, alias="X-Agent-Session-Token"),
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
) -> AgentWorkflowResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return agent_service.get_workflow_status(
        workflow_id=workflow_id,
        agent_session_id=x_agent_session_id,
        agent_session_token=x_agent_session_token,
        rag_session_id=x_rag_session_id,
        rag_session_token=x_rag_session_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )


@router.get(
    "/workflows/{workflow_id}/review",
    response_model=AgentWorkflowReviewResponse,
    responses=_AGENT_ERROR_RESPONSES,
    summary="Inspect exact sanitized outbound payload and SHA-256 hash awaiting human approval",
)
def review_agent_workflow_checkpoint(
    workflow_id: str,
    response: Response,
    x_agent_session_id: str | None = Header(default=None, alias="X-Agent-Session-ID"),
    x_agent_session_token: str | None = Header(default=None, alias="X-Agent-Session-Token"),
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
) -> AgentWorkflowReviewResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return agent_service.get_workflow_review(
        workflow_id=workflow_id,
        agent_session_id=x_agent_session_id,
        agent_session_token=x_agent_session_token,
        rag_session_id=x_rag_session_id,
        rag_session_token=x_rag_session_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )


@router.post(
    "/workflows/{workflow_id}/resume",
    response_model=AgentWorkflowResponse,
    response_model_exclude_none=True,
    responses=_AGENT_ERROR_RESPONSES,
    summary="Approve, reject, or apply additional redactions / category corrections on pending checkpoint",
)
async def resume_agent_workflow(
    workflow_id: str,
    response: Response,
    body: AgentWorkflowResumeRequest,
    x_agent_session_id: str | None = Header(default=None, alias="X-Agent-Session-ID"),
    x_agent_session_token: str | None = Header(default=None, alias="X-Agent-Session-Token"),
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
    agent_semaphore: asyncio.Semaphore = Depends(get_agent_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> AgentWorkflowResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await agent_service.resume_workflow(
        workflow_id=workflow_id,
        body=body,
        agent_session_id=x_agent_session_id,
        agent_session_token=x_agent_session_token,
        rag_session_id=x_rag_session_id,
        rag_session_token=x_rag_session_token,
        api_request_id=request_id,
        agent_semaphore=agent_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.delete(
    "/workflows/{workflow_id}",
    response_model=AgentWorkflowCancelResponse,
    responses=_AGENT_ERROR_RESPONSES,
    summary="Cancel agent workflow and purge transient artifacts/checkpoints cleanly",
)
def cancel_agent_workflow(
    workflow_id: str,
    response: Response,
    x_agent_session_id: str | None = Header(default=None, alias="X-Agent-Session-ID"),
    x_agent_session_token: str | None = Header(default=None, alias="X-Agent-Session-Token"),
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    agent_service: AgentAPIService = Depends(get_agent_api_service),
) -> AgentWorkflowCancelResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return agent_service.cancel_workflow(
        workflow_id=workflow_id,
        agent_session_id=x_agent_session_id,
        agent_session_token=x_agent_session_token,
        rag_session_id=x_rag_session_id,
        rag_session_token=x_rag_session_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )
