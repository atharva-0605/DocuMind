"""Stage 3 Phase 3.5 GenAI readiness and resumable privacy-gated document analysis routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Depends, Header, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_app_settings,
    get_genai_semaphore,
    get_genai_workflow_service,
    get_ocr_semaphore,
    get_optional_auth_session,
    get_pii_semaphore,
    get_request_id,
)
from backend.services.auth_service import AuthenticatedSession
from backend.routes.classification import _parse_bounded_multipart
from backend.schemas import (
    AuthorizeWorkflowRequest,
    ConfirmClassificationRequest,
    ErrorResponse,
    GenAIReadyResponse,
    WorkflowDeleteResponse,
    WorkflowReviewPayloadResponse,
    WorkflowStartResponse,
    WorkflowStatusResponse,
)
from backend.services.genai_service import GenAIWorkflowService
from backend.utils.exceptions import PayloadTooLargeError

genai_router = APIRouter(prefix="/genai", tags=["Stage 3 GenAI Readiness"])
analysis_router = APIRouter(prefix="/analysis", tags=["Stage 3 Resumable Document Analysis"])

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
}

_WORKFLOW_ERROR_RESPONSES = {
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

_START_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    status.HTTP_504_GATEWAY_TIMEOUT: {"model": ErrorResponse},
}


@genai_router.get(
    "/ready",
    response_model=GenAIReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Stage 3 GenAI & Resumable Workflow Readiness",
    description=(
        "Returns sanitized Stage 3 readiness configuration (enabled/disabled status, API key presence without exposure, "
        "configured Gemini model, Stage 1/Stage 2 workflow dependency readiness, supported categories, tracing status, "
        "and session limits) without issuing any external Gemini API request."
    ),
)
def genai_readiness_check(
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
) -> JSONResponse:
    payload = genai_service.get_readiness_status()
    code = status.HTTP_200_OK if payload.workflow_service_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump(), headers=_NO_STORE_HEADERS)


@analysis_router.post(
    "/start",
    response_model=WorkflowStartResponse,
    responses=_START_ERROR_RESPONSES,
    summary="Step 1: Upload document, classify (Stage 1), mask PII (Stage 2), and pause at Checkpoint A",
    description=(
        "Accepts multipart PDF/image upload, reuses bounded upload/OCR validation, executes Stage 1 V2 classification "
        "and Stage 2 DistilBERT hybrid masking once, sanitizes external references, drops raw uploaded text, "
        "returns a scoped workflow_access_token once, and pauses strictly before any Gemini transmission."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "masking_mode": {
                                "type": "string",
                                "enum": ["entity_replacement", "partial_masking", "complete_redaction"],
                                "default": "entity_replacement",
                                "description": "Stage 2 text-level masking mode.",
                            },
                            "mask_dates": {
                                "type": "boolean",
                                "default": False,
                                "description": "Optionally redact dates before Checkpoint A review.",
                            },
                            "mask_institution_names": {
                                "type": "boolean",
                                "default": False,
                                "description": "Optionally redact institution/header names before Checkpoint A review.",
                            },
                            "caller_redactions": {
                                "type": "string",
                                "description": "Optional comma-separated terms or JSON array of literal strings to mask.",
                            },
                        },
                        "required": ["file"],
                    }
                }
            },
        }
    },
)
async def start_document_analysis(
    request: Request,
    response: Response,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> WorkflowStartResponse:
    response.headers.update(_NO_STORE_HEADERS)

    items = await _parse_bounded_multipart(
        request,
        max_files=2,
        max_fields=12,
        max_part_size=131_072,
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
            [{"loc": ("body", "file"), "msg": "Field required", "type": "missing"}]
        )
    if extras:
        await target.close()
        raise PayloadTooLargeError(
            "MULTIPART_LIMIT_EXCEEDED",
            "Upload must contain exactly one 'file' part.",
        )

    return await genai_service.start_workflow_upload(
        upload=target,
        form_fields=form_fields,
        api_request_id=request_id,
        ocr_semaphore=ocr_semaphore,
        pii_semaphore=pii_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@analysis_router.get(
    "/{workflow_id}",
    response_model=WorkflowStatusResponse,
    responses=_WORKFLOW_ERROR_RESPONSES,
    summary="Retrieve current workflow status, completed steps, and intermediate results",
    description="Returns sanitized classification, PII masking counts, extraction, deterministic validation, and summary status.",
)
def get_workflow_status(
    workflow_id: str,
    response: Response,
    x_workflow_token: str | None = Header(
        default=None,
        alias="X-Workflow-Token",
        description="Scoped token returned once by POST /api/v1/analysis/start.",
    ),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
) -> WorkflowStatusResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return genai_service.get_workflow_status(
        workflow_id=workflow_id,
        workflow_token=x_workflow_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )


@analysis_router.get(
    "/{workflow_id}/review",
    response_model=WorkflowReviewPayloadResponse,
    responses=_WORKFLOW_ERROR_RESPONSES,
    summary="Step 2 / Step 6: Inspect exact sanitized payload for active Checkpoint A or B",
    description=(
        "Authorized local review endpoint returning the exact proposed outbound sanitized text "
        "(Checkpoint A) or derived summary payload (Checkpoint B), its SHA-256 fingerprint, permitted operation, "
        "and privacy warnings without exposing raw unmasked document text or credentials."
    ),
)
def review_checkpoint_payload(
    workflow_id: str,
    response: Response,
    x_workflow_token: str | None = Header(
        default=None,
        alias="X-Workflow-Token",
        description="Scoped token returned once by POST /api/v1/analysis/start.",
    ),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
) -> WorkflowReviewPayloadResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return genai_service.get_review_payload(
        workflow_id=workflow_id,
        workflow_token=x_workflow_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )


@analysis_router.post(
    "/{workflow_id}/authorize",
    response_model=WorkflowStatusResponse,
    responses=_WORKFLOW_ERROR_RESPONSES,
    summary="Step 3 / Step 7: Authorize or reject Checkpoint A or Checkpoint B transmission",
    description=(
        "Verifies exact server-held payload SHA-256 against expected_payload_sha256, applies optional "
        "additional_redactions (forcing fresh review if payload changes), generates authorization server-side "
        "bound to workflow/payload/operation/state, and advances the workflow safely."
    ),
)
async def authorize_workflow_checkpoint(
    workflow_id: str,
    response: Response,
    body: AuthorizeWorkflowRequest = Body(
        ...,
        openapi_examples={
            "authorize_checkpoint": {
                "summary": "Authorize active checkpoint using SHA-256 from GET /review",
                "value": {
                    "approved": True,
                    "expected_payload_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                    "additional_redactions": [],
                    "confirm_semantic_suggestion": False,
                },
            }
        },
    ),
    x_workflow_token: str | None = Header(
        default=None,
        alias="X-Workflow-Token",
        description="Scoped token returned once by POST /api/v1/analysis/start.",
    ),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
    genai_semaphore: asyncio.Semaphore = Depends(get_genai_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> WorkflowStatusResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await genai_service.authorize_checkpoint(
        workflow_id=workflow_id,
        workflow_token=x_workflow_token,
        body=body,
        api_request_id=request_id,
        genai_semaphore=genai_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@analysis_router.post(
    "/{workflow_id}/confirm-classification",
    response_model=WorkflowStatusResponse,
    responses=_WORKFLOW_ERROR_RESPONSES,
    summary="Step 4: Confirm Gemini semantic suggestion or supply manual document category",
    description=(
        "Confirms the semantic fallback category suggested after Checkpoint A or applies an explicit "
        "supported category (Invoice, Receipt, Resume, Letter, Form, or Unknown) before structured extraction."
    ),
)
async def confirm_workflow_classification(
    workflow_id: str,
    response: Response,
    body: ConfirmClassificationRequest = Body(
        ...,
        openapi_examples={
            "confirm_suggestion": {
                "summary": "Confirm Gemini semantic classification suggestion",
                "value": {"confirm_suggested_label": True},
            },
            "manual_override": {
                "summary": "Override manually to Receipt",
                "value": {"confirm_suggested_label": False, "manual_document_type": "Receipt"},
            },
        },
    ),
    x_workflow_token: str | None = Header(
        default=None,
        alias="X-Workflow-Token",
        description="Scoped token returned once by POST /api/v1/analysis/start.",
    ),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
    genai_semaphore: asyncio.Semaphore = Depends(get_genai_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> WorkflowStatusResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await genai_service.confirm_classification(
        workflow_id=workflow_id,
        workflow_token=x_workflow_token,
        body=body,
        api_request_id=request_id,
        genai_semaphore=genai_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@analysis_router.delete(
    "/{workflow_id}",
    response_model=WorkflowDeleteResponse,
    responses=_WORKFLOW_ERROR_RESPONSES,
    summary="Step 9: Cancel/delete transient workflow session and release retained memory",
    description=(
        "Purges transient workflow state and intermediate data from memory. Does not claim an already "
        "transmitted external Gemini request can be recalled."
    ),
)
def delete_workflow_session(
    workflow_id: str,
    response: Response,
    x_workflow_token: str | None = Header(
        default=None,
        alias="X-Workflow-Token",
        description="Scoped token returned once by POST /api/v1/analysis/start.",
    ),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    genai_service: GenAIWorkflowService = Depends(get_genai_workflow_service),
) -> WorkflowDeleteResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return genai_service.delete_workflow(
        workflow_id=workflow_id,
        workflow_token=x_workflow_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )
