"""Stage 4 Phase 4.5 FastAPI endpoints for RAG readiness, protected dev sessions, indexing, search, and grounded Q&A."""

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
    get_ocr_semaphore,
    get_optional_auth_session,
    get_pii_semaphore,
    get_rag_api_service,
    get_rag_semaphore,
    get_request_id,
)
from backend.services.auth_service import AuthenticatedSession
from backend.routes.classification import _parse_bounded_multipart
from backend.schemas import (
    ErrorResponse,
    RAGDocumentDeleteResponse,
    RAGDocumentDetailResponse,
    RAGDocumentIndexResponse,
    RAGDocumentListResponse,
    RAGQAAuthorizeRequest,
    RAGQAAuthorizeResponse,
    RAGQACancelResponse,
    RAGQAPrepareRequest,
    RAGQAPrepareResponse,
    RAGReadyResponse,
    RAGSearchRequest,
    RAGSearchResponse,
    RAGSessionCreateRequest,
    RAGSessionCreateResponse,
)
from backend.services.rag_service import RAGAPIService
from backend.utils.exceptions import PayloadTooLargeError

router = APIRouter(prefix="/rag", tags=["Stage 4 RAG Document Search & Grounded Q&A"])

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
}

_RAG_ERROR_RESPONSES = {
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

_UPLOAD_ERROR_RESPONSES = {
    **_RAG_ERROR_RESPONSES,
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
}


@router.get(
    "/ready",
    response_model=RAGReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Stage 4 RAG, MiniLM Embedding & PostgreSQL/pgvector Readiness",
    description=(
        "Returns sanitized RAG readiness status (RAG_ENABLED flag, local all-MiniLM-L6-v2 availability, "
        "PostgreSQL + pgvector 384-D readiness without exposing credentials, GenAI availability, and local-dev "
        "session limits) without blocking Stage 1-3 endpoints."
    ),
)
def rag_readiness_check(
    rag_service: RAGAPIService = Depends(get_rag_api_service),
) -> JSONResponse:
    code, payload = rag_service.get_readiness_status()
    return JSONResponse(status_code=code, content=payload.model_dump(), headers=_NO_STORE_HEADERS)


@router.post(
    "/session",
    response_model=RAGSessionCreateResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Create a protected local-development RAG session",
    description=(
        "Issues a bounded local-development session with a server-generated owner_id and single-disclosure "
        "X-RAG-Session-Token (stored server-side only as SHA-256 digest). Caller-supplied owner_id is never accepted. "
        "Not production user authentication."
    ),
)
def create_rag_session(
    response: Response,
    body: RAGSessionCreateRequest | None = Body(default=None),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
) -> RAGSessionCreateResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return rag_service.create_session(body=body, api_request_id=request_id)


@router.post(
    "/documents",
    response_model=RAGDocumentIndexResponse,
    responses=_UPLOAD_ERROR_RESPONSES,
    summary="Upload, extract, classify, mask PII, chunk, embed, and index a document",
    description=(
        "Accepts multipart PDF/image upload within the protected session scope, reuses bounded upload/OCR validation, "
        "classifies with Stage 1 V2, masks PII with Stage 2 hybrid_document_aware preserving page boundaries, "
        "generates local 384-D MiniLM embeddings, and stores chunks in PostgreSQL/pgvector."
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
                            "document_category": {
                                "type": "string",
                                "enum": ["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"],
                                "description": "Optional explicit category override; defaults to Stage 1 V2 classification.",
                            },
                        },
                        "required": ["file"],
                    }
                }
            },
        }
    },
)
async def upload_rag_document(
    request: Request,
    response: Response,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGDocumentIndexResponse:
    response.headers.update(_NO_STORE_HEADERS)

    items = await _parse_bounded_multipart(
        request,
        max_files=2,
        max_fields=8,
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
            [{"loc": ("body", "file"), "msg": "Field required", "type": "missing"}]
        )
    if extras:
        await target.close()
        raise PayloadTooLargeError(
            "MULTIPART_LIMIT_EXCEEDED",
            "Upload must contain exactly one 'file' part.",
        )

    return await rag_service.upload_and_index_document(
        upload=target,
        form_fields=form_fields,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        ocr_semaphore=ocr_semaphore,
        pii_semaphore=pii_semaphore,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.get(
    "/documents",
    response_model=RAGDocumentListResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="List indexed documents in the authorized session scope",
)
async def list_rag_documents(
    response: Response,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGDocumentListResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.list_documents(
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.get(
    "/documents/{document_id}",
    response_model=RAGDocumentDetailResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Retrieve metadata for a single indexed document in the authorized owner scope",
)
async def get_rag_document(
    document_id: str,
    response: Response,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGDocumentDetailResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.get_document(
        document_id=document_id,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.delete(
    "/documents/{document_id}",
    response_model=RAGDocumentDeleteResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Delete an indexed document and its cascaded chunks/embeddings",
)
async def delete_rag_document(
    document_id: str,
    response: Response,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGDocumentDeleteResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.delete_document(
        document_id=document_id,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.post(
    "/search",
    response_model=RAGSearchResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Perform local owner-scoped semantic similarity search in pgvector",
)
async def search_rag_documents(
    response: Response,
    body: RAGSearchRequest,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGSearchResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.search_documents(
        body=body,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.post(
    "/qa/prepare",
    response_model=RAGQAPrepareResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Step 1: Retrieve chunks, mask PII, and prepare exact privacy-reviewed outbound payload",
    description=(
        "Retrieves owner-scoped masked chunks locally, sanitizes the question via Stage 2 PII masking, "
        "keeps identifying filenames out of the outbound payload, and returns the exact payload_sha256 "
        "awaiting explicit human authorization."
    ),
)
async def prepare_rag_qa(
    response: Response,
    body: RAGQAPrepareRequest,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    rag_semaphore: asyncio.Semaphore = Depends(get_rag_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGQAPrepareResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.prepare_qa(
        body=body,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        pii_semaphore=pii_semaphore,
        rag_semaphore=rag_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.post(
    "/qa/{preparation_id}/authorize",
    response_model=RAGQAAuthorizeResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Step 2: Authorize exact payload SHA-256 and generate a grounded Gemini answer",
    description=(
        "Verifies single-use authorization against expected_payload_sha256 and live database integrity, "
        "skips Gemini cleanly on insufficient evidence, executes grounded Gemini Q&A when authorized, "
        "and verifies all chunk citations and quotes before returning."
    ),
)
async def authorize_rag_qa(
    preparation_id: str,
    response: Response,
    body: RAGQAAuthorizeRequest,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
    genai_semaphore: asyncio.Semaphore = Depends(get_genai_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> RAGQAAuthorizeResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await rag_service.authorize_qa(
        preparation_id=preparation_id,
        body=body,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        genai_semaphore=genai_semaphore,
        auth_session=auth_session,
        active_workers=active_workers,
    )


@router.delete(
    "/qa/{preparation_id}",
    response_model=RAGQACancelResponse,
    responses=_RAG_ERROR_RESPONSES,
    summary="Cancel a pending RAG Q&A preparation",
)
def cancel_rag_qa(
    preparation_id: str,
    response: Response,
    x_rag_session_id: str | None = Header(default=None, alias="X-RAG-Session-ID"),
    x_rag_session_token: str | None = Header(default=None, alias="X-RAG-Session-Token"),
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    request_id: str = Depends(get_request_id),
    rag_service: RAGAPIService = Depends(get_rag_api_service),
) -> RAGQACancelResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return rag_service.cancel_qa_preparation(
        preparation_id=preparation_id,
        session_id=x_rag_session_id,
        session_token=x_rag_session_token,
        api_request_id=request_id,
        auth_session=auth_session,
    )
