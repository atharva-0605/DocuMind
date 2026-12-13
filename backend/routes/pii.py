"""Stage 2 PII readiness, detection, and text-level masking API endpoints."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_app_settings,
    get_auth_service,
    get_current_auth_session,
    get_ocr_semaphore,
    get_optional_auth_session,
    get_pii_semaphore,
    get_pii_service,
    get_redaction_service,
    get_request_id,
)
from backend.routes.classification import _parse_bounded_multipart
from backend.schemas import (
    ErrorResponse,
    PIIDetectRequest,
    PIIDetectResponse,
    PIIMaskRequest,
    PIIMaskResponse,
    PIIReadyResponse,
    RedactionDeleteResponse,
    RedactionGenerateRequest,
    RedactionGenerateResponse,
    RedactionRegionUpdateRequest,
    RedactionSessionResponse,
)
from backend.services.auth_service import AuthenticatedSession, AuthService
from backend.services.pii_service import PIIService, detect_pii_in_text, mask_pii_in_text
from backend.services.redaction_service import DocumentRedactionService
from backend.utils.exceptions import InvalidDocumentError, PayloadTooLargeError

router = APIRouter(prefix="/pii", tags=["PII Detection & Masking"])

_PII_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
    status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    status.HTTP_504_GATEWAY_TIMEOUT: {"model": ErrorResponse},
}

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
}


@router.get(
    "/ready",
    response_model=PIIReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Verify Stage 2 PII model readiness and supported entity categories",
    description=(
        "Checks whether the Stage 2 DistilBERT + hybrid PII detector loaded, passed SHA-256 verification, "
        "and reports supported canonical entity categories, Indian subtypes, and masking modes. "
        "A Stage 2 unavailability returns HTTP 503 independently of Stage 1 classification."
    ),
)
def pii_readiness_check(pii_service: PIIService = Depends(get_pii_service)) -> JSONResponse:
    payload = PIIReadyResponse(**pii_service.get_readiness_status())
    code = status.HTTP_200_OK if payload.ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump(), headers=_NO_STORE_HEADERS)


@router.post(
    "/detect",
    response_model=PIIDetectResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Detect PII entities in raw text (metadata only, no raw values exposed)",
    description=(
        "Detects sensitive entities across 9 canonical categories and Indian PII extensions "
        "(AADHAAR, PAN, UPI_ID) using hybrid_default or neural_fallback without exposing raw PII text in response metadata."
    ),
)
async def detect_pii(
    payload: PIIDetectRequest,
    response: Response,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    pii_service: PIIService = Depends(get_pii_service),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> PIIDetectResponse:
    response.headers.update(_NO_STORE_HEADERS)
    res = await detect_pii_in_text(
        text=payload.text,
        categories=payload.categories,
        include_indian_pii=payload.include_indian_pii,
        detection_profile=payload.detection_profile,
        use_neural_fallback=payload.use_neural_fallback,
        request_id=request_id,
        pii_service=pii_service,
        settings=settings,
        pii_semaphore=pii_semaphore,
        active_workers=active_workers,
    )
    if auth_session is not None:
        auth_service.record_document_history(
            owner_id=auth_session.user_id,
            document_name="pii_text_scan",
            operation_type="pii_masking",
            processing_status="detected",
            pii_entities_masked=res.total_detected_entities,
        )
    return res


@router.post(
    "/mask",
    response_model=PIIMaskResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Detect and mask sensitive information in raw text",
    description=(
        "Applies text-level PII masking (entity_replacement, partial_masking, or complete_redaction) "
        "with optional category filtering, Indian PII controls, and manual reviewed_spans overrides."
    ),
)
async def mask_pii(
    payload: PIIMaskRequest,
    response: Response,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    pii_service: PIIService = Depends(get_pii_service),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> PIIMaskResponse:
    response.headers.update(_NO_STORE_HEADERS)
    reviewed = [item.model_dump() for item in payload.reviewed_spans] if payload.reviewed_spans is not None else None
    res = await mask_pii_in_text(
        text=payload.text,
        mode=payload.mode,
        categories=payload.categories,
        include_indian_pii=payload.include_indian_pii,
        preserve_subtype_placeholders=payload.preserve_subtype_placeholders,
        reviewed_spans=reviewed,
        detection_profile=payload.detection_profile,
        use_neural_fallback=payload.use_neural_fallback,
        request_id=request_id,
        pii_service=pii_service,
        settings=settings,
        pii_semaphore=pii_semaphore,
        active_workers=active_workers,
    )
    if auth_session is not None:
        auth_service.record_document_history(
            owner_id=auth_session.user_id,
            document_name="pii_text_mask",
            operation_type="pii_masking",
            processing_status=f"masked_{payload.mode}",
            pii_entities_masked=res.total_masked_entities,
        )
    return res


_REDACTION_ID_RE = re.compile(r"^red_[A-Za-z0-9]{12,64}$")


def _validate_redaction_id(redaction_id: str) -> str:
    rid = (redaction_id or "").strip()
    if not _REDACTION_ID_RE.match(rid):
        raise InvalidDocumentError("INVALID_REDACTION_ID", "Malformed redaction session identifier.")
    return rid


@router.post(
    "/redaction/prepare",
    response_model=RedactionSessionResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Upload PDF/image and prepare local PII localization for review before permanent redaction",
    description=(
        "Validates upload limits/signature, extracts text and page coordinates once cleanly, detects Stage 2 "
        "PII locally, maps entities back to exact page bounding boxes, and binds the review session to the caller."
    ),
)
async def prepare_document_redaction(
    request: Request,
    response: Response,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> RedactionSessionResponse:
    response.headers.update(_NO_STORE_HEADERS)
    items = await _parse_bounded_multipart(
        request,
        max_files=2,
        max_fields=16,
        max_part_size=262_144,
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
            "Document redaction preparation accepts at most one uploaded file.",
        )

    return await redaction_service.prepare_redaction(
        upload=target,
        form_fields=form_fields,
        auth_session=auth_session,
        request_id=request_id,
        ocr_semaphore=ocr_semaphore,
        pii_semaphore=pii_semaphore,
        active_workers=active_workers,
    )


@router.get(
    "/redaction/{redaction_id}",
    response_model=RedactionSessionResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Retrieve active redaction review session state and localized regions",
)
def get_redaction_session(
    redaction_id: str,
    response: Response,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> RedactionSessionResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return redaction_service.get_session(
        redaction_id=_validate_redaction_id(redaction_id),
        auth_session=auth_session,
        request_id=request_id,
    )


@router.patch(
    "/redaction/{redaction_id}/regions",
    response_model=RedactionSessionResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Select, deselect, add manual rectangles, or remove redaction regions",
)
def update_redaction_regions(
    redaction_id: str,
    payload: RedactionRegionUpdateRequest,
    response: Response,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> RedactionSessionResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return redaction_service.update_regions(
        redaction_id=_validate_redaction_id(redaction_id),
        body=payload,
        auth_session=auth_session,
        request_id=request_id,
    )


@router.get(
    "/redaction/{redaction_id}/preview",
    responses=_PII_ERROR_RESPONSES,
    summary="Render on-demand original or proposed redacted page preview PNG",
)
def preview_redaction_page(
    redaction_id: str,
    page: int = Query(default=1, ge=1),
    kind: Literal["original", "proposed"] = Query(default="original"),
    show_boxes: bool = Query(default=True),
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> Response:
    png_bytes = redaction_service.render_preview(
        redaction_id=_validate_redaction_id(redaction_id),
        page=page,
        kind=kind,
        show_boxes=show_boxes,
        auth_session=auth_session,
    )
    return Response(content=png_bytes, media_type="image/png", headers=_NO_STORE_HEADERS)


@router.post(
    "/redaction/{redaction_id}/generate",
    response_model=RedactionGenerateResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Permanently generate and verify redacted PDF or image output",
)
async def generate_redacted_document(
    redaction_id: str,
    payload: RedactionGenerateRequest,
    response: Response,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> RedactionGenerateResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await redaction_service.generate_redacted_document(
        redaction_id=_validate_redaction_id(redaction_id),
        body=payload,
        auth_session=auth_session,
        request_id=request_id,
    )


@router.get(
    "/redaction/{redaction_id}/download",
    responses=_PII_ERROR_RESPONSES,
    summary="Download verified permanently redacted PDF or image",
)
def download_redacted_document(
    redaction_id: str,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> Response:
    out_bytes, dl_name, mime = redaction_service.get_download_payload(
        redaction_id=_validate_redaction_id(redaction_id),
        auth_session=auth_session,
    )
    headers = {
        **_NO_STORE_HEADERS,
        "Content-Disposition": f'attachment; filename="{dl_name}"',
    }
    return Response(content=out_bytes, media_type=mime, headers=headers)


@router.delete(
    "/redaction/{redaction_id}",
    response_model=RedactionDeleteResponse,
    responses=_PII_ERROR_RESPONSES,
    summary="Cancel and permanently clear transient redaction session buffers",
)
def cancel_redaction_session(
    redaction_id: str,
    response: Response,
    auth_session: AuthenticatedSession = Depends(get_current_auth_session),
    request_id: str = Depends(get_request_id),
    redaction_service: DocumentRedactionService = Depends(get_redaction_service),
) -> RedactionDeleteResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return redaction_service.delete_session(
        redaction_id=_validate_redaction_id(redaction_id),
        auth_session=auth_session,
        request_id=request_id,
    )
