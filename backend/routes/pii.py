"""Stage 2 PII readiness, detection, and text-level masking API endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import JSONResponse

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_app_settings,
    get_pii_semaphore,
    get_pii_service,
    get_request_id,
)
from backend.schemas import (
    ErrorResponse,
    PIIDetectRequest,
    PIIDetectResponse,
    PIIMaskRequest,
    PIIMaskResponse,
    PIIReadyResponse,
)
from backend.services.pii_service import PIIService, detect_pii_in_text, mask_pii_in_text

router = APIRouter(prefix="/pii", tags=["PII Detection & Masking"])

_PII_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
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
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    pii_service: PIIService = Depends(get_pii_service),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> PIIDetectResponse:
    response.headers.update(_NO_STORE_HEADERS)
    return await detect_pii_in_text(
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
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    pii_service: PIIService = Depends(get_pii_service),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> PIIMaskResponse:
    response.headers.update(_NO_STORE_HEADERS)
    reviewed = [item.model_dump() for item in payload.reviewed_spans] if payload.reviewed_spans is not None else None
    return await mask_pii_in_text(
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
