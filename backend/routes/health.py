"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from backend.config import Settings
from backend.dependencies import get_app_settings, get_model_service
from backend.schemas import ErrorResponse, HealthResponse, ReadyResponse
from backend.services.model_service import ModelService

router = APIRouter(tags=["Health & Readiness"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Basic service liveness check",
    description="Confirms the local FastAPI server process is alive and responsive.",
)
def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="docusafe-ai",
        app_version=settings.app_version,
        running=True,
    )


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Verify model integrity and OCR readiness",
    description="Checks whether the active Version 2 model loaded, passed SHA-256 verification, and Tesseract OCR is ready. Returns HTTP 503 if unavailable.",
)
def readiness_check(model_service: ModelService = Depends(get_model_service)) -> JSONResponse:
    payload = ReadyResponse(**model_service.get_readiness_status())
    code = status.HTTP_200_OK if payload.ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump())
