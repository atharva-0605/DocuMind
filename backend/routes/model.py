"""Model metadata endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from backend.dependencies import get_model_service
from backend.schemas import ErrorResponse, ModelInfoResponse
from backend.services.model_service import ModelService
from backend.utils.exceptions import ServiceUnavailableError

router = APIRouter(prefix="/model", tags=["Model Information"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="Retrieve active classifier metadata and limitations",
    description="Returns verified configuration metadata, calibration, rejection policy, supported formats, and documented limitations without exposing local paths or raw training data.",
)
def model_info(model_service: ModelService = Depends(get_model_service)) -> ModelInfoResponse:
    if not model_service.model_loaded or not model_service.integrity_verified:
        raise ServiceUnavailableError(
            "MODEL_NOT_READY",
            model_service.startup_error or "Active verified model is unavailable.",
        )
    return ModelInfoResponse(**model_service.get_model_info())
