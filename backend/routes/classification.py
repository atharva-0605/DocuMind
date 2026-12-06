"""Document and raw-text classification endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.config import Settings
from backend.dependencies import (
    get_app_settings,
    get_model_service,
    get_ocr_semaphore,
    get_request_id,
)
from backend.schemas import (
    BatchClassificationResponse,
    ClassificationResponse,
    ErrorResponse,
    TextClassifyRequest,
)
from backend.services.classification_service import (
    classify_raw_text,
    classify_uploaded_batch,
    classify_uploaded_document,
)
from backend.services.model_service import ModelService

router = APIRouter(prefix="/classify", tags=["Document Classification"])

_CLASSIFY_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    status.HTTP_504_GATEWAY_TIMEOUT: {"model": ErrorResponse},
}


@router.post(
    "",
    response_model=ClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify a single uploaded document",
    description=(
        "Accepts PDF, PNG, JPG, JPEG, or TIFF uploads via multipart/form-data. "
        "Extracts text (PyMuPDF + Tesseract OCR), applies training-consistent normalization and PII masking, "
        "and returns a Version 2 baseline classification or Unknown rejection outcome."
    ),
)
async def classify_single(
    file: UploadFile = File(..., description="Document upload (PDF, PNG, JPG, JPEG, or TIFF)."),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
) -> ClassificationResponse:
    return await classify_uploaded_document(
        upload=file,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
        ocr_semaphore=ocr_semaphore,
    )


@router.post(
    "/batch",
    response_model=BatchClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify a batch of uploaded documents",
    description=(
        "Accepts up to 5 PDF/PNG/JPG/JPEG/TIFF files (max 30 MiB total). "
        "Processes items sequentially with bounded OCR concurrency so one invalid item does not fail valid siblings."
    ),
)
async def classify_batch(
    files: list[UploadFile] = File(..., description="List of documents to classify (max 5 files, 30 MiB total)."),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
) -> BatchClassificationResponse:
    return await classify_uploaded_batch(
        uploads=files,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
        ocr_semaphore=ocr_semaphore,
    )


@router.post(
    "/text",
    response_model=ClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify raw submitted document text",
    description=(
        "Accepts raw document text via JSON, applies identical NFKC normalization and PII masking used "
        "during training, and classifies using the verified Version 2 predictor."
    ),
)
def classify_text(
    payload: TextClassifyRequest,
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
) -> ClassificationResponse:
    return classify_raw_text(
        raw_text=payload.text,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
    )
