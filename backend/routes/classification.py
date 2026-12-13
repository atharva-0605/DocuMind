"""Document and raw-text classification endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request, status
from fastapi.exceptions import RequestValidationError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_app_settings,
    get_auth_service,
    get_model_service,
    get_ocr_semaphore,
    get_optional_auth_session,
    get_request_id,
)
from backend.services.auth_service import AuthenticatedSession, AuthService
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
from backend.utils.exceptions import InvalidDocumentError, PayloadTooLargeError

router = APIRouter(prefix="/classify", tags=["Document Classification"])

_CLASSIFY_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
    status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    status.HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    status.HTTP_504_GATEWAY_TIMEOUT: {"model": ErrorResponse},
}


async def _parse_bounded_multipart(
    request: Request,
    *,
    max_files: int,
    max_fields: int,
    max_part_size: int,
) -> list[tuple[str, UploadFile | str]]:
    """Parse multipart/form-data cleanly with tight part/field/part-size bounds."""
    ctype = request.headers.get("content-type", "")
    if "multipart/form-data" not in ctype.lower():
        raise InvalidDocumentError(
            "INVALID_CONTENT_TYPE",
            "Request Content-Type must be multipart/form-data.",
        )
    try:
        form = await request.form(
            max_files=max_files,
            max_fields=max_fields,
            max_part_size=max_part_size,
        )
    except (MultiPartException, StarletteHTTPException) as exc:
        msg = str(getattr(exc, "detail", exc))
        low = msg.lower()
        if "exceeded" in low or "too many" in low or "maximum" in low:
            raise PayloadTooLargeError("MULTIPART_LIMIT_EXCEEDED", msg) from exc
        raise InvalidDocumentError("INVALID_MULTIPART_PAYLOAD", msg) from exc
    return list(form.multi_items())


@router.post(
    "",
    response_model=ClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify a single uploaded document",
    description=(
        "Accepts PDF, PNG, JPG, JPEG, or TIFF uploads via multipart/form-data. "
        "Extracts text (PyMuPDF + Tesseract OCR), applies training-consistent normalization and PII masking, "
        "and returns an active baseline (Version 2 or verified Version 3) classification or Unknown rejection outcome."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {"file": {"type": "string", "format": "binary"}},
                        "required": ["file"],
                    }
                }
            },
        }
    },
)
async def classify_single(
    request: Request,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> ClassificationResponse:
    items = await _parse_bounded_multipart(
        request,
        max_files=2,
        max_fields=8,
        max_part_size=262_144,
    )
    target: UploadFile | None = None
    extras: list[UploadFile] = []
    for k, v in items:
        if isinstance(v, UploadFile):
            if k == "file" and target is None:
                target = v
            else:
                extras.append(v)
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
            "Single-document endpoint accepts at most one uploaded file.",
        )

    res = await classify_uploaded_document(
        upload=target,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
        ocr_semaphore=ocr_semaphore,
        active_workers=active_workers,
    )
    if auth_session is not None:
        auth_service.record_document_history(
            owner_id=auth_session.user_id,
            document_name=res.filename or "uploaded_document",
            operation_type="classification",
            document_category=res.predicted_label,
            processing_status=("accepted" if res.accepted else "unknown_rejected"),
        )
    return res


@router.post(
    "/batch",
    response_model=BatchClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify a batch of uploaded documents",
    description=(
        "Accepts up to 5 PDF/PNG/JPG/JPEG/TIFF files (max 30 MiB total). "
        "Processes items sequentially with bounded OCR concurrency so one invalid item does not fail valid siblings."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                            }
                        },
                        "required": ["files"],
                    }
                }
            },
        }
    },
)
async def classify_batch(
    request: Request,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> BatchClassificationResponse:
    items = await _parse_bounded_multipart(
        request,
        max_files=max(settings.max_batch_files + 5, 10),
        max_fields=max(settings.max_batch_files + 10, 20),
        max_part_size=262_144,
    )
    uploads: list[UploadFile] = []
    unexpected: list[UploadFile] = []
    for k, v in items:
        if isinstance(v, UploadFile):
            if k == "files":
                uploads.append(v)
            else:
                unexpected.append(v)
    for ex in unexpected:
        await ex.close()

    if not uploads:
        raise RequestValidationError(
            [{"loc": ("body", "files"), "msg": "Field required", "type": "missing"}]
        )

    res = await classify_uploaded_batch(
        uploads=uploads,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
        ocr_semaphore=ocr_semaphore,
        active_workers=active_workers,
    )
    if auth_session is not None:
        for item in res.results:
            if item.status == "success":
                auth_service.record_document_history(
                    owner_id=auth_session.user_id,
                    document_name=item.filename or f"batch_item_{item.index}",
                    operation_type="classification",
                    document_category=item.predicted_label or "Unknown",
                    processing_status=("accepted" if item.accepted else "unknown_rejected"),
                )
    return res


@router.post(
    "/text",
    response_model=ClassificationResponse,
    responses=_CLASSIFY_ERROR_RESPONSES,
    summary="Classify raw submitted document text",
    description=(
        "Accepts raw document text via JSON, applies identical NFKC normalization and PII masking used "
        "during training, and classifies using the verified active predictor."
    ),
)
def classify_text(
    payload: TextClassifyRequest,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
) -> ClassificationResponse:
    res = classify_raw_text(
        raw_text=payload.text,
        request_id=request_id,
        model_service=model_service,
        settings=settings,
    )
    if auth_session is not None:
        auth_service.record_document_history(
            owner_id=auth_session.user_id,
            document_name="raw_text_classification",
            operation_type="classification",
            document_category=res.predicted_label,
            processing_status=("accepted" if res.accepted else "unknown_rejected"),
        )
    return res
