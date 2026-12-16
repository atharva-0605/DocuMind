"""Unified uploaded document processing endpoint combining Stage 1 classification and Stage 2 PII masking."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Response, Request, status
from fastapi.exceptions import RequestValidationError
from starlette.datastructures import UploadFile

from backend.config import Settings
from backend.dependencies import (
    get_active_workers,
    get_app_settings,
    get_auth_service,
    get_model_service,
    get_ocr_semaphore,
    get_optional_auth_session,
    get_pii_semaphore,
    get_pii_service,
    get_request_id,
)
from backend.routes.classification import _parse_bounded_multipart
from backend.schemas import DocumentProcessResponse, ErrorResponse
from backend.services.auth_service import AuthenticatedSession, AuthService
from backend.services.model_service import ModelService
from backend.services.pii_service import (
    PIIService,
    parse_process_form_options,
    process_uploaded_document,
)
from backend.utils.exceptions import InvalidDocumentError, PayloadTooLargeError

router = APIRouter(prefix="/documents", tags=["Unified Document Processing"])

_PROCESS_ERROR_RESPONSES = {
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


def _parse_bool_form(raw: str | None, *, default: bool, field_name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise InvalidDocumentError(
        "INVALID_FORM_BOOLEAN",
        f"Form field {field_name!r} must be a boolean ('true' or 'false').",
    )


@router.post(
    "/process",
    response_model=DocumentProcessResponse,
    responses=_PROCESS_ERROR_RESPONSES,
    summary="Extract, classify (Stage 1), and mask PII (Stage 2) for an uploaded PDF or image",
    description=(
        "Unified workflow supporting PDF, PNG, JPG, JPEG, and TIFF uploads: validates file signature and limits, "
        "extracts raw text for Stage 2 PII detection/masking and cleaned text for Stage 1 active V2 classification, "
        "runs PII masking even when classification returns Unknown, and returns text-level redaction results."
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
                            "mode": {
                                "type": "string",
                                "enum": ["entity_replacement", "partial_masking", "complete_redaction"],
                                "default": "entity_replacement",
                                "description": "Text-level masking mode.",
                            },
                            "categories": {
                                "type": "string",
                                "description": "Optional comma-separated categories or JSON array (e.g. EMAIL,AADHAAR).",
                            },
                            "include_indian_pii": {
                                "type": "boolean",
                                "default": True,
                            },
                            "preserve_subtype_placeholders": {
                                "type": "boolean",
                                "default": True,
                            },
                            "reviewed_spans": {
                                "type": "string",
                                "description": "Optional JSON array of reviewed span overrides.",
                            },
                            "detection_profile": {
                                "type": "string",
                                "enum": ["hybrid_document_aware", "hybrid_default"],
                                "default": "hybrid_document_aware",
                                "description": "Hybrid detector profile: hybrid_document_aware (default) or frozen hybrid_default.",
                            },
                            "use_neural_fallback": {
                                "type": "boolean",
                                "default": False,
                            },
                        },
                        "required": ["file"],
                    }
                }
            },
        }
    },
)
async def process_document(
    request: Request,
    response: Response,
    auth_session: AuthenticatedSession | None = Depends(get_optional_auth_session),
    auth_service: AuthService = Depends(get_auth_service),
    request_id: str = Depends(get_request_id),
    settings: Settings = Depends(get_app_settings),
    model_service: ModelService = Depends(get_model_service),
    pii_service: PIIService = Depends(get_pii_service),
    ocr_semaphore: asyncio.Semaphore = Depends(get_ocr_semaphore),
    pii_semaphore: asyncio.Semaphore = Depends(get_pii_semaphore),
    active_workers: set[asyncio.Task[Any]] = Depends(get_active_workers),
) -> DocumentProcessResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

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
            "Unified document processing accepts at most one uploaded file.",
        )

    try:
        mode, categories, reviewed_spans, detection_profile = parse_process_form_options(
            mode=form_fields.get("mode", "entity_replacement"),
            categories_raw=form_fields.get("categories"),
            reviewed_spans_raw=form_fields.get("reviewed_spans"),
            detection_profile_raw=form_fields.get("detection_profile"),
        )
        include_indian_pii = _parse_bool_form(
            form_fields.get("include_indian_pii"), default=True, field_name="include_indian_pii"
        )
        preserve_subtype_placeholders = _parse_bool_form(
            form_fields.get("preserve_subtype_placeholders"),
            default=True,
            field_name="preserve_subtype_placeholders",
        )
        use_neural_fallback = _parse_bool_form(
            form_fields.get("use_neural_fallback"), default=False, field_name="use_neural_fallback"
        )
        include_extracted_text = (
            auth_session is not None
            and _parse_bool_form(
                form_fields.get("include_extracted_text"),
                default=False,
                field_name="include_extracted_text",
            )
        )
    except Exception:
        await target.close()
        raise

    res = await process_uploaded_document(
        upload=target,
        mode=mode,
        categories=categories,
        include_indian_pii=include_indian_pii,
        preserve_subtype_placeholders=preserve_subtype_placeholders,
        reviewed_spans=reviewed_spans,
        detection_profile=detection_profile,
        use_neural_fallback=use_neural_fallback,
        include_extracted_text=include_extracted_text,
        request_id=request_id,
        model_service=model_service,
        pii_service=pii_service,
        settings=settings,
        ocr_semaphore=ocr_semaphore,
        pii_semaphore=pii_semaphore,
        active_workers=active_workers,
    )
    if auth_session is not None:
        auth_service.record_document_history(
            owner_id=auth_session.user_id,
            document_name=res.filename or "uploaded_document",
            operation_type="pii_masking",
            document_category=res.classification.predicted_label,
            processing_status=f"masked_{res.pii_masking.mode}",
            pii_entities_masked=res.pii_masking.total_masked_entities,
        )
    return res
