"""FastAPI application factory, lifespan verification, CORS, and standardized error handlers."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import Settings, get_settings
from backend.routes import classification, health, model
from backend.schemas import ErrorResponse
from backend.services.model_service import ModelService
from backend.utils.exceptions import APIError

_logger = logging.getLogger("docusafe.api")


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the DocuSafe AI local FastAPI application."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        t0 = time.perf_counter()
        application.state.settings = settings
        application.state.ocr_semaphore = asyncio.Semaphore(settings.max_concurrent_ocr)

        svc = ModelService(settings)
        svc.load_active_model()
        application.state.model_service = svc

        startup_ms = (time.perf_counter() - t0) * 1000.0
        application.state.startup_time_ms = round(startup_ms, 2)
        _logger.info(
            "Startup finished: ready=%s model_loaded=%s integrity=%s ocr=%s load_ms=%.2f startup_ms=%.2f",
            svc.is_ready,
            svc.model_loaded,
            svc.integrity_verified,
            svc.ocr_available,
            svc.model_load_time_ms or 0.0,
            startup_ms,
        )
        yield

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Local Stage 1 classical ML document classification API for PDF, PNG, JPG, JPEG, and TIFF "
            "documents across five canonical classes (Invoice, Receipt, Resume, Letter, Form) with "
            "Unknown rejection. Non-production academic baseline."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Disallow wildcard CORS with credentials; allow explicit local origins only.
    safe_origins = [o for o in settings.cors_allowed_origins if o != "*"]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=safe_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def attach_request_context(request: Request, call_next):
        rid = str(uuid.uuid4())
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = rid
        _logger.info(
            "HTTP %s %s status=%d request_id=%s elapsed_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            rid,
            elapsed_ms,
        )
        return response

    def _error_json(status_code: int, request_id: str, error_code: str, message: str) -> JSONResponse:
        body = ErrorResponse(request_id=request_id, error_code=error_code, message=message)
        return JSONResponse(status_code=status_code, content=body.model_dump())

    @application.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(exc.status_code, rid, exc.error_code, exc.message)

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            rid,
            "REQUEST_VALIDATION_ERROR",
            "Request payload or multipart parameters failed schema validation.",
        )

    @application.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(exc.status_code, rid, "HTTP_ERROR", str(exc.detail))

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        _logger.error("Unhandled API exception request_id=%s type=%s", rid, type(exc).__name__)
        return _error_json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            rid,
            "INTERNAL_SERVER_ERROR",
            "An unexpected internal error occurred while processing the request.",
        )

    application.include_router(health.router, prefix=settings.api_prefix)
    application.include_router(model.router, prefix=settings.api_prefix)
    application.include_router(classification.router, prefix=settings.api_prefix)
    return application


app = create_app()
