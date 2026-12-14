"""FastAPI application factory, lifespan verification, CORS, and standardized error handlers."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.config import Settings, get_settings
from backend.routes import agents, analysis, auth, classification, documents, health, model, pii, rag
from backend.schemas import ErrorResponse
from backend.services.agent_service import AgentAPIService
from backend.services.auth_service import AuthService
from backend.services.genai_service import GenAIWorkflowService
from backend.services.model_service import ModelService
from backend.services.pii_service import PIIService
from backend.services.rag_service import RAGAPIService
from backend.services.redaction_service import DocumentRedactionService
from backend.utils.exceptions import APIError
from ml.provision_models import provision_embedding_model_if_needed, provision_runtime_models_if_needed
from ml.rag.config import resolve_rag_settings

_logger = logging.getLogger("docusafe.api")


class _RequestBodyTooLargeError(Exception):
    """Internal signal raised mid-stream before multipart parsing when body exceeds hard byte cap."""

    def __init__(self, limit_bytes: int, seen_bytes: int) -> None:
        self.limit_bytes = limit_bytes
        self.seen_bytes = seen_bytes
        super().__init__(f"Request body {seen_bytes} bytes exceeded hard limit {limit_bytes} bytes.")


class RequestContextAndBodyLimitMiddleware:
    """Pure ASGI middleware attaching X-Request-ID and enforcing pre-parser request-body byte caps."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        prefix = settings.api_prefix.rstrip("/")
        self._no_store_prefixes = (
            f"{prefix}/auth",
            f"{prefix}/classify",
            f"{prefix}/pii",
            f"{prefix}/documents/process",
            f"{prefix}/genai",
            f"{prefix}/analysis",
            f"{prefix}/rag",
            f"{prefix}/agents",
        )
        self._analysis_prefix = f"{prefix}/analysis/"
        self._redaction_prefix = f"{prefix}/pii/redaction/"
        self._rag_qa_prefix = f"{prefix}/rag/qa/"
        self._agent_workflows_path = f"{prefix}/agents/workflows"
        self._agent_workflows_prefix = f"{prefix}/agents/workflows/"
        self._route_limits: dict[str, int] = {
            f"{prefix}/auth/register": settings.max_text_request_bytes,
            f"{prefix}/auth/login": settings.max_text_request_bytes,
            f"{prefix}/auth/logout": settings.max_text_request_bytes,
            f"{prefix}/auth/me": settings.max_text_request_bytes,
            f"{prefix}/auth/change-password": settings.max_text_request_bytes,
            f"{prefix}/classify": settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
            f"{prefix}/classify/batch": (
                settings.max_batch_size_bytes + settings.max_batch_multipart_overhead_bytes
            ),
            f"{prefix}/classify/text": settings.max_text_request_bytes,
            f"{prefix}/pii/detect": settings.max_text_request_bytes,
            f"{prefix}/pii/mask": settings.max_text_request_bytes,
            f"{prefix}/pii/redaction/prepare": settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
            f"{prefix}/documents/process": settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
            f"{prefix}/analysis/start": settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
            f"{prefix}/rag/documents": settings.max_file_size_bytes + settings.max_multipart_overhead_bytes,
            f"{prefix}/rag/session": settings.max_text_request_bytes,
            f"{prefix}/rag/search": settings.max_text_request_bytes,
            f"{prefix}/rag/qa/prepare": settings.max_text_request_bytes,
            f"{prefix}/agents/session": settings.max_text_request_bytes,
        }

    def _resolve_body_limit(
        self, method: str, path: str, headers: Sequence[tuple[bytes, bytes]] | list[tuple[bytes, bytes]]
    ) -> int | None:
        if method not in ("POST", "PATCH"):
            return None
        if path in self._route_limits:
            return self._route_limits[path]
        if path == self._agent_workflows_path:
            ctype = ""
            for k, v in headers:
                if k.lower() == b"content-type":
                    ctype = v.decode("latin1").split(";", 1)[0].strip().lower()
                    break
            if ctype == "multipart/form-data":
                return self.settings.max_file_size_bytes + self.settings.max_multipart_overhead_bytes
            return self.settings.max_text_request_bytes
        if path.startswith(self._analysis_prefix) and (
            path.endswith("/authorize") or path.endswith("/confirm-classification")
        ):
            return self.settings.max_text_request_bytes
        if path.startswith(self._redaction_prefix) and (
            path.endswith("/regions") or path.endswith("/generate")
        ):
            return self.settings.max_text_request_bytes
        if path.startswith(self._rag_qa_prefix) and path.endswith("/authorize"):
            return self.settings.max_text_request_bytes
        if path.startswith(self._agent_workflows_prefix) and path.endswith("/resume"):
            return self.settings.max_text_request_bytes
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = str(uuid.uuid4())
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = rid
        t0 = time.perf_counter()

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        raw_headers = scope.get("headers", [])
        body_limit = self._resolve_body_limit(method, path, raw_headers)

        if body_limit is not None:
            for k, v in scope.get("headers", []):
                if k.lower() == b"content-length":
                    try:
                        clen = int(v.decode("ascii").strip())
                    except Exception:
                        clen = -1
                    if clen < 0:
                        resp = JSONResponse(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            content=ErrorResponse(
                                request_id=rid,
                                error_code="INVALID_CONTENT_LENGTH",
                                message="Invalid Content-Length header.",
                            ).model_dump(),
                            headers={"X-Request-ID": rid},
                        )
                        await resp(scope, receive, send)
                        return
                    if clen > body_limit:
                        resp = JSONResponse(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            content=ErrorResponse(
                                request_id=rid,
                                error_code="REQUEST_BODY_TOO_LARGE",
                                message=f"Request body ({clen:,} bytes) exceeds pre-parser limit ({body_limit:,} bytes).",
                            ).model_dump(),
                            headers={"X-Request-ID": rid},
                        )
                        await resp(scope, receive, send)
                        return

        seen_bytes = 0

        async def limited_receive() -> Message:
            nonlocal seen_bytes
            message = await receive()
            if body_limit is not None and message.get("type") == "http.request":
                seen_bytes += len(message.get("body", b""))
                if seen_bytes > body_limit:
                    raise _RequestBodyTooLargeError(body_limit, seen_bytes)
            return message

        response_started = False
        status_code = 500

        async def send_with_context(message: Message) -> None:
            nonlocal response_started, status_code
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message.get("status", 200))
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = rid
                if any(path.startswith(np) for np in self._no_store_prefixes):
                    headers["Cache-Control"] = "no-store"
                    headers["Pragma"] = "no-cache"
            await send(message)

        try:
            await self.app(scope, limited_receive, send_with_context)
        except _RequestBodyTooLargeError as exc:
            if not response_started:
                resp = JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content=ErrorResponse(
                        request_id=rid,
                        error_code="REQUEST_BODY_TOO_LARGE",
                        message=f"Streaming request body ({exc.seen_bytes:,} bytes) exceeded hard limit ({exc.limit_bytes:,} bytes).",
                    ).model_dump(),
                    headers={"X-Request-ID": rid},
                )
                await resp(scope, receive, send)
                status_code = status.HTTP_413_CONTENT_TOO_LARGE
            else:  # pragma: no cover - defensive if headers already sent
                raise
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _logger.info(
                "HTTP %s %s status=%d request_id=%s elapsed_ms=%.2f",
                method,
                path,
                status_code,
                rid,
                elapsed_ms,
            )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the DocuMind local FastAPI application."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        t0 = time.perf_counter()
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        application.state.settings = settings
        application.state.ocr_semaphore = asyncio.Semaphore(settings.max_concurrent_ocr)
        application.state.pii_semaphore = asyncio.Semaphore(settings.max_concurrent_pii)
        application.state.genai_semaphore = asyncio.Semaphore(settings.max_concurrent_genai)
        application.state.rag_semaphore = asyncio.Semaphore(settings.max_concurrent_rag)
        application.state.agent_semaphore = asyncio.Semaphore(settings.max_concurrent_agents)
        workers: set[asyncio.Task[Any]] = set()
        application.state.active_workers = workers

        if settings.models_auto_provision:
            try:
                provision_runtime_models_if_needed(
                    auto_provision=True,
                    archive_url=settings.models_archive_url,
                    archive_sha256=settings.models_archive_sha256,
                    models_dir=settings.models_dir,
                    pii_models_dir=settings.pii_model_dir.parent.parent if settings.pii_model_dir else None,
                    max_bytes=settings.models_archive_max_bytes,
                    timeout_seconds=settings.models_download_timeout_seconds,
                )
            except Exception as exc:
                _logger.warning("Runtime model provisioning skipped/failed: %s", type(exc).__name__)

        svc = ModelService(settings)
        svc.load_active_model()
        application.state.model_service = svc

        pii_svc = PIIService(settings)
        pii_svc.load_pii_model()
        application.state.pii_service = pii_svc

        auth_svc = AuthService(settings)
        auth_svc.ensure_schema_ready(raise_on_failure=False)
        application.state.auth_service = auth_svc

        redaction_svc = DocumentRedactionService(
            settings,
            pii_service=pii_svc,
            auth_service=auth_svc,
        )
        application.state.redaction_service = redaction_svc

        genai_wf_svc = GenAIWorkflowService(
            settings,
            model_service=svc,
            pii_service=pii_svc,
            auth_service=auth_svc,
        )
        application.state.genai_workflow_service = genai_wf_svc

        rag_cfg = resolve_rag_settings()
        if rag_cfg.rag_enabled and (rag_cfg.embedding_auto_provision or settings.models_auto_provision):
            try:
                provision_embedding_model_if_needed(
                    rag_cfg,
                    force_enable=settings.models_auto_provision,
                )
            except Exception as exc:
                _logger.warning("Embedding auto-provisioning failed cleanly: %s", type(exc).__name__)

        rag_api_svc = RAGAPIService(
            settings,
            model_service=svc,
            pii_service=pii_svc,
            auth_service=auth_svc,
        )
        rag_api_svc.warm_startup_if_enabled()
        application.state.rag_api_service = rag_api_svc

        agent_api_svc = AgentAPIService(
            settings,
            model_service=svc,
            pii_service=pii_svc,
            rag_api_service=rag_api_svc,
            auth_service=auth_svc,
        )
        agent_api_svc.initialize_startup()
        application.state.agent_api_service = agent_api_svc

        if settings.lazy_model_loading or settings.gc_after_heavy_inference:
            gc.collect()

        auth_svc.register_session_invalidation_callback(genai_wf_svc.invalidate_auth_session)
        auth_svc.register_session_invalidation_callback(rag_api_svc.invalidate_auth_session)
        auth_svc.register_session_invalidation_callback(agent_api_svc.invalidate_auth_session)
        auth_svc.register_session_invalidation_callback(redaction_svc.invalidate_auth_session)

        startup_ms = (time.perf_counter() - t0) * 1000.0
        application.state.startup_time_ms = round(startup_ms, 2)
        _logger.info(
            "Startup finished: ready=%s model_loaded=%s integrity=%s ocr=%s pii_ready=%s load_ms=%.2f pii_load_ms=%.2f startup_ms=%.2f",
            svc.is_ready,
            svc.model_loaded,
            svc.integrity_verified,
            svc.ocr_available,
            pii_svc.is_ready,
            svc.model_load_time_ms or 0.0,
            pii_svc.model_load_time_ms or 0.0,
            startup_ms,
        )
        try:
            yield
        finally:
            pending = list(workers)
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            agent_api_svc.shutdown_cleanup()
            rag_api_svc.shutdown_cleanup()
            genai_wf_svc.shutdown_cleanup()
            redaction_svc.shutdown_cleanup()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Local DocuMind API combining Stage 1 classical ML document classification (PDF, PNG, JPG, JPEG, TIFF "
            "across Invoice, Receipt, Resume, Letter, Form with Unknown rejection), Stage 2 DistilBERT + hybrid PII "
            "detection and text-level masking, Stage 3 resumable GenAI analysis with mandatory two-checkpoint privacy "
            "authorization, and Stage 4 privacy-gated RAG indexing, semantic search, and cited Gemini Q&A "
            "(GET /rag/ready, POST /rag/session -> /rag/documents -> /rag/search -> /rag/qa/prepare -> /authorize). "
            "Non-production local build."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Add pure ASGI body-limit + request-ID wrapper inside CORSMiddleware so 413 responses get CORS headers too.
    application.add_middleware(RequestContextAndBodyLimitMiddleware, settings=settings)

    # Disallow wildcard CORS with credentials; allow explicit local origins only.
    safe_origins = [o for o in settings.cors_allowed_origins if o != "*"]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=safe_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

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

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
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
    application.include_router(auth.router, prefix=settings.api_prefix)
    application.include_router(model.router, prefix=settings.api_prefix)
    application.include_router(classification.router, prefix=settings.api_prefix)
    application.include_router(pii.router, prefix=settings.api_prefix)
    application.include_router(documents.router, prefix=settings.api_prefix)
    application.include_router(analysis.genai_router, prefix=settings.api_prefix)
    application.include_router(analysis.analysis_router, prefix=settings.api_prefix)
    application.include_router(rag.router, prefix=settings.api_prefix)
    application.include_router(agents.router, prefix=settings.api_prefix)
    return application


app = create_app()
