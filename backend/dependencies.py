"""FastAPI dependency providers for settings, model service, OCR concurrency, and request IDs."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import Depends, Header, Request

from backend.config import Settings, get_settings
from backend.services.agent_service import AgentAPIService
from backend.services.auth_service import (
    AuthenticatedSession,
    AuthService,
    extract_bearer_token,
)
from backend.services.genai_service import GenAIWorkflowService
from backend.services.model_service import ModelService
from backend.services.pii_service import PIIService
from backend.services.rag_service import RAGAPIService
from backend.services.redaction_service import DocumentRedactionService


def get_app_settings(request: Request) -> Settings:
    """Return runtime Settings stored on app.state or fallback cached settings."""
    cfg = getattr(request.app.state, "settings", None)
    return cfg if cfg is not None else get_settings()


def get_model_service(request: Request) -> ModelService:
    """Return singleton ModelService initialized during FastAPI lifespan."""
    svc: ModelService | None = getattr(request.app.state, "model_service", None)
    if svc is None:  # pragma: no cover - defensive fallback if lifespan wasn't entered
        svc = ModelService(get_app_settings(request))
        svc.load_active_model()
        request.app.state.model_service = svc
    return svc


def get_pii_service(request: Request) -> PIIService:
    """Return singleton Stage 2 PIIService initialized during FastAPI lifespan."""
    svc: PIIService | None = getattr(request.app.state, "pii_service", None)
    if svc is None:  # pragma: no cover - defensive fallback if lifespan wasn't entered
        svc = PIIService(get_app_settings(request))
        svc.load_pii_model()
        request.app.state.pii_service = svc
    return svc


def get_ocr_semaphore(request: Request) -> asyncio.Semaphore:
    """Return bounded OCR concurrency semaphore stored on app.state."""
    sem: asyncio.Semaphore | None = getattr(request.app.state, "ocr_semaphore", None)
    if sem is None:  # pragma: no cover - defensive fallback
        sem = asyncio.Semaphore(get_app_settings(request).max_concurrent_ocr)
        request.app.state.ocr_semaphore = sem
    return sem


def get_pii_semaphore(request: Request) -> asyncio.Semaphore:
    """Return bounded Stage 2 CPU PII inference concurrency semaphore stored on app.state."""
    sem: asyncio.Semaphore | None = getattr(request.app.state, "pii_semaphore", None)
    if sem is None:  # pragma: no cover - defensive fallback
        sem = asyncio.Semaphore(get_app_settings(request).max_concurrent_pii)
        request.app.state.pii_semaphore = sem
    return sem


def get_active_workers(request: Request) -> set[asyncio.Task[Any]]:
    """Return registry of active/draining background worker cleanup tasks stored on app.state."""
    workers: set[asyncio.Task[Any]] | None = getattr(request.app.state, "active_workers", None)
    if workers is None:  # pragma: no cover - defensive fallback
        workers = set()
        request.app.state.active_workers = workers
    return workers


def get_genai_semaphore(request: Request) -> asyncio.Semaphore:
    """Return bounded Stage 3 GenAI execution concurrency semaphore stored on app.state."""
    sem: asyncio.Semaphore | None = getattr(request.app.state, "genai_semaphore", None)
    if sem is None:  # pragma: no cover - defensive fallback
        sem = asyncio.Semaphore(get_app_settings(request).max_concurrent_genai)
        request.app.state.genai_semaphore = sem
    return sem


def get_genai_workflow_service(request: Request) -> GenAIWorkflowService:
    """Return singleton Stage 3 GenAIWorkflowService initialized during FastAPI lifespan."""
    svc: GenAIWorkflowService | None = getattr(request.app.state, "genai_workflow_service", None)
    if svc is None:  # pragma: no cover - defensive fallback
        svc = GenAIWorkflowService(
            get_app_settings(request),
            model_service=get_model_service(request),
            pii_service=get_pii_service(request),
        )
        request.app.state.genai_workflow_service = svc
    return svc


def get_rag_semaphore(request: Request) -> asyncio.Semaphore:
    """Return bounded Stage 4 RAG execution concurrency semaphore stored on app.state."""
    sem: asyncio.Semaphore | None = getattr(request.app.state, "rag_semaphore", None)
    if sem is None:  # pragma: no cover - defensive fallback
        sem = asyncio.Semaphore(get_app_settings(request).max_concurrent_rag)
        request.app.state.rag_semaphore = sem
    return sem


def get_rag_api_service(request: Request) -> RAGAPIService:
    """Return singleton Stage 4 RAGAPIService initialized during FastAPI lifespan."""
    svc: RAGAPIService | None = getattr(request.app.state, "rag_api_service", None)
    if svc is None:  # pragma: no cover - defensive fallback
        svc = RAGAPIService(
            get_app_settings(request),
            model_service=get_model_service(request),
            pii_service=get_pii_service(request),
        )
        request.app.state.rag_api_service = svc
    return svc


def get_agent_semaphore(request: Request) -> asyncio.Semaphore:
    """Return bounded Stage 5 agent execution concurrency semaphore stored on app.state."""
    sem: asyncio.Semaphore | None = getattr(request.app.state, "agent_semaphore", None)
    if sem is None:  # pragma: no cover - defensive fallback
        sem = asyncio.Semaphore(get_app_settings(request).max_concurrent_agents)
        request.app.state.agent_semaphore = sem
    return sem


def get_agent_api_service(request: Request) -> AgentAPIService:
    """Return singleton Stage 5 AgentAPIService initialized during FastAPI lifespan."""
    svc: AgentAPIService | None = getattr(request.app.state, "agent_api_service", None)
    if svc is None:  # pragma: no cover - defensive fallback
        svc = AgentAPIService(
            get_app_settings(request),
            model_service=get_model_service(request),
            pii_service=get_pii_service(request),
            rag_api_service=get_rag_api_service(request),
        )
        svc.initialize_startup()
        request.app.state.agent_api_service = svc
    return svc


def get_auth_service(request: Request) -> AuthService:
    """Return singleton Stage 6 AuthService initialized during FastAPI lifespan."""
    svc: AuthService | None = getattr(request.app.state, "auth_service", None)
    if svc is None:  # pragma: no cover - defensive fallback if lifespan wasn't entered
        svc = AuthService(get_app_settings(request))
        request.app.state.auth_service = svc
    return svc


def get_redaction_service(request: Request) -> DocumentRedactionService:
    """Return singleton local DocumentRedactionService initialized during FastAPI lifespan."""
    svc: DocumentRedactionService | None = getattr(request.app.state, "redaction_service", None)
    if svc is None:  # pragma: no cover - defensive fallback
        svc = DocumentRedactionService(
            get_app_settings(request),
            pii_service=get_pii_service(request),
            auth_service=get_auth_service(request),
        )
        request.app.state.redaction_service = svc
    return svc


def get_current_auth_session(
    authorization: str | None = Header(default=None, alias="Authorization"),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedSession:
    """Require a valid persistent user Bearer session token."""
    return auth_service.authenticate_token(extract_bearer_token(authorization))


def get_optional_auth_session(
    authorization: str | None = Header(default=None, alias="Authorization"),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedSession | None:
    """Resolve authenticated Bearer session or enforce legacy-dev gating when unauthenticated."""
    if authorization is not None:
        return auth_service.authenticate_token(extract_bearer_token(authorization))
    if not settings.allow_legacy_dev_sessions:
        return auth_service.authenticate_token(None)
    return None


def get_request_id(request: Request) -> str:
    """Return request correlation UUID."""
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = str(uuid.uuid4())
        request.state.request_id = rid
    return str(rid)
