"""Stage 4 Phase 4.5 FastAPI RAG session management, privacy gate, and orchestration service."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import hmac
import logging
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from fastapi import UploadFile
from psycopg import Error as PsycopgError

from backend.config import Settings
from backend.schemas import (
    DocumentClassificationSummary,
    DocumentFamiliaritySchema,
    RAGAnswerCitationSchema,
    RAGDocumentDeleteResponse,
    RAGDocumentDetailResponse,
    RAGDocumentIndexResponse,
    RAGDocumentListResponse,
    RAGDocumentSummarySchema,
    RAGQAAuthorizeRequest,
    RAGQAAuthorizeResponse,
    RAGQACancelResponse,
    RAGQAPrepareRequest,
    RAGQAPrepareResponse,
    RAGReadyResponse,
    RAGSearchMatchSchema,
    RAGSearchRequest,
    RAGSearchResponse,
    RAGSessionCreateRequest,
    RAGSessionCreateResponse,
)
from backend.services.classification_service import (
    _predict_with_active_bundle,
    _require_verified_bundle,
    _resolve_review_status,
)
from backend.services.document_service import stream_and_extract_upload
from backend.services.genai_service import run_genai_bounded
from backend.services.model_service import ModelService
from backend.services.pii_service import PIIService, _require_ready_pii_service, run_pii_bounded
from backend.utils.exceptions import (
    APIError,
    CapacityExceededError,
    InvalidDocumentError,
    ProcessingTimeoutError,
)
from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS
from ml.provision_models import has_embedding_artifacts
from ml.genai.client import GeminiStructuredClient
from ml.genai.config import disable_external_tracing_env, resolve_genai_settings
from ml.genai.privacy import (
    PrivacyAuthorizationError,
    PrivacyPreparationError,
    prepare_text_for_external_genai,
)
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG
from ml.pii.masking import mask_sensitive_text
from ml.rag import (
    DocumentRAGIndexService,
    PageInput,
    PreparedRAGAnswerRequest,
    RAGQuestionAnsweringService,
    RAGSettings,
    RepositoryInputError,
    RetrievalService,
    StoredDocumentSummary,
    check_database_readiness,
    resolve_rag_settings,
)
from ml.rag.config import RAG_SUPPORTED_CATEGORIES
from ml.rag.database import DatabaseConfigurationError, DatabaseConnectionError

_logger = logging.getLogger("docusafe.api.rag")
_T = TypeVar("_T")
_DB_ERRORS = (PsycopgError, DatabaseConnectionError, DatabaseConfigurationError)

_SESSION_ID_RE = re.compile(r"^ragsess_[A-Za-z0-9_-]{8,64}$")
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,96}$")
_PREP_ID_RE = re.compile(r"^ragqa_[A-Za-z0-9_-]{8,80}$")

_SESSION_POLICY_NOTE = (
    "Local-development ephemeral session protection only (server-generated owner_id + SHA-256 token digest); "
    "NOT production multi-user authentication. Orphaned dev_owner documents are purged on session expiry or shutdown."
)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class _PreparationRecord:
    """Server-side preparation entry enforcing single-use and concurrency locks."""

    prepared: PreparedRAGAnswerRequest
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    in_flight: bool = False
    consumed: bool = False
    cancelled: bool = False


@dataclass
class _RAGSessionRecord:
    """Bounded local-dev or authenticated session binding owner_id and preparation records."""

    session_id: str
    owner_id: str
    token_sha256: str
    created_at_monotonic: float
    expires_at_monotonic: float
    persistent_owner: bool = False
    preparations: OrderedDict[str, _PreparationRecord] = field(default_factory=OrderedDict)


async def _await_rag_worker_release(
    worker_task: asyncio.Task[Any],
    semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None,
) -> None:
    current = asyncio.current_task()
    try:
        try:
            await asyncio.shield(worker_task)
        except BaseException:
            pass
    finally:
        semaphore.release()
        if active_workers is not None and current is not None:
            active_workers.discard(current)


async def run_rag_bounded(
    fn: Callable[[], _T],
    *,
    settings: Settings,
    rag_semaphore: asyncio.Semaphore,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> _T:
    """Execute CPU embedding / PostgreSQL / RAG Q&A off the FastAPI event loop with bounded concurrency."""
    try:
        await asyncio.wait_for(
            rag_semaphore.acquire(),
            timeout=settings.rag_acquire_timeout_seconds,
        )
    except TimeoutError as exc:
        raise CapacityExceededError(
            "Stage 4 RAG capacity is currently busy. Please retry shortly."
        ) from exc

    worker_task: asyncio.Task[_T] = asyncio.create_task(asyncio.to_thread(fn))
    sem_released = False
    try:
        return await asyncio.wait_for(
            asyncio.shield(worker_task),
            timeout=float(settings.max_processing_seconds) + 15.0,
        )
    except TimeoutError as exc:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_rag_worker_release(worker_task, rag_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise ProcessingTimeoutError("Stage 4 RAG operation timed out.") from exc
    except asyncio.CancelledError:
        if not worker_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
            except BaseException:
                pass
        if not worker_task.done():
            sem_released = True
            reaper = asyncio.create_task(
                _await_rag_worker_release(worker_task, rag_semaphore, active_workers)
            )
            if active_workers is not None:
                active_workers.add(reaper)
        raise
    finally:
        if not sem_released:
            rag_semaphore.release()
        if settings.gc_after_heavy_inference or settings.lazy_model_loading:
            gc.collect()


def parse_rag_document_form(form_fields: Mapping[str, str]) -> str | None:
    """Validate optional multipart document_category override for POST /api/v1/rag/documents."""
    raw_cat = form_fields.get("document_category")
    if raw_cat is None or not raw_cat.strip():
        return None
    cand = raw_cat.strip()
    if cand not in RAG_SUPPORTED_CATEGORIES:
        raise InvalidDocumentError(
            "INVALID_DOCUMENT_CATEGORY",
            f"Unsupported document_category {cand!r}; expected one of {sorted(RAG_SUPPORTED_CATEGORIES)}.",
        )
    return cand


def _to_doc_summary_schema(doc: StoredDocumentSummary) -> RAGDocumentSummarySchema:
    return RAGDocumentSummarySchema(
        document_id=doc.document_id,
        owner_id=doc.owner_id,
        document_name=doc.document_name,
        document_category=doc.document_category,
        content_hash=doc.content_hash,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at.isoformat(),
    )


class RAGAPIService:
    """FastAPI adapter coordinating protected local-dev sessions and privacy-gated Stage 4 RAG."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_service: ModelService,
        pii_service: PIIService,
        auth_service: Any | None = None,
        rag_settings_override: RAGSettings | None = None,
        genai_client_override: GeminiStructuredClient | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings
        self.model_service = model_service
        self.pii_service = pii_service
        self.auth_service = auth_service
        self._rag_settings_override = rag_settings_override
        self._genai_client_override = genai_client_override
        self._sessions: OrderedDict[str, _RAGSessionRecord] = OrderedDict()
        self._indexer: DocumentRAGIndexService | None = None
        self._retriever: RetrievalService | None = None
        self._qa_service: RAGQuestionAnsweringService | None = None
        self._cached_rag_key: tuple[Any, ...] | None = None
        self._session_invalidated_callbacks: list[Callable[[str, str], None]] = []
        self.startup_error: str | None = None

    def register_session_invalidation_callback(
        self,
        callback: Callable[[str, str], None],
    ) -> None:
        """Register callback invoked as callback(session_id, owner_id) when a dev session expires or is evicted."""
        self._session_invalidated_callbacks.append(callback)

    def _notify_session_invalidated(self, session_id: str, owner_id: str) -> None:
        for cb in list(self._session_invalidated_callbacks):
            try:
                cb(session_id, owner_id)
            except Exception:
                pass

    def _effective_rag_settings(self) -> RAGSettings:
        return self._rag_settings_override or resolve_rag_settings()

    def _effective_genai_client(self) -> GeminiStructuredClient:
        if self._genai_client_override is not None:
            return self._genai_client_override
        return GeminiStructuredClient(resolve_genai_settings())

    def _ensure_rag_stack(self, rag_cfg: RAGSettings) -> tuple[
        DocumentRAGIndexService,
        RetrievalService,
        RAGQuestionAnsweringService,
    ]:
        dsn_val = rag_cfg.database_url.get_secret_value() if rag_cfg.database_url is not None else ""
        key = (
            dsn_val,
            rag_cfg.db_schema,
            rag_cfg.embedding_model_name,
            rag_cfg.embedding_model_revision,
            rag_cfg.chunk_size,
            rag_cfg.chunk_overlap,
            rag_cfg.retrieval_min_score,
            rag_cfg.retrieval_max_context_chars,
            rag_cfg.qa_auth_ttl_seconds,
        )
        if (
            self._indexer is None
            or self._retriever is None
            or self._qa_service is None
            or self._cached_rag_key != key
        ):
            idx = DocumentRAGIndexService(settings=rag_cfg, schema_name=rag_cfg.db_schema)
            ret = RetrievalService(
                settings=rag_cfg,
                embedder=idx.embedder,
                repository=idx.repository,
            )
            qa = RAGQuestionAnsweringService(
                settings=rag_cfg,
                retrieval_service=ret,
                genai_client=self._effective_genai_client(),
            )
            self._indexer = idx
            self._retriever = ret
            self._qa_service = qa
            self._cached_rag_key = key
        else:
            # Always refresh runtime Gemini settings dynamically without rebuilding embeddings/DB
            self._qa_service._genai_client = self._effective_genai_client()
        return self._indexer, self._retriever, self._qa_service

    def warm_startup_if_enabled(self) -> None:
        """Preload or verify embedding model during startup only if RAG_ENABLED=true."""
        rag_cfg = self._effective_rag_settings()
        if not rag_cfg.rag_enabled:
            return
        try:
            idx, _, _ = self._ensure_rag_stack(rag_cfg)
            if self.settings.lazy_model_loading:
                embed_dir = rag_cfg.resolved_embedding_model_dir().resolve()
                if not has_embedding_artifacts(embed_dir):
                    raise FileNotFoundError(f"Missing embedding artifacts in {embed_dir}")
            else:
                idx.embedder.get_model_bundle()
            self.startup_error = None
        except Exception as exc:
            self.startup_error = f"{type(exc).__name__}: RAG initialization deferred."
            _logger.warning("RAG startup warmup failed cleanly without blocking Stage 1-3: %s", type(exc).__name__)

    def _require_rag_enabled(self) -> tuple[
        RAGSettings,
        DocumentRAGIndexService,
        RetrievalService,
        RAGQuestionAnsweringService,
    ]:
        rag_cfg = self._effective_rag_settings()
        if not rag_cfg.rag_enabled:
            raise APIError(
                503,
                "RAG_DISABLED",
                "Stage 4 RAG service is disabled by default (RAG_ENABLED=false).",
            )
        idx, ret, qa = self._ensure_rag_stack(rag_cfg)
        return rag_cfg, idx, ret, qa

    def _best_effort_purge_owner(self, owner_id: str) -> None:
        """Delete orphaned temporary dev_owner_* documents from PostgreSQL on expiry/eviction/shutdown."""
        if not str(owner_id).startswith("dev_owner_"):
            return
        try:
            rag_cfg = self._effective_rag_settings()
            if rag_cfg.database_url is None:
                return
            idx, _, _ = self._ensure_rag_stack(rag_cfg)
            deleted = 0
            while True:
                batch = idx.list_documents(owner_id=owner_id, limit=100)
                if not batch:
                    break
                removed_in_batch = 0
                for doc in batch:
                    if idx.delete_document(owner_id=owner_id, document_id=doc.document_id):
                        deleted += 1
                        removed_in_batch += 1
                if removed_in_batch == 0:
                    break
            if deleted > 0:
                _logger.info("Purged %d orphaned RAG document(s) for expired dev session owner=%s", deleted, owner_id)
        except Exception as exc:
            # Never crash session handling or shutdown if PostgreSQL is already stopped
            _logger.debug("Skipped owner RAG cleanup for owner=%s (%s)", owner_id, type(exc).__name__)

    def _prune_sessions(self, *, purge_db: bool = True) -> None:
        now = time.monotonic()
        expired_ids = [sid for sid, rec in self._sessions.items() if rec.expires_at_monotonic <= now]
        for sid in expired_ids:
            rec = self._sessions.pop(sid, None)
            if rec is not None:
                self._notify_session_invalidated(sid, rec.owner_id)
                if purge_db and not rec.persistent_owner:
                    self._best_effort_purge_owner(rec.owner_id)

        for rec in self._sessions.values():
            expired_preps = [
                pid
                for pid, prec in rec.preparations.items()
                if (not prec.in_flight) and prec.prepared.expires_at_monotonic <= now
            ]
            for pid in expired_preps:
                rec.preparations.pop(pid, None)

    def _authorize_session(
        self,
        session_id: str | None,
        session_token: str | None,
    ) -> _RAGSessionRecord:
        self._prune_sessions(purge_db=True)
        if not session_id or not session_id.strip() or not session_token or not session_token.strip():
            raise APIError(
                401,
                "MISSING_RAG_SESSION_HEADERS",
                "Both X-RAG-Session-ID and X-RAG-Session-Token headers are required.",
            )
        sid = session_id.strip()
        if not _SESSION_ID_RE.match(sid):
            raise InvalidDocumentError("INVALID_RAG_SESSION_ID", "Invalid X-RAG-Session-ID format.")

        rec = self._sessions.get(sid)
        if rec is None:
            raise APIError(404, "RAG_SESSION_NOT_FOUND", "RAG session not found or already expired.")
        if not hmac.compare_digest(_hash_token(session_token.strip()), rec.token_sha256):
            raise APIError(403, "INVALID_RAG_SESSION_TOKEN", "Invalid X-RAG-Session-Token.")
        return rec

    def _authorize_actor(
        self,
        *,
        auth_session: Any | None,
        session_id: str | None,
        session_token: str | None,
    ) -> _RAGSessionRecord:
        """Resolve persistent Bearer session or legacy local-dev session when explicitly enabled."""
        if auth_session is not None:
            self._prune_sessions(purge_db=True)
            sid = str(auth_session.session_id)
            rec = self._sessions.get(sid)
            now = time.monotonic()
            if rec is None:
                while len(self._sessions) >= self.settings.max_rag_sessions:
                    evicted_sid, evicted = self._sessions.popitem(last=False)
                    self._notify_session_invalidated(evicted_sid, evicted.owner_id)
                    if not evicted.persistent_owner:
                        self._best_effort_purge_owner(evicted.owner_id)
                rec = _RAGSessionRecord(
                    session_id=sid,
                    owner_id=str(auth_session.user_id),
                    token_sha256="auth_managed",
                    created_at_monotonic=now,
                    expires_at_monotonic=now + float(self.settings.auth_session_ttl_seconds),
                    persistent_owner=True,
                )
                self._sessions[sid] = rec
            return rec

        if not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                401,
                "AUTHENTICATION_REQUIRED",
                "Authentication is required. Sign in and pass Authorization: Bearer <token>.",
            )
        return self._authorize_session(session_id, session_token)

    def invalidate_auth_session(self, session_id: str, _user_id: str) -> None:
        """Clean transient RAG QA preparations on logout/revocation while preserving persistent documents."""
        rec = self._sessions.pop(session_id, None)
        if rec is None:
            return
        qa = self._qa_service
        for pid, prec in list(rec.preparations.items()):
            prec.cancelled = True
            if qa is not None:
                qa._invalidate_preparation(pid)
        rec.preparations.clear()

    def get_readiness_status(self) -> tuple[int, RAGReadyResponse]:
        """Return sanitized RAG + embedding + PostgreSQL + GenAI readiness without exposing secrets."""
        self._prune_sessions(purge_db=False)
        rag_cfg = self._effective_rag_settings()
        genai_client = self._effective_genai_client()
        genai_san = genai_client.settings.sanitized_summary()

        embed_ready = False
        try:
            idx, _, _ = self._ensure_rag_stack(rag_cfg)
            if self.settings.lazy_model_loading and not idx.embedder.is_loaded():
                embed_dir = rag_cfg.resolved_embedding_model_dir().resolve()
                embed_ready = has_embedding_artifacts(embed_dir) or (
                    not rag_cfg.embedding_local_files_only
                )
            else:
                bundle = idx.embedder.get_model_bundle()
                embed_ready = bundle.embedding_dimensions == rag_cfg.embedding_dimensions
        except Exception as exc:
            self.startup_error = f"Embedding check failed ({type(exc).__name__})."
            embed_ready = False

        try:
            db_status = check_database_readiness(settings=rag_cfg, schema_name=rag_cfg.db_schema)
        except Exception as exc:
            db_status = None
            db_err = f"Database check failed ({type(exc).__name__})."
        else:
            db_err = db_status.reason

        db_ready = bool(db_status is not None and db_status.ready)
        db_configured = bool(db_status.configured) if db_status is not None else (rag_cfg.database_url is not None)

        reason: str | None = None
        if not rag_cfg.rag_enabled:
            api_status = "disabled"
            http_code = 200
            reason = (
                "RAG_ENABLED is false; local embedding/database diagnostics reported cleanly "
                "while RAG routes remain disabled."
            )
        elif embed_ready and db_ready:
            api_status = "ready"
            http_code = 200
            if not genai_san["genai_enabled"]:
                reason = "RAG search/indexing ready; GENAI_ENABLED is false so Q&A generation stays disabled."
            elif not genai_san["api_key_configured"]:
                reason = "RAG search/indexing ready; GOOGLE_API_KEY missing for live Gemini Q&A."
        else:
            api_status = "degraded"
            http_code = 503
            reason = (
                "Embedding model unavailable."
                if not embed_ready
                else (db_err or "PostgreSQL + pgvector readiness check failed.")
            )

        payload = RAGReadyResponse(
            status=api_status,  # type: ignore[arg-type]
            rag_enabled=bool(rag_cfg.rag_enabled),
            embedding_model_ready=embed_ready,
            embedding_model=rag_cfg.embedding_model_name,
            embedding_revision=rag_cfg.embedding_model_revision,
            embedding_dimensions=rag_cfg.embedding_dimensions,
            database_ready=db_ready,
            database_configured=db_configured,
            pgvector_installed=bool(db_status.pgvector_installed) if db_status else False,
            pgvector_version=db_status.pgvector_version if db_status else None,
            schema_ready=bool(db_status.schema_ready) if db_status else False,
            genai_enabled=bool(genai_san["genai_enabled"]),
            api_key_configured=bool(genai_san["api_key_configured"]),
            configured_gemini_model=str(genai_san["gemini_model"]),
            active_sessions=len(self._sessions),
            max_sessions=self.settings.max_rag_sessions,
            session_ttl_seconds=self.settings.rag_session_ttl_seconds,
            max_preparations_per_session=self.settings.max_rag_preparations_per_session,
            reason=reason,
        )
        return http_code, payload

    def create_shared_session(
        self,
        *,
        ttl_seconds: float | None,
        api_request_id: str,
        require_rag_enabled: bool = True,
    ) -> RAGSessionCreateResponse:
        """Issue a shared local-dev session bound to server-generated owner_id and SHA-256 digest."""
        if not self.settings.allow_legacy_dev_sessions:
            raise APIError(
                403,
                "LEGACY_DEV_SESSIONS_DISABLED",
                "Anonymous local-dev sessions are disabled (ALLOW_LEGACY_DEV_SESSIONS=false). Use POST /api/v1/auth/login.",
            )
        if require_rag_enabled:
            self._require_rag_enabled()
        self._prune_sessions(purge_db=True)

        while len(self._sessions) >= self.settings.max_rag_sessions:
            evicted_sid, evicted = self._sessions.popitem(last=False)
            self._notify_session_invalidated(evicted_sid, evicted.owner_id)
            if not evicted.persistent_owner:
                self._best_effort_purge_owner(evicted.owner_id)

        ttl = (
            float(ttl_seconds)
            if ttl_seconds is not None
            else float(self.settings.rag_session_ttl_seconds)
        )
        now = time.monotonic()
        session_id = f"ragsess_{secrets.token_urlsafe(12)}"
        owner_id = f"dev_owner_{secrets.token_hex(12)}"
        raw_token = secrets.token_urlsafe(32)

        self._sessions[session_id] = _RAGSessionRecord(
            session_id=session_id,
            owner_id=owner_id,
            token_sha256=_hash_token(raw_token),
            created_at_monotonic=now,
            expires_at_monotonic=now + ttl,
        )
        _logger.info(
            "Created dev session request_id=%s session_id=%s owner_id=%s ttl=%.1f",
            api_request_id,
            session_id,
            owner_id,
            ttl,
        )
        return RAGSessionCreateResponse(
            request_id=api_request_id,
            session_id=session_id,
            owner_id=owner_id,
            session_access_token=raw_token,
            expires_in_seconds=ttl,
            session_policy_note=_SESSION_POLICY_NOTE,
        )

    def authorize_shared_session(
        self,
        session_id: str | None,
        session_token: str | None,
    ) -> tuple[str, str, float]:
        """Verify shared local-dev session headers and return (session_id, owner_id, remaining_ttl)."""
        rec = self._authorize_session(session_id, session_token)
        remaining = max(0.0, rec.expires_at_monotonic - time.monotonic())
        return rec.session_id, rec.owner_id, remaining

    def active_session_count(self, *, purge_db: bool = False) -> int:
        """Prune expired sessions and return active shared local-dev session count."""
        self._prune_sessions(purge_db=purge_db)
        return len(self._sessions)

    def create_session(
        self,
        *,
        body: RAGSessionCreateRequest | None,
        api_request_id: str,
    ) -> RAGSessionCreateResponse:
        """Create a bounded local-dev session with server-generated owner_id and SHA-256 token digest."""
        return self.create_shared_session(
            ttl_seconds=(body.ttl_seconds if body is not None else None),
            api_request_id=api_request_id,
            require_rag_enabled=True,
        )

    async def upload_and_index_document(
        self,
        *,
        upload: UploadFile,
        form_fields: Mapping[str, str],
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        ocr_semaphore: asyncio.Semaphore,
        pii_semaphore: asyncio.Semaphore,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGDocumentIndexResponse:
        """Extract upload, classify via Stage 1, mask via Stage 2, chunk, embed, and persist in pgvector."""
        t0 = time.perf_counter()
        _, idx, _, _ = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        override_cat = parse_rag_document_form(form_fields)

        bundle = _require_verified_bundle(self.model_service)
        _require_ready_pii_service(self.pii_service)
        pii_bundle = self.pii_service.bundle
        assert pii_bundle is not None

        extracted, _ = await stream_and_extract_upload(
            upload, self.settings, ocr_semaphore, active_workers=active_workers
        )
        if not extracted.raw_text.strip():
            raise InvalidDocumentError(
                "EMPTY_DOCUMENT_TEXT",
                "No readable text could be extracted from the uploaded document.",
            )

        # Stage 1 V2 classification on cleaned text
        cls_raw = _predict_with_active_bundle(bundle, extracted.cleaned_text)
        fam = cls_raw.get("document_familiarity")
        accepted = bool(cls_raw["accepted"])
        manual_review = bool(cls_raw["manual_review_recommended"])
        cand_known = cls_raw.get("candidate_known_class")
        conf_val = cls_raw.get("estimated_confidence")
        margin_val = cls_raw.get("probability_margin")
        cls_summary = DocumentClassificationSummary(
            predicted_label=str(cls_raw["final_label"]),
            candidate_known_class=cand_known,
            confidence=float(conf_val) if (cand_known is not None and conf_val is not None) else None,
            probability_margin=(
                float(margin_val) if (cand_known is not None and margin_val is not None) else None
            ),
            document_familiarity=(
                DocumentFamiliaritySchema(**fam)
                if (fam is not None and cand_known is not None)
                else None
            ),
            accepted=accepted,
            rejection_reasons=list(cls_raw.get("rejection_reasons", [])),
            manual_review_recommended=manual_review,
            review_status=_resolve_review_status(accepted, manual_review),
            model_version=str(cls_raw.get("model_version", self.settings.expected_active_version)),
            structural_conflict_detected=bool(cls_raw.get("structural_conflict_detected", False)),
            conflicting_evidence=list(cls_raw.get("conflicting_evidence") or []),
            structural_advisory_note=cls_raw.get("structural_advisory_note"),
            structural_assessment=cls_raw.get("structural_assessment"),
        )
        eff_cat = override_cat or (
            cls_summary.predicted_label if cls_summary.accepted else UNKNOWN_CLASS
        )
        if eff_cat not in DOCUMENT_CLASSES:
            eff_cat = UNKNOWN_CLASS

        # Step 1 (under PII semaphore): Stage 2 hybrid masking + page-aware chunking
        doc_id = f"rag_{secrets.token_hex(12)}"

        def _mask_and_chunk() -> tuple[Any, int]:
            # Mask text cleanly & preserve page boundaries when available
            if extracted.raw_page_texts and any(p.strip() for p in extracted.raw_page_texts):
                masked_pages: list[PageInput] = []
                total_masked = 0
                warnings_acc: list[str] = []
                for pno, page_txt in enumerate(extracted.raw_page_texts, start=1):
                    if not page_txt.strip():
                        continue
                    mres = mask_sensitive_text(
                        page_txt,
                        model=pii_bundle.model,
                        tokenizer=pii_bundle.tokenizer,
                        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
                    )
                    total_masked += int(mres.get("total_masked_entities", 0))
                    masked_pages.append(PageInput(page_number=pno, text=str(mres["masked_text"])))
                embed_bundle = idx.embedder.get_model_bundle()
                chunk_res = idx.chunker.chunk_masked_document(
                    pages=masked_pages,
                    document_id=doc_id,
                    document_category=eff_cat,
                    max_chunk_tokens=embed_bundle.max_seq_length,
                    token_counter=idx.embedder.count_tokens,
                    extra_privacy_warnings=warnings_acc,
                )
                return chunk_res, total_masked

            mres_full = mask_sensitive_text(
                extracted.raw_text,
                model=pii_bundle.model,
                tokenizer=pii_bundle.tokenizer,
                hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
            )
            embed_bundle = idx.embedder.get_model_bundle()
            chunk_res = idx.chunker.chunk_masked_document(
                masked_text=str(mres_full["masked_text"]),
                document_id=doc_id,
                document_category=eff_cat,
                max_chunk_tokens=embed_bundle.max_seq_length,
                token_counter=idx.embedder.count_tokens,
            )
            return chunk_res, int(mres_full.get("total_masked_entities", 0))

        try:
            chunk_res, total_masked = await run_pii_bounded(
                _mask_and_chunk,
                settings=self.settings,
                pii_semaphore=pii_semaphore,
                active_workers=active_workers,
            )
        except Exception as exc:
            if isinstance(exc, APIError):
                raise
            raise InvalidDocumentError(
                "RAG_CHUNKING_FAILED",
                f"Document masking or chunking failed: {exc}",
            ) from exc

        # Step 2 (under RAG semaphore): MiniLM embeddings + transactional pgvector storage
        try:
            idx_res = await run_rag_bounded(
                lambda: idx.index_prepared_document(
                    owner_id=session.owner_id,
                    document_name=extracted.filename,
                    document_category=eff_cat,
                    document_id=doc_id,
                    precomputed_chunks=chunk_res,
                ),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except (*_DB_ERRORS, RepositoryInputError) as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store unavailable or rejected indexing transaction.",
            ) from exc

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if self.auth_service is not None:
            self.auth_service.record_document_history(
                owner_id=session.owner_id,
                document_id=idx_res.document.document_id,
                document_name=idx_res.document.document_name,
                operation_type="rag_index",
                document_category=idx_res.document.document_category,
                processing_status=("duplicate" if idx_res.is_duplicate else "indexed"),
                pii_entities_masked=total_masked,
                chunk_count=idx_res.document.chunk_count,
            )
        _logger.info(
            "Indexed RAG document request_id=%s owner=%s doc_id=%s dup=%s chunks=%d ms=%.2f",
            api_request_id,
            session.owner_id,
            idx_res.document.document_id,
            idx_res.is_duplicate,
            idx_res.document.chunk_count,
            total_ms,
        )
        return RAGDocumentIndexResponse(
            request_id=api_request_id,
            document=_to_doc_summary_schema(idx_res.document),
            is_duplicate=idx_res.is_duplicate,
            classification=cls_summary,
            embedding_model=idx_res.model_info.model_name,
            embedding_dimensions=idx_res.model_info.embedding_dimensions,
            pii_entities_masked=total_masked,
            privacy_warnings=list(idx_res.privacy_warnings),
            processing_time_ms=total_ms,
            extraction_quality_flags=list(extracted.extraction_quality_flags),
            ocr_quality_report=extracted.ocr_quality_report,
        )

    async def list_documents(
        self,
        *,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGDocumentListResponse:
        _, idx, _, _ = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        try:
            docs = await run_rag_bounded(
                lambda: idx.list_documents(owner_id=session.owner_id),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except _DB_ERRORS as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store is currently unavailable.",
            ) from exc
        return RAGDocumentListResponse(
            request_id=api_request_id,
            owner_id=session.owner_id,
            total_documents=len(docs),
            documents=[_to_doc_summary_schema(d) for d in docs],
        )

    async def get_document(
        self,
        *,
        document_id: str,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGDocumentDetailResponse:
        _, idx, _, _ = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        if not _DOC_ID_RE.match(document_id):
            raise InvalidDocumentError("INVALID_DOCUMENT_ID", "Invalid document_id format.")
        try:
            doc = await run_rag_bounded(
                lambda: idx.repository.get_document(owner_id=session.owner_id, document_id=document_id),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except _DB_ERRORS as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store is currently unavailable.",
            ) from exc
        if doc is None:
            raise APIError(
                404,
                "RAG_DOCUMENT_NOT_FOUND",
                "Document not found in the authorized owner scope.",
            )
        return RAGDocumentDetailResponse(
            request_id=api_request_id,
            document=_to_doc_summary_schema(doc),
        )

    async def delete_document(
        self,
        *,
        document_id: str,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGDocumentDeleteResponse:
        _, idx, _, qa = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        if not _DOC_ID_RE.match(document_id):
            raise InvalidDocumentError("INVALID_DOCUMENT_ID", "Invalid document_id format.")
        try:
            existing_doc = await run_rag_bounded(
                lambda: idx.repository.get_document(owner_id=session.owner_id, document_id=document_id),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
            deleted = await run_rag_bounded(
                lambda: idx.delete_document(owner_id=session.owner_id, document_id=document_id),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except _DB_ERRORS as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store is currently unavailable.",
            ) from exc
        if not deleted:
            raise APIError(
                404,
                "RAG_DOCUMENT_NOT_FOUND",
                "Document not found in the authorized owner scope.",
            )

        if self.auth_service is not None and existing_doc is not None:
            self.auth_service.record_document_history(
                owner_id=session.owner_id,
                document_id=None,
                document_name=existing_doc.document_name,
                operation_type="document_delete",
                document_category=existing_doc.document_category,
                processing_status="deleted",
                chunk_count=existing_doc.chunk_count,
            )

        invalidated_cnt = 0
        for pid, prec in list(session.preparations.items()):
            if document_id in prec.prepared.document_ids and not prec.consumed:
                prec.cancelled = True
                qa._invalidate_preparation(pid)
                invalidated_cnt += 1

        _logger.info(
            "Deleted RAG document request_id=%s owner=%s doc_id=%s invalidated_preps=%d",
            api_request_id,
            session.owner_id,
            document_id,
            invalidated_cnt,
        )
        return RAGDocumentDeleteResponse(
            request_id=api_request_id,
            document_id=document_id,
            deleted=True,
            pending_preparations_invalidated=invalidated_cnt,
            message="Document, associated chunks, and 384-D embeddings were deleted cleanly.",
        )

    async def search_documents(
        self,
        *,
        body: RAGSearchRequest,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGSearchResponse:
        _, _, ret, _ = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        try:
            res = await run_rag_bounded(
                lambda: ret.retrieve(
                    owner_id=session.owner_id,
                    query=body.query,
                    top_k=body.top_k,
                    min_score=body.min_score,
                    max_context_chars=body.max_context_chars,
                    document_id=body.document_id,
                    document_category=body.document_category,
                ),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except RepositoryInputError as exc:
            raise InvalidDocumentError("INVALID_SEARCH_QUERY", str(exc)) from exc
        except _DB_ERRORS as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store is currently unavailable.",
            ) from exc

        return RAGSearchResponse(
            request_id=api_request_id,
            query_sha256=res.query_sha256,
            total_matches=len(res.chunks),
            has_sufficient_evidence=res.has_sufficient_evidence,
            matches=[
                RAGSearchMatchSchema(
                    chunk_id=m.chunk_id,
                    document_id=m.document_id,
                    document_name=m.document_name,
                    document_category=m.document_category,
                    chunk_index=m.chunk_index,
                    chunk_text=m.chunk_text,
                    similarity_score=m.similarity_score,
                    page_number=m.page_number,
                    char_start=m.char_start,
                    char_end=m.char_end,
                    offset_scope=m.offset_scope,
                )
                for m in res.chunks
            ],
            retrieval_statistics=res.statistics.model_dump(),
            privacy_warnings=list(res.privacy_warnings),
        )

    async def prepare_qa(
        self,
        *,
        body: RAGQAPrepareRequest,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        pii_semaphore: asyncio.Semaphore,
        rag_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGQAPrepareResponse:
        _, _, _, qa = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        _require_ready_pii_service(self.pii_service)
        pii_bundle = self.pii_service.bundle
        assert pii_bundle is not None

        # Bound per-session pending/historical preparations
        while len(session.preparations) >= self.settings.max_rag_preparations_per_session:
            old_pid, _ = session.preparations.popitem(last=False)
            qa._invalidate_preparation(old_pid)

        # 1. Stage 2 PII mask the question text cleanly under PII semaphore
        try:
            q_prep = await run_pii_bounded(
                lambda: prepare_text_for_external_genai(
                    body.question.strip(),
                    model=pii_bundle.model,
                    tokenizer=pii_bundle.tokenizer,
                    caller_redactions=tuple(body.caller_redactions),
                ),
                settings=self.settings,
                pii_semaphore=pii_semaphore,
                active_workers=active_workers,
            )
        except PrivacyPreparationError as exc:
            raise APIError(422, "PRIVACY_PREPARATION_FAILED", str(exc)) from exc

        # 2. Local retrieval + context packaging + payload hash under RAG semaphore
        try:
            prepared = await run_rag_bounded(
                lambda: qa.prepare_qa_request(
                    owner_id=session.owner_id,
                    question=body.question,
                    top_k=body.top_k,
                    min_score=body.min_score,
                    max_context_chars=body.max_context_chars,
                    document_id=body.document_id,
                    document_category=body.document_category,
                    caller_redactions=tuple(body.caller_redactions),
                    skip_stage2_model=True,
                    pre_sanitized_question=q_prep,
                ),
                settings=self.settings,
                rag_semaphore=rag_semaphore,
                active_workers=active_workers,
            )
        except (RepositoryInputError, ValueError) as exc:
            raise InvalidDocumentError("INVALID_QA_PREPARE_REQUEST", str(exc)) from exc
        except _DB_ERRORS as exc:
            raise APIError(
                503,
                "RAG_DATABASE_UNAVAILABLE",
                "PostgreSQL vector store is currently unavailable.",
            ) from exc

        session.preparations[prepared.preparation_id] = _PreparationRecord(prepared=prepared)
        expires_in = max(0.0, round(prepared.expires_at_monotonic - time.monotonic(), 2))
        return RAGQAPrepareResponse(
            request_id=api_request_id,
            preparation_id=prepared.preparation_id,
            owner_id=prepared.owner_id,
            sanitized_question=prepared.sanitized_question,
            sanitized_context=prepared.sanitized_context,
            proposed_outbound_payload=prepared.proposed_outbound_payload,
            payload_sha256=prepared.payload_sha256,
            question_sha256=prepared.question_sha256,
            context_sha256=prepared.context_sha256,
            document_ids=list(prepared.document_ids),
            has_sufficient_evidence=prepared.has_sufficient_evidence,
            retrieval_statistics=prepared.retrieval_statistics.model_dump(),
            privacy_warnings=list(prepared.privacy_warnings),
            expires_in_seconds=expires_in,
        )

    def _resolve_session_preparation(
        self,
        *,
        session: _RAGSessionRecord,
        preparation_id: str,
    ) -> _PreparationRecord:
        if not _PREP_ID_RE.match(preparation_id):
            raise InvalidDocumentError("INVALID_PREPARATION_ID", "Invalid preparation_id format.")

        prec = session.preparations.get(preparation_id)
        if prec is None:
            # Explicit cross-owner rejection if preparation belongs to another active session
            for other_sid, other_sess in self._sessions.items():
                if other_sid != session.session_id and preparation_id in other_sess.preparations:
                    raise APIError(
                        403,
                        "RAG_CROSS_OWNER_ACCESS",
                        "Preparation belongs to a different owner session.",
                    )
            raise APIError(404, "RAG_PREPARATION_NOT_FOUND", "Question preparation not found.")

        if prec.cancelled:
            raise APIError(410, "RAG_PREPARATION_CANCELLED", "Question preparation was cancelled or invalidated.")
        if time.monotonic() > prec.prepared.expires_at_monotonic:
            session.preparations.pop(preparation_id, None)
            raise APIError(410, "RAG_PREPARATION_EXPIRED", "Question preparation has expired.")
        return prec

    async def authorize_qa(
        self,
        *,
        preparation_id: str,
        body: RAGQAAuthorizeRequest,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        genai_semaphore: asyncio.Semaphore,
        auth_session: Any | None = None,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RAGQAAuthorizeResponse:
        _, _, _, qa = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        prec = self._resolve_session_preparation(session=session, preparation_id=preparation_id)

        if prec.in_flight or prec.lock.locked():
            raise APIError(
                409,
                "RAG_PREPARATION_CONCURRENT",
                "Another authorization request for this preparation is already in progress.",
            )
        if prec.consumed:
            raise APIError(
                409,
                "RAG_PREPARATION_ALREADY_USED",
                "Authorization is single-use and this preparation has already been completed.",
            )

        async with prec.lock:
            if prec.in_flight:
                raise APIError(
                    409,
                    "RAG_PREPARATION_CONCURRENT",
                    "Another authorization request for this preparation is already in progress.",
                )
            if prec.consumed:
                raise APIError(
                    409,
                    "RAG_PREPARATION_ALREADY_USED",
                    "Authorization is single-use and this preparation has already been completed.",
                )

            prec = self._resolve_session_preparation(session=session, preparation_id=preparation_id)
            prep = prec.prepared

            if not hmac.compare_digest(body.expected_payload_sha256, prep.payload_sha256):
                raise APIError(
                    409,
                    "RAG_PAYLOAD_HASH_MISMATCH",
                    "expected_payload_sha256 does not match the prepared outbound payload SHA-256.",
                )

            if not body.approved:
                prec.consumed = True
                qa._invalidate_preparation(preparation_id)
                return RAGQAAuthorizeResponse(
                    request_id=api_request_id,
                    preparation_id=preparation_id,
                    question=prep.sanitized_question,
                    answer="Transmission rejected by reviewer; no external Gemini API request was issued.",
                    answer_status="rejected",
                    citations=[],
                    rejected_citations_count=0,
                    retrieval_statistics=prep.retrieval_statistics.model_dump(),
                    retrieval_time_ms=prep.retrieval_statistics.retrieval_time_ms,
                    generation_time_ms=0.0,
                    total_processing_time_ms=prep.retrieval_statistics.retrieval_time_ms,
                    privacy_authorization_status="rejected_by_reviewer",
                    authorization_sha256=None,
                    model_version=None,
                    warnings=list(prep.privacy_warnings),
                    citation_validation_disclaimer=(
                        "Citation validation verifies that cited IDs and quotes exist in retrieved masked chunks; "
                        "it does not independently guarantee real-world factual truth."
                    ),
                )

            prec.in_flight = True
            try:
                try:
                    auth_token = await asyncio.to_thread(
                        lambda: qa.authorize_qa_request(prep, reviewer_confirmed=True)
                    )
                except PrivacyAuthorizationError as exc:
                    raise APIError(409, "RAG_AUTHORIZATION_INVALIDATED", str(exc)) from exc
                except _DB_ERRORS as exc:
                    raise APIError(
                        503,
                        "RAG_DATABASE_UNAVAILABLE",
                        "PostgreSQL vector store unavailable while verifying document integrity.",
                    ) from exc

                try:
                    if not prep.has_sufficient_evidence:
                        qa_resp = await asyncio.to_thread(
                            lambda: qa.answer_authorized_question(prep, authorization=auth_token)
                        )
                    else:
                        qa_resp = await run_genai_bounded(
                            lambda: qa.answer_authorized_question(prep, authorization=auth_token),
                            settings=self.settings,
                            genai_semaphore=genai_semaphore,
                            active_workers=active_workers,
                        )
                except PrivacyAuthorizationError as exc:
                    raise APIError(409, "RAG_AUTHORIZATION_INVALIDATED", str(exc)) from exc
                except _DB_ERRORS as exc:
                    raise APIError(
                        503,
                        "RAG_DATABASE_UNAVAILABLE",
                        "PostgreSQL vector store unavailable during authorized Q&A execution.",
                    ) from exc

                prec.consumed = True
            finally:
                prec.in_flight = False

            if self.auth_service is not None:
                doc_cat = (
                    prep.retrieved_chunks[0].document_category
                    if prep.retrieved_chunks
                    else UNKNOWN_CLASS
                )
                doc_label = (
                    prep.retrieved_chunks[0].document_name
                    if len(prep.document_ids) == 1 and prep.retrieved_chunks
                    else (f"RAG Q&A ({len(prep.document_ids)} docs)" if prep.document_ids else "RAG Q&A")
                )
                self.auth_service.record_document_history(
                    owner_id=session.owner_id,
                    document_id=(prep.document_ids[0] if len(prep.document_ids) == 1 else None),
                    document_name=doc_label,
                    operation_type="rag_qa",
                    document_category=doc_cat,
                    processing_status=qa_resp.answer_status,
                    chunk_count=len(prep.retrieved_chunks),
                )

            return RAGQAAuthorizeResponse(
                request_id=api_request_id,
                preparation_id=preparation_id,
                question=qa_resp.question,
                answer=qa_resp.answer,
                answer_status=qa_resp.answer_status,
                citations=[
                    RAGAnswerCitationSchema(**c.model_dump()) for c in qa_resp.citations
                ],
                rejected_citations_count=qa_resp.rejected_citations_count,
                retrieval_statistics=qa_resp.retrieval_statistics.model_dump(),
                retrieval_time_ms=qa_resp.retrieval_time_ms,
                generation_time_ms=qa_resp.generation_time_ms,
                total_processing_time_ms=qa_resp.total_processing_time_ms,
                privacy_authorization_status=qa_resp.privacy_authorization_status,
                authorization_sha256=qa_resp.authorization_sha256,
                model_version=qa_resp.model_version,
                warnings=list(qa_resp.warnings),
                citation_validation_disclaimer=qa_resp.citation_validation_disclaimer,
            )

    def cancel_qa_preparation(
        self,
        *,
        preparation_id: str,
        session_id: str | None,
        session_token: str | None,
        api_request_id: str,
        auth_session: Any | None = None,
    ) -> RAGQACancelResponse:
        _, _, _, qa = self._require_rag_enabled()
        session = self._authorize_actor(
            auth_session=auth_session, session_id=session_id, session_token=session_token
        )
        prec = self._resolve_session_preparation(session=session, preparation_id=preparation_id)
        if prec.in_flight or prec.lock.locked():
            raise APIError(
                409,
                "RAG_PREPARATION_CONCURRENT",
                "Cannot cancel a preparation while authorization is currently executing.",
            )
        prec.cancelled = True
        session.preparations.pop(preparation_id, None)
        qa._invalidate_preparation(preparation_id)
        return RAGQACancelResponse(
            request_id=api_request_id,
            preparation_id=preparation_id,
            cancelled=True,
            message="Pending RAG Q&A preparation cancelled and removed from server memory.",
        )

    def shutdown_cleanup(self) -> None:
        """Invalidate all local-dev sessions and perform best-effort purge of temporary owner rows."""
        sessions_snapshot = list(self._sessions.items())
        self._sessions.clear()
        for sid, rec in sessions_snapshot:
            self._notify_session_invalidated(sid, rec.owner_id)
        for _, rec in sessions_snapshot:
            if not rec.persistent_owner:
                self._best_effort_purge_owner(rec.owner_id)
