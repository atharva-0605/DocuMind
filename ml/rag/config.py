"""Stage 4, Phase 4.1 centralized configuration for RAG chunking & preparation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import DOCUMENT_CLASSES, MODELS_DIR, PROJECT_ROOT, UNKNOWN_CLASS
from ml.genai.config import disable_external_tracing_env

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_RAG_CHUNK_SIZE = 800
DEFAULT_RAG_CHUNK_OVERLAP = 150
DEFAULT_RAG_MIN_CHUNK_CHARS = 20
DEFAULT_RAG_MAX_CHUNKS_PER_DOC = 256
DEFAULT_RAG_MAX_CHARS = 100_000

DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_EMBEDDING_DIMENSIONS = 384
DEFAULT_EMBEDDING_MAX_SEQ_LENGTH = 256
DEFAULT_EMBEDDING_BATCH_SIZE = 8
DEFAULT_EMBEDDING_CPU_THREADS = 2
DEFAULT_EMBEDDING_MODEL_DIR: Path = MODELS_DIR / "embeddings" / "all-MiniLM-L6-v2"

DEFAULT_DB_SCHEMA = "public"
DEFAULT_DB_CONNECT_TIMEOUT = 5
DEFAULT_SEARCH_TOP_K = 5
DEFAULT_RETRIEVAL_MIN_SCORE = 0.30
DEFAULT_RETRIEVAL_MAX_CONTEXT_CHARS = 6000
DEFAULT_QA_AUTH_TTL_SECONDS = 900.0
_SAFE_DB_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_VALID_DB_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})

RAG_SUPPORTED_CATEGORIES: frozenset[str] = frozenset([*DOCUMENT_CLASSES, UNKNOWN_CLASS])


class RAGSettings(BaseSettings):
    """Environment-driven CPU-first configuration for Stage 4 RAG chunking."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    rag_enabled: bool = Field(default=False, validation_alias="RAG_ENABLED")
    chunk_size: int = Field(
        default=DEFAULT_RAG_CHUNK_SIZE,
        ge=100,
        le=8000,
        validation_alias="RAG_CHUNK_SIZE",
    )
    chunk_overlap: int = Field(
        default=DEFAULT_RAG_CHUNK_OVERLAP,
        ge=0,
        le=2000,
        validation_alias="RAG_CHUNK_OVERLAP",
    )
    min_chunk_chars: int = Field(
        default=DEFAULT_RAG_MIN_CHUNK_CHARS,
        ge=1,
        le=500,
        validation_alias="RAG_MIN_CHUNK_CHARS",
    )
    max_chunks_per_document: int = Field(
        default=DEFAULT_RAG_MAX_CHUNKS_PER_DOC,
        ge=1,
        le=2000,
        validation_alias="RAG_MAX_CHUNKS_PER_DOCUMENT",
    )
    max_chunking_chars: int = Field(
        default=DEFAULT_RAG_MAX_CHARS,
        ge=100,
        le=500_000,
        validation_alias="RAG_MAX_CHUNKING_CHARS",
    )
    preserve_page_boundaries: bool = Field(
        default=True,
        validation_alias="RAG_PRESERVE_PAGE_BOUNDARIES",
    )

    # Phase 4.2 local CPU embedding configuration
    embedding_model_name: str = Field(
        default=DEFAULT_EMBEDDING_MODEL_NAME,
        validation_alias="RAG_EMBEDDING_MODEL",
    )
    embedding_model_revision: str = Field(
        default=PINNED_EMBEDDING_MODEL_REVISION,
        validation_alias="RAG_EMBEDDING_REVISION",
    )
    embedding_model_dir: Path | None = Field(
        default=None,
        validation_alias="RAG_EMBEDDING_MODEL_DIR",
    )
    embedding_dimensions: int = Field(
        default=DEFAULT_EMBEDDING_DIMENSIONS,
        ge=64,
        le=4096,
        validation_alias="RAG_EMBEDDING_DIMENSIONS",
    )
    embedding_max_seq_length: int = Field(
        default=DEFAULT_EMBEDDING_MAX_SEQ_LENGTH,
        ge=32,
        le=2048,
        validation_alias="RAG_EMBEDDING_MAX_SEQ_LENGTH",
    )
    embedding_batch_size: int = Field(
        default=DEFAULT_EMBEDDING_BATCH_SIZE,
        ge=1,
        le=64,
        validation_alias="RAG_EMBEDDING_BATCH_SIZE",
    )
    embedding_cpu_threads: int = Field(
        default=DEFAULT_EMBEDDING_CPU_THREADS,
        ge=1,
        le=8,
        validation_alias="RAG_EMBEDDING_CPU_THREADS",
    )
    embedding_normalize: bool = Field(
        default=True,
        validation_alias="RAG_EMBEDDING_NORMALIZE",
    )
    embedding_local_files_only: bool = Field(
        default=True,
        validation_alias="RAG_EMBEDDING_LOCAL_FILES_ONLY",
    )
    embedding_auto_provision: bool = Field(
        default=False,
        validation_alias="RAG_EMBEDDING_AUTO_PROVISION",
    )

    # Phase 4.3 PostgreSQL + pgvector persistence settings (never log credentials!)
    database_url: SecretStr | None = Field(
        default=None,
        validation_alias="RAG_DATABASE_URL",
    )
    db_schema: str = Field(
        default=DEFAULT_DB_SCHEMA,
        validation_alias="RAG_DB_SCHEMA",
    )
    db_connect_timeout_seconds: int = Field(
        default=DEFAULT_DB_CONNECT_TIMEOUT,
        ge=1,
        le=120,
        validation_alias="RAG_DB_CONNECT_TIMEOUT",
    )
    db_sslmode: str | None = Field(
        default=None,
        validation_alias="RAG_DB_SSLMODE",
    )
    search_default_top_k: int = Field(
        default=DEFAULT_SEARCH_TOP_K,
        ge=1,
        le=50,
        validation_alias="RAG_SEARCH_DEFAULT_TOP_K",
    )

    # Phase 4.4 retrieval & grounded Q&A settings
    retrieval_min_score: float = Field(
        default=DEFAULT_RETRIEVAL_MIN_SCORE,
        ge=-1.0,
        le=1.0,
        validation_alias="RAG_RETRIEVAL_MIN_SCORE",
    )
    retrieval_max_context_chars: int = Field(
        default=DEFAULT_RETRIEVAL_MAX_CONTEXT_CHARS,
        ge=200,
        le=50_000,
        validation_alias="RAG_RETRIEVAL_MAX_CONTEXT_CHARS",
    )
    qa_auth_ttl_seconds: float = Field(
        default=DEFAULT_QA_AUTH_TTL_SECONDS,
        gt=1.0,
        le=3600.0,
        validation_alias="RAG_QA_AUTH_TTL_SECONDS",
    )

    @field_validator("database_url", mode="before")
    @classmethod
    def _empty_dsn_to_none(cls, v: Any) -> SecretStr | None:
        if v is None:
            return None
        if isinstance(v, SecretStr):
            return v if v.get_secret_value().strip() else None
        raw = str(v).strip()
        return SecretStr(raw) if raw else None

    @field_validator("db_schema", mode="before")
    @classmethod
    def _validate_schema_name(cls, v: Any) -> str:
        cand = str(v or DEFAULT_DB_SCHEMA).strip()
        if not _SAFE_DB_SCHEMA_RE.match(cand):
            raise ValueError(f"Invalid PostgreSQL schema identifier {cand!r}.")
        return cand

    @field_validator("db_sslmode", mode="before")
    @classmethod
    def _validate_db_sslmode(cls, v: Any) -> str | None:
        if v is None:
            return None
        cand = str(v).strip().lower()
        if not cand:
            return None
        if cand not in _VALID_DB_SSLMODES:
            raise ValueError(
                f"Unsupported RAG_DB_SSLMODE {cand!r}; expected one of {sorted(_VALID_DB_SSLMODES)}."
            )
        return cand

    @property
    def has_database_url(self) -> bool:
        return bool(self.database_url is not None and self.database_url.get_secret_value().strip())

    @field_validator("embedding_model_dir", mode="before")
    @classmethod
    def _empty_dir_to_none(cls, v: Any) -> Path | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return Path(v).expanduser().resolve()

    def resolved_embedding_model_dir(self) -> Path:
        """Return configured or default local embedding snapshot directory."""
        return self.embedding_model_dir if self.embedding_model_dir is not None else DEFAULT_EMBEDDING_MODEL_DIR

    @model_validator(mode="after")
    def _validate_overlap_lt_size(self) -> "RAGSettings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"RAG chunk_overlap ({self.chunk_overlap}) must be strictly smaller than chunk_size ({self.chunk_size})."
            )
        return self

    def sanitized_summary(self) -> dict[str, object]:
        """Return safe runtime configuration snapshot without credentials or document data."""
        disable_external_tracing_env()
        return {
            "rag_enabled": bool(self.rag_enabled),
            "chunk_size": int(self.chunk_size),
            "chunk_overlap": int(self.chunk_overlap),
            "min_chunk_chars": int(self.min_chunk_chars),
            "max_chunks_per_document": int(self.max_chunks_per_document),
            "max_chunking_chars": int(self.max_chunking_chars),
            "preserve_page_boundaries": bool(self.preserve_page_boundaries),
            "embedding_model_name": self.embedding_model_name,
            "embedding_model_revision": self.embedding_model_revision,
            "embedding_dimensions": int(self.embedding_dimensions),
            "embedding_max_seq_length": int(self.embedding_max_seq_length),
            "embedding_batch_size": int(self.embedding_batch_size),
            "embedding_cpu_threads": int(self.embedding_cpu_threads),
            "embedding_normalize": bool(self.embedding_normalize),
            "embedding_local_files_only": bool(self.embedding_local_files_only),
            "embedding_auto_provision": bool(self.embedding_auto_provision),
            "database_configured": self.has_database_url,
            "db_schema": self.db_schema,
            "db_connect_timeout_seconds": int(self.db_connect_timeout_seconds),
            "db_sslmode": self.db_sslmode,
            "search_default_top_k": int(self.search_default_top_k),
            "retrieval_min_score": float(self.retrieval_min_score),
            "retrieval_max_context_chars": int(self.retrieval_max_context_chars),
            "qa_auth_ttl_seconds": float(self.qa_auth_ttl_seconds),
            "supported_categories": sorted(RAG_SUPPORTED_CATEGORIES),
            "tracing_disabled": True,
        }


def resolve_rag_settings() -> RAGSettings:
    """Resolve current RAGSettings from environment and optional local .env."""
    disable_external_tracing_env()
    return RAGSettings()
