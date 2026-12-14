"""Application settings and operational limits for DocuMind local API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import PROJECT_ROOT, resolve_models_dir, resolve_tesseract_cmd
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256


class Settings(BaseSettings):
    """Configurable local FastAPI server, upload, OCR, PII, and security settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "DocuMind — Intelligent Document Management & Privacy Protection"
    app_version: str = "0.2.0"
    api_prefix: str = "/api/v1"

    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)

    # Strict CORS origins (never wildcard '*' with allow_credentials=True)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "http://127.0.0.1:8000",
        ]
    )

    models_dir: Path = Field(default_factory=resolve_models_dir)
    tesseract_cmd: str | None = Field(default_factory=resolve_tesseract_cmd)
    expected_active_version: str = "v2"

    # Upload & processing safeguards
    max_file_size_bytes: int = Field(default=10 * 1024 * 1024, gt=0)  # 10 MiB
    max_batch_files: int = Field(default=5, ge=1, le=20)
    max_batch_size_bytes: int = Field(default=30 * 1024 * 1024, gt=0)  # 30 MiB
    max_multipart_overhead_bytes: int = Field(default=1024 * 1024, gt=0)  # 1 MiB framing
    max_batch_multipart_overhead_bytes: int = Field(default=2 * 1024 * 1024, gt=0)  # 2 MiB framing
    max_text_request_bytes: int = Field(default=1024 * 1024, gt=0)  # 1 MiB JSON cap
    max_document_pages: int = Field(default=20, ge=1, le=100)
    max_image_pixels: int = Field(default=25_000_000, ge=100_000)  # 25 MP
    max_extracted_text_chars: int = Field(default=100_000, ge=100)
    max_processing_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    max_concurrent_ocr: int = Field(default=1, ge=1, le=4)
    ocr_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Stage 2 PII DistilBERT + hybrid lifecycle & bounded CPU concurrency
    pii_model_dir: Path | None = Field(default=None)
    pii_expected_weights_sha256: str | None = Field(default=EXPECTED_FULL_WEIGHTS_SHA256)
    pii_cpu_threads: int = Field(default=2, ge=1, le=8)
    max_concurrent_pii: int = Field(default=1, ge=1, le=4)
    pii_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Stage 3 GenAI transient workflow session & bounded concurrency settings
    max_analysis_sessions: int = Field(default=16, ge=1, le=32)
    analysis_session_ttl_seconds: float = Field(default=900.0, gt=0.0, le=3600.0)
    max_concurrent_genai: int = Field(default=2, ge=1, le=4)
    genai_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Stage 4 RAG local-dev session, bounded preparation & CPU concurrency settings
    max_rag_sessions: int = Field(default=16, ge=1, le=64)
    rag_session_ttl_seconds: float = Field(default=1800.0, gt=10.0, le=7200.0)
    max_rag_preparations_per_session: int = Field(default=16, ge=1, le=64)
    max_concurrent_rag: int = Field(default=2, ge=1, le=4)
    rag_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Stage 5 Agentic workflow bounded concurrency & session settings
    max_concurrent_agents: int = Field(default=2, ge=1, le=4)
    agent_acquire_timeout_seconds: float = Field(default=5.0, gt=0.0)

    # Stage 6 Phase 6.2 Persistent Authentication & Ownership Security Settings
    auth_session_ttl_seconds: float = Field(default=3600.0, gt=60.0, le=86400.0)
    auth_login_rate_limit_attempts: int = Field(default=5, ge=2, le=50)
    auth_login_rate_limit_window_seconds: float = Field(default=60.0, gt=5.0, le=3600.0)
    allow_legacy_dev_sessions: bool = Field(
        default=False,
        validation_alias="ALLOW_LEGACY_DEV_SESSIONS",
    )

    # Stage 6 Phase 6.7.3 Cloud Model Provisioning & CPU Memory Controls (opt-in)
    models_auto_provision: bool = Field(
        default=False,
        validation_alias="DOCUSAFE_MODELS_AUTO_PROVISION",
    )
    models_archive_url: str | None = Field(
        default=None,
        validation_alias="DOCUSAFE_MODELS_ARCHIVE_URL",
    )
    models_archive_sha256: str | None = Field(
        default=None,
        validation_alias="DOCUSAFE_MODELS_ARCHIVE_SHA256",
    )
    models_archive_max_bytes: int = Field(
        default=400 * 1024 * 1024,
        gt=0,
        validation_alias="DOCUSAFE_MODELS_ARCHIVE_MAX_BYTES",
    )
    models_download_timeout_seconds: float = Field(
        default=120.0,
        ge=5.0,
        le=600.0,
        validation_alias="DOCUSAFE_MODELS_DOWNLOAD_TIMEOUT_SECONDS",
    )
    lazy_model_loading: bool = Field(
        default=False,
        validation_alias="DOCUSAFE_LAZY_MODEL_LOADING",
    )
    gc_after_heavy_inference: bool = Field(
        default=False,
        validation_alias="DOCUSAFE_GC_AFTER_HEAVY_INFERENCE",
    )

    @field_validator("models_archive_url", "models_archive_sha256", mode="before")
    @classmethod
    def _empty_optional_str_to_none(cls, v: Any) -> str | None:
        if v is None:
            return None
        cleaned = str(v).strip()
        return cleaned or None

    @field_validator("pii_model_dir", mode="before")
    @classmethod
    def _empty_pii_dir_to_none(cls, v: Any) -> Path | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return Path(v).expanduser().resolve()

    @field_validator("models_dir", mode="before")
    @classmethod
    def _empty_models_dir_to_default(cls, v: Any) -> Path:
        if v is None or (isinstance(v, str) and not v.strip()):
            return resolve_models_dir()
        return Path(v).expanduser().resolve()

    @field_validator("tesseract_cmd", mode="before")
    @classmethod
    def _empty_tesseract_to_default(cls, v: Any) -> str | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return resolve_tesseract_cmd()
        return str(v).strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance."""
    return Settings()
