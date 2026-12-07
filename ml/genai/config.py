"""Stage 3, Phase 3.1 configuration and safe tracing safeguards for Gemini & LangChain."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import PROJECT_ROOT

# Ensure local .env values are loaded using existing project convention (never committed).
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GENAI_TIMEOUT_SECONDS = 20.0
DEFAULT_GENAI_MAX_RETRIES = 1


def disable_external_tracing_env() -> None:
    """Force external LangChain/LangSmith tracing off so document content never leaves to telemetry."""
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.pop("LANGSMITH_API_KEY", None)
    os.environ.pop("LANGCHAIN_API_KEY", None)


class GenAISettings(BaseSettings):
    """Configurable local-first Gemini & LangChain settings (external AI disabled by default)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    genai_enabled: bool = Field(default=False, validation_alias="GENAI_ENABLED")
    gemini_model: str = Field(default=DEFAULT_GEMINI_MODEL, validation_alias="GEMINI_MODEL")
    genai_timeout_seconds: float = Field(
        default=DEFAULT_GENAI_TIMEOUT_SECONDS,
        gt=0.5,
        le=120.0,
        validation_alias="GENAI_TIMEOUT_SECONDS",
    )
    genai_max_retries: int = Field(default=DEFAULT_GENAI_MAX_RETRIES, ge=0, le=3)
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")

    @field_validator("gemini_model", mode="before")
    @classmethod
    def _empty_model_to_default(cls, v: object) -> str:
        if v is None or not str(v).strip():
            return DEFAULT_GEMINI_MODEL
        return str(v).strip()

    @field_validator("google_api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, v: object) -> SecretStr | None:
        if v is None:
            return None
        if isinstance(v, SecretStr):
            return v if v.get_secret_value().strip() else None
        raw = str(v).strip()
        return SecretStr(raw) if raw else None

    @property
    def has_api_key(self) -> bool:
        return bool(self.google_api_key is not None and self.google_api_key.get_secret_value().strip())

    def sanitized_summary(self) -> dict[str, object]:
        """Return diagnostic configuration summary without exposing credentials."""
        return {
            "genai_enabled": bool(self.genai_enabled),
            "gemini_model": self.gemini_model,
            "genai_timeout_seconds": float(self.genai_timeout_seconds),
            "genai_max_retries": int(self.genai_max_retries),
            "api_key_configured": self.has_api_key,
            "tracing_disabled": True,
        }


def resolve_genai_settings() -> GenAISettings:
    """Resolve current GenAISettings cleanly from environment and local .env."""
    return GenAISettings()
