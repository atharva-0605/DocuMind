"""Environment-driven CPU-first configuration for Stage 5 agentic layer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import PROJECT_ROOT
from ml.genai.config import disable_external_tracing_env

DEFAULT_AGENT_ENABLED = False
DEFAULT_ADK_ENABLED = False
DEFAULT_AGENT_MAX_TOOL_EXECUTIONS = 8
DEFAULT_AGENT_MAX_WORKFLOW_DURATION_SECONDS = 120.0
DEFAULT_AGENT_APPROVAL_EXPIRATION_SECONDS = 900.0
DEFAULT_AGENT_REQUIRE_HUMAN_APPROVAL = True
DEFAULT_AGENT_MAX_ACTIVE_WORKFLOWS = 32
DEFAULT_ADK_MAX_ATTEMPTS = 1
DEFAULT_ADK_TIMEOUT_SECONDS = 20.0


class AgentSettings(BaseSettings):
    """Safety-first, CPU-bounded settings for controlled DocuSafe AI agent tool execution."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    agent_enabled: bool = Field(
        default=DEFAULT_AGENT_ENABLED,
        validation_alias="AGENT_ENABLED",
    )
    adk_enabled: bool = Field(
        default=DEFAULT_ADK_ENABLED,
        validation_alias="ADK_ENABLED",
    )
    max_adk_attempts_per_workflow: int = Field(
        default=DEFAULT_ADK_MAX_ATTEMPTS,
        ge=1,
        le=1,
        validation_alias="AGENT_MAX_ADK_ATTEMPTS",
    )
    adk_timeout_seconds: float = Field(
        default=DEFAULT_ADK_TIMEOUT_SECONDS,
        gt=1.0,
        le=120.0,
        validation_alias="ADK_TIMEOUT_SECONDS",
    )
    max_tool_executions_per_workflow: int = Field(
        default=DEFAULT_AGENT_MAX_TOOL_EXECUTIONS,
        ge=1,
        le=32,
        validation_alias="AGENT_MAX_TOOL_EXECUTIONS",
    )
    max_workflow_duration_seconds: float = Field(
        default=DEFAULT_AGENT_MAX_WORKFLOW_DURATION_SECONDS,
        gt=1.0,
        le=600.0,
        validation_alias="AGENT_MAX_WORKFLOW_DURATION_SECONDS",
    )
    approval_expiration_seconds: float = Field(
        default=DEFAULT_AGENT_APPROVAL_EXPIRATION_SECONDS,
        gt=5.0,
        le=3600.0,
        validation_alias="AGENT_APPROVAL_EXPIRATION_SECONDS",
    )
    max_active_workflows: int = Field(
        default=DEFAULT_AGENT_MAX_ACTIVE_WORKFLOWS,
        ge=1,
        le=128,
        validation_alias="AGENT_MAX_ACTIVE_WORKFLOWS",
    )
    require_human_approval: bool = Field(
        default=DEFAULT_AGENT_REQUIRE_HUMAN_APPROVAL,
        validation_alias="AGENT_REQUIRE_HUMAN_APPROVAL",
    )
    allow_manual_category_correction: bool = Field(
        default=True,
        validation_alias="AGENT_ALLOW_MANUAL_CATEGORY_CORRECTION",
    )
    tracing_disabled: Literal[True] = True

    def sanitized_summary(self) -> dict[str, Any]:
        """Return safe non-secret agent configuration metadata."""
        return {
            "agent_enabled": bool(self.agent_enabled),
            "adk_enabled": bool(self.adk_enabled),
            "max_adk_attempts_per_workflow": int(self.max_adk_attempts_per_workflow),
            "adk_timeout_seconds": float(self.adk_timeout_seconds),
            "max_tool_executions_per_workflow": int(self.max_tool_executions_per_workflow),
            "max_workflow_duration_seconds": float(self.max_workflow_duration_seconds),
            "approval_expiration_seconds": float(self.approval_expiration_seconds),
            "max_active_workflows": int(self.max_active_workflows),
            "require_human_approval": bool(self.require_human_approval),
            "allow_manual_category_correction": bool(self.allow_manual_category_correction),
            "tracing_disabled": True,
        }


def resolve_agent_settings() -> AgentSettings:
    """Resolve current environment-driven AgentSettings with external tracing disabled."""
    disable_external_tracing_env()
    return AgentSettings()
