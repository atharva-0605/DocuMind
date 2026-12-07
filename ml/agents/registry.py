"""Central validated tool registry and permission/budget enforcement for Stage 5 Phase 5.1."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from ml.genai.config import disable_external_tracing_env

from ml.agents.config import AgentSettings, resolve_agent_settings
from ml.agents.schemas import (
    AgentWorkflowState,
    ToolExecutionRecord,
    ToolPermissionLiteral,
    TrustedAgentContext,
    WorkflowIntentLiteral,
)
from ml.agents.tools import (
    BUILTIN_TOOL_DEFINITIONS,
    AgentArtifactStore,
    AgentServiceContainer,
    RegisteredTool,
    ToolExecutionError,
)

_logger = logging.getLogger("docusafe.agents.registry")

INTENT_ALLOWED_TOOLS: dict[WorkflowIntentLiteral, tuple[str, ...]] = {
    "document_classification": ("classify_document",),
    "privacy_inspection": ("detect_pii",),
    "privacy_masking": ("mask_pii",),
    "privacy_inspection_and_masking": ("detect_pii", "mask_pii"),
    "document_analysis_and_validation": (
        "classify_document",
        "detect_pii",
        "mask_pii",
        "prepare_document_analysis",
        "validate_document",
    ),
    "document_indexing": ("classify_document", "mask_pii", "index_document", "list_documents"),
    "document_search": ("search_documents", "list_documents"),
    "grounded_question_answering": ("search_documents", "list_documents", "prepare_document_qa"),
    "combined_document_analysis": (
        "classify_document",
        "detect_pii",
        "mask_pii",
        "prepare_document_analysis",
        "validate_document",
        "index_document",
        "search_documents",
        "prepare_document_qa",
        "list_documents",
    ),
}


class ToolDescriptor(BaseModel):
    """Serializable schema descriptor for LangGraph & Google ADK registration in Phase 5.2."""

    name: str
    description: str
    stage: str
    permission: ToolPermissionLiteral
    requires_verified_owner: bool
    requires_human_approval_after: bool
    input_json_schema: dict[str, Any]
    output_json_schema: dict[str, Any]


class ToolExecutionEnvelope(BaseModel):
    """Structured result envelope returned by AgentToolRegistry.execute_tool."""

    tool_name: str
    success: bool
    error_code: str | None = None
    error_message: str | None = None
    output: dict[str, Any] | None = None
    reused_prepared_data: bool = False
    awaiting_human_approval: bool = False
    elapsed_ms: float = Field(ge=0.0)


def _hash_arguments(raw_arguments: Mapping[str, Any]) -> str:
    canonical = json.dumps(raw_arguments, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AgentToolRegistry:
    """Central registry enforcing schemas, permissions, owner isolation, budgets, and log hygiene."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        services: AgentServiceContainer | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings
        self.services = services or AgentServiceContainer()
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate agent tool registration rejected: {tool.name!r}")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[ToolDescriptor]:
        return [
            ToolDescriptor(
                name=t.name,
                description=t.description,
                stage=t.stage,
                permission=t.permission,
                requires_verified_owner=t.requires_verified_owner,
                requires_human_approval_after=t.requires_human_approval_after,
                input_json_schema=t.input_schema.model_json_schema(),
                output_json_schema=t.output_schema.model_json_schema(),
            )
            for t in self._tools.values()
        ]

    def get_tool(self, name: str) -> RegisteredTool:
        if name not in self._tools:
            raise KeyError(f"Unknown agent tool {name!r}")
        return self._tools[name]

    def allowed_tools_for_intent(self, intent: WorkflowIntentLiteral) -> tuple[str, ...]:
        return INTENT_ALLOWED_TOOLS[intent]

    def _effective_settings(self) -> AgentSettings:
        return self.settings or resolve_agent_settings()

    def create_workflow_state(
        self,
        *,
        owner_id: str,
        user_intent: WorkflowIntentLiteral,
        session_id: str | None = None,
        auth_verified: bool = True,
        manual_category_override: str | None = None,
        workflow_id: str | None = None,
    ) -> AgentWorkflowState:
        cfg = self._effective_settings()
        now = time.monotonic()
        wid = (workflow_id or f"agwf_{secrets.token_hex(10)}").strip()
        return AgentWorkflowState(
            workflow_id=wid,
            trusted_scope=TrustedAgentContext(
                workflow_id=wid,
                owner_id=owner_id.strip(),
                session_id=session_id,
                auth_verified=auth_verified,
                manual_category_override=manual_category_override,
            ),
            user_intent=user_intent,
            max_tool_executions=cfg.max_tool_executions_per_workflow,
            created_at_monotonic=now,
            updated_at_monotonic=now,
        )

    def execute_tool(
        self,
        tool_name: str,
        raw_arguments: Mapping[str, Any],
        *,
        state: AgentWorkflowState,
        artifacts: AgentArtifactStore | None = None,
        require_agent_enabled: bool = True,
    ) -> ToolExecutionEnvelope:
        """Validate schema/permissions/budgets, invoke controlled tool, and record safe metadata."""
        t0 = time.perf_counter()
        cfg = self._effective_settings()
        eff_artifacts = artifacts if artifacts is not None else AgentArtifactStore()
        arg_sha = _hash_arguments(raw_arguments)
        exec_id = f"exec_{secrets.token_hex(6)}"

        def _record_failure(
            code: str,
            msg: str,
            *,
            perm: ToolPermissionLiteral = "local_read",
            mark_failed: bool = False,
        ) -> ToolExecutionEnvelope:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            state.updated_at_monotonic = time.monotonic()
            state.errors.append(f"{code}:{msg}")
            if mark_failed:
                state.status = "failed"
            elif state.status == "pending":
                state.status = "partial_success"
            state.tool_execution_history.append(
                ToolExecutionRecord(
                    execution_id=exec_id,
                    tool_name=tool_name,
                    permission=perm,
                    success=False,
                    error_code=code,
                    summary=f"Tool rejected/failed with {code}.",
                    input_sha256=arg_sha,
                    reused_prepared_data=False,
                    elapsed_ms=elapsed,
                )
            )
            _logger.warning(
                "Agent tool failed wf=%s tool=%s code=%s input_sha256=%s",
                state.workflow_id,
                tool_name,
                code,
                arg_sha[:12],
            )
            return ToolExecutionEnvelope(
                tool_name=tool_name,
                success=False,
                error_code=code,
                error_message=msg,
                elapsed_ms=elapsed,
            )

        if require_agent_enabled and not cfg.agent_enabled:
            return _record_failure(
                "AGENT_DISABLED",
                "Stage 5 agentic execution is disabled by default (AGENT_ENABLED=false).",
            )

        if tool_name not in self._tools:
            return _record_failure("UNKNOWN_TOOL", f"Tool {tool_name!r} is not registered.")

        tool = self._tools[tool_name]

        if state.status == "failed":
            return _record_failure(
                "WORKFLOW_TERMINAL",
                "Cannot execute tools when workflow is already in 'failed' state.",
                perm=tool.permission,
            )

        # Enforce execution count & duration limits
        if state.tool_execution_count >= min(state.max_tool_executions, cfg.max_tool_executions_per_workflow):
            return _record_failure(
                "TOOL_EXECUTION_LIMIT_EXCEEDED",
                f"Exceeded maximum {state.max_tool_executions} tool executions per workflow.",
                perm=tool.permission,
                mark_failed=True,
            )

        elapsed_workflow = time.monotonic() - state.created_at_monotonic
        if elapsed_workflow > cfg.max_workflow_duration_seconds:
            return _record_failure(
                "WORKFLOW_DURATION_EXCEEDED",
                f"Workflow elapsed time ({elapsed_workflow:.1f}s) exceeded limit ({cfg.max_workflow_duration_seconds}s).",
                perm=tool.permission,
                mark_failed=True,
            )

        # Enforce intent permission allow-list
        if tool_name not in INTENT_ALLOWED_TOOLS[state.user_intent]:
            return _record_failure(
                "TOOL_NOT_PERMITTED_FOR_INTENT",
                f"Tool {tool_name!r} is not permitted for intent {state.user_intent!r}.",
                perm=tool.permission,
            )

        # Validate strict Pydantic schema (rejects injected owner_id or invalid fields!)
        try:
            validated_args = tool.input_schema.model_validate(raw_arguments)
        except ValidationError as exc:
            return _record_failure(
                "INVALID_TOOL_ARGUMENTS",
                f"Tool argument validation failed for {tool_name!r}: {exc.errors()[0].get('msg', 'invalid input')}",
                perm=tool.permission,
            )

        state.selected_operation = tool_name
        if state.status in ("pending", "partial_success"):
            state.status = "running"

        try:
            out_model = tool.handler(validated_args, state, eff_artifacts, self.services)
        except ToolExecutionError as exc:
            return _record_failure(exc.error_code, str(exc), perm=tool.permission)
        except Exception as exc:
            return _record_failure(
                "TOOL_INTERNAL_ERROR",
                f"Unexpected error in tool {tool_name!r} ({type(exc).__name__}).",
                perm=tool.permission,
            )

        out_dict = out_model.model_dump()
        reused_flag = bool(out_dict.get("reused_prepared_data", False))
        state.tool_execution_count += 1
        state.updated_at_monotonic = time.monotonic()

        if tool.requires_human_approval_after or tool.permission == "external_prepare_only":
            state.status = "awaiting_approval"
            awaiting = True
        else:
            awaiting = False

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        state.tool_execution_history.append(
            ToolExecutionRecord(
                execution_id=exec_id,
                tool_name=tool_name,
                permission=tool.permission,
                success=True,
                summary=f"Executed {tool_name} ({tool.permission}, reused={reused_flag}).",
                input_sha256=arg_sha,
                reused_prepared_data=reused_flag,
                elapsed_ms=elapsed,
            )
        )
        state.final_result = {
            "last_tool": tool_name,
            "status": state.status,
            "awaiting_human_approval": awaiting,
        }
        _logger.info(
            "Agent tool succeeded wf=%s tool=%s perm=%s reused=%s awaiting=%s ms=%.2f",
            state.workflow_id,
            tool_name,
            tool.permission,
            reused_flag,
            awaiting,
            elapsed,
        )
        return ToolExecutionEnvelope(
            tool_name=tool_name,
            success=True,
            output=out_dict,
            reused_prepared_data=reused_flag,
            awaiting_human_approval=awaiting,
            elapsed_ms=elapsed,
        )

    def export_framework_tool_specs(self) -> list[dict[str, Any]]:
        """Return portable tool metadata usable by both LangGraph StructuredTool and Google ADK FunctionTool."""
        return [
            {
                "name": d.name,
                "description": d.description,
                "stage": d.stage,
                "permission": d.permission,
                "requires_verified_owner": d.requires_verified_owner,
                "requires_human_approval_after": d.requires_human_approval_after,
                "parameters_schema": d.input_json_schema,
            }
            for d in self.list_tools()
        ]


def build_default_tool_registry(
    *,
    settings: AgentSettings | None = None,
    services: AgentServiceContainer | None = None,
) -> AgentToolRegistry:
    """Instantiate central Stage 5 registry populated with all 9 controlled Stage 1-4 tools."""
    registry = AgentToolRegistry(settings=settings, services=services)
    for tool in BUILTIN_TOOL_DEFINITIONS:
        registry.register(tool)
    return registry
