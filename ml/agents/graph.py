"""Compiled LangGraph StateGraph wiring the 9 controlled nodes and conditional routing."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from ml.agents.config import AgentSettings
from ml.agents.intent_service import ADKIntentService
from ml.agents.nodes import LangGraphWorkflowState, TransientRuntimeStore, make_graph_nodes
from ml.agents.registry import AgentToolRegistry


def build_agent_workflow_graph(
    *,
    registry: AgentToolRegistry,
    runtime_store: TransientRuntimeStore,
    checkpointer: InMemorySaver | None = None,
    settings: AgentSettings | None = None,
    adk_intent_service: ADKIntentService | None = None,
) -> Any:
    """Construct and compile the Stage 5 conditional StateGraph with MemorySaver and hybrid ADK routing."""
    nodes = make_graph_nodes(
        registry=registry,
        runtime_store=runtime_store,
        settings=settings,
        adk_intent_service=adk_intent_service,
    )

    builder: StateGraph = StateGraph(LangGraphWorkflowState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "initialize_workflow")

    def _after_init(state: LangGraphWorkflowState) -> str:
        if state.get("status") in ("failed", "cancelled"):
            return "assemble_final_response"
        return "determine_intent"

    def _after_intent(state: LangGraphWorkflowState) -> str:
        if state.get("needs_human_approval") and state.get("approval_gate") == "adk_intent_interpretation":
            return "prepare_human_approval"
        if state.get("clarification_required"):
            return "assemble_final_response"
        return "validate_request_and_permissions"

    def _after_validate(state: LangGraphWorkflowState) -> str:
        if state.get("status") in ("failed", "cancelled"):
            return "assemble_final_response"
        return "execute_selected_tools"

    def _after_execute(state: LangGraphWorkflowState) -> str:
        if state.get("status") in ("failed", "partial_success", "cancelled"):
            return "assemble_final_response"
        if state.get("needs_uncertainty_handling"):
            return "handle_classification_uncertainty"
        if state.get("needs_human_approval"):
            return "prepare_human_approval"
        return "assemble_final_response"

    def _after_uncertainty(state: LangGraphWorkflowState) -> str:
        if state.get("needs_human_approval"):
            return "prepare_human_approval"
        return "assemble_final_response"

    def _after_resume(state: LangGraphWorkflowState) -> str:
        if state.get("needs_human_approval") and state.get("status") == "awaiting_approval":
            if state.get("approval_gate") in ("stage3_checkpoint_b", "stage3_classification_confirmation"):
                return "prepare_human_approval"
        if (
            state.get("status") == "running"
            and state.get("resolved_intent")
            and state.get("planned_tools")
            and not state.get("clarification_required")
        ):
            return "validate_request_and_permissions"
        return "assemble_final_response"

    builder.add_conditional_edges(
        "initialize_workflow",
        _after_init,
        {"determine_intent": "determine_intent", "assemble_final_response": "assemble_final_response"},
    )
    builder.add_conditional_edges(
        "determine_intent",
        _after_intent,
        {
            "prepare_human_approval": "prepare_human_approval",
            "validate_request_and_permissions": "validate_request_and_permissions",
            "assemble_final_response": "assemble_final_response",
        },
    )
    builder.add_conditional_edges(
        "validate_request_and_permissions",
        _after_validate,
        {"execute_selected_tools": "execute_selected_tools", "assemble_final_response": "assemble_final_response"},
    )
    builder.add_conditional_edges(
        "execute_selected_tools",
        _after_execute,
        {
            "handle_classification_uncertainty": "handle_classification_uncertainty",
            "prepare_human_approval": "prepare_human_approval",
            "assemble_final_response": "assemble_final_response",
        },
    )
    builder.add_conditional_edges(
        "handle_classification_uncertainty",
        _after_uncertainty,
        {"prepare_human_approval": "prepare_human_approval", "assemble_final_response": "assemble_final_response"},
    )
    builder.add_edge("prepare_human_approval", "resume_authorized_operations")
    builder.add_conditional_edges(
        "resume_authorized_operations",
        _after_resume,
        {
            "prepare_human_approval": "prepare_human_approval",
            "validate_request_and_permissions": "validate_request_and_permissions",
            "assemble_final_response": "assemble_final_response",
        },
    )
    builder.add_edge("assemble_final_response", "handle_errors_and_cleanup")
    builder.add_edge("handle_errors_and_cleanup", END)

    eff_cp = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=eff_cp)
