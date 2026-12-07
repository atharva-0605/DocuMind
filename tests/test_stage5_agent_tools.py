"""Stage 5, Phase 5.1 tests for agent config, shared state, tool registry, and Stage 1-4 tools."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Iterator
from typing import Any

import pytest
from dotenv import load_dotenv
from psycopg import sql

from ml.agents import (
    AgentArtifactStore,
    AgentServiceContainer,
    AgentSettings,
    AgentToolRegistry,
    RegisteredTool,
    ToolExecutionError,
    build_default_tool_registry,
    resolve_agent_settings,
)
from ml.rag import DocumentRAGIndexService, RAGSettings, initialize_database_schema

load_dotenv(".env")


def _resolve_test_dsn() -> str:
    dsn = os.getenv("RAG_TEST_DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("RAG_TEST_DATABASE_URL not configured in local environment.")
    return dsn


@pytest.fixture()
def isolated_agent_services() -> Iterator[tuple[AgentServiceContainer, DocumentRAGIndexService, str]]:
    """Provision isolated docusafe_rag_test schema + real cached Stage 1-4 services."""
    dsn = _resolve_test_dsn()
    schema = f"test_ag_{secrets.token_hex(4)}"
    rag_cfg = RAGSettings(_env_file=None, database_url=dsn, db_schema=schema)
    status = initialize_database_schema(settings=rag_cfg, schema_name=schema)
    assert status.ready is True

    idx = DocumentRAGIndexService(settings=rag_cfg, schema_name=schema)
    container = AgentServiceContainer(
        rag_settings=rag_cfg,
        rag_index_service=idx,
    )
    try:
        yield container, idx, schema
    finally:
        with idx.repository._conn(register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_agent_disabled_default_registry_catalog_and_no_destructive_tools() -> None:
    """Verify AGENT_ENABLED=false default, 9 registered tools, schema export, and no destructive tools."""
    defaults = resolve_agent_settings()
    assert defaults.agent_enabled is False
    assert defaults.require_human_approval is True
    assert defaults.tracing_disabled is True

    reg = build_default_tool_registry(settings=AgentSettings(_env_file=None, agent_enabled=False))
    names = [t.name for t in reg.list_tools()]
    expected = [
        "classify_document",
        "detect_pii",
        "mask_pii",
        "prepare_document_analysis",
        "validate_document",
        "index_document",
        "search_documents",
        "prepare_document_qa",
        "list_documents",
    ]
    assert names == expected
    assert "delete_document" not in names
    assert len(reg.export_framework_tool_specs()) == 9

    # Duplicate registration rejected
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register(reg.get_tool("classify_document"))

    # Execution blocked when AGENT_ENABLED=false
    state = reg.create_workflow_state(owner_id="owner_x", user_intent="document_classification")
    res = reg.execute_tool("classify_document", {"text": "Sample invoice text"}, state=state)
    assert res.success is False
    assert res.error_code == "AGENT_DISABLED"


def test_stage1_stage2_stage3_tools_reuse_uncertainty_and_privacy_gates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify real Stage 1/2/3 tool execution, uncertainty, reuse, approval gates, and zero raw PII logs."""
    caplog.set_level(logging.INFO, logger="docusafe")
    cfg = AgentSettings(_env_file=None, agent_enabled=True)
    services = AgentServiceContainer(disable_stage4=True)
    reg = build_default_tool_registry(settings=cfg, services=services)
    artifacts = AgentArtifactStore()

    state = reg.create_workflow_state(
        owner_id="trusted_alice",
        user_intent="document_analysis_and_validation",
    )

    fictional_receipt = (
        "SUNRISE INSTITUTE OF TECHNOLOGY - TUITION FEE RECEIPT\n"
        "Student: Vikramaditya Rao | Email: vikram.rao@example.edu | Phone: +91 9820998877\n"
        "Tuition Fee: INR 42000.00 | Lab Fee: INR 3000.00\n"
        "Total Paid: INR 45000.00 | Balance Due: INR 0.00 | Date: 2026-08-10"
    )

    # 1. Stage 1 classification tool
    c_res = reg.execute_tool(
        "classify_document",
        {"text": fictional_receipt, "document_name": "sunrise_receipt.pdf"},
        state=state,
        artifacts=artifacts,
    )
    assert c_res.success is True
    assert c_res.output is not None
    doc_ref_id = c_res.output["document_ref_id"]
    assert state.classification_result is not None
    assert state.classification_result.confidence_is_calibrated is False
    assert state.classification_result.uncertainty_preserved is True

    # 2. Stage 2 PII detection (metadata only; no raw PII substrings in output)
    d_res = reg.execute_tool(
        "detect_pii",
        {"document_ref_id": doc_ref_id},
        state=state,
        artifacts=artifacts,
    )
    assert d_res.success is True
    assert d_res.reused_prepared_data is True
    assert d_res.output is not None
    assert d_res.output["total_detected_entities"] >= 2
    assert "vikram.rao@example.edu" not in str(d_res.output)
    assert "9820998877" not in str(d_res.output)

    # 3. Stage 2 PII masking
    m_res = reg.execute_tool(
        "mask_pii",
        {"document_ref_id": doc_ref_id, "mode": "entity_replacement"},
        state=state,
        artifacts=artifacts,
    )
    assert m_res.success is True
    assert m_res.output is not None
    assert "vikram.rao@example.edu" not in m_res.output["masked_text"]
    assert "9820998877" not in m_res.output["masked_text"]
    assert state.privacy_review_status.pii_masked is True

    # 4. Stage 3 analysis preparation -> MUST pause at awaiting_approval without calling Gemini
    p_res = reg.execute_tool(
        "prepare_document_analysis",
        {"document_ref_id": doc_ref_id},
        state=state,
        artifacts=artifacts,
    )
    assert p_res.success is True
    assert p_res.awaiting_human_approval is True
    assert state.status == "awaiting_approval"
    assert state.pending_human_approval is not None
    assert state.pending_human_approval.gate_type == "stage3_checkpoint_a"
    assert p_res.output is not None
    assert p_res.output["external_transmission_executed"] is False

    # 5. Stage 3 deterministic validation tool (inconsistent arithmetic caught locally)
    v_res = reg.execute_tool(
        "validate_document",
        {
            "document_type": "Receipt",
            "extracted_fields": {
                "receipt_or_voucher_reference": "REC-101",
                "payment_date": "2026-08-10",
                "payer_or_recipient_placeholder": "[PERSON]",
                "issuing_organization": "Sunrise Institute",
                "currency": "INR",
                "items_or_fees": [
                    {"description": "Tuition Fee", "amount": "42000.00"},
                    {"description": "Lab Fee", "amount": "3000.00"},
                ],
                "total_amount": "45000.00",
                "amount_paid": "40000.00",
                "outstanding_balance": "0.00",
            },
            "authorized_text": m_res.output["masked_text"],
        },
        state=state,
        artifacts=artifacts,
    )
    assert v_res.success is True
    assert v_res.output is not None
    assert v_res.output["validation_status"] == "inconsistent"
    assert v_res.output["checks_failed"] >= 1

    # 6. Unknown / uncertain document classification preserves uncertainty + allows manual correction
    state_unk = reg.create_workflow_state(owner_id="trusted_alice", user_intent="document_classification")
    u_res = reg.execute_tool(
        "classify_document",
        {
            "text": "Orbital resonance perturbations of Saturnian icy satellites over secular timescales.",
        },
        state=state_unk,
        artifacts=artifacts,
    )
    assert u_res.success is True
    assert u_res.output is not None
    assert u_res.output["accepted"] is False
    assert u_res.output["effective_category"] == "Unknown"
    assert state_unk.warnings

    u_override = reg.execute_tool(
        "classify_document",
        {
            "document_ref_id": u_res.output["document_ref_id"],
            "manual_category_override": "Receipt",
        },
        state=state_unk,
        artifacts=artifacts,
    )
    assert u_override.success is True
    assert u_override.output["effective_category"] == "Receipt"
    assert u_override.reused_prepared_data is True

    # Zero raw text or PII leaked into persistent state JSON or logs!
    state_json = state.model_dump_json()
    assert "vikram.rao@example.edu" not in state_json
    assert "9820998877" not in state_json
    assert "SUNRISE INSTITUTE" not in state_json
    assert "vikram.rao@example.edu" not in caplog.text
    assert "9820998877" not in caplog.text


def test_stage4_pgvector_tools_owner_isolation_and_privacy_gates(
    isolated_agent_services: tuple[AgentServiceContainer, DocumentRAGIndexService, str],
) -> None:
    """Verify real PostgreSQL index, list, search, Q&A prepare tools, and strict owner isolation."""
    services, _, _ = isolated_agent_services
    cfg = AgentSettings(_env_file=None, agent_enabled=True)
    reg = build_default_tool_registry(settings=cfg, services=services)
    artifacts = AgentArtifactStore()

    alice_state = reg.create_workflow_state(
        owner_id="trusted_alice",
        user_intent="combined_document_analysis",
    )

    # First mask PII once, then index_document reuses cached masked text without re-running DistilBERT
    mask_out = reg.execute_tool(
        "mask_pii",
        {
            "text": (
                "NORTHBRIDGE UNIVERSITY TUITION RECEIPT\n"
                "Student: Meera Deshmukh | Email: meera.d@example.edu\n"
                "Total Tuition Paid: INR 62000.00 | Balance Due: INR 0.00"
            )
        },
        state=alice_state,
        artifacts=artifacts,
    )
    assert mask_out.success is True
    doc_ref_id = mask_out.output["document_ref_id"]  # type: ignore[index]

    idx_out = reg.execute_tool(
        "index_document",
        {
            "document_ref_id": doc_ref_id,
            "document_name": "northbridge_receipt.pdf",
            "document_category": "Receipt",
        },
        state=alice_state,
        artifacts=artifacts,
    )
    assert idx_out.success is True
    assert idx_out.reused_prepared_data is True
    assert idx_out.output["embedding_dimensions"] == 384  # type: ignore[index]
    doc_id = idx_out.output["document_id"]  # type: ignore[index]

    # List & search under trusted_alice
    list_alice = reg.execute_tool("list_documents", {}, state=alice_state, artifacts=artifacts)
    assert list_alice.success is True
    assert list_alice.output["total_documents"] == 1  # type: ignore[index]

    srch_alice = reg.execute_tool(
        "search_documents",
        {"query": "How much tuition was paid at Northbridge University?", "top_k": 3},
        state=alice_state,
        artifacts=artifacts,
    )
    assert srch_alice.success is True
    assert srch_alice.output["has_sufficient_evidence"] is True  # type: ignore[index]
    assert srch_alice.output["scores_calibrated"] is False  # type: ignore[index]
    assert srch_alice.output["matches"][0]["document_id"] == doc_id  # type: ignore[index]

    # Prepare grounded Q&A -> MUST pause for human SHA-256 review without auto-approving Gemini
    qa_prep = reg.execute_tool(
        "prepare_document_qa",
        {"question": "For meera.d@example.edu, what is the balance due?"},
        state=alice_state,
        artifacts=artifacts,
    )
    assert qa_prep.success is True
    assert qa_prep.awaiting_human_approval is True
    assert alice_state.status == "awaiting_approval"
    assert alice_state.pending_human_approval is not None
    assert alice_state.pending_human_approval.gate_type == "stage4_rag_qa"
    assert "meera.d@example.edu" not in qa_prep.output["sanitized_question"]  # type: ignore[index]
    assert qa_prep.output["external_transmission_executed"] is False  # type: ignore[index]

    # Cross-owner isolation: Bob gets 0 docs and 0 search matches, and cannot pass owner_id argument!
    bob_state = reg.create_workflow_state(owner_id="trusted_bob", user_intent="combined_document_analysis")
    bad_inject = reg.execute_tool(
        "list_documents",
        {"owner_id": "trusted_alice"},
        state=bob_state,
    )
    assert bad_inject.success is False
    assert bad_inject.error_code == "INVALID_TOOL_ARGUMENTS"

    bob_list = reg.execute_tool("list_documents", {}, state=bob_state)
    assert bob_list.success is True
    assert bob_list.output["total_documents"] == 0  # type: ignore[index]

    bob_srch = reg.execute_tool(
        "search_documents",
        {"query": "Northbridge University tuition 62000"},
        state=bob_state,
    )
    assert bob_srch.success is True
    assert bob_srch.output["total_matches"] == 0  # type: ignore[index]

    # Unverified owner scope blocked cleanly
    unverified_state = reg.create_workflow_state(
        owner_id="trusted_alice",
        user_intent="document_search",
        auth_verified=False,
    )
    unv_res = reg.execute_tool("list_documents", {}, state=unverified_state)
    assert unv_res.success is False
    assert unv_res.error_code == "UNVERIFIED_SESSION_SCOPE"


def test_tool_failures_limits_intent_guards_and_service_isolation() -> None:
    """Verify invalid arguments, intent guards, execution budget limits, and unavailable Stage 4 isolation."""
    cfg = AgentSettings(
        _env_file=None,
        agent_enabled=True,
        max_tool_executions_per_workflow=2,
    )
    # Stage 4 disabled, while Stage 1 remains fully functional!
    services = AgentServiceContainer(disable_stage4=True)
    reg = build_default_tool_registry(settings=cfg, services=services)

    # 1) Unavailable Stage 4 service degrades cleanly without breaking Stage 1
    st = reg.create_workflow_state(owner_id="trusted_alice", user_intent="combined_document_analysis")
    s4_fail = reg.execute_tool("search_documents", {"query": "test query"}, state=st)
    assert s4_fail.success is False
    assert s4_fail.error_code == "SERVICE_UNAVAILABLE"

    s1_ok = reg.execute_tool(
        "classify_document",
        {"text": "COMMERCIAL INVOICE INV-1001 Subtotal USD 500.00 Tax USD 50.00 Total USD 550.00"},
        state=st,
    )
    assert s1_ok.success is True

    # 2) Intent allow-list enforcement
    cls_only_state = reg.create_workflow_state(
        owner_id="trusted_alice",
        user_intent="document_classification",
    )
    denied = reg.execute_tool("detect_pii", {"text": "test"}, state=cls_only_state)
    assert denied.success is False
    assert denied.error_code == "TOOL_NOT_PERMITTED_FOR_INTENT"

    # 3) Budget cap enforcement (max=2)
    r1 = reg.execute_tool("classify_document", {"text": "Invoice Total USD 100.00"}, state=cls_only_state)
    r2 = reg.execute_tool("classify_document", {"text": "Receipt Total INR 100.00"}, state=cls_only_state)
    r3 = reg.execute_tool("classify_document", {"text": "Letter Dear Sir"}, state=cls_only_state)
    assert r1.success and r2.success
    assert r3.success is False
    assert r3.error_code == "TOOL_EXECUTION_LIMIT_EXCEEDED"
    assert cls_only_state.status == "failed"
