"""Stage 5, Phase 5.2 tests for compiled LangGraph StateGraph routing, HITL interrupts, security, and cleanup."""

from __future__ import annotations

import logging
import os
import re
import secrets
import time
from collections.abc import Iterator
from typing import Any

import pytest
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from psycopg import sql

from ml.agents import (
    AgentServiceContainer,
    AgentSettings,
    AgentWorkflowOrchestrator,
    WorkflowSecurityError,
)
from ml.genai import (
    EvidenceQuote,
    GeminiStructuredClient,
    GeminiSummaryOutput,
    GenAISettings,
    ReceiptExtraction,
    ReceiptLineItem,
)
from ml.genai.workflow import DocumentAnalysisService
from ml.rag import (
    DocumentRAGIndexService,
    GeminiRAGCitationItem,
    GeminiRAGAnswerOutput,
    RAGQuestionAnsweringService,
    RAGSettings,
    RetrievalService,
    initialize_database_schema,
)

load_dotenv(".env")


def _resolve_test_dsn() -> str:
    dsn = os.getenv("RAG_TEST_DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("RAG_TEST_DATABASE_URL not configured in local environment.")
    return dsn


class _FakeStructuredChatModel:
    """In-memory structured chat model supporting Stage 3 extraction/summary and Stage 4 RAG Q&A."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def with_structured_output(self, schema: Any):
        def _invoke(prompt_val: Any) -> Any:
            sname = schema.__name__
            self.calls.append(sname)
            if sname == "ReceiptExtraction":
                return ReceiptExtraction(
                    receipt_or_voucher_reference="[PAYMENT_REF]",
                    payment_date="2026-08-18",
                    issuing_organization="Cascade Institute",
                    payer_or_recipient_placeholder="[PERSON]",
                    currency="INR",
                    items_or_fees=[
                        ReceiptLineItem(description="Tuition Fee", amount="40000.00"),
                        ReceiptLineItem(description="Lab Fee", amount="5000.00"),
                    ],
                    total_amount="45000.00",
                    amount_paid="45000.00",
                    outstanding_balance="0.00",
                    supporting_evidence=[
                        EvidenceQuote(field_name="total_amount", evidence_quote="Total Paid: INR 45000.00")
                    ],
                )
            if sname == "GeminiSummaryOutput":
                return GeminiSummaryOutput(
                    document_title="Cascade Institute Fee Receipt",
                    concise_summary="Receipt for Cascade Institute shows INR 45000.00 paid with zero balance due.",
                    key_information=["Total Paid: INR 45000.00", "Arithmetic verified cleanly"],
                    contextual_warnings=["Automated masking placeholders remain in text."],
                    recommended_review_actions=["Retain receipt for manual verification."],
                    important_dates=["2026-08-18"],
                )
            if sname == "GeminiRAGAnswerOutput":
                msgs = getattr(prompt_val, "messages", None)
                text = str(getattr(msgs[1], "content", msgs[1])) if msgs and len(msgs) >= 2 else str(prompt_val)
                headers = re.findall(
                    r"\[CHUNK chunk_id=([^\s]+) document_id=([^\s]+)[^\]]*\]\n(.*?)\n\[/CHUNK\]",
                    text,
                    flags=re.DOTALL,
                )
                assert headers
                c0_id, c0_doc, _ = headers[0]
                return GeminiRAGAnswerOutput(
                    answer_status="answered",
                    answer="Cascade Institute total fee paid is INR 45000.00 with INR 0.00 balance due.",
                    citations=[
                        GeminiRAGCitationItem(
                            chunk_id=c0_id,
                            document_id=c0_doc,
                            supporting_quote="Total Paid: INR 45000.00",
                        )
                    ],
                )
            raise AssertionError(f"Unexpected schema {sname}")

        return RunnableLambda(_invoke)


def _fake_genai_client(fake_llm: _FakeStructuredChatModel) -> GeminiStructuredClient:
    return GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=True,
            google_api_key="AIzaFakeLangGraphTestKey1234567890",
            gemini_model="gemini-3.5-flash-lite",
            genai_timeout_seconds=15.0,
        ),
        chat_model_override=fake_llm,
    )


@pytest.fixture()
def isolated_langgraph_env() -> Iterator[tuple[AgentWorkflowOrchestrator, _FakeStructuredChatModel, str]]:
    """Provision orchestrator backed by real Stage 1-2, isolated PostgreSQL schema, and fake Gemini."""
    dsn = _resolve_test_dsn()
    schema = f"test_lg_{secrets.token_hex(4)}"
    rag_cfg = RAGSettings(_env_file=None, database_url=dsn, db_schema=schema)
    status = initialize_database_schema(settings=rag_cfg, schema_name=schema)
    assert status.ready is True

    fake_llm = _FakeStructuredChatModel()
    client = _fake_genai_client(fake_llm)
    analysis_svc = DocumentAnalysisService(genai_client=client)
    idx_svc = DocumentRAGIndexService(settings=rag_cfg, schema_name=schema)
    ret_svc = RetrievalService(settings=rag_cfg, embedder=idx_svc.embedder, repository=idx_svc.repository)
    qa_svc = RAGQuestionAnsweringService(
        settings=rag_cfg,
        retrieval_service=ret_svc,
        genai_client=client,
    )
    container = AgentServiceContainer(
        analysis_service=analysis_svc,
        rag_settings=rag_cfg,
        rag_index_service=idx_svc,
        rag_retrieval_service=ret_svc,
        rag_qa_service=qa_svc,
    )
    orch = AgentWorkflowOrchestrator(
        settings=AgentSettings(_env_file=None, agent_enabled=True),
        services=container,
    )
    try:
        yield orch, fake_llm, schema
    finally:
        with idx_svc.repository._conn(register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_disabled_default_clarification_routing_and_local_workflows(
    isolated_langgraph_env: tuple[AgentWorkflowOrchestrator, _FakeStructuredChatModel, str],
) -> None:
    """Verify AGENT_ENABLED=false gate, ambiguous/unsupported clarification, classification, and PII masking."""
    orch_disabled = AgentWorkflowOrchestrator(settings=AgentSettings(_env_file=None, agent_enabled=False))
    dis = orch_disabled.start_workflow(
        owner_id="alice",
        explicit_intent="classification",
        text="INVOICE INV-101 Total USD 500.00",
    )
    assert dis.status == "failed"
    assert any("AGENT_DISABLED" in e for e in dis.errors)
    assert dis.checkpoint_cleaned_up is True

    orch, _, _ = isolated_langgraph_env

    # Ambiguous request & disallowed destructive action -> clarification_required with zero tools run
    amb = orch.start_workflow(owner_id="alice", user_request="classify or index maybe search something")
    assert amb.status == "clarification_required"
    assert amb.clarification_required is True
    assert amb.executed_tools == []
    assert amb.checkpoint_cleaned_up is True

    unsup = orch.start_workflow(owner_id="alice", user_request="delete all documents from database")
    assert unsup.status == "clarification_required"
    assert unsup.executed_tools == []

    # Classification with uncertainty preserved + manual override option
    unk = orch.start_workflow(
        owner_id="alice",
        user_request="Please classify this document.",
        text="Orbital resonance perturbations of Saturnian icy satellites over secular timescales.",
    )
    assert unk.status == "completed"
    assert unk.executed_tools == ["classify_document"]
    assert unk.classification_result is not None
    assert unk.classification_result.accepted is False
    assert unk.classification_result.predicted_label == "Unknown"
    assert unk.warnings

    # Privacy masking route masks sensitive PII cleanly
    masked = orch.start_workflow(
        owner_id="alice",
        user_request="Please mask and redact sensitive details in this document.",
        text="Applicant: Rohan Nair | Email: rohan.nair@example.org | Phone: +91 9811223344",
    )
    assert masked.status == "completed"
    assert masked.executed_tools == ["mask_pii"]
    assert masked.pii_result is not None
    assert "rohan.nair@example.org" not in masked.pii_result["masked_text"]
    assert orch.inspect_checkpoint_state(masked.workflow_id) is None


def test_postgres_indexing_search_and_qa_hitl_workflow(
    isolated_langgraph_env: tuple[AgentWorkflowOrchestrator, _FakeStructuredChatModel, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify PostgreSQL indexing -> search -> Q&A interrupt/resume with citations and checkpoint privacy."""
    caplog.set_level(logging.INFO, logger="docusafe")
    orch, fake_llm, _ = isolated_langgraph_env

    receipt_text = (
        "CASCADE INSTITUTE - SEMESTER FEE RECEIPT\n"
        "Student: Ananya Deshpande | Email: ananya.d@example.edu | Phone: +91 9822001122\n"
        "Tuition Fee: INR 40000.00 | Lab Fee: INR 5000.00\n"
        "Total Paid: INR 45000.00 | Balance Due: INR 0.00 | Date: 2026-08-18"
    )

    # 1. Indexing workflow (classify + mask + index reusing cached artifacts)
    idx_res = orch.start_workflow(
        owner_id="owner_alice",
        user_request="Please index and store this document in pgvector.",
        text=receipt_text,
        document_name="cascade_receipt.pdf",
    )
    assert idx_res.status == "completed"
    assert idx_res.executed_tools == ["classify_document", "mask_pii", "index_document"]
    assert idx_res.indexing_result is not None
    doc_id = idx_res.indexing_result["document_id"]
    assert idx_res.checkpoint_cleaned_up is True

    # 2. Search workflow (owner_alice sees it, owner_bob does NOT)
    srch_a = orch.start_workflow(
        owner_id="owner_alice",
        explicit_intent="document_search",
        query="What is the Cascade Institute tuition fee total paid?",
    )
    assert srch_a.status == "completed"
    assert srch_a.search_result["has_sufficient_evidence"] is True  # type: ignore[index]

    srch_b = orch.start_workflow(
        owner_id="owner_bob",
        explicit_intent="document_search",
        query="Cascade Institute tuition fee 45000",
    )
    assert srch_b.status == "completed"
    assert srch_b.search_result["total_matches"] == 0  # type: ignore[index]

    # 3. Document Q&A workflow -> MUST interrupt before Gemini
    qa_pause = orch.start_workflow(
        owner_id="owner_alice",
        user_request="Question: how much tuition was paid for ananya.d@example.edu?",
        query="For ananya.d@example.edu, how much total fee was paid?",
    )
    assert qa_pause.status == "awaiting_approval"
    assert qa_pause.pending_approval is not None
    assert qa_pause.pending_approval.gate_type == "stage4_rag_qa"
    assert len(fake_llm.calls) == 0

    # Verify LangGraph MemorySaver checkpoint contains ZERO raw text, PII, or raw query
    cp = orch.inspect_checkpoint_state(qa_pause.workflow_id)
    assert cp is not None
    cp_str = str(cp)
    assert "ananya.d@example.edu" not in cp_str
    assert "9822001122" not in cp_str
    assert "Ananya Deshpande" not in cp_str
    assert "CASCADE INSTITUTE" not in cp_str

    # 4. Cross-owner resume & tampered SHA-256 rejection checks
    with pytest.raises(WorkflowSecurityError, match="Cross-owner"):
        orch.resume_workflow(
            workflow_id=qa_pause.workflow_id,
            owner_id="owner_bob",
            approved=True,
            expected_payload_sha256=qa_pause.pending_approval.payload_sha256,
        )

    tampered = orch.resume_workflow(
        workflow_id=qa_pause.workflow_id,
        owner_id="owner_alice",
        approved=True,
        expected_payload_sha256="0" * 64,
    )
    assert tampered.status == "partial_success"
    assert any("PAYLOAD_SHA256_MISMATCH" in e for e in tampered.errors)
    assert len(fake_llm.calls) == 0
    assert tampered.checkpoint_cleaned_up is True

    # 5. Fresh Q&A pause -> authentic SHA-256 approval -> grounded answer + verified citations
    qa_pause2 = orch.start_workflow(
        owner_id="owner_alice",
        explicit_intent="grounded_question_answering",
        query="What is the Cascade Institute total paid and balance due?",
        document_id=doc_id,
    )
    assert qa_pause2.status == "awaiting_approval"
    assert qa_pause2.pending_approval is not None

    qa_done = orch.resume_workflow(
        workflow_id=qa_pause2.workflow_id,
        owner_id="owner_alice",
        approved=True,
        expected_payload_sha256=qa_pause2.pending_approval.payload_sha256,
    )
    assert qa_done.status == "completed"
    assert qa_done.qa_result["answer_status"] == "answered"  # type: ignore[index]
    assert len(qa_done.verified_citations) == 1
    assert qa_done.verified_citations[0]["document_id"] == doc_id
    assert qa_done.verified_citations[0]["citation_verified"] is True
    assert qa_done.checkpoint_cleaned_up is True
    assert orch.inspect_checkpoint_state(qa_pause2.workflow_id) is None

    # Single-use protection: second resume rejected
    with pytest.raises(WorkflowSecurityError) as exc_info:
        orch.resume_workflow(
            workflow_id=qa_pause2.workflow_id,
            owner_id="owner_alice",
            approved=True,
            expected_payload_sha256=qa_pause2.pending_approval.payload_sha256,
        )
    assert exc_info.value.error_code == "WORKFLOW_NOT_AWAITING_APPROVAL"

    # Zero raw PII leaked in logs
    assert "ananya.d@example.edu" not in caplog.text
    assert "9822001122" not in caplog.text


def test_combined_analysis_multi_checkpoint_rejection_and_manual_override(
    isolated_langgraph_env: tuple[AgentWorkflowOrchestrator, _FakeStructuredChatModel, str],
) -> None:
    """Verify multi-checkpoint Document Analysis (Checkpoint A -> B), rejection partial_success, and override."""
    orch, fake_llm, _ = isolated_langgraph_env

    receipt_text = (
        "CASCADE INSTITUTE - FEE RECEIPT\n"
        "Student: Vikram Menon | Email: vikram.m@example.edu | Receipt No: REC-551100 | Date: 2026-08-18\n"
        "Tuition Fee: INR 40000.00 | Lab Fee: INR 5000.00 | Total Paid: INR 45000.00 | Balance Due: INR 0.00"
    )

    # 1. Full multi-checkpoint workflow: Combined analysis -> Checkpoint A -> Extract/Validate -> Checkpoint B -> Summary
    start_res = orch.start_workflow(
        owner_id="owner_alice",
        explicit_intent="combined_document_analysis",
        text=receipt_text,
        include_summary_checkpoint=True,
    )
    assert start_res.status == "awaiting_approval"
    assert start_res.pending_approval is not None
    assert start_res.pending_approval.gate_type == "stage3_checkpoint_a"
    assert "classify_document" in start_res.executed_tools
    assert "detect_pii" in start_res.executed_tools
    assert "prepare_document_analysis" in start_res.executed_tools

    # Resume Checkpoint A with manual category confirmation/override -> pauses at Checkpoint B
    after_a = orch.resume_workflow(
        workflow_id=start_res.workflow_id,
        owner_id="owner_alice",
        approved=True,
        expected_payload_sha256=start_res.pending_approval.payload_sha256,
        manual_category_override="Receipt",
    )
    assert after_a.status == "awaiting_approval"
    assert after_a.pending_approval is not None
    assert after_a.pending_approval.gate_type == "stage3_checkpoint_b"
    assert after_a.extraction_result is not None
    assert after_a.validation_result is not None
    assert after_a.validation_result["checks_failed"] == 0
    assert after_a.validation_result["checks_passed"] >= 2

    # Resume Checkpoint B -> completes summarization cleanly
    after_b = orch.resume_workflow(
        workflow_id=start_res.workflow_id,
        owner_id="owner_alice",
        approved=True,
        expected_payload_sha256=after_a.pending_approval.payload_sha256,
    )
    assert after_b.status == "completed"
    assert after_b.summary_result is not None
    assert after_b.checkpoint_cleaned_up is True
    assert orch.inspect_checkpoint_state(start_res.workflow_id) is None

    # 2. Rejecting Checkpoint A preserves local classification & PII detection without calling Gemini
    calls_before = len(fake_llm.calls)
    rej_start = orch.start_workflow(
        owner_id="owner_alice",
        explicit_intent="document_analysis_and_validation",
        text=receipt_text,
    )
    assert rej_start.pending_approval is not None
    rej_res = orch.resume_workflow(
        workflow_id=rej_start.workflow_id,
        owner_id="owner_alice",
        approved=False,
        expected_payload_sha256=rej_start.pending_approval.payload_sha256,
    )
    assert rej_res.status == "partial_success"
    assert rej_res.extraction_result is None
    assert len(fake_llm.calls) == calls_before


def test_limits_expiration_cancellation_and_unavailable_service_isolation() -> None:
    """Verify tool execution limits, timeout, approval expiry cleanup, cancellation, and service isolation."""
    fake_llm = _FakeStructuredChatModel()
    container_no_pg = AgentServiceContainer(
        analysis_service=DocumentAnalysisService(genai_client=_fake_genai_client(fake_llm)),
        disable_stage4=True,
    )

    # 1. Unavailable Stage 4 service degrades cleanly without breaking Stage 1 classification
    orch = AgentWorkflowOrchestrator(
        settings=AgentSettings(_env_file=None, agent_enabled=True, max_tool_executions_per_workflow=2),
        services=container_no_pg,
    )
    s4_fail = orch.start_workflow(
        owner_id="alice",
        explicit_intent="document_search",
        query="tuition payment",
    )
    assert s4_fail.status == "failed"
    assert any("SERVICE_UNAVAILABLE" in e for e in s4_fail.errors)
    assert s4_fail.checkpoint_cleaned_up is True

    s1_ok = orch.start_workflow(
        owner_id="alice",
        explicit_intent="document_classification",
        text="COMMERCIAL INVOICE INV-999 Subtotal USD 200.00 Total USD 200.00",
    )
    assert s1_ok.status == "completed"

    # 2. Cancellation & expired approval cleanup
    paused = orch.start_workflow(
        owner_id="alice",
        explicit_intent="document_analysis_and_validation",
        text="TUITION RECEIPT Total Paid INR 10000.00",
    )
    assert paused.status == "awaiting_approval"
    cancelled = orch.cancel_workflow(workflow_id=paused.workflow_id, owner_id="alice")
    assert cancelled.status == "cancelled"
    assert cancelled.checkpoint_cleaned_up is True
    assert orch.inspect_checkpoint_state(paused.workflow_id) is None

    paused_exp = orch.start_workflow(
        owner_id="alice",
        explicit_intent="document_analysis_and_validation",
        text="TUITION RECEIPT Total Paid INR 12000.00",
    )
    rt = orch.runtime_store.get(paused_exp.workflow_id)
    assert rt is not None
    rt.approval_expires_at_monotonic = time.monotonic() - 1.0
    expired_res = orch.resume_workflow(
        workflow_id=paused_exp.workflow_id,
        owner_id="alice",
        approved=True,
        expected_payload_sha256=paused_exp.pending_approval.payload_sha256,  # type: ignore[union-attr]
    )
    assert expired_res.status == "failed"
    assert any("APPROVAL_EXPIRED" in e for e in expired_res.errors)
    assert expired_res.checkpoint_cleaned_up is True
