"""Phase 11.1 — Final Bug Fixes & AI Agent Simplification targeted verification tests."""

from __future__ import annotations

import html
from typing import Any
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

from frontend.config import EXPLICIT_AGENT_WORKFLOWS
from frontend.views.agent import _build_agent_timeline, _humanize_tool_actions
from ml.agents.schemas import (
    AgentWorkflowState,
    DocumentReferenceState,
    TrustedAgentContext,
)
from ml.agents.tools import (
    AgentArtifactStore,
    AgentServiceContainer,
    PrepareDocumentQAInput,
    _tool_prepare_document_qa,
)
from ml.genai.extractor import DocumentExtractionResponse
from ml.genai.privacy import prepare_text_for_external_genai
from ml.genai.validator import DocumentValidationService
from ml.rag.schemas import PreparedRAGAnswerRequest, RetrievalStatistics


def _make_snapshot_dict() -> dict[str, Any]:
    return {
        "base_url": "http://127.0.0.1:8000",
        "checked_at_utc": "2026-12-16 08:30:00 UTC",
        "backend_online": True,
        "overall_status": "Connected",
        "error_message": None,
        "services": {
            "health": {"name": "health", "path": "/api/v1/health", "reachable": True, "status_code": 200, "summary": "Running", "payload": {"running": True}},
            "classification": {"name": "classification", "path": "/api/v1/ready", "reachable": True, "status_code": 200, "summary": "Ready", "payload": {"ready": True, "active_model_version": "v2"}},
            "pii": {"name": "pii", "path": "/api/v1/pii/ready", "reachable": True, "status_code": 200, "summary": "Ready", "payload": {"ready": True, "detection_mode": "hybrid_document_aware"}},
            "genai": {"name": "genai", "path": "/api/v1/genai/ready", "reachable": True, "status_code": 200, "summary": "Enabled", "payload": {"genai_enabled": True, "api_key_configured": True}},
            "rag": {"name": "rag", "path": "/api/v1/rag/ready", "reachable": True, "status_code": 200, "summary": "Ready", "payload": {"status": "ready", "rag_enabled": True}},
            "agents": {"name": "agents", "path": "/api/v1/agents/ready", "reachable": True, "status_code": 200, "summary": "Ready", "payload": {"status": "ready", "agent_enabled": True, "adk_enabled": True, "genai_enabled": True, "api_key_configured": True, "rag_enabled": True}},
        },
        "model_info": {"active_model_version": "v2"},
    }


def _collect_text(at: AppTest) -> str:
    parts: list[str] = []
    for block_list in (at.markdown, at.caption, at.text, at.subheader, at.header, at.title):
        for el in block_list:
            parts.append(str(getattr(el, "value", "") or ""))
    return html.unescape("\n".join(parts))


# ---------------------------------------------------------------------------
# 1 & 4. Simplified Agent Selection & Task-Specific Controls + Stale Cleanup
# ---------------------------------------------------------------------------


def _agent_controls_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.agent import render_agent_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["library_docs"] = [
        {"document_id": "doc-1", "document_name": "tuition_invoice.pdf", "document_category": "Invoice"}
    ]
    if "_init_done" not in st.session_state:
        st.session_state["_init_done"] = True
        st.session_state["agent_route_mode"] = st.session_state.get("_test_mode", "Combined Document Analysis")
        st.session_state["_agent_prev_route_mode"] = st.session_state["agent_route_mode"]
        if "_test_nl" in st.session_state:
            st.session_state["agent_nl_input"] = st.session_state["_test_nl"]
        if "_test_wf" in st.session_state:
            st.session_state["agent_workflow"] = st.session_state["_test_wf"]
    raw = st.session_state["_test_snap"]
    snap = BackendReadinessSnapshot(
        base_url=raw["base_url"],
        checked_at_utc=raw["checked_at_utc"],
        backend_online=raw["backend_online"],
        overall_status=raw["overall_status"],
        error_message=raw["error_message"],
        services={k: EndpointDiagnostic(**v) for k, v in raw["services"].items()},
        model_info=raw["model_info"],
    )
    render_agent_view(snap)


def test_combined_mode_hides_qa_controls_and_only_exposes_direct_combined_option() -> None:
    """Verify explicit dropdown is removed and Q&A controls are hidden in Combined Document Analysis mode."""
    assert [w[0] for w in EXPLICIT_AGENT_WORKFLOWS] == ["combined_document_analysis"]

    at = AppTest.from_function(_agent_controls_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_mode"] = "Combined Document Analysis"
    at.run(timeout=20)
    assert not at.exception

    radios = [r for r in at.radio if r.key == "agent_route_mode"]
    assert len(radios) == 1
    assert list(radios[0].options) == ["Natural Language Request", "Combined Document Analysis"]
    # Explicit workflow dropdown, Q&A query box, and saved-doc dropdown MUST NOT render in Combined mode
    assert not any(sb.key == "agent_explicit_intent" for sb in at.selectbox)
    assert not any(ti.key == "agent_query_input" for ti in at.text_input)
    assert not any(sb.key == "agent_doc_sel" for sb in at.selectbox)
    # Full checkbox label is intact and present
    chk = [c for c in at.checkbox if c.key == "agent_inc_summary"]
    assert len(chk) == 1
    assert chk[0].label == "Include AI Summary (requires second approval)"


def test_nl_qa_hides_upload_and_summary_and_switching_modes_clears_stale_state() -> None:
    """Verify NL Q&A instructions show only Q&A controls and switching mode clears stale workflow state."""
    at = AppTest.from_function(_agent_controls_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_mode"] = "Natural Language Request"
    at.session_state["_test_nl"] = "What is the total amount due on my saved invoice?"
    at.session_state["_test_wf"] = {
        "workflow_id": "wf-old-stale",
        "status": "completed",
        "detected_intent": "document_classification",
        "executed_tools": ["classify_document"],
    }
    at.run(timeout=20)
    assert not at.exception

    # Q&A controls visible; document upload, paste text, masking style, and AI summary checkbox hidden
    assert any(ti.key == "agent_query_input" for ti in at.text_input)
    assert any(sb.key == "agent_doc_sel" for sb in at.selectbox)
    assert not any(ta.key == "agent_raw_text_input" for ta in at.text_area)
    assert not any(c.key == "agent_inc_summary" for c in at.checkbox)

    # Switch to Combined Document Analysis -> stale workflow state & NL text must clear
    at.radio[0].set_value("Combined Document Analysis").run(timeout=20)
    assert not at.exception
    assert at.session_state["agent_workflow"] is None
    assert at.session_state["agent_review"] is None


# ---------------------------------------------------------------------------
# 2 & 5. Task-Specific Timelines, No Post-Completion "Running", Human Tool Labels
# ---------------------------------------------------------------------------


def test_task_specific_timelines_never_show_running_after_completion() -> None:
    """Verify completed/partial tasks build task-specific timelines with zero 'running' steps."""
    qa_wf = {
        "workflow_id": "ag-qa-1",
        "status": "completed",
        "detected_intent": "grounded_question_answering",
        "executed_tools": ["prepare_document_qa", "authorize_rag_qa"],
        "qa_result": {"answer_status": "answered", "answer": "Due is 500.00.", "citations": []},
    }
    steps, pct, lbl = _build_agent_timeline(qa_wf)
    assert pct == 100
    assert lbl == "Completed"
    assert [s["status"] for s in steps] == ["completed", "completed", "completed", "completed"]
    assert all(s["status"] != "running" for s in steps)
    assert "Review & Approve AI Response" in [s["title"] for s in steps]
    assert "Review & Approve AI Summary" not in [s["title"] for s in steps]

    mask_wf = {
        "workflow_id": "ag-mask-1",
        "status": "completed",
        "detected_intent": "privacy_masking",
        "executed_tools": ["mask_pii"],
        "pii_result": {"total_masked_entities": 2, "masked_text": "Hello [PERSON]"},
    }
    m_steps, m_pct, _ = _build_agent_timeline(mask_wf)
    assert m_pct == 100
    assert [s["title"] for s in m_steps] == ["Confirm Task", "Scan for Sensitive Information", "Mask Sensitive Information"]
    assert all(s["status"] == "completed" for s in m_steps)

    # Verify technical tool name never leaks raw as "Prepare Document Qa"
    actions = _humanize_tool_actions(["prepare_document_qa", "list_documents", "validate_document"])
    assert "Prepare Document Qa" not in actions
    assert actions[0] == "Searched saved documents & prepared excerpts for review"


# ---------------------------------------------------------------------------
# 3 & 5. Privacy Statistics Accuracy & Usable Privacy-Only Output
# ---------------------------------------------------------------------------


def test_prepare_document_qa_distinguishes_saved_premasked_content_from_question_pii() -> None:
    """Verify _tool_prepare_document_qa populates saved-chunk vs question privacy stats without zeros for missing stats."""
    prep = PreparedRAGAnswerRequest(
        preparation_id="ragqa_test1",
        owner_id="u1",
        sanitized_question="What did [PERSON] pay?",
        sanitized_context="Invoice total 500.00",
        proposed_outbound_payload="OPERATION: rag_grounded_qa\nQUESTION:\nWhat did [PERSON] pay?",
        payload_sha256="a" * 64,
        question_sha256="b" * 64,
        context_sha256="c" * 64,
        document_ids=["doc-1"],
        document_content_hashes={"doc-1": "d" * 64},
        retrieved_chunks=[],
        retrieval_statistics=RetrievalStatistics(
            candidates_retrieved=2,
            candidates_above_threshold=2,
            deduplicated_chunks_kept=2,
            total_context_chars=120,
            min_relevance_threshold=0.3,
            max_context_chars=4000,
            top_k=5,
            retrieval_time_ms=4.0,
        ),
        has_sufficient_evidence=True,
        created_at_monotonic=0.0,
        expires_at_monotonic=9999999.0,
        question_detected_entities=1,
        question_masked_entities=1,
        question_uncertain_detections=0,
        chunk_additional_redactions=0,
        retrieved_chunks_count=2,
    )
    fake_qa_svc = MagicMock()
    fake_qa_svc.prepare_qa_request.return_value = prep
    fake_pii_bundle = MagicMock(model=None, tokenizer=None)
    fake_services = MagicMock(spec=AgentServiceContainer)
    fake_services.get_pii_bundle.return_value = fake_pii_bundle
    fake_services.get_rag_qa_service.return_value = fake_qa_svc

    state = AgentWorkflowState(
        workflow_id="ag-qa-stat",
        trusted_scope=TrustedAgentContext(workflow_id="ag-qa-stat", owner_id="u1"),
        user_intent="grounded_question_answering",
        created_at_monotonic=0.0,
        updated_at_monotonic=0.0,
    )
    _tool_prepare_document_qa(
        PrepareDocumentQAInput(question="What did Aarav pay?"),
        state,
        AgentArtifactStore(),
        fake_services,
    )
    prs = state.privacy_review_status
    assert prs.privacy_scope == "saved_documents_qa"
    assert prs.previously_masked_content is True
    assert prs.saved_chunks_reviewed == 2
    assert prs.stats_available is True
    assert prs.newly_detected_in_question == 1
    assert prs.newly_masked_in_question == 1


def test_agent_privacy_only_workflow_shows_usable_masked_text_and_qa_distinction() -> None:
    """Verify privacy masking shows usable masked output + download and Q&A distinguishes saved vs new PII."""
    # 1. Privacy masking workflow output
    at = AppTest.from_function(_agent_controls_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_mode"] = "Natural Language Request"
    at.session_state["_test_nl"] = "Mask sensitive details in this text"
    at.session_state["_test_wf"] = {
        "workflow_id": "ag-mask-ui",
        "status": "completed",
        "detected_intent": "privacy_masking",
        "executed_tools": ["mask_pii"],
        "privacy_review_status": {
            "pii_inspected": True,
            "pii_masked": True,
            "privacy_scope": "document",
            "stats_available": True,
            "total_entities_detected": 2,
            "total_entities_masked": 2,
            "uncertain_detections": 0,
            "review_required": True,
        },
        "pii_result": {
            "mode": "entity_replacement",
            "total_masked_entities": 2,
            "entity_counts_by_category": {"PERSON": 1, "EMAIL_ADDRESS": 1},
            "uncertain_detections": 0,
            "review_required": True,
            "masked_text": "Contact [PERSON] at [EMAIL_ADDRESS].",
        },
    }
    at.run(timeout=20)
    assert not at.exception
    txt = _collect_text(at)
    assert "Masked Document Text" in txt
    assert "Contact [PERSON] at [EMAIL_ADDRESS]." in txt

    # 2. Saved-doc Q&A privacy display without misleading 0/0 document counts
    at_qa = AppTest.from_function(_agent_controls_runner)
    at_qa.session_state["_test_snap"] = _make_snapshot_dict()
    at_qa.session_state["_test_mode"] = "Natural Language Request"
    at_qa.session_state["_test_nl"] = "What is the due amount?"
    at_qa.session_state["_test_wf"] = {
        "workflow_id": "ag-qa-ui",
        "status": "completed",
        "detected_intent": "grounded_question_answering",
        "executed_tools": ["prepare_document_qa", "authorize_rag_qa"],
        "privacy_review_status": {
            "pii_inspected": True,
            "pii_masked": True,
            "privacy_scope": "saved_documents_qa",
            "previously_masked_content": True,
            "saved_chunks_reviewed": 3,
            "stats_available": True,
            "newly_detected_in_question": 1,
            "newly_masked_in_question": 1,
            "uncertain_in_question": 0,
        },
        "qa_result": {
            "answer_status": "answered",
            "answer": "The invoice total is 500.00.",
            "citations": [],
        },
    }
    at_qa.run(timeout=20)
    assert not at_qa.exception
    qa_txt = _collect_text(at_qa)
    assert "Saved Document & Question Privacy Check" in qa_txt
    assert "Previously masked when saved (3 excerpt(s) checked)" in qa_txt
    assert "New Sensitive Items In Question" in qa_txt
    assert "New Items Masked In Question" in qa_txt


def test_missing_privacy_stats_render_not_reported_instead_of_zero() -> None:
    """Verify missing privacy counts never substitute misleading zero values."""
    at = AppTest.from_function(_agent_controls_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_mode"] = "Combined Document Analysis"
    at.session_state["_test_wf"] = {
        "workflow_id": "ag-missing-stats",
        "status": "completed",
        "detected_intent": "combined_document_analysis",
        "executed_tools": ["classify_document", "prepare_document_analysis"],
        "privacy_review_status": {
            "pii_inspected": True,
            "pii_masked": True,
            "privacy_scope": "document",
            "stats_available": False,
        },
    }
    at.run(timeout=20)
    assert not at.exception
    txt = _collect_text(at)
    assert "Not reported" in txt


# ---------------------------------------------------------------------------
# 5b. Identical Document Evidence Alignment Determinism
# ---------------------------------------------------------------------------


def test_validator_evidence_alignment_handles_dates_currency_and_unicode_consistently() -> None:
    """Verify identical documents pass evidence alignment cleanly despite hyphenated dates, currency symbols, or Unicode dashes."""
    auth_text = (
        "Seller: Acme Corp., Pvt. Ltd.\n"
        "Invoice No: INV\u20132026\u201301\n"
        "Date: 12-Jan-2026\n"
        "Total: \u20b91,180.00\n"
    )
    ext = DocumentExtractionResponse(
        document_type="Invoice",
        extraction_status="completed",
        extracted_fields={
            "seller_name": "Acme Corp Pvt Ltd",
            "invoice_reference": "INV-2026-01",
            "invoice_date": "2026-01-12",
            "currency": "INR",
            "subtotal": "1000.00",
            "tax": "180.00",
            "total_amount": "1180.00",
            "line_items": [{"description": "Audit", "quantity": "1", "unit_price": "1000.00", "amount": "1000.00"}],
        },
        supporting_evidence=[
            {"field_name": "seller_name", "evidence_quote": "Seller: Acme Corp., Pvt. Ltd."},
            {"field_name": "invoice_reference", "evidence_quote": "Invoice No: INV-2026-01"},
            {"field_name": "invoice_date", "evidence_quote": "Date: 12-Jan-2026"},
            {"field_name": "currency", "evidence_quote": "Total: \u20b91,180.00"},
            {"field_name": "total_amount", "evidence_quote": "Total: \u20b91,180.00"},
        ],
        classification_source="stage1_ml_accepted",
        processing_time_ms=10.0,
    )
    val = DocumentValidationService().validate(ext, authorized_text=auth_text)
    assert val.evidence_verification_passed is True
    failed_ev = [c for c in val.validation_checks if c.check_id.startswith("evidence_alignment_") and c.status == "failed"]
    assert failed_ev == []

    # Ensure fabricated currency mismatch STILL fails (validation never weakened)
    bad_ext = ext.model_copy(
        update={
            "extracted_fields": {**ext.extracted_fields, "currency": "USD"},
        }
    )
    bad_val = DocumentValidationService().validate(bad_ext, authorized_text=auth_text)
    assert bad_val.evidence_verification_passed is False
