"""Phase 2 — Intelligent Workflow UI/UX Refinement focused verification tests."""

from __future__ import annotations

import html
from typing import Any
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

from frontend.config import EXPLICIT_AGENT_WORKFLOWS, PAGE_MAP
from ml.agents.nodes import TransientRuntimeStore, TransientWorkflowRuntime, make_graph_nodes
from ml.agents.schemas import (
    AgentWorkflowState,
    DocumentReferenceState,
    PendingHumanApprovalState,
    TrustedAgentContext,
)
from ml.agents.tools import (
    AgentArtifactStore,
    AgentServiceContainer,
    PrepareDocumentAnalysisInput,
    _tool_prepare_document_analysis,
)
from ml.genai.workflow import WorkflowPIIMaskingResult


def _make_snapshot_dict() -> dict[str, Any]:
    return {
        "base_url": "http://127.0.0.1:8000",
        "checked_at_utc": "2026-12-15 06:00:00 UTC",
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


def _collect_all_markdown(at: AppTest) -> str:
    parts: list[str] = []
    for block_list in (at.markdown, at.caption, at.text, at.subheader, at.header, at.title):
        for el in block_list:
            parts.append(str(getattr(el, "value", "") or ""))
    return html.unescape("\n".join(parts))


# ---------------------------------------------------------------------------
# 1. Backend Reporting Fixes (Masked Counts + Checkpoint B Timeline)
# ---------------------------------------------------------------------------


def test_prepare_document_analysis_populates_privacy_review_counts() -> None:
    """Verify _tool_prepare_document_analysis populates detected/masked/review counts from internal state."""
    fake_mask_res = WorkflowPIIMaskingResult(
        mode="type_placeholder",
        detection_mode="hybrid_document_aware",
        total_detected_entities=4,
        total_masked_entities=3,
        entity_counts_by_category={"PERSON": 2, "EMAIL_ADDRESS": 1},
        supplemental_indian_pii_counts={},
        uncertain_detections=1,
        review_required=True,
        review_reasons=["low_confidence_span"],
        processing_time_ms=12.5,
        disclaimer="Automated detection.",
    )
    fake_prep = MagicMock()
    fake_prep.sanitized_text = "Invoice for [PERSON] on 2026-12-01 Total 120.00"
    fake_prep.payload_sha256 = "a" * 64
    fake_prep.stage2_masked_count = 3
    fake_prep.external_ref_masked_count = 0
    fake_prep.privacy_warnings = []
    fake_prep.blocking_privacy_concerns = []

    fake_oc = MagicMock()
    fake_oc.final_label = "Invoice"
    fake_oc.candidate_known_class = "Invoice"
    fake_oc.estimated_confidence = 0.91
    fake_oc.probability_margin = 0.72
    fake_oc.accepted = True
    fake_oc.rejection_reasons = []
    fake_oc.manual_review_recommended = False

    fake_wf_resp = MagicMock()
    fake_wf_resp.request_id = "wf-internal-1"
    fake_wf_resp.original_classification = fake_oc
    fake_wf_resp.selected_document_type = "Invoice"
    fake_wf_resp.classification_source = "stage1_v2"
    fake_wf_resp.workflow_status = "awaiting_privacy_review"

    fake_internal = MagicMock()
    fake_internal.prepared_external = fake_prep
    fake_internal.pii_masking_result = fake_mask_res

    fake_svc = MagicMock()
    fake_svc.start_analysis.return_value = fake_wf_resp
    fake_svc._resolve_state.return_value = fake_internal

    mock_container = MagicMock(spec=AgentServiceContainer)
    mock_container.get_analysis_service.return_value = fake_svc

    state = AgentWorkflowState(
        workflow_id="ag-1",
        trusted_scope=TrustedAgentContext(workflow_id="ag-1", owner_id="u-1"),
        user_intent="combined_document_analysis",
        document_references=[
            DocumentReferenceState(
                document_ref_id="doc_ref_1",
                document_name="inv.pdf",
                source_sha256="b" * 64,
            )
        ],
        created_at_monotonic=0.0,
        updated_at_monotonic=0.0,
    )
    store = AgentArtifactStore()
    _, entry = store.get_or_create(state, doc_ref_id="doc_ref_1", document_name="inv.pdf")
    entry.raw_text = "Invoice for Aarav Mehta on 2026-12-01 Total 120.00"

    _tool_prepare_document_analysis(
        PrepareDocumentAnalysisInput(document_ref_id="doc_ref_1"),
        state,
        store,
        mock_container,
    )

    assert state.privacy_review_status.pii_inspected is True
    assert state.privacy_review_status.pii_masked is True
    assert state.privacy_review_status.total_entities_detected == 4
    assert state.privacy_review_status.total_entities_masked == 3
    assert state.privacy_review_status.uncertain_detections == 1
    assert state.privacy_review_status.review_required is True


def test_checkpoint_b_resume_records_executed_tools_for_timeline() -> None:
    """Verify Checkpoint B approval records authorize_checkpoint_b and generate_summary in executed_tools."""
    fake_summary = MagicMock()
    fake_summary.model_dump.return_value = {
        "summarization_status": "completed",
        "ai_summary": {"document_title": "Invoice Summary", "concise_summary": "Total due is 120.00."},
    }
    fake_wf_resp = MagicMock()
    fake_wf_resp.document_summary = fake_summary
    fake_wf_resp.warnings = []
    fake_wf_resp.workflow_status = "completed"

    fake_analysis_svc = MagicMock()
    fake_analysis_svc.resume_for_summary.return_value = fake_wf_resp

    registry = MagicMock()
    registry.services = MagicMock()
    registry.services.get_analysis_service.return_value = fake_analysis_svc

    rt_state = AgentWorkflowState(
        workflow_id="ag-cpb",
        trusted_scope=TrustedAgentContext(workflow_id="ag-cpb", owner_id="u1"),
        user_intent="combined_document_analysis",
        status="awaiting_approval",
        pending_human_approval=PendingHumanApprovalState(
            gate_type="stage3_checkpoint_b",
            reference_id="wf-3",
            permitted_operation="summarization",
            payload_sha256="c" * 64,
            sanitized_preview="Verified invoice facts",
            reason="Summary authorization",
        ),
        created_at_monotonic=0.0,
        updated_at_monotonic=0.0,
    )
    rt_store = TransientRuntimeStore()
    rt = TransientWorkflowRuntime(
        workflow_id="ag-cpb",
        thread_id="th-cpb",
        owner_id="u1",
        session_id=None,
        auth_verified=True,
        agent_state=rt_state,
        stage3_analysis_workflow_id="wf-3",
        include_summary_checkpoint=True,
    )
    rt.operation_outputs["_last_resume_payload"] = {
        "caller_owner_id": "u1",
        "expected_payload_sha256": "c" * 64,
        "approved": True,
    }
    rt_store.put(rt)

    nodes = make_graph_nodes(registry=registry, runtime_store=rt_store)
    out = nodes["resume_authorized_operations"](
        {
            "workflow_id": "ag-cpb",
            "executed_tools": [
                "classify_document",
                "prepare_document_analysis",
                "authorize_checkpoint_a",
                "extract_and_validate",
            ],
            "status": "awaiting_approval",
        }
    )
    assert "authorize_checkpoint_b" in out["executed_tools"]
    assert "generate_summary" in out["executed_tools"]
    assert out["status"] == "completed"


# ---------------------------------------------------------------------------
# 2. Document Analysis UI & Shared Extraction / Validation Panels
# ---------------------------------------------------------------------------


def _analysis_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.analysis import render_analysis_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["analysis_workflow_token"] = "wf-tok"
    st.session_state["analysis_workflow"] = st.session_state.get("_test_wf")
    st.session_state["analysis_review"] = st.session_state.get("_test_rev")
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
    render_analysis_view(snap)


def test_analysis_page_hides_technical_clutter_and_renders_tables() -> None:
    """Verify Analysis hides workflow IDs, JSON dumps, and renders invoice tables & validation counts."""
    at = AppTest.from_function(_analysis_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_wf"] = {
        "workflow_id": "wf-secret-999",
        "workflow_status": "awaiting_privacy_review",
        "selected_document_type": "Invoice",
        "classification_source": "stage1_v2",
        "completed_steps": ["stage1", "stage2"],
        "warnings": ["advisory 1", "advisory 2"],
        "structured_extraction": {
            "document_type": "Invoice",
            "extraction_status": "completed",
            "model_version": "gemini-3.5-flash-lite",
            "classification_source": "stage1",
            "authorization_sha256": "deadbeef" * 8,
            "processing_time_ms": 420.5,
            "extracted_fields": {
                "vendor_name": "Northstar Supplies",
                "invoice_number": "INV-2026-88",
                "total_amount": "240.00",
                "line_items": [
                    {"description": "Paper Ream", "quantity": 2, "unit_price": "20.00", "line_total": "40.00"},
                    {"description": "Toner Cartridge", "quantity": 1, "unit_price": "200.00", "line_total": "200.00"},
                ],
            },
            "missing_fields": ["due_date"],
            "masked_fields": ["recipient_name"],
            "ambiguous_fields": [],
            "supporting_evidence": [{"field_name": "total_amount", "evidence_quote": "Total: 240.00"}],
        },
        "validation_result": {
            "document_type": "Invoice",
            "validation_status": "consistent",
            "checks_passed": 2,
            "checks_failed": 0,
            "checks_not_checkable": 1,
            "checks_warning": 0,
            "rounding_tolerance_used": "0.02",
            "processing_time_ms": 2.4,
            "non_authenticity_disclaimer": "Checks verify internal math and dates only, not document authenticity.",
            "validation_checks": [
                {"check_id": "INV_CHK_01", "field": "total_amount", "status": "passed", "severity": "info", "message": "Subtotal plus tax equals total."},
                {"check_id": "INV_CHK_02", "field": "line_items", "status": "passed", "severity": "info", "message": "Line items sum matches subtotal."},
                {"check_id": "INV_CHK_03", "field": "due_date", "status": "not_checkable", "severity": "warning", "message": "Due date not present."},
            ],
        },
        "document_summary": {
            "summarization_status": "completed",
            "ai_summary": {
                "document_title": "Northstar Supplies Invoice",
                "concise_summary": "Invoice for 240.00 across 2 items.",
                "key_information": ["Total amount: 240.00"],
                "important_dates": [],
                "contextual_warnings": [],
                "recommended_review_actions": ["Verify due date"],
            },
        },
    }
    at.session_state["_test_rev"] = {
        "workflow_id": "wf-secret-999",
        "checkpoint": "checkpoint_a",
        "permitted_operation": "extraction",
        "payload_sha256": "f" * 64,
        "proposed_outbound_payload": "Sanitized invoice text for INV-2026-88",
        "privacy_warnings": ["No automated PII check is 100% complete."],
    }
    at.run(timeout=20)
    assert not at.exception
    text = _collect_all_markdown(at)
    assert "wf-secret-999" not in text
    assert "Review & Approve Document Analysis" in text
    assert "Information to Be Shared with AI" in text
    assert "Privacy Reminder" in text
    assert "Workflow Advisory" not in text
    assert "Operation:" not in text
    assert "Document Validation" in text
    assert "Subtotal plus tax equals total." in text
    assert "INV_CHK_01" not in text
    assert "gemini-3.5-flash-lite" not in text
    assert "deadbeef" not in text
    assert len(at.dataframe) == 1
    expander_labels = [e.label for e in at.expander]
    assert not any("Raw" in lbl for lbl in expander_labels)
    assert not any("Technical Quality" in lbl for lbl in expander_labels)
    assert any("View Source Evidence" in lbl for lbl in expander_labels)
    assert any(b.key and b.key.startswith("analysis_approve_") for b in at.button)


# ---------------------------------------------------------------------------
# 3. Document Library (IST, Renamed Controls, Top-K=5, Hidden IDs)
# ---------------------------------------------------------------------------


def _library_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.library import render_library_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["library_docs"] = [
        {
            "document_id": "doc-uuid-secret-111",
            "document_name": "tuition_receipt.pdf",
            "document_category": "Receipt",
            "chunk_count": 3,
            "created_at": "2026-12-15T05:50:35Z",
        }
    ]
    st.session_state["library_selected_doc_id"] = "doc-uuid-secret-111"
    st.session_state["library_selected_doc_detail"] = {
        "document_id": "doc-uuid-secret-111",
        "document_name": "tuition_receipt.pdf",
        "document_category": "Receipt",
        "chunk_count": 3,
        "content_hash": "abc" * 20,
        "created_at": "2026-12-15T05:50:35Z",
    }
    st.session_state["library_index_result"] = {
        "is_duplicate": True,
        "pii_entities_masked": 2,
        "embedding_model": "all-MiniLM-L6-v2",
        "document": {"document_id": "doc-uuid-secret-111", "document_name": "tuition_receipt.pdf", "document_category": "Receipt"},
    }
    st.session_state["library_search_results"] = {
        "has_sufficient_evidence": True,
        "matches": [
            {"document_name": "tuition_receipt.pdf", "page_number": 1, "chunk_index": 2, "similarity_score": 0.87, "chunk_text": "Paid 5000 INR"}
        ],
    }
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
    render_library_view(snap)


def test_library_page_ist_formatting_and_cleaned_labels() -> None:
    """Verify Library uses IST timestamps, top_k=5 default (no widget), and non-technical labels."""
    at = AppTest.from_function(_library_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.run(timeout=20)
    assert not at.exception
    text = _collect_all_markdown(at)
    assert "Your Document Privacy" in text
    assert "My Documents (1)" in text
    assert "Document Details" in text
    assert "Saved to Library" in text
    assert "15 Dec 2026, 11:20 AM IST" in text
    assert "Chunks Stored" not in text
    assert "Owned Record" not in text
    assert "doc-uuid-secret-111" not in text
    assert "all-MiniLM-L6-v2" not in text
    assert len(at.number_input) == 0  # Top-K widget removed
    button_labels = [b.label for b in at.button]
    assert "Protect & Save Document" in button_labels
    assert "Search" in button_labels
    expander_labels = [e.label for e in at.expander]
    assert not any("Hashes" in lbl or "Technical Quality" in lbl for lbl in expander_labels)


# ---------------------------------------------------------------------------
# 4. AI Chatbot (Filters, Clean Citations, No [answered] Prefix)
# ---------------------------------------------------------------------------


def _chatbot_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.chatbot import render_chatbot_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["library_docs"] = [
        {"document_id": "doc-uuid-abc123", "document_name": "campus_invoice.pdf", "document_category": "Invoice"}
    ]
    st.session_state["chat_pending_prep"] = {
        "preparation_id": "prep-999",
        "payload_sha256": "e" * 64,
        "has_sufficient_evidence": True,
        "proposed_outbound_payload": "Question: What is total due?\nContext: Total Due: 450.00",
        "privacy_warnings": ["Internal warning"],
    }
    st.session_state["chat_history"] = [
        {"role": "user", "content": "What is the total due?"},
        {
            "role": "assistant",
            "content": "The total amount due is 450.00.",
            "citations": [
                {"document_name": "campus_invoice.pdf", "chunk_id": "chk-secret-77", "page_number": 2, "supporting_quote": "Total Due: 450.00"}
            ],
            "conflict_notice": "Two invoices report different totals (450.00 vs 400.00).",
        },
    ]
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
    render_chatbot_view(snap)


def test_chatbot_page_clean_gate_citations_and_filters() -> None:
    """Verify Chatbot removes Top-K slider, chunk IDs, status prefixes, and advisory box."""
    at = AppTest.from_function(_chatbot_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.run(timeout=20)
    assert not at.exception
    text = _collect_all_markdown(at)
    assert "Review & Approve AI Response" in text
    assert "Information to Be Shared with AI" in text
    assert "The total amount due is 450.00." in text
    assert "[answered]" not in text
    assert "Answer Grounding Advisories" not in text
    assert "Conflicting Information Found" in text
    assert "chk-secret-77" not in text
    assert "doc-uuid-abc123" not in text
    assert len(at.slider) == 0  # Top-K slider removed
    btn_labels = [b.label for b in at.button]
    assert "Prepare Privacy-Reviewed Question" in btn_labels
    assert "Clear Thread" in btn_labels


# ---------------------------------------------------------------------------
# 5. AI Agent (4 Explicit Intents, Accurate Confidence/Counts, Checkpoint B Timeline)
# ---------------------------------------------------------------------------


def _agent_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.agent import render_agent_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["library_docs"] = []
    st.session_state["agent_route_mode"] = st.session_state.get("_test_route_mode", "Explicit Operation Selection")
    st.session_state["agent_workflow"] = st.session_state.get("_test_agent_wf")
    st.session_state["agent_review"] = st.session_state.get("_test_agent_rev")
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


def test_agent_page_explicit_options_and_reporting_accuracy() -> None:
    """Verify Agent displays 4 explicit tasks, estimated_confidence, masked counts, and Checkpoint B timeline."""
    at = AppTest.from_function(_agent_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.session_state["_test_route_mode"] = "Explicit Operation Selection"
    at.session_state["_test_agent_wf"] = {
        "workflow_id": "ag-secret-55",
        "status": "completed",
        "detected_intent": "combined_document_analysis",
        "executed_tools": [
            "classify_document",
            "prepare_document_analysis",
            "authorize_checkpoint_a",
            "extract_and_validate",
            "authorize_checkpoint_b",
            "generate_summary",
        ],
        "classification_result": {
            "predicted_label": "Invoice",
            "estimated_confidence": 0.875,
            "accepted": True,
        },
        "privacy_review_status": {
            "pii_inspected": True,
            "pii_masked": True,
            "total_entities_detected": 5,
            "total_entities_masked": 4,
            "uncertain_detections": 1,
            "review_required": True,
        },
        "extraction_result": {
            "document_type": "Invoice",
            "extraction_status": "completed",
            "extracted_fields": {
                "vendor_name": "Acme Corp",
                "total_amount": "150.00",
                "line_items": [{"description": "Service Fee", "line_total": "150.00"}],
            },
        },
        "validation_result": {
            "document_type": "Invoice",
            "validation_status": "consistent",
            "checks_passed": 1,
            "checks_failed": 0,
            "checks_not_checkable": 0,
            "validation_checks": [{"check_id": "C1", "field": "total_amount", "status": "passed", "message": "Totals match."}],
        },
        "summary_result": {
            "summarization_status": "completed",
            "ai_summary": {
                "document_title": "Acme Invoice",
                "concise_summary": "Acme Corp invoice for 150.00.",
                "key_information": ["Total: 150.00"],
                "contextual_warnings": ["Verify due date before payment."],
            },
        },
    }
    at.run(timeout=20)
    assert not at.exception
    text = _collect_all_markdown(at)
    assert "ag-secret-55" not in text
    assert "Agent Workflow Progress" in text
    assert "AI Agent Overview" in text
    assert "Task Summary" in text
    assert "Selected Task" in text
    assert "Task Status" in text
    assert "Actions Performed" in text
    assert "87.5%" in text  # Fixed estimated_confidence mapping
    assert "Sensitive Items Detected" in text and "5" in text
    assert "Sensitive Items Masked" in text and "4" in text  # Fixed masked entity count
    assert "Review & Approve AI Summary" in text  # Fixed Checkpoint B timeline step
    assert "Generate AI Summary" in text
    assert "max_attempts" not in text
    assert "Routing Mode" not in text
    assert len(at.dataframe) == 1
    assert len(EXPLICIT_AGENT_WORKFLOWS) == 1
    assert EXPLICIT_AGENT_WORKFLOWS[0][0] == "combined_document_analysis"
    route_radios = [r for r in at.radio if r.key == "agent_route_mode"]
    assert len(route_radios) == 1
    assert list(route_radios[0].options) == ["Natural Language Request", "Combined Document Analysis"]
    assert route_radios[0].value == "Combined Document Analysis"
    expander_labels = [e.label for e in at.expander]
    assert not any("Raw" in lbl or "Technical Quality" in lbl for lbl in expander_labels)


# ---------------------------------------------------------------------------
# 6. All 9 Views Smoke-Render Without Exceptions
# ---------------------------------------------------------------------------


def _all_pages_smoke_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views import (
        render_agent_view,
        render_analysis_view,
        render_auth_view,
        render_chatbot_view,
        render_classification_view,
        render_dashboard_view,
        render_library_view,
        render_privacy_view,
        render_settings_view,
    )

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["auth_user"] = {"user_id": "u1", "full_name": "Aarav", "email": "aarav@example.edu", "preferred_masking_mode": "type_placeholder", "preferred_hybrid_profile": "hybrid_document_aware"}
    st.session_state["dashboard_summary"] = {"total_documents": 0, "total_chunks": 0, "total_history_events": 0, "total_pii_entities_masked": 0, "categories": [], "recent_history": []}
    st.session_state["library_docs"] = []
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

    render_auth_view(snap)
    render_dashboard_view(snap)
    render_classification_view(snap)
    render_privacy_view(snap)
    render_analysis_view(snap)
    render_library_view(snap)
    render_chatbot_view(snap)
    render_agent_view(snap)
    render_settings_view(snap)


def test_all_nine_pages_render_without_exceptions() -> None:
    """Verify every DocuMind page (Auth + 8 authenticated views) renders cleanly."""
    assert set(PAGE_MAP.keys()) == {"auth", "dashboard", "classification", "privacy", "analysis", "library", "chatbot", "agent", "settings"}
    at = AppTest.from_function(_all_pages_smoke_runner)
    at.session_state["_test_snap"] = _make_snapshot_dict()
    at.run(timeout=30)
    assert not at.exception
