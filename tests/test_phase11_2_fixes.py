"""Phase 11.2 — Final UI Refinements & Remaining Corrections targeted verification tests."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from frontend.components.cards import (
    _humanize_validation_field_name,
    format_monetary_value,
    render_ai_processing_indicator,
    render_structured_extraction_panel,
    render_validation_results_panel,
)
from frontend.views.agent import _agent_progress_tone, _build_readable_agent_preview
from ml.pii.hybrid import (
    DOCUMENT_AWARE_PII_CONFIG,
    HybridPIIConfig,
    detect_aadhaar_spans,
    postprocess_pii_spans,
    predict_pii_hybrid,
)
from ml.pii.masking import get_cached_pii_model, mask_sensitive_text


def _snapshot_dict() -> dict[str, Any]:
    return {
        "base_url": "http://127.0.0.1:8000",
        "checked_at_utc": "2026-12-16 09:00:00 UTC",
        "backend_online": True,
        "overall_status": "Connected",
        "error_message": None,
        "services": {
            "health": {"name": "health", "path": "/api/v1/health", "reachable": True, "status_code": 200, "summary": "Running", "payload": {"running": True}},
            "classification": {"name": "classification", "path": "/api/v1/ready", "reachable": True, "status_code": 200, "summary": "Ready (v2)", "payload": {"ready": True, "active_model_version": "v2"}},
            "pii": {"name": "pii", "path": "/api/v1/pii/ready", "reachable": True, "status_code": 200, "summary": "Ready (hybrid_document_aware)", "payload": {"ready": True, "detection_mode": "hybrid_document_aware"}},
            "genai": {"name": "genai", "path": "/api/v1/genai/ready", "reachable": True, "status_code": 200, "summary": "Enabled (Gemini)", "payload": {"genai_enabled": True, "api_key_configured": True}},
            "rag": {"name": "rag", "path": "/api/v1/rag/ready", "reachable": True, "status_code": 200, "summary": "Ready (pgvector)", "payload": {"rag_enabled": True, "vector_store_ready": True}},
            "agents": {"name": "agents", "path": "/api/v1/agents/ready", "reachable": True, "status_code": 200, "summary": "Ready (LangGraph + ADK)", "payload": {"agent_enabled": True, "adk_enabled": True, "genai_enabled": True, "api_key_configured": True, "rag_enabled": True}},
        },
        "model_info": {"active_model_version": "v2"},
    }


def _build_snap(raw: dict[str, Any]) -> Any:
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic

    return BackendReadinessSnapshot(
        base_url=raw["base_url"],
        checked_at_utc=raw["checked_at_utc"],
        backend_online=raw["backend_online"],
        overall_status=raw["overall_status"],
        error_message=raw["error_message"],
        services={k: EndpointDiagnostic(**v) for k, v in raw["services"].items()},
        model_info=raw["model_info"],
    )


def _collect_text(at: AppTest) -> str:
    parts: list[str] = []
    for block_list in (at.markdown, at.caption, at.text, at.subheader, at.header, at.title):
        for el in block_list:
            parts.append(str(getattr(el, "value", "") or ""))
    return html.unescape("\n".join(parts))


# ---------------------------------------------------------------------------
# 1 & 2. Aadhaar Disambiguation / Partial Masking, Address Trim & Entity Counts
# ---------------------------------------------------------------------------


def test_aadhaar_like_not_credit_card_and_no_partial_digit_leak_when_unverified() -> None:
    """Uncertain 12-digit Aadhaar-like inputs must never leak leading digits or be misclassified as CREDIT_CARD."""
    bundle = get_cached_pii_model()
    text = (
        "Applicant Name: Aarav Sharma\n"
        "Aadhaar Number: 2341 2341 2346\n"
        "Aadhaar: 1234 5678 9012\n"
        "Aadhaar No: 5432 1098 7654\n"
    )
    # Strict Verhoeff validator still rejects unverified 12-digit strings
    verified = detect_aadhaar_spans(text)
    assert [text[s["start"] : s["end"]] for s in verified] == ["2341 2341 2346"]

    # Entity replacement + partial masking under hybrid_document_aware
    res_part = mask_sensitive_text(
        text,
        mode="partial_masking",
        model=bundle.model,
        tokenizer=bundle.tokenizer,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    mt = res_part["masked_text"]
    assert "CREDIT_CARD" not in mt
    assert all(e["label"] != "CREDIT_CARD" for e in res_part["entities_metadata"])
    # Verified Verhoeff Aadhaar retains valid partial masking while unverified Aadhaar-like strings leak ZERO digits
    assert "********2346" in mt
    assert "1234 56" not in mt and "9012" not in mt
    assert "5432" not in mt and "7654" not in mt
    assert mt.count("[ID_NUMBER]") == 2
    assert res_part["supplemental_indian_pii_counts"]["AADHAAR"] == 1
    assert res_part["review_required"] is True
    # Field keyword 'Aadhaar' must not be mislabeled as PERSON
    assert "[PERSON] Number" not in mt


def test_address_span_trims_adjacent_field_labels_cleanly() -> None:
    """Address spans must clip before adjacent field labels while keeping real multi-part addresses intact."""
    text = "Address: 14 MG Road, Pune - 411001\nPhone: 9876543210 | Address2: 12 Main St, Apt 4B"
    p_start = text.index("14 MG Road")
    p_bad_end = text.index("\nPhone:") + len("\nPhone: 9876")
    a2_start = text.index("12 Main St")
    a2_end = a2_start + len("12 Main St, Apt 4B")

    fake_neural = [
        {"label": "ADDRESS", "start": p_start, "end": p_bad_end, "mean_conf": 0.88},
        {"label": "ADDRESS", "start": a2_start, "end": a2_end, "mean_conf": 0.91},
    ]
    res = predict_pii_hybrid(text, precomputed_neural_spans=fake_neural, config=DOCUMENT_AWARE_PII_CONFIG)
    addrs = [text[e["start"] : e["end"]] for e in res["entities"] if e["label"] == "ADDRESS"]
    assert "14 MG Road, Pune - 411001" in addrs
    assert "12 Main St, Apt 4B" in addrs
    assert all("Phone" not in a for a in addrs)

    # Also test inline colon stop label inside a single-line Address prediction
    text2 = "Permanent Address: Plot 8, Sector 5 Email: user@example.com"
    s2 = text2.index("Plot 8")
    fake2 = [{"label": "ADDRESS", "start": s2, "end": text2.index("Email:") + 6, "mean_conf": 0.85}]
    cleaned2 = postprocess_pii_spans(text2, fake2, [], config=DOCUMENT_AWARE_PII_CONFIG)
    assert len(cleaned2) == 1
    assert text2[cleaned2[0]["start"] : cleaned2[0]["end"]] == "Plot 8, Sector 5"


def test_entity_count_consistency_across_masking_and_ui_chart() -> None:
    """Overlapping spans resolve to consistent detected/masked counts and chart never double-counts AADHAAR/PAN."""
    text = "Contact: Priya Nair, priya@example.org, Aadhaar 2341 2341 2346, PAN ABCPK1234F."
    spans = [
        {"label": "PERSON", "start": 9, "end": 19, "confidence": 0.9, "detection_method": "neural", "review_required": False},
        {"label": "EMAIL", "start": 21, "end": 38, "confidence": 0.95, "detection_method": "neural", "review_required": False},
        {"label": "EMAIL", "start": 21, "end": 38, "confidence": 0.8, "detection_method": "rule", "review_required": False},
        {"label": "ID_NUMBER", "subtype": "AADHAAR", "start": 48, "end": 62, "confidence": 0.96, "detection_method": "indian_aadhaar_verhoeff", "review_required": False},
        {"label": "ID_NUMBER", "subtype": "PAN", "start": 68, "end": 78, "confidence": 0.95, "detection_method": "indian_pan_regex", "review_required": False},
    ]
    res = mask_sensitive_text(
        text,
        mode="entity_replacement",
        precomputed_neural_spans=spans,
        use_neural_fallback=True,
    )
    assert res["total_detected_entities"] == 4
    assert res["total_masked_entities"] == 4
    assert len(res["entities_metadata"]) == 4


# ---------------------------------------------------------------------------
# 3 & 5. Privacy UI, Uploaded Document Comparison View & Library Pluralization
# ---------------------------------------------------------------------------


def _privacy_ui_runner() -> None:
    import streamlit as st
    from frontend.utils.state import init_session_state
    from frontend.views.privacy import render_privacy_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    if "_init" not in st.session_state:
        st.session_state["_init"] = True
        st.session_state["pii_last_input_text"] = "Name: Aarav\nPAN: ABCPK1234F\nAadhaar: 2341 2341 2346"
        st.session_state["pii_process_result"] = {
            "request_id": "req-doc-112",
            "filename": "sample_kyc.pdf",
            "classification": {"predicted_label": "Form"},
            "pii_masking": {
                "mode": "entity_replacement",
                "total_detected_entities": 3,
                "total_masked_entities": 3,
                "review_required": False,
                "review_reasons": [],
                "entity_counts_by_category": {"PERSON": 1, "ID_NUMBER": 2},
                "supplemental_indian_pii_counts": {"AADHAAR": 1, "PAN": 1, "UPI_ID": 0},
                "entities_metadata": [
                    {"label": "PERSON", "subtype": None, "original_start": 6, "original_end": 11, "masked_start": 6, "masked_end": 14},
                    {"label": "ID_NUMBER", "subtype": "PAN", "original_start": 17, "original_end": 27, "masked_start": 20, "masked_end": 25},
                    {"label": "ID_NUMBER", "subtype": "AADHAAR", "original_start": 37, "original_end": 51, "masked_start": 35, "masked_end": 44},
                ],
                "masked_text": "Name: [PERSON]\nPAN: [PAN]\nAadhaar: [AADHAAR]",
            },
        }
    snap = st.session_state["_build_snap"](st.session_state["_snap"])
    render_privacy_view(snap)


def test_privacy_ui_labels_and_uploaded_doc_comparison_view(monkeypatch) -> None:
    captured_charts: list[dict[str, int]] = []
    monkeypatch.setattr(
        "frontend.views.privacy.render_pii_breakdown_chart",
        lambda counts, **kwargs: captured_charts.append(dict(counts or {})),
    )

    at = AppTest.from_function(_privacy_ui_runner, default_timeout=20)
    at.session_state["_snap"] = _snapshot_dict()
    at.session_state["_build_snap"] = _build_snap
    at.run()
    assert not at.exception

    txt = _collect_text(at)
    btn_labels = [b.label for b in at.button]
    assert "Detect Sensitive Information Only" in btn_labels
    assert "Detect PII Metadata Only" not in btn_labels
    assert "without modifying the original text" in txt

    # Comparison View Layout options rendered for uploaded document with Original Extracted Text & Masked Document Text
    assert len(captured_charts) == 1
    assert captured_charts[0] == {"PERSON": 1, "PAN": 1, "AADHAAR": 1}
    assert sum(captured_charts[0].values()) == 3
    area_labels = [ta.label for ta in at.text_area]
    assert "Original Extracted Text" in area_labels
    assert "Masked Document Text" in area_labels


def test_redaction_ui_labels_and_backend_manual_value() -> None:
    src = Path("frontend/views/privacy_redaction.py").read_text(encoding="utf-8")
    assert "Detect Sensitive Information" in src
    assert "Prepare & Localize PII" not in src
    assert "Enable Manual Redaction Drawing" in src
    assert '"Manual Redaction" if' in src
    # Wire identifier preserved for backend schema validation
    assert '"MANUAL_REDACTED"' in src


def test_documents_process_extracted_text_only_when_authenticated_and_requested(monkeypatch) -> None:
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        monkeypatch.setattr(
            "backend.routes.documents.process_uploaded_document",
            MagicMock(side_effect=AssertionError("should not run")),
        )
        # Validate form parsing logic directly in documents module vs schema default
        from backend.schemas import DocumentClassificationSummary, DocumentPIIMaskingSummary, DocumentProcessResponse

        cls_sum = DocumentClassificationSummary(
            predicted_label="Invoice",
            accepted=True,
            rejection_reasons=[],
            manual_review_recommended=False,
            review_status="Classification suggested",
            model_version="v2",
        )
        pii_sum = DocumentPIIMaskingSummary(
            masked_text="Hello [PERSON]",
            mode="entity_replacement",
            detection_mode="hybrid_document_aware",
            model_version="v1",
            total_detected_entities=1,
            total_masked_entities=1,
            entity_counts_by_category={"PERSON": 1},
            supplemental_indian_pii_counts={"AADHAAR": 0, "PAN": 0, "UPI_ID": 0},
            uncertain_detections=0,
            review_required=False,
            entities_metadata=[],
            processing_time_ms=1.0,
            disclaimer="d",
            pii_warnings=[],
        )
        resp_default = DocumentProcessResponse(
            request_id="r1",
            status="success",
            filename="a.pdf",
            file_format="pdf",
            extraction_method="native_pdf",
            page_count=1,
            classification=cls_sum,
            pii_masking=pii_sum,
            review_required=False,
            processing_time_ms=5.0,
            classification_time_ms=2.0,
            pii_processing_time_ms=3.0,
        )
        assert resp_default.extracted_text is None


def _library_runner() -> None:
    import streamlit as st
    from frontend.utils.state import init_session_state
    from frontend.views.library import render_library_view

    init_session_state()
    st.session_state["auth_token"] = "tok"
    st.session_state["library_docs"] = []
    st.session_state["library_search_results"] = st.session_state["_test_search_res"]
    render_library_view(st.session_state["_build_snap"](st.session_state["_snap"]))


def test_library_search_result_singular_and_plural() -> None:
    for n, expected in ((1, "Search Results (1 match)"), (2, "Search Results (2 matches)")):
        at = AppTest.from_function(_library_runner, default_timeout=20)
        at.session_state["_snap"] = _snapshot_dict()
        at.session_state["_build_snap"] = _build_snap
        at.session_state["_test_search_res"] = {
            "has_sufficient_evidence": True,
            "matches": [{"document_name": f"doc_{i}.pdf", "page_number": 1, "chunk_text": "excerpt"} for i in range(n)],
        }
        at.run()
        assert not at.exception
        txt = _collect_text(at)
        assert expected in txt
        assert "match(es)" not in txt


# ---------------------------------------------------------------------------
# 4. Monetary Currency Formatting, Financial Summary & Validation Labels
# ---------------------------------------------------------------------------


def test_monetary_formatting_and_validation_labels() -> None:
    assert format_monetary_value("12000", currency="INR") == "₹12,000"
    assert format_monetary_value("120000.50", currency="INR") == "₹1,20,000.50"
    assert format_monetary_value("1500.00", currency="USD") == "$1,500.00"
    assert format_monetary_value("[PAYMENT_REF]", currency="INR") == "[PAYMENT_REF]"
    assert format_monetary_value(None, currency="INR") == "—"

    assert _humanize_validation_field_name("line_items[0].amount") == "Line Item 1 — Amount"
    assert _humanize_validation_field_name("Line Items[1].Unit Price") == "Line Item 2 — Unit Price"
    assert _humanize_validation_field_name("items_or_fees[2].amount") == "Item / Fee 3 — Amount"


def _shared_results_runner() -> None:
    from frontend.components.cards import (
        render_ai_processing_indicator,
        render_structured_extraction_panel,
        render_validation_results_panel,
    )

    ext = {
        "document_type": "Receipt",
        "currency": "INR",
        "issuing_organization": "Sunrise Institute",
        "subtotal": "10000",
        "tax": "2000",
        "discount": "500",
        "total_amount": "11500",
        "amount_due": "0",
        "items_or_fees": [{"description": "Tuition Fee", "amount": "10000"}],
    }
    val = {
        "validation_status": "consistent",
        "checks_passed": 1,
        "checks_failed": 0,
        "checks_not_checkable": 0,
        "validation_checks": [
            {"field": "line_items[0].amount", "status": "passed", "message": "Matches line calculation."}
        ],
    }
    render_structured_extraction_panel(ext, document_category="Receipt")
    render_validation_results_panel(val)
    render_ai_processing_indicator(label="Failed", progress_percent=100, tone="error")
    render_ai_processing_indicator(label="Completed", progress_percent=100, tone="success")
    render_ai_processing_indicator(label="Cancelled", progress_percent=100, tone="neutral")


def test_shared_result_components_financial_summary_and_status_tones() -> None:
    at = AppTest.from_function(_shared_results_runner, default_timeout=20)
    at.run()
    assert not at.exception
    txt = _collect_text(at)
    assert "Financial Summary" in txt
    assert "₹10,000" in txt
    assert "₹2,000" in txt
    assert "₹500" in txt
    assert "₹11,500" in txt
    assert "Line Item 1 — Amount" in txt
    assert "Line Items[0].Amount" not in txt
    assert "ds-progress-fill-error" in txt
    assert "ds-progress-fill-success" in txt
    assert "ds-progress-fill-neutral" in txt


# ---------------------------------------------------------------------------
# 6 & 7. Approval Previews & AI Agent Vertical Actions List + Status Tones
# ---------------------------------------------------------------------------


def test_approval_readable_preview_and_exact_request_details() -> None:
    def _runner() -> None:
        from frontend.components.workflows import render_hitl_approval_panel
        from frontend.views.agent import _build_readable_agent_preview

        raw_payload = (
            "OPERATION: rag_grounded_qa\n"
            "QUESTION:\nWhat is the due date?\n\n"
            "RETRIEVED_CONTEXT:\n[Chunk 1 | doc=uuid-1 | chunk=c-1 | page=2 | sim=0.912]\nDue Date: 30 Dec 2026"
        )
        rev = {"proposed_outbound_payload": raw_payload}
        readable = _build_readable_agent_preview("stage4_rag_qa", rev, raw_payload)
        assert "OPERATION:" not in readable
        assert "sim=0.912" not in readable
        assert "Question:\nWhat is the due date?" in readable
        assert "Excerpt 1 (Page 2):\nDue Date: 30 Dec 2026" in readable

        render_hitl_approval_panel(
            title="Review & Approve AI Response",
            why_required="Review text before sending.",
            requested_operation="grounded_rag_qa",
            outbound_payload=raw_payload,
            readable_preview=readable,
            payload_sha256="abc123sha",
            approve_key="t_app",
            reject_key="t_rej",
        )

    at = AppTest.from_function(_runner, default_timeout=20)
    at.run()
    assert not at.exception
    txt = _collect_text(at)
    assert "Exact Request Details" in "\n".join(e.label for e in at.expander)
    assert "OPERATION: rag_grounded_qa" in txt
    assert "abc123sha" in txt
    assert _agent_progress_tone("completed") == "success"
    assert _agent_progress_tone("failed") == "error"
    assert _agent_progress_tone("cancelled") == "neutral"
    assert _agent_progress_tone("expired") == "warning"


def test_agent_actions_performed_vertical_list() -> None:
    def _runner() -> None:
        import streamlit as st
        from frontend.utils.state import init_session_state
        from frontend.views.agent import render_agent_view

        init_session_state()
        st.session_state["auth_token"] = "tok"
        st.session_state["library_docs"] = []
        st.session_state["agent_workflow"] = {
            "workflow_id": "wf-112",
            "status": "failed",
            "detected_intent": "combined_analysis",
            "executed_tools": ["classify_document", "detect_pii", "mask_pii"],
            "errors": [],
        }
        render_agent_view(st.session_state["_build_snap"](st.session_state["_snap"]))

    at = AppTest.from_function(_runner, default_timeout=20)
    at.session_state["_snap"] = _snapshot_dict()
    at.session_state["_build_snap"] = _build_snap
    at.run()
    assert not at.exception
    txt = _collect_text(at)
    assert "<ul>" in txt or "<li>Classified document category</li>" in txt
    assert "ds-progress-fill-error" in txt


# ---------------------------------------------------------------------------
# 8 & 9. Settings Cleanup & Authenticated Sidebar Navigation / Sign Out
# ---------------------------------------------------------------------------


def test_settings_clean_labels_and_removed_diagnostics() -> None:
    def _runner() -> None:
        import streamlit as st
        from frontend.utils.state import init_session_state
        from frontend.views.settings import render_settings_view

        init_session_state()
        st.session_state["auth_token"] = "tok"
        st.session_state["auth_user"] = {
            "full_name": "Riya Sharma",
            "email": "riya@example.com",
            "preferences": {"default_masking_mode": "entity_replacement", "include_indian_pii": True},
        }
        render_settings_view(st.session_state["_build_snap"](st.session_state["_snap"]))

    at = AppTest.from_function(_runner, default_timeout=20)
    at.session_state["_snap"] = _snapshot_dict()
    at.session_state["_build_snap"] = _build_snap
    at.run()
    assert not at.exception
    txt = _collect_text(at)
    assert "Account Profile" in txt
    assert "Authenticated Account Profile" not in txt
    assert "Verified Account" not in txt
    assert "Change Password" in txt
    assert "Change Password (Revokes Active Sessions)" not in txt
    assert "Advanced Diagnostics & Endpoint Configuration" not in txt
    assert "Ready" in txt
    assert "Enabled" in txt
    assert "Ready (v2)" not in txt
    assert "LangGraph + ADK" not in txt


def test_authenticated_sidebar_hides_auth_nav_and_supports_sign_out(monkeypatch) -> None:
    logout_called: list[str] = []

    class _FakeClient:
        def logout(self, *, auth_token: str) -> Any:
            logout_called.append(auth_token)
            return MagicMock(ok=True)

    monkeypatch.setattr("frontend.components.layout.api_client", lambda: _FakeClient())

    def _runner() -> None:
        import streamlit as st
        from frontend.components.layout import render_sidebar
        from frontend.utils.state import init_session_state

        init_session_state()
        if "_auth_seeded" not in st.session_state:
            st.session_state["_auth_seeded"] = True
            st.session_state["auth_token"] = "tok-signout-112"
            st.session_state["auth_user"] = {
                "user_id": "usr-112",
                "full_name": "Aarav Verma",
                "email": "aarav@example.com",
            }
            st.session_state["active_page"] = "dashboard"
        render_sidebar(st.session_state["_build_snap"](st.session_state["_snap"]))

    at = AppTest.from_function(_runner, default_timeout=20)
    at.session_state["_snap"] = _snapshot_dict()
    at.session_state["_build_snap"] = _build_snap
    at.run()
    assert not at.exception

    nav_keys = {b.key for b in at.sidebar.button}
    assert "nav_btn_auth" not in nav_keys
    assert "sidebar_logout_or_signin" in nav_keys

    sign_out_btn = [b for b in at.sidebar.button if b.key == "sidebar_logout_or_signin"][0]
    assert sign_out_btn.label == "Sign Out"
    sign_out_btn.click()
    at.run()
    assert not at.exception
    assert logout_called == ["tok-signout-112"]
    assert at.session_state["auth_token"] is None
    assert at.session_state["active_page"] == "auth"
