"""Stage 6 Phase 6.3 focused frontend-to-backend integration tests (Stages 1-6 via ASGI TestClient)."""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf as fitz
import httpx
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from psycopg import sql
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from backend.services.auth_service import AuthService
from ml.agents import ADKIntentRecommendationOutput, AgentSettings
from ml.genai import (
    EvidenceQuote,
    GeminiStructuredClient,
    GeminiSummaryOutput,
    GenAISettings,
    InvoiceExtraction,
)
from ml.rag import GeminiRAGCitationItem, GeminiRAGAnswerOutput, RAGSettings, initialize_database_schema
from ml.rag.database import get_db_connection

load_dotenv(".env")


def _resolve_test_dsn() -> str:
    dsn = os.environ.get("RAG_TEST_DATABASE_URL") or os.environ.get("RAG_DATABASE_URL")
    if not dsn:
        pytest.skip("PostgreSQL RAG_DATABASE_URL / RAG_TEST_DATABASE_URL not configured.")
    return dsn


def _pdf_bytes_from_lines(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in lines:
        page.insert_text((54, y), line, fontsize=11)
        y += 18
    buf = BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


@pytest.fixture()
def fullstack_asgi_env() -> Iterator[tuple[Any, TestClient, str]]:
    """Spin up full FastAPI app wired to isolated PostgreSQL schema + mocked Gemini/ADK responses."""
    dsn = _resolve_test_dsn()
    schema = f"test_s6int_{secrets.token_hex(4)}"

    class _FakeChatModel:
        def with_structured_output(self, schema_cls: Any, **_kwargs: Any) -> RunnableLambda:
            return RunnableLambda(lambda p: _mock_llm(p, schema_cls))

    def _mock_llm(prompt: Any, schema_cls: Any) -> Any:
        text = str(prompt)
        if schema_cls is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="INV-6301",
                currency="USD",
                subtotal="200.00",
                tax="20.00",
                total_amount="220.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Amount: $220.00")],
            )
        if schema_cls is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Orion Cloud Systems Invoice INV-6511",
                concise_summary="COMMERCIAL INVOICE with Subtotal $200.00, Tax $20.00, and Total Amount $220.00.",
                key_information=["Subtotal: $200.00", "Tax: $20.00", "Total Amount: $220.00"],
                contextual_warnings=["Automated PII placeholders retained."],
                recommended_review_actions=["Verify line items before payment."],
                important_dates=["2026-12-08"],
            )
        if schema_cls is GeminiRAGAnswerOutput:
            import re

            m_hdr = re.search(
                r"chunk_id=([A-Za-z0-9_-]+).*?document_id=([A-Za-z0-9_-]+)",
                text,
                flags=re.DOTALL,
            )
            chunk_id = m_hdr.group(1) if m_hdr else "chunk_0"
            doc_id = m_hdr.group(2) if m_hdr else "doc_0"
            quote = "Subtotal: $200.00 | Tax: $20.00 | Total Amount: $220.00"
            return GeminiRAGAnswerOutput(
                answer_status="answered",
                answer="The invoice total is USD 220.00 (Subtotal USD 200.00 plus USD 20.00 tax).",
                insufficient_evidence=False,
                conflicting_evidence=False,
                citations=[
                    GeminiRAGCitationItem(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        supporting_quote=quote,
                    )
                ],
            )
        return GeminiRAGAnswerOutput(
            answer_status="insufficient_evidence",
            answer="Insufficient evidence.",
            insufficient_evidence=True,
            conflicting_evidence=False,
            citations=[],
        )

    rag_cfg = RAGSettings(_env_file=None, rag_enabled=True, database_url=dsn, db_schema=schema)
    genai_client = GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=True,
            google_api_key="AIzaFakeStage6TestKey1234567890",
            gemini_model="gemini-3.5-flash-lite",
        ),
        chat_model_override=_FakeChatModel(),
    )

    def _adk_runner(_payload: str, _specs: list[dict[str, Any]]) -> ADKIntentRecommendationOutput:
        return ADKIntentRecommendationOutput(
            recommended_intent="document_classification",
            recommended_tools=["classify_document"],
            reasoning="Clear classification request.",
        )

    settings = Settings(_env_file=None, allow_legacy_dev_sessions=False)
    app = create_app(settings)
    try:
        with TestClient(app) as client:
            auth_svc = AuthService(settings, rag_settings=rag_cfg, dsn=dsn, schema_name=schema)
            auth_svc.ensure_schema_ready(raise_on_failure=True)
            app.state.auth_service = auth_svc

            app.state.genai_workflow_service.auth_service = auth_svc
            app.state.genai_workflow_service._genai_client_override = genai_client
            app.state.genai_workflow_service._workflow._genai_client = genai_client

            app.state.rag_api_service._rag_settings_override = rag_cfg
            app.state.rag_api_service._genai_client_override = genai_client
            app.state.rag_api_service.auth_service = auth_svc

            from backend.services.agent_service import AgentAPIService

            agent_cfg = AgentSettings(_env_file=None, agent_enabled=True, adk_enabled=True)
            app.state.agent_api_service.shutdown_cleanup()
            new_agent_svc = AgentAPIService(
                settings,
                model_service=app.state.model_service,
                pii_service=app.state.pii_service,
                rag_api_service=app.state.rag_api_service,
                auth_service=auth_svc,
                agent_settings_override=agent_cfg,
                rag_settings_override=rag_cfg,
                genai_client_override=genai_client,
                adk_runner_override=_adk_runner,
            )
            new_agent_svc.initialize_startup()
            app.state.agent_api_service = new_agent_svc

            auth_svc.register_session_invalidation_callback(app.state.genai_workflow_service.invalidate_auth_session)
            auth_svc.register_session_invalidation_callback(app.state.rag_api_service.invalidate_auth_session)
            auth_svc.register_session_invalidation_callback(new_agent_svc.invalidate_auth_session)

            yield app, client, schema
    finally:
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_api_client_stage1_to_5_end_to_end_and_html_safety(
    fullstack_asgi_env: tuple[Any, TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise DocuSafeAPIClient against real FastAPI across Classification, PII, Analysis, RAG & Agents."""
    from frontend.services.api_client import DocuSafeAPIClient
    from frontend.utils.formatting import build_highlighted_pii_html

    app, tc, _schema = fullstack_asgi_env

    class _TestClientShim:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> TestClient:
            return tc

        def __exit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TestClientShim)

    api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
    snap = api.fetch_readiness_snapshot()
    assert snap.backend_online is True
    assert snap.services["classification"].status_code == 200
    assert snap.services["rag"].payload["status"] == "ready"
    assert snap.services["agents"].payload["agent_enabled"] is True

    # 1. Register user via client
    reg = api.register(full_name="Kavya Iyer", email="kavya.s6@example.edu", password="StrongPass!63Test")
    assert reg.ok
    tok = reg.data["access_token"]

    # 2. Stage 1 text classification + XSS escape safety check
    cls_res = api.classify_text(
        auth_token=tok,
        text=(
            "INVOICE #INV-2026-4412\nVendor: Northwind Logistics LLC\n"
            "Bill To: <script>alert(1)</script>\n"
            "Item Description Qty 2 Unit Price $100.00 Amount $200.00\n"
            "Subtotal: $200.00\nVAT Tax: $20.00\nTotal Amount Due: $220.00 Net 30 Payment Terms."
        ),
    )
    assert cls_res.ok
    assert cls_res.data["predicted_label"] in {"Invoice", "Receipt"}
    assert cls_res.data["accepted"] is True

    # 3. Stage 2 PII detect + mask + safe highlighted HTML
    pii_txt = "Applicant <script>bad()</script> Email: kavya.priv@example.com PAN: ABCPK1234F"
    det_res = api.detect_pii(auth_token=tok, text=pii_txt)
    assert det_res.ok and det_res.data["total_detected_entities"] >= 2
    mask_res = api.mask_pii(auth_token=tok, text=pii_txt, mode="entity_replacement")
    assert mask_res.ok and "[EMAIL]" in mask_res.data["masked_text"]
    hi_html = build_highlighted_pii_html(pii_txt, det_res.data["entities"])
    assert "<script>" not in hi_html and "&lt;script&gt;" in hi_html

    # 4. Stage 3 analysis start -> review -> redaction re-review -> rejection preserving local results
    inv_pdf = _pdf_bytes_from_lines([
        "COMMERCIAL INVOICE",
        "Invoice No: INV-6301 | Date: 2026-12-01",
        "Vendor: Orion Cloud Systems | Bill To: Kavya Iyer (kavya.priv@example.com)",
        "Subtotal: $200.00 | Tax: $20.00 | Total Amount: $220.00",
    ])
    an_start = api.start_analysis(
        auth_token=tok, filename="invoice_63.pdf", content=inv_pdf, mime_type="application/pdf"
    )
    assert an_start.ok
    wf_id = an_start.data["workflow_id"]
    wf_tok = an_start.data["workflow_access_token"]
    rev = api.get_analysis_review(auth_token=tok, workflow_id=wf_id, workflow_token=wf_tok)
    assert rev.ok and "Orion Cloud" in rev.data["proposed_outbound_payload"]

    # Additional redaction changes payload & forces fresh review
    red_resp = api.authorize_analysis(
        auth_token=tok,
        workflow_id=wf_id,
        workflow_token=wf_tok,
        approved=True,
        expected_payload_sha256=rev.data["payload_sha256"],
        checkpoint="checkpoint_a",
        additional_redactions=["Orion Cloud"],
    )
    assert red_resp.ok and red_resp.data["fresh_review_required"] is True
    rev2 = api.get_analysis_review(auth_token=tok, workflow_id=wf_id, workflow_token=wf_tok)
    assert rev2.ok and "Orion Cloud" not in rev2.data["proposed_outbound_payload"]
    assert rev2.data["payload_sha256"] != rev.data["payload_sha256"]

    # Reject Checkpoint A cleanly preserves Stage 1/2 local outputs
    rej_resp = api.authorize_analysis(
        auth_token=tok,
        workflow_id=wf_id,
        workflow_token=wf_tok,
        approved=False,
        expected_payload_sha256=rev2.data["payload_sha256"],
        checkpoint="checkpoint_a",
    )
    assert rej_resp.ok and rej_resp.data["selected_document_type"] == "Invoice"

    # 5. Stage 4 upload, list, search, Q&A prepare -> authorize with citation -> delete
    up_res = api.upload_rag_document(
        auth_token=tok,
        filename="invoice_63.pdf",
        content=inv_pdf,
        mime_type="application/pdf",
        document_category="Invoice",
    )
    assert up_res.ok
    doc_id = up_res.data["document"]["document_id"]
    lst = api.list_rag_documents(auth_token=tok)
    assert lst.ok and lst.data["total_documents"] == 1

    srch = api.search_rag_documents(auth_token=tok, query="What is the invoice subtotal and total amount?")
    assert srch.ok and srch.data["total_matches"] >= 1

    qa_prep = api.prepare_rag_qa(auth_token=tok, question="What is the total invoice amount?")
    assert qa_prep.ok
    qa_auth = api.authorize_rag_qa(
        auth_token=tok,
        preparation_id=qa_prep.data["preparation_id"],
        approved=True,
        expected_payload_sha256=qa_prep.data["payload_sha256"],
    )
    assert qa_auth.ok and qa_auth.data["answer_status"] == "answered"
    assert len(qa_auth.data["citations"]) >= 1

    # 6. Stage 5 agent workflow + HITL review + approval
    ag_start = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "document_classification",
            "text": "COMMERCIAL INVOICE Subtotal $200.00 Tax $20.00 Total Amount Due $220.00 Net 30",
        },
    )
    assert ag_start.ok and ag_start.data["status"] == "completed"
    assert ag_start.data["classification_result"]["predicted_label"] in {"Invoice", "Receipt"}

    ag_pii = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "privacy_inspection_and_masking",
            "text": "Contact Kavya Iyer at kavya.priv@example.com or PAN ABCPK1234F.",
        },
    )
    assert ag_pii.ok and ag_pii.data["status"] == "completed"
    assert ag_pii.data["pii_result"]["total_masked_entities"] >= 2

    ag_hitl = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "grounded_question_answering",
            "query": "What is the subtotal and tax?",
        },
    )
    assert ag_hitl.ok and ag_hitl.data["status"] == "awaiting_approval"
    ag_rev = api.get_agent_workflow_review(auth_token=tok, workflow_id=ag_hitl.data["workflow_id"])
    assert ag_rev.ok
    ag_res = api.resume_agent_workflow(
        auth_token=tok,
        workflow_id=ag_hitl.data["workflow_id"],
        approved=True,
        expected_payload_sha256=ag_rev.data["payload_sha256"],
    )
    assert ag_res.ok and ag_res.data["status"] == "completed"
    assert len(ag_res.data["verified_citations"]) >= 1

    # 7. Dashboard summary reflects persisted documents + real masked entity counts
    dash = api.get_dashboard_summary(auth_token=tok)
    assert dash.ok
    assert dash.data["total_documents"] == 1
    assert dash.data["total_pii_entities_masked"] >= 2
    assert dash.data["total_history_events"] >= 4

    # Clean document delete via client
    d_del = api.delete_rag_document(auth_token=tok, document_id=doc_id)
    assert d_del.ok and d_del.data["deleted"] is True


def test_authenticated_streamlit_pages_render_and_execute_cleanly(
    fullstack_asgi_env: tuple[Any, TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Streamlit AppTest executes Classification, Privacy, Library & Dashboard cleanly."""
    from frontend.services.api_client import DocuSafeAPIClient

    _app, tc, _schema = fullstack_asgi_env

    class _TestClientShim:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> TestClient:
            return tc

        def __exit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TestClientShim)

    api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
    reg = api.register(full_name="Devika Menon", email="devika.ui@example.edu", password="UIAppTest!2026Pass")
    assert reg.ok

    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25)
    at.session_state["backend_base_url"] = "http://testserver"
    at.session_state["auth_token"] = reg.data["access_token"]
    at.session_state["auth_session_id"] = reg.data["session_id"]
    at.session_state["auth_user"] = reg.data["user"]
    at.run()
    assert not at.exception

    # Exercise raw-text Classification inside Streamlit UI
    nav_cls = [b for b in at.sidebar.button if b.key == "nav_btn_classification"][0]
    nav_cls.click()
    at.run()
    assert not at.exception
    ta = [t for t in at.text_area if t.key == "cls_raw_text_input"][0]
    ta.set_value(
        "INVOICE #INV-2026-4412\nVendor: Northwind Logistics LLC\n"
        "Item Description Qty 2 Unit Price $100.00 Amount $200.00\n"
        "Subtotal: $200.00\nVAT Tax: $20.00\nTotal Amount Due: $220.00 Net 30 Payment Terms."
    )
    btn_cls = [b for b in at.button if b.label == "Classify Raw Text"][0]
    btn_cls.click()
    at.run()
    assert not at.exception
    assert at.session_state["cls_single_result"] is not None
    assert at.session_state["cls_single_result"]["status"] == "success"
    assert at.session_state["cls_single_result"]["accepted"] is True

    # Render Privacy, Analysis, Library, Chatbot, Agent, Settings cleanly with zero exceptions
    for page_key in ("privacy", "analysis", "library", "chatbot", "agent", "settings", "dashboard"):
        nav_btn = [b for b in at.sidebar.button if b.key == f"nav_btn_{page_key}"][0]
        nav_btn.click()
        at.run()
        assert not at.exception, f"Authenticated render failed on page {page_key}: {at.exception}"


def test_phase651_agent_lifecycle_adk_fallback_rag_and_ui_security_guards(
    fullstack_asgi_env: tuple[Any, TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Phase 6.5.1 bug fixes: Checkpoint A payload visibility, no KeyError 500 on reject, ADK fallback, RAG insufficient evidence, and upload/URL guards."""
    from types import SimpleNamespace

    from frontend.config import MAX_FILE_SIZE_BYTES, is_trusted_backend_url
    from frontend.services.api_client import DocuSafeAPIClient
    from frontend.utils.actions import validate_upload_limits

    app, tc, _schema = fullstack_asgi_env

    class _TestClientShim:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> TestClient:
            return tc

        def __exit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TestClientShim)

    api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
    reg = api.register(
        full_name="Aarav Nair",
        email="aarav.p651@example.edu",
        password="Phase651!SecurePass",
    )
    assert reg.ok
    tok = reg.data["access_token"]

    # 1. URL trust and upload size enforcement
    trusted_local, _ = is_trusted_backend_url("http://127.0.0.1:8000")
    assert trusted_local is True
    trusted_ext, err_ext = is_trusted_backend_url("https://evil.example.com")
    assert trusted_ext is False and err_ext is not None
    ext_client = DocuSafeAPIClient(base_url="https://evil.example.com", timeout_seconds=1.0)
    blocked = ext_client.get_dashboard_summary(auth_token=tok)
    assert blocked.ok is False and blocked.error_code == "UNTRUSTED_BACKEND_ORIGIN"

    big_fake = SimpleNamespace(name="too_big.pdf", size=MAX_FILE_SIZE_BYTES + 1)
    assert validate_upload_limits([big_fake]) is not None
    empty_fake = SimpleNamespace(name="empty.pdf", size=0)
    assert validate_upload_limits([empty_fake]) is not None

    # 2. Combined End-to-End Analysis: force fresh GeminiStructuredClient per call (_genai_client_override=None)
    # to confirm _sync_container_and_orchestrator NEVER wipes active Stage 3 child sessions!
    agent_svc = app.state.agent_api_service
    saved_override = agent_svc._genai_client_override
    agent_svc._genai_client_override = None
    try:
        inv_text = (
            "COMMERCIAL INVOICE\n"
            "Invoice No: INV-6510 | Date: 2026-12-08\n"
            "Vendor: Horizon Logistics Pvt Ltd | Email: billing@horizon.example\n"
            "Bill To: Aarav Nair | PAN: ABCPN5678L\n"
            "Subtotal: $300.00 | Tax: $30.00 | Total Amount Due: $330.00"
        )
        comb = api.start_agent_workflow_json(
            auth_token=tok,
            payload={
                "explicit_intent": "combined_document_analysis",
                "text": inv_text,
                "document_name": "horizon_inv.txt",
            },
        )
        assert comb.ok and comb.data["status"] == "awaiting_approval"
        wf_id = comb.data["workflow_id"]
        assert "classify_document" in comb.data["executed_tools"]
        assert "detect_pii" in comb.data["executed_tools"]
        assert "prepare_document_analysis" in comb.data["executed_tools"]

        # Exact sanitized outbound payload MUST be non-empty before authorization!
        rev_a = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf_id)
        assert rev_a.ok and rev_a.data["gate_type"] == "stage3_checkpoint_a"
        assert rev_a.data["proposed_outbound_payload"].strip() != ""
        assert "abcpn5678l" not in rev_a.data["proposed_outbound_payload"].lower()

        # Rejecting at stage3_checkpoint_a MUST return clean partial_success (no KeyError 500!)
        rej_a = api.resume_agent_workflow(
            auth_token=tok,
            workflow_id=wf_id,
            approved=False,
            expected_payload_sha256=rev_a.data["payload_sha256"],
        )
        assert rej_a.ok and rej_a.data["status"] == "partial_success"
        assert rej_a.data["checkpoint_cleaned_up"] is True
    finally:
        agent_svc._genai_client_override = saved_override

    # 3. Full Combined End-to-End with Additional Redaction -> Checkpoint A -> Checkpoint B -> Completed
    comb2 = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "combined_document_analysis",
            "text": (
                "COMMERCIAL INVOICE\n"
                "Invoice No: INV-6511 | Date: 2026-12-08\n"
                "Vendor: Orion Cloud Systems | Bill To: Devika Menon (devika@example.edu)\n"
                "Subtotal: $200.00 | Tax: $20.00 | Total Amount: $220.00"
            ),
            "include_summary_checkpoint": True,
        },
    )
    assert comb2.ok and comb2.data["status"] == "awaiting_approval"
    wf2 = comb2.data["workflow_id"]
    rev2_a = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf2)
    assert rev2_a.ok and "Orion Cloud" in rev2_a.data["proposed_outbound_payload"]

    red2 = api.resume_agent_workflow(
        auth_token=tok,
        workflow_id=wf2,
        approved=False,
        expected_payload_sha256=rev2_a.data["payload_sha256"],
        additional_redactions=["Orion Cloud"],
    )
    assert red2.ok and red2.data["fresh_review_required"] is True
    rev2_a_fresh = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf2)
    assert rev2_a_fresh.ok and "Orion Cloud" not in rev2_a_fresh.data["proposed_outbound_payload"]
    assert rev2_a_fresh.data["payload_sha256"] != rev2_a.data["payload_sha256"]

    step_a = api.resume_agent_workflow(
        auth_token=tok,
        workflow_id=wf2,
        approved=True,
        expected_payload_sha256=rev2_a_fresh.data["payload_sha256"],
    )
    assert step_a.ok and step_a.data["status"] == "awaiting_approval"
    rev2_b = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf2)
    assert rev2_b.ok and rev2_b.data["gate_type"] == "stage3_checkpoint_b"
    assert rev2_b.data["proposed_outbound_payload"].strip() != ""

    done2 = api.resume_agent_workflow(
        auth_token=tok,
        workflow_id=wf2,
        approved=True,
        expected_payload_sha256=rev2_b.data["payload_sha256"],
    )
    assert done2.ok and done2.data["status"] == "completed"
    assert done2.data.get("extraction_result") is not None
    assert done2.data.get("validation_result") is not None
    assert done2.data.get("summary_result") is not None

    # 4. Missing/evicted Stage 3 child workflow returns structured 410 instead of 500 KeyError
    comb3 = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "combined_document_analysis",
            "text": "COMMERCIAL INVOICE Total Amount Due: $220.00 Net 30",
        },
    )
    assert comb3.ok
    wf3 = comb3.data["workflow_id"]
    rev3 = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf3)
    assert rev3.ok
    agent_svc._container.get_analysis_service().discard_session(rev3.data["checkpoint_id"])
    rev3_gone = api.get_agent_workflow_review(auth_token=tok, workflow_id=wf3)
    assert not rev3_gone.ok and rev3_gone.status_code == 410

    # 5. Google ADK ServerError fallback yields actionable clarification + Explicit Operation guidance
    def _failing_adk(_payload: str, _specs: list[dict[str, Any]]) -> Any:
        raise RuntimeError("503 UNAVAILABLE ServerError")

    saved_adk = agent_svc._adk_runner_override
    agent_svc._adk_runner_override = _failing_adk
    agent_svc._sync_container_and_orchestrator()
    try:
        adk_wf = api.start_agent_workflow_json(
            auth_token=tok,
            payload={"user_request": "Please handle this file properly for me", "text": "Sample text"},
        )
        assert adk_wf.ok and adk_wf.data["status"] == "awaiting_approval"
        adk_rev = api.get_agent_workflow_review(auth_token=tok, workflow_id=adk_wf.data["workflow_id"])
        assert adk_rev.ok
        adk_res = api.resume_agent_workflow(
            auth_token=tok,
            workflow_id=adk_wf.data["workflow_id"],
            approved=True,
            expected_payload_sha256=adk_rev.data["payload_sha256"],
        )
        assert adk_res.ok and adk_res.data["status"] == "clarification_required"
        assert "Explicit Operation Selection" in (adk_res.data.get("clarification_message") or "")
    finally:
        agent_svc._adk_runner_override = saved_adk
        agent_svc._sync_container_and_orchestrator()

    # 6. Chatbot handles insufficient_evidence locally without queuing external Gemini approval
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25)
    at.session_state["backend_base_url"] = "http://testserver"
    at.session_state["auth_token"] = tok
    at.session_state["auth_session_id"] = reg.data["session_id"]
    at.session_state["auth_user"] = reg.data["user"]
    at.run()
    nav_chat = [b for b in at.sidebar.button if b.key == "nav_btn_chatbot"][0]
    nav_chat.click()
    at.run()
    chat_ta = [t for t in at.text_area if t.key == "chat_prompt_textarea"][0]
    chat_ta.set_value("What quantum computing publications are in my empty library?")
    chat_sub = [b for b in at.button if b.label == "Prepare Privacy-Reviewed Question"][0]
    chat_sub.click()
    at.run()
    assert not at.exception
    assert at.session_state["chat_pending_prep"] is None
    assert at.session_state["chat_last_qa_result"]["answer_status"] == "insufficient_evidence"
    assert at.session_state["chat_last_qa_result"]["privacy_authorization_status"] == "skipped_no_evidence"


def test_phase651_targeted_five_ui_bugs_and_transient_previews(
    fullstack_asgi_env: tuple[Any, TestClient, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 5 Phase 6.4 targeted UI/summary/refresh/clear bugs plus fail-closed transient previews."""
    from frontend.services.api_client import DocuSafeAPIClient

    app, tc, _schema = fullstack_asgi_env

    class _TestClientShim:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> TestClient:
            return tc

        def __exit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TestClientShim)

    api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
    reg = api.register(
        full_name="Meera Krishnan",
        email="meera.targeted651@example.edu",
        password="Targeted!651Pass",
    )
    assert reg.ok
    tok = reg.data["access_token"]

    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25)
    at.session_state["backend_base_url"] = "http://testserver"
    at.session_state["auth_token"] = tok
    at.session_state["auth_session_id"] = reg.data["session_id"]
    at.session_state["auth_user"] = reg.data["user"]
    at.run()
    assert not at.exception

    # 1. Privacy Protection: Clear Sensitive Working Text & Results without StreamlitWidgetAlreadyInstantiatedError
    nav_priv = [b for b in at.sidebar.button if b.key == "nav_btn_privacy"][0]
    nav_priv.click()
    at.run()
    ta_priv = [t for t in at.text_area if t.key == "privacy_text_draft"][0]
    ta_priv.set_value("Applicant: Meera Krishnan | Email: meera@example.edu | PAN: ABCPM1234F")
    btn_mask = [b for b in at.button if b.key == "privacy_mask_btn"][0]
    btn_mask.click()
    at.run()
    assert not at.exception
    assert at.session_state["pii_mask_result"] is not None

    nonce_before = int(at.session_state["privacy_upload_nonce"])
    btn_clr_priv = [b for b in at.button if b.key == "privacy_clear_all_btn"][0]
    btn_clr_priv.click()
    at.run()
    assert not at.exception
    assert at.session_state["privacy_text_draft"] == ""
    assert at.session_state["pii_mask_result"] is None
    assert at.session_state["pii_detect_result"] is None
    assert at.session_state["pii_process_result"] is None
    assert int(at.session_state["privacy_upload_nonce"]) == nonce_before + 1

    # 2. Privacy Protection: New processed document MUST replace stale masked preview (dynamic request key)
    at.session_state["pii_process_result"] = {
        "request_id": "req_pdf_first_1111",
        "filename": "first_doc.pdf",
        "extraction_method": "native_pdf",
        "page_count": 1,
        "classification": {"predicted_label": "Invoice"},
        "pii_masking": {
            "masked_text": "FIRST_PDF_MASKED_VALUE [PERSON]",
            "total_detected_entities": 1,
            "total_masked_entities": 1,
            "uncertain_detections": 0,
            "review_required": False,
            "entities_metadata": [],
            "pii_warnings": [],
            "processing_time_ms": 12.0,
        },
    }
    at.run()
    assert any(t.value == "FIRST_PDF_MASKED_VALUE [PERSON]" for t in at.text_area)

    at.session_state["pii_process_result"] = {
        "request_id": "req_img_second_2222",
        "filename": "second_scan.png",
        "extraction_method": "ocr_image",
        "page_count": 1,
        "classification": {"predicted_label": "Receipt"},
        "pii_masking": {
            "masked_text": "SECOND_IMAGE_MASKED_VALUE [EMAIL]",
            "total_detected_entities": 1,
            "total_masked_entities": 1,
            "uncertain_detections": 0,
            "review_required": False,
            "entities_metadata": [],
            "pii_warnings": [],
            "processing_time_ms": 18.0,
        },
    }
    at.run()
    assert any(t.value == "SECOND_IMAGE_MASKED_VALUE [EMAIL]" for t in at.text_area)
    assert not any(t.value == "FIRST_PDF_MASKED_VALUE [PERSON]" for t in at.text_area)

    # 3 & 4. Document Analysis: Non-empty AI Summary + honest unavailable fallback + Refresh Status consistency & explicit expiry
    inv_pdf = _pdf_bytes_from_lines(
        [
            "COMMERCIAL INVOICE",
            "Invoice No: INV-6301 | Date: 2026-12-08",
            "Vendor: Orion Cloud Systems | Bill To: Meera Krishnan (meera@example.edu)",
            "Subtotal: $200.00 | Tax: $20.00 | Total Amount: $220.00",
        ]
    )
    st_resp = tc.post(
        "/api/v1/analysis/start",
        headers={"Authorization": f"Bearer {tok}"},
        files={"file": ("inv_sum.pdf", inv_pdf, "application/pdf")},
        data={"masking_mode": "entity_replacement"},
    )
    assert st_resp.status_code == 200
    st_data = st_resp.json()
    wf_id = st_data["workflow_id"]
    wf_tok = st_data["workflow_access_token"]

    rev_a = tc.get(
        f"/api/v1/analysis/{wf_id}/review",
        headers={"Authorization": f"Bearer {tok}", "X-Workflow-Token": wf_tok},
    ).json()
    res_a = tc.post(
        f"/api/v1/analysis/{wf_id}/authorize",
        headers={"Authorization": f"Bearer {tok}", "X-Workflow-Token": wf_tok},
        json={
            "approved": True,
            "expected_payload_sha256": rev_a["payload_sha256"],
            "checkpoint": "checkpoint_a",
        },
    ).json()
    assert res_a["workflow_status"] == "awaiting_summary_authorization"

    rev_b = tc.get(
        f"/api/v1/analysis/{wf_id}/review",
        headers={"Authorization": f"Bearer {tok}", "X-Workflow-Token": wf_tok},
    ).json()
    assert rev_b["proposed_outbound_payload"].strip() != ""

    res_b = tc.post(
        f"/api/v1/analysis/{wf_id}/authorize",
        headers={"Authorization": f"Bearer {tok}", "X-Workflow-Token": wf_tok},
        json={
            "approved": True,
            "expected_payload_sha256": rev_b["payload_sha256"],
            "checkpoint": "checkpoint_b",
        },
    ).json()
    assert res_b["workflow_status"] == "completed"
    assert res_b["document_summary"]["ai_summary"]["concise_summary"]

    nav_ana = [b for b in at.sidebar.button if b.key == "nav_btn_analysis"][0]
    nav_ana.click()
    at.run()
    at.session_state["analysis_workflow"] = res_b
    at.session_state["analysis_workflow_token"] = wf_tok
    at.session_state["analysis_review"] = None
    at.run()
    assert not at.exception
    rendered_html = " ".join(m.value for m in at.markdown)
    assert "Orion Cloud Systems Invoice INV-6511" in rendered_html
    assert "COMMERCIAL INVOICE with Subtotal" in rendered_html

    # Clicking Refresh Status on active completed workflow MUST retain results and 100% progress
    btn_ref = [b for b in at.button if b.key == "analysis_refresh_btn"][0]
    btn_ref.click()
    at.run()
    assert not at.exception
    assert at.session_state["analysis_workflow"]["workflow_status"] == "completed"
    assert at.session_state["analysis_workflow"]["document_summary"]["ai_summary"]["concise_summary"]

    # Deleting/expiring completed backend session and refreshing MUST NOT reset progress/results to pending
    tc.delete(
        f"/api/v1/analysis/{wf_id}",
        headers={"Authorization": f"Bearer {tok}", "X-Workflow-Token": wf_tok},
    )
    btn_ref = [b for b in at.button if b.key == "analysis_refresh_btn"][0]
    btn_ref.click()
    at.run()
    assert not at.exception
    assert at.session_state["analysis_workflow"] is not None
    assert at.session_state["analysis_workflow"]["workflow_status"] == "completed"
    assert at.session_state["analysis_workflow_token"] is None
    assert "expired after completion" in (at.session_state["analysis_expired_msg"] or "").lower()

    # Honest unavailable summary state & explicit 'expired' transition for unfinished workflow
    at.session_state["analysis_workflow"] = {
        "workflow_id": "wf_missing_expired_check",
        "workflow_status": "awaiting_privacy_review",
        "selected_document_type": "Invoice",
        "classification_source": "stage1_ml_accepted",
        "completed_steps": ["document_ingestion", "stage1_classification", "stage2_pii_masking"],
        "document_summary": {
            "summarization_status": "unavailable",
            "ai_summary": None,
            "blocker_reason": "503 UNAVAILABLE",
            "source_facts": {"validation_status": "consistent"},
        },
    }
    at.session_state["analysis_workflow_token"] = "missing_tok"
    at.run()
    assert any("AI Summary Unavailable (unavailable)" in m.value for m in at.markdown)
    # _sync_analysis_review_if_needed immediately marks missing/expired unfinished session as 'expired'
    assert at.session_state["analysis_workflow"]["workflow_status"] == "expired"
    assert [b for b in at.button if b.key == "analysis_refresh_btn"][0].disabled is True

    # Fail-closed check: empty proposed_outbound_payload on active review disables Approve button!
    at.session_state["analysis_workflow"] = {
        "workflow_id": "wf_empty_prev_check",
        "workflow_status": "awaiting_privacy_review",
        "selected_document_type": "Invoice",
        "classification_source": "stage1_ml_accepted",
        "completed_steps": ["document_ingestion", "stage1_classification", "stage2_pii_masking"],
    }
    at.session_state["analysis_workflow_token"] = "live_tok"
    at.session_state["analysis_review"] = {
        "workflow_id": "wf_empty_prev_check",
        "checkpoint": "checkpoint_a",
        "permitted_operation": "semantic_fallback_or_extraction",
        "payload_sha256": "a" * 64,
        "proposed_outbound_payload": "",
    }
    at.run()
    approve_btns = [b for b in at.button if str(b.key or "").startswith("analysis_approve_")]
    assert approve_btns and approve_btns[0].disabled is True

    # 5. AI Chatbot: Clear Thread clears BOTH history and input box cleanly
    nav_chat = [b for b in at.sidebar.button if b.key == "nav_btn_chatbot"][0]
    nav_chat.click()
    at.run()
    at.session_state["chat_history"] = [{"role": "user", "content": "Old question", "citations": []}]
    at.session_state["chat_last_qa_result"] = {"answer_status": "answered"}
    chat_ta = [t for t in at.text_area if t.key == "chat_prompt_textarea"][0]
    chat_ta.set_value("Unsent draft question to clear")
    btn_chat_clr = [b for b in at.button if b.label == "Clear Thread"][0]
    btn_chat_clr.click()
    at.run()
    assert not at.exception
    assert at.session_state["chat_history"] == []
    assert at.session_state["chat_draft_prompt"] == ""
    assert [t for t in at.text_area if t.key == "chat_prompt_textarea"][0].value == ""
    assert at.session_state["chat_pending_prep"] is None
    assert at.session_state["chat_last_qa_result"] is None

    # 6. Confirm LangGraph checkpoints never contain sanitized_preview and Agent fails closed on empty payload
    ag_start = api.start_agent_workflow_json(
        auth_token=tok,
        payload={
            "explicit_intent": "combined_document_analysis",
            "text": "COMMERCIAL INVOICE Vendor: Secret Vendor Co | Total Amount: $220.00",
        },
    )
    assert ag_start.ok and ag_start.data["status"] == "awaiting_approval"
    snap = app.state.agent_api_service._orchestrator.inspect_checkpoint_state(ag_start.data["workflow_id"])
    assert "sanitized_preview" not in repr(snap) and "Secret Vendor Co" not in repr(snap)

    nav_agent = [b for b in at.sidebar.button if b.key == "nav_btn_agent"][0]
    nav_agent.click()
    at.run()
    at.session_state["agent_workflow"] = ag_start.data
    at.session_state["agent_review"] = {
        "workflow_id": ag_start.data["workflow_id"],
        "gate_type": "stage3_checkpoint_a",
        "checkpoint_id": ag_start.data["pending_approval"]["reference_id"],
        "payload_sha256": ag_start.data["pending_approval"]["payload_sha256"],
        "proposed_outbound_payload": "",
    }
    at.run()
    ag_app_btns = [b for b in at.button if str(b.key or "").startswith("agent_approve_")]
    assert ag_app_btns and ag_app_btns[0].disabled is True
