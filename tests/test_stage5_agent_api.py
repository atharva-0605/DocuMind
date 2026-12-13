"""FastAPI Stage 5 Phase 5.5 API integration tests for /api/v1/agents/* endpoints."""

from __future__ import annotations

import logging
import os
import re
import secrets
import time
from collections.abc import Iterator
from typing import Any

import pymupdf
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from psycopg import sql

from backend.config import Settings
from backend.main import create_app
from backend.services.agent_service import AgentAPIService
from ml.agents import ADKIntentRecommendationOutput, AgentSettings
from ml.genai import (
    EvidenceQuote,
    GeminiSemanticOutput,
    GeminiStructuredClient,
    GeminiSummaryOutput,
    GenAISettings,
    ReceiptExtraction,
    ReceiptLineItem,
)
from ml.rag import GeminiRAGCitationItem, GeminiRAGAnswerOutput, RAGSettings, initialize_database_schema

load_dotenv(".env")


def _resolve_test_dsn() -> str:
    dsn = os.getenv("RAG_TEST_DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("RAG_TEST_DATABASE_URL not configured in local environment.")
    return dsn


def _pdf_bytes_from_pages(pages: list[list[str]]) -> bytes:
    doc = pymupdf.open()
    for page_lines in pages:
        page = doc.new_page()
        y = 72
        for line in page_lines:
            page.insert_text((50, y), line, fontsize=11)
            y += 18
    data = doc.tobytes()
    doc.close()
    return data


class _FakeAPIStructuredModel:
    def __init__(self, *, mode: str = "ok") -> None:
        self.mode = mode
        self.calls: list[str] = []

    def with_structured_output(self, schema: Any):
        def _invoke(prompt_val: Any) -> Any:
            sname = schema.__name__
            self.calls.append(sname)
            if self.mode == "http_503":
                raise RuntimeError("503 Service Unavailable")
            if sname == "GeminiSemanticOutput":
                return GeminiSemanticOutput(
                    suggested_label="Receipt",
                    reasoning="Institutional tuition fee settlement receipt.",
                    supporting_evidence=["Total Paid: INR 45000.00"],
                    ambiguity_detected=False,
                    manual_review_required=True,
                )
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
                    concise_summary="Receipt confirms INR 45000.00 tuition and lab fees paid with zero balance due.",
                    key_information=["Total Paid: INR 45000.00", "Balance Due: INR 0.00"],
                    contextual_warnings=["Masked placeholders kept."],
                    recommended_review_actions=["Confirm receipt number against ledger."],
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


def _fake_genai_client(fake_llm: _FakeAPIStructuredModel) -> GeminiStructuredClient:
    return GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=True,
            google_api_key="AIzaFakeStage5ApiKey1234567890",
            gemini_model="gemini-3.5-flash-lite",
            genai_timeout_seconds=15.0,
        ),
        chat_model_override=fake_llm,
    )


@pytest.fixture()
def isolated_agent_api_env() -> Iterator[tuple[Any, _FakeAPIStructuredModel, list[str], str]]:
    """Spin up FastAPI TestClient wired with Agent + ADK + RAG + mocked external LLMs."""
    dsn = _resolve_test_dsn()
    schema = f"test_s5api_{secrets.token_hex(4)}"
    rag_cfg = RAGSettings(
        _env_file=None,
        rag_enabled=True,
        database_url=dsn,
        db_schema=schema,
    )
    status = initialize_database_schema(settings=rag_cfg, schema_name=schema)
    assert status.ready is True

    fake_llm = _FakeAPIStructuredModel()
    adk_calls: list[str] = []

    def _adk_runner(payload: str, specs: list[dict[str, Any]]) -> ADKIntentRecommendationOutput:
        adk_calls.append(payload)
        assert all(s["name"] not in {"delete_document", "run_shell"} for s in specs)
        return ADKIntentRecommendationOutput(
            recommended_intent="combined_document_analysis",
            recommended_tools=["classify_document", "detect_pii", "prepare_document_analysis"],
            reasoning="User wants combined analysis with privacy review.",
        )

    app = create_app(Settings(allow_legacy_dev_sessions=True))
    agent_cfg = AgentSettings(_env_file=None, agent_enabled=True, adk_enabled=True)
    with TestClient(app) as client:
        # Configure overrides cleanly on lifespan-initialized services
        rag_svc = app.state.rag_api_service
        rag_svc._rag_settings_override = rag_cfg
        rag_svc._genai_client_override = _fake_genai_client(fake_llm)

        old_agent_svc: AgentAPIService = app.state.agent_api_service
        old_agent_svc.shutdown_cleanup()
        new_agent_svc = AgentAPIService(
            app.state.settings,
            model_service=app.state.model_service,
            pii_service=app.state.pii_service,
            rag_api_service=rag_svc,
            agent_settings_override=agent_cfg,
            rag_settings_override=rag_cfg,
            genai_client_override=_fake_genai_client(fake_llm),
            adk_runner_override=_adk_runner,
        )
        new_agent_svc.initialize_startup()
        app.state.agent_api_service = new_agent_svc

        try:
            yield client, fake_llm, adk_calls, schema
        finally:
            pass

    from ml.rag.database import get_db_connection

    with get_db_connection(settings=rag_cfg, register_pgvector=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                        schema=sql.Identifier(schema)
                    )
                )


def test_agent_disabled_default_readiness_and_openapi() -> None:
    """Verify AGENT_ENABLED=false default blocks agent workflows while preserving Stage 1-4 readiness."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        app.state.agent_api_service._agent_settings_override = AgentSettings(
            _env_file=None, agent_enabled=False, adk_enabled=False
        )
        r_ag = client.get("/api/v1/agents/ready")
        assert r_ag.status_code == 200
        assert r_ag.headers.get("cache-control") == "no-store"
        body = r_ag.json()
        assert body["status"] == "disabled"
        assert body["agent_enabled"] is False
        assert body["adk_enabled"] is False
        assert body["external_tracing_enabled"] is False
        assert body["production_approved"] is False

        # Agent session creation blocked when disabled
        sess_dis = client.post("/api/v1/agents/session", json={})
        assert sess_dis.status_code == 503
        assert sess_dis.json()["error_code"] == "AGENT_DISABLED"

        # Existing Stage 1-4 readiness and classification remain healthy
        assert client.get("/api/v1/ready").status_code == 200
        assert client.get("/api/v1/pii/ready").status_code == 200
        assert client.get("/api/v1/genai/ready").status_code == 200
        assert client.get("/api/v1/rag/ready").status_code == 200
        cls_ok = client.post(
            "/api/v1/classify/text",
            json={"text": "COMMERCIAL INVOICE INV-100 Subtotal USD 100.00 Total USD 100.00"},
        )
        assert cls_ok.status_code == 200

        # Swagger OpenAPI contains all 7 agent endpoints
        spec = client.get("/openapi.json").json()
        paths = spec["paths"]
        assert "/api/v1/agents/ready" in paths
        assert "/api/v1/agents/session" in paths
        assert "/api/v1/agents/workflows" in paths
        assert "/api/v1/agents/workflows/{workflow_id}" in paths
        assert "/api/v1/agents/workflows/{workflow_id}/review" in paths
        assert "/api/v1/agents/workflows/{workflow_id}/resume" in paths


def test_session_security_shared_ownership_classification_index_search_and_qa(
    isolated_agent_api_env: tuple[Any, _FakeAPIStructuredModel, list[str], str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Scenarios 1-3, 7-8: Sessions, classification, PDF index+search, grounded QA, redactions, expiry, cross-session."""
    caplog.set_level(logging.INFO, logger="docusafe")
    client, fake_llm, adk_calls, _ = isolated_agent_api_env

    # Readiness is ready when AGENT_ENABLED=true
    rdy = client.get("/api/v1/agents/ready")
    assert rdy.status_code == 200
    assert rdy.json()["status"] == "ready"
    assert rdy.json()["stage4_ready"] is True

    # Create Alice & Bob protected dev sessions (zero raw token in logs)
    s_a = client.post("/api/v1/agents/session", json={"ttl_seconds": 600}).json()
    s_b = client.post("/api/v1/agents/session", json={"ttl_seconds": 600}).json()
    hdr_a = {
        "X-Agent-Session-ID": s_a["session_id"],
        "X-Agent-Session-Token": s_a["session_access_token"],
    }
    hdr_b = {
        "X-Agent-Session-ID": s_b["session_id"],
        "X-Agent-Session-Token": s_b["session_access_token"],
    }
    assert s_a["owner_id"].startswith("dev_owner_")
    assert s_a["session_access_token"] not in caplog.text

    # 1. Local classification via JSON -> only relevant fields returned (response_model_exclude_none=True)
    cls_resp = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        json={
            "explicit_intent": "document_classification",
            "text": "COMMERCIAL INVOICE INV-404 Subtotal USD 100.00 Tax USD 10.00 Total USD 110.00",
        },
    )
    assert cls_resp.status_code == 200
    assert cls_resp.headers.get("cache-control") == "no-store"
    cls_json = cls_resp.json()
    assert cls_json["status"] == "completed"
    assert cls_json["executed_tools"] == ["classify_document"]
    assert "extraction_result" not in cls_json
    assert "qa_result" not in cls_json
    assert cls_json["checkpoint_cleaned_up"] is True

    # 2. Multipart PDF upload -> pgvector indexing sharing Stage 4 owner scope
    pdf_bytes = _pdf_bytes_from_pages(
        [
            [
                "CASCADE INSTITUTE - SEMESTER FEE RECEIPT",
                "Student: Aarav Kulkarni | Email: aarav.k@example.edu | Phone: +91 9820012345",
                "Tuition Fee: INR 40000.00 | Lab Fee: INR 5000.00",
                "Total Paid: INR 45000.00 | Balance Due: INR 0.00 | Date: 2026-08-18",
            ]
        ]
    )
    idx_resp = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        files={"file": ("cascade_receipt.pdf", pdf_bytes, "application/pdf")},
        data={"explicit_intent": "document_indexing"},
    )
    assert idx_resp.status_code == 200
    idx_json = idx_resp.json()
    assert idx_json["status"] == "completed"
    doc_id = idx_json["indexing_result"]["document_id"]

    # Shared Stage 4 /api/v1/rag/documents recognizes same owner scope!
    rag_list_a = client.get(
        "/api/v1/rag/documents",
        headers={
            "X-RAG-Session-ID": s_a["session_id"],
            "X-RAG-Session-Token": s_a["session_access_token"],
        },
    )
    assert rag_list_a.status_code == 200
    assert any(d["document_id"] == doc_id for d in rag_list_a.json()["documents"])

    # Owner-scoped search: Alice finds chunk, Bob gets 0 matches
    srch_a = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        json={
            "explicit_intent": "document_search",
            "query": "Cascade Institute tuition total paid",
        },
    ).json()
    assert srch_a["status"] == "completed"
    assert srch_a["search_result"]["has_sufficient_evidence"] is True

    srch_b = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_b,
        json={
            "explicit_intent": "document_search",
            "query": "Cascade Institute tuition total paid",
        },
    ).json()
    assert srch_b["status"] == "completed"
    assert srch_b["search_result"]["total_matches"] == 0

    # 3. Grounded Q&A -> review -> additional_redactions forces fresh review -> authorize -> verified citations
    qa_start = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        json={
            "explicit_intent": "grounded_question_answering",
            "query": "For aarav.k@example.edu (+91 9820012345), how much Total Paid?",
            "document_id": doc_id,
        },
    ).json()
    assert qa_start["status"] == "awaiting_approval"
    wf_qa = qa_start["workflow_id"]
    assert fake_llm.calls == []

    # Cross-session GET / GET /review / POST /resume / DELETE blocked with 403
    assert client.get(f"/api/v1/agents/workflows/{wf_qa}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/agents/workflows/{wf_qa}/review", headers=hdr_b).status_code == 403
    assert (
        client.post(
            f"/api/v1/agents/workflows/{wf_qa}/resume",
            headers=hdr_b,
            json={"approved": True, "expected_payload_sha256": "0" * 64},
        ).status_code
        == 403
    )
    assert client.delete(f"/api/v1/agents/workflows/{wf_qa}", headers=hdr_b).status_code == 403

    rev1 = client.get(f"/api/v1/agents/workflows/{wf_qa}/review", headers=hdr_a)
    assert rev1.status_code == 200
    rev1_j = rev1.json()
    assert rev1_j["gate_type"] == "stage4_rag_qa"
    assert "aarav.k@example.edu" not in rev1_j["proposed_outbound_payload"]
    sha1 = rev1_j["payload_sha256"]

    # Tampered SHA-256 rejected (409) without running Gemini
    tampered = client.post(
        f"/api/v1/agents/workflows/{wf_qa}/resume",
        headers=hdr_a,
        json={"approved": True, "expected_payload_sha256": "f" * 64},
    )
    assert tampered.status_code == 409
    assert tampered.json()["error_code"] == "PAYLOAD_SHA256_MISMATCH"
    assert fake_llm.calls == []

    # Applying additional_redactions alters outbound payload -> forces fresh review WITHOUT Gemini call!
    red_resp = client.post(
        f"/api/v1/agents/workflows/{wf_qa}/resume",
        headers=hdr_a,
        json={
            "approved": True,
            "expected_payload_sha256": sha1,
            "additional_redactions": ["Tuition Fee"],
        },
    )
    assert red_resp.status_code == 200
    red_j = red_resp.json()
    assert red_j["status"] == "awaiting_approval"
    assert red_j["fresh_review_required"] is True
    assert fake_llm.calls == []

    rev2 = client.get(f"/api/v1/agents/workflows/{wf_qa}/review", headers=hdr_a).json()
    sha2 = rev2["payload_sha256"]
    assert sha2 != sha1
    assert "Tuition Fee" not in rev2["proposed_outbound_payload"]

    # Approve updated SHA-256 -> grounded answer + verified citations + cleanup
    qa_done = client.post(
        f"/api/v1/agents/workflows/{wf_qa}/resume",
        headers=hdr_a,
        json={"approved": True, "expected_payload_sha256": sha2},
    )
    assert qa_done.status_code == 200
    qa_j = qa_done.json()
    assert qa_j["status"] == "completed"
    assert len(fake_llm.calls) == 1
    assert qa_j["qa_result"]["answer_status"] == "answered"
    assert qa_j["verified_citations"][0]["document_id"] == doc_id
    assert qa_j["verified_citations"][0]["citation_verified"] is True
    assert qa_j["checkpoint_cleaned_up"] is True

    # Replay after completion rejected cleanly (404 purged or 409)
    replay = client.post(
        f"/api/v1/agents/workflows/{wf_qa}/resume",
        headers=hdr_a,
        json={"approved": True, "expected_payload_sha256": sha2},
    )
    assert replay.status_code in (404, 409)
    assert adk_calls == []
    assert "aarav.k@example.edu" not in caplog.text
    assert "9820012345" not in caplog.text


def test_adk_hitl_downstream_separation_manual_override_cancel_expiry_and_degradation(
    isolated_agent_api_env: tuple[Any, _FakeAPIStructuredModel, list[str], str],
) -> None:
    """Scenarios 4-9: ADK gate, separate downstream checkpoints, override/decline, cancel, expiry, DB/Gemini 503."""
    client, fake_llm, adk_calls, _ = isolated_agent_api_env
    app = client.app
    sess = client.post("/api/v1/agents/session", json={}).json()
    hdr = {
        "X-Agent-Session-ID": sess["session_id"],
        "X-Agent-Session-Token": sess["session_access_token"],
    }

    receipt_txt = (
        "CASCADE INSTITUTE - FEE RECEIPT\n"
        "Student: Vikram Menon | Email: vikram@example.edu\n"
        "Tuition Fee: INR 40000.00 | Lab Fee: INR 5000.00 | Total Paid: INR 45000.00 | Balance Due: INR 0.00 | Date: 2026-08-18"
    )

    # 1. Ambiguous natural-language request -> pauses at ADK gate -> approve -> pauses at Checkpoint A
    nl_start = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={
            "user_request": "Please look through C:\\Users\\vikram\\Vikram_Slip.pdf and check what is inside.",
            "text": receipt_txt,
            "include_summary_checkpoint": True,
        },
    ).json()
    assert nl_start["status"] == "awaiting_approval"
    wf = nl_start["workflow_id"]
    rev_adk = client.get(f"/api/v1/agents/workflows/{wf}/review", headers=hdr).json()
    assert rev_adk["gate_type"] == "adk_intent_interpretation"
    assert "vikram@example.edu" not in rev_adk["proposed_outbound_payload"]
    assert "Vikram_Slip.pdf" not in rev_adk["proposed_outbound_payload"]
    assert adk_calls == []

    after_adk = client.post(
        f"/api/v1/agents/workflows/{wf}/resume",
        headers=hdr,
        json={"approved": True, "expected_payload_sha256": rev_adk["payload_sha256"]},
    ).json()
    assert len(adk_calls) == 1
    assert fake_llm.calls == []  # Downstream external Stage 3 NOT auto-authorized!
    assert after_adk["status"] == "awaiting_approval"
    rev_a = client.get(f"/api/v1/agents/workflows/{wf}/review", headers=hdr).json()
    assert rev_a["gate_type"] == "stage3_checkpoint_a"

    # Approve Checkpoint A with manual_category_override -> pauses cleanly at Checkpoint B
    after_a = client.post(
        f"/api/v1/agents/workflows/{wf}/resume",
        headers=hdr,
        json={
            "approved": True,
            "expected_payload_sha256": rev_a["payload_sha256"],
            "manual_category_override": "Receipt",
        },
    ).json()
    assert after_a["status"] == "awaiting_approval"
    rev_b = client.get(f"/api/v1/agents/workflows/{wf}/review", headers=hdr).json()
    assert rev_b["gate_type"] == "stage3_checkpoint_b"
    assert rev_b["payload_sha256"] != rev_a["payload_sha256"]

    done = client.post(
        f"/api/v1/agents/workflows/{wf}/resume",
        headers=hdr,
        json={"approved": True, "expected_payload_sha256": rev_b["payload_sha256"]},
    ).json()
    assert done["status"] == "completed"
    assert done["extraction_result"] is not None
    assert done["validation_result"] is not None
    assert done["summary_result"] is not None
    assert done["checkpoint_cleaned_up"] is True

    # 2. Manual category correction with approved=False preserves local results WITHOUT external call
    calls_before = len(fake_llm.calls)
    decl_start = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={
            "explicit_intent": "document_analysis_and_validation",
            "text": receipt_txt,
        },
    ).json()
    wf_decl = decl_start["workflow_id"]
    rev_decl = client.get(f"/api/v1/agents/workflows/{wf_decl}/review", headers=hdr).json()
    decl_done = client.post(
        f"/api/v1/agents/workflows/{wf_decl}/resume",
        headers=hdr,
        json={
            "approved": False,
            "expected_payload_sha256": rev_decl["payload_sha256"],
            "manual_category_override": "Invoice",
        },
    ).json()
    assert decl_done["status"] == "partial_success"
    assert decl_done["classification_result"]["manual_category_override"] == "Invoice"
    assert "extraction_result" not in decl_done
    assert len(fake_llm.calls) == calls_before

    # 3. Workflow cancellation + artifact cleanup
    canc_start = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={"explicit_intent": "document_analysis_and_validation", "text": receipt_txt},
    ).json()
    wf_c = canc_start["workflow_id"]
    del_resp = client.delete(f"/api/v1/agents/workflows/{wf_c}", headers=hdr)
    assert del_resp.status_code == 200
    assert del_resp.json()["cancelled"] is True
    assert del_resp.json()["checkpoint_cleaned_up"] is True
    assert client.get(f"/api/v1/agents/workflows/{wf_c}", headers=hdr).status_code in (404, 410)

    # 4. Session expiration invalidates associated agent workflows immediately
    sess_exp = client.post("/api/v1/agents/session", json={"ttl_seconds": 60}).json()
    hdr_exp = {
        "X-Agent-Session-ID": sess_exp["session_id"],
        "X-Agent-Session-Token": sess_exp["session_access_token"],
    }
    exp_start = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_exp,
        json={"explicit_intent": "document_analysis_and_validation", "text": receipt_txt},
    ).json()
    wf_exp = exp_start["workflow_id"]
    app.state.rag_api_service._sessions[sess_exp["session_id"]].expires_at_monotonic = time.monotonic() - 1.0
    assert client.get(f"/api/v1/agents/workflows/{wf_exp}", headers=hdr_exp).status_code == 404
    assert app.state.agent_api_service._orchestrator.runtime_store.get(wf_exp) is None

    # 5. Unavailable PostgreSQL degrades Stage 4 search cleanly while local classification keeps working
    agent_svc = app.state.agent_api_service
    agent_svc._container._rag_retrieval_service.repository.settings = RAGSettings(
        _env_file=None,
        rag_enabled=True,
        database_url="postgresql://bad:bad@127.0.0.1:59999/no_db",
        db_connect_timeout_seconds=1.0,
    )
    srch_fail = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={"explicit_intent": "document_search", "query": "tuition"},
    ).json()
    assert srch_fail["status"] == "failed"
    assert any("SERVICE_UNAVAILABLE" in e for e in srch_fail["errors"])

    # Local classification still succeeds cleanly
    cls_ok = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={"explicit_intent": "document_classification", "text": receipt_txt},
    ).json()
    assert cls_ok["status"] == "completed"

    # 6. Gemini HTTP 503 preserves local classification/PII cleanly
    fake_llm.mode = "http_503"
    s503 = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={"explicit_intent": "document_analysis_and_validation", "text": receipt_txt},
    ).json()
    rev_503 = client.get(f"/api/v1/agents/workflows/{s503['workflow_id']}/review", headers=hdr).json()
    r503 = client.post(
        f"/api/v1/agents/workflows/{s503['workflow_id']}/resume",
        headers=hdr,
        json={"approved": True, "expected_payload_sha256": rev_503["payload_sha256"]},
    ).json()
    assert r503["status"] == "partial_success"
    assert r503["extraction_result"]["extraction_status"] == "failed_unavailable"

    # 7. Validation checks: 415 unsupported Content-Type and 413 body cap
    bad_ct = client.post(
        "/api/v1/agents/workflows",
        headers={**hdr, "Content-Type": "text/plain"},
        content=b"hello",
    )
    assert bad_ct.status_code == 415
    big_json = client.post(
        "/api/v1/agents/workflows",
        headers=hdr,
        json={"explicit_intent": "document_classification", "text": "X" * (1_100_000)},
    )
    assert big_json.status_code == 413
