"""FastAPI Stage 4 Phase 4.5 integration tests covering /api/v1/rag/* endpoints, sessions, privacy, concurrency, and failures."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
from collections.abc import Iterator
from typing import Any

import httpx
import pymupdf
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from psycopg import sql

from backend.config import Settings
from backend.main import create_app
from backend.services.rag_service import RAGAPIService
from ml.genai import GeminiStructuredClient, GenAISettings
from ml.rag import GeminiRAGCitationItem, GeminiRAGAnswerOutput, RAGSettings, initialize_database_schema
from ml.rag.database import get_db_connection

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


class _FakeStructuredChatModel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def with_structured_output(self, schema: Any):
        def _invoke(prompt_val: Any) -> Any:
            self.calls.append(schema.__name__)
            return self._handler(prompt_val, schema)

        return RunnableLambda(_invoke)


def _human_text(prompt_val: Any) -> str:
    msgs = getattr(prompt_val, "messages", None)
    if msgs and len(msgs) >= 2:
        return str(getattr(msgs[1], "content", msgs[1]))
    return str(prompt_val)


def _fake_client(fake_llm: Any, *, enabled: bool = True) -> GeminiStructuredClient:
    return GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=enabled,
            google_api_key="AIzaFakeRagApiSecretKey987654321" if enabled else None,
            gemini_model="gemini-3.5-flash-lite",
            genai_timeout_seconds=15.0,
        ),
        chat_model_override=fake_llm,
    )


@pytest.fixture()
def isolated_rag_app_env() -> Iterator[tuple[Any, _FakeStructuredChatModel, str]]:
    """Spin up FastAPI app wired to an isolated test schema in docusafe_rag_test and drop schema on teardown."""
    dsn = _resolve_test_dsn()
    schema = f"test_ragapi_{secrets.token_hex(4)}"
    rag_cfg = RAGSettings(
        _env_file=None,
        rag_enabled=True,
        database_url=dsn,
        db_schema=schema,
    )
    status = initialize_database_schema(settings=rag_cfg, schema_name=schema)
    assert status.ready is True

    def _qa_handler(prompt_val: Any, _schema: Any) -> GeminiRAGAnswerOutput:
        text = _human_text(prompt_val)
        headers = re.findall(
            r"\[CHUNK chunk_id=([^\s]+) document_id=([^\s]+)[^\]]*\]\n(.*?)\n\[/CHUNK\]",
            text,
            flags=re.DOTALL,
        )
        assert headers
        c0_id, c0_doc, c0_body = headers[0]
        if "54000" in c0_body or "tuition" in text.lower():
            return GeminiRAGAnswerOutput(
                answer_status="answered",
                answer="The semester tuition fee receipt shows Total Tuition Paid: INR 54000.00.",
                citations=[
                    GeminiRAGCitationItem(
                        chunk_id=c0_id,
                        document_id=c0_doc,
                        supporting_quote="Total Tuition Paid: INR 54000.00",
                    )
                ],
            )
        line = next((ln.strip() for ln in c0_body.splitlines() if ln.strip()), c0_body[:60])
        return GeminiRAGAnswerOutput(
            answer_status="answered",
            answer=f"Grounded finding: {line}",
            citations=[
                GeminiRAGCitationItem(
                    chunk_id=c0_id,
                    document_id=c0_doc,
                    supporting_quote=line[:120],
                )
            ],
        )

    fake_llm = _FakeStructuredChatModel(_qa_handler)
    app = create_app(Settings(allow_legacy_dev_sessions=True))

    try:
        with TestClient(app) as client:
            app.state.rag_api_service = RAGAPIService(
                app.state.settings,
                model_service=app.state.model_service,
                pii_service=app.state.pii_service,
                rag_settings_override=rag_cfg,
                genai_client_override=_fake_client(fake_llm, enabled=True),
            )
            yield client, fake_llm, schema
    finally:
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def _create_session(client: TestClient, *, ttl_seconds: float | None = None) -> tuple[dict[str, str], dict[str, Any]]:
    payload = {"ttl_seconds": ttl_seconds} if ttl_seconds is not None else {}
    r = client.post("/api/v1/rag/session", json=payload)
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-store"
    data = r.json()
    headers = {
        "X-RAG-Session-ID": data["session_id"],
        "X-RAG-Session-Token": data["session_access_token"],
    }
    return headers, data


def test_rag_disabled_by_default_and_stage1_to_3_intact() -> None:
    """With RAG_ENABLED=false, /rag/ready reports disabled cleanly and Stage 1-3 remain ready."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        r_s1 = client.get("/api/v1/ready")
        r_s2 = client.get("/api/v1/pii/ready")
        r_s3 = client.get("/api/v1/genai/ready")
        assert r_s1.status_code == 200
        assert r_s2.status_code == 200
        assert r_s3.status_code == 200

        r_rag = client.get("/api/v1/rag/ready")
        assert r_rag.status_code == 200
        assert r_rag.headers.get("cache-control") == "no-store"
        body = r_rag.json()
        assert body["rag_enabled"] is False
        assert body["status"] == "disabled"
        assert body["production_approved"] is False

        r_sess = client.post("/api/v1/rag/session", json={})
        assert r_sess.status_code == 503
        assert r_sess.json()["error_code"] == "RAG_DISABLED"


def test_rag_postgres_unavailable_does_not_break_stage1_to_3() -> None:
    """Unreachable PostgreSQL returns HTTP 503 on RAG routes while Stage 1-3 stay healthy."""
    app = create_app(Settings(allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        bad_cfg = RAGSettings(
            _env_file=None,
            rag_enabled=True,
            database_url="postgresql://docusafe:badpass@127.0.0.1:59999/nonexistent_db",
            db_connect_timeout_seconds=1,
        )
        app.state.rag_api_service = RAGAPIService(
            app.state.settings,
            model_service=app.state.model_service,
            pii_service=app.state.pii_service,
            rag_settings_override=bad_cfg,
        )
        assert client.get("/api/v1/ready").status_code == 200
        assert client.get("/api/v1/pii/ready").status_code == 200
        assert client.get("/api/v1/genai/ready").status_code == 200

        r_ready = client.get("/api/v1/rag/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["database_ready"] is False

        hdrs, _ = _create_session(client)
        r_list = client.get("/api/v1/rag/documents", headers=hdrs)
        assert r_list.status_code == 503
        assert r_list.json()["error_code"] == "RAG_DATABASE_UNAVAILABLE"


def test_full_rag_api_lifecycle_citations_duplication_and_filename_protection(
    isolated_rag_app_env: tuple[TestClient, _FakeStructuredChatModel, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify full E2E API lifecycle: ready -> session -> upload -> dup -> search -> prepare -> authorize -> delete."""
    client, fake_llm, _ = isolated_rag_app_env
    caplog.set_level(logging.INFO, logger="docusafe")

    r_ready = client.get("/api/v1/rag/ready")
    assert r_ready.status_code == 200
    rb = r_ready.json()
    assert rb["rag_enabled"] is True
    assert rb["embedding_model_ready"] is True
    assert rb["embedding_dimensions"] == 384
    assert rb["database_ready"] is True
    assert rb["pgvector_installed"] is True

    hdrs, sess = _create_session(client)
    assert sess["owner_id"].startswith("dev_owner_")
    # Caller-supplied owner_id is rejected strictly by schema validation
    assert client.post("/api/v1/rag/session", json={"owner_id": "attacker"}).status_code == 422

    # Upload fictional PDF receipt with PII & identifying filename
    pdf_bytes = _pdf_bytes_from_pages(
        [
            [
                "GREENFIELD INSTITUTE OF TECHNOLOGY - TUITION FEE RECEIPT",
                "Student: Aarav Kulkarni | Email: aarav.k@example.edu | Phone: +91 9820112233",
                "Tuition Fee: INR 50000.00 | Lab Fee: INR 4000.00",
                "Total Tuition Paid: INR 54000.00 | Balance Due: INR 0.00",
            ]
        ]
    )
    up1 = client.post(
        "/api/v1/rag/documents",
        headers=hdrs,
        files={"file": ("Aarav_Kulkarni_Private_Receipt.pdf", pdf_bytes, "application/pdf")},
        data={"document_category": "Receipt"},
    )
    assert up1.status_code == 200
    assert up1.headers.get("cache-control") == "no-store"
    d1 = up1.json()
    assert d1["is_duplicate"] is False
    assert d1["document"]["owner_id"] == sess["owner_id"]
    assert d1["document"]["chunk_count"] >= 1
    assert d1["pii_entities_masked"] >= 1
    doc_id = d1["document"]["document_id"]

    # Duplicate upload detection
    up_dup = client.post(
        "/api/v1/rag/documents",
        headers=hdrs,
        files={"file": ("Aarav_Kulkarni_Private_Receipt.pdf", pdf_bytes, "application/pdf")},
        data={"document_category": "Receipt"},
    )
    assert up_dup.status_code == 200
    assert up_dup.json()["is_duplicate"] is True

    # List & get single document metadata
    lst = client.get("/api/v1/rag/documents", headers=hdrs)
    assert lst.status_code == 200
    assert lst.json()["total_documents"] == 1
    det = client.get(f"/api/v1/rag/documents/{doc_id}", headers=hdrs)
    assert det.status_code == 200
    assert det.json()["document"]["document_id"] == doc_id

    # Semantic search
    srch = client.post(
        "/api/v1/rag/search",
        headers=hdrs,
        json={"query": "What is the total tuition paid?", "top_k": 5, "min_score": 0.30},
    )
    assert srch.status_code == 200
    sb = srch.json()
    assert sb["has_sufficient_evidence"] is True
    assert sb["total_matches"] >= 1
    assert sb["retrieval_statistics"]["scores_calibrated"] is False

    # Prepare Q&A with PII in question; verify identifying filename stays out of outbound payload!
    prep = client.post(
        "/api/v1/rag/qa/prepare",
        headers=hdrs,
        json={
            "question": "For aarav.k@example.edu (+91 9820112233), what is the total tuition paid?",
            "document_category": "Receipt",
        },
    )
    assert prep.status_code == 200
    pb = prep.json()
    prep_id = pb["preparation_id"]
    assert pb["has_sufficient_evidence"] is True
    assert "aarav.k@example.edu" not in pb["proposed_outbound_payload"]
    assert "9820112233" not in pb["proposed_outbound_payload"]
    assert "Aarav_Kulkarni" not in pb["proposed_outbound_payload"]

    # Authorize exact SHA-256 -> receive verified grounded answer
    auth = client.post(
        f"/api/v1/rag/qa/{prep_id}/authorize",
        headers=hdrs,
        json={"approved": True, "expected_payload_sha256": pb["payload_sha256"]},
    )
    assert auth.status_code == 200
    ab = auth.json()
    assert ab["answer_status"] == "answered"
    assert "54000.00" in ab["answer"]
    assert len(ab["citations"]) == 1
    assert ab["citations"][0]["document_id"] == doc_id
    assert ab["citations"][0]["citation_verified"] is True
    assert ab["citations"][0]["page_number"] == 1
    assert len(fake_llm.calls) == 1

    # Single-use protection: second authorize fails cleanly with 409
    replay = client.post(
        f"/api/v1/rag/qa/{prep_id}/authorize",
        headers=hdrs,
        json={"approved": True, "expected_payload_sha256": pb["payload_sha256"]},
    )
    assert replay.status_code == 409
    assert replay.json()["error_code"] == "RAG_PREPARATION_ALREADY_USED"

    # Insufficient evidence fast-path skips Gemini cleanly
    prep_none = client.post(
        "/api/v1/rag/qa/prepare",
        headers=hdrs,
        json={"question": "What is the volcanic sulfur density on Jupiter moon Io?"},
    )
    assert prep_none.status_code == 200
    pn_body = prep_none.json()
    assert pn_body["has_sufficient_evidence"] is False
    auth_none = client.post(
        f"/api/v1/rag/qa/{pn_body['preparation_id']}/authorize",
        headers=hdrs,
        json={"approved": True, "expected_payload_sha256": pn_body["payload_sha256"]},
    )
    assert auth_none.status_code == 200
    assert auth_none.json()["answer_status"] == "insufficient_evidence"
    assert len(fake_llm.calls) == 1  # Zero extra LLM call made!

    # Delete document & verify cascade removal + empty list
    del_r = client.delete(f"/api/v1/rag/documents/{doc_id}", headers=hdrs)
    assert del_r.status_code == 200
    assert del_r.json()["deleted"] is True
    assert client.get(f"/api/v1/rag/documents/{doc_id}", headers=hdrs).status_code == 404
    assert client.get("/api/v1/rag/documents", headers=hdrs).json()["total_documents"] == 0

    # Zero sensitive leaks in logs
    logs = caplog.text
    assert "aarav.k@example.edu" not in logs
    assert "9820112233" not in logs
    assert sess["session_access_token"] not in logs
    assert "AIzaFakeRagApiSecretKey" not in logs


def test_session_isolation_tamper_expiry_cancellation_and_deleted_doc_auth(
    isolated_rag_app_env: tuple[TestClient, _FakeStructuredChatModel, str],
) -> None:
    """Verify cross-owner rejection, tampered hash rejection, deleted-doc invalidation, cancel, and expiry."""
    client, _, _ = isolated_rag_app_env

    # Session A uploads a doc
    hdrs_a, _ = _create_session(client)
    hdrs_b, _ = _create_session(client)

    pdf_b = _pdf_bytes_from_pages(
        [
            [
                "METRO HOSPITAL FEE RECEIPT",
                "Patient Fee Paid: INR 12500.00",
                "Receipt Status: Settled in Full",
            ]
        ]
    )
    up_a = client.post(
        "/api/v1/rag/documents",
        headers=hdrs_a,
        files={"file": ("hospital_receipt.pdf", pdf_b, "application/pdf")},
        data={"document_category": "Receipt"},
    )
    doc_a = up_a.json()["document"]["document_id"]

    # Missing / wrong session headers blocked
    assert client.get("/api/v1/rag/documents").status_code == 401
    assert (
        client.get(
            "/api/v1/rag/documents",
            headers={"X-RAG-Session-ID": hdrs_a["X-RAG-Session-ID"], "X-RAG-Session-Token": "wrong"},
        ).status_code
        == 403
    )

    # Cross-owner isolation for list, detail, delete, search, and QA authorize
    assert client.get("/api/v1/rag/documents", headers=hdrs_b).json()["total_documents"] == 0
    assert client.get(f"/api/v1/rag/documents/{doc_a}", headers=hdrs_b).status_code == 404
    assert client.delete(f"/api/v1/rag/documents/{doc_a}", headers=hdrs_b).status_code == 404
    assert (
        client.post("/api/v1/rag/search", headers=hdrs_b, json={"query": "INR 12500.00"}).json()["total_matches"]
        == 0
    )

    prep_a = client.post(
        "/api/v1/rag/qa/prepare",
        headers=hdrs_a,
        json={"question": "How much hospital fee was paid?", "min_score": 0.20},
    ).json()
    prep_a_id = prep_a["preparation_id"]

    # Bob tries to authorize or cancel Alice's preparation -> explicit 403 cross-owner rejection
    cross_auth = client.post(
        f"/api/v1/rag/qa/{prep_a_id}/authorize",
        headers=hdrs_b,
        json={"approved": True, "expected_payload_sha256": prep_a["payload_sha256"]},
    )
    assert cross_auth.status_code == 403
    assert cross_auth.json()["error_code"] == "RAG_CROSS_OWNER_ACCESS"
    assert client.delete(f"/api/v1/rag/qa/{prep_a_id}", headers=hdrs_b).status_code == 403

    # Tampered payload SHA-256 rejected with 409
    bad_hash = "0" * 64 if prep_a["payload_sha256"] != "0" * 64 else "f" * 64
    tamper = client.post(
        f"/api/v1/rag/qa/{prep_a_id}/authorize",
        headers=hdrs_a,
        json={"approved": True, "expected_payload_sha256": bad_hash},
    )
    assert tamper.status_code == 409
    assert tamper.json()["error_code"] == "RAG_PAYLOAD_HASH_MISMATCH"

    # Explicit cancellation via DELETE /qa/{preparation_id}
    cancel = client.delete(f"/api/v1/rag/qa/{prep_a_id}", headers=hdrs_a)
    assert cancel.status_code == 200
    assert cancel.json()["cancelled"] is True
    assert (
        client.post(
            f"/api/v1/rag/qa/{prep_a_id}/authorize",
            headers=hdrs_a,
            json={"approved": True, "expected_payload_sha256": prep_a["payload_sha256"]},
        ).status_code
        == 404
    )

    # Deleting referenced document invalidates pending preparation
    prep_a2 = client.post(
        "/api/v1/rag/qa/prepare",
        headers=hdrs_a,
        json={"question": "What is the hospital fee payment status?", "min_score": 0.20},
    ).json()
    del_resp = client.delete(f"/api/v1/rag/documents/{doc_a}", headers=hdrs_a).json()
    assert del_resp["pending_preparations_invalidated"] >= 1
    assert (
        client.post(
            f"/api/v1/rag/qa/{prep_a2['preparation_id']}/authorize",
            headers=hdrs_a,
            json={"approved": True, "expected_payload_sha256": prep_a2["payload_sha256"]},
        ).status_code
        == 410
    )

    # Session expiry cleanup
    hdrs_exp, sess_exp = _create_session(client, ttl_seconds=60.0)
    rec = client.app.state.rag_api_service._sessions[sess_exp["session_id"]]
    rec.expires_at_monotonic = rec.created_at_monotonic - 1.0
    assert client.get("/api/v1/rag/documents", headers=hdrs_exp).status_code == 404


def test_concurrent_authorization_and_gemini_timeout_handling(
    isolated_rag_app_env: tuple[TestClient, _FakeStructuredChatModel, str],
) -> None:
    """Verify concurrent duplicate authorize returns 409 and Gemini timeout degrades to unavailable."""
    client, _, _ = isolated_rag_app_env
    hdrs, _ = _create_session(client)

    pdf_bytes = _pdf_bytes_from_pages(
        [
            [
                "AURORA TECH INVOICE NUMBER INV-8812",
                "Subscription Services Subtotal: USD 3000.00",
                "Total Payable: USD 3000.00 | Due Date: 2026-11-30",
            ]
        ]
    )
    up = client.post(
        "/api/v1/rag/documents",
        headers=hdrs,
        files={"file": ("aurora_invoice.pdf", pdf_bytes, "application/pdf")},
        data={"document_category": "Invoice"},
    )
    assert up.status_code == 200

    # 1) Simulate concurrent authorization request blocked by per-preparation in-flight flag
    prep1 = client.post(
        "/api/v1/rag/qa/prepare",
        headers=hdrs,
        json={"question": "What is the Aurora Tech total payable?", "min_score": 0.20},
    ).json()
    prec = client.app.state.rag_api_service._sessions[hdrs["X-RAG-Session-ID"]].preparations[
        prep1["preparation_id"]
    ]
    prec.in_flight = True
    try:
        conc = client.post(
            f"/api/v1/rag/qa/{prep1['preparation_id']}/authorize",
            headers=hdrs,
            json={"approved": True, "expected_payload_sha256": prep1["payload_sha256"]},
        )
        assert conc.status_code == 409
        assert conc.json()["error_code"] == "RAG_PREPARATION_CONCURRENT"
    finally:
        prec.in_flight = False

    # 2) Simulate Gemini timeout -> graceful answer_status="unavailable"
    def _timeout_handler(_pv: Any, _s: Any) -> Any:
        raise TimeoutError("Simulated Gemini timeout")

    client.app.state.rag_api_service._genai_client_override = _fake_client(
        _FakeStructuredChatModel(_timeout_handler),
        enabled=True,
    )
    client.app.state.rag_api_service._qa_service._genai_client = (
        client.app.state.rag_api_service._genai_client_override
    )
    auth_timeout = client.post(
        f"/api/v1/rag/qa/{prep1['preparation_id']}/authorize",
        headers=hdrs,
        json={"approved": True, "expected_payload_sha256": prep1["payload_sha256"]},
    )
    assert auth_timeout.status_code == 200
    assert auth_timeout.json()["answer_status"] == "unavailable"
    assert auth_timeout.json()["citations"] == []
