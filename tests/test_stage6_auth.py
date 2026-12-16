"""Stage 6 Phase 6.2 end-to-end authentication, ownership isolation, and PostgreSQL persistence tests."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from psycopg import sql
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from backend.services.auth_service import AuthService
from ml.agents import AgentSettings
from ml.rag import RAGSettings, initialize_database_schema
from ml.rag.database import get_applied_migrations, get_db_connection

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


def _attach_isolated_schema(app: Any, *, dsn: str, schema: str, rag_enabled: bool = False) -> None:
    rag_cfg = RAGSettings(_env_file=None, rag_enabled=rag_enabled, database_url=dsn, db_schema=schema)
    auth_svc = AuthService(app.state.settings, rag_settings=rag_cfg, dsn=dsn, schema_name=schema)
    auth_svc.ensure_schema_ready(raise_on_failure=True)

    app.state.auth_service = auth_svc
    app.state.rag_api_service._rag_settings_override = rag_cfg
    app.state.rag_api_service.auth_service = auth_svc
    app.state.genai_workflow_service.auth_service = auth_svc
    app.state.agent_api_service._rag_settings_override = rag_cfg
    app.state.agent_api_service.auth_service = auth_svc
    app.state.agent_api_service._agent_settings_override = AgentSettings(
        _env_file=None, agent_enabled=True, adk_enabled=False
    )

    auth_svc.register_session_invalidation_callback(app.state.genai_workflow_service.invalidate_auth_session)
    auth_svc.register_session_invalidation_callback(app.state.rag_api_service.invalidate_auth_session)
    auth_svc.register_session_invalidation_callback(app.state.agent_api_service.invalidate_auth_session)


@pytest.fixture()
def isolated_auth_env() -> Iterator[tuple[Any, TestClient, str, str]]:
    """Provision an isolated PostgreSQL schema and FastAPI TestClient cleanly dropped afterward."""
    dsn = _resolve_test_dsn()
    schema = f"test_s6auth_{secrets.token_hex(4)}"
    settings = Settings(
        _env_file=None,
        allow_legacy_dev_sessions=False,
        auth_login_rate_limit_attempts=5,
        auth_login_rate_limit_window_seconds=60.0,
    )
    app = create_app(settings)
    try:
        with TestClient(app) as client:
            _attach_isolated_schema(app, dsn=dsn, schema=schema, rag_enabled=True)
            yield app, client, dsn, schema
    finally:
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_versioned_schema_migrations_idempotent_and_non_destructive() -> None:
    """Verify v1 + v2 schema migrations apply idempotently without disturbing existing documents."""
    dsn = _resolve_test_dsn()
    schema = f"test_s6mig_{secrets.token_hex(4)}"
    try:
        st1 = initialize_database_schema(dsn=dsn, schema_name=schema)
        assert st1.ready is True
        assert st1.schema_ready is True

        migs = get_applied_migrations(dsn=dsn, schema_name=schema)
        assert [m["version"] for m in migs] == [1, 2]
        assert migs[0]["migration_name"] == "stage4_documents_and_chunks"
        assert migs[1]["migration_name"] == "stage6_auth_users_sessions_and_history"

        # Insert a document row, rerun initialize_database_schema, and confirm row survives untouched
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL(
                            """
                            INSERT INTO {schema}.documents (
                                document_id, owner_id, document_name, document_category, content_hash, chunk_count
                            )
                            VALUES ('doc_keep_1', 'owner_keep', 'keep.pdf', 'Invoice', %s, 1);
                            """
                        ).format(schema=sql.Identifier(schema)),
                        ("a" * 64,),
                    )

        st2 = initialize_database_schema(dsn=dsn, schema_name=schema)
        assert st2.ready is True
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SELECT document_id FROM {schema}.documents WHERE document_id = 'doc_keep_1';").format(
                        schema=sql.Identifier(schema)
                    )
                )
                assert cur.fetchone() == ("doc_keep_1",)
    finally:
        with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_registration_argon2_long_password_rate_limit_and_no_secret_logs(
    isolated_auth_env: tuple[Any, TestClient, str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify registration, Argon2id hashing, >100-char passwords, duplicate rejection, rate limits, and clean logs."""
    caplog.set_level(logging.INFO)
    _app, client, dsn, schema = isolated_auth_env

    # Long 120-char passphrase exceeding legacy 72-byte bcrypt caps
    long_pw = "CorrectHorseBatteryStaple-" * 4 + "SafeDocu2026!987"
    assert len(long_pw) > 100

    r_reg = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Ananya   Deshpande",
            "email": "  Ananya.Deshpande@Example.EDU ",
            "password": long_pw,
        },
    )
    assert r_reg.status_code == 201
    assert r_reg.headers.get("cache-control") == "no-store"
    reg_body = r_reg.json()
    tok1 = reg_body["access_token"]
    assert reg_body["user"]["full_name"] == "Ananya Deshpande"
    assert reg_body["user"]["email"] == "ananya.deshpande@example.edu"

    # Duplicate normalized email rejected cleanly
    r_dup = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Ananya Two",
            "email": "ANANYA.DESHPANDE@example.edu",
            "password": "AnotherStrongPassword123!",
        },
    )
    assert r_dup.status_code == 409
    assert r_dup.json()["error_code"] == "EMAIL_ALREADY_REGISTERED"

    # DB stores Argon2id hash & SHA-256 digest only (never plaintext password or raw token)
    with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("SELECT password_hash FROM {schema}.users WHERE normalized_email = %s;").format(
                    schema=sql.Identifier(schema)
                ),
                ("ananya.deshpande@example.edu",),
            )
            pw_hash = str(cur.fetchone()[0])
            assert pw_hash.startswith("$argon2id$")
            assert long_pw not in pw_hash

            cur.execute(
                sql.SQL("SELECT token_digest FROM {schema}.auth_sessions WHERE session_id = %s;").format(
                    schema=sql.Identifier(schema)
                ),
                (reg_body["session_id"],),
            )
            digest = str(cur.fetchone()[0])
            assert len(digest) == 64
            assert digest != tok1

    # Full 120-char passphrase distinguishes trailing suffix (no 72-byte silent truncation!)
    r_bad_suffix = client.post(
        "/api/v1/auth/login",
        json={"email": "ananya.deshpande@example.edu", "password": long_pw + "_EXTRA"},
    )
    assert r_bad_suffix.status_code == 401
    assert r_bad_suffix.json()["error_code"] == "INVALID_CREDENTIALS"

    # Generic error matches unknown email too (prevents enumeration)
    r_unknown = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.edu", "password": "SomePassword123!"},
    )
    assert r_unknown.status_code == 401
    assert r_unknown.json()["error_code"] == "INVALID_CREDENTIALS"

    # Login rate limiter kicks in after 5 failed attempts for this email/IP
    for _ in range(4):
        r_fail = client.post(
            "/api/v1/auth/login",
            json={"email": "ananya.deshpande@example.edu", "password": "WrongPassword999"},
        )
        assert r_fail.status_code == 401
    r_limited = client.post(
        "/api/v1/auth/login",
        json={"email": "ananya.deshpande@example.edu", "password": long_pw},
    )
    assert r_limited.status_code == 429
    assert r_limited.json()["error_code"] == "AUTH_RATE_LIMITED"

    # Logs must never contain plaintext passwords or bearer tokens
    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert long_pw not in joined_logs
    assert tok1 not in joined_logs


def test_legacy_dev_sessions_disabled_and_unauthenticated_requests_rejected(
    isolated_auth_env: tuple[Any, TestClient, str, str],
) -> None:
    """Confirm ALLOW_LEGACY_DEV_SESSIONS=false blocks dev sessions and anonymous protected API access."""
    _app, client, _dsn, _schema = isolated_auth_env

    # Health & readiness remain reachable without tokens
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/ready").status_code == 200

    # Protected auth, Stage 1-2 processing, RAG, Stage 3, and Stage 5 endpoints require Bearer authentication
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/dashboard").status_code == 401
    assert client.post("/api/v1/classify/text", json={"text": "Invoice Total $100"}).status_code == 401
    assert client.post("/api/v1/pii/detect", json={"text": "Email: a@example.com"}).status_code == 401
    assert client.post("/api/v1/pii/mask", json={"text": "Email: a@example.com"}).status_code == 401
    assert client.get("/api/v1/rag/documents").status_code == 401
    assert client.post("/api/v1/rag/search", json={"query": "invoice total"}).status_code == 401
    assert client.post("/api/v1/agents/workflows", json={"explicit_intent": "document_classification", "text": "hello"}).status_code == 401

    pdf_bytes = _pdf_bytes_from_lines(["COMMERCIAL INVOICE", "Total Amount: $100.00"])
    r_an = client.post("/api/v1/analysis/start", files={"file": ("inv.pdf", pdf_bytes, "application/pdf")})
    assert r_an.status_code == 401

    # Legacy dev session issuance endpoints explicitly rejected
    r_rag_dev = client.post("/api/v1/rag/session", json={})
    assert r_rag_dev.status_code == 403
    assert r_rag_dev.json()["error_code"] == "LEGACY_DEV_SESSIONS_DISABLED"

    r_ag_dev = client.post("/api/v1/agents/session", json={})
    assert r_ag_dev.status_code == 403
    assert r_ag_dev.json()["error_code"] == "LEGACY_DEV_SESSIONS_DISABLED"


def test_cross_user_isolation_history_logout_cleanup_and_restart_persistence(
    isolated_auth_env: tuple[Any, TestClient, str, str],
) -> None:
    """Verify multi-user isolation (Stage 3/4/5), logout workflow cleanup, password reset revocation, and restart persistence."""
    app, client, dsn, schema = isolated_auth_env

    # Register User A & User B
    ra = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Rohan Kulkarni", "email": "rohan.a@example.org", "password": "AlphaPassword!2026"},
    ).json()
    rb = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Meera Nair", "email": "meera.b@example.org", "password": "BetaPassword!2026"},
    ).json()
    hdr_a = {"Authorization": f"Bearer {ra['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {rb['access_token']}"}

    # Initial authenticated dashboards must report honest zero metrics (no dummy numbers)
    da0 = client.get("/api/v1/auth/dashboard", headers=hdr_a).json()
    assert da0["total_documents"] == 0
    assert da0["total_history_events"] == 0
    assert da0["recent_documents"] == []

    # User A indexes a PDF document -> stored under User A UUID + document_history updated
    inv_pdf = _pdf_bytes_from_lines([
        "COMMERCIAL INVOICE",
        "Invoice No: INV-2026-S601 | Date: 2026-11-15",
        "Vendor: Orion Logistics Ltd | Bill To: Rohan Kulkarni (rohan.a@example.org)",
        "Subtotal: $500.00 | Tax: $50.00 | Total Amount: $550.00",
    ])
    r_idx = client.post(
        "/api/v1/rag/documents",
        headers=hdr_a,
        files={"file": ("orion_invoice.pdf", inv_pdf, "application/pdf")},
        data={"document_category": "Invoice"},
    )
    assert r_idx.status_code == 200
    doc_id = r_idx.json()["document"]["document_id"]
    assert r_idx.json()["document"]["owner_id"] == ra["user"]["user_id"]

    # Dashboard shows 1 real indexed document + history for User A, 0 for User B
    da1 = client.get("/api/v1/auth/dashboard", headers=hdr_a).json()
    assert da1["total_documents"] == 1
    assert da1["total_history_events"] >= 1
    assert da1["categories"][0]["category"] == "Invoice"
    assert da1["categories"][0]["document_count"] == 1

    db1 = client.get("/api/v1/auth/dashboard", headers=hdr_b).json()
    assert db1["total_documents"] == 0
    assert db1["categories"] == []

    # User B cannot access/delete/search User A's indexed document
    assert client.get("/api/v1/rag/documents", headers=hdr_b).json()["total_documents"] == 0
    assert client.get(f"/api/v1/rag/documents/{doc_id}", headers=hdr_b).status_code == 404
    assert client.delete(f"/api/v1/rag/documents/{doc_id}", headers=hdr_b).status_code == 404
    r_search_b = client.post("/api/v1/rag/search", headers=hdr_b, json={"query": "Orion Logistics total"})
    assert r_search_b.status_code == 200
    assert r_search_b.json()["total_matches"] == 0

    # Cross-user Stage 3 & Stage 5 workflow isolation
    r_s3 = client.post(
        "/api/v1/analysis/start",
        headers=hdr_a,
        files={"file": ("orion_invoice.pdf", inv_pdf, "application/pdf")},
    )
    assert r_s3.status_code == 200
    wf3_id = r_s3.json()["workflow_id"]
    wf3_tok = r_s3.json()["workflow_access_token"]
    r_s3_cross = client.get(
        f"/api/v1/analysis/{wf3_id}",
        headers={**hdr_b, "X-Workflow-Token": wf3_tok},
    )
    assert r_s3_cross.status_code == 403
    assert r_s3_cross.json()["error_code"] == "CROSS_USER_WORKFLOW_ACCESS"

    r_s5 = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        json={
            "explicit_intent": "document_classification",
            "text": "COMMERCIAL INVOICE Total Amount: $550.00",
        },
    )
    assert r_s5.status_code == 200
    wf5_id = r_s5.json()["workflow_id"]
    # Pause another Stage 5 workflow at HITL gate so we can confirm logout cleans it
    r_s5_hitl = client.post(
        "/api/v1/agents/workflows",
        headers=hdr_a,
        json={
            "explicit_intent": "grounded_question_answering",
            "query": "What is the total amount on the Orion invoice?",
        },
    )
    assert r_s5_hitl.status_code == 200
    wf5_pending = r_s5_hitl.json()["workflow_id"]
    assert client.get(f"/api/v1/agents/workflows/{wf5_pending}", headers=hdr_b).status_code == 403

    # Update profile & preferences for User A
    r_patch = client.patch(
        "/api/v1/auth/me",
        headers=hdr_a,
        json={"full_name": "Rohan K. Updated", "preferences": {"default_masking_mode": "partial_masking"}},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["full_name"] == "Rohan K. Updated"

    # Logout cleans transient Stage 3/5 workflows + revokes Bearer token while preserving PostgreSQL documents!
    r_out = client.post("/api/v1/auth/logout", headers=hdr_a)
    assert r_out.status_code == 200
    assert r_out.json()["logged_out"] is True
    assert client.get("/api/v1/auth/me", headers=hdr_a).status_code == 401

    # Sign back in cleanly -> persistent docs & history remain intact, while transient pre-logout workflows are purged
    ra2 = client.post(
        "/api/v1/auth/login",
        json={"email": "rohan.a@example.org", "password": "AlphaPassword!2026"},
    ).json()
    hdr_a2 = {"Authorization": f"Bearer {ra2['access_token']}"}
    r_chk_wf = client.get(f"/api/v1/agents/workflows/{wf5_pending}", headers=hdr_a2)
    assert r_chk_wf.status_code == 404, f"Unexpected {r_chk_wf.status_code}: {r_chk_wf.text}"
    assert client.get(f"/api/v1/analysis/{wf3_id}", headers={**hdr_a2, "X-Workflow-Token": wf3_tok}).status_code == 404
    assert client.get("/api/v1/rag/documents", headers=hdr_a2).json()["total_documents"] == 1

    # Change password revokes ALL active sessions for User A cleanly
    ra3 = client.post(
        "/api/v1/auth/login",
        json={"email": "rohan.a@example.org", "password": "AlphaPassword!2026"},
    ).json()
    hdr_a3 = {"Authorization": f"Bearer {ra3['access_token']}"}

    r_cpw = client.post(
        "/api/v1/auth/change-password",
        headers=hdr_a2,
        json={"current_password": "AlphaPassword!2026", "new_password": "GammaPassword!2027"},
    )
    assert r_cpw.status_code == 200
    assert r_cpw.json()["revoked_sessions_count"] >= 2
    assert r_cpw.json()["reauthentication_required"] is True
    assert client.get("/api/v1/auth/me", headers=hdr_a2).status_code == 401
    assert client.get("/api/v1/auth/me", headers=hdr_a3).status_code == 401
    assert client.post(
        "/api/v1/auth/login",
        json={"email": "rohan.a@example.org", "password": "AlphaPassword!2026"},
    ).status_code == 401

    # Simulate fresh FastAPI process startup against the same PostgreSQL schema
    fresh_app = create_app(Settings(_env_file=None, allow_legacy_dev_sessions=False))
    with TestClient(fresh_app) as fresh_client:
        _attach_isolated_schema(fresh_app, dsn=dsn, schema=schema, rag_enabled=True)
        r_login_after_restart = fresh_client.post(
            "/api/v1/auth/login",
            json={"email": "rohan.a@example.org", "password": "GammaPassword!2027"},
        )
        assert r_login_after_restart.status_code == 200
        hdr_restart = {"Authorization": f"Bearer {r_login_after_restart.json()['access_token']}"}

        dash_restart = fresh_client.get("/api/v1/auth/dashboard", headers=hdr_restart).json()
        assert dash_restart["total_documents"] == 1
        assert fresh_client.get("/api/v1/auth/me", headers=hdr_restart).json()["full_name"] == "Rohan K. Updated"

        # Old interrupted workflow ID from prior process yields explicit 404 not-found/interrupted
        r_interrupted = fresh_client.get(f"/api/v1/agents/workflows/{wf5_id}", headers=hdr_restart)
        assert r_interrupted.status_code == 404
        assert r_interrupted.json()["error_code"] == "AGENT_WORKFLOW_NOT_FOUND"

    # Expired session token rejection
    with get_db_connection(dsn=dsn, register_pgvector=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("UPDATE {schema}.auth_sessions SET expires_at = %s WHERE session_id = %s;").format(
                        schema=sql.Identifier(schema)
                    ),
                    (datetime.now(timezone.utc) - timedelta(seconds=10), rb["session_id"]),
                )
    r_exp = client.get("/api/v1/auth/me", headers=hdr_b)
    assert r_exp.status_code == 401
    assert r_exp.json()["error_code"] == "AUTH_SESSION_EXPIRED"


def test_streamlit_unauthenticated_guard_never_bypasses_auth() -> None:
    """Verify unauthenticated Streamlit visitors see Sign In gate on protected routes without leaking stats."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["auth_token"] is None
    # Welcome / Sign In form rendered instead of dashboard stats
    form_ids = {f.key for f in at.get("form")} if hasattr(at, "get") else set()
    # Confirm no fake authenticated user in state and Sign In form buttons exist
    all_btn_labels = [str(b.label) for b in at.button]
    assert any("Sign In" in lbl for lbl in all_btn_labels)
