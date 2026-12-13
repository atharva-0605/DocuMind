"""Phase 6.5.3.3 Focused Verification: AI Service Reliability, Retry/Timeout Bounds, Fallbacks & Privacy."""

from __future__ import annotations

import json
import secrets
import time
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from ml.agents.adk_agent import DocuSafeADKIntentAgent, _classify_adk_exception
from ml.agents.config import AgentSettings
from ml.agents.intent_service import ADKIntentService
from ml.agents.registry import AgentToolRegistry
from ml.agents.workflow import AgentWorkflowOrchestrator
from ml.genai.classifier import GeminiSemanticOutput, SemanticClassificationService
from ml.genai.client import (
    GeminiInvocationError,
    GeminiStructuredClient,
    GenAIConfigurationError,
    GenAIDisabledError,
)
from ml.genai.config import GenAISettings
from ml.genai.privacy import PrivacyAuthorizationError, authorize_external_payload
from ml.genai.workflow import DocumentAnalysisService, _is_genai_unavailable_blocker
from ml.pii.redaction import verify_redacted_document


class _DummySchema(BaseModel):
    label: str = Field(min_length=1)


_DUMMY_PROMPT = ChatPromptTemplate.from_messages([("human", "{text}")])


class _FakeChatModel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: int = 0

    def with_structured_output(self, schema: Any):
        def _invoke(prompt_val: Any) -> Any:
            self.calls += 1
            return self._handler(self.calls, prompt_val, schema)

        return RunnableLambda(_invoke)


class _RateLimitWithRetryAfter(RuntimeError):
    def __init__(self, msg: str, *, status_code: int = 429, retry_after: str | None = None) -> None:
        super().__init__(msg)
        self.status_code = status_code
        self.headers = {"Retry-After": retry_after} if retry_after is not None else {}


def _enabled_cfg(max_retries: int = 1, timeout_s: float = 10.0) -> GenAISettings:
    return GenAISettings(
        _env_file=None,
        genai_enabled=True,
        gemini_model="gemini-3.5-flash-lite",
        genai_timeout_seconds=timeout_s,
        genai_max_retries=max_retries,
        google_api_key="AIzaDummyMockSecretKeyForRedactionTest12345",
    )


def test_client_retries_rate_limit_and_server_errors_cleanly_within_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bounded Retry-After rate-limit recovery, 503 backoff recovery, and deadline guard."""
    sleeps: list[float] = []
    monkeypatch.setattr("ml.genai.client.time.sleep", lambda s: sleeps.append(s))

    # 1. HTTP 429 with Retry-After=0.5s succeeds on attempt 2
    def _h_429_recover(attempt: int, _pv: Any, _sc: Any) -> Any:
        if attempt == 1:
            raise _RateLimitWithRetryAfter("429 Too Many Requests", status_code=429, retry_after="0.5")
        return _DummySchema(label="Invoice")

    m1 = _FakeChatModel(_h_429_recover)
    c1 = GeminiStructuredClient(_enabled_cfg(max_retries=1, timeout_s=5.0), chat_model_override=m1)
    out1 = c1.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "hello"}, output_schema=_DummySchema)
    assert out1.label == "Invoice"
    assert m1.calls == 2
    assert sleeps == [0.5]

    # 2. HTTP 503 succeeds on attempt 2 using bounded jittered backoff
    sleeps.clear()

    def _h_503_recover(attempt: int, _pv: Any, _sc: Any) -> Any:
        if attempt == 1:
            raise _RateLimitWithRetryAfter("503 Service Unavailable", status_code=503)
        return _DummySchema(label="Receipt")

    m2 = _FakeChatModel(_h_503_recover)
    c2 = GeminiStructuredClient(_enabled_cfg(max_retries=1, timeout_s=5.0), chat_model_override=m2)
    out2 = c2.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "hello"}, output_schema=_DummySchema)
    assert out2.label == "Receipt"
    assert m2.calls == 2
    assert len(sleeps) == 1 and 0.1 <= sleeps[0] <= 1.0

    # 3. Retry-After exceeding total request deadline aborts immediately without sleeping
    sleeps.clear()

    def _h_long_retry_after(_attempt: int, _pv: Any, _sc: Any) -> Any:
        raise _RateLimitWithRetryAfter("429 Too Many Requests", status_code=429, retry_after="30")

    m3 = _FakeChatModel(_h_long_retry_after)
    c3 = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=3.0), chat_model_override=m3)
    with pytest.raises(GeminiInvocationError) as exc_info:
        c3.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "hello"}, output_schema=_DummySchema)
    assert exc_info.value.failure_category == "rate_limited"
    assert m3.calls == 1
    assert sleeps == []


def test_client_no_retry_for_quota_config_invalid_response_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exhausted quota, bad credentials/models, malformed outputs, and timeouts never retry blindly or leak keys."""
    sleeps: list[float] = []
    monkeypatch.setattr("ml.genai.client.time.sleep", lambda s: sleeps.append(s))

    # 1. Exhausted quota -> 1 attempt only, quota_exhausted category
    def _h_quota(_a: int, _pv: Any, _sc: Any) -> Any:
        raise _RateLimitWithRetryAfter(
            "429 You exceeded your current quota, check your plan and billing details",
            status_code=429,
        )

    mq = _FakeChatModel(_h_quota)
    cq = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=5.0), chat_model_override=mq)
    with pytest.raises(GeminiInvocationError) as eq:
        cq.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert eq.value.failure_category == "quota_exhausted"
    assert mq.calls == 1 and sleeps == []

    # 2. Invalid credentials (401) leaking API key -> GenAIConfigurationError, zero retries, key redacted
    def _h_401(_a: int, _pv: Any, _sc: Any) -> Any:
        raise RuntimeError("401 UNAUTHENTICATED: API key AIzaDummyMockSecretKeyForRedactionTest12345 is invalid")

    m401 = _FakeChatModel(_h_401)
    c401 = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=5.0), chat_model_override=m401)
    with pytest.raises(GenAIConfigurationError) as e401:
        c401.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert "AIzaDummyMockSecretKey" not in str(e401.value)
    assert "[REDACTED_KEY]" in str(e401.value)
    assert m401.calls == 1 and sleeps == []

    # 3. Unavailable Gemini model (404) -> GenAIConfigurationError, zero retries
    def _h_404(_a: int, _pv: Any, _sc: Any) -> Any:
        raise RuntimeError("404 models/gemini-bad-model is not found for API version v1beta")

    m404 = _FakeChatModel(_h_404)
    c404 = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=5.0), chat_model_override=m404)
    with pytest.raises(GenAIConfigurationError):
        c404.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert m404.calls == 1

    # 4. Connection failure -> bounded retry then connection_error failure
    def _h_conn(_a: int, _pv: Any, _sc: Any) -> Any:
        raise ConnectionError("Failed to establish a new connection: network unreachable")

    mc = _FakeChatModel(_h_conn)
    cc = GeminiStructuredClient(_enabled_cfg(max_retries=1, timeout_s=5.0), chat_model_override=mc)
    with pytest.raises(GeminiInvocationError) as ec:
        cc.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert ec.value.failure_category == "connection_error"
    assert mc.calls == 2 and len(sleeps) == 1
    sleeps.clear()

    # 5. Persistent 429 -> bounded retry then rate_limited failure
    def _h_429_persist(_a: int, _pv: Any, _sc: Any) -> Any:
        raise _RateLimitWithRetryAfter("429 Too Many Requests", status_code=429)

    mp = _FakeChatModel(_h_429_persist)
    cp = GeminiStructuredClient(_enabled_cfg(max_retries=1, timeout_s=5.0), chat_model_override=mp)
    with pytest.raises(GeminiInvocationError) as ep:
        cp.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert ep.value.failure_category == "rate_limited"
    assert mp.calls == 2 and len(sleeps) == 1
    sleeps.clear()

    # 6. Malformed structured output & empty None output -> invalid_response, zero retries
    def _h_malformed(_a: int, _pv: Any, _sc: Any) -> Any:
        return {"bad_field": 123}

    mm = _FakeChatModel(_h_malformed)
    cm = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=5.0), chat_model_override=mm)
    with pytest.raises(GeminiInvocationError) as em:
        cm.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert em.value.failure_category == "invalid_response"
    assert mm.calls == 1

    def _h_empty(_a: int, _pv: Any, _sc: Any) -> Any:
        return None

    me = _FakeChatModel(_h_empty)
    ce = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=5.0), chat_model_override=me)
    with pytest.raises(GeminiInvocationError) as ee:
        ce.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert ee.value.failure_category == "invalid_response"
    assert me.calls == 1

    # 7. Slow hanging response -> timeout error without sleeping/retrying
    def _h_slow(_a: int, _pv: Any, _sc: Any) -> Any:
        time.sleep(1.5)
        return _DummySchema(label="Late")

    # Restore real sleep inside thread timeout check while verifying short deadline
    monkeypatch.undo()
    ms = _FakeChatModel(_h_slow)
    cs = GeminiStructuredClient(_enabled_cfg(max_retries=2, timeout_s=0.6), chat_model_override=ms)
    with pytest.raises(GeminiInvocationError) as et:
        cs.invoke_structured(prompt=_DUMMY_PROMPT, prompt_inputs={"text": "x"}, output_schema=_DummySchema)
    assert et.value.failure_category == "timeout"
    assert ms.calls == 1


def test_stage3_partial_preservation_invalid_key_and_sha256_integrity() -> None:
    """Verify invalid credentials/model in Stage 3 semantic fallback or extraction preserve local Stage 1+2 cleanly."""
    assert _is_genai_unavailable_blocker("AI service configuration unavailable: 401 UNAUTHENTICATED")
    assert _is_genai_unavailable_blocker("API quota exhausted")
    assert _is_genai_unavailable_blocker("404 models/missing not found")
    assert not _is_genai_unavailable_blocker("INSUFFICIENT_SUPPORTING_EVIDENCE")

    # Fake 401 config rejection in Stage 3 workflow
    def _raise_401(_a: int, _pv: Any, _sc: Any) -> Any:
        raise RuntimeError("401 API_KEY_INVALID: AIzaSecretKeyDoNotLeak99999")

    client = GeminiStructuredClient(_enabled_cfg(max_retries=1, timeout_s=5.0), chat_model_override=_FakeChatModel(_raise_401))
    svc = DocumentAnalysisService(genai_client=client)

    ambiguous_doc = "Random general memo note from Priya Sharma (priya@example.edu) without clear invoice or resume headers."
    start_resp = svc.start_analysis(raw_text=ambiguous_doc, skip_stage2_model=False)
    assert start_resp.workflow_status == "awaiting_privacy_review"
    assert start_resp.pii_masking_result is not None
    assert start_resp.pii_masking_result.total_masked_entities >= 1

    # Tampered reviewed text must fail SHA-256 verification before any Gemini call
    clean_payload = svc.get_review_payload(start_resp.request_id, checkpoint="A")
    internal_prep = svc._resolve_state(start_resp.request_id).prepared_external
    assert internal_prep is not None
    auth_good = authorize_external_payload(internal_prep, reviewed_text=clean_payload, reviewer_confirmed=True)
    with pytest.raises(PrivacyAuthorizationError):
        svc.resume_after_privacy_authorization(
            start_resp.request_id,
            reviewed_text=clean_payload + " EXTRA_TAMPERED",
            authorization=auth_good,
        )

    # Valid authorization encounters 401 during semantic fallback -> partial_success (NOT unsupported_document), no key leak
    resumed = svc.resume_after_privacy_authorization(
        start_resp.request_id,
        reviewed_text=clean_payload,
        reviewer_confirmed=True,
    )
    assert resumed.workflow_status == "partial_success"
    assert resumed.pii_masking_result is not None
    assert resumed.original_classification is not None
    assert not any("AIzaSecretKeyDoNotLeak" in w for w in resumed.warnings)


def test_adk_failure_classification_single_attempt_and_clarification_fallback() -> None:
    """Verify Google ADK failure classification and clean clarification fallback with bounded 1-attempt execution."""
    for exc, expected_cat in [
        (_RateLimitWithRetryAfter("429 Too Many Requests", status_code=429), "rate_limited"),
        (RuntimeError("You exceeded your current quota"), "quota_exhausted"),
        (RuntimeError("404 models/invalid not found"), "configuration_error"),
        (ConnectionError("connection refused"), "connection_error"),
        (TimeoutError("deadline exceeded"), "timeout"),
        (RuntimeError("503 service unavailable"), "unavailable"),
    ]:
        cat, msg = _classify_adk_exception(exc)
        assert cat == expected_cat
        assert "Explicit Operation Selection" in msg or "explicit" in msg.lower()

    def _boom_runner(_payload: str, _tools: list[dict[str, Any]]):
        raise RuntimeError("429 resource_exhausted: You exceeded your current quota")

    ag_cfg = AgentSettings(_env_file=None, agent_enabled=True, adk_enabled=True)
    ge_cfg = _enabled_cfg(max_retries=1, timeout_s=5.0)
    adk_agent = DocuSafeADKIntentAgent(agent_settings=ag_cfg, genai_settings=ge_cfg, runner_override=_boom_runner)
    intent_svc = ADKIntentService(adk_agent=adk_agent, agent_settings=ag_cfg)
    reg = AgentToolRegistry()
    specs = [t.to_public_spec() for t in reg.list_tools()]
    prep = intent_svc.prepare_request(
        workflow_id="wf_rel_1",
        owner_id="owner_rel",
        user_request="Analyze my invoice doc",
        has_document_input=True,
        has_query_or_question=False,
        tool_specs=specs,
        skip_stage2_model=True,
    )
    out = intent_svc.authorize_and_interpret(
        prepared=prep,
        caller_owner_id="owner_rel",
        approved=True,
        expected_payload_sha256=prep.payload_sha256,
        tool_registry=reg,
    )
    assert out.adk_status == "quota_exhausted"
    assert out.clarification_needed is True
    assert out.resolved_intent is None
    assert out.downstream_approval_still_required is True


def _chatbot_unavailable_runner() -> None:
    import json
    import os
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.chatbot import render_chatbot_view

    init_session_state()
    if not st.session_state.get("_seeded_rel_chat"):
        st.session_state["_seeded_rel_chat"] = True
        st.session_state["auth_token"] = os.environ["_REL_TOK"]
        st.session_state["auth_user"] = {"user_id": "u1", "full_name": "Rel User", "email": "rel@example.edu"}
        st.session_state["chat_pending_prep"] = json.loads(os.environ["_REL_PREP"])

    snap = BackendReadinessSnapshot(
        base_url="http://testserver",
        checked_at_utc="2026-12-08T00:00:00Z",
        backend_online=True,
        overall_status="Ready",
        error_message=None,
        services={
            "rag": EndpointDiagnostic(
                name="rag", path="/rag/ready", reachable=True, status_code=200, summary="Ready", payload={"ready": True, "database_connected": True}
            ),
            "genai": EndpointDiagnostic(
                name="genai", path="/analysis/ready", reachable=True, status_code=200, summary="Enabled", payload={"genai_enabled": True}
            ),
        },
    )
    render_chatbot_view(snap)


def test_rag_failure_preserves_local_evidence_in_ui_and_disabled_local_tools_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RAG Q&A preserves local retrieved chunks on Gemini failure AND local endpoints run with GENAI_ENABLED=false."""
    # Fake 503 Gemini client for backend app
    def _raise_503(_a: int, _pv: Any, _sc: Any) -> Any:
        raise _RateLimitWithRetryAfter("503 Service Unavailable", status_code=503)

    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("GENAI_ENABLED", "false")
    monkeypatch.setenv("ADK_ENABLED", "false")

    # Start app with RAG enabled locally & external GenAI/ADK disabled for local classification/PII/redaction check
    app = create_app(Settings())
    with TestClient(app) as client:
        # 1. Verify GENAI_ENABLED=false leaves classification, PII masking, and document redaction fully operational
        r_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Rel Tester",
                "email": f"rel_{secrets.token_hex(5)}@example.edu",
                "password": "StrongPassword#2026!",
            },
        )
        assert r_reg.status_code == 201
        token = r_reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        r_cls = client.post(
            "/api/v1/classify/text",
            headers=headers,
            json={"text": "INVOICE #4421\nBill To: Acme Corp\nSubtotal: 100.00\nTax: 10.00\nTotal Due: 110.00"},
        )
        assert r_cls.status_code == 200
        assert "predicted_label" in r_cls.json() and "accepted" in r_cls.json()

        r_pii = client.post(
            "/api/v1/pii/mask",
            headers=headers,
            json={"text": "Contact Rohan Mehta at rohan.mehta@example.org", "mode": "entity_replacement"},
        )
        assert r_pii.status_code == 200
        assert "rohan.mehta@example.org" not in r_pii.json()["masked_text"]

        # Verify PDF redaction prepare works with GENAI_ENABLED=false
        import pymupdf

        pdf_doc = pymupdf.open()
        pg = pdf_doc.new_page()
        pg.insert_text((54, 72), "Client Email: rohan.mehta@example.org\nInvoice Ref: INV-99", fontsize=12)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()
        r_red = client.post(
            "/api/v1/pii/redaction/prepare",
            headers=headers,
            files={"file": ("local_only.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_red.status_code == 200 and len(r_red.json()["regions"]) >= 1
        client.delete(f"/api/v1/pii/redaction/{r_red.json()['redaction_id']}", headers=headers)

        # 2. Index a PDF document cleanly locally & prepare Q&A, then mock unavailable Gemini during /qa/authorize
        rag_doc = pymupdf.open()
        rpg = rag_doc.new_page()
        rpg.insert_text(
            (54, 72),
            "OFFICIAL RECEIPT\nTuition Fee Paid: 4500.00 USD\nTerm: Fall 2026\nReceipt Ref: REC-2026-881",
            fontsize=12,
        )
        rag_pdf_bytes = rag_doc.tobytes()
        rag_doc.close()
        r_idx = client.post(
            "/api/v1/rag/documents",
            headers=headers,
            files={"file": ("tuition_receipt.pdf", rag_pdf_bytes, "application/pdf")},
        )
        assert r_idx.status_code == 200, r_idx.text
        idx_doc_id = r_idx.json()["document"]["document_id"]

        r_prep = client.post(
            "/api/v1/rag/qa/prepare",
            headers=headers,
            json={"question": "What tuition fee amount was paid for Fall 2026?"},
        )
        assert r_prep.status_code == 200, r_prep.text
        prep = r_prep.json()
        assert prep["has_sufficient_evidence"] is True
        assert "4500.00" in prep["sanitized_context"]

        # Point app's RAG QA client to simulated 503 failure (app handles cleanly without crash!)
        app.state.rag_api_service._genai_client_override = GeminiStructuredClient(
            _enabled_cfg(max_retries=1, timeout_s=5.0),
            chat_model_override=_FakeChatModel(_raise_503),
        )
        if app.state.rag_api_service._qa_service is not None:
            app.state.rag_api_service._qa_service._genai_client = app.state.rag_api_service._genai_client_override

        # Exercise Streamlit Chatbot UI approve -> 503 unavailable -> local_evidence preserved cleanly!
        class _TCShim:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def __enter__(self) -> TestClient:
                return client

            def __exit__(self, *_a: Any) -> None:
                return None

        monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TCShim)
        monkeypatch.setattr("ml.genai.client.time.sleep", lambda _s: None)
        monkeypatch.setenv("_REL_TOK", token)
        monkeypatch.setenv("_REL_PREP", json.dumps(prep))

        at = AppTest.from_function(_chatbot_unavailable_runner, default_timeout=20)
        at.run()
        assert not at.exception
        at.button(key="chat_qa_approve_btn").click().run()
        assert not at.exception
        last_qa = at.session_state["chat_last_qa_result"]
        assert last_qa["answer_status"] == "unavailable"
        assert last_qa["citations"] == []
        hist = at.session_state["chat_history"]
        assert len(hist) == 1
        assert "4500.00" in hist[0]["local_evidence"]
        assert any("Inspect Retrieved Local Evidence" in ex.label for ex in at.expander)
        client.delete(f"/api/v1/rag/documents/{idx_doc_id}", headers=headers)

        # 3. Verify explicit local agent workflow succeeds with GENAI_ENABLED=false and ADK_ENABLED=false
        monkeypatch.setenv("AGENT_ENABLED", "true")
        r_ag = client.post(
            "/api/v1/agents/workflows",
            headers=headers,
            json={
                "explicit_intent": "document_classification",
                "text": "INVOICE #4421\nBill To: Acme Corp\nSubtotal: 100.00\nTax: 10.00\nTotal Due: 110.00",
            },
        )
        assert r_ag.status_code == 200, r_ag.text
        ag_j = r_ag.json()
        assert ag_j["status"] == "completed"
        assert ag_j["executed_tools"] == ["classify_document"]
        assert ag_j["classification_result"] is not None
