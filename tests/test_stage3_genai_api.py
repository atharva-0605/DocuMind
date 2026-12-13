"""FastAPI Stage 3 integration tests covering all /genai and /analysis endpoints, checkpoints, concurrency, and expiry."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from backend.config import Settings
from backend.main import create_app
from ml.genai import (
    EvidenceQuote,
    GeminiSemanticOutput,
    GeminiStructuredClient,
    GeminiSummaryOutput,
    GenAISettings,
    InvoiceExtraction,
    InvoiceLineItem,
    ReceiptExtraction,
    ReceiptLineItem,
)


def _pdf_bytes_from_lines(lines: list[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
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


def _fake_client(fake_llm: Any, *, enabled: bool = True) -> GeminiStructuredClient:
    return GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=enabled,
            google_api_key="AIzaFakeApiTestKey000111222333" if enabled else None,
            genai_timeout_seconds=15.0,
        ),
        chat_model_override=fake_llm,
    )


def _attach_fake_client(app: Any, fake_llm: Any, *, enabled: bool = True) -> None:
    svc = app.state.genai_workflow_service
    client = _fake_client(fake_llm, enabled=enabled)
    svc._genai_client_override = client
    svc._workflow._genai_client = client


def test_genai_readiness_swagger_and_no_store_headers() -> None:
    """Verify /genai/ready reports accurate disabled/enabled state, Swagger docs work, and no-store is applied."""
    app = create_app(Settings(_env_file=None, allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        r_ready = client.get("/api/v1/genai/ready")
        assert r_ready.status_code == 200
        assert r_ready.headers.get("cache-control") == "no-store"
        body = r_ready.json()
        assert body["workflow_service_ready"] is True
        assert body["external_tracing_enabled"] is False
        assert body["production_approved"] is False
        assert body["configured_model"]
        assert body["max_sessions"] == 16
        assert body["session_ttl_seconds"] == 900.0
        assert set(body["supported_document_categories"]) == {"Form", "Invoice", "Letter", "Receipt", "Resume"}

        r_docs = client.get("/docs")
        assert r_docs.status_code == 200
        r_openapi = client.get("/openapi.json")
        assert r_openapi.status_code == 200
        paths = r_openapi.json()["paths"]
        assert "/api/v1/genai/ready" in paths
        assert "/api/v1/analysis/start" in paths
        assert "/api/v1/analysis/{workflow_id}" in paths
        assert "/api/v1/analysis/{workflow_id}/review" in paths
        assert "/api/v1/analysis/{workflow_id}/authorize" in paths
        assert "/api/v1/analysis/{workflow_id}/confirm-classification" in paths


def test_api_accepted_invoice_additional_redaction_and_bypass() -> None:
    """Invoice bypasses fallback; additional_redactions forces fresh /review before transmission."""
    def _handler(_p: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            raise AssertionError("Semantic fallback must be bypassed for accepted Invoice.")
        if schema is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="[DOCUMENT_REF]",
                invoice_date="2026-11-01",
                due_date="2026-12-01",
                seller_name="Apex Cloud Systems",
                buyer_name="[PERSON]",
                currency="USD",
                line_items=[InvoiceLineItem(description="Cluster Nodes", quantity="2", unit_price="200.00", amount="400.00")],
                subtotal="400.00",
                tax="40.00",
                total_amount="440.00",
                amount_due="440.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Amount: $440.00")],
            )
        if schema is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Apex Cloud Invoice",
                concise_summary="Invoice totals USD 440.00 with consistent arithmetic and dates.",
                key_information=["Subtotal: 400.00", "Tax: 40.00", "Total: 440.00"],
                contextual_warnings=[],
                recommended_review_actions=["Confirm PO reference prior to remittance."],
                important_dates=["2026-11-01", "2026-12-01"],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_handler)
    app = create_app(Settings(_env_file=None, allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        _attach_fake_client(app, fake_llm)
        pdf_bytes = _pdf_bytes_from_lines([
            "COMMERCIAL INVOICE",
            "Invoice No: INV-2026-991",
            "From: Apex Cloud Systems | Project Code: APOLLO-77",
            "Bill To: Neha Kapoor (neha.kapoor@example.com, +91 9876501234)",
            "Invoice Date: 2026-11-01 | Due Date: 2026-12-01",
            "Item: Cluster Nodes Qty 2 Unit Price $200.00 Amount $400.00",
            "Subtotal: $400.00 | Tax: $40.00 | Total Amount: $440.00 | Amount Due: $440.00",
        ])
        r_start = client.post(
            "/api/v1/analysis/start",
            files={"file": ("invoice.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_start.status_code == 200
        assert r_start.headers.get("cache-control") == "no-store"
        start_body = r_start.json()
        wf_id = start_body["workflow_id"]
        token = start_body["workflow_access_token"]
        headers = {"X-Workflow-Token": token}
        assert start_body["workflow_status"] == "awaiting_privacy_review"
        assert start_body["original_classification"]["final_label"] == "Invoice"
        assert start_body["original_classification"]["accepted"] is True
        assert "neha.kapoor@example.com" not in json.dumps(start_body)

        # Checkpoint A review
        r_rev1 = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers)
        assert r_rev1.status_code == 200
        rev1 = r_rev1.json()
        assert rev1["checkpoint"] == "checkpoint_a"
        assert "APOLLO-77" in rev1["proposed_outbound_payload"]

        # Supply additional_redactions -> modifies payload and MUST require fresh review without calling Gemini!
        r_red = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={
                "approved": True,
                "expected_payload_sha256": rev1["payload_sha256"],
                "additional_redactions": ["APOLLO-77"],
            },
        )
        assert r_red.status_code == 200
        red_body = r_red.json()
        assert red_body["fresh_review_required"] is True
        assert red_body["workflow_status"] == "awaiting_privacy_review"
        assert fake_llm.calls == []

        # Re-review updated Checkpoint A payload (stale hash rejected!)
        r_stale = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={"approved": True, "expected_payload_sha256": rev1["payload_sha256"]},
        )
        assert r_stale.status_code == 409

        r_rev1_new = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers)
        rev1_new = r_rev1_new.json()
        assert "APOLLO-77" not in rev1_new["proposed_outbound_payload"]
        assert "[CALLER_REDACTED]" in rev1_new["proposed_outbound_payload"]

        # Authorize Checkpoint A with fresh SHA-256 -> pauses at Checkpoint B
        r_auth_a = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={
                "approved": True,
                "checkpoint": "checkpoint_a",
                "expected_operation": "semantic_fallback_or_extraction",
                "expected_payload_sha256": rev1_new["payload_sha256"],
            },
        )
        assert r_auth_a.status_code == 200
        auth_a_body = r_auth_a.json()
        assert auth_a_body["workflow_status"] == "awaiting_summary_authorization"
        assert auth_a_body["validation_result"]["validation_status"] == "consistent"
        assert fake_llm.calls == ["InvoiceExtraction"]

        # Checkpoint B review + authorize -> completed
        r_rev2 = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers)
        rev2 = r_rev2.json()
        assert rev2["checkpoint"] == "checkpoint_b"
        assert rev2["permitted_operation"] == "summarization"
        r_auth_b = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={
                "approved": True,
                "checkpoint": "checkpoint_b",
                "expected_operation": "summarization",
                "expected_payload_sha256": rev2["payload_sha256"],
            },
        )
        assert r_auth_b.status_code == 200
        done_body = r_auth_b.json()
        assert done_body["workflow_status"] == "completed"
        assert done_body["document_summary"]["summarization_status"] == "completed"
        assert fake_llm.calls == ["InvoiceExtraction", "GeminiSummaryOutput"]

        # Safe DELETE cleanup
        r_del = client.delete(f"/api/v1/analysis/{wf_id}", headers=headers)
        assert r_del.status_code == 200
        del_body = r_del.json()
        assert del_body["deleted"] is True
        assert del_body["external_transmission_recallable"] is False
        assert client.get(f"/api/v1/analysis/{wf_id}", headers=headers).status_code == 404


def test_api_unknown_fee_receipt_semantic_fallback_and_confirm() -> None:
    """Unknown institutional fee challan triggers semantic fallback -> confirm-classification -> summary."""
    def _handler(_p: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            return GeminiSemanticOutput(
                suggested_label="Receipt",
                reasoning="Institutional semester fee challan acknowledging payment settlement.",
                supporting_evidence=["SEMESTER FEE CHALLAN", "Dues Pending: INR 0.00"],
                ambiguity_detected=False,
            )
        if schema is ReceiptExtraction:
            return ReceiptExtraction(
                receipt_or_voucher_reference="[DOCUMENT_REF]",
                payment_date="2026-10-14",
                issuing_organization="Horizon College of Engineering",
                payer_or_recipient_placeholder="[PERSON]",
                payment_method="UPI Transfer",
                currency="INR",
                items_or_fees=[
                    ReceiptLineItem(description="Semester Tuition Fee", amount="36000.00"),
                    ReceiptLineItem(description="Exam Fee", amount="2500.00"),
                ],
                total_amount="38500.00",
                amount_paid="38500.00",
                outstanding_balance="0.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Grand Total: INR 38500.00")],
            )
        if schema is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Semester Fee Challan Receipt",
                concise_summary="Receipt confirms INR 38500.00 settled with zero dues pending.",
                key_information=["Total: 38500.00", "Dues Pending: 0.00"],
                contextual_warnings=[],
                recommended_review_actions=["Archive counterfoil."],
                important_dates=["2026-10-14"],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_handler)
    app = create_app(Settings(_env_file=None, allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        _attach_fake_client(app, fake_llm)
        pdf_bytes = _pdf_bytes_from_lines([
            "HORIZON COLLEGE OF ENGINEERING - SEMESTER FEE CHALLAN",
            "Challan Ref: HCE-2026-4410 | Date: 2026-10-14",
            "Candidate Name: Kiran Deshmukh | Email: kiran.d@example.edu | Contact: +91 9820112233",
            "Semester Tuition Fee: INR 36000.00",
            "Exam Fee: INR 2500.00",
            "Grand Total: INR 38500.00",
            "Settled Via: UPI Transfer | Remitted: INR 38500.00 | Dues Pending: INR 0.00",
        ])
        r_start = client.post(
            "/api/v1/analysis/start",
            files={"file": ("fee_challan.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_start.status_code == 200
        sb = r_start.json()
        wf_id = sb["workflow_id"]
        headers = {"X-Workflow-Token": sb["workflow_access_token"]}
        assert sb["original_classification"]["final_label"] == "Unknown"

        rev_a = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers).json()
        r_auth_a = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={"approved": True, "expected_payload_sha256": rev_a["payload_sha256"]},
        )
        assert r_auth_a.status_code == 200
        a_body = r_auth_a.json()
        assert a_body["workflow_status"] == "awaiting_classification_confirmation"
        assert a_body["semantic_classification"]["suggested_label"] == "Receipt"
        assert a_body["selected_document_type"] == "Unknown"

        # Invalid transition: cannot review or authorize Checkpoint B before confirming classification
        assert client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers).status_code == 409

        r_conf = client.post(
            f"/api/v1/analysis/{wf_id}/confirm-classification",
            headers=headers,
            json={"confirm_suggested_label": True},
        )
        assert r_conf.status_code == 200
        conf_body = r_conf.json()
        assert conf_body["workflow_status"] == "awaiting_summary_authorization"
        assert conf_body["selected_document_type"] == "Receipt"
        assert conf_body["classification_source"] == "gemini_semantic_fallback"

        rev_b = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers).json()
        r_auth_b = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={"approved": True, "expected_payload_sha256": rev_b["payload_sha256"]},
        )
        assert r_auth_b.status_code == 200
        assert r_auth_b.json()["workflow_status"] == "completed"
        assert fake_llm.calls == ["GeminiSemanticOutput", "ReceiptExtraction", "GeminiSummaryOutput"]


def test_api_security_tamper_summary_denial_and_disabled_gemini() -> None:
    """Verify missing/bad tokens, hash tampering, Checkpoint B denial preservation, and Gemini disabled safety."""
    def _handler(_p: Any, schema: Any) -> Any:
        if schema is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="INV-55",
                currency="USD",
                subtotal="100.00",
                tax="10.00",
                total_amount="130.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Amount: $130.00")],
            )
        raise AssertionError("Gemini summary MUST NOT be invoked when Checkpoint B is rejected.")

    fake_llm = _FakeStructuredChatModel(_handler)
    app = create_app(Settings(_env_file=None, allow_legacy_dev_sessions=True))
    with TestClient(app) as client:
        _attach_fake_client(app, fake_llm)
        pdf_bytes = _pdf_bytes_from_lines([
            "COMMERCIAL INVOICE",
            "Subtotal: $100.00 | Tax: $10.00 | Total Amount: $130.00",
        ])
        start = client.post("/api/v1/analysis/start", files={"file": ("inv.pdf", pdf_bytes, "application/pdf")}).json()
        wf_id = start["workflow_id"]
        headers = {"X-Workflow-Token": start["workflow_access_token"]}

        # Token & ID checks
        assert client.get(f"/api/v1/analysis/{wf_id}").status_code == 401
        assert client.get(f"/api/v1/analysis/{wf_id}", headers={"X-Workflow-Token": "wrong"}).status_code == 403
        assert client.get("/api/v1/analysis/bad-id", headers=headers).status_code == 400

        rev_a = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers).json()
        # Wrong SHA-256 / checkpoint mismatch rejected cleanly
        assert (
            client.post(
                f"/api/v1/analysis/{wf_id}/authorize",
                headers=headers,
                json={"approved": True, "expected_payload_sha256": "0" * 64},
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/api/v1/analysis/{wf_id}/authorize",
                headers=headers,
                json={"approved": True, "checkpoint": "checkpoint_b", "expected_payload_sha256": rev_a["payload_sha256"]},
            ).status_code
            == 409
        )

        # Authorize Checkpoint A -> inconsistent extraction -> Checkpoint B rejected
        client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={"approved": True, "expected_payload_sha256": rev_a["payload_sha256"], "manual_document_type": "Invoice"},
        )
        rev_b = client.get(f"/api/v1/analysis/{wf_id}/review", headers=headers).json()
        r_deny_b = client.post(
            f"/api/v1/analysis/{wf_id}/authorize",
            headers=headers,
            json={"approved": False, "expected_payload_sha256": rev_b["payload_sha256"]},
        )
        assert r_deny_b.status_code == 200
        db = r_deny_b.json()
        assert db["workflow_status"] == "partial_success"
        assert db["structured_extraction"] is not None
        assert db["validation_result"]["validation_status"] == "inconsistent"
        assert db["document_summary"] is None

        # Disabled Gemini still returns partial_success preserving Stage 1 & Stage 2
        _attach_fake_client(app, _FakeStructuredChatModel(lambda _p, _s: None), enabled=False)
        s2 = client.post("/api/v1/analysis/start", files={"file": ("inv2.pdf", pdf_bytes, "application/pdf")}).json()
        h2 = {"X-Workflow-Token": s2["workflow_access_token"]}
        rev2_a = client.get(f"/api/v1/analysis/{s2['workflow_id']}/review", headers=h2).json()
        r_dis = client.post(
            f"/api/v1/analysis/{s2['workflow_id']}/authorize",
            headers=h2,
            json={"approved": True, "expected_payload_sha256": rev2_a["payload_sha256"]},
        )
        assert r_dis.status_code == 200
        dis_body = r_dis.json()
        assert dis_body["workflow_status"] == "partial_success"
        assert dis_body["original_classification"] is not None
        assert dis_body["pii_masking_result"] is not None

        # Invalid upload signature rejected cleanly
        bad_up = client.post(
            "/api/v1/analysis/start",
            files={"file": ("fake.pdf", b"not-a-pdf-signature", "application/pdf")},
        )
        assert bad_up.status_code == 415


@pytest.mark.anyio
async def test_api_session_expiry_and_concurrent_duplicate_resume_rejection() -> None:
    """Verify TTL expiration (410) and concurrent duplicate resume protection (409, single Gemini call)."""
    def _slow_handler(_p: Any, schema: Any) -> Any:
        if schema is InvoiceExtraction:
            time.sleep(0.35)
            return InvoiceExtraction(
                invoice_reference="INV-SLOW",
                currency="USD",
                subtotal="100.00",
                tax="10.00",
                total_amount="110.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Amount: $110.00")],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_slow_handler)
    app = create_app(Settings(_env_file=None, analysis_session_ttl_seconds=2.0, allow_legacy_dev_sessions=True))
    async with app.router.lifespan_context(app):
        _attach_fake_client(app, fake_llm)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
            pdf_bytes = _pdf_bytes_from_lines([
                "COMMERCIAL INVOICE",
                "Subtotal: $100.00 | Tax: $10.00 | Total Amount: $110.00",
            ])
            r_start = await aclient.post(
                "/api/v1/analysis/start",
                files={"file": ("slow.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_start.status_code == 200
            sb = r_start.json()
            wf_id = sb["workflow_id"]
            headers = {"X-Workflow-Token": sb["workflow_access_token"]}
            rev_a = (await aclient.get(f"/api/v1/analysis/{wf_id}/review", headers=headers)).json()

            # Fire two concurrent authorize calls simultaneously: exactly one runs Gemini; second hits 409!
            res1, res2 = await asyncio.gather(
                aclient.post(
                    f"/api/v1/analysis/{wf_id}/authorize",
                    headers=headers,
                    json={
                        "approved": True,
                        "expected_payload_sha256": rev_a["payload_sha256"],
                        "manual_document_type": "Invoice",
                    },
                ),
                aclient.post(
                    f"/api/v1/analysis/{wf_id}/authorize",
                    headers=headers,
                    json={
                        "approved": True,
                        "expected_payload_sha256": rev_a["payload_sha256"],
                        "manual_document_type": "Invoice",
                    },
                ),
            )
            codes = sorted([res1.status_code, res2.status_code])
            assert codes == [200, 409]
            assert fake_llm.calls == ["InvoiceExtraction"]

    # Separate short-TTL expiration check (0.15s -> 410 WORKFLOW_EXPIRED)
    app_exp = create_app(Settings(_env_file=None, analysis_session_ttl_seconds=0.15, allow_legacy_dev_sessions=True))
    with TestClient(app_exp) as exp_client:
        pdf_bytes = _pdf_bytes_from_lines(["COMMERCIAL INVOICE", "Total Amount: $50.00"])
        s_exp = exp_client.post("/api/v1/analysis/start", files={"file": ("exp.pdf", pdf_bytes, "application/pdf")}).json()
        time.sleep(0.25)
        r_gone = exp_client.get(
            f"/api/v1/analysis/{s_exp['workflow_id']}",
            headers={"X-Workflow-Token": s_exp["workflow_access_token"]},
        )
        assert r_gone.status_code == 410
        assert r_gone.json()["error_code"] == "WORKFLOW_EXPIRED"
