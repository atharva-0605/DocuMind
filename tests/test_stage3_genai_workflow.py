"""Deterministic & mocked integration tests for Stage 3, Phase 3.4 DocumentAnalysisService."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda

import ml.genai.workflow as wf_mod
from ml.config import MODELS_DIR
from ml.genai import (
    DocumentAnalysisService,
    EvidenceQuote,
    ExternalTransmissionAuthorization,
    FormExtraction,
    FormFieldItem,
    GeminiSemanticOutput,
    GeminiStructuredClient,
    GeminiSummaryOutput,
    GenAISettings,
    InvoiceExtraction,
    InvoiceLineItem,
    PrivacyAuthorizationError,
    ReceiptExtraction,
    ReceiptLineItem,
)
from ml.genai.privacy import compute_payload_sha256
from ml.pii.hybrid import predict_pii_neural
from ml.pii.masking import get_cached_pii_model
from ml.rejection import load_verified_predictor, predict_documents


class _FakeStructuredChatModel:
    """In-memory structured-output fake recording every schema invocation."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[Any] = []

    def with_structured_output(self, schema: Any):
        def _invoke(prompt_val: Any) -> Any:
            self.calls.append(schema.__name__)
            return self._handler(prompt_val, schema)

        return RunnableLambda(_invoke)


def _client_with_fake(fake_llm: Any, *, enabled: bool = True) -> GeminiStructuredClient:
    return GeminiStructuredClient(
        GenAISettings(
            _env_file=None,
            genai_enabled=enabled,
            google_api_key="AIzaFakeWorkflowSecretKey987654321" if enabled else None,
            genai_timeout_seconds=10.0,
        ),
        chat_model_override=fake_llm,
    )


def _real_stage1_and_pii() -> tuple[dict[str, Any], Any]:
    return load_verified_predictor(MODELS_DIR / "v2"), get_cached_pii_model()


def test_scenario_1_stage1_accepted_invoice_bypasses_fallback_and_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 1: Stage 1 accepted Invoice bypasses semantic fallback and runs Stage 1/DistilBERT once."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    s1_calls = 0
    pii_calls = 0
    orig_predict_docs = predict_documents
    orig_predict_neural = predict_pii_neural

    def _spy_s1(bundle, texts, *, logger=None):
        nonlocal s1_calls
        s1_calls += 1
        return orig_predict_docs(bundle, texts, logger=logger)

    def _spy_pii(text, *, model, tokenizer, max_length=256):
        nonlocal pii_calls
        pii_calls += 1
        return orig_predict_neural(text, model=model, tokenizer=tokenizer, max_length=max_length)

    monkeypatch.setattr(wf_mod, "predict_documents", _spy_s1)
    monkeypatch.setattr(wf_mod, "predict_pii_neural", _spy_pii)

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            raise AssertionError("Gemini semantic fallback must NOT be called when Stage 1 accepted Invoice.")
        if schema is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="[DOCUMENT_REF]",
                invoice_date="2026-10-01",
                due_date="2026-10-31",
                seller_name="Northwind Cloud Ltd",
                buyer_name="[PERSON]",
                currency="USD",
                line_items=[InvoiceLineItem(description="Hosting Tier", quantity="2", unit_price="100.00", amount="200.00")],
                subtotal="200.00",
                tax="20.00",
                total_amount="220.00",
                amount_due="220.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Amount: $220.00")],
            )
        if schema is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Northwind Cloud Commercial Invoice",
                concise_summary="Invoice totals USD 220.00 and passed arithmetic/date validation.",
                key_information=["Subtotal: 200.00", "Tax: 20.00", "Total: 220.00"],
                contextual_warnings=[],
                recommended_review_actions=["Verify seller details before payment."],
                important_dates=["2026-10-01", "2026-10-31"],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    raw_invoice = (
        "COMMERCIAL INVOICE\n"
        "Invoice No: INV-2026-8841\n"
        "Bill To: Priya Sharma (priya.sharma@example.com, +91 9876543210)\n"
        "From: Northwind Cloud Ltd\n"
        "Invoice Date: 2026-10-01 | Due Date: 2026-10-31\n"
        "Line Item: Hosting Tier Qty 2 Unit Price $100.00 Amount $200.00\n"
        "Subtotal: $200.00\nTax: $20.00\nTotal Amount: $220.00\nAmount Due: $220.00"
    )

    turn1 = service.start_analysis(raw_invoice)
    assert turn1.workflow_status == "awaiting_privacy_review"
    assert turn1.current_step == "checkpoint_a_privacy_review"
    assert turn1.original_classification is not None
    assert turn1.original_classification.accepted is True
    assert turn1.original_classification.final_label == "Invoice"
    assert turn1.pii_masking_result is not None
    assert turn1.pii_masking_result.total_masked_entities >= 1
    assert turn1.production_approved is False
    # Raw PII / API keys never leaked in default serialized response
    dump1 = json.dumps(turn1.model_dump(mode="json"))
    assert "priya.sharma@example.com" not in dump1
    assert "9876543210" not in dump1
    assert "AIzaFake" not in dump1

    # Resume Checkpoint A -> extract & validate -> pause at Checkpoint B
    turn2 = service.resume_after_privacy_authorization(turn1.request_id, reviewer_confirmed=True)
    assert turn2.workflow_status == "awaiting_summary_authorization"
    assert turn2.current_step == "checkpoint_b_summary_authorization"
    assert turn2.selected_document_type == "Invoice"
    assert turn2.classification_source == "stage1_ml_accepted"
    assert turn2.semantic_classification is not None
    assert turn2.semantic_classification.semantic_fallback_used is False
    assert turn2.validation_result is not None
    assert turn2.validation_result.validation_status == "consistent"
    assert turn2.privacy_review_status is not None
    assert turn2.privacy_review_status.base_payload_authorized is True
    assert turn2.privacy_review_status.derived_payload_authorized is False

    # Resume Checkpoint B -> summary completed
    turn3 = service.resume_for_summary(turn1.request_id, reviewer_confirmed=True)
    assert turn3.workflow_status == "completed"
    assert turn3.document_summary is not None
    assert turn3.document_summary.summarization_status == "completed"
    assert turn3.privacy_review_status is not None
    assert turn3.privacy_review_status.derived_payload_authorized is True
    assert s1_calls == 1
    assert pii_calls == 1
    assert fake_llm.calls == ["InvoiceExtraction", "GeminiSummaryOutput"]


def test_scenario_2_fee_receipt_semantic_fallback_and_explicit_confirmation() -> None:
    """Scenario 2: Stage 1 Unknown -> Checkpoint A -> Gemini Receipt suggestion -> explicit confirm -> summary."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            return GeminiSemanticOutput(
                suggested_label="Receipt",
                reasoning="Document itemizes tuition fees, total amount paid, and online payment reference.",
                supporting_evidence=["FEE RECEIPT", "Total Fees: 48900.00"],
                ambiguity_detected=False,
            )
        if schema is ReceiptExtraction:
            return ReceiptExtraction(
                receipt_or_voucher_reference="[DOCUMENT_REF]",
                payment_date="2026-09-12",
                issuing_organization="Greenfield Technical Institute",
                payer_or_recipient_placeholder="[PERSON]",
                payment_method="Online",
                currency="INR",
                items_or_fees=[
                    ReceiptLineItem(description="Tuition Fees", amount="47500.00"),
                    ReceiptLineItem(description="Lab Fees", amount="1400.00"),
                ],
                total_amount="48900.00",
                amount_paid="48900.00",
                outstanding_balance="0.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total Fees: 48900.00")],
            )
        if schema is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Institutional Fee Receipt",
                concise_summary="Fee receipt confirms INR 48900.00 paid in full.",
                key_information=["Total Fees: 48900.00", "Balance: 0.00"],
                contextual_warnings=[],
                recommended_review_actions=["Retain official institutional counterfoil."],
                important_dates=["2026-09-12"],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    fee_receipt_text = (
        "GREENFIELD TECHNICAL INSTITUTE - FEE RECEIPT\n"
        "Voucher Ref: RCPT-90812 | Date: 2026-09-12\n"
        "Student Name: Rohan Verma | Email: rohan.verma@example.org\n"
        "Tuition Fees: 47500.00 | Lab Fees: 1400.00\n"
        "Total Fees: 48900.00 | Amount Paid: 48900.00 | Outstanding Balance: 0.00 | Mode: Online"
    )

    t1 = service.start_analysis(fee_receipt_text)
    # Pause at Checkpoint A; force semantic review if Stage 1 happened to accept Form/other or was Unknown
    is_stage1_unknown = not t1.original_classification.accepted
    t2 = service.resume_after_privacy_authorization(
        t1.request_id,
        reviewer_confirmed=True,
        force_semantic_review=not is_stage1_unknown,
        confirm_semantic_suggestion=False,
    )
    assert t2.workflow_status == "awaiting_classification_confirmation"
    assert t2.current_step == "classification_confirmation"
    assert t2.semantic_classification is not None
    assert t2.semantic_classification.suggested_label == "Receipt"
    assert t2.selected_document_type == "Unknown"  # Not auto-overwritten without confirmation!
    assert t2.structured_extraction is None

    # Confirm suggested Receipt category -> proceeds to extraction, validation, and Checkpoint B pause
    t3 = service.confirm_classification(t1.request_id, confirm_suggested_label=True)
    assert t3.workflow_status == "awaiting_summary_authorization"
    assert t3.selected_document_type == "Receipt"
    assert t3.classification_source == "gemini_semantic_fallback"
    assert t3.validation_result is not None
    assert t3.validation_result.validation_status == "consistent"

    # Checkpoint B authorize -> completed
    t4 = service.resume_for_summary(t1.request_id, reviewer_confirmed=True)
    assert t4.workflow_status == "completed"
    assert t4.document_summary is not None
    assert t4.document_summary.ai_summary is not None
    assert fake_llm.calls == ["GeminiSemanticOutput", "ReceiptExtraction", "GeminiSummaryOutput"]


def test_scenario_3_unsupported_unknown_skips_extraction_validation_summary() -> None:
    """Scenario 3: Unsupported Unknown document stops cleanly without calling extraction or summary."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            return GeminiSemanticOutput(
                suggested_label="Unknown",
                reasoning="Scientific crystallography abstract outside supported business categories.",
                supporting_evidence=["X-ray diffraction measurements", "Bragg reflection peaks"],
                ambiguity_detected=False,
            )
        raise AssertionError(f"Downstream schema {schema} MUST NOT be invoked for Unknown documents.")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    scientific_text = (
        "X-ray diffraction measurements on monoclinic perovskite thin films revealed distinct "
        "Bragg reflection peaks corresponding to lattice parameter shift under thermal annealing."
    )
    t1 = service.start_analysis(scientific_text)
    assert t1.original_classification is not None
    assert t1.original_classification.final_label == "Unknown"

    t2 = service.resume_after_privacy_authorization(t1.request_id, reviewer_confirmed=True)
    assert t2.workflow_status == "unsupported_document"
    assert t2.selected_document_type == "Unknown"
    assert t2.classification_source == "unresolved_unknown"
    assert t2.structured_extraction is None
    assert t2.validation_result is None
    assert t2.document_summary is None
    assert fake_llm.calls == ["GeminiSemanticOutput"]


def test_scenario_4_incomplete_application_form_returns_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 4: Missing required Form fields alone yield validation_status='incomplete'."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is GeminiSemanticOutput:
            return GeminiSemanticOutput(
                suggested_label="Form",
                reasoning="Registration intake form with masked and missing required fields.",
                supporting_evidence=["REGISTRATION FORM", "Applicant Name"],
                ambiguity_detected=False,
            )
        if schema is FormExtraction:
            return FormExtraction(
                form_title="Student Housing Registration Form",
                fields=[
                    FormFieldItem(label="Applicant Name", value="[PERSON]", required=True, status="masked"),
                    FormFieldItem(label="Guardian Phone", value=None, required=True, status="missing"),
                ],
                required_missing_fields=["Guardian Phone"],
                missing_fields=["Guardian Phone"],
                masked_fields=["Applicant Name"],
                supporting_evidence=[EvidenceQuote(field_name="form_title", evidence_quote="Student Housing Registration Form")],
            )
        if schema is GeminiSummaryOutput:
            return GeminiSummaryOutput(
                document_title="Incomplete Housing Form",
                concise_summary="Registration form is missing required field Guardian Phone.",
                key_information=["Masked Applicant Name preserved", "Missing: Guardian Phone"],
                contextual_warnings=["Form cannot be finalized until Guardian Phone is supplied."],
                recommended_review_actions=["Request Guardian Phone from applicant."],
                important_dates=[],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    form_text = (
        "Student Housing Registration Form\n"
        "Please complete all required fields before submission.\n"
        "Applicant Name (Required): Meera Nair\n"
        "Guardian Phone (Required): [BLANK]"
    )
    t1 = service.start_analysis(form_text)
    t2 = service.resume_after_privacy_authorization(
        t1.request_id,
        reviewer_confirmed=True,
        manual_document_type="Form",
    )
    assert t2.workflow_status == "awaiting_summary_authorization"
    assert t2.classification_source == "explicit_caller_selection"
    assert t2.validation_result is not None
    assert t2.validation_result.validation_status == "incomplete"
    assert t2.validation_result.checks_failed == 0
    assert any("Guardian Phone" in msg for msg in t2.validation_result.issues)

    t3 = service.resume_for_summary(t1.request_id, reviewer_confirmed=True)
    assert t3.workflow_status == "completed"
    assert t3.document_summary is not None


def test_scenario_5_missing_or_tampered_checkpoint_a_or_b_blocks_gemini() -> None:
    """Scenario 5: Missing/tampered Checkpoint A or B authorization blocks every Gemini call."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="INV-1",
                currency="USD",
                subtotal="100.00",
                tax="10.00",
                total_amount="110.00",
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total: $110.00")],
            )
        raise AssertionError(f"Gemini {schema.__name__} MUST NOT run with missing or tampered authorization.")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    t1 = service.start_analysis(
        "COMMERCIAL INVOICE\nSubtotal: $100.00 | Tax: $10.00 | Total: $110.00",
        skip_stage2_model=True,
    )

    # 1. Missing confirmation at Checkpoint A
    with pytest.raises(PrivacyAuthorizationError):
        service.resume_after_privacy_authorization(t1.request_id, reviewer_confirmed=False, manual_document_type="Invoice")

    # 2. Tampered Checkpoint A authorization digest
    tampered_a = ExternalTransmissionAuthorization(
        authorized=True,
        payload_sha256="0" * 64,
        reviewed_text="tampered",
        reviewer_confirmed=True,
        warnings_acknowledged=True,
    )
    with pytest.raises(PrivacyAuthorizationError):
        service.resume_after_privacy_authorization(t1.request_id, authorization=tampered_a, manual_document_type="Invoice")
    assert fake_llm.calls == []

    # Authorize Checkpoint A properly -> extract & validate -> pause at Checkpoint B
    t2 = service.resume_after_privacy_authorization(t1.request_id, reviewer_confirmed=True, manual_document_type="Invoice")
    assert t2.workflow_status == "awaiting_summary_authorization"
    assert fake_llm.calls == ["InvoiceExtraction"]

    # 3. Attempting to reuse Checkpoint A's payload/digest at Checkpoint B MUST fail!
    with pytest.raises(PrivacyAuthorizationError):
        state = service._resolve_state(t1.request_id)
        service.resume_for_summary(t1.request_id, authorization=state.checkpoint_a_auth)

    # 4. Modified derived summary payload text mismatch MUST fail!
    assert t2.privacy_review_status is not None and t2.privacy_review_status.derived_payload_sha256 is not None
    stale_b = ExternalTransmissionAuthorization(
        authorized=True,
        payload_sha256=compute_payload_sha256("stale"),
        reviewed_text="stale",
        reviewer_confirmed=True,
        warnings_acknowledged=True,
    )
    with pytest.raises(PrivacyAuthorizationError):
        service.resume_for_summary(t1.request_id, authorization=stale_b)
    assert fake_llm.calls == ["InvoiceExtraction"]


def test_scenario_6_gemini_disabled_preserves_local_stage1_and_stage2() -> None:
    """Scenario 6: When Gemini is disabled/unavailable, Stage 1 and Stage 2 results remain intact."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()
    disabled_client = _client_with_fake(_FakeStructuredChatModel(lambda _p, _s: None), enabled=False)

    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=disabled_client,
    )

    t1 = service.start_analysis(
        "COMMERCIAL INVOICE\nCustomer: Arjun Mehta (arjun@example.com)\nSubtotal: $50.00 | Total: $50.00"
    )
    assert t1.original_classification is not None
    assert t1.pii_masking_result is not None

    t2 = service.resume_after_privacy_authorization(t1.request_id, reviewer_confirmed=True)
    assert t2.workflow_status == "partial_success"
    assert t2.original_classification is not None
    assert t2.pii_masking_result is not None
    assert any("unavailable" in w.lower() or "disabled" in w.lower() or "blocker" in w.lower() for w in t2.warnings)


def test_scenario_7_checkpoint_b_denied_preserves_extraction_and_validation() -> None:
    """Scenario 7: Denying Checkpoint B preserves extraction & validation without sending derived payload."""
    s1_bundle, pii_bundle = _real_stage1_and_pii()

    def _handler(_prompt: Any, schema: Any) -> Any:
        if schema is InvoiceExtraction:
            return InvoiceExtraction(
                invoice_reference="INV-77",
                currency="USD",
                subtotal="300.00",
                tax="30.00",
                total_amount="350.00",  # deliberate arithmetic discrepancy
                supporting_evidence=[EvidenceQuote(field_name="total_amount", evidence_quote="Total: $350.00")],
            )
        raise AssertionError(f"Summary Gemini call {schema.__name__} MUST NOT run when Checkpoint B is denied.")

    fake_llm = _FakeStructuredChatModel(_handler)
    service = DocumentAnalysisService(
        stage1_bundle=s1_bundle,
        pii_bundle=pii_bundle,
        genai_client=_client_with_fake(fake_llm),
    )

    t1 = service.start_analysis(
        "COMMERCIAL INVOICE\nSubtotal: $300.00 | Tax: $30.00 | Total: $350.00",
        skip_stage2_model=True,
    )
    t2 = service.resume_after_privacy_authorization(t1.request_id, reviewer_confirmed=True, manual_document_type="Invoice")
    assert t2.workflow_status == "awaiting_summary_authorization"

    # Reviewer declines Checkpoint B derived summary transmission
    t3 = service.decline_summary_authorization(t1.request_id)
    assert t3.workflow_status == "partial_success"
    assert t3.structured_extraction is not None
    assert t3.validation_result is not None
    assert t3.validation_result.validation_status == "inconsistent"
    assert t3.document_summary is None
    assert t3.privacy_review_status is not None
    assert t3.privacy_review_status.derived_payload_authorized is False
    assert fake_llm.calls == ["InvoiceExtraction"]
