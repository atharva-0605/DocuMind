"""Document-specific Pydantic extraction schemas for Stage 3, Phase 3.2.

Supports Invoice, Receipt, Resume, Letter, and Form extraction with Decimal-compatible
monetary representations, masked-placeholder preservation, grounded source evidence,
and explicit missing/masked/ambiguous field tracking.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


_MONEY_STRIP_RE = re.compile(r"^[\s$\u20b9\u20ac\u00a3]+|[\s]+$")


def validate_decimal_string(value: str | int | float | None, *, field_name: str = "amount") -> str | None:
    """Validate and normalize monetary/quantity values to exact finite Decimal strings without float rounding."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    cleaned = _MONEY_STRIP_RE.sub("", raw).replace(",", "")
    # Reject placeholder labels or alphabetic garbage masquerading as amounts
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"Field {field_name!r} must be a valid decimal string or null, got {raw!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"Field {field_name!r} must be finite.")
    return cleaned


class EvidenceQuote(BaseModel):
    """Grounded verbatim substring from the sanitized document supporting an extracted field."""

    field_name: str = Field(min_length=1, max_length=80)
    evidence_quote: str = Field(min_length=1, max_length=240)


class _ExtractionAuditMixin(BaseModel):
    """Shared missing/masked/ambiguous tracking and evidence fields embedded in all LLM schemas."""

    missing_fields: list[str] = Field(
        default_factory=list,
        description="Expected fields for this document type that are absent in the input text.",
    )
    masked_fields: list[str] = Field(
        default_factory=list,
        description="Fields whose extracted value is a privacy placeholder such as [PERSON] or [DOCUMENT_REF].",
    )
    ambiguous_fields: list[str] = Field(
        default_factory=list,
        description="Fields with conflicting, unclear, or incomplete text signals.",
    )
    supporting_evidence: list[EvidenceQuote] = Field(
        default_factory=list,
        max_length=16,
        description="Short verbatim excerpts copied directly from the authorized input text.",
    )


class InvoiceLineItem(BaseModel):
    """Individual line item on a commercial invoice."""

    description: str = Field(min_length=1, max_length=240)
    quantity: str | None = None
    unit_price: str | None = None
    amount: str | None = None

    @field_validator("quantity", "unit_price", "amount", mode="before")
    @classmethod
    def _val_dec(cls, v: Any, info: Any) -> str | None:
        return validate_decimal_string(v, field_name=info.field_name)


class InvoiceExtraction(_ExtractionAuditMixin):
    """Structured extraction schema for Invoice documents."""

    invoice_reference: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    seller_name: str | None = None
    seller_details: str | None = None
    buyer_name: str | None = None
    buyer_details: str | None = None
    currency: str | None = None
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    subtotal: str | None = None
    tax: str | None = None
    discount: str | None = None
    total_amount: str | None = None
    amount_due: str | None = None
    payment_terms: str | None = None

    @field_validator("subtotal", "tax", "discount", "total_amount", "amount_due", mode="before")
    @classmethod
    def _val_money(cls, v: Any, info: Any) -> str | None:
        return validate_decimal_string(v, field_name=info.field_name)


class ReceiptLineItem(BaseModel):
    """Purchased item or institutional fee line item on a receipt."""

    description: str = Field(min_length=1, max_length=240)
    amount: str | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _val_amount(cls, v: Any) -> str | None:
        return validate_decimal_string(v, field_name="amount")


class ReceiptExtraction(_ExtractionAuditMixin):
    """Structured extraction schema covering both retail receipts and institutional fee receipts."""

    receipt_or_voucher_reference: str | None = None
    payment_date: str | None = None
    issuing_organization: str | None = None
    payer_or_recipient_placeholder: str | None = None
    payment_method: str | None = None
    currency: str | None = None
    items_or_fees: list[ReceiptLineItem] = Field(default_factory=list)
    total_amount: str | None = None
    amount_paid: str | None = None
    outstanding_balance: str | None = None
    payment_reference: str | None = None

    @field_validator("total_amount", "amount_paid", "outstanding_balance", mode="before")
    @classmethod
    def _val_money(cls, v: Any, info: Any) -> str | None:
        return validate_decimal_string(v, field_name=info.field_name)


class ResumeEducationItem(BaseModel):
    """Education history entry preserving placeholders where applicable."""

    institution: str | None = None
    degree: str | None = None
    period: str | None = None


class ResumeExperienceItem(BaseModel):
    """Work experience entry on a resume."""

    role: str | None = None
    organization: str | None = None
    period: str | None = None
    highlights: list[str] = Field(default_factory=list)


class ResumeProjectItem(BaseModel):
    """Project entry on a resume."""

    name: str
    summary: str | None = None


class ResumeExtraction(_ExtractionAuditMixin):
    """Structured extraction schema for Resume documents preserving masked PII."""

    candidate_name_placeholder: str | None = None
    contact_placeholders: list[str] = Field(default_factory=list)
    professional_summary: str | None = None
    technical_skills: list[str] = Field(default_factory=list)
    education: list[ResumeEducationItem] = Field(default_factory=list)
    work_experience: list[ResumeExperienceItem] = Field(default_factory=list)
    projects: list[ResumeProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)


class LetterExtraction(_ExtractionAuditMixin):
    """Structured extraction schema for Letter documents."""

    sender: str | None = None
    recipient: str | None = None
    date: str | None = None
    subject: str | None = None
    letter_purpose: str | None = None
    summary: str | None = None
    key_points: list[str] = Field(default_factory=list)
    requested_actions: list[str] = Field(default_factory=list)
    mentioned_deadlines: list[str] = Field(default_factory=list)


class FormFieldItem(BaseModel):
    """Dynamic field entry for arbitrary application/intake/registration forms."""

    section: str | None = None
    label: str = Field(min_length=1, max_length=160)
    value: str | None = None
    required: bool = False
    status: Literal["present", "masked", "missing", "ambiguous"] = "present"


class FormExtraction(_ExtractionAuditMixin):
    """Structured extraction schema supporting dynamic sections and fields across arbitrary forms."""

    form_title: str | None = None
    form_purpose: str | None = None
    issuing_organization: str | None = None
    sections: list[str] = Field(default_factory=list)
    field_labels: list[str] = Field(default_factory=list)
    fields: list[FormFieldItem] = Field(default_factory=list)
    required_missing_fields: list[str] = Field(default_factory=list)
    submission_instructions: str | None = None


EXTRACTION_SCHEMA_BY_CLASS: dict[str, type[_ExtractionAuditMixin]] = {
    "Invoice": InvoiceExtraction,
    "Receipt": ReceiptExtraction,
    "Resume": ResumeExtraction,
    "Letter": LetterExtraction,
    "Form": FormExtraction,
}
