"""Deterministic Python validation service for Stage 3 Phase 3.3.

Validates extracted Invoice, Receipt, Resume, Letter, and Form JSON outputs using
exact Decimal arithmetic, currency-appropriate rounding tolerances, flexible date
parsing, required-field checks, and field-specific source evidence verification.
Never relies on Gemini for arithmetic and never silently mutates extracted_fields.
"""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field

from ml.config import UNKNOWN_CLASS
from ml.genai.extractor import DocumentExtractionResponse

ValidationOverallStatusLiteral = Literal["consistent", "inconsistent", "incomplete", "unsupported"]
CheckStatusLiteral = Literal["passed", "failed", "warning", "not_checkable"]
SeverityLiteral = Literal["info", "warning", "error"]

_PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_]+\]")
_CREDIT_OR_ADJUSTMENT_RE = re.compile(
    r"\b(?:credit\s+note|adjustment|round(?:ing|\s*off)|fee\s+waiver|waiver|rebate|refund|advance|excess\s+payment|previous\s+payment)\b",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%b-%d-%Y",
)

NON_AUTHENTICITY_DISCLAIMER = (
    "Deterministic consistency checks verify internal arithmetic, dates, and evidence alignment only; "
    "a consistent status does not prove that a document is genuine, unmodified, or legally valid."
)


class ValidationCheck(BaseModel):
    """Single auditable validation check record."""

    check_id: str
    field: str
    status: CheckStatusLiteral
    severity: SeverityLiteral
    message: str
    observed_value: str | None = None
    expected_value: str | None = None
    supporting_evidence: str | None = None


class DocumentValidationResponse(BaseModel):
    """Structured deterministic validation report returned by DocumentValidationService."""

    document_type: str
    validation_status: ValidationOverallStatusLiteral
    validation_checks: list[ValidationCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    checks_passed: int = Field(default=0, ge=0)
    checks_failed: int = Field(default=0, ge=0)
    checks_not_checkable: int = Field(default=0, ge=0)
    checks_warning: int = Field(default=0, ge=0)
    evidence_verification_passed: bool = True
    rounding_tolerance_used: str | None = None
    manual_review_required: bool = True
    processing_time_ms: float = Field(ge=0.0)
    non_authenticity_disclaimer: str = NON_AUTHENTICITY_DISCLAIMER


def _currency_tolerance(currency: str | None) -> tuple[Decimal, int]:
    """Return currency-appropriate arithmetic tolerance and canonical decimal places."""
    cur = (currency or "").strip().upper()
    if cur in ("JPY", "KRW", "VND", "IDR"):
        return Decimal("1"), 0
    if cur in ("BHD", "JOD", "KWD", "OMR", "TND"):
        return Decimal("0.005"), 3
    # Standard 2-decimal currencies (USD, INR, EUR, GBP, etc.) allow cumulative line-rounding ±0.02
    return Decimal("0.02"), 2


def _fmt_dec(value: Decimal, places: int) -> str:
    q = Decimal("1") if places == 0 else Decimal("1." + ("0" * places))
    try:
        return str(value.quantize(q))
    except InvalidOperation:
        return str(value)


def _parse_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or _PLACEHOLDER_RE.search(s):
        return None
    cleaned = re.sub(r"^[\s$\u20b9\u20ac\u00a3]+|[\s]+$", "", s).replace(",", "")
    try:
        dec = Decimal(cleaned)
        return dec if dec.is_finite() else None
    except InvalidOperation:
        return None


def _extract_decimals_from_text(text: str) -> list[Decimal]:
    out: list[Decimal] = []
    for m in _NUMBER_TOKEN_RE.finditer(text):
        cleaned = m.group(0).replace(",", "")
        try:
            dec = Decimal(cleaned)
            if dec.is_finite():
                out.append(dec)
        except InvalidOperation:
            continue
    return out


def _parse_date_flexible(raw: Any) -> tuple[date | None, str]:
    """Parse flexible date / month-year / year expressions cleanly.

    Returns (parsed_date, precision) where precision is 'day', 'month', 'year', 'present', or 'invalid'.
    """
    if raw is None:
        return None, "missing"
    s = str(raw).strip()
    if not s or _PLACEHOLDER_RE.search(s):
        return None, "masked_or_empty"
    if s.lower() in ("present", "current", "till date", "ongoing", "now"):
        return date.today(), "present"

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date(), "day"
        except ValueError:
            continue

    m_ym = re.fullmatch(r"((?:19|20)\d{2})[-/](\d{1,2})", s)
    if m_ym:
        yr, mo = int(m_ym.group(1)), int(m_ym.group(2))
        if 1 <= mo <= 12:
            return date(yr, mo, 1), "month"
        return None, "invalid"

    m_my = re.fullmatch(r"([A-Za-z]{3,9})\s+((?:19|20)\d{2})", s)
    if m_my:
        for fmt in ("%b %Y", "%B %Y"):
            try:
                return datetime.strptime(s, fmt).date(), "month"
            except ValueError:
                pass

    m_y = re.fullmatch(r"(19\d{2}|20\d{2})", s)
    if m_y:
        return date(int(m_y.group(1)), 1, 1), "year"

    return None, "invalid"


def _parse_period_range(period: str | None) -> tuple[date | None, date | None, str]:
    """Parse '2018-2022', 'Jan 2022 - Present', '2025-2021', etc. into (start, end, status)."""
    if not period or not str(period).strip():
        return None, None, "missing"
    txt = str(period).strip()
    parts = re.split(r"\s*(?:-|to|\u2013|\u2014)\s*", txt, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None, None, "unparsed"
    d1, p1 = _parse_date_flexible(parts[0])
    d2, p2 = _parse_date_flexible(parts[1])
    if p1 == "invalid" or p2 == "invalid":
        return d1, d2, "invalid_date"
    if d1 is None or d2 is None:
        return d1, d2, "incomplete"
    return d1, d2, "ok"


_UNICODE_NORM_TABLE = str.maketrans(
    {
        "\u00a0": " ",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)

_CURRENCY_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "inr": ("inr", "rs", "rs.", "\u20b9", "rupees"),
    "usd": ("usd", "$", "us$"),
    "eur": ("eur", "\u20ac", "euro", "euros"),
    "gbp": ("gbp", "\u00a3"),
    "jpy": ("jpy", "\u00a5"),
    "aud": ("aud", "a$"),
    "cad": ("cad", "c$"),
    "sgd": ("sgd", "s$"),
}


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_UNICODE_NORM_TABLE).strip()).lower()


def _normalize_punct_words(text: str) -> str:
    norm = _normalize_ws(text)
    return re.sub(r"[^a-z0-9\[\]_]+", " ", norm).strip()


def _currency_matches_quote(currency_val: str, quote_text: str) -> bool:
    norm_val = _normalize_ws(currency_val)
    norm_quote = _normalize_ws(quote_text)
    if norm_val in norm_quote:
        return True
    aliases = _CURRENCY_EQUIVALENTS.get(norm_val)
    if not aliases:
        return False
    for tok in aliases:
        if tok in ("$", "\u20ac", "\u00a3", "\u00a5", "\u20b9"):
            if tok in norm_quote:
                return True
        elif re.search(rf"\b{re.escape(tok.rstrip('.'))}\.?", norm_quote):
            return True
    return False


_PROSE_SUMMARY_FIELDS: frozenset[str] = frozenset(
    {"summary", "professional_summary", "letter_purpose", "form_purpose", "submission_instructions"}
)


def _token_overlap_ratio(val_text: str, quote_text: str) -> float:
    val_toks = set(re.findall(r"[a-z0-9]+", val_text.lower()))
    if not val_toks:
        return 1.0
    q_toks = set(re.findall(r"[a-z0-9]+", quote_text.lower()))
    return len(val_toks & q_toks) / len(val_toks)


def _verify_field_evidence_alignment(
    *,
    extracted_fields: Mapping[str, Any],
    supporting_evidence: Sequence[Mapping[str, Any]],
    authorized_text: str | None,
) -> tuple[list[ValidationCheck], bool]:
    """Verify every supporting_evidence quote BOTH exists in source text AND supports its field value."""
    checks: list[ValidationCheck] = []
    all_supported = True
    norm_source = _normalize_ws(authorized_text) if authorized_text is not None else None

    for idx, ev in enumerate(supporting_evidence):
        fname = str(ev.get("field_name", "")).strip()
        quote = str(ev.get("evidence_quote", "")).strip()
        cid = f"evidence_alignment_{idx + 1}_{fname or 'unknown'}"

        if not quote or not fname:
            all_supported = False
            checks.append(
                ValidationCheck(
                    check_id=cid,
                    field=fname or "supporting_evidence",
                    status="failed",
                    severity="error",
                    message="Evidence entry is missing field_name or evidence_quote.",
                    supporting_evidence=quote or None,
                )
            )
            continue

        if norm_source is not None and _normalize_ws(quote) not in norm_source:
            all_supported = False
            checks.append(
                ValidationCheck(
                    check_id=cid,
                    field=fname,
                    status="failed",
                    severity="error",
                    message=f"Quoted evidence for '{fname}' was not found in authorized document text.",
                    observed_value=str(extracted_fields.get(fname)),
                    supporting_evidence=quote,
                )
            )
            continue

        if fname not in extracted_fields or extracted_fields.get(fname) is None:
            continue

        val = extracted_fields[fname]
        # List values: verify key text or decimal elements against quote when single scalar check applies
        if isinstance(val, list):
            val_strs = [str(x) for x in val]
            norm_q = _normalize_ws(quote)
            punct_q = _normalize_punct_words(quote)
            q_decs_list = _extract_decimals_from_text(quote)

            def _dict_val_in_quote(dv: Any) -> bool:
                s_dv = _normalize_ws(str(dv))
                if s_dv in norm_q or (_normalize_punct_words(str(dv)) and _normalize_punct_words(str(dv)) in punct_q):
                    return True
                dv_dec = _parse_decimal(dv)
                return dv_dec is not None and any(abs(q_d - dv_dec) == Decimal("0") for q_d in q_decs_list)

            matched_any = any(
                _normalize_ws(s) in norm_q
                or (bool(_normalize_punct_words(s)) and _normalize_punct_words(s) in punct_q)
                or (isinstance(x, dict) and any(_dict_val_in_quote(dv) for dv in x.values() if dv))
                for x, s in zip(val, val_strs)
            )
            checks.append(
                ValidationCheck(
                    check_id=cid,
                    field=fname,
                    status="passed" if matched_any else "warning",
                    severity="info" if matched_any else "warning",
                    message=(
                        f"Evidence matches extracted items for '{fname}'."
                        if matched_any
                        else f"Quote exists in text but exact overlap with '{fname}' items should be reviewed."
                    ),
                    supporting_evidence=quote,
                )
            )
            continue

        val_dec = _parse_decimal(val)
        if val_dec is not None:
            q_decs = _extract_decimals_from_text(quote)
            matched = any(abs(q_d - val_dec) == Decimal("0") for q_d in q_decs)
            if not matched:
                all_supported = False
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=fname,
                        status="failed",
                        severity="error",
                        message=f"Source evidence exists in document but does not match extracted numeric value for '{fname}'.",
                        observed_value=str(val),
                        expected_value=", ".join(str(d) for d in q_decs) if q_decs else None,
                        supporting_evidence=quote,
                    )
                )
            else:
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=fname,
                        status="passed",
                        severity="info",
                        message=f"Evidence quote directly confirms '{fname}'.",
                        observed_value=str(val),
                        supporting_evidence=quote,
                    )
                )
            continue

        # Date or text check
        val_date, v_prec = _parse_date_flexible(val)
        if val_date is not None and v_prec == "day":
            # Look for normalized date tokens inside quote (supports slashes, hyphens, dots, and month names)
            q_tokens = re.findall(
                r"\b(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,9}[-\s]+\d{1,2},?[-\s]+\d{4}|\d{1,2}[-\s]+[A-Za-z]{3,9}[-\s]+\d{4})\b",
                quote.translate(_UNICODE_NORM_TABLE),
            )
            parsed_q_dates = [_parse_date_flexible(t)[0] for t in q_tokens]
            parsed_q_dates = [d for d in parsed_q_dates if d is not None]
            if parsed_q_dates and val_date not in parsed_q_dates:
                all_supported = False
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=fname,
                        status="failed",
                        severity="error",
                        message=f"Source evidence date disagrees with extracted date for '{fname}'.",
                        observed_value=str(val),
                        supporting_evidence=quote,
                    )
                )
                continue
            if parsed_q_dates and val_date in parsed_q_dates:
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=fname,
                        status="passed",
                        severity="info",
                        message=f"Evidence quote date confirms '{fname}'.",
                        observed_value=str(val),
                        supporting_evidence=quote,
                    )
                )
                continue

        norm_val = _normalize_ws(str(val))
        norm_quote = _normalize_ws(quote)
        punct_val = _normalize_punct_words(str(val))
        punct_quote = _normalize_punct_words(quote)
        if fname == "currency":
            is_supported = not norm_val or _currency_matches_quote(str(val), quote)
        elif fname in _PROSE_SUMMARY_FIELDS:
            is_supported = _token_overlap_ratio(norm_val, norm_quote) >= 0.5
        else:
            is_supported = (
                not norm_val
                or norm_val in norm_quote
                or (len(punct_val) >= 2 and punct_val in punct_quote)
            )
        if not is_supported:
            all_supported = False
            checks.append(
                ValidationCheck(
                    check_id=cid,
                    field=fname,
                    status="failed",
                    severity="error",
                    message=f"Source evidence exists in document but does not support extracted text '{val}' for '{fname}'.",
                    observed_value=str(val),
                    supporting_evidence=quote,
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id=cid,
                    field=fname,
                    status="passed",
                    severity="info",
                    message=f"Evidence quote confirms '{fname}'.",
                    observed_value=str(val),
                    supporting_evidence=quote,
                )
            )

    return checks, all_supported


def _validate_invoice(
    fields: Mapping[str, Any],
    ambiguous: set[str],
    authorized_text: str | None,
) -> tuple[list[ValidationCheck], str]:
    checks: list[ValidationCheck] = []
    tol, places = _currency_tolerance(fields.get("currency"))
    has_credit_or_adj = bool(authorized_text and _CREDIT_OR_ADJUSTMENT_RE.search(authorized_text))

    # 1. Line-item quantity x unit_price == amount
    items = fields.get("line_items") or []
    line_amounts: list[Decimal] = []
    all_line_amounts_present = bool(items)
    for i, item in enumerate(items, start=1):
        qty = _parse_decimal(item.get("quantity"))
        unit_p = _parse_decimal(item.get("unit_price"))
        amt = _parse_decimal(item.get("amount"))
        if amt is not None:
            line_amounts.append(amt)
        else:
            all_line_amounts_present = False

        if qty is not None and unit_p is not None and amt is not None:
            exp = qty * unit_p
            if abs(exp - amt) <= tol:
                checks.append(
                    ValidationCheck(
                        check_id=f"invoice_line_{i}_arithmetic",
                        field=f"line_items[{i - 1}].amount",
                        status="passed",
                        severity="info",
                        message=f"Line item {i} quantity x unit_price matches amount.",
                        observed_value=_fmt_dec(amt, places),
                        expected_value=_fmt_dec(exp, places),
                    )
                )
            else:
                checks.append(
                    ValidationCheck(
                        check_id=f"invoice_line_{i}_arithmetic",
                        field=f"line_items[{i - 1}].amount",
                        status="warning" if (amt < 0 or has_credit_or_adj) else "failed",
                        severity="warning" if (amt < 0 or has_credit_or_adj) else "error",
                        message=f"Line item {i} quantity x unit_price differs from stated amount.",
                        observed_value=_fmt_dec(amt, places),
                        expected_value=_fmt_dec(exp, places),
                    )
                )
        else:
            checks.append(
                ValidationCheck(
                    check_id=f"invoice_line_{i}_arithmetic",
                    field=f"line_items[{i - 1}].amount",
                    status="not_checkable",
                    severity="info",
                    message=f"Line item {i} lacks quantity, unit_price, or amount to check multiplication.",
                )
            )

    # 2. Line-item sum vs subtotal
    subtotal = _parse_decimal(fields.get("subtotal")) if "subtotal" not in ambiguous else None
    if items and all_line_amounts_present and subtotal is not None and "line_items" not in ambiguous:
        line_sum = sum(line_amounts, Decimal("0"))
        if abs(line_sum - subtotal) <= tol:
            checks.append(
                ValidationCheck(
                    check_id="invoice_subtotal_matches_lines",
                    field="subtotal",
                    status="passed",
                    severity="info",
                    message="Sum of invoice line-item amounts matches subtotal.",
                    observed_value=_fmt_dec(subtotal, places),
                    expected_value=_fmt_dec(line_sum, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="invoice_subtotal_matches_lines",
                    field="subtotal",
                    status="warning" if has_credit_or_adj else "failed",
                    severity="warning" if has_credit_or_adj else "error",
                    message="Sum of invoice line-item amounts differs from subtotal.",
                    observed_value=_fmt_dec(subtotal, places),
                    expected_value=_fmt_dec(line_sum, places),
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="invoice_subtotal_matches_lines",
                field="subtotal",
                status="not_checkable",
                severity="info",
                message="Incomplete line items or missing/ambiguous subtotal; cannot verify line-item sum.",
            )
        )

    # 3. Subtotal + tax - discount vs total_amount
    tax = _parse_decimal(fields.get("tax")) if "tax" not in ambiguous else None
    discount = _parse_decimal(fields.get("discount")) if "discount" not in ambiguous else None
    total = _parse_decimal(fields.get("total_amount")) if "total_amount" not in ambiguous else None
    if subtotal is not None and total is not None:
        implied_total = subtotal + (tax or Decimal("0")) - (discount or Decimal("0"))
        tax_missing_unclear = (fields.get("tax") is None or tax is None) and abs(implied_total - total) > tol
        if tax_missing_unclear and authorized_text and re.search(r"\b(?:tax|vat|gst)\b", authorized_text, re.IGNORECASE):
            checks.append(
                ValidationCheck(
                    check_id="invoice_total_arithmetic",
                    field="total_amount",
                    status="not_checkable",
                    severity="info",
                    message="Tax cue present in document without parsed tax amount; total check marked not_checkable.",
                )
            )
        elif abs(implied_total - total) <= tol:
            checks.append(
                ValidationCheck(
                    check_id="invoice_total_arithmetic",
                    field="total_amount",
                    status="passed",
                    severity="info",
                    message="Subtotal + tax - discount matches total_amount within rounding tolerance.",
                    observed_value=_fmt_dec(total, places),
                    expected_value=_fmt_dec(implied_total, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="invoice_total_arithmetic",
                    field="total_amount",
                    status="warning" if has_credit_or_adj else "failed",
                    severity="warning" if has_credit_or_adj else "error",
                    message="Subtotal + tax - discount does not match total_amount.",
                    observed_value=_fmt_dec(total, places),
                    expected_value=_fmt_dec(implied_total, places),
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="invoice_total_arithmetic",
                field="total_amount",
                status="not_checkable",
                severity="info",
                message="Missing, masked, or ambiguous subtotal/total_amount.",
            )
        )

    # 4. Amount due vs total_amount
    due_amt = _parse_decimal(fields.get("amount_due")) if "amount_due" not in ambiguous else None
    if total is not None and due_amt is not None:
        if due_amt < Decimal("0") or total < Decimal("0"):
            checks.append(
                ValidationCheck(
                    check_id="invoice_negative_amount",
                    field="amount_due",
                    status="warning",
                    severity="warning",
                    message="Negative invoice amount detected; verify credit note or refund context.",
                    observed_value=_fmt_dec(due_amt, places),
                )
            )
        elif abs(due_amt - total) <= tol:
            checks.append(
                ValidationCheck(
                    check_id="invoice_amount_due_matches_total",
                    field="amount_due",
                    status="passed",
                    severity="info",
                    message="Amount due aligns with total_amount.",
                    observed_value=_fmt_dec(due_amt, places),
                    expected_value=_fmt_dec(total, places),
                )
            )
        elif Decimal("0") <= due_amt < total:
            checks.append(
                ValidationCheck(
                    check_id="invoice_amount_due_matches_total",
                    field="amount_due",
                    status="warning",
                    severity="warning",
                    message="Amount due is lower than total_amount (possible partial deposit, credit note, or adjustment).",
                    observed_value=_fmt_dec(due_amt, places),
                    expected_value=_fmt_dec(total, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="invoice_amount_due_matches_total",
                    field="amount_due",
                    status="failed",
                    severity="error",
                    message="Amount due exceeds total_amount.",
                    observed_value=_fmt_dec(due_amt, places),
                    expected_value=_fmt_dec(total, places),
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="invoice_amount_due_matches_total",
                field="amount_due",
                status="not_checkable",
                severity="info",
                message="Missing total_amount or amount_due for comparison.",
            )
        )

    # 5. Date ordering (due_date >= invoice_date)
    inv_d, p1 = _parse_date_flexible(fields.get("invoice_date"))
    due_d, p2 = _parse_date_flexible(fields.get("due_date"))
    if inv_d is not None and due_d is not None and p1 == "day" and p2 == "day":
        if due_d < inv_d:
            checks.append(
                ValidationCheck(
                    check_id="invoice_date_order",
                    field="due_date",
                    status="failed",
                    severity="error",
                    message="Due date precedes invoice date.",
                    observed_value=str(due_d),
                    expected_value=f">= {inv_d}",
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="invoice_date_order",
                    field="due_date",
                    status="passed",
                    severity="info",
                    message="Invoice date and due date ordering is consistent.",
                    observed_value=str(due_d),
                )
            )
    elif p1 == "invalid" or p2 == "invalid":
        checks.append(
            ValidationCheck(
                check_id="invoice_date_order",
                field="due_date",
                status="warning",
                severity="warning",
                message="Could not normalize invoice_date or due_date format reliably.",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                check_id="invoice_date_order",
                field="due_date",
                status="not_checkable",
                severity="info",
                message="Invoice date or due date is absent or masked.",
            )
        )

    return checks, f"±{tol}"


def _validate_receipt(
    fields: Mapping[str, Any],
    ambiguous: set[str],
    authorized_text: str | None,
) -> tuple[list[ValidationCheck], str]:
    checks: list[ValidationCheck] = []
    tol, places = _currency_tolerance(fields.get("currency"))
    has_adj_ctx = bool(authorized_text and _CREDIT_OR_ADJUSTMENT_RE.search(authorized_text))

    # 1. Items/fees sum vs total_amount (ONLY when all item amounts are non-null)
    items = fields.get("items_or_fees") or []
    item_decs: list[Decimal] = []
    complete_items = bool(items)
    for it in items:
        amt = _parse_decimal(it.get("amount"))
        if amt is None:
            complete_items = False
            break
        item_decs.append(amt)

    total = _parse_decimal(fields.get("total_amount")) if "total_amount" not in ambiguous else None
    paid = _parse_decimal(fields.get("amount_paid")) if "amount_paid" not in ambiguous else None
    balance = _parse_decimal(fields.get("outstanding_balance")) if "outstanding_balance" not in ambiguous else None

    if complete_items and total is not None and "items_or_fees" not in ambiguous:
        item_sum = sum(item_decs, Decimal("0"))
        if abs(item_sum - total) <= tol:
            checks.append(
                ValidationCheck(
                    check_id="receipt_items_sum",
                    field="total_amount",
                    status="passed",
                    severity="info",
                    message="Receipt item/fee sum matches total_amount.",
                    observed_value=_fmt_dec(total, places),
                    expected_value=_fmt_dec(item_sum, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="receipt_items_sum",
                    field="total_amount",
                    status="warning" if has_adj_ctx else "failed",
                    severity="warning" if has_adj_ctx else "error",
                    message=(
                        "Item/fee sum differs from total_amount in presence of adjustments/waivers."
                        if has_adj_ctx
                        else "Item/fee sum does not match stated total_amount."
                    ),
                    observed_value=_fmt_dec(total, places),
                    expected_value=_fmt_dec(item_sum, places),
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="receipt_items_sum",
                field="total_amount",
                status="not_checkable",
                severity="info",
                message="Incomplete item/fee amounts or missing total_amount; item sum not checkable.",
            )
        )

    # 2. Total amount, amount paid, and outstanding balance consistency (do NOT assume full payment if balance omitted)
    if total is not None and paid is not None and balance is not None:
        expected_bal = total - paid
        if abs(expected_bal - balance) <= tol:
            checks.append(
                ValidationCheck(
                    check_id="receipt_payment_balance_consistency",
                    field="outstanding_balance",
                    status="passed",
                    severity="info",
                    message="total_amount - amount_paid matches outstanding_balance.",
                    observed_value=_fmt_dec(balance, places),
                    expected_value=_fmt_dec(expected_bal, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="receipt_payment_balance_consistency",
                    field="outstanding_balance",
                    status="warning" if has_adj_ctx else "failed",
                    severity="warning" if has_adj_ctx else "error",
                    message=(
                        "Payment/balance delta appears alongside adjustment, refund, or previous-payment context."
                        if has_adj_ctx
                        else "Conflicting payment amounts: total_amount - amount_paid does not equal outstanding_balance."
                    ),
                    observed_value=_fmt_dec(balance, places),
                    expected_value=_fmt_dec(expected_bal, places),
                )
            )
    elif total is not None and paid is not None:
        if paid > total + tol and not has_adj_ctx:
            checks.append(
                ValidationCheck(
                    check_id="receipt_payment_balance_consistency",
                    field="amount_paid",
                    status="failed",
                    severity="error",
                    message="Amount paid exceeds total_amount without excess/refund/advance context.",
                    observed_value=_fmt_dec(paid, places),
                    expected_value=f"<= {_fmt_dec(total, places)}",
                )
            )
        elif paid < total - tol:
            checks.append(
                ValidationCheck(
                    check_id="receipt_payment_balance_consistency",
                    field="amount_paid",
                    status="warning",
                    severity="warning",
                    message="Amount paid is less than total_amount with outstanding_balance unspecified (partial/installment payment possible).",
                    observed_value=_fmt_dec(paid, places),
                    expected_value=_fmt_dec(total, places),
                )
            )
        else:
            checks.append(
                ValidationCheck(
                    check_id="receipt_payment_balance_consistency",
                    field="amount_paid",
                    status="passed",
                    severity="info",
                    message="Amount paid aligns with total_amount.",
                    observed_value=_fmt_dec(paid, places),
                )
            )
    else:
        checks.append(
            ValidationCheck(
                check_id="receipt_payment_balance_consistency",
                field="amount_paid",
                status="not_checkable",
                severity="info",
                message="Insufficient payment/total/balance fields to verify receipt payment arithmetic.",
            )
        )

    # 3. Payment details completeness
    if fields.get("payment_method") is None:
        checks.append(
            ValidationCheck(
                check_id="receipt_payment_method_present",
                field="payment_method",
                status="warning",
                severity="warning",
                message="Payment method is not specified on receipt.",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                check_id="receipt_payment_method_present",
                field="payment_method",
                status="passed",
                severity="info",
                message="Payment method is specified.",
                observed_value=str(fields.get("payment_method")),
            )
        )

    return checks, f"±{tol}"


def _validate_resume(fields: Mapping[str, Any]) -> list[ValidationCheck]:
    checks: list[ValidationCheck] = []
    for section_key, entries in (
        ("work_experience", fields.get("work_experience") or []),
        ("education", fields.get("education") or []),
    ):
        for idx, entry in enumerate(entries, start=1):
            period = entry.get("period")
            d1, d2, status = _parse_period_range(period)
            cid = f"resume_{section_key}_{idx}_dates"
            if status == "invalid_date":
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=f"{section_key}[{idx - 1}].period",
                        status="failed",
                        severity="error",
                        message=f"Impossible or malformed date range in {section_key} entry {idx}.",
                        observed_value=str(period),
                    )
                )
            elif status == "ok" and d1 is not None and d2 is not None:
                if d2 < d1:
                    checks.append(
                        ValidationCheck(
                            check_id=cid,
                            field=f"{section_key}[{idx - 1}].period",
                            status="failed",
                            severity="error",
                            message=f"Reversed date range in {section_key} entry {idx}: end precedes start.",
                            observed_value=str(period),
                        )
                    )
                else:
                    checks.append(
                        ValidationCheck(
                            check_id=cid,
                            field=f"{section_key}[{idx - 1}].period",
                            status="passed",
                            severity="info",
                            message=f"{section_key} entry {idx} date range is chronologically valid.",
                            observed_value=str(period),
                        )
                    )
            else:
                checks.append(
                    ValidationCheck(
                        check_id=cid,
                        field=f"{section_key}[{idx - 1}].period",
                        status="not_checkable",
                        severity="info",
                        message=f"{section_key} entry {idx} lacks a parseable start-end period.",
                    )
                )

    # Useful core sections check (never penalize missing optional certs/achievements)
    has_core = bool(fields.get("work_experience") or fields.get("education") or fields.get("technical_skills"))
    checks.append(
        ValidationCheck(
            check_id="resume_core_sections",
            field="work_experience",
            status="passed" if has_core else "warning",
            severity="info" if has_core else "warning",
            message=(
                "Core resume sections are present."
                if has_core
                else "No structured work_experience, education, or technical_skills found."
            ),
        )
    )
    return checks


def _validate_letter(fields: Mapping[str, Any]) -> list[ValidationCheck]:
    checks: list[ValidationCheck] = []
    letter_date, d_prec = _parse_date_flexible(fields.get("date"))
    deadlines = fields.get("mentioned_deadlines") or []
    actions = fields.get("requested_actions") or []

    # Check letter date vs mentioned deadlines
    parsed_deadlines: list[date] = []
    deadline_check_done = False
    for idx, dl in enumerate(deadlines, start=1):
        dl_date, dl_prec = _parse_date_flexible(dl)
        if dl_date is not None and dl_prec == "day":
            parsed_deadlines.append(dl_date)
            if letter_date is not None and d_prec == "day":
                deadline_check_done = True
                if dl_date < letter_date:
                    checks.append(
                        ValidationCheck(
                            check_id=f"letter_deadline_{idx}_order",
                            field=f"mentioned_deadlines[{idx - 1}]",
                            status="failed",
                            severity="error",
                            message="Mentioned deadline precedes the letter date.",
                            observed_value=str(dl_date),
                            expected_value=f">= {letter_date}",
                        )
                    )
                else:
                    checks.append(
                        ValidationCheck(
                            check_id=f"letter_deadline_{idx}_order",
                            field=f"mentioned_deadlines[{idx - 1}]",
                            status="passed",
                            severity="info",
                            message="Deadline date follows letter date consistently.",
                            observed_value=str(dl_date),
                        )
                    )

    if len(set(parsed_deadlines)) > 1 and len(actions) <= 1:
        checks.append(
            ValidationCheck(
                check_id="letter_conflicting_deadlines",
                field="mentioned_deadlines",
                status="failed",
                severity="error",
                message="Multiple conflicting deadline dates referenced for a single action/request.",
                observed_value=", ".join(str(d) for d in sorted(set(parsed_deadlines))),
            )
        )
    elif deadlines and not deadline_check_done:
        checks.append(
            ValidationCheck(
                check_id="letter_deadline_order",
                field="mentioned_deadlines",
                status="not_checkable",
                severity="info",
                message="Letter date or deadline format could not be compared chronologically.",
            )
        )

    if not fields.get("subject"):
        checks.append(
            ValidationCheck(
                check_id="letter_subject_present",
                field="subject",
                status="warning",
                severity="warning",
                message="Letter subject line is missing.",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                check_id="letter_subject_present",
                field="subject",
                status="passed",
                severity="info",
                message="Letter subject is present.",
                observed_value=str(fields.get("subject")),
            )
        )

    kind_msg = (
        f"Action-oriented letter ({len(actions)} requested action(s))."
        if actions
        else "Informational letter (no explicit requested actions extracted)."
    )
    checks.append(
        ValidationCheck(
            check_id="letter_action_classification",
            field="requested_actions",
            status="passed",
            severity="info",
            message=kind_msg,
        )
    )
    return checks


def _validate_form(fields: Mapping[str, Any]) -> list[ValidationCheck]:
    checks: list[ValidationCheck] = []
    req_missing = list(fields.get("required_missing_fields") or [])
    form_items = list(fields.get("fields") or [])

    masked_count = 0
    missing_count = 0
    ambig_count = 0
    present_count = 0

    for item in form_items:
        lbl = str(item.get("label", ""))
        st = str(item.get("status", "present"))
        val = item.get("value")
        is_req = bool(item.get("required", False))
        val_is_masked = bool(val is not None and _PLACEHOLDER_RE.search(str(val)))

        if st == "masked" or val_is_masked:
            masked_count += 1
            # Masked PII placeholders are NOT treated as missing/invalid!
            checks.append(
                ValidationCheck(
                    check_id=f"form_field_{len(checks) + 1}",
                    field=lbl,
                    status="passed",
                    severity="info",
                    message=f"Field '{lbl}' is masked via privacy protection placeholder (not treated as missing).",
                    observed_value=str(val),
                )
            )
        elif st == "missing" or val is None:
            missing_count += 1
            if is_req and lbl not in req_missing:
                req_missing.append(lbl)
        elif st == "ambiguous":
            ambig_count += 1
        else:
            present_count += 1

    if req_missing:
        checks.append(
            ValidationCheck(
                check_id="form_required_fields_complete",
                field="required_missing_fields",
                status="warning",
                severity="warning",
                message=f"Explicitly required form field(s) missing: {', '.join(req_missing)}.",
                observed_value=", ".join(req_missing),
            )
        )
    elif form_items:
        checks.append(
            ValidationCheck(
                check_id="form_required_fields_complete",
                field="fields",
                status="passed",
                severity="info",
                message=f"All {present_count + masked_count} populated/masked form fields accounted for without required blanks.",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                check_id="form_required_fields_complete",
                field="fields",
                status="not_checkable",
                severity="info",
                message="No structured fields were extracted from form.",
            )
        )
    return checks


class DocumentValidationService:
    """Deterministic Python validator operating atop Phase 3.2 extracted structured JSON."""

    def validate(
        self,
        extraction: DocumentExtractionResponse,
        *,
        authorized_text: str | None = None,
    ) -> DocumentValidationResponse:
        """Validate extracted fields deterministically without altering original JSON or invoking GenAI."""
        t0 = time.perf_counter()
        doc_type = str(extraction.document_type or UNKNOWN_CLASS)

        if doc_type == UNKNOWN_CLASS or doc_type not in ("Invoice", "Receipt", "Resume", "Letter", "Form"):
            return DocumentValidationResponse(
                document_type=UNKNOWN_CLASS,
                validation_status="unsupported",
                validation_checks=[],
                issues=["Unsupported or Unknown document type; validation not applicable."],
                missing_fields=[],
                ambiguous_fields=[],
                checks_passed=0,
                checks_failed=0,
                checks_not_checkable=0,
                checks_warning=0,
                evidence_verification_passed=False,
                manual_review_required=True,
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if extraction.extraction_status not in ("completed", "completed_with_warnings") or not extraction.extracted_fields:
            return DocumentValidationResponse(
                document_type=doc_type,
                validation_status="incomplete",
                validation_checks=[],
                issues=[
                    f"Cannot validate {doc_type}: extraction_status={extraction.extraction_status!r} with empty fields."
                ],
                missing_fields=list(extraction.missing_fields),
                ambiguous_fields=list(extraction.ambiguous_fields),
                checks_passed=0,
                checks_failed=0,
                checks_not_checkable=1,
                checks_warning=0,
                evidence_verification_passed=False,
                manual_review_required=True,
                processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        fields = dict(extraction.extracted_fields)
        ambiguous_set = set(extraction.ambiguous_fields)
        checks: list[ValidationCheck] = []
        tol_str: str | None = None

        if doc_type == "Invoice":
            domain_checks, tol_str = _validate_invoice(fields, ambiguous_set, authorized_text)
        elif doc_type == "Receipt":
            domain_checks, tol_str = _validate_receipt(fields, ambiguous_set, authorized_text)
        elif doc_type == "Resume":
            domain_checks = _validate_resume(fields)
        elif doc_type == "Letter":
            domain_checks = _validate_letter(fields)
        else:
            domain_checks = _validate_form(fields)
        checks.extend(domain_checks)

        ev_checks, ev_ok = _verify_field_evidence_alignment(
            extracted_fields=fields,
            supporting_evidence=extraction.supporting_evidence,
            authorized_text=authorized_text,
        )
        checks.extend(ev_checks)

        passed = sum(1 for c in checks if c.status == "passed")
        failed = sum(1 for c in checks if c.status == "failed")
        not_checkable = sum(1 for c in checks if c.status == "not_checkable")
        warn_cnt = sum(1 for c in checks if c.status == "warning")

        issues = [c.message for c in checks if c.status in ("failed", "warning")]
        if not ev_ok and not any("evidence" in msg.lower() for msg in issues):
            issues.append("One or more supporting evidence quotes failed alignment verification.")

        if failed > 0:
            overall: ValidationOverallStatusLiteral = "inconsistent"
        elif warn_cnt > 0 or not_checkable > 0 or extraction.ambiguous_fields:
            overall = "incomplete"
        else:
            overall = "consistent"

        return DocumentValidationResponse(
            document_type=doc_type,
            validation_status=overall,
            validation_checks=checks,
            issues=issues,
            missing_fields=list(extraction.missing_fields),
            ambiguous_fields=list(extraction.ambiguous_fields),
            checks_passed=passed,
            checks_failed=failed,
            checks_not_checkable=not_checkable,
            checks_warning=warn_cnt,
            evidence_verification_passed=ev_ok,
            rounding_tolerance_used=tol_str,
            manual_review_required=True,
            processing_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
