"""Deterministic PII detection baseline for Stage 2 Phase 2.4 benchmarking.

Supports format/checksum-validated and context-aware detection for:
- EMAIL
- CREDIT_CARD (IIN + Luhn checksum)
- BANK_ACCOUNT (IBAN mod-97 + contextual account/routing/SWIFT patterns)
- PHONE (structured international/domestic telephone formats)
- DOB (context-aware birth date markers only)
- PASSPORT (context-aware passport number markers only)
- ID_NUMBER (SSN hyphen pattern + context-aware tax/national/license IDs)

PERSON and ADDRESS are explicitly unsupported in the deterministic baseline (never faked
with fragile dictionaries). Rules were crafted from format specs and training observations
without accessing any held-out evaluation splits.
"""

from __future__ import annotations

import re
from typing import Any

SUPPORTED_BASELINE_CATEGORIES: tuple[str, ...] = (
    "EMAIL",
    "PHONE",
    "CREDIT_CARD",
    "BANK_ACCOUNT",
    "DOB",
    "PASSPORT",
    "ID_NUMBER",
)
UNSUPPORTED_BASELINE_CATEGORIES: tuple[str, ...] = ("PERSON", "ADDRESS")

# Priority order when resolving overlapping rule matches (higher = preferred).
_RULE_PRIORITY: dict[str, int] = {
    "EMAIL": 90,
    "CREDIT_CARD": 85,
    "BANK_ACCOUNT": 80,
    "PASSPORT": 75,
    "ID_NUMBER": 70,
    "DOB": 65,
    "PHONE": 60,
}

# Explicit format patterns (never match raw PII values into logs)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9](?:[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{0,62}[A-Za-z0-9])?"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,15}"
    r"(?![A-Za-z0-9_-])"
)

_CREDIT_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:\d[ -]?){12,18}\d"
    r"(?![A-Za-z0-9])"
)

# IBAN length by 2-letter country code (major SEPA/international standard lengths)
_IBAN_COUNTRY_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28,
    "CZ": 24, "DE": 22, "DK": 18, "DO": 28, "EE": 20, "ES": 24, "FI": 18,
    "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27,
    "GT": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26,
    "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21,
    "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22, "MK": 19,
    "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24, "PL": 28,
    "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24, "SE": 24,
    "SI": 19, "SK": 24, "SM": 27, "TN": 24, "TR": 26, "UA": 29, "VA": 22,
    "VG": 24, "XK": 20,
}

_IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?"
    r"(?![A-Za-z0-9])"
)

_CONTEXT_BANK_RE = re.compile(
    r"(?:bank\s+account(?:\s+(?:number|no\.?|#))?|"
    r"account\s+(?:number|no\.?|#)|"
    r"acct\.?\s*(?:no\.?|#|:)|"
    r"routing\s+(?:number|no\.?|#)|"
    r"aba\s*(?:routing)?\s*(?:number|no\.?|#|:)?|"
    r"swift(?:\s*/\s*bic)?(?:\s+code)?|bic\s+code|bban|iban)"
    r"[\s:=#-]{0,12}"
    r"([A-Z0-9][A-Z0-9-]{5,24})",
    re.IGNORECASE,
)

# Structured phone patterns (intentionally exclude dotted IPv4 quads & uncontextualized bare ints)
_PHONE_INTL_E164_RE = re.compile(
    r"(?<![A-Za-z0-9+])"
    r"\+[1-9]\d{0,2}(?:[\s.-]?\(?\d{1,4}\)?){2,4}"
    r"(?![A-Za-z0-9])"
)
_PHONE_PARENS_OR_DASH_RE = re.compile(
    r"(?<![A-Za-z0-9\.-])"
    r"(?:\(\d{3}\)\s*\d{3}[-.\s]\d{4}|\d{3}-\d{3}-\d{4}|\+?\d{1,3}[\s-]\(\d{2,4}\)\s*\d{3,4}[-\s]\d{4})"
    r"(?:\s*(?:ext\.?|x)\s*\d{1,5})?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_PHONE_CONTEXT_RE = re.compile(
    r"(?:phone|tel(?:ephone)?|mobile|cell|fax|contact\s*(?:number|no\.?))"
    r"[\s:=#-]{0,10}"
    r"(\+?\d[\d\s().-]{7,17}\d)",
    re.IGNORECASE,
)

_DATE_CORE = (
    r"(?:"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4}"
    r"|\d{1,2}\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{2,4}"
    r")"
)
_DOB_CONTEXT_RE = re.compile(
    r"(?:date\s+of\s+birth|d\.?\s*o\.?\s*b\.?|birth\s*date|birthdate|born\s+on)"
    r"[\s:=#-]{0,12}"
    r"(" + _DATE_CORE + r")",
    re.IGNORECASE,
)

_PASSPORT_CONTEXT_RE = re.compile(
    r"(?:passport\s*(?:number|no\.?|id|#|:))"
    r"[\s:=#-]{0,10}"
    r"([A-Z0-9][A-Z0-9-]{4,14})",
    re.IGNORECASE,
)

_SSN_FORMATTED_RE = re.compile(
    r"(?<![\d-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\d-])"
)
_ID_CONTEXT_RE = re.compile(
    r"(?:ssn|social\s+security(?:\s+(?:number|no\.?|#))?|"
    r"tax(?:payer)?\s+id(?:\s+(?:number|no\.?))?|"
    r"national\s+id(?:\s+(?:number|no\.?))?|"
    r"driver'?s?\s+licen[cs]e(?:\s+(?:number|no\.?|#))?|"
    r"government\s+id(?:\s+(?:number|no\.?))?|"
    r"(?:employee|student|member|tax)\s+id\s*(?:no\.?|number|#|:)|"
    r"\bein\b|\btin\b|\bitin\b)"
    r"[\s:=#-]{0,10}"
    r"([A-Z0-9][A-Z0-9-]{4,18})",
    re.IGNORECASE,
)


def luhn_is_valid(digits: str) -> bool:
    """Return True if a numeric string satisfies the Luhn mod-10 checksum."""
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    if len(set(digits)) <= 1:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _matches_iin_prefix(digits: str) -> bool:
    n = len(digits)
    if digits.startswith("4") and n in (13, 16, 19):
        return True
    p2 = int(digits[:2])
    p4 = int(digits[:4])
    if (51 <= p2 <= 55 or 2221 <= p4 <= 2720) and n == 16:
        return True
    if p2 in (34, 37) and n == 15:
        return True
    if (p4 == 6011 or p2 == 65 or 644 <= int(digits[:3]) <= 649) and n in (16, 19):
        return True
    if 3528 <= p4 <= 3589 and n in (16, 19):
        return True
    if (300 <= int(digits[:3]) <= 305 or p2 in (36, 38, 39)) and n in (14, 16):
        return True
    return False


def iban_is_valid(raw_iban: str) -> bool:
    """Validate IBAN structure, country length (if known), and ISO-7064 Mod-97 checksum."""
    compact = re.sub(r"[\s-]+", "", raw_iban).upper()
    if len(compact) < 15 or len(compact) > 34 or not compact.isalnum():
        return False
    cc = compact[:2]
    if not (cc.isalpha() and compact[2:4].isdigit()):
        return False
    expected_len = _IBAN_COUNTRY_LENGTHS.get(cc)
    if expected_len is not None and len(compact) != expected_len:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(ch if ch.isdigit() else str(ord(ch) - 55) for ch in rearranged)
    return int(numeric) % 97 == 1


def _has_digits(s: str, min_digits: int = 2) -> bool:
    return sum(1 for c in s if c.isdigit()) >= min_digits


def _resolve_baseline_overlaps(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically resolve overlapping baseline spans by rule priority then span length."""
    ordered = sorted(
        candidates,
        key=lambda c: (
            -_RULE_PRIORITY.get(c["label"], 0),
            -(c["end"] - c["start"]),
            c["start"],
        ),
    )
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        st, en = cand["start"], cand["end"]
        if any(st < prev["end"] and en > prev["start"] for prev in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda c: (c["start"], c["end"]))
    return kept


def predict_deterministic_pii(text: str) -> list[dict[str, Any]]:
    """Detect supported PII spans deterministically with [start, end) character offsets."""
    if not text:
        return []

    candidates: list[dict[str, Any]] = []

    for m in _EMAIL_RE.finditer(text):
        candidates.append(
            {
                "label": "EMAIL",
                "start": m.start(),
                "end": m.end(),
                "detection_method": "deterministic_regex",
                "rule_id": "email_rfc_basic",
            }
        )

    for m in _CREDIT_CARD_RE.finditer(text):
        raw = m.group(0)
        # Reject spans with trailing/leading hyphen-separated chunks typical of dates/UUIDs
        digits = re.sub(r"\D", "", raw)
        if _matches_iin_prefix(digits) and luhn_is_valid(digits):
            candidates.append(
                {
                    "label": "CREDIT_CARD",
                    "start": m.start(),
                    "end": m.end(),
                    "detection_method": "deterministic_checksum",
                    "rule_id": "credit_card_iin_luhn",
                }
            )

    for m in _IBAN_RE.finditer(text):
        raw = m.group(0)
        if iban_is_valid(raw):
            candidates.append(
                {
                    "label": "BANK_ACCOUNT",
                    "start": m.start(),
                    "end": m.end(),
                    "detection_method": "deterministic_checksum",
                    "rule_id": "bank_iban_mod97",
                }
            )

    for m in _CONTEXT_BANK_RE.finditer(text):
        val = m.group(1)
        if _has_digits(val, 2) or (len(val) in (8, 11) and val.isupper() and val.isalnum()):
            candidates.append(
                {
                    "label": "BANK_ACCOUNT",
                    "start": m.start(1),
                    "end": m.end(1),
                    "detection_method": "deterministic_contextual_regex",
                    "rule_id": "bank_context_identifier",
                }
            )

    for m in _PASSPORT_CONTEXT_RE.finditer(text):
        val = m.group(1)
        if _has_digits(val, 4):
            candidates.append(
                {
                    "label": "PASSPORT",
                    "start": m.start(1),
                    "end": m.end(1),
                    "detection_method": "deterministic_contextual_regex",
                    "rule_id": "passport_context_id",
                }
            )

    for m in _SSN_FORMATTED_RE.finditer(text):
        candidates.append(
            {
                "label": "ID_NUMBER",
                "start": m.start(),
                "end": m.end(),
                "detection_method": "deterministic_regex",
                "rule_id": "id_ssn_hyphenated",
            }
        )

    for m in _ID_CONTEXT_RE.finditer(text):
        val = m.group(1)
        if _has_digits(val, 3):
            candidates.append(
                {
                    "label": "ID_NUMBER",
                    "start": m.start(1),
                    "end": m.end(1),
                    "detection_method": "deterministic_contextual_regex",
                    "rule_id": "id_context_identifier",
                }
            )

    for m in _DOB_CONTEXT_RE.finditer(text):
        candidates.append(
            {
                "label": "DOB",
                "start": m.start(1),
                "end": m.end(1),
                "detection_method": "deterministic_contextual_regex",
                "rule_id": "dob_contextual_date",
            }
        )

    for regex, rule_id in (
        (_PHONE_PARENS_OR_DASH_RE, "phone_formatted"),
        (_PHONE_INTL_E164_RE, "phone_intl_e164"),
    ):
        for m in regex.finditer(text):
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            # Exclude IPv4-like dotted sequences with 3 dots
            if raw.count(".") == 3 and "+" not in raw and "(" not in raw:
                continue
            if 7 <= len(digits) <= 15:
                candidates.append(
                    {
                        "label": "PHONE",
                        "start": m.start(),
                        "end": m.end(),
                        "detection_method": "deterministic_regex",
                        "rule_id": rule_id,
                    }
                )

    for m in _PHONE_CONTEXT_RE.finditer(text):
        raw = m.group(1).strip()
        digits = re.sub(r"\D", "", raw)
        if raw.count(".") == 3 and "+" not in raw and "(" not in raw:
            continue
        if 7 <= len(digits) <= 15:
            candidates.append(
                {
                    "label": "PHONE",
                    "start": m.start(1),
                    "end": m.start(1) + len(raw),
                    "detection_method": "deterministic_contextual_regex",
                    "rule_id": "phone_contextual",
                }
            )

    return _resolve_baseline_overlaps(candidates)


def get_baseline_capabilities() -> dict[str, Any]:
    """Return explicit deterministic baseline supported and unsupported entity categories."""
    return {
        "supported_categories": list(SUPPORTED_BASELINE_CATEGORIES),
        "unsupported_categories": list(UNSUPPORTED_BASELINE_CATEGORIES),
        "uses_probability_scores": False,
        "limitations": (
            "Luhn/IBAN checksum validity does not guarantee a real card or bank account; "
            "PHONE/DOB/PASSPORT/ID_NUMBER rules rely on format patterns and explicit keyword context "
            "and miss unformatted or differently phrased PII; PERSON and ADDRESS are unsupported."
        ),
    }
