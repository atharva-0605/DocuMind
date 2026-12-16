"""Selective hybrid PII detection, Indian PII support, and essential post-processing.

Combines the verified DistilBERT token classifier with checksum/format-validated
deterministic rules, Aadhaar/PAN/UPI detection, and lightweight boundary/fragment
post-processing while preserving the canonical 9-entity / 19-BIO schema and
providing direct fallback to pure neural inference.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from ml.pii import baseline as base
from ml.pii.config import DEFAULT_PII_MAX_SEQ_LENGTH, DEFAULT_PII_STRIDE_TOKENS
from ml.pii.contextual import (
    apply_conservative_person_fp_filter,
    detect_contextual_field_entities,
    find_unresolved_sensitive_field_labels,
)
from ml.pii.error_analysis import _recompute_win_tokens_with_confidence
from ml.pii.schema import BIO_LABELS, PII_ENTITY_TYPES
from ml.pii.tokenization import tokenize_document_windows

CANONICAL_SET: frozenset[str] = frozenset(PII_ENTITY_TYPES)

# ISO/IEC 7064 Verhoeff tables for 12-digit Indian Aadhaar validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9+])(?<!\d[\s-])(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?![A-Za-z0-9]|[\s-]\d)"
)
_AADHAAR_CONTEXT_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uidai|uid\s*(?:no\.?|number|#)?|ekyc|e-kyc)\b",
    re.IGNORECASE,
)
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")
_PAN_STRICT_4TH = frozenset("ABCFGHLJPT")
_PAN_CONTEXT_RE = re.compile(
    r"\b(?:pan\b|pan\s*(?:card|no\.?|number|#)|permanent\s+account\s+number|income\s+tax)\b",
    re.IGNORECASE,
)

# UPI Virtual Payment Address (username@psp_handle, strictly NO TLD dot after @)
_UPI_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"([A-Za-z0-9][A-Za-z0-9._-]{1,63}@[A-Za-z][A-Za-z0-9]{1,31})"
    r"(?![A-Za-z0-9-]|\.[A-Za-z0-9])"
)
_KNOWN_UPI_HANDLES: frozenset[str] = frozenset(
    {
        "upi", "okicici", "okhdfcbank", "oksbi", "okaxis", "ybl", "ibl", "axl",
        "paytm", "apl", "fbl", "icici", "sbi", "hdfcbank", "axisbank", "kotak",
        "indus", "barodampay", "pnb", "cnrb", "jio", "airtel", "ikwik", "abfspay",
        "waicici", "wahdfcbank", "wasbi", "waaxis", "idfcbank", "rbl", "yesbank",
        "unionbank", "federal", "pingpay", "mahb", "boi", "hsbc",
    }
)
_UPI_CONTEXT_RE = re.compile(
    r"\b(?:upi|vpa|virtual\s+payment\s+address|bhim|gpay|google\s*pay|phonepe|paytm)\b",
    re.IGNORECASE,
)

# Exclusions & refinements for reducing baseline false positives
_NON_EMAIL_FILE_TLDS: frozenset[str] = frozenset(
    {"png", "jpg", "jpeg", "gif", "svg", "webp", "css", "js", "ts", "py", "json", "xml", "html", "pdf", "csv", "txt", "zip", "exe", "bin"}
)
_COMMERCIAL_REF_LEFT_RE = re.compile(
    r"(?:invoice|inv|order|po|purchase\s+order|transaction|txn|receipt|ref(?:erence)?|tracking|ticket|shipment|batch|sku|part|model|serial)"
    r"[\s.:#-]{0,8}$",
    re.IGNORECASE,
)
_PASSPORT_LEFT_RE = re.compile(
    r"(?:passport(?:\s+(?:no\.?|number|num|id|#))?|travel\s+doc(?:ument)?)[\s:=#-]{0,12}$",
    re.IGNORECASE,
)
_BANK_OR_CARD_LEFT_RE = re.compile(
    r"(?:account|acct|iban|routing|aba|swift|bic|card|visa|mastercard|credit|debit)[\s:=#-]{0,10}$",
    re.IGNORECASE,
)
_PERSON_GAP_RE = re.compile(r"^(?:\s{1,2}|\s*-\s*|\.\s{1,2})$")
_ADDRESS_GAP_RE = re.compile(r"^(?:[ ]{1,2}|\s*,\s{0,2})$")
_EMAIL_CONTIGUOUS_RE = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~@-]+")

# Precedence weights used strictly during overlap resolution (never drops unique entities).
_METHOD_RANK: dict[str, int] = {
    "credit_card_iin_luhn": 95,
    "bank_iban_mod97": 94,
    "indian_aadhaar_verhoeff": 93,
    "indian_pan_regex": 90,
    "contextual_aadhaar_unverified": 89,
    "email_rfc_selective": 88,
    "id_ssn_hyphenated": 86,
    "passport_context_disambiguated": 84,
    "contextual_person_field": 82,
    "contextual_id_field": 82,
    "neural_distilbert": 75,
    "bank_context_strict": 70,
    "phone_formatted": 68,
    "phone_intl_e164": 68,
    "passport_context_id": 65,
    "phone_contextual": 62,
    "id_context_identifier": 60,
    "dob_contextual_date": 60,
}


@dataclass(frozen=True)
class HybridPIIConfig:
    """Configuration toggles for selective hybrid rules and essential post-processing.

    Defaults reflect the empirically retained Phase 2.5.2 configuration; rules that
    degraded validation precision/F1 in ablation (unconstrained email regex, person/
    address merging, punctuation trimming, contextual bank/phone/id regexes) stay off
    by default unless explicitly opted in.
    """

    enable_selective_email: bool = False
    enable_email_boundary_repair: bool = True
    enable_credit_card_luhn: bool = True
    enable_iban_mod97: bool = True
    enable_strict_contextual_bank: bool = False
    enable_conservative_phone: bool = False
    enable_ssn_and_strict_id: bool = False
    enable_passport_disambiguation: bool = True
    enable_indian_pii: bool = True
    enable_person_fragment_merge: bool = False
    enable_address_fragment_merge: bool = False
    enable_punctuation_trim: bool = False
    enable_commercial_ref_suppression: bool = True
    review_conf_threshold: float = 0.70
    # Opt-in Phase 2.8 document-aware contextual rules (default False preserves frozen hybrid_default)
    enable_contextual_field_rules: bool = False
    enable_conservative_fp_suppression: bool = False

    @classmethod
    def document_aware(cls) -> "HybridPIIConfig":
        """Return document-aware configuration built cleanly atop frozen hybrid_default."""
        return cls(
            enable_contextual_field_rules=True,
            enable_conservative_fp_suppression=True,
        )


DOCUMENT_AWARE_PII_CONFIG: HybridPIIConfig = HybridPIIConfig.document_aware()


def verhoeff_is_valid(digits: str) -> bool:
    """Validate 12-digit Indian Aadhaar number using ISO Verhoeff checksum."""
    if not digits.isascii() or not digits.isdigit() or len(digits) != 12:
        return False
    if digits[0] in ("0", "1") or len(set(digits)) <= 1:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return c == 0


def detect_aadhaar_spans(text: str) -> list[dict[str, Any]]:
    """Detect Indian Aadhaar numbers (ID_NUMBER/AADHAAR) with Verhoeff + context guards."""
    spans: list[dict[str, Any]] = []
    for m in _AADHAAR_RE.finditer(text):
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if not verhoeff_is_valid(digits):
            continue
        left = text[max(0, m.start() - 48) : m.start()]
        right = text[m.end() : min(len(text), m.end() + 32)]
        has_sep = (" " in raw) or ("-" in raw)
        has_ctx = bool(_AADHAAR_CONTEXT_RE.search(left + " " + right))
        if _COMMERCIAL_REF_LEFT_RE.search(left[-28:]):
            continue
        if not (has_sep or has_ctx):
            continue
        spans.append(
            {
                "label": "ID_NUMBER",
                "subtype": "AADHAAR",
                "start": m.start(),
                "end": m.end(),
                "detection_method": "indian_aadhaar_verhoeff",
                "confidence": 0.96 if has_ctx else 0.90,
                "review_required": not has_ctx,
            }
        )
    return spans


def detect_pan_spans(text: str) -> list[dict[str, Any]]:
    """Detect Indian PAN identifiers (ID_NUMBER/PAN) using strict holder-type + context rules."""
    spans: list[dict[str, Any]] = []
    for m in _PAN_RE.finditer(text):
        raw = m.group(0)
        left = text[max(0, m.start() - 48) : m.start()]
        right = text[m.end() : min(len(text), m.end() + 24)]
        if _COMMERCIAL_REF_LEFT_RE.search(left[-28:]):
            continue
        has_ctx = bool(_PAN_CONTEXT_RE.search(left + " " + right))
        valid_4th = raw[3] in _PAN_STRICT_4TH
        if not (valid_4th or has_ctx):
            continue
        spans.append(
            {
                "label": "ID_NUMBER",
                "subtype": "PAN",
                "start": m.start(),
                "end": m.end(),
                "detection_method": "indian_pan_regex",
                "confidence": 0.95 if has_ctx else 0.86,
                "review_required": not has_ctx,
            }
        )
    return spans


def detect_upi_spans(text: str) -> list[dict[str, Any]]:
    """Detect Indian UPI Virtual Payment Addresses cleanly separated from EMAIL."""
    spans: list[dict[str, Any]] = []
    for m in _UPI_RE.finditer(text):
        val = m.group(1)
        local, handle = val.split("@", 1)
        if not local or len(handle) < 2:
            continue
        left = text[max(0, m.start(1) - 48) : m.start(1)]
        right = text[m.end(1) : min(len(text), m.end(1) + 32)]
        h_lower = handle.lower()
        known_psp = h_lower in _KNOWN_UPI_HANDLES
        has_ctx = bool(_UPI_CONTEXT_RE.search(left + " " + right))
        if not (known_psp or has_ctx):
            continue
        spans.append(
            {
                "label": "UPI_ID",
                "subtype": "UPI_ID",
                "start": m.start(1),
                "end": m.end(1),
                "detection_method": "deterministic_upi",
                "confidence": 0.96 if (known_psp and has_ctx) else (0.92 if known_psp else 0.85),
                "review_required": not known_psp,
            }
        )
    return spans


def _is_plausible_email(raw: str) -> bool:
    if "@" not in raw or len(raw) > 120:
        return False
    local, domain = raw.split("@", 1)
    if not local or not domain or "." not in domain or ".." in raw:
        return False
    if local.startswith(".") or local.endswith(".") or domain.startswith(".") or domain.endswith("."):
        return False
    tld = domain.rsplit(".", 1)[-1].lower()
    if len(tld) < 2 or not tld.isalpha() or tld in _NON_EMAIL_FILE_TLDS:
        return False
    return True


def detect_selective_deterministic_pii(
    text: str,
    *,
    config: HybridPIIConfig,
    upi_spans: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Run precision-gated deterministic rules derived from baseline.py without bulk FP bloat."""
    if not text:
        return []
    candidates: list[dict[str, Any]] = []

    if config.enable_selective_email:
        for m in base._EMAIL_RE.finditer(text):
            raw = m.group(0)
            if not _is_plausible_email(raw):
                continue
            if any(max(m.start(), u["start"]) < min(m.end(), u["end"]) for u in upi_spans):
                continue
            candidates.append(
                {
                    "label": "EMAIL",
                    "start": m.start(),
                    "end": m.end(),
                    "detection_method": "email_rfc_selective",
                    "confidence": 0.92,
                    "review_required": False,
                }
            )

    if config.enable_credit_card_luhn:
        for m in base._CREDIT_CARD_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if base._matches_iin_prefix(digits) and base.luhn_is_valid(digits):
                candidates.append(
                    {
                        "label": "CREDIT_CARD",
                        "start": m.start(),
                        "end": m.end(),
                        "detection_method": "credit_card_iin_luhn",
                        "confidence": 0.97,
                        "review_required": False,
                    }
                )

    if config.enable_iban_mod97:
        for m in base._IBAN_RE.finditer(text):
            raw = m.group(0)
            if raw.isascii() and base.iban_is_valid(raw):
                candidates.append(
                    {
                        "label": "BANK_ACCOUNT",
                        "start": m.start(),
                        "end": m.end(),
                        "detection_method": "bank_iban_mod97",
                        "confidence": 0.97,
                        "review_required": False,
                    }
                )

    if config.enable_strict_contextual_bank:
        for m in base._CONTEXT_BANK_RE.finditer(text):
            val = m.group(1)
            digits = re.sub(r"\D", "", val)
            left = text[max(0, m.start(1) - 28) : m.start(1)]
            if _COMMERCIAL_REF_LEFT_RE.search(left):
                continue
            is_swift_token = len(val) in (8, 11) and val.isupper() and val.isalnum() and bool(
                re.search(r"\b(?:swift|bic)\b", left, re.IGNORECASE)
            )
            if len(digits) >= 6 or is_swift_token:
                candidates.append(
                    {
                        "label": "BANK_ACCOUNT",
                        "start": m.start(1),
                        "end": m.end(1),
                        "detection_method": "bank_context_strict",
                        "confidence": 0.80,
                        "review_required": True,
                    }
                )

    if config.enable_passport_disambiguation:
        for m in base._PASSPORT_CONTEXT_RE.finditer(text):
            val = m.group(1)
            if base._has_digits(val, 4) and len(val) >= 6:
                candidates.append(
                    {
                        "label": "PASSPORT",
                        "start": m.start(1),
                        "end": m.end(1),
                        "detection_method": "passport_context_id",
                        "confidence": 0.86,
                        "review_required": True,
                    }
                )

    if config.enable_ssn_and_strict_id:
        for m in base._SSN_FORMATTED_RE.finditer(text):
            candidates.append(
                {
                    "label": "ID_NUMBER",
                    "start": m.start(),
                    "end": m.end(),
                    "detection_method": "id_ssn_hyphenated",
                    "confidence": 0.95,
                    "review_required": False,
                }
            )
        for m in base._ID_CONTEXT_RE.finditer(text):
            val = m.group(1)
            left = text[max(0, m.start(1) - 28) : m.start(1)]
            if _COMMERCIAL_REF_LEFT_RE.search(left):
                continue
            if base._has_digits(val, 4):
                candidates.append(
                    {
                        "label": "ID_NUMBER",
                        "start": m.start(1),
                        "end": m.end(1),
                        "detection_method": "id_context_identifier",
                        "confidence": 0.82,
                        "review_required": True,
                    }
                )

    if config.enable_indian_pii:
        candidates.extend(detect_aadhaar_spans(text))
        candidates.extend(detect_pan_spans(text))

    if config.enable_conservative_phone:
        for regex, rule_id in (
            (base._PHONE_PARENS_OR_DASH_RE, "phone_formatted"),
            (base._PHONE_INTL_E164_RE, "phone_intl_e164"),
        ):
            for m in regex.finditer(text):
                raw = m.group(0)
                digits = re.sub(r"\D", "", raw)
                if raw.count(".") == 3 and "+" not in raw and "(" not in raw:
                    continue
                left = text[max(0, m.start() - 28) : m.start()]
                if _COMMERCIAL_REF_LEFT_RE.search(left):
                    continue
                if 7 <= len(digits) <= 15:
                    candidates.append(
                        {
                            "label": "PHONE",
                            "start": m.start(),
                            "end": m.end(),
                            "detection_method": rule_id,
                            "confidence": 0.86,
                            "review_required": False,
                        }
                    )
        for m in base._PHONE_CONTEXT_RE.finditer(text):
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
                        "detection_method": "phone_contextual",
                        "confidence": 0.80,
                        "review_required": True,
                    }
                )

    return candidates


def _trim_span_punctuation(text: str, span: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(span)
    st, en = int(out["start"]), int(out["end"])
    lbl = str(out["label"])
    sub = text[st:en]

    # Trim leading stray punctuation (preserve '(' if phone starts like '(555)...')
    while st < en:
        ch = text[st]
        if ch.isspace() or ch in ",;:!?\"'":
            st += 1
        elif ch == "(" and lbl == "PHONE" and ")" in text[st:en]:
            break
        elif ch in "([{":
            st += 1
        else:
            break

    # Trim trailing stray punctuation (preserve '.' after single-letter middle initial in PERSON, or ')' matching '(')
    while st < en:
        ch = text[en - 1]
        if ch.isspace() or ch in ",;:!?\"'":
            en -= 1
        elif ch in ")]}" and text[st:en].count(ch) > text[st:en].count({")": "(", "]": "[", "}": "{"}.get(ch, "(")):
            en -= 1
        elif ch == "." and lbl != "ADDRESS":
            # Keep single initial dot e.g. 'John A.' in PERSON, strip sentence-ending period otherwise
            if lbl == "PERSON" and en - st >= 2 and text[en - 2].isalpha() and (en - st == 2 or text[en - 3].isspace()):
                break
            en -= 1
        else:
            break

    out["start"], out["end"] = st, en
    return out


_ADDRESS_FIELD_LABEL_STOP_RE = re.compile(
    r"(?:"
    r"(?:\n|\|)\s*(?:[A-Za-z][A-Za-z0-9 ./'-]{1,28}\s*[:=]|"
    r"(?:phone|mobile|tel(?:ephone)?|contact|email|e-mail|pan|aadhaar|aadhar|uid|passport|dob|date|status|pin(?:\s*code)?)\b)"
    r"|"
    r"(?:^|\s|[|,;/])\s*(?:e-?mail|phone|mobile|tel(?:ephone)?|contact(?:\s+no\.?)?|pan(?:\s+no\.?)?|aadhaar(?:\s+no\.?)?|aadhar|uidai|dob|date\s+of\s+birth|passport(?:\s+no\.?)?|student[\s-]*id|employee[\s-]*id|roll\s*no\.?|pin(?:\s*code)?|postal\s*code|invoice\s*(?:no\.?|#)|status)\s*[:=\-#]"
    r")",
    re.IGNORECASE,
)
_AADHAAR_12GROUP_RE = re.compile(r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)")


def _trim_address_field_boundary(text: str, span: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure ADDRESS spans never swallow adjacent document field labels across lines or columns."""
    out = dict(span)
    if out.get("label") != "ADDRESS":
        return out
    st, en = int(out["start"]), int(out["end"])
    sub = text[st:en]
    stop_m = _ADDRESS_FIELD_LABEL_STOP_RE.search(sub)
    if stop_m:
        en = st + stop_m.start()
        while st < en and text[en - 1] in " \t\r\n,;|/-:":
            en -= 1
    else:
        while st < en and text[en - 1] in "\r\n|":
            en -= 1
    out["start"], out["end"] = st, en
    return out


def _repair_email_span(text: str, span: Mapping[str, Any], upi_spans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = dict(span)
    if out["label"] != "EMAIL":
        return out
    st, en = int(out["start"]), int(out["end"])
    # Expand across contiguous email characters if prediction truncated username/domain
    for m in _EMAIL_CONTIGUOUS_RE.finditer(text, max(0, st - 64), min(len(text), en + 64)):
        if m.start() <= st and m.end() >= en:
            cand = m.group(0).rstrip(".,;:!?)]}'\"")
            cand_end = m.start() + len(cand)
            if _is_plausible_email(cand) and not any(
                max(m.start(), u["start"]) < min(cand_end, u["end"]) for u in upi_spans
            ):
                out["start"] = m.start()
                out["end"] = cand_end
            break
    return out


def _merge_adjacent_same_label_spans(
    text: str,
    spans: Sequence[Mapping[str, Any]],
    *,
    merge_person: bool,
    merge_address: bool,
) -> list[dict[str, Any]]:
    ordered = sorted((dict(s) for s in spans), key=lambda x: (x["start"], x["end"]))
    if not ordered:
        return []
    merged: list[dict[str, Any]] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if prev["label"] != cur["label"]:
            merged.append(cur)
            continue
        lbl = prev["label"]
        gap = text[prev["end"] : cur["start"]]
        should_merge = False
        if cur["start"] >= prev["end"]:
            if lbl == "PERSON" and merge_person and _PERSON_GAP_RE.match(gap):
                # Do not merge two separate capitalized people if previous ended with full multi-char word + period
                prev_txt = text[prev["start"] : prev["end"]]
                if not (len(prev_txt) > 3 and prev_txt.endswith(".")):
                    should_merge = True
            elif lbl == "ADDRESS" and merge_address and _ADDRESS_GAP_RE.match(gap):
                should_merge = True
            elif lbl == "EMAIL" and gap == "" and "@" in text[prev["start"] : cur["end"]]:
                should_merge = True
        if should_merge:
            prev["end"] = max(prev["end"], cur["end"])
            p_conf = float(prev.get("confidence", 0.75))
            c_conf = float(cur.get("confidence", 0.75))
            prev["confidence"] = round(min(p_conf, c_conf), 6)
            prev["review_required"] = bool(prev.get("review_required") or cur.get("review_required"))
        else:
            merged.append(cur)
    return merged


def _resolve_canonical_overlaps(
    spans: Sequence[Mapping[str, Any]],
    upi_spans: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    # First exclude exact/overlapping EMAIL or BANK_ACCOUNT candidates hitting an explicit UPI VPA
    filtered: list[dict[str, Any]] = []
    for sp in spans:
        if sp["label"] in ("EMAIL", "BANK_ACCOUNT") and any(
            max(sp["start"], u["start"]) < min(sp["end"], u["end"]) for u in upi_spans
        ):
            continue
        filtered.append(dict(sp))

    def _priority(sp: Mapping[str, Any]) -> tuple[int, float, int]:
        method = str(sp.get("detection_method", "neural_distilbert"))
        rank = _METHOD_RANK.get(method, 70)
        conf = float(sp.get("confidence", 0.75))
        length = int(sp["end"]) - int(sp["start"])
        return (rank, conf, length)

    chosen: list[dict[str, Any]] = []
    for cand in sorted(filtered, key=_priority, reverse=True):
        c_st, c_en = int(cand["start"]), int(cand["end"])
        if c_st >= c_en:
            continue
        exact_dup = any(x["start"] == c_st and x["end"] == c_en and x["label"] == cand["label"] for x in chosen)
        if exact_dup:
            continue
        if any(max(c_st, x["start"]) < min(c_en, x["end"]) for x in chosen):
            continue
        chosen.append(cand)
    chosen.sort(key=lambda x: (x["start"], x["end"], x["label"]))
    return chosen


def postprocess_pii_spans(
    text: str,
    neural_spans: Sequence[Mapping[str, Any]],
    deterministic_spans: Sequence[Mapping[str, Any]],
    *,
    upi_spans: Sequence[Mapping[str, Any]] = (),
    config: HybridPIIConfig | None = None,
) -> list[dict[str, Any]]:
    """Apply context disambiguation, fragment merging, boundary cleanup, and overlap resolution."""
    cfg = config or HybridPIIConfig()
    working: list[dict[str, Any]] = []

    for sp in neural_spans:
        item = dict(sp)
        st, en, lbl = int(item["start"]), int(item["end"]), str(item["label"])
        if st >= en or lbl not in CANONICAL_SET:
            continue
        conf = float(item.get("mean_conf", item.get("confidence", 0.75)))
        item["confidence"] = round(conf, 6)
        item["detection_method"] = str(item.get("detection_method", "neural_distilbert"))
        item["review_required"] = conf < cfg.review_conf_threshold

        left_ctx = text[max(0, st - 28) : st]
        # Disambiguate generic numeric/financial neural predictions immediately preceded by 'passport'
        if cfg.enable_passport_disambiguation and lbl in ("ID_NUMBER", "BANK_ACCOUNT", "CREDIT_CARD"):
            if _PASSPORT_LEFT_RE.search(left_ctx) and not _BANK_OR_CARD_LEFT_RE.search(left_ctx):
                item["label"] = "PASSPORT"
                item["detection_method"] = "passport_context_disambiguated"
                item["review_required"] = True

        # Suppress unverified neural ID_NUMBER / BANK_ACCOUNT when directly labeled as invoice/order/ref
        if cfg.enable_commercial_ref_suppression and item["label"] in ("ID_NUMBER", "BANK_ACCOUNT"):
            if _COMMERCIAL_REF_LEFT_RE.search(left_ctx):
                sub = text[st:en]
                digits = re.sub(r"\D", "", sub)
                protected = bool(base._SSN_FORMATTED_RE.fullmatch(sub.strip()) or verhoeff_is_valid(digits) or (sub.isascii() and base.iban_is_valid(sub)))
                if not protected:
                    continue

        # Never classify a 12-digit (or partial fragment) Aadhaar-context number as CREDIT_CARD
        if item["label"] == "CREDIT_CARD" and item["detection_method"] == "neural_distilbert":
            sub_digits = re.sub(r"\D", "", text[st:en])
            if len(sub_digits) < 13 and not base.luhn_is_valid(sub_digits):
                wider_left = text[max(0, st - 48) : st]
                if _AADHAAR_CONTEXT_RE.search(wider_left):
                    for am in _AADHAAR_12GROUP_RE.finditer(text, max(0, st - 20), min(len(text), en + 20)):
                        if max(am.start(), st) < min(am.end(), en):
                            item["start"] = am.start()
                            item["end"] = am.end()
                            st, en = item["start"], item["end"]
                            break
                    a_digits = re.sub(r"\D", "", text[st:en])
                    if verhoeff_is_valid(a_digits):
                        item["label"] = "ID_NUMBER"
                        item["subtype"] = "AADHAAR"
                        item["detection_method"] = "indian_aadhaar_verhoeff"
                    else:
                        item["label"] = "ID_NUMBER"
                        item["subtype"] = None
                        item["detection_method"] = "contextual_aadhaar_unverified"
                        item["review_required"] = True

        if cfg.enable_punctuation_trim:
            item = _trim_span_punctuation(text, item)
        if item["label"] == "ADDRESS":
            item = _trim_address_field_boundary(text, item)
        if cfg.enable_email_boundary_repair and item["label"] == "EMAIL":
            item = _repair_email_span(text, item, upi_spans)
        if item["start"] < item["end"]:
            working.append(item)

    working = _merge_adjacent_same_label_spans(
        text,
        working,
        merge_person=cfg.enable_person_fragment_merge,
        merge_address=cfg.enable_address_fragment_merge,
    )
    working = [_trim_address_field_boundary(text, sp) if sp.get("label") == "ADDRESS" else sp for sp in working]
    working = [sp for sp in working if sp["start"] < sp["end"]]

    for dsp in deterministic_spans:
        item = dict(dsp)
        if cfg.enable_punctuation_trim:
            item = _trim_span_punctuation(text, item)
        if item["start"] < item["end"]:
            item.setdefault("review_required", False)
            working.append(item)

    return _resolve_canonical_overlaps(working, upi_spans)


def predict_pii_neural(
    text: str,
    *,
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> list[dict[str, Any]]:
    """Run original DistilBERT FP32 window aggregation and BIO decoding untouched (fallback path)."""
    if not text or not text.strip():
        return []
    tok_res = tokenize_document_windows(text, tokenizer, max_length=max_length, stride=stride)
    windows = tok_res["windows"]
    max_seq = max(w["sequence_length"] for w in windows)
    batch_ids = torch.zeros((len(windows), max_seq), dtype=torch.long)
    batch_attn = torch.zeros((len(windows), max_seq), dtype=torch.long)
    for i, w in enumerate(windows):
        sl = w["sequence_length"]
        batch_ids[i, :sl] = torch.tensor(w["input_ids"], dtype=torch.long)
        batch_attn[i, :sl] = torch.tensor(w["attention_mask"], dtype=torch.long)

    with torch.inference_mode():
        logits = model(input_ids=batch_ids, attention_mask=batch_attn).logits
        probs = torch.softmax(logits, dim=-1)
        pred_ids = logits.argmax(dim=-1)
        pred_probs = probs.gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
        o_probs = probs[:, :, 0]

    win_preds = []
    for i, w in enumerate(windows):
        sl = w["sequence_length"]
        win_preds.append(
            {
                "window_index": w["window_index"],
                "num_windows": w["num_windows"],
                "content_start_token": w["content_start_token"],
                "content_end_token": w["content_end_token"],
                "doc_token_indices": w["doc_token_indices"][:sl],
                "token_char_starts": [off[0] for off in w["offsets"][:sl]],
                "token_char_ends": [off[1] for off in w["offsets"][:sl]],
                "pred_label_ids": pred_ids[i, :sl].tolist(),
                "pred_probs": pred_probs[i, :sl].tolist(),
                "o_probs": o_probs[i, :sl].tolist(),
            }
        )
    spans, _ = _recompute_win_tokens_with_confidence(win_preds)
    for sp in spans:
        sp["detection_method"] = "neural_distilbert"
        sp["confidence"] = sp.get("mean_conf", 1.0)
        sp["review_required"] = float(sp["confidence"]) < 0.70
    return spans


def predict_pii_hybrid(
    text: str,
    *,
    model: torch.nn.Module | None = None,
    tokenizer: Tokenizer | None = None,
    precomputed_neural_spans: Sequence[Mapping[str, Any]] | None = None,
    config: HybridPIIConfig | None = None,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> dict[str, Any]:
    """Run hybrid DistilBERT + selective deterministic + Indian PII + post-processing pipeline."""
    cfg = config or HybridPIIConfig()
    t0 = time.perf_counter()
    if not text or not text.strip():
        return {"entities": [], "supplemental_entities": [], "latency_ms": 0.0}

    if precomputed_neural_spans is not None:
        neural_spans = list(precomputed_neural_spans)
    elif model is not None and tokenizer is not None:
        neural_spans = predict_pii_neural(
            text, model=model, tokenizer=tokenizer, max_length=max_length, stride=stride
        )
    else:
        raise ValueError("Either precomputed_neural_spans or (model, tokenizer) must be provided.")

    t_det0 = time.perf_counter()
    upi_spans = detect_upi_spans(text) if cfg.enable_indian_pii else []
    det_spans = detect_selective_deterministic_pii(text, config=cfg, upi_spans=upi_spans)

    review_notes: list[str] = []
    if cfg.enable_contextual_field_rules:
        contextual_spans = detect_contextual_field_entities(text)
        # Check for label conflicts between neural predictions and explicit field-label rules
        for csp in contextual_spans:
            c_st, c_en, c_lbl = int(csp["start"]), int(csp["end"]), str(csp["label"])
            for nsp in neural_spans:
                if str(nsp.get("label")) != c_lbl and max(c_st, int(nsp["start"])) < min(c_en, int(nsp["end"])):
                    csp["review_required"] = True
                    if "contextual_neural_conflict" not in review_notes:
                        review_notes.append("contextual_neural_conflict")
        det_spans.extend(contextual_spans)
    else:
        contextual_spans = []

    eff_neural = neural_spans
    if cfg.enable_conservative_fp_suppression:
        eff_neural, fp_notes = apply_conservative_person_fp_filter(text, neural_spans, contextual_spans)
        for note in fp_notes:
            if note == "ambiguous_person_near_fee_context_retained" and note not in review_notes:
                review_notes.append(note)

    canonical_entities = postprocess_pii_spans(
        text, eff_neural, det_spans, upi_spans=upi_spans, config=cfg
    )

    unresolved_labels: list[str] = []
    if cfg.enable_contextual_field_rules:
        unresolved_labels = find_unresolved_sensitive_field_labels(
            text, list(canonical_entities) + list(upi_spans)
        )
        if unresolved_labels and "unresolved_sensitive_field_label" not in review_notes:
            review_notes.append("unresolved_sensitive_field_label")

    det_ms = round((time.perf_counter() - t_det0) * 1000.0, 3)

    result: dict[str, Any] = {
        "entities": canonical_entities,
        "supplemental_entities": upi_spans,
        "postprocess_and_rules_ms": det_ms,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if cfg.enable_contextual_field_rules or cfg.enable_conservative_fp_suppression:
        result["review_notes"] = review_notes
        result["unresolved_field_labels"] = unresolved_labels
    return result
