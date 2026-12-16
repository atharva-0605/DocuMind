"""Document-aware contextual PII field rules, false-positive suppression, and review-safety checks.

Kept strictly opt-in behind HybridPIIConfig.document_aware() so the frozen Phase 2.5
hybrid_default configuration and its 81.25% benchmark remain completely unchanged.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

# Stop boundary markers inside bounded multi-column / line-based field extraction
_FIELD_STOP_LABELS_RE = re.compile(
    r"(?:"
    r"student[\s-]*id|student\s*code|enrol?lment\s*(?:no\.?|number|id|#)|"
    r"reg(?:istration|n)?\.?\s*(?:no\.?|number|id|#)|roll\s*(?:no\.?|number|id|#)|"
    r"employee[\s-]*id|emp\.?\s*(?:id|no\.?|code)|staff[\s-]*id|"
    r"date(?:\s*of\s*birth)?|dob|course|branch|program(?:me)?|acad(?:emic)?\.?\s*year|"
    r"semester|sem\b|category|mode\s+of\s+payment|payment\s+mode|bank\s+name|"
    r"amount(?:\s+in\s+words)?|total\s*(?:fees|amount|paid)?|fees?\s*(?:paid|received)|"
    r"status|receipt\s*no|ref(?:erence)?\s*no|challan\s*no|transaction|email|mobile|phone|"
    r"address|aadhaar|aadhar|pan\b|passport|signature|authorized\s+signatory"
    r")\b",
    re.IGNORECASE,
)

# Generic PERSON field labels (handle capitalization, punctuation, spacing, common OCR typos)
_PERSON_FIELD_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<label>"
    r"student(?:'s)?\s+(?:full\s+)?name|"
    r"name\s+of\s+(?:the\s+)?student|"
    r"learner(?:'s)?\s+name|"
    r"rec(?:ei|ie)ved\s+(?:from|form|fr[a-z0-9]m|frmo|fron|[a-z]{3,5}(?=\s*[:=\-]))|"
    r"recd\.?\s*(?:from|form|fr[a-z0-9]m)|"
    r"applicant(?:'s)?\s+(?:full\s+)?name|"
    r"candidate(?:'s)?\s+(?:full\s+)?name|"
    r"employee(?:'s)?\s+(?:full\s+)?name|"
    r"staff\s+name|"
    r"faculty\s+name|"
    r"customer(?:'s)?\s+(?:full\s+)?name|"
    r"client(?:'s)?\s+(?:full\s+)?name|"
    r"beneficiary\s+name|"
    r"account\s+holder(?:'s)?\s+name|"
    r"payee\s+name|"
    r"name\s+of\s+(?:the\s+)?user|"
    r"user\s*name|"
    r"operator\s+name|"
    r"cashier\s+name|"
    r"collected\s+by|"
    r"entered\s+by|"
    r"prepared\s+by|"
    r"issued\s+by|"
    r"verified\s+by|"
    r"approved\s+by"
    r")"
    r"(?P<sep>\s*[:=\-]\s*|\s+)",
    re.IGNORECASE,
)

_OPERATOR_LABEL_HINT_RE = re.compile(
    r"(?:user|operator|cashier|collected|entered|prepared|issued|verified|approved)",
    re.IGNORECASE,
)

# Generic ID_NUMBER field labels
_ID_FIELD_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<label>"
    r"student[\s-]*(?:id|code|no\.?|number)|"
    r"enrol?lment\s*(?:no\.?|number|id|#)?|"
    r"enr\.?\s*(?:no\.?|number|#)|"
    r"reg(?:istration|n)?\.?\s*(?:no\.?|number|id|#)|"
    r"roll\s*(?:no\.?|number|id|#)|"
    r"\bprn\b|"
    r"employee[\s-]*(?:id|no\.?|number|code)|"
    r"emp\.?\s*(?:id|no\.?|code|#)|"
    r"staff[\s-]*(?:id|no\.?)|"
    r"(?:applicant|candidate|customer|member|admission|application)[\s-]*(?:id|no\.?|number)"
    r")"
    r"(?P<sep>\s*[:=\-]\s*|\s+)",
    re.IGNORECASE,
)

_DATE_LIKE_RE = re.compile(
    r"^(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:19|20)\d{2}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:19|20)\d{2}-(?:\d{2}|(?:19|20)\d{2}))$"
)
_ALNUM_ID_VALUE_RE = re.compile(
    r"(?=[A-Za-z0-9/_-]*\d{2,})[A-Za-z0-9][A-Za-z0-9/_-]{3,27}"
)

_NON_PERSON_VALUE_WORDS: frozenset[str] = frozenset(
    {
        "na", "n/a", "nil", "none", "null", "unknown", "-", "--",
        "cash", "online", "upi", "bank", "cheque", "dd", "neft", "rtgs", "card",
        "paid", "unpaid", "pending", "approved", "verified", "success", "completed",
        "fee", "fees", "tuition", "development", "exam", "library", "receipt", "form",
        "total", "amount", "words", "inr", "rupees", "only", "copy", "student",
        "customer", "employee", "general", "open", "course", "college", "institute",
        "university", "engineering", "department", "page", "date", "year",
    }
)

_SCHEME_CUE_RE = re.compile(
    r"\b(?:scheme|yojana|scholarship|fellowship|grant|freeship|stipend|mahadbt|"
    r"pradhan\s+mantri|mukhyamantri|govt\.?|government|post[\s-]*matric|pre[\s-]*matric)\b",
    re.IGNORECASE,
)
_SCHEME_LEFT_ATTACHED_RE = re.compile(
    r"(?:scheme|yojana|scholarship|fellowship)[\s:-]{0,6}$",
    re.IGNORECASE,
)

_INSTITUTION_LINE_RE = re.compile(
    r"(?:\b(?:college\s+of|institute\s+of|university(?:\s+of)?|polytechnic|"
    r"school\s+of|department\s+of|vidyalaya|academy)\b|"
    r"\b(?:pvt\.?\s*ltd\.?|limited|llp|inc\.?|corp\.?|corporation)\b|"
    r"^\s*bank\s+name\s*:)",
    re.IGNORECASE,
)

_FEE_FINANCIAL_WORDS: frozenset[str] = frozenset(
    {
        "fee", "fees", "tuition", "development", "exam", "examination", "library",
        "laboratory", "lab", "hostel", "transport", "bus", "gymkhana", "caution",
        "deposit", "admission", "registration", "practical", "project", "alumni",
        "magazine", "identity", "card", "total", "grand", "subtotal", "paid",
        "received", "balance", "due", "amount", "words", "inr", "rupees", "rupee",
        "only", "copy", "original", "duplicate", "mode", "payment", "cash",
        "online", "upi", "cheque", "dd", "neft", "rtgs", "approved", "verified",
        "pending", "success", "completed", "course", "branch", "year", "semester",
        "category", "general", "open", "obc", "ebc", "sc", "st", "engineering",
        "bachelor", "master", "diploma", "college", "institute", "university",
        "department", "govt", "government", "state", "hundred", "thousand", "lakh",
        "crore", "particulars", "receipt", "challan", "voucher", "invoice", "tax",
        "discount", "waiver", "rebate", "refund", "fine", "late", "misc",
    }
)

_FEE_CONTEXT_RE = re.compile(
    r"\b(?:fee|fees|total\s+fees|fees?\s+paid|fees?\s+received|amount\s+in\s+words|"
    r"particulars|inr|rs\.?|rupees|tuition|development|scholarship|scheme|challan|receipt)\b",
    re.IGNORECASE,
)
_ACADEMIC_FEE_LINE_RE = re.compile(
    r"/\d{2,4}-\d{2}\b.*(?:\||\s)\d[\d,]*\.\d{2}\b",
    re.IGNORECASE,
)
_RECEIPT_OR_FORM_TITLE_RE = re.compile(
    r"^\s*(?:fee\s+receipt|official\s+receipt|payment\s+receipt|receipt|invoice)\b",
    re.IGNORECASE | re.MULTILINE,
)
_AADHAAR_LABEL_12_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:aadhaar|aadhar|uidai|uid\s*(?:no\.?|number|#)?|ekyc|e-kyc)"
    r"(?:\s+(?:no\.?|number|id|#))?"
    r"[\s:=#-]{0,10}"
    r"(?P<num>\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?![\dA-Za-z])",
    re.IGNORECASE,
)
_PERSON_FIELD_LABEL_STOP_WORDS: frozenset[str] = frozenset(
    {
        "aadhaar", "aadhar", "uidai", "uid", "pan", "passport", "address", "email",
        "phone", "mobile", "contact", "dob", "student", "employee", "applicant",
        "candidate", "customer", "client", "beneficiary", "account", "bank", "holder",
        "name", "number", "no", "id", "card", "details", "father", "mother", "guardian",
    }
)
_PERSON_RIGHT_FIELD_PUNCT_RE = re.compile(
    r"^\s*(?:(?:no\.?|number|id|code|card|details)\b\s*)?[:=\-#]",
    re.IGNORECASE,
)


def _segment_bounds(text: str, pos: int) -> tuple[int, int]:
    """Return [start, end) of the local visual line/column segment containing `pos`."""
    seg_start = max(text.rfind("\n", 0, pos) + 1, text.rfind("|", 0, pos) + 1)
    nl = text.find("\n", pos)
    pipe = text.find("|", pos)
    cands = [x for x in (nl, pipe) if x != -1]
    seg_end = min(cands) if cands else len(text)
    return seg_start, seg_end


def _clean_field_slice(text: str, start: int, max_end: int) -> tuple[int, int] | None:
    """Trim leading/trailing delimiters and clip before any unrelated stop field label."""
    sub = text[start:max_end]
    # Clip before 3+ horizontal spaces (multicolumn gutter if pipe wasn't inserted)
    wide = re.search(r"[ \t]{3,}|;", sub)
    if wide:
        sub = sub[: wide.start()]
    stop = _FIELD_STOP_LABELS_RE.search(sub)
    if stop:
        sub = sub[: stop.start()]

    # Trim leading whitespace/punctuation
    lead_m = re.match(r"^[\s:=,\-./]+", sub)
    l_trim = lead_m.end() if lead_m else 0
    trail_m = re.search(r"[\s:,;\-./]+$", sub)
    r_trim = trail_m.start() if trail_m else len(sub)
    if l_trim >= r_trim:
        return None
    return start + l_trim, start + r_trim


def _is_plausible_person_value(val: str, *, is_operator_cue: bool) -> bool:
    if not val or len(val) < 2 or len(val) > 64:
        return False
    if any(ch in val for ch in ("@", "/", "\\")):
        return False
    digit_count = sum(ch.isdigit() for ch in val)
    if not is_operator_cue and digit_count > 1:
        return False
    if is_operator_cue and digit_count > 4:
        return False
    words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in val.split()]
    words = [w for w in words if w]
    if not words or len(words) > 5:
        return False
    alpha_words = [w for w in words if sum(ch.isalpha() for ch in w) >= 2]
    if not alpha_words:
        return False
    lower_words = {w.lower() for w in words}
    if lower_words.issubset(_NON_PERSON_VALUE_WORDS):
        return False
    if not is_operator_cue and len(words) == 1 and len(alpha_words[0]) < 3:
        return False
    if _SCHEME_CUE_RE.search(val):
        return False
    if _INSTITUTION_LINE_RE.search(val):
        return False
    return True


def detect_contextual_field_entities(text: str) -> list[dict[str, Any]]:
    """Detect bounded PERSON and ID_NUMBER spans signaled by explicit document field labels."""
    if not text or not text.strip():
        return []

    spans: list[dict[str, Any]] = []

    # 1. Contextual PERSON labels (student name, received from/form, applicant, user/operator, etc.)
    for m in _PERSON_FIELD_LABEL_RE.finditer(text):
        label_txt = m.group("label")
        is_operator = bool(_OPERATOR_LABEL_HINT_RE.search(label_txt))
        val_start = m.end()
        _, seg_end = _segment_bounds(text, val_start)

        bounds = _clean_field_slice(text, val_start, min(seg_end, val_start + 80))
        if bounds is None:
            # Allow a single clean newline fallback ONLY if explicit ':'/'='/'-' separator was used
            # and nothing meaningful sat on the label line itself
            if any(ch in m.group("sep") for ch in (":", "=", "-")):
                nl = text.find("\n", val_start)
                if nl != -1 and not text[val_start:nl].strip():
                    next_start = nl + 1
                    _, next_seg_end = _segment_bounds(text, next_start)
                    bounds = _clean_field_slice(text, next_start, min(next_seg_end, next_start + 64))

        if bounds is None:
            continue
        st, en = bounds
        val = text[st:en]
        if not _is_plausible_person_value(val, is_operator_cue=is_operator):
            continue

        # Lower confidence / flag review slightly on ambiguous operator single-word lowercase values
        has_punct_sep = any(ch in m.group("sep") for ch in (":", "=", "-"))
        is_lower_single = len(val.split()) == 1 and val.islower()
        conf = 0.88 if (has_punct_sep and not is_lower_single) else (0.76 if is_operator else 0.82)
        spans.append(
            {
                "label": "PERSON",
                "start": st,
                "end": en,
                "detection_method": "contextual_person_field",
                "confidence": conf,
                "review_required": bool(is_lower_single or not has_punct_sep),
            }
        )

    # 2. Contextual ID_NUMBER labels (Student-ID, Enrollment No, Registration No, Roll No, Emp ID)
    for m in _ID_FIELD_LABEL_RE.finditer(text):
        val_start = m.end()
        _, seg_end = _segment_bounds(text, val_start)
        tail = text[val_start : min(seg_end, val_start + 48)]
        # Clip before stop labels
        stop = _FIELD_STOP_LABELS_RE.search(tail)
        if stop:
            tail = tail[: stop.start()]
        # Skip leading separators
        lead_m = re.match(r"^[\s:=#-]*", tail)
        off = lead_m.end() if lead_m else 0
        cand_region = tail[off:]
        id_m = _ALNUM_ID_VALUE_RE.match(cand_region)
        if not id_m:
            continue
        raw_id = id_m.group(0).strip(".,;:")
        if not raw_id or _DATE_LIKE_RE.fullmatch(raw_id):
            continue
        st = val_start + off + id_m.start()
        en = st + len(raw_id)
        spans.append(
            {
                "label": "ID_NUMBER",
                "start": st,
                "end": en,
                "detection_method": "contextual_id_field",
                "confidence": 0.90,
                "review_required": False,
            }
        )

    # 3. Unverified 12-digit Aadhaar-like numbers explicitly labeled with Aadhaar/UIDAI/UID context.
    # Preserves strict Verhoeff validation for verified AADHAAR subtype while shielding unverified
    # 12-digit inputs conservatively as review-required ID_NUMBER (never CREDIT_CARD or partial digits).
    from ml.pii.hybrid import verhoeff_is_valid

    for m in _AADHAAR_LABEL_12_RE.finditer(text):
        raw_num = m.group("num")
        digits = re.sub(r"\D", "", raw_num)
        if verhoeff_is_valid(digits):
            continue
        spans.append(
            {
                "label": "ID_NUMBER",
                "subtype": None,
                "start": m.start("num"),
                "end": m.end("num"),
                "detection_method": "contextual_aadhaar_unverified",
                "confidence": 0.65,
                "review_required": True,
            }
        )

    return spans


def apply_conservative_person_fp_filter(
    text: str,
    neural_spans: Sequence[Mapping[str, Any]],
    contextual_spans: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Suppress obvious non-person PERSON false positives while flagging ambiguous conflicts for review.

    Distinguishes government scheme names, fee line descriptions, and institutional/bank headers
    from personal names without globally suppressing capitalization or isolated keywords.
    """
    person_ctx_boxes = [(int(s["start"]), int(s["end"])) for s in contextual_spans if s["label"] == "PERSON"]
    filtered: list[dict[str, Any]] = []
    notes: list[str] = []

    for sp in neural_spans:
        item = dict(sp)
        if item.get("label") != "PERSON":
            filtered.append(item)
            continue

        st, en = int(item["start"]), int(item["end"])
        sub = text[st:en]
        # Never suppress a PERSON span supported by an explicit personal-name field label
        if any(max(st, cs) < min(en, ce) for cs, ce in person_ctx_boxes):
            filtered.append(item)
            continue

        seg_start, seg_end = _segment_bounds(text, st)
        seg_text = text[seg_start:seg_end]
        left_near = text[max(seg_start, st - 28) : st]
        right_near = text[en : min(seg_end, en + 28)]
        words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w).lower() for w in sub.split()]
        words = [w for w in words if w]

        # 1. Explicit government/scholarship scheme cue (e.g. Scheme-..., ... Yojana, ... Scholarship)
        if _SCHEME_LEFT_ATTACHED_RE.search(left_near) or _SCHEME_CUE_RE.search(sub) or _SCHEME_CUE_RE.search(right_near):
            notes.append("suppressed_scheme_or_scholarship_phrase")
            continue

        # 1b. Document field-label keyword mistakenly tagged as PERSON (e.g. 'Aadhaar Number:', 'PAN:')
        w_st = st
        while w_st > seg_start and text[w_st - 1].isalpha():
            w_st -= 1
        w_en = en
        while w_en < seg_end and text[w_en].isalpha():
            w_en += 1
        full_word_tokens = [
            re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w).lower()
            for w in text[w_st:w_en].split()
        ]
        full_word_tokens = [w for w in full_word_tokens if w]
        eff_right_near = text[w_en : min(seg_end, w_en + 28)]
        if full_word_tokens and all(w in _PERSON_FIELD_LABEL_STOP_WORDS for w in full_word_tokens) and _PERSON_RIGHT_FIELD_PUNCT_RE.match(eff_right_near):
            notes.append("suppressed_field_label_keyword")
            continue

        # 2. Institutional / organization / bank header line (e.g. ... COLLEGE OF ENGINEERING, Bank Name: ...)
        if _INSTITUTION_LINE_RE.search(seg_text):
            notes.append("suppressed_institutional_or_org_header")
            continue

        # 2b. Wrapped single-word city/campus line directly beneath an institution header line and above document title
        prev_nl_end = max(0, seg_start - 1)
        prev_seg_start, prev_seg_end = _segment_bounds(text, max(0, prev_nl_end - 1))
        prev_line_txt = text[prev_seg_start:prev_seg_end]
        next_tail = text[seg_end : min(len(text), seg_end + 80)]
        if (
            len(words) == 1
            and _INSTITUTION_LINE_RE.search(prev_line_txt)
            and _RECEIPT_OR_FORM_TITLE_RE.search(next_tail)
        ):
            notes.append("suppressed_institutional_header_location")
            continue

        # 3. Academic/fee table line-item (e.g. "<Scheme/Activity>/26-27 | 125.00") or pure fee terminology
        line_start = text.rfind("\n", 0, st) + 1
        line_end_idx = text.find("\n", en)
        full_line = text[line_start : (line_end_idx if line_end_idx != -1 else len(text))]
        if _ACADEMIC_FEE_LINE_RE.search(full_line):
            notes.append("suppressed_fee_table_line_item")
            continue

        if words and all(w in _FEE_FINANCIAL_WORDS for w in words):
            if _FEE_CONTEXT_RE.search(seg_text) or any(w in ("fees", "fee", "total", "paid", "receipt", "rupees", "inr") for w in words):
                notes.append("suppressed_fee_or_receipt_terminology")
                continue

        # 4. Ambiguous single-word or fee-adjacent span without personal label -> keep AND flag for review
        if _FEE_CONTEXT_RE.search(seg_text) and len(words) <= 2:
            item["review_required"] = True
            notes.append("ambiguous_person_near_fee_context_retained")

        filtered.append(item)

    return filtered, notes


def find_unresolved_sensitive_field_labels(
    text: str,
    resolved_spans: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Identify explicit sensitive field labels whose expected value slot has no detected entity."""
    if not text or not text.strip():
        return []

    unresolved: list[str] = []
    span_boxes = [(int(s["start"]), int(s["end"])) for s in resolved_spans]

    for regex, kind in ((_PERSON_FIELD_LABEL_RE, "PERSON"), (_ID_FIELD_LABEL_RE, "ID_NUMBER")):
        for m in regex.finditer(text):
            # Ignore past-tense institutional/legal prose like 'fees received from government'
            lbl_low = m.group("label").lower()
            left_ctx = text[max(0, m.start() - 24) : m.start()].lower()
            if lbl_low.startswith("rece") and any(w in left_ctx for w in ("fee", "fees", "amount", "scholarship", "grant")):
                continue
            val_start = m.end()
            _, seg_end = _segment_bounds(text, val_start)
            tail = text[val_start:seg_end]
            stop = _FIELD_STOP_LABELS_RE.search(tail)
            eff_end = val_start + (stop.start() if stop else len(tail))
            # Allow slight next-line check if punctuation separator & current line tail blank
            if not text[val_start:eff_end].strip() and any(ch in m.group("sep") for ch in (":", "=", "-")):
                nl = text.find("\n", val_start)
                if nl != -1:
                    _, next_seg_end = _segment_bounds(text, nl + 1)
                    eff_end = min(next_seg_end, nl + 65)
            # Only flag unresolved if there actually appears to be non-placeholder text after the label
            slot_txt = text[val_start:eff_end].strip(" :=-\t\r\n")
            if not slot_txt or slot_txt.lower() in ("na", "n/a", "nil", "none", "-"):
                continue
            covered = any(max(val_start, st) < min(eff_end, en) for st, en in span_boxes)
            if not covered:
                tag = f"unresolved_{kind.lower()}_field"
                if tag not in unresolved:
                    unresolved.append(tag)

    return unresolved
