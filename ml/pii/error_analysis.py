"""Privacy-safe Stage 2 Phase 2.5.1 validation error analysis utilities.

Strictly diagnostic: loads only the `validation` partition and frozen imported full
DistilBERT checkpoint without modifying weights, thresholds, BIO decoding, window
aggregation, preprocessing, Stage 1 state, or held-out test splits. Never persists
raw document text, raw PII values, or identifying snippets.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader, Subset

from ml.pii.baseline import (
    SUPPORTED_BASELINE_CATEGORIES,
    UNSUPPORTED_BASELINE_CATEGORIES,
    _matches_iin_prefix,
    iban_is_valid,
    luhn_is_valid,
    predict_deterministic_pii,
)
from ml.pii.config import PII_DATA_DIR, PII_MODELS_DIR
from ml.pii.dataset import PIIDynamicCollator, load_pii_window_dataset
from ml.pii.import_model import (
    EXPECTED_FULL_WEIGHTS_SHA256,
    load_verified_imported_pii_model,
    sha256_file_stream,
)
from ml.pii.losses import compute_partial_label_loss
from ml.pii.metrics import (
    _overlaps,
    _prf,
    _safe_div,
    aggregate_window_predictions_to_document,
    decode_doc_bio_tokens,
    evaluate_corpus_predictions,
)
from ml.pii.preprocess import EXPECTED_PHASE22_HASHES
from ml.pii.alignment import IGNORE_LABEL_ID
from ml.pii.schema import BIO_LABELS, ID_TO_LABEL, PII_ENTITY_TYPES, is_valid_bio_transition

DEFAULT_ANALYSIS_SUBDIR = "reports/phase_2_5_1"

# Strict allowlisted regexes for anonymized structural inspection ONLY (values never stored).
_TITLE_PREFIX_RE = re.compile(r"^\s*(?:Mr|Mrs|Ms|Miss|Dr|Prof|Rev|Sir|Hon)\.?\s+", re.IGNORECASE)
_ORG_HINT_RE = re.compile(
    r"\b(?:Inc|LLC|Ltd|Corp|Corporation|Company|Bank|Group|Associates|University|Hospital|"
    r"Department|Ministry|Clinic|Foundation|Services|Holdings|Partners|Co)\b\.?",
    re.IGNORECASE,
)
_URL_HINT_RE = re.compile(r"(?:https?://|www\.|[A-Za-z0-9-]+\.(?:com|org|net|edu|gov|io|co)/)", re.IGNORECASE)
_DATE_HINT_RE = re.compile(
    r"(?:\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|"
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}\b)",
    re.IGNORECASE,
)
_CURRENCY_OR_AMOUNT_RE = re.compile(r"(?:[$€£¥₹]|USD|EUR|GBP|INR|\d+\.\d{2}\b)")
_ID_CUE_RE = re.compile(
    r"\b(?:ssn|social\s+security|tin|ein|itin|tax\s*id|national\s*id|id\s*(?:no|num|number|#)|driver|license|dl)\b",
    re.IGNORECASE,
)
_PASSPORT_CUE_RE = re.compile(r"\b(?:passport|pp\s*no|travel\s*doc)\b", re.IGNORECASE)
_BANK_CUE_RE = re.compile(
    r"\b(?:iban|swift|bic|routing|aba|acct|account|bank|sort\s*code|bsb|bban|checking|savings)\b",
    re.IGNORECASE,
)
_CARD_CUE_RE = re.compile(r"\b(?:card|visa|mastercard|amex|credit|debit|cvv|pan)\b", re.IGNORECASE)
_EMAIL_CUE_RE = re.compile(r"\b(?:email|e-mail|mail|contact)\b", re.IGNORECASE)
_PERSON_CUE_RE = re.compile(
    r"\b(?:name|customer|patient|client|employee|applicant|signed|dear|mr|mrs|ms|dr|attn)\b",
    re.IGNORECASE,
)
_ADDRESS_CUE_RE = re.compile(
    r"\b(?:address|street|st\.|ave|avenue|road|rd\.|blvd|suite|apt|zip|postal|lane|drive|way)\b",
    re.IGNORECASE,
)

_FORBIDDEN_RAW_KEYS = frozenset(
    {
        "text",
        "raw_text",
        "span_text",
        "raw_value",
        "snippet",
        "document_text",
        "pred_text",
        "gold_text",
    }
)


def assert_privacy_safe_payload(obj: Any, path: str = "root") -> None:
    """Recursively fail if any raw text or raw PII dict keys appear in diagnostic reports."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k).lower()
            if ks in _FORBIDDEN_RAW_KEYS:
                raise ValueError(f"Privacy violation: forbidden raw key {k!r} at {path}")
            assert_privacy_safe_payload(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_privacy_safe_payload(item, f"{path}[{i}]")


def extract_span_structural_tags(
    text: str,
    start: int,
    end: int,
    label: str,
) -> dict[str, Any]:
    """Compute strictly anonymized structural/context tags without persisting raw text."""
    st = max(0, min(int(start), len(text)))
    en = max(st, min(int(end), len(text)))
    sub = text[st:en]
    ctx_left = text[max(0, st - 32) : st]
    ctx_right = text[en : min(len(text), en + 32)]
    ctx = f"{ctx_left} {ctx_right}"
    stripped = sub.strip()
    digits = re.sub(r"\D", "", sub)
    words = [w for w in re.split(r"\s+", stripped) if w]

    trailing_punct = bool(sub and sub[-1] in ".,;:!?)]}'\"")
    leading_punct = bool(sub and sub[0] in "([{'\",;:")
    has_at = "@" in sub

    cue_hits = {
        "person_cue": bool(_PERSON_CUE_RE.search(ctx)),
        "email_cue": bool(_EMAIL_CUE_RE.search(ctx)),
        "passport_cue": bool(_PASSPORT_CUE_RE.search(ctx)),
        "bank_cue": bool(_BANK_CUE_RE.search(ctx)),
        "card_cue": bool(_CARD_CUE_RE.search(ctx)),
        "id_cue": bool(_ID_CUE_RE.search(ctx)),
        "address_cue": bool(_ADDRESS_CUE_RE.search(ctx)),
    }
    any_cue = any(cue_hits.values())

    # Heuristic anonymized pattern descriptor for non-sensitive FP / structural buckets
    if has_at:
        pattern_class = "email_like_at_string"
    elif _URL_HINT_RE.search(sub):
        pattern_class = "url_or_domain"
    elif _DATE_HINT_RE.search(sub):
        pattern_class = "date_like"
    elif _CURRENCY_OR_AMOUNT_RE.search(sub):
        pattern_class = "currency_or_decimal_amount"
    elif sub and all(c.isdigit() or c in " -./#()" for c in stripped) and len(digits) >= 4:
        pattern_class = "numeric_or_code_sequence"
    elif digits and any(c.isalpha() for c in sub):
        pattern_class = "alphanumeric_token"
    elif _ORG_HINT_RE.search(sub):
        pattern_class = "organization_or_entity_name"
    elif any(c.isalpha() for c in sub):
        pattern_class = "alphabetic_phrase"
    else:
        pattern_class = "other_symbolic"

    email_local = ""
    email_domain = ""
    if has_at:
        parts = stripped.split("@", 1)
        email_local, email_domain = parts[0], parts[1]

    return {
        "char_len": en - st,
        "word_count": len(words),
        "digit_count": len(digits),
        "has_space": (" " in stripped),
        "has_hyphen": ("-" in stripped),
        "has_dot": ("." in stripped),
        "has_comma": ("," in stripped),
        "has_at": has_at,
        "email_has_valid_domain_dot": ("." in email_domain and bool(email_local) and not email_domain.endswith(".")),
        "email_unusual_local_chars": bool(re.search(r"[^A-Za-z0-9._+-]", email_local)) if email_local else False,
        "is_all_caps": (any(c.isalpha() for c in stripped) and stripped.upper() == stripped),
        "has_initials": bool(re.search(r"(?:^|\s)[A-Z]\.(?:\s|$)", stripped)),
        "has_title_prefix": bool(_TITLE_PREFIX_RE.search(sub)) or bool(_TITLE_PREFIX_RE.search(ctx_left[-12:] + " ")),
        "has_org_keyword": bool(_ORG_HINT_RE.search(sub)) or bool(_ORG_HINT_RE.search(ctx)),
        "trailing_punct": trailing_punct,
        "leading_punct": leading_punct,
        "trailing_newline": ("\n" in sub or "\r" in sub),
        "iban_valid": bool(stripped.isascii() and iban_is_valid(stripped)) if label in ("BANK_ACCOUNT", "ID_NUMBER", "PASSPORT") else False,
        "luhn_valid": bool(len(digits) >= 13 and digits.isdigit() and luhn_is_valid(digits)) if label in ("CREDIT_CARD", "BANK_ACCOUNT", "ID_NUMBER") else False,
        "iin_valid": bool(len(digits) >= 13 and digits.isdigit() and _matches_iin_prefix(digits)) if label in ("CREDIT_CARD", "BANK_ACCOUNT") else False,
        "explicit_label_cue": bool(
            (label == "PERSON" and cue_hits["person_cue"])
            or (label == "EMAIL" and cue_hits["email_cue"])
            or (label == "PASSPORT" and cue_hits["passport_cue"])
            or (label == "BANK_ACCOUNT" and cue_hits["bank_cue"])
            or (label == "CREDIT_CARD" and cue_hits["card_cue"])
            or (label == "ID_NUMBER" and cue_hits["id_cue"])
            or (label == "ADDRESS" and cue_hits["address_cue"])
            or any_cue
        ),
        "has_relevant_label_cue": bool(
            (label == "PERSON" and cue_hits["person_cue"])
            or (label == "EMAIL" and cue_hits["email_cue"])
            or (label == "PASSPORT" and cue_hits["passport_cue"])
            or (label == "BANK_ACCOUNT" and cue_hits["bank_cue"])
            or (label == "CREDIT_CARD" and cue_hits["card_cue"])
            or (label == "ID_NUMBER" and cue_hits["id_cue"])
            or (label == "ADDRESS" and cue_hits["address_cue"])
        ),
        "pattern_class": pattern_class,
        "boundary_adjacent_punct": (
            (ctx_left[-1:] in ".,;:()[]{}<>\"'/" if ctx_left else False)
            or (ctx_right[:1] in ".,;:()[]{}<>\"'/" if ctx_right else False)
        ),
    }


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score interval for binomial proportions."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def _quantile_summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "max": None,
            "buckets": {"lt_0.50": 0, "0.50_0.70": 0, "0.70_0.90": 0, "ge_0.90": 0},
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=0)), 6),
        "min": round(float(arr.min()), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "p50": round(float(np.percentile(arr, 50)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "max": round(float(arr.max()), 6),
        "buckets": {
            "lt_0.50": int(np.sum(arr < 0.50)),
            "0.50_0.70": int(np.sum((arr >= 0.50) & (arr < 0.70))),
            "0.70_0.90": int(np.sum((arr >= 0.70) & (arr < 0.90))),
            "ge_0.90": int(np.sum(arr >= 0.90)),
        },
    }


def classify_document_errors(doc_record: Mapping[str, Any]) -> dict[str, Any]:
    """Reconcile exact TP/FP/FN/unscorable spans and assign deterministic primary error categories.

    Guarantees zero double-counting: every exact FN gets one primary `fn_category` and
    every exact FP gets one primary `fp_category`, plus independent `secondary_tags`.
    """
    gold = sorted(
        [
            {**dict(s), "start": int(s["start"]), "end": int(s["end"]), "label": str(s["label"])}
            for s in doc_record.get("canonical_spans", [])
        ],
        key=lambda x: (x["start"], x["end"], x["label"]),
    )
    preds = sorted(
        [
            {**dict(s), "start": int(s["start"]), "end": int(s["end"]), "label": str(s["label"])}
            for s in doc_record.get("predicted_spans", [])
        ],
        key=lambda x: (x["start"], x["end"], x["label"]),
    )
    unsup = [
        {**dict(s), "start": int(s["start"]), "end": int(s["end"])}
        for s in doc_record.get("unsupported_spans", [])
    ]
    missing = set(str(x) for x in doc_record.get("missing_categories", []))
    is_neg = bool(doc_record.get("is_negative", len(gold) == 0))

    # 1. Exact 1-to-1 matching identical to metrics._score_bucket
    matched_gold_idx: set[int] = set()
    matched_pred_idx: set[int] = set()
    gold_by_tuple: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for gi, g in enumerate(gold):
        gold_by_tuple[(g["start"], g["end"], g["label"])].append(gi)

    tp_events: list[dict[str, Any]] = []
    unmatched_pred_indices: list[int] = []
    for pi, p in enumerate(preds):
        key = (p["start"], p["end"], p["label"])
        cands = [gi for gi in gold_by_tuple.get(key, []) if gi not in matched_gold_idx]
        if cands:
            gi = cands[0]
            matched_gold_idx.add(gi)
            matched_pred_idx.add(pi)
            tp_events.append({"gold": gold[gi], "pred": p})
        else:
            unmatched_pred_indices.append(pi)

    rem_gold_indices = [gi for gi in range(len(gold)) if gi not in matched_gold_idx]
    scorable_fp_indices: list[int] = []
    unscorable_events: list[dict[str, Any]] = []

    for pi in unmatched_pred_indices:
        p = preds[pi]
        p_st, p_en, p_lbl = p["start"], p["end"], p["label"]
        if p_lbl in missing:
            unscorable_events.append(
                {
                    "reason": "missing_category",
                    "pred": p,
                    "overlapping_unsupported_labels": [],
                }
            )
            continue
        overlaps_any_gold = any(_overlaps(p_st, p_en, g["start"], g["end"]) > 0 for g in gold)
        unsup_hits = [u for u in unsup if _overlaps(p_st, p_en, u["start"], u["end"]) > 0]
        if unsup_hits and not overlaps_any_gold:
            unscorable_events.append(
                {
                    "reason": "unsupported_overlap",
                    "pred": p,
                    "overlapping_unsupported_labels": sorted(
                        {str(u.get("source_label", "unknown")) for u in unsup_hits}
                    ),
                }
            )
            continue
        scorable_fp_indices.append(pi)

    # Compute per-entity partial-span TP/FP/FN strictly matching metrics._score_bucket
    scorable_preds_for_partial = [
        p
        for idx, p in enumerate(preds)
        if idx in matched_pred_idx or idx in scorable_fp_indices
    ]
    partial_pairs: list[tuple[int, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(scorable_preds_for_partial):
            if g["label"] == p["label"]:
                ov = _overlaps(g["start"], g["end"], p["start"], p["end"])
                if ov > 0:
                    partial_pairs.append((ov, gi, pi))
    partial_pairs.sort(reverse=True)
    used_g_part: set[int] = set()
    used_p_part: set[int] = set()
    partial_per_ent: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    for _, gi, pi in partial_pairs:
        if gi not in used_g_part and pi not in used_p_part:
            used_g_part.add(gi)
            used_p_part.add(pi)
            partial_per_ent[gold[gi]["label"]]["tp"] += 1
    for gi, g in enumerate(gold):
        if gi not in used_g_part:
            partial_per_ent[g["label"]]["fn"] += 1
    for pi, p in enumerate(scorable_preds_for_partial):
        if pi not in used_p_part:
            partial_per_ent[p["label"]]["fp"] += 1

    # 2. Primary error taxonomy for rem_gold (FN) and scorable_fp (FP) with zero double counting
    fn_primary: dict[int, str] = {}
    fp_primary: dict[int, str] = {}
    coupled_pairs: list[dict[str, Any]] = []

    same_ov_g: dict[int, list[int]] = defaultdict(list)
    same_ov_p: dict[int, list[int]] = defaultdict(list)
    for gi in rem_gold_indices:
        for pi in scorable_fp_indices:
            if gold[gi]["label"] == preds[pi]["label"]:
                if _overlaps(gold[gi]["start"], gold[gi]["end"], preds[pi]["start"], preds[pi]["end"]) > 0:
                    same_ov_g[gi].append(pi)
                    same_ov_p[pi].append(gi)

    # 2a. Multi-cardinality fragmentation & incorrect merging first
    for gi, pi_list in sorted(same_ov_g.items()):
        if len(pi_list) >= 2 and all(len(same_ov_p[pi]) == 1 for pi in pi_list):
            fn_primary[gi] = "entity_fragmentation"
            for pi in pi_list:
                fp_primary[pi] = "entity_fragmentation"
            coupled_pairs.append(
                {
                    "category": "entity_fragmentation",
                    "gold_label": gold[gi]["label"],
                    "pred_label": gold[gi]["label"],
                    "fragment_count": len(pi_list),
                    "gold_span": gold[gi],
                    "pred_spans": [preds[pi] for pi in pi_list],
                }
            )
    for pi, gi_list in sorted(same_ov_p.items()):
        if pi in fp_primary:
            continue
        if len(gi_list) >= 2:
            fp_primary[pi] = "incorrect_merging"
            for gi in gi_list:
                if gi not in fn_primary:
                    fn_primary[gi] = "incorrect_merging"
            coupled_pairs.append(
                {
                    "category": "incorrect_merging",
                    "gold_label": preds[pi]["label"],
                    "pred_label": preds[pi]["label"],
                    "merged_count": len(gi_list),
                    "gold_spans": [gold[gi] for gi in gi_list],
                    "pred_span": preds[pi],
                }
            )

    # 2b. Remaining 1-to-1 same-label boundary shifts by largest overlap
    rem_same_pairs: list[tuple[int, int, int]] = []
    for gi in rem_gold_indices:
        if gi in fn_primary:
            continue
        for pi in same_ov_g.get(gi, []):
            if pi in fp_primary:
                continue
            ov = _overlaps(gold[gi]["start"], gold[gi]["end"], preds[pi]["start"], preds[pi]["end"])
            if ov > 0:
                rem_same_pairs.append((ov, -gi, -pi))
    rem_same_pairs.sort(reverse=True)
    for _, neg_gi, neg_pi in rem_same_pairs:
        gi, pi = -neg_gi, -neg_pi
        if gi in fn_primary or pi in fp_primary:
            continue
        g, p = gold[gi], preds[pi]
        if p["start"] < g["start"] and p["end"] == g["end"]:
            cat = "starts_too_early"
        elif p["start"] > g["start"] and p["end"] == g["end"]:
            cat = "starts_too_late"
        elif p["start"] == g["start"] and p["end"] < g["end"]:
            cat = "ends_too_early"
        elif p["start"] == g["start"] and p["end"] > g["end"]:
            cat = "ends_too_late"
        else:
            cat = "both_boundaries_shifted"
        fn_primary[gi] = cat
        fp_primary[pi] = cat
        coupled_pairs.append(
            {
                "category": cat,
                "gold_label": g["label"],
                "pred_label": p["label"],
                "gold_span": g,
                "pred_span": p,
            }
        )

    # 2c. Cross-category overlaps (exact span wrong category prioritized before shifted wrong category)
    cross_pairs: list[tuple[int, int, int, int]] = []
    for gi in rem_gold_indices:
        if gi in fn_primary:
            continue
        for pi in scorable_fp_indices:
            if pi in fp_primary:
                continue
            g, p = gold[gi], preds[pi]
            if g["label"] != p["label"]:
                ov = _overlaps(g["start"], g["end"], p["start"], p["end"])
                if ov > 0:
                    exact_bounds = 1 if (g["start"] == p["start"] and g["end"] == p["end"]) else 0
                    cross_pairs.append((exact_bounds, ov, -gi, -pi))
    cross_pairs.sort(reverse=True)
    for exact_bounds, _, neg_gi, neg_pi in cross_pairs:
        gi, pi = -neg_gi, -neg_pi
        if gi in fn_primary or pi in fp_primary:
            continue
        cat = "incorrect_category_exact_span" if exact_bounds == 1 else "incorrect_category_boundary_shift"
        fn_primary[gi] = cat
        fp_primary[pi] = cat
        coupled_pairs.append(
            {
                "category": cat,
                "gold_label": gold[gi]["label"],
                "pred_label": preds[pi]["label"],
                "gold_span": gold[gi],
                "pred_span": preds[pi],
            }
        )

    # 2d. Final unpaired FNs and FPs
    fn_events: list[dict[str, Any]] = []
    for gi in rem_gold_indices:
        g = gold[gi]
        if gi not in fn_primary:
            # Check if overlapped by an already-claimed scorable prediction vs totally missed
            any_scorable_ov = any(
                _overlaps(g["start"], g["end"], preds[pi]["start"], preds[pi]["end"]) > 0
                for pi in scorable_fp_indices
            )
            cat = "unresolved_or_overlap_conflict" if any_scorable_ov else "completely_missed"
            fn_primary[gi] = cat
        fn_events.append({"primary_category": fn_primary[gi], "gold": g})

    fp_events: list[dict[str, Any]] = []
    for pi in scorable_fp_indices:
        p = preds[pi]
        if pi not in fp_primary:
            dup_ov = any(
                pj != pi and _overlaps(p["start"], p["end"], preds[pj]["start"], preds[pj]["end"]) > 0
                for pj in range(len(preds))
            )
            cat = "duplicate_or_overlapping_prediction" if dup_ov else "prediction_on_non_sensitive_text"
            fp_primary[pi] = cat
        fp_events.append({"primary_category": fp_primary[pi], "pred": p})

    return {
        "document_id": str(doc_record.get("document_id", "")),
        "source_key": str(doc_record.get("source_key", "unknown")),
        "is_negative": is_neg,
        "missing_categories": sorted(missing),
        "num_windows": int(doc_record.get("num_windows", 1)),
        "total_tokens": int(doc_record.get("total_tokens", 0)),
        "gold_count": len(gold),
        "predicted_count": len(preds),
        "exact_tp": len(tp_events),
        "exact_fp": len(fp_events),
        "exact_fn": len(fn_events),
        "unscorable_missing": sum(1 for u in unscorable_events if u["reason"] == "missing_category"),
        "unscorable_unsupported": sum(1 for u in unscorable_events if u["reason"] == "unsupported_overlap"),
        "tp_events": tp_events,
        "fp_events": fp_events,
        "fn_events": fn_events,
        "unscorable_events": unscorable_events,
        "coupled_pairs": coupled_pairs,
        "partial_per_entity": {ent: dict(c) for ent, c in partial_per_ent.items()},
    }


def aggregate_per_entity_analysis(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build reconciled per-entity metrics, partial-span F1, unscorable shares, and taxonomy summary."""
    exact_counts: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    partial_counts: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    uns_counts: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}

    fn_tax_by_ent: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    fp_tax_by_ent: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    fn_tax_total: Counter[str] = Counter()
    fp_tax_total: Counter[str] = Counter()
    coupled_total: Counter[str] = Counter()
    confusion_matrix: dict[str, Counter[str]] = defaultdict(Counter)
    secondary_fn_tags: Counter[str] = Counter()
    secondary_fp_tags: Counter[str] = Counter()

    for doc in doc_analyses:
        for ev in doc["tp_events"]:
            exact_counts[ev["gold"]["label"]]["tp"] += 1
        for ev in doc["fn_events"]:
            g = ev["gold"]
            cat = ev["primary_category"]
            exact_counts[g["label"]]["fn"] += 1
            fn_tax_by_ent[g["label"]][cat] += 1
            fn_tax_total[cat] += 1
            for tag, val in g.get("secondary_tags", {}).items():
                if val:
                    secondary_fn_tags[tag] += 1
        for ev in doc["fp_events"]:
            p = ev["pred"]
            cat = ev["primary_category"]
            exact_counts[p["label"]]["fp"] += 1
            fp_tax_by_ent[p["label"]][cat] += 1
            fp_tax_total[cat] += 1
            for tag, val in p.get("secondary_tags", {}).items():
                if val:
                    secondary_fp_tags[tag] += 1
        for ev in doc["unscorable_events"]:
            lbl = ev["pred"]["label"]
            uns_counts[lbl][ev["reason"]] += 1
            uns_counts[lbl]["total"] += 1
        for cp in doc["coupled_pairs"]:
            coupled_total[cp["category"]] += 1
            if cp["category"].startswith("incorrect_category"):
                confusion_matrix[cp["gold_label"]][cp["pred_label"]] += 1
        for ent in PII_ENTITY_TYPES:
            for k, v in doc["partial_per_entity"].get(ent, {}).items():
                partial_counts[ent][k] += int(v)

    total_tp = sum(exact_counts[e]["tp"] for e in PII_ENTITY_TYPES)
    total_fp = sum(exact_counts[e]["fp"] for e in PII_ENTITY_TYPES)
    total_fn = sum(exact_counts[e]["fn"] for e in PII_ENTITY_TYPES)
    total_preds = sum(d["predicted_count"] for d in doc_analyses)
    total_uns = sum(uns_counts[e]["total"] for e in PII_ENTITY_TYPES)

    per_entity: dict[str, Any] = {}
    for ent in PII_ENTITY_TYPES:
        ec = exact_counts[ent]
        pc = partial_counts[ent]
        uc = uns_counts[ent]
        ex = _prf(ec["tp"], ec["fp"], ec["fn"])
        pt = _prf(pc["tp"], pc["fp"], pc["fn"])
        ent_total_preds = ec["tp"] + ec["fp"] + uc["total"]
        per_entity[ent] = {
            "support": ec["tp"] + ec["fn"],
            "total_predictions": ent_total_preds,
            "tp": ec["tp"],
            "fp": ec["fp"],
            "fn": ec["fn"],
            "precision": ex["precision"],
            "recall": ex["recall"],
            "exact_f1": ex["f1"],
            "partial_span_precision": pt["precision"],
            "partial_span_recall": pt["recall"],
            "partial_span_f1": pt["f1"],
            "unscorable_total": uc["total"],
            "unscorable_missing_category": uc["missing_category"],
            "unscorable_unsupported_overlap": uc["unsupported_overlap"],
            "fn_share_of_total": round(_safe_div(ec["fn"], total_fn), 6),
            "fp_share_of_total": round(_safe_div(ec["fp"], total_fp), 6),
            "fn_taxonomy": dict(fn_tax_by_ent[ent]),
            "fp_taxonomy": dict(fp_tax_by_ent[ent]),
        }

    macro_f1 = round(sum(per_entity[e]["exact_f1"] for e in PII_ENTITY_TYPES) / len(PII_ENTITY_TYPES), 6)
    overall_ex = _prf(total_tp, total_fp, total_fn)
    part_tp = sum(partial_counts[e]["tp"] for e in PII_ENTITY_TYPES)
    part_fp = sum(partial_counts[e]["fp"] for e in PII_ENTITY_TYPES)
    part_fn = sum(partial_counts[e]["fn"] for e in PII_ENTITY_TYPES)
    overall_pt = _prf(part_tp, part_fp, part_fn)

    return {
        "reconciliation": {
            "total_support": total_tp + total_fn,
            "total_predictions": total_preds,
            "sum_entity_predictions": sum(per_entity[e]["total_predictions"] for e in PII_ENTITY_TYPES),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "unscorable_total": total_uns,
            "fn_taxonomy_sum": sum(fn_tax_total.values()),
            "fp_taxonomy_sum": sum(fp_tax_total.values()),
            "exact_reconciled": (
                sum(fn_tax_total.values()) == total_fn
                and sum(fp_tax_total.values()) == total_fp
                and total_tp + total_fp + total_uns == total_preds
            ),
            "precision": overall_ex["precision"],
            "recall": overall_ex["recall"],
            "micro_f1": overall_ex["f1"],
            "macro_f1": macro_f1,
            "partial_span_f1": overall_pt["f1"],
        },
        "per_entity": per_entity,
        "error_taxonomy": {
            "fn_primary_counts": dict(fn_tax_total),
            "fp_primary_counts": dict(fp_tax_total),
            "coupled_error_events": dict(coupled_total),
            "wrong_category_mechanism_note": (
                "Each exact-span wrong-category prediction contributes 1 FN to the true category "
                "and 1 FP to the predicted category."
            ),
            "wrong_category_confusion_matrix": {k: dict(v) for k, v in sorted(confusion_matrix.items())},
            "secondary_diagnostic_tags_fn": dict(secondary_fn_tags),
            "secondary_diagnostic_tags_fp": dict(secondary_fp_tags),
        },
    }


def analyze_priority_entities(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deep anonymized error profile for PERSON, EMAIL, PASSPORT, BANK_ACCOUNT, and CREDIT_CARD."""
    targets = ("PERSON", "EMAIL", "PASSPORT", "BANK_ACCOUNT", "CREDIT_CARD")
    result: dict[str, Any] = {}

    for ent in targets:
        tp_list: list[dict[str, Any]] = []
        fn_list: list[dict[str, Any]] = []
        fp_list: list[dict[str, Any]] = []
        fn_tax: Counter[str] = Counter()
        fp_tax: Counter[str] = Counter()
        tp_struct: Counter[str] = Counter()
        fn_struct: Counter[str] = Counter()
        fp_struct: Counter[str] = Counter()
        confusion_to: Counter[str] = Counter()
        confusion_from: Counter[str] = Counter()
        by_source: dict[str, Counter[str]] = defaultdict(Counter)

        for doc in doc_analyses:
            sk = doc["source_key"]
            for ev in doc["tp_events"]:
                if ev["gold"]["label"] == ent:
                    tp_list.append(ev["gold"])
                    by_source[sk]["tp"] += 1
                    st = ev["gold"].get("struct", {})
                    for k in ("has_space", "has_hyphen", "has_title_prefix", "has_initials", "trailing_punct", "has_org_keyword", "has_relevant_label_cue", "iban_valid", "luhn_valid", "iin_valid", "is_all_caps", "email_has_valid_domain_dot", "email_unusual_local_chars"):
                        if st.get(k):
                            tp_struct[k] += 1
                    if st.get("word_count", 0) >= 2:
                        tp_struct["multi_word"] += 1
            for ev in doc["fn_events"]:
                if ev["gold"]["label"] == ent:
                    g = ev["gold"]
                    fn_list.append(g)
                    fn_tax[ev["primary_category"]] += 1
                    by_source[sk]["fn"] += 1
                    st = g.get("struct", {})
                    for k in ("has_space", "has_hyphen", "has_title_prefix", "has_initials", "trailing_punct", "has_org_keyword", "has_relevant_label_cue", "iban_valid", "luhn_valid", "iin_valid", "is_all_caps", "email_has_valid_domain_dot", "email_unusual_local_chars", "boundary_adjacent_punct"):
                        if st.get(k):
                            fn_struct[k] += 1
                    if st.get("word_count", 0) >= 2:
                        fn_struct["multi_word"] += 1
                    for sec, val in g.get("secondary_tags", {}).items():
                        if val:
                            fn_struct[f"sec_{sec}"] += 1
            for ev in doc["fp_events"]:
                if ev["pred"]["label"] == ent:
                    p = ev["pred"]
                    fp_list.append(p)
                    fp_tax[ev["primary_category"]] += 1
                    by_source[sk]["fp"] += 1
                    st = p.get("struct", {})
                    for k in ("has_space", "has_hyphen", "has_title_prefix", "has_org_keyword", "trailing_punct", "has_relevant_label_cue", "iban_valid", "luhn_valid", "iin_valid", "is_all_caps"):
                        if st.get(k):
                            fp_struct[k] += 1
                    fp_struct[f"pattern_{st.get('pattern_class', 'unknown')}"] += 1
            for cp in doc["coupled_pairs"]:
                if cp["category"].startswith("incorrect_category"):
                    if cp["gold_label"] == ent:
                        confusion_to[cp["pred_label"]] += 1
                    if cp["pred_label"] == ent:
                        confusion_from[cp["gold_label"]] += 1

        prf = _prf(len(tp_list), len(fp_list), len(fn_list))
        entry: dict[str, Any] = {
            "tp": len(tp_list),
            "fp": len(fp_list),
            "fn": len(fn_list),
            "support": len(tp_list) + len(fn_list),
            "precision": prf["precision"],
            "recall": prf["recall"],
            "f1": prf["f1"],
            "fn_taxonomy": dict(fn_tax),
            "fp_taxonomy": dict(fp_tax),
            "tp_structural_counts": dict(tp_struct),
            "fn_structural_counts": dict(fn_struct),
            "fp_structural_counts": dict(fp_struct),
            "confused_with_pred_label": dict(confusion_to),
            "confused_from_gold_label": dict(confusion_from),
            "by_source": {sk: _prf(c["tp"], c["fp"], c["fn"]) for sk, c in sorted(by_source.items())},
        }
        if ent == "PASSPORT":
            supp = len(tp_list) + len(fn_list)
            lo, hi = wilson_ci_95(len(tp_list), supp)
            entry["recall_wilson_95ci"] = [lo, hi]
            entry["small_sample_warning"] = (
                f"Validation PASSPORT support is {supp} (Gretel Finance only; Nemotron lacks PASSPORT). "
                f"95% Wilson CI for recall is [{lo:.4f}, {hi:.4f}]; cannot support reliable international claims."
            )
        result[ent] = entry
    return result


def _score_doc_analyses_summary(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact, partial-span, unscorable, and negative-doc metrics from doc_analyses."""
    if not doc_analyses:
        return {
            "documents": 0,
            "precision": 0.0,
            "recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "partial_span_f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "support": 0,
            "unscorable_predictions": {"total": 0, "missing_category_predictions": 0, "unsupported_overlap_predictions": 0},
            "negative_document_fpr": {
                "reliable_negative_docs": 0,
                "reliable_negative_fp_docs": 0,
                "reliable_negative_fpr": 0.0,
                "category_restricted_negative_docs": 0,
                "category_restricted_negative_fp_docs": 0,
                "category_restricted_negative_fpr": 0.0,
                "all_negative_docs": 0,
                "all_negative_fp_docs": 0,
                "all_negative_fpr": 0.0,
            },
            "per_entity": {ent: {"support": 0, "total_predictions": 0, "tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "exact_f1": 0.0, "partial_span_f1": 0.0} for ent in PII_ENTITY_TYPES},
            "fn_taxonomy": {},
            "fp_taxonomy": {},
        }
    agg = aggregate_per_entity_analysis(doc_analyses)
    rec = agg["reconciliation"]
    neg = analyze_negative_documents(doc_analyses)
    rel = neg["reliable_negatives"]
    res = neg["category_restricted_negatives"]
    all_neg_docs = rel["documents"] + res["documents"]
    all_neg_fp = rel["fp_documents"] + res["fp_documents"]
    uns_miss = sum(d["unscorable_missing"] for d in doc_analyses)
    uns_unsup = sum(d["unscorable_unsupported"] for d in doc_analyses)
    return {
        "documents": len(doc_analyses),
        "precision": rec["precision"],
        "recall": rec["recall"],
        "micro_f1": rec["micro_f1"],
        "macro_f1": rec["macro_f1"],
        "partial_span_f1": rec["partial_span_f1"],
        "tp": rec["tp"],
        "fp": rec["fp"],
        "fn": rec["fn"],
        "support": rec["total_support"],
        "unscorable_predictions": {
            "total": rec["unscorable_total"],
            "missing_category_predictions": uns_miss,
            "unsupported_overlap_predictions": uns_unsup,
        },
        "negative_document_fpr": {
            "reliable_negative_docs": rel["documents"],
            "reliable_negative_fp_docs": rel["fp_documents"],
            "reliable_negative_fpr": rel["fpr"],
            "category_restricted_negative_docs": res["documents"],
            "category_restricted_negative_fp_docs": res["fp_documents"],
            "category_restricted_negative_fpr": res["fpr"],
            "all_negative_docs": all_neg_docs,
            "all_negative_fp_docs": all_neg_fp,
            "all_negative_fpr": round(_safe_div(all_neg_fp, all_neg_docs), 6),
        },
        "per_entity": agg["per_entity"],
        "fn_taxonomy": agg["error_taxonomy"]["fn_primary_counts"],
        "fp_taxonomy": agg["error_taxonomy"]["fp_primary_counts"],
    }


def analyze_sources_and_composition(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare validation sources including common-category & length-stratified controls."""
    by_src: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for d in doc_analyses:
        by_src[d["source_key"]].append(d)

    sources_summary: dict[str, Any] = {}
    for sk, docs in sorted(by_src.items()):
        corpus_m = _score_doc_analyses_summary(docs)
        common_cats = [e for e in PII_ENTITY_TYPES if e != "PASSPORT"]
        c_tp = sum(corpus_m["per_entity"][e]["tp"] for e in common_cats)
        c_fp = sum(corpus_m["per_entity"][e]["fp"] for e in common_cats)
        c_fn = sum(corpus_m["per_entity"][e]["fn"] for e in common_cats)
        common_prf = _prf(c_tp, c_fp, c_fn)

        short_docs = [d for d in docs if d["num_windows"] == 1]
        long_docs = [d for d in docs if d["num_windows"] > 1]
        short_m = _score_doc_analyses_summary(short_docs)
        long_m = _score_doc_analyses_summary(long_docs)

        avg_tok = round(sum(d["total_tokens"] for d in docs) / max(1, len(docs)), 2)
        total_gold = sum(d["gold_count"] for d in docs)
        sources_summary[sk] = {
            "documents": len(docs),
            "total_windows": sum(d["num_windows"] for d in docs),
            "avg_tokens_per_doc": avg_tok,
            "single_window_docs": len(short_docs),
            "multi_window_docs": len(long_docs),
            "single_window_pct": round(100.0 * len(short_docs) / max(1, len(docs)), 2),
            "multi_window_pct": round(100.0 * len(long_docs) / max(1, len(docs)), 2),
            "entity_density_per_doc": round(total_gold / max(1, len(docs)), 3),
            "overall": {
                "precision": corpus_m["precision"],
                "recall": corpus_m["recall"],
                "micro_f1": corpus_m["micro_f1"],
                "macro_f1": corpus_m["macro_f1"],
                "partial_span_f1": corpus_m["partial_span_f1"],
                "tp": corpus_m["tp"],
                "fp": corpus_m["fp"],
                "fn": corpus_m["fn"],
                "support": corpus_m["support"],
                "unscorable": corpus_m["unscorable_predictions"],
                "negative_document_fpr": corpus_m["negative_document_fpr"],
            },
            "common_8_categories_excluding_passport": common_prf,
            "short_single_window": {
                "documents": len(short_docs),
                "precision": short_m["precision"],
                "recall": short_m["recall"],
                "micro_f1": short_m["micro_f1"],
                "support": short_m["support"],
            },
            "long_multi_window": {
                "documents": len(long_docs),
                "precision": long_m["precision"],
                "recall": long_m["recall"],
                "micro_f1": long_m["micro_f1"],
                "support": long_m["support"],
            },
            "per_entity": corpus_m["per_entity"],
            "fn_taxonomy": corpus_m["fn_taxonomy"],
            "fp_taxonomy": corpus_m["fp_taxonomy"],
        }

    gap_pp = None
    if "nemotron_pii" in sources_summary and "gretel_finance" in sources_summary:
        gap_pp = round(
            (sources_summary["nemotron_pii"]["overall"]["micro_f1"]
             - sources_summary["gretel_finance"]["overall"]["micro_f1"]) * 100.0,
            2,
        )
    return {"sources": sources_summary, "nemotron_minus_gretel_micro_f1_pp": gap_pp}


def analyze_window_boundaries(
    doc_analyses: Sequence[Mapping[str, Any]],
    window_token_diag: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate window count, doc/entity token length, boundary proximity, overlap conflict, and source confounding."""
    def _bucket_eval(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"documents": 0, "support": 0, "precision": None, "recall": None, "micro_f1": None}
        m = _score_doc_analyses_summary(items)
        return {
            "documents": len(items),
            "support": m["support"],
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "precision": m["precision"],
            "recall": m["recall"],
            "micro_f1": m["micro_f1"],
            "macro_f1": m["macro_f1"],
            "partial_span_f1": m["partial_span_f1"],
        }

    by_win_cnt = {
        "1_window": _bucket_eval([d for d in doc_analyses if d["num_windows"] == 1]),
        "2_windows": _bucket_eval([d for d in doc_analyses if d["num_windows"] == 2]),
        "3plus_windows": _bucket_eval([d for d in doc_analyses if d["num_windows"] >= 3]),
    }
    tok_bins = {
        "le_128": _bucket_eval([d for d in doc_analyses if d["total_tokens"] <= 128]),
        "129_256": _bucket_eval([d for d in doc_analyses if 129 <= d["total_tokens"] <= 256]),
        "257_382": _bucket_eval([d for d in doc_analyses if 257 <= d["total_tokens"] <= 382]),
        "383_700": _bucket_eval([d for d in doc_analyses if 383 <= d["total_tokens"] <= 700]),
        "gt_700": _bucket_eval([d for d in doc_analyses if d["total_tokens"] > 700]),
    }

    # Gold entity recall breakdown by token length & window position
    ent_len_stats: dict[str, Counter[str]] = {b: Counter() for b in ("1_tok", "2_3_tok", "4_6_tok", "7plus_tok")}
    pos_stats: dict[str, Counter[str]] = defaultdict(Counter)
    for doc in doc_analyses:
        for ev in doc["tp_events"]:
            g = ev["gold"]
            tl = int(g.get("token_len", 1))
            b = "1_tok" if tl <= 1 else ("2_3_tok" if tl <= 3 else ("4_6_tok" if tl <= 6 else "7plus_tok"))
            ent_len_stats[b]["tp"] += 1
            pos_stats[g.get("window_pos", "single_window_interior")]["tp"] += 1
            if g.get("overlap_disagreement"):
                pos_stats["overlap_zone_disagreement"]["tp"] += 1
        for ev in doc["fn_events"]:
            g = ev["gold"]
            tl = int(g.get("token_len", 1))
            b = "1_tok" if tl <= 1 else ("2_3_tok" if tl <= 3 else ("4_6_tok" if tl <= 6 else "7plus_tok"))
            ent_len_stats[b]["fn"] += 1
            pos_stats[g.get("window_pos", "single_window_interior")]["fn"] += 1
            pos_stats[g.get("window_pos", "single_window_interior")][f"fn_{ev['primary_category']}"] += 1
            if g.get("overlap_disagreement"):
                pos_stats["overlap_zone_disagreement"]["fn"] += 1

    ent_len_recall = {
        b: {
            "tp": c["tp"],
            "fn": c["fn"],
            "support": c["tp"] + c["fn"],
            "recall": round(_safe_div(c["tp"], c["tp"] + c["fn"]), 6),
        }
        for b, c in ent_len_stats.items()
    }
    pos_recall = {
        k: {
            **dict(c),
            "support": c["tp"] + c["fn"],
            "recall": round(_safe_div(c["tp"], c["tp"] + c["fn"]), 6),
        }
        for k, c in sorted(pos_stats.items())
    }

    return {
        "by_window_count": by_win_cnt,
        "by_document_token_length": tok_bins,
        "by_entity_token_length": ent_len_recall,
        "by_window_position": pos_recall,
        "window_token_diagnostics": dict(window_token_diag),
    }


def analyze_annotation_coverage(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Break down unscorable predictions and report conservative precision sensitivity bounds."""
    total_tp = sum(d["exact_tp"] for d in doc_analyses)
    total_fp = sum(d["exact_fp"] for d in doc_analyses)
    by_reason: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    by_unsup_raw: Counter[str] = Counter()
    by_length: Counter[str] = Counter()
    confs: list[float] = []

    for d in doc_analyses:
        sk = d["source_key"]
        lg = "long_multi_window" if d["num_windows"] > 1 else "short_single_window"
        for ev in d["unscorable_events"]:
            by_reason[ev["reason"]] += 1
            by_source[f"{sk}::{ev['reason']}"] += 1
            by_label[ev["pred"]["label"]] += 1
            by_length[f"{lg}::{ev['reason']}"] += 1
            if ev["pred"].get("mean_conf") is not None:
                confs.append(float(ev["pred"]["mean_conf"]))
            for ul in ev.get("overlapping_unsupported_labels", []):
                by_unsup_raw[ul] += 1

    uns_total = sum(by_reason.values())
    official_precision = round(_safe_div(total_tp, total_tp + total_fp), 6)
    worst_case_precision = round(_safe_div(total_tp, total_tp + total_fp + uns_total), 6)

    return {
        "unscorable_total": uns_total,
        "by_reason": dict(by_reason),
        "by_source_and_reason": dict(by_source),
        "by_predicted_label": dict(by_label),
        "by_document_length_and_reason": dict(by_length),
        "overlapping_unsupported_source_labels": dict(by_unsup_raw.most_common()),
        "confidence_summary": _quantile_summary(confs),
        "official_precision": official_precision,
        "hypothetical_worst_case_sensitivity_bound": {
            "precision_if_all_unscorable_treated_as_fp": worst_case_precision,
            "precision_drop_percentage_points": round((official_precision - worst_case_precision) * 100.0, 2),
            "warning": (
                "Hypothetical worst-case accounting sensitivity bound only; NOT measured precision. "
                "Unscorable predictions overlap unannotated spans or missing dataset categories."
            ),
        },
    }


def analyze_negative_documents(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Analyze reliable vs category-restricted negative documents separately without raw PII."""
    rel_docs = [d for d in doc_analyses if d["is_negative"] and not d["missing_categories"]]
    res_docs = [d for d in doc_analyses if d["is_negative"] and d["missing_categories"]]

    def _summarize(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        fp_docs = [d for d in group if d["exact_fp"] > 0]
        by_src: dict[str, Counter[str]] = defaultdict(Counter)
        fp_by_cat: Counter[str] = Counter()
        fp_patterns: Counter[str] = Counter()
        unsup_fp_docs = 0
        for d in group:
            sk = d["source_key"]
            by_src[sk]["docs"] += 1
            if d["exact_fp"] > 0:
                by_src[sk]["fp_docs"] += 1
            if d["unscorable_missing"] + d["unscorable_unsupported"] > 0:
                unsup_fp_docs += 1
            for ev in d["fp_events"]:
                p = ev["pred"]
                fp_by_cat[p["label"]] += 1
                pat = p.get("struct", {}).get("pattern_class", "unknown")
                fp_patterns[f"{p['label']}::{pat}"] += 1
        return {
            "documents": len(group),
            "fp_documents": len(fp_docs),
            "fpr": round(_safe_div(len(fp_docs), len(group)), 6),
            "docs_with_unscorable_predictions": unsup_fp_docs,
            "scorable_fp_span_count": sum(fp_by_cat.values()),
            "fp_by_category": dict(fp_by_cat),
            "fp_by_category_and_pattern": dict(fp_patterns.most_common()),
            "by_source": {
                sk: {
                    "documents": c["docs"],
                    "fp_documents": c["fp_docs"],
                    "fpr": round(_safe_div(c["fp_docs"], c["docs"]), 6),
                }
                for sk, c in sorted(by_src.items())
            },
        }

    return {
        "reliable_negatives": _summarize(rel_docs),
        "category_restricted_negatives": _summarize(res_docs),
    }


def analyze_confidence_diagnostics(doc_analyses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize uncalibrated softmax probability distributions across TP, FP, error subtypes, and missed entities."""
    groups: dict[str, list[float]] = defaultdict(list)
    groups_min: dict[str, list[float]] = defaultdict(list)
    by_ent_tp: dict[str, list[float]] = defaultdict(list)
    by_ent_fp: dict[str, list[float]] = defaultdict(list)
    missed_gold_o_probs: list[float] = []
    missed_gold_true_probs: list[float] = []

    boundary_cats = {
        "starts_too_early",
        "starts_too_late",
        "ends_too_early",
        "ends_too_late",
        "both_boundaries_shifted",
        "entity_fragmentation",
        "incorrect_merging",
    }

    for doc in doc_analyses:
        for ev in doc["tp_events"]:
            p = ev["pred"]
            if p.get("mean_conf") is not None:
                groups["tp"].append(float(p["mean_conf"]))
                groups_min["tp_min_token"].append(float(p["min_conf"]))
                by_ent_tp[p["label"]].append(float(p["mean_conf"]))
        for ev in doc["fp_events"]:
            p = ev["pred"]
            cat = ev["primary_category"]
            if p.get("mean_conf") is None:
                continue
            mc, mn = float(p["mean_conf"]), float(p["min_conf"])
            groups["all_fp"].append(mc)
            groups_min["all_fp_min_token"].append(mn)
            by_ent_fp[p["label"]].append(mc)
            if cat.startswith("incorrect_category"):
                groups["wrong_category_fp"].append(mc)
            elif cat in boundary_cats:
                groups["boundary_error_fp"].append(mc)
            else:
                groups["no_gold_overlap_fp"].append(mc)
        for ev in doc["unscorable_events"]:
            p = ev["pred"]
            if p.get("mean_conf") is not None:
                groups["unscorable"].append(float(p["mean_conf"]))
        for ev in doc["fn_events"]:
            g = ev["gold"]
            if g.get("mean_o_prob_on_gold_tokens") is not None:
                missed_gold_o_probs.append(float(g["mean_o_prob_on_gold_tokens"]))
            if g.get("mean_true_tag_prob_on_gold_tokens") is not None:
                missed_gold_true_probs.append(float(g["mean_true_tag_prob_on_gold_tokens"]))

    return {
        "confidence_definition": (
            "Raw softmax token probabilities (NOT calibrated): `mean_conf` is the mean winning-window "
            "softmax probability of each constituent token's predicted BIO tag across the predicted span; "
            "`min_token` is the minimum token probability within that span."
        ),
        "distributions_mean_token_prob": {k: _quantile_summary(v) for k, v in sorted(groups.items())},
        "distributions_min_token_prob": {k: _quantile_summary(v) for k, v in sorted(groups_min.items())},
        "per_entity_tp_vs_fp": {
            ent: {
                "tp": _quantile_summary(by_ent_tp.get(ent, [])),
                "fp": _quantile_summary(by_ent_fp.get(ent, [])),
            }
            for ent in PII_ENTITY_TYPES
        },
        "missed_gold_entities_supervised_tokens": {
            "predicted_o_prob_on_missed_tokens": _quantile_summary(missed_gold_o_probs),
            "true_gold_bio_tag_prob_on_missed_tokens": _quantile_summary(missed_gold_true_probs),
        },
    }


def analyze_baseline_complementarity(doc_baselines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure exact neural vs deterministic baseline overlap, recoverable FNs, and FP risk."""
    per_cat: dict[str, Counter[str]] = {ent: Counter() for ent in SUPPORTED_BASELINE_CATEGORIES}
    for rec in doc_baselines:
        gold = sorted((int(s["start"]), int(s["end"]), str(s["label"])) for s in rec["canonical_spans"])
        neural = sorted((int(s["start"]), int(s["end"]), str(s["label"])) for s in rec["neural_spans"])
        base = sorted((int(s["start"]), int(s["end"]), str(s["label"])) for s in rec["baseline_spans"])
        unsup = [(int(s["start"]), int(s["end"])) for s in rec["unsupported_spans"]]
        missing = set(str(x) for x in rec["missing_categories"])

        neural_set = Counter(neural)
        base_set = Counter(base)
        for g in gold:
            lbl = g[2]
            if lbl not in per_cat:
                continue
            in_n = neural_set[g] > 0
            in_b = base_set[g] > 0
            if in_n and in_b:
                per_cat[lbl]["both_correct"] += 1
            elif in_n and not in_b:
                per_cat[lbl]["neural_only_correct"] += 1
            elif in_b and not in_n:
                per_cat[lbl]["baseline_only_correct_recoverable_fn"] += 1
            else:
                per_cat[lbl]["missed_by_both"] += 1

        # Count baseline-only FPs (scorable) and label/boundary conflicts with neural preds
        gold_set = set(gold)
        for b in base:
            lbl = b[2]
            if lbl not in per_cat or b in gold_set:
                continue
            if lbl in missing:
                continue
            ov_gold = any(_overlaps(b[0], b[1], g[0], g[1]) > 0 for g in gold)
            ov_unsup = any(_overlaps(b[0], b[1], u[0], u[1]) > 0 for u in unsup)
            if ov_unsup and not ov_gold:
                continue
            per_cat[lbl]["baseline_scorable_fp"] += 1
            if neural_set[b] == 0:
                per_cat[lbl]["baseline_only_scorable_fp"] += 1
            for n in neural:
                if _overlaps(b[0], b[1], n[0], n[1]) > 0:
                    if b[2] != n[2]:
                        per_cat[lbl]["conflicting_label_with_neural"] += 1
                    elif (b[0], b[1]) != (n[0], n[1]):
                        per_cat[lbl]["conflicting_boundary_with_neural"] += 1

    summary_cat: dict[str, Any] = {}
    tot_rec = tot_base_only_fp = tot_supp = tot_n_tp = 0
    for ent in SUPPORTED_BASELINE_CATEGORIES:
        c = per_cat[ent]
        supp = c["both_correct"] + c["neural_only_correct"] + c["baseline_only_correct_recoverable_fn"] + c["missed_by_both"]
        n_tp = c["both_correct"] + c["neural_only_correct"]
        union_tp = n_tp + c["baseline_only_correct_recoverable_fn"]
        tot_rec += c["baseline_only_correct_recoverable_fn"]
        tot_base_only_fp += c["baseline_only_scorable_fp"]
        tot_supp += supp
        tot_n_tp += n_tp
        summary_cat[ent] = {
            "both_correct": c["both_correct"],
            "neural_only_correct": c["neural_only_correct"],
            "baseline_only_correct_recoverable_fn": c["baseline_only_correct_recoverable_fn"],
            "missed_by_both": c["missed_by_both"],
            "baseline_scorable_fp": c["baseline_scorable_fp"],
            "baseline_only_scorable_fp": c["baseline_only_scorable_fp"],
            "conflicting_label_with_neural": c["conflicting_label_with_neural"],
            "conflicting_boundary_with_neural": c["conflicting_boundary_with_neural"],
            "support": supp,
            "neural_recall": round(_safe_div(n_tp, supp), 6),
            "theoretical_oracle_union_recall": round(_safe_div(union_tp, supp), 6),
        }

    return {
        "supported_baseline_categories": list(SUPPORTED_BASELINE_CATEGORIES),
        "unsupported_baseline_categories": list(UNSUPPORTED_BASELINE_CATEGORIES),
        "total_recoverable_neural_fn_across_supported": tot_rec,
        "total_baseline_only_scorable_fp_across_supported": tot_base_only_fp,
        "overall_supported_neural_recall": round(_safe_div(tot_n_tp, tot_supp), 6),
        "overall_supported_theoretical_oracle_union_recall": round(_safe_div(tot_n_tp + tot_rec, tot_supp), 6),
        "oracle_disclaimer": (
            "Theoretical oracle union assumes perfect arbitration with zero added FP cost; "
            "NOT achievable hybrid performance."
        ),
        "per_category": summary_cat,
    }


def build_reliability_improvement_plan(summaries: Mapping[str, Any]) -> dict[str, Any]:
    """Generate evidence-grounded P0/P1/P2/Deferred plan mapped strictly to measured counts."""
    ent = summaries["per_entity_analysis"]["per_entity"]
    tax = summaries["per_entity_analysis"]["error_taxonomy"]
    comp = summaries["baseline_complementarity"]["per_category"]
    neg = summaries["negative_document_analysis"]
    src = summaries["source_wise_analysis"]
    win = summaries["window_boundary_analysis"]

    email_rec = comp.get("EMAIL", {}).get("baseline_only_correct_recoverable_fn", 0)
    bank_rec = comp.get("BANK_ACCOUNT", {}).get("baseline_only_correct_recoverable_fn", 0)
    cc_rec = comp.get("CREDIT_CARD", {}).get("baseline_only_correct_recoverable_fn", 0)
    pass_rec = comp.get("PASSPORT", {}).get("baseline_only_correct_recoverable_fn", 0)
    id_rec = comp.get("ID_NUMBER", {}).get("baseline_only_correct_recoverable_fn", 0)
    id_base_fp = comp.get("ID_NUMBER", {}).get("baseline_only_scorable_fp", 0)
    bank_base_fp = comp.get("BANK_ACCOUNT", {}).get("baseline_only_scorable_fp", 0)
    frag_cnt = tax["coupled_error_events"].get("entity_fragmentation", 0)
    boundary_cnt = sum(
        tax["coupled_error_events"].get(k, 0)
        for k in ("starts_too_early", "starts_too_late", "ends_too_early", "ends_too_late", "both_boundaries_shifted")
    )
    gretel_mw_pct = src["sources"].get("gretel_finance", {}).get("multi_window_pct", 0.0)
    raw_invalid_bio = win["window_token_diagnostics"].get("raw_invalid_bio_transitions", 0)

    items = [
        {
            "id": "REC-01",
            "priority": "P0",
            "title": "Hybrid checksum/format augmentation for EMAIL, BANK_ACCOUNT, CREDIT_CARD & ID_NUMBER",
            "observed_problem": (
                f"EMAIL recall ({ent['EMAIL']['recall']*100:.2f}% < 95%), BANK_ACCOUNT ({ent['BANK_ACCOUNT']['recall']*100:.2f}%), "
                "and standalone IBAN/Luhn misses measured in baseline comparison and CPU smoke checks."
            ),
            "supporting_evidence": (
                f"Existing deterministic rules uniquely recover {email_rec} EMAIL, {bank_rec} BANK_ACCOUNT, "
                f"{cc_rec} CREDIT_CARD, and {id_rec} ID_NUMBER FNs on validation."
            ),
            "affected_entities": ["EMAIL", "BANK_ACCOUNT", "CREDIT_CARD", "ID_NUMBER"],
            "affected_error_count": email_rec + bank_rec + cc_rec + id_rec,
            "proposed_solution": "Integrate IBAN mod-97, Luhn+IIN, strict RFC email regex, and SSN/contextual ID arbitration.",
            "expected_benefit": "Push EMAIL above 95% target and close standalone IBAN/card gaps without retraining.",
            "false_positive_risk": (
                f"Baseline adds {id_base_fp} ID_NUMBER and "
                f"{bank_base_fp} BANK_ACCOUNT FPs unless gated by checksum/context."
            ),
            "complexity": "Low",
            "cpu_overhead": "<1 ms/doc regex+checksum pass",
            "validation_method": "Validation delta on P/R/F1 and reliable negative FPR before independent test.",
            "target_subphase": "2.5.2",
        },
        {
            "id": "REC-02",
            "priority": "P0",
            "title": "Contextual PASSPORT detection & PASSPORT vs ID_NUMBER disambiguation",
            "observed_problem": f"PASSPORT recall is {ent['PASSPORT']['recall']*100:.2f}% (target >= 80%, support={ent['PASSPORT']['support']}).",
            "supporting_evidence": (
                f"PASSPORT has {ent['PASSPORT']['fn']} FNs ({ent['PASSPORT']['tp']}/{ent['PASSPORT']['support']} TP, "
                f"Wilson 95% CI {summaries['priority_entities']['PASSPORT']['recall_wilson_95ci']}); "
                f"baseline uniquely recovers {pass_rec} FNs."
            ),
            "affected_entities": ["PASSPORT", "ID_NUMBER"],
            "affected_error_count": ent["PASSPORT"]["fn"],
            "proposed_solution": "Contextual passport/MRZ cues + label conflict resolution against generic ID_NUMBER.",
            "expected_benefit": "Recover missed context-cued passports cleanly with explicit small-sample caveats.",
            "false_positive_risk": "Low if restricted to explicit passport keywords or valid 2-line TD3 MRZ check-digit verification.",
            "complexity": "Low",
            "cpu_overhead": "<0.5 ms/doc",
            "validation_method": "Gretel Finance validation slice + reliable negative FPR check.",
            "target_subphase": "2.5.2",
        },
        {
            "id": "REC-03",
            "priority": "P0",
            "title": "Indian PII deterministic support (Aadhaar Verhoeff, PAN, UPI)",
            "observed_problem": "Indian Aadhaar/PAN/UPI formats have limited coverage in Western synthetic corpora (stress test frozen until 2.5.5).",
            "supporting_evidence": "Phase 2.2 reserved 775 Maskara Indian PII stress-test documents specifically for independent Phase 2.5.5 verification (untouched in 2.5.1).",
            "affected_entities": ["ID_NUMBER", "BANK_ACCOUNT"],
            "affected_error_count": None,
            "proposed_solution": "Implement Verhoeff-validated Aadhaar, strict `[A-Z]{5}\\d{4}[A-Z]` PAN (with context/structure), and UPI VPA detector.",
            "expected_benefit": "Deterministic high-precision detection ready for Phase 2.5.5 stress testing.",
            "false_positive_risk": "Moderate for bare 12-digit numbers/PAN strings without Verhoeff/context guards; gate with Verhoeff + keyword/exclusion checks.",
            "complexity": "Low-Medium",
            "cpu_overhead": "<1 ms/doc",
            "validation_method": "Unit synthetic fixtures in 2.5.2 + regression check on validation negative FPR; stress-test measured only in 2.5.5.",
            "target_subphase": "2.5.2",
        },
        {
            "id": "REC-04",
            "priority": "P1",
            "title": "Conservative entity fragmentation merging & punctuation/boundary repair",
            "observed_problem": (
                f"Boundary/fragmentation errors drive {frag_cnt} fragmentation clusters and {boundary_cnt} shifted-boundary pairs; "
                f"PERSON recall is {ent['PERSON']['recall']*100:.2f}% (< 95%) and ADDRESS precision is {ent['ADDRESS']['precision']*100:.2f}%."
            ),
            "supporting_evidence": (
                f"Fragmentation + boundary shifts account for {frag_cnt + boundary_cnt} exact error pairs across PERSON/ADDRESS/ID/EMAIL."
            ),
            "affected_entities": ["PERSON", "ADDRESS", "EMAIL", "BANK_ACCOUNT"],
            "affected_error_count": frag_cnt + boundary_cnt,
            "proposed_solution": "Decode-time same-label whitespace/hyphen fragment bridging + trailing punctuation trim + EMAIL boundary alignment.",
            "expected_benefit": "Simultaneously eliminates both an exact FN and extra FP(s) per repaired entity.",
            "false_positive_risk": "Could merge two distinct adjacent entities if gap rules are too permissive; restrict strictly to intra-entity punctuation/single-space.",
            "complexity": "Medium",
            "cpu_overhead": "<0.2 ms/doc",
            "validation_method": "Ablation on 3,464 validation docs verifying both exact F1 gain and zero adjacent-entity merge regressions.",
            "target_subphase": "2.5.3",
        },
        {
            "id": "REC-05",
            "priority": "P1",
            "title": "Multi-window overlap logit blending / Viterbi-constrained BIO decoding",
            "observed_problem": (
                f"Multi-window micro-F1 ({win['by_window_count']['2_windows']['micro_f1']} / 3+: {win['by_window_count']['3plus_windows']['micro_f1']}) "
                f"trails single-window ({win['by_window_count']['1_window']['micro_f1']}), alongside {raw_invalid_bio} raw invalid BIO transitions."
            ),
            "supporting_evidence": (
                f"Measured Gretel Finance source composition ({gretel_mw_pct}% multi-window) AND cross-window overlap disagreements."
            ),
            "affected_entities": ["PERSON", "ADDRESS", "BANK_ACCOUNT", "EMAIL"],
            "affected_error_count": win["window_token_diagnostics"].get("overlap_zone_disagreement_tokens", 0),
            "proposed_solution": "Compare logit averaging across overlap zones + constrained BIO transition decoding vs current center-proximity argmax.",
            "expected_benefit": "Stabilizes edge tokens without modifying weights.",
            "false_positive_risk": "Low; preserve invalid BIO diagnostic tracking.",
            "complexity": "Medium",
            "cpu_overhead": "Negligible (~0.1 ms/doc)",
            "validation_method": "Validation micro-F1 & multi-window ablation.",
            "target_subphase": "2.5.3",
        },
        {
            "id": "REC-06",
            "priority": "P1",
            "title": "OCR noise normalization & typo-resilient post-processing",
            "observed_problem": "Real scanned Stage 1 Tesseract OCR artifacts (0/O, 1/l/I confusions, line-wrap breaks) remain unmeasured in Stage 2.",
            "supporting_evidence": "Phase 2.4 limitation #15; Stage 2 dataset is clean synthetic text only.",
            "affected_entities": ["EMAIL", "ID_NUMBER", "BANK_ACCOUNT", "PHONE", "ADDRESS"],
            "affected_error_count": None,
            "proposed_solution": "Build synthetic OCR perturbation stress check on validation + safe whitespace/line-wrap normalization before tokenization.",
            "expected_benefit": "Quantifies and hardens pipeline before Stage 2 redaction.",
            "false_positive_risk": "None if offset mapping tracks back to original document positions cleanly.",
            "complexity": "Medium",
            "cpu_overhead": "<1 ms/doc",
            "validation_method": "Controlled OCR-perturbation benchmark on validation docs.",
            "target_subphase": "2.5.3",
        },
        {
            "id": "REC-07",
            "priority": "P1",
            "title": "Temperature calibration & entity threshold tuning to reduce 6.89% negative FPR",
            "observed_problem": (
                f"Reliable negative FPR is {neg['reliable_negatives']['fpr']*100:.2f}% "
                f"({neg['reliable_negatives']['fp_documents']}/{neg['reliable_negatives']['documents']}) vs 0.98% baseline; "
                f"overall false positives = {summaries['per_entity_analysis']['reconciliation']['fp']}."
            ),
            "supporting_evidence": "Confidence diagnostics show lower mean/min softmax probabilities on no-overlap FPs than exact TPs.",
            "affected_entities": list(PII_ENTITY_TYPES),
            "affected_error_count": summaries["per_entity_analysis"]["reconciliation"]["fp"],
            "proposed_solution": "Fit temperature scaling / per-entity min-confidence thresholds on validation OOF predictions.",
            "expected_benefit": "Reduces false positives on benign documents while preserving high recall on TPs.",
            "false_positive_risk": "Over-aggressive thresholding can erode recall on long-tail entities; monitor per-entity P/R trade-off curve.",
            "complexity": "Medium",
            "cpu_overhead": "Negligible",
            "validation_method": "Validation calibration ECE + reliable negative FPR target verification.",
            "target_subphase": "2.5.4",
        },
        {
            "id": "REC-08",
            "priority": "P2",
            "title": "Standalone positive-entity overfit unit verification & Gretel Finance FP suppression",
            "observed_problem": (
                f"original_positive_entity_diagnostic_completed=false; Gretel Finance trails Nemotron by "
                f"{src['nemotron_minus_gretel_micro_f1_pp']} pp micro-F1."
            ),
            "supporting_evidence": "Cell 8 ran 1k/200 verification instead; Gretel EMAIL/ADDRESS/PERSON suffer FP noise on finance headers/orgs.",
            "affected_entities": ["PERSON", "EMAIL", "ADDRESS"],
            "affected_error_count": src["sources"].get("gretel_finance", {}).get("overall", {}).get("fp", 0),
            "proposed_solution": "Address org/email FP patterns with Phase 2.5.2/2.5.4 rules + document calibration impact.",
            "expected_benefit": "Closes Gretel Finance precision gap without extra training cost.",
            "false_positive_risk": "Low with conservative validation.",
            "complexity": "Low-Medium",
            "cpu_overhead": "Negligible",
            "validation_method": "Source-stratified validation metrics.",
            "target_subphase": "2.5.2 / 2.5.4",
        },
        {
            "id": "REC-09",
            "priority": "Deferred",
            "title": "DistilBERT fine-tuning / architecture retraining or multi-lingual expansion",
            "observed_problem": "General domain shift outside English synthetic PII.",
            "supporting_evidence": "Non-hybrid CPU retraining would not yield higher ROI before hybrid rules, BIO decoding, and calibration are exhausted.",
            "affected_entities": list(PII_ENTITY_TYPES),
            "affected_error_count": None,
            "proposed_solution": "Defer retraining until Phase 2.5.5 independent held-out evaluation proves hybrid+decoding+calibration insufficient.",
            "expected_benefit": "Avoids premature retraining before diagnostic pipeline bottlenecks are closed.",
            "false_positive_risk": "N/A",
            "complexity": "High",
            "cpu_overhead": "None",
            "validation_method": "Phase 2.5.5 gate review.",
            "target_subphase": "Deferred (post-2.5.5 if needed)",
        },
    ]

    return {
        "priority_summary": dict(Counter(it["priority"] for it in items)),
        "recommendations": items,
    }


def _recompute_win_tokens_with_confidence(
    win_preds: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mirror aggregate_window_predictions_to_document EXACTLY while attaching winning-token confidences."""
    if not win_preds:
        return [], {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0, "token_probs": []}

    # Track per doc token all overlapping predictions for disagreement measurement
    tok_all_preds: dict[int, list[int]] = defaultdict(list)
    tok_edge_flags: dict[int, bool] = {}
    tok_choices: dict[int, tuple[float, int, int, tuple[int, int], float, float, int]] = {}
    max_doc_tok = -1

    for w in win_preds:
        w_idx = int(w["window_index"])
        c_start = int(w["content_start_token"])
        c_end = int(w["content_end_token"])
        midpoint = 0.5 * (c_start + c_end - 1)
        doc_indices = w["doc_token_indices"]
        pred_ids = w["pred_label_ids"]
        pred_probs = w["pred_probs"]
        o_probs = w["o_probs"]
        offsets = list(zip(w["token_char_starts"], w["token_char_ends"]))

        for seq_pos, (d_idx, lid, p_prob, o_prob, (st, en)) in enumerate(
            zip(doc_indices, pred_ids, pred_probs, o_probs, offsets)
        ):
            d_i = int(d_idx)
            if d_i < 0 or int(st) >= int(en):
                continue
            max_doc_tok = max(max_doc_tok, d_i)
            tok_all_preds[d_i].append(int(lid))
            near_edge = (seq_pos - c_start) < 8 or (c_end - 1 - seq_pos) < 8
            if d_i not in tok_edge_flags:
                tok_edge_flags[d_i] = near_edge
            score = (abs(d_i - midpoint), w_idx)
            prev = tok_choices.get(d_i)
            if prev is None or score < (prev[0], prev[1]):
                tok_choices[d_i] = (score[0], score[1], int(lid), (int(st), int(en)), float(p_prob), float(o_prob), seq_pos)
                tok_edge_flags[d_i] = near_edge

    if max_doc_tok < 0:
        return [], {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0, "token_probs": []}

    doc_offsets: list[tuple[int, int]] = [(0, 0)] * (max_doc_tok + 1)
    doc_pred_ids: list[int] = [0] * (max_doc_tok + 1)
    doc_pred_probs: list[float] = [1.0] * (max_doc_tok + 1)
    doc_o_probs: list[float] = [1.0] * (max_doc_tok + 1)
    doc_in_overlap: list[bool] = [False] * (max_doc_tok + 1)
    doc_disagree: list[bool] = [False] * (max_doc_tok + 1)
    doc_near_edge: list[bool] = [False] * (max_doc_tok + 1)

    overlap_tokens = 0
    disagree_tokens = 0
    for d_i, (_, _, lid, off, p_prob, o_prob, _) in tok_choices.items():
        doc_offsets[d_i] = off
        doc_pred_ids[d_i] = lid
        doc_pred_probs[d_i] = p_prob
        doc_o_probs[d_i] = o_prob
        all_p = tok_all_preds.get(d_i, [])
        if len(all_p) >= 2:
            doc_in_overlap[d_i] = True
            overlap_tokens += 1
            if len(set(all_p)) > 1:
                doc_disagree[d_i] = True
                disagree_tokens += 1
        doc_near_edge[d_i] = bool(tok_edge_flags.get(d_i, False))

    # Replay decode_doc_bio_tokens token grouping identically so spans match 1-to-1 with token confidence
    spans, bio_stats = decode_doc_bio_tokens(doc_offsets, doc_pred_ids)
    # Count edge vs interior raw invalid BIO transitions
    prev_raw = "O"
    edge_invalid = 0
    interior_invalid = 0
    span_tok_indices: list[list[int]] = []
    cur_toks: list[int] = []
    active_lbl: str | None = None
    for d_i, (lid, (st, en)) in enumerate(zip(doc_pred_ids, doc_offsets)):
        if lid == IGNORE_LABEL_ID or lid < 0 or st >= en:
            if active_lbl is not None:
                span_tok_indices.append(cur_toks)
                cur_toks = []
                active_lbl = None
            prev_raw = "O"
            continue
        tag = ID_TO_LABEL[int(lid)]
        if not is_valid_bio_transition(prev_raw, tag):
            if doc_near_edge[d_i] or doc_in_overlap[d_i]:
                edge_invalid += 1
            else:
                interior_invalid += 1
        prev_raw = tag
        if tag == "O":
            if active_lbl is not None:
                span_tok_indices.append(cur_toks)
                cur_toks = []
                active_lbl = None
            continue
        prefix, ent = tag[:2], tag[2:]
        if prefix == "B-" or active_lbl != ent:
            if active_lbl is not None:
                span_tok_indices.append(cur_toks)
            active_lbl = ent
            cur_toks = [d_i]
        else:
            cur_toks.append(d_i)
    if active_lbl is not None:
        span_tok_indices.append(cur_toks)

    assert len(spans) == len(span_tok_indices), "Span/token confidence alignment mismatch!"
    for sp, toks in zip(spans, span_tok_indices):
        probs_sp = [doc_pred_probs[ti] for ti in toks]
        sp["mean_conf"] = round(sum(probs_sp) / len(probs_sp), 6)
        sp["min_conf"] = round(min(probs_sp), 6)
        sp["token_len"] = len(toks)
        sp["in_overlap_zone"] = any(doc_in_overlap[ti] for ti in toks)
        sp["overlap_disagreement"] = any(doc_disagree[ti] for ti in toks)
        sp["near_window_edge"] = any(doc_near_edge[ti] for ti in toks)

    bio_stats.update(
        {
            "overlap_tokens": overlap_tokens,
            "overlap_zone_disagreement_tokens": disagree_tokens,
            "edge_invalid_bio_transitions": edge_invalid,
            "interior_invalid_bio_transitions": interior_invalid,
            "doc_offsets": doc_offsets,
            "doc_o_probs": doc_o_probs,
            "doc_in_overlap": doc_in_overlap,
            "doc_disagree": doc_disagree,
            "doc_near_edge": doc_near_edge,
        }
    )
    return spans, bio_stats


def run_validation_error_analysis_pipeline(
    *,
    data_dir: Path | None = None,
    model_dir: Path | None = None,
    output_dir: Path | None = None,
    cpu_threads: int = 2,
    batch_size: int = 16,
    sort_by_length: bool = True,
) -> dict[str, Any]:
    """Execute complete Phase 2.5.1 CPU validation reproduction and error analysis cleanly."""
    from ml.pii.error_plots import generate_error_analysis_plots

    root_data = (data_dir or PII_DATA_DIR).resolve()
    ckpt_dir = (model_dir or (PII_MODELS_DIR / "full/best_model")).resolve()
    out_dir = (output_dir or (root_data / DEFAULT_ANALYSIS_SUBDIR)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-flight integrity verification (frozen test untouched!)
    pre_fp = json.loads((root_data / "reports/preprocessing_fingerprints.json").read_text(encoding="utf-8"))
    actual_weights_sha = sha256_file_stream(ckpt_dir / "model.safetensors")
    if actual_weights_sha != EXPECTED_FULL_WEIGHTS_SHA256:
        raise ValueError(f"Weights SHA-256 mismatch: {actual_weights_sha}")
    actual_train_sha = sha256_file_stream(root_data / "processed/train.parquet")
    actual_val_sha = sha256_file_stream(root_data / "processed/validation.parquet")
    actual_frozen_sha = sha256_file_stream(root_data / "reports/frozen_test_manifest.json")
    assert actual_train_sha == pre_fp["train_parquet_sha256"]
    assert actual_val_sha == pre_fp["validation_parquet_sha256"]
    assert actual_frozen_sha == EXPECTED_PHASE22_HASHES["reports/frozen_test_manifest.json"]
    stage1_active = json.loads((Path("models/active_model.json")).read_text(encoding="utf-8"))

    # 2. Load model once on CPU FP32 + validation dataset ONLY
    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)
    loaded = load_verified_imported_pii_model(
        ckpt_dir, cpu_threads=cpu_threads, expected_weights_sha256=EXPECTED_FULL_WEIGHTS_SHA256
    )
    model = loaded["model"]
    model.eval()

    val_ds = load_pii_window_dataset(split="validation", subset="full", data_dir=root_data)
    if sort_by_length:
        order = sorted(range(len(val_ds)), key=lambda i: int(val_ds[i]["sequence_length"]), reverse=True)
        eval_ds: Any = Subset(val_ds, order)
    else:
        eval_ds = val_ds
    val_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, collate_fn=PIIDynamicCollator(0))

    # Load ONLY validation split from validated_records.parquet (never access test rows!)
    val_df = pd.read_parquet(
        root_data / "interim/validated_records.parquet",
        columns=[
            "document_id",
            "split",
            "source_key",
            "document_type",
            "domain",
            "is_negative",
            "text",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    val_df = val_df[val_df["split"] == "validation"].copy()
    gt_by_doc: dict[str, dict[str, Any]] = {}
    for row in val_df.to_dict("records"):
        did = str(row["document_id"])
        gt_by_doc[did] = {
            "document_id": did,
            "source_key": str(row["source_key"]),
            "document_type": str(row["document_type"]),
            "domain": str(row["domain"]),
            "is_negative": bool(row["is_negative"]),
            "text": str(row["text"]),
            "canonical_spans": json.loads(row["canonical_spans_json"]),
            "unsupported_spans": json.loads(row["unsupported_spans_json"]),
            "missing_categories": json.loads(row["missing_categories_json"]),
        }

    # 3. Single-pass CPU FP32 validation forward pass
    total_loss_sum = 0.0
    total_sup_tokens = 0
    per_doc_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gt_bio_counts: Counter[str] = Counter()
    gold_tok_probs_map: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for b_idx, batch in enumerate(val_loader):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            allowed_masks = batch["allowed_label_masks"]
            sup_mask = batch["supervision_mask"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Non-finite logits encountered during validation pass.")

            loss_sum, sup_cnt = compute_partial_label_loss(logits, allowed_masks, sup_mask, reduction="sum")
            total_loss_sum += float(loss_sum.item())
            total_sup_tokens += sup_cnt

            probs = torch.softmax(logits, dim=-1)
            pred_ids_t = logits.argmax(dim=-1)
            pred_probs_t = probs.gather(-1, pred_ids_t.unsqueeze(-1)).squeeze(-1)
            o_probs_t = probs[:, :, 0]

            b_rows = batch["bio_labels"].tolist()
            s_rows = sup_mask.tolist()
            pred_ids_rows = pred_ids_t.tolist()
            pred_probs_rows = pred_probs_t.tolist()
            o_probs_rows = o_probs_t.tolist()
            probs_np = probs

            for row_i, meta in enumerate(batch["metadata"]):
                sl = int(meta["sequence_length"])
                did = str(meta["document_id"])
                d_idxs = meta["doc_token_indices"][:sl]
                for tok_pos in range(sl):
                    b_id = b_rows[row_i][tok_pos]
                    if s_rows[row_i][tok_pos] == 1 and b_id != IGNORE_LABEL_ID:
                        gt_bio_counts[ID_TO_LABEL[b_id]] += 1
                        if b_id > 0 and d_idxs[tok_pos] >= 0:
                            gold_tok_probs_map[did][int(d_idxs[tok_pos])] = (
                                float(o_probs_rows[row_i][tok_pos]),
                                float(probs_np[row_i, tok_pos, b_id].item()),
                            )

                per_doc_windows[did].append(
                    {
                        "window_index": meta["window_index"],
                        "num_windows": meta["num_windows"],
                        "content_start_token": meta["content_start_token"],
                        "content_end_token": meta["content_end_token"],
                        "doc_token_indices": d_idxs,
                        "token_char_starts": meta["token_char_starts"][:sl],
                        "token_char_ends": meta["token_char_ends"][:sl],
                        "pred_label_ids": pred_ids_rows[row_i][:sl],
                        "pred_probs": pred_probs_rows[row_i][:sl],
                        "o_probs": o_probs_rows[row_i][:sl],
                    }
                )
            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == len(val_loader):
                print(
                    f"CPU validation progress: batch {b_idx + 1}/{len(val_loader)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    inference_seconds = round(time.perf_counter() - t0, 3)
    rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    val_loss = round(total_loss_sum / max(1, total_sup_tokens), 6)

    # 4. Per-document aggregation, reproduction parity check, structural enrichment, and baseline run
    doc_records_eval: list[dict[str, Any]] = []
    doc_analyses: list[dict[str, Any]] = []
    doc_baselines: list[dict[str, Any]] = []
    agg_bio = {
        "total_tokens": 0,
        "total_non_o_tokens": 0,
        "raw_invalid_bio_transitions": 0,
        "overlap_tokens": 0,
        "overlap_zone_disagreement_tokens": 0,
        "edge_invalid_bio_transitions": 0,
        "interior_invalid_bio_transitions": 0,
    }
    agg_tag_counts: Counter[str] = Counter()

    for did, gt in gt_by_doc.items():
        win_preds = per_doc_windows[did]
        # Verify official decoder output matches confidence-enriched decoder bit-for-bit on spans!
        official_spans, off_bio = aggregate_window_predictions_to_document(win_preds)
        pred_spans, bio_st = _recompute_win_tokens_with_confidence(win_preds)
        assert [
            (s["start"], s["end"], s["label"]) for s in official_spans
        ] == [(s["start"], s["end"], s["label"]) for s in pred_spans], f"Span parity drift in {did}!"

        agg_bio["total_tokens"] += bio_st["total_tokens"]
        agg_bio["total_non_o_tokens"] += bio_st["total_non_o_tokens"]
        agg_bio["raw_invalid_bio_transitions"] += bio_st["raw_invalid_bio_transitions"]
        agg_bio["overlap_tokens"] += bio_st["overlap_tokens"]
        agg_bio["overlap_zone_disagreement_tokens"] += bio_st["overlap_zone_disagreement_tokens"]
        agg_bio["edge_invalid_bio_transitions"] += bio_st["edge_invalid_bio_transitions"]
        agg_bio["interior_invalid_bio_transitions"] += bio_st["interior_invalid_bio_transitions"]
        agg_tag_counts.update(off_bio.get("tag_counts", {}))

        doc_offsets = bio_st["doc_offsets"]
        doc_in_ov = bio_st["doc_in_overlap"]
        doc_disagree = bio_st["doc_disagree"]
        doc_near_edge = bio_st["doc_near_edge"]
        text = gt["text"]

        # Enrich gold and pred spans strictly with anonymized non-PII structural features in RAM
        enriched_gold = []
        for g in gt["canonical_spans"]:
            gst, gen, glbl = int(g["start"]), int(g["end"]), str(g["label"])
            toks_g = [ti for ti, (ts, te) in enumerate(doc_offsets) if te > gst and ts < gen and ts < te]
            num_w = int(win_preds[0]["num_windows"])
            if num_w == 1:
                wpos = "single_window_near_edge" if any(doc_near_edge[ti] for ti in toks_g) else "single_window_interior"
            elif any(doc_in_ov[ti] for ti in toks_g):
                wpos = "multi_window_in_overlap"
            elif any(doc_near_edge[ti] for ti in toks_g):
                wpos = "multi_window_near_edge"
            else:
                wpos = "multi_window_interior"

            g_prob_entries = [gold_tok_probs_map[did][ti] for ti in toks_g if ti in gold_tok_probs_map[did]]
            mean_o = round(sum(x[0] for x in g_prob_entries) / len(g_prob_entries), 6) if g_prob_entries else None
            mean_true = round(sum(x[1] for x in g_prob_entries) / len(g_prob_entries), 6) if g_prob_entries else None

            st_tags = extract_span_structural_tags(text, gst, gen, glbl)
            enriched_gold.append(
                {
                    **dict(g),
                    "start": gst,
                    "end": gen,
                    "label": glbl,
                    "token_len": len(toks_g),
                    "window_pos": wpos,
                    "overlap_disagreement": any(doc_disagree[ti] for ti in toks_g),
                    "mean_o_prob_on_gold_tokens": mean_o,
                    "mean_true_tag_prob_on_gold_tokens": mean_true,
                    "struct": st_tags,
                    "secondary_tags": {
                        "near_window_boundary": any(doc_near_edge[ti] for ti in toks_g),
                        "crosses_overlap_disagreement": any(doc_disagree[ti] for ti in toks_g),
                        "tokenization_subword_boundary": (st_tags["boundary_adjacent_punct"] or st_tags["trailing_punct"]),
                        "context_missing_cue": not st_tags["has_relevant_label_cue"],
                    },
                }
            )

        enriched_preds = []
        for p in pred_spans:
            st_tags = extract_span_structural_tags(text, p["start"], p["end"], p["label"])
            enriched_preds.append(
                {
                    **p,
                    "struct": st_tags,
                    "secondary_tags": {
                        "near_window_boundary": bool(p.get("near_window_edge")),
                        "crosses_overlap_disagreement": bool(p.get("overlap_disagreement")),
                        "tokenization_subword_boundary": (st_tags["boundary_adjacent_punct"] or st_tags["trailing_punct"]),
                        "context_missing_cue": not st_tags["has_relevant_label_cue"],
                    },
                }
            )

        rec_eval = {
            "document_id": did,
            "source_key": gt["source_key"],
            "is_negative": gt["is_negative"],
            "num_windows": int(win_preds[0]["num_windows"]),
            "total_tokens": bio_st["total_tokens"],
            "canonical_spans": enriched_gold,
            "unsupported_spans": gt["unsupported_spans"],
            "missing_categories": gt["missing_categories"],
            "predicted_spans": enriched_preds,
        }
        doc_records_eval.append(rec_eval)
        doc_analyses.append(classify_document_errors(rec_eval))

        base_spans = predict_deterministic_pii(text)
        doc_baselines.append(
            {
                "document_id": did,
                "canonical_spans": gt["canonical_spans"],
                "unsupported_spans": gt["unsupported_spans"],
                "missing_categories": gt["missing_categories"],
                "neural_spans": official_spans,
                "baseline_spans": base_spans,
            }
        )

    agg_bio["tag_counts"] = dict(agg_tag_counts)
    reproduced_metrics = evaluate_corpus_predictions(doc_records_eval, bio_diagnostics=agg_bio)
    reproduced_metrics["validation_loss"] = val_loss
    reproduced_metrics["supervised_tokens"] = total_sup_tokens
    reproduced_metrics["eval_seconds"] = inference_seconds
    reproduced_metrics["avg_latency_ms_per_doc"] = round((inference_seconds * 1000.0) / len(doc_records_eval), 3)

    # Compare against Colab full_validation_metrics.json
    colab_metrics = json.loads((PII_MODELS_DIR / "full/full_validation_metrics.json").read_text(encoding="utf-8"))
    validation_reproduction = {
        "verification": {
            "weights_sha256": actual_weights_sha,
            "train_parquet_sha256": actual_train_sha,
            "validation_parquet_sha256": actual_val_sha,
            "frozen_test_manifest_sha256": actual_frozen_sha,
            "stage1_active_model": stage1_active["active_model_version"],
            "cpu_threads": loaded["metadata"]["cpu_threads"],
            "batch_size": batch_size,
            "sort_by_length": sort_by_length,
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_peak_mb": rss_peak_mb,
            "validation_documents": len(doc_records_eval),
            "validation_windows": len(val_ds),
        },
        "local_cpu_metrics": reproduced_metrics,
        "colab_gpu_metrics": {
            "precision": colab_metrics["overall"]["precision"],
            "recall": colab_metrics["overall"]["recall"],
            "micro_f1": colab_metrics["overall"]["micro_f1"],
            "macro_f1": colab_metrics["overall"]["macro_f1"],
            "tp": colab_metrics["overall"]["tp"],
            "fp": colab_metrics["overall"]["fp"],
            "fn": colab_metrics["overall"]["fn"],
            "partial_f1": colab_metrics["overall"]["partial_span"]["f1"],
            "unscorable": colab_metrics["overall"]["unscorable_predictions"]["total"],
            "validation_loss": colab_metrics["validation_loss"],
        },
        "cpu_minus_colab_deltas": {
            "precision_delta": round(reproduced_metrics["overall"]["precision"] - colab_metrics["overall"]["precision"], 6),
            "recall_delta": round(reproduced_metrics["overall"]["recall"] - colab_metrics["overall"]["recall"], 6),
            "micro_f1_delta": round(reproduced_metrics["overall"]["micro_f1"] - colab_metrics["overall"]["micro_f1"], 6),
            "macro_f1_delta": round(reproduced_metrics["overall"]["macro_f1"] - colab_metrics["overall"]["macro_f1"], 6),
            "tp_delta": reproduced_metrics["overall"]["tp"] - colab_metrics["overall"]["tp"],
            "fp_delta": reproduced_metrics["overall"]["fp"] - colab_metrics["overall"]["fp"],
            "fn_delta": reproduced_metrics["overall"]["fn"] - colab_metrics["overall"]["fn"],
            "validation_loss_delta": round(val_loss - colab_metrics["validation_loss"], 6),
        },
    }

    per_entity_analysis = aggregate_per_entity_analysis(doc_analyses)
    priority_entities = analyze_priority_entities(doc_analyses)
    source_analysis = analyze_sources_and_composition(doc_analyses)
    window_analysis = analyze_window_boundaries(
        doc_analyses,
        {
            "total_tokens": agg_bio["total_tokens"],
            "overlap_tokens": agg_bio["overlap_tokens"],
            "overlap_zone_disagreement_tokens": agg_bio["overlap_zone_disagreement_tokens"],
            "overlap_disagreement_rate": round(
                _safe_div(agg_bio["overlap_zone_disagreement_tokens"], agg_bio["overlap_tokens"]), 6
            ),
            "raw_invalid_bio_transitions": agg_bio["raw_invalid_bio_transitions"],
            "edge_invalid_bio_transitions": agg_bio["edge_invalid_bio_transitions"],
            "interior_invalid_bio_transitions": agg_bio["interior_invalid_bio_transitions"],
        },
    )
    annotation_coverage = analyze_annotation_coverage(doc_analyses)
    negative_analysis = analyze_negative_documents(doc_analyses)
    confidence_analysis = analyze_confidence_diagnostics(doc_analyses)
    baseline_comp = analyze_baseline_complementarity(doc_baselines)

    all_summaries = {
        "validation_reproduction": validation_reproduction,
        "per_entity_analysis": per_entity_analysis,
        "priority_entities": priority_entities,
        "source_wise_analysis": source_analysis,
        "window_boundary_analysis": window_analysis,
        "annotation_coverage_analysis": annotation_coverage,
        "negative_document_analysis": negative_analysis,
        "confidence_diagnostics": confidence_analysis,
        "baseline_complementarity": baseline_comp,
    }
    improvement_plan = build_reliability_improvement_plan(all_summaries)

    report_payloads: dict[str, Any] = {
        "validation_reproduction.json": validation_reproduction,
        "per_entity_error_analysis.json": {**per_entity_analysis, "priority_entities": priority_entities},
        "error_taxonomy_summary.json": per_entity_analysis["error_taxonomy"],
        "source_wise_analysis.json": source_analysis,
        "window_boundary_analysis.json": window_analysis,
        "annotation_coverage_analysis.json": annotation_coverage,
        "negative_document_analysis.json": negative_analysis,
        "confidence_diagnostics.json": confidence_analysis,
        "baseline_complementarity.json": baseline_comp,
        "reliability_improvement_priorities.json": improvement_plan,
    }

    for fname, payload in report_payloads.items():
        assert_privacy_safe_payload(payload, path=fname)
        (out_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_path = generate_error_analysis_plots(report_payloads, out_dir / "error_analysis_plots.png")
    return {"output_dir": str(out_dir), "reports": sorted(report_payloads.keys()), "plot_path": str(plot_path), **all_summaries, "improvement_plan": improvement_plan}
