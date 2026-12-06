"""Domain-agnostic sparse feature transformers for DocuSafe AI Version 3 (Phase 1.7.3).

All transformers are scikit-learn compatible, stateless or fold-fitted inside Pipelines,
persist cleanly with joblib, and expose zero source/template/file/partition identifiers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

SEED = 42

# Compiled domain-agnostic patterns for structural & normalized document signals
_MONETARY_RE = re.compile(
    r"(?:[$£€¥₹]\s?\d[\d,]*(?:\.\d{1,2})?|"
    r"\b(?:USD|EUR|GBP|INR|MYR|RM|CAD|AUD)\s?\d[\d,]*(?:\.\d{1,2})?|"
    r"\b\d{1,3}(?:,\d{3})+\.\d{2}\b|"
    r"\b\d+\.\d{2}\b)",
    re.I,
)
_CURRENCY_SYM_RE = re.compile(r"(?:[$£€¥₹]|\b(?:USD|EUR|GBP|INR|MYR|RM|CAD|AUD)\b)", re.I)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
    re.I,
)
_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
_TX_REF_RE = re.compile(
    r"\b(?:[A-Z]{2,5}[-/#]?\d{4,}|#\d{4,}|(?:txn|utr|ref|inv|rcpt|auth|acct|order|voucher)[-:#\s]*[A-Z0-9]{3,})\b",
    re.I,
)
_PAYMENT_ACK_RE = re.compile(
    r"\b(?:paid|amount\s+paid|payment\s+received|received\s+from|tendered|change|cash|subtotal|thank\s+you|settled|receipt)\b",
    re.I,
)
_PAYMENT_OBL_RE = re.compile(
    r"\b(?:amount\s+due|balance\s+due|total\s+due|pay\s+by|due\s+date|remit\s+to|payable\s+to|bill\s+to|ship\s+to|net\s+\d+|please\s+pay|invoice)\b",
    re.I,
)
_CONTACT_RE = re.compile(r"\[(?:EMAIL|PHONE)\]|@|\btel\b|\bfax\b|https?://|www\.", re.I)
_KV_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 /\-]{1,28}:\s+\S")
_FORM_FIELD_RE = re.compile(
    r"(?:\[\s?\]|\(\s?\)|_{4,}|\byes\s*/?\s*no\b|\bcheck\s+if\b|\bcheck\s+here\b|\benter\s+(?:the|your|line|amount)\b|"
    r"\bpart\s+[ivx0-9]+\b|\bsection\s+[a-z0-9]+\b|\bline\s+\d+\b|\bsignature\b|\bapplicant\b)",
    re.I,
)
_SALUTATION_SIGNOFF_RE = re.compile(
    r"\b(?:dear\s+(?:mr|ms|mrs|dr|sir|madam|commissioners|[a-z]+)|sincerely|respectfully|"
    r"yours\s+truly|on\s+behalf\s+of|re:|via\s+(?:certified\s+mail|email)|very\s+truly\s+yours)\b",
    re.I,
)

STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_word_count",
    "log1p_char_count",
    "avg_word_length",
    "numeric_token_ratio",
    "uppercase_token_ratio",
    "log1p_line_count",
    "avg_words_per_line",
    "short_line_ratio",
    "monetary_per_100w",
    "currency_sym_per_100w",
    "date_per_100w",
    "percent_per_100w",
    "tx_ref_per_100w",
    "repeated_amount_ratio",
    "payment_ack_per_100w",
    "payment_obl_per_100w",
    "contact_per_100w",
    "kv_and_form_line_ratio",
    "salutation_signoff_per_100w",
)


class EarlyTextExtractor(BaseEstimator, TransformerMixin):
    """Extract the leading non-empty lines and opening tokens (headings/openers) deterministically."""

    def __init__(self, max_lines: int = 10, max_words: int = 120) -> None:
        self.max_lines = max_lines
        self.max_words = max_words

    def fit(self, X: Any, y: Any = None) -> "EarlyTextExtractor":
        return self

    def transform(self, X: list[str]) -> list[str]:
        outputs: list[str] = []
        for raw in X:
            text = raw if isinstance(raw, str) else ""
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            head_text = " ".join(lines[: self.max_lines]) if lines else text.strip()
            words = head_text.split()[: self.max_words]
            outputs.append(" ".join(words))
        return outputs


class DocumentStructureTransformer(BaseEstimator, TransformerMixin):
    """Compute domain-agnostic sparse normalized structural features from cleaned document text."""

    def fit(self, X: Any, y: Any = None) -> "DocumentStructureTransformer":
        return self

    @staticmethod
    def _featurize_one(text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            return [0.0] * len(STRUCTURAL_FEATURE_NAMES)

        tokens = text.split()
        n_words = max(1, len(tokens))
        n_chars = len(text)
        scale_100w = 100.0 / n_words

        avg_wlen = sum(len(t) for t in tokens) / n_words
        num_tokens = sum(1 for t in tokens if any(ch.isdigit() for ch in t)) / n_words
        upper_tokens = sum(1 for t in tokens if len(t) >= 2 and t.isalpha() and t.isupper()) / n_words

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        n_lines = max(1, len(lines))
        avg_words_line = n_words / n_lines
        short_lines = sum(1 for ln in lines if len(ln.split()) <= 4) / n_lines

        mon_matches = _MONETARY_RE.findall(text)
        mon_norm_vals = [re.sub(r"[^\d.]", "", m) for m in mon_matches if any(c.isdigit() for c in m)]
        val_counts = Counter(v for v in mon_norm_vals if v)
        rep_amt_ratio = (
            sum(1 for cnt in val_counts.values() if cnt >= 2) / len(val_counts)
            if val_counts
            else 0.0
        )

        curr_cnt = len(_CURRENCY_SYM_RE.findall(text))
        date_cnt = len(_DATE_RE.findall(text))
        pct_cnt = len(_PERCENT_RE.findall(text))
        tx_cnt = len(_TX_REF_RE.findall(text))
        ack_cnt = len(_PAYMENT_ACK_RE.findall(text))
        obl_cnt = len(_PAYMENT_OBL_RE.findall(text))
        contact_cnt = len(_CONTACT_RE.findall(text))
        sal_cnt = len(_SALUTATION_SIGNOFF_RE.findall(text))

        kv_or_form_lines = sum(
            1 for ln in lines if _KV_LINE_RE.match(ln) or _FORM_FIELD_RE.search(ln)
        )
        form_hits = len(_FORM_FIELD_RE.findall(text))
        kv_form_ratio = min(1.0, (kv_or_form_lines / n_lines) + 0.05 * min(10, form_hits))

        return [
            math.log1p(n_words),
            math.log1p(n_chars),
            avg_wlen,
            num_tokens,
            upper_tokens,
            math.log1p(n_lines),
            min(50.0, avg_words_line),
            short_lines,
            min(50.0, len(mon_matches) * scale_100w),
            min(50.0, curr_cnt * scale_100w),
            min(25.0, date_cnt * scale_100w),
            min(25.0, pct_cnt * scale_100w),
            min(25.0, tx_cnt * scale_100w),
            rep_amt_ratio,
            min(30.0, ack_cnt * scale_100w),
            min(30.0, obl_cnt * scale_100w),
            min(25.0, contact_cnt * scale_100w),
            kv_form_ratio,
            min(25.0, sal_cnt * scale_100w),
        ]

    def transform(self, X: list[str]) -> csr_matrix:
        if not X:
            return csr_matrix((0, len(STRUCTURAL_FEATURE_NAMES)), dtype=np.float64)
        rows = [self._featurize_one(txt) for txt in X]
        return csr_matrix(np.asarray(rows, dtype=np.float64))


V3_CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "A_word_C1.0": {
        "description": "Group A: Word TF-IDF (1,2)-grams (max 20k, min_df=2, max_df=0.95) + LR(C=1.0)",
        "use_char": False,
        "use_heading": False,
        "use_struct": False,
        "C": 1.0,
    },
    "B_word_char_C1.0": {
        "description": "Group A+B: Word TF-IDF + Char_wb TF-IDF (3,5)-grams (max 25k) + LR(C=1.0)",
        "use_char": True,
        "use_heading": False,
        "use_struct": False,
        "C": 1.0,
    },
    "C_word_head_struct_C1.0": {
        "description": "Group A+C+D: Word TF-IDF + Early-Text TF-IDF + General Structural (sparse scaled) + LR(C=1.0)",
        "use_char": False,
        "use_heading": True,
        "use_struct": True,
        "C": 1.0,
    },
    "D_all_groups_C1.0": {
        "description": "Group A+B+C+D: Word + Char_wb + Early-Text TF-IDF + General Structural + LR(C=1.0)",
        "use_char": True,
        "use_heading": True,
        "use_struct": True,
        "C": 1.0,
    },
    "B_word_char_C0.5": {
        "description": "Group A+B regularized: Word + Char_wb TF-IDF + LR(C=0.5)",
        "use_char": True,
        "use_heading": False,
        "use_struct": False,
        "C": 0.5,
    },
    "B_word_char_C2.0": {
        "description": "Group A+B relaxed: Word + Char_wb TF-IDF + LR(C=2.0)",
        "use_char": True,
        "use_heading": False,
        "use_struct": False,
        "C": 2.0,
    },
    "C_word_head_struct_C0.5": {
        "description": "Group A+C+D regularized: Word + Early-Text TF-IDF + General Structural + LR(C=0.5)",
        "use_char": False,
        "use_heading": True,
        "use_struct": True,
        "C": 0.5,
    },
    "C_word_head_struct_C2.0": {
        "description": "Group A+C+D relaxed: Word + Early-Text TF-IDF + General Structural + LR(C=2.0)",
        "use_char": False,
        "use_heading": True,
        "use_struct": True,
        "C": 2.0,
    },
    "D_all_groups_C0.5": {
        "description": "Group A+B+C+D regularized: Word + Char_wb + Early-Text + General Structural + LR(C=0.5)",
        "use_char": True,
        "use_heading": True,
        "use_struct": True,
        "C": 0.5,
    },
    "D_all_groups_C2.0": {
        "description": "Group A+B+C+D relaxed: Word + Char_wb + Early-Text + General Structural + LR(C=2.0)",
        "use_char": True,
        "use_heading": True,
        "use_struct": True,
        "C": 2.0,
    },
}


def build_v3_candidate_pipeline(candidate_key: str) -> Pipeline:
    """Construct one of the 8 bounded sparse Version 3 candidate pipelines."""
    if candidate_key not in V3_CANDIDATE_SPECS:
        raise ValueError(f"Unknown V3 candidate key: {candidate_key}")
    spec = V3_CANDIDATE_SPECS[candidate_key]

    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        lowercase=True,
    )

    transformers: list[tuple[str, Any]] = [("word", word_vec)]
    weights: dict[str, float] = {"word": 1.0}

    if spec["use_char"]:
        transformers.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=25000,
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            )
        )
        weights["char"] = 1.0

    if spec["use_heading"]:
        transformers.append(
            (
                "heading",
                Pipeline(
                    [
                        ("extract", EarlyTextExtractor(max_lines=10, max_words=120)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                max_features=6000,
                                min_df=2,
                                max_df=0.95,
                                sublinear_tf=True,
                                lowercase=True,
                            ),
                        ),
                    ]
                ),
            )
        )
        weights["heading"] = 0.7

    if spec["use_struct"]:
        transformers.append(
            (
                "struct",
                Pipeline(
                    [
                        ("extract", DocumentStructureTransformer()),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
            )
        )
        weights["struct"] = 0.35

    feat_step: Any = (
        transformers[0][1]
        if len(transformers) == 1
        else FeatureUnion(transformers, transformer_weights=weights)
    )
    clf = LogisticRegression(
        C=float(spec["C"]),
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED,
    )
    return Pipeline([("tfidf", feat_step), ("clf", clf)])
