"""Focused unit and contract tests for frozen Phase 2.5.3 independent evaluation."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

from ml.pii.error_analysis import assert_privacy_safe_payload
from ml.pii.hybrid import HybridPIIConfig
from ml.pii.independent_eval import (
    EXPECTED_PARTITION_COUNTS,
    EXPECTED_TOTAL_TEST_DOCS,
    FROZEN_HYBRID_CONFIG,
    evaluate_acceptance_criteria,
    evaluate_indian_subtype_spans,
)


def test_frozen_config_and_indian_subtype_scoring():
    # Frozen hybrid defaults match validated Phase 2.5.2 configuration exactly
    assert asdict(FROZEN_HYBRID_CONFIG) == asdict(HybridPIIConfig())
    assert FROZEN_HYBRID_CONFIG.enable_selective_email is False
    assert FROZEN_HYBRID_CONFIG.enable_person_fragment_merge is False
    assert FROZEN_HYBRID_CONFIG.enable_email_boundary_repair is True
    assert FROZEN_HYBRID_CONFIG.enable_credit_card_luhn is True
    assert FROZEN_HYBRID_CONFIG.enable_indian_pii is True
    assert sum(EXPECTED_PARTITION_COUNTS.values()) == EXPECTED_TOTAL_TEST_DOCS == 6214

    # Indian subtype evaluator handles AADHAAR, PAN_CARD, UPI_ID + zero-support safely
    sub_res = evaluate_indian_subtype_spans(
        [
            {
                "unsupported_spans": [
                    {"start": 0, "end": 14, "source_label": "AADHAAR"},
                    {"start": 20, "end": 30, "source_label": "PAN_CARD"},
                    {"start": 40, "end": 53, "source_label": "UPI_ID"},
                ],
                "neural_spans": [
                    {"label": "ID_NUMBER", "start": 0, "end": 14},
                    {"label": "EMAIL", "start": 40, "end": 53},
                ],
                "hybrid_spans": [
                    {"label": "ID_NUMBER", "subtype": "AADHAAR", "start": 0, "end": 14},
                    {"label": "ID_NUMBER", "subtype": "PAN", "start": 20, "end": 30},
                ],
                "supplemental_upi_spans": [
                    {"label": "UPI_ID", "subtype": "UPI_ID", "start": 40, "end": 53},
                ],
            }
        ]
    )
    assert sub_res["AADHAAR"]["measurable"] is True and sub_res["AADHAAR"]["f1"] == 1.0
    assert sub_res["PAN"]["measurable"] is True and sub_res["PAN"]["f1"] == 1.0
    assert sub_res["UPI_ID"]["measurable"] is True and sub_res["UPI_ID"]["f1"] == 1.0
    assert sub_res["AADHAAR"]["neural_baseline_overlap_count"] == 1
    assert sub_res["UPI_ID"]["neural_baseline_overlap_count"] == 1

    zero_res = evaluate_indian_subtype_spans([{"unsupported_spans": [], "neural_spans": [], "hybrid_spans": [], "supplemental_upi_spans": []}])
    assert zero_res["AADHAAR"]["measurable"] is False and zero_res["UPI_ID"]["measurable"] is False


def test_acceptance_criteria_selection_and_fallback_logic():
    def _mk(micro_f1: float, prec: float, em_f1: float, cc_f1: float, id_p: float, fpr: float) -> dict:
        return {
            "overall": {
                "micro_f1": micro_f1,
                "precision": prec,
                "negative_document_fpr": {"reliable_negative_fpr": fpr},
                "per_entity": {
                    "EMAIL": {"f1": em_f1},
                    "CREDIT_CARD": {"f1": cc_f1},
                    "ID_NUMBER": {"precision": id_p},
                },
            }
        }

    neural_p = {
        "test_in_domain": _mk(0.92, 0.90, 0.93, 0.89, 0.95, 0.07),
        "test_indian_stress": _mk(0.80, 0.78, 0.90, 0.85, 0.88, 0.05),
    }
    hybrid_pass = {
        "test_in_domain": _mk(0.925, 0.905, 0.95, 0.92, 0.95, 0.07),
        "test_indian_stress": _mk(0.805, 0.785, 0.90, 0.86, 0.885, 0.05),
    }
    dec_pass = evaluate_acceptance_criteria(
        neural_by_partition=neural_p,
        hybrid_by_partition=hybrid_pass,
        neural_all=_mk(0.90, 0.88, 0.92, 0.88, 0.94, 0.07),
        hybrid_all=_mk(0.905, 0.885, 0.94, 0.91, 0.94, 0.07),
        indian_subtypes={"AADHAAR": {"support": 10, "f1": 0.9}},
    )
    assert dec_pass["all_criteria_passed"] is True
    assert dec_pass["recommended_candidate"] == "hybrid_default"
    assert_privacy_safe_payload(dec_pass, "acceptance_decision")

    # Failure in negative FPR triggers fallback to original_distilbert
    hybrid_fail = {
        "test_in_domain": _mk(0.925, 0.905, 0.95, 0.92, 0.95, 0.07),
        "test_indian_stress": _mk(0.805, 0.785, 0.90, 0.86, 0.885, 0.05),
    }
    dec_fail = evaluate_acceptance_criteria(
        neural_by_partition=neural_p,
        hybrid_by_partition=hybrid_fail,
        neural_all=_mk(0.90, 0.88, 0.92, 0.88, 0.94, 0.07),
        hybrid_all=_mk(0.905, 0.885, 0.94, 0.91, 0.94, 0.12),
        indian_subtypes={"AADHAAR": {"support": 10, "f1": 0.9}},
    )
    assert dec_fail["all_criteria_passed"] is False
    assert dec_fail["recommended_candidate"] == "original_distilbert"
