"""Focused Phase 2.5.1 validation error-analysis unit and privacy tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.pii.dataset import load_pii_window_dataset
from ml.pii.error_analysis import (
    _recompute_win_tokens_with_confidence,
    aggregate_per_entity_analysis,
    analyze_annotation_coverage,
    analyze_baseline_complementarity,
    analyze_confidence_diagnostics,
    analyze_negative_documents,
    analyze_priority_entities,
    analyze_sources_and_composition,
    analyze_window_boundaries,
    assert_privacy_safe_payload,
    build_reliability_improvement_plan,
    classify_document_errors,
    extract_span_structural_tags,
    wilson_ci_95,
)
from ml.pii.error_plots import generate_error_analysis_plots


def test_exact_matching_boundary_wrong_category_fragmentation_and_reconciliation():
    # Doc 1: 1 exact TP, 1 starts_too_late, 1 ends_too_early, 1 entity_fragmentation,
    # 1 incorrect_category_exact_span (PASSPORT gold -> ID_NUMBER pred), 1 unscorable_unsupported
    doc1 = classify_document_errors(
        {
            "document_id": "d1",
            "source_key": "gretel_finance",
            "is_negative": False,
            "num_windows": 2,
            "total_tokens": 410,
            "canonical_spans": [
                {"start": 0, "end": 10, "label": "EMAIL", "token_len": 3, "window_pos": "multi_window_interior"},
                {"start": 20, "end": 35, "label": "PHONE", "token_len": 4, "window_pos": "multi_window_near_edge"},
                {"start": 40, "end": 55, "label": "ADDRESS", "token_len": 5, "window_pos": "multi_window_in_overlap"},
                {"start": 60, "end": 75, "label": "PERSON", "token_len": 3, "window_pos": "multi_window_interior"},
                {"start": 80, "end": 90, "label": "PASSPORT", "token_len": 2, "window_pos": "multi_window_interior"},
            ],
            "predicted_spans": [
                {"start": 0, "end": 10, "label": "EMAIL", "mean_conf": 0.99, "min_conf": 0.97},
                {"start": 22, "end": 35, "label": "PHONE", "mean_conf": 0.85, "min_conf": 0.80},
                {"start": 40, "end": 50, "label": "ADDRESS", "mean_conf": 0.81, "min_conf": 0.72},
                {"start": 60, "end": 66, "label": "PERSON", "mean_conf": 0.78, "min_conf": 0.70},
                {"start": 67, "end": 75, "label": "PERSON", "mean_conf": 0.79, "min_conf": 0.74},
                {"start": 80, "end": 90, "label": "ID_NUMBER", "mean_conf": 0.65, "min_conf": 0.61},
                {"start": 100, "end": 108, "label": "PERSON", "mean_conf": 0.88, "min_conf": 0.82},
            ],
            "unsupported_spans": [{"start": 100, "end": 108, "source_label": "company"}],
            "missing_categories": [],
        }
    )
    assert doc1["exact_tp"] == 1
    assert doc1["exact_fn"] == 4
    assert doc1["exact_fp"] == 5
    assert doc1["unscorable_unsupported"] == 1

    # Doc 2: 1 incorrect_merging (2 gold ADDRESS merged into 1 pred), 1 completely_missed CREDIT_CARD, 1 unscorable_missing PASSPORT
    doc2 = classify_document_errors(
        {
            "document_id": "d2",
            "source_key": "nemotron_pii",
            "is_negative": False,
            "num_windows": 1,
            "total_tokens": 90,
            "canonical_spans": [
                {"start": 5, "end": 15, "label": "ADDRESS", "token_len": 2, "window_pos": "single_window_interior"},
                {"start": 16, "end": 28, "label": "ADDRESS", "token_len": 2, "window_pos": "single_window_interior"},
                {"start": 50, "end": 66, "label": "CREDIT_CARD", "token_len": 4, "window_pos": "single_window_interior", "mean_o_prob_on_gold_tokens": 0.91, "mean_true_tag_prob_on_gold_tokens": 0.05},
            ],
            "predicted_spans": [
                {"start": 5, "end": 28, "label": "ADDRESS", "mean_conf": 0.74, "min_conf": 0.62},
                {"start": 80, "end": 88, "label": "PASSPORT", "mean_conf": 0.90, "min_conf": 0.88},
            ],
            "unsupported_spans": [],
            "missing_categories": ["PASSPORT"],
        }
    )
    assert doc2["unscorable_missing"] == 1

    agg = aggregate_per_entity_analysis([doc1, doc2])
    rec = agg["reconciliation"]
    assert rec["exact_reconciled"] is True
    assert rec["tp"] == 1
    assert rec["fp"] == 6
    assert rec["fn"] == 7
    assert rec["unscorable_total"] == 2
    assert agg["error_taxonomy"]["fn_primary_counts"]["starts_too_late"] == 1
    assert agg["error_taxonomy"]["fn_primary_counts"]["ends_too_early"] == 1
    assert agg["error_taxonomy"]["fn_primary_counts"]["entity_fragmentation"] == 1
    assert agg["error_taxonomy"]["fn_primary_counts"]["incorrect_merging"] == 2
    assert agg["error_taxonomy"]["fn_primary_counts"]["incorrect_category_exact_span"] == 1
    assert agg["error_taxonomy"]["fn_primary_counts"]["completely_missed"] == 1
    assert agg["error_taxonomy"]["wrong_category_confusion_matrix"]["PASSPORT"]["ID_NUMBER"] == 1
    # Per-entity partial-span F1 computed properly (PHONE partial=1 TP, ADDRESS partial > 0, etc.)
    assert agg["per_entity"]["PHONE"]["partial_span_f1"] == 1.0
    assert agg["per_entity"]["PASSPORT"]["unscorable_missing_category"] == 1


def test_source_window_negative_coverage_confidence_complementarity_and_plots(tmp_path: Path):
    rel_neg = classify_document_errors(
        {
            "document_id": "neg_rel",
            "source_key": "nemotron_pii",
            "is_negative": True,
            "num_windows": 1,
            "total_tokens": 60,
            "canonical_spans": [],
            "predicted_spans": [
                {
                    "start": 10,
                    "end": 18,
                    "label": "DOB",
                    "mean_conf": 0.62,
                    "min_conf": 0.55,
                    "struct": {"pattern_class": "date_like"},
                }
            ],
            "unsupported_spans": [],
            "missing_categories": [],
        }
    )
    res_neg = classify_document_errors(
        {
            "document_id": "neg_res",
            "source_key": "nemotron_pii",
            "is_negative": True,
            "num_windows": 1,
            "total_tokens": 70,
            "canonical_spans": [],
            "predicted_spans": [
                {"start": 5, "end": 13, "label": "PASSPORT", "mean_conf": 0.88, "min_conf": 0.84}
            ],
            "unsupported_spans": [],
            "missing_categories": ["PASSPORT"],
        }
    )
    pos_gretel = classify_document_errors(
        {
            "document_id": "pos_g",
            "source_key": "gretel_finance",
            "is_negative": False,
            "num_windows": 3,
            "total_tokens": 720,
            "canonical_spans": [
                {"start": 0, "end": 12, "label": "EMAIL", "token_len": 3, "window_pos": "multi_window_in_overlap", "overlap_disagreement": True, "mean_o_prob_on_gold_tokens": 0.82, "mean_true_tag_prob_on_gold_tokens": 0.14},
                {"start": 20, "end": 30, "label": "PASSPORT", "token_len": 2, "window_pos": "multi_window_interior", "overlap_disagreement": False},
            ],
            "predicted_spans": [
                {"start": 20, "end": 30, "label": "PASSPORT", "mean_conf": 0.96, "min_conf": 0.93},
                {"start": 40, "end": 48, "label": "PERSON", "mean_conf": 0.71, "min_conf": 0.66, "struct": {"pattern_class": "organization_or_entity_name"}},
            ],
            "unsupported_spans": [{"start": 40, "end": 48, "source_label": "company_name"}],
            "missing_categories": [],
        }
    )
    docs = [rel_neg, res_neg, pos_gretel]

    neg_rep = analyze_negative_documents(docs)
    assert neg_rep["reliable_negatives"]["documents"] == 1
    assert neg_rep["reliable_negatives"]["fpr"] == 1.0
    assert neg_rep["category_restricted_negatives"]["documents"] == 1
    assert neg_rep["category_restricted_negatives"]["fpr"] == 0.0

    cov_rep = analyze_annotation_coverage(docs)
    assert cov_rep["unscorable_total"] == 2
    assert cov_rep["by_reason"]["missing_category"] == 1
    assert cov_rep["by_reason"]["unsupported_overlap"] == 1
    assert cov_rep["official_precision"] == 0.5  # 1 TP / (1 TP + 1 FP)
    assert cov_rep["hypothetical_worst_case_sensitivity_bound"]["precision_if_all_unscorable_treated_as_fp"] == 0.25

    src_rep = analyze_sources_and_composition(docs)
    assert set(src_rep["sources"].keys()) == {"gretel_finance", "nemotron_pii"}

    win_rep = analyze_window_boundaries(docs, {"overlap_tokens": 50, "overlap_zone_disagreement_tokens": 4, "total_tokens": 850, "raw_invalid_bio_transitions": 2, "edge_invalid_bio_transitions": 1, "interior_invalid_bio_transitions": 1})
    assert win_rep["by_window_count"]["1_window"]["documents"] == 2
    assert win_rep["by_window_count"]["3plus_windows"]["documents"] == 1

    conf_rep = analyze_confidence_diagnostics(docs)
    assert conf_rep["distributions_mean_token_prob"]["tp"]["count"] == 1
    assert conf_rep["missed_gold_entities_supervised_tokens"]["predicted_o_prob_on_missed_tokens"]["count"] == 1

    prio_rep = analyze_priority_entities(docs)
    lo, hi = wilson_ci_95(1, 1)
    assert 0.0 <= lo <= hi <= 1.0 and "recall_wilson_95ci" in prio_rep["PASSPORT"]

    comp_rep = analyze_baseline_complementarity(
        [
            {
                "document_id": "pos_g",
                "canonical_spans": [{"start": 0, "end": 12, "label": "EMAIL"}, {"start": 20, "end": 30, "label": "PASSPORT"}],
                "unsupported_spans": [],
                "missing_categories": [],
                "neural_spans": [{"start": 20, "end": 30, "label": "PASSPORT"}],
                "baseline_spans": [{"start": 0, "end": 12, "label": "EMAIL"}, {"start": 70, "end": 80, "label": "ID_NUMBER"}],
            }
        ]
    )
    assert comp_rep["per_category"]["EMAIL"]["baseline_only_correct_recoverable_fn"] == 1
    assert comp_rep["per_category"]["PASSPORT"]["neural_only_correct"] == 1
    assert comp_rep["per_category"]["ID_NUMBER"]["baseline_only_scorable_fp"] == 1

    per_ent = aggregate_per_entity_analysis(docs)
    summaries = {
        "per_entity_analysis": per_ent,
        "priority_entities": prio_rep,
        "source_wise_analysis": src_rep,
        "window_boundary_analysis": win_rep,
        "negative_document_analysis": neg_rep,
        "baseline_complementarity": comp_rep,
    }
    plan = build_reliability_improvement_plan(summaries)
    assert len(plan["recommendations"]) >= 7

    payloads = {
        "per_entity_error_analysis.json": {**per_ent, "priority_entities": prio_rep},
        "error_taxonomy_summary.json": per_ent["error_taxonomy"],
        "source_wise_analysis.json": src_rep,
        "window_boundary_analysis.json": win_rep,
        "annotation_coverage_analysis.json": cov_rep,
        "negative_document_analysis.json": neg_rep,
        "confidence_diagnostics.json": conf_rep,
        "baseline_complementarity.json": comp_rep,
    }
    for k, v in payloads.items():
        assert_privacy_safe_payload(v, k)

    png_path = generate_error_analysis_plots(payloads, tmp_path / "error_analysis_plots.png")
    assert png_path.is_file() and png_path.stat().st_size > 1000


def test_confidence_window_aggregation_privacy_guard_and_validation_only():
    # Window token aggregation with overlap disagreement preserves spans + confidence cleanly
    spans, stats = _recompute_win_tokens_with_confidence(
        [
            {
                "window_index": 0,
                "num_windows": 2,
                "content_start_token": 1,
                "content_end_token": 5,
                "doc_token_indices": [-1, 0, 1, 2, 3, -1],
                "token_char_starts": [0, 0, 5, 10, 15, 0],
                "token_char_ends": [0, 4, 9, 14, 19, 0],
                "pred_label_ids": [0, 3, 4, 0, 0, 0],
                "pred_probs": [1.0, 0.9, 0.8, 0.95, 0.92, 1.0],
                "o_probs": [1.0, 0.05, 0.1, 0.95, 0.92, 1.0],
            },
            {
                "window_index": 1,
                "num_windows": 2,
                "content_start_token": 1,
                "content_end_token": 4,
                "doc_token_indices": [-1, 2, 3, 4, -1],
                "token_char_starts": [0, 10, 15, 20, 0],
                "token_char_ends": [0, 14, 19, 25, 0],
                "pred_label_ids": [0, 5, 0, 0, 0],  # disagrees with win 0 on doc_tok 2!
                "pred_probs": [1.0, 0.6, 0.99, 0.98, 1.0],
                "o_probs": [1.0, 0.3, 0.99, 0.98, 1.0],
            },
        ]
    )
    assert len(spans) == 2
    assert spans[0]["label"] == "EMAIL"
    assert spans[0]["mean_conf"] == pytest.approx(0.85, abs=1e-6)
    assert spans[0]["min_conf"] == pytest.approx(0.80, abs=1e-6)
    assert spans[1]["label"] == "PHONE"
    assert spans[1]["mean_conf"] == pytest.approx(0.60, abs=1e-6)
    assert stats["overlap_tokens"] == 2
    assert stats["overlap_zone_disagreement_tokens"] == 1

    # Structural extractor returns no raw string and handles alphabetic SWIFT/short codes safely
    tags = extract_span_structural_tags("Contact Jane@example.com.", 8, 24, "EMAIL")
    assert "example.com" not in json.dumps(tags)
    assert tags["has_at"] is True and tags["email_has_valid_domain_dot"] is True
    swift_tags = extract_span_structural_tags("BIC DEUTDEFF", 4, 12, "BANK_ACCOUNT")
    assert swift_tags["digit_count"] == 0 and swift_tags["iin_valid"] is False

    # Privacy guard fails on raw keys
    with pytest.raises(ValueError, match="Privacy violation"):
        assert_privacy_safe_payload({"nested": [{"raw_text": "secret"}]})

    # Held-out test split access fails loudly
    with pytest.raises(ValueError, match="Refusing to load non-development split"):
        load_pii_window_dataset(split="test_in_domain", subset="full")
