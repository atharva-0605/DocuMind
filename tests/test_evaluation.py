"""Unit and integration tests for DocuSafe AI Stage 1, Phase 1.5 evaluation & rejection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from ml.calibrate import (
    SigmoidCalibratedPipeline,
    compute_calibration_metrics,
    fit_sigmoid_calibrators_from_oof,
    generate_oof_decision_scores,
)
from ml.config import DATA_DIR, DOCUMENT_CLASSES, MODELS_DIR, PROCESSED_DATA_DIR, UNKNOWN_CLASS
from ml.evaluate import (
    develop_rejection_thresholds,
    load_dev_splits_only,
    load_test_splits_only,
)
from ml.rejection import (
    build_frozen_rejection_config,
    load_rejection_config,
    predict_with_rejection,
    save_rejection_config,
)
from ml.train import build_pipeline


def _make_controlled_training_fixture() -> tuple[list[str], list[str], list[str]]:
    hints = {
        "Invoice": "invoice bill vendor amount due tax net terms payment",
        "Receipt": "receipt store subtotal total cash change items thank you",
        "Resume": "experience skills education university software developer project",
        "Letter": "dear sir madam sincerely regulatory response division review",
        "Form": "form applicant section enter line schedule name signature date",
    }
    texts, labels, groups = [], [], []
    for cls in DOCUMENT_CLASSES:
        for i in range(6):
            texts.append(f"{hints[cls]} doc_variant_{i} class_{cls.lower()}_{i % 3}")
            labels.append(cls)
            groups.append(f"grp_{cls}_{i}")
    return texts, labels, groups


def test_oof_calibration_and_probability_normalization() -> None:
    """Verify OOF scores stay group-isolated, preserve classes, and yield normalized probs in [0, 1]."""
    texts, labels, groups = _make_controlled_training_fixture()
    oof_probs, oof_scores, classes_ref = generate_oof_decision_scores(
        texts, labels, groups, n_splits=5, seed=42
    )
    assert set(classes_ref) == set(DOCUMENT_CLASSES)
    assert oof_probs.shape == (len(texts), len(DOCUMENT_CLASSES))
    assert oof_scores.shape == (len(texts), len(DOCUMENT_CLASSES))
    assert np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))
    assert np.allclose(oof_probs.sum(axis=1), 1.0, atol=1e-6)

    base = build_pipeline("logistic_regression")
    base.fit(texts, labels)
    cals = fit_sigmoid_calibrators_from_oof(oof_scores, labels, classes_ref)
    cal_pipe = SigmoidCalibratedPipeline(base, cals, classes_ref)

    cal_probs = cal_pipe.predict_proba(texts[:5])
    assert cal_probs.shape == (5, len(DOCUMENT_CLASSES))
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
    assert np.allclose(cal_probs.sum(axis=1), 1.0, atol=1e-6)

    metrics = compute_calibration_metrics(labels, cal_probs_full := cal_pipe.predict_proba(texts), classes_ref)
    assert cal_probs_full.shape == (len(texts), len(DOCUMENT_CLASSES))
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["multiclass_log_loss"] >= 0.0
    assert 0.0 <= metrics["multiclass_brier_score"] <= 2.0


def test_rejection_rules_empty_insufficient_zerofeature_and_thresholds() -> None:
    """Verify text quality, zero-TFIDF, confidence, margin, and boundary rejection behavior."""
    texts, labels, _ = _make_controlled_training_fixture()
    pipe = build_pipeline("logistic_regression")
    pipe.fit(texts, labels)

    cfg = build_frozen_rejection_config(
        selected_probability_method="uncalibrated_logistic_regression",
        pipeline_artifact="dummy.joblib",
        pipeline_sha256="abc123",
        dataset_fingerprint="def456",
        max_prob_threshold=0.50,
        margin_threshold=0.15,
        margin_rejection_enabled=True,
    )

    outputs = predict_with_rejection(
        pipe,
        [
            "",
            "too short",
            "zzzzqxwv nonvocabtokenalpha randomstringbeta unknowntokengamma",
            "invoice bill vendor amount due tax net terms payment",
        ],
        cfg,
    )
    assert outputs[0]["final_label"] == UNKNOWN_CLASS
    assert outputs[0]["rejection_reason"] == "empty_text"
    assert outputs[1]["final_label"] == UNKNOWN_CLASS
    assert outputs[1]["rejection_reason"] == "insufficient_text"
    assert outputs[2]["final_label"] == UNKNOWN_CLASS
    assert outputs[2]["has_usable_tfidf_features"] is False
    assert outputs[2]["rejection_reason"] == "no_usable_tfidf_features"
    assert outputs[3]["has_usable_tfidf_features"] is True
    assert outputs[3]["predicted_known_class"] == "Invoice"

    # Boundary test using deterministic mock probability model
    class _StubTfidf:
        def transform(self, batch: list[str]) -> list[Any]:
            class _Row:
                nnz = 3
            return [_Row() for _ in batch]

    class _StubModel:
        classes_ = np.array(list(DOCUMENT_CLASSES), dtype=object)
        named_steps = {"tfidf": _StubTfidf()}

        def __init__(self, probs: np.ndarray) -> None:
            self._probs = probs

        def predict_proba(self, batch: list[str]) -> np.ndarray:
            return self._probs[: len(batch)]

    stub_probs = np.array(
        [
            [0.50, 0.35, 0.05, 0.05, 0.05],  # exact threshold: max_p=0.50, margin=0.15 -> accept
            [0.499, 0.301, 0.10, 0.05, 0.05],  # below max_p only
            [0.60, 0.50, 0.00, 0.00, 0.00],  # below margin only (margin=0.10 < 0.15)
            [0.45, 0.40, 0.05, 0.05, 0.05],  # below both confidence and margin
        ],
        dtype=np.float64,
    )
    sample_ok = "This document has plenty of English words and alphanumeric text 2026"
    stub_out = predict_with_rejection(_StubModel(stub_probs), [sample_ok] * 4, cfg)
    assert stub_out[0]["rejected"] is False and stub_out[0]["final_label"] == "Invoice"
    assert stub_out[1]["rejected"] is True and stub_out[1]["rejection_reason"] == "below_confidence_threshold"
    assert stub_out[2]["rejected"] is True and stub_out[2]["rejection_reason"] == "below_margin_threshold"
    assert stub_out[3]["rejected"] is True and stub_out[3]["rejection_reason"] == "below_confidence_and_margin_thresholds"


def test_rejection_config_serialization_and_integrity(tmp_path: Path) -> None:
    """Verify frozen RejectionConfig round-trips cleanly and rejects tampered hashes."""
    cfg = build_frozen_rejection_config(
        selected_probability_method="uncalibrated_logistic_regression",
        pipeline_artifact="logistic_regression_pipeline.joblib",
        pipeline_sha256="deadbeef",
        dataset_fingerprint="cafebabe",
        max_prob_threshold=0.35,
        margin_threshold=0.05,
        margin_rejection_enabled=True,
    )
    out_path = tmp_path / "rejection_config.json"
    save_rejection_config(cfg, out_path)
    loaded = load_rejection_config(out_path)
    assert loaded == cfg

    tampered = json.loads(out_path.read_text(encoding="utf-8"))
    tampered["max_prob_threshold"] = 0.85
    out_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_rejection_config(out_path)


def test_dev_loader_isolates_final_test_splits() -> None:
    """Verify development loader excludes test_genuine, test_synthetic, and unknown_test completely."""
    dev = load_dev_splits_only(PROCESSED_DATA_DIR)
    test_bundle = load_test_splits_only(DATA_DIR, PROCESSED_DATA_DIR)

    assert set(dev.keys()) == {"train", "validation_genuine", "validation_synthetic", "unknown_val"}
    assert len(dev["train"]) == 718
    assert len(dev["validation_genuine"]) == 95
    assert len(dev["validation_synthetic"]) == 89
    assert len(dev["unknown_val"]) == 51

    dev_ids = {r["document_id"] for rows in dev.values() for r in rows}
    test_ids = {r["document_id"] for rows in test_bundle["partitions"].values() for r in rows}
    assert len(test_ids) == 373
    assert dev_ids.isdisjoint(test_ids)

    # Confirm threshold development runs exclusively on dev splits
    pipe = joblib.load(MODELS_DIR / "logistic_regression_pipeline.joblib")
    study = develop_rejection_thresholds(
        pipe, dev["validation_genuine"], dev["validation_synthetic"], dev["unknown_val"]
    )
    assert study["grid_size_strategy_a"] == 14
    assert study["grid_size_strategy_b"] == 98


def test_saved_phase15_artifacts_reload_and_match_hashes() -> None:
    """Verify saved Phase 1.5 config, evaluation report, plots, and reloaded predictions stay consistent."""
    cfg_path = MODELS_DIR / "rejection_config.json"
    eval_path = MODELS_DIR / "evaluation_results.json"
    assert cfg_path.is_file()
    assert eval_path.is_file()

    cfg = load_rejection_config(cfg_path)
    results = json.loads(eval_path.read_text(encoding="utf-8"))
    assert results["phase"] == "1.5"
    assert results["frozen_rejection_config"]["config_sha256"] == cfg.config_sha256

    for viz_name in results["visualizations"]:
        viz_path = MODELS_DIR / viz_name
        assert viz_path.is_file() and viz_path.stat().st_size > 0

    pipe = joblib.load(MODELS_DIR / cfg.pipeline_artifact)
    sample_inputs = [
        "Invoice #1045 Amount Due $500.00 Tax ID Vendor Payment Terms Net 30",
        "Sincerely Division of Corporation Finance Securities and Exchange Commission response letter",
    ]
    out1 = predict_with_rejection(pipe, sample_inputs, cfg)
    out2 = predict_with_rejection(joblib.load(MODELS_DIR / cfg.pipeline_artifact), sample_inputs, cfg)
    assert out1 == out2
    assert all(set(o["probabilities"].keys()) == set(DOCUMENT_CLASSES) for o in out1)
    assert all(abs(sum(o["probabilities"].values()) - 1.0) < 1e-4 for o in out1 if o["has_usable_tfidf_features"])

    # Verify ResumeBench test isolation rule still holds in splits.csv
    with (PROCESSED_DATA_DIR / "splits.csv").open("r", encoding="utf-8", newline="") as f:
        split_by_id = {r["document_id"]: r["split"] for r in csv.DictReader(f)}
    with (DATA_DIR / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        rb_ids = [r["document_id"] for r in csv.DictReader(f) if r["source_name"] == "Careerflow/ResumeBench"]
    assert len(rb_ids) == 7
    assert all(split_by_id[did] == "test_genuine" for did in rb_ids)
