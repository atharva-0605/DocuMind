"""Unit and integration tests for DocuSafe AI Stage 1, Phase 1.5.1 V2 reliability & deployment readiness."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pytest

from ml.calibrate import (
    TemperatureScaledPipeline,
    _stable_softmax,
    fit_temperature_from_oof,
)
from ml.config import DOCUMENT_CLASSES, MODELS_DIR, PROCESSED_DATA_DIR, UNKNOWN_CLASS
from ml.evaluate import load_dev_splits_only
from ml.improve_v2 import (
    CANDIDATE_SPECS,
    SOURCE_HOLDOUT_SPLITS,
    build_candidate_pipeline,
    verify_v1_baseline_intact,
)
from ml.rejection import (
    build_frozen_rejection_config,
    build_training_similarity_index,
    compute_familiarity_scores,
    compute_vocabulary_coverage,
    load_verified_predictor,
    predict_documents,
    predict_with_rejection,
    save_rejection_config,
)


def _toy_training_records() -> list[dict[str, str]]:
    vocab = {
        "Invoice": "invoice bill vendor amount due tax net terms subtotal",
        "Receipt": "receipt store subtotal total cash change items merchant",
        "Resume": "experience skills education university software developer project",
        "Letter": "dear sir madam sincerely regulatory response division review",
        "Form": "form applicant section enter line schedule name signature",
    }
    recs: list[dict[str, str]] = []
    for cls in DOCUMENT_CLASSES:
        for i in range(4):
            recs.append(
                {
                    "document_id": f"{cls[:3].lower()}_{i}",
                    "label": cls,
                    "group_id": f"grp_{cls}_{i}",
                    "data_origin": "synthetic" if cls in ("Invoice", "Resume") else "genuine",
                    "cleaned_text": f"{vocab[cls]} sample_{cls.lower()}_{i}",
                }
            )
    return recs


def test_source_holdout_disjointness_and_all_five_classes() -> None:
    """Verify every V2 source-held-out configuration keeps all 5 classes in seen train with 0 overlap."""
    dev = load_dev_splits_only(PROCESSED_DATA_DIR)
    train_recs = dev["train"]
    for name, holdout_map in SOURCE_HOLDOUT_SPLITS:
        seen = [r for r in train_recs if r["source_name"] != holdout_map[r["label"]]]
        held = [r for r in train_recs if r["source_name"] == holdout_map[r["label"]]]
        assert {r["label"] for r in seen} == set(DOCUMENT_CLASSES), name
        assert {r["label"] for r in held} == set(DOCUMENT_CLASSES), name
        seen_groups = {r["group_id"] for r in seen}
        held_groups = {r["group_id"] for r in held}
        assert seen_groups.isdisjoint(held_groups), name


def test_combined_feature_pipeline_and_temperature_scaling() -> None:
    """Verify word+char FeatureUnion sparsity and temperature scaling argmax preservation."""
    recs = _toy_training_records()
    texts = [r["cleaned_text"] for r in recs]
    labels = [r["label"] for r in recs]

    for cand_key in CANDIDATE_SPECS:
        pipe = build_candidate_pipeline(cand_key)
        pipe.fit(texts, labels)
        X_mat = pipe.named_steps["tfidf"].transform(texts[:3])
        assert X_mat.shape[0] == 3
        assert X_mat.nnz > 0

        classes = list(pipe.named_steps["clf"].classes_)
        logits = pipe.decision_function(texts)
        temp = fit_temperature_from_oof(logits, labels, classes)
        assert temp > 0.0

        ts_pipe = TemperatureScaledPipeline(pipe, temp, classes)
        raw_p = pipe.predict_proba(texts)
        ts_p = ts_pipe.predict_proba(texts)

        assert np.all((ts_p >= 0.0) & (ts_p <= 1.0))
        assert np.allclose(ts_p.sum(axis=1), 1.0, atol=1e-6)
        assert np.array_equal(np.argmax(raw_p, axis=1), np.argmax(ts_p, axis=1))
        assert list(pipe.predict(texts)) == list(ts_pipe.predict(texts))

    extreme_logits = np.array([[1000.0, 999.0, -500.0, 0.0, -1000.0]])
    probs = _stable_softmax(extreme_logits)
    assert np.all(np.isfinite(probs)) and np.isclose(probs.sum(), 1.0)


def test_similarity_vocab_coverage_and_consensus_rejection() -> None:
    """Verify training cosine familiarity, PII-safe vocab coverage, and consensus thresholds."""
    recs = _toy_training_records()
    pipe = build_candidate_pipeline("A_word_C1.0")
    pipe.fit([r["cleaned_text"] for r in recs], [r["label"] for r in recs])
    sim_idx = build_training_similarity_index(pipe, recs)

    known_txt = "invoice bill vendor amount due tax net terms subtotal"
    unk_txt = "molecular phylogeny mitochondrial genome sequencing nucleotide alignment"
    cent_s, max_s = compute_familiarity_scores(pipe, [known_txt, unk_txt], ["Invoice", "Form"], sim_idx)
    assert max_s[0] > max_s[1]
    assert -1.0 <= cent_s[0] <= 1.0 + 1e-6

    cov_known = compute_vocabulary_coverage(known_txt + " [EMAIL] [PHONE]", sim_idx.word_vocabulary)
    cov_unk = compute_vocabulary_coverage(unk_txt, sim_idx.word_vocabulary)
    assert cov_known > cov_unk
    assert compute_vocabulary_coverage("[EMAIL] [PHONE]", sim_idx.word_vocabulary) == 0.0

    from scipy.sparse import csr_matrix

    # Test consensus rule boundary: confident doc with low sim must NOT reject on sim alone;
    # moderate prob + low sim MUST reject.
    class _MockModel:
        classes_ = np.array(list(DOCUMENT_CLASSES), dtype=object)

        class _Vec:
            vocabulary_ = {"invoice": 0, "document": 1, "report": 2, "budget": 3, "analysis": 4}

            def transform(self, batch: list[str]) -> csr_matrix:
                rows = np.zeros((len(batch), 5), dtype=np.float64)
                for idx, txt in enumerate(batch):
                    if "unrelated" in txt:
                        rows[idx, 4] = 1.0  # orthogonal to training docs -> cosine sim = 0.0
                    else:
                        rows[idx, 0] = 1.0
                return csr_matrix(rows)

        named_steps = {"tfidf": _Vec()}

        def __init__(self, probs: np.ndarray) -> None:
            self._probs = probs

        def predict_proba(self, batch: list[str]) -> np.ndarray:
            return self._probs[: len(batch)]

    cfg = build_frozen_rejection_config(
        selected_probability_method="temperature_scaled_logistic_regression(T=0.1202)",
        pipeline_artifact="p.joblib",
        pipeline_sha256="111",
        dataset_fingerprint="222",
        max_prob_threshold=0.70,
        margin_threshold=0.05,
        margin_rejection_enabled=True,
        model_version="v2",
        strategy_name="2_confidence_margin_and_similarity",
        soft_prob_threshold=0.95,
        similarity_mode="consensus_with_prob",
        min_max_train_similarity=0.12,
        similarity_reference_artifact="s.joblib",
        similarity_reference_sha256="333",
    )
    mock_sim = build_training_similarity_index(_MockModel(np.eye(5)), [
        {"cleaned_text": "invoice document", "label": cls} for cls in DOCUMENT_CLASSES
    ])

    ok_txt = "unrelated alpine mountain glacial climate dataset study 2026"
    # Row 0: p=0.96 >= soft_prob(0.95), low sim=0.0 -> ACCEPT (no single-signal sim rejection!)
    # Row 1: p=0.80 in [0.70, 0.95) AND low sim=0.0 < 0.12 -> REJECT!
    # Row 2: p=0.699 < hard_prob(0.70) -> REJECT!
    probs = np.array(
        [
            [0.96, 0.01, 0.01, 0.01, 0.01],
            [0.80, 0.05, 0.05, 0.05, 0.05],
            [0.699, 0.10, 0.10, 0.051, 0.05],
        ],
        dtype=np.float64,
    )
    res = predict_with_rejection(_MockModel(probs), [ok_txt] * 3, cfg, sim_index=mock_sim)
    assert res[0]["rejected"] is False and res[0]["final_label"] == "Invoice"
    assert res[1]["rejected"] is True and res[1]["rejection_reason"] == "low_confidence_and_low_training_similarity"
    assert res[2]["rejected"] is True and res[2]["rejection_reason"] == "below_confidence_threshold"


def test_v1_preservation_v2_integrity_logging_and_reproducibility(
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Verify V1 compatibility, V2 artifact hashes, safe invalid handling, reproducibility, and log privacy."""
    # 1. Version 1 artifacts preserved and loadable
    v1_status = verify_v1_baseline_intact(MODELS_DIR)
    assert v1_status["v1_thresholds"]["max_prob_threshold"] == 0.3
    v1_bundle = load_verified_predictor(MODELS_DIR)
    assert v1_bundle["config"].model_version == "v1"

    # 2. Version 2 artifacts load and verify SHA-256
    v2_dir = MODELS_DIR / "v2"
    v2_bundle = load_verified_predictor(v2_dir)
    assert v2_bundle["config"].model_version == "v2"
    assert v2_bundle["similarity_index"] is not None

    active = json.loads((MODELS_DIR / "active_model.json").read_text(encoding="utf-8"))
    assert active["active_model_version"] in ("v1", "v2")

    # 3. Tamper detection on V2 config & missing artifact failure
    bad_dir = tmp_path / "tampered_v2"
    bad_dir.mkdir()
    save_rejection_config(v2_bundle["config"], bad_dir / "rejection_config.json")
    with pytest.raises(FileNotFoundError):
        load_verified_predictor(bad_dir)

    # 4. Safe input handling, reproducibility, confidence disclaimer, and NO raw text/PII in logs
    secret_marker = "SECRET_CLIENT_NAME_998877 private.user@secretcorp.example"
    batch: list[str] = [
        f"Invoice #9001 Amount Due $450.00 Net 30 Payment Terms {secret_marker}",
        "",
        "abc",
        None,  # type: ignore[list-item]
    ]
    test_logger = logging.getLogger("docusafe.test.v2")
    with caplog.at_level(logging.INFO, logger="docusafe.test.v2"):
        out1 = predict_documents(v2_bundle, batch, logger=test_logger)
        out2 = predict_documents(load_verified_predictor(v2_dir), batch, logger=test_logger)

    assert out1 == out2
    assert out1[0]["confidence_is_calibrated"] is True
    assert "does not guarantee" in out1[0]["confidence_disclaimer"]
    assert out1[1]["final_label"] == UNKNOWN_CLASS and out1[1]["manual_review_recommended"] is True
    assert out1[2]["final_label"] == UNKNOWN_CLASS
    assert out1[3]["final_label"] == UNKNOWN_CLASS and out1[3]["rejection_reasons"] == ["invalid_input_type"]

    with pytest.raises(TypeError):
        predict_documents(v2_bundle, "not-a-list")  # type: ignore[arg-type]

    logged_text = " ".join(rec.getMessage() for rec in caplog.records)
    assert secret_marker not in logged_text
    assert "private.user@secretcorp.example" not in logged_text
    assert "Invoice #9001" not in logged_text
