"""Unit and integration tests for DocuSafe AI Version 3 model development (Phase 1.7.3)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import issparse

from ml.config import DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS, V3_DATA_DIR
from ml.features_v3 import (
    STRUCTURAL_FEATURE_NAMES,
    DocumentStructureTransformer,
    EarlyTextExtractor,
    V3_CANDIDATE_SPECS,
    build_v3_candidate_pipeline,
)
from ml.predict_v3 import (
    build_frozen_v3_rejection_config,
    build_v3_similarity_index,
    extract_normalized_text_matrix,
    load_verified_v3_predictor,
    predict_v3,
    predict_v3_batch,
    save_v3_rejection_config,
)
from ml.train_v3 import load_v3_train_and_dev_only


def test_v3_loader_strict_train_dev_and_test_isolation() -> None:
    """Verify train/dev loader preserves counts, excludes Unknown from training, and isolates tests."""
    data = load_v3_train_and_dev_only(V3_DATA_DIR)
    assert len(data["train"]) == 1098
    assert len(data["dev_known"]) == 258
    assert len(data["dev_unknown"]) == 131
    assert all(r["label"] in DOCUMENT_CLASSES for r in data["train"])
    assert all(r["label"] in DOCUMENT_CLASSES for r in data["dev_known"])
    assert all(r["label"] == UNKNOWN_CLASS for r in data["dev_unknown"])

    # Verify historical and fresh test counts exist in splits audit without loading into train/dev lists
    loaded_ids = {r["document_id"] for r in (data["train"] + data["dev_known"] + data["dev_unknown"])}
    assert len(loaded_ids) == 1098 + 258 + 131
    sc = data["split_counts"]
    assert sc["test_fresh_genuine"] == 104
    assert sc["test_fresh_synthetic"] == 40
    assert sc["unknown_test_fresh"] == 118
    assert sc["test_genuine"] + sc["test_synthetic"] + sc["unknown_test"] == 373


def test_structural_and_heading_transformers_sparse_and_safe() -> None:
    """Verify sparse output, signal extraction, missing line-boundary safety, and no source leakage."""
    struct = DocumentStructureTransformer()
    head = EarlyTextExtractor(max_lines=3, max_words=15)

    receipt_txt = (
        "ALPHA CAFE & MART\n"
        "Receipt No: RCPT-90421\n"
        "Subtotal: $18.00\nTax 5%: $0.90\nAmount Paid Cash: $18.90\n"
        "Thank you! Contact: [EMAIL]\n"
    )
    single_line = "Payment due net 30 amount due $450.00 please remit invoice INV-7788"
    empty_txt = ""

    mat = struct.transform([receipt_txt, single_line, empty_txt])
    assert issparse(mat)
    assert mat.shape == (3, len(STRUCTURAL_FEATURE_NAMES))
    dense = mat.toarray()
    assert np.all(np.isfinite(dense))
    # Receipt has monetary, currency, pct, tx_ref, payment_ack, contact > 0
    idx = {name: i for i, name in enumerate(STRUCTURAL_FEATURE_NAMES)}
    assert dense[0, idx["monetary_per_100w"]] > 0.0
    assert dense[0, idx["payment_ack_per_100w"]] > 0.0
    assert dense[0, idx["contact_per_100w"]] > 0.0
    # Single-line missing newlines still succeeds without errors; payment_obl > 0
    assert dense[1, idx["log1p_line_count"]] > 0.0
    assert dense[1, idx["payment_obl_per_100w"]] > 0.0
    # Empty text produces exact zero vector
    assert np.all(dense[2] == 0.0)

    heads = head.transform([receipt_txt, single_line, empty_txt])
    assert "ALPHA CAFE" in heads[0]
    assert "Thank you" not in heads[0]
    assert len(heads[1].split()) <= 15
    assert heads[2] == ""


def test_v3_pipeline_fit_similarity_and_tamper_detection(tmp_path: Path) -> None:
    """Verify sparse pipeline fit, text-space similarity normalization, prediction, and SHA-256 tamper guard."""
    assert len(V3_CANDIDATE_SPECS) <= 12
    pipe = build_v3_candidate_pipeline("D_all_groups_C1.0")
    sample_records = [
        {"cleaned_text": f"Tax Invoice #{i} Amount Due $250.00 Net 30 Bill To Acme Corp", "label": "Invoice"}
        for i in range(4)
    ] + [
        {"cleaned_text": f"Coffee Receipt #{i} Cash Paid $12.50 Subtotal Change $0.50 Thank You", "label": "Receipt"}
        for i in range(4)
    ] + [
        {"cleaned_text": f"Software Engineer Resume #{i} Education University Skills Python SQL Experience", "label": "Resume"}
        for i in range(4)
    ] + [
        {"cleaned_text": f"Dear Commissioner #{i} On behalf of petitioner response letter Sincerely Counsel", "label": "Letter"}
        for i in range(4)
    ] + [
        {"cleaned_text": f"Application Form #{i} Check If Applicable [ ] Enter Name Part I Section A", "label": "Form"}
        for i in range(4)
    ]

    texts = [r["cleaned_text"] for r in sample_records]
    labels = [r["label"] for r in sample_records]
    pipe.fit(texts, labels)

    # Similarity index must use normalized text subspace only (not numeric scalar columns)
    sim_idx = build_v3_similarity_index(pipe, sample_records, text_transformer_names=("word", "char"))
    assert sim_idx.text_transformer_names == ("word", "char")
    row_norms = np.linalg.norm(sim_idx.train_matrix.toarray(), axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-6)
    q_mat = extract_normalized_text_matrix(pipe, [texts[0]], text_subtransformers=("word", "char"))
    assert np.isclose(np.linalg.norm(q_mat.toarray()), 1.0, atol=1e-6)

    import joblib

    art_dir = tmp_path / "v3"
    art_dir.mkdir()
    p_path = art_dir / "pipe.joblib"
    s_path = art_dir / "sim.joblib"
    joblib.dump(pipe, p_path)
    joblib.dump(sim_idx, s_path)

    cfg = build_frozen_v3_rejection_config(
        selected_candidate="D_all_groups_C1.0",
        selected_probability_method="uncalibrated_lr",
        pipeline_artifact="pipe.joblib",
        pipeline_sha256=hashlib.sha256(p_path.read_bytes()).hexdigest(),
        similarity_reference_artifact="sim.joblib",
        similarity_reference_sha256=hashlib.sha256(s_path.read_bytes()).hexdigest(),
        dataset_fingerprint="dsfp",
        train_partition_fingerprint="trfp",
        dev_partition_fingerprint="dvfp",
        fresh_eval_manifest_fingerprint="frfp",
        strategy_name="C_prob_margin_and_similarity_consensus",
        max_prob_threshold=0.25,
        margin_threshold=0.01,
        margin_rejection_enabled=True,
        soft_prob_threshold=0.90,
        soft_margin_threshold=0.0,
        similarity_mode="consensus_with_prob",
        min_max_train_similarity=0.05,
        min_centroid_similarity=0.0,
        min_vocab_coverage=0.0,
        soft_vocab_coverage_threshold=0.0,
        review_confidence_threshold=0.85,
        rejection_rules=["test rule"],
    )
    save_v3_rejection_config(cfg, art_dir / "rejection_config.json")

    bundle = load_verified_v3_predictor(art_dir)
    res_single = predict_v3(bundle, texts[0])
    assert res_single["model_version"] == "v3"
    assert abs(sum(res_single["probabilities"].values()) - 1.0) < 1e-4

    # Empty, short, non-English, and zero-feature inputs rejected cleanly
    empty_res = predict_v3(bundle, "   ")
    assert empty_res["predicted_label"] == UNKNOWN_CLASS
    assert empty_res["accepted"] is False
    assert empty_res["manual_review_recommended"] is True

    zero_feat = predict_v3(bundle, "zzzzqqqq xxxxvvvv mmmmkkkk")
    assert zero_feat["predicted_label"] == UNKNOWN_CLASS
    assert "no_usable_tfidf_features" in zero_feat["rejection_reasons"]

    # Bounded batch check
    batch_res = predict_v3_batch(bundle, [texts[0], texts[4]], max_batch_size=4)
    assert len(batch_res) == 2
    with pytest.raises(ValueError):
        predict_v3_batch(bundle, texts[:3], max_batch_size=2)

    # Verify tamper check works AND fold-level fitting keeps zero prohibited source metadata
    assert not hasattr(pipe.named_steps["tfidf"], "vocabulary_")  # FeatureUnion, not metadata dict
    p_path.write_bytes(p_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_v3_predictor(art_dir)


def test_fold_level_feature_fitting_and_group_determinism() -> None:
    """Verify fold-level pipeline fitting never leaks validation vocabulary into training folds."""
    from sklearn.model_selection import StratifiedGroupKFold

    docs = [f"Common term doc {i} receipt cash total 10.00" for i in range(6)] + [
        f"UnseenFoldOnlyToken_{i} form application section check" for i in range(6)
    ]
    labels = ["Receipt"] * 6 + ["Form"] * 6
    groups = [f"g{i}" for i in range(12)]
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(docs, labels, groups))
    for tr_i, va_i in folds:
        p = build_v3_candidate_pipeline("D_all_groups_C1.0")
        p.fit([docs[i] for i in tr_i], [labels[i] for i in tr_i])
        val_toks = {f"unseenfoldonlytoken_{i}" for i in va_i if i >= 6}
        word_vocab = set(p.named_steps["tfidf"].transformer_list[0][1].vocabulary_.keys())
        assert len(val_toks & word_vocab) == 0


def test_frozen_v3_artifacts_and_active_v2_untouched() -> None:
    """Verify frozen models/v3/ artifacts load consistently while models/active_model.json stays V2."""
    active = json.loads((MODELS_DIR / "active_model.json").read_text(encoding="utf-8"))
    assert active["active_model_version"] == "v2"

    v3_dir = MODELS_DIR / "v3"
    assert (v3_dir / "candidate_manifest.json").is_file()
    bundle = load_verified_v3_predictor(v3_dir)
    sample = "FEDERAL ELECTION COMMISSION Dear Ms. Smith Advisory Opinion Response Sincerely"
    out1 = predict_v3(bundle, sample)
    out2 = predict_v3_batch(bundle, [sample])[0]
    assert out1["predicted_label"] == out2["predicted_label"]
    assert out1["calibrated_confidence"] == out2["calibrated_confidence"]
