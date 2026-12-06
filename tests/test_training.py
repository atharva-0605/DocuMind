"""Unit and integration tests for DocuSafe AI Stage 1, Phase 1.4 training."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from ml.config import DOCUMENT_CLASSES, MODELS_DIR, PROCESSED_DATA_DIR, UNKNOWN_CLASS
from ml.train import (
    MODEL_CONFIGS,
    assess_placeholder_resumes,
    build_cv_folds,
    build_pipeline,
    evaluate_dev_split,
    load_and_verify_datasets,
)


def _synthetic_dev_records(n_per_class: int = 6) -> list[dict[str, str]]:
    vocab_hints = {
        "Invoice": "invoice bill amount due subtotal tax vendor payment",
        "Receipt": "receipt cashier total paid card store items thank you",
        "Resume": "experience education skills software developer university",
        "Letter": "dear sir madam sincerely regulatory letter compliance division",
        "Form": "form applicant signature section date federal official check box",
    }
    recs: list[dict[str, str]] = []
    for cls in DOCUMENT_CLASSES:
        for i in range(n_per_class):
            recs.append(
                {
                    "document_id": f"{cls[:3].lower()}_{i}",
                    "label": cls,
                    "group_id": f"grp_{cls}_{i}",
                    "data_origin": "synthetic" if cls in ("Invoice", "Resume") else "genuine",
                    "cleaned_text": f"{vocab_hints[cls]} unique_tok_{cls}_{i} item_{i % 3}",
                }
            )
    return recs


def test_training_dataset_isolation_and_canonical_labels() -> None:
    """Verify training loader isolates dev splits, excludes Unknown, and has zero group leaks."""
    loaded = load_and_verify_datasets(PROCESSED_DATA_DIR)
    assert set(loaded["partitions"].keys()) == {
        "train",
        "validation_genuine",
        "validation_synthetic",
    }

    train_rows = loaded["partitions"]["train"]
    assert len(train_rows) == 718
    assert {r["label"] for r in train_rows} == set(DOCUMENT_CLASSES)
    assert all(r["label"] != UNKNOWN_CLASS for r in train_rows)
    assert all(r["cleaned_text"].strip() for r in train_rows)

    checks = loaded["leakage_checks"]
    assert checks["duplicate_document_ids"] == 0
    assert checks["unknown_in_train"] == 0
    assert checks["cross_partition_group_leaks"] == 0
    assert checks["all_five_classes_in_train"] is True


def test_placeholder_resume_filtering() -> None:
    """Verify low-content or lorem-ipsum placeholders are filtered while rich resumes stay."""
    recs = [
        {
            "document_id": "ph_rich",
            "label": "Resume",
            "group_id": "g_rich",
            "data_origin": "placeholder",
            "cleaned_text": " ".join(
                ["Experience software developer Python Education Bachelor university skills project"] * 10
            ),
        },
        {
            "document_id": "ph_lorem",
            "label": "Resume",
            "group_id": "g_lorem",
            "data_origin": "placeholder",
            "cleaned_text": "Lorem ipsum dolor sit amet " * 15,
        },
        {
            "document_id": "ph_short",
            "label": "Resume",
            "group_id": "g_short",
            "data_origin": "placeholder",
            "cleaned_text": "Experience skills",
        },
    ]
    eff, report = assess_placeholder_resumes(recs)
    assert [r["document_id"] for r in eff] == ["ph_rich"]
    assert report["retained_count"] == 1
    assert report["excluded_count"] == 2
    assert report["decision"] == "retained_filtered_subset"


def test_group_aware_cv_and_pipeline_predictions() -> None:
    """Verify StratifiedGroupKFold produces zero group leaks and TF-IDF pipelines fit & predict."""
    recs = _synthetic_dev_records(n_per_class=6)
    texts = [r["cleaned_text"] for r in recs]
    labels = [r["label"] for r in recs]
    groups = [r["group_id"] for r in recs]

    n_splits, folds, _ = build_cv_folds(texts, labels, groups, target_splits=5, fallback_splits=3)
    assert n_splits in (3, 5)
    for tr_idx, va_idx in folds:
        tr_g = {groups[i] for i in tr_idx}
        va_g = {groups[i] for i in va_idx}
        assert tr_g.isdisjoint(va_g)
        assert {labels[i] for i in tr_idx} == set(DOCUMENT_CLASSES)
        assert {labels[i] for i in va_idx} == set(DOCUMENT_CLASSES)

    for model_key in MODEL_CONFIGS:
        pipe = build_pipeline(model_key)
        pipe.fit(texts, labels)
        X_mat = pipe.named_steps["tfidf"].transform(texts[:3])
        assert hasattr(X_mat, "tocsr")
        preds = list(pipe.predict(texts[:5]))
        assert len(preds) == 5
        assert all(p in DOCUMENT_CLASSES for p in preds)

        val_res = evaluate_dev_split(pipe, recs[:6], "validation_genuine")
        assert val_res["split_name"] == "validation_genuine"
        assert set(val_res["supported_classes"]).issubset(set(DOCUMENT_CLASSES))

    with pytest.raises(ValueError):
        evaluate_dev_split(build_pipeline("logistic_regression"), recs[:2], "test_genuine")


def test_saved_training_artifacts_and_serialization() -> None:
    """Verify saved candidate joblib pipelines and training_results.json load and predict cleanly."""
    results_path = MODELS_DIR / "training_results.json"
    assert results_path.is_file(), f"Missing training_results.json at {results_path}"
    results = json.loads(results_path.read_text(encoding="utf-8"))

    assert results["phase"] == "1.4"
    assert results["effective_train_counts"]["total"] == 718
    assert results["cv_strategy"]["method"] == "StratifiedGroupKFold"
    assert results["cv_strategy"]["n_splits"] in (3, 5)
    assert results["selected_candidate"]["model_key"] in MODEL_CONFIGS

    sample_texts = [
        "Invoice #1045 Amount Due $500.00 Net 30 Vendor Services",
        "Dear Applicant please find enclosed official letter regarding your filing",
    ]
    for model_key in MODEL_CONFIGS:
        artifact = Path(MODELS_DIR) / results["saved_artifacts"][model_key]
        assert artifact.is_file(), f"Missing pipeline artifact: {artifact}"
        loaded_pipe = joblib.load(artifact)
        preds = list(loaded_pipe.predict(sample_texts))
        assert len(preds) == 2
        assert all(p in DOCUMENT_CLASSES for p in preds)
