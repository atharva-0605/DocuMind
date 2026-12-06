"""Automated tests for Phase 1.7.4 frozen integrity, evaluation artifacts, V3 inference, and switching."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from backend.config import Settings
from backend.services.model_service import ModelService
from ml.config import DATA_DIR, MODELS_DIR, V3_DATA_DIR
from ml.evaluate_v3_final import verify_all_frozen_integrity
from ml.manage_active_model import switch_active_model
from ml.predict_v3 import load_verified_v3_predictor, predict_v3


def test_frozen_integrity_and_final_evaluation_artifacts() -> None:
    """Verify frozen V1/V2/V3 SHA-256 hashes, evaluation JSON/plots, and non-promotion to V2."""
    hashes = verify_all_frozen_integrity(DATA_DIR, V3_DATA_DIR, MODELS_DIR)
    assert hashes["v3_pipeline_sha256"] == "929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c"
    assert hashes["v2_pipeline_sha256"] == "58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da"

    eval_dir = MODELS_DIR / "final_evaluation"
    assert (eval_dir / "fresh_evaluation_results.json").is_file()
    assert (eval_dir / "fresh_document_predictions.json").is_file()
    assert (eval_dir / "historical_benchmark_results.json").is_file()
    comp_path = eval_dir / "v2_vs_v3_final_comparison.json"
    assert comp_path.is_file()

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    assert comp["selected_model"] == "v2"
    assert comp["promotion_criteria"]["8_hist_synthetic_e2e_no_drop_gt_5pp"]["passed"] is False
    assert comp["fresh_summary"]["v3_open_set"] >= 0.90
    assert comp["fresh_summary"]["v3_unknown_rej"] >= 0.79

    for plot_name in (
        "v2_vs_v3_performance_comparison.png",
        "fresh_genuine_confusion_matrix.png",
        "fresh_synthetic_confusion_matrix.png",
        "historical_v3_confusion_matrix.png",
        "roc_and_latency_comparison.png",
        "source_specific_fresh_performance.png",
        "calibration_reliability_diagrams.png",
        "unknown_rejection_comparison.png",
        "risk_coverage_curve.png",
    ):
        assert (eval_dir / plot_name).is_file(), f"Missing generated plot: {plot_name}"

    active_manifest = json.loads((MODELS_DIR / "active_model.json").read_text(encoding="utf-8"))
    assert active_manifest["active_model_version"] == "v2"


def test_v3_optimized_predictor_bundle_and_outputs() -> None:
    """Verify V3 predictor loads precomputed similarity structures cleanly and produces calibrated outputs."""
    bundle = load_verified_v3_predictor(MODELS_DIR / "v3")
    assert "_class_train_T" in bundle and "_centroids_T" in bundle

    form_text = (
        "Form W-9 (Rev. March 2024) Department of the Treasury Internal Revenue Service\n"
        "Request for Taxpayer Identification Number and Certification\n"
        "1 Name (as shown on your income tax return)\n"
        "3 Check appropriate box for federal tax classification\n"
        "Part I Taxpayer Identification Number (TIN)\n"
        "Part II Certification Under penalties of perjury, I certify that\n"
        "Signature of U.S. person Date"
    )
    res = predict_v3(bundle, form_text)
    assert res["model_version"] == "v3"
    assert res["candidate_known_class"] == "Form"
    assert res["accepted"] is True
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4
    assert 0.0 <= res["calibrated_confidence"] <= 1.0
    assert res["document_familiarity"] is not None

    empty_res = predict_v3(bundle, "   ")
    assert empty_res["accepted"] is False
    assert empty_res["predicted_label"] == "Unknown"


def test_isolated_model_activation_and_rollback(tmp_path: Path) -> None:
    """Verify V2 -> V3 activation and V3 -> V2 rollback on isolated model directory copy."""
    iso_models = tmp_path / "models"
    shutil.copytree(MODELS_DIR / "v2", iso_models / "v2")
    shutil.copytree(MODELS_DIR / "v3", iso_models / "v3")
    shutil.copy2(MODELS_DIR / "active_model.json", iso_models / "active_model.json")

    m_v3 = switch_active_model("v3", models_dir=iso_models)
    assert m_v3["active_model_version"] == "v3"
    svc_v3 = ModelService(Settings(models_dir=iso_models, expected_active_version="v3"))
    svc_v3.load_active_model()
    assert svc_v3.is_ready is True
    assert svc_v3.predictor_bundle is not None
    assert svc_v3.get_model_info()["active_model_version"] == "v3"

    m_v2 = switch_active_model("v2", models_dir=iso_models)
    assert m_v2["active_model_version"] == "v2"
    svc_v2 = ModelService(Settings(models_dir=iso_models, expected_active_version="v2"))
    svc_v2.load_active_model()
    assert svc_v2.is_ready is True
    assert svc_v2.get_model_info()["active_model_version"] == "v2"

    # Real workspace active_model.json must remain untouched at v2
    real_manifest = json.loads((MODELS_DIR / "active_model.json").read_text(encoding="utf-8"))
    assert real_manifest["active_model_version"] == "v2"
