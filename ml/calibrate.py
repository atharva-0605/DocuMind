"""Stage 1, Phase 1.5: Out-of-fold sigmoid probability calibration and calibration metrics."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ml.config import DOCUMENT_CLASSES
from ml.train import SEED, TFIDF_CONFIG, build_pipeline

ECE_NUM_BINS = 10


class SigmoidCalibratedPipeline:
    """Wrapper combining a fitted TF-IDF + classifier pipeline with OOF one-vs-rest Platt sigmoids."""

    def __init__(
        self,
        base_pipeline: Pipeline,
        calibrators: list[LogisticRegression],
        classes: list[str] | np.ndarray,
    ) -> None:
        self.base_pipeline = base_pipeline
        self.calibrators = calibrators
        self.classes_ = np.asarray(classes, dtype=object)

    @property
    def named_steps(self) -> Any:
        return self.base_pipeline.named_steps

    def decision_function(self, texts: list[str]) -> np.ndarray:
        scores = np.asarray(self.base_pipeline.decision_function(texts), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        return scores

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Apply per-class OOF sigmoid calibrators to decision scores and L1-normalize rows."""
        if not texts:
            return np.empty((0, len(self.classes_)), dtype=np.float64)
        scores = self.decision_function(texts)
        probs = np.empty_like(scores, dtype=np.float64)
        for idx, cal in enumerate(self.calibrators):
            probs[:, idx] = cal.predict_proba(scores[:, [idx]])[:, 1]
        row_sums = probs.sum(axis=1, keepdims=True)
        uniform = np.full((1, len(self.classes_)), 1.0 / len(self.classes_), dtype=np.float64)
        probs = np.where(row_sums > 0.0, probs / np.where(row_sums > 0.0, row_sums, 1.0), uniform)
        return probs

    def predict(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0,), dtype=object)
        probs = self.predict_proba(texts)
        return self.classes_[np.argmax(probs, axis=1)]


def fit_sigmoid_calibrators_from_oof(
    oof_scores: np.ndarray,
    y_train: list[str] | np.ndarray,
    classes: list[str] | np.ndarray,
) -> list[LogisticRegression]:
    """Fit one-vs-rest 1D Platt logistic calibrators on out-of-fold decision scores."""
    y_arr = np.asarray(y_train, dtype=object)
    calibrators: list[LogisticRegression] = []
    for idx, cls in enumerate(classes):
        y_bin = (y_arr == cls).astype(int)
        cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        cal.fit(oof_scores[:, [idx]], y_bin)
        calibrators.append(cal)
    return calibrators


def generate_oof_decision_scores(
    texts: list[str],
    labels: list[str],
    groups: list[str],
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate uncalibrated probabilities and decision scores via StratifiedGroupKFold."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(texts, labels, groups))

    classes_ref: list[str] | None = None
    oof_probs: np.ndarray | None = None
    oof_scores: np.ndarray | None = None

    for tr_idx, va_idx in folds:
        x_tr = [texts[i] for i in tr_idx]
        y_tr = [labels[i] for i in tr_idx]
        x_va = [texts[i] for i in va_idx]

        pipe = build_pipeline("logistic_regression")
        pipe.fit(x_tr, y_tr)
        fold_classes = list(pipe.named_steps["clf"].classes_)
        if classes_ref is None:
            classes_ref = fold_classes
            if set(classes_ref) != set(DOCUMENT_CLASSES):
                raise ValueError(f"Unexpected class set in fold: {classes_ref}")
            oof_probs = np.zeros((len(texts), len(classes_ref)), dtype=np.float64)
            oof_scores = np.zeros((len(texts), len(classes_ref)), dtype=np.float64)
        elif fold_classes != classes_ref:
            raise ValueError(f"Inconsistent class ordering across folds: {fold_classes} != {classes_ref}")

        assert oof_probs is not None and oof_scores is not None
        oof_probs[va_idx] = pipe.predict_proba(x_va)
        oof_scores[va_idx] = pipe.decision_function(x_va)

    assert oof_probs is not None and oof_scores is not None and classes_ref is not None
    return oof_probs, oof_scores, classes_ref


def compute_calibration_metrics(
    y_true: list[str] | np.ndarray,
    y_prob: np.ndarray,
    classes: list[str] | np.ndarray,
    n_bins: int = ECE_NUM_BINS,
) -> dict[str, Any]:
    """Compute multiclass log loss, multiclass Brier score, uniform-bin ECE, confidence, and accuracy.

    Multiclass Brier score is defined as mean(sum_k (p_{i,k} - 1[y_i == k])^2) in [0, 2].
    ECE uses M=n_bins uniform bins over [0, 1] with top-label confidence max_k p_{i,k}.
    """
    classes_list = list(classes)
    class_to_idx = {c: i for i, c in enumerate(classes_list)}
    y_arr = np.asarray(y_true, dtype=object)
    y_idx = np.array([class_to_idx[c] for c in y_arr], dtype=int)

    probs = np.asarray(y_prob, dtype=np.float64)
    clipped = np.clip(probs, 1e-15, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)

    ll = float(log_loss(y_arr, clipped, labels=classes_list))

    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    confidences = np.max(probs, axis=1)
    pred_idx = np.argmax(probs, axis=1)
    preds = np.asarray([classes_list[i] for i in pred_idx], dtype=object)
    correctness = (preds == y_arr).astype(np.float64)

    acc = float(accuracy_score(y_arr, preds))
    mean_conf = float(np.mean(confidences))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: list[dict[str, float | int]] = []
    n_samples = len(y_arr)

    for b in range(n_bins):
        low = float(bin_edges[b])
        high = float(bin_edges[b + 1])
        if b == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(correctness[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n_samples) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = 0.0
        bins_detail.append(
            {
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
            }
        )

    return {
        "n_samples": n_samples,
        "accuracy": round(acc, 4),
        "mean_confidence": round(mean_conf, 4),
        "multiclass_log_loss": round(ll, 4),
        "multiclass_brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "ece_bins": bins_detail,
    }


def evaluate_nested_cv_calibration(
    texts: list[str],
    labels: list[str],
    groups: list[str],
    outer_splits: int = 5,
    inner_splits: int = 4,
    seed: int = SEED,
) -> dict[str, Any]:
    """Estimate training-only calibration generalization via nested StratifiedGroupKFold (zero leakage)."""
    outer_cv = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    classes_ref: list[str] | None = None
    uncal_probs_all: np.ndarray | None = None
    cal_probs_all: np.ndarray | None = None

    for tr_idx, te_idx in outer_cv.split(texts, labels, groups):
        x_outer_tr = [texts[i] for i in tr_idx]
        y_outer_tr = [labels[i] for i in tr_idx]
        g_outer_tr = [groups[i] for i in tr_idx]
        x_outer_te = [texts[i] for i in te_idx]

        _, inner_oof_scores, inner_classes = generate_oof_decision_scores(
            x_outer_tr, y_outer_tr, g_outer_tr, n_splits=inner_splits, seed=seed
        )

        outer_base = build_pipeline("logistic_regression")
        outer_base.fit(x_outer_tr, y_outer_tr)
        outer_classes = list(outer_base.named_steps["clf"].classes_)
        if outer_classes != inner_classes:
            raise ValueError("Class ordering mismatch between inner OOF and outer classifier.")

        if classes_ref is None:
            classes_ref = outer_classes
            uncal_probs_all = np.zeros((len(texts), len(classes_ref)), dtype=np.float64)
            cal_probs_all = np.zeros((len(texts), len(classes_ref)), dtype=np.float64)
        elif outer_classes != classes_ref:
            raise ValueError("Inconsistent class ordering across nested outer folds.")

        cals = fit_sigmoid_calibrators_from_oof(inner_oof_scores, y_outer_tr, outer_classes)
        cal_pipe = SigmoidCalibratedPipeline(outer_base, cals, outer_classes)

        assert uncal_probs_all is not None and cal_probs_all is not None
        uncal_probs_all[te_idx] = outer_base.predict_proba(x_outer_te)
        cal_probs_all[te_idx] = cal_pipe.predict_proba(x_outer_te)

    assert uncal_probs_all is not None and cal_probs_all is not None and classes_ref is not None
    return {
        "outer_folds": outer_splits,
        "inner_folds": inner_splits,
        "uncalibrated": compute_calibration_metrics(labels, uncal_probs_all, classes_ref),
        "sigmoid_calibrated": compute_calibration_metrics(labels, cal_probs_all, classes_ref),
    }


def run_calibration_study(
    base_pipeline: Pipeline,
    train_records: list[dict[str, str]],
    val_genuine: list[dict[str, str]],
    val_synthetic: list[dict[str, str]],
) -> dict[str, Any]:
    """Compare uncalibrated vs training-OOF sigmoid calibration and select the probability method."""
    t0 = time.perf_counter()
    train_texts = [r["cleaned_text"] for r in train_records]
    train_labels = [r["label"] for r in train_records]
    train_groups = [r["group_id"] for r in train_records]

    base_classes = list(base_pipeline.named_steps["clf"].classes_)
    _, oof_scores, oof_classes = generate_oof_decision_scores(
        train_texts, train_labels, train_groups, n_splits=5, seed=SEED
    )
    if base_classes != oof_classes:
        raise ValueError(f"Base class order {base_classes} differs from OOF {oof_classes}.")

    nested_cv = evaluate_nested_cv_calibration(
        train_texts, train_labels, train_groups, outer_splits=5, inner_splits=4, seed=SEED
    )

    cals = fit_sigmoid_calibrators_from_oof(oof_scores, train_labels, base_classes)
    calibrated_pipeline = SigmoidCalibratedPipeline(base_pipeline, cals, base_classes)

    val_gen_texts = [r["cleaned_text"] for r in val_genuine]
    val_gen_labels = [r["label"] for r in val_genuine]
    val_syn_texts = [r["cleaned_text"] for r in val_synthetic]
    val_syn_labels = [r["label"] for r in val_synthetic]

    gen_uncal = compute_calibration_metrics(
        val_gen_labels, base_pipeline.predict_proba(val_gen_texts), base_classes
    )
    gen_cal = compute_calibration_metrics(
        val_gen_labels, calibrated_pipeline.predict_proba(val_gen_texts), base_classes
    )
    syn_uncal = compute_calibration_metrics(
        val_syn_labels, base_pipeline.predict_proba(val_syn_texts), base_classes
    )
    syn_cal = compute_calibration_metrics(
        val_syn_labels, calibrated_pipeline.predict_proba(val_syn_texts), base_classes
    )

    # Retain sigmoid calibration only if it improves genuine validation log loss and ECE
    # without harming accuracy or nested-CV log loss meaningfully.
    ll_improved_gen = gen_cal["multiclass_log_loss"] < (gen_uncal["multiclass_log_loss"] - 0.01)
    ece_not_worse_gen = gen_cal["ece"] <= (gen_uncal["ece"] + 0.005)
    acc_preserved_gen = gen_cal["accuracy"] >= gen_uncal["accuracy"]

    use_calibrated = bool(ll_improved_gen and ece_not_worse_gen and acc_preserved_gen)
    if use_calibrated:
        selected_method = "sigmoid_calibrated_logistic_regression"
        rationale = (
            f"Retained OOF sigmoid calibration: validation_genuine log loss improved from "
            f"{gen_uncal['multiclass_log_loss']:.4f} to {gen_cal['multiclass_log_loss']:.4f} "
            f"(ECE {gen_uncal['ece']:.4f} -> {gen_cal['ece']:.4f}, accuracy {gen_cal['accuracy']:.4f}) "
            f"with nested-CV log loss {nested_cv['uncalibrated']['multiclass_log_loss']:.4f} -> "
            f"{nested_cv['sigmoid_calibrated']['multiclass_log_loss']:.4f}."
        )
    else:
        selected_method = "uncalibrated_logistic_regression"
        rationale = (
            f"Retained uncalibrated Logistic Regression probabilities: sigmoid calibration did not yield "
            f"meaningful validation_genuine improvement (log loss {gen_uncal['multiclass_log_loss']:.4f} vs "
            f"{gen_cal['multiclass_log_loss']:.4f}, ECE {gen_uncal['ece']:.4f} vs {gen_cal['ece']:.4f}, "
            f"accuracy {gen_uncal['accuracy']:.4f} vs {gen_cal['accuracy']:.4f})."
        )

    return {
        "canonical_classes": list(base_classes),
        "oof_folds": 5,
        "tfidf_params_reference": TFIDF_CONFIG,
        "metric_definitions": {
            "multiclass_log_loss": "Mean negative log predicted probability of the true class.",
            "multiclass_brier_score": "Mean sum of squared probability errors across all 5 classes (range [0, 2]).",
            "ece": f"Expected Calibration Error using {ECE_NUM_BINS} uniform confidence bins over [0.0, 1.0].",
        },
        "nested_cv_train": nested_cv,
        "validation_genuine": {
            "uncalibrated": gen_uncal,
            "sigmoid_calibrated": gen_cal,
        },
        "validation_synthetic": {
            "uncalibrated": syn_uncal,
            "sigmoid_calibrated": syn_cal,
        },
        "retain_sigmoid_calibration": use_calibrated,
        "selected_probability_method": selected_method,
        "selection_rationale": rationale,
        "calibrated_pipeline": calibrated_pipeline,
        "calibration_elapsed_seconds": round(time.perf_counter() - t0, 4),
    }
