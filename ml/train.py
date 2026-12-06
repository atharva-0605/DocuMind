"""Stage 1, Phase 1.4: TF-IDF feature engineering, cross-validation, and baseline model training."""

from __future__ import annotations

import csv
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.config import (
    DOCUMENT_CLASSES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    UNKNOWN_CLASS,
)
from ml.preprocess import DOCUMENTS_COLUMNS, SPLITS_COLUMNS

SEED = 42
TARGET_CV_FOLDS = 5
FALLBACK_CV_FOLDS = 3

TFIDF_CONFIG: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": [1, 2],
    "max_features": 20000,
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "lowercase": True,
}

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "estimator": "LogisticRegression",
        "params": {
            "C": 1.0,
            "max_iter": 2000,
            "class_weight": "balanced",
            "random_state": SEED,
        },
    },
    "multinomial_nb": {
        "display_name": "Multinomial Naive Bayes",
        "estimator": "MultinomialNB",
        "params": {
            "alpha": 1.0,
        },
    },
    "linear_svc": {
        "display_name": "Linear SVM (LinearSVC)",
        "estimator": "LinearSVC",
        "params": {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 5000,
            "random_state": SEED,
        },
    },
}

_RESUME_CORE_TERMS: tuple[str, ...] = (
    "experience",
    "education",
    "skills",
    "project",
    "university",
    "bachelor",
    "master",
    "developer",
    "engineer",
    "summary",
    "internship",
)
_BOILERPLATE_FILLER_TERMS: tuple[str, ...] = ("lorem ipsum", "dolor sit amet")
_ALLOWED_DEV_SPLITS: frozenset[str] = frozenset(
    {"train", "validation_genuine", "validation_synthetic"}
)


def _read_csv_checked(path: Path, expected_cols: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required processed file: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != expected_cols:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def load_and_verify_datasets(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, Any]:
    """Load processed documents & splits, run integrity/leakage checks, and return dev partitions only.

    Test partitions (`test_genuine`, `test_synthetic`, `unknown_test`, `unknown_val`) are audited
    for counts and zero group overlap only; their text is never loaded for training or evaluation.
    """
    docs_rows = _read_csv_checked(processed_dir / "documents.csv", DOCUMENTS_COLUMNS)
    split_rows = _read_csv_checked(processed_dir / "splits.csv", SPLITS_COLUMNS)

    doc_ids = [r["document_id"] for r in docs_rows]
    split_ids = [r["document_id"] for r in split_rows]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate document_id detected in documents.csv.")
    if len(split_ids) != len(set(split_ids)):
        raise ValueError("Duplicate document_id detected in splits.csv.")
    if set(doc_ids) != set(split_ids):
        raise ValueError("Mismatch between document_id sets in documents.csv and splits.csv.")

    docs_by_id = {r["document_id"]: r for r in docs_rows}

    split_counts: Counter[str] = Counter()
    train_class_counts: Counter[str] = Counter()
    group_splits: dict[str, set[str]] = defaultdict(set)
    dev_partitions: dict[str, list[dict[str, str]]] = {
        "train": [],
        "validation_genuine": [],
        "validation_synthetic": [],
    }

    for sp in split_rows:
        did = sp["document_id"]
        split_name = sp["split"]
        doc = docs_by_id[did]
        if doc["label"] != sp["label"] or doc["group_id"] != sp["group_id"]:
            raise ValueError(f"Metadata mismatch between documents.csv and splits.csv for {did}.")

        split_counts[split_name] += 1
        if doc["label"] != UNKNOWN_CLASS:
            group_splits[doc["group_id"]].add(split_name)

        if split_name not in _ALLOWED_DEV_SPLITS:
            continue

        if doc["label"] == UNKNOWN_CLASS:
            raise ValueError(f"Unknown class document {did} cannot appear in split {split_name}.")
        if doc["label"] not in DOCUMENT_CLASSES:
            raise ValueError(f"Unexpected supervised label {doc['label']!r} for {did}.")
        if not doc["cleaned_text"].strip():
            raise ValueError(f"Empty cleaned_text in {split_name} for {did}.")

        if split_name == "train":
            train_class_counts[doc["label"]] += 1

        dev_partitions[split_name].append(
            {
                "document_id": did,
                "label": doc["label"],
                "group_id": doc["group_id"],
                "data_origin": doc["data_origin"],
                "cleaned_text": doc["cleaned_text"],
            }
        )

    leaked_groups = [gid for gid, sp_set in group_splits.items() if len(sp_set) > 1]
    if leaked_groups:
        raise ValueError(f"Group leakage detected across partitions ({len(leaked_groups)} groups).")

    missing_classes = [cls for cls in DOCUMENT_CLASSES if train_class_counts.get(cls, 0) == 0]
    if missing_classes:
        raise ValueError(f"Missing canonical classes in training partition: {missing_classes}")

    return {
        "dataset_counts": {
            "total_eligible": len(split_rows),
            "by_split": dict(sorted(split_counts.items())),
            "train_by_class": {cls: train_class_counts.get(cls, 0) for cls in DOCUMENT_CLASSES},
        },
        "partitions": dev_partitions,
        "leakage_checks": {
            "duplicate_document_ids": 0,
            "missing_or_empty_dev_texts": 0,
            "unknown_in_train": 0,
            "cross_partition_group_leaks": 0,
            "all_five_classes_in_train": True,
        },
    }


def assess_placeholder_resumes(
    train_records: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Assess `placeholder` origin resumes in train and retain only those with substantive resume text."""
    placeholder_docs = [r for r in train_records if r.get("data_origin") == "placeholder"]
    if not placeholder_docs:
        return list(train_records), {
            "placeholder_count": 0,
            "retained_count": 0,
            "excluded_count": 0,
            "decision": "none_present",
            "reason": "No placeholder documents in training set.",
        }

    token_sets: list[set[str]] = []
    word_counts: list[int] = []
    retained_ids: set[str] = set()
    excluded_ids: list[str] = []
    core_term_doc_hits = 0
    filler_hits = 0

    for rec in placeholder_docs:
        lower = rec["cleaned_text"].lower()
        words = lower.split()
        word_counts.append(len(words))
        token_sets.append(set(words))
        term_hits = sum(1 for term in _RESUME_CORE_TERMS if term in lower)
        has_filler = any(filler in lower for filler in _BOILERPLATE_FILLER_TERMS)
        if term_hits >= 2:
            core_term_doc_hits += 1
        if has_filler:
            filler_hits += 1

        if len(words) >= 50 and term_hits >= 2 and not has_filler:
            retained_ids.add(rec["document_id"])
        else:
            excluded_ids.append(rec["document_id"])

    pairwise_jaccards: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = len(token_sets[i] | token_sets[j])
            if union > 0:
                pairwise_jaccards.append(len(token_sets[i] & token_sets[j]) / union)

    mean_jaccard = round(sum(pairwise_jaccards) / len(pairwise_jaccards), 4) if pairwise_jaccards else 0.0
    effective_train = [
        r for r in train_records if r.get("data_origin") != "placeholder" or r["document_id"] in retained_ids
    ]

    if len(retained_ids) == len(placeholder_docs):
        decision = "retained_all"
        reason = (
            f"All {len(placeholder_docs)} placeholder PDFs contain substantive native-PDF resume content "
            f"(median {statistics.median(word_counts):.0f} words, {core_term_doc_hits}/{len(placeholder_docs)} "
            f"contain core resume sections/terms, 0 lorem-ipsum fillers, mean pairwise token Jaccard "
            f"{mean_jaccard:.3f}); only contact fields use synthetic placeholders."
        )
    elif retained_ids:
        decision = "retained_filtered_subset"
        reason = (
            f"Retained {len(retained_ids)}/{len(placeholder_docs)} placeholder resumes meeting word-count "
            f"and core resume-section thresholds; excluded {len(excluded_ids)} low-content samples."
        )
    else:
        decision = "excluded_all"
        reason = (
            f"Excluded all {len(placeholder_docs)} placeholder resumes for lacking meaningful "
            "resume vocabulary or containing filler text."
        )

    report = {
        "placeholder_count": len(placeholder_docs),
        "retained_count": len(retained_ids),
        "excluded_count": len(excluded_ids),
        "min_words": min(word_counts),
        "median_words": round(statistics.median(word_counts), 1),
        "max_words": max(word_counts),
        "core_resume_term_docs": core_term_doc_hits,
        "boilerplate_filler_docs": filler_hits,
        "mean_pairwise_token_jaccard": mean_jaccard,
        "decision": decision,
        "reason": reason,
    }
    return effective_train, report


def build_pipeline(model_key: str) -> Pipeline:
    """Create a fresh sparse TF-IDF + classical classifier scikit-learn Pipeline."""
    if model_key not in MODEL_CONFIGS:
        raise KeyError(f"Unknown model key: {model_key}")
    params = MODEL_CONFIGS[model_key]["params"]
    if model_key == "logistic_regression":
        clf = LogisticRegression(**params)
    elif model_key == "multinomial_nb":
        clf = MultinomialNB(**params)
    elif model_key == "linear_svc":
        clf = LinearSVC(**params)
    else:  # pragma: no cover - guarded above
        raise KeyError(model_key)

    vec = TfidfVectorizer(
        analyzer=TFIDF_CONFIG["analyzer"],
        ngram_range=tuple(TFIDF_CONFIG["ngram_range"]),
        max_features=TFIDF_CONFIG["max_features"],
        min_df=TFIDF_CONFIG["min_df"],
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        lowercase=TFIDF_CONFIG["lowercase"],
    )
    return Pipeline([("tfidf", vec), ("clf", clf)])


def _validate_folds(
    folds: list[tuple[np.ndarray, np.ndarray]],
    labels: list[str],
    groups: list[str],
) -> bool:
    expected_classes = set(DOCUMENT_CLASSES)
    for tr_idx, va_idx in folds:
        tr_classes = {labels[i] for i in tr_idx}
        va_classes = {labels[i] for i in va_idx}
        if tr_classes != expected_classes or va_classes != expected_classes:
            return False
        tr_groups = {groups[i] for i in tr_idx}
        va_groups = {groups[i] for i in va_idx}
        if not tr_groups.isdisjoint(va_groups):
            return False
    return True


def build_cv_folds(
    texts: list[str],
    labels: list[str],
    groups: list[str],
    target_splits: int = TARGET_CV_FOLDS,
    fallback_splits: int = FALLBACK_CV_FOLDS,
    seed: int = SEED,
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]], str | None]:
    """Build reproducible group-disjoint stratified folds, trying 5 folds then 3 folds."""
    for n_splits in (target_splits, fallback_splits):
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = list(splitter.split(texts, labels, groups))
            if _validate_folds(folds, labels, groups):
                note = (
                    None
                    if n_splits == target_splits
                    else f"Reduced CV from {target_splits} to {fallback_splits} folds so every fold contains all 5 classes."
                )
                return n_splits, folds, note
        except ValueError:
            continue
    raise RuntimeError(
        "Unable to construct valid group-disjoint StratifiedGroupKFold splits covering all 5 classes."
    )


def _compute_per_class_metrics(
    y_true: list[str],
    y_pred: list[str],
    target_labels: list[str],
) -> dict[str, dict[str, float | int]]:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=target_labels, zero_division=0
    )
    return {
        cls: {
            "precision": round(float(p[idx]), 4),
            "recall": round(float(r[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }
        for idx, cls in enumerate(target_labels)
    }


def evaluate_cv_model(
    model_key: str,
    texts: list[str],
    labels: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run training-only CV for one candidate model, fitting TF-IDF independently per fold."""
    labels_list = list(DOCUMENT_CLASSES)
    fold_metrics: dict[str, list[float]] = defaultdict(list)
    oof_true: list[str] = []
    oof_pred: list[str] = []
    t0 = time.perf_counter()

    for tr_idx, va_idx in folds:
        x_tr = [texts[i] for i in tr_idx]
        y_tr = [labels[i] for i in tr_idx]
        x_va = [texts[i] for i in va_idx]
        y_va = [labels[i] for i in va_idx]

        pipe = build_pipeline(model_key)
        pipe.fit(x_tr, y_tr)
        preds = list(pipe.predict(x_va))

        oof_true.extend(y_va)
        oof_pred.extend(preds)

        acc = float(accuracy_score(y_va, preds))
        mp, mr, mf1, _ = precision_recall_fscore_support(
            y_va, preds, labels=labels_list, average="macro", zero_division=0
        )
        _, _, wf1, _ = precision_recall_fscore_support(
            y_va, preds, labels=labels_list, average="weighted", zero_division=0
        )
        fold_metrics["accuracy"].append(acc)
        fold_metrics["macro_precision"].append(float(mp))
        fold_metrics["macro_recall"].append(float(mr))
        fold_metrics["macro_f1"].append(float(mf1))
        fold_metrics["weighted_f1"].append(float(wf1))

    cv_elapsed = time.perf_counter() - t0
    summary_stats = {
        metric: {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
        }
        for metric, vals in fold_metrics.items()
    }
    return {
        "cv_fold_summary": summary_stats,
        "oof_overall": {
            "accuracy": round(float(accuracy_score(oof_true, oof_pred)), 4),
            "macro_precision": round(
                float(precision_recall_fscore_support(oof_true, oof_pred, labels=labels_list, average="macro", zero_division=0)[0]),
                4,
            ),
            "macro_recall": round(
                float(precision_recall_fscore_support(oof_true, oof_pred, labels=labels_list, average="macro", zero_division=0)[1]),
                4,
            ),
            "macro_f1": round(
                float(precision_recall_fscore_support(oof_true, oof_pred, labels=labels_list, average="macro", zero_division=0)[2]),
                4,
            ),
            "weighted_f1": round(
                float(precision_recall_fscore_support(oof_true, oof_pred, labels=labels_list, average="weighted", zero_division=0)[2]),
                4,
            ),
        },
        "oof_per_class": _compute_per_class_metrics(oof_true, oof_pred, labels_list),
        "cv_training_seconds": round(cv_elapsed, 4),
    }


def evaluate_dev_split(
    pipe: Pipeline,
    records: list[dict[str, str]],
    split_name: str,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on validation_genuine or validation_synthetic separately."""
    if split_name not in ("validation_genuine", "validation_synthetic"):
        raise ValueError(f"Disallowed validation split name: {split_name}")

    texts = [r["cleaned_text"] for r in records]
    y_true = [r["label"] for r in records]
    y_pred = list(pipe.predict(texts))

    supported = [cls for cls in DOCUMENT_CLASSES if cls in set(y_true)]
    unsupported = [cls for cls in DOCUMENT_CLASSES if cls not in supported]

    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=supported, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=supported, average="weighted", zero_division=0
    )
    unsupported_pred_counts = {
        cls: sum(1 for p in y_pred if p == cls) for cls in unsupported
    }

    return {
        "split_name": split_name,
        "total_samples": len(records),
        "supported_classes": supported,
        "unsupported_classes": unsupported,
        "accuracy": round(acc, 4),
        "supported_macro_precision": round(float(mp), 4),
        "supported_macro_recall": round(float(mr), 4),
        "supported_macro_f1": round(float(mf1), 4),
        "supported_weighted_f1": round(float(wf1), 4),
        "per_class_supported": _compute_per_class_metrics(y_true, y_pred, supported),
        "unsupported_class_predictions": unsupported_pred_counts,
    }


def select_candidate(candidate_results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Select one preferred baseline candidate balancing CV macro-F1, stability, val, and speed."""
    best_f1 = max(r["cv"]["cv_fold_summary"]["macro_f1"]["mean"] for r in candidate_results.values())
    near_best = [
        (key, res)
        for key, res in candidate_results.items()
        if best_f1 - res["cv"]["cv_fold_summary"]["macro_f1"]["mean"] <= 0.005
    ]
    # Rank near-tied models by lower CV std, higher genuine validation F1, then faster fit time
    chosen_key, chosen_res = sorted(
        near_best,
        key=lambda item: (
            round(item[1]["cv"]["cv_fold_summary"]["macro_f1"]["std"], 4),
            -round(item[1]["validation_genuine"]["supported_macro_f1"], 4),
            item[1]["full_fit_seconds"],
        ),
    )[0]

    cv_f1 = chosen_res["cv"]["cv_fold_summary"]["macro_f1"]
    gen_f1 = chosen_res["validation_genuine"]["supported_macro_f1"]
    syn_f1 = chosen_res["validation_synthetic"]["supported_macro_f1"]
    rationale = (
        f"Selected {chosen_key} ({MODEL_CONFIGS[chosen_key]['display_name']}): achieved strong 5-fold "
        f"CV macro-F1={cv_f1['mean']:.4f} +/- {cv_f1['std']:.4f}, validation_genuine supported "
        f"macro-F1={gen_f1:.4f}, and validation_synthetic supported macro-F1={syn_f1:.4f} in "
        f"{chosen_res['full_fit_seconds']:.4f}s full fit."
    )
    return chosen_key, rationale


def run_training(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Execute full Phase 1.4 TF-IDF baseline training, CV, dev validation, and artifact persistence."""
    start_time = time.monotonic()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    loaded = load_and_verify_datasets(processed_dir)
    raw_train = loaded["partitions"]["train"]
    val_genuine = loaded["partitions"]["validation_genuine"]
    val_synthetic = loaded["partitions"]["validation_synthetic"]

    effective_train, placeholder_report = assess_placeholder_resumes(raw_train)
    eff_counts = Counter(r["label"] for r in effective_train)
    effective_train_counts = {cls: eff_counts.get(cls, 0) for cls in DOCUMENT_CLASSES}

    train_texts = [r["cleaned_text"] for r in effective_train]
    train_labels = [r["label"] for r in effective_train]
    train_groups = [r["group_id"] for r in effective_train]

    n_folds, folds, cv_note = build_cv_folds(train_texts, train_labels, train_groups)
    models_dir.mkdir(parents=True, exist_ok=True)

    candidate_results: dict[str, dict[str, Any]] = {}
    saved_artifacts: dict[str, str] = {}
    vocab_size = 0

    for model_key in MODEL_CONFIGS:
        cv_res = evaluate_cv_model(model_key, train_texts, train_labels, folds)

        fit_t0 = time.perf_counter()
        full_pipe = build_pipeline(model_key)
        full_pipe.fit(train_texts, train_labels)
        full_fit_seconds = round(time.perf_counter() - fit_t0, 4)

        tfidf_step: TfidfVectorizer = full_pipe.named_steps["tfidf"]
        vocab_size = len(tfidf_step.vocabulary_)

        gen_res = evaluate_dev_split(full_pipe, val_genuine, "validation_genuine")
        syn_res = evaluate_dev_split(full_pipe, val_synthetic, "validation_synthetic")

        artifact_path = models_dir / f"{model_key}_pipeline.joblib"
        joblib.dump(full_pipe, artifact_path, compress=3)
        saved_artifacts[model_key] = artifact_path.name

        rss_mb = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)

        candidate_results[model_key] = {
            "cv": cv_res,
            "full_fit_seconds": full_fit_seconds,
            "validation_genuine": gen_res,
            "validation_synthetic": syn_res,
        }

    selected_key, selection_rationale = select_candidate(candidate_results)

    elapsed_seconds = round(time.monotonic() - start_time, 2)
    peak_rss_mb = round(max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024)), 2)

    results: dict[str, Any] = {
        "phase": "1.4",
        "dataset_counts": loaded["dataset_counts"],
        "effective_train_counts": {
            "total": len(effective_train),
            "by_class": effective_train_counts,
        },
        "placeholder_assessment": placeholder_report,
        "tfidf_config": {
            **TFIDF_CONFIG,
            "vocabulary_size": vocab_size,
            "sparse_matrix_output": True,
        },
        "cv_strategy": {
            "method": "StratifiedGroupKFold",
            "n_splits": n_folds,
            "shuffle": True,
            "random_state": SEED,
            "note": cv_note,
        },
        "model_configs": MODEL_CONFIGS,
        "candidate_results": candidate_results,
        "selected_candidate": {
            "model_key": selected_key,
            "display_name": MODEL_CONFIGS[selected_key]["display_name"],
            "artifact": saved_artifacts[selected_key],
            "rationale": selection_rationale,
        },
        "saved_artifacts": saved_artifacts,
        "leakage_checks": loaded["leakage_checks"],
        "resource_metrics": {
            "peak_rss_mb": peak_rss_mb,
            "elapsed_seconds": elapsed_seconds,
            "parallel_workers": 1,
        },
        "known_limitations": [
            "Invoice has 0 genuine training or validation documents; validation_genuine covers Receipt, Letter, and Form only.",
            "Resume has 0 genuine training or validation documents; training relies on synthetic OCR images plus 16 native-PDF placeholder resumes.",
            "test_genuine (including 7 Careerflow/ResumeBench PDFs), test_synthetic, unknown_val, and unknown_test remain untouched for Phase 1.5.",
            "No probability calibration, threshold optimization, or Unknown rejection is applied in Phase 1.4.",
        ],
    }

    results_path = models_dir / "training_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Phase 1.4 Training Summary ===")
    print(f"Effective train: {len(effective_train)} | TF-IDF vocab: {vocab_size} | CV folds: {n_folds}")
    for key, res in candidate_results.items():
        cv_m = res["cv"]["cv_fold_summary"]
        print(
            f"  {key:20s} | CV macro-F1={cv_m['macro_f1']['mean']:.4f}+/-{cv_m['macro_f1']['std']:.4f} "
            f"| gen_val_F1={res['validation_genuine']['supported_macro_f1']:.4f} "
            f"| syn_val_F1={res['validation_synthetic']['supported_macro_f1']:.4f} "
            f"| cv_s={res['cv']['cv_training_seconds']:.3f}"
        )
    print(f"Selected: {selected_key} | Artifact: {saved_artifacts[selected_key]}")
    print(f"Peak RSS: {peak_rss_mb:.1f} MiB | Total time: {elapsed_seconds:.2f}s")
    return results


if __name__ == "__main__":
    run_training()
