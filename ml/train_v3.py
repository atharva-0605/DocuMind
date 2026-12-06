"""Stage 1, Phase 1.7.3: Version 3 model training, source generalization, calibration, rejection tuning, and freeze.

Strictly uses only training (1,098) and development (258 known + 131 Unknown) partitions
under E:/DocuSafe_Data_V3. Historical and fresh test texts are NEVER accessed or evaluated.
Version 1, Version 2, models/active_model.json, and E:/DocuSafe_Data_V2 remain untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import psutil
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ml.calibrate import (
    SigmoidCalibratedPipeline,
    TemperatureScaledPipeline,
    _stable_softmax,
    compute_calibration_metrics,
    fit_sigmoid_calibrators_from_oof,
    fit_temperature_from_oof,
)
from ml.config import DATA_DIR, DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS, V3_DATA_DIR
from ml.features_v3 import SEED, V3_CANDIDATE_SPECS, build_v3_candidate_pipeline
from ml.improve_v2 import SOURCE_HOLDOUT_SPLITS
from ml.predict_v3 import (
    apply_v3_rejection_decision,
    build_frozen_v3_rejection_config,
    build_v3_similarity_index,
    compute_v3_familiarity_scores,
    compute_v3_vocab_coverage,
    load_verified_v3_predictor,
    predict_v3_batch,
    save_v3_rejection_config,
)
from ml.preprocess import DOCUMENTS_COLUMNS, SPLITS_COLUMNS
from ml.rejection import load_verified_predictor, predict_documents

TRAIN_SPLITS: frozenset[str] = frozenset({"train", "train_additional"})
DEV_KNOWN_SPLITS: frozenset[str] = frozenset({"validation_genuine", "validation_synthetic", "val_additional_known"})
DEV_UNKNOWN_SPLITS: frozenset[str] = frozenset({"unknown_val", "unknown_val_additional"})
HIST_TEST_SPLITS: frozenset[str] = frozenset({"test_genuine", "test_synthetic", "unknown_test"})
FRESH_TEST_SPLITS: frozenset[str] = frozenset({"test_fresh_genuine", "test_fresh_synthetic", "unknown_test_fresh"})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_ids(doc_ids: list[str]) -> str:
    payload = "\n".join(sorted(doc_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _cv_group_id(row: dict[str, str]) -> str:
    tpl = row.get("template_group", "")
    if tpl.startswith(("fatura2:", "irs_fam:")):
        return tpl
    return row["group_id"]


def load_v3_train_and_dev_only(v3_dir: Path = V3_DATA_DIR) -> dict[str, Any]:
    """Load strictly training and development records while auditing test exclusion and zero leakage."""
    proc_dir = v3_dir / "processed"
    with (proc_dir / "documents.csv").open("r", encoding="utf-8", newline="") as f:
        docs_rows = list(csv.DictReader(f))
    with (proc_dir / "splits.csv").open("r", encoding="utf-8", newline="") as f:
        split_rows = list(csv.DictReader(f))
    with (v3_dir / "manifest_v3.csv").open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    docs_by_id = {r["document_id"]: r for r in docs_rows}
    man_by_id = {r["doc_id"]: r for r in manifest_rows}

    split_counts: Counter[str] = Counter()
    group_parts: dict[str, set[str]] = defaultdict(set)
    train_ids: list[str] = []
    dev_ids: list[str] = []

    train_records: list[dict[str, str]] = []
    dev_known_records: list[dict[str, str]] = []
    dev_unknown_records: list[dict[str, str]] = []

    for sp in split_rows:
        did = sp["document_id"]
        split_name = sp["split"]
        split_counts[split_name] += 1
        doc = docs_by_id[did]
        meta = man_by_id[did]
        group_parts[doc["group_id"]].add(split_name)

        if split_name in HIST_TEST_SPLITS or split_name in FRESH_TEST_SPLITS:
            # Never load text or inspect content of historical/fresh test partitions.
            continue

        merged = {
            **doc,
            "document_subtype": meta["document_subtype"],
            "template_group": meta["template_group"],
            "organization_group": meta["organization_group"],
            "split": split_name,
            "cv_group_id": _cv_group_id({**doc, "template_group": meta["template_group"]}),
        }
        if split_name in TRAIN_SPLITS:
            if doc["label"] == UNKNOWN_CLASS:
                raise ValueError(f"Unknown document {did} cannot enter training split {split_name}.")
            train_ids.append(did)
            train_records.append(merged)
        elif split_name in DEV_KNOWN_SPLITS:
            if doc["label"] == UNKNOWN_CLASS:
                raise ValueError(f"Unknown document {did} cannot enter known dev split {split_name}.")
            dev_ids.append(did)
            dev_known_records.append(merged)
        elif split_name in DEV_UNKNOWN_SPLITS:
            if doc["label"] != UNKNOWN_CLASS:
                raise ValueError(f"Known document {did} cannot enter unknown dev split {split_name}.")
            dev_ids.append(did)
            dev_unknown_records.append(merged)
        else:
            raise ValueError(f"Unrecognized split name in V3 splits.csv: {split_name}")

    leaked_groups = [g for g, sps in group_parts.items() if len(sps) > 1]
    if leaked_groups:
        raise ValueError(f"Cross-split group leakage detected: {len(leaked_groups)} groups.")

    assert len(train_records) == 1098, f"Expected 1098 train docs, got {len(train_records)}"
    assert len(dev_known_records) == 258, f"Expected 258 dev known docs, got {len(dev_known_records)}"
    assert len(dev_unknown_records) == 131, f"Expected 131 dev unknown docs, got {len(dev_unknown_records)}"

    return {
        "train": train_records,
        "dev_known": dev_known_records,
        "dev_unknown": dev_unknown_records,
        "split_counts": dict(sorted(split_counts.items())),
        "fingerprints": {
            "dataset_fingerprint": _sha256_file(proc_dir / "splits.csv")[:32],
            "train_partition_fingerprint": _sha256_ids(train_ids),
            "dev_partition_fingerprint": _sha256_ids(dev_ids),
            "fresh_eval_manifest_fingerprint": _sha256_file(proc_dir / "fresh_eval_manifest.json")[:32],
        },
    }


def _count_pipeline_features(pipe: Pipeline) -> int:
    feat = pipe.named_steps["tfidf"]
    if hasattr(feat, "vocabulary_"):
        return len(feat.vocabulary_)
    total = 0
    for name, sub in feat.transformer_list:
        if hasattr(sub, "vocabulary_"):
            total += len(sub.vocabulary_)
        elif hasattr(sub, "named_steps") and "tfidf" in sub.named_steps:
            total += len(sub.named_steps["tfidf"].vocabulary_)
        elif hasattr(sub, "named_steps") and "scale" in sub.named_steps:
            total += int(getattr(sub.named_steps["scale"], "n_features_in_", 19))
    return total


def _benchmark_latency(model: Any, texts: list[str], sample_limit: int = 120) -> dict[str, float]:
    sample = texts[:sample_limit]
    if not sample:
        return {"avg_ms": 0.0, "p95_ms": 0.0}
    times_ms: list[float] = []
    for t in sample:
        t0 = time.perf_counter()
        _ = model.predict_proba([t])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "avg_ms": round(statistics.mean(times_ms), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
    }


def _evaluate_candidate_cv(
    candidate_key: str,
    train_records: list[dict[str, str]],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run identical 5-fold StratifiedGroupKFold cross-validation with fold-only fitting."""
    texts = [r["cleaned_text"] for r in train_records]
    labels = [r["label"] for r in train_records]
    classes_sorted = sorted(DOCUMENT_CLASSES)

    cv_t0 = time.perf_counter()
    fold_accs: list[float] = []
    fold_f1s: list[float] = []
    fold_wf1s: list[float] = []
    oof_preds = [""] * len(train_records)
    conv_warnings = 0

    for tr_idx, va_idx in folds:
        x_tr = [texts[i] for i in tr_idx]
        y_tr = [labels[i] for i in tr_idx]
        x_va = [texts[i] for i in va_idx]
        y_va = [labels[i] for i in va_idx]

        pipe = build_v3_candidate_pipeline(candidate_key)
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            pipe.fit(x_tr, y_tr)
            if any("failed to converge" in str(w.message).lower() for w in wrec):
                conv_warnings += 1

        preds = list(pipe.predict(x_va))
        for pos, orig_i in enumerate(va_idx):
            oof_preds[orig_i] = str(preds[pos])
        fold_accs.append(float(accuracy_score(y_va, preds)))
        _, _, mf1, _ = precision_recall_fscore_support(y_va, preds, labels=classes_sorted, average="macro", zero_division=0)
        _, _, wf1, _ = precision_recall_fscore_support(y_va, preds, labels=classes_sorted, average="weighted", zero_division=0)
        fold_f1s.append(float(mf1))
        fold_wf1s.append(float(wf1))

    cv_elapsed = time.perf_counter() - cv_t0
    p_oof, r_oof, f_oof, _ = precision_recall_fscore_support(labels, oof_preds, labels=classes_sorted, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(labels, oof_preds, labels=classes_sorted, average=None, zero_division=0)

    fit_t0 = time.perf_counter()
    full_pipe = build_v3_candidate_pipeline(candidate_key)
    full_pipe.fit(texts, labels)
    fit_s = time.perf_counter() - fit_t0
    lat = _benchmark_latency(full_pipe, texts)

    return {
        "metrics": {
            "description": V3_CANDIDATE_SPECS[candidate_key]["description"],
            "cv_accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "cv_accuracy_std": round(float(np.std(fold_accs, ddof=0)), 4),
            "cv_macro_precision_oof": round(float(p_oof), 4),
            "cv_macro_recall_oof": round(float(r_oof), 4),
            "cv_macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "cv_macro_f1_std": round(float(np.std(fold_f1s, ddof=0)), 4),
            "cv_weighted_f1_mean": round(float(np.mean(fold_wf1s)), 4),
            "per_class_cv": {
                c: {
                    "support": int(sc[i]),
                    "precision": round(float(pc[i]), 4),
                    "recall": round(float(rc[i]), 4),
                    "f1": round(float(fc[i]), 4),
                }
                for i, c in enumerate(classes_sorted)
            },
            "convergence_warnings": conv_warnings,
            "feature_count": _count_pipeline_features(full_pipe),
            "cv_seconds": round(cv_elapsed, 2),
            "full_fit_seconds": round(fit_s, 3),
            "avg_model_latency_ms": lat["avg_ms"],
            "p95_model_latency_ms": lat["p95_ms"],
        },
        "full_pipeline": full_pipe,
    }


def _evaluate_source_holdouts(
    candidate_key: str,
    train_records: list[dict[str, str]],
) -> dict[str, Any]:
    """Run feasible single-source holdouts, V3 multi-source holdouts, and V2 3-split reproduction."""
    all_sources = sorted({r["source_name"] for r in train_records})
    single_runs: dict[str, Any] = {}
    infeasible_sources: dict[str, str] = {}

    for src_name in all_sources:
        seen = [r for r in train_records if r["source_name"] != src_name]
        held = [r for r in train_records if r["source_name"] == src_name]
        missing_cls = [c for c in DOCUMENT_CLASSES if sum(1 for r in seen if r["label"] == c) == 0]
        if missing_cls:
            infeasible_sources[src_name] = f"Removing leaves 0 training support for {missing_cls}"
            continue

        hp = build_v3_candidate_pipeline(candidate_key)
        hp.fit([r["cleaned_text"] for r in seen], [r["label"] for r in seen])
        yt = [r["label"] for r in held]
        yp = list(hp.predict([r["cleaned_text"] for r in held]))
        acc = float(accuracy_score(yt, yp))
        supp_labels = sorted(set(yt))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=supp_labels, average="macro", zero_division=0)
        conf_counts = dict(Counter(yp))
        single_runs[src_name] = {
            "held_out_source": src_name,
            "train_seen": len(seen),
            "held_out_count": len(held),
            "supported_classes": supp_labels,
            "recall_or_accuracy": round(acc, 4),
            "macro_f1_supported": round(float(mf1), 4),
            "prediction_distribution": conf_counts,
        }

    # Multi-source V3 balanced holdout protocol (one unseen source per known class where >=2 sources exist)
    v3_multi_splits: tuple[tuple[str, dict[str, str]], ...] = (
        (
            "V3_MultiHoldout_New_and_Diverse",
            {
                "Invoice": "mathieu1256/FATURA2-invoices",
                "Receipt": "jsdnrs/ICDAR2019-SROIE",
                "Resume": "LithiVR/Resumes",
                "Letter": "FEC Advisory Opinions (Final Opinions)",
                "Form": "U.S. IRS Public Blank Forms",
            },
        ),
        (
            "V3_MultiHoldout_Original_Minority",
            {
                "Invoice": "AyoubChLin/Company-document-dataset-v2 (invoice)",
                "Receipt": "Voxel51/consolidated_receipt_dataset",
                "Resume": "LithiVR/Resumes",
                "Letter": "Federal Reserve SR Letters",
                "Form": "U.S. OPM Standard & Optional Forms",
            },
        ),
        (
            "V3_MultiHoldout_Majority_Synthetic_SEC",
            {
                "Invoice": "katanaml-org/invoices-donut-data-v1",
                "Receipt": "albertobarnabo/synthetic-receipts-ocr",
                "Resume": "LithiVR/Resumes",
                "Letter": "SEC EDGAR Staff Comment Letters (UPLOAD)",
                "Form": "hyturing/US_tax_forms_donut",
            },
        ),
    )

    multi_runs: dict[str, Any] = {}
    for hname, hmap in v3_multi_splits:
        seen = [r for r in train_records if r["source_name"] != hmap[r["label"]]]
        held = [r for r in train_records if r["source_name"] == hmap[r["label"]]]
        hp = build_v3_candidate_pipeline(candidate_key)
        hp.fit([r["cleaned_text"] for r in seen], [r["label"] for r in seen])
        yt = [r["label"] for r in held]
        yp = list(hp.predict([r["cleaned_text"] for r in held]))
        acc = float(accuracy_score(yt, yp))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=sorted(DOCUMENT_CLASSES), average="macro", zero_division=0)
        per_cls = {}
        for c in DOCUMENT_CLASSES:
            idx = [i for i, y in enumerate(yt) if y == c]
            corr = sum(1 for i in idx if yp[i] == c)
            per_cls[c] = {"source": hmap[c], "count": len(idx), "correct": corr, "recall": round(corr / len(idx), 4) if idx else 0.0}
        multi_runs[hname] = {
            "train_seen": len(seen),
            "held_out": len(held),
            "accuracy": round(acc, 4),
            "macro_f1": round(float(mf1), 4),
            "per_class": per_cls,
        }

    # Reproduce V2 3-split holdout protocol on V3 training data separately
    v2_proto_runs: dict[str, Any] = {}
    for hname, hmap in SOURCE_HOLDOUT_SPLITS:
        seen = [r for r in train_records if r["source_name"] != hmap[r["label"]]]
        held = [r for r in train_records if r["source_name"] == hmap[r["label"]]]
        hp = build_v3_candidate_pipeline(candidate_key)
        hp.fit([r["cleaned_text"] for r in seen], [r["label"] for r in seen])
        yt = [r["label"] for r in held]
        yp = list(hp.predict([r["cleaned_text"] for r in held]))
        acc = float(accuracy_score(yt, yp))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=sorted(DOCUMENT_CLASSES), average="macro", zero_division=0)
        v2_proto_runs[hname] = {"train_seen": len(seen), "held_out": len(held), "accuracy": round(acc, 4), "macro_f1": round(float(mf1), 4)}

    single_accs = [v["recall_or_accuracy"] for v in single_runs.values()]
    total_held = sum(v["held_out_count"] for v in single_runs.values())
    weighted_single = (
        sum(v["recall_or_accuracy"] * v["held_out_count"] for v in single_runs.values()) / total_held
        if total_held
        else 0.0
    )
    worst_entry = min(single_runs.values(), key=lambda x: x["recall_or_accuracy"])
    multi_accs = [v["accuracy"] for v in multi_runs.values()]
    multi_f1s = [v["macro_f1"] for v in multi_runs.values()]

    return {
        "feasible_single_source_experiments": len(single_runs),
        "infeasible_single_sources": infeasible_sources,
        "single_source_runs": single_runs,
        "single_source_mean_accuracy": round(statistics.mean(single_accs), 4),
        "single_source_sample_weighted_accuracy": round(weighted_single, 4),
        "worst_single_source": {"source": worst_entry["held_out_source"], "accuracy": worst_entry["recall_or_accuracy"], "count": worst_entry["held_out_count"]},
        "v3_multi_source_runs": multi_runs,
        "v3_multi_source_mean_accuracy": round(statistics.mean(multi_accs), 4),
        "v3_multi_source_mean_macro_f1": round(statistics.mean(multi_f1s), 4),
        "v2_protocol_on_v3_train_runs": v2_proto_runs,
        "v2_protocol_on_v3_mean_accuracy": round(statistics.mean(v["accuracy"] for v in v2_proto_runs.values()), 4),
        "v2_protocol_on_v3_mean_macro_f1": round(statistics.mean(v["macro_f1"] for v in v2_proto_runs.values()), 4),
    }


def _evaluate_dev_known(model: Any, dev_known: list[dict[str, str]]) -> dict[str, Any]:
    """Evaluate closed-set predictions across the 258 known development documents and subsets."""
    classes_sorted = sorted(DOCUMENT_CLASSES)
    texts = [r["cleaned_text"] for r in dev_known]
    y_true = [r["label"] for r in dev_known]
    y_pred = [str(p) for p in model.predict(texts)]

    def _subset_metrics(indices: list[int], present_only: bool = True) -> dict[str, Any]:
        sub_t = [y_true[i] for i in indices]
        sub_p = [y_pred[i] for i in indices]
        lbls = sorted(set(sub_t)) if present_only else classes_sorted
        p, r, f1, _ = precision_recall_fscore_support(sub_t, sub_p, labels=lbls, average="macro", zero_division=0)
        return {
            "n": len(indices),
            "present_classes": sorted(set(sub_t)),
            "accuracy": round(float(accuracy_score(sub_t, sub_p)), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
        }

    all_idx = list(range(len(dev_known)))
    by_split = {
        "combined_known_258": _subset_metrics(all_idx, present_only=False),
        "existing_genuine_95": _subset_metrics([i for i, r in enumerate(dev_known) if r["split"] == "validation_genuine"]),
        "existing_synthetic_89": _subset_metrics([i for i, r in enumerate(dev_known) if r["split"] == "validation_synthetic"]),
        "additional_known_74": _subset_metrics([i for i, r in enumerate(dev_known) if r["split"] == "val_additional_known"]),
        "combined_genuine_169": _subset_metrics([i for i, r in enumerate(dev_known) if r["data_origin"] == "genuine"]),
        "combined_synthetic_89": _subset_metrics([i for i, r in enumerate(dev_known) if r["data_origin"] == "synthetic"]),
    }

    pc, rc, fc, sc = precision_recall_fscore_support(y_true, y_pred, labels=classes_sorted, average=None, zero_division=0)
    per_class = {
        c: {"support": int(sc[i]), "precision": round(float(pc[i]), 4), "recall": round(float(rc[i]), 4), "f1": round(float(fc[i]), 4)}
        for i, c in enumerate(classes_sorted)
    }

    by_source = {}
    for sname in sorted({r["source_name"] for r in dev_known}):
        s_idx = [i for i, r in enumerate(dev_known) if r["source_name"] == sname]
        by_source[sname] = _subset_metrics(s_idx)

    cm = confusion_matrix(y_true, y_pred, labels=classes_sorted).tolist()
    c_idx = {c: i for i, c in enumerate(classes_sorted)}
    pair_conf = {
        "receipt_pred_as_form": cm[c_idx["Receipt"]][c_idx["Form"]],
        "form_pred_as_receipt": cm[c_idx["Form"]][c_idx["Receipt"]],
        "invoice_pred_as_receipt": cm[c_idx["Invoice"]][c_idx["Receipt"]],
        "receipt_pred_as_invoice": cm[c_idx["Receipt"]][c_idx["Invoice"]],
        "letter_pred_as_form": cm[c_idx["Letter"]][c_idx["Form"]],
    }

    return {
        "subsets": by_split,
        "per_class": per_class,
        "by_source": by_source,
        "confusion_labels": classes_sorted,
        "confusion_matrix": cm,
        "key_pair_confusions": pair_conf,
    }


def _evaluate_calibration_v3(
    candidate_key: str,
    base_pipe: Pipeline,
    train_records: list[dict[str, str]],
    dev_known: list[dict[str, str]],
) -> dict[str, Any]:
    """Compare Raw LR vs Training-OOF Temperature Scaling vs Sigmoid Calibration (nested + dev)."""
    t0 = time.perf_counter()
    texts = [r["cleaned_text"] for r in train_records]
    labels = [r["label"] for r in train_records]
    groups = [r["cv_group_id"] for r in train_records]
    classes = list(base_pipe.named_steps["clf"].classes_)

    # 1. Generate 5-fold OOF raw scores & probabilities
    cv5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_raw_p = np.zeros((len(texts), len(classes)), dtype=np.float64)
    oof_scores = np.zeros((len(texts), len(classes)), dtype=np.float64)
    for tr_i, va_i in cv5.split(texts, labels, groups):
        p = build_v3_candidate_pipeline(candidate_key)
        p.fit([texts[i] for i in tr_i], [labels[i] for i in tr_i])
        oof_raw_p[va_i] = p.predict_proba([texts[i] for i in va_i])
        oof_scores[va_i] = p.decision_function([texts[i] for i in va_i])

    # 2. Nested 5x4 CV comparison across Raw vs Temperature Scaling vs Sigmoid
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    n_raw_p = np.zeros((len(texts), len(classes)), dtype=np.float64)
    n_ts_p = np.zeros((len(texts), len(classes)), dtype=np.float64)
    n_sig_p = np.zeros((len(texts), len(classes)), dtype=np.float64)
    fold_temps: list[float] = []

    for tr_o, te_o in outer_cv.split(texts, labels, groups):
        xo_tr = [texts[i] for i in tr_o]
        yo_tr = [labels[i] for i in tr_o]
        go_tr = [groups[i] for i in tr_o]
        xo_te = [texts[i] for i in te_o]

        inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
        in_scores = np.zeros((len(xo_tr), len(classes)), dtype=np.float64)
        for itr, iva in inner_cv.split(xo_tr, yo_tr, go_tr):
            ip = build_v3_candidate_pipeline(candidate_key)
            ip.fit([xo_tr[i] for i in itr], [yo_tr[i] for i in itr])
            in_scores[iva] = ip.decision_function([xo_tr[i] for i in iva])

        op = build_v3_candidate_pipeline(candidate_key)
        op.fit(xo_tr, yo_tr)
        t_fold = fit_temperature_from_oof(in_scores, yo_tr, classes)
        fold_temps.append(round(t_fold, 4))
        cals_fold = fit_sigmoid_calibrators_from_oof(in_scores, yo_tr, classes)

        n_raw_p[te_o] = op.predict_proba(xo_te)
        n_ts_p[te_o] = TemperatureScaledPipeline(op, t_fold, classes).predict_proba(xo_te)
        n_sig_p[te_o] = SigmoidCalibratedPipeline(op, cals_fold, classes).predict_proba(xo_te)

    # 3. Fit full OOF calibrators
    temperature = fit_temperature_from_oof(oof_scores, labels, classes)
    sig_cals = fit_sigmoid_calibrators_from_oof(oof_scores, labels, classes)
    ts_pipe = TemperatureScaledPipeline(base_pipe, temperature, classes)
    sig_pipe = SigmoidCalibratedPipeline(base_pipe, sig_cals, classes)

    def _cal_summary(recs: list[dict[str, str]], model_obj: Any, raw_probs_ref: np.ndarray | None = None) -> tuple[dict[str, Any], np.ndarray]:
        rtexts = [r["cleaned_text"] for r in recs]
        rlabels = [r["label"] for r in recs]
        probs = np.asarray(model_obj.predict_proba(rtexts), dtype=np.float64)
        metrics = compute_calibration_metrics(rlabels, probs, classes)
        pred_i = np.argmax(probs, axis=1)
        preds = [classes[int(i)] for i in pred_i]
        err_confs = [float(np.max(probs[i])) for i in range(len(recs)) if preds[i] != rlabels[i]]
        argmax_changed = (
            int(np.sum(pred_i != np.argmax(raw_probs_ref, axis=1)))
            if raw_probs_ref is not None
            else 0
        )
        metrics["mean_error_confidence"] = round(statistics.mean(err_confs), 4) if err_confs else None
        metrics["error_count"] = len(err_confs)
        metrics["argmax_changed_vs_raw"] = argmax_changed
        metrics.pop("ece_bins", None)
        return metrics, probs

    gen_dev = [r for r in dev_known if r["data_origin"] == "genuine"]
    syn_dev = [r for r in dev_known if r["data_origin"] == "synthetic"]

    all_raw_m, all_raw_p = _cal_summary(dev_known, base_pipe)
    all_ts_m, _ = _cal_summary(dev_known, ts_pipe, all_raw_p)
    all_sig_m, _ = _cal_summary(dev_known, sig_pipe, all_raw_p)

    gen_raw_m, gen_raw_p = _cal_summary(gen_dev, base_pipe)
    gen_ts_m, _ = _cal_summary(gen_dev, ts_pipe, gen_raw_p)
    gen_sig_m, _ = _cal_summary(gen_dev, sig_pipe, gen_raw_p)

    syn_raw_m, syn_raw_p = _cal_summary(syn_dev, base_pipe)
    syn_ts_m, _ = _cal_summary(syn_dev, ts_pipe, syn_raw_p)
    syn_sig_m, _ = _cal_summary(syn_dev, sig_pipe, syn_raw_p)

    nested_summary = {
        "fold_temperatures": fold_temps,
        "raw": {k: v for k, v in compute_calibration_metrics(labels, n_raw_p, classes).items() if k != "ece_bins"},
        "temperature_scaled": {k: v for k, v in compute_calibration_metrics(labels, n_ts_p, classes).items() if k != "ece_bins"},
        "sigmoid_calibrated": {k: v for k, v in compute_calibration_metrics(labels, n_sig_p, classes).items() if k != "ece_bins"},
        "sigmoid_argmax_changes_nested": int(np.sum(np.argmax(n_raw_p, axis=1) != np.argmax(n_sig_p, axis=1))),
    }

    # Select best calibration method based on Genuine Dev NLL & ECE without hurting accuracy
    candidates_map = {
        "raw": (base_pipe, "uncalibrated_logistic_regression", all_raw_m, gen_raw_m),
        "temperature_scaled": (ts_pipe, f"temperature_scaled_logistic_regression(T={temperature:.4f})", all_ts_m, gen_ts_m),
        "sigmoid_calibrated": (sig_pipe, "oof_sigmoid_calibrated_logistic_regression", all_sig_m, gen_sig_m),
    }

    # Prefer TS over raw if TS improves genuine NLL; prefer sigmoid only if it beats TS meaningfully AND preserves accuracy
    best_key = "raw"
    best_nll = gen_raw_m["multiclass_log_loss"]
    if gen_ts_m["multiclass_log_loss"] < best_nll - 0.005 and gen_ts_m["accuracy"] >= gen_raw_m["accuracy"]:
        best_key = "temperature_scaled"
        best_nll = gen_ts_m["multiclass_log_loss"]
    if (
        gen_sig_m["multiclass_log_loss"] < best_nll - 0.01
        and gen_sig_m["accuracy"] >= gen_raw_m["accuracy"]
        and all_sig_m["accuracy"] >= all_raw_m["accuracy"]
    ):
        best_key = "sigmoid_calibrated"

    sel_model, sel_name, _, _ = candidates_map[best_key]

    return {
        "fitted_temperature": round(temperature, 6),
        "nested_cv_train": nested_summary,
        "dev_all_known_258": {"raw": all_raw_m, "temperature_scaled": all_ts_m, "sigmoid_calibrated": all_sig_m},
        "dev_genuine_169": {"raw": gen_raw_m, "temperature_scaled": gen_ts_m, "sigmoid_calibrated": gen_sig_m},
        "dev_synthetic_89": {"raw": syn_raw_m, "temperature_scaled": syn_ts_m, "sigmoid_calibrated": syn_sig_m},
        "selected_method_key": best_key,
        "selected_probability_method": sel_name,
        "selected_model": sel_model,
        "calibration_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _evaluate_rejection_dev(
    model: Any,
    sim_index: Any,
    dev_known: list[dict[str, str]],
    dev_unknown: list[dict[str, str]],
) -> dict[str, Any]:
    """Compare bounded rejection strategies A-D and optimize operating threshold on dev only."""
    t0 = time.perf_counter()
    classes = [str(c) for c in getattr(model, "classes_", DOCUMENT_CLASSES)]

    def _extract_signals(recs: list[dict[str, str]]) -> dict[str, np.ndarray]:
        texts = [r["cleaned_text"] for r in recs]
        probs = np.asarray(model.predict_proba(texts), dtype=np.float64)
        sorted_p = np.sort(probs, axis=1)[:, ::-1]
        max_p = sorted_p[:, 0]
        margin = max_p - sorted_p[:, 1]
        pred_cls = [classes[int(np.argmax(probs[i]))] for i in range(len(recs))]
        cent_s, pmax_s, gmax_s = compute_v3_familiarity_scores(model, texts, pred_cls, sim_index)
        vcov = np.array([compute_v3_vocab_coverage(t, sim_index.word_vocabulary) for t in texts], dtype=np.float64)
        return {
            "y_true": np.array([r["label"] for r in recs], dtype=object),
            "preds": np.array(pred_cls, dtype=object),
            "max_p": max_p,
            "margin": margin,
            "cent_sim": cent_s,
            "pred_max_sim": pmax_s,
            "global_max_sim": gmax_s,
            "vocab_cov": vcov,
        }

    kd = _extract_signals(dev_known)
    ud = _extract_signals(dev_unknown)

    # Known (1) vs Unknown (0) discrimination AUROC/AUPRC across continuous scores
    y_bin_known = np.concatenate([np.ones(len(dev_known), dtype=int), np.zeros(len(dev_unknown), dtype=int)])
    y_bin_unk = 1 - y_bin_known
    discrim = {}
    for sname, arr_k, arr_u in [
        ("max_probability", kd["max_p"], ud["max_p"]),
        ("probability_margin", kd["margin"], ud["margin"]),
        ("pred_max_train_similarity", kd["pred_max_sim"], ud["pred_max_sim"]),
        ("pred_centroid_similarity", kd["cent_sim"], ud["cent_sim"]),
        ("combined_prob_times_sim", kd["max_p"] * np.clip(kd["pred_max_sim"], 0.0, 1.0), ud["max_p"] * np.clip(ud["pred_max_sim"], 0.0, 1.0)),
    ]:
        scores_k = np.concatenate([arr_k, arr_u])
        discrim[sname] = {
            "auroc_known_vs_unknown": round(float(roc_auc_score(y_bin_known, scores_k)), 4),
            "auprc_known_positive": round(float(average_precision_score(y_bin_known, scores_k)), 4),
            "auprc_unknown_positive": round(float(average_precision_score(y_bin_unk, -scores_k)), 4),
        }

    def _score_mask(k_accept: np.ndarray, u_accept: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        kn = len(dev_known)
        un = len(dev_unknown)
        k_acc_cnt = int(np.sum(k_accept))
        k_corr = int(np.sum(k_accept & (kd["preds"] == kd["y_true"])))
        u_rej_cnt = int(np.sum(~u_accept))

        acc_rate = k_acc_cnt / kn
        acc_acc = (k_corr / k_acc_cnt) if k_acc_cnt > 0 else 0.0
        e2e_acc = k_corr / kn
        u_rej_rate = u_rej_cnt / un
        os_acc = (k_corr + u_rej_cnt) / (kn + un)

        per_cls = {}
        for c in DOCUMENT_CLASSES:
            cmask = kd["y_true"] == c
            tot = int(np.sum(cmask))
            ca = int(np.sum(cmask & k_accept))
            cc = int(np.sum(cmask & k_accept & (kd["preds"] == c)))
            per_cls[c] = {
                "total": tot,
                "accepted": ca,
                "acceptance_rate": round(ca / tot, 4) if tot else 0.0,
                "accepted_accuracy": round(cc / ca, 4) if ca else 0.0,
            }

        gen_mask = np.array([r["data_origin"] == "genuine" for r in dev_known])
        syn_mask = ~gen_mask
        g_acc_cnt = int(np.sum(k_accept & gen_mask))
        g_corr = int(np.sum(k_accept & gen_mask & (kd["preds"] == kd["y_true"])))
        s_acc_cnt = int(np.sum(k_accept & syn_mask))
        s_corr = int(np.sum(k_accept & syn_mask & (kd["preds"] == kd["y_true"])))

        per_sub = {}
        for st in sorted({r["document_subtype"] for r in dev_unknown}):
            smask = np.array([r["document_subtype"] == st for r in dev_unknown])
            st_tot = int(np.sum(smask))
            st_rej = int(np.sum(smask & (~u_accept)))
            per_sub[st] = {"total": st_tot, "rejected": st_rej, "rejection_rate": round(st_rej / st_tot, 4)}

        targets_met = (acc_rate >= 0.90) and (acc_acc >= 0.95) and (u_rej_rate >= 0.90)
        return {
            **meta,
            "known_acceptance_rate": round(acc_rate, 4),
            "known_false_rejection_rate": round(1.0 - acc_rate, 4),
            "accepted_known_accuracy": round(acc_acc, 4),
            "end_to_end_known_accuracy": round(e2e_acc, 4),
            "genuine_acceptance_rate": round(g_acc_cnt / int(np.sum(gen_mask)), 4),
            "genuine_accepted_accuracy": round(g_corr / max(1, g_acc_cnt), 4),
            "synthetic_acceptance_rate": round(s_acc_cnt / int(np.sum(syn_mask)), 4),
            "synthetic_accepted_accuracy": round(s_corr / max(1, s_acc_cnt), 4),
            "unknown_rejection_rate": round(u_rej_rate, 4),
            "unknown_false_acceptance_rate": round((un - u_rej_cnt) / un, 4),
            "open_set_accuracy": round(os_acc, 4),
            "targets_met_all_3": targets_met,
            "min_class_acceptance": min(v["acceptance_rate"] for v in per_cls.values()),
            "per_class_known": per_cls,
            "per_unknown_subtype": per_sub,
        }

    # Search bounded predetermined grids for Strategies A, B, C, D
    strat_results: dict[str, list[dict[str, Any]]] = {"A_prob": [], "B_prob_margin": [], "C_prob_margin_sim": [], "D_class_fam_consensus": []}

    for p in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        strat_results["A_prob"].append(
            _score_mask(
                kd["max_p"] >= p,
                ud["max_p"] >= p,
                {"strategy_name": "A_max_probability", "max_prob_threshold": p, "margin_threshold": 0.0, "margin_rejection_enabled": False,
                 "similarity_mode": "none", "soft_prob_threshold": 0.0, "soft_margin_threshold": 0.0, "min_max_train_similarity": 0.0,
                 "min_centroid_similarity": 0.0, "min_vocab_coverage": 0.0, "soft_vocab_coverage_threshold": 0.0},
            )
        )

    for p in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for m in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            strat_results["B_prob_margin"].append(
                _score_mask(
                    (kd["max_p"] >= p) & (kd["margin"] >= m),
                    (ud["max_p"] >= p) & (ud["margin"] >= m),
                    {"strategy_name": "B_probability_and_margin", "max_prob_threshold": p, "margin_threshold": m, "margin_rejection_enabled": True,
                     "similarity_mode": "none", "soft_prob_threshold": 0.0, "soft_margin_threshold": 0.0, "min_max_train_similarity": 0.0,
                     "min_centroid_similarity": 0.0, "min_vocab_coverage": 0.0, "soft_vocab_coverage_threshold": 0.0},
                )
            )

    for p_h in (0.50, 0.60, 0.65, 0.70):
        for m_h in (0.05, 0.10, 0.15):
            for p_s in (0.85, 0.90, 0.95, 0.98):
                for s_min in (0.10, 0.12, 0.15, 0.18, 0.22):
                    ka = (kd["max_p"] >= p_h) & (kd["margin"] >= m_h) & ~((kd["max_p"] < p_s) & (kd["pred_max_sim"] < s_min))
                    ua = (ud["max_p"] >= p_h) & (ud["margin"] >= m_h) & ~((ud["max_p"] < p_s) & (ud["pred_max_sim"] < s_min))
                    strat_results["C_prob_margin_sim"].append(
                        _score_mask(
                            ka,
                            ua,
                            {"strategy_name": "C_prob_margin_and_similarity_consensus", "max_prob_threshold": p_h, "margin_threshold": m_h, "margin_rejection_enabled": True,
                             "similarity_mode": "consensus_with_prob", "soft_prob_threshold": p_s, "soft_margin_threshold": 0.0, "min_max_train_similarity": s_min,
                             "min_centroid_similarity": 0.0, "min_vocab_coverage": 0.0, "soft_vocab_coverage_threshold": 0.0},
                        )
                    )

    for p_h in (0.50, 0.60, 0.65):
        for m_h in (0.05, 0.10):
            for p_s in (0.90, 0.95, 0.98, 0.99):
                for s_min in (0.12, 0.16, 0.20, 0.24):
                    for c_min in (0.12, 0.16, 0.20):
                        ka = (kd["max_p"] >= p_h) & (kd["margin"] >= m_h) & ~((kd["max_p"] < p_s) & ((kd["pred_max_sim"] < s_min) | (kd["cent_sim"] < c_min)))
                        ua = (ud["max_p"] >= p_h) & (ud["margin"] >= m_h) & ~((ud["max_p"] < p_s) & ((ud["pred_max_sim"] < s_min) | (ud["cent_sim"] < c_min)))
                        strat_results["D_class_fam_consensus"].append(
                            _score_mask(
                                ka,
                                ua,
                                {"strategy_name": "D_class_familiarity_consensus", "max_prob_threshold": p_h, "margin_threshold": m_h, "margin_rejection_enabled": True,
                                 "similarity_mode": "class_familiarity_consensus", "soft_prob_threshold": p_s, "soft_margin_threshold": 0.0, "min_max_train_similarity": s_min,
                                 "min_centroid_similarity": c_min, "min_vocab_coverage": 0.0, "soft_vocab_coverage_threshold": 0.0},
                            )
                        )

    def _rank_key(x: dict[str, Any]) -> tuple[Any, ...]:
        feasible = (x["known_acceptance_rate"] >= 0.90) and (x["accepted_known_accuracy"] >= 0.95)
        soft_feasible = (x["known_acceptance_rate"] >= 0.88) and (x["accepted_known_accuracy"] >= 0.95)
        return (
            1 if x["targets_met_all_3"] else 0,
            1 if feasible else 0,
            1 if soft_feasible else 0,
            round(x["open_set_accuracy"], 4),
            round(x["unknown_rejection_rate"], 4),
            round(x["accepted_known_accuracy"], 4),
            round(x["min_class_acceptance"], 4),
        )

    best_per_strategy = {k: max(v, key=_rank_key) for k, v in strat_results.items()}
    best_overall = max(best_per_strategy.values(), key=_rank_key)

    # Group-aware bootstrap stability check across 10 resampled dev group draws
    rng = random.Random(SEED)
    k_groups = defaultdict(list)
    for i, r in enumerate(dev_known):
        k_groups[r["group_id"]].append(i)
    u_groups = defaultdict(list)
    for i, r in enumerate(dev_unknown):
        u_groups[r["group_id"]].append(i)
    kg_keys, ug_keys = sorted(k_groups), sorted(u_groups)

    boot_cfg = build_frozen_v3_rejection_config(
        selected_candidate="probe",
        selected_probability_method="probe",
        pipeline_artifact="x",
        pipeline_sha256="x",
        similarity_reference_artifact="x",
        similarity_reference_sha256="x",
        dataset_fingerprint="x",
        train_partition_fingerprint="x",
        dev_partition_fingerprint="x",
        fresh_eval_manifest_fingerprint="x",
        strategy_name=best_overall["strategy_name"],
        max_prob_threshold=best_overall["max_prob_threshold"],
        margin_threshold=best_overall["margin_threshold"],
        margin_rejection_enabled=best_overall["margin_rejection_enabled"],
        soft_prob_threshold=best_overall["soft_prob_threshold"],
        soft_margin_threshold=best_overall["soft_margin_threshold"],
        similarity_mode=best_overall["similarity_mode"],
        min_max_train_similarity=best_overall["min_max_train_similarity"],
        min_centroid_similarity=best_overall["min_centroid_similarity"],
        min_vocab_coverage=best_overall["min_vocab_coverage"],
        soft_vocab_coverage_threshold=best_overall["soft_vocab_coverage_threshold"],
        review_confidence_threshold=0.85,
        rejection_rules=["probe"],
    )

    boot_accept, boot_acc_acc, boot_urej, boot_os = [], [], [], []
    for _ in range(10):
        ksamp = [idx for g in rng.choices(kg_keys, k=len(kg_keys)) for idx in k_groups[g]]
        usamp = [idx for g in rng.choices(ug_keys, k=len(ug_keys)) for idx in u_groups[g]]
        ka = np.array([
            len(
                apply_v3_rejection_decision(
                    max_p=float(kd["max_p"][i]),
                    margin=float(kd["margin"][i]),
                    cent_sim=float(kd["cent_sim"][i]),
                    pred_max_sim=float(kd["pred_max_sim"][i]),
                    vocab_cov=float(kd["vocab_cov"][i]),
                    cfg=boot_cfg,
                )
            ) == 0
            for i in ksamp
        ])
        ua = np.array([
            len(
                apply_v3_rejection_decision(
                    max_p=float(ud["max_p"][i]),
                    margin=float(ud["margin"][i]),
                    cent_sim=float(ud["cent_sim"][i]),
                    pred_max_sim=float(ud["pred_max_sim"][i]),
                    vocab_cov=float(ud["vocab_cov"][i]),
                    cfg=boot_cfg,
                )
            ) == 0
            for i in usamp
        ])
        k_corr = int(np.sum(ka & (kd["preds"][ksamp] == kd["y_true"][ksamp])))
        u_rej = int(np.sum(~ua))
        boot_accept.append(float(np.mean(ka)))
        boot_acc_acc.append(k_corr / max(1, int(np.sum(ka))))
        boot_urej.append(u_rej / len(usamp))
        boot_os.append((k_corr + u_rej) / (len(ksamp) + len(usamp)))

    return {
        "discrimination_auroc_auprc": discrim,
        "best_per_strategy": best_per_strategy,
        "selected_operating_point": best_overall,
        "dev_group_bootstrap_10x": {
            "known_acceptance_mean_std": [round(statistics.mean(boot_accept), 4), round(statistics.pstdev(boot_accept), 4)],
            "accepted_acc_mean_std": [round(statistics.mean(boot_acc_acc), 4), round(statistics.pstdev(boot_acc_acc), 4)],
            "unknown_rejection_mean_std": [round(statistics.mean(boot_urej), 4), round(statistics.pstdev(boot_urej), 4)],
            "open_set_acc_mean_std": [round(statistics.mean(boot_os), 4), round(statistics.pstdev(boot_os), 4)],
        },
        "risk_coverage_curve_prob_sweep": [
            {
                "prob_threshold": r["max_prob_threshold"],
                "known_acceptance": r["known_acceptance_rate"],
                "accepted_known_accuracy": r["accepted_known_accuracy"],
                "unknown_rejection": r["unknown_rejection_rate"],
                "open_set_accuracy": r["open_set_accuracy"],
            }
            for r in strat_results["A_prob"]
        ],
        "rejection_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_v3_training_pipeline(
    v3_data_dir: Path = V3_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Execute complete Phase 1.7.3 training, evaluation, calibration, rejection, comparison, and freeze."""
    t_total = time.perf_counter()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    # 1. Verify active model stays V2
    active_manifest = json.loads((models_dir / "active_model.json").read_text(encoding="utf-8"))
    if active_manifest.get("active_model_version") != "v2":
        raise RuntimeError(f"Expected active_model_version='v2', got {active_manifest.get('active_model_version')}")

    data = load_v3_train_and_dev_only(v3_data_dir)
    train_records = data["train"]
    dev_known = data["dev_known"]
    dev_unknown = data["dev_unknown"]

    texts = [r["cleaned_text"] for r in train_records]
    labels = [r["label"] for r in train_records]
    groups = [r["cv_group_id"] for r in train_records]

    cv5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv5.split(texts, labels, groups))

    # 2. Evaluate 4 core candidate architectures (A, B, C, D at C=1.0), then top 2 at C=0.5, 2.0 (8 max)
    core_keys = ["A_word_C1.0", "B_word_char_C1.0", "C_word_head_struct_C1.0", "D_all_groups_C1.0"]
    cand_results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}

    for ck in core_keys:
        print(f"[TRAIN-V3] Evaluating core candidate {ck} ...")
        cv_out = _evaluate_candidate_cv(ck, train_records, folds)
        sh_out = _evaluate_source_holdouts(ck, train_records)
        dev_out = _evaluate_dev_known(cv_out["full_pipeline"], dev_known)
        fitted_models[ck] = cv_out["full_pipeline"]
        cand_results[ck] = {"cv": cv_out["metrics"], "source_holdouts": sh_out, "dev_known": dev_out}
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    def _cand_rank(ckey: str) -> tuple[float, float, float, float]:
        cr = cand_results[ckey]
        return (
            cr["source_holdouts"]["v3_multi_source_mean_accuracy"],
            cr["source_holdouts"]["single_source_sample_weighted_accuracy"],
            cr["dev_known"]["subsets"]["combined_genuine_169"]["macro_f1"],
            cr["dev_known"]["subsets"]["combined_known_258"]["macro_f1"],
        )

    ranked_core = sorted(core_keys, key=_cand_rank, reverse=True)
    # Run C=0.5 and C=2.0 regularization adjustments for the winning core architecture (6 bounded configs total)
    reg_keys: list[str] = []
    for top_ck in ranked_core[:1]:
        prefix = top_ck.split("_C")[0]
        for cval in ("0.5", "2.0"):
            k = f"{prefix}_C{cval}"
            if k in V3_CANDIDATE_SPECS and k not in cand_results:
                reg_keys.append(k)

    for rk in reg_keys:
        print(f"[TRAIN-V3] Evaluating regularization variant {rk} ...")
        cv_out = _evaluate_candidate_cv(rk, train_records, folds)
        sh_out = _evaluate_source_holdouts(rk, train_records)
        dev_out = _evaluate_dev_known(cv_out["full_pipeline"], dev_known)
        fitted_models[rk] = cv_out["full_pipeline"]
        cand_results[rk] = {"cv": cv_out["metrics"], "source_holdouts": sh_out, "dev_known": dev_out}
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    all_evaluated_keys = list(cand_results.keys())
    ranked_all = sorted(all_evaluated_keys, key=_cand_rank, reverse=True)
    selected_key = ranked_all[0]
    # Simplicity tie-break: prefer simpler feature set if top metric difference is tiny (<0.004)
    best_score = _cand_rank(selected_key)
    for k in ranked_all[1:]:
        sc = _cand_rank(k)
        if (
            abs(best_score[0] - sc[0]) <= 0.004
            and abs(best_score[1] - sc[1]) <= 0.004
            and abs(best_score[2] - sc[2]) <= 0.004
            and cand_results[k]["cv"]["feature_count"] < cand_results[selected_key]["cv"]["feature_count"]
        ):
            selected_key = k

    print(f"[SELECT-V3] Selected candidate: {selected_key}")
    selected_base_pipe = fitted_models[selected_key]

    # 3. Confidence Calibration Comparison
    print("[CALIBRATE-V3] Running 3-method calibration study ...")
    cal_study = _evaluate_calibration_v3(selected_key, selected_base_pipe, train_records, dev_known)
    selected_cal_model = cal_study["selected_model"]

    # 4. Build Training-Only Normalized Text Similarity Index & Tune Unknown Rejection
    print("[REJECTION-V3] Building text-space similarity index and tuning Unknown rejection ...")
    text_subnames = ("word", "char") if V3_CANDIDATE_SPECS[selected_key]["use_char"] else ("word",)
    sim_index = build_v3_similarity_index(selected_cal_model, train_records, text_transformer_names=text_subnames)
    rej_study = _evaluate_rejection_dev(selected_cal_model, sim_index, dev_known, dev_unknown)
    sel_op = rej_study["selected_operating_point"]

    # 5. Persist Frozen V3 Artifacts under models/v3/
    v3_models_dir = models_dir / "v3"
    v3_models_dir.mkdir(parents=True, exist_ok=True)
    pipe_filename = "v3_calibrated_pipeline.joblib"
    sim_filename = "v3_similarity_index.joblib"
    pipe_path = v3_models_dir / pipe_filename
    sim_path = v3_models_dir / sim_filename
    joblib.dump(selected_cal_model, pipe_path, compress=3)
    joblib.dump(sim_index, sim_path, compress=3)

    pipe_sha = _sha256_file(pipe_path)
    sim_sha = _sha256_file(sim_path)

    rules = [
        "1. Reject invalid, empty, insufficient-text, or non-English script inputs.",
        "2. Reject when transformed feature vector has zero usable features.",
        f"3. Reject as Unknown when calibrated max class probability < {sel_op['max_prob_threshold']:.2f}.",
        f"4. Reject as Unknown when top-2 probability margin < {sel_op['margin_threshold']:.2f}.",
        f"5. Similarity/familiarity policy ({sel_op['similarity_mode']}): reject weak-confidence/unfamiliar documents without rejecting high-confidence supported documents solely on distance.",
    ]

    cfg = build_frozen_v3_rejection_config(
        selected_candidate=selected_key,
        selected_probability_method=cal_study["selected_probability_method"],
        pipeline_artifact=pipe_filename,
        pipeline_sha256=pipe_sha,
        similarity_reference_artifact=sim_filename,
        similarity_reference_sha256=sim_sha,
        dataset_fingerprint=data["fingerprints"]["dataset_fingerprint"],
        train_partition_fingerprint=data["fingerprints"]["train_partition_fingerprint"],
        dev_partition_fingerprint=data["fingerprints"]["dev_partition_fingerprint"],
        fresh_eval_manifest_fingerprint=data["fingerprints"]["fresh_eval_manifest_fingerprint"],
        strategy_name=sel_op["strategy_name"],
        max_prob_threshold=sel_op["max_prob_threshold"],
        margin_threshold=sel_op["margin_threshold"],
        margin_rejection_enabled=sel_op["margin_rejection_enabled"],
        soft_prob_threshold=sel_op["soft_prob_threshold"],
        soft_margin_threshold=sel_op["soft_margin_threshold"],
        similarity_mode=sel_op["similarity_mode"],
        min_max_train_similarity=sel_op["min_max_train_similarity"],
        min_centroid_similarity=sel_op["min_centroid_similarity"],
        min_vocab_coverage=sel_op["min_vocab_coverage"],
        soft_vocab_coverage_threshold=sel_op["soft_vocab_coverage_threshold"],
        review_confidence_threshold=0.85,
        rejection_rules=rules,
    )
    save_v3_rejection_config(cfg, v3_models_dir / "rejection_config.json")

    # 6. Reload Verified V3 Bundle & Fair V2 vs V3 Comparison on Identical 258 Known + 131 Unknown Dev
    print("[COMPARE-V3] Running fair V2 vs V3 comparison on identical 389 dev documents ...")
    v2_bundle = load_verified_predictor(models_dir / "v2")
    v3_bundle = load_verified_v3_predictor(v3_models_dir)
    classes_sorted = sorted(DOCUMENT_CLASSES)

    def _benchmark_bundle(recs_k: list[dict[str, str]], recs_u: list[dict[str, str]], is_v3: bool) -> dict[str, Any]:
        lat_ms: list[float] = []
        k_preds = []
        for r in recs_k:
            ts = time.perf_counter()
            out = predict_v3_batch(v3_bundle, [r["cleaned_text"]], max_batch_size=1)[0] if is_v3 else predict_documents(v2_bundle, [r["cleaned_text"]])[0]
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
            k_preds.append(out)
        u_preds = []
        for r in recs_u:
            ts = time.perf_counter()
            out = predict_v3_batch(v3_bundle, [r["cleaned_text"]], max_batch_size=1)[0] if is_v3 else predict_documents(v2_bundle, [r["cleaned_text"]])[0]
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
            u_preds.append(out)

        probs = np.array([[p["probabilities"][c] for c in classes_sorted] for p in k_preds], dtype=np.float64)
        rs = probs.sum(axis=1, keepdims=True)
        probs = np.where(rs > 0, probs, 1.0 / len(classes_sorted))
        yt = [r["label"] for r in recs_k]
        yc = [p["candidate_known_class"] or "__NONE__" for p in k_preds]
        acc = [p["accepted"] for p in k_preds]
        _, _, mf1, _ = precision_recall_fscore_support(yt, yc, labels=classes_sorted, average="macro", zero_division=0)
        cal = compute_calibration_metrics(yt, probs, classes_sorted)

        gen_i = [i for i, r in enumerate(recs_k) if r["data_origin"] == "genuine"]
        syn_i = [i for i, r in enumerate(recs_k) if r["data_origin"] == "synthetic"]
        u_rej = sum(1 for p in u_preds if not p["accepted"])
        k_corr_acc = sum(1 for i in range(len(recs_k)) if acc[i] and yc[i] == yt[i])

        by_src = {}
        for sn in sorted({r["source_name"] for r in recs_k}):
            si = [i for i, r in enumerate(recs_k) if r["source_name"] == sn]
            scorr = sum(1 for i in si if yc[i] == yt[i])
            sacc = sum(1 for i in si if acc[i])
            s_acc_corr = sum(1 for i in si if acc[i] and yc[i] == yt[i])
            by_src[sn] = {
                "n": len(si),
                "closed_acc": round(scorr / len(si), 4),
                "accept_rate": round(sacc / len(si), 4),
                "accepted_acc": round(s_acc_corr / max(1, sacc), 4),
            }

        return {
            "known_closed_acc": round(sum(a == b for a, b in zip(yt, yc)) / len(recs_k), 4),
            "known_macro_f1": round(float(mf1), 4),
            "genuine_closed_acc": round(sum(yt[i] == yc[i] for i in gen_i) / len(gen_i), 4),
            "synthetic_closed_acc": round(sum(yt[i] == yc[i] for i in syn_i) / len(syn_i), 4),
            "known_acceptance_rate": round(sum(acc) / len(recs_k), 4),
            "accepted_known_accuracy": round(k_corr_acc / max(1, sum(acc)), 4),
            "end_to_end_known_accuracy": round(k_corr_acc / len(recs_k), 4),
            "unknown_rejection_rate": round(u_rej / len(recs_u), 4),
            "unknown_false_acceptance_rate": round((len(recs_u) - u_rej) / len(recs_u), 4),
            "open_set_accuracy": round((k_corr_acc + u_rej) / (len(recs_k) + len(recs_u)), 4),
            "ece": cal["ece"],
            "nll": cal["multiclass_log_loss"],
            "brier": cal["multiclass_brier_score"],
            "avg_latency_ms": round(statistics.mean(lat_ms), 2),
            "p95_latency_ms": round(float(np.percentile(lat_ms, 95)), 2),
            "by_source": by_src,
        }

    v2_bench = _benchmark_bundle(dev_known, dev_unknown, is_v3=False)
    v3_bench = _benchmark_bundle(dev_known, dev_unknown, is_v3=True)
    v2_size_bytes = sum(p.stat().st_size for p in (models_dir / "v2").glob("*.joblib"))
    v3_size_bytes = pipe_path.stat().st_size + sim_path.stat().st_size

    pp_keys = [
        "known_closed_acc", "known_macro_f1", "genuine_closed_acc", "synthetic_closed_acc",
        "known_acceptance_rate", "accepted_known_accuracy", "end_to_end_known_accuracy",
        "unknown_rejection_rate", "unknown_false_acceptance_rate", "open_set_accuracy",
    ]
    comparison = {
        "dev_known_n": len(dev_known),
        "dev_unknown_n": len(dev_unknown),
        "v2": {**v2_bench, "joblib_bytes": v2_size_bytes, "joblib_mib": round(v2_size_bytes / (1024 * 1024), 2)},
        "v3": {**v3_bench, "joblib_bytes": v3_size_bytes, "joblib_mib": round(v3_size_bytes / (1024 * 1024), 2)},
        "delta_v3_minus_v2_pp": {k: round((v3_bench[k] - v2_bench[k]) * 100.0, 2) for k in pp_keys},
        "source_deltas_closed_acc_pp": {
            sn: round((v3_bench["by_source"][sn]["closed_acc"] - v2_bench["by_source"][sn]["closed_acc"]) * 100.0, 2)
            for sn in v3_bench["by_source"]
        },
    }

    peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
    total_elapsed = round(time.perf_counter() - t_total, 2)

    # Save modular JSON reports cleanly under models/v3/
    (v3_models_dir / "feature_config.json").write_text(
        json.dumps({"selected_candidate": selected_key, "spec": V3_CANDIDATE_SPECS[selected_key], "similarity_text_blocks": list(text_subnames)}, indent=2),
        encoding="utf-8",
    )
    (v3_models_dir / "candidate_comparison.json").write_text(
        json.dumps({"ranked_candidates": ranked_all, "candidates": cand_results}, indent=2),
        encoding="utf-8",
    )
    (v3_models_dir / "cv_results.json").write_text(
        json.dumps({k: cand_results[k]["cv"] for k in ranked_all}, indent=2),
        encoding="utf-8",
    )
    (v3_models_dir / "source_holdout_results.json").write_text(
        json.dumps({k: cand_results[k]["source_holdouts"] for k in ranked_all}, indent=2),
        encoding="utf-8",
    )
    (v3_models_dir / "dev_evaluation_results.json").write_text(
        json.dumps(
            {
                "selected_candidate": selected_key,
                "known_dev": cand_results[selected_key]["dev_known"],
                "calibration": {k: v for k, v in cal_study.items() if k != "selected_model"},
                "rejection": rej_study,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (v3_models_dir / "v2_vs_v3_dev_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # Build top-level training summary + metadata + checksum manifest
    checksums = {p.name: _sha256_file(p) for p in sorted(v3_models_dir.iterdir()) if p.is_file() and p.name != "candidate_manifest.json"}
    metadata = {
        "model_version": "v3",
        "status": "frozen_candidate_pending_phase_1_7_4_evaluation",
        "active_production_model_remains": active_manifest["active_model_version"],
        "selected_candidate": selected_key,
        "selected_probability_method": cal_study["selected_probability_method"],
        "fingerprints": data["fingerprints"],
        "split_counts": data["split_counts"],
        "library_versions": {
            "python": os.sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "runtime": {
            "total_elapsed_seconds": total_elapsed,
            "peak_rss_mb": round(peak_rss_mb, 2),
        },
        "artifact_sha256": checksums,
    }
    (v3_models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (v3_models_dir / "training_results_v3.json").write_text(
        json.dumps(
            {
                "selected_candidate": selected_key,
                "cv": cand_results[selected_key]["cv"],
                "source_holdouts": cand_results[selected_key]["source_holdouts"],
                "calibration_summary": {
                    "temperature": cal_study["fitted_temperature"],
                    "selected_method": cal_study["selected_probability_method"],
                    "dev_all_known_258": cal_study["dev_all_known_258"],
                    "dev_genuine_169": cal_study["dev_genuine_169"],
                },
                "rejection_selected": sel_op,
                "total_elapsed_seconds": total_elapsed,
                "peak_rss_mb": round(peak_rss_mb, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    checksums["model_metadata.json"] = _sha256_file(v3_models_dir / "model_metadata.json")
    checksums["training_results_v3.json"] = _sha256_file(v3_models_dir / "training_results_v3.json")
    (v3_models_dir / "candidate_manifest.json").write_text(
        json.dumps(
            {
                "candidate_model_version": "v3",
                "active_model_version": "v2",
                "artifact_dir": "models/v3",
                "rejection_config_path": "models/v3/rejection_config.json",
                "rejection_config_sha256": cfg.config_sha256,
                "pipeline_sha256": pipe_sha,
                "similarity_index_sha256": sim_sha,
                "artifact_sha256": checksums,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== V3 Model Development Complete ===")
    print(json.dumps(comparison, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and freeze Phase 1.7.3 DocuSafe AI Version 3 candidate.")
    parser.add_argument("--v3-data-dir", type=Path, default=V3_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    run_v3_training_pipeline(v3_data_dir=args.v3_data_dir, models_dir=args.models_dir)


if __name__ == "__main__":
    main()
