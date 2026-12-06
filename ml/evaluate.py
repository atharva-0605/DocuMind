"""Stage 1, Phase 1.5: Calibration selection, source diagnostics, threshold tuning, and final evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import psutil
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.calibrate import run_calibration_study
from ml.config import (
    DATA_DIR,
    DOCUMENT_CLASSES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    UNKNOWN_CLASS,
)
from ml.preprocess import DOCUMENTS_COLUMNS, SPLITS_COLUMNS
from ml.rejection import (
    RejectionConfig,
    build_frozen_rejection_config,
    check_inference_text_quality,
    load_rejection_config,
    predict_with_rejection,
    save_rejection_config,
)
from ml.train import _read_csv_checked, build_pipeline

OPENSET_LABELS: tuple[str, ...] = DOCUMENT_CLASSES + (UNKNOWN_CLASS,)
PROB_THRESHOLDS: tuple[float, ...] = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))
MARGIN_THRESHOLDS: tuple[float, ...] = tuple(round(0.00 + 0.05 * i, 2) for i in range(7))

_SOURCE_ARTIFACT_HINTS: tuple[str, ...] = (
    "sec",
    "securities",
    "exchange commission",
    "edgar",
    "federal reserve",
    "board governors",
    "opm",
    "standard form",
    "sf ",
    "optional form",
    "1040",
    "irs",
    "sukhrob",
    "company",
    "first last",
    "email com",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_dataset_fingerprint(data_dir: Path, processed_dir: Path) -> str:
    h = hashlib.sha256()
    fp_file = processed_dir / ".preprocess_fingerprint"
    if not fp_file.is_file():
        fp_file = data_dir / ".preprocess_fingerprint"
    if fp_file.is_file():
        h.update(fp_file.read_bytes())
    splits_path = processed_dir / "splits.csv"
    h.update(splits_path.read_bytes())
    return h.hexdigest()[:32]


def verify_phase14_compatibility(
    data_dir: Path = DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Verify Phase 1.3 splits, Phase 1.4 artifacts, and model compatibility before proceeding."""
    docs_rows = _read_csv_checked(processed_dir / "documents.csv", DOCUMENTS_COLUMNS)
    split_rows = _read_csv_checked(processed_dir / "splits.csv", SPLITS_COLUMNS)
    split_counts = Counter(r["split"] for r in split_rows)

    base_model_path = models_dir / "logistic_regression_pipeline.joblib"
    train_res_path = models_dir / "training_results.json"
    if not base_model_path.is_file():
        raise FileNotFoundError(f"Missing selected Phase 1.4 pipeline: {base_model_path}")
    if not train_res_path.is_file():
        raise FileNotFoundError(f"Missing Phase 1.4 summary: {train_res_path}")

    train_res = json.loads(train_res_path.read_text(encoding="utf-8"))
    if train_res.get("selected_candidate", {}).get("model_key") != "logistic_regression":
        raise ValueError("Phase 1.5 expects logistic_regression as selected Phase 1.4 candidate.")

    base_pipe = joblib.load(base_model_path)
    clf_classes = list(base_pipe.named_steps["clf"].classes_)
    if set(clf_classes) != set(DOCUMENT_CLASSES):
        raise ValueError(f"Model class mismatch: {clf_classes}")

    return {
        "total_eligible": len(docs_rows),
        "split_counts": dict(sorted(split_counts.items())),
        "base_pipeline": base_pipe,
        "base_pipeline_path": base_model_path,
        "base_pipeline_sha256": _sha256_file(base_model_path),
        "dataset_fingerprint": _compute_dataset_fingerprint(data_dir, processed_dir),
        "phase14_selected_model": "logistic_regression",
        "model_classes": clf_classes,
    }


def load_dev_splits_only(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, list[dict[str, str]]]:
    """Load ONLY development partitions (train, validation_genuine, validation_synthetic, unknown_val)."""
    allowed = {"train", "validation_genuine", "validation_synthetic", "unknown_val"}
    docs_by_id = {
        r["document_id"]: r
        for r in _read_csv_checked(processed_dir / "documents.csv", DOCUMENTS_COLUMNS)
    }
    partitions: dict[str, list[dict[str, str]]] = {k: [] for k in allowed}

    for sp in _read_csv_checked(processed_dir / "splits.csv", SPLITS_COLUMNS):
        split_name = sp["split"]
        if split_name not in allowed:
            continue
        doc = docs_by_id[sp["document_id"]]
        partitions[split_name].append(
            {
                "document_id": doc["document_id"],
                "label": doc["label"],
                "source_name": doc["source_name"],
                "group_id": doc["group_id"],
                "data_origin": doc["data_origin"],
                "cleaned_text": doc["cleaned_text"],
            }
        )
    return partitions


def load_test_splits_only(
    data_dir: Path = DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Load ONLY held-out final test partitions (`test_genuine`, `test_synthetic`, `unknown_test`)."""
    allowed = {"test_genuine", "test_synthetic", "unknown_test"}
    docs_by_id = {
        r["document_id"]: r
        for r in _read_csv_checked(processed_dir / "documents.csv", DOCUMENTS_COLUMNS)
    }
    resumebench_ids: set[str] = set()
    manifest_path = data_dir / "manifest.csv"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("source_name") == "Careerflow/ResumeBench":
                    resumebench_ids.add(row["document_id"])

    partitions: dict[str, list[dict[str, str]]] = {k: [] for k in allowed}
    for sp in _read_csv_checked(processed_dir / "splits.csv", SPLITS_COLUMNS):
        split_name = sp["split"]
        if split_name not in allowed:
            continue
        doc = docs_by_id[sp["document_id"]]
        partitions[split_name].append(
            {
                "document_id": doc["document_id"],
                "label": doc["label"],
                "source_name": doc["source_name"],
                "group_id": doc["group_id"],
                "data_origin": doc["data_origin"],
                "cleaned_text": doc["cleaned_text"],
            }
        )
    return {
        "partitions": partitions,
        "resumebench_ids": resumebench_ids,
    }


def run_source_diagnostic(
    base_pipeline: Pipeline,
    train_records: list[dict[str, str]],
    val_genuine: list[dict[str, str]],
    val_synthetic: list[dict[str, str]],
) -> dict[str, Any]:
    """Inspect source counts, top TF-IDF weights, per-source dev accuracy, and 5-class source-held-out transfer."""
    source_dist: dict[str, dict[str, dict[str, int]]] = {}
    for split_name, recs in (
        ("train", train_records),
        ("validation_genuine", val_genuine),
        ("validation_synthetic", val_synthetic),
    ):
        per_cls: dict[str, Counter[str]] = defaultdict(Counter)
        for r in recs:
            per_cls[r["label"]][r["source_name"]] += 1
        source_dist[split_name] = {cls: dict(per_cls[cls]) for cls in sorted(per_cls)}

    vec = base_pipeline.named_steps["tfidf"]
    clf = base_pipeline.named_steps["clf"]
    feature_names = vec.get_feature_names_out()
    classes = list(clf.classes_)

    top_features: dict[str, list[dict[str, Any]]] = {}
    flagged_artifacts: dict[str, list[str]] = {}
    for idx, cls in enumerate(classes):
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[::-1][:15]
        feats_list: list[dict[str, Any]] = []
        cls_flags: list[str] = []
        for fi in top_idx:
            term = str(feature_names[fi])
            w = round(float(coefs[fi]), 4)
            is_artifact_hint = any(hint in term for hint in _SOURCE_ARTIFACT_HINTS)
            if is_artifact_hint:
                cls_flags.append(term)
            feats_list.append({"term": term, "weight": w, "potential_source_hint": is_artifact_hint})
        top_features[cls] = feats_list
        flagged_artifacts[cls] = cls_flags

    # Per-source dev accuracy breakdown (no raw text logged)
    per_source_dev: dict[str, list[dict[str, Any]]] = {}
    for split_name, recs in (("validation_genuine", val_genuine), ("validation_synthetic", val_synthetic)):
        by_src: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in recs:
            by_src[(r["label"], r["source_name"])].append(r)
        rows_out = []
        for (lbl, src), grp in sorted(by_src.items()):
            preds = list(base_pipeline.predict([x["cleaned_text"] for x in grp]))
            correct = sum(1 for p in preds if p == lbl)
            rows_out.append(
                {
                    "label": lbl,
                    "source_name": src,
                    "count": len(grp),
                    "correct": correct,
                    "accuracy": round(correct / len(grp), 4),
                }
            )
        per_source_dev[split_name] = rows_out

    # 5-class source-held-out experiment inside `train`:
    # Hold out 1 independent/distinct source per class while keeping all 5 classes in training subset.
    held_out_sources_per_class = {
        "Invoice": "AyoubChLin/Company-document-dataset-v2 (invoice)",
        "Receipt": "Voxel51/consolidated_receipt_dataset",
        "Resume": "LithiVR/Resumes",
        "Letter": "Federal Reserve SR Letters",
        "Form": "U.S. OPM Standard & Optional Forms",
    }
    tr_seen = [
        r for r in train_records if r["source_name"] != held_out_sources_per_class.get(r["label"])
    ]
    tr_held = [
        r for r in train_records if r["source_name"] == held_out_sources_per_class.get(r["label"])
    ]

    held_classes_seen = {r["label"] for r in tr_seen}
    source_holdout_res: dict[str, Any]
    if held_classes_seen == set(DOCUMENT_CLASSES) and tr_held:
        probe_pipe = build_pipeline("logistic_regression")
        probe_pipe.fit([r["cleaned_text"] for r in tr_seen], [r["label"] for r in tr_seen])
        y_held_true = [r["label"] for r in tr_held]
        y_held_pred = list(probe_pipe.predict([r["cleaned_text"] for r in tr_held]))
        labels_list = list(DOCUMENT_CLASSES)
        mp, mr, mf1, _ = precision_recall_fscore_support(
            y_held_true, y_held_pred, labels=labels_list, average="macro", zero_division=0
        )
        per_held_source = []
        for cls in DOCUMENT_CLASSES:
            sub_idx = [i for i, y in enumerate(y_held_true) if y == cls]
            corr = sum(1 for i in sub_idx if y_held_pred[i] == cls)
            per_held_source.append(
                {
                    "label": cls,
                    "held_out_source": held_out_sources_per_class[cls],
                    "count": len(sub_idx),
                    "correct": corr,
                    "recall": round(corr / len(sub_idx), 4) if sub_idx else 0.0,
                }
            )
        source_holdout_res = {
            "feasible": True,
            "train_seen_count": len(tr_seen),
            "held_out_count": len(tr_held),
            "overall_accuracy": round(float(accuracy_score(y_held_true, y_held_pred)), 4),
            "macro_precision": round(float(mp), 4),
            "macro_recall": round(float(mr), 4),
            "macro_f1": round(float(mf1), 4),
            "per_held_out_source": per_held_source,
            "caveat": (
                "Invoice and Resume source-held-out subsets evaluate cross-synthetic and synthetic->placeholder "
                "transfer only because zero genuine Invoice/Resume training sources exist."
            ),
        }
    else:  # pragma: no cover - verified feasible on current dataset
        source_holdout_res = {"feasible": False, "reason": "Insufficient sources per class."}

    return {
        "source_distribution": source_dist,
        "top_15_tfidf_features": top_features,
        "flagged_source_artifact_hints": flagged_artifacts,
        "per_source_dev_accuracy": per_source_dev,
        "source_held_out_diagnostic": source_holdout_res,
    }


def _extract_dev_scores(
    model: Any,
    records: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Precompute quality, TF-IDF nnz, probabilities, and margins once per dev record."""
    if not records:
        return []
    classes = [str(c) for c in getattr(model, "classes_", DOCUMENT_CLASSES)]
    texts = [r["cleaned_text"] for r in records]
    q_reasons = [check_inference_text_quality(t) for t in texts]
    tfidf_mat = model.named_steps["tfidf"].transform(texts)
    probs_all = np.asarray(model.predict_proba(texts), dtype=np.float64)

    items: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        nnz = int(tfidf_mat[i].nnz)
        usable = (q_reasons[i] is None) and (nnz >= 1)
        pvec = probs_all[i]
        order = np.argsort(pvec)[::-1]
        max_p = float(pvec[order[0]]) if usable else 0.0
        second_p = float(pvec[order[1]]) if usable and len(order) > 1 else 0.0
        items.append(
            {
                "label": r["label"],
                "usable": usable,
                "pred_cls": classes[int(order[0])] if usable else None,
                "max_p": max_p,
                "margin": max_p - second_p,
            }
        )
    return items


def _score_threshold_candidate(
    gen_items: list[dict[str, Any]],
    syn_items: list[dict[str, Any]],
    unk_items: list[dict[str, Any]],
    max_prob_thr: float,
    margin_thr: float,
    margin_enabled: bool,
) -> dict[str, Any]:
    def _eval_known(items: list[dict[str, Any]]) -> dict[str, Any]:
        accepted = 0
        acc_correct = 0
        per_cls_tot: Counter[str] = Counter()
        per_cls_acc: Counter[str] = Counter()
        for it in items:
            per_cls_tot[it["label"]] += 1
            is_acc = (
                it["usable"]
                and it["max_p"] >= max_prob_thr
                and (not margin_enabled or it["margin"] >= margin_thr)
            )
            if is_acc:
                accepted += 1
                per_cls_acc[it["label"]] += 1
                if it["pred_cls"] == it["label"]:
                    acc_correct += 1
        n = len(items)
        accept_rate = accepted / n if n else 0.0
        acc_on_accepted = (acc_correct / accepted) if accepted > 0 else 0.0
        per_cls = {
            cls: {
                "total": per_cls_tot[cls],
                "accepted": per_cls_acc[cls],
                "acceptance_rate": round(per_cls_acc[cls] / per_cls_tot[cls], 4),
                "rejection_rate": round(1.0 - (per_cls_acc[cls] / per_cls_tot[cls]), 4),
            }
            for cls in DOCUMENT_CLASSES
            if per_cls_tot[cls] > 0
        }
        return {
            "total": n,
            "accepted": accepted,
            "rejected": n - accepted,
            "acceptance_rate": round(accept_rate, 4),
            "false_rejection_rate": round(1.0 - accept_rate, 4),
            "accepted_accuracy": round(acc_on_accepted, 4),
            "end_to_end_accuracy": round(acc_correct / n, 4) if n else 0.0,
            "per_class": per_cls,
        }

    gen_m = _eval_known(gen_items)
    syn_m = _eval_known(syn_items)

    unk_rejected = 0
    for it in unk_items:
        is_acc = (
            it["usable"]
            and it["max_p"] >= max_prob_thr
            and (not margin_enabled or it["margin"] >= margin_thr)
        )
        if not is_acc:
            unk_rejected += 1
    unk_n = len(unk_items)
    unk_rej_rate = unk_rejected / unk_n if unk_n else 0.0

    known_targets_met = (
        gen_m["acceptance_rate"] >= 0.90
        and syn_m["acceptance_rate"] >= 0.90
        and gen_m["accepted_accuracy"] >= 0.95
        and syn_m["accepted_accuracy"] >= 0.95
    )
    all_targets_met = known_targets_met and (unk_rej_rate >= 0.90)

    return {
        "strategy": "B_prob_and_margin" if margin_enabled else "A_max_prob_only",
        "margin_rejection_enabled": margin_enabled,
        "max_prob_threshold": max_prob_thr,
        "margin_threshold": margin_thr if margin_enabled else 0.0,
        "genuine_val": gen_m,
        "synthetic_val": syn_m,
        "unknown_val": {
            "total": unk_n,
            "rejected": unk_rejected,
            "falsely_accepted": unk_n - unk_rejected,
            "rejection_rate": round(unk_rej_rate, 4),
            "false_acceptance_rate": round(1.0 - unk_rej_rate, 4),
        },
        "known_targets_met": known_targets_met,
        "all_targets_met": all_targets_met,
    }


def develop_rejection_thresholds(
    model: Any,
    val_genuine: list[dict[str, str]],
    val_synthetic: list[dict[str, str]],
    unknown_val: list[dict[str, str]],
) -> dict[str, Any]:
    """Grid-search global confidence/margin thresholds strictly on dev validation + unknown_val."""
    gen_items = _extract_dev_scores(model, val_genuine)
    syn_items = _extract_dev_scores(model, val_synthetic)
    unk_items = _extract_dev_scores(model, unknown_val)

    strategy_a: list[dict[str, Any]] = [
        _score_threshold_candidate(gen_items, syn_items, unk_items, p_thr, 0.0, False)
        for p_thr in PROB_THRESHOLDS
    ]
    strategy_b: list[dict[str, Any]] = [
        _score_threshold_candidate(gen_items, syn_items, unk_items, p_thr, m_thr, True)
        for p_thr in PROB_THRESHOLDS
        for m_thr in MARGIN_THRESHOLDS
    ]

    all_cands = strategy_a + strategy_b

    def _pick_best(cands: list[dict[str, Any]]) -> dict[str, Any]:
        full_hits = [c for c in cands if c["all_targets_met"]]
        if full_hits:
            return sorted(
                full_hits,
                key=lambda c: (
                    -c["unknown_val"]["rejection_rate"],
                    -c["genuine_val"]["acceptance_rate"],
                    1 if c["margin_rejection_enabled"] else 0,
                    -c["synthetic_val"]["acceptance_rate"],
                ),
            )[0]

        known_hits = [c for c in cands if c["known_targets_met"]]
        if known_hits:
            return sorted(
                known_hits,
                key=lambda c: (
                    -c["unknown_val"]["rejection_rate"],
                    -c["genuine_val"]["acceptance_rate"],
                    1 if c["margin_rejection_enabled"] else 0,
                    -c["synthetic_val"]["acceptance_rate"],
                ),
            )[0]

        return sorted(
            cands,
            key=lambda c: (
                -(min(c["genuine_val"]["acceptance_rate"], c["synthetic_val"]["acceptance_rate"]) + c["unknown_val"]["rejection_rate"]),
                -c["genuine_val"]["accepted_accuracy"],
                1 if c["margin_rejection_enabled"] else 0,
            ),
        )[0]

    best_a = _pick_best(strategy_a)
    best_b = _pick_best(strategy_b)

    # Prefer simpler Strategy A unless Strategy B yields >= 0.01 higher unknown rejection
    # while still keeping known targets / same genuine acceptance.
    if best_a["known_targets_met"] and best_b["known_targets_met"]:
        if best_b["unknown_val"]["rejection_rate"] > best_a["unknown_val"]["rejection_rate"] + 0.005:
            selected = best_b
        else:
            selected = best_a
    elif best_b["all_targets_met"] and not best_a["all_targets_met"]:
        selected = best_b
    elif best_b["known_targets_met"] and not best_a["known_targets_met"]:
        selected = best_b
    elif best_a["known_targets_met"] and not best_b["known_targets_met"]:
        selected = best_a
    else:
        selected = _pick_best(all_cands)

    return {
        "grid_size_strategy_a": len(strategy_a),
        "grid_size_strategy_b": len(strategy_b),
        "strategy_a_sweep": [
            {
                "max_prob_threshold": c["max_prob_threshold"],
                "gen_acceptance": c["genuine_val"]["acceptance_rate"],
                "gen_accepted_acc": c["genuine_val"]["accepted_accuracy"],
                "syn_acceptance": c["synthetic_val"]["acceptance_rate"],
                "syn_accepted_acc": c["synthetic_val"]["accepted_accuracy"],
                "unk_rejection": c["unknown_val"]["rejection_rate"],
                "known_targets_met": c["known_targets_met"],
                "all_targets_met": c["all_targets_met"],
            }
            for c in strategy_a
        ],
        "best_strategy_a": best_a,
        "best_strategy_b": best_b,
        "selected_threshold_config": selected,
    }


def _evaluate_known_test_split(
    model: Any,
    records: list[dict[str, str]],
    cfg: RejectionConfig,
    split_label: str,
) -> dict[str, Any]:
    """Evaluate a known test partition (`test_genuine` or `test_synthetic`) once."""
    texts = [r["cleaned_text"] for r in records]
    y_true = [r["label"] for r in records]
    supported = [cls for cls in DOCUMENT_CLASSES if cls in set(y_true)]
    unsupported = [cls for cls in DOCUMENT_CLASSES if cls not in supported]

    # Closed-set before rejection
    closed_preds = list(model.predict(texts))
    closed_acc = float(accuracy_score(y_true, closed_preds))
    cp, cr, cf1, _ = precision_recall_fscore_support(
        y_true, closed_preds, labels=supported, average="macro", zero_division=0
    )
    _, _, cwf1, _ = precision_recall_fscore_support(
        y_true, closed_preds, labels=supported, average="weighted", zero_division=0
    )

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, closed_preds, labels=list(DOCUMENT_CLASSES), zero_division=0
    )
    closed_per_class = {
        cls: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
            "supported": cls in supported,
        }
        for i, cls in enumerate(DOCUMENT_CLASSES)
    }
    closed_cm = confusion_matrix(y_true, closed_preds, labels=list(DOCUMENT_CLASSES)).tolist()

    # After rejection
    rej_outputs = predict_with_rejection(model, texts, cfg)
    n_total = len(records)
    accepted_indices = [i for i, out in enumerate(rej_outputs) if not out["rejected"]]
    n_accepted = len(accepted_indices)
    n_rejected = n_total - n_accepted

    acc_correct = sum(
        1 for i in accepted_indices if rej_outputs[i]["final_label"] == y_true[i]
    )
    accepted_acc = (acc_correct / n_accepted) if n_accepted > 0 else 0.0
    accept_rate = n_accepted / n_total if n_total else 0.0
    frr = n_rejected / n_total if n_total else 0.0
    end_to_end_acc = acc_correct / n_total if n_total else 0.0

    per_class_rej: dict[str, dict[str, Any]] = {}
    for cls in DOCUMENT_CLASSES:
        cls_idx = [i for i, y in enumerate(y_true) if y == cls]
        if not cls_idx:
            per_class_rej[cls] = {"support": 0, "accepted": 0, "rejected": 0, "correct_accepted": 0}
            continue
        c_acc = sum(1 for i in cls_idx if not rej_outputs[i]["rejected"])
        c_corr = sum(1 for i in cls_idx if rej_outputs[i]["final_label"] == cls)
        per_class_rej[cls] = {
            "support": len(cls_idx),
            "accepted": c_acc,
            "rejected": len(cls_idx) - c_acc,
            "acceptance_rate": round(c_acc / len(cls_idx), 4),
            "correct_accepted": c_corr,
            "end_to_end_accuracy": round(c_corr / len(cls_idx), 4),
        }

    error_breakdown: Counter[tuple[str, str, str, str]] = Counter()
    for i, r in enumerate(records):
        final_lbl = rej_outputs[i]["final_label"]
        if final_lbl != y_true[i]:
            reason = rej_outputs[i]["rejection_reason"] or "misclassified_known"
            error_breakdown[(y_true[i], final_lbl, reason, r["source_name"])] += 1

    return {
        "split_name": split_label,
        "total_samples": n_total,
        "supported_classes": supported,
        "unsupported_classes": unsupported,
        "closed_set": {
            "accuracy": round(closed_acc, 4),
            "supported_macro_precision": round(float(cp), 4),
            "supported_macro_recall": round(float(cr), 4),
            "supported_macro_f1": round(float(cf1), 4),
            "supported_weighted_f1": round(float(cwf1), 4),
            "per_class": closed_per_class,
            "confusion_matrix_labels": list(DOCUMENT_CLASSES),
            "confusion_matrix": closed_cm,
        },
        "with_rejection": {
            "accepted_count": n_accepted,
            "rejected_count": n_rejected,
            "acceptance_rate": round(accept_rate, 4),
            "false_rejection_rate": round(frr, 4),
            "accepted_document_accuracy": round(accepted_acc, 4),
            "end_to_end_correct_rate": round(end_to_end_acc, 4),
            "per_class_acceptance_and_accuracy": per_class_rej,
        },
        "error_and_rejection_details": [
            {
                "true_label": k[0],
                "final_output": k[1],
                "reason": k[2],
                "source_name": k[3],
                "count": cnt,
            }
            for k, cnt in sorted(error_breakdown.items())
        ],
        "_raw_outputs": rej_outputs,
        "_y_true": y_true,
    }


def _evaluate_unknown_test_split(
    model: Any,
    records: list[dict[str, str]],
    cfg: RejectionConfig,
) -> dict[str, Any]:
    """Evaluate Unknown rejection on held-out `unknown_test` once."""
    texts = [r["cleaned_text"] for r in records]
    outputs = predict_with_rejection(model, texts, cfg)
    n_total = len(records)
    rejected = sum(1 for o in outputs if o["rejected"])
    falsely_accepted = n_total - rejected
    false_acc_classes = Counter(o["final_label"] for o in outputs if not o["rejected"])
    rej_reasons = Counter(o["rejection_reason"] for o in outputs if o["rejected"])

    return {
        "total_unknown": n_total,
        "correctly_rejected": rejected,
        "incorrectly_accepted": falsely_accepted,
        "unknown_rejection_rate": round(rejected / n_total, 4) if n_total else 0.0,
        "unknown_false_acceptance_rate": round(falsely_accepted / n_total, 4) if n_total else 0.0,
        "falsely_accepted_predicted_classes": dict(sorted(false_acc_classes.items())),
        "rejection_reasons": dict(sorted(rej_reasons.items())),
        "_raw_outputs": outputs,
        "_y_true": [UNKNOWN_CLASS] * n_total,
    }


def _evaluate_openset_combination(
    known_eval: dict[str, Any],
    unk_eval: dict[str, Any],
    name: str,
    composition_note: str,
) -> dict[str, Any]:
    """Compute open-set 6-outcome metrics, AUROC, coverage, and selective risk."""
    y_true = list(known_eval["_y_true"]) + list(unk_eval["_y_true"])
    known_outs = known_eval["_raw_outputs"]
    unk_outs = unk_eval["_raw_outputs"]
    all_outs = known_outs + unk_outs
    y_pred = [o["final_label"] for o in all_outs]

    cm = confusion_matrix(y_true, y_pred, labels=list(OPENSET_LABELS)).tolist()
    open_acc = float(accuracy_score(y_true, y_pred))

    present_labels = [lbl for lbl in OPENSET_LABELS if lbl in set(y_true)]
    _, _, mf1_present, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_labels, average="macro", zero_division=0
    )
    _, _, mf1_all6, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(OPENSET_LABELS), average="macro", zero_division=0
    )
    p6, r6, f16, sup6 = precision_recall_fscore_support(
        y_true, y_pred, labels=list(OPENSET_LABELS), zero_division=0
    )

    known_n = len(known_eval["_y_true"])
    known_accepted = sum(1 for o in known_outs if not o["rejected"])
    coverage = known_accepted / known_n if known_n else 0.0

    # Selective classification risk:
    # 1) overall_selective_risk: errors among ALL accepted predictions (including false-accepted Unknowns)
    # 2) known_selective_risk: errors among accepted known documents
    all_accepted_idx = [i for i, o in enumerate(all_outs) if not o["rejected"]]
    all_accepted_errors = sum(1 for i in all_accepted_idx if y_pred[i] != y_true[i])
    overall_selective_risk = (
        all_accepted_errors / len(all_accepted_idx) if all_accepted_idx else 0.0
    )

    known_accepted_errors = sum(
        1 for i, o in enumerate(known_outs) if not o["rejected"] and o["final_label"] != known_eval["_y_true"][i]
    )
    known_selective_risk = (
        known_accepted_errors / known_accepted if known_accepted > 0 else 0.0
    )

    # Known-vs-Unknown AUROC using max_probability
    is_known_binary = [1] * known_n + [0] * len(unk_outs)
    scores = [o["max_probability"] for o in all_outs]
    auroc = float(roc_auc_score(is_known_binary, scores))

    return {
        "name": name,
        "composition_note": composition_note,
        "total_samples": len(y_true),
        "known_samples": known_n,
        "unknown_samples": len(unk_outs),
        "openset_accuracy": round(open_acc, 4),
        "macro_f1_present_classes": round(float(mf1_present), 4),
        "macro_f1_all_6_outcomes": round(float(mf1_all6), 4),
        "known_class_coverage": round(coverage, 4),
        "overall_selective_risk": round(overall_selective_risk, 4),
        "known_selective_risk": round(known_selective_risk, 4),
        "known_vs_unknown_auroc": round(auroc, 4),
        "per_outcome": {
            lbl: {
                "precision": round(float(p6[i]), 4),
                "recall": round(float(r6[i]), 4),
                "f1": round(float(f16[i]), 4),
                "support": int(sup6[i]),
            }
            for i, lbl in enumerate(OPENSET_LABELS)
        },
        "confusion_matrix_labels": list(OPENSET_LABELS),
        "confusion_matrix": cm,
    }


def _evaluate_resumebench_subset(
    test_genuine_records: list[dict[str, str]],
    genuine_eval_outputs: list[dict[str, Any]],
    resumebench_ids: set[str],
) -> dict[str, Any]:
    """Extract and summarize the 7 ResumeBench PDFs already inside `test_genuine` without double-counting."""
    rb_pairs = [
        (rec, out)
        for rec, out in zip(test_genuine_records, genuine_eval_outputs)
        if rec["document_id"] in resumebench_ids
    ]
    n = len(rb_pairs)
    correct_resume = sum(1 for _, out in rb_pairs if out["final_label"] == "Resume")
    rejected_unknown = sum(1 for _, out in rb_pairs if out["final_label"] == UNKNOWN_CLASS)
    other_known = [
        out["final_label"]
        for _, out in rb_pairs
        if out["final_label"] not in ("Resume", UNKNOWN_CLASS)
    ]
    confs = [round(float(out["max_probability"]), 4) for _, out in rb_pairs]
    closed_resume = sum(1 for _, out in rb_pairs if out["predicted_known_class"] == "Resume")
    acc_pct = round(100.0 * correct_resume / n, 2) if n else 0.0

    return {
        "total_resumebench_docs": n,
        "correctly_classified_as_resume": correct_resume,
        "rejected_as_unknown": rejected_unknown,
        "misclassified_to_other_known_classes": len(other_known),
        "misclassified_labels": dict(Counter(other_known)),
        "closed_set_correct_before_rejection": closed_resume,
        "accuracy_fraction": f"{correct_resume}/{n}",
        "accuracy_percent": acc_pct,
        "confidence_summary": {
            "values": sorted(confs),
            "min": round(min(confs), 4) if confs else 0.0,
            "median": round(statistics.median(confs), 4) if confs else 0.0,
            "mean": round(statistics.mean(confs), 4) if confs else 0.0,
            "max": round(max(confs), 4) if confs else 0.0,
        },
        "caveat": (
            "Subset of 7 genuine anonymized PDFs inside test_genuine (not double-counted). "
            "Seven resumes are insufficient to establish broad real-world Resume reliability."
        ),
    }


def _plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _generate_dev_visualizations(
    cal_study: dict[str, Any],
    threshold_study: dict[str, Any],
    dev_model: Any,
    val_genuine: list[dict[str, str]],
    val_synthetic: list[dict[str, str]],
    unknown_val: list[dict[str, str]],
    selected_cfg: RejectionConfig,
    models_dir: Path,
) -> list[str]:
    """Generate reliability diagram, confidence distribution, and dev coverage-risk plots."""
    saved: list[str] = []

    # 1. Reliability diagram (validation_genuine & validation_synthetic)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=140)
    for ax, split_key, title in (
        (axes[0], "validation_genuine", "Genuine Validation (n=95)"),
        (axes[1], "validation_synthetic", "Synthetic Validation (n=89)"),
    ):
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
        for method_key, lbl, marker, color in (
            ("uncalibrated", "Uncalibrated LR", "o", "#1f77b4"),
            ("sigmoid_calibrated", "OOF Sigmoid LR", "s", "#d62728"),
        ):
            bins = [b for b in cal_study[split_key][method_key]["ece_bins"] if b["count"] > 0]
            xs = [b["confidence"] for b in bins]
            ys = [b["accuracy"] for b in bins]
            ax.plot(xs, ys, marker=marker, linewidth=1.6, color=color, label=f"{lbl} (ECE={cal_study[split_key][method_key]['ece']:.3f})")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Observed Accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Calibration Reliability Diagram (Development Validation)", fontsize=11)
    fig.tight_layout()
    rel_path = models_dir / "calibration_reliability.png"
    fig.savefig(rel_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(rel_path.name)

    # 2. Confidence distribution for known val vs unknown_val
    gen_probs = np.max(dev_model.predict_proba([r["cleaned_text"] for r in val_genuine]), axis=1)
    syn_probs = np.max(dev_model.predict_proba([r["cleaned_text"] for r in val_synthetic]), axis=1)
    unk_probs = np.max(dev_model.predict_proba([r["cleaned_text"] for r in unknown_val]), axis=1)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    bins = np.linspace(0.2, 1.0, 17)
    ax.hist(gen_probs, bins=bins, alpha=0.55, label=f"Genuine Val (n={len(gen_probs)})", color="#2ca02c")
    ax.hist(syn_probs, bins=bins, alpha=0.45, label=f"Synthetic Val (n={len(syn_probs)})", color="#1f77b4")
    ax.hist(unk_probs, bins=bins, alpha=0.60, label=f"Unknown Val (n={len(unk_probs)})", color="#d62728")
    ax.axvline(
        selected_cfg.max_prob_threshold,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Frozen Threshold = {selected_cfg.max_prob_threshold:.2f}",
    )
    ax.set_xlabel("Maximum Predicted Class Probability")
    ax.set_ylabel("Document Count")
    ax.set_title("Development Confidence Distribution: Known vs Unknown")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    conf_path = models_dir / "dev_confidence_distribution.png"
    fig.savefig(conf_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(conf_path.name)

    # 3. Coverage vs Accepted Accuracy / Unknown Rejection curve (Strategy A sweep)
    sweep = threshold_study["strategy_a_sweep"]
    thrs = [s["max_prob_threshold"] for s in sweep]
    gen_cov = [s["gen_acceptance"] for s in sweep]
    gen_acc = [s["gen_accepted_acc"] for s in sweep]
    syn_cov = [s["syn_acceptance"] for s in sweep]
    unk_rej = [s["unk_rejection"] for s in sweep]

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=140)
    ax.plot(thrs, gen_cov, "o-", label="Genuine Val Coverage", color="#2ca02c")
    ax.plot(thrs, syn_cov, "^--", label="Synthetic Val Coverage", color="#1f77b4")
    ax.plot(thrs, gen_acc, "s-", label="Genuine Accepted Accuracy", color="#9467bd")
    ax.plot(thrs, unk_rej, "d-", label="Unknown Val Rejection Rate", color="#d62728")
    ax.axvline(selected_cfg.max_prob_threshold, color="black", linestyle=":", linewidth=1.4, label=f"Selected p={selected_cfg.max_prob_threshold:.2f}")
    ax.set_xlabel("Max Probability Threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Development Coverage, Accuracy & Unknown Rejection vs Threshold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    cov_path = models_dir / "dev_coverage_risk_curve.png"
    fig.savefig(cov_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(cov_path.name)

    return saved


def _generate_test_visualizations(
    gen_test_eval: dict[str, Any],
    syn_test_eval: dict[str, Any],
    openset_gen: dict[str, Any],
    openset_syn: dict[str, Any],
    models_dir: Path,
) -> list[str]:
    """Generate genuine, synthetic, and open-set test confusion matrix visualizations."""
    saved: list[str] = []

    gen_cm = np.asarray(gen_test_eval["closed_set"]["confusion_matrix"], dtype=int)
    p1 = models_dir / "confusion_matrix_genuine_test.png"
    _plot_confusion_matrix(
        gen_cm,
        list(DOCUMENT_CLASSES),
        f"Genuine Test Closed-Set Confusion Matrix (n={gen_test_eval['total_samples']}; Invoice support=0)",
        p1,
    )
    saved.append(p1.name)

    syn_cm = np.asarray(syn_test_eval["closed_set"]["confusion_matrix"], dtype=int)
    p2 = models_dir / "confusion_matrix_synthetic_test.png"
    _plot_confusion_matrix(
        syn_cm,
        list(DOCUMENT_CLASSES),
        f"Synthetic Test Closed-Set Confusion Matrix (n={syn_test_eval['total_samples']}; Letter support=0)",
        p2,
    )
    saved.append(p2.name)

    # Combined 2-panel Open-Set confusion matrices (Genuine+Unknown vs Synthetic+Unknown)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=140)
    labels6 = list(OPENSET_LABELS)
    for ax, os_res, title in (
        (axes[0], openset_gen, f"Open-Set: Genuine + Unknown (n={openset_gen['total_samples']})"),
        (axes[1], openset_syn, f"Open-Set: Synthetic + Unknown (n={openset_syn['total_samples']})"),
    ):
        cm = np.asarray(os_res["confusion_matrix"], dtype=int)
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set(
            xticks=np.arange(len(labels6)),
            yticks=np.arange(len(labels6)),
            xticklabels=labels6,
            yticklabels=labels6,
            title=title,
            ylabel="True Label",
            xlabel="Predicted Output",
        )
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(int(cm[i, j]), "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8.5,
                )
    fig.suptitle("Independent Final Open-Set Evaluation Confusion Matrices", fontsize=11)
    fig.tight_layout()
    p3 = models_dir / "confusion_matrix_openset_test.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    return saved


def _strip_internal_eval_fields(eval_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in eval_dict.items() if not k.startswith("_")}


def run_phase_1_5(
    data_dir: Path = DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Execute strict two-stage Phase 1.5: dev calibration/threshold freeze -> one-shot test eval."""
    t0 = time.monotonic()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    # ------------------------------------------------------------------
    # STAGE A: Development-only calibration, diagnostics & threshold freeze
    # ------------------------------------------------------------------
    compat = verify_phase14_compatibility(data_dir, processed_dir, models_dir)
    base_pipe = compat["base_pipeline"]
    dev = load_dev_splits_only(processed_dir)

    cal_study = run_calibration_study(
        base_pipe,
        dev["train"],
        dev["validation_genuine"],
        dev["validation_synthetic"],
    )

    if cal_study["retain_sigmoid_calibration"]:
        selected_artifact_name = "logistic_regression_sigmoid_calibrated.joblib"
        selected_artifact_path = models_dir / selected_artifact_name
        joblib.dump(cal_study["calibrated_pipeline"], selected_artifact_path, compress=3)
        dev_model = cal_study["calibrated_pipeline"]
        selected_sha256 = _sha256_file(selected_artifact_path)
    else:
        selected_artifact_name = "logistic_regression_pipeline.joblib"
        selected_artifact_path = compat["base_pipeline_path"]
        dev_model = base_pipe
        selected_sha256 = compat["base_pipeline_sha256"]

    source_diag = run_source_diagnostic(
        base_pipe,
        dev["train"],
        dev["validation_genuine"],
        dev["validation_synthetic"],
    )

    threshold_study = develop_rejection_thresholds(
        dev_model,
        dev["validation_genuine"],
        dev["validation_synthetic"],
        dev["unknown_val"],
    )
    sel_thr = threshold_study["selected_threshold_config"]

    frozen_cfg = build_frozen_rejection_config(
        selected_probability_method=cal_study["selected_probability_method"],
        pipeline_artifact=selected_artifact_name,
        pipeline_sha256=selected_sha256,
        dataset_fingerprint=compat["dataset_fingerprint"],
        max_prob_threshold=sel_thr["max_prob_threshold"],
        margin_threshold=sel_thr["margin_threshold"],
        margin_rejection_enabled=sel_thr["margin_rejection_enabled"],
    )
    rejection_cfg_path = models_dir / "rejection_config.json"
    save_rejection_config(frozen_cfg, rejection_cfg_path)

    dev_plots = _generate_dev_visualizations(
        cal_study,
        threshold_study,
        dev_model,
        dev["validation_genuine"],
        dev["validation_synthetic"],
        dev["unknown_val"],
        frozen_cfg,
        models_dir,
    )
    peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    # ------------------------------------------------------------------
    # STAGE B: Frozen one-shot independent final test evaluation
    # ------------------------------------------------------------------
    verified_cfg = load_rejection_config(rejection_cfg_path)
    frozen_model_path = models_dir / verified_cfg.pipeline_artifact
    if _sha256_file(frozen_model_path) != verified_cfg.pipeline_sha256:
        raise ValueError("Frozen pipeline SHA-256 mismatch before final test evaluation.")
    frozen_model = joblib.load(frozen_model_path)

    test_bundle = load_test_splits_only(data_dir, processed_dir)
    test_parts = test_bundle["partitions"]

    gen_test_eval = _evaluate_known_test_split(
        frozen_model, test_parts["test_genuine"], verified_cfg, "test_genuine"
    )
    syn_test_eval = _evaluate_known_test_split(
        frozen_model, test_parts["test_synthetic"], verified_cfg, "test_synthetic"
    )
    unk_test_eval = _evaluate_unknown_test_split(
        frozen_model, test_parts["unknown_test"], verified_cfg
    )

    openset_gen = _evaluate_openset_combination(
        gen_test_eval,
        unk_test_eval,
        "genuine_known_plus_unknown",
        "Genuine test documents (n=102; Invoice support=0) + held-out Unknown test documents (n=85).",
    )
    openset_syn = _evaluate_openset_combination(
        syn_test_eval,
        unk_test_eval,
        "synthetic_known_plus_unknown",
        "Synthetic test documents (n=186; Letter support=0) + held-out Unknown test documents (n=85).",
    )

    # Combined mixed test aggregate (explicitly labeled mixed)
    combined_known_proxy = {
        "_y_true": list(gen_test_eval["_y_true"]) + list(syn_test_eval["_y_true"]),
        "_raw_outputs": list(gen_test_eval["_raw_outputs"]) + list(syn_test_eval["_raw_outputs"]),
    }
    openset_mixed = _evaluate_openset_combination(
        combined_known_proxy,
        unk_test_eval,
        "mixed_all_test_combined",
        "MIXED composition: 102 genuine + 186 synthetic known docs + 85 Unknown docs (not pure real-world accuracy).",
    )

    resumebench_eval = _evaluate_resumebench_subset(
        test_parts["test_genuine"],
        gen_test_eval["_raw_outputs"],
        test_bundle["resumebench_ids"],
    )

    test_plots = _generate_test_visualizations(
        gen_test_eval, syn_test_eval, openset_gen, openset_syn, models_dir
    )

    peak_rss_mb = round(max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024)), 2)
    elapsed_seconds = round(time.monotonic() - t0, 2)

    cal_summary = {k: v for k, v in cal_study.items() if k != "calibrated_pipeline"}
    results: dict[str, Any] = {
        "phase": "1.5",
        "verified_status": {
            "total_eligible": compat["total_eligible"],
            "split_counts": compat["split_counts"],
            "base_pipeline_artifact": compat["base_pipeline_path"].name,
            "base_pipeline_sha256": compat["base_pipeline_sha256"],
            "dataset_fingerprint": compat["dataset_fingerprint"],
        },
        "calibration_study": cal_summary,
        "source_diagnostic": source_diag,
        "threshold_development": threshold_study,
        "frozen_rejection_config": json.loads(rejection_cfg_path.read_text(encoding="utf-8")),
        "final_test_evaluation": {
            "total_final_test_documents": (
                gen_test_eval["total_samples"]
                + syn_test_eval["total_samples"]
                + unk_test_eval["total_unknown"]
            ),
            "test_genuine": _strip_internal_eval_fields(gen_test_eval),
            "test_synthetic": _strip_internal_eval_fields(syn_test_eval),
            "unknown_test": _strip_internal_eval_fields(unk_test_eval),
            "openset_genuine_plus_unknown": openset_gen,
            "openset_synthetic_plus_unknown": openset_syn,
            "openset_mixed_aggregate": openset_mixed,
            "resumebench_independent_subset": resumebench_eval,
        },
        "visualizations": dev_plots + test_plots,
        "resource_metrics": {
            "peak_rss_mb": peak_rss_mb,
            "elapsed_seconds": elapsed_seconds,
            "parallel_workers": 1,
        },
        "remaining_limitations": [
            "Invoice training and evaluation remain entirely synthetic (0 genuine Invoice test samples).",
            "Resume training remains synthetic/placeholder-based (0 genuine Resume training or validation samples).",
            "Genuine Resume evaluation relies on only 7 Careerflow/ResumeBench PDFs, insufficient for broad real-world Resume claims.",
            "Source and template characteristics may still influence predictions (especially synthetic Invoices and regulatory Letters).",
            "Confidence calibration does not guarantee reliable out-of-distribution Unknown detection.",
            "Unknown rejection metrics apply strictly to the DocLayNet-derived Unknown distribution evaluated here.",
            "Public redistribution and hosted web deployment require separate upstream dataset license review.",
        ],
    }

    eval_out_path = models_dir / "evaluation_results.json"
    eval_out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Phase 1.5 Calibration, Threshold & Final Evaluation Summary ===")
    print(f"Probability method: {verified_cfg.selected_probability_method}")
    print(
        f"Frozen thresholds: max_prob>={verified_cfg.max_prob_threshold:.2f}, "
        f"margin_enabled={verified_cfg.margin_rejection_enabled}, margin>={verified_cfg.margin_threshold:.2f}"
    )
    print(
        f"test_genuine (n={gen_test_eval['total_samples']}): closed_acc={gen_test_eval['closed_set']['accuracy']:.4f}, "
        f"accept={gen_test_eval['with_rejection']['acceptance_rate']:.4f}, "
        f"accepted_acc={gen_test_eval['with_rejection']['accepted_document_accuracy']:.4f}"
    )
    print(
        f"test_synthetic (n={syn_test_eval['total_samples']}): closed_acc={syn_test_eval['closed_set']['accuracy']:.4f}, "
        f"accept={syn_test_eval['with_rejection']['acceptance_rate']:.4f}, "
        f"accepted_acc={syn_test_eval['with_rejection']['accepted_document_accuracy']:.4f}"
    )
    print(
        f"unknown_test (n={unk_test_eval['total_unknown']}): reject_rate={unk_test_eval['unknown_rejection_rate']:.4f}, "
        f"false_accept={unk_test_eval['unknown_false_acceptance_rate']:.4f}"
    )
    print(
        f"ResumeBench (n={resumebench_eval['total_resumebench_docs']}): "
        f"{resumebench_eval['accuracy_fraction']} ({resumebench_eval['accuracy_percent']:.2f}%)"
    )
    print(f"Peak RSS: {peak_rss_mb:.1f} MiB | Elapsed: {elapsed_seconds:.2f}s")
    return results


if __name__ == "__main__":
    run_phase_1_5()
