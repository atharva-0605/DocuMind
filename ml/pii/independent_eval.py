"""Frozen Phase 2.5.3 independent held-out test evaluation pipeline.

Executes a single CPU FP32 neural pass across all 6,214 frozen test documents
(`test_in_domain`, `test_template_heldout`, `test_source_heldout`, `test_indian_stress`),
reuses predictions cleanly to compare Original DistilBERT vs. Frozen Hybrid PII,
evaluates Indian PII subtype annotations separately, checks pre-registered acceptance
criteria, and writes one privacy-safe JSON report with zero raw PII.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import psutil
import torch

from ml.pii.acquire_data import _normalized_for_dedup
from ml.pii.config import DEFAULT_PII_MAX_SEQ_LENGTH, DEFAULT_PII_STRIDE_TOKENS, PII_DATA_DIR, PII_MODELS_DIR
from ml.pii.error_analysis import _recompute_win_tokens_with_confidence, assert_privacy_safe_payload
from ml.pii.hybrid import HybridPIIConfig, predict_pii_hybrid
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, load_verified_imported_pii_model, sha256_file_stream
from ml.pii.metrics import _overlaps, _prf, _safe_div, evaluate_corpus_predictions
from ml.pii.preprocess import EXPECTED_PHASE22_HASHES
from ml.pii.tokenization import tokenize_document_windows

TEST_PARTITIONS: tuple[str, ...] = (
    "test_in_domain",
    "test_template_heldout",
    "test_source_heldout",
    "test_indian_stress",
)
EXPECTED_TOTAL_TEST_DOCS: int = 6214
EXPECTED_PARTITION_COUNTS: dict[str, int] = {
    "test_in_domain": 4095,
    "test_template_heldout": 381,
    "test_source_heldout": 963,
    "test_indian_stress": 775,
}

# Pre-registered frozen candidate configuration from Phase 2.5.2 GO decision.
FROZEN_HYBRID_CONFIG: HybridPIIConfig = HybridPIIConfig(
    enable_selective_email=False,
    enable_email_boundary_repair=True,
    enable_credit_card_luhn=True,
    enable_iban_mod97=True,
    enable_strict_contextual_bank=False,
    enable_conservative_phone=False,
    enable_ssn_and_strict_id=False,
    enable_passport_disambiguation=True,
    enable_indian_pii=True,
    enable_person_fragment_merge=False,
    enable_address_fragment_merge=False,
    enable_punctuation_trim=False,
    enable_commercial_ref_suppression=True,
    review_conf_threshold=0.70,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluate_indian_subtype_spans(doc_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate AADHAAR, PAN, and UPI_ID against Indian unsupported_spans_json source labels."""
    subtypes = (
        ("AADHAAR", "AADHAAR", "canonical_subtype"),
        ("PAN", "PAN_CARD", "canonical_subtype"),
        ("UPI_ID", "UPI_ID", "supplemental"),
    )
    out: dict[str, Any] = {}
    for pred_key, gold_src_label, mode in subtypes:
        hyb_tp = hyb_fp = hyb_fn = supp_tot = neural_ov = 0
        for rec in doc_records:
            gold = sorted(
                (int(u["start"]), int(u["end"]))
                for u in rec.get("unsupported_spans", [])
                if str(u.get("source_label", "")).upper() == gold_src_label
            )
            supp_tot += len(gold)
            if mode == "canonical_subtype":
                preds = sorted(
                    (int(s["start"]), int(s["end"]))
                    for s in rec.get("hybrid_spans", [])
                    if str(s.get("subtype", "")).upper() == pred_key
                )
            else:
                preds = sorted(
                    (int(s["start"]), int(s["end"]))
                    for s in rec.get("supplemental_upi_spans", [])
                    if str(s.get("label", "")).upper() == "UPI_ID"
                )

            matched_g: set[int] = set()
            for pst, pen in preds:
                hit = next((gi for gi, g in enumerate(gold) if g == (pst, pen) and gi not in matched_g), None)
                if hit is not None:
                    matched_g.add(hit)
                    hyb_tp += 1
                else:
                    hyb_fp += 1
            hyb_fn += len(gold) - len(matched_g)

            # Diagnostic: count how often original DistilBERT overlapped those spans cleanly
            target_lbl = "EMAIL" if pred_key == "UPI_ID" else "ID_NUMBER"
            n_spans = [
                (int(s["start"]), int(s["end"]))
                for s in rec.get("neural_spans", [])
                if str(s.get("label", "")) == target_lbl
            ]
            for gst, gen in gold:
                if any(_overlaps(gst, gen, ns, ne) > 0 for ns, ne in n_spans):
                    neural_ov += 1

        if supp_tot == 0:
            out[pred_key] = {
                "gold_source_label": gold_src_label,
                "support": 0,
                "measurable": False,
                "note": f"Zero {gold_src_label} annotations found; precision/recall cannot be measured reliably.",
            }
        else:
            prf = _prf(hyb_tp, hyb_fp, hyb_fn)
            out[pred_key] = {
                "gold_source_label": gold_src_label,
                "mode": mode,
                "measurable": True,
                "support": supp_tot,
                "tp": hyb_tp,
                "fp": hyb_fp,
                "fn": hyb_fn,
                "precision": prf["precision"],
                "recall": prf["recall"],
                "f1": prf["f1"],
                "neural_baseline_overlap_count": neural_ov,
                "neural_baseline_overlap_rate": round(_safe_div(neural_ov, supp_tot), 6),
            }
    return out


def evaluate_acceptance_criteria(
    *,
    neural_by_partition: Mapping[str, Mapping[str, Any]],
    hybrid_by_partition: Mapping[str, Mapping[str, Any]],
    neural_all: Mapping[str, Any],
    hybrid_all: Mapping[str, Any],
    indian_subtypes: Mapping[str, Any],
) -> dict[str, Any]:
    """Assess frozen hybrid vs. original DistilBERT against pre-registered acceptance rules."""
    no_all, ho_all = neural_all["overall"], hybrid_all["overall"]
    no_in = neural_by_partition["test_in_domain"]["overall"]
    ho_in = hybrid_by_partition["test_in_domain"]["overall"]
    no_ind = neural_by_partition["test_indian_stress"]["overall"]
    ho_ind = hybrid_by_partition["test_indian_stress"]["overall"]

    c1_all_f1 = ho_all["micro_f1"] >= (no_all["micro_f1"] - 0.001)
    c1_in_f1 = ho_in["micro_f1"] >= (no_in["micro_f1"] - 0.001)
    c1_prec = ho_all["precision"] >= (no_all["precision"] - 0.005)
    crit1 = bool(c1_all_f1 and c1_in_f1 and c1_prec)

    n_em, h_em = no_in["per_entity"]["EMAIL"]["f1"], ho_in["per_entity"]["EMAIL"]["f1"]
    n_cc, h_cc = no_in["per_entity"]["CREDIT_CARD"]["f1"], ho_in["per_entity"]["CREDIT_CARD"]["f1"]
    n_idp, h_idp = no_in["per_entity"]["ID_NUMBER"]["precision"], ho_in["per_entity"]["ID_NUMBER"]["precision"]
    crit2 = bool((h_em >= n_em - 0.002) and (h_cc >= n_cc - 0.002) and (h_idp >= n_idp - 0.01))

    n_fpr = no_all["negative_document_fpr"]["reliable_negative_fpr"]
    h_fpr = ho_all["negative_document_fpr"]["reliable_negative_fpr"]
    crit3 = bool(h_fpr <= n_fpr + 0.005)

    c4_f1 = ho_ind["micro_f1"] >= (no_ind["micro_f1"] - 0.002)
    c4_idp = ho_ind["per_entity"]["ID_NUMBER"]["precision"] >= (no_ind["per_entity"]["ID_NUMBER"]["precision"] - 0.01)
    crit4 = bool(c4_f1 and c4_idp)

    all_passed = bool(crit1 and crit2 and crit3 and crit4)
    return {
        "criteria": {
            "c1_overall_and_indomain_micro_f1": {
                "passed": crit1,
                "all_neural_f1": no_all["micro_f1"],
                "all_hybrid_f1": ho_all["micro_f1"],
                "in_domain_neural_f1": no_in["micro_f1"],
                "in_domain_hybrid_f1": ho_in["micro_f1"],
                "all_neural_precision": no_all["precision"],
                "all_hybrid_precision": ho_all["precision"],
            },
            "c2_priority_entities_in_domain": {
                "passed": crit2,
                "email_f1_delta": round(h_em - n_em, 6),
                "credit_card_f1_delta": round(h_cc - n_cc, 6),
                "id_number_prec_delta": round(h_idp - n_idp, 6),
            },
            "c3_reliable_negative_fpr": {
                "passed": crit3,
                "neural_fpr": n_fpr,
                "hybrid_fpr": h_fpr,
            },
            "c4_indian_stress_non_regression": {
                "passed": crit4,
                "indian_f1_delta": round(ho_ind["micro_f1"] - no_ind["micro_f1"], 6),
                "indian_id_prec_delta": round(
                    ho_ind["per_entity"]["ID_NUMBER"]["precision"] - no_ind["per_entity"]["ID_NUMBER"]["precision"], 6
                ),
                "measurable_indian_subtypes": {
                    k: {"support": v["support"], "f1": v.get("f1")}
                    for k, v in indian_subtypes.items()
                },
            },
        },
        "all_criteria_passed": all_passed,
        "recommended_candidate": "hybrid_default" if all_passed else "original_distilbert",
    }


def _collate_raw_windows(batch_windows: Sequence[Mapping[str, Any]], pad_id: int = 0) -> dict[str, Any]:
    max_len = max(int(w["sequence_length"]) for w in batch_windows)
    bs = len(batch_windows)
    ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((bs, max_len), dtype=torch.long)
    for i, w in enumerate(batch_windows):
        sl = int(w["sequence_length"])
        ids[i, :sl] = torch.tensor(w["input_ids"], dtype=torch.long)
        attn[i, :sl] = torch.tensor(w["attention_mask"], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": attn, "metadata": list(batch_windows)}


def run_independent_test_evaluation(
    *,
    data_dir: Path | None = None,
    model_dir: Path | None = None,
    output_report_path: Path | None = None,
    cpu_threads: int = 2,
    batch_size: int = 16,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> dict[str, Any]:
    """Execute one CPU FP32 pass across all 6,214 frozen test documents and compare Original vs. Frozen Hybrid."""
    root_data = (data_dir or PII_DATA_DIR).resolve()
    ckpt_dir = (model_dir or (PII_MODELS_DIR / "full/best_model")).resolve()
    pre_fp = json.loads((root_data / "reports/preprocessing_fingerprints.json").read_text(encoding="utf-8"))

    # 1. Pre-flight integrity verification
    actual_weights_sha = sha256_file_stream(ckpt_dir / "model.safetensors")
    if actual_weights_sha != EXPECTED_FULL_WEIGHTS_SHA256:
        raise ValueError(f"Model weights SHA-256 mismatch: {actual_weights_sha}")
    actual_train_sha = sha256_file_stream(root_data / "processed/train.parquet")
    actual_val_sha = sha256_file_stream(root_data / "processed/validation.parquet")
    actual_frozen_sha = sha256_file_stream(root_data / "reports/frozen_test_manifest.json")
    actual_validated_sha = sha256_file_stream(root_data / "interim/validated_records.parquet")
    assert actual_train_sha == pre_fp["train_parquet_sha256"]
    assert actual_val_sha == pre_fp["validation_parquet_sha256"]
    assert actual_frozen_sha == EXPECTED_PHASE22_HASHES["reports/frozen_test_manifest.json"]
    assert actual_validated_sha == EXPECTED_PHASE22_HASHES["interim/validated_records.parquet"]
    stage1_active = json.loads((Path("models/active_model.json")).read_text(encoding="utf-8"))

    manifest = json.loads((root_data / "reports/frozen_test_manifest.json").read_text(encoding="utf-8"))
    assert int(manifest["total_frozen_test_documents"]) == EXPECTED_TOTAL_TEST_DOCS
    manifest_records = {str(r["document_id"]): r for r in manifest["test_records"]}
    assert len(manifest_records) == EXPECTED_TOTAL_TEST_DOCS

    # 2. Load ONLY the 4 frozen test splits cleanly from interim/validated_records.parquet
    df = pd.read_parquet(
        root_data / "interim/validated_records.parquet",
        columns=[
            "document_id",
            "split",
            "source_key",
            "is_negative",
            "text",
            "text_sha256",
            "annotations_sha256",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    test_df = df[df["split"].isin(TEST_PARTITIONS)].copy()
    if len(test_df) != EXPECTED_TOTAL_TEST_DOCS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_TEST_DOCS} test docs, got {len(test_df)}")
    actual_counts = {k: int(v) for k, v in test_df["split"].value_counts().to_dict().items()}
    if actual_counts != EXPECTED_PARTITION_COUNTS:
        raise ValueError(f"Partition count mismatch: {actual_counts} != {EXPECTED_PARTITION_COUNTS}")

    docs: list[dict[str, Any]] = []
    for row in test_df.to_dict("records"):
        did = str(row["document_id"])
        mrec = manifest_records.get(did)
        if mrec is None:
            raise ValueError(f"Document {did} missing from frozen_test_manifest.json")
        if str(row["split"]) != str(mrec["split"]) or str(row["text_sha256"]) != str(mrec["text_sha256"]):
            raise ValueError(f"Frozen manifest mismatch for {did}")
        if _sha256_text(_normalized_for_dedup(str(row["text"]))) != str(mrec["text_sha256"]):
            raise ValueError(f"Text hash mismatch for {did}")
        docs.append(
            {
                "document_id": did,
                "split": str(row["split"]),
                "source_key": str(row["source_key"]),
                "is_negative": bool(row["is_negative"]),
                "text": str(row["text"]),
                "canonical_spans": json.loads(row["canonical_spans_json"]),
                "unsupported_spans": json.loads(row["unsupported_spans_json"]),
                "missing_categories": json.loads(row["missing_categories_json"]),
            }
        )

    # 3. Load frozen model + tokenizer ONCE, tokenize strictly in memory
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    loaded = load_verified_imported_pii_model(
        ckpt_dir, cpu_threads=cpu_threads, expected_weights_sha256=EXPECTED_FULL_WEIGHTS_SHA256
    )
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    model.eval()

    t_tok0 = time.perf_counter()
    all_windows: list[dict[str, Any]] = []
    doc_num_wins: dict[str, int] = {}
    for d in docs:
        tok = tokenize_document_windows(d["text"], tokenizer, max_length=max_length, stride=stride)
        doc_num_wins[d["document_id"]] = len(tok["windows"])
        for w in tok["windows"]:
            all_windows.append(
                {
                    "document_id": d["document_id"],
                    "window_index": w["window_index"],
                    "num_windows": w["num_windows"],
                    "content_start_token": w["content_start_token"],
                    "content_end_token": w["content_end_token"],
                    "sequence_length": w["sequence_length"],
                    "doc_token_indices": w["doc_token_indices"],
                    "token_char_starts": [off[0] for off in w["offsets"]],
                    "token_char_ends": [off[1] for off in w["offsets"]],
                    "input_ids": w["input_ids"],
                    "attention_mask": w["attention_mask"],
                }
            )
    tokenize_seconds = round(time.perf_counter() - t_tok0, 3)

    # 4. Single CPU FP32 neural pass over length-sorted windows
    all_windows.sort(key=lambda w: int(w["sequence_length"]), reverse=True)
    total_batches = (len(all_windows) + batch_size - 1) // batch_size
    per_doc_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    t_inf0 = time.perf_counter()
    completed_docs: set[str] = set()
    with torch.inference_mode():
        for b_idx in range(total_batches):
            chunk = all_windows[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = _collate_raw_windows(chunk, pad_id=0)
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Non-finite logits encountered during independent test inference.")
            probs = torch.softmax(logits, dim=-1)
            pred_ids = logits.argmax(dim=-1)
            pred_probs = probs.gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
            o_probs = probs[:, :, 0]

            for row_i, meta in enumerate(batch["metadata"]):
                sl = int(meta["sequence_length"])
                did = str(meta["document_id"])
                per_doc_windows[did].append(
                    {
                        "window_index": meta["window_index"],
                        "num_windows": meta["num_windows"],
                        "content_start_token": meta["content_start_token"],
                        "content_end_token": meta["content_end_token"],
                        "doc_token_indices": meta["doc_token_indices"][:sl],
                        "token_char_starts": meta["token_char_starts"][:sl],
                        "token_char_ends": meta["token_char_ends"][:sl],
                        "pred_label_ids": pred_ids[row_i, :sl].tolist(),
                        "pred_probs": pred_probs[row_i, :sl].tolist(),
                        "o_probs": o_probs[row_i, :sl].tolist(),
                    }
                )
                if len(per_doc_windows[did]) == doc_num_wins[did]:
                    completed_docs.add(did)

            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches:
                print(
                    f"Independent test progress: batch {b_idx + 1}/{total_batches}, "
                    f"docs={len(completed_docs)}/{len(docs)} ({time.perf_counter() - t_inf0:.1f}s)",
                    flush=True,
                )

    neural_seconds = round(time.perf_counter() - t_inf0, 3)
    rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    # 5. Reuse exact same neural predictions for Original vs. Frozen Hybrid comparison
    neural_records_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hybrid_records_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    indian_subtype_docs: list[dict[str, Any]] = []
    agg_bio = {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0}
    agg_tags: Counter[str] = Counter()

    t_hyb0 = time.perf_counter()
    for d in docs:
        did = d["document_id"]
        spl = d["split"]
        n_wins = per_doc_windows[did]
        n_spans, bio_st = _recompute_win_tokens_with_confidence(n_wins)
        for sp in n_spans:
            sp["detection_method"] = "neural_distilbert"
            sp["confidence"] = sp.get("mean_conf", 1.0)
        agg_bio["total_tokens"] += bio_st["total_tokens"]
        agg_bio["total_non_o_tokens"] += bio_st["total_non_o_tokens"]
        agg_bio["raw_invalid_bio_transitions"] += bio_st["raw_invalid_bio_transitions"]
        agg_tags.update(bio_st.get("tag_counts", {}))

        hyb_out = predict_pii_hybrid(
            d["text"],
            precomputed_neural_spans=n_spans,
            config=FROZEN_HYBRID_CONFIG,
        )
        base_doc = {
            "document_id": did,
            "source_key": d["source_key"],
            "is_negative": d["is_negative"],
            "num_windows": int(n_wins[0]["num_windows"]),
            "canonical_spans": d["canonical_spans"],
            "unsupported_spans": d["unsupported_spans"],
            "missing_categories": d["missing_categories"],
        }
        neural_records_by_split[spl].append({**base_doc, "predicted_spans": n_spans})
        hybrid_records_by_split[spl].append({**base_doc, "predicted_spans": hyb_out["entities"]})
        if spl == "test_indian_stress":
            indian_subtype_docs.append(
                {
                    "unsupported_spans": d["unsupported_spans"],
                    "neural_spans": n_spans,
                    "hybrid_spans": hyb_out["entities"],
                    "supplemental_upi_spans": hyb_out["supplemental_entities"],
                }
            )
    hybrid_seconds = round(time.perf_counter() - t_hyb0, 3)

    agg_bio["tag_counts"] = dict(agg_tags)
    all_neural_recs = [r for spl in TEST_PARTITIONS for r in neural_records_by_split[spl]]
    all_hybrid_recs = [r for spl in TEST_PARTITIONS for r in hybrid_records_by_split[spl]]

    neural_all = evaluate_corpus_predictions(all_neural_recs, bio_diagnostics=agg_bio)
    hybrid_all = evaluate_corpus_predictions(all_hybrid_recs)
    neural_by_part = {spl: evaluate_corpus_predictions(neural_records_by_split[spl]) for spl in TEST_PARTITIONS}
    hybrid_by_part = {spl: evaluate_corpus_predictions(hybrid_records_by_split[spl]) for spl in TEST_PARTITIONS}

    indian_subtypes = evaluate_indian_subtype_spans(indian_subtype_docs)
    acceptance = evaluate_acceptance_criteria(
        neural_by_partition=neural_by_part,
        hybrid_by_partition=hybrid_by_part,
        neural_all=neural_all,
        hybrid_all=hybrid_all,
        indian_subtypes=indian_subtypes,
    )

    partition_window_counts = {
        spl: sum(r["num_windows"] for r in neural_records_by_split[spl]) for spl in TEST_PARTITIONS
    }
    report = {
        "verification": {
            "weights_sha256": actual_weights_sha,
            "train_parquet_sha256": actual_train_sha,
            "validation_parquet_sha256": actual_val_sha,
            "frozen_test_manifest_sha256": actual_frozen_sha,
            "stage1_active_model": stage1_active["active_model_version"],
            "frozen_hybrid_config": asdict(FROZEN_HYBRID_CONFIG),
            "total_test_documents": len(docs),
            "total_test_windows": len(all_windows),
            "partition_doc_counts": actual_counts,
            "partition_window_counts": partition_window_counts,
        },
        "performance": {
            "cpu_threads": loaded["metadata"]["cpu_threads"],
            "batch_size": batch_size,
            "tokenize_seconds": tokenize_seconds,
            "neural_inference_seconds": neural_seconds,
            "neural_avg_ms_per_doc": round((neural_seconds * 1000.0) / len(docs), 3),
            "hybrid_overhead_seconds": hybrid_seconds,
            "hybrid_overhead_ms_per_doc": round((hybrid_seconds * 1000.0) / len(docs), 4),
            "rss_start_mb": rss_start_mb,
            "rss_peak_mb": rss_peak_mb,
        },
        "overall": {
            "original_distilbert": neural_all["overall"],
            "hybrid_default": hybrid_all["overall"],
        },
        "by_partition": {
            spl: {
                "documents": actual_counts[spl],
                "windows": partition_window_counts[spl],
                "original_distilbert": neural_by_part[spl]["overall"],
                "hybrid_default": hybrid_by_part[spl]["overall"],
            }
            for spl in TEST_PARTITIONS
        },
        "indian_pii_subtype_evaluation": {
            "partition": "test_indian_stress",
            "documents": actual_counts["test_indian_stress"],
            "results": indian_subtypes,
        },
        "acceptance_decision": acceptance,
    }
    assert_privacy_safe_payload(report, "phase253_independent_test_evaluation")

    out_path = output_report_path or (root_data / "reports/phase253_independent_test_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
