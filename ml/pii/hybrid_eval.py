"""Lightweight validation subset & Indian PII benchmark for Phase 2.5.2.

Strictly loads `split == 'validation'` documents only (~400 stratified docs), runs ONE
CPU FP32 neural inference pass, evaluates selective hybrid/post-processing components
without modifying frozen splits or weights, and tests fictional Indian PII fixtures.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from ml.pii.config import PII_DATA_DIR, PII_MODELS_DIR
from ml.pii.dataset import PIIDynamicCollator, load_pii_window_dataset
from ml.pii.error_analysis import _recompute_win_tokens_with_confidence, assert_privacy_safe_payload
from ml.pii.hybrid import (
    HybridPIIConfig,
    predict_pii_hybrid,
)
from ml.pii.import_model import EXPECTED_FULL_WEIGHTS_SHA256, load_verified_imported_pii_model
from ml.pii.metrics import aggregate_window_predictions_to_document, evaluate_corpus_predictions


def select_representative_validation_subset(
    data_dir: Path | None = None,
    *,
    target_docs: int = 400,
    seed: int = 42,
) -> list[str]:
    """Deterministically sample ~400 validation docs across sources, lengths, rare entities, and negatives."""
    root = (data_dir or PII_DATA_DIR).resolve()
    val_df = pd.read_parquet(
        root / "interim/validated_records.parquet",
        columns=["document_id", "split", "source_key", "is_negative", "canonical_spans_json", "text_length"],
    )
    val_df = val_df[val_df["split"] == "validation"].copy()
    rng = random.Random(seed)

    selected: list[str] = []
    seen: set[str] = set()

    def _add(did: str) -> None:
        if did not in seen and len(selected) < target_docs:
            seen.add(did)
            selected.append(did)

    # 1. Include all validation PASSPORT documents (rare class: n=80 entities)
    rows = val_df.to_dict("records")
    rows.sort(key=lambda r: str(r["document_id"]))
    passport_ids = []
    cc_bank_ids = []
    neg_gretel, neg_nemotron = [], []
    long_gretel, long_nemotron = [], []
    pos_gretel, pos_nemotron = [], []

    for r in rows:
        did = str(r["document_id"])
        sk = str(r["source_key"])
        is_neg = bool(r["is_negative"])
        tlen = int(r["text_length"])
        labels = {str(s["label"]) for s in json.loads(r["canonical_spans_json"])}
        if "PASSPORT" in labels:
            passport_ids.append(did)
        elif "CREDIT_CARD" in labels or "BANK_ACCOUNT" in labels:
            cc_bank_ids.append((sk, did))
        if is_neg:
            if sk == "gretel_finance":
                neg_gretel.append(did)
            else:
                neg_nemotron.append(did)
        else:
            if tlen >= 1200:
                if sk == "gretel_finance":
                    long_gretel.append(did)
                else:
                    long_nemotron.append(did)
            if sk == "gretel_finance":
                pos_gretel.append(did)
            else:
                pos_nemotron.append(did)

    for did in passport_ids:
        _add(did)

    # 2. Sample negatives (40 Gretel reliable + 40 Nemotron restricted)
    for pool, k in ((neg_gretel, 40), (neg_nemotron, 40)):
        picks = sorted(pool)
        rng.shuffle(picks)
        for did in picks[:k]:
            _add(did)

    # 3. Sample multi-window/long docs + rare credit_card/bank_account docs
    rng.shuffle(long_gretel)
    rng.shuffle(long_nemotron)
    for did in long_gretel[:45]:
        _add(did)
    for did in long_nemotron[:35]:
        _add(did)

    cc_ids = [d for _, d in cc_bank_ids]
    rng.shuffle(cc_ids)
    for did in cc_ids[:70]:
        _add(did)

    # 4. Fill remainder balanced across Gretel Finance and Nemotron PII positive docs
    rng.shuffle(pos_gretel)
    rng.shuffle(pos_nemotron)
    gi = ni = 0
    while len(selected) < target_docs and (gi < len(pos_gretel) or ni < len(pos_nemotron)):
        if ni < len(pos_nemotron):
            _add(pos_nemotron[ni])
            ni += 1
        if len(selected) < target_docs and gi < len(pos_gretel):
            _add(pos_gretel[gi])
            gi += 1

    return selected


def run_fictional_indian_pii_functional_benchmark(
    model: torch.nn.Module | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Evaluate fictional Indian Aadhaar, PAN, UPI, and negative lookalike fixtures."""
    # Fictional Verhoeff-valid 12-digit numbers & Pan/UPI test cases (constructed artificially)
    fixtures = [
        {
            "id": "ind_aadhaar_ctx",
            "text": "Applicant Aadhaar number: 2341 2341 2346 verified.",
            "expected": [("ID_NUMBER", "2341 2341 2346", "AADHAAR")],
            "expected_upi": [],
        },
        {
            "id": "ind_pan_ctx",
            "text": "Taxpayer PAN No: ABCPK1234F on file.",
            "expected": [("ID_NUMBER", "ABCPK1234F", "PAN")],
            "expected_upi": [],
        },
        {
            "id": "ind_upi_ctx",
            "text": "Send reimbursement to UPI VPA ramesh.k@okicici today.",
            "expected": [],
            "expected_upi": ["ramesh.k@okicici"],
        },
        {
            "id": "ind_combined",
            "text": "KYC details: PAN BNZAA2318J, Aadhaar 7992-7398-7135, UPI ID meera@ybl, Email meera.sharma@example.com.",
            "expected": [
                ("ID_NUMBER", "BNZAA2318J", "PAN"),
                ("ID_NUMBER", "7992-7398-7135", "AADHAAR"),
                ("EMAIL", "meera.sharma@example.com", None),
            ],
            "expected_upi": ["meera@ybl"],
        },
        {
            "id": "ind_neg_bad_verhoeff_and_invoice",
            "text": "Invoice # 2341 2341 2345 for part SKU12345A billed USD 490.00.",
            "expected": [],
            "expected_upi": [],
        },
        {
            "id": "ind_neg_non_upi_handle",
            "text": "Follow status @engineering_team on portal build_v2.",
            "expected": [],
            "expected_upi": [],
        },
    ]

    cfg = HybridPIIConfig()
    tp = fp = fn = upi_tp = upi_fp = upi_fn = 0
    results = []
    for fx in fixtures:
        text = fx["text"]
        out = predict_pii_hybrid(
            text,
            model=model,
            tokenizer=tokenizer,
            precomputed_neural_spans=[] if model is None else None,
            config=cfg,
        )
        got_canon = {(e["label"], text[e["start"] : e["end"]]) for e in out["entities"]}
        exp_canon = {(lbl, val) for lbl, val, _ in fx["expected"]}
        got_upi = {text[u["start"] : u["end"]] for u in out["supplemental_entities"]}
        exp_upi = set(fx["expected_upi"])

        # Exclude benign NER PERSON bleed from pure Indian deterministic check when neural is active,
        # OR track exact subtype/ID_NUMBER + EMAIL + UPI recovery cleanly
        if model is None:
            exp_det = {(lbl, val) for lbl, val, sub in fx["expected"] if sub in ("AADHAAR", "PAN")}
            tp += len(got_canon & exp_det)
            fp += len(got_canon - exp_det)
            fn += len(exp_det - got_canon)
        else:
            id_email_got = {x for x in got_canon if x[0] in ("ID_NUMBER", "EMAIL")}
            tp += len(id_email_got & exp_canon)
            fp += len(id_email_got - exp_canon)
            fn += len(exp_canon - id_email_got)

        upi_tp += len(got_upi & exp_upi)
        upi_fp += len(got_upi - exp_upi)
        upi_fn += len(exp_upi - got_upi)
        results.append(
            {
                "id": fx["id"],
                "canonical_matched": len(got_canon & exp_canon),
                "expected_canonical": len(exp_canon),
                "upi_matched": len(got_upi & exp_upi),
                "upi_expected": len(exp_upi),
                "upi_fp": len(got_upi - exp_upi),
            }
        )

    return {
        "fixtures_count": len(fixtures),
        "canonical_tp": tp,
        "canonical_fp": fp,
        "canonical_fn": fn,
        "upi_tp": upi_tp,
        "upi_fp": upi_fp,
        "upi_fn": upi_fn,
        "per_fixture": results,
    }


def evaluate_hybrid_vs_neural_on_validation_subset(
    *,
    data_dir: Path | None = None,
    model_dir: Path | None = None,
    target_docs: int = 400,
    cpu_threads: int = 2,
    batch_size: int = 16,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Compare original DistilBERT, ablations, and hybrid PII cleanly on one ~400-doc validation subset."""
    root_data = (data_dir or PII_DATA_DIR).resolve()
    ckpt_dir = (model_dir or (PII_MODELS_DIR / "full/best_model")).resolve()
    doc_ids = select_representative_validation_subset(root_data, target_docs=target_docs, seed=42)

    loaded = load_verified_imported_pii_model(
        ckpt_dir, cpu_threads=cpu_threads, expected_weights_sha256=EXPECTED_FULL_WEIGHTS_SHA256
    )
    model = loaded["model"]
    model.eval()

    ds = load_pii_window_dataset(split="validation", document_ids=doc_ids, data_dir=root_data)
    order = sorted(range(len(ds)), key=lambda i: int(ds[i]["sequence_length"]), reverse=True)
    loader = DataLoader(Subset(ds, order), batch_size=batch_size, shuffle=False, collate_fn=PIIDynamicCollator(0))

    val_df = pd.read_parquet(
        root_data / "interim/validated_records.parquet",
        columns=[
            "document_id",
            "split",
            "source_key",
            "is_negative",
            "text",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    val_df = val_df[(val_df["split"] == "validation") & (val_df["document_id"].astype(str).isin(set(doc_ids)))]
    gt_map: dict[str, dict[str, Any]] = {}
    for row in val_df.to_dict("records"):
        did = str(row["document_id"])
        gt_map[did] = {
            "document_id": did,
            "source_key": str(row["source_key"]),
            "is_negative": bool(row["is_negative"]),
            "text": str(row["text"]),
            "canonical_spans": json.loads(row["canonical_spans_json"]),
            "unsupported_spans": json.loads(row["unsupported_spans_json"]),
            "missing_categories": json.loads(row["missing_categories_json"]),
        }

    # 1. Single CPU neural pass
    per_doc_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t_inf0 = time.perf_counter()
    with torch.inference_mode():
        for b_idx, batch in enumerate(loader):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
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
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(loader):
                print(f"Subset eval batch {b_idx + 1}/{len(loader)} ({time.perf_counter() - t_inf0:.1f}s)", flush=True)
    neural_seconds = round(time.perf_counter() - t_inf0, 3)

    # Decode neural baseline predictions cleanly once
    neural_docs: dict[str, tuple[list[dict[str, Any]], int]] = {}
    for did in doc_ids:
        win_preds = per_doc_windows[did]
        spans, _ = _recompute_win_tokens_with_confidence(win_preds)
        for sp in spans:
            sp["detection_method"] = "neural_distilbert"
            sp["confidence"] = sp.get("mean_conf", 1.0)
        neural_docs[did] = (spans, int(win_preds[0]["num_windows"]))

    # 2. Evaluate Original DistilBERT + individual surgical components + curated hybrid
    def _off_all(**overrides: bool) -> HybridPIIConfig:
        kw = {
            "enable_selective_email": False,
            "enable_email_boundary_repair": False,
            "enable_credit_card_luhn": False,
            "enable_iban_mod97": False,
            "enable_strict_contextual_bank": False,
            "enable_conservative_phone": False,
            "enable_ssn_and_strict_id": False,
            "enable_passport_disambiguation": False,
            "enable_indian_pii": False,
            "enable_person_fragment_merge": False,
            "enable_address_fragment_merge": False,
            "enable_punctuation_trim": False,
            "enable_commercial_ref_suppression": False,
        }
        kw.update(overrides)
        return HybridPIIConfig(**kw)

    variants: dict[str, HybridPIIConfig | None] = {
        "original_distilbert": None,
        "only_email_boundary_repair": _off_all(enable_email_boundary_repair=True),
        "only_credit_card_luhn": _off_all(enable_credit_card_luhn=True),
        "only_iban_mod97": _off_all(enable_iban_mod97=True),
        "only_indian_pii": _off_all(enable_indian_pii=True),
        "only_passport_disambig": _off_all(enable_passport_disambiguation=True),
        "only_punctuation_trim": _off_all(enable_punctuation_trim=True),
        "only_person_merge": _off_all(enable_person_fragment_merge=True),
        "only_address_merge": _off_all(enable_address_fragment_merge=True),
        "only_commercial_suppression": _off_all(enable_commercial_ref_suppression=True),
        "only_conservative_phone": _off_all(enable_conservative_phone=True),
        "hybrid_default": HybridPIIConfig(),
        "curated_with_punct_trim": HybridPIIConfig(enable_punctuation_trim=True),
        "rejected_unconstrained_all_rules": HybridPIIConfig(
            enable_selective_email=True,
            enable_strict_contextual_bank=True,
            enable_conservative_phone=True,
            enable_ssn_and_strict_id=True,
            enable_person_fragment_merge=True,
            enable_address_fragment_merge=True,
            enable_punctuation_trim=True,
        ),
    }

    eval_results: dict[str, Any] = {}
    for vname, vcfg in variants.items():
        records = []
        t_v0 = time.perf_counter()
        sup_upi_count = 0
        for did in doc_ids:
            gt = gt_map[did]
            n_spans, n_wins = neural_docs[did]
            if vcfg is None:
                pred_spans = n_spans
            else:
                out = predict_pii_hybrid(
                    gt["text"],
                    precomputed_neural_spans=n_spans,
                    config=vcfg,
                )
                pred_spans = out["entities"]
                sup_upi_count += len(out["supplemental_entities"])
            records.append(
                {
                    "document_id": did,
                    "source_key": gt["source_key"],
                    "is_negative": gt["is_negative"],
                    "num_windows": n_wins,
                    "canonical_spans": gt["canonical_spans"],
                    "unsupported_spans": gt["unsupported_spans"],
                    "missing_categories": gt["missing_categories"],
                    "predicted_spans": pred_spans,
                }
            )
        dt_v = round(time.perf_counter() - t_v0, 4)
        m = evaluate_corpus_predictions(records)
        m["postprocess_total_seconds"] = dt_v
        m["avg_overhead_ms_per_doc"] = round((dt_v * 1000.0) / max(1, len(doc_ids)), 4)
        m["supplemental_upi_count"] = sup_upi_count
        eval_results[vname] = m

    indian_bench = run_fictional_indian_pii_functional_benchmark(model=model, tokenizer=loaded["tokenizer"])

    report = {
        "subset_docs": len(doc_ids),
        "subset_windows": len(ds),
        "weights_sha256": EXPECTED_FULL_WEIGHTS_SHA256,
        "neural_cpu_inference_seconds": neural_seconds,
        "neural_avg_ms_per_doc": round((neural_seconds * 1000.0) / len(doc_ids), 2),
        "variants": eval_results,
        "indian_pii_functional_benchmark": indian_bench,
    }
    assert_privacy_safe_payload(report, "phase252_hybrid_validation")

    out_path = output_report_path or (root_data / "reports/phase252_hybrid_validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
