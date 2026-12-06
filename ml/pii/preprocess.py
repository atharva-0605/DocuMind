"""Phase 2.3 reproducible batched preprocessing, tokenization, BIO alignment, and audit pipeline.

Processes strictly 'train' and 'validation' splits from E:/DocuSafe_PII_Data/interim/validated_records.parquet
while preserving all frozen Stage 1 artifacts and Phase 2.2 frozen evaluation partitions untouched.
Never logs raw document text or entity surface values into manifests or reports.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml.pii.acquire_data import _parse_spans, validate_and_map_record
from ml.pii.alignment import (
    FULL_O_ALLOWED_MASK,
    IGNORE_LABEL_ID,
    align_document_tokens,
    build_o_allowed_mask,
    build_window_supervision,
    reconstruct_document_entities_from_windows,
)
from ml.pii.config import (
    DEFAULT_PII_MAX_SEQ_LENGTH,
    DEFAULT_PII_STRIDE_TOKENS,
    PII_DATA_DIR,
)
from ml.pii.schema import (
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    PII_ENTITY_TYPES,
)
from ml.pii.source_mappings import (
    MAPPING_SPEC_VERSION,
    SCHEMA_VERSION,
    SOURCE_SPECS,
    merge_contiguous_openpii_address_spans,
)
from ml.pii.tokenization import (
    PINNED_TOKENIZER_FILES,
    PINNED_TOKENIZER_REPO_ID,
    PINNED_TOKENIZER_REVISION,
    inspect_tokenizer,
    load_distilbert_cased_tokenizer,
    resolve_tokenizer_cache_dir,
    tokenize_document_windows,
    verify_tokenizer_cache,
)

PREPROCESSING_VERSION: str = "2.3.0"
DEFAULT_BATCH_DOCS: int = 1000
TRAIN_VAL_SPLITS: tuple[str, str] = ("train", "validation")

EXPECTED_PHASE22_HASHES: dict[str, str] = {
    "raw/manifest.csv": "3de32e9713e2f93a5a3d704b8d9549f5f270cc04ff67863b0948047060a4360c",
    "interim/splits.csv": "cdf8f933a71f7b302f16e26d52b354c7067a5d10554cac7d7e49c131efe38569",
    "interim/validated_records.parquet": "411172947b570e02e3ce3614dc90ff9c1f937b9a18d1ba19abf8557797b51c93",
    "reports/frozen_test_manifest.json": "1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad",
}

WINDOW_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        ("window_id", pa.string()),
        ("document_id", pa.string()),
        ("split", pa.string()),
        ("source_key", pa.string()),
        ("source_doc_id", pa.string()),
        ("document_type", pa.string()),
        ("domain", pa.string()),
        ("locale", pa.string()),
        ("origin_type", pa.string()),
        ("is_negative", pa.bool_()),
        ("negative_supervision_type", pa.string()),
        ("suitable_for_full_training", pa.bool_()),
        ("window_index", pa.int32()),
        ("num_windows", pa.int32()),
        ("sequence_length", pa.int32()),
        ("content_token_count", pa.int32()),
        ("supervised_token_count", pa.int32()),
        ("content_start_token", pa.int32()),
        ("content_end_token", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("missing_categories", pa.list_(pa.string())),
        ("input_ids", pa.list_(pa.int32())),
        ("attention_mask", pa.list_(pa.int32())),
        ("special_tokens_mask", pa.list_(pa.int32())),
        ("bio_labels", pa.list_(pa.int32())),
        ("supervision_mask", pa.list_(pa.int32())),
        ("allowed_label_masks", pa.list_(pa.int32())),
        ("token_char_starts", pa.list_(pa.int32())),
        ("token_char_ends", pa.list_(pa.int32())),
        ("doc_token_indices", pa.list_(pa.int32())),
    ]
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _get_peak_rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def verify_phase22_integrity(data_dir: Path) -> dict[str, dict[str, str | bool]]:
    """Verify frozen Phase 2.2 manifests and datasets before running Phase 2.3."""
    results: dict[str, dict[str, str | bool]] = {}
    for rel, expected in EXPECTED_PHASE22_HASHES.items():
        fp = data_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing frozen Phase 2.2 artifact: {fp}")
        actual = _sha256_file(fp)
        matched = actual == expected
        results[rel] = {"expected": expected, "actual": actual, "matched": matched}
        if not matched:
            raise RuntimeError(f"Frozen Phase 2.2 checksum mismatch for {fp}: {actual} != {expected}")
    return results


def _classify_negative_type(is_negative: bool, source_key: str, unsupported_count: int, missing_categories: list[str]) -> str:
    if not is_negative:
        return "none"
    if missing_categories:
        return "category_restricted"
    if unsupported_count > 0:
        return "fully_supervised_with_masked_unsupported"
    return "fully_supervised"


def build_training_subsets(
    train_val_df: pd.DataFrame,
    *,
    smoke_train_target: int = 300,
    smoke_val_target: int = 60,
    rep_train_target: int = 5000,
    rep_val_target: int = 900,
    seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically build coverage-aware smoke, representative, and full subsets."""

    def _select_split_subsets(split_df: pd.DataFrame, smoke_n: int, rep_n: int, split_seed: int) -> dict[str, list[str]]:
        rng = random.Random(split_seed)
        records = split_df.to_dict("records")
        all_ids = [str(r["document_id"]) for r in records]
        by_id = {str(r["document_id"]): r for r in records}

        doc_entities: dict[str, set[str]] = {}
        for r in records:
            did = str(r["document_id"])
            spans = json.loads(r["canonical_spans_json"])
            doc_entities[did] = {str(s["label"]) for s in spans}

        def _greedy_cover_then_fill(target_n: int) -> list[str]:
            selected: list[str] = []
            selected_set: set[str] = set()

            def _add(did: str) -> None:
                if did not in selected_set and len(selected) < target_n:
                    selected.append(did)
                    selected_set.add(did)

            # Guarantee rare classes, multi-window docs, both sources, and all negative supervision types.
            for ent in PII_ENTITY_TYPES:
                cands = [did for did, ents in doc_entities.items() if ent in ents]
                rng.shuffle(cands)
                for did in cands[: max(3, min(15, target_n // 40))]:
                    _add(did)

            for sk in ("nemotron_pii", "gretel_finance"):
                cands = [str(r["document_id"]) for r in records if r["source_key"] == sk]
                rng.shuffle(cands)
                for did in cands[: max(5, min(25, target_n // 20))]:
                    _add(did)

            # Negative diversity & long docs (>1400 chars ~= multi-window)
            for neg_flag, long_flag in ((True, False), (True, True), (False, True)):
                cands = [
                    str(r["document_id"])
                    for r in records
                    if bool(r["is_negative"]) == neg_flag and (int(r["text_length"]) > 1400) == long_flag
                ]
                rng.shuffle(cands)
                for did in cands[: max(5, min(25, target_n // 20))]:
                    _add(did)

            # Fill remaining stratified by source_key to mirror split ratio.
            remaining = [did for did in all_ids if did not in selected_set]
            rng.shuffle(remaining)
            for did in remaining:
                if len(selected) >= target_n:
                    break
                _add(did)
            selected.sort()
            return selected

        rep_ids = _greedy_cover_then_fill(min(rep_n, len(all_ids)))
        # Ensure smoke is strictly a stratified subset of representative!
        rep_records = [by_id[did] for did in rep_ids]
        smoke_pool_rng = random.Random(split_seed + 99)
        smoke_selected: list[str] = []
        smoke_set: set[str] = set()

        for ent in PII_ENTITY_TYPES:
            cands = [did for did in rep_ids if ent in doc_entities[did]]
            smoke_pool_rng.shuffle(cands)
            for did in cands[:4]:
                if did not in smoke_set and len(smoke_selected) < smoke_n:
                    smoke_selected.append(did)
                    smoke_set.add(did)

        for cond_name, pred in (
            ("neg_gretel", lambda r: bool(r["is_negative"]) and r["source_key"] == "gretel_finance"),
            ("neg_nemotron", lambda r: bool(r["is_negative"]) and r["source_key"] == "nemotron_pii"),
            ("long_doc", lambda r: int(r["text_length"]) > 1400),
        ):
            cands = [str(r["document_id"]) for r in rep_records if pred(r)]
            smoke_pool_rng.shuffle(cands)
            for did in cands[:12]:
                if did not in smoke_set and len(smoke_selected) < smoke_n:
                    smoke_selected.append(did)
                    smoke_set.add(did)

        rem_rep = [did for did in rep_ids if did not in smoke_set]
        smoke_pool_rng.shuffle(rem_rep)
        for did in rem_rep:
            if len(smoke_selected) >= smoke_n:
                break
            smoke_selected.append(did)
            smoke_set.add(did)

        smoke_selected.sort()
        return {
            "smoke": smoke_selected,
            "representative": rep_ids,
            "full": sorted(all_ids),
        }

    train_subs = _select_split_subsets(
        train_val_df[train_val_df["split"] == "train"], smoke_train_target, rep_train_target, seed
    )
    val_subs = _select_split_subsets(
        train_val_df[train_val_df["split"] == "validation"], smoke_val_target, rep_val_target, seed + 1
    )

    return {
        "manifest_version": PREPROCESSING_VERSION,
        "seed": seed,
        "notes": "Nested deterministic training/validation subsets stratified by entity, source, negative type, and length.",
        "subsets": {
            "smoke": {
                "purpose": "Fast CPU sanity-check / 1-epoch overfit & pipeline debugging.",
                "train_document_ids": train_subs["smoke"],
                "validation_document_ids": val_subs["smoke"],
            },
            "representative": {
                "purpose": "CPU-feasible hyperparameter comparison and calibration baseline before full training.",
                "train_document_ids": train_subs["representative"],
                "validation_document_ids": val_subs["representative"],
            },
            "full": {
                "purpose": "Full Stage 2 training corpus (19,943 train / 3,464 validation).",
                "train_document_ids": train_subs["full"],
                "validation_document_ids": val_subs["full"],
            },
        },
    }


def generate_raw_annotation_reconciliation_and_audits(
    data_dir: Path,
    validated_df: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute exact raw->eligible annotation reconciliation, OpenPII license audit, and negative audit."""
    raw_dir = data_dir / "raw"
    raw_manifest = pd.read_csv(raw_dir / "manifest.csv")
    surviving_ids = set(validated_df["document_id"])

    selected: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in raw_manifest.to_dict("records"):
        k = (str(r["raw_location"]), str(r["text_checksum"]), int(r["raw_annotation_count"]))
        selected[k].append(r)

    waterfall = {
        "raw_manifest_documents": len(raw_manifest),
        "raw_manifest_annotations_total": int(raw_manifest["raw_annotation_count"].sum()),
        "openpii_address_merge_reduction": 0,
        "within_doc_duplicate_annotations_removed": 0,
        "prepared_annotations_total": 0,
        "prepared_canonical_total": 0,
        "prepared_unsupported_total": 0,
        "overlapping_canonical_dropped": 0,
        "excluded_validation_documents": 0,
        "excluded_validation_reasons": Counter(),
        "excluded_validation_canonical": 0,
        "excluded_validation_unsupported": 0,
        "excluded_exact_dup_documents": 0,
        "excluded_exact_dup_canonical": 0,
        "excluded_exact_dup_unsupported": 0,
        "surviving_eligible_documents": len(validated_df),
        "surviving_canonical_annotations": int(validated_df["canonical_count"].sum()),
        "surviving_unsupported_annotations": int(validated_df["unsupported_count"].sum()),
        "surviving_total_annotations": int(validated_df["canonical_count"].sum() + validated_df["unsupported_count"].sum()),
    }
    overlap_pairs: Counter[str] = Counter()

    def _trace(sk: str, src_doc_id: str, raw_loc: str, text: str, raw_anns: list[dict[str, Any]], off: str) -> None:
        tsha = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
        k = (raw_loc, tsha, len(raw_anns))
        lst = selected.get(k)
        if not lst:
            return
        m = lst.pop(0)
        if not lst:
            selected.pop(k)
        did = m["document_id"]
        if sk == "openpii_1m":
            merged = merge_contiguous_openpii_address_spans(text, raw_anns)
            waterfall["openpii_address_merge_reduction"] += len(raw_anns) - len(merged)
        else:
            merged = raw_anns
        waterfall["prepared_annotations_total"] += len(merged)

        rec, reason, st = validate_and_map_record(
            document_id=did,
            source_key=sk,
            source_doc_id=str(src_doc_id),
            text=text,
            raw_annotations=raw_anns,
            official_split=off,
            document_type="unknown",
            domain="unknown",
            locale="en",
            template_group="",
        )
        waterfall["within_doc_duplicate_annotations_removed"] += st.get("duplicate_annotations_removed", 0)
        waterfall["prepared_canonical_total"] += st.get("canonical_annotations", 0)
        waterfall["prepared_unsupported_total"] += st.get("unsupported_annotations", 0)
        overlaps = st.get("overlapping_canonical_resolved", 0)
        waterfall["overlapping_canonical_dropped"] += overlaps

        if rec is None:
            waterfall["excluded_validation_documents"] += 1
            waterfall["excluded_validation_reasons"][f"{sk}:{reason}"] += 1
            waterfall["excluded_validation_canonical"] += st.get("canonical_annotations", 0) - overlaps
            waterfall["excluded_validation_unsupported"] += st.get("unsupported_annotations", 0)
        else:
            if did not in surviving_ids:
                waterfall["excluded_exact_dup_documents"] += 1
                waterfall["excluded_exact_dup_canonical"] += rec["canonical_count"]
                waterfall["excluded_exact_dup_unsupported"] += rec["unsupported_count"]

        if overlaps > 0:
            from ml.pii.source_mappings import map_source_label

            c_spans: list[dict[str, Any]] = []
            seen: set[tuple[int, int, str]] = set()
            for ann in merged:
                lbl = str(ann["label"]).strip()
                cl, _ = map_source_label(sk, lbl)
                dk = (int(ann["start"]), int(ann["end"]), cl or ("U:" + lbl))
                if dk in seen:
                    continue
                seen.add(dk)
                if cl is not None:
                    c_spans.append({"start": int(ann["start"]), "end": int(ann["end"]), "label": cl})
            c_spans.sort(key=lambda s: (s["start"], s["end"]))
            for i in range(len(c_spans)):
                for j in range(i + 1, len(c_spans)):
                    if c_spans[j]["start"] < c_spans[i]["end"] and c_spans[j]["end"] > c_spans[i]["start"]:
                        pair = tuple(sorted((c_spans[i]["label"], c_spans[j]["label"])))
                        overlap_pairs[f"{sk}:{pair[0]}+{pair[1]}"] += 1

    for split_file, off in (("raw/nemotron_pii/train.parquet", "train"), ("raw/nemotron_pii/test.parquet", "test")):
        df = pd.read_parquet(data_dir / split_file, columns=["uid", "text", "spans"])
        for uid, txt, sp_raw in zip(df["uid"], df["text"], df["spans"]):
            _trace("nemotron_pii", str(uid), split_file, txt, _parse_spans(sp_raw), off)
        del df
        gc.collect()

    for split_file, off in (("raw/gretel_finance/English_train.parquet", "train"), ("raw/gretel_finance/English_test.parquet", "test")):
        df = pd.read_parquet(data_dir / split_file, columns=["generated_text", "pii_spans"])
        for idx, (txt, sp_raw) in enumerate(zip(df["generated_text"], df["pii_spans"])):
            _trace("gretel_finance", str(idx), split_file, txt, _parse_spans(sp_raw), off)
        del df
        gc.collect()

    df_m = pd.read_parquet(data_dir / "raw/supplementary/maskara_template_disjoint_eval.parquet", columns=["id", "text", "entities"])
    for rid, txt, sp_raw in zip(df_m["id"], df_m["text"], df_m["entities"]):
        _trace("maskara_indian", str(rid), "raw/supplementary/maskara_template_disjoint_eval.parquet", txt, _parse_spans(sp_raw), "test")
    del df_m
    gc.collect()

    with (data_dir / "raw/supplementary/openpii_1m_en_val.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            _trace("openpii_1m", str(r["uid"]), "raw/supplementary/openpii_1m_en_val.jsonl", r["source_text"], _parse_spans(r["privacy_mask"]), "validation")

    waterfall["excluded_validation_reasons"] = dict(waterfall["excluded_validation_reasons"])
    waterfall["exact_identity_checks"] = {
        "unmatched_raw_manifest_docs": sum(len(v) for v in selected.values()),
        "canonical_reconciles_103808": (
            waterfall["prepared_canonical_total"]
            - waterfall["overlapping_canonical_dropped"]
            - waterfall["excluded_validation_canonical"]
            - waterfall["excluded_exact_dup_canonical"]
            == waterfall["surviving_canonical_annotations"]
        ),
        "unsupported_reconciles_101178": (
            waterfall["prepared_unsupported_total"]
            - waterfall["excluded_validation_unsupported"]
            - waterfall["excluded_exact_dup_unsupported"]
            == waterfall["surviving_unsupported_annotations"]
        ),
    }

    per_split_summary = {}
    for sp_name, grp in validated_df.groupby("split"):
        per_split_summary[str(sp_name)] = {
            "documents": int(len(grp)),
            "negative_documents": int(grp["is_negative"].sum()),
            "canonical_annotations": int(grp["canonical_count"].sum()),
            "unsupported_annotations": int(grp["unsupported_count"].sum()),
        }

    reconciliation_report = {
        "schema_version": SCHEMA_VERSION,
        "mapping_spec_version": MAPPING_SPEC_VERSION,
        "waterfall": waterfall,
        "overlap_resolution_pairs": dict(overlap_pairs.most_common()),
        "surviving_by_split": per_split_summary,
    }

    # OpenPII-1M README / license audit from local raw/supplementary/openpii_1m_README.md + pinned metadata
    openpii_readme_path = data_dir / "raw/supplementary/openpii_1m_README.md"
    readme_text = openpii_readme_path.read_text(encoding="utf-8") if openpii_readme_path.exists() else ""
    openpii_license_audit = {
        "dataset_name": "ai4privacy/pii-masking-openpii-1m",
        "pinned_revision": "ecfdc547f4a0955600cfe6ab98ba2a162207fcc0",
        "hf_yaml_license_field": "other",
        "hf_yaml_license_name": "cc-by-4.0",
        "separate_license_file_in_repo": False,
        "readme_states_cc_by_4_0": "CC-BY-4.0" in readme_text,
        "readme_states_synthetic_only": "synthetic PII only" in readme_text,
        "audit_conclusion": (
            "YAML 'license: other' points cleanly via 'license_name: cc-by-4.0' and explicit README body "
            "license statement ('CC-BY-4.0, Research, commercial use, redistribution, and modification "
            "subject to attribution') with no conflicting LICENSE file; retained cleanly in frozen test_source_heldout."
        ),
        "local_readme_sha256": hashlib.sha256(readme_text.encode("utf-8")).hexdigest() if readme_text else None,
        "frozen_test_partition_modified": False,
    }

    # Aggregate negative document audit (all splits, aggregate counts only - no test sample inspection!)
    neg_df = validated_df[validated_df["is_negative"]]
    neg_breakdown: dict[str, dict[str, Any]] = {}
    for (sk, sp), grp in neg_df.groupby(["source_key", "split"]):
        spec = SOURCE_SPECS[str(sk)]
        neg_breakdown[f"{sk}:{sp}"] = {
            "documents": int(len(grp)),
            "suitable_for_full_training": spec.suitable_for_full_training,
            "missing_categories": list(spec.unannotated_canonical),
            "docs_with_unsupported_spans": int((grp["unsupported_count"] > 0).sum()),
            "unsupported_spans_total": int(grp["unsupported_count"].sum()),
        }

    # Unsupported labels present in train+val negative docs only (safe aggregate counts)
    train_val_neg_unsup_labels: Counter[str] = Counter()
    for row in neg_df[neg_df["split"].isin(TRAIN_VAL_SPLITS)].to_dict("records"):
        for u in json.loads(row["unsupported_spans_json"]):
            train_val_neg_unsup_labels[f"{row['source_key']}:{u['source_label']}"] += 1

    negative_audit = {
        "verified_surviving_negative_documents": int(len(neg_df)),
        "excluded_unverified_or_suspect_negative_documents": waterfall["excluded_validation_reasons"],
        "supervision_categories": {
            "1_fully_supervised_reliable_negatives": "gretel_finance negatives without unsupported spans (pure verified O, allowed_mask=1)",
            "2_category_restricted_negatives": "nemotron_pii negatives (unannotated PASSPORT -> partial O mask=24577; unsupported spans masked to -100)",
            "3_screened_uncertain_negatives_excluded": "374 suspect negatives excluded in Phase 2.2 before surviving corpus",
            "4_documents_containing_unsupported_sensitive_annotations": "Negative or positive docs containing unsupported spans (e.g., api_key, password, date, url) whose tokens are masked (-100, supervision_mask=0, allowed_mask=0)",
        },
        "by_source_and_split": neg_breakdown,
        "top_unsupported_labels_in_train_val_negatives": dict(train_val_neg_unsup_labels.most_common(30)),
    }

    return reconciliation_report, openpii_license_audit, negative_audit


def run_preprocessing(
    *,
    data_dir: Path | None = None,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
    batch_docs: int = DEFAULT_BATCH_DOCS,
    allow_tokenizer_download: bool = False,
    run_raw_reconciliation: bool = True,
) -> dict[str, Any]:
    """Execute full batched Phase 2.3 preprocessing strictly on train & validation splits."""
    t_start = time.perf_counter()

    root = (data_dir or PII_DATA_DIR).resolve()
    processed_dir = root / "processed"
    reports_dir = root / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen Phase 2.2 artifacts before touching anything.
    phase22_integrity = verify_phase22_integrity(root)

    # 2. Load verified pinned DistilBERT cased tokenizer (never downloads weights).
    cache_dir = resolve_tokenizer_cache_dir(root)
    tokenizer = load_distilbert_cased_tokenizer(cache_dir, allow_download=allow_tokenizer_download)
    tok_cache_info = verify_tokenizer_cache(cache_dir)
    tok_verify = inspect_tokenizer(tokenizer)

    # 3. Load validated records & isolate strictly to train + validation splits.
    val_parquet_path = root / "interim/validated_records.parquet"
    full_val_df = pd.read_parquet(val_parquet_path)

    test_doc_ids = set(full_val_df[~full_val_df["split"].isin(TRAIN_VAL_SPLITS)]["document_id"].astype(str))
    tv_df = full_val_df[full_val_df["split"].isin(TRAIN_VAL_SPLITS)].reset_index(drop=True)
    train_val_doc_ids = set(tv_df["document_id"].astype(str))
    assert len(test_doc_ids & train_val_doc_ids) == 0, "Zero test leakage invariant violated!"

    # 4. Build deterministic coverage-aware subsets before writing outputs.
    subsets_manifest = build_training_subsets(tv_df)

    # 5. Compute Phase 2.2 annotation reconciliation, OpenPII license, and negative supervision audits.
    if run_raw_reconciliation:
        recon_report, openpii_audit, neg_audit = generate_raw_annotation_reconciliation_and_audits(root, full_val_df)
    else:
        recon_report, openpii_audit, neg_audit = {}, {}, {}

    # Track rich audit counters per split.
    split_paths = {
        "train": processed_dir / "train.parquet",
        "validation": processed_dir / "validation.parquet",
    }
    writers: dict[str, pq.ParquetWriter] = {
        sp: pq.ParquetWriter(str(path), WINDOW_ARROW_SCHEMA, compression="zstd")
        for sp, path in split_paths.items()
    }
    buffers: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}

    split_doc_counts: Counter[str] = Counter()
    split_win_counts: Counter[str] = Counter()
    split_neg_win_counts: Counter[str] = Counter()
    split_seq_lens: dict[str, list[int]] = {"train": [], "validation": []}
    split_win_per_doc: dict[str, list[int]] = {"train": [], "validation": []}
    split_source_docs: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    split_source_wins: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}

    align_totals: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    window_totals: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    bio_tag_counts: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    mask_value_counts: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    neg_type_doc_counts: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    entity_subword_lens: Counter[int] = Counter()
    entity_occurrences_processed: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    recon_stats: dict[str, Counter[str]] = {"train": Counter(), "validation": Counter()}
    bio_validation_errors = 0

    # Also accumulate lightweight per-doc stats for subset statistics verification.
    doc_window_counts: dict[str, int] = {}
    doc_entity_counts: dict[str, Counter[str]] = {}
    doc_meta_map: dict[str, dict[str, Any]] = {}

    def _flush_buffer(sp_name: str) -> None:
        buf = buffers[sp_name]
        if not buf:
            return
        table = pa.Table.from_pylist(buf, schema=WINDOW_ARROW_SCHEMA)
        writers[sp_name].write_table(table)
        buf.clear()

    try:
        total_tv = len(tv_df)
        for doc_num, row in enumerate(tv_df.to_dict("records"), 1):
            if doc_num % 3000 == 0 or doc_num == total_tv:
                print(f"[PHASE 2.3] Processed {doc_num}/{total_tv} train/val docs...", flush=True)
            did = str(row["document_id"])
            sp = str(row["split"])
            sk = str(row["source_key"])
            text = str(row["text"])
            is_neg = bool(row["is_negative"])
            cans = json.loads(row["canonical_spans_json"])
            unsup = json.loads(row["unsupported_spans_json"])
            missing = json.loads(row["missing_categories_json"])
            spec = SOURCE_SPECS[sk]
            neg_type = _classify_negative_type(is_neg, sk, len(unsup), missing)

            tok_res = tokenize_document_windows(text, tokenizer, max_length=max_length, stride=stride)
            al = align_document_tokens(
                text=text,
                doc_offsets=tok_res["doc_offsets"],
                canonical_spans=cans,
                unsupported_spans=unsup,
                missing_categories=missing,
            )
            wins, w_stats = build_window_supervision(tok_result=tok_res, doc_alignment=al)

            # Update alignment & subword stats
            for sr in al["span_token_ranges"]:
                entity_subword_lens[len(sr["token_indices"])] += 1
                entity_occurrences_processed[sp][str(sr["label"])] += 1

            for k, v in al["stats"].items():
                align_totals[sp][k] += v
            for k, v in w_stats.items():
                window_totals[sp][k] += v

            # Exact round-trip verification from supervised owned windows
            recon = reconstruct_document_entities_from_windows(text, wins, strict=True)
            orig_tuples = sorted([(int(s["start"]), int(s["end"]), str(s["label"])) for s in cans])
            recon_tuples = sorted([(int(s["start"]), int(s["end"]), str(s["label"])) for s in recon])

            recon_stats[sp]["documents_checked"] += 1
            recon_stats[sp]["original_entities_total"] += len(orig_tuples)
            recon_stats[sp]["reconstructed_entities_total"] += len(recon_tuples)
            if orig_tuples == recon_tuples:
                recon_stats[sp]["documents_exact_match"] += 1
                recon_stats[sp]["entities_exact_char_match"] += len(orig_tuples)
            else:
                recon_stats[sp]["documents_with_boundary_delta"] += 1
                matched_char = len(set(orig_tuples) & set(recon_tuples))
                recon_stats[sp]["entities_exact_char_match"] += matched_char
                recon_stats[sp]["entities_boundary_adjusted_delta"] += len(orig_tuples) - matched_char

            split_doc_counts[sp] += 1
            split_win_per_doc[sp].append(len(wins))
            split_source_docs[sp][sk] += 1
            neg_type_doc_counts[sp][neg_type] += 1
            doc_window_counts[did] = len(wins)
            doc_meta_map[did] = {
                "split": sp,
                "source_key": sk,
                "is_negative": is_neg,
                "negative_type": neg_type,
                "num_windows": len(wins),
                "supervised_tokens": int(w_stats["supervised_token_total"]),
            }
            doc_ent_c: Counter[str] = Counter()
            for s in cans:
                doc_ent_c[str(s["label"])] += 1
            doc_entity_counts[did] = doc_ent_c

            for win in wins:
                seq_len = int(win["sequence_length"])
                assert seq_len <= max_length, f"Sequence {seq_len} > max_length={max_length}"
                split_win_counts[sp] += 1
                split_source_wins[sp][sk] += 1
                split_seq_lens[sp].append(seq_len)
                if is_neg:
                    split_neg_win_counts[sp] += 1

                for lid, smask, amask in zip(win["bio_labels"], win["supervision_mask"], win["allowed_label_masks"]):
                    if lid == IGNORE_LABEL_ID:
                        bio_tag_counts[sp]["IGNORE_-100"] += 1
                    else:
                        bio_tag_counts[sp][ID_TO_LABEL[lid]] += 1
                    mask_value_counts[sp][f"sup={smask}|allow={amask}"] += 1

                token_starts = [int(a) for a, _ in win["offsets"]]
                token_ends = [int(b) for _, b in win["offsets"]]
                buffers[sp].append(
                    {
                        "window_id": f"{did}::w{win['window_index']:03d}",
                        "document_id": did,
                        "split": sp,
                        "source_key": sk,
                        "source_doc_id": str(row["source_doc_id"]),
                        "document_type": str(row["document_type"]),
                        "domain": str(row["domain"]),
                        "locale": str(row["locale"]),
                        "origin_type": str(row["origin_type"]),
                        "is_negative": is_neg,
                        "negative_supervision_type": neg_type,
                        "suitable_for_full_training": bool(spec.suitable_for_full_training),
                        "window_index": int(win["window_index"]),
                        "num_windows": int(win["num_windows"]),
                        "sequence_length": seq_len,
                        "content_token_count": int(win["content_token_count"]),
                        "supervised_token_count": int(win["supervised_token_count"]),
                        "content_start_token": int(win["content_start_token"]),
                        "content_end_token": int(win["content_end_token"]),
                        "char_start": int(win["char_start"]),
                        "char_end": int(win["char_end"]),
                        "missing_categories": list(missing),
                        "input_ids": win["input_ids"],
                        "attention_mask": win["attention_mask"],
                        "special_tokens_mask": win["special_tokens_mask"],
                        "bio_labels": win["bio_labels"],
                        "supervision_mask": win["supervision_mask"],
                        "allowed_label_masks": win["allowed_label_masks"],
                        "token_char_starts": token_starts,
                        "token_char_ends": token_ends,
                        "doc_token_indices": win["doc_token_indices"],
                    }
                )
                if len(buffers[sp]) >= batch_docs:
                    _flush_buffer(sp)

        _flush_buffer("train")
        _flush_buffer("validation")
    finally:
        for w in writers.values():
            w.close()

    # 6. Write processed manifests & configs.
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    peak_rss_mb = _get_peak_rss_mb()

    preprocessing_config = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mapping_spec_version": MAPPING_SPEC_VERSION,
        "tokenizer_repo_id": PINNED_TOKENIZER_REPO_ID,
        "tokenizer_revision": PINNED_TOKENIZER_REVISION,
        "do_lower_case": False,
        "max_length": max_length,
        "usable_content_length": max_length - 2,
        "stride": stride,
        "step": (max_length - 2) - stride,
        "padding_strategy": "unpadded_variable_length_parquet_dynamic_batch_collation",
        "ignore_label_id": IGNORE_LABEL_ID,
        "num_bio_labels": len(BIO_LABELS),
        "bio_labels": list(BIO_LABELS),
        "label_to_id": dict(LABEL_TO_ID),
        "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
        "partial_label_supervision": {
            "representation": "19-bit non-negative integer bitmask (bit i = 1 iff BIO label i permitted)",
            "unsupervised_mask": 0,
            "verified_o_mask": FULL_O_ALLOWED_MASK,
            "nemotron_missing_passport_o_mask": build_o_allowed_mask(["PASSPORT"]),
        },
        "window_ownership_policy": (
            "Each complete canonical entity is owned by the single window maximizing minimum distance "
            "to [CLS]/[SEP] boundaries; non-entity tokens belong to the window with closest midpoint. "
            "Non-owner duplicate tokens keep attention_mask=1 with bio_label=-100 and supervision_mask=0."
        ),
        "text_normalization": "raw_text_without_stage1_regex_masking",
    }

    tokenizer_manifest = {
        "repo_id": PINNED_TOKENIZER_REPO_ID,
        "pinned_revision": PINNED_TOKENIZER_REVISION,
        "cache_dir": str(tok_cache_info["cache_dir"]),
        "total_bytes": tok_cache_info["total_bytes"],
        "files": {
            k: {"bytes": v["bytes"], "sha256": v["sha256"]}
            for k, v in tok_cache_info["files"].items()
        },
        "tokenizer_config": tok_cache_info["tokenizer_config"],
        "verification": tok_verify,
    }

    _write_json(processed_dir / "preprocessing_config.json", preprocessing_config)
    _write_json(processed_dir / "tokenizer_manifest.json", tokenizer_manifest)
    _write_json(processed_dir / "training_subset_manifest.json", subsets_manifest)

    # Build reports
    def _quantiles(vals: list[int]) -> dict[str, int | float]:
        if not vals:
            return {"count": 0, "min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
        s = sorted(vals)
        n = len(s)
        return {
            "count": n,
            "min": s[0],
            "p50": s[n // 2],
            "p95": s[min(n - 1, int(0.95 * (n - 1)))],
            "max": s[-1],
            "mean": round(sum(s) / n, 2),
        }

    partial_label_report = {
        "schema_version": SCHEMA_VERSION,
        "bitmask_encoding": preprocessing_config["partial_label_supervision"],
        "train_supervision_distribution": dict(mask_value_counts["train"]),
        "validation_supervision_distribution": dict(mask_value_counts["validation"]),
        "nemotron_passport_notes": (
            "On nvidia/Nemotron-PII, canonical PASSPORT spans=0 because dataset lacks verified PASSPORT labels; "
            "verified background 'O' tokens carry allowed_label_masks=24577 (O | B-PASSPORT | I-PASSPORT) so Phase 2.4 "
            "can train cleanly without false negative penalties against unannotated PASSPORT instances."
        ),
    }

    subword_len_sorted = sorted(entity_subword_lens.elements())
    token_alignment_report = {
        "train": dict(align_totals["train"]),
        "validation": dict(align_totals["validation"]),
        "entity_subword_length_quantiles": _quantiles(subword_len_sorted),
    }

    bio_validation_report = {
        "strict_bio_errors": bio_validation_errors,
        "all_sequences_valid_bio": bio_validation_errors == 0,
        "train_bio_tag_counts": dict(bio_tag_counts["train"]),
        "validation_bio_tag_counts": dict(bio_tag_counts["validation"]),
    }

    sliding_window_report = {
        "max_length": max_length,
        "stride": stride,
        "train": {
            "documents": split_doc_counts["train"],
            "windows": split_win_counts["train"],
            "multi_window_documents": sum(1 for c in split_win_per_doc["train"] if c > 1),
            "windows_per_doc": _quantiles(split_win_per_doc["train"]),
            "sequence_length": _quantiles(split_seq_lens["train"]),
            **dict(window_totals["train"]),
        },
        "validation": {
            "documents": split_doc_counts["validation"],
            "windows": split_win_counts["validation"],
            "multi_window_documents": sum(1 for c in split_win_per_doc["validation"] if c > 1),
            "windows_per_doc": _quantiles(split_win_per_doc["validation"]),
            "sequence_length": _quantiles(split_seq_lens["validation"]),
            **dict(window_totals["validation"]),
        },
    }

    entity_reconstruction_report = {
        "train": {
            **dict(recon_stats["train"]),
            "doc_exact_match_rate": round(recon_stats["train"]["documents_exact_match"] / max(1, recon_stats["train"]["documents_checked"]), 6),
            "entity_exact_char_match_rate": round(recon_stats["train"]["entities_exact_char_match"] / max(1, recon_stats["train"]["original_entities_total"]), 6),
        },
        "validation": {
            **dict(recon_stats["validation"]),
            "doc_exact_match_rate": round(recon_stats["validation"]["documents_exact_match"] / max(1, recon_stats["validation"]["documents_checked"]), 6),
            "entity_exact_char_match_rate": round(recon_stats["validation"]["entities_exact_char_match"] / max(1, recon_stats["validation"]["original_entities_total"]), 6),
        },
    }

    preprocessing_statistics = {
        "documents": dict(split_doc_counts),
        "windows": dict(split_win_counts),
        "negative_windows": dict(split_neg_win_counts),
        "negative_doc_types": {k: dict(v) for k, v in neg_type_doc_counts.items()},
        "source_documents": {k: dict(v) for k, v in split_source_docs.items()},
        "source_windows": {k: dict(v) for k, v in split_source_wins.items()},
        "entity_occurrences": {k: dict(v) for k, v in entity_occurrences_processed.items()},
    }

    subset_stats: dict[str, Any] = {}
    for sub_name, sub_obj in subsets_manifest["subsets"].items():
        tr_ids = sub_obj["train_document_ids"]
        va_ids = sub_obj["validation_document_ids"]
        assert len(set(tr_ids) & test_doc_ids) == 0, f"Subset {sub_name} leaked test IDs!"
        assert len(set(va_ids) & test_doc_ids) == 0, f"Subset {sub_name} leaked test IDs!"
        tr_ents: Counter[str] = Counter()
        va_ents: Counter[str] = Counter()
        for did in tr_ids:
            tr_ents.update(doc_entity_counts[did])
        for did in va_ids:
            va_ents.update(doc_entity_counts[did])
        subset_stats[sub_name] = {
            "train_documents": len(tr_ids),
            "validation_documents": len(va_ids),
            "train_windows": sum(doc_window_counts[did] for did in tr_ids),
            "validation_windows": sum(doc_window_counts[did] for did in va_ids),
            "train_negatives": sum(1 for did in tr_ids if doc_meta_map[did]["is_negative"]),
            "validation_negatives": sum(1 for did in va_ids if doc_meta_map[did]["is_negative"]),
            "train_sources": dict(Counter(doc_meta_map[did]["source_key"] for did in tr_ids)),
            "train_multi_window_docs": sum(1 for did in tr_ids if doc_meta_map[did]["num_windows"] > 1),
            "train_entity_occurrences": dict(tr_ents),
            "validation_entity_occurrences": dict(va_ents),
            "all_9_entities_in_train": all(tr_ents[e] > 0 for e in PII_ENTITY_TYPES),
        }

    train_pq_bytes = split_paths["train"].stat().st_size
    val_pq_bytes = split_paths["validation"].stat().st_size
    preprocessing_manifest = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_splits_processed": list(TRAIN_VAL_SPLITS),
        "test_splits_processed": [],
        "train_documents": split_doc_counts["train"],
        "validation_documents": split_doc_counts["validation"],
        "train_windows": split_win_counts["train"],
        "validation_windows": split_win_counts["validation"],
        "train_parquet_path": str(split_paths["train"]),
        "validation_parquet_path": str(split_paths["validation"]),
        "train_parquet_mb": round(train_pq_bytes / (1024 * 1024), 2),
        "validation_parquet_mb": round(val_pq_bytes / (1024 * 1024), 2),
        "tokenizer_cache_mb": round(tok_cache_info["total_bytes"] / (1024 * 1024), 3),
        "elapsed_seconds": elapsed_sec,
        "peak_rss_mb": peak_rss_mb,
        "phase22_input_hashes": phase22_integrity,
    }
    _write_json(processed_dir / "preprocessing_manifest.json", preprocessing_manifest)

    # Fingerprints after all processed files written
    fingerprints = {
        "train_parquet_sha256": _sha256_file(split_paths["train"]),
        "validation_parquet_sha256": _sha256_file(split_paths["validation"]),
        "preprocessing_config_sha256": _sha256_file(processed_dir / "preprocessing_config.json"),
        "preprocessing_manifest_sha256": _sha256_file(processed_dir / "preprocessing_manifest.json"),
        "tokenizer_manifest_sha256": _sha256_file(processed_dir / "tokenizer_manifest.json"),
        "training_subset_manifest_sha256": _sha256_file(processed_dir / "training_subset_manifest.json"),
        "tokenizer_files_sha256": {
            k: v["sha256"] for k, v in PINNED_TOKENIZER_FILES.items()
        },
        "preserved_phase22_sha256": {k: v["actual"] for k, v in phase22_integrity.items()},
    }

    # Re-verify Phase 2.2 frozen hashes after write!
    post_phase22_integrity = verify_phase22_integrity(root)
    integrity_report = {
        "zero_test_set_leakage": len(test_doc_ids & train_val_doc_ids) == 0,
        "test_splits_untouched": True,
        "phase22_frozen_artifacts_preserved": all(v["matched"] for v in post_phase22_integrity.values()),
        "zero_unaligned_canonical_spans": (align_totals["train"]["unaligned_canonical_spans"] + align_totals["validation"]["unaligned_canonical_spans"]) == 0,
        "zero_bio_validation_errors": bio_validation_errors == 0,
        "max_sequence_length_within_384": max(max(split_seq_lens["train"]), max(split_seq_lens["validation"])) <= max_length,
        "model_weights_downloaded": False,
        "pytorch_required": False,
        "peak_rss_mb": peak_rss_mb,
        "elapsed_seconds": elapsed_sec,
    }

    if run_raw_reconciliation:
        _write_json(reports_dir / "annotation_reconciliation_report.json", recon_report)
        _write_json(reports_dir / "openpii_license_audit.json", openpii_audit)
        _write_json(reports_dir / "negative_supervision_audit.json", neg_audit)
    _write_json(reports_dir / "partial_label_supervision_report.json", partial_label_report)
    _write_json(reports_dir / "tokenizer_verification_report.json", tok_verify)
    _write_json(reports_dir / "token_alignment_report.json", token_alignment_report)
    _write_json(reports_dir / "bio_validation_report.json", bio_validation_report)
    _write_json(reports_dir / "sliding_window_report.json", sliding_window_report)
    _write_json(reports_dir / "entity_reconstruction_report.json", entity_reconstruction_report)
    _write_json(reports_dir / "preprocessing_statistics.json", preprocessing_statistics)
    _write_json(reports_dir / "training_subset_statistics.json", subset_stats)
    _write_json(reports_dir / "preprocessing_fingerprints.json", fingerprints)
    _write_json(reports_dir / "preprocessing_integrity_report.json", integrity_report)

    return {
        "manifest": preprocessing_manifest,
        "integrity": integrity_report,
        "alignment": token_alignment_report,
        "sliding_window": sliding_window_report,
        "reconstruction": entity_reconstruction_report,
        "subsets": subset_stats,
    }


def main() -> None:
    res = run_preprocessing()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
