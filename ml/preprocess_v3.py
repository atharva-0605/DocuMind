"""Incremental Version 3 preprocessing, leakage/duplicate verification, and split locking.

Reuses ml/preprocess.py extraction, cleaning, PII masking, quality checks, and
MinHash deduplication ONLY for newly acquired V3 documents under E:/DocuSafe_Data_V3,
importing all 1,326 eligible Version 2 documents from E:/DocuSafe_Data_V2 without
re-running OCR or mutating any V2 files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil

from ml.config import DATA_DIR, DOCUMENT_CLASSES, UNKNOWN_CLASS, V3_DATA_DIR
from ml.expand_data_v3 import MANIFEST_V3_COLUMNS
from ml.preprocess import (
    DOCUMENTS_COLUMNS,
    EXCLUDED_COLUMNS,
    MAX_WORKERS,
    NEAR_DUP_JACCARD_THRESHOLD,
    SPLITS_COLUMNS,
    _load_extraction_cache,
    _minhash_bands,
    _normalized_for_dedup,
    _word_shingles,
    _write_csv,
    compute_config_fingerprint,
    deduplicate_records,
    evaluate_text_quality,
    extract_document_text,
)

# Map V3 manifest proposed_partition -> final locked V3 splits.csv partition name
PROPOSED_TO_V3_SPLIT: dict[str, str] = {
    "train_additional": "train_additional",
    "val_additional_known": "val_additional_known",
    "unknown_val_additional": "unknown_val_additional",
    "test_fresh_genuine": "test_fresh_genuine",
    "test_fresh_synthetic": "test_fresh_synthetic",
    "unknown_test_fresh": "unknown_test_fresh",
}

V2_LOCKED_SPLITS: frozenset[str] = frozenset(
    {
        "train",
        "validation_genuine",
        "validation_synthetic",
        "test_genuine",
        "test_synthetic",
        "unknown_val",
        "unknown_test",
    }
)


def _check_v3_against_v2(
    v3_candidates: list[dict[str, str]],
    v2_records: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Exclude any V3 candidate that duplicates text or collides on group_id with locked V2 docs."""
    v2_text_hash: dict[str, str] = {}
    v2_groups: set[str] = set()
    v2_shingles: dict[str, set[int]] = {}
    v2_labels: dict[str, str] = {}
    v2_buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)

    for rec in v2_records:
        did = rec["document_id"]
        norm = _normalized_for_dedup(rec["cleaned_text"])
        thash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        v2_text_hash[thash] = rec["label"]
        v2_groups.add(rec["group_id"])
        v2_labels[did] = rec["label"]
        sh = _word_shingles(norm, k=5)
        v2_shingles[did] = sh
        for bkey in _minhash_bands(sh):
            v2_buckets[bkey].append(did)

    surviving: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []

    for rec in v3_candidates:
        did = rec["document_id"]
        lbl = rec["label"]
        gid = rec["group_id"]

        if gid in v2_groups:
            excluded.append({"document_id": did, "label": lbl, "exclusion_reason": "v2_group_collision"})
            continue

        norm = _normalized_for_dedup(rec["cleaned_text"])
        thash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if thash in v2_text_hash:
            reason = "v2_cross_label_exact_duplicate" if v2_text_hash[thash] != lbl else "v2_exact_text_duplicate"
            excluded.append({"document_id": did, "label": lbl, "exclusion_reason": reason})
            continue

        sh = _word_shingles(norm, k=5)
        near_dup_reason: str | None = None
        if len(sh) >= 5:
            seen_v2_ids: set[str] = set()
            for bkey in _minhash_bands(sh):
                for v2_id in v2_buckets.get(bkey, ()):
                    if v2_id in seen_v2_ids:
                        continue
                    seen_v2_ids.add(v2_id)
                    v2_sh = v2_shingles[v2_id]
                    if len(v2_sh) < 5:
                        continue
                    if (min(len(sh), len(v2_sh)) / max(len(sh), len(v2_sh))) < 0.75:
                        continue
                    inter = len(sh & v2_sh)
                    jacc = inter / (len(sh) + len(v2_sh) - inter)
                    if jacc >= NEAR_DUP_JACCARD_THRESHOLD:
                        near_dup_reason = (
                            "v2_cross_label_near_duplicate"
                            if v2_labels[v2_id] != lbl
                            else "v2_near_duplicate_text"
                        )
                        break
                if near_dup_reason:
                    break

        if near_dup_reason:
            excluded.append({"document_id": did, "label": lbl, "exclusion_reason": near_dup_reason})
            continue

        surviving.append(rec)

    return surviving, excluded


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v3_preprocessing(
    v2_data_dir: Path = DATA_DIR,
    v3_data_dir: Path = V3_DATA_DIR,
) -> dict:
    """Process newly acquired V3 docs, merge with frozen V2 docs, dedup, and lock V3 splits."""
    t0 = time.monotonic()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    manifest_path = v3_data_dir / "manifest_v3.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    # Load frozen V2 baseline tables cleanly without re-running OCR on any V2 files
    with (v2_data_dir / "processed" / "documents.csv").open("r", encoding="utf-8", newline="") as f:
        v2_docs = list(csv.DictReader(f))
    with (v2_data_dir / "processed" / "splits.csv").open("r", encoding="utf-8", newline="") as f:
        v2_splits = list(csv.DictReader(f))
    with (v2_data_dir / "processed" / "excluded.csv").open("r", encoding="utf-8", newline="") as f:
        v2_excluded = list(csv.DictReader(f))

    v2_doc_ids = {r["document_id"] for r in v2_docs}
    v3_new_manifest = [r for r in manifest_rows if r["doc_id"].startswith("v3_")]

    processed_dir = v3_data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / ".extract_cache_v3.jsonl"
    fp_path = processed_dir / ".preprocess_v3_fingerprint"
    cached = _load_extraction_cache(cache_path, fp_path, compute_config_fingerprint())

    pending = [r for r in v3_new_manifest if r["doc_id"] not in cached]
    print(
        f"[PREPROCESS-V3] v2_eligible={len(v2_docs)} (reused without re-OCR) | "
        f"v3_new={len(v3_new_manifest)} | cached={len(v3_new_manifest) - len(pending)} | to_extract={len(pending)}"
    )

    if pending:
        with cache_path.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                fut_map = {
                    pool.submit(
                        extract_document_text,
                        (v3_data_dir / r["local_file_path"]).resolve(),
                        Path(r["local_file_path"]).suffix.lstrip("."),
                        r["doc_id"],
                    ): r
                    for r in pending
                }
                done = 0
                for fut in as_completed(fut_map):
                    res = fut.result()
                    entry = {
                        "document_id": res.document_id,
                        "status": res.status,
                        "cleaned_text": res.cleaned_text,
                        "extraction_method": res.extraction_method,
                        "native_pages": res.native_pages,
                        "ocr_pages": res.ocr_pages,
                    }
                    cached[res.document_id] = entry
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    done += 1
                    if done % 50 == 0 or done == len(pending):
                        cf.flush()
                        rss = proc.memory_info().rss / (1024 * 1024)
                        peak_rss_mb = max(peak_rss_mb, rss)
                        print(f"  extracted {done}/{len(pending)} new V3 docs (rss={rss:.1f} MiB)")

    v3_excluded: list[dict[str, str]] = []
    v3_quality_passed: list[dict[str, str]] = []
    v3_meta_by_id = {r["doc_id"]: r for r in v3_new_manifest}
    v3_raw_extraction_methods: Counter[str] = Counter()
    v3_quality_passed_extraction_methods: Counter[str] = Counter()

    for r in v3_new_manifest:
        did = r["doc_id"]
        ext = cached[did]
        v3_raw_extraction_methods[ext["extraction_method"]] += 1
        if ext["status"] != "ok":
            v3_excluded.append({"document_id": did, "label": r["document_class"], "exclusion_reason": ext["status"]})
            continue
        q_reason = evaluate_text_quality(ext["cleaned_text"], r["document_class"])
        if q_reason is not None:
            v3_excluded.append({"document_id": did, "label": r["document_class"], "exclusion_reason": q_reason})
            continue

        # Guarantee synthetic invoices never carry genuine origin or genuine split target
        if r["document_class"] == UNKNOWN_CLASS and r["proposed_partition"] in ("train_additional", "val_additional_known"):
            v3_excluded.append({"document_id": did, "label": r["document_class"], "exclusion_reason": "unknown_in_supervised_split"})
            continue

        v3_quality_passed_extraction_methods[ext["extraction_method"]] += 1
        v3_quality_passed.append(
            {
                "document_id": did,
                "label": r["document_class"],
                "source_name": r["source_dataset"],
                "group_id": r["original_document_group"],
                "original_split": r["official_split"],
                "cleaned_text": ext["cleaned_text"],
                "extraction_method": ext["extraction_method"],
                "data_origin": r["origin_type"],
            }
        )

    # Step 1: Never allow new V3 docs to displace or collide with locked V2 docs
    v3_vs_v2_ok, v2_coll_excl = _check_v3_against_v2(v3_quality_passed, v2_docs)
    v3_excluded.extend(v2_coll_excl)

    # Step 2: Internal exact & near-duplicate dedup across surviving V3 docs
    v3_deduped, v3_dup_excl = deduplicate_records(v3_vs_v2_ok)
    v3_excluded.extend(v3_dup_excl)

    # Step 3: Enforce Unknown separation + cross-partition template/org/group isolation within V3
    group_to_parts: dict[str, set[str]] = defaultdict(set)
    tpl_to_parts: dict[str, set[str]] = defaultdict(set)
    for rec in v3_deduped:
        meta = v3_meta_by_id[rec["document_id"]]
        part = PROPOSED_TO_V3_SPLIT[meta["proposed_partition"]]
        group_to_parts[rec["group_id"]].add(part)
        tpl = meta["template_group"]
        if tpl.startswith(("fatura2:", "irs_fam:")):
            tpl_to_parts[tpl].add(part)

    v3_final_docs: list[dict[str, str]] = []
    v3_split_rows: list[dict[str, str]] = []
    for rec in v3_deduped:
        did = rec["document_id"]
        meta = v3_meta_by_id[did]
        part = PROPOSED_TO_V3_SPLIT[meta["proposed_partition"]]
        if len(group_to_parts[rec["group_id"]]) > 1:
            v3_excluded.append({"document_id": did, "label": rec["label"], "exclusion_reason": "v3_group_cross_split"})
            continue
        tpl = meta["template_group"]
        if tpl in tpl_to_parts and len(tpl_to_parts[tpl]) > 1:
            v3_excluded.append({"document_id": did, "label": rec["label"], "exclusion_reason": "v3_template_cross_split"})
            continue
        if rec["label"] == UNKNOWN_CLASS and not part.startswith("unknown_"):
            v3_excluded.append({"document_id": did, "label": rec["label"], "exclusion_reason": "unknown_split_mismatch"})
            continue
        if rec["label"] != UNKNOWN_CLASS and part.startswith("unknown_"):
            v3_excluded.append({"document_id": did, "label": rec["label"], "exclusion_reason": "known_in_unknown_split"})
            continue
        if meta["origin_type"] != "genuine" and part in ("validation_genuine", "val_additional_known", "test_fresh_genuine"):
            v3_excluded.append({"document_id": did, "label": rec["label"], "exclusion_reason": "synthetic_in_genuine_eval"})
            continue

        v3_final_docs.append({k: rec[k] for k in DOCUMENTS_COLUMNS})
        v3_split_rows.append(
            {
                "document_id": did,
                "label": rec["label"],
                "group_id": rec["group_id"],
                "split": part,
            }
        )

    # Combine frozen V2 + surviving V3 outputs cleanly
    combined_docs = list(v2_docs) + v3_final_docs
    combined_splits = list(v2_splits) + v3_split_rows
    combined_excluded = list(v2_excluded) + v3_excluded

    _write_csv(processed_dir / "documents.csv", DOCUMENTS_COLUMNS, combined_docs)
    _write_csv(processed_dir / "splits.csv", SPLITS_COLUMNS, combined_splits)
    _write_csv(processed_dir / "excluded.csv", EXCLUDED_COLUMNS, combined_excluded)

    # Update eligibility_status in manifest_v3.csv to reflect preprocessing outcome
    v3_excl_map = {r["document_id"]: r["exclusion_reason"] for r in v3_excluded}
    v3_elig_ids = {r["document_id"] for r in v3_final_docs}
    for row in manifest_rows:
        did = row["doc_id"]
        if did in v2_doc_ids or row["eligibility_status"].startswith("v2_"):
            continue
        if did in v3_elig_ids:
            row["eligibility_status"] = "v3_eligible"
        else:
            row["eligibility_status"] = f"v3_excluded:{v3_excl_map.get(did, 'excluded')}"

    tmp_m = manifest_path.with_suffix(".csv.tmp")
    with tmp_m.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_V3_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)
    os.replace(tmp_m, manifest_path)

    # Compute comprehensive integrity checks & fresh evaluation manifest
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    split_totals: Counter[str] = Counter()
    part_groups: dict[str, set[str]] = defaultdict(set)
    for r in combined_splits:
        split_counts[r["label"]][r["split"]] += 1
        split_totals[r["split"]] += 1
        part_groups[r["split"]].add(r["group_id"])

    fresh_splits = ("test_fresh_genuine", "test_fresh_synthetic", "unknown_test_fresh")
    fresh_rows = [r for r in combined_splits if r["split"] in fresh_splits]
    fresh_manifest_entries = []
    manifest_by_id = {r["doc_id"]: r for r in manifest_rows}
    for r in fresh_rows:
        m = manifest_by_id[r["document_id"]]
        fresh_manifest_entries.append(
            {
                "doc_id": r["document_id"],
                "split": r["split"],
                "label": r["label"],
                "source_dataset": m["source_dataset"],
                "origin_type": m["origin_type"],
                "group_id": r["group_id"],
                "template_group": m["template_group"],
                "sha256": m["sha256"],
            }
        )

    fresh_manifest = {
        "fresh_eval_total": len(fresh_manifest_entries),
        "counts_by_split": {sp: split_totals[sp] for sp in fresh_splits},
        "counts_by_split_and_label": {
            sp: {lbl: cnt for lbl, cnt in Counter(r["label"] for r in fresh_rows if r["split"] == sp).items()}
            for sp in fresh_splits
        },
        "documents": fresh_manifest_entries,
    }
    fresh_path = processed_dir / "fresh_eval_manifest.json"
    fresh_path.write_text(json.dumps(fresh_manifest, indent=2), encoding="utf-8")

    # Word length stats for new V3 eligible docs
    v3_word_stats: dict[str, dict[str, int]] = {}
    for cls in (*DOCUMENT_CLASSES, UNKNOWN_CLASS):
        counts = sorted(len(d["cleaned_text"].split()) for d in v3_final_docs if d["label"] == cls)
        if counts:
            v3_word_stats[cls] = {
                "count": len(counts),
                "min": counts[0],
                "median": counts[len(counts) // 2],
                "max": counts[-1],
            }

    all_doc_hashes = [hashlib.sha256(_normalized_for_dedup(d["cleaned_text"]).encode("utf-8")).hexdigest() for d in combined_docs]
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = max(peak_rss_mb, rss_mb)

    v3_eligible_extraction_methods = Counter(d["extraction_method"] for d in v3_final_docs)
    integrity_report = {
        "v2_manifest_rows": len(manifest_rows) - len(v3_new_manifest),
        "v2_eligible_preserved": len(v2_docs),
        "v2_excluded_preserved": len(v2_excluded),
        "v3_new_acquired": len(v3_new_manifest),
        "v3_new_eligible": len(v3_final_docs),
        "v3_new_excluded": len(v3_excluded),
        "v3_new_exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in v3_excluded)),
        "v3_new_raw_extraction_methods": dict(v3_raw_extraction_methods),
        "v3_new_quality_passed_extraction_methods": dict(v3_quality_passed_extraction_methods),
        "v3_new_eligible_extraction_methods": dict(v3_eligible_extraction_methods),
        "v3_new_word_stats": v3_word_stats,
        "combined_total_manifest_rows": len(manifest_rows),
        "combined_total_eligible": len(combined_docs),
        "combined_total_excluded": len(combined_excluded),
        "split_totals": dict(split_totals),
        "splits_by_label": {lbl: dict(cnts) for lbl, cnts in split_counts.items()},
        "integrity_checks": {
            "unique_eligible_doc_ids": len({d["document_id"] for d in combined_docs}) == len(combined_docs),
            "unique_normalized_texts": len(set(all_doc_hashes)) == len(combined_docs),
            "unknown_absent_from_training": not any(r["label"] == UNKNOWN_CLASS and "train" in r["split"] for r in combined_splits),
            "v2_test_partitions_preserved_exact": sum(1 for r in combined_splits if r["split"] in ("test_genuine", "test_synthetic", "unknown_test")) == sum(1 for r in v2_splits if r["split"] in ("test_genuine", "test_synthetic", "unknown_test")),
            "train_vs_fresh_test_group_overlap": len(
                (part_groups["train"] | part_groups["train_additional"])
                & (part_groups["test_fresh_genuine"] | part_groups["test_fresh_synthetic"] | part_groups["unknown_test_fresh"])
            ),
        },
        "artifact_sha256": {
            "manifest_v3_csv": _compute_file_sha256(manifest_path),
            "documents_csv": _compute_file_sha256(processed_dir / "documents.csv"),
            "splits_csv": _compute_file_sha256(processed_dir / "splits.csv"),
            "excluded_csv": _compute_file_sha256(processed_dir / "excluded.csv"),
            "fresh_eval_manifest_json": _compute_file_sha256(fresh_path),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    (processed_dir / "integrity_report.json").write_text(json.dumps(integrity_report, indent=2), encoding="utf-8")

    print("=== V3 Preprocessing & Integrity Summary ===")
    print(json.dumps(integrity_report, indent=2))
    return integrity_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run incremental Phase 1.7.2 V3 preprocessing.")
    parser.add_argument("--v2-data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--v3-data-dir", type=Path, default=V3_DATA_DIR)
    args = parser.parse_args()
    run_v3_preprocessing(v2_data_dir=args.v2_data_dir, v3_data_dir=args.v3_data_dir)


if __name__ == "__main__":
    main()
