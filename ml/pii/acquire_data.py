"""Reproducible Stage 2, Phase 2.2 PII dataset acquisition, validation, deduplication, and split locking.

Acquires bounded approved subsets into E:/DocuSafe_PII_Data without loading tokenizers,
PyTorch, or Transformers, while preserving Stage 1 artifacts and enforcing strict leakage barriers.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import re
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import matplotlib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.pii.config import (
    DEFAULT_PII_MAX_SEQ_LENGTH,
    DEFAULT_PII_STRIDE_TOKENS,
    PII_DATA_DIR,
    ensure_pii_workspace_dirs,
)
from ml.pii.schema import PII_ENTITY_TYPES
from ml.pii.source_mappings import (
    MAPPING_SPEC_VERSION,
    SCHEMA_VERSION,
    SOURCE_SPECS,
    map_source_label,
    merge_contiguous_openpii_address_spans,
)

SEED = 42
MIN_FREE_DISK_GB = 2.0
HARD_DOWNLOAD_CAP_BYTES = 1024 * 1024 * 1024  # 1 GiB hard limit
NEAR_DUP_JACCARD = 0.85

# Conservative suspicious-PII screen for verifying candidate negative (zero-PII) records
_NEG_SUSPECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b"),
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    re.compile(r"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|born\s+on)\s*[:\-]?\s*\d", re.IGNORECASE),
)

# Priority order when resolving same/overlapping canonical spans
_ENTITY_PRIORITY: dict[str, int] = {
    "CREDIT_CARD": 9,
    "PASSPORT": 8,
    "BANK_ACCOUNT": 7,
    "EMAIL": 6,
    "ID_NUMBER": 5,
    "DOB": 4,
    "PHONE": 3,
    "ADDRESS": 2,
    "PERSON": 1,
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalized_for_dedup(text: str) -> str:
    return " ".join(text.lower().split())


def _word_shingles(norm_text: str, k: int = 5) -> set[int]:
    words = norm_text.split()
    if len(words) < k:
        return {zlib.crc32(norm_text.encode("utf-8"))} if words else set()
    return {
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8"))
        for i in range(len(words) - k + 1)
    }


def _minhash_bands(shingles: set[int], num_hashes: int = 20, band_size: int = 4) -> list[tuple[int, tuple[int, ...]]]:
    if not shingles:
        return []
    sig = [
        min(((h ^ ((i + 1) * 0x9E3779B1)) & 0xFFFFFFFF) for h in shingles)
        for i in range(num_hashes)
    ]
    return [
        (b, tuple(sig[b * band_size : (b + 1) * band_size]))
        for b in range(num_hashes // band_size)
    ]


def compute_template_fingerprint(
    text: str,
    canonical_spans: list[dict[str, Any]],
) -> str:
    """Compute privacy-preserving template SHA-256 by replacing entity spans with placeholders."""
    ordered = sorted(canonical_spans, key=lambda s: (int(s["start"]), int(s["end"])), reverse=True)
    parts: list[str] = []
    cursor = len(text)
    for sp in ordered:
        st, en = int(sp["start"]), int(sp["end"])
        if en > cursor or st < 0 or st >= en:
            continue
        parts.append(text[en:cursor])
        parts.append(f"[{sp['label']}]")
        cursor = st
    parts.append(text[:cursor])
    skeleton = "".join(reversed(parts))
    return _sha256_text(_normalized_for_dedup(skeleton))


def is_valid_unicode_text(text: Any) -> bool:
    """Verify text is a non-empty Python str cleanly encodable as UTF-8 without surrogates."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return False
    return True


def passes_negative_pii_screen(text: str) -> bool:
    """Return True if candidate zero-PII text shows no obvious unannotated regex PII patterns."""
    return not any(pat.search(text) for pat in _NEG_SUSPECT_PATTERNS)


def _resolve_overlapping_canonical(spans: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Resolve overlapping canonical spans deterministically; returns (resolved, overlap_count)."""
    if len(spans) <= 1:
        return spans, 0

    ordered = sorted(
        spans,
        key=lambda s: (
            int(s["start"]),
            -(_ENTITY_PRIORITY.get(str(s["label"]), 0)),
            -(int(s["end"]) - int(s["start"])),
        ),
    )
    kept: list[dict[str, Any]] = []
    overlaps = 0
    for cand in ordered:
        st, en = int(cand["start"]), int(cand["end"])
        conflict = False
        for idx, prev in enumerate(kept):
            pst, pen = int(prev["start"]), int(prev["end"])
            if st < pen and en > pst:
                overlaps += 1
                cand_score = (_ENTITY_PRIORITY.get(str(cand["label"]), 0), en - st)
                prev_score = (_ENTITY_PRIORITY.get(str(prev["label"]), 0), pen - pst)
                if cand_score > prev_score:
                    kept[idx] = cand
                conflict = True
                break
        if not conflict:
            kept.append(cand)
    kept.sort(key=lambda s: (int(s["start"]), int(s["end"])))
    return kept, overlaps


def validate_and_map_record(
    *,
    document_id: str,
    source_key: str,
    source_doc_id: str,
    text: Any,
    raw_annotations: list[dict[str, Any]],
    official_split: str,
    document_type: str,
    domain: str,
    locale: str,
    template_group: str,
    origin_type: str = "synthetic",
) -> tuple[dict[str, Any] | None, str | None, dict[str, int]]:
    """Validate annotation offsets ([start, end)) and map source labels to canonical schema.

    Returns (validated_record_or_None, exclusion_reason_or_None, stats_counters).
    """
    stats: dict[str, int] = defaultdict(int)

    if not is_valid_unicode_text(text):
        return None, "invalid_or_empty_text", stats

    tlen = len(text)
    prepared_anns = raw_annotations
    if source_key == "openpii_1m":
        prepared_anns = merge_contiguous_openpii_address_spans(text, raw_annotations)

    seen_exact: set[tuple[int, int, str]] = set()
    span_label_groups: dict[tuple[int, int], set[str]] = defaultdict(set)
    canonical_spans: list[dict[str, Any]] = []
    unsupported_spans: list[dict[str, Any]] = []

    for ann in prepared_anns:
        stats["raw_annotations_total"] += 1
        if not isinstance(ann, dict):
            stats["invalid_structure"] += 1
            return None, "invalid_annotation_structure", stats

        raw_lbl = str(ann.get("label") or "").strip()
        if not raw_lbl:
            stats["missing_label"] += 1
            return None, "missing_entity_label", stats

        try:
            st = int(ann["start"])
            en = int(ann["end"])
        except (KeyError, TypeError, ValueError):
            stats["invalid_offset_type"] += 1
            return None, "invalid_offset_type", stats

        if st < 0 or en > tlen or st >= en:
            stats["out_of_bounds_or_inverted_offset"] += 1
            return None, "out_of_bounds_offset", stats

        sub = text[st:en]
        if not sub or not sub.strip():
            stats["whitespace_only_span"] += 1
            return None, "whitespace_only_span", stats

        canon_lbl, recognized = map_source_label(source_key, raw_lbl)
        if not recognized:
            stats["unrecognized_source_label"] += 1

        supplied_val = ann.get("text") if "text" in ann else ann.get("value")
        if supplied_val is not None:
            sup_s = str(supplied_val)
            if sub != sup_s:
                if canon_lbl is not None and sub.lower() != sup_s.lower():
                    stats["span_text_mismatch_canonical"] += 1
                    return None, "canonical_span_text_mismatch", stats
                stats["span_text_case_or_unsupported_mismatch"] += 1

        dedup_key = (st, en, canon_lbl or f"UNSUP:{raw_lbl}")
        if dedup_key in seen_exact:
            stats["duplicate_annotations_removed"] += 1
            continue
        seen_exact.add(dedup_key)

        if canon_lbl is not None:
            span_label_groups[(st, en)].add(canon_lbl)
            canonical_spans.append(
                {
                    "start": st,
                    "end": en,
                    "label": canon_lbl,
                    "source_label": raw_lbl,
                    "length": en - st,
                }
            )
            stats["canonical_annotations"] += 1
        else:
            unsupported_spans.append(
                {
                    "start": st,
                    "end": en,
                    "source_label": raw_lbl,
                }
            )
            stats["unsupported_annotations"] += 1

    conflicts = sum(1 for lbls in span_label_groups.values() if len(lbls) > 1)
    if conflicts > 0:
        stats["conflicting_span_labels"] += conflicts

    canonical_spans, overlaps = _resolve_overlapping_canonical(canonical_spans)
    stats["overlapping_canonical_resolved"] += overlaps

    spec = SOURCE_SPECS[source_key]
    is_neg = len(canonical_spans) == 0
    if is_neg:
        if not spec.empty_spans_reliable_negative or not passes_negative_pii_screen(text):
            return None, "unverified_or_suspect_negative", stats

    tpl_fp = compute_template_fingerprint(text, canonical_spans)
    record = {
        "document_id": document_id,
        "source_key": source_key,
        "dataset_name": spec.dataset_name,
        "source_doc_id": str(source_doc_id),
        "official_split": official_split,
        "document_type": document_type or "unknown",
        "domain": domain or "unknown",
        "locale": locale or "en",
        "origin_type": origin_type,
        "template_group": template_group or f"{source_key}:{document_type}",
        "is_negative": bool(is_neg),
        "text": text,
        "text_length": tlen,
        "word_count": len(text.split()),
        "canonical_spans_json": json.dumps(canonical_spans, separators=(",", ":")),
        "unsupported_spans_json": json.dumps(unsupported_spans, separators=(",", ":")),
        "canonical_count": len(canonical_spans),
        "unsupported_count": len(unsupported_spans),
        "supported_categories_json": json.dumps(list(spec.supported_canonical)),
        "missing_categories_json": json.dumps(list(spec.unannotated_canonical)),
        "text_sha256": _sha256_text(_normalized_for_dedup(text)),
        "raw_record_sha256": _sha256_text(text),
        "template_sha256": tpl_fp,
        "annotations_sha256": _sha256_text(json.dumps(canonical_spans, sort_keys=True)),
        "has_conflict": bool(conflicts > 0),
    }
    return record, None, dict(stats)


def deduplicate_and_partition_records(
    records: list[dict[str, Any]],
    *,
    heldout_doc_types_by_source: dict[str, set[str]],
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Run exact/template/MinHash dedup giving strict precedence to test splits, then assign isolated splits."""
    rng = random.Random(seed)

    # 1. Assign tentative target partition role (test splits processed FIRST so test always wins conflicts)
    def _tentative_split(rec: dict[str, Any]) -> str:
        sk = rec["source_key"]
        osp = rec["official_split"]
        dt = rec["document_type"]
        if sk == "openpii_1m":
            return "test_source_heldout"
        if sk == "maskara_indian":
            return "test_indian_stress"
        if dt in heldout_doc_types_by_source.get(sk, set()):
            return "test_template_heldout"
        if osp == "test":
            return "test_in_domain"
        return "dev_pool"

    for rec in records:
        rec["_tentative_split"] = _tentative_split(rec)

    # Order: heldout/official tests first -> template_heldout -> dev_pool
    priority_order = {
        "test_source_heldout": 0,
        "test_indian_stress": 1,
        "test_in_domain": 2,
        "test_template_heldout": 3,
        "dev_pool": 4,
    }
    ordered = sorted(records, key=lambda r: (priority_order[r["_tentative_split"]], r["document_id"]))

    seen_ids: set[str] = set()
    seen_text_sha: dict[str, str] = {}
    seen_tpl_sha: dict[str, str] = {}
    test_doc_types: dict[str, set[str]] = defaultdict(set)
    shingle_map: dict[str, set[int]] = {}
    minhash_buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)

    dup_counts: Counter[str] = Counter()
    excluded: list[dict[str, str]] = []
    surviving: list[dict[str, Any]] = []

    for rec in ordered:
        did = rec["document_id"]
        tsplit = rec["_tentative_split"]
        is_test = tsplit != "dev_pool"

        if did in seen_ids:
            dup_counts["duplicate_document_id"] += 1
            excluded.append({"document_id": did, "source_key": rec["source_key"], "exclusion_reason": "duplicate_document_id"})
            continue

        tsha = rec["text_sha256"]
        if tsha in seen_text_sha:
            reason = "exact_duplicate_cross_source" if seen_text_sha[tsha].split(":")[0] != rec["source_key"] else "exact_text_duplicate"
            dup_counts[reason] += 1
            excluded.append({"document_id": did, "source_key": rec["source_key"], "exclusion_reason": reason})
            continue

        tpl_sha = rec["template_sha256"]
        if tpl_sha in seen_tpl_sha:
            prior_split = seen_tpl_sha[tpl_sha]
            if prior_split != tsplit:
                dup_counts["cross_partition_template_leak"] += 1
                excluded.append({"document_id": did, "source_key": rec["source_key"], "exclusion_reason": "cross_partition_template_leak"})
                continue

        if is_test and tsplit == "test_template_heldout":
            test_doc_types[rec["source_key"]].add(rec["document_type"])
        if not is_test and rec["document_type"] in test_doc_types.get(rec["source_key"], set()):
            dup_counts["heldout_template_group_excluded"] += 1
            excluded.append({"document_id": did, "source_key": rec["source_key"], "exclusion_reason": "heldout_template_group_excluded"})
            continue

        norm = _normalized_for_dedup(rec["text"])
        sh = _word_shingles(norm, k=5)
        near_dup = False
        if len(sh) >= 5:
            checked: set[str] = set()
            for bk in _minhash_bands(sh):
                for prev_id in minhash_buckets.get(bk, ()):
                    if prev_id in checked:
                        continue
                    checked.add(prev_id)
                    psh = shingle_map[prev_id]
                    if len(psh) < 5:
                        continue
                    if (min(len(sh), len(psh)) / max(len(sh), len(psh))) < 0.75:
                        continue
                    inter = len(sh & psh)
                    jacc = inter / (len(sh) + len(psh) - inter)
                    if jacc >= NEAR_DUP_JACCARD:
                        near_dup = True
                        break
                if near_dup:
                    break
        if near_dup:
            dup_counts["near_duplicate_text"] += 1
            excluded.append({"document_id": did, "source_key": rec["source_key"], "exclusion_reason": "near_duplicate_text"})
            continue

        seen_ids.add(did)
        seen_text_sha[tsha] = f"{rec['source_key']}:{did}"
        seen_tpl_sha[tpl_sha] = tsplit
        shingle_map[did] = sh
        if len(sh) >= 5:
            for bk in _minhash_bands(sh):
                minhash_buckets[bk].append(did)
        surviving.append(rec)

    # Split dev_pool cleanly into train (~85%) and validation (~15%) grouped by template_sha256
    dev_pool = [r for r in surviving if r["_tentative_split"] == "dev_pool"]
    tpl_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dev_pool:
        tpl_groups[r["template_sha256"]].append(r)

    group_keys = sorted(tpl_groups.keys())
    rng.shuffle(group_keys)

    target_val = max(1, int(round(0.148 * len(dev_pool))))
    val_cnt = 0
    for gk in group_keys:
        grp = tpl_groups[gk]
        if val_cnt < target_val and (val_cnt + len(grp)) <= int(target_val * 1.15):
            split_name = "validation"
            val_cnt += len(grp)
        else:
            split_name = "train"
        for item in grp:
            item["split"] = split_name

    for r in surviving:
        if r["_tentative_split"] != "dev_pool":
            r["split"] = r["_tentative_split"]
        eval_tags = [r["split"]]
        if r["is_negative"]:
            eval_tags.append("verified_negative")
        r["eval_tags_json"] = json.dumps(eval_tags)
        r.pop("_tentative_split", None)

    summary = {
        "input_records": len(records),
        "surviving_records": len(surviving),
        "excluded_records": len(excluded),
        "duplicate_reasons": dict(dup_counts),
        "unique_template_fingerprints": len(seen_tpl_sha),
    }
    return surviving, excluded, summary


def _download_with_retries(url: str, dest: Path, max_retries: int = 3) -> int:
    """Download file deterministically with retries; returns bytes transferred (0 if already present)."""
    if dest.is_file() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(1, max_retries + 1):
        try:
            with httpx.Client(timeout=120.0, follow_redirects=True) as c:
                with c.stream("GET", url) as resp:
                    resp.raise_for_status()
                    bytes_dl = 0
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            f.write(chunk)
                            bytes_dl += len(chunk)
            tmp.replace(dest)
            return bytes_dl
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == max_retries:
                raise
            time.sleep(2.0 * attempt)
    return 0


def _fetch_openpii_english_val(dest_jsonl: Path, target_rows: int = 1000) -> int:
    """Fetch bounded English validation slice from OpenPII-1M via datasets-server API."""
    if dest_jsonl.is_file() and dest_jsonl.stat().st_size > 0:
        return 0
    dest_jsonl.parent.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    bytes_tx = 0
    offset = 75000  # English validation region verified in Phase 2.1/2.2 research
    with httpx.Client(timeout=30.0, follow_redirects=True) as c:
        while len(collected) < target_rows and offset < 120000:
            r = c.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": "ai4privacy/pii-masking-openpii-1m",
                    "config": "default",
                    "split": "validation",
                    "offset": offset,
                    "length": 100,
                },
            )
            r.raise_for_status()
            bytes_tx += len(r.content)
            rows = [item["row"] for item in r.json().get("rows", [])]
            if not rows:
                break
            for rw in rows:
                if rw.get("language") == "en":
                    collected.append(rw)
                    if len(collected) >= target_rows:
                        break
            offset += 100

    tmp = dest_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rw in collected:
            f.write(json.dumps(rw, ensure_ascii=False) + "\n")
    tmp.replace(dest_jsonl)
    return bytes_tx


def _parse_spans(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        return raw.tolist()
    if isinstance(raw, list):
        return raw
    if hasattr(raw, "as_py"):
        val = raw.as_py()
        return val if isinstance(val, list) else []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            parsed = ast.literal_eval(s)
            return parsed if isinstance(parsed, list) else []
    return []


def _select_stratified_rows(
    df: pd.DataFrame,
    *,
    source_key: str,
    target_total: int,
    rare_labels: tuple[str, ...],
    text_col: str,
    spans_col: str,
    seed: int = SEED,
) -> list[int]:
    """Deterministically prioritize rare canonical categories first, then fill evenly across document types."""
    if len(df) <= target_total:
        return list(range(len(df)))

    rng = random.Random(seed)
    by_doc_type: dict[str, list[int]] = defaultdict(list)
    rare_indices: list[int] = []
    empty_indices: list[int] = []

    spans_series = df[spans_col].tolist()
    dt_series = df["document_type"].astype(str).tolist() if "document_type" in df.columns else ["doc"] * len(df)

    for idx, (sp_raw, dt) in enumerate(zip(spans_series, dt_series)):
        spv = _parse_spans(sp_raw)
        if not spv:
            empty_indices.append(idx)
            continue
        lbls = {str(s.get("label", "")).strip() for s in spv if isinstance(s, dict)}
        if any(r in lbls for r in rare_labels):
            rare_indices.append(idx)
        by_doc_type[dt].append(idx)

    chosen: list[int] = []
    chosen_set: set[int] = set()

    # Include rarest-first priority categories cleanly (without exceeding 45% rare quota)
    rare_cap = min(len(rare_indices), int(target_total * 0.45))
    by_rare_lbl: dict[str, list[int]] = defaultdict(list)
    for idx in rare_indices:
        spv = _parse_spans(spans_series[idx])
        lbls = {str(s.get("label", "")).strip() for s in spv if isinstance(s, dict)}
        for rlbl in rare_labels:
            if rlbl in lbls:
                by_rare_lbl[rlbl].append(idx)
                break
    for rlbl in rare_labels:
        bucket = by_rare_lbl.get(rlbl, [])
        rng.shuffle(bucket)
        for idx in bucket:
            if len(chosen) >= rare_cap:
                break
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
        if len(chosen) >= rare_cap:
            break

    # Round-robin across document_type buckets for maximum format diversity
    dt_keys = sorted(by_doc_type.keys())
    for dk in dt_keys:
        rng.shuffle(by_doc_type[dk])
    ptrs = {dk: 0 for dk in dt_keys}
    while len(chosen) < target_total:
        progressed = False
        for dk in dt_keys:
            bucket = by_doc_type[dk]
            p = ptrs[dk]
            while p < len(bucket) and bucket[p] in chosen_set:
                p += 1
            if p < len(bucket):
                chosen.append(bucket[p])
                chosen_set.add(bucket[p])
                p += 1
                progressed = True
                if len(chosen) >= target_total:
                    break
            ptrs[dk] = p
        if not progressed:
            break

    return chosen


def run_acquisition(
    pii_data_dir: Path = PII_DATA_DIR,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    """Execute Stage 2, Phase 2.2 dataset acquisition, integrity validation, dedup, and partition freeze."""
    t0 = time.perf_counter()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    free_gb = psutil.disk_usage(str(pii_data_dir.anchor or pii_data_dir)).free / (1024 ** 3)
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(f"Insufficient disk space on {pii_data_dir}: {free_gb:.2f} GiB free.")

    dirs = ensure_pii_workspace_dirs(pii_data_dir)
    raw_dir = dirs["raw"]
    interim_dir = dirs["interim"]
    reports_dir = dirs["reports"]

    api = HfApi()
    revisions: dict[str, str] = {}
    for sk, spec in SOURCE_SPECS.items():
        info = api.dataset_info(spec.dataset_name)
        revisions[sk] = str(info.sha or "main")

    # 1. Bounded raw downloads (using direct revision-pinned URLs; zero cache duplication)
    bytes_transferred = 0
    file_specs = [
        ("nemotron_pii", SOURCE_SPECS["nemotron_pii"].dataset_name, "data/train-00000-of-00001.parquet", raw_dir / "nemotron_pii" / "train.parquet"),
        ("nemotron_pii", SOURCE_SPECS["nemotron_pii"].dataset_name, "data/test-00000-of-00001.parquet", raw_dir / "nemotron_pii" / "test.parquet"),
        ("gretel_finance", SOURCE_SPECS["gretel_finance"].dataset_name, "data/English_train-00000-of-00001.parquet", raw_dir / "gretel_finance" / "English_train.parquet"),
        ("gretel_finance", SOURCE_SPECS["gretel_finance"].dataset_name, "data/English_test-00000-of-00001.parquet", raw_dir / "gretel_finance" / "English_test.parquet"),
        ("maskara_indian", SOURCE_SPECS["maskara_indian"].dataset_name, "data/template_disjoint_eval-00000-of-00001.parquet", raw_dir / "supplementary" / "maskara_template_disjoint_eval.parquet"),
    ]
    for sk, repo_id, rpath, local_dest in file_specs:
        rev = revisions[sk]
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/{rpath}"
        bytes_transferred += _download_with_retries(url, local_dest)
        if bytes_transferred > HARD_DOWNLOAD_CAP_BYTES:
            raise RuntimeError(f"Download exceeded {HARD_DOWNLOAD_CAP_BYTES} byte safety cap.")

        # Save README attribution locally cleanly
        readme_dest = local_dest.parent / "README.md"
        if not readme_dest.is_file():
            try:
                _download_with_retries(f"https://huggingface.co/datasets/{repo_id}/resolve/{rev}/README.md", readme_dest)
            except Exception:
                pass

    openpii_jsonl = raw_dir / "supplementary" / "openpii_1m_en_val.jsonl"
    bytes_transferred += _fetch_openpii_english_val(openpii_jsonl, target_rows=1000)
    try:
        _download_with_retries(
            f"https://huggingface.co/datasets/{SOURCE_SPECS['openpii_1m'].dataset_name}/resolve/{revisions['openpii_1m']}/README.md",
            raw_dir / "supplementary" / "openpii_1m_README.md",
        )
    except Exception:
        pass

    print(f"[ACQUIRE] Raw downloads verified ({bytes_transferred / (1024*1024):.2f} MiB newly transferred).")

    # 2. Load & determine held-out template document_types cleanly BEFORE selecting train vs test
    nem_tr_df = pd.read_parquet(raw_dir / "nemotron_pii" / "train.parquet")
    nem_te_df = pd.read_parquet(raw_dir / "nemotron_pii" / "test.parquet")
    gre_tr_df = pd.read_parquet(raw_dir / "gretel_finance" / "English_train.parquet")
    gre_te_df = pd.read_parquet(raw_dir / "gretel_finance" / "English_test.parquet")
    mas_df = pd.read_parquet(raw_dir / "supplementary" / "maskara_template_disjoint_eval.parquet")

    # Select deterministic held-out document_types (~15% of each source's document types) for test_template_heldout
    rng = random.Random(seed)
    nem_dts = sorted(set(nem_te_df["document_type"].dropna().astype(str)) & set(nem_tr_df["document_type"].dropna().astype(str)))
    rng.shuffle(nem_dts)
    nem_heldout_dts = set(nem_dts[: max(10, len(nem_dts) // 7)])

    gre_dts = sorted(set(gre_te_df["document_type"].dropna().astype(str)) & set(gre_tr_df["document_type"].dropna().astype(str)))
    rng.shuffle(gre_dts)
    gre_heldout_dts = set(gre_dts[: max(10, len(gre_dts) // 7)])

    heldout_doc_types_by_source = {
        "nemotron_pii": nem_heldout_dts,
        "gretel_finance": gre_heldout_dts,
    }

    # Filter out heldout doc types from train pools BEFORE selection so train stays clean
    nem_tr_clean = nem_tr_df[~nem_tr_df["document_type"].astype(str).isin(nem_heldout_dts)].reset_index(drop=True)
    gre_tr_clean = gre_tr_df[~gre_tr_df["document_type"].astype(str).isin(gre_heldout_dts)].reset_index(drop=True)

    # Identify verified candidate zero-PII negatives in Nemotron & Gretel
    def _zero_canonical_indices(df: pd.DataFrame, spans_col: str, sk: str) -> list[int]:
        idxs: list[int] = []
        for idx, spv in enumerate(df[spans_col].tolist()):
            parsed = _parse_spans(spv)
            has_canon = any(map_source_label(sk, str(s.get("label", "")))[0] is not None for s in parsed if isinstance(s, dict))
            if not has_canon:
                idxs.append(idx)
        return idxs

    nem_tr_neg_pool = _zero_canonical_indices(nem_tr_clean, "spans", "nemotron_pii")
    nem_te_neg_pool = _zero_canonical_indices(nem_te_df, "spans", "nemotron_pii")
    gre_tr_neg_pool = _zero_canonical_indices(gre_tr_clean, "pii_spans", "gretel_finance")
    gre_te_neg_pool = _zero_canonical_indices(gre_te_df, "pii_spans", "gretel_finance")

    print(
        f"[POOLS] Negatives available -> nem_tr={len(nem_tr_neg_pool)} nem_te={len(nem_te_neg_pool)} "
        f"gre_tr={len(gre_tr_neg_pool)} gre_te={len(gre_te_neg_pool)}"
    )

    # 3. Stratified deterministic sample selection aligned with Phase 2.2 targets
    # Boost Gretel rare classes (passport_number, credit_card_number, date_of_birth, iban, bban) cleanly
    nem_tr_sel = _select_stratified_rows(
        nem_tr_clean,
        source_key="nemotron_pii",
        target_total=14000,
        rare_labels=("date_of_birth", "credit_debit_card", "bank_routing_number", "swift_bic", "account_number", "ssn"),
        text_col="text",
        spans_col="spans",
        seed=seed,
    )
    # Nemotron test: mix in-domain + heldout doc types (2,500 total)
    nem_te_sel = _select_stratified_rows(
        nem_te_df,
        source_key="nemotron_pii",
        target_total=2500,
        rare_labels=("date_of_birth", "credit_debit_card", "bank_routing_number", "swift_bic", "account_number", "ssn"),
        text_col="text",
        spans_col="spans",
        seed=seed + 1,
    )
    gre_tr_sel = _select_stratified_rows(
        gre_tr_clean,
        source_key="gretel_finance",
        target_total=7000,
        rare_labels=("passport_number", "credit_card_number", "date_of_birth", "iban", "bban", "bank_routing_number", "ssn"),
        text_col="generated_text",
        spans_col="pii_spans",
        seed=seed + 2,
    )
    gre_te_sel = _select_stratified_rows(
        gre_te_df,
        source_key="gretel_finance",
        target_total=1500,
        rare_labels=("passport_number", "credit_card_number", "date_of_birth", "iban", "bban", "bank_routing_number", "ssn"),
        text_col="generated_text",
        spans_col="pii_spans",
        seed=seed + 3,
    )

    # Select non-overlapping negative samples cleanly up to 2,500 train/val + 500 test
    rng.shuffle(nem_tr_neg_pool)
    rng.shuffle(gre_tr_neg_pool)
    rng.shuffle(nem_te_neg_pool)
    rng.shuffle(gre_te_neg_pool)

    nem_tr_sel_set = set(nem_tr_sel)
    gre_tr_sel_set = set(gre_tr_sel)
    nem_te_sel_set = set(nem_te_sel)
    gre_te_sel_set = set(gre_te_sel)

    neg_tr_nem = [i for i in nem_tr_neg_pool if i not in nem_tr_sel_set][:1250]
    neg_tr_gre = [i for i in gre_tr_neg_pool if i not in gre_tr_sel_set][:1250]
    neg_te_nem = [i for i in nem_te_neg_pool if i not in nem_te_sel_set][:250]
    neg_te_gre = [i for i in gre_te_neg_pool if i not in gre_te_sel_set][:250]

    # Maskara template_disjoint_eval: pick 1,000 English/en-IN synthetic stress rows (deterministic)
    mas_en = mas_df[mas_df["locale"].astype(str).isin(["en-IN", "en-US"])].reset_index(drop=True)
    mas_idxs = list(range(len(mas_en)))
    rng.shuffle(mas_idxs)
    mas_idxs = mas_idxs[:1000]

    # 4. Validate every selected record strictly with half-open [start, end) verification
    raw_manifest_rows: list[dict[str, Any]] = []
    validated_records: list[dict[str, Any]] = []
    excluded_records: list[dict[str, str]] = []
    val_counters_by_src: dict[str, Counter[str]] = defaultdict(Counter)
    acquired_per_src: Counter[str] = Counter()

    def _process_batch(
        rows_iter,
        *,
        source_key: str,
        raw_rel_path: str,
        official_split: str,
        origin_type: str = "synthetic",
    ) -> None:
        for seq_idx, row in rows_iter:
            acquired_per_src[source_key] += 1
            if source_key == "nemotron_pii":
                src_id = str(row["uid"])
                txt = row["text"]
                anns = _parse_spans(row["spans"])
                dt = str(row.get("document_type") or "unknown")
                dom = str(row.get("domain") or "unknown")
                loc = str(row.get("locale") or "us")
                tgrp = f"nemotron:{dt}"
                did = f"nem_{official_split[:2]}_{src_id[:16]}_{seq_idx}"
            elif source_key == "gretel_finance":
                src_id = str(row.get("index", seq_idx))
                txt = row["generated_text"]
                anns = _parse_spans(row["pii_spans"])
                dt = str(row.get("document_type") or "unknown")
                dom = str(row.get("domain") or "finance")
                loc = "en"
                tgrp = f"gretel:{dt}:{row.get('expanded_type', '')}"
                did = f"gre_{official_split[:2]}_{src_id}_{seq_idx}"
            elif source_key == "openpii_1m":
                src_id = str(row.get("uid", seq_idx))
                txt = row["source_text"]
                anns = _parse_spans(row["privacy_mask"])
                dt = "general_mixed"
                dom = "openpii_general"
                loc = str(row.get("region") or "en")
                tgrp = f"openpii:{loc}:{seq_idx}"
                did = f"opi_te_{src_id[:16]}_{seq_idx}"
            else:  # maskara_indian
                src_id = str(row.get("id", seq_idx))
                txt = row["text"]
                anns = _parse_spans(row["entities"])
                dt = str(row.get("domain") or "indian_mixed")
                dom = str(row.get("domain") or "indian_mixed")
                loc = str(row.get("locale") or "en-IN")
                tgrp = f"maskara:{row.get('template_family', dt)}"
                did = f"mas_te_{src_id[:16]}_{seq_idx}"

            rec, excl_reason, st_stats = validate_and_map_record(
                document_id=did,
                source_key=source_key,
                source_doc_id=src_id,
                text=txt,
                raw_annotations=anns,
                official_split=official_split,
                document_type=dt,
                domain=dom,
                locale=loc,
                template_group=tgrp,
                origin_type=origin_type,
            )
            for k, v in st_stats.items():
                val_counters_by_src[source_key][k] += v

            raw_manifest_rows.append(
                {
                    "document_id": did,
                    "source_doc_id": src_id,
                    "dataset_name": SOURCE_SPECS[source_key].dataset_name,
                    "dataset_revision": revisions[source_key],
                    "official_split": official_split,
                    "language": "en",
                    "document_type": dt,
                    "origin_type": origin_type,
                    "template_group": tgrp,
                    "raw_location": raw_rel_path,
                    "text_length": len(txt) if isinstance(txt, str) else 0,
                    "raw_annotation_count": len(anns),
                    "record_checksum": _sha256_text(f"{source_key}|{src_id}|{len(txt) if isinstance(txt, str) else 0}"),
                    "text_checksum": _sha256_text(txt) if isinstance(txt, str) else "",
                    "license_reference": SOURCE_SPECS[source_key].license_name,
                    "acquisition_status": "validated" if rec is not None else f"excluded:{excl_reason}",
                }
            )
            if rec is not None:
                validated_records.append(rec)
            else:
                val_counters_by_src[source_key][f"excluded_{excl_reason}"] += 1
                excluded_records.append({"document_id": did, "source_key": source_key, "exclusion_reason": str(excl_reason)})

    _process_batch(
        ((i, nem_tr_clean.iloc[i]) for i in (nem_tr_sel + neg_tr_nem)),
        source_key="nemotron_pii",
        raw_rel_path="raw/nemotron_pii/train.parquet",
        official_split="train",
    )
    _process_batch(
        ((i, nem_te_df.iloc[i]) for i in (nem_te_sel + neg_te_nem)),
        source_key="nemotron_pii",
        raw_rel_path="raw/nemotron_pii/test.parquet",
        official_split="test",
    )
    _process_batch(
        ((i, gre_tr_clean.iloc[i]) for i in (gre_tr_sel + neg_tr_gre)),
        source_key="gretel_finance",
        raw_rel_path="raw/gretel_finance/English_train.parquet",
        official_split="train",
    )
    _process_batch(
        ((i, gre_te_df.iloc[i]) for i in (gre_te_sel + neg_te_gre)),
        source_key="gretel_finance",
        raw_rel_path="raw/gretel_finance/English_test.parquet",
        official_split="test",
    )

    with openpii_jsonl.open("r", encoding="utf-8") as f:
        openpii_rows = [(idx, json.loads(ln)) for idx, ln in enumerate(f) if ln.strip()]
    _process_batch(
        iter(openpii_rows),
        source_key="openpii_1m",
        raw_rel_path="raw/supplementary/openpii_1m_en_val.jsonl",
        official_split="validation",
    )
    _process_batch(
        ((i, mas_en.iloc[i]) for i in mas_idxs),
        source_key="maskara_indian",
        raw_rel_path="raw/supplementary/maskara_template_disjoint_eval.parquet",
        official_split="template_disjoint_eval",
    )

    peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    # 5. Deduplication & isolated splitting
    surviving, dup_excluded, dup_summary = deduplicate_and_partition_records(
        validated_records,
        heldout_doc_types_by_source=heldout_doc_types_by_source,
        seed=seed,
    )
    all_excluded = excluded_records + dup_excluded

    # 6. Write outputs cleanly outside Git
    # 6a. raw/manifest.csv
    manifest_csv_path = raw_dir / "manifest.csv"
    man_cols = list(raw_manifest_rows[0].keys())
    with manifest_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_cols)
        w.writeheader()
        w.writerows(raw_manifest_rows)

    # 6b. interim/validated_records.parquet
    val_df = pd.DataFrame(surviving)
    parquet_path = interim_dir / "validated_records.parquet"
    pq.write_table(pa.Table.from_pandas(val_df, preserve_index=False), parquet_path, compression="zstd")

    # 6c. interim/splits.csv
    splits_path = interim_dir / "splits.csv"
    splits_df = val_df[["document_id", "source_key", "split", "eval_tags_json", "document_type", "template_group", "is_negative", "official_split"]]
    splits_df.to_csv(splits_path, index=False)

    # 6d. reports/excluded_records.csv
    excl_path = reports_dir / "excluded_records.csv"
    with excl_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["document_id", "source_key", "exclusion_reason"])
        w.writeheader()
        w.writerows(all_excluded)

    # 7. Compute exact coverage, partition integrity, and statistics
    entity_occ_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    entity_docs_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    entity_occ_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    span_lengths_by_cat: dict[str, list[int]] = defaultdict(list)
    unsupported_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    source_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    neg_by_split: Counter[str] = Counter()
    multi_ent_docs = 0

    for rec in surviving:
        sp = rec["split"]
        sk = rec["source_key"]
        split_counts[sp] += 1
        source_split_counts[sk][sp] += 1
        if rec["is_negative"]:
            neg_by_split[sp] += 1

        cspans = json.loads(rec["canonical_spans_json"])
        uspans = json.loads(rec["unsupported_spans_json"])
        doc_cats: set[str] = set()
        for c in cspans:
            lb = c["label"]
            entity_occ_by_split[sp][lb] += 1
            entity_occ_by_source[sk][lb] += 1
            span_lengths_by_cat[lb].append(int(c["length"]))
            doc_cats.add(lb)
        for lb in doc_cats:
            entity_docs_by_split[sp][lb] += 1
        if len(doc_cats) >= 2:
            multi_ent_docs += 1
        for u in uspans:
            unsupported_counts[f"{sk}:{u['source_label']}"] += 1

    # Combined independent test summary across non-train/non-val partitions
    test_splits = ("test_in_domain", "test_template_heldout", "test_source_heldout", "test_indian_stress")
    entity_matrix: dict[str, dict[str, Any]] = {}
    for cat in PII_ENTITY_TYPES:
        tr_c = entity_occ_by_split["train"][cat]
        va_c = entity_occ_by_split["validation"][cat]
        te_c = sum(entity_occ_by_split[tsp][cat] for tsp in test_splits)
        supp_srcs = sum(1 for sk in SOURCE_SPECS if entity_occ_by_source[sk][cat] > 0)
        entity_matrix[cat] = {
            "train_occurrences": tr_c,
            "validation_occurrences": va_c,
            "test_occurrences_total": te_c,
            "test_in_domain": entity_occ_by_split["test_in_domain"][cat],
            "test_template_heldout": entity_occ_by_split["test_template_heldout"][cat],
            "test_source_heldout": entity_occ_by_split["test_source_heldout"][cat],
            "test_indian_stress": entity_occ_by_split["test_indian_stress"][cat],
            "supporting_sources": supp_srcs,
            "meets_min_500_100_150": (tr_c >= 500 and va_c >= 100 and te_c >= 150),
            "span_char_len_median": int(np.median(span_lengths_by_cat[cat])) if span_lengths_by_cat[cat] else 0,
        }

    # Partition leakage invariants audit
    split_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for rec in surviving:
        sp = rec["split"]
        split_sets[sp]["doc_ids"].add(rec["document_id"])
        split_sets[sp]["text_sha"].add(rec["text_sha256"])
        split_sets[sp]["tpl_sha"].add(rec["template_sha256"])
        if rec["split"] == "test_template_heldout" or rec["split"] in ("train", "validation"):
            split_sets[sp]["doc_types"].add(f"{rec['source_key']}:{rec['document_type']}")

    train_text_overlap_test = sum(
        len(split_sets["train"]["text_sha"] & split_sets[tsp]["text_sha"])
        for tsp in test_splits
    )
    train_tpl_overlap_test = sum(
        len(split_sets["train"]["tpl_sha"] & split_sets[tsp]["tpl_sha"])
        for tsp in test_splits
    )
    train_dt_overlap_tpl_test = len(
        split_sets["train"]["doc_types"] & split_sets["test_template_heldout"]["doc_types"]
    )
    partition_integrity = {
        "train_test_exact_text_overlap": train_text_overlap_test,
        "train_test_template_sha_overlap": train_tpl_overlap_test,
        "train_test_template_heldout_doc_type_overlap": train_dt_overlap_tpl_test,
        "leakage_verified_clean": (train_text_overlap_test == 0 and train_tpl_overlap_test == 0 and train_dt_overlap_tpl_test == 0),
        "split_counts": dict(split_counts),
    }
    assert partition_integrity["leakage_verified_clean"] is True

    # Storage sizes
    def _dir_size_mb(p: Path) -> float:
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024), 2)

    raw_size_mb = _dir_size_mb(raw_dir)
    interim_size_mb = _dir_size_mb(interim_dir)

    # Token/sequence feasibility estimates for Phase 2.4
    train_rows = [r for r in surviving if r["split"] == "train"]
    train_words = sum(r["word_count"] for r in train_rows)
    train_chars = sum(r["text_length"] for r in train_rows)
    approx_wordpiece_tokens = int(train_words * 1.45)  # WordPiece subword multiplier estimate
    stride_eff = max(1, DEFAULT_PII_MAX_SEQ_LENGTH - 2 - DEFAULT_PII_STRIDE_TOKENS)
    est_train_windows = sum(
        max(1, math.ceil(max(1, (r["word_count"] * 1.45)) / stride_eff))
        for r in train_rows
    )

    # 8. Freeze independent test manifest (no raw text/entities inside)
    frozen_test_records = [
        {
            "document_id": r["document_id"],
            "source_key": r["source_key"],
            "split": r["split"],
            "document_type": r["document_type"],
            "template_group": r["template_group"],
            "text_sha256": r["text_sha256"],
            "annotations_sha256": r["annotations_sha256"],
        }
        for r in surviving
        if r["split"] in test_splits
    ]
    raw_man_sha = _sha256_file(manifest_csv_path)
    splits_sha = _sha256_file(splits_path)
    parquet_sha = _sha256_file(parquet_path)

    frozen_payload = {
        "schema_version": SCHEMA_VERSION,
        "mapping_spec_version": MAPPING_SPEC_VERSION,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_revisions": revisions,
        "raw_manifest_sha256": raw_man_sha,
        "splits_csv_sha256": splits_sha,
        "validated_parquet_sha256": parquet_sha,
        "test_partition_counts": {k: split_counts[k] for k in test_splits},
        "total_frozen_test_documents": len(frozen_test_records),
        "test_records": frozen_test_records,
    }
    frozen_test_path = reports_dir / "frozen_test_manifest.json"
    frozen_test_path.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
    frozen_test_sha = _sha256_file(frozen_test_path)

    fingerprints = {
        "raw_manifest_csv_sha256": raw_man_sha,
        "splits_csv_sha256": splits_sha,
        "validated_records_parquet_sha256": parquet_sha,
        "frozen_test_manifest_sha256": frozen_test_sha,
        "source_revisions": revisions,
    }

    # Write all required reports cleanly
    (reports_dir / "source_registry.json").write_text(
        json.dumps(
            {
                sk: {
                    "dataset_name": s.dataset_name,
                    "publisher": s.publisher,
                    "source_url": s.source_url,
                    "revision": revisions[sk],
                    "license": s.license_name,
                    "academic_permitted": s.academic_permitted,
                    "origin_type": s.origin_type,
                    "offset_convention": s.offset_convention,
                    "supported_canonical": list(s.supported_canonical),
                    "unannotated_canonical": list(s.unannotated_canonical),
                    "suitable_for_full_training": s.suitable_for_full_training,
                    "empty_spans_reliable_negative": s.empty_spans_reliable_negative,
                    "phase23_supervision_note": s.phase23_supervision_note,
                }
                for sk, s in SOURCE_SPECS.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    acq_report = {
        "acquired_per_source": dict(acquired_per_src),
        "eligible_per_source": {sk: sum(source_split_counts[sk].values()) for sk in SOURCE_SPECS},
        "source_split_breakdown": {sk: dict(cnt) for sk, cnt in source_split_counts.items()},
        "network_transferred_mb": round(bytes_transferred / (1024 * 1024), 2),
        "raw_storage_mb": raw_size_mb,
        "interim_storage_mb": interim_size_mb,
        "total_storage_mb": round(raw_size_mb + interim_size_mb, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    (reports_dir / "acquisition_report.json").write_text(json.dumps(acq_report, indent=2), encoding="utf-8")
    (reports_dir / "annotation_validation_report.json").write_text(
        json.dumps({k: dict(v) for k, v in val_counters_by_src.items()}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "entity_coverage_report.json").write_text(
        json.dumps(
            {
                "entity_matrix": entity_matrix,
                "unsupported_annotation_counts_top30": dict(unsupported_counts.most_common(30)),
                "documents_with_multi_entity_categories": multi_ent_docs,
                "verified_negatives_by_split": dict(neg_by_split),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (reports_dir / "duplicate_detection_report.json").write_text(json.dumps(dup_summary, indent=2), encoding="utf-8")
    (reports_dir / "partition_integrity_report.json").write_text(json.dumps(partition_integrity, indent=2), encoding="utf-8")
    (reports_dir / "dataset_fingerprints.json").write_text(json.dumps(fingerprints, indent=2), encoding="utf-8")

    top_doc_types = Counter(r["document_type"] for r in surviving).most_common(20)
    stats_payload = {
        "total_eligible_documents": len(surviving),
        "split_counts": dict(split_counts),
        "verified_negatives_total": sum(neg_by_split.values()),
        "verified_negatives_by_split": dict(neg_by_split),
        "document_char_len_p50": int(np.median([r["text_length"] for r in surviving])),
        "document_char_len_p95": int(np.percentile([r["text_length"] for r in surviving], 95)),
        "document_word_len_p50": int(np.median([r["word_count"] for r in surviving])),
        "document_word_len_p95": int(np.percentile([r["word_count"] for r in surviving], 95)),
        "top_document_types": dict(top_doc_types),
        "preliminary_training_estimates": {
            "train_documents": len(train_rows),
            "train_total_words": train_words,
            "train_total_chars": train_chars,
            "estimated_subword_tokens": approx_wordpiece_tokens,
            "estimated_384_stride64_windows": est_train_windows,
            "estimated_tokenized_arrow_mb": round(est_train_windows * 0.008, 1),
            "note": "Preliminary estimates before Phase 2.3 DistilBERT WordPiece tokenization.",
        },
    }
    (reports_dir / "dataset_statistics.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # 9. Lightweight visualizations (aggregate counts only, zero PII values)
    _generate_phase22_plots(reports_dir, source_split_counts, entity_matrix, surviving, neg_by_split, top_doc_types)

    final_summary = {
        "acquisition": acq_report,
        "duplicates": dup_summary,
        "partition_integrity": partition_integrity,
        "entity_matrix": entity_matrix,
        "statistics": stats_payload,
        "frozen_test_manifest_sha256": frozen_test_sha,
    }
    print("=== Phase 2.2 PII Dataset Acquisition & Integrity Complete ===")
    print(json.dumps(final_summary, indent=2))
    return final_summary


def _generate_phase22_plots(
    reports_dir: Path,
    source_split_counts: dict[str, Counter[str]],
    entity_matrix: dict[str, dict[str, Any]],
    surviving: list[dict[str, Any]],
    neg_by_split: Counter[str],
    top_doc_types: list[tuple[str, int]],
) -> None:
    # 1. Source Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    srcs = list(source_split_counts.keys())
    vals = [sum(source_split_counts[s].values()) for s in srcs]
    ax.bar(srcs, vals, color="#0d6efd")
    ax.set_ylabel("Eligible Documents")
    ax.set_title("Stage 2 Eligible PII Documents by Source")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(reports_dir / "source_distribution.png", dpi=140)
    plt.close(fig)

    # 2. Entity Frequency by Partition
    fig, ax = plt.subplots(figsize=(10, 5))
    cats = list(PII_ENTITY_TYPES)
    x = np.arange(len(cats))
    w = 0.26
    ax.bar(x - w, [entity_matrix[c]["train_occurrences"] for c in cats], w, label="Train", color="#0d6efd")
    ax.bar(x, [entity_matrix[c]["validation_occurrences"] for c in cats], w, label="Validation", color="#198754")
    ax.bar(x + w, [entity_matrix[c]["test_occurrences_total"] for c in cats], w, label="Independent Tests", color="#fd7e14")
    ax.set_yscale("log")
    ax.set_ylabel("Annotated Entity Spans (log scale)")
    ax.set_title("Canonical PII Entity Occurrences by Split")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "entity_frequency_by_partition.png", dpi=140)
    plt.close(fig)

    # 3. Document Word Length Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    wcounts = [min(1200, r["word_count"]) for r in surviving]
    ax.hist(wcounts, bins=35, color="#6f42c1", alpha=0.85)
    ax.set_xlabel("Word Count (capped at 1200)")
    ax.set_ylabel("Documents")
    ax.set_title("Stage 2 Document Length Distribution")
    plt.tight_layout()
    plt.savefig(reports_dir / "document_length_distribution.png", dpi=140)
    plt.close(fig)

    # 4. Top Document Types & Verified Negatives
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    dts = [d[0][:24] for d in top_doc_types[:10]]
    dvals = [d[1] for d in top_doc_types[:10]]
    axes[0].barh(dts[::-1], dvals[::-1], color="#20c997")
    axes[0].set_title("Top 10 Document Genres")
    axes[0].set_xlabel("Documents")

    nsplits = ["train", "validation", "test_in_domain", "test_template_heldout"]
    axes[1].bar(nsplits, [neg_by_split[s] for s in nsplits], color="#6c757d")
    axes[1].set_title("Verified Zero-PII Negative Documents")
    axes[1].set_ylabel("Documents")
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=18, ha="right")
    plt.tight_layout()
    plt.savefig(reports_dir / "document_types_and_negatives.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and validate Stage 2 PII datasets.")
    parser.add_argument("--pii-data-dir", type=Path, default=PII_DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_acquisition(pii_data_dir=args.pii_data_dir, seed=args.seed)


if __name__ == "__main__":
    main()
