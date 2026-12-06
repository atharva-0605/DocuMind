"""Comprehensive integrity, leakage, and isolation tests for Version 3 dataset expansion (Phase 1.7.2)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ml.config import DATA_DIR, DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS, V3_DATA_DIR
from ml.expand_data_v3 import MANIFEST_V3_COLUMNS
from ml.preprocess import DOCUMENTS_COLUMNS, EXCLUDED_COLUMNS, SPLITS_COLUMNS, _normalized_for_dedup
from ml.preprocess_v3 import V2_LOCKED_SPLITS, _check_v3_against_v2

ALLOWED_LABELS = set(DOCUMENT_CLASSES) | {UNKNOWN_CLASS}
ALLOWED_FORMATS = {".pdf", ".jpg", ".jpeg", ".png"}


def _read_csv(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    assert path.is_file(), f"Missing file: {path}"
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = tuple(reader.fieldnames or ())
        return cols, list(reader)


def test_v2_dataset_and_models_preserved_untouched() -> None:
    """Verify V2 dataset counts and active V2 model manifest remain completely intact."""
    _, v2_manifest = _read_csv(DATA_DIR / "manifest.csv")
    _, v2_docs = _read_csv(DATA_DIR / "processed" / "documents.csv")
    _, v2_splits = _read_csv(DATA_DIR / "processed" / "splits.csv")
    _, v2_excluded = _read_csv(DATA_DIR / "processed" / "excluded.csv")

    assert len(v2_manifest) == 1402
    assert len(v2_docs) == 1326
    assert len(v2_splits) == 1326
    assert len(v2_excluded) == 76

    active = json.loads((MODELS_DIR / "active_model.json").read_text(encoding="utf-8"))
    assert active["active_model_version"] == "v2"


def test_v3_manifest_schema_files_and_storage_budget() -> None:
    """Verify manifest_v3.csv schema, file existence, SHA-256 uniqueness, and <= 2 GiB cap."""
    assert V3_DATA_DIR.is_dir()
    assert V3_DATA_DIR != DATA_DIR

    cols, rows = _read_csv(V3_DATA_DIR / "manifest_v3.csv")
    assert cols == MANIFEST_V3_COLUMNS
    assert len(rows) >= 2100

    hashes: list[str] = []
    doc_ids: list[str] = []
    new_bytes = 0

    for r in rows:
        doc_ids.append(r["doc_id"])
        hashes.append(r["sha256"])
        assert len(r["sha256"]) == 64
        assert r["document_class"] in ALLOWED_LABELS
        assert r["origin_type"].strip() != ""
        assert r["license"].strip() != ""

        resolved = (V3_DATA_DIR / r["local_file_path"]).resolve()
        assert resolved.is_file(), f"Missing file for {r['doc_id']}: {resolved}"
        assert resolved.suffix.lower() in ALLOWED_FORMATS
        assert resolved.stat().st_size > 0

        if r["doc_id"].startswith("v3_"):
            assert int(r["file_size_bytes"]) == resolved.stat().st_size
            new_bytes += int(r["file_size_bytes"])

    assert len(doc_ids) == len(set(doc_ids)), "Duplicate doc_id in manifest_v3.csv"
    assert len(hashes) == len(set(hashes)), "Duplicate SHA-256 in manifest_v3.csv"
    assert 0 < new_bytes <= 2 * 1024 * 1024 * 1024


def test_v3_processed_schemas_and_v2_split_preservation() -> None:
    """Verify processed V3 CSV schemas and exact preservation of all 1,326 V2 splits."""
    v3_proc = V3_DATA_DIR / "processed"
    d_cols, v3_docs = _read_csv(v3_proc / "documents.csv")
    s_cols, v3_splits = _read_csv(v3_proc / "splits.csv")
    e_cols, v3_excluded = _read_csv(v3_proc / "excluded.csv")

    assert d_cols == DOCUMENTS_COLUMNS
    assert s_cols == SPLITS_COLUMNS
    assert e_cols == EXCLUDED_COLUMNS

    doc_ids = [r["document_id"] for r in v3_docs]
    split_ids = [r["document_id"] for r in v3_splits]
    assert len(doc_ids) == len(set(doc_ids))
    assert set(doc_ids) == set(split_ids)

    _, v2_splits = _read_csv(DATA_DIR / "processed" / "splits.csv")
    v2_split_map = {r["document_id"]: r["split"] for r in v2_splits}
    v3_split_map = {r["document_id"]: r["split"] for r in v3_splits}

    for did, sp in v2_split_map.items():
        assert did in v3_split_map, f"Locked V2 document {did} dropped from V3!"
        assert v3_split_map[did] == sp, f"Locked V2 split altered for {did}"
        assert sp in V2_LOCKED_SPLITS


def test_v3_leakage_isolation_and_unknown_separation() -> None:
    """Verify zero group/template/text leakage and strict Unknown & origin rules."""
    _, manifest_rows = _read_csv(V3_DATA_DIR / "manifest_v3.csv")
    manifest_by_id = {r["doc_id"]: r for r in manifest_rows}
    _, docs = _read_csv(V3_DATA_DIR / "processed" / "documents.csv")
    _, splits = _read_csv(V3_DATA_DIR / "processed" / "splits.csv")

    # 1. Exact text uniqueness
    text_hashes = [
        hashlib.sha256(_normalized_for_dedup(d["cleaned_text"]).encode("utf-8")).hexdigest()
        for d in docs
    ]
    assert len(text_hashes) == len(set(text_hashes)), "Exact normalized text duplicates in V3 documents.csv"
    assert all(d["cleaned_text"].strip() != "" for d in docs)

    # 2. Unknown isolation, origin checks, and group/template isolation
    train_groups: set[str] = set()
    eval_groups: set[str] = set()
    fatura_tpl_splits: dict[str, set[str]] = defaultdict(set)
    irs_fam_splits: dict[str, set[str]] = defaultdict(set)

    for r in splits:
        did = r["document_id"]
        lbl = r["label"]
        gid = r["group_id"]
        sp = r["split"]
        m = manifest_by_id[did]

        if lbl == UNKNOWN_CLASS:
            assert sp.startswith("unknown_"), f"Unknown leaked into {sp}"
        else:
            assert not sp.startswith("unknown_"), f"Known class placed into {sp}"

        if "train" in sp:
            train_groups.add(gid)
        else:
            eval_groups.add(gid)

        if "FATURA2" in m["source_dataset"]:
            assert m["origin_type"] == "synthetic"
            assert sp in ("train_additional", "test_fresh_synthetic")
            fatura_tpl_splits[m["template_group"]].add(sp)

        if "IRS" in m["source_dataset"]:
            irs_fam_splits[m["template_group"]].add(sp)

    assert len(train_groups & eval_groups) == 0, "group_id leakage between train and eval splits!"
    for tpl, sps in fatura_tpl_splits.items():
        assert len(sps) == 1, f"FATURA2 template {tpl} crossed splits: {sps}"
    for fam, sps in irs_fam_splits.items():
        assert len(sps) == 1, f"IRS family {fam} crossed splits: {sps}"


def test_v3_fresh_eval_coverage_and_resumebench_locked() -> None:
    """Verify fresh eval coverage targets, ResumeBench lock, and fresh_eval_manifest.json."""
    _, splits = _read_csv(V3_DATA_DIR / "processed" / "splits.csv")
    _, manifest_rows = _read_csv(V3_DATA_DIR / "manifest_v3.csv")

    fresh_genuine = Counter(r["label"] for r in splits if r["split"] == "test_fresh_genuine")
    fresh_synthetic = Counter(r["label"] for r in splits if r["split"] == "test_fresh_synthetic")
    fresh_unknown = sum(1 for r in splits if r["split"] == "unknown_test_fresh")

    assert fresh_genuine["Receipt"] >= 30
    assert fresh_genuine["Letter"] >= 30
    assert fresh_genuine["Form"] >= 30
    assert fresh_synthetic["Invoice"] >= 35
    assert fresh_unknown >= 100

    # Resume must add 0 new docs and preserve all 7 ResumeBench docs in test_genuine
    new_resumes = [r for r in manifest_rows if r["doc_id"].startswith("v3_") and r["document_class"] == "Resume"]
    assert len(new_resumes) == 0

    split_map = {r["document_id"]: r["split"] for r in splits}
    rb_rows = [r for r in manifest_rows if "ResumeBench" in r["source_dataset"]]
    assert len(rb_rows) == 7
    assert all(split_map[r["doc_id"]] == "test_genuine" for r in rb_rows)

    fresh_json = json.loads((V3_DATA_DIR / "processed" / "fresh_eval_manifest.json").read_text(encoding="utf-8"))
    assert fresh_json["fresh_eval_total"] == sum(fresh_json["counts_by_split"].values())
    assert fresh_json["counts_by_split"]["unknown_test_fresh"] == fresh_unknown

    # Verify PII masking on cleaned texts and DocLayNet isolation from fresh unknown test
    assert not any(
        "DocLayNet" in m["source_dataset"]
        for m in [next(row for row in manifest_rows if row["doc_id"] == r["document_id"]) for r in splits if r["split"] == "unknown_test_fresh"]
    )
    email_leak = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    assert not any(email_leak.search(d["cleaned_text"]) for d in _read_csv(V3_DATA_DIR / "processed" / "documents.csv")[1])


def test_v3_dedup_never_displaces_locked_v2() -> None:
    """Unit test proving V3 candidates duplicating or colliding with V2 docs are excluded without harming V2."""
    v2_records = [
        {
            "document_id": "rec_00001",
            "label": "Receipt",
            "source_name": "CORD",
            "group_id": "cord:1",
            "original_split": "train",
            "cleaned_text": "Coffee Shop Total 12.50 USD Cash Thank You",
            "extraction_method": "ocr_image",
            "data_origin": "genuine",
        }
    ]
    v3_candidates = [
        {
            "document_id": "v3_rec_90001",
            "label": "Receipt",
            "source_name": "SROIE",
            "group_id": "sroie:90001",
            "original_split": "test",
            "cleaned_text": "coffee shop total 12.50 usd cash thank you",
            "extraction_method": "ocr_image",
            "data_origin": "genuine",
        },
        {
            "document_id": "v3_rec_90002",
            "label": "Receipt",
            "source_name": "SROIE",
            "group_id": "cord:1",
            "original_split": "test",
            "cleaned_text": "Completely distinct hardware store invoice receipt total 99.00",
            "extraction_method": "ocr_image",
            "data_origin": "genuine",
        },
        {
            "document_id": "v3_rec_90003",
            "label": "Receipt",
            "source_name": "SROIE",
            "group_id": "sroie:90003",
            "original_split": "test",
            "cleaned_text": "Petron Fuel Station Petrol RON95 Amount 45.00 MYR Receipt",
            "extraction_method": "ocr_image",
            "data_origin": "genuine",
        },
    ]
    kept, excl = _check_v3_against_v2(v3_candidates, v2_records)
    assert [r["document_id"] for r in kept] == ["v3_rec_90003"]
    assert len(excl) == 2
    assert {e["exclusion_reason"] for e in excl} == {"v2_exact_text_duplicate", "v2_group_collision"}
