"""Budget-bounded selective dataset acquisition for DocuSafe AI Version 3 (Phase 1.7.2).

Preserves E:/DocuSafe_Data_V2 completely unmodified while writing newly acquired raw files,
a unified V3 manifest (referencing V2 rows cleanly without duplicating V2 raw files), and
detailed acquisition diagnostics under E:/DocuSafe_Data_V3.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pymupdf
from PIL import Image

from ml.config import DATA_DIR, UNKNOWN_CLASS, V3_DATA_DIR
from ml.download_data import (
    BROWSER_UA,
    CLASS_FOLDER,
    BudgetExceededError,
    BudgetTracker,
    _hf_rows,
    _sample_hf_offsets,
    fetch_bytes,
    fetch_json,
    validate_document_bytes,
)

SEED = 42
MAX_WORKERS = 2
V3_DOWNLOAD_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard ceiling
MAX_PDF_PAGES = 20

MANIFEST_V3_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "source_dataset",
    "upstream_source",
    "source_document_id",
    "source_url",
    "local_file_path",
    "document_class",
    "document_subtype",
    "origin_type",
    "language",
    "country_or_region",
    "official_split",
    "source_group",
    "organization_group",
    "template_group",
    "original_document_group",
    "license",
    "usage_restrictions",
    "privacy_status",
    "acquisition_timestamp",
    "file_size_bytes",
    "sha256",
    "proposed_partition",
    "eligibility_status",
)

V3_EXPANSION_TARGETS: dict[str, int] = {
    "Receipt": 350,
    "Invoice": 120,
    "Resume": 0,
    "Letter": 80,
    "Form": 65,
    UNKNOWN_CLASS: 200,
}

# Reconciled partition targets for newly acquired V3 documents.
V3_PARTITION_QUOTAS: dict[str, dict[str, int]] = {
    "sroie": {"train_additional": 250, "val_additional_known": 50, "test_fresh_genuine": 50},
    "fatura2": {"train_additional": 80, "test_fresh_synthetic": 40},
    "fec_ao": {"train_additional": 35, "val_additional_known": 15, "test_fresh_genuine": 30},
    "irs_forms": {"train_additional": 28, "val_additional_known": 12, "test_fresh_genuine": 35},
    "cuad": {"unknown_val_additional": 30, "unknown_test_fresh": 50},
    "panhapich_bank": {"unknown_val_additional": 25, "unknown_test_fresh": 35},
    "publaynet": {"unknown_val_additional": 25, "unknown_test_fresh": 35},
}


@dataclass(frozen=True)
class V3Candidate:
    """Metadata and fetch target for one candidate Version 3 document."""

    collector_key: str
    source_dataset: str
    upstream_source: str
    source_document_id: str
    source_url: str
    document_class: str
    document_subtype: str
    origin_type: str
    language: str
    country_or_region: str
    official_split: str
    source_group: str
    organization_group: str
    template_group: str
    original_document_group: str
    license_name: str
    usage_restrictions: str
    privacy_status: str
    proposed_partition: str
    fetch_url: str
    user_agent: str = BROWSER_UA
    request_delay: float = 0.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _image_thumb_sig(data: bytes) -> str | None:
    """Compute a compact resolution-invariant 16x16 grayscale thumbnail digest for image overlap checks."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            gray = img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
            pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
            mean = sum(pixels) / max(1, len(pixels))
            bits = "".join("1" if p >= mean else "0" for p in pixels)
            return hashlib.sha1(bits.encode("ascii")).hexdigest()[:16]
    except Exception:
        return None


def _v2_subtype_and_meta(row: dict[str, str]) -> dict[str, str]:
    """Map existing V2 manifest metadata cleanly into V3 structured manifest columns."""
    from ml.preprocess import classify_data_origin

    src = row["source_name"]
    origin = classify_data_origin(src)
    subtype = "other"
    upstream = src
    lang = "en"
    region = "US"
    privacy = "verified_low_pii"
    usage = row.get("usage_status", "")

    if "katanaml" in src:
        subtype, upstream = "katanaml_synthetic_invoice", "katanaml-org/invoices-donut-data-v1"
        privacy = "synthetic_zero_pii"
    elif "drew-ipp" in src:
        subtype, upstream = "drew_ipp_synthetic_invoice", "drew-ipp/invoice-extraction-benchmark"
        privacy = "synthetic_zero_pii"
    elif "Company-document-dataset-v2 (invoice)" in src:
        subtype, upstream, region = "company_v2_b2b_invoice", "AyoubChLin/Company-document-dataset-v2", "US/UK"
        privacy = "synthetic_zero_pii"
    elif "Company-document-dataset-v2 (receipt)" in src:
        subtype, upstream, region = "company_v2_b2b_receipt", "AyoubChLin/Company-document-dataset-v2", "US/UK"
        privacy = "synthetic_zero_pii"
    elif "consolidated_receipt_dataset" in src:
        subtype, upstream, lang, region = "cord_v1_pos_receipt", "Voxel51/consolidated_receipt_dataset", "en+id", "ID"
        privacy = "public_pos_receipts"
    elif "synthetic-receipts-ocr" in src:
        subtype, upstream = "synthetic_us_retail_receipt", "albertobarnabo/synthetic-receipts-ocr"
        privacy = "synthetic_zero_pii"
    elif "resume-parsing-vision" in src:
        subtype, upstream, region = "synthetic_vision_resume", "sukhrobnurali/resume-parsing-vision", "Global"
        privacy = "synthetic_zero_pii"
    elif "LithiVR/Resumes" in src:
        subtype, upstream, region = "placeholder_dev_resume", "LithiVR/Resumes", "Global"
        privacy = "public_template"
    elif "ResumeBench" in src:
        subtype, upstream, region = "real_anonymized_resume", "Careerflow/ResumeBench", "Global"
        privacy = "anonymized_by_upstream"
    elif "SEC EDGAR" in src:
        subtype, upstream = "sec_staff_upload_letter", "SEC EDGAR UPLOAD"
        privacy = "public_government_filing"
    elif "Federal Reserve" in src:
        subtype, upstream = "fed_sr_supervision_letter", "Board of Governors of the Federal Reserve System"
        privacy = "public_government_work"
    elif "OPM" in src:
        subtype, upstream = "opm_standard_optional_form", "U.S. Office of Personnel Management"
        privacy = "blank_government_form"
    elif "US_tax_forms_donut" in src:
        subtype, upstream = "nist_sd2_synthetic_1040_form", "hyturing/US_tax_forms_donut"
        privacy = "synthetic_tax_form"
    elif "CommonForms" in src:
        subtype, upstream, region = "commonforms_web_form", "jbarrow/CommonForms", "Global"
        privacy = "public_web_forms"
    elif "DocLayNet" in src:
        subtype = f"doclaynet_{row.get('group_id', '').split(':')[0] or 'other'}"
        upstream, region = "docling-project/DocLayNet-v1.2", "Global"
        privacy = "public_layout_corpus"

    return {
        "document_subtype": subtype,
        "upstream_source": upstream,
        "origin_type": origin,
        "language": lang,
        "country_or_region": region,
        "usage_restrictions": usage,
        "privacy_status": privacy,
    }


def load_v2_baseline(v2_dir: Path, v3_dir: Path) -> tuple[list[dict[str, str]], dict]:
    """Import all V2 manifest records by relative reference without duplicating V2 raw files."""
    manifest_path = v2_dir / "manifest.csv"
    splits_path = v2_dir / "processed" / "splits.csv"
    excluded_path = v2_dir / "processed" / "excluded.csv"

    with splits_path.open("r", encoding="utf-8", newline="") as f:
        v2_splits = {r["document_id"]: r["split"] for r in csv.DictReader(f)}
    with excluded_path.open("r", encoding="utf-8", newline="") as f:
        v2_excluded = {r["document_id"]: r["exclusion_reason"] for r in csv.DictReader(f)}

    v2_rows: list[dict[str, str]] = []
    seen_sha256: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()
    seen_groups: set[str] = set()
    cord_v2_thumb_sigs: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            did = raw["document_id"]
            src_file = v2_dir / raw["file_path"]
            rel_from_v3 = Path(os.path.relpath(src_file, v3_dir)).as_posix()
            fsize = str(src_file.stat().st_size if src_file.is_file() else 0)
            acq_ts = datetime.fromtimestamp(src_file.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if src_file.is_file() else ""
            meta = _v2_subtype_and_meta(raw)
            gid = raw["group_id"]
            org_group = gid.split(":")[0] if ":" in gid else raw["source_name"]

            if did in v2_splits:
                proposed_part = v2_splits[did]
                elig = "v2_eligible"
            else:
                reason = v2_excluded.get(did, "v2_excluded")
                proposed_part = "excluded"
                elig = f"v2_excluded:{reason}"

            v2_rows.append(
                {
                    "doc_id": did,
                    "source_dataset": raw["source_name"],
                    "upstream_source": meta["upstream_source"],
                    "source_document_id": raw["source_sample_id"],
                    "source_url": raw["source_url"],
                    "local_file_path": rel_from_v3,
                    "document_class": raw["label"],
                    "document_subtype": meta["document_subtype"],
                    "origin_type": meta["origin_type"],
                    "language": meta["language"],
                    "country_or_region": meta["country_or_region"],
                    "official_split": raw["original_split"],
                    "source_group": raw["source_name"],
                    "organization_group": org_group,
                    "template_group": gid,
                    "original_document_group": gid,
                    "license": raw["license"],
                    "usage_restrictions": meta["usage_restrictions"],
                    "privacy_status": meta["privacy_status"],
                    "acquisition_timestamp": acq_ts,
                    "file_size_bytes": fsize,
                    "sha256": raw["sha256"],
                    "proposed_partition": proposed_part,
                    "eligibility_status": elig,
                }
            )
            seen_sha256.add(raw["sha256"])
            seen_keys.add((raw["source_name"], raw["source_sample_id"]))
            seen_groups.add(gid)

            # Build perceptual thumbnail index for existing V2 CORD receipts to block re-encoded overlap.
            if "consolidated_receipt" in raw["source_name"] and src_file.is_file():
                sig = _image_thumb_sig(src_file.read_bytes())
                if sig:
                    cord_v2_thumb_sigs.add(sig)

    return v2_rows, {
        "seen_sha256": seen_sha256,
        "seen_keys": seen_keys,
        "seen_groups": seen_groups,
        "cord_thumb_sigs": cord_v2_thumb_sigs,
    }


class V3ManifestStore:
    """Thread-safe resumable store for E:/DocuSafe_Data_V3/manifest_v3.csv."""

    def __init__(self, v2_dir: Path, v3_dir: Path) -> None:
        self.v2_dir = v2_dir
        self.v3_dir = v3_dir
        self.manifest_path = v3_dir / "manifest_v3.csv"
        self._lock = threading.Lock()
        self.rows: list[dict[str, str]] = []
        self.seen_sha256: set[str] = set()
        self.seen_keys: set[tuple[str, str]] = set()
        self.seen_doc_ids: set[str] = set()
        self.cord_thumb_sigs: set[str] = set()
        self.new_counts_by_collector_part: Counter[tuple[str, str]] = Counter()
        self.new_counts_by_class: Counter[str] = Counter()
        self._next_v3_idx = 1
        self._load_initial()

    def _load_initial(self) -> None:
        v2_rows, v2_idx = load_v2_baseline(self.v2_dir, self.v3_dir)
        self.seen_sha256.update(v2_idx["seen_sha256"])
        self.seen_keys.update(v2_idx["seen_keys"])
        self.cord_thumb_sigs.update(v2_idx["cord_thumb_sigs"])

        if self.manifest_path.is_file():
            existing_by_id: dict[str, dict[str, str]] = {}
            with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    did = row.get("doc_id", "")
                    if not did:
                        continue
                    resolved = (self.v3_dir / row["local_file_path"]).resolve()
                    if not resolved.is_file() or resolved.stat().st_size == 0:
                        continue
                    existing_by_id[did] = row

            # Ensure all V2 baseline rows stay exact while preserving resumed V3 additions.
            v2_ids = {r["doc_id"] for r in v2_rows}
            self.rows = list(v2_rows)
            for row in existing_by_id.values():
                if row["doc_id"] not in v2_ids:
                    self.rows.append(row)
        else:
            self.rows = list(v2_rows)

        v2_id_set = {r["doc_id"] for r in v2_rows}
        for row in self.rows:
            did = row["doc_id"]
            self.seen_doc_ids.add(did)
            self.seen_sha256.add(row["sha256"])
            self.seen_keys.add((row["source_dataset"], row["source_document_id"]))
            if did not in v2_id_set:
                m = re.search(r"(\d+)$", did)
                if m:
                    self._next_v3_idx = max(self._next_v3_idx, int(m.group(1)) + 1)
                self.new_counts_by_class[row["document_class"]] += 1
                ckey = self._infer_collector_key(row["source_dataset"])
                self.new_counts_by_collector_part[(ckey, row["proposed_partition"])] += 1

    @staticmethod
    def _infer_collector_key(src: str) -> str:
        if "SROIE" in src:
            return "sroie"
        if "cord-v2" in src or "consolidated_receipt" in src:
            return "cord_v2"
        if "FATURA2" in src:
            return "fatura2"
        if "FEC" in src:
            return "fec_ao"
        if "IRS" in src:
            return "irs_forms"
        if "cuad" in src.lower():
            return "cuad"
        if "bank-statement" in src.lower():
            return "panhapich_bank"
        if "publaynet" in src.lower():
            return "publaynet"
        return "other"

    def has_sample(self, source_dataset: str, source_document_id: str) -> bool:
        with self._lock:
            return (source_dataset, source_document_id) in self.seen_keys

    def collector_partition_count(self, collector_key: str, partition: str) -> int:
        with self._lock:
            return self.new_counts_by_collector_part[(collector_key, partition)]

    def add_new_document(self, cand: V3Candidate, data: bytes, fmt: str, sha256: str) -> bool:
        with self._lock:
            if (cand.source_dataset, cand.source_document_id) in self.seen_keys:
                return False
            if sha256 in self.seen_sha256:
                return False
            quota = V3_PARTITION_QUOTAS.get(cand.collector_key, {}).get(cand.proposed_partition, 0)
            if self.new_counts_by_collector_part[(cand.collector_key, cand.proposed_partition)] >= quota:
                return False

            # Visual thumbnail duplicate check specifically for CORD against V2 CORD
            if cand.collector_key == "cord_v2":
                sig = _image_thumb_sig(data)
                if sig and sig in self.cord_thumb_sigs:
                    return False
                if sig:
                    self.cord_thumb_sigs.add(sig)

            folder = self.v3_dir / "raw" / CLASS_FOLDER[cand.document_class]
            folder.mkdir(parents=True, exist_ok=True)
            prefix = CLASS_FOLDER[cand.document_class][:3]
            doc_id = f"v3_{prefix}_{self._next_v3_idx:05d}"
            while doc_id in self.seen_doc_ids:
                self._next_v3_idx += 1
                doc_id = f"v3_{prefix}_{self._next_v3_idx:05d}"
            self._next_v3_idx += 1

            dest = folder / f"{doc_id}.{fmt}"
            dest.write_bytes(data)
            rel_path = dest.relative_to(self.v3_dir).as_posix()

            row = {
                "doc_id": doc_id,
                "source_dataset": cand.source_dataset,
                "upstream_source": cand.upstream_source,
                "source_document_id": cand.source_document_id,
                "source_url": cand.source_url,
                "local_file_path": rel_path,
                "document_class": cand.document_class,
                "document_subtype": cand.document_subtype,
                "origin_type": cand.origin_type,
                "language": cand.language,
                "country_or_region": cand.country_or_region,
                "official_split": cand.official_split,
                "source_group": cand.source_group,
                "organization_group": cand.organization_group,
                "template_group": cand.template_group,
                "original_document_group": cand.original_document_group,
                "license": cand.license_name,
                "usage_restrictions": cand.usage_restrictions,
                "privacy_status": cand.privacy_status,
                "acquisition_timestamp": _now_iso(),
                "file_size_bytes": str(len(data)),
                "sha256": sha256,
                "proposed_partition": cand.proposed_partition,
                "eligibility_status": "v3_acquired",
            }
            self.rows.append(row)
            self.seen_doc_ids.add(doc_id)
            self.seen_keys.add((cand.source_dataset, cand.source_document_id))
            self.seen_sha256.add(sha256)
            self.new_counts_by_class[cand.document_class] += 1
            self.new_counts_by_collector_part[(cand.collector_key, cand.proposed_partition)] += 1
            return True

    def save(self) -> None:
        with self._lock:
            self.v3_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.manifest_path.with_suffix(".csv.tmp")
            with tmp.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=MANIFEST_V3_COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows)
            os.replace(tmp, self.manifest_path)


def _validate_v3_bytes(
    data: bytes,
    require_pdf_text: bool = False,
    doc_class: str = "",
    check_english_pdf: bool = False,
) -> tuple[str, str, str | None]:
    """Validate format, readability, PDF page ceiling (<=20), and optional text readability.

    Returns (status_ok_or_reason, fmt, sha256).
    """
    from ml.preprocess import clean_and_mask_text, evaluate_text_quality

    base = validate_document_bytes(data)
    if base is None:
        return "corrupt_or_unsupported", "", None
    fmt, digest = base
    if fmt == "pdf":
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
            try:
                if len(doc) > MAX_PDF_PAGES:
                    return "exceeds_20_pages", fmt, None
                if require_pdf_text:
                    txt = "\n\n".join((p.get_text("text") or "") for p in doc).strip()
                    alnum = sum(1 for c in txt if c.isalnum())
                    if alnum < 40:
                        return "insufficient_native_pdf_text", fmt, None
                    if check_english_pdf and doc_class:
                        if evaluate_text_quality(clean_and_mask_text(txt), doc_class) is not None:
                            return "failed_english_or_quality", fmt, None
            finally:
                doc.close()
        except Exception:
            return "corrupt_pdf", fmt, None
    elif len(data) < 3500:
        return "tiny_or_blank_image", fmt, None
    return "ok", fmt, digest


# ---------------------------------------------------------------------------
# V3 Verified Collectors
# ---------------------------------------------------------------------------

def collect_sroie_receipts(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    src = "jsdnrs/ICDAR2019-SROIE"
    url = f"https://huggingface.co/datasets/{src}"
    cands: list[V3Candidate] = []
    # Official train (626 rows) -> 200 train_additional + 50 val_additional_known (+ buffer)
    train_items: list[V3Candidate] = []
    for off, length in _sample_hf_offsets(626, 440, 50, rng):
        rows = _hf_rows(src, "default", "train", off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            row = item["row"]
            words = row.get("words") or []
            img = row.get("image") or {}
            if len(words) < 8 or not img.get("src"):
                continue
            sid = str(row.get("key") or f"train_{item['row_idx']}")
            train_items.append(
                V3Candidate(
                    collector_key="sroie",
                    source_dataset=src,
                    upstream_source="ICDAR 2019 RRC Task 1 (SROIE)",
                    source_document_id=sid,
                    source_url=url,
                    document_class="Receipt",
                    document_subtype="sroie_retail_thermal_receipt",
                    origin_type="genuine",
                    language="en",
                    country_or_region="MY",
                    official_split="train",
                    source_group="sroie",
                    organization_group=f"sroie_merchant_{sid}",
                    template_group=f"sroie:{sid}",
                    original_document_group=f"sroie:train_{sid}",
                    license_name="CC-BY-4.0 (NOTICE) / ICDAR Academic",
                    usage_restrictions="academic_and_attribution_verify_logos",
                    privacy_status="public_pos_merchant_receipts",
                    proposed_partition="train_additional",
                    fetch_url=img["src"],
                )
            )
    rng.shuffle(train_items)
    for idx, c in enumerate(train_items[:420]):
        part = "val_additional_known" if idx < 60 else "train_additional"
        cands.append(V3Candidate(**{**c.__dict__, "proposed_partition": part}))

    # Official test (361 rows) -> 50 test_fresh_genuine (+ small buffer)
    test_items: list[V3Candidate] = []
    for off, length in _sample_hf_offsets(361, 100, 40, rng):
        rows = _hf_rows(src, "default", "test", off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            row = item["row"]
            img = row.get("image") or {}
            if not img.get("src"):
                continue
            sid = str(row.get("key") or f"test_{item['row_idx']}")
            test_items.append(
                V3Candidate(
                    collector_key="sroie",
                    source_dataset=src,
                    upstream_source="ICDAR 2019 RRC Task 1 (SROIE)",
                    source_document_id=f"test_{sid}",
                    source_url=url,
                    document_class="Receipt",
                    document_subtype="sroie_retail_thermal_receipt",
                    origin_type="genuine",
                    language="en",
                    country_or_region="MY",
                    official_split="test",
                    source_group="sroie",
                    organization_group=f"sroie_test_merchant_{sid}",
                    template_group=f"sroie_test:{sid}",
                    original_document_group=f"sroie:test_{sid}",
                    license_name="CC-BY-4.0 (NOTICE) / ICDAR Academic",
                    usage_restrictions="academic_and_attribution_verify_logos",
                    privacy_status="public_pos_merchant_receipts",
                    proposed_partition="test_fresh_genuine",
                    fetch_url=img["src"],
                )
            )
    rng.shuffle(test_items)
    cands.extend(test_items[:70])
    return cands


def collect_cord_v2_unused(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    """Collect unused CORD receipts strictly from train split (train_additional only)."""
    src = "Voxel51/consolidated_receipt_dataset"
    url = f"https://huggingface.co/datasets/{src}"
    cands: list[V3Candidate] = []
    for off, length in _sample_hf_offsets(800, 180, 40, rng):
        rows = _hf_rows(src, "default", "train", off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            row = item["row"]
            img = row.get("image") or {}
            if not img.get("src"):
                continue
            ridx = str(item["row_idx"])
            cands.append(
                V3Candidate(
                    collector_key="cord_v2",
                    source_dataset=src,
                    upstream_source="NAVER Clova CORD v1 (Voxel51 Mirror)",
                    source_document_id=f"train_{ridx}",
                    source_url=url,
                    document_class="Receipt",
                    document_subtype="cord_v1_pos_receipt_unused",
                    origin_type="genuine",
                    language="en+id",
                    country_or_region="ID",
                    official_split="train",
                    source_group="cord",
                    organization_group=f"cord_v1_merchant_{ridx}",
                    template_group=f"cord_v1:train_{ridx}",
                    original_document_group=f"cord_v1_v3:train_{ridx}",
                    license_name="CC-BY-4.0",
                    usage_restrictions="commercial_allowed_with_attribution",
                    privacy_status="public_pos_receipts",
                    proposed_partition="train_additional",
                    fetch_url=img["src"],
                )
            )
            if len(cands) >= 120:
                return cands
    return cands


def collect_fatura2_invoices(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    """Collect FATURA2 synthetic invoices with strict bounding-box layout template isolation."""
    src = "mathieu1256/FATURA2-invoices"
    url = f"https://huggingface.co/datasets/{src}"

    def _layout_sig(row: dict) -> str:
        b4 = tuple(tuple(round(v / 25) for v in box) for box in (row.get("bboxes") or [])[:4])
        t2 = tuple((row.get("tokens") or [])[:2])
        return hashlib.sha1(repr((b4, t2)).encode("utf-8")).hexdigest()[:10]

    train_pool: list[tuple[str, dict]] = []
    for off, length in _sample_hf_offsets(8600, 320, 60, rng):
        for item in _hf_rows(src, "default", "train", off, length, tracker):
            row = item["row"]
            if (row.get("image") or {}).get("src"):
                train_pool.append((_layout_sig(row), {"row_idx": item["row_idx"], "row": row}))

    test_pool: list[tuple[str, dict]] = []
    for off, length in _sample_hf_offsets(1400, 220, 60, rng):
        for item in _hf_rows(src, "default", "test", off, length, tracker):
            row = item["row"]
            if (row.get("image") or {}).get("src"):
                test_pool.append((_layout_sig(row), {"row_idx": item["row_idx"], "row": row}))

    # Partition discovered template layout clusters cleanly: ~30% held out exclusively for test_fresh_synthetic.
    all_sigs = sorted({s for s, _ in train_pool} | {s for s, _ in test_pool})
    rng.shuffle(all_sigs)
    n_test_sigs = max(8, round(0.32 * len(all_sigs)))
    test_sigs = set(all_sigs[:n_test_sigs])
    train_sigs = set(all_sigs[n_test_sigs:])

    cands: list[V3Candidate] = []
    train_filtered = [(s, it) for s, it in train_pool if s in train_sigs]
    test_filtered = [(s, it) for s, it in test_pool if s in test_sigs]
    rng.shuffle(train_filtered)
    rng.shuffle(test_filtered)

    for split_name, part_name, pool, cap in [
        ("train", "train_additional", train_filtered, 100),
        ("test", "test_fresh_synthetic", test_filtered, 55),
    ]:
        for sig, item in pool[:cap]:
            row = item["row"]
            sid = str(row.get("id") or f"{split_name}_{item['row_idx']}")
            cands.append(
                V3Candidate(
                    collector_key="fatura2",
                    source_dataset=src,
                    upstream_source="FATURA2 Synthetic Multi-Template Invoices (Zenodo 10371464)",
                    source_document_id=f"{split_name}_{sid}",
                    source_url=url,
                    document_class="Invoice",
                    document_subtype="fatura2_synthetic_template_invoice",
                    origin_type="synthetic",
                    language="en",
                    country_or_region="Multi",
                    official_split=split_name,
                    source_group="fatura2",
                    organization_group=f"fatura2_tpl_{sig}",
                    template_group=f"fatura2:tpl_{sig}",
                    original_document_group=f"fatura2:{split_name}_{sid}",
                    license_name="CC-BY-4.0",
                    usage_restrictions="commercial_allowed_with_attribution_synthetic_only",
                    privacy_status="synthetic_faker_zero_pii",
                    proposed_partition=part_name,
                    fetch_url=row["image"]["src"],
                )
            )
    return cands


def collect_fec_advisory_opinions(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    """Collect genuine U.S. FEC Final Advisory Opinion PDFs (17 U.S.C. § 105 Public Domain)."""
    src = "FEC Advisory Opinions (Final Opinions)"
    portal = "https://www.fec.gov/data/legal/advisory-opinions/"
    api_base = "https://api.open.fec.gov/v1/legal/search/?type=advisory_opinions&hits_returned=50&api_key=DEMO_KEY"

    recent_pool: list[V3Candidate] = []
    older_pool: list[V3Candidate] = []
    seen_aos: set[str] = set()

    for from_hit in (0, 50, 100, 150, 200, 250):
        data = fetch_json(f"{api_base}&from_hit={from_hit}", tracker, user_agent=BROWSER_UA)
        aos = list(data.get("advisory_opinions", []))  # type: ignore[union-attr]
        if not aos:
            break
        for ao in aos:
            ao_no = str(ao.get("no") or "").strip()
            if not ao_no or ao_no in seen_aos:
                continue
            final_url = None
            for doc in ao.get("documents", []):
                if "final opinion" in (doc.get("category") or "").lower() and (doc.get("url") or "").lower().endswith(".pdf"):
                    final_url = doc["url"]
                    break
            if not final_url:
                continue
            if final_url.startswith("/"):
                final_url = f"https://www.fec.gov{final_url}"
            seen_aos.add(ao_no)

            m_yr = re.match(r"(\d{4})-", ao_no)
            yr = int(m_yr.group(1)) if m_yr else 2020
            ao_name = str(ao.get("name") or ao_no).strip()
            cand = V3Candidate(
                collector_key="fec_ao",
                source_dataset=src,
                upstream_source="U.S. Federal Election Commission (openFEC API)",
                source_document_id=f"FEC_AO_{ao_no}",
                source_url=portal,
                document_class="Letter",
                document_subtype="fec_advisory_opinion_final_letter",
                origin_type="genuine",
                language="en",
                country_or_region="US",
                official_split="unspecified",
                source_group="fec_ao",
                organization_group=f"fec_ao_req_{re.sub(r'[^a-z0-9]+', '_', ao_name.lower()).strip('_')[:40]}",
                template_group="fec_advisory_opinion_letter",
                original_document_group=f"fec_ao:{ao_no}",
                license_name="Public Domain (17 U.S.C. 105)",
                usage_restrictions="public_domain_unrestricted",
                privacy_status="public_federal_legal_letter",
                proposed_partition="test_fresh_genuine" if yr >= 2023 else "train_additional",
                fetch_url=final_url,
                request_delay=0.1,
            )
            if yr >= 2023:
                recent_pool.append(cand)
            else:
                older_pool.append(cand)

    rng.shuffle(recent_pool)
    rng.shuffle(older_pool)
    cands: list[V3Candidate] = []
    cands.extend(recent_pool[:42])  # test_fresh_genuine (2023-2026)
    for idx, c in enumerate(older_pool[:70]):
        part = "val_additional_known" if idx < 22 else "train_additional"
        cands.append(V3Candidate(**{**c.__dict__, "proposed_partition": part}))
    return cands


def collect_irs_blank_forms(
    tracker: BudgetTracker,
    rng: random.Random,
    locked_family_partitions: dict[str, str] | None = None,
) -> list[V3Candidate]:
    """Collect diverse English blank IRS PDF forms grouped strictly by root form family."""
    src = "U.S. IRS Public Blank Forms"
    portal = "https://www.irs.gov/forms-instructions"
    queries = [
        "1040", "1099", "1098", "1065", "1120", "W-", "941", "940", "990",
        "88", "4506", "2848", "5498", "SS-4", "706", "89", "392", "255",
        "1041", "1042", "5329", "882", "886", "4868", "880", "883", "884", "885",
    ]
    found: dict[str, tuple[str, str]] = {}

    # Seed from main forms page + productNumber picklist queries
    try:
        main_html = fetch_bytes(portal, tracker, user_agent=BROWSER_UA).decode("utf-8", errors="replace")
        for fn in re.findall(r"/pub/irs-pdf/(f[a-z0-9_-]+\.pdf)", main_html, re.I):
            low = fn.lower()
            if not low.endswith("sp.pdf"):
                found[low] = (f"https://www.irs.gov/pub/irs-pdf/{fn}", fn)
    except Exception:
        pass

    non_english_markers = (
        "spanish", "korean", "russian", "vietnamese", "haitian", "creole",
        "chinese", "tagalog", "polish", "arabic", "farsi", "french", "portuguese",
        "nepali", "somali", "bengali", "gujarati", "khmer", "japanese", "italian",
    )
    non_en_suffixes = ("sp.pdf", "ois.pdf", "spb.pdf", "ko.pdf", "ru.pdf", "ht.pdf", "vi.pdf", "vn.pdf", "zh.pdf", "ch.pdf", "pl.pdf", "ar.pdf", "guj.pdf", "bn.pdf", "km.pdf", "ja.pdf", "it.pdf", "fr.pdf")

    for q in queries:
        u = f"https://apps.irs.gov/app/picklist/list/formsPublications.html?value={urllib.parse.quote(q)}&criteria=productNumber&resultsPerPage=200"
        try:
            html = fetch_bytes(u, tracker, user_agent=BROWSER_UA).decode("utf-8", errors="replace")
        except Exception:
            continue
        for url, fn, title in re.findall(r'<a[^>]+href="([^"]*pub/irs-pdf/(f[a-z0-9_-]+\.pdf))"[^>]*>([^<]+)</a>', html, re.I):
            low = fn.lower()
            tlow = title.lower()
            if any(m in tlow for m in non_english_markers) or low.endswith(non_en_suffixes):
                continue
            if low.endswith("s.pdf") and re.search(r"(?:es|sp|e|a|c|r|1|2)s\.pdf$", low):
                continue
            full_u = urllib.parse.urljoin("https://www.irs.gov", url)
            found.setdefault(low, (full_u, title.strip()))

    # Group strictly by root form family so schedules/variants stay in one split
    families: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for fn, (url, title) in sorted(found.items()):
        stem = Path(fn).stem.lower()
        m = re.match(r"^f(\d{3,4}|w\d+|ss\d+|\d{2})", stem)
        fam = f"irs_fam:{m.group(1)}" if m else f"irs_fam:{stem}"
        families[fam].append((fn, url, title))

    locked = locked_family_partitions or {}
    fam_keys = [fk for fk in sorted(families.keys()) if fk not in locked]
    rng.shuffle(fam_keys)
    # Allocate unlocked form families cleanly while preserving any existing locked family splits
    cands: list[V3Candidate] = []
    buckets: dict[str, list[str]] = {"test_fresh_genuine": [], "train_additional": [], "val_additional_known": []}
    for fk, part in locked.items():
        if fk in families and part in buckets:
            buckets[part].append(fk)
    for i, fk in enumerate(fam_keys):
        mod = i % 13
        if mod < 6:
            buckets["test_fresh_genuine"].append(fk)
        elif mod < 11:
            buckets["train_additional"].append(fk)
        else:
            buckets["val_additional_known"].append(fk)

    for part, fks in buckets.items():
        # Cap at max 2 forms per family so 65 forms span many distinct IRS form series
        pool: list[tuple[str, str, str, str]] = []
        for fk in fks:
            items = list(families[fk])
            rng.shuffle(items)
            for fn, url, title in items[:3]:
                pool.append((fk, fn, url, title))
        for fk, fn, url, title in pool:
            cands.append(
                V3Candidate(
                    collector_key="irs_forms",
                    source_dataset=src,
                    upstream_source="U.S. Internal Revenue Service (irs.gov)",
                    source_document_id=Path(fn).stem.lower(),
                    source_url=portal,
                    document_class="Form",
                    document_subtype="irs_blank_tax_compliance_form",
                    origin_type="genuine",
                    language="en",
                    country_or_region="US",
                    official_split="unspecified",
                    source_group="irs_forms",
                    organization_group="irs",
                    template_group=fk,
                    original_document_group=fk,
                    license_name="Public Domain (17 U.S.C. 105)",
                    usage_restrictions="public_domain_unrestricted",
                    privacy_status="blank_government_form_zero_pii",
                    proposed_partition=part,
                    fetch_url=url,
                )
            )
    return cands


def collect_cuad_contracts(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    src = "theatticusproject/cuad"
    url = f"https://huggingface.co/datasets/{src}"
    tree = fetch_json(
        f"https://huggingface.co/api/datasets/{src}/tree/main/CUAD_v1/full_contract_pdf?recursive=true",
        tracker,
    )
    # Pre-filter PDFs <= 450 KB so we rarely hit >20 page contracts while preserving diversity
    pdfs = [x for x in tree if isinstance(x, dict) and x.get("path", "").lower().endswith(".pdf") and int(x.get("size", 9999999)) <= 450_000]  # type: ignore[union-attr]
    rng.shuffle(pdfs)

    # Deduplicate by company filing prefix so each company appears at most once
    seen_companies: set[str] = set()
    selected: list[tuple[str, str]] = []
    for item in pdfs:
        path = item["path"]
        fname = Path(path).name
        comp = fname.split("_", 1)[0].lower()
        if comp in seen_companies:
            continue
        seen_companies.add(comp)
        selected.append((comp, path))
        if len(selected) >= 115:
            break

    cands: list[V3Candidate] = []
    for idx, (comp, path) in enumerate(selected):
        part = "unknown_val_additional" if idx < 42 else "unknown_test_fresh"
        encoded = "/".join(urllib.parse.quote(seg) for seg in path.split("/"))
        cands.append(
            V3Candidate(
                collector_key="cuad",
                source_dataset=src,
                upstream_source="The Atticus Project CUAD v1",
                source_document_id=Path(path).stem,
                source_url=url,
                document_class=UNKNOWN_CLASS,
                document_subtype="cuad_commercial_contract",
                origin_type="genuine",
                language="en",
                country_or_region="US/Multi",
                official_split="unspecified",
                source_group="cuad",
                organization_group=f"cuad_{comp}",
                template_group=f"cuad:{Path(path).parts[-2]}",
                original_document_group=f"cuad:{comp}",
                license_name="CC-BY-4.0",
                usage_restrictions="commercial_allowed_with_attribution",
                privacy_status="public_sec_contract_exhibits",
                proposed_partition=part,
                fetch_url=f"https://huggingface.co/datasets/{src}/resolve/main/{encoded}",
            )
        )
    return cands


def collect_panhapich_bank_statements(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    src = "Panhapich/bank-statement-structure-recognition"
    url = f"https://huggingface.co/datasets/{src}"
    pool: list[V3Candidate] = []
    for off, length in _sample_hf_offsets(15120, 110, 40, rng):
        rows = _hf_rows(src, "default", "train", off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            img = item["row"].get("image") or {}
            if not img.get("src"):
                continue
            ridx = str(item["row_idx"])
            pool.append(
                V3Candidate(
                    collector_key="panhapich_bank",
                    source_dataset=src,
                    upstream_source="Panhapich Synthetic ReportLab Bank Statements",
                    source_document_id=f"train_{ridx}",
                    source_url=url,
                    document_class=UNKNOWN_CLASS,
                    document_subtype="synthetic_bank_statement",
                    origin_type="synthetic",
                    language="en",
                    country_or_region="Multi",
                    official_split="train",
                    source_group="panhapich_bank",
                    organization_group=f"bank_stmt_{ridx}",
                    template_group="panhapich_reportlab_bank_statement",
                    original_document_group=f"bank_stmt:{ridx}",
                    license_name="MIT",
                    usage_restrictions="commercial_allowed",
                    privacy_status="synthetic_reportlab_zero_pii",
                    proposed_partition="unknown_test_fresh",
                    fetch_url=img["src"],
                )
            )
            if len(pool) >= 85:
                break
        if len(pool) >= 85:
            break

    rng.shuffle(pool)
    cands: list[V3Candidate] = []
    for idx, c in enumerate(pool):
        part = "unknown_val_additional" if idx < 35 else "unknown_test_fresh"
        cands.append(V3Candidate(**{**c.__dict__, "proposed_partition": part}))
    return cands


def collect_publaynet_articles(tracker: BudgetTracker, rng: random.Random) -> list[V3Candidate]:
    src = "jordanparker6/publaynet"
    url = f"https://huggingface.co/datasets/{src}"
    cands: list[V3Candidate] = []
    for split, total, target_part, cap in [
        ("train", 16140, "unknown_val_additional", 35),
        ("validation", 11245, "unknown_test_fresh", 50),
    ]:
        picked: list[V3Candidate] = []
        for off, length in _sample_hf_offsets(total, cap + 20, 35, rng):
            rows = _hf_rows(src, "default", split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                img = row.get("image") or {}
                if not img.get("src"):
                    continue
                pid = str(row.get("id") or f"{split}_{item['row_idx']}")
                picked.append(
                    V3Candidate(
                        collector_key="publaynet",
                        source_dataset=src,
                        upstream_source="IBM PubLayNet / PubMed Central Commercial Open Access",
                        source_document_id=f"{split}_{pid}",
                        source_url=url,
                        document_class=UNKNOWN_CLASS,
                        document_subtype="publaynet_scientific_article_page",
                        origin_type="genuine",
                        language="en",
                        country_or_region="Global",
                        official_split=split,
                        source_group="publaynet",
                        organization_group=f"pmc_doc_{pid}",
                        template_group="publaynet_pmc_journal",
                        original_document_group=f"publaynet:{split}_{pid}",
                        license_name="CDLA-Permissive-1.0 / CC-BY PMC OA",
                        usage_restrictions="commercial_allowed_with_attribution",
                        privacy_status="open_access_published_articles",
                        proposed_partition=target_part,
                        fetch_url=img["src"],
                    )
                )
                if len(picked) >= cap:
                    break
            if len(picked) >= cap:
                break
        cands.extend(picked)
    return cands


# ---------------------------------------------------------------------------
# Acquisition Orchestrator
# ---------------------------------------------------------------------------

def _download_one_v3(
    cand: V3Candidate,
    store: V3ManifestStore,
    tracker: BudgetTracker,
    skip_stats: Counter[str],
    stats_lock: threading.Lock,
) -> bool:
    quota = V3_PARTITION_QUOTAS.get(cand.collector_key, {}).get(cand.proposed_partition, 0)
    if store.collector_partition_count(cand.collector_key, cand.proposed_partition) >= quota:
        return False
    if store.has_sample(cand.source_dataset, cand.source_document_id):
        return False
    if cand.request_delay > 0:
        time.sleep(cand.request_delay)

    raw_bytes = fetch_bytes(cand.fetch_url, tracker, user_agent=cand.user_agent)
    require_pdf_text = cand.collector_key in ("fec_ao", "irs_forms", "cuad")
    status, fmt, digest = _validate_v3_bytes(
        raw_bytes,
        require_pdf_text=require_pdf_text,
        doc_class=cand.document_class,
        check_english_pdf=(cand.collector_key == "irs_forms"),
    )
    if status != "ok" or not digest:
        with stats_lock:
            skip_stats[f"{cand.collector_key}:{status}"] += 1
        tracker.record_corrupt()
        return False

    added = store.add_new_document(cand, raw_bytes, fmt, digest)
    if not added:
        tracker.record_duplicate()
    return added


def run_v3_acquisition(
    v2_data_dir: Path = DATA_DIR,
    v3_data_dir: Path = V3_DATA_DIR,
    budget_bytes: int = V3_DOWNLOAD_BUDGET_BYTES,
) -> dict:
    t0 = time.monotonic()
    rng = random.Random(SEED)
    tracker = BudgetTracker(budget_bytes)
    store = V3ManifestStore(v2_data_dir, v3_data_dir)
    for folder in CLASS_FOLDER.values():
        (v3_data_dir / "raw" / folder).mkdir(parents=True, exist_ok=True)
    (v3_data_dir / "processed").mkdir(parents=True, exist_ok=True)

    skip_stats: Counter[str] = Counter()
    stats_lock = threading.Lock()
    failed_collectors: list[str] = []
    budget_hit = False

    locked_irs = {
        r["template_group"]: r["proposed_partition"]
        for r in store.rows
        if r["doc_id"].startswith("v3_") and "IRS" in r["source_dataset"]
    }
    collectors: list[tuple[str, Callable[[], list[V3Candidate]]]] = [
        ("sroie", lambda: collect_sroie_receipts(tracker, rng)),
        ("fatura2", lambda: collect_fatura2_invoices(tracker, rng)),
        ("fec_ao", lambda: collect_fec_advisory_opinions(tracker, rng)),
        ("irs_forms", lambda: collect_irs_blank_forms(tracker, rng, locked_irs)),
        ("cuad", lambda: collect_cuad_contracts(tracker, rng)),
        ("panhapich_bank", lambda: collect_panhapich_bank_statements(tracker, rng)),
        ("publaynet", lambda: collect_publaynet_articles(tracker, rng)),
    ]

    for ckey, fn in collectors:
        quotas = V3_PARTITION_QUOTAS[ckey]
        if all(store.collector_partition_count(ckey, part) >= q for part, q in quotas.items()):
            print(f"[SKIP] {ckey}: all partition quotas already met ({dict(quotas)})")
            continue

        print(f"[COLLECT-V3] {ckey} (targets={dict(quotas)}) ...")
        try:
            cands = fn()
        except BudgetExceededError:
            budget_hit = True
            break
        except Exception as exc:
            print(f"  [WARN] collector {ckey} failed: {exc}")
            failed_collectors.append(f"{ckey}: {exc}")
            continue

        pending = [
            c
            for c in cands
            if not store.has_sample(c.source_dataset, c.source_document_id)
            and store.collector_partition_count(ckey, c.proposed_partition) < quotas.get(c.proposed_partition, 0)
        ]
        print(f"  candidates={len(cands)}, pending={len(pending)}")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(_download_one_v3, c, store, tracker, skip_stats, stats_lock) for c in pending]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except BudgetExceededError:
                    budget_hit = True
                    break
                except Exception as exc:
                    with stats_lock:
                        skip_stats[f"{ckey}:fetch_error"] += 1
                    print(f"  [WARN] item failed: {exc}")

        store.save()
        if budget_hit:
            print("[STOP] V3 network budget ceiling reached.")
            break

    store.save()
    v3_new_rows = [r for r in store.rows if r["doc_id"].startswith("v3_")]
    new_bytes = sum(int(r["file_size_bytes"]) for r in v3_new_rows)
    by_class = Counter(r["document_class"] for r in v3_new_rows)
    by_source = Counter(r["source_dataset"] for r in v3_new_rows)
    by_partition = Counter(r["proposed_partition"] for r in v3_new_rows)

    report = {
        "v2_imported_count": len(store.rows) - len(v3_new_rows),
        "v3_new_acquired_count": len(v3_new_rows),
        "v3_total_manifest_rows": len(store.rows),
        "v3_new_by_class": dict(by_class),
        "v3_new_by_source": dict(by_source),
        "v3_new_by_proposed_partition": dict(by_partition),
        "v3_new_raw_bytes": new_bytes,
        "v3_new_raw_mib": round(new_bytes / (1024 * 1024), 2),
        "network_bytes_downloaded": tracker.bytes_downloaded,
        "duplicates_skipped": tracker.duplicates_skipped,
        "validation_skips": dict(skip_stats),
        "failed_collectors": failed_collectors,
        "budget_hit": budget_hit,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    report_path = v3_data_dir / "processed" / "acquisition_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== V3 Acquisition Summary ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run selective Phase 1.7.2 V3 dataset acquisition.")
    parser.add_argument("--v2-data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--v3-data-dir", type=Path, default=V3_DATA_DIR)
    args = parser.parse_args()
    run_v3_acquisition(v2_data_dir=args.v2_data_dir, v3_data_dir=args.v3_data_dir)


if __name__ == "__main__":
    main()
