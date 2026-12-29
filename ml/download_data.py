"""Reusable, budget-aware dataset acquisition script for DocuMind Stage 1."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pymupdf
from PIL import Image

from ml.config import DATA_DIR, DOCUMENT_CLASSES, RAW_DATA_DIR, UNKNOWN_CLASS

SEED = 42
MAX_WORKERS = 2
DOWNLOAD_BUDGET_BYTES = 1024 * 1024 * 1024  # 1 GB network budget

MANIFEST_COLUMNS: tuple[str, ...] = (
    "document_id",
    "file_path",
    "label",
    "source_name",
    "source_url",
    "source_sample_id",
    "original_split",
    "group_id",
    "file_format",
    "sha256",
    "license",
    "usage_status",
)

CLASS_TARGETS: dict[str, int] = {
    "Invoice": 250,
    "Receipt": 250,
    "Resume": 250,
    "Letter": 250,
    "Form": 250,
    UNKNOWN_CLASS: 150,
}

CLASS_FOLDER: dict[str, str] = {
    **{cls: cls.lower() for cls in DOCUMENT_CLASSES},
    UNKNOWN_CLASS: "unknown",
}

DEFAULT_UA = "DocuMind/1.0 (dataset-acquisition)"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def resolve_sec_user_agent() -> str:
    """Resolve an SEC EDGAR Fair-Access compliant User-Agent from environment variables."""
    explicit_ua = os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    if explicit_ua:
        return explicit_ua
    contact_email = os.getenv("SEC_EDGAR_CONTACT_EMAIL", "").strip()
    if contact_email:
        return f"DocuMind/1.0 ({contact_email})"
    raise RuntimeError(
        "SEC EDGAR requests require a contact identifier. Set SEC_EDGAR_CONTACT_EMAIL "
        "(or SEC_EDGAR_USER_AGENT) in your environment or .env before running SEC acquisition."
    )


class BudgetExceededError(RuntimeError):
    """Raised when the configured network download budget is reached."""


@dataclass(frozen=True)
class CandidateDoc:
    """Metadata describing a single candidate document to acquire."""

    label: str
    source_name: str
    source_url: str
    source_sample_id: str
    original_split: str
    group_id: str
    license_name: str
    usage_status: str
    fetch_url: str | None = None
    inline_b64: str | None = None
    user_agent: str = DEFAULT_UA
    request_delay: float = 0.0
    extra_headers: tuple[tuple[str, str], ...] = ()


class BudgetTracker:
    """Thread-safe tracker for network download byte budget and validation stats."""

    def __init__(self, max_bytes: int = DOWNLOAD_BUDGET_BYTES) -> None:
        self.max_bytes = max_bytes
        self.bytes_downloaded = 0
        self.duplicates_skipped = 0
        self.corrupt_rejected = 0
        self._lock = threading.Lock()

    def check_budget(self) -> None:
        with self._lock:
            if self.bytes_downloaded >= self.max_bytes:
                raise BudgetExceededError(
                    f"Download budget reached ({self.bytes_downloaded:,} / {self.max_bytes:,} bytes)."
                )

    def add_bytes(self, count: int) -> None:
        with self._lock:
            self.bytes_downloaded += count

    def record_duplicate(self) -> None:
        with self._lock:
            self.duplicates_skipped += 1

    def record_corrupt(self) -> None:
        with self._lock:
            self.corrupt_rejected += 1


def fetch_bytes(
    url: str,
    tracker: BudgetTracker,
    *,
    user_agent: str = DEFAULT_UA,
    timeout: int = 25,
    retries: int = 2,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    """Download URL bytes while enforcing the shared network download budget."""
    tracker.check_budget()
    last_err: Exception | None = None
    headers = {"User-Agent": user_agent}
    if extra_headers:
        headers.update(extra_headers)
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tracker.add_bytes(len(data))
            return data
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def fetch_json(
    url: str,
    tracker: BudgetTracker,
    *,
    user_agent: str = DEFAULT_UA,
    extra_headers: dict[str, str] | None = None,
) -> dict | list:
    """Fetch and decode a JSON endpoint within the network budget."""
    raw = fetch_bytes(url, tracker, user_agent=user_agent, extra_headers=extra_headers)
    return json.loads(raw.decode("utf-8"))


def detect_format(data: bytes) -> str | None:
    """Detect supported document format ('pdf', 'jpg', 'png') from magic bytes."""
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    return None


def validate_document_bytes(data: bytes) -> tuple[str, str] | None:
    """Validate non-empty supported PDF/JPG/PNG bytes and return (format, sha256)."""
    if not data:
        return None
    fmt = detect_format(data)
    if fmt is None:
        return None

    try:
        if fmt == "pdf":
            doc = pymupdf.open(stream=data, filetype="pdf")
            try:
                if len(doc) < 1:
                    return None
                _ = doc[0].rect
            finally:
                doc.close()
        else:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
            with Image.open(io.BytesIO(data)) as img:
                img.load()
    except Exception:
        return None

    digest = hashlib.sha256(data).hexdigest()
    return fmt, digest


class ManifestStore:
    """Manages resumable persistence and deduplication for DATA_DIR/manifest.csv."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.manifest_path = data_dir / "manifest.csv"
        self.rows: list[dict[str, str]] = []
        self.seen_keys: set[tuple[str, str]] = set()
        self.seen_sha256: set[str] = set()
        self.seen_groups_per_source: set[tuple[str, str]] = set()
        self.counts_by_label: dict[str, int] = {lbl: 0 for lbl in CLASS_TARGETS}
        self._next_idx = 1
        self._lock = threading.Lock()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.manifest_path.is_file():
            return
        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = (row.get("file_path") or "").strip()
                full_path = self.data_dir / rel_path
                if not rel_path or not full_path.is_file() or full_path.stat().st_size == 0:
                    continue
                self.rows.append(row)
                self.seen_keys.add((row["source_name"], row["source_sample_id"]))
                self.seen_sha256.add(row["sha256"])
                self.seen_groups_per_source.add((row["source_name"], row["group_id"]))
                lbl = row["label"]
                if lbl in self.counts_by_label:
                    self.counts_by_label[lbl] += 1
                doc_id = row.get("document_id", "")
                m = re.search(r"(\d+)$", doc_id)
                if m:
                    self._next_idx = max(self._next_idx, int(m.group(1)) + 1)

    def has_sample(self, source_name: str, sample_id: str) -> bool:
        with self._lock:
            return (source_name, sample_id) in self.seen_keys

    def add_document(self, cand: CandidateDoc, data: bytes, fmt: str, sha256: str) -> bool:
        """Persist document bytes and append a manifest row if not duplicate."""
        with self._lock:
            if (cand.source_name, cand.source_sample_id) in self.seen_keys:
                return False
            if sha256 in self.seen_sha256:
                return False

            folder = self.data_dir / "raw" / CLASS_FOLDER[cand.label]
            folder.mkdir(parents=True, exist_ok=True)
            doc_num = self._next_idx
            self._next_idx += 1
            prefix = CLASS_FOLDER[cand.label][:3]
            document_id = f"{prefix}_{doc_num:05d}"
            filename = f"{document_id}.{fmt}"
            dest = folder / filename
            dest.write_bytes(data)

            rel_path = dest.relative_to(self.data_dir).as_posix()
            row = {
                "document_id": document_id,
                "file_path": rel_path,
                "label": cand.label,
                "source_name": cand.source_name,
                "source_url": cand.source_url,
                "source_sample_id": cand.source_sample_id,
                "original_split": cand.original_split,
                "group_id": cand.group_id,
                "file_format": fmt,
                "sha256": sha256,
                "license": cand.license_name,
                "usage_status": cand.usage_status,
            }
            self.rows.append(row)
            self.seen_keys.add((cand.source_name, cand.source_sample_id))
            self.seen_sha256.add(sha256)
            self.counts_by_label[cand.label] = self.counts_by_label.get(cand.label, 0) + 1
            return True

    def save(self) -> None:
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.manifest_path.with_suffix(".csv.tmp")
            with tmp_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows)
            os.replace(tmp_path, self.manifest_path)


def _hf_rows(
    dataset_id: str,
    config: str,
    split: str,
    offset: int,
    length: int,
    tracker: BudgetTracker,
) -> list[dict]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={urllib.parse.quote(dataset_id)}"
        f"&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}"
        f"&offset={offset}&length={length}"
    )
    data = fetch_json(url, tracker)
    return data.get("rows", [])  # type: ignore[union-attr]


def _sample_hf_offsets(total_rows: int, desired: int, batch_size: int, rng: random.Random) -> list[tuple[int, int]]:
    """Select evenly/randomly spread offset chunks to avoid downloading all rows."""
    if total_rows <= batch_size:
        return [(0, total_rows)]
    starts = list(range(0, total_rows, batch_size))
    rng.shuffle(starts)
    num_chunks = max(1, min(len(starts), (desired // max(1, batch_size // 3)) + 2))
    chosen = sorted(starts[:num_chunks])
    return [(s, min(batch_size, total_rows - s)) for s in chosen]


# ---------------------------------------------------------------------------
# Source Collectors
# ---------------------------------------------------------------------------

def collect_katanaml_invoices(tracker: BudgetTracker, rng: random.Random, limit: int = 100) -> list[CandidateDoc]:
    src = "katanaml-org/invoices-donut-data-v1"
    url = f"https://huggingface.co/datasets/{src}"
    split_quotas = [("train", 425, 60), ("validation", 50, 20), ("test", 26, 20)]
    cands: list[CandidateDoc] = []
    for split, total, quota in split_quotas:
        rows = _hf_rows(src, "default", split, 0, min(100, total), tracker)
        picked = list(rows)
        rng.shuffle(picked)
        for item in picked[:quota]:
            ridx = str(item["row_idx"])
            img = item["row"].get("image") or {}
            if not img.get("src"):
                continue
            cands.append(
                CandidateDoc(
                    label="Invoice",
                    source_name=src,
                    source_url=url,
                    source_sample_id=f"{split}_{ridx}",
                    original_split=split,
                    group_id=f"katanaml:{split}_{ridx}",
                    license_name="MIT",
                    usage_status="commercial_allowed",
                    fetch_url=img["src"],
                )
            )
    return cands[:limit]


def collect_drew_ipp_invoices(tracker: BudgetTracker, rng: random.Random, limit: int = 100) -> list[CandidateDoc]:
    src = "drew-ipp/invoice-extraction-benchmark"
    repo_url = "https://github.com/DrewKraken/invoice-extraction-benchmark"
    manifest_url = "https://raw.githubusercontent.com/DrewKraken/invoice-extraction-benchmark/main/corpus/v1/manifest.json"
    manifest = fetch_json(manifest_url, tracker)
    docs = [d for d in manifest.get("documents", []) if d.get("kind") == "invoice"]  # type: ignore[union-attr]
    rng.shuffle(docs)
    # Prioritize keeping all jpg/png + a balanced set of pdfs
    images = [d for d in docs if d.get("render") == "image"]
    pdfs = [d for d in docs if d.get("render") == "pdf"]
    selected = images[:60] + pdfs[: max(0, limit - min(60, len(images)))]
    if len(selected) < limit:
        selected = docs[:limit]

    cands: list[CandidateDoc] = []
    for d in selected[:limit]:
        rel = d["file"]
        raw_url = f"https://raw.githubusercontent.com/DrewKraken/invoice-extraction-benchmark/main/corpus/v1/{rel}"
        group = d.get("base_id") or d["doc_id"]
        cands.append(
            CandidateDoc(
                label="Invoice",
                source_name=src,
                source_url=repo_url,
                source_sample_id=d["doc_id"],
                original_split="test",
                group_id=f"drew_ipp:{group}",
                license_name="MIT / CC-BY-4.0",
                usage_status="commercial_allowed",
                fetch_url=raw_url,
            )
        )
    return cands


def collect_company_v2_docs(
    tracker: BudgetTracker,
    rng: random.Random,
    config: str,
    label: str,
    limit: int = 50,
) -> list[CandidateDoc]:
    src = "AyoubChLin/Company-document-dataset-v2"
    url = f"https://huggingface.co/datasets/{src}"
    split_sizes = (
        [("train", 35342, 34), ("validation", 6446, 8), ("test", 6370, 8)]
        if config == "invoice"
        else [("train", 12105, 34), ("validation", 2218, 8), ("test", 2133, 8)]
    )
    cands: list[CandidateDoc] = []
    seen_docs: set[str] = set()
    for split, total, quota in split_sizes:
        collected = 0
        for off, length in _sample_hf_offsets(total, quota * 3, 60, rng):
            rows = _hf_rows(src, config, split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                if row.get("company_country") not in ("USA", "United Kingdom"):
                    continue
                doc_id = str(row.get("doc_id") or item["row_idx"])
                if doc_id in seen_docs:
                    continue
                pdf_obj = row.get("pdf") or {}
                if not isinstance(pdf_obj, dict) or not pdf_obj.get("src"):
                    continue
                seen_docs.add(doc_id)
                variant = str(row.get("variant") or config)
                cands.append(
                    CandidateDoc(
                        label=label,
                        source_name=f"{src} ({config})",
                        source_url=url,
                        source_sample_id=doc_id,
                        original_split=split,
                        group_id=f"company_v2:{variant}:{doc_id}",
                        license_name="Apache-2.0",
                        usage_status="commercial_allowed",
                        fetch_url=pdf_obj["src"],
                    )
                )
                collected += 1
                if collected >= quota:
                    break
            if collected >= quota:
                break
    return cands[:limit]


def collect_cord_v1_receipts(tracker: BudgetTracker, rng: random.Random, limit: int = 100) -> list[CandidateDoc]:
    src = "Voxel51/consolidated_receipt_dataset"
    url = f"https://huggingface.co/datasets/{src}"
    cands: list[CandidateDoc] = []
    for off, length in _sample_hf_offsets(801, limit + 20, 50, rng):
        rows = _hf_rows(src, "default", "train", off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            img = item["row"].get("image") or {}
            if not img.get("src"):
                continue
            ridx = str(item["row_idx"])
            cands.append(
                CandidateDoc(
                    label="Receipt",
                    source_name=src,
                    source_url=url,
                    source_sample_id=f"train_{ridx}",
                    original_split="train",
                    group_id=f"cord_v1:train_{ridx}",
                    license_name="CC-BY-4.0",
                    usage_status="commercial_allowed_with_attribution",
                    fetch_url=img["src"],
                )
            )
            if len(cands) >= limit:
                return cands
    return cands


def collect_synthetic_receipts(tracker: BudgetTracker, rng: random.Random, limit: int = 100) -> list[CandidateDoc]:
    src = "albertobarnabo/synthetic-receipts-ocr"
    url = f"https://huggingface.co/datasets/{src}"
    splits = [("train", 30000, 75), ("eval", 2000, 25)]
    cands: list[CandidateDoc] = []
    for split, total, quota in splits:
        collected = 0
        for off, length in _sample_hf_offsets(total, quota + 20, 40, rng):
            rows = _hf_rows(src, "default", split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                if row.get("locale") != "US":
                    continue
                img = row.get("image_photo") or row.get("image_clean") or {}
                if not img.get("src"):
                    continue
                sid = str(row.get("id") or f"{split}_{item['row_idx']}")
                orig_split = "validation" if split == "eval" else str(row.get("split_policy") or split)
                cands.append(
                    CandidateDoc(
                        label="Receipt",
                        source_name=src,
                        source_url=url,
                        source_sample_id=sid,
                        original_split=orig_split,
                        group_id=f"synth_receipt:{sid}",
                        license_name="Apache-2.0",
                        usage_status="commercial_allowed",
                        fetch_url=img["src"],
                    )
                )
                collected += 1
                if collected >= quota:
                    break
            if collected >= quota:
                break
    return cands[:limit]


def collect_resume_vision(tracker: BudgetTracker, rng: random.Random, limit: int = 234) -> list[CandidateDoc]:
    src = "sukhrobnurali/resume-parsing-vision"
    url = f"https://huggingface.co/datasets/{src}"
    splits = [("train", 850, 174), ("validation", 75, 30), ("test", 75, 30)]
    cands: list[CandidateDoc] = []
    for split, total, quota in splits:
        collected = 0
        for off, length in _sample_hf_offsets(total, quota + 30, 50, rng):
            rows = _hf_rows(src, "default", split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                langs = row.get("languages") or []
                if isinstance(langs, list) and "English" not in langs:
                    continue
                imgs = row.get("images") or []
                if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("src"):
                    continue
                sid = str(row.get("sample_id") or f"{split}_{item['row_idx']}")
                tpl = str(row.get("template_id") or "unknown")
                # Take strictly 1 page image per sample_id so multi-page resumes count once.
                cands.append(
                    CandidateDoc(
                        label="Resume",
                        source_name=src,
                        source_url=url,
                        source_sample_id=sid,
                        original_split=split,
                        group_id=f"resume_vision:{tpl}:{sid}",
                        license_name="CC-BY-4.0",
                        usage_status="commercial_allowed_with_attribution",
                        fetch_url=imgs[0]["src"],
                    )
                )
                collected += 1
                if collected >= quota:
                    break
            if collected >= quota:
                break
    return cands[:limit]


def collect_lithivr_resumes(tracker: BudgetTracker, rng: random.Random, limit: int = 16) -> list[CandidateDoc]:
    src = "LithiVR/Resumes"
    url = f"https://huggingface.co/datasets/{src}"
    rows = _hf_rows(src, "default", "train", 0, 16, tracker)
    rng.shuffle(rows)
    cands: list[CandidateDoc] = []
    for item in rows[:limit]:
        pdf = item["row"].get("pdf") or {}
        if not isinstance(pdf, dict) or not pdf.get("src"):
            continue
        ridx = str(item["row_idx"])
        cands.append(
            CandidateDoc(
                label="Resume",
                source_name=src,
                source_url=url,
                source_sample_id=f"train_{ridx}",
                original_split="train",
                group_id=f"lithivr:{ridx}",
                license_name="Apache-2.0",
                usage_status="commercial_allowed",
                fetch_url=pdf["src"],
            )
        )
    return cands


def collect_sec_upload_letters(tracker: BudgetTracker, rng: random.Random, limit: int = 190) -> list[CandidateDoc]:
    src = "SEC EDGAR Staff Comment Letters (UPLOAD)"
    portal_url = "https://www.sec.gov/edgar/searchedgar/companysearch"
    year_ranges = [
        ("2025-01-01", "2025-12-31"),
        ("2024-01-01", "2024-12-31"),
        ("2023-01-01", "2023-12-31"),
        ("2022-01-01", "2022-12-31"),
        ("2021-01-01", "2021-12-31"),
        ("2020-01-01", "2020-12-31"),
    ]
    cands: list[CandidateDoc] = []
    seen_adsh: set[str] = set()
    sec_ua = resolve_sec_user_agent()
    for startdt, enddt in year_ranges:
        url = (
            "https://efts.sec.gov/LATEST/search-index"
            f"?forms=UPLOAD&dateRange=custom&startdt={startdt}&enddt={enddt}"
        )
        data = fetch_json(url, tracker, user_agent=sec_ua)
        hits = list(data.get("hits", {}).get("hits", []))  # type: ignore[union-attr]
        rng.shuffle(hits)
        for h in hits:
            _id = h.get("_id", "")
            if ":" not in _id:
                continue
            adsh_part, fname = _id.split(":", 1)
            if not fname.lower().endswith(".pdf"):
                continue
            esrc = h.get("_source") or {}
            ciks = esrc.get("ciks") or []
            adsh = esrc.get("adsh") or adsh_part
            if not ciks or adsh in seen_adsh:
                continue
            seen_adsh.add(adsh)
            cik_int = str(int(ciks[0]))
            acc_nodash = adsh.replace("-", "")
            pdf_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{urllib.parse.quote(fname)}"
            cands.append(
                CandidateDoc(
                    label="Letter",
                    source_name=src,
                    source_url=portal_url,
                    source_sample_id=adsh,
                    original_split="unspecified",
                    group_id=f"sec_upload:{cik_int}:{adsh}",
                    license_name="Public Domain (17 U.S.C. 105)",
                    usage_status="public_domain_unrestricted",
                    fetch_url=pdf_url,
                    user_agent=sec_ua,
                    request_delay=0.15,
                )
            )
            if len(cands) >= limit:
                return cands
    return cands


def collect_fed_sr_letters(tracker: BudgetTracker, rng: random.Random, limit: int = 60) -> list[CandidateDoc]:
    src = "Federal Reserve SR Letters"
    base_url = "https://www.federalreserve.gov"
    cands: list[CandidateDoc] = []
    seen_sr: set[str] = set()
    years = list(range(2025, 2009, -1))
    for yr in years:
        index_url = f"{base_url}/supervisionreg/srletters/{yr}.htm"
        try:
            html = fetch_bytes(index_url, tracker, user_agent=BROWSER_UA).decode("utf-8", errors="replace")
        except Exception:
            continue
        sub_links = list(dict.fromkeys(re.findall(r'href="(/supervisionreg/srletters/sr\d+\.htm)"', html, re.I)))
        rng.shuffle(sub_links)
        for rel_sub in sub_links:
            try:
                sub_html = fetch_bytes(base_url + rel_sub, tracker, user_agent=BROWSER_UA).decode(
                    "utf-8", errors="replace"
                )
            except Exception:
                continue
            pdfs = re.findall(r'href="(/supervisionreg/srletters/SR\d+\.pdf)"', sub_html, re.I)
            if not pdfs:
                continue
            primary_pdf = pdfs[0]
            sr_id = Path(primary_pdf).stem.upper()
            if sr_id in seen_sr:
                continue
            seen_sr.add(sr_id)
            cands.append(
                CandidateDoc(
                    label="Letter",
                    source_name=src,
                    source_url=f"{base_url}/supervisionreg/srletters/srletters.htm",
                    source_sample_id=sr_id,
                    original_split="unspecified",
                    group_id=f"fed_sr:{sr_id}",
                    license_name="Public Domain (17 U.S.C. 105)",
                    usage_status="public_domain_unrestricted",
                    fetch_url=base_url + primary_pdf,
                    user_agent=BROWSER_UA,
                )
            )
            if len(cands) >= limit:
                return cands
    return cands


def collect_opm_forms(tracker: BudgetTracker, rng: random.Random, limit: int = 60) -> list[CandidateDoc]:
    src = "U.S. OPM Standard & Optional Forms"
    base_url = "https://www.opm.gov"
    pages = [
        f"{base_url}/forms/standard-forms/",
        f"{base_url}/forms/optional-forms/",
    ]
    pdf_paths: list[str] = []
    for page in pages:
        try:
            html = fetch_bytes(page, tracker, user_agent=BROWSER_UA).decode("utf-8", errors="replace")
            links = re.findall(r'href="(/forms/(?:pdf_fill|pdfimage)/[^"]+\.pdf)"', html, re.I)
            pdf_paths.extend(links)
        except Exception:
            continue
    unique_paths = list(dict.fromkeys(pdf_paths))
    rng.shuffle(unique_paths)
    cands: list[CandidateDoc] = []
    for rel in unique_paths[:limit]:
        sid = Path(rel).stem.lower()
        cands.append(
            CandidateDoc(
                label="Form",
                source_name=src,
                source_url=pages[0],
                source_sample_id=sid,
                original_split="unspecified",
                group_id=f"opm:{sid}",
                license_name="Public Domain (17 U.S.C. 105)",
                usage_status="public_domain_unrestricted",
                fetch_url=base_url + rel,
                user_agent=BROWSER_UA,
            )
        )
    return cands


def collect_nist_tax_forms(tracker: BudgetTracker, rng: random.Random, limit: int = 110) -> list[CandidateDoc]:
    src = "hyturing/US_tax_forms_donut"
    url = f"https://huggingface.co/datasets/{src}"
    splits = [("train", 5031, 85), ("test", 559, 25)]
    cands: list[CandidateDoc] = []
    for split, total, quota in splits:
        collected = 0
        for off, length in _sample_hf_offsets(total, quota + 20, 40, rng):
            rows = _hf_rows(src, "default", split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                img = row.get("image") or {}
                if not img.get("src"):
                    continue
                ridx = str(item["row_idx"])
                form_type = str(row.get("label") or "tax_form")
                cands.append(
                    CandidateDoc(
                        label="Form",
                        source_name=src,
                        source_url=url,
                        source_sample_id=f"{split}_{ridx}",
                        original_split=split,
                        group_id=f"nist_sd2:{form_type}:{split}_{ridx}",
                        license_name="MIT",
                        usage_status="commercial_allowed",
                        fetch_url=img["src"],
                    )
                )
                collected += 1
                if collected >= quota:
                    break
            if collected >= quota:
                break
    return cands[:limit]


def collect_common_forms(
    tracker: BudgetTracker,
    rng: random.Random,
    limit: int = 80,
    existing_groups: set[str] | None = None,
) -> list[CandidateDoc]:
    src = "jbarrow/CommonForms"
    url = f"https://huggingface.co/datasets/{src}"
    splits = [("train", 435698, 45), ("valid", 18195, 18), ("test", 33061, 17)]
    cands: list[CandidateDoc] = []
    seen_parents: set[str] = set()
    existing_groups = existing_groups or set()
    for split, total, quota in splits:
        collected = 0
        orig_split = "validation" if split == "valid" else split
        for off, length in _sample_hf_offsets(total, quota * 4, 40, rng):
            rows = _hf_rows(src, "default", split, off, length, tracker)
            rng.shuffle(rows)
            for item in rows:
                row = item["row"]
                img = row.get("image") or {}
                if not img.get("src"):
                    continue
                fname = str(row.get("file_name") or item["row_idx"])
                parent_doc = fname.split("-", 1)[0]
                group_id = f"commonforms:{parent_doc}"
                if parent_doc in seen_parents or group_id in existing_groups:
                    continue
                seen_parents.add(parent_doc)
                cands.append(
                    CandidateDoc(
                        label="Form",
                        source_name=src,
                        source_url=url,
                        source_sample_id=f"{split}_{fname}",
                        original_split=orig_split,
                        group_id=group_id,
                        license_name="Apache-2.0",
                        usage_status="commercial_allowed",
                        fetch_url=img["src"],
                    )
                )
                collected += 1
                if collected >= quota:
                    break
            if collected >= quota:
                break
    return cands[:limit]


def collect_doclaynet_unknown(
    tracker: BudgetTracker,
    rng: random.Random,
    limit: int = 150,
    existing_groups: set[str] | None = None,
) -> list[CandidateDoc]:
    src = "docling-project/DocLayNet-v1.2"
    url = f"https://huggingface.co/datasets/{src}"
    # Targeted offset windows spanning all 6 non-target categories in DocLayNet test & validation.
    probe_windows = [
        ("test", 0, 25),
        ("test", 400, 25),
        ("test", 800, 25),
        ("test", 1200, 25),
        ("test", 1600, 25),
        ("test", 2000, 25),
        ("test", 2400, 25),
        ("test", 2800, 25),
        ("test", 3200, 25),
        ("test", 3600, 25),
        ("test", 4000, 25),
        ("test", 4400, 25),
        ("test", 4800, 25),
        ("validation", 0, 25),
        ("validation", 800, 25),
        ("validation", 1600, 25),
        ("validation", 2400, 25),
        ("validation", 3200, 25),
        ("validation", 4000, 25),
        ("validation", 4800, 25),
        ("validation", 5600, 25),
    ]
    cands: list[CandidateDoc] = []
    seen_parents: set[str] = set()
    existing_groups = existing_groups or set()
    by_cat: dict[str, list[CandidateDoc]] = {}

    for split, off, length in probe_windows:
        rows = _hf_rows(src, "default", split, off, length, tracker)
        rng.shuffle(rows)
        for item in rows:
            row = item["row"]
            meta = row.get("metadata") or {}
            parent = str(meta.get("original_filename") or f"{split}_{item['row_idx']}")
            group_id = f"doclaynet:{parent}"
            if parent in seen_parents or group_id in existing_groups:
                continue
            seen_parents.add(parent)
            cat = str(meta.get("doc_category") or "other")
            img = row.get("image") or {}
            pdf_b64 = row.get("pdf")
            use_pdf = isinstance(pdf_b64, str) and len(pdf_b64) > 200 and (len(seen_parents) % 2 == 0)
            if not use_pdf and not img.get("src"):
                continue
            cand = CandidateDoc(
                label=UNKNOWN_CLASS,
                source_name=f"{src} ({cat})",
                source_url=url,
                source_sample_id=f"{split}_{item['row_idx']}",
                original_split=split,
                group_id=group_id,
                license_name="CDLA-Permissive-1.0",
                usage_status="commercial_allowed",
                fetch_url=None if use_pdf else img["src"],
                inline_b64=pdf_b64 if use_pdf else None,
            )
            by_cat.setdefault(cat, []).append(cand)

    # Round-robin across categories so Unknown evaluation covers diverse document types.
    cat_keys = sorted(by_cat.keys())
    idx = 0
    while len(cands) < limit and any(by_cat.values()):
        cat = cat_keys[idx % len(cat_keys)]
        if by_cat[cat]:
            cands.append(by_cat[cat].pop(0))
        idx += 1
    return cands[:limit]


def _download_and_store_one(
    cand: CandidateDoc,
    manifest: ManifestStore,
    tracker: BudgetTracker,
) -> bool:
    if manifest.has_sample(cand.source_name, cand.source_sample_id):
        return False
    if cand.request_delay > 0:
        time.sleep(cand.request_delay)

    if cand.inline_b64 is not None:
        raw_bytes = base64.b64decode(cand.inline_b64)
    elif cand.fetch_url is not None:
        headers = dict(cand.extra_headers) if cand.extra_headers else None
        raw_bytes = fetch_bytes(
            cand.fetch_url,
            tracker,
            user_agent=cand.user_agent,
            extra_headers=headers,
        )
    else:
        return False

    validated = validate_document_bytes(raw_bytes)
    if validated is None:
        tracker.record_corrupt()
        return False
    fmt, digest = validated

    added = manifest.add_document(cand, raw_bytes, fmt, digest)
    if not added:
        tracker.record_duplicate()
    return added


def acquire_all(
    data_dir: Path = DATA_DIR,
    budget_bytes: int = DOWNLOAD_BUDGET_BYTES,
) -> dict:
    """Run deterministic, budget-bounded dataset acquisition into DATA_DIR."""
    start_time = time.monotonic()
    rng = random.Random(SEED)
    tracker = BudgetTracker(budget_bytes)
    manifest = ManifestStore(data_dir)

    for folder in CLASS_FOLDER.values():
        (data_dir / "raw" / folder).mkdir(parents=True, exist_ok=True)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)

    existing_groups = {r["group_id"] for r in manifest.rows}
    collectors: list[tuple[str, Callable[[], list[CandidateDoc]]]] = [
        ("Invoice:katanaml", lambda: collect_katanaml_invoices(tracker, rng, 100)),
        ("Invoice:drew_ipp", lambda: collect_drew_ipp_invoices(tracker, rng, 100)),
        ("Invoice:company_v2", lambda: collect_company_v2_docs(tracker, rng, "invoice", "Invoice", 50)),
        ("Receipt:cord_v1", lambda: collect_cord_v1_receipts(tracker, rng, 100)),
        ("Receipt:synthetic_ocr", lambda: collect_synthetic_receipts(tracker, rng, 100)),
        ("Receipt:company_v2", lambda: collect_company_v2_docs(tracker, rng, "receipt", "Receipt", 50)),
        ("Resume:resume_vision", lambda: collect_resume_vision(tracker, rng, 234)),
        ("Resume:lithivr", lambda: collect_lithivr_resumes(tracker, rng, 16)),
        ("Letter:sec_upload", lambda: collect_sec_upload_letters(tracker, rng, 190)),
        ("Letter:fed_sr", lambda: collect_fed_sr_letters(tracker, rng, 60)),
        ("Form:opm", lambda: collect_opm_forms(tracker, rng, 60)),
        ("Form:nist_sd2", lambda: collect_nist_tax_forms(tracker, rng, 110)),
        ("Form:commonforms", lambda: collect_common_forms(tracker, rng, 80, existing_groups)),
        ("Unknown:doclaynet", lambda: collect_doclaynet_unknown(tracker, rng, 150, existing_groups)),
    ]

    budget_hit = False
    for name, collect_fn in collectors:
        label = name.split(":", 1)[0]
        if manifest.counts_by_label.get(label, 0) >= CLASS_TARGETS[label]:
            print(f"[SKIP] {name}: target already met ({manifest.counts_by_label[label]})")
            continue
        try:
            print(f"[COLLECT] {name} ...")
            cands = collect_fn()
            remaining = max(0, CLASS_TARGETS[label] - manifest.counts_by_label.get(label, 0))
            pending = [c for c in cands if not manifest.has_sample(c.source_name, c.source_sample_id)][:remaining]
            print(f"  candidates={len(cands)}, pending={len(pending)}")
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = [pool.submit(_download_and_store_one, c, manifest, tracker) for c in pending]
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except BudgetExceededError:
                        budget_hit = True
                        break
                    except Exception as exc:
                        print(f"  [WARN] item failed: {exc}")
            manifest.save()
            if budget_hit:
                print("[STOP] Network download budget reached; stopping further downloads.")
                break
        except BudgetExceededError:
            budget_hit = True
            manifest.save()
            print("[STOP] Network download budget reached during metadata fetch.")
            break
        except Exception as exc:
            print(f"  [WARN] collector {name} failed: {exc}")

    manifest.save()
    elapsed = time.monotonic() - start_time
    summary = {
        "counts_by_label": dict(manifest.counts_by_label),
        "total_documents": len(manifest.rows),
        "bytes_downloaded": tracker.bytes_downloaded,
        "duplicates_skipped": tracker.duplicates_skipped,
        "corrupt_rejected": tracker.corrupt_rejected,
        "budget_hit": budget_hit,
        "elapsed_seconds": round(elapsed, 2),
    }
    print("=== Acquisition Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def _read_hf_token() -> str:
    """Load the active Hugging Face access token from env or local cache without logging it."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        tok = token_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("No authenticated Hugging Face token found in HF_TOKEN or local HF cache.")


def collect_resumebench_real(tracker: BudgetTracker, token: str) -> list[CandidateDoc]:
    """Selectively collect only genuine anonymized ('real-anonymized') PDFs from ResumeBench."""
    src = "Careerflow/ResumeBench"
    dataset_url = f"https://huggingface.co/datasets/{src}"
    auth_headers = {"Authorization": f"Bearer {token}"}
    jsonl_url = f"{dataset_url}/resolve/main/test.jsonl"
    raw_jsonl = fetch_bytes(jsonl_url, tracker, extra_headers=auth_headers)

    cands: list[CandidateDoc] = []
    for line in raw_jsonl.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("source") != "real-anonymized":
            continue
        files_obj = rec.get("files") or {}
        pdf_path = rec.get("pdf_path") or files_obj.get("pdf")
        if not pdf_path:
            continue
        resume_id = str(rec.get("resume_id") or rec.get("id") or Path(pdf_path).stem)
        encoded_path = "/".join(urllib.parse.quote(seg) for seg in pdf_path.split("/"))
        cands.append(
            CandidateDoc(
                label="Resume",
                source_name=src,
                source_url=dataset_url,
                source_sample_id=pdf_path,
                original_split="test",
                group_id=f"resumebench:{resume_id}",
                license_name="CC-BY-4.0",
                usage_status="evaluation_only_with_attribution",
                fetch_url=f"{dataset_url}/resolve/main/{encoded_path}",
                extra_headers=(("Authorization", f"Bearer {token}"),),
            )
        )
    return cands


def acquire_resumebench_real(
    data_dir: Path = DATA_DIR,
    budget_bytes: int = DOWNLOAD_BUDGET_BYTES,
) -> dict:
    """Selectively download only genuine anonymized Careerflow/ResumeBench test PDFs."""
    start_time = time.monotonic()
    token = _read_hf_token()
    tracker = BudgetTracker(budget_bytes)
    manifest = ManifestStore(data_dir)
    (data_dir / "raw" / CLASS_FOLDER["Resume"]).mkdir(parents=True, exist_ok=True)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)

    cands = collect_resumebench_real(tracker, token)
    pending = [c for c in cands if not manifest.has_sample(c.source_name, c.source_sample_id)]
    added_count = 0
    for cand in pending:
        if _download_and_store_one(cand, manifest, tracker):
            added_count += 1
    manifest.save()

    summary = {
        "candidates_found": len(cands),
        "pending": len(pending),
        "added": added_count,
        "resume_total": manifest.counts_by_label.get("Resume", 0),
        "total_documents": len(manifest.rows),
        "bytes_downloaded": tracker.bytes_downloaded,
        "duplicates_skipped": tracker.duplicates_skipped,
        "corrupt_rejected": tracker.corrupt_rejected,
        "elapsed_seconds": round(time.monotonic() - start_time, 2),
    }
    print("=== ResumeBench Genuine Acquisition Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Acquire Stage 1 datasets into DATA_DIR.")
    parser.add_argument(
        "--budget-bytes",
        type=int,
        default=DOWNLOAD_BUDGET_BYTES,
        help="Maximum network download budget in bytes for this run.",
    )
    parser.add_argument(
        "--resumebench-real",
        action="store_true",
        help="Selectively acquire only genuine anonymized PDFs from Careerflow/ResumeBench.",
    )
    args = parser.parse_args()
    if args.resumebench_real:
        acquire_resumebench_real(budget_bytes=args.budget_bytes)
    else:
        acquire_all(budget_bytes=args.budget_bytes)
