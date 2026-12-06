"""Stage 1, Phase 1.3: Document text extraction, cleaning, quality filtering,
deduplication, and group-aware data partitioning for DocuSafe AI.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import time
import unicodedata
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import psutil
import pymupdf
import pytesseract
from PIL import Image, ImageOps

from ml.config import (
    DATA_DIR,
    DOCUMENT_CLASSES,
    PROCESSED_DATA_DIR,
    TESSERACT_CMD,
    UNKNOWN_CLASS,
)

SEED = 42
MAX_WORKERS = 2
PDF_DPI = 200
MAX_PDF_PAGES = 20
MAX_IMAGE_DIM = 1800
OCR_TIMEOUT_SECONDS = 30
MIN_NATIVE_PAGE_ALNUM = 25
MIN_NATIVE_PRINTABLE_RATIO = 0.70
NEAR_DUP_JACCARD_THRESHOLD = 0.85

DOCUMENTS_COLUMNS: tuple[str, ...] = (
    "document_id",
    "label",
    "source_name",
    "group_id",
    "cleaned_text",
    "extraction_method",
    "data_origin",
)

SPLITS_COLUMNS: tuple[str, ...] = (
    "document_id",
    "label",
    "group_id",
    "split",
)

EXCLUDED_COLUMNS: tuple[str, ...] = (
    "document_id",
    "label",
    "exclusion_reason",
)

# High-frequency English & common business-document words for lightweight language checking.
_ENGLISH_HINT_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "of", "to", "in", "for", "is", "on", "that", "with", "as",
        "by", "from", "at", "or", "an", "be", "this", "are", "was", "you", "we",
        "your", "our", "not", "have", "has", "will", "all", "if", "any", "total",
        "date", "invoice", "receipt", "amount", "tax", "subtotal", "cash",
        "balance", "due", "name", "address", "phone", "email", "page", "form",
        "section", "please", "dear", "sincerely", "experience", "education",
        "skills", "summary", "work", "number", "payment", "item", "qty", "price",
        "company", "federal", "department", "office", "information", "statement",
    }
)

# Conservative privacy-masking patterns. Regex masking reduces recognizable PII
# exposure in processed artifacts but does not guarantee complete anonymization.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\xad]")
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])")
_NOISE_RUN_RE = re.compile(r"[|_~=`]{3,}")


@dataclass(frozen=True)
class ExtractionResult:
    """Result of extracting and cleaning text from one raw document."""

    document_id: str
    status: str  # "ok" or an exclusion reason
    raw_text: str
    cleaned_text: str
    extraction_method: str
    native_pages: int = 0
    ocr_pages: int = 0


def compute_config_fingerprint() -> str:
    """Return a deterministic fingerprint of preprocessing parameters."""
    payload = {
        "pdf_dpi": PDF_DPI,
        "max_pdf_pages": MAX_PDF_PAGES,
        "max_image_dim": MAX_IMAGE_DIM,
        "min_native_page_alnum": MIN_NATIVE_PAGE_ALNUM,
        "min_native_printable_ratio": MIN_NATIVE_PRINTABLE_RATIO,
        "near_dup_threshold": NEAR_DUP_JACCARD_THRESHOLD,
        "cleaning_version": 1,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def classify_data_origin(source_name: str) -> str:
    """Classify a manifest source into genuine, synthetic, placeholder, or uncertain."""
    genuine_prefixes = (
        "Voxel51/consolidated_receipt_dataset",
        "SEC EDGAR Staff Comment Letters",
        "Federal Reserve SR Letters",
        "U.S. OPM Standard & Optional Forms",
        "jbarrow/CommonForms",
        "docling-project/DocLayNet-v1.2",
        "Careerflow/ResumeBench",
    )
    synthetic_prefixes = (
        "katanaml-org/invoices-donut-data-v1",
        "drew-ipp/invoice-extraction-benchmark",
        "AyoubChLin/Company-document-dataset-v2",
        "albertobarnabo/synthetic-receipts-ocr",
        "sukhrobnurali/resume-parsing-vision",
        "hyturing/US_tax_forms_donut",
    )
    if source_name.startswith(genuine_prefixes):
        return "genuine"
    if source_name.startswith(synthetic_prefixes):
        return "synthetic"
    if source_name.startswith("LithiVR/Resumes"):
        return "placeholder"
    return "uncertain"


def _is_usable_native_text(text: str) -> bool:
    """Check whether native PDF page text has sufficient readable alphanumeric content."""
    stripped = text.strip()
    if not stripped:
        return False
    alnum = sum(1 for ch in stripped if ch.isalnum())
    if alnum < MIN_NATIVE_PAGE_ALNUM:
        return False
    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\r\t")
    return (printable / max(1, len(stripped))) >= MIN_NATIVE_PRINTABLE_RATIO


def _prepare_image_for_ocr(img: Image.Image) -> Image.Image:
    """Normalize EXIF orientation, convert to grayscale, and cap extreme dimensions."""
    oriented = ImageOps.exif_transpose(img)
    gray = oriented.convert("L")
    w, h = gray.size
    max_side = max(w, h)
    if max_side > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / float(max_side)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        gray = gray.resize(new_size, Image.Resampling.LANCZOS)
    return gray


def _run_tesseract(img: Image.Image, timeout_sec: int = OCR_TIMEOUT_SECONDS) -> str:
    """Execute Tesseract OCR with configured path and English language support."""
    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    return pytesseract.image_to_string(img, lang="eng", timeout=timeout_sec)


def clean_and_mask_text(text: str) -> str:
    """Normalize text, clean basic OCR noise, and mask recognizable sensitive IDs."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")
    norm = _CONTROL_CHARS_RE.sub("", norm)
    norm = _HYPHEN_BREAK_RE.sub("", norm)
    norm = _NOISE_RUN_RE.sub(" ", norm)

    # Conservative privacy masking before whitespace collapse across lines.
    norm = _EMAIL_RE.sub("[EMAIL]", norm)
    norm = _SSN_RE.sub("[SSN]", norm)
    norm = _PAN_RE.sub("[PAN]", norm)
    norm = _IBAN_RE.sub("[IBAN]", norm)
    norm = _CARD_RE.sub("[CARD]", norm)
    norm = _PHONE_RE.sub("[PHONE]", norm)

    cleaned_lines: list[str] = []
    for line in norm.split("\n"):
        collapsed = " ".join(line.split())
        if collapsed:
            cleaned_lines.append(collapsed)
    return "\n".join(cleaned_lines).strip()


def extract_document_text(
    file_path: Path,
    file_format: str,
    document_id: str,
) -> ExtractionResult:
    """Extract and clean text from a PDF, JPG, or PNG document."""
    if not file_path.is_file() or file_path.stat().st_size == 0:
        return ExtractionResult(document_id, "missing_or_empty_file", "", "", "none")

    fmt = file_format.lower().strip()
    try:
        if fmt == "pdf":
            doc = pymupdf.open(file_path)
            try:
                num_pages = len(doc)
                if num_pages == 0:
                    return ExtractionResult(document_id, "empty_pdf", "", "", "none")
                if num_pages > MAX_PDF_PAGES:
                    return ExtractionResult(document_id, "exceeds_page_limit", "", "", "none")

                page_texts: list[str] = []
                native_pages = 0
                ocr_pages = 0
                for page in doc:
                    native = page.get_text("text") or ""
                    if _is_usable_native_text(native):
                        page_texts.append(native)
                        native_pages += 1
                    else:
                        pix = page.get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY)
                        img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                        ocr_text = _run_tesseract(img)
                        page_texts.append(ocr_text)
                        ocr_pages += 1
            finally:
                doc.close()

            combined = "\n\n".join(page_texts)
            if ocr_pages == 0:
                method = "native_pdf"
            elif native_pages == 0:
                method = "ocr_pdf"
            else:
                method = "hybrid_pdf"
            cleaned = clean_and_mask_text(combined)
            return ExtractionResult(
                document_id, "ok", combined, cleaned, method, native_pages, ocr_pages
            )

        if fmt in ("jpg", "jpeg", "png"):
            with Image.open(file_path) as raw_img:
                prepared = _prepare_image_for_ocr(raw_img)
                ocr_text = _run_tesseract(prepared)
            cleaned = clean_and_mask_text(ocr_text)
            return ExtractionResult(document_id, "ok", ocr_text, cleaned, "ocr_image", 0, 1)

        return ExtractionResult(document_id, "unsupported_format", "", "", "none")
    except pytesseract.TesseractError:
        return ExtractionResult(document_id, "ocr_failed", "", "", "none")
    except RuntimeError as exc:
        if "timeout" in str(exc).lower():
            return ExtractionResult(document_id, "ocr_timeout", "", "", "none")
        return ExtractionResult(document_id, "unreadable_or_corrupt", "", "", "none")
    except Exception:
        return ExtractionResult(document_id, "unreadable_or_corrupt", "", "", "none")


def evaluate_text_quality(cleaned_text: str, label: str) -> str | None:
    """Return an exclusion reason if text is unusable or clearly non-English, else None."""
    if not cleaned_text or not cleaned_text.strip():
        return "empty_text"

    non_ws = sum(1 for ch in cleaned_text if not ch.isspace())
    alnum_tokens = re.findall(r"[A-Za-z0-9]{2,}", cleaned_text)
    alpha_words = re.findall(r"[A-Za-z]{2,}", cleaned_text.lower())

    if label == "Receipt":
        if non_ws < 15 or len(alnum_tokens) < 3:
            return "insufficient_text"
    else:
        if non_ws < 40 or len(alnum_tokens) < 10 or len(alpha_words) < 4:
            return "insufficient_text"

    all_alpha = [ch for ch in cleaned_text if ch.isalpha()]
    ascii_alpha = [ch for ch in all_alpha if "a" <= ch.lower() <= "z"]
    if len(all_alpha) >= 15 and (len(ascii_alpha) / len(all_alpha)) < 0.75:
        return "non_english_script"

    # For longer Latin-script documents, verify at least minimal English vocabulary presence
    # while allowing mixed-language receipts (e.g., CORD v1 with English receipt headers).
    if len(alpha_words) >= 35:
        eng_hits = sum(1 for w in alpha_words if w in _ENGLISH_HINT_WORDS)
        hit_ratio = eng_hits / len(alpha_words)
        min_hits = 2 if label == "Receipt" else 3
        min_ratio = 0.025 if label == "Receipt" else 0.04
        if eng_hits < min_hits or hit_ratio < min_ratio:
            return "non_english_language"

    return None


def _normalized_for_dedup(text: str) -> str:
    """Canonical lowercase whitespace-collapsed representation for duplicate checks."""
    return " ".join(text.lower().split())


def _word_shingles(norm_text: str, k: int = 5) -> set[int]:
    """Compute hashed k-word shingles for efficient near-duplicate similarity."""
    words = norm_text.split()
    if len(words) < k:
        return {zlib.crc32(norm_text.encode("utf-8"))} if words else set()
    return {
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8"))
        for i in range(len(words) - k + 1)
    }


def _minhash_bands(shingles: set[int], num_hashes: int = 20, band_size: int = 4) -> list[tuple[int, tuple[int, ...]]]:
    """Compute compact banded MinHash keys to avoid O(N^2) pairwise comparisons."""
    if not shingles:
        return []
    sig: list[int] = []
    for seed_idx in range(num_hashes):
        salt = (seed_idx + 1) * 0x9E3779B1
        sig.append(min(((h ^ salt) & 0xFFFFFFFF) for h in shingles))
    return [
        (b, tuple(sig[b * band_size : (b + 1) * band_size]))
        for b in range(num_hashes // band_size)
    ]


def _priority_key(row: dict[str, str]) -> tuple[int, int, str]:
    """Rank records so official test and genuine documents take precedence over dev/synthetic."""
    split_rank = {"test": 3, "validation": 2, "train": 1, "unspecified": 1}.get(
        row.get("original_split", ""), 0
    )
    origin_rank = {"genuine": 3, "uncertain": 2, "synthetic": 1, "placeholder": 0}.get(
        row.get("data_origin", ""), 0
    )
    return (split_rank, origin_rank, row["document_id"])


def deduplicate_records(
    records: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Remove exact-text and near-duplicate leakage while flagging cross-label conflicts."""
    if not records:
        return [], []

    # 1. Exact normalized-text deduplication
    by_text_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in records:
        norm = _normalized_for_dedup(rec["cleaned_text"])
        thash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        rec["_norm_text"] = norm
        rec["_text_hash"] = thash
        by_text_hash[thash].append(rec)

    excluded: list[dict[str, str]] = []
    surviving: list[dict[str, str]] = []

    for group in by_text_hash.values():
        labels = {r["label"] for r in group}
        if len(labels) > 1:
            for r in group:
                excluded.append(
                    {
                        "document_id": r["document_id"],
                        "label": r["label"],
                        "exclusion_reason": "cross_label_exact_duplicate",
                    }
                )
            continue
        group_sorted = sorted(group, key=_priority_key, reverse=True)
        surviving.append(group_sorted[0])
        for dup in group_sorted[1:]:
            excluded.append(
                {
                    "document_id": dup["document_id"],
                    "label": dup["label"],
                    "exclusion_reason": "exact_text_duplicate",
                }
            )

    # 2. Lightweight MinHash-banded near-duplicate check
    shingles_map: dict[str, set[int]] = {}
    buckets: dict[tuple[int, tuple[int, ...]], list[dict[str, str]]] = defaultdict(list)
    for rec in surviving:
        shingles = _word_shingles(rec["_norm_text"], k=5)
        shingles_map[rec["document_id"]] = shingles
        for bkey in _minhash_bands(shingles):
            buckets[bkey].append(rec)

    by_id = {r["document_id"]: r for r in surviving}
    dropped_reasons: dict[str, str] = {}

    checked_pairs: set[tuple[str, str]] = set()
    for candidates in buckets.values():
        if len(candidates) < 2:
            continue
        for i in range(len(candidates)):
            a = candidates[i]
            aid = a["document_id"]
            if aid in dropped_reasons:
                continue
            sa = shingles_map[aid]
            if len(sa) < 5:
                continue
            for j in range(i + 1, len(candidates)):
                b = candidates[j]
                bid = b["document_id"]
                if bid in dropped_reasons or aid == bid:
                    continue
                pair = (aid, bid) if aid < bid else (bid, aid)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)

                sb = shingles_map[bid]
                if len(sb) < 5:
                    continue
                len_ratio = min(len(sa), len(sb)) / max(len(sa), len(sb))
                if len_ratio < 0.75:
                    continue
                inter = len(sa & sb)
                jaccard = inter / (len(sa) + len(sb) - inter)
                if jaccard >= NEAR_DUP_JACCARD_THRESHOLD:
                    if a["label"] != b["label"]:
                        dropped_reasons[aid] = "cross_label_near_duplicate"
                        dropped_reasons[bid] = "cross_label_near_duplicate"
                    else:
                        # Keep higher-priority document (official test / genuine), drop near-duplicate.
                        loser = b if _priority_key(a) >= _priority_key(b) else a
                        dropped_reasons[loser["document_id"]] = "near_duplicate_text"

    final_kept: list[dict[str, str]] = []
    for rec in surviving:
        did = rec["document_id"]
        if did in dropped_reasons:
            excluded.append(
                {
                    "document_id": did,
                    "label": rec["label"],
                    "exclusion_reason": dropped_reasons[did],
                }
            )
        else:
            final_kept.append(rec)

    # Clean internal temporary keys
    for rec in final_kept:
        rec.pop("_norm_text", None)
        rec.pop("_text_hash", None)

    return final_kept, excluded


def _assign_group_aware_splits(
    records: list[dict[str, str]],
    seed: int = SEED,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Create reproducible, group-disjoint splits respecting official test boundaries and origin rules."""
    rng = random.Random(seed)
    split_rows: list[dict[str, str]] = []
    extra_excluded: list[dict[str, str]] = []

    # Step A: Check for group_ids that span multiple labels (exclude ambiguous cross-label groups)
    group_labels: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        group_labels[rec["group_id"]].add(rec["label"])

    valid_records: list[dict[str, str]] = []
    for rec in records:
        if len(group_labels[rec["group_id"]]) > 1:
            extra_excluded.append(
                {
                    "document_id": rec["document_id"],
                    "label": rec["label"],
                    "exclusion_reason": "cross_label_group_conflict",
                }
            )
        else:
            valid_records.append(rec)

    # Step B: Partition Unknown separately (must never enter supervised training)
    unknown_recs = [r for r in valid_records if r["label"] == UNKNOWN_CLASS]
    known_recs = [r for r in valid_records if r["label"] != UNKNOWN_CLASS]

    unk_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in unknown_recs:
        unk_groups[r["group_id"]].append(r)

    for gid in sorted(unk_groups):
        grp = unk_groups[gid]
        splits_in_grp = {r["original_split"] for r in grp}
        if "test" in splits_in_grp:
            for r in grp:
                if r["original_split"] == "test":
                    split_rows.append(
                        {"document_id": r["document_id"], "label": r["label"], "group_id": gid, "split": "unknown_test"}
                    )
                else:
                    extra_excluded.append(
                        {"document_id": r["document_id"], "label": r["label"], "exclusion_reason": "group_crossed_test_boundary"}
                    )
        elif "validation" in splits_in_grp:
            for r in grp:
                split_rows.append(
                    {"document_id": r["document_id"], "label": r["label"], "group_id": gid, "split": "unknown_val"}
                )
        else:
            target = "unknown_val" if rng.random() < 0.60 else "unknown_test"
            for r in grp:
                split_rows.append(
                    {"document_id": r["document_id"], "label": r["label"], "group_id": gid, "split": target}
                )

    # Step C: Partition known classes per class while guaranteeing zero group leakage
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in known_recs:
        by_label[r["label"]].append(r)

    for label in DOCUMENT_CLASSES:
        cls_recs = by_label.get(label, [])
        if not cls_recs:
            continue

        # Partition by group_id
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in cls_recs:
            groups[r["group_id"]].append(r)

        genuine_test_groups: list[tuple[str, list[dict[str, str]]]] = []
        genuine_val_groups: list[tuple[str, list[dict[str, str]]]] = []
        genuine_free_groups: list[tuple[str, list[dict[str, str]]]] = []
        synthetic_train_groups: list[tuple[str, list[dict[str, str]]]] = []
        synthetic_val_groups: list[tuple[str, list[dict[str, str]]]] = []
        synthetic_test_groups: list[tuple[str, list[dict[str, str]]]] = []

        for gid in sorted(groups):
            grp = groups[gid]
            origins = {r["data_origin"] for r in grp}
            orig_splits = {r["original_split"] for r in grp}

            # Keep placeholder documents strictly restricted to training (never validation/test).
            if origins == {"placeholder"}:
                kept_train = []
                for r in grp:
                    if r.get("original_split") in ("validation", "test"):
                        extra_excluded.append(
                            {
                                "document_id": r["document_id"],
                                "label": label,
                                "exclusion_reason": "placeholder_eval_excluded",
                            }
                        )
                    else:
                        kept_train.append(r)
                if kept_train:
                    synthetic_train_groups.append((gid, kept_train))
                continue

            # Synthetic groups stay strictly separated into train, validation_synthetic, and test_synthetic.
            if origins <= {"synthetic", "placeholder"}:
                if "placeholder" in origins:
                    for r in grp:
                        if r["data_origin"] == "placeholder" and r.get("original_split") not in ("validation", "test"):
                            synthetic_train_groups.append((gid, [r]))
                        else:
                            extra_excluded.append(
                                {
                                    "document_id": r["document_id"],
                                    "label": label,
                                    "exclusion_reason": "mixed_placeholder_synthetic_group_excluded",
                                }
                            )
                    continue

                if orig_splits <= {"train", "unspecified"}:
                    synthetic_train_groups.append((gid, grp))
                elif orig_splits == {"validation"}:
                    synthetic_val_groups.append((gid, grp))
                elif orig_splits == {"test"}:
                    synthetic_test_groups.append((gid, grp))
                elif orig_splits & {"train", "unspecified"}:
                    # Preserve existing train documents and exclude conflicting recovered eval documents.
                    train_docs = [r for r in grp if r.get("original_split") in ("train", "unspecified", "")]
                    eval_docs = [r for r in grp if r.get("original_split") in ("validation", "test")]
                    if train_docs:
                        synthetic_train_groups.append((gid, train_docs))
                    for r in eval_docs:
                        extra_excluded.append(
                            {
                                "document_id": r["document_id"],
                                "label": label,
                                "exclusion_reason": "synthetic_group_crossed_train_boundary",
                            }
                        )
                else:
                    # Group crosses validation and test: keep test only, exclude validation.
                    test_docs = [r for r in grp if r.get("original_split") == "test"]
                    val_docs = [r for r in grp if r.get("original_split") != "test"]
                    if test_docs:
                        synthetic_test_groups.append((gid, test_docs))
                    for r in val_docs:
                        extra_excluded.append(
                            {
                                "document_id": r["document_id"],
                                "label": label,
                                "exclusion_reason": "group_crossed_test_boundary",
                            }
                        )
                continue

            if "uncertain" in origins:
                for r in grp:
                    extra_excluded.append(
                        {
                            "document_id": r["document_id"],
                            "label": label,
                            "exclusion_reason": "uncertain_data_origin",
                        }
                    )
                continue

            # Genuine groups: strictly respect official test & validation boundaries.
            if "test" in orig_splits:
                kept_grp = []
                for r in grp:
                    if r["original_split"] == "test":
                        kept_grp.append(r)
                    else:
                        extra_excluded.append(
                            {
                                "document_id": r["document_id"],
                                "label": label,
                                "exclusion_reason": "group_crossed_test_boundary",
                            }
                        )
                if kept_grp:
                    genuine_test_groups.append((gid, kept_grp))
            elif "validation" in orig_splits:
                kept_grp = []
                for r in grp:
                    if r["original_split"] == "validation":
                        kept_grp.append(r)
                    else:
                        extra_excluded.append(
                            {
                                "document_id": r["document_id"],
                                "label": label,
                                "exclusion_reason": "group_crossed_validation_boundary",
                            }
                        )
                if kept_grp:
                    genuine_val_groups.append((gid, kept_grp))
            else:
                genuine_free_groups.append((gid, grp))

        # Assign locked official genuine test/val, synthetic train/val/test groups
        for gid, grp in genuine_test_groups:
            for r in grp:
                split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "test_genuine"})
        for gid, grp in genuine_val_groups:
            for r in grp:
                split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "validation_genuine"})
        for gid, grp in synthetic_train_groups:
            for r in grp:
                split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "train"})
        for gid, grp in synthetic_val_groups:
            for r in grp:
                split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "validation_synthetic"})
        for gid, grp in synthetic_test_groups:
            for r in grp:
                split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "test_synthetic"})

        # Distribute genuine free groups (~70% train / ~15% val / ~15% test of class total,
        # accounting for locked test/val/synthetic counts and keeping source diversity).
        if genuine_free_groups:
            n_locked_test = sum(len(g) for _, g in genuine_test_groups)
            n_locked_val = sum(len(g) for _, g in genuine_val_groups)
            n_synth_train = sum(len(g) for _, g in synthetic_train_groups)
            n_free = sum(len(g) for _, g in genuine_free_groups)
            n_total = n_locked_test + n_locked_val + n_synth_train + n_free

            desired_test = max(n_locked_test, round(0.15 * n_total))
            desired_val = max(n_locked_val, round(0.15 * n_total))
            need_test = max(0, desired_test - n_locked_test)
            need_val = max(0, desired_val - n_locked_val)

            # Stratify genuine free groups by source_name so multi-agency sources appear in all splits.
            by_source: dict[str, list[tuple[str, list[dict[str, str]]]]] = defaultdict(list)
            for gid, grp in genuine_free_groups:
                by_source[grp[0]["source_name"]].append((gid, grp))

            src_keys = sorted(by_source.keys())
            ordered_free: list[tuple[str, list[dict[str, str]]]] = []
            for sk in src_keys:
                rng.shuffle(by_source[sk])
            # Interleave across sources so proportional slicing preserves source diversity
            while any(by_source.values()):
                for sk in src_keys:
                    if by_source[sk]:
                        ordered_free.append(by_source[sk].pop(0))

            # If total genuine docs in this class is tiny (< 10), do not force split
            n_genuine_total = n_locked_test + n_locked_val + n_free
            if n_genuine_total < 10:
                for gid, grp in ordered_free:
                    for r in grp:
                        split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": "train"})
            else:
                test_acc = 0
                val_acc = 0
                for gid, grp in ordered_free:
                    if test_acc < need_test:
                        target_split = "test_genuine"
                        test_acc += len(grp)
                    elif val_acc < need_val:
                        target_split = "validation_genuine"
                        val_acc += len(grp)
                    else:
                        target_split = "train"
                    for r in grp:
                        split_rows.append({"document_id": r["document_id"], "label": label, "group_id": gid, "split": target_split})

    return split_rows, extra_excluded


def _load_extraction_cache(cache_path: Path, fp_path: Path, expected_fp: str) -> dict[str, dict]:
    """Load cached extraction outputs if config fingerprint matches, else clear stale cache."""
    if not fp_path.is_file() or fp_path.read_text(encoding="utf-8").strip() != expected_fp:
        if cache_path.is_file():
            cache_path.unlink()
        fp_path.parent.mkdir(parents=True, exist_ok=True)
        fp_path.write_text(expected_fp, encoding="utf-8")
        return {}

    cached: dict[str, dict] = {}
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cached[rec["document_id"]] = rec
                except Exception:
                    continue
    return cached


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def run_preprocessing(
    data_dir: Path = DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    seed: int = SEED,
) -> dict:
    """Execute full Phase 1.3 preprocessing, deduplication, and group-aware splitting."""
    t0 = time.monotonic()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    manifest_path = data_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / ".extract_cache.jsonl"
    fp_path = processed_dir / ".preprocess_fingerprint"
    fingerprint = compute_config_fingerprint()
    cached = _load_extraction_cache(cache_path, fp_path, fingerprint)

    excluded_rows: list[dict[str, str]] = []
    to_extract: list[dict[str, str]] = []
    origin_counts: Counter[str] = Counter()

    for m in manifest_rows:
        origin = classify_data_origin(m["source_name"])
        m["data_origin"] = origin
        origin_counts[origin] += 1

        # Pre-filter placeholder samples locked to official validation/test splits
        # (placeholder resumes are train-only and not meaningful evaluation data).
        if (
            m["label"] != UNKNOWN_CLASS
            and origin == "placeholder"
            and m.get("original_split") in ("test", "validation")
        ):
            excluded_rows.append(
                {
                    "document_id": m["document_id"],
                    "label": m["label"],
                    "exclusion_reason": "placeholder_eval_excluded",
                }
            )
            continue

        if origin == "uncertain":
            excluded_rows.append(
                {
                    "document_id": m["document_id"],
                    "label": m["label"],
                    "exclusion_reason": "uncertain_data_origin",
                }
            )
            continue

        to_extract.append(m)

    pending = [m for m in to_extract if m["document_id"] not in cached]
    print(
        f"[PREPROCESS] manifest={len(manifest_rows)} | pre_excluded={len(excluded_rows)} "
        f"| cached={len(to_extract) - len(pending)} | to_extract={len(pending)}"
    )

    if pending:
        with cache_path.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                fut_map = {
                    pool.submit(
                        extract_document_text,
                        data_dir / m["file_path"],
                        m["file_format"],
                        m["document_id"],
                    ): m
                    for m in pending
                }
                done_count = 0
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
                    done_count += 1
                    if done_count % 50 == 0:
                        cf.flush()
                        rss_mb = proc.memory_info().rss / (1024 * 1024)
                        peak_rss_mb = max(peak_rss_mb, rss_mb)
                        print(f"  extracted {done_count}/{len(pending)} (rss={rss_mb:.1f} MiB)")

    # Quality & language filtering
    quality_passed: list[dict[str, str]] = []
    extraction_method_counts: Counter[str] = Counter()

    for m in to_extract:
        did = m["document_id"]
        ext = cached[did]
        if ext["status"] != "ok":
            excluded_rows.append(
                {
                    "document_id": did,
                    "label": m["label"],
                    "exclusion_reason": ext["status"],
                }
            )
            continue

        q_reason = evaluate_text_quality(ext["cleaned_text"], m["label"])
        if q_reason is not None:
            excluded_rows.append(
                {
                    "document_id": did,
                    "label": m["label"],
                    "exclusion_reason": q_reason,
                }
            )
            continue

        extraction_method_counts[ext["extraction_method"]] += 1
        quality_passed.append(
            {
                "document_id": did,
                "label": m["label"],
                "source_name": m["source_name"],
                "group_id": m["group_id"],
                "original_split": m["original_split"],
                "cleaned_text": ext["cleaned_text"],
                "extraction_method": ext["extraction_method"],
                "data_origin": m["data_origin"],
            }
        )

    # Deduplication & near-duplicate leakage prevention
    deduped_docs, dup_excluded = deduplicate_records(quality_passed)
    excluded_rows.extend(dup_excluded)

    # Group-aware splitting
    split_rows, split_excluded = _assign_group_aware_splits(deduped_docs, seed=seed)
    excluded_rows.extend(split_excluded)

    split_doc_ids = {r["document_id"] for r in split_rows}
    final_docs = [r for r in deduped_docs if r["document_id"] in split_doc_ids]

    _write_csv(processed_dir / "documents.csv", DOCUMENTS_COLUMNS, final_docs)
    _write_csv(processed_dir / "splits.csv", SPLITS_COLUMNS, split_rows)
    _write_csv(processed_dir / "excluded.csv", EXCLUDED_COLUMNS, excluded_rows)

    rss_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = max(peak_rss_mb, rss_mb)
    elapsed = time.monotonic() - t0

    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in split_rows:
        split_counts[r["label"]][r["split"]] += 1

    exclusion_counts = Counter(r["exclusion_reason"] for r in excluded_rows)
    summary = {
        "original_count": len(manifest_rows),
        "origin_counts": dict(origin_counts),
        "eligible_count": len(final_docs),
        "excluded_count": len(excluded_rows),
        "exclusion_reasons": dict(exclusion_counts),
        "extraction_methods": dict(extraction_method_counts),
        "splits_by_label": {k: dict(v) for k, v in split_counts.items()},
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    print("=== Preprocessing Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_preprocessing()
