"""Unit and integration tests for DocuSafe AI Stage 1, Phase 1.3 preprocessing."""

from __future__ import annotations

import csv
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from ml.config import DATA_DIR, DOCUMENT_CLASSES, PROCESSED_DATA_DIR, UNKNOWN_CLASS
from ml.preprocess import (
    DOCUMENTS_COLUMNS,
    EXCLUDED_COLUMNS,
    SPLITS_COLUMNS,
    _assign_group_aware_splits,
    clean_and_mask_text,
    deduplicate_records,
    evaluate_text_quality,
    extract_document_text,
)


def test_pdf_native_extraction(tmp_path: Path) -> None:
    """Verify PyMuPDF extracts native text from a multi-page PDF in page order."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page One Invoice Summary Total Amount Due $150.00 Date 2025-01-10")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page Two Payment Terms Net 30 Thank you for your business.")
    doc.save(pdf_path)
    doc.close()

    res = extract_document_text(pdf_path, "pdf", "doc_pdf_1")
    assert res.status == "ok"
    assert res.extraction_method == "native_pdf"
    assert res.native_pages == 2
    assert res.ocr_pages == 0
    assert res.cleaned_text.index("Page One") < res.cleaned_text.index("Page Two")


def test_image_ocr_extraction(tmp_path: Path) -> None:
    """Verify Tesseract OCR extracts readable English text from a PNG image."""
    img_path = tmp_path / "receipt.png"
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 60), "RECEIPT TOTAL 42.50 USD", fill="black")
    img.save(img_path)

    res = extract_document_text(img_path, "png", "doc_img_1")
    assert res.status == "ok"
    assert res.extraction_method == "ocr_image"
    assert "RECEIPT" in res.cleaned_text.upper() or "TOTAL" in res.cleaned_text.upper()


def test_text_cleaning_and_privacy_masking() -> None:
    """Verify normalization, meaningful pattern preservation, and conservative PII masking."""
    raw = (
        "Invoice #INV-2025-009\r\n"
        "Date: 2025-02-14   Total: $1,250.00\n"
        "Contact: jane.doe@example.com or +1 555-234-5678\n"
        "PAN: ABCDE1234F   SSN: 123-45-6789\n"
        "multi-\nline word ||||"
    )
    cleaned = clean_and_mask_text(raw)
    assert "INV-2025-009" in cleaned
    assert "$1,250.00" in cleaned
    assert "jane.doe@example.com" not in cleaned
    assert "[EMAIL]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[PAN]" in cleaned
    assert "[SSN]" in cleaned
    assert "multiline word" in cleaned


def test_empty_and_invalid_documents(tmp_path: Path) -> None:
    """Verify missing, empty, corrupt, and low-quality documents are flagged properly."""
    missing = extract_document_text(tmp_path / "missing.pdf", "pdf", "d_miss")
    assert missing.status == "missing_or_empty_file"

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    assert extract_document_text(empty_file, "png", "d_empty").status == "missing_or_empty_file"

    corrupt_pdf = tmp_path / "bad.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf")
    assert extract_document_text(corrupt_pdf, "pdf", "d_bad").status == "unreadable_or_corrupt"

    assert evaluate_text_quality("", "Invoice") == "empty_text"
    assert evaluate_text_quality("hi", "Letter") == "insufficient_text"
    assert evaluate_text_quality("TOTAL 12.50 CASH 20.00", "Receipt") is None


def test_duplicate_detection_and_cross_label_conflicts() -> None:
    """Verify exact/near duplicates are removed and cross-label conflicts excluded."""
    base_text = (
        "Dear Customer please find attached your monthly statement for services rendered "
        "during January 2025 totaling five hundred dollars due upon receipt."
    )
    records = [
        {
            "document_id": "d1",
            "label": "Letter",
            "source_name": "SEC",
            "group_id": "g1",
            "original_split": "test",
            "cleaned_text": base_text,
            "extraction_method": "native_pdf",
            "data_origin": "genuine",
        },
        {
            "document_id": "d2",
            "label": "Letter",
            "source_name": "SEC",
            "group_id": "g2",
            "original_split": "train",
            "cleaned_text": base_text,  # exact duplicate of official test doc
            "extraction_method": "native_pdf",
            "data_origin": "genuine",
        },
        {
            "document_id": "d3",
            "label": "Form",
            "source_name": "OPM",
            "group_id": "g3",
            "original_split": "unspecified",
            "cleaned_text": "Official Form Section A Applicant Name Date Signature Page One",
            "extraction_method": "native_pdf",
            "data_origin": "genuine",
        },
        {
            "document_id": "d4",
            "label": "Invoice",
            "source_name": "Synth",
            "group_id": "g4",
            "original_split": "train",
            "cleaned_text": "Official Form Section A Applicant Name Date Signature Page One",
            "extraction_method": "ocr_image",
            "data_origin": "synthetic",
        },
    ]
    kept, excluded = deduplicate_records(records)
    kept_ids = {r["document_id"] for r in kept}
    excl_map = {r["document_id"]: r["exclusion_reason"] for r in excluded}
    assert kept_ids == {"d1"}
    assert excl_map["d2"] == "exact_text_duplicate"
    assert excl_map["d3"] == "cross_label_exact_duplicate"
    assert excl_map["d4"] == "cross_label_exact_duplicate"


def test_group_aware_splits_boundaries_and_reproducibility() -> None:
    """Verify group isolation, official test boundaries, Unknown exclusion, and genuine/synthetic split separation."""
    recs = []
    # 20 genuine Letter docs across 10 groups (2 docs per group) + 1 official test doc
    for g in range(10):
        for k in range(2):
            recs.append(
                {
                    "document_id": f"let_{g}_{k}",
                    "label": "Letter",
                    "source_name": "SEC" if g % 2 == 0 else "FED",
                    "group_id": f"grp_let_{g}",
                    "original_split": "test" if (g == 0 and k == 0) else "unspecified",
                    "cleaned_text": f"Letter content {g} {k}",
                    "extraction_method": "native_pdf",
                    "data_origin": "genuine",
                }
            )
    # Synthetic invoices separated by official split (train, validation_synthetic, test_synthetic)
    for i, sp in enumerate(["test", "validation", "train", "train"]):
        recs.append(
            {
                "document_id": f"inv_{i}",
                "label": "Invoice",
                "source_name": "katanaml",
                "group_id": f"grp_inv_{i}",
                "original_split": sp,
                "cleaned_text": f"Invoice {i}",
                "extraction_method": "ocr_image",
                "data_origin": "synthetic",
            }
        )
    # Placeholder resumes stay train-only; any validation/test placeholder is excluded
    recs.append(
        {
            "document_id": "res_ph_train",
            "label": "Resume",
            "source_name": "LithiVR/Resumes",
            "group_id": "grp_ph_0",
            "original_split": "train",
            "cleaned_text": "Placeholder resume train",
            "extraction_method": "native_pdf",
            "data_origin": "placeholder",
        }
    )
    recs.append(
        {
            "document_id": "res_ph_test",
            "label": "Resume",
            "source_name": "LithiVR/Resumes",
            "group_id": "grp_ph_1",
            "original_split": "test",
            "cleaned_text": "Placeholder resume test",
            "extraction_method": "native_pdf",
            "data_origin": "placeholder",
        }
    )
    # Unknown docs
    for i, sp in enumerate(["validation", "test"]):
        recs.append(
            {
                "document_id": f"unk_{i}",
                "label": UNKNOWN_CLASS,
                "source_name": "DocLayNet",
                "group_id": f"grp_unk_{i}",
                "original_split": sp,
                "cleaned_text": f"Report {i}",
                "extraction_method": "native_pdf",
                "data_origin": "genuine",
            }
        )

    splits1, excl1 = _assign_group_aware_splits(recs, seed=42)
    splits2, excl2 = _assign_group_aware_splits(recs, seed=42)
    assert splits1 == splits2
    assert excl1 == excl2

    by_id = {r["document_id"]: r for r in splits1}
    excl_map = {e["document_id"]: e["exclusion_reason"] for e in excl1}
    # Official genuine test preserved; sibling in same group excluded rather than leaked
    assert by_id["let_0_0"]["split"] == "test_genuine"
    assert "let_0_1" in excl_map
    # Synthetic routed into separated evaluation partitions and train
    assert by_id["inv_0"]["split"] == "test_synthetic"
    assert by_id["inv_1"]["split"] == "validation_synthetic"
    assert by_id["inv_2"]["split"] == "train"
    assert by_id["inv_3"]["split"] == "train"
    # Placeholder stays train-only
    assert by_id["res_ph_train"]["split"] == "train"
    assert excl_map["res_ph_test"] == "placeholder_eval_excluded"
    # Unknown kept out of known splits
    assert by_id["unk_0"]["split"] == "unknown_val"
    assert by_id["unk_1"]["split"] == "unknown_test"
    assert all(
        r["split"] not in ("train", "validation_genuine", "test_genuine", "validation_synthetic", "test_synthetic")
        for r in splits1
        if r["label"] == UNKNOWN_CLASS
    )


def test_processed_outputs_integration() -> None:
    """Integration check on actual processed CSVs in DATA_DIR/processed/."""
    docs_path = PROCESSED_DATA_DIR / "documents.csv"
    splits_path = PROCESSED_DATA_DIR / "splits.csv"
    excl_path = PROCESSED_DATA_DIR / "excluded.csv"
    manifest_path = DATA_DIR / "manifest.csv"

    assert docs_path.is_file()
    assert splits_path.is_file()
    assert excl_path.is_file()

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest_by_id = {r["document_id"]: r for r in manifest_rows}
    manifest_ids = set(manifest_by_id.keys())

    with docs_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == DOCUMENTS_COLUMNS
        docs = list(reader)
    with splits_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == SPLITS_COLUMNS
        splits = list(reader)
    with excl_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == EXCLUDED_COLUMNS
        excl = list(reader)

    doc_ids = {r["document_id"] for r in docs}
    split_ids = {r["document_id"] for r in splits}
    excl_ids = {r["document_id"] for r in excl}
    assert doc_ids == split_ids
    assert doc_ids.isdisjoint(excl_ids)
    assert (doc_ids | excl_ids) == manifest_ids

    # Zero group leakage and strict genuine/synthetic/ResumeBench split isolation
    origin_by_id = {r["document_id"]: r["data_origin"] for r in docs}
    known_group_splits: dict[str, set[str]] = {}
    valid_known_splits = (
        "train",
        "validation_genuine",
        "test_genuine",
        "validation_synthetic",
        "test_synthetic",
    )
    for r in splits:
        did = r["document_id"]
        if r["label"] == UNKNOWN_CLASS:
            assert r["split"] in ("unknown_val", "unknown_test")
        else:
            assert r["label"] in DOCUMENT_CLASSES
            assert r["split"] in valid_known_splits
            origin = origin_by_id[did]
            if r["split"] in ("validation_genuine", "test_genuine"):
                assert origin == "genuine"
            elif r["split"] in ("validation_synthetic", "test_synthetic"):
                assert origin == "synthetic"
            if origin == "placeholder":
                assert r["split"] == "train"
            if manifest_by_id[did]["source_name"] == "Careerflow/ResumeBench":
                assert r["label"] == "Resume"
                assert origin == "genuine"
                assert r["split"] == "test_genuine"
            known_group_splits.setdefault(r["group_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in known_group_splits.values()), "Group leakage detected across splits!"
