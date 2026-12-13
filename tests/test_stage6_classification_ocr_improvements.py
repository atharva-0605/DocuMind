"""Phase 6.5.3.1 Verification: Document Classification Structural Checks & Quality-Aware OCR."""

from __future__ import annotations

import difflib
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from backend.config import get_settings
from backend.services.document_service import _extract_from_temp_file_sync
from ml.config import MODELS_DIR, UNKNOWN_CLASS
from ml.ocr_quality import (
    apply_targeted_preprocessing,
    assess_image_quality,
    score_ocr_text,
    should_accept_enhanced_ocr,
)
from ml.rejection import load_verified_predictor, predict_documents
from ml.structural import analyze_document_structure


def _get_font(size: int):
    for p in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/consola.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _cer(ref: str, hyp: str) -> float:
    sm = difflib.SequenceMatcher(None, " ".join(ref.split()), " ".join(hyp.split()))
    return max(0.0, 1.0 - sm.ratio())


def _render_sample_png(text: str, *, width: int = 1500, height: int = 1050, font_size: int = 28) -> Image.Image:
    img = Image.new("L", (width, height), 252)
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size)
    y = 85
    for line in text.splitlines():
        draw.text((80, y), line, fill=18, font=font)
        y += int(font_size * 2.1)
    return img


# ---------------------------------------------------------------------------
# 1. Classification Structural Disambiguation Tests (Model V2 Frozen)
# ---------------------------------------------------------------------------


def test_structural_conflict_catches_letter_predicted_as_form_without_hurting_form():
    bundle = load_verified_predictor(MODELS_DIR / "v2")

    # Modern regulatory/commission correspondence in the style that V2 predicts as Form
    modern_letter = (
        "FEDERAL ELECTION COMMISSION\n"
        "WASHINGTON, D.C. 20463\n"
        "May 14, 2025\n"
        "Re: Advisory Opinion Request AOR 2025-07\n"
        "Dear Ms. Counsel:\n"
        "Thank you for your letter requesting guidance regarding the reporting obligations of "
        "your committee under the Act. We are pleased to provide the following formal response. "
        "Please be advised that the proposed disbursements remain subject to periodic disclosure "
        "requirements detailed in our rules. Should you have any questions, please contact our office.\n"
        "Sincerely,\n"
        "For the Commission"
    )
    fillable_form = (
        "Form W-9 (Rev. March 2024)\n"
        "Department of the Treasury Internal Revenue Service\n"
        "Check appropriate box for federal tax classification: [ ] Individual [ ] C Corporation [ ] LLC\n"
        "Please print or type. Do not write in this space. For official use only.\n"
        "Part I Taxpayer Identification Number (TIN). Signature of taxpayer:"
    )

    res_letter_base = predict_documents(bundle, [modern_letter], structural_checks_enabled=False)[0]
    res_letter_enh = predict_documents(bundle, [modern_letter], structural_checks_enabled=True)[0]
    res_form_enh = predict_documents(bundle, [fillable_form], structural_checks_enabled=True)[0]

    # If baseline predicted Form wrongly, structural guard rejects to Unknown + preserves candidate
    if res_letter_base["accepted"] and res_letter_base["final_label"] == "Form":
        assert res_letter_enh["candidate_known_class"] == "Form"
        assert res_letter_enh["estimated_confidence"] == res_letter_base["estimated_confidence"]
        assert res_letter_enh["final_label"] == UNKNOWN_CLASS
        assert res_letter_enh["rejected"] is True
        assert res_letter_enh["structural_conflict_detected"] is True
        assert res_letter_enh["manual_review_recommended"] is True
        assert res_letter_enh["conflicting_evidence"]
    else:
        assert res_letter_enh["structural_assessment"]["strong_letter_structure"] is True

    # Real fillable Form keeps Form classification with zero conflict
    assert res_form_enh["structural_assessment"]["strong_form_structure"] is True
    assert res_form_enh["structural_conflict_detected"] is False


def test_cover_letter_and_resume_ambiguity_and_clean_classes():
    bundle = load_verified_predictor(MODELS_DIR / "v2")

    cover_letter = (
        "Subject: Application for Senior Backend Engineer Position\n"
        "Dear Hiring Manager,\n"
        "I am writing to express my strong interest in the Backend Engineer role. "
        "In my previous work I earned a Bachelor of Science in Computer Science and led Python microservices "
        "between Jan 2020 - Present, delivering distributed APIs and PostgreSQL tuning. "
        "Please find attached my detailed portfolio for review. I look forward to speaking with you.\n"
        "Sincerely,\n"
        "Alex Rivera"
    )
    modern_resume = (
        "ALEX RIVERA\n"
        "SUMMARY\nSenior Python Backend Engineer\n"
        "EXPERIENCE\n"
        "Principal Software Engineer, Acme Corp (Jan 2021 - Present)\n"
        "- Architected PostgreSQL and FastAPI microservices handling 50k requests/day.\n"
        "EDUCATION\n"
        "Bachelor of Science in Computer Science, State University (2015 - 2019)\n"
        "SKILLS\nPython, FastAPI, PostgreSQL, Docker, Linux\n"
        "PROJECTS\nDistributed Document Pipeline"
    )
    hybrid_ambiguous = (
        "Dear Hiring Committee,\n"
        "I am writing to apply for the Lead ML Architect role.\n"
        "EDUCATION\nMaster of Science in Data Science (2018 - 2020)\n"
        "EXPERIENCE\nML Engineer, DataCo (2020 - Present)\n"
        "SKILLS\nPython, PyTorch, NLP\n"
        "Sincerely,\nJordan Lee"
    )
    invoice_doc = (
        "INVOICE #INV-2025-4410\n"
        "Bill To: Northstar Logistics LLC\n"
        "Invoice Date: 2025-04-12\nDue Date: 2025-05-12\n"
        "Description: Cloud Infrastructure Support  Qty: 2  Rate: $500.00  Amount: $1,000.00\n"
        "Subtotal: $1,000.00\nTax (10%): $100.00\nTotal Amount Due: $1,100.00"
    )
    receipt_doc = (
        "GREEN VALLEY MARKET RECEIPT\n"
        "Store #104  Cashier: 08\nDate: 04/18/2025  14:22\n"
        "Organic Milk          $4.99\n"
        "Whole Grain Bread     $3.50\n"
        "Subtotal: $8.49\nSales Tax: $0.51\nTOTAL PAID VISA **** 1234: $9.00\n"
        "Thank you for shopping with us!"
    )

    cov_res, res_res, hyb_res, inv_res, rec_res = predict_documents(
        bundle, [cover_letter, modern_resume, hybrid_ambiguous, invoice_doc, receipt_doc]
    )

    assert analyze_document_structure(cover_letter).strong_letter_structure is True
    # Cover letter must never be accepted blindly as high-confidence Resume
    assert not (cov_res["accepted"] and cov_res["final_label"] == "Resume" and not cov_res["manual_review_recommended"])

    # Clean Resume must remain Resume without conflict
    assert res_res["final_label"] == "Resume"
    assert res_res["accepted"] is True
    assert res_res["structural_conflict_detected"] is False

    # Hybrid ambiguous doc triggers structural conflict & manual review
    assert hyb_res["structural_conflict_detected"] is True
    assert hyb_res["manual_review_recommended"] is True

    # Invoice and Receipt have zero regression or false structural conflict
    assert inv_res["structural_conflict_detected"] is False
    assert inv_res["final_label"] in ("Invoice", UNKNOWN_CLASS)
    assert rec_res["structural_conflict_detected"] is False
    assert rec_res["final_label"] in ("Receipt", UNKNOWN_CLASS)


# ---------------------------------------------------------------------------
# 2. Digital PDF Preservation & Quality-Aware OCR / Preprocessing Tests
# ---------------------------------------------------------------------------


def test_native_digital_pdf_untouched_by_ocr(tmp_path: Path):
    settings = get_settings()
    pdf_path = tmp_path / "digital_invoice.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "INVOICE #INV-2025-1001\nDate: 2025-05-01\nSubtotal: $500.00\nTotal Due: $550.00\nThank you for your business.",
    )
    doc.save(pdf_path)
    doc.close()

    extracted = _extract_from_temp_file_sync(
        temp_path=pdf_path,
        fmt="pdf",
        safe_filename="digital_invoice.pdf",
        settings=settings,
    )
    assert extracted.extraction_method == "native_pdf"
    assert extracted.ocr_quality_report is None
    assert "ocr_extraction_used" not in extracted.extraction_quality_flags
    assert "low_document_quality" not in extracted.extraction_quality_flags


def test_quality_aware_ocr_clean_and_degraded_scans(tmp_path: Path):
    settings = get_settings()
    sample = (
        "Dear Hiring Manager,\n"
        "Thank you for reviewing Application #DOC-2025-9184.\n"
        "Invoice Date: 2025-05-14\n"
        "Approved Total: $1,245.50\n"
        "Contact: legal.review@docusafe-example.org\n"
        "Sincerely,\n"
        "Jordan Taylor"
    )
    clean = _render_sample_png(sample)
    clean_path = tmp_path / "clean.png"
    clean.save(clean_path)

    ext_clean = _extract_from_temp_file_sync(
        temp_path=clean_path, fmt="png", safe_filename="clean.png", settings=settings
    )
    assert ext_clean.extraction_method == "ocr_image"
    assert ext_clean.ocr_quality_report is not None
    assert ext_clean.ocr_quality_report["low_document_quality"] is False
    assert ext_clean.ocr_quality_report["retry_performed_pages"] == 0
    assert ext_clean.ocr_quality_report["ocr_preprocessing_applied"] is False
    assert _cer(sample, ext_clean.raw_text) <= 0.03

    # Dark uneven scan
    yy, xx = np.mgrid[0 : clean.height, 0 : clean.width]
    illum = 0.28 + 0.15 * np.sin(xx / 450.0)
    dark_img = Image.fromarray(np.clip(np.asarray(clean, dtype=np.float32) * illum, 0, 255).astype(np.uint8), "L")
    dark_path = tmp_path / "dark.png"
    dark_img.save(dark_path)
    ext_dark = _extract_from_temp_file_sync(
        temp_path=dark_path, fmt="png", safe_filename="dark.png", settings=settings
    )
    rep_dark = ext_dark.ocr_quality_report
    assert rep_dark is not None
    assert rep_dark["low_document_quality"] is True
    assert rep_dark["retry_performed_pages"] == 1
    assert rep_dark["ocr_preprocessing_applied"] is True
    assert _cer(sample, ext_dark.raw_text) <= 0.03
    assert "$1,245.50" in ext_dark.raw_text
    assert "2025-05-14" in ext_dark.raw_text

    # Skewed 4.5 deg scan
    skew_img = clean.rotate(4.5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=252)
    skew_path = tmp_path / "skewed.png"
    skew_img.save(skew_path)
    ext_skew = _extract_from_temp_file_sync(
        temp_path=skew_path, fmt="png", safe_filename="skewed.png", settings=settings
    )
    rep_skew = ext_skew.ocr_quality_report
    assert rep_skew is not None
    assert "skewed_orientation" in rep_skew["image_quality_flags"]
    assert rep_skew["ocr_preprocessing_applied"] is True
    assert _cer(sample, ext_skew.raw_text) <= 0.03

    # Salt & pepper noise scan
    rng = np.random.default_rng(7)
    noisy_arr = np.asarray(clean, dtype=np.uint8).copy()
    mask = rng.random(noisy_arr.shape)
    noisy_arr[mask < 0.015] = 10
    noisy_arr[(mask >= 0.015) & (mask < 0.030)] = 250
    noisy_path = tmp_path / "noisy.png"
    Image.fromarray(noisy_arr, "L").save(noisy_path)
    ext_noisy = _extract_from_temp_file_sync(
        temp_path=noisy_path, fmt="png", safe_filename="noisy.png", settings=settings
    )
    rep_noisy = ext_noisy.ocr_quality_report
    assert rep_noisy is not None
    assert "excessive_noise" in rep_noisy["image_quality_flags"]
    assert rep_noisy["ocr_preprocessing_applied"] is True
    assert _cer(sample, ext_noisy.raw_text) <= 0.03

    # Blank / empty unreadable image warns cleanly without fabricating text
    blank_path = tmp_path / "blank.png"
    Image.new("L", (640, 480), 255).save(blank_path)
    ext_blank = _extract_from_temp_file_sync(
        temp_path=blank_path, fmt="png", safe_filename="blank.png", settings=settings
    )
    assert ext_blank.ocr_quality_report is not None
    assert ext_blank.ocr_quality_report["potentially_unreliable_ocr"] is True
    assert "potentially_unreliable_ocr" in ext_blank.extraction_quality_flags


def test_ocr_selection_never_picks_longer_gibberish_over_cleaner_text():
    good_base = score_ocr_text(
        "Invoice Date: 2025-05-14\nTotal Due: $1,245.50\nApproved payment receipt confirmed.",
        mean_confidence=91.0,
        low_conf_word_ratio=0.0,
    )
    longer_gibberish = score_ocr_text(
        "### @@@ ||| ~~~ /// ^^^ *** !!! $$$ %%% &&& xxx yyy zzz ### @@@ ||| ~~~ /// ^^^ *** !!! " * 3,
        mean_confidence=32.0,
        low_conf_word_ratio=0.90,
    )
    accept, reason = should_accept_enhanced_ocr(good_base, longer_gibberish)
    assert accept is False
    assert "retained_baseline" in reason

    # Ensure preprocessing does not mutate input image in place
    src = Image.new("L", (400, 300), 180)
    qual = assess_image_quality(src)
    out = apply_targeted_preprocessing(src, ("upscale", "contrast_stretch"), qual)
    assert src.size == (400, 300)
    assert out.size[0] >= 400


def test_frontend_advisory_helper_renders_cleanly():
    from streamlit.testing.v1 import AppTest

    def _app():
        import streamlit as st
        from frontend.components import render_quality_and_structural_advisories

        render_quality_and_structural_advisories(
            ocr_quality_report={
                "low_document_quality": True,
                "ocr_preprocessing_applied": True,
                "potentially_unreliable_ocr": False,
                "mean_ocr_confidence": 88.4,
                "image_quality_flags": ["skewed_orientation"],
                "applied_operations": ["deskew"],
            },
            extraction_quality_flags=["low_document_quality", "ocr_preprocessing_applied"],
            structural_conflict_detected=True,
            conflicting_evidence=["structural_conflict_letter_evidence_for_form_prediction"],
            structural_advisory_note="Strong Letter cues conflict with Form prediction.",
            structural_assessment={"letter_score": 4, "form_score": 0, "resume_score": 0},
            manual_review_recommended=True,
        )

    at = AppTest.from_function(_app, default_timeout=15)
    at.run()
    assert not at.exception
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Low Document Quality" in md_text
    assert "OCR Preprocessing Applied" in md_text
    assert "Conflicting Structural Evidence" in md_text
