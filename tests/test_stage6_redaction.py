"""Phase 6.5.3.2 Focused Verification: Permanent PDF & Image Redaction, Localization, Security & UI."""

from __future__ import annotations

import io
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from PIL.PngImagePlugin import PngInfo
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from ml.pii.redaction import verify_redacted_document

load_dotenv(".env")


def _get_font(size: int = 28):
    for p in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/consola.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_text_image(
    lines: list[str],
    *,
    width: int = 1450,
    height: int = 950,
    font_size: int = 28,
) -> Image.Image:
    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size)
    y = 85
    for line in lines:
        draw.text((80, y), line, fill=(18, 18, 18), font=font)
        y += int(font_size * 2.2)
    return img


def _register_user(client: TestClient, tag: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": f"Redaction Tester {tag}",
            "email": f"red_{tag}_{secrets.token_hex(5)}@example.edu",
            "password": f"RedPass!{secrets.token_hex(4)}",
        },
    )
    assert resp.status_code in (200, 201), resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _make_multipage_digital_pdf() -> bytes:
    doc = pymupdf.open()
    doc.set_metadata({"author": "Sensitive Secret Author", "title": "Confidential Client Record"})
    doc.set_xml_metadata("<xmp>Confidential XML Secret</xmp>")
    doc.embfile_add("secret_embed.txt", b"Embedded sensitive token: ryan.secret@example.org")

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (54, 72),
        (
            "COMMERCIAL SERVICE SUMMARY\n"
            "Client Name: Riya Sharma\n"
            "Email: riya.sharma@example.com\n"
            "Alt Email: riya.sharma@example.com\n"
            "Address: 221B Baker Street\n"
            "New Delhi 110001\n"
            "Aadhaar: 2341 2341 2346\n"
            "PAN: ABCPK1234F\n"
            "Invoice Reference: INV-2026-9901 (Preserve This Line)"
        ),
        fontsize=12,
    )
    p1.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(90, 92, 260, 112),
            "uri": "mailto:riya.sharma@example.com",
        }
    )

    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (54, 72),
        (
            "PAYMENT & ID DETAILS\n"
            "UPI ID: riya.pay@okaxis\n"
            "Phone: +1 415 555 0199\n"
            "Credit Card: 4532 1488 0343 6467\n"
            "DOB: 1994-08-19\n"
            "ManualMissedCode: SEC-BOX-7741\n"
            "Total Amount Due: $420.00 (Preserve This Total)"
        ),
        fontsize=12,
    )

    p3 = doc.new_page(width=612, height=792)
    p3.insert_text((54, 72), "GENERAL TERMS\nNon-sensitive appendix content remains untouched.", fontsize=12)

    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf_bytes() -> bytes:
    img = _render_text_image(
        [
            "SCANNED APPLICATION FORM",
            "Applicant: Aarav Verma",
            "Email: aarav.verma@example.org",
            "PAN: ABCDE1234F",
            "Approved Status: Active Member",
        ]
    )
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=400)
    pg.insert_image(pg.rect, stream=png_buf.getvalue())
    out = doc.tobytes()
    doc.close()
    return out


@pytest.fixture(scope="module")
def redaction_app_client():
    app = create_app(Settings())
    with TestClient(app) as client:
        yield app, client


def test_digital_multipage_pdf_localization_deselection_manual_and_verification(redaction_app_client):
    _, client = redaction_app_client
    headers_a = _register_user(client, "alice")
    headers_b = _register_user(client, "bob")

    # 1. Unauthenticated route rejected
    assert client.post("/api/v1/pii/redaction/prepare").status_code == 401

    pdf_bytes = _make_multipage_digital_pdf()
    r_prep = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers_a,
        files={"file": ("client_record.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_prep.status_code == 200, r_prep.text
    assert r_prep.headers.get("Cache-Control") == "no-store"
    sess = r_prep.json()
    red_id = sess["redaction_id"]
    assert sess["page_count"] == 3
    assert sess["extraction_method"] == "native_pdf"
    regions = sess["regions"]
    assert len(regions) >= 5

    # Cross-user access denied cleanly (403)
    assert client.get(f"/api/v1/pii/redaction/{red_id}", headers=headers_b).status_code == 403

    # Verify repeated email localized twice cleanly on Page 1 & multiline/multi-page detected
    email_regs = [r for r in regions if r["entity_category"] == "EMAIL" and r["page"] == 1]
    assert len(email_regs) >= 2
    # Deselect the FIRST email occurrence intentionally (keep the second selected)
    keep_deselected_id = email_regs[0]["region_id"]
    selected_ids = [r["region_id"] for r in regions if r["region_id"] != keep_deselected_id]

    # Locate exact coordinates of ManualMissedCode on Page 2 using PyMuPDF so manual box targets exact text
    tmp_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    p2_hits = tmp_doc[1].search_for("SEC-BOX-7741")
    assert len(p2_hits) == 1
    h = p2_hits[0]
    p2_w, p2_h = tmp_doc[1].rect.width, tmp_doc[1].rect.height
    tmp_doc.close()

    r_upd = client.patch(
        f"/api/v1/pii/redaction/{red_id}/regions",
        headers=headers_a,
        json={
            "selected_region_ids": selected_ids,
            "add_manual_boxes": [
                {
                    "page": 2,
                    "x0_norm": max(0.0, (h.x0 - 1) / p2_w),
                    "y0_norm": max(0.0, (h.y0 + 0.5) / p2_h),
                    "x1_norm": min(1.0, (h.x1 + 1) / p2_w),
                    "y1_norm": min(1.0, (h.y1 - 0.5) / p2_h),
                    "entity_category": "CUSTOM_SECRET",
                    "note": "Manual secret code redaction",
                }
            ],
        },
    )
    assert r_upd.status_code == 200, r_upd.text
    upd_sess = r_upd.json()
    assert upd_sess["review_version"] == 2
    assert upd_sess["plan_sha256"] != sess["plan_sha256"]
    assert upd_sess["summary"]["manual_regions_count"] == 1

    # Stale plan_sha256 rejected with 409 STALE_REDACTION_APPROVAL
    r_stale = client.post(
        f"/api/v1/pii/redaction/{red_id}/generate",
        headers=headers_a,
        json={
            "confirmed": True,
            "expected_original_sha256": sess["original_sha256"],
            "expected_plan_sha256": sess["plan_sha256"],
            "export_format": "pdf",
        },
    )
    assert r_stale.status_code == 409
    assert r_stale.json()["error_code"] == "STALE_REDACTION_APPROVAL"

    # Previews render PNGs cleanly on demand
    prev_orig = client.get(f"/api/v1/pii/redaction/{red_id}/preview?page=1&kind=original", headers=headers_a)
    prev_prop = client.get(f"/api/v1/pii/redaction/{red_id}/preview?page=2&kind=proposed", headers=headers_a)
    assert prev_orig.status_code == 200 and prev_orig.content.startswith(b"\x89PNG")
    assert prev_prop.status_code == 200 and prev_prop.content.startswith(b"\x89PNG")

    # Confirmed generation succeeds + passes independent verification
    r_gen = client.post(
        f"/api/v1/pii/redaction/{red_id}/generate",
        headers=headers_a,
        json={
            "confirmed": True,
            "expected_original_sha256": upd_sess["original_sha256"],
            "expected_plan_sha256": upd_sess["plan_sha256"],
            "export_format": "pdf",
        },
    )
    assert r_gen.status_code == 200, r_gen.text
    gen_data = r_gen.json()
    assert gen_data["download_ready"] is True
    assert gen_data["verification_report"]["verified"] is True
    assert gen_data["verification_report"]["all_document_pii_guaranteed_removed"] is False

    # Download redacted PDF
    r_dl = client.get(f"/api/v1/pii/redaction/{red_id}/download", headers=headers_a)
    assert r_dl.status_code == 200
    assert r_dl.headers.get("Cache-Control") == "no-store"

    out_doc = pymupdf.open(stream=r_dl.content, filetype="pdf")
    try:
        assert len(out_doc) == 3
        assert out_doc.embfile_count() == 0
        assert not out_doc.get_xml_metadata().strip()
        assert not str(out_doc.metadata.get("author") or "").strip()

        p1_txt = out_doc[0].get_text("text")
        p2_txt = out_doc[1].get_text("text")
        p3_txt = out_doc[2].get_text("text")

        # Selected PII permanently removed from extractable text (including multiline address if detected)
        assert "2341 2341 2346" not in p1_txt
        assert "ABCPK1234F" not in p1_txt
        if any(r["entity_category"] == "ADDRESS" for r in regions):
            assert "221B Baker Street" not in p1_txt
            assert "New Delhi 110001" not in p1_txt
        assert "riya.pay@okaxis" not in p2_txt
        assert "SEC-BOX-7741" not in p2_txt
        # Deselected first email + non-sensitive lines preserved cleanly!
        assert "riya.sharma@example.com" in p1_txt  # deselected occurrence remained
        assert "INV-2026-9901" in p1_txt
        assert "$420.00" in p2_txt
        assert "Non-sensitive appendix" in p3_txt
    finally:
        out_doc.close()

    # Clear / Delete purges session
    assert client.delete(f"/api/v1/pii/redaction/{red_id}", headers=headers_a).status_code == 200
    assert client.get(f"/api/v1/pii/redaction/{red_id}", headers=headers_a).status_code == 404


def test_scanned_pdf_redaction_strips_hidden_text_and_images(redaction_app_client):
    _, client = redaction_app_client
    headers = _register_user(client, "scanpdf")
    scan_pdf = _make_scanned_pdf_bytes()

    r_prep = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("scan_form.pdf", scan_pdf, "application/pdf")},
    )
    assert r_prep.status_code == 200, r_prep.text
    sess = r_prep.json()
    assert sess["extraction_method"] == "ocr_pdf"
    assert len(sess["regions"]) >= 2

    r_gen = client.post(
        f"/api/v1/pii/redaction/{sess['redaction_id']}/generate",
        headers=headers,
        json={
            "confirmed": True,
            "expected_original_sha256": sess["original_sha256"],
            "expected_plan_sha256": sess["plan_sha256"],
            "export_format": "pdf",
        },
    )
    assert r_gen.status_code == 200, r_gen.text
    gen = r_gen.json()
    assert gen["export_mode"] == "sanitized_rasterized_pdf"
    assert gen["verification_report"]["verified"] is True

    dl = client.get(f"/api/v1/pii/redaction/{sess['redaction_id']}/download", headers=headers)
    assert dl.status_code == 200
    vdoc = pymupdf.open(stream=dl.content, filetype="pdf")
    try:
        assert not vdoc[0].get_text("text").strip()
        assert len(vdoc[0].get_images()) == 1
    finally:
        vdoc.close()


def test_rotated_skewed_png_jpg_metadata_and_multipage_tiff_redaction(redaction_app_client):
    _, client = redaction_app_client
    headers = _register_user(client, "images")

    # 1. Skewed 4.5 deg PNG with injected sensitive PNG text chunk
    base_img = _render_text_image(
        [
            "EMPLOYEE RECORD",
            "Employee: Neha Kapoor",
            "Email: neha.kapoor@example.com",
            "PAN: ABCDE1234F",
            "Department: Finance Analytics",
        ]
    )
    skewed = base_img.rotate(4.5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(252, 252, 252))
    meta_png = PngInfo()
    meta_png.add_text("Comment", "SENSITIVE_EXIF_COMMENT_LEAK")
    png_buf = io.BytesIO()
    skewed.save(png_buf, format="PNG", pnginfo=meta_png)

    r_png = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("skewed_hr.png", png_buf.getvalue(), "image/png")},
    )
    assert r_png.status_code == 200, r_png.text
    s_png = r_png.json()
    assert len(s_png["regions"]) >= 2

    g_png = client.post(
        f"/api/v1/pii/redaction/{s_png['redaction_id']}/generate",
        headers=headers,
        json={
            "confirmed": True,
            "expected_original_sha256": s_png["original_sha256"],
            "expected_plan_sha256": s_png["plan_sha256"],
            "export_format": "png",
        },
    )
    assert g_png.status_code == 200, g_png.text
    dl_png = client.get(f"/api/v1/pii/redaction/{s_png['redaction_id']}/download", headers=headers)
    assert dl_png.status_code == 200
    with Image.open(io.BytesIO(dl_png.content)) as out_im:
        assert "Comment" not in (out_im.info or {})
        assert len(out_im.getexif()) == 0
        # Confirm unaffected text ("Finance Analytics") remains intact via Tesseract
        import pytesseract
        from backend.config import get_settings
        cfg_t = get_settings()
        if cfg_t.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = cfg_t.tesseract_cmd
        extracted_after = pytesseract.image_to_string(out_im)
        assert "neha.kapoor@example.com" not in extracted_after
        assert "ABCDE1234F" not in extracted_after
        assert "Finance" in extracted_after

    # 2. EXIF-rotated JPEG (Orientation=6 -> rotated 270 CW / 90 CCW raw raster)
    jpg_src = _render_text_image(["JPG SCAN", "Email: kiran.rao@example.net", "Notes: Approved Budget"])
    exif = jpg_src.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    raw_stored = jpg_src.rotate(90, expand=True)
    jpg_buf = io.BytesIO()
    raw_stored.save(jpg_buf, format="JPEG", exif=exif.tobytes())

    r_jpg = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("exif_doc.jpg", jpg_buf.getvalue(), "image/jpeg")},
    )
    assert r_jpg.status_code == 200, r_jpg.text
    s_jpg = r_jpg.json()
    g_jpg = client.post(
        f"/api/v1/pii/redaction/{s_jpg['redaction_id']}/generate",
        headers=headers,
        json={
            "confirmed": True,
            "expected_original_sha256": s_jpg["original_sha256"],
            "expected_plan_sha256": s_jpg["plan_sha256"],
            "export_format": "auto",
        },
    )
    assert g_jpg.status_code == 200, g_jpg.text
    assert g_jpg.json()["export_format"] == "png"

    # 3. Multipage TIFF -> TIFF & PDF export
    f1 = _render_text_image(["PAGE ONE", "Email: pageone@example.org", "Status: Pending"])
    f2 = _render_text_image(["PAGE TWO", "Phone: +1 415 555 0144", "Status: Verified"])
    tiff_buf = io.BytesIO()
    f1.save(tiff_buf, format="TIFF", save_all=True, append_images=[f2])

    r_tif = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("multi.tiff", tiff_buf.getvalue(), "image/tiff")},
    )
    assert r_tif.status_code == 200, r_tif.text
    s_tif = r_tif.json()
    assert s_tif["page_count"] == 2
    assert len(s_tif["regions"]) >= 2

    g_tif = client.post(
        f"/api/v1/pii/redaction/{s_tif['redaction_id']}/generate",
        headers=headers,
        json={
            "confirmed": True,
            "expected_original_sha256": s_tif["original_sha256"],
            "expected_plan_sha256": s_tif["plan_sha256"],
            "export_format": "tiff",
        },
    )
    assert g_tif.status_code == 200, g_tif.text
    dl_tif = client.get(f"/api/v1/pii/redaction/{s_tif['redaction_id']}/download", headers=headers)
    assert dl_tif.status_code == 200
    with Image.open(io.BytesIO(dl_tif.content)) as out_tif:
        assert getattr(out_tif, "n_frames", 1) == 2


def test_failed_verification_blocks_download_and_legacy_text_masking_works(
    redaction_app_client, monkeypatch: pytest.MonkeyPatch
):
    _, client = redaction_app_client
    headers = _register_user(client, "verifyblock")

    # 1. Existing text masking / detect still operational
    m_resp = client.post(
        "/api/v1/pii/mask",
        headers=headers,
        json={"text": "Contact Riya at riya@example.com or PAN ABCPK1234F", "mode": "entity_replacement"},
    )
    assert m_resp.status_code == 200
    assert "[EMAIL]" in m_resp.json()["masked_text"]

    # 2. Simulate verification failure blocking download
    pdf_bytes = _make_multipage_digital_pdf()
    r_prep = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("block_check.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_prep.status_code == 200
    sess = r_prep.json()

    monkeypatch.setattr(
        "backend.services.redaction_service.verify_redacted_document",
        lambda **kwargs: {
            "verified": False,
            "verification_status": "failed",
            "selected_regions_count": 1,
            "all_document_pii_guaranteed_removed": False,
            "failures": ["Simulated residual exposure check failure"],
            "affected_pages_requiring_raster": [1],
            "checks": {"redacted_regions_text_clear": False},
            "guarantee_notice": "Blocked due to verification failure.",
        },
    )
    r_gen = client.post(
        f"/api/v1/pii/redaction/{sess['redaction_id']}/generate",
        headers=headers,
        json={
            "confirmed": True,
            "expected_original_sha256": sess["original_sha256"],
            "expected_plan_sha256": sess["plan_sha256"],
            "export_format": "pdf",
        },
    )
    assert r_gen.status_code == 422
    assert r_gen.json()["error_code"] == "REDACTION_VERIFICATION_FAILED"
    # Download MUST stay blocked (409)!
    r_dl = client.get(f"/api/v1/pii/redaction/{sess['redaction_id']}/download", headers=headers)
    assert r_dl.status_code == 409
    assert r_dl.json()["error_code"] == "REDACTION_DOWNLOAD_NOT_VERIFIED"


def test_direct_verifier_catches_black_overlay_over_recoverable_text():
    """Confirm verifier rejects fake black rectangle drawn over recoverable PDF text."""
    from ml.pii.redaction import LocalizedRegion

    doc = pymupdf.open()
    pg = doc.new_page(width=400, height=200)
    pg.insert_text((50, 80), "Secret PAN: ABCPK1234F", fontsize=14)
    # Draw fake non-redacting black box ON TOP without apply_redactions!
    pg.draw_rect(pymupdf.Rect(45, 65, 250, 95), color=(0, 0, 0), fill=(0, 0, 0))
    fake_pdf = doc.tobytes()
    doc.close()

    reg = LocalizedRegion(
        region_id="reg_001",
        page=1,
        entity_category="PAN",
        base_label="ID_NUMBER",
        bbox_norm=[45 / 400, 65 / 200, 250 / 400, 95 / 200],
        rects_norm=[[45 / 400, 65 / 200, 250 / 400, 95 / 200]],
        source="auto",
        detection_method="rule",
        confidence=0.99,
        selected=True,
    )
    ver = verify_redacted_document(
        exported_bytes=fake_pdf,
        export_format="pdf",
        expected_page_count=1,
        regions=[reg],
        sensitive_values_by_region={"reg_001": "ABCPK1234F"},
    )
    assert ver["verified"] is False
    assert ver["verification_status"] == "failed"
    assert ver["affected_pages_requiring_raster"] == [1]


def _privacy_ui_runner() -> None:
    import json
    import os
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.privacy import render_privacy_view

    ctx = json.loads(os.environ["_DOCUSAFE_REDACTION_UI_CTX"])
    init_session_state()
    if not st.session_state.get("_test_seeded_redaction"):
        st.session_state["_test_seeded_redaction"] = True
        st.session_state["auth_token"] = ctx["token"]
        st.session_state["auth_user"] = {"user_id": "ui-user", "full_name": "UI Reviewer", "email": "ui@example.edu"}
        st.session_state["privacy_mode_selector"] = "Document Redaction (PDF & Image)"
        st.session_state["redaction_session"] = ctx["session"]

    snap = BackendReadinessSnapshot(
        base_url="http://testserver",
        checked_at_utc="2026-12-08T00:00:00Z",
        backend_online=True,
        overall_status="Ready",
        error_message=None,
        services={
            "pii": EndpointDiagnostic(
                name="pii",
                path="/pii/ready",
                reachable=True,
                status_code=200,
                summary="Ready",
                payload={"ready": True},
            )
        },
    )
    render_privacy_view(snap)


def test_privacy_frontend_end_to_end_doc_redaction_and_clear(
    redaction_app_client, monkeypatch: pytest.MonkeyPatch
):
    """Exercise Privacy Protection page Document Redaction flow end-to-end via Streamlit AppTest."""
    import json
    import os

    _, tc = redaction_app_client
    headers = _register_user(tc, "ui")
    token = headers["Authorization"].split(" ", 1)[1]

    class _TCShim:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def __enter__(self) -> TestClient:
            return tc

        def __exit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TCShim)

    pdf_bytes = _make_multipage_digital_pdf()
    from frontend.services.api_client import DocuSafeAPIClient

    api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
    prep = api.prepare_redaction(
        auth_token=token, filename="ui_record.pdf", content=pdf_bytes, mime_type="application/pdf"
    )
    assert prep.ok

    monkeypatch.setenv("_DOCUSAFE_REDACTION_UI_CTX", json.dumps({"token": token, "session": prep.data}))
    at = AppTest.from_function(_privacy_ui_runner, default_timeout=20)
    at.run()
    assert not at.exception
    # Removed Phase 1 controls must not exist
    assert not any(sb.key in {"redaction_profile_select", "redaction_export_fmt_select"} for sb in at.selectbox)
    assert not any(btn.key == "redaction_add_manual_btn" for btn in at.button)

    # Add a manual box via mouse drag-to-select draw flow
    rid_live = prep.data["redaction_id"]
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 1,
        "box_seq": 1000.0,
        "x0": 0.10,
        "y0": 0.18,
        "x1": 0.55,
        "y1": 0.26,
    }
    at.run()
    at.button(key="redaction_add_drawn_btn").click().run()
    assert not at.exception
    updated_sess = at.session_state["redaction_session"]
    assert updated_sess["summary"]["manual_regions_count"] == 1

    # Submitting the exact same manual box again must reject cleanly without duplicating
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 1,
        "box_seq": 1000.5,
        "x0": 0.10,
        "y0": 0.18,
        "x1": 0.55,
        "y1": 0.26,
    }
    at.run()
    at.button(key="redaction_add_drawn_btn").click().run()
    assert not at.exception
    assert at.session_state["redaction_session"]["summary"]["manual_regions_count"] == 1
    assert any("already exists" in m.value.lower() for m in at.markdown)

    # Cancel a pending mouse-drawn box cleanly
    rid_live = updated_sess["redaction_id"]
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 1,
        "box_seq": 1001.0,
        "x0": 0.12,
        "y0": 0.42,
        "x1": 0.44,
        "y1": 0.46,
    }
    at.run()
    assert not at.exception
    at.button(key="redaction_cancel_drawn_btn").click().run()
    assert at.session_state["redaction_pending_draw"] is None
    assert at.session_state["redaction_session"]["summary"]["manual_regions_count"] == 1

    # Draw and commit a second distinct mouse box, then Undo Last Manual removes only the last manual box
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 1,
        "box_seq": 1002.0,
        "x0": 0.12,
        "y0": 0.42,
        "x1": 0.44,
        "y1": 0.46,
    }
    at.run()
    at.button(key="redaction_add_drawn_btn").click().run()
    assert not at.exception
    assert at.session_state["redaction_pending_draw"] is None
    assert at.session_state["redaction_session"]["summary"]["manual_regions_count"] == 2

    at.button(key="redaction_undo_manual_btn").click().run()
    assert not at.exception
    assert at.session_state["redaction_session"]["summary"]["manual_regions_count"] == 1

    # Page switching clears any unconfirmed pending drawing so stale boxes never carry across pages
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 1,
        "box_seq": 1003.0,
        "x0": 0.2,
        "y0": 0.5,
        "x1": 0.5,
        "y1": 0.55,
    }
    at.run()
    at.button(key="redaction_next_page_btn").click().run()
    assert at.session_state["redaction_page"] == 2
    assert at.session_state["redaction_pending_draw"] is None

    # Confirm and generate redacted PDF via UI
    at.checkbox(key="redaction_confirm_check").check().run()
    at.button(key="redaction_generate_btn").click().run()
    assert not at.exception
    gen_out = at.session_state["redaction_generate_result"]
    assert gen_out is not None and gen_out["download_ready"] is True
    assert at.session_state["redaction_download_bytes"]

    # Adding an overlapping region after generation invalidates prior export/approval
    at.session_state["redaction_pending_draw"] = {
        "redaction_id": rid_live,
        "page": 2,
        "box_seq": 1004.0,
        "x0": 0.14,
        "y0": 0.17,
        "x1": 0.45,
        "y1": 0.22,
    }
    at.run()
    at.button(key="redaction_add_drawn_btn").click().run()
    assert at.session_state["redaction_generate_result"] is None
    assert at.session_state["redaction_download_bytes"] is None
    assert at.session_state["redaction_confirm_check"] is False

    # Clear & Refresh resets UI state, pending draw, and wipes backend session
    clear_btn = at.button(key="redaction_clear_btn")
    assert clear_btn.label == "Clear & Refresh"
    rid_to_check = updated_sess["redaction_id"]
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["redaction_session"] is None
    assert at.session_state["redaction_pending_draw"] is None
    assert at.session_state["redaction_download_bytes"] is None
    assert tc.get(f"/api/v1/pii/redaction/{rid_to_check}", headers=headers).status_code == 404


def test_duplicate_out_of_bounds_and_partial_overlap_backend_validation(redaction_app_client):
    """Verify server rejects duplicate and out-of-page rectangles while allowing intentional partial overlaps."""
    _, client = redaction_app_client
    headers = _register_user(client, "dupcheck")
    pdf_bytes = _make_multipage_digital_pdf()
    prep = client.post(
        "/api/v1/pii/redaction/prepare",
        headers=headers,
        files={"file": ("dup_check.pdf", pdf_bytes, "application/pdf")},
    )
    assert prep.status_code == 200
    sess = prep.json()
    red_id = sess["redaction_id"]

    # Out-of-page & zero-area boxes rejected cleanly
    for bad_box in [
        {"page": 1, "x0_norm": -0.05, "y0_norm": 0.1, "x1_norm": 0.3, "y1_norm": 0.2},
        {"page": 1, "x0_norm": 0.2, "y0_norm": 0.2, "x1_norm": 1.15, "y1_norm": 0.3},
        {"page": 1, "x0_norm": 0.2, "y0_norm": 0.2, "x1_norm": 0.2, "y1_norm": 0.3},
    ]:
        r_bad = client.patch(
            f"/api/v1/pii/redaction/{red_id}/regions",
            headers=headers,
            json={"add_manual_boxes": [bad_box]},
        )
        assert r_bad.status_code in (400, 422), r_bad.text

    # Add first manual box on Page 3 cleanly
    r_ok = client.patch(
        f"/api/v1/pii/redaction/{red_id}/regions",
        headers=headers,
        json={"add_manual_boxes": [{"page": 3, "x0_norm": 0.10, "y0_norm": 0.20, "x1_norm": 0.40, "y1_norm": 0.25}]},
    )
    assert r_ok.status_code == 200

    # Exact duplicate rejected with 409 DUPLICATE_REDACTION_REGION
    r_dup1 = client.patch(
        f"/api/v1/pii/redaction/{red_id}/regions",
        headers=headers,
        json={"add_manual_boxes": [{"page": 3, "x0_norm": 0.10, "y0_norm": 0.20, "x1_norm": 0.40, "y1_norm": 0.25}]},
    )
    assert r_dup1.status_code == 409 and r_dup1.json()["error_code"] == "DUPLICATE_REDACTION_REGION"

    # Effectively identical within 0.004 tolerance rejected cleanly
    r_dup2 = client.patch(
        f"/api/v1/pii/redaction/{red_id}/regions",
        headers=headers,
        json={"add_manual_boxes": [{"page": 3, "x0_norm": 0.102, "y0_norm": 0.201, "x1_norm": 0.398, "y1_norm": 0.249}]},
    )
    assert r_dup2.status_code == 409 and r_dup2.json()["error_code"] == "DUPLICATE_REDACTION_REGION"

    # Intentional partial overlap (extending coverage rightward/downward) succeeds cleanly!
    r_ov = client.patch(
        f"/api/v1/pii/redaction/{red_id}/regions",
        headers=headers,
        json={"add_manual_boxes": [{"page": 3, "x0_norm": 0.25, "y0_norm": 0.22, "x1_norm": 0.65, "y1_norm": 0.30}]},
    )
    assert r_ov.status_code == 200 and r_ov.json()["summary"]["manual_regions_count"] == 2

    client.delete(f"/api/v1/pii/redaction/{red_id}", headers=headers)
