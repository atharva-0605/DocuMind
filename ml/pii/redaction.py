"""Permanent local PDF & image PII localization, redaction, preview rendering, and integrity verification.

Strictly local processing:
- Never sends images, PDFs, or text to external AI services.
- Never overwrites source documents; produces new non-incremental PDFs or metadata-stripped raster images.
- Applies PyMuPDF native redaction annotations (removing text, graphics, overlapping links/annots/pixels)
  with automatic fallback to sanitized rasterized PDF export if native verification detects any exposure.
- Independently verifies exported files before allowing downloads and distinguishes selected-region
  verification from exhaustive PII detection guarantees.
"""

from __future__ import annotations

import hashlib
import io
import math
import subprocess
import tempfile
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pymupdf
import pytesseract
from PIL import Image, ImageDraw, ImageOps, ImageSequence

ExportFormatOption = Literal["auto", "pdf", "png", "tiff"]

_MAX_PREVIEW_WIDTH = 960
_PDF_SCAN_DPI = 200
_MIN_BOX_SIZE_NORM = 0.004
# Duplicate manual rectangle detection thresholds (effectively identical on same page, while allowing partial overlap)
DUPLICATE_RECT_COORD_TOLERANCE = 0.004
DUPLICATE_RECT_MIN_IOU = 0.92


class RedactionProcessingError(RuntimeError):
    """Raised when document redaction fails safely without producing an unverified file."""


@dataclass
class LocalizedRegion:
    """One reviewable redaction region (auto-detected PII or manual rectangular box)."""

    region_id: str
    page: int
    entity_category: str
    base_label: str
    bbox_norm: list[float]  # [x0, y0, x1, y1] in [0, 1]
    rects_norm: list[list[float]]  # list of [x0, y0, x1, y1] tight per-line rects
    source: Literal["auto", "manual"]
    detection_method: str
    confidence: float | None
    selected: bool = True
    localized: bool = True
    localization_warning: str | None = None
    multiline: bool = False
    char_start: int | None = None
    char_end: int | None = None
    note: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        """Return privacy-safe API metadata (never persists raw sensitive substrings)."""
        return {
            "region_id": self.region_id,
            "page": self.page,
            "entity_category": self.entity_category,
            "base_label": self.base_label,
            "bbox_norm": [round(float(v), 5) for v in self.bbox_norm],
            "rects_norm": [[round(float(c), 5) for c in r] for r in self.rects_norm],
            "source": self.source,
            "detection_method": self.detection_method,
            "confidence": round(float(self.confidence), 4) if self.confidence is not None else None,
            "selected": bool(self.selected),
            "localized": bool(self.localized),
            "localization_warning": self.localization_warning,
            "multiline": bool(self.multiline),
            "char_start": self.char_start,
            "char_end": self.char_end,
            "note": self.note,
        }


def _clamp_norm_rect(rect: Sequence[float]) -> list[float]:
    if len(rect) != 4:
        raise ValueError("Bounding box must have exactly 4 coordinates [x0, y0, x1, y1].")
    x0, y0, x1, y1 = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    for val in (x0, y0, x1, y1):
        if math.isnan(val) or math.isinf(val):
            raise ValueError("Bounding box coordinates must be finite numbers.")
        if val < -1e-6 or val > 1.0 + 1e-6:
            raise ValueError("Bounding box coordinates must fall within [0.0, 1.0].")
    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Bounding box must satisfy x1 > x0 and y1 > y0.")
    if (x1 - x0) < _MIN_BOX_SIZE_NORM or (y1 - y0) < _MIN_BOX_SIZE_NORM:
        raise ValueError("Manual bounding box is too small to localize reliably.")
    return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]


def rect_iou(rect_a: Sequence[float], rect_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x0, y0, x1, y1] normalized rectangles."""
    ax0, ay0, ax1, ay1 = (float(rect_a[0]), float(rect_a[1]), float(rect_a[2]), float(rect_a[3]))
    bx0, by0, bx1, by1 = (float(rect_b[0]), float(rect_b[1]), float(rect_b[2]), float(rect_b[3]))
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def is_duplicate_rect(
    candidate: Sequence[float],
    existing_rects: Sequence[Sequence[float]],
    *,
    coord_tol: float = DUPLICATE_RECT_COORD_TOLERANCE,
    min_iou: float = DUPLICATE_RECT_MIN_IOU,
) -> bool:
    """Return True only when candidate is identical or effectively identical to an existing rectangle.

    Allows intentional partial overlap (such as extending a partially detected address or PII span)
    while rejecting duplicate clicks/reruns within tight coordinate tolerance or near-exact IoU.
    """
    cx0, cy0, cx1, cy1 = (float(candidate[0]), float(candidate[1]), float(candidate[2]), float(candidate[3]))
    for ex in existing_rects:
        if len(ex) != 4:
            continue
        ex0, ey0, ex1, ey1 = (float(ex[0]), float(ex[1]), float(ex[2]), float(ex[3]))
        max_delta = max(abs(cx0 - ex0), abs(cy0 - ey0), abs(cx1 - ex1), abs(cy1 - ey1))
        if max_delta <= coord_tol:
            return True
        if rect_iou((cx0, cy0, cx1, cy1), (ex0, ey0, ex1, ey1)) >= min_iou and max_delta <= 0.012:
            return True
    return False


def _union_rects(rects: Sequence[Sequence[float]]) -> list[float]:
    return [
        min(float(r[0]) for r in rects),
        min(float(r[1]) for r in rects),
        max(float(r[2]) for r in rects),
        max(float(r[3]) for r in rects),
    ]


def _group_words_into_line_rects(
    matched_words: Sequence[Mapping[str, Any]],
    page_width: float,
    page_height: float,
) -> list[list[float]]:
    """Group matched words by line index/vertical proximity into tight normalized boxes."""
    if not matched_words or page_width <= 0 or page_height <= 0:
        return []

    sorted_w = sorted(matched_words, key=lambda w: (float(w["y0"]), float(w["x0"])))
    groups: list[list[Mapping[str, Any]]] = []
    for w in sorted_w:
        placed = False
        wy_mid = 0.5 * (float(w["y0"]) + float(w["y1"]))
        wh = max(1.0, float(w["y1"]) - float(w["y0"]))
        for grp in groups:
            if grp[0].get("line_idx") is not None and w.get("line_idx") == grp[0].get("line_idx"):
                grp.append(w)
                placed = True
                break
            gy_mid = 0.5 * (float(grp[0]["y0"]) + float(grp[0]["y1"]))
            gh = max(1.0, float(grp[0]["y1"]) - float(grp[0]["y0"]))
            if abs(wy_mid - gy_mid) <= 0.65 * max(wh, gh):
                grp.append(w)
                placed = True
                break
        if not placed:
            groups.append([w])

    line_rects: list[list[float]] = []
    for grp in groups:
        x0 = max(0.0, min(1.0, min(float(w["x0"]) for w in grp) / page_width))
        y0 = max(0.0, min(1.0, min(float(w["y0"]) for w in grp) / page_height))
        x1 = max(x0, min(1.0, max(float(w["x1"]) for w in grp) / page_width))
        y1 = max(y0, min(1.0, max(float(w["y1"]) for w in grp) / page_height))
        if x1 > x0 and y1 > y0:
            line_rects.append([round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)])
    return line_rects


def _page_char_ranges(raw_page_texts: Sequence[str], full_raw_text: str) -> list[tuple[int, int]]:
    """Compute exact (start, end) offsets per page inside `\"\\n\\n\".join(raw_page_texts)`."""
    if not raw_page_texts:
        return [(0, len(full_raw_text))]
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for idx, p_txt in enumerate(raw_page_texts):
        p_len = len(p_txt)
        ranges.append((cursor, cursor + p_len))
        cursor += p_len
        if idx + 1 < len(raw_page_texts):
            cursor += 2  # "\n\n" page separator used in document_service.py
    return ranges


def localize_pii_entities(
    *,
    raw_text: str,
    raw_page_texts: Sequence[str],
    page_localization_data: Sequence[Mapping[str, Any]],
    entities_meta: Sequence[Mapping[str, Any]],
    source_bytes: bytes | None = None,
    file_format: str = "pdf",
) -> tuple[list[LocalizedRegion], list[dict[str, Any]]]:
    """Associate detected PII character spans with exact page numbers and normalized bounding boxes.

    Never fabricates bounding boxes: spans without reliable word-coordinate matches (or ambiguous
    fallback hits) are emitted cleanly in `unresolved_entities` for explicit user review.
    """
    page_texts = list(raw_page_texts) if raw_page_texts else [raw_text]
    ranges = _page_char_ranges(page_texts, raw_text)
    loc_by_page = {int(item["page"]): item for item in page_localization_data if "page" in item}

    pdf_doc_fallback: pymupdf.Document | None = None
    regions: list[LocalizedRegion] = []
    unresolved: list[dict[str, Any]] = []
    reg_counter = 0

    try:
        for ent_idx, ent in enumerate(entities_meta):
            g_start = int(ent["start"])
            g_end = int(ent["end"])
            base_label = str(ent.get("label") or "UNKNOWN")
            subtype = ent.get("subtype")
            eff_cat = str(subtype or base_label)
            conf = float(ent["confidence"]) if ent.get("confidence") is not None else None
            det_method = str(ent.get("detection_method") or "hybrid")
            matched_any_page = False

            for p_idx, (p_start, p_end) in enumerate(ranges, start=1):
                # Check span overlap with this page's text range
                ov_start = max(g_start, p_start)
                ov_end = min(g_end, p_end)
                if ov_start >= ov_end:
                    continue

                matched_any_page = True
                local_start = ov_start - p_start
                local_end = ov_end - p_start
                p_loc = loc_by_page.get(p_idx)
                words = list(p_loc.get("words") or []) if p_loc else []
                pw = float(p_loc.get("width") or 0.0) if p_loc else 0.0
                ph = float(p_loc.get("height") or 0.0) if p_loc else 0.0

                matched_words = [
                    w
                    for w in words
                    if int(w["char_end"]) > local_start and int(w["char_start"]) < local_end
                ]
                line_rects = _group_words_into_line_rects(matched_words, pw, ph)

                # Unique exact substring search fallback ONLY for native PDFs without word offsets
                if (
                    not line_rects
                    and not words
                    and file_format == "pdf"
                    and source_bytes is not None
                    and p_loc is not None
                    and p_loc.get("kind") == "native_pdf"
                ):
                    snippet = raw_text[ov_start:ov_end].strip()
                    if len(snippet) >= 4 and "\n" not in snippet:
                        if pdf_doc_fallback is None:
                            pdf_doc_fallback = pymupdf.open(stream=source_bytes, filetype="pdf")
                        pg = pdf_doc_fallback[p_idx - 1]
                        hits = pg.search_for(snippet)
                        if len(hits) == 1:
                            r = hits[0]
                            rect_w = float(pg.rect.width) or 1.0
                            rect_h = float(pg.rect.height) or 1.0
                            line_rects = [
                                [
                                    round(max(0.0, r.x0 / rect_w), 5),
                                    round(max(0.0, r.y0 / rect_h), 5),
                                    round(min(1.0, r.x1 / rect_w), 5),
                                    round(min(1.0, r.y1 / rect_h), 5),
                                ]
                            ]

                if line_rects:
                    reg_counter += 1
                    union_box = _union_rects(line_rects)
                    regions.append(
                        LocalizedRegion(
                            region_id=f"reg_{reg_counter:03d}",
                            page=p_idx,
                            entity_category=eff_cat,
                            base_label=base_label,
                            bbox_norm=union_box,
                            rects_norm=line_rects,
                            source="auto",
                            detection_method=det_method,
                            confidence=conf,
                            selected=True,
                            localized=True,
                            localization_warning=(
                                "Low-confidence PII detection; verify before finalizing."
                                if ent.get("review_required")
                                else None
                            ),
                            multiline=(len(line_rects) > 1 or "\n" in raw_text[ov_start:ov_end]),
                            char_start=ov_start,
                            char_end=ov_end,
                        )
                    )
                else:
                    unresolved.append(
                        {
                            "unresolved_id": f"unres_{ent_idx + 1}_p{p_idx}",
                            "page": p_idx,
                            "entity_category": eff_cat,
                            "base_label": base_label,
                            "detection_method": det_method,
                            "confidence": conf,
                            "char_start": ov_start,
                            "char_end": ov_end,
                            "reason": "Unable to map detected text span reliably to unique page bounding coordinates; draw manual box if sensitive.",
                        }
                    )

            if not matched_any_page:
                unresolved.append(
                    {
                        "unresolved_id": f"unres_{ent_idx + 1}_global",
                        "page": 1,
                        "entity_category": eff_cat,
                        "base_label": base_label,
                        "detection_method": det_method,
                        "confidence": conf,
                        "char_start": g_start,
                        "char_end": g_end,
                        "reason": "Span lies outside page text boundaries; inspect manually.",
                    }
                )
    finally:
        if pdf_doc_fallback is not None:
            pdf_doc_fallback.close()

    return regions, unresolved


def compute_plan_sha256(original_sha256: str, regions: Sequence[LocalizedRegion]) -> str:
    """Bind approval deterministically to source document hash + approved normalized region rectangles."""
    approved = sorted(
        (
            r.page,
            r.source,
            r.entity_category,
            tuple(tuple(round(float(c), 5) for c in box) for box in r.rects_norm),
        )
        for r in regions
        if r.selected
    )
    payload = f"{original_sha256}|{approved!r}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# On-Demand Page Preview Rendering
# ---------------------------------------------------------------------------


def _fit_image_for_preview(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w > _MAX_PREVIEW_WIDTH and w > 0:
        nh = max(1, int(round(h * (_MAX_PREVIEW_WIDTH / float(w)))))
        return img.resize((_MAX_PREVIEW_WIDTH, nh), Image.Resampling.BILINEAR)
    return img


def render_page_preview_png(
    *,
    source_bytes: bytes,
    file_format: str,
    page: int,
    regions: Sequence[LocalizedRegion],
    kind: Literal["original", "proposed"] = "original",
    show_boxes: bool = True,
) -> bytes:
    """Render one page on demand as PNG bytes showing original overlays or proposed solid redactions."""
    if file_format == "pdf":
        doc = pymupdf.open(stream=source_bytes, filetype="pdf")
        try:
            if page < 1 or page > len(doc):
                raise ValueError(f"Page {page} out of range (1..{len(doc)}).")
            pg = doc[page - 1]
            scale = min(2.0, _MAX_PREVIEW_WIDTH / max(1.0, float(pg.rect.width)))
            pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            canvas = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        finally:
            doc.close()
    else:
        with Image.open(io.BytesIO(source_bytes)) as src:
            n_frames = int(getattr(src, "n_frames", 1))
            if page < 1 or page > n_frames:
                raise ValueError(f"Page {page} out of range (1..{n_frames}).")
            if n_frames > 1:
                src.seek(page - 1)
            canvas = ImageOps.exif_transpose(src).convert("RGB")
        canvas = _fit_image_for_preview(canvas)

    pw, ph = canvas.size
    draw = ImageDraw.Draw(canvas)
    page_regs = [r for r in regions if r.page == page and r.localized]

    if kind == "proposed":
        for reg in page_regs:
            if not reg.selected:
                continue
            for rx0, ry0, rx1, ry1 in reg.rects_norm:
                px0 = max(0, int(math.floor(rx0 * pw)) - 1)
                py0 = max(0, int(math.floor(ry0 * ph)) - 1)
                px1 = min(pw, int(math.ceil(rx1 * pw)) + 1)
                py1 = min(ph, int(math.ceil(ry1 * ph)) + 1)
                draw.rectangle([px0, py0, px1, py1], fill=(0, 0, 0))
    elif show_boxes:
        for idx_r, reg in enumerate(page_regs, start=1):
            if reg.source == "manual":
                color = (79, 70, 229)  # Indigo
                tag_prefix = "M"
            elif reg.selected:
                color = (13, 148, 136)  # Teal
                tag_prefix = "R"
            else:
                color = (217, 119, 6)  # Amber (deselected)
                tag_prefix = "D"
            for rx0, ry0, rx1, ry1 in reg.rects_norm:
                px0 = max(0, int(math.floor(rx0 * pw)) - 2)
                py0 = max(0, int(math.floor(ry0 * ph)) - 2)
                px1 = min(pw - 1, int(math.ceil(rx1 * pw)) + 2)
                py1 = min(ph - 1, int(math.ceil(ry1 * ph)) + 2)
                draw.rectangle([px0, py0, px1, py1], outline=color, width=2)
            # Draw concise region index tag on top-left corner of first rect
            ux0 = max(0, int(math.floor(reg.bbox_norm[0] * pw)))
            uy0 = max(0, int(math.floor(reg.bbox_norm[1] * ph)) - 14)
            label_txt = f"{tag_prefix}{idx_r}:{reg.entity_category}"
            draw.rectangle([ux0, uy0, min(pw - 1, ux0 + 6 * len(label_txt) + 6), min(ph - 1, uy0 + 13)], fill=color)
            draw.text((ux0 + 3, uy0 + 1), label_txt, fill=(255, 255, 255))

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG")
    return out_buf.getvalue()


# ---------------------------------------------------------------------------
# Permanent PDF & Image Redaction Execution
# ---------------------------------------------------------------------------


def _scrub_pdf_metadata_and_attachments(doc: pymupdf.Document) -> None:
    """Remove Info dictionary metadata, XMP XML metadata, and embedded files."""
    for name in list(doc.embfile_names()):
        doc.embfile_del(name)
    doc.set_metadata({})
    try:
        doc.del_xml_metadata()
    except Exception:
        pass


def _rects_to_pdf_rects(
    page_rect: pymupdf.Rect,
    rects_norm: Sequence[Sequence[float]],
    pad_x_pt: float = 0.4,
    pad_y_pt: float = -0.35,
) -> list[pymupdf.Rect]:
    pw = float(page_rect.width)
    ph = float(page_rect.height)
    out: list[pymupdf.Rect] = []
    for rx0, ry0, rx1, ry1 in rects_norm:
        raw_x0 = float(rx0) * pw
        raw_y0 = float(ry0) * ph
        raw_x1 = float(rx1) * pw
        raw_y1 = float(ry1) * ph
        # Inset vertically slightly only when height permits, preventing single-spaced PyMuPDF line adjacency overlap.
        eff_pad_y = pad_y_pt if (raw_y1 - raw_y0) >= 8.0 else 0.0
        r = pymupdf.Rect(
            max(0.0, raw_x0 - pad_x_pt),
            max(0.0, raw_y0 - eff_pad_y),
            min(pw, raw_x1 + pad_x_pt),
            min(ph, raw_y1 + eff_pad_y),
        )
        r = r & page_rect
        if not r.is_empty and r.width > 0.5 and r.height > 0.5:
            out.append(r)
    return out


def apply_permanent_pdf_redaction(
    *,
    source_bytes: bytes,
    regions: Sequence[LocalizedRegion],
    page_localization_data: Sequence[Mapping[str, Any]],
    force_rasterize_pages: set[int] | None = None,
) -> tuple[bytes, str]:
    """Permanently redact selected regions in a PDF, returning new non-incremental PDF bytes and mode."""
    selected_by_page: dict[int, list[LocalizedRegion]] = {}
    for r in regions:
        if r.selected:
            selected_by_page.setdefault(r.page, []).append(r)

    loc_by_page = {int(item["page"]): item for item in page_localization_data if "page" in item}
    forced_pages = set(force_rasterize_pages or set())

    src_doc = pymupdf.open(stream=source_bytes, filetype="pdf")
    out_doc = pymupdf.open()
    used_raster_pages = False
    used_native_pages = False

    try:
        total_pages = len(src_doc)
        for p_idx in range(1, total_pages + 1):
            src_page = src_doc[p_idx - 1]
            p_regs = selected_by_page.get(p_idx, [])
            p_loc = loc_by_page.get(p_idx, {})
            is_ocr_page = (p_loc.get("kind") == "ocr_pdf") or (p_idx in forced_pages)

            if not p_regs and p_idx not in forced_pages:
                out_doc.insert_pdf(src_doc, from_page=p_idx - 1, to_page=p_idx - 1, links=True, annots=True)
                continue

            if is_ocr_page:
                # Reconstruct page strictly from sanitized opaque raster image (removes hidden OCR text & original image)
                used_raster_pages = True
                pix = src_page.get_pixmap(dpi=_PDF_SCAN_DPI, colorspace=pymupdf.csRGB)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                draw = ImageDraw.Draw(img)
                iw, ih = img.size
                for reg in p_regs:
                    for rx0, ry0, rx1, ry1 in reg.rects_norm:
                        px0 = max(0, int(math.floor(rx0 * iw)) - 2)
                        py0 = max(0, int(math.floor(ry0 * ih)) - 2)
                        px1 = min(iw, int(math.ceil(rx1 * iw)) + 2)
                        py1 = min(ih, int(math.ceil(ry1 * ih)) + 2)
                        draw.rectangle([px0, py0, px1, py1], fill=(0, 0, 0))
                png_buf = io.BytesIO()
                img.save(png_buf, format="PNG")
                new_pg = out_doc.new_page(width=src_page.rect.width, height=src_page.rect.height)
                new_pg.insert_image(new_pg.rect, stream=png_buf.getvalue())
            else:
                # Native digital PDF redaction via PyMuPDF
                used_native_pages = True
                out_doc.insert_pdf(src_doc, from_page=p_idx - 1, to_page=p_idx - 1, links=True, annots=True)
                dst_page = out_doc[-1]
                pdf_rects: list[pymupdf.Rect] = []
                for reg in p_regs:
                    pdf_rects.extend(_rects_to_pdf_rects(dst_page.rect, reg.rects_norm, pad_x_pt=0.4, pad_y_pt=-0.35))

                # Scrub links/annots/widgets touching redacted zones
                for link in list(dst_page.get_links() or []):
                    l_rect = pymupdf.Rect(link["from"])
                    if any(l_rect.intersects(r + (-1, -1, 1, 1)) for r in pdf_rects):
                        dst_page.delete_link(link)
                for annot in list(dst_page.annots() or []):
                    if annot.type[0] != pymupdf.PDF_ANNOT_REDACT and any(
                        annot.rect.intersects(r + (-1, -1, 1, 1)) for r in pdf_rects
                    ):
                        dst_page.delete_annot(annot)
                for widget in list(dst_page.widgets() or []):
                    if any(widget.rect.intersects(r + (-1, -1, 1, 1)) for r in pdf_rects):
                        dst_page.delete_widget(widget)

                for r in pdf_rects:
                    dst_page.add_redact_annot(r, fill=(0, 0, 0))
                dst_page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )

        # Strip links/annots globally if no native untouched links are needed? No, keep unaffected links intact.
        _scrub_pdf_metadata_and_attachments(out_doc)
        out_bytes = out_doc.tobytes(garbage=4, deflate=True, clean=True)
        mode_name = (
            "sanitized_rasterized_pdf"
            if (used_raster_pages and not used_native_pages)
            else ("hybrid_native_and_raster_pdf" if used_raster_pages else "native_pdf_redaction")
        )
        return out_bytes, mode_name
    finally:
        out_doc.close()
        src_doc.close()


def apply_permanent_image_redaction(
    *,
    source_bytes: bytes,
    regions: Sequence[LocalizedRegion],
    export_format: ExportFormatOption = "auto",
) -> tuple[bytes, str, str, str]:
    """Permanently redact PNG/JPG/TIFF images (including multipage TIFF), stripping all EXIF/text metadata.

    Returns (output_bytes, actual_extension, mime_type, mode_description).
    """
    selected_by_page: dict[int, list[LocalizedRegion]] = {}
    for r in regions:
        if r.selected:
            selected_by_page.setdefault(r.page, []).append(r)

    sanitized_frames: list[Image.Image] = []
    with Image.open(io.BytesIO(source_bytes)) as src_img:
        orig_fmt = (src_img.format or "").upper()
        n_frames = int(getattr(src_img, "n_frames", 1))
        for frame_idx in range(1, n_frames + 1):
            if n_frames > 1:
                src_img.seek(frame_idx - 1)
            oriented = ImageOps.exif_transpose(src_img)
            # Re-materialize a completely clean RGB pixel array with ZERO EXIF / info metadata chunks
            rgb_clean = Image.fromarray(np.array(oriented.convert("RGB"), copy=True), mode="RGB")
            iw, ih = rgb_clean.size
            draw = ImageDraw.Draw(rgb_clean)
            for reg in selected_by_page.get(frame_idx, []):
                for rx0, ry0, rx1, ry1 in reg.rects_norm:
                    px0 = max(0, int(math.floor(rx0 * iw)) - 1)
                    py0 = max(0, int(math.floor(ry0 * ih)) - 1)
                    px1 = min(iw, int(math.ceil(rx1 * iw)) + 1)
                    py1 = min(ih, int(math.ceil(ry1 * ih)) + 1)
                    draw.rectangle([px0, py0, px1, py1], fill=(0, 0, 0))
            sanitized_frames.append(rgb_clean)

    eff_fmt = export_format
    if eff_fmt == "auto":
        if len(sanitized_frames) > 1 or orig_fmt == "TIFF":
            eff_fmt = "tiff"
        else:
            eff_fmt = "png"

    if eff_fmt == "png":
        if len(sanitized_frames) > 1:
            raise RedactionProcessingError(
                "Single PNG export cannot represent multiple pages; select 'tiff' or 'pdf' for multipage images."
            )
        buf = io.BytesIO()
        sanitized_frames[0].save(buf, format="PNG")
        return buf.getvalue(), "png", "image/png", "sanitized_png_image"

    if eff_fmt == "tiff":
        buf = io.BytesIO()
        if len(sanitized_frames) == 1:
            sanitized_frames[0].save(buf, format="TIFF", compression="tiff_deflate")
        else:
            sanitized_frames[0].save(
                buf,
                format="TIFF",
                save_all=True,
                append_images=sanitized_frames[1:],
                compression="tiff_deflate",
            )
        return buf.getvalue(), "tiff", "image/tiff", "sanitized_tiff_image"

    if eff_fmt == "pdf":
        out_doc = pymupdf.open()
        try:
            for frame in sanitized_frames:
                fw, fh = frame.size
                pg = out_doc.new_page(width=float(fw), height=float(fh))
                p_buf = io.BytesIO()
                frame.save(p_buf, format="PNG")
                pg.insert_image(pg.rect, stream=p_buf.getvalue())
            _scrub_pdf_metadata_and_attachments(out_doc)
            return out_doc.tobytes(garbage=4, deflate=True, clean=True), "pdf", "application/pdf", "sanitized_rasterized_pdf"
        finally:
            out_doc.close()

    raise RedactionProcessingError(f"Unsupported image redaction export format: {eff_fmt}")


# ---------------------------------------------------------------------------
# Independent Redaction Integrity Verification
# ---------------------------------------------------------------------------


def _run_targeted_crop_ocr(crop_img: Image.Image, tesseract_cmd: str | None) -> str:
    """Run lightweight targeted OCR on a redacted region crop to confirm no text remains visible."""
    exe = tesseract_cmd or pytesseract.pytesseract.tesseract_cmd or "tesseract"
    fd, raw_png = tempfile.mkstemp(prefix="docusafe_rverify_", suffix=".png")
    os.close(fd)
    png_path = Path(raw_png)
    try:
        crop_img.save(png_path, format="PNG")
        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [str(exe), str(png_path), "stdout", "-l", "eng", "--psm", "7"],
            capture_output=True,
            timeout=5.0,
            check=False,
            **popen_kwargs,
        )
        return (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    except Exception:
        return ""
    finally:
        png_path.unlink(missing_ok=True)


def verify_redacted_document(
    *,
    exported_bytes: bytes,
    export_format: str,
    expected_page_count: int,
    regions: Sequence[LocalizedRegion],
    sensitive_values_by_region: Mapping[str, str] | None = None,
    tesseract_cmd: str | None = None,
) -> dict[str, Any]:
    """Independently reopen and verify the exported PDF or image before enabling download."""
    approved = [r for r in regions if r.selected]
    failures: list[str] = []
    checks: dict[str, Any] = {}
    affected_pages_requiring_raster: set[int] = set()
    sens_map = sensitive_values_by_region or {}

    if export_format == "pdf":
        try:
            vdoc = pymupdf.open(stream=exported_bytes, filetype="pdf")
        except Exception as exc:
            return {
                "verified": False,
                "verification_status": "failed",
                "selected_regions_count": len(approved),
                "failures": [f"Exported PDF failed to open cleanly: {type(exc).__name__}"],
                "affected_pages_requiring_raster": [],
                "checks": {},
                "guarantee_notice": (
                    "Verification checks only that selected regions were permanently removed; it cannot "
                    "guarantee that automatic detection found every sensitive item on unreviewed pages."
                ),
            }

        try:
            actual_pages = len(vdoc)
            checks["pdf_opens_cleanly"] = True
            checks["page_count_matches"] = (actual_pages == expected_page_count)
            if actual_pages != expected_page_count:
                failures.append(f"Expected {expected_page_count} page(s), exported PDF has {actual_pages}.")

            meta = vdoc.metadata or {}
            sensitive_meta_keys = ("title", "author", "subject", "keywords", "creator", "producer")
            leaked_meta = [k for k in sensitive_meta_keys if str(meta.get(k) or "").strip()]
            xml_meta = vdoc.get_xml_metadata() or ""
            emb_cnt = vdoc.embfile_count()
            checks["metadata_scrubbed"] = (not leaked_meta and not xml_meta.strip())
            checks["attachments_scrubbed"] = (emb_cnt == 0)
            if leaked_meta:
                failures.append(f"PDF metadata keys still populated: {leaked_meta}")
            if xml_meta.strip():
                failures.append("PDF XMP XML metadata stream still present.")
            if emb_cnt > 0:
                failures.append(f"Exported PDF still retains {emb_cnt} embedded attachment(s).")

            approved_by_page: dict[int, list[LocalizedRegion]] = {}
            for r in approved:
                approved_by_page.setdefault(r.page, []).append(r)

            total_rects_checked = 0
            text_clear = True
            visual_black_ok = True
            targeted_ocr_ran = False

            for p_idx, p_regs in approved_by_page.items():
                if p_idx < 1 or p_idx > actual_pages:
                    failures.append(f"Approved region references missing page {p_idx}.")
                    continue
                pg = vdoc[p_idx - 1]
                links = list(pg.get_links() or [])
                for reg in p_regs:
                    lit_val = str(sens_map.get(reg.region_id) or "").strip()
                    for rx0, ry0, rx1, ry1 in reg.rects_norm:
                        total_rects_checked += 1
                        pw, ph = float(pg.rect.width), float(pg.rect.height)
                        # Inner core clip avoids touching immediately adjacent surviving text outside the bbox
                        pad_x = min(2.0, 0.08 * max(1.0, (rx1 - rx0) * pw))
                        pad_y = min(1.5, 0.08 * max(1.0, (ry1 - ry0) * ph))
                        core_clip = pymupdf.Rect(
                            rx0 * pw + pad_x,
                            ry0 * ph + pad_y,
                            rx1 * pw - pad_x,
                            ry1 * ph - pad_y,
                        ) & pg.rect
                        if core_clip.is_empty:
                            core_clip = pymupdf.Rect(rx0 * pw, ry0 * ph, rx1 * pw, ry1 * ph) & pg.rect

                        clipped_words = pg.get_text("words", clip=core_clip) or []
                        if clipped_words:
                            text_clear = False
                            affected_pages_requiring_raster.add(p_idx)
                            failures.append(
                                f"Page {p_idx} region {reg.region_id} still exposes extractable PDF text."
                            )
                        if lit_val and len(lit_val) >= 4:
                            clipped_text = (pg.get_text("text", clip=core_clip) or "").strip()
                            if lit_val in clipped_text:
                                text_clear = False
                                affected_pages_requiring_raster.add(p_idx)
                                failures.append(f"Page {p_idx} region {reg.region_id} exposed literal value.")

                        if any(pymupdf.Rect(lk["from"]).intersects(core_clip) for lk in links):
                            affected_pages_requiring_raster.add(p_idx)
                            failures.append(f"Page {p_idx} region {reg.region_id} still intersects a PDF link.")

                        # Inspect rendered pixels inside the redacted region
                        pix = pg.get_pixmap(clip=core_clip, dpi=144, colorspace=pymupdf.csGRAY)
                        if pix.width > 0 and pix.height > 0:
                            arr = np.frombuffer(pix.samples, dtype=np.uint8)
                            mean_lum = float(np.mean(arr))
                            max_lum = int(np.max(arr))
                            if mean_lum > 18.0:
                                visual_black_ok = False
                                # Confirm whether exposed text is readable by targeted OCR
                                targeted_ocr_ran = True
                                crop = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                                ocr_hit = _run_targeted_crop_ocr(crop, tesseract_cmd)
                                affected_pages_requiring_raster.add(p_idx)
                                failures.append(
                                    f"Page {p_idx} region {reg.region_id} rendered non-opaque pixels "
                                    f"(mean_lum={mean_lum:.1f}, max={max_lum}, ocr_chars={len(ocr_hit)})."
                                )

            checks["approved_rects_checked"] = total_rects_checked
            checks["redacted_regions_text_clear"] = text_clear
            checks["redacted_regions_opaque_black"] = visual_black_ok
            checks["targeted_ocr_escalation_ran"] = targeted_ocr_ran
        finally:
            vdoc.close()

    else:
        # Image (PNG or single/multipage TIFF) verification
        try:
            with Image.open(io.BytesIO(exported_bytes)) as vimg:
                n_frames = int(getattr(vimg, "n_frames", 1))
                checks["image_opens_cleanly"] = True
                checks["frame_count_matches"] = (n_frames == expected_page_count)
                if n_frames != expected_page_count:
                    failures.append(f"Expected {expected_page_count} frame(s), exported image has {n_frames}.")

                exif_items = dict(vimg.getexif() or {})
                # TIFF files always include baseline structural IFD geometry tags (ImageWidth, Compression, etc.)
                _tiff_structural_tags = {
                    254, 255, 256, 257, 258, 259, 262, 266, 273, 274, 277, 278, 279,
                    282, 283, 284, 296, 297, 301, 317, 318, 319, 320, 322, 323, 324, 325, 339,
                }
                non_structural_exif = {
                    k: v
                    for k, v in exif_items.items()
                    if export_format != "tiff" or int(k) not in _tiff_structural_tags
                }
                info_keys = {str(k) for k in (vimg.info or {}).keys()}
                risky_keys = info_keys & {"exif", "XML:com.adobe.xmp", "Comment", "UserComment", "Artist", "Software"}
                checks["metadata_scrubbed"] = (not non_structural_exif and not risky_keys)
                if non_structural_exif or risky_keys:
                    failures.append(
                        f"Exported image still contains metadata ({len(non_structural_exif)} non-structural tags, {sorted(risky_keys)})."
                    )

                approved_by_page: dict[int, list[LocalizedRegion]] = {}
                for r in approved:
                    approved_by_page.setdefault(r.page, []).append(r)

                total_rects_checked = 0
                visual_black_ok = True
                for p_idx, p_regs in approved_by_page.items():
                    if p_idx < 1 or p_idx > n_frames:
                        failures.append(f"Approved region references missing frame {p_idx}.")
                        continue
                    if n_frames > 1:
                        vimg.seek(p_idx - 1)
                    rgb = vimg.convert("RGB")
                    iw, ih = rgb.size
                    arr = np.asarray(rgb, dtype=np.uint8)
                    for reg in p_regs:
                        for rx0, ry0, rx1, ry1 in reg.rects_norm:
                            total_rects_checked += 1
                            ix0 = max(0, int(math.floor(rx0 * iw)) + 1)
                            iy0 = max(0, int(math.floor(ry0 * ih)) + 1)
                            ix1 = min(iw, int(math.ceil(rx1 * iw)) - 1)
                            iy1 = min(ih, int(math.ceil(ry1 * ih)) - 1)
                            if ix1 <= ix0 or iy1 <= iy0:
                                ix0 = max(0, int(math.floor(rx0 * iw)))
                                iy0 = max(0, int(math.floor(ry0 * ih)))
                                ix1 = min(iw, int(math.ceil(rx1 * iw)))
                                iy1 = min(ih, int(math.ceil(ry1 * ih)))
                            patch = arr[iy0:iy1, ix0:ix1]
                            if patch.size == 0:
                                continue
                            mean_px = float(np.mean(patch))
                            if mean_px > 12.0:
                                visual_black_ok = False
                                failures.append(
                                    f"Frame {p_idx} region {reg.region_id} pixels are not opaque black (mean={mean_px:.1f})."
                                )
                checks["approved_rects_checked"] = total_rects_checked
                checks["redacted_regions_opaque_black"] = visual_black_ok
        except Exception as exc:
            failures.append(f"Exported image verification failed: {type(exc).__name__}")

    verified = (len(failures) == 0)
    return {
        "verified": verified,
        "verification_status": "verified" if verified else "failed",
        "selected_regions_count": len(approved),
        "all_document_pii_guaranteed_removed": False,
        "failures": failures,
        "affected_pages_requiring_raster": sorted(affected_pages_requiring_raster),
        "checks": checks,
        "guarantee_notice": (
            "Verification confirms that selected redaction regions and document metadata/attachments were permanently removed; "
            "automatic detection may still miss sensitive items, so inspect every page before sharing."
        ),
    }
