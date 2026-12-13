# DocuMind — Stage 6 Phase 6.5.3.2: Advanced PDF & Image Redaction

## 1. Overview

Phase 6.5.3.2 extends DocuMind's Privacy Protection module to support **permanent, locally executed visual and structural redaction** for PDF (`application/pdf`) and image (`PNG`, `JPG/JPEG`, `TIFF/TIF` including multipage TIFF) documents while preserving all existing Stage 2 text PII detection, reversible text masking, and downstream security protections.

All document extraction, Stage 2 DistilBERT + hybrid PII detection, word/region coordinate localization, black-box scrubbing, metadata stripping, and post-redaction verification execute **100% locally** with zero external AI calls and strict authenticated user ownership.

---

## 2. Coordinate Localization & OCR Inverse Mapping

1. **OCR Transform Coordinate Mapping (`ml/ocr_quality.py`)**:
   - Added `TsvWordBox` and `parse_tesseract_tsv_with_boxes(...)` to capture per-word bounding boxes alongside character-indexed Tesseract output.
   - Added `apply_targeted_preprocessing_with_transform(...)` and `map_box_from_ocr_to_original(...)` to map word boxes extracted after adaptive OCR preprocessing (upscaling, cropping/padding, deskew rotation via `Image.rotate`) cleanly back into canonical original page coordinates.
2. **Document Extraction Extensions (`backend/services/document_service.py`)**:
   - Extended `ExtractedDocument` with `page_localization_data` without modifying native PDF extraction accuracy or downstream classification/RAG pipelines.
   - Added `_extract_pdf_page_layout_with_words(...)` for native PDF word coordinates (`pymupdf` word spans) and EXIF-oriented (`ImageOps.exif_transpose`) canonical word coordinates inside `_extract_ocr_page_with_quality_awareness(...)`.
   - Added `stream_and_extract_upload_with_bytes(...)` so uploads are bounded and extracted in memory once.
3. **PII Entity Localization (`ml/pii/redaction.py`)**:
   - `localize_pii_entities(...)` maps Stage 2 PII spans (`char_start`, `char_end`) across single or multiple lines/pages to normalized `[x0, y0, x1, y1]` rectangles (`LocalizedRegion`), preserving repeated entity occurrences and flagging unmappable entities in `unresolved_regions` rather than guessing coordinates.
   - Normalized page/line vertical padding avoids adjacent-line overlap on tight single-spaced PDF layouts.

---

## 3. Permanent Redaction & Independent Verification

1. **Digital PDF Redaction (`apply_permanent_pdf_redaction`)**:
   - Uses PyMuPDF `add_redact_annot(..., fill=(0, 0, 0))` + `apply_redactions(images=PDF_REDACT_IMAGE_PIXELS, graphics=PDF_REDACT_LINE_ART_REMOVE_IF_COVERED, text=PDF_REDACT_TEXT_REMOVE)` to permanently purge text glyphs, overlapping images, annotations, widgets, and URI links inside selected regions.
   - Scrubs Info dictionary metadata, XMP XML metadata streams, and embedded file attachments (`garbage=4, deflate=True, clean=True`).
2. **Scanned PDF & Image Redaction (`apply_permanent_pdf_redaction`, `apply_permanent_image_redaction`)**:
   - Scanned OCR PDF pages are reconstructed from sanitized raster frames with opaque black rectangles burned directly into RGB pixels, removing underlying image layers and hidden OCR text (`sanitized_rasterized_pdf`).
   - PNG/JPG/TIFF/multipage-TIFF inputs normalize EXIF orientation cleanly, burn solid opaque black pixels over selected regions, strip EXIF/PNG metadata chunks (preserving only required structural TIFF IFD baseline tags when exporting `.tiff`), and support PNG, TIFF, or PDF export.
3. **Fail-Safe Native-to-Raster Escalation & Blocking Verifier (`verify_redacted_document`)**:
   - Independently inspects every exported file: page/frame count integrity, metadata/XMP/attachment removal, zero extractable text or overlapping links inside approved PDF rects, solid black pixel verification across PNG/TIFF/raster PDFs, and targeted OCR spot-checks inside redacted boxes.
   - In `RedactionAPIService`, if a native PDF page retains residual extractable exposure (`affected_pages_requiring_raster`), the backend automatically re-renders and re-verifies those pages as `sanitized_rasterized_pdf` / `hybrid_native_and_raster_pdf`.
   - If verification still fails (`verified=False`), download is blocked with HTTP `422 REDACTION_VERIFICATION_FAILED`.
   - UI and verification output explicitly distinguish **"Verification Passed (Selected Regions)"** (`all_document_pii_guaranteed_removed=False`) from exhaustive undetected-PII guarantees.

---

## 4. Authenticated Review API & Frontend Integration

1. **Backend Endpoints (`backend/routes/pii.py`, `backend/services/redaction_service.py`, `backend/schemas.py`, `backend/main.py`)**:
   - Seven Bearer-authenticated `/api/v1/pii/redaction/*` routes:
     - `POST /api/v1/pii/redaction/prepare`
     - `GET /api/v1/pii/redaction/{redaction_id}`
     - `PATCH /api/v1/pii/redaction/{redaction_id}/regions`
     - `GET /api/v1/pii/redaction/{redaction_id}/preview`
     - `POST /api/v1/pii/redaction/{redaction_id}/generate`
     - `GET /api/v1/pii/redaction/{redaction_id}/download`
     - `DELETE /api/v1/pii/redaction/{redaction_id}`
   - Enforces owner + auth-session binding (`403` cross-user isolation), stale `plan_sha256` / `original_sha256` conflict rejection (`409 STALE_REDACTION_APPROVAL`), `Cache-Control: no-store` headers, bounded upload caps, and CORS `PATCH` support.
2. **Streamlit Privacy Protection UI (`frontend/views/privacy.py`, `frontend/views/privacy_redaction.py`, `frontend/services/api_client.py`, `frontend/utils/state.py`)**:
   - Preserves existing `"Text Privacy Protection"` as the default mode while adding `"Document Redaction (PDF & Image)"`.
   - Provides summary metric cards, per-region include/delete checkboxes, `Select All` / `Deselect All`, manual rectangular normalized bounding box input, multipage `Original` (color-coded teal/amber/indigo overlays) vs `Proposed Redacted Output Preview` side-by-side PNG previews (`render_page_preview_png`), explicit confirmation gate, `Verification Passed (Selected Regions)` badge, protected file download, and `Clear & Purge` / logout state & backend cleanup.

---

## 5. Verification Results & Measured Local Latency

- **Automated Redaction & Regression Suite**:
  - `tests/test_stage6_redaction.py`: **6 passed** (`41.57s`), covering multipage digital PDF redaction + link/metadata/attachment stripping + deselection + manual bounding box + `409` stale plan rejection + cross-user `403`, scanned PDF hidden-layer stripping, rotated/skewed PNG/JPEG EXIF & multipage TIFF redaction, verification failure blocking (`422`), black-overlay detection over recoverable text, and end-to-end Streamlit `AppTest` Privacy UI + `Clear & Purge` reset.
  - Focused regression suite (`tests/test_stage6_redaction.py`, `tests/test_stage6_frontend.py`, `tests/test_stage2_pii_api.py`, `tests/test_stage6_classification_ocr_improvements.py`): **22 passed** (`73.92s`), `pip check`: `No broken requirements found.`
  - `tests/test_api_hardening.py`: **7 passed** (`60.49s`).
- **Live Chromium Verification (`http://127.0.0.1:8504` ↔ FastAPI `http://127.0.0.1:8002`)**:
  - Verified user registration, Privacy Protection mode toggle, `fictional_client_record.pdf` upload + local PII detection (`10` detected PII regions across `3` pages), Page 2 manual box addition (`M5 [MANUAL_REDACTED]`), confirmation + permanent redaction (`hybrid_native_and_raster_pdf`, `42,412 bytes`, `Verification Passed (Selected Regions)`), enabled download CTA, `Clear & Purge` reset, zero console errors, and zero Streamlit exceptions.
- **Measured End-to-End Local Latencies (`TestClient`, Stage 2 DistilBERT + hybrid loaded)**:
  - `digital_3page_pdf` (`10` regions): `prepare = 411.8 ms`, `generate + verify = 114.49 ms` (`native_pdf_redaction`, `verified=True`)
  - `scanned_1page_pdf` (`4` regions): `prepare = 967.47 ms`, `generate + verify = 268.7 ms` (`sanitized_rasterized_pdf`, `verified=True`)
  - `skewed_png_with_meta` (`4` regions): `prepare = 1240.4 ms`, `generate + verify = 161.28 ms` (`sanitized_png_image`, `verified=True`)
  - `multipage_2page_tiff` (`2` regions): `prepare = 2091.57 ms`, `generate + verify = 200.0 ms` (`sanitized_tiff_image`, `verified=True`)

---

## 6. Final Usability Correction & Feature Freeze

- **Interactive Mouse-Based Canvas (`frontend/components/redaction_canvas.py`)**:
  - Built using Streamlit Custom Components v2 (`st.components.v2.component`, `isolate_styles=True`, zero external npm/Vite dependencies and zero v1 APIs).
  - Overlays `#rc-canvas` strictly 1:1 on `#rc-img` with Pointer Events (`setPointerCapture`, `touch-action: none` in draw mode), `devicePixelRatio` scaling, and `ResizeObserver` aspect-preserving content-box math (`getContentRect`) accounting for scaling and letterboxing across desktop, tablet (`768x1024`), multipage navigation, and image orientations.
  - Supports forward and reverse-direction dragging (`min/max` bounds), rejects zero-area accidental clicks (`< 0.004`), and renders a coral dashed temporary selection box (`#E11D48`) with normalized coordinates distinct from committed Teal (`auto/selected`), Amber (`deselected`), and Indigo (`manual`) regions.
- **Duplicate Prevention & Region Management (`ml/pii/redaction.py`, `backend/services/redaction_service.py`, `frontend/views/privacy_redaction.py`)**:
  - Enforced dual frontend (`_is_duplicate_region_local`) and backend (`is_duplicate_rect` returning HTTP `409 DUPLICATE_REDACTION_REGION`) duplicate prevention on the same page (`DUPLICATE_RECT_COORD_TOLERANCE = 0.004`, `DUPLICATE_RECT_MIN_IOU = 0.92` with `max_delta <= 0.012`), displaying `"This redaction region already exists."` cleanly without duplicating across reruns while allowing intentional partial overlaps.
  - Added out-of-page coordinate bounds enforcement in `_clamp_norm_rect`, single-click **`Add Selected Region`**, **`Cancel Selection`**, **`Undo Last Manual`**, automatic stale draft clearing on page switch / upload / `Clear & Purge`, and moved numeric coordinate entry cleanly under collapsed **`Advanced Coordinate Entry`**.
- **Focused Post-Correction Verification (`17 passed` in `80.94s`, `pip check` clean + Live Chromium E2E)**:
  - Verified `test_stage6_redaction.py`, `test_stage6_frontend.py`, and `test_stage2_pii_api.py` (`17 passed`).
  - Live Chromium E2E (`1440x1100` desktop & `768x1024` tablet) verified reverse-direction drag over confidential project code (`PRJ-FALCON-9921`), duplicate rejection warning, overlapping residential address extension (`Suite 410 West Annex, Bengaluru 560001`), Undo Last Manual, page switching without stale draft carry-over, tablet alignment, `native_pdf_redaction` generation (`108.87 ms`), and PDF download inspection (`PRJ-FALCON-9921`, `Suite 410 West Annex`, and `ananya.rao@example.edu` permanently removed; `Approved Budget: USD 25,000 (Keep Unchanged)` preserved; zero metadata/XMP/attachments).

> **Project Milestone Status:** **FEATURE FROZEN — pending final regression testing (Phase 6.6) and deployment (Phase 6.7).**
> Permitted changes after freeze are strictly limited to genuine bug fixes, security corrections, final regression testing, documentation, Docker configuration, and cloud deployment compatibility fixes.

