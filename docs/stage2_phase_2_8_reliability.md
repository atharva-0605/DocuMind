# DocuSafe AI — Stage 2, Phase 2.8: Real-World Document Reliability Fix (`PARTIAL GO`)

## 1. Root Causes Identified
Post-closure evaluation on a real multi-column fee receipt PDF (`fee receipt te (1).pdf`, verified strictly transiently with zero raw PII retained in code, logs, or docs) revealed three root causes behind missed personal fields and false-positive `PERSON` detections:

1. **Scrambled PDF Stream Order & Font Glyph Typos:** PyMuPDF's default `page.get_text("text")` extracted PDF drawing objects in raw internal stream order rather than visual top-to-bottom, left-to-right reading order (detaching left/right table column labels from their values and placing headers near the middle). In addition, broken PDF font glyph mappings rendered `"From"` with minor spelling distortion (`"Frcm"`). Plain `get_text("text", sort=True)` still padded excessive spaces and merged adjacent left/right column fields on shared rows.
2. **Missing Contextual Field-Value Rules:** DistilBERT (`distilbert-base-cased`) without layout/field cues failed to extract full multi-word student names, `Student-ID` codes, and lowercase operator usernames (`Name Of User`) when stream order or casing deviated from synthetic training distributions.
3. **Fee / Scheme / Institutional False Positives & Review Signaling:** Three non-person terms inside fee descriptions, scholarship scheme labels (`Scheme-...`), and institutional headers (`... COLLEGE OF ENGINEERING`) fired false-positive `PERSON` predictions with confidence above `0.70`, causing `review_required=false` despite missed entities.

---

## 2. Implemented Fixes (Zero Model Retraining)

1. **PyMuPDF Layout-Aware Native Extraction ([`backend/services/document_service.py`](../backend/services/document_service.py)):**
   - Added `_extract_pdf_page_layout_text(page, fallback_raw)` using `page.get_text("words")` clustered by visual baseline row (`±4.5 pt`) and split cleanly across horizontal column gutters (`>12.0 pt`) with `" | "` separators, keeping exact character offsets relative to Stage 2 `raw_text` and avoiding unnecessary OCR when native text is usable.
   - Emits `"pdf_stream_reading_order_repaired"` quality flags when PDF internal stream order jumps backwards vertically.
   - Preserves Stage 1 `cleaned_text` extraction untouched so existing Stage 1 behavior remains identical.
2. **Document-Aware Contextual Rules ([`ml/pii/contextual.py`](../ml/pii/contextual.py), [`ml/pii/hybrid.py`](../ml/pii/hybrid.py)):**
   - Preserved frozen `HybridPIIConfig()` (`hybrid_default`, evaluated at `81.25%` combined micro-F1 in Phase 2.5) completely unchanged.
   - Added separate opt-in profile `HybridPIIConfig.document_aware()` / `DOCUMENT_AWARE_PII_CONFIG` (`detection_mode="hybrid_document_aware"`, default in API routes):
     - Bounded **`PERSON` field rules** (`Student Name`, `Name of Student`, `Received From/Form` + common OCR/glyph variants, `Applicant Name`, `Employee Name`, `Customer Name`, `Name of User`, `Operator Name`) stopping at `|` gutters and unrelated field labels (`Student-ID`, `Course`, `Date`, `Amount`, `Total`, etc.).
     - Bounded **`ID_NUMBER` field rules** (`Student-ID`, `Student ID`, `Enrollment Number`, `Registration Number`, `Roll Number`, `Employee ID`) rejecting dates and academic years (`2024-25`).
3. **Conservative False-Positive Suppression & Review Safety ([`ml/pii/contextual.py`](../ml/pii/contextual.py), [`ml/pii/masking.py`](../ml/pii/masking.py), [`backend/services/pii_service.py`](../backend/services/pii_service.py)):**
   - Suppresses `PERSON` false positives tied unambiguously to government/scholarship schemes, academic fee-table rows (`/<yy>-<yy>` + currency amount), fee/receipt nouns, or institutional/bank headers when no personal field cue is present, while **retaining ambiguous cases and flagging `review_required=True`**.
   - Surfaces explicit `review_reasons` (`pdf_stream_reading_order_repaired`, `ocr_extraction_used`, `unresolved_sensitive_field_label`, `contextual_neural_conflict`, `ambiguous_person_near_fee_context_retained`, `unknown_document_classification`, `uncertain_or_low_confidence_detections`) and always sets `manual_review_recommended=True` on unified `/api/v1/documents/process` responses.

---

## 3. Anonymized Before vs. After Results (Actual Fee Receipt via `/api/v1/documents/process`)

| Metric | Before (`hybrid_default` on unsorted stream) | After (`hybrid_document_aware` on layout-reconstructed `raw_text`) |
| --- | --- | --- |
| Extraction Method | `native_pdf` (scrambled order) | `native_pdf` (`pdf_stream_reading_order_repaired`) |
| Stage 1 Classification | `Unknown` (candidate `Form`) | `Unknown` (candidate `Form`, preserved per policy) |
| Student Full Name | Missed | **Detected & masked (`[PERSON]`, `contextual_person_field`)** |
| Student ID | Missed | **Detected & masked (`[ID_NUMBER]`, `contextual_id_field`)** |
| Payment Operator Name | Missed | **Detected & masked (`[PERSON]`, `contextual_person_field`)** |
| False Positive Fee/Scheme `PERSON`s | `3` | **`0`** (`Total Fees`, `Scheme-...`, fee rows, amounts & dates preserved readable) |
| Review Signaling | `review_required=false` despite misses | `review_required=true`, `manual_review_recommended=true`, explicit `review_reasons` |
| End-to-End API Time | — | `942.87 ms` (Stage 1 + Stage 2 CPU `hybrid_document_aware`) |

> **Benchmark Separation Note:** The previously reported `81.25%` combined micro-F1 belongs exclusively to the frozen Phase 2.5 `hybrid_default` configuration evaluated on `6,214` test documents. Results in Phase 2.8 represent targeted functional verification of the new `hybrid_document_aware` profile on real-world and fictional layouts.

---

## 4. Fictional Fixture Coverage & Classification Posture
- Added `3` multi-scenario test functions (covering a scrambled 2-column receipt PDF, `5` educational/employment/billing field-label layouts with Indian `PAN`/`UPI_ID`, academic fee/institution/scheme negatives, ambiguous context retention, unresolved-label detection, and neural/contextual conflicts) in [`tests/test_stage2_pii_reliability_fixes.py`](../tests/test_stage2_pii_reliability_fixes.py).
- **Stage 1 Classification Limitation Deferred to Stage 3:** Stage 1 V2 was intentionally neither retrained nor patched with hardcoded receipt rules; complex institutional fee receipts with domain vocabulary shift continue returning `Unknown` (`candidate: Form`) until Stage 3 semantic document validation/classification fallback.
- `production_approved` remains `false`.
