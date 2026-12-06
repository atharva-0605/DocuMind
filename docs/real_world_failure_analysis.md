# DocuSafe AI — Phase 1.7.1: Real-World Failure Analysis & Diagnostic Report

> **Scope & Preservation Notice:** Phase 1.7.1 is a read-only research and diagnostic phase. Version 1 (`models/`, `v1_pipe sha256[:16]=f3ea2465833ffbdc`) and Version 2 (`models/v2/`, `v2_pipe sha256[:16]=58b0377658957637`) artifacts, `E:/DocuSafe_Data_V2` partitions, thresholds, and the FastAPI codebase remain completely unmodified.

---

## 1. Observed Real-World Failure Case (College Fee Receipt)

During live testing of the Phase 1.6 FastAPI `/api/v1/classify` endpoint, an actual **genuine college fee receipt** (1-page native digital PDF) was misrouted to `Unknown` despite `Receipt` being a supported canonical class. Based strictly on the user-supplied diagnostic payload (the original document was not inspected or persisted locally):

| Field | Observed Value |
|---|---|
| **Expected Label** | `Receipt` |
| **Actual `predicted_label`** | `Unknown` |
| **`candidate_known_class`** | `Form` |
| **`confidence` (Temp-Scaled `T=0.1202`)** | `0.750615` |
| **`probability_margin`** | `0.590330` |
| **`centroid_similarity`** | `0.121230` |
| **`max_train_similarity`** | `0.076791` |
| **`accepted`** | `false` |
| **`rejection_reasons`** | `["low_confidence_and_low_training_similarity"]` |
| **`manual_review_recommended`** | `true` |
| **`extraction_method` / `page_count`** | `native_pdf` / `1` |
| **`processing_time_ms` / `model_version`** | `210.94 ms` / `v2` |

### Why V2 Rejected It
Under the frozen Version 2 consensus policy (`max_prob_threshold=0.70`, `soft_prob_threshold=0.95`, `min_max_train_similarity=0.12`):
- Confidence passed the hard floor (`0.750615 >= 0.70`), and margin passed (`0.590330 >= 0.05`).
- However, `0.750615 < 0.95` **and** `max_train_similarity = 0.076791 < 0.12`, triggering **`low_confidence_and_low_training_similarity`** and forcing `Unknown` + `manual_review_recommended=true`.
- Even without Unknown rejection, the closed-set argmax winner (`candidate_known_class`) was **`Form`**, not **`Receipt`**.

---

## 2. Confirmed vs. Suspected Root Causes

### Confirmed Root Causes (Verified Against Training Corpus & V2 Model Diagnostics)
1. **Severe Receipt Training Coverage & Length Skew:**
   - The `train` partition (`123` `Receipt` docs) contains only **`14` genuine receipts** (`Voxel51/consolidated_receipt_dataset`, CORD v1 Indonesian/English cafe & retail POS slips, median length **`20` words**, range `3–64`, `100%` `ocr_image`).
   - The remaining `109` training receipts are synthetic (`75` `albertobarnabo/synthetic-receipts-ocr` US retail slips, median `41` words, `ocr_image`; `34` `AyoubChLin/Company-document-dataset-v2` B2B PDFs, median `126` words).
   - **Zero** educational fee receipts, hospital/medical receipts, utility payment acknowledgements, or South Asian / institutional A4 voucher receipts exist anywhere in the corpus.
2. **Institutional & Tabular Vocabulary Overlap with `Form`:**
   - Top positive Logistic Regression TF-IDF weights for `Receipt` (`receipt`, `subtotal`, `subtotal tax`, `000`, `tax total`, `cash`, `total`, `99`, `tel`, `loyalty pts`, `debit`) are overwhelmingly **retail POS & VAT/tax terms**.
   - Meanwhile, `Form` (`142` training docs: `44` OPM PDFs median `1,570` words, `94` NIST tax forms median `636` words, `4` CommonForms) learns institutional, administrative, identification, line-item/box, and student/applicant field words (`enter`, `line`, `instructions`, `if`, `name`, `form`, `schedule`, `personnel`).
   - A 1-page formal institutional A4 PDF fee receipt containing student/course metadata, voucher info, itemized tuition/development fee tables, transaction IDs, and stamp blocks therefore scores lexically closer to `Form` (`0.7506`) while matching no retail receipt training sample closely (`max_train_similarity = 0.0768`).
3. **Weak Cross-Source Generalization of Word-Only Bag-of-N-Grams:**
   - Across 3 training source-held-out experiments (`ml/improve_v2.py`), V2 (`A_word_C1.0`) achieved **`61.15%` mean accuracy** (`Holdout_1`: `63.49%` / F1 `0.5808`; `Holdout_2`: `46.48%` / F1 `0.4531`; `Holdout_3`: `73.47%` / F1 `0.5107`), demonstrating sensitivity to unseen document generators and organizations.
   - Word unigrams/bigrams capture surface source phrases rather than document intent ("payment acknowledged as received" vs. "structured fields to fill").

### Suspected / Contributing Causes (Consistent with Diagnostic Evidence)
1. **PDF Text-Layer Extraction Noise:** The user noted minor recognition/extraction errors in the uploaded `native_pdf` text layer (e.g., corrupted character encodings or table column interleaving inside PDF streams), which bypass `_run_tesseract` whenever `_is_usable_native_text()` (`>= 25` alnum chars and `>= 70%` printable) passes, degrading exact TF-IDF word matching without character-level tolerance.
2. **Zero Currency / Educational-Transaction Normalization:** Terms such as *tuition fee*, *development fee*, *fees received*, *outstanding balance*, *voucher*, and *UTR/transaction reference* appear rarely or exclusively in `Form`/`Unknown` rather than `Receipt`.

---

## 3. Audit of Existing `E:/DocuSafe_Data_V2` Dataset Coverage (`1,326` Eligible Docs)

| Class | Source | Origin | Verified Subtypes & Region | Formats / Extraction | Words (Min/Med/Max) | Partitions (`tr / vg / vs / tg / ts / uv / ut`) |
|---|---|---|---|---|---:|---|
| **Invoice** (245) | `katanaml-org/invoices-donut-data-v1` | Synthetic (100) | Synthetic Python invoices (English) | JPG / `ocr_image` | 79 / 142 / 220 | `60 / 0 / 20 / 0 / 20` |
| **Invoice** | `drew-ipp/invoice-extraction-benchmark` | Synthetic (95) | Synthetic degraded commercial (`54` groups) | JPG,PNG,PDF / `55 ocr, 40 pdf` | 41 / 108 / 1526 | `0 / 0 / 0 / 0 / 95` |
| **Invoice** | `AyoubChLin/Company-document-dataset-v2` | Synthetic (50) | B2B invoices (USA/UK templates) | PDF / `native_pdf` | 103 / 144 / 474 | `34 / 0 / 8 / 0 / 8` |
| **Receipt** (218) | `Voxel51/consolidated_receipt_dataset` | Genuine (68) | Indonesian/English retail & cafe POS | JPG / `ocr_image` | 3 / 20 / 64 | `14 / 27 / 0 / 27 / 0` |
| **Receipt** | `albertobarnabo/synthetic-receipts-ocr` | Synthetic (100) | US grocery/retail slips | JPG / `ocr_image` | 7 / 41 / 93 | `75 / 0 / 25 / 0 / 0` |
| **Receipt** | `AyoubChLin/Company-document-dataset-v2` | Synthetic (50) | B2B receipts (USA/UK templates) | PDF / `native_pdf` | 101 / 126 / 290 | `34 / 0 / 8 / 0 / 8` |
| **Resume** (253) | `sukhrobnurali/resume-parsing-vision` | Synthetic (230) | Tech resumes (3 base templates, EN) | JPG / `ocr_image` | 12 / 338 / 508 | `172 / 0 / 28 / 0 / 30` |
| **Resume** | `LithiVR/Resumes` | Placeholder (16) | Software dev template PDFs (EN) | PDF / `native_pdf` | 208 / 293 / 432 | `16 / 0 / 0 / 0 / 0` |
| **Resume** | `Careerflow/ResumeBench` | Genuine (7) | Real anonymized CVs (EN; eval-only) | PDF / `native_pdf` | 381 / 797 / 2149 | `0 / 0 / 0 / 7 / 0` |
| **Letter** (245) | SEC EDGAR Staff Comments (`UPLOAD`) | Genuine (190) | US corporate filing staff letters (EN) | PDF / `native_pdf` | 81 / 222 / 3539 | `153 / 19 / 0 / 18 / 0` |
| **Letter** | Federal Reserve `SR Letters` | Genuine (55) | US banking supervision letters (EN) | PDF / `native_pdf` | 284 / 1238 / 7722 | `18 / 18 / 0 / 19 / 0` |
| **Form** (229) | U.S. OPM Standard/Optional Forms | Genuine (62) | Blank US federal HR forms (EN) | PDF / `61 pdf, 1 ocr` | 93 / 1570 / 13376 | `44 / 8 / 0 / 10 / 0` |
| **Form** | `hyturing/US_tax_forms_donut` (NIST SD2) | Synthetic (119) | NIST-filled US 1040 tax forms (EN) | JPG / `ocr_image` | 391 / 636 / 1151 | `94 / 0 / 0 / 25 / 0` |
| **Form** | `jbarrow/CommonForms` | Genuine (48) | Real web forms (multi-org, EN) | JPG / `ocr_image` | 15 / 257 / 915 | `4 / 23 / 0 / 21 / 0` |
| **Unknown** (136) | `docling-project/DocLayNet-v1.2` | Genuine (136) | Scientific (61), Financial (39), Patents (17), Manuals (7), Tenders (6), Laws (6) | PDF/JPG / `67 pdf, 69 ocr` | 13 / 474 / 1182 | `0 / 0 / 0 / 0 / 0 / 51 / 85` |

### Missing Real-World Subtypes Verified Absent
- **Educational fee receipts, hospital/medical payment receipts, utility bills/invoices, commercial tax invoices (genuine), real academic/non-tech resumes, private-sector correspondence letters, and bank statements / certificates / transcripts / contracts** are completely absent from the current `1,326`-document dataset.
- **Shortcut-dominating sources:** `sukhrobnurali/resume-parsing-vision` (`172/188` training Resumes), `SEC EDGAR UPLOAD` (`153/171` training Letters), `hyturing` NIST 1040 (`94/142` training Forms), and `AyoubChLin` paired `invoice`/`receipt` generators create strong single-source / template shortcuts.

---

## 4. Document-Level Classification Boundaries (5 Known Classes + `Unknown`)

Classification must reflect the document's **primary communicative and transactional purpose**, never isolated keywords:
- **`Receipt`:** Primarily acknowledges that payment has already been received (POS slips, fee receipts showing *Net Fees Received* / *Amount Paid*, hospital payment receipts, transaction confirmations, paid utility payment receipts).
- **`Invoice`:** Primarily requests payment or itemizes a billed obligation prior to/for settlement (commercial tax invoices, service/utility bills showing *Amount Due* / *Pay By*, fee demand challans/notices requesting unpaid fees).
- **`Resume`:** Primarily presents an individual's education, skills, projects, and employment qualifications.
- **`Letter`:** Primarily communicates formal or institutional written correspondence between parties (salutation/addressee, narrative body, sign-off).
- **`Form`:** Primarily structures blank or filled fields/checkboxes to collect or record administrative/application data.
- **`Unknown`:** Primary purpose falls outside the five classes or cannot be determined reliably.

### Ambiguous Edge-Case Policy
- **Paid invoice stamped "PAID" vs. Receipt:** If issued purely as a post-payment receipt/voucher confirming settled payment -> `Receipt`; if formatted primarily as an itemized vendor invoice requesting/recording billed line items -> treat as `Invoice` (document clearly as borderline unless stamped receipt voucher).
- **Fee demand notice vs. Fee receipt:** Demand notice / challan requesting future payment -> `Invoice`; fee receipt confirming *Received / Transaction Ref / Paid* -> `Receipt`.
- **Application form with fee section:** Primary purpose is data collection/enrollment -> `Form` (never label `Receipt` solely due to a fee table).
- **Blank receipt templates / empty forms:** Blank structural templates without genuine transaction acknowledgment -> `Form` (if fillable form) or `Unknown` (if unusable template).
- **Bank statements, certificates, academic transcripts, IDs, financial/scientific reports, contracts:** Strictly **`Unknown`** (never force into `Form`, `Invoice`, or `Letter`).

---

## 5. Proposed Future Feature Improvements (For Phase 1.7.3 — Do Not Implement Yet)

1. **Dual Word + Tuned Character N-grams (`char_wb` `3–5`, capped `max_features` / lower weight):** Improves resilience to PDF text-layer/OCR glitches when paired with broader genuine training diversity (Note: Phase 1.5.1 showed `char_wb` degraded genuine validation on V1 data when genuine `Receipt`/`Form` support was narrow; re-test only after Phase 1.7.2 dataset expansion!).
2. **Document Heading & Positional Features:** Separate TF-IDF weighting or structural flags for top-20% lines / uppercase heading lines (e.g., `"FEE RECEIPT"`, `"TAX INVOICE"`, `"APPLICATION FORM"`) where document purpose is declared cleanly.
3. **General Transaction / Layout Signals (Zero Hardcoding):** RegEx-normalized pattern tokens or ratios applicable across all domains (currency amount density, date-token presence, settled-payment vs. amount-due phrase ratios, numeric-to-alpha ratio, OCR line density / average line length) computed identically in `ml` training and `backend` inference.
4. **Adaptive PDF Text-Layer Corruption Fallback:** Detect garbled/cid/excessive-whitespace PDF native text (beyond printable ASCII ratio) and selectively fall back to Tesseract OCR per page so corrupted embedded PDF fonts do not poison TF-IDF tokens.
5. **Shortcut-Learning Warnings:** Avoid source-specific agency words, raw form numbers (`1040`), or regional currency codes alone as hard rules; inspect top-weight coefficients on source-held-out splits before accepting new features in Phase 1.7.3.

---

## 6. Phase 1.6 API Hardening Audit (Code Inspection — Phase 1.7.4 Backlog)

Inspection of [document_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py), [classification.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/classification.py), and Starlette `1.10.0` `MultiPartParser` confirmed two concrete hardening gaps:

### A. OCR Timeout & Bounded Concurrency (`backend/services/document_service.py`)
- **Confirmed Issue 1 (Orphaned worker thread & premature semaphore release):** `stream_and_extract_upload()` runs `_extract_from_temp_file_sync()` inside `asyncio.wait_for(asyncio.to_thread(...), timeout=...)` and calls `ocr_semaphore.release()` in the `finally:` block. When `asyncio.wait_for` times out, Python cannot terminate the underlying synchronous thread; `ocr_semaphore` is released **while the background PyMuPDF/Pillow/OCR thread is still running**, allowing repeated timeouts to stack concurrent CPU/RAM load beyond `max_concurrent_ocr=1`.
- **Confirmed Issue 2 (Temp-file cleanup race):** Outer `finally:` attempts `tmp_path.unlink()` immediately after timeout while the orphaned thread may still hold the file handle.
- **Verified Positive:** `_run_tesseract()` passes `timeout=timeout_sec` to `pytesseract.image_to_string()`, which invokes `subprocess.Popen` and terminates the `tesseract` child process on timeout, though PDF page rasterization (`get_pixmap`) has no intra-step cancellation.
- **Phase 1.7.4 Fix:** Pass a `threading.Event` cancel flag checked at page boundaries, tie semaphore release to actual worker completion (or execute extraction inside a dedicated cancellable subprocess worker that can be terminated cleanly on timeout), and defer temp-file unlink until worker exit.

### B. Pre-Endpoint Request-Size & Multipart Spooling Enforcement
- **Confirmed Issue 3 (Pre-endpoint Starlette multipart buffering):** FastAPI resolves `file: UploadFile = File(...)` / `files: list[UploadFile] = File(...)` by invoking `await request.form()` (`Starlette MultiPartParser(max_files=1000, max_fields=1000, max_part_size=1048576)`) **before** `classify_single` or `stream_and_extract_upload()` begins. A large payload (including chunked requests without `Content-Length`) or a >5-file flood is parsed and spooled into `%TEMP%` before endpoint chunk limits or `max_batch_files=5` are checked.
- **Phase 1.7.4 Fix:** Add an early ASGI `http` body-size gate wrapping `receive()` to abort streaming bodies exceeding `max_batch_size_bytes + multipart_overhead` (even when `Content-Length` is omitted) with HTTP `413` before `request.form()`, and enforce explicit `max_files` on multipart form parsing.
