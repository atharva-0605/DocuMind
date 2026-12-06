# DocuSafe AI — Stage 2 Architecture Overview: Deep Learning & Sensitive Information Detection

> **Status:** Stage 2, Phase 2.1 Initialized (`PARTIAL GO` for Phase 2.2) — Design, Entity Schema, Extraction Audit, Dataset Research, and Isolated Skeleton Completed. **No DL weights downloaded; no Stage 1 code/artifacts modified.**

---

## 1. Stage 2 Objective & Relationship to Stage 1

Stage 2 develops a deep learning token classification system centered on **DistilBERT** to detect personally identifiable information (PII) and sensitive identifiers in extracted document text across all document types.

- **Independent of Stage 1 Document Classification:** Sensitive entity detection operates cleanly on **any** extracted document text — including documents routed to `Unknown` by Stage 1 (`v2` or `v3`), low-confidence documents, and unsupported formats that pass basic extraction. Stage 1 classification is **never** a prerequisite for privacy protection.
- **Preserves Stage 1 Unchanged:** Stage 1 (`ml/`, `models/v2/`, `models/v3/`, `backend/`) remains frozen and untouched during Phase 2.1.
- **No False Guarantees:** Detecting and masking textual entities does not guarantee 100% anonymization or irrecoverable redaction of underlying PDF/image bytes.

---

## 2. Stage 2 Roadmap (Reconciled in [task.md](file:///c:/Users/DELL/Desktop/RAG%20Project/task.md))

- **Phase 2.1 (Current):** Project initialization, extraction audit, canonical entity schema, and dataset research.
- **Phase 2.2:** Authorized dataset acquisition, integrity verification, and isolated source/template partitioning (`E:/DocuSafe_PII_Data`).
- **Phase 2.3:** Data preprocessing, character-to-subword offset alignment, BIO conversion, and bounded sliding-window validation.
- **Phase 2.4:** Deterministic baseline + DistilBERT token classification fine-tuning.
- **Phase 2.5:** Entity-level, source-held-out, zero-PII, long-document, and OCR-noise reliability evaluation.
- **Phase 2.6:** Reversible/safe character-offset masking, hybrid validation, and manual-review policies.
- **Phase 2.7:** Independent FastAPI endpoint/service integration, end-to-end tests, and final documentation.

---

## 3. Audit of Existing Stage 1 Text Extraction & Masking Pipeline

An audit of [ml/preprocess.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/preprocess.py), [ml/preprocess_v3.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/preprocess_v3.py), [document_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py), and [classification_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/classification_service.py) establishes the following factual pipeline behaviors:

1. **Raw Native Text Extraction:** Performed via `pymupdf` (`page.get_text("text")`) page-by-page (`extract_document_text` in `ml/preprocess.py`, `_extract_from_temp_file_sync` in `backend/services/document_service.py`), checked with `_is_usable_native_text()`.
2. **OCR Generation:** Triggered on raster images (`JPG`, `PNG`, `TIFF`) or non-native PDF pages via `_prepare_image_for_ocr()` (EXIF transpose, grayscale, `1800px` cap) followed by `_run_tesseract()` (`image_to_string`, `lang="eng"`) in batch preprocessing, or `_run_tesseract_cancellable()` (`subprocess.Popen`) in runtime API execution.
3. **Normalization & Regex Masking:** Executed inside `clean_and_mask_text()` (`ml/preprocess.py` lines 185–208) **before** classification:
   - `unicodedata.normalize("NFKC", text)`, `\r\n -> \n`, `_CONTROL_CHARS_RE` removal, `_HYPHEN_BREAK_RE` de-hyphenation, `_NOISE_RUN_RE` replacement, and **6 conservative regex replacements**: `_EMAIL_RE -> [EMAIL]`, `_SSN_RE -> [SSN]`, `_PAN_RE -> [PAN]`, `_IBAN_RE -> [IBAN]`, `_CARD_RE -> [CARD]`, `_PHONE_RE -> [PHONE]`, followed by per-line whitespace collapsing (`" ".join(line.split())`).
4. **Character Offsets Destroyed:** Stage 1 discards `raw_text` immediately after `clean_and_mask_text()` returns, so exact source character `start`/`end` offsets are **not** preserved by Stage 1 today.
5. **PDF Page Boundaries & OCR Bounding Boxes:**
   - Pages are joined using `"\n\n".join(page_texts)` prior to masking, dropping explicit page index boundaries (`page_num`) and per-page character ranges.
   - `pytesseract.image_to_string()` / Tesseract `stdout` returns plain text only — word/character bounding boxes (`image_to_data` / HOCR / PDF bbox) are **not** currently extracted.
6. **Caching & Persistence:**
   - Batch preprocessing caches JSONL entries (`cleaned_text` only — not `raw_text`) in `<DATA_DIR>/processed/.extract_cache.jsonl`.
   - Runtime FastAPI stores uploaded bytes in a temporary `tempfile.mkstemp(prefix="docusafe_")` file solely during extraction, keeps extracted text only in request-scoped memory (`ExtractedDocument`), and unlinks the temp file on completion or worker exit.
7. **Logging Hygiene:** Verified across runtime logging (`_logger.info(...)`, `predict_documents`, `predict_v3`) that **zero raw document text or PII** is written to logs.

---

## 4. Proposed Privacy-Aware Stage 2 Data Flow (Design Only)

When implemented in later Stage 2 phases (without altering Stage 1 defaults or keeping unmasked text in logs/storage):
1. **Bounded Extraction into Memory:** Extract per-page raw text (`page_index`, `page_raw_text`) directly inside request memory from the bounded temporary file (`max_document_pages`, `max_extracted_text_chars`).
2. **Temporary Offset Reference:** Apply deterministic lossless normalization only where needed alongside an explicit character-offset index map, preserving unmodified/normalized character coordinate lookup in memory only.
3. **Pre-Masking Sensitive Detection:** Execute Stage 2 DistilBERT + hybrid validator directly on unmasked text (before `[EMAIL]`/`[PHONE]` regex replacement strips context!).
4. **Emit Structured Entity Spans:** Return `entity_type`, `start`, `end`, `confidence`, `page_index` (optional), and `manual_review_recommended`.
5. **On-Demand Text Masking:** Generate masked text cleanly from verified non-overlapping offsets when requested.
6. **Stage 1 Continuity:** Pass text through Stage 1's unchanged `clean_and_mask_text()` -> verified V2/V3 classifier independently.
7. **Immediate Disposal:** Clear request-scoped unmasked text buffers and remove temporary upload files deterministically.

> **Important Distinction — Text Masking vs. Visual PDF/Image Redaction:**
> Returning `[start, end]` character offsets in text **only supports safe text masking** in derived text outputs. Visual redaction of binary PDFs or raster images requires matched vector text boxes (`pymupdf` word/char quads + `page.apply_redactions()`) or OCR word coordinates (`image_to_data`) and physical pixel/stream removal; text character offsets alone must never be claimed as permanent visual redaction.

---

## 5. Model & Architecture Feasibility

| Criterion | `distilbert/distilbert-base-cased` (Recommended) | `distilbert/distilbert-base-uncased` |
| --- | --- | --- |
| **Publisher / Availability** | Hugging Face (`distilbert`, verified HTTP 200) | Hugging Face (`distilbert`, verified HTTP 200) |
| **License** | `Apache-2.0` | `Apache-2.0` |
| **Architecture & Size** | `6` layers, `dim=768`, `12` heads, `~65.8M` params | `6` layers, `dim=768`, `12` heads, `~67.0M` params |
| **Vocabulary / Max Context** | `28,996` tokens (Cased WordPiece), `512` max tokens | `30,522` tokens (Uncased WordPiece), `512` max tokens |
| **Model Download Size** | `251.07 MiB` (`model.safetensors`), `0.42 MiB` tokenizer | `255.54 MiB` (`model.safetensors`), `0.44 MiB` tokenizer |
| **PII Suitability** | **Superior:** preserves capitalization cues (`John Smith`, `123 Oak St`, passport/alphanumeric `AB123456` codes) critical for `PERSON`, `ADDRESS`, `ID_NUMBER`, and `PASSPORT`. | Lowercasing erases Proper-Noun vs common-noun signals (`Mark`/`mark`, `Visa`/`visa`, `Street`/`street`), increasing false positives on ordinary business words. |

---

## 6. Long-Document Chunking, Hybrid Rules & Hardware Strategy

- **Long Documents (`> 512` tokens):** Use sliding token windows (`max_seq_length = 384`, `stride = 64` overlap, reserving `[CLS]`/`[SEP]`), Hugging Face fast-tokenizer `return_offsets_mapping=True`, attention masks excluding special/pad tokens, deterministic merging of cross-boundary partial entities sharing class + overlapping offsets, and higher-context-margin resolution for overlapping window predictions (avoiding raw truncation). Preserve page breaks across chunking and cap maximum processed text identically (`<= 100,000` chars).
- **Hybrid Detection Plan:** Compare pure regex/checksum baseline (`EMAIL`, `PHONE`, Luhn `CREDIT_CARD`, IBAN/PAN rules) vs. fine-tuned DistilBERT vs. **Hybrid** (DistilBERT contextual predictor + optional deterministic validator confidence boosting/review flags — documenting clearly that regex/checksum matches are neither proof of identity nor context-safe on invoice IDs).
- **Hardware & Training Plan (`i5-7200U`, `11.48 GB` RAM, CPU-only Windows, Py 3.12):**
  - *Inference on CPU:* ~`25–45 ms` per 384-token window (~`250 MiB` FP32 / ~`130 MiB` dynamic INT8), `< 500 MiB` total RAM — **fully feasible locally**.
  - *Fine-Tuning on Local CPU:* Fine-tuning all 6 layers on >20k sequences at `batch=4–8` on a 2-core i5-7200U takes several hours per epoch. **Recommended Workflow:** Use authorized synthetic/open datasets (`Nemotron-PII`, `Gretel Finance`) in an optional free GPU notebook (e.g., Kaggle/Colab T4 — `< 25` min/run, **strictly zero private docs**) OR run small curated subsets locally (`batch=4`, grad accum `4`, dynamic padding, `max_len=256–384`, optional lower-layer freeze `0–1`, early stopping).
- **Stage 2 Remaining Limitations:** Synthetic training bias vs messy scanned OCR invoices/receipts; context ambiguity between business contact blocks (`company address`, `billing phone`) and private PII; lack of native Indian PII (`AADHAAR`/`PAN`/`UPI_ID`) in global corpora; and bounded false-negative risk on noisy inputs.
