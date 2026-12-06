# DocuSafe AI — Stage 2 PII Training Data Contract (Phase 2.3)

**Contract Version:** `2.3.0`  
**Schema Version:** `2.1.0` (`ml/pii/schema.py`)  
**Mapping Spec Version:** `2.2.0` (`ml/pii/source_mappings.py`)  
**Tokenizer Pinned:** `distilbert/distilbert-base-cased` (revision `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, `do_lower_case=False`)  
**Storage Root (`PII_DATA_DIR`):** `E:/DocuSafe_PII_Data/processed/`  

---

## 1. Purpose & Partition Isolation

This contract defines the exact Parquet schema, tokenization format, BIO label encoding, partial-label bitmasks, single-window ownership guarantees, and dynamic-collation rules consumed by Phase 2.4 PyTorch / DistilBERT fine-tuning and future Stage 2 modules.

1. **Strict Split Isolation:** Only `train` (`19,943` documents -> `27,169` windows) and `validation` (`3,464` documents -> `4,692` windows) are materialized under `E:/DocuSafe_PII_Data/processed/`.
2. **Frozen Evaluation Preservation:** `test_in_domain`, `test_template_heldout`, `test_source_heldout`, and `test_indian_stress` (tracked by `E:/DocuSafe_PII_Data/reports/frozen_test_manifest.json`, SHA-256 `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`) were NOT tokenized or inspected during Phase 2.3 (`0` train/val overlap). Phase 2.5+ must evaluate via the clean reusable helper `tokenize_records_for_eval(...)` in [tokenization.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/tokenization.py).
3. **No Raw Stage 1 Regex Masking:** Stage 1 `clean_and_mask_text()` MUST NEVER be called before Stage 2 tokenization; raw Unicode text is tokenized directly so `[start, end)` character offsets match canonical annotations 1:1.

---

## 2. Parquet Window Schema (`train.parquet`, `validation.parquet`)

Stored in ZSTD-compressed Apache Parquet files using variable-length unpadded lists (`max_length <= 384`). Phase 2.4 DataLoaders should dynamically pad batches to batch-maximum sequence length (`[PAD]` = `0`, `attention_mask` = `0`, `bio_labels` = `-100`, `supervision_mask` = `0`, `allowed_label_masks` = `0`).

| Column | Arrow Type | Description / Range |
| :--- | :--- | :--- |
| `window_id` | `string` | Unique window key `{document_id}::w{window_index:03d}` |
| `document_id` | `string` | Document identifier matching `interim/validated_records.parquet` |
| `split` | `string` | `"train"` or `"validation"` |
| `source_key` | `string` | `"nemotron_pii"` or `"gretel_finance"` |
| `source_doc_id` | `string` | Upstream record identifier |
| `document_type`, `domain`, `locale`, `origin_type` | `string` | Document provenance metadata |
| `is_negative` | `bool` | `True` iff zero verified canonical entities exist in the document |
| `negative_supervision_type` | `string` | `"none"`, `"fully_supervised"`, `"fully_supervised_with_masked_unsupported"`, `"category_restricted"` |
| `suitable_for_full_training` | `bool` | `True` (`nemotron_pii` and `gretel_finance`) |
| `window_index`, `num_windows` | `int32` | Zero-based window index and total windows for `document_id` |
| `sequence_length`, `content_token_count`, `supervised_token_count` | `int32` | `sequence_length = content_token_count + 2 <= 384` |
| `content_start_token`, `content_end_token` | `int32` | Inclusive-exclusive range `[start, end)` in document WordPiece token list |
| `char_start`, `char_end` | `int32` | Character slice covered by window content tokens |
| `missing_categories` | `list<string>` | Canonical classes unannotated in source (`["PASSPORT"]` for `nemotron_pii`, `[]` for `gretel_finance`) |
| `input_ids` | `list<int32>` | DistilBERT cased token IDs (`[CLS]=101`, `...`, `[SEP]=102`), length `<= 384` |
| `attention_mask` | `list<int32>` | Always `1` across all real tokens (including `[CLS]`, `[SEP]`, overlap context tokens, and unsupported spans) |
| `special_tokens_mask` | `list<int32>` | `1` for `[CLS]` / `[SEP]`, `0` for real content WordPieces |
| `bio_labels` | `list<int32>` | `0..18` for supervised tokens; `-100` for `[CLS]`, `[SEP]`, unsupported spans, and non-owner duplicate overlap tokens |
| `supervision_mask` | `list<int32>` | Strictly separated from `attention_mask`: `1` iff `bio_labels[i] != -100`, `0` otherwise |
| `allowed_label_masks` | `list<int32>` | 19-bit integer bitmask encoding permitted BIO label IDs (`0` = ignored) |
| `token_char_starts`, `token_char_ends` | `list<int32>` | Half-open `[start, end)` Python string character offsets (`(0, 0)` for `[CLS]`/`[SEP]`) |
| `doc_token_indices` | `list<int32>` | Global document token index `0..N-1` (`-1` for `[CLS]`/`[SEP]`) |

---

## 3. Canonical BIO ID & 19-Bit Partial-Label Bitmask Specification

### 3.1 Label ID Table (`BIO_LABELS`)

- `0`: `O`
- `1`: `B-PERSON`, `2`: `I-PERSON`
- `3`: `B-EMAIL`, `4`: `I-EMAIL`
- `5`: `B-PHONE`, `6`: `I-PHONE`
- `7`: `B-ADDRESS`, `8`: `I-ADDRESS`
- `9`: `B-DOB`, `10`: `I-DOB`
- `11`: `B-ID_NUMBER`, `12`: `I-ID_NUMBER`
- `13`: `B-PASSPORT`, `14`: `I-PASSPORT`
- `15`: `B-BANK_ACCOUNT`, `16`: `I-BANK_ACCOUNT`
- `17`: `B-CREDIT_CARD`, `18`: `I-CREDIT_CARD`
- `-100`: `IGNORE_LABEL_ID` (unsupervised / ignored in loss & metric denominators)

### 3.2 `allowed_label_masks` Semantics

Bit `i` (`(mask >> i) & 1`) is `1` iff BIO label ID `i` (`ID_TO_LABEL[i]`) is permitted for that token:

1. **Ignored Tokens (`mask = 0`, `supervision_mask = 0`, `bio_labels = -100`):** `[CLS]`, `[SEP]`, unsupported spans (`date`, `company`, `api_key`, `password`, `url`, etc. in BOTH positive and negative documents), and overlap tokens owned by a neighboring window.
2. **Exact Verified Entity Tokens (`mask = 1 << bio_label`, `supervision_mask = 1`):** Single bit set matching the verified `B-X` or `I-X` tag.
3. **Fully Supervised Background `O` (`mask = 1`, `supervision_mask = 1`):** `gretel_finance` (`missing_categories = []`). Only bit `0` (`O`) is permitted.
4. **Category-Restricted Background `O` (`mask = 24577`, `supervision_mask = 1`):** `nemotron_pii` (`missing_categories = ["PASSPORT"]`). Bits `{0 (O), 13 (B-PASSPORT), 14 (I-PASSPORT)}` are set (`1 | 8192 | 16384 = 24577`). Phase 2.4 may train standard cross-entropy using `bio_labels` (`0..18` / `-100`) as a baseline AND/OR marginal partial-label cross-entropy (`-log sum_{c in mask} softmax(logits)_c`) so unannotated `PASSPORT` spans in Nemotron are not falsely penalized as negative `O`.

---

## 4. Sliding-Window Ownership Guarantee

For `max_length = 384`, `usable_content_length = 382`, `stride = 64` (`step = 318`):

- Every canonical entity span belongs to **exactly one** window (maximizing minimum distance to `[CLS]` and `[SEP]`).
- Every non-entity token belongs to **exactly one** window (closest window content midpoint).
- All windows retain `attention_mask = 1` over full context tokens while non-owner duplicate positions carry `bio_labels = -100`, `supervision_mask = 0`, and `allowed_label_masks = 0`.
- Phase 2.4/2.5 window-level and document-level inference must aggregate predictions across supervised/owned positions without double-counting overlap tokens.

---

## 5. Subsets (`training_subset_manifest.json`)

Deterministic coverage-aware nested splits referenced by `document_id`:
- **`smoke`**: `300` train docs (`418` windows), `60` validation docs (`88` windows) — fast CPU sanity check covering all 9 canonical entities (incl. rare `PASSPORT` & `CREDIT_CARD`), both sources, all negative types, and multi-window documents.
- **`representative`**: `5,000` train docs (`6,797` windows), `900` validation docs (`1,240` windows) — CPU-feasible baseline comparison subset.
- **`full`**: `19,943` train docs (`27,169` windows), `3,464` validation docs (`4,692` windows).
