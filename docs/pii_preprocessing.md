# DocuSafe AI — Stage 2, Phase 2.3: Data Preprocessing, Tokenization & BIO Label Alignment

**Phase Status:** Completed (**PARTIAL GO** — ready for Phase 2.4 CPU DistilBERT training; all 4 test partitions remain strictly frozen)  
**Modules Added:** [tokenization.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/tokenization.py), [alignment.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/alignment.py), [preprocess.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/preprocess.py), [test_stage2_pii_preprocess.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage2_pii_preprocess.py)  
**External Output Root:** `E:/DocuSafe_PII_Data/processed/` & `E:/DocuSafe_PII_Data/reports/`

---

## 1. Phase 2.2 Reconciliation & Pre-Processing Audits

### 1.1 Exact Raw-to-Surviving Annotation Reconciliation (`annotation_reconciliation_report.json`)

Every raw annotation across all `30,000` acquired manifest records was tracked through deterministic validation, merging, overlap resolution, and duplicate removal (`unmatched_raw_manifest_docs = 0`):

| Pipeline Stage | Documents | Total Annotations | Canonical | Unsupported | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Raw manifest (`raw/manifest.csv`) | `30,000` | `206,739` | — | — | `18k` Nemotron + `10k` Gretel + `1k` OpenPII + `1k` Maskara |
| OpenPII contiguous address merging | `30,000` | `-713` | — | — | Merges contiguous `street_address` fragments before mapping |
| Prepared pre-overlap corpus | `30,000` | `206,026` | `104,027` | `101,999` | Matches Phase 2.2 `annotation_validation_report.json` |
| Overlapping canonical resolution | — | `-212` | `-212` | `0` | `206` Gretel (mostly `PERSON+PERSON: 128`, `EMAIL+EMAIL: 28`, `ADDRESS+ADDRESS: 17`, `ADDRESS+PERSON: 12`) + `6` Maskara (`ADDRESS+PHONE/EMAIL`, `EMAIL+PHONE`) |
| Excluded unverified negatives | `-374` | `-818` | `0` | `-818` | Regex-screened or unreliable empty-annotation docs (`225` Maskara, `76` Gretel, `37` OpenPII, `36` Nemotron) |
| Exact-text duplicate drops | `-5` | `-10` | `-7` | `-3` | Removed cleanly in `deduplicate_and_partition_records` |
| **Surviving Phase 2.2 Corpus** | **`29,621`** | **`204,986`** | **`103,808`** | **`101,178`** | Exact arithmetic reconciliation verified |

### 1.2 OpenPII-1M Licensing Audit (`openpii_license_audit.json`)

- **Dataset:** `ai4privacy/pii-masking-openpii-1m` at pinned commit `ecfdc547f4a0955600cfe6ab98ba2a162207fcc0`.
- **Finding:** Hugging Face YAML metadata lists `license: other` paired explicitly with `license_name: cc-by-4.0`. No separate `LICENSE` file exists in the repository, and `README.md` explicitly designates the corpus as **CC-BY-4.0 (synthetic PII only, Copyright 2026 Ai Suisse SA)**.
- **Decision:** Retained unmodified inside frozen `test_source_heldout` (`963` docs) with attribution for local non-commercial academic evaluation.

### 1.3 Four-Category Negative & Partial-Label Supervision Design

1. **Fully Supervised Reliable Negatives (`gretel_finance` without unsupported spans):** All 9 canonical categories are supported; non-PII tokens carry `bio_label = 0 (O)`, `supervision_mask = 1`, `allowed_label_masks = 1`.
2. **Category-Restricted Negatives & Positives (`nvidia/Nemotron-PII`):** `PASSPORT` is unannotated across all Nemotron shards (`missing_categories = ["PASSPORT"]`). Verified non-entity tokens keep `bio_label = 0 (O)` and `supervision_mask = 1` with **19-bit partial-label mask `24577`** (`(1 << 0) | (1 << B-PASSPORT) | (1 << I-PASSPORT)`), eliminating false-negative penalties against unannotated passports during Phase 2.4 marginal cross-entropy while supporting standard CE on `bio_labels`.
3. **Excluded Uncertain Negatives (`374` docs):** Filtered in Phase 2.2 (`negative_supervision_audit.json`).
4. **Documents Containing Unsupported Sensitive Annotations:** Many `gretel_finance` and `nemotron_pii` documents—including zero-canonical negatives (e.g., `api_key`, `password`, `http_cookie`, `ipv4`, `date`, `url`, `company_name`)—contain unmapped spans outside the 9-class schema. All tokens overlapping `unsupported_spans` are masked (`bio_label = -100`, `supervision_mask = 0`, `allowed_label_masks = 0`) while retaining `attention_mask = 1`.

---

## 2. Tokenizer Setup & Edge-Case Verification (`tokenizer_manifest.json`)

- **Checkpoint & Revision:** `distilbert/distilbert-base-cased` pinned to revision `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`.
- **Downloaded Files Only (`649,296` bytes / `0.619 MiB`):**
  - `tokenizer.json` (`435,797` B, SHA-256 `5b3360be30cdf39081153cf9d30bfb0503c011462fc9f77f097127c83ef0f4d9`)
  - `tokenizer_config.json` (`49` B, SHA-256 `0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8`)
  - `vocab.txt` (`213,450` B, SHA-256 `eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02`)
- **Zero Weights / Zero Torch Runtime:** Executed purely using `tokenizers==0.23.3`, `pyarrow==26.0.1`, and `pandas==3.1.2`.
- **Verified Behavior:** `do_lower_case = False`, `vocab_size = 28,996`, `[CLS]=101`, `[SEP]=102`, `[PAD]=0`, `[UNK]=100`; case distinction (`"John"` vs `"john"`) preserved; accented Unicode, currency (`₹`, `$`), emails, hyphens, newlines, and emojis preserve valid Python `[start, end)` offsets.

---

## 3. Batched Tokenization, BIO Alignment & Window Ownership Results

Executed strictly on `train` (`19,943` docs) and `validation` (`3,464` docs) via streaming `pq.ParquetWriter` batches (`1,000` docs, ZSTD compression, variable-length lists without padding). Peak RSS measured on Windows: **`511.75 MiB`** (`125.39s` preprocessing runtime; `184.74s` with full `30k` raw reconciliation).

| Metric | Train (`19,943` Docs) | Validation (`3,464` Docs) |
| :--- | :---: | :---: |
| Output File & Size (`E:/DocuSafe_PII_Data/processed/`) | `train.parquet` (`28.86 MiB`) | `validation.parquet` (`4.96 MiB`) |
| Window Count (`max_length=384`, `stride=64`) | `27,169` (`6,693` multi-window docs) | `4,692` (`1,138` multi-window docs) |
| Sequence Length (min / p50 / p95 / max) | `3 / 220 / 384 / 384` | `19 / 219 / 384 / 384` |
| Canonical Spans Aligned | `70,026 / 70,026` (`0` unaligned) | `11,909 / 11,909` (`0` unaligned) |
| Multi-Subword Spans | `59,852` | `10,132` |
| Partial-Boundary Tokens / Overlap Collisions | `27` / `0` | `6` / `0` |
| Split Long Entity Spans (`> 382` tokens) | `0` | `0` |
| Entity Window-Boundary Crossings Resolved | `398` (zero orphaned `I-`) | `59` (zero orphaned `I-`) |
| Supervised Tokens (`supervision_mask = 1`) | `5,502,478` | `947,444` |
| Verified Full `O` (`mask=1`) / Partial `O` (`mask=24577`) | `2,689,589` / `2,391,676` | `468,789` / `407,431` |
| Ignored Tokens (`-100`: specials, unsupported, overlap) | `983,854` (`467,052` unsupported) | `169,484` (`81,508` unsupported) |
| Strict BIO Transition Validation Errors | **`0`** | **`0`** |
| Round-Trip Exact Document Match | `19,928 / 19,943` (`99.9248%`) | `3,462 / 3,464` (`99.9423%`) |
| Round-Trip Exact Character Span Match | `69,999 / 70,026` (`99.9614%`) | `11,903 / 11,909` (`99.9496%`) |

*(Note: Every single entity in both splits — `70,026` train and `11,909` validation — reconstructed cleanly with `B-` counts matching Phase 2.2 counts 1:1. The `27` train and `6` validation single-character deltas come exclusively from source annotations fused adjacent to an unseparated character in Gretel synthetic text that WordPiece grouped into one subword token.)*

---

## 4. Reproducibility & Verification

- **Bit-for-Bit Deterministic Parquets Verified:**
  - `train.parquet` SHA-256: `098f1e96ff060049af66a95a10ecf5d08bb94bd77402a08df6943824a40f2e5d`
  - `validation.parquet` SHA-256: `3e7eda0a1011130537d80a37cf23115be9e32612f9bf478a7057a892959ff030`
- **Preserved Frozen Phase 2.2 SHA-256s:** `frozen_test_manifest.json` (`1ad721f7...`), `validated_records.parquet` (`41117294...`), `splits.csv` (`cdf8f933...`), `raw/manifest.csv` (`3de32e97...`) verified unchanged before and after execution.
- **Re-Run Command:** `.\.venv\Scripts\python.exe -m ml.pii.preprocess`
