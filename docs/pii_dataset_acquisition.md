# DocuSafe AI — Stage 2, Phase 2.2: Dataset Acquisition, Integrity & Organization Report

> **Phase 2.2 Outcome:** **`PARTIAL GO`** (Authorized Dataset Acquired, Validated, Deduplicated & Partition-Locked Under `E:/DocuSafe_PII_Data`; `PASSPORT` `476/80` train/val count and synthetic-only provenance documented honestly; ready for bounded Phase 2.3 preprocessing/alignment).
> **Frozen Test Manifest SHA-256:** `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad` ([reports/frozen_test_manifest.json](file:///E:/DocuSafe_PII_Data/reports/frozen_test_manifest.json)).

---

## 1. Acquired Sources, Revisions & Licensing

| Source Key | Dataset & Official URL | Revision SHA | License & Provenance | Raw Downloaded | Acquired Docs | Eligible Docs | Partition Usage |
|---|---|---|---|---:|---:|---:|---|
| `nemotron_pii` | [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) | `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed` | `CC-BY-4.0`; synthetic persona-grounded US + Intl docs (`en`) | `293.07 MiB` | `18,000` | `17,964` | `train`, `validation`, `test_in_domain`, `test_template_heldout` |
| `gretel_finance` | [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) (`English` shards) | `7b844d16738527a04264f50214cb426a4cea0897` | `Apache-2.0`; synthetic 100-format EN financial docs | `25.86 MiB` | `10,000` | `9,919` | `train`, `validation`, `test_in_domain`, `test_template_heldout` |
| `openpii_1m` | [`ai4privacy/pii-masking-openpii-1m`](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) (`validation` EN slice) | `ecfdc547f4a0955600cfe6ab98ba2a162207fcc0` | `CC-BY-4.0` (card README; YAML `other`); synthetic general PII | `~2.29 MiB` streamed | `1,000` | `963` | **`test_source_heldout` only** (unseen publisher) |
| `maskara_indian` | [`somukandula/maskara-indian-pii-200k`](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k) (`template_disjoint_eval`) | `0146bc560e657a52a17113b9fb227498b751901a` | `MIT`; synthetic (`generator: maskara-v2`, `en-IN`/`en-US`) | `2.16 MiB` | `1,000` | `775` | **`test_indian_stress` only** (`real_world_eval` excluded) |
| **Total** | **4 Verified Synthetic Public Sources** | Pinned SHAs | **All Permissive Academic / Open Terms** | **`323.38 MiB` tx / `334.70 MiB` raw** | **`30,000`** | **`29,621`** | `21.09 MiB` interim ZSTD Parquet + CSV (`355.79 MiB` total) |

### Resolved Discrepancy (`nvidia/Nemotron-PII` Count)
The README prose cites `100,000 records (50k train / 50k test)`, whereas the actual Hub Parquet shards (`train-00000-of-00001.parquet` `149.09 MiB`, `test-00000-of-00001.parquet` `143.97 MiB`) and HF `/size` endpoint verify **`100,000 train` + `100,000 test` = `200,000` rows** (`us` + `intl`).

---

## 2. Acquisition, Validation, Deduplication & Partition Isolation

Implemented deterministically (`SEED = 42`) in [ml/pii/acquire_data.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/acquire_data.py) & [ml/pii/source_mappings.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/source_mappings.py):

- **Annotation Offset Validation (`[start, end)` Unicode characters):** Verified `206,026` total raw spans (`104,027` canonical mapped + `101,999` unsupported spans preserved separately in `unsupported_spans_json`). Zero canonical span text mismatches or out-of-bounds failures occurred across the selected batches (`1,212` case/unsupported wording diffs in Nemotron occurred strictly on unsupported quasi-identifiers like `race_ethnicity`). Resolved `212` overlapping canonical spans (`206` Gretel + `6` Maskara) via specificity-priority hierarchy (`_ENTITY_PRIORITY`).
- **Exclusions (`379` records total):** `36` Nemotron + `76` Gretel suspect negatives caught by secondary regex PII screening (`passes_negative_pii_screen`), `37` OpenPII-1M + `225` Maskara empty-canonical rows excluded because `empty_spans_reliable_negative = False` (preventing Indian/incomplete negative poisoning), and `5` exact text duplicates excluded in Gretel Finance.
- **Verified Zero-PII & Hard-Negative Coverage (`5,010` docs):** `3,575` `train`, `626` `validation`, `739` `test_in_domain`, `70` `test_template_heldout` sourced solely from Nemotron + Gretel zero-canonical-PII pools (e.g., `MT940`, `XBRL`, `ISDA Definition`, ordinary dates/companies/references) passing regex screening.
- **Deduplication & Leakage Prevention (`duplicate_reasons: {exact_text_duplicate: 5}`):** Checked document IDs, SHA-256 text digests, PII-masked `template_sha256` fingerprints (`29,244` unique templates), held-out `document_type` sets (`~15%` reserved exclusively for `test_template_heldout`), and banded 5-shingle MinHash (`Jaccard >= 0.85`). Post-split integrity check verified **`0` exact text overlaps, `0` template SHA overlaps, and `0` held-out `document_type` overlaps** between `train`/`validation` and any `test_*` split.

---

## 3. Canonical Entity Coverage Matrix

| Canonical Entity | Train | Validation | Test Total (`in_dom / tpl_ho / src_ho / ind_str`) | Supporting Sources | Meets `500/100/150` Target |
|---|---:|---:|---|---:|:---:|
| **`PERSON`** | `28,675` | `4,912` | **`9,241`** (`6,625 / 569 / 1,444 / 603`) | `4` | Yes |
| **`EMAIL`** | `6,345` | `1,087` | **`2,210`** (`1,402 / 69 / 539 / 200`) | `4` | Yes |
| **`PHONE`** | `5,243` | `837` | **`1,892`** (`983 / 59 / 370 / 480`) | `4` | Yes |
| **`ADDRESS`** | `8,048` | `1,370` | **`2,400`** (`1,529 / 287 / 417 / 167`) | `4` | Yes |
| **`DOB`** | `7,012` | `1,199` | **`1,690`** (`1,423 / 86 / 0 / 181`) | `3` | Yes |
| **`ID_NUMBER`** | `9,468` | `1,596` | **`2,807`** (`2,021 / 104 / 532 / 125`) | `4` | Yes |
| **`PASSPORT`** | **`476`** | **`80`** | **`261`** (`67 / 8 / 122 / 64`) | `3` | **No (`-24` tr / `-20` val; scarce English Gretel total `608`)** |
| **`BANK_ACCOUNT`** | `3,427` | `577` | **`846`** (`759 / 87 / 0 / 0`) | `2` | Yes |
| **`CREDIT_CARD`** | `1,332` | `251` | **`526`** (`304 / 19 / 168 / 35`) | `4` | Yes |

- **Incomplete Annotation Plan (`Phase 2.3`):** `Nemotron-PII` (`PASSPORT` absent), `OpenPII-1M` (`DOB`, `BANK_ACCOUNT` unannotated), and `Maskara` (`BANK_ACCOUNT` unannotated) carry explicit `supported_categories_json` / `missing_categories_json` per document so Phase 2.3 can mask unsupported spans (`-100`) cleanly and restrict metric/loss evaluation cleanly.
- **Indian Identifier Coverage:** `AADHAAR`, `PAN_CARD`, and `UPI_ID` remain preserved in `unsupported_spans_json` on `test_indian_stress` (`Maskara`) without polluting `O` supervision, ready for deterministic rule evaluation.

---

## 4. Storage, Timing & Preliminary Phase 2.4 Training Feasibility

- **Execution Metrics:** `188.28s` validation/dedup runtime (`~55s` raw download on initial pass), peak RSS `1,524.71 MiB` (CPU-only i5-7200U), disk usage **`355.79 MiB`** (`<< 1 GiB` hard limit; `38+ GiB` free on `E:\`).
- **Preliminary Sequence Estimates (`dataset_statistics.json`):** `19,943` train documents (`2,895,568` words, median `111` words, P95 `337` words, max `1,303` words) -> estimated `~4.20M` WordPiece subwords -> **`~24,920` `384`-token windows (stride `64`)** -> `~200 MiB` tokenized dataset.
- **Recommended Phase 2.4 Staged Strategy:** (1) `500`-doc CPU smoke test, (2) `4,000–6,000`-doc representative stratified run (with class/passport balancing), and (3) full `19,943`-doc training on free T4 GPU notebook (`< 25 min`, public synthetic data only) if justified over CPU budget.

---

## 5. Remaining Limitations

1. **Synthetic Provenance Only:** All `29,621` records are synthetic; authentic noisy scanned OCR business documents with genuine PII remain unavailable under privacy rules (`Maskara real_world_eval` excluded pending unredacted-PII verification).
2. **`PASSPORT` Train/Val Marginally Below Target:** `476` train / `80` val vs `500/100` guideline (capturing `~91%` of all `608` English `passport_number` records in Gretel Finance) — mitigated in Phase 2.4 via class/sample weighting and Phase 2.5 unseen-source `test_source_heldout` validation (`122` OpenPII + `64` Maskara passports).
3. **`BANK_ACCOUNT` Absent in Unseen-Publisher Splits:** Verified across `2` sources (`Nemotron-PII`, `Gretel Finance`) only (`OpenPII-1M` & `Maskara` do not annotate general `BANK_ACCOUNT`).
