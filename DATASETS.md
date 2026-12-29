# DocuMind — Dataset Documentation, Attribution & Data Contracts

## Academic & Portfolio Scope

- DocuMind is exclusively a **non-commercial academic and portfolio project** (no monetization or commercial distribution).
- Non-commercial research datasets are acceptable for local academic training and evaluation where permitted by upstream terms, **provided privacy, authorization, and redistribution rules are satisfied**.
- Public model redistribution and hosted web demonstrations require separate permission verification; local academic demonstration is acceptable when public hosting is restricted.

## Storage & Configuration

- **Configured `DATA_DIR`:** Defaults to `./data` inside the repository, or configure an external directory via `DATA_DIR` in local `.env` (excluded from Git).
- **Layout:**
  - `raw/invoice/`, `raw/receipt/`, `raw/resume/`, `raw/letter/`, `raw/form/` (known supervised classes)
  - `raw/unknown/` (held-out out-of-distribution evaluation documents; excluded from supervised training)
  - `processed/` (reserved for Phase 1.3+)
  - `manifest.csv` (stored in `DATA_DIR`, excluded from Git)

## Selected Dataset Sources & Licenses

| Class | Source | Count | Formats | Official Source URL | License & Usage Permissions |
|---|---|---:|---|---|---|
| **Invoice** | `katanaml-org/invoices-donut-data-v1` | 100 | JPG | https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 | [MIT](https://opensource.org/licenses/MIT) — Commercial & public model training allowed |
| **Invoice** | `drew-ipp/invoice-extraction-benchmark` | 100 | PDF, JPG, PNG | https://github.com/DrewKraken/invoice-extraction-benchmark | [MIT](https://github.com/DrewKraken/invoice-extraction-benchmark/blob/main/LICENSE) / [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) — Commercial & public deployment allowed |
| **Invoice** | `AyoubChLin/Company-document-dataset-v2` (`invoice`, USA/UK) | 50 | PDF | https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2 | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) — Commercial & public deployment allowed |
| **Receipt** | `Voxel51/consolidated_receipt_dataset` (CORD v1) | 100 | JPG | https://huggingface.co/datasets/Voxel51/consolidated_receipt_dataset | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) — Commercial & public deployment allowed with attribution |
| **Receipt** | `albertobarnabo/synthetic-receipts-ocr` (`locale=US`) | 100 | JPG | https://huggingface.co/datasets/albertobarnabo/synthetic-receipts-ocr | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) — Commercial & public deployment allowed |
| **Receipt** | `AyoubChLin/Company-document-dataset-v2` (`receipt`, USA/UK) | 50 | PDF | https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2 | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) — Commercial & public deployment allowed |
| **Resume** | `sukhrobnurali/resume-parsing-vision` (English, 1 page/doc) | 234 | JPG | https://huggingface.co/datasets/sukhrobnurali/resume-parsing-vision | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) — Commercial & public deployment allowed with attribution |
| **Resume** | `LithiVR/Resumes` | 16 | PDF | https://huggingface.co/datasets/LithiVR/Resumes | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) — Commercial & public deployment allowed |
| **Resume** | `Careerflow/ResumeBench` (`real-anonymized` subset only) | 7 | PDF | https://huggingface.co/datasets/Careerflow/ResumeBench | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) — Attribution required; isolated strictly to `test_genuine` (independent final evaluation only) |
| **Letter** | SEC EDGAR Staff Comment Letters (`UPLOAD`) | 190 | PDF | https://www.sec.gov/edgar/searchedgar/companysearch | Public Domain ([17 U.S.C. § 105](https://www.law.cornell.edu/uscode/text/17/105)) — Unrestricted |
| **Letter** | Federal Reserve Supervision & Regulation (`SR Letters`) | 60 | PDF | https://www.federalreserve.gov/supervisionreg/srletters/srletters.htm | Public Domain ([17 U.S.C. § 105](https://www.law.cornell.edu/uscode/text/17/105)) — Unrestricted |
| **Form** | U.S. OPM Standard & Optional Forms | 66 | PDF | https://www.opm.gov/forms/standard-forms/ | Public Domain ([17 U.S.C. § 105](https://www.law.cornell.edu/uscode/text/17/105)) — Unrestricted |
| **Form** | `hyturing/US_tax_forms_donut` (NIST SD2) | 119 | JPG | https://huggingface.co/datasets/hyturing/US_tax_forms_donut | [MIT](https://opensource.org/licenses/MIT) / NIST Public Domain — Commercial & public deployment allowed |
| **Form** | `jbarrow/CommonForms` (1 page/doc) | 65 | JPG | https://huggingface.co/datasets/jbarrow/CommonForms | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) — Commercial & public deployment allowed |
| **Unknown** | `docling-project/DocLayNet-v1.2` (1 page/doc across 6 categories) | 145 | PDF, JPG | https://huggingface.co/datasets/docling-project/DocLayNet-v1.2 | [CDLA-Permissive-1.0](https://cdla.io/permissive-1-0/) — Commercial & public deployment allowed |

### Excluded Candidate Datasets

- **RVL-CDIP / IIT-CDIP (`aharley/rvl_cdip`, https://adamharley.com/rvl-cdip/):** Re-evaluated under the non-commercial academic scope (`11 -> invoice`, `14 -> resume` verified from `dataset_info` / `rvl_cdip.py`). Not acquired because:
  1. **Privacy on unencrypted storage:** In-memory OCR inspection of `8` `Resume(14)` scans directly observed unredacted personal PII (dates of birth, personal phone numbers, family/children references, real individuals' CVs), violating unencrypted storage rules without an approved encryption/redaction workflow.
  2. **Selective transfer limit:** `aharley/rvl_cdip` has `viewer: false`, no Parquet shards (`refs/convert/parquet` 404, `datasets-server` 501), and only a single `36.10 GiB` (`38,762,320,458` B) `.tar.gz` (`data/rvl-cdip.tar.gz`). Sequential streaming of `40 MiB` (`424` files) yielded only `27 train / 0 val / 3 test` invoices and `22 train / 1 val / 2 test` resumes, preventing reliable deterministic 150/50/50 sampling within the `1 GiB` network cap.
  3. **Provenance, domain & redistribution limits:** Derived from IIT-CDIP / UCSF Legacy Tobacco Document Library (`https://www.industrydocuments.ucsf.edu/help/copyright/`). Original copyright holders retain rights; academic use relies on U.S. Fair Use (`17 U.S.C. § 107`) for local research, while substantial reproduction, public hosting, and model redistribution are restricted. Historical 1970s–1990s scanned layouts also differ substantially from modern digital invoices/resumes.
- **FUNSD:** Excluded because EPFL-LTS5 restricts use strictly to non-commercial research/educational purposes (commercial-era Phase 1.2 filter) and overlaps existing Form sources.
- **Scraped/PII Resume Datasets (`opensporks/resumes`, `d4rk3r/resumes-raw-pdf`):** Excluded because `d4rk3r/resumes-raw-pdf` contains unanonymized personal resumes and `opensporks/resumes` was scraped from LiveCareer without authorization.

## Acquired Document Counts

- **Invoice:** 250 (`jpg`: 146, `pdf`: 90, `png`: 14)
- **Receipt:** 250 (`jpg`: 200, `pdf`: 50)
- **Resume:** 257 (`jpg`: 234, `pdf`: 23, including 7 `Careerflow/ResumeBench` `real-anonymized` PDFs)
- **Letter:** 250 (`pdf`: 250)
- **Form:** 250 (`jpg`: 184, `pdf`: 66)
- **Known Subtotal:** 1,257
- **Unknown (Evaluation Only):** 145 (`pdf`: 72, `jpg`: 73) across `scientific_articles` (62), `financial_reports` (43), `patents` (18), `government_tenders` (8), `manuals` (8), `laws_and_regulations` (6)
- **Total Acquired:** 1,402 documents

## Known Limitations & Privacy Considerations

- **Format & Source Skew:** `Letter` consists solely of digital PDFs from two U.S. regulatory agencies (SEC and Federal Reserve), and `Resume` relies heavily on synthetic rendered JPEGs (`sukhrobnurali/resume-parsing-vision`, 234 of 250) plus 16 placeholder template PDFs (`LithiVR/Resumes`). Scanned personal/informal letters and scanned resumes are underrepresented.
- **Language Coverage:** While sources were filtered toward English where metadata permitted (`locale=US`, `USA`/`United Kingdom`, `"English"` in `languages`), `Voxel51/consolidated_receipt_dataset` (CORD v1) contains Indonesian/mixed-language store items alongside English headers, and `jbarrow/CommonForms` contains ~1/3 non-English web forms.
- **Template Grouping:** Some synthetic/derived datasets share underlying generator templates (for example, `drew-ipp` degraded variants sharing `base_id`, `sukhrobnurali/resume-parsing-vision` sharing 3 base layout templates, and `AyoubChLin/Company-document-dataset-v2` sharing company/variant templates). `group_id` is recorded in `manifest.csv` so Phase 1.3 can apply group-aware deduplication and splitting.
- **Privacy & PII:** Resumes use synthetic identities (`@example.com`, `+1 555-...`, `First Last`, `@email.com`); OPM forms are blank; NIST SD2 tax forms use NIST synthetic fill data; SEC `UPLOAD` letters and Federal Reserve `SR` letters are official public regulatory correspondence containing public corporate officer/counsel business contact blocks rather than private consumer PII.

## Data Origin Audit & Preprocessing Summary (Phase 1.3)

During Phase 1.3 source auditing (`ml/preprocess.py`), each acquired source was classified by `data_origin`:

- **Genuine (633 raw):** `Voxel51/consolidated_receipt_dataset` (`Receipt`, 100), SEC EDGAR `UPLOAD` (`Letter`, 190), Federal Reserve `SR Letters` (`Letter`, 60), U.S. OPM Forms (`Form`, 66), `jbarrow/CommonForms` (`Form`, 65), `docling-project/DocLayNet-v1.2` (`Unknown`, 145), and `Careerflow/ResumeBench` `real-anonymized` (`Resume`, 7 — evaluation-only).
- **Synthetic (753 raw):** `katanaml-org/invoices-donut-data-v1` (100 — upstream Mendeley `10.17632/tnj49gpmtz.2` consists of Python-generated synthetic invoices), `drew-ipp/invoice-extraction-benchmark` (100), `AyoubChLin/Company-document-dataset-v2` (50 invoice, 50 receipt), `albertobarnabo/synthetic-receipts-ocr` (100), `sukhrobnurali/resume-parsing-vision` (234), `hyturing/US_tax_forms_donut` (119 NIST-filled synthetic tax forms).
- **Placeholder (16 raw):** `LithiVR/Resumes` (16 template resumes with placeholder contacts such as `First Last` and `(123) 456-7890`).

### Partitioning Rules & Outcomes

- **Genuine vs. Synthetic Evaluation Separation:**
  - `train` (`718` docs) preserves all existing usable training documents across all 5 classes (`placeholder` resumes remain strictly restricted to `train`).
  - `validation_genuine` (`95`) and `test_genuine` (`102`) isolate genuine evaluation documents (`Receipt`, `Letter`, `Form`, plus the `7` `Careerflow/ResumeBench` `real-anonymized` native PDFs strictly locked to `test_genuine` for final independent evaluation only — never training, validation, or threshold calibration).
  - `validation_synthetic` (`89`) and `test_synthetic` (`186`) isolate recovered synthetic official evaluation splits without leaking synthetic documents into genuine evaluation or moving official `validation`/`test` splits into `train`.
  - `unknown_val` (`51`) and `unknown_test` (`85`) preserve held-out `Unknown` evaluation partitions.
- **Quality, Language & Deduplication Filtering (`76` excluded out of `1,402`):** `empty_text`: 25, `non_english_language`: 22, `insufficient_text`: 20, `exceeds_page_limit`: 8, `exact_text_duplicate`: 1 (verified `0` cross-split `group_id` leaks and `0` official boundary violations).
- **Eligible Processed Dataset (`1,326` documents in `<DATA_DIR>/processed/`):**
  - `Invoice` (`245`): `94` `train` (synthetic), `28` `validation_synthetic`, `123` `test_synthetic`, `0` genuine eval.
  - `Receipt` (`218`): `123` `train` (`14` genuine + `109` synthetic), `27` `validation_genuine`, `27` `test_genuine`, `33` `validation_synthetic`, `8` `test_synthetic`.
  - `Resume` (`253`): `188` `train` (`172` synthetic + `16` placeholder), `28` `validation_synthetic`, `30` `test_synthetic`, `7` `test_genuine` (`Careerflow/ResumeBench` final-eval-only).
  - `Letter` (`245`): `171` `train` (genuine), `37` `validation_genuine`, `37` `test_genuine`.
  - `Form` (`229`): `142` `train` (`48` genuine + `94` synthetic), `31` `validation_genuine`, `31` `test_genuine`, `25` `test_synthetic`.
  - `Unknown` (`136`): `51` `unknown_val` (genuine), `85` `unknown_test` (genuine).
- **Calibration Strategy for Phase 1.5:** Because genuine validation subsets contain `27–37` documents for supported classes and `0` genuine validation documents for `Invoice`/`Resume`, Phase 1.5 uses training-only out-of-fold (OOF) calibration on `train` plus `validation_genuine` / `validation_synthetic` / `unknown_val` validation checks without touching `test_genuine` (including `Careerflow/ResumeBench`).
- **Privacy Note:** `clean_and_mask_text` applies conservative regex masking (`[EMAIL]`, `[PHONE]`, `[PAN]`, `[SSN]`, `[IBAN]`, `[CARD]`), which reduces recognizable PII exposure in processed CSVs but does not guarantee complete anonymization.
- **Documented Limitations & Attribution:**
  - `Invoice` has `0` genuine training/validation/test documents (`RVL-CDIP` and `DocILE` remain excluded due to unredacted personal/payment PII on unencrypted storage and monolithic redistribution limits), so `Invoice` metrics reflect synthetic generalization only.
  - `Resume` has `0` genuine training/validation documents and relies on `7` `Careerflow/ResumeBench` (`CC-BY-4.0`, Careerflow) `real-anonymized` PDFs strictly as an independent final `test_genuine` probe; a full commercial/public-scale `ResumeBench` license was not used.

## Acquisition & Preprocessing Instructions

1. Ensure `.env` sets `DATA_DIR` (leave empty for `./data`, or point to a local non-synced directory outside Git).
2. For SEC EDGAR acquisition (`UPLOAD` letters), configure a Fair-Access compliant contact identifier in `.env` or your shell environment (required only when running the SEC collector in `ml.download_data`):

   ```powershell
   $env:SEC_EDGAR_CONTACT_EMAIL="your.email@domain.com"
   # Or override the full header directly:
   # $env:SEC_EDGAR_USER_AGENT="DocuMind/1.0 (your.email@domain.com)"
   ```

   If neither variable is set, `ml.download_data` raises a `RuntimeError` before sending SEC EDGAR requests.

3. Acquire raw documents (seed `42`, max `2` workers, `1 GB` download budget):

   ```powershell
   .\.venv\Scripts\python.exe -m ml.download_data
   .\.venv\Scripts\python.exe -m ml.download_data --resumebench-real
   ```

4. Run OCR, cleaning, deduplication, and group-aware partitioning:

   ```powershell
   .\.venv\Scripts\python.exe -m ml.preprocess
   ```

5. Verify the dataset, preprocessing, and splits:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

---

## Version 3 Targeted Expansion Dataset (`<DATA_DIR_V3>`, Phase 1.7.2)

- **Separate Workspace Preservation:** All `1,402` raw / `1,326` eligible Version 2 files and splits in `<DATA_DIR>` remain completely unmodified. Version 3 lives separately at `DATA_DIR_V3` (defaults to `<DATA_DIR parent>/DocuSafe_Data_V3`), importing existing V2 records by relative reference without duplicating `410 MiB` of V2 raw media or re-running OCR on V2 documents.
- **V3 Expansion Sources & Verified Outcomes (`825` Newly Acquired / `143.07 MiB`, Zero Collectors Failed):**

| Class | Added Source(s) | Origin | License / Basis | Raw Added | Eligible Added | V3 New Partition Breakdown (`train_add / val_add / unk_val_add / fresh_gen / fresh_syn / unk_fresh`) |
|---|---|---|---:|---:|---:|---|
| **`Receipt`** | `jsdnrs/ICDAR2019-SROIE` | Genuine | `CC-BY-4.0` (repo NOTICE; ICDAR Academic) | `350` | `336` | `242 / 50 / 0 / 44 / 0 / 0` |
| **`Invoice`** | `mathieu1256/FATURA2-invoices` | Synthetic | `CC-BY-4.0` (bbox template-cluster isolated) | `120` | `120` | `80 / 0 / 0 / 0 / 40 / 0` |
| **`Resume`** | *None verified (`7` V2 ResumeBench preserved)* | — | Blocker preserved honestly | `0` | `0` | `0 / 0 / 0 / 0 / 0 / 0` |
| **`Letter`** | `FEC Advisory Opinions` (`Final Opinion` PDFs) | Genuine | `17 U.S.C. § 105` (Public Domain) | `80` | `80` | `35 / 15 / 0 / 30 / 0 / 0` |
| **`Form`** | `U.S. IRS Public Blank Forms` (`irs.gov/pub/irs-pdf/`) | Genuine | `17 U.S.C. § 105` (Public Domain) | `75` | `62` | `23 / 9 / 0 / 30 / 0 / 0` |
| **`Unknown`** | `theatticusproject/cuad` (`80`), `Panhapich/bank-stmt` (`60` syn), `jordanparker6/publaynet` (`60`) | Mixed (`140` Gen / `60` Syn) | `CC-BY-4.0`, `MIT`, `CDLA-Permissive-1.0` / `CC-BY` | `200` | `198` | `0 / 0 / 80 / 0 / 0 / 118` |
| **V3 New Total** | **7 Newly Verified Sources** | **645 Gen / 180 Syn** | **All Permissions Verified** | **`825`** | **`796`** | **`380 / 74 / 80 / 104 / 40 / 118`** |

- **Rejected / Skipped Candidates During Phase 1.7.2 Verification:**
  - `Voxel51/high-quality-invoice-images-for-ocr`: Rejected (`50%` exact duplicate pairs in rows `0–7`, missing template-family tags).
  - `SEC EDGAR CORRESP` & `SEC 10-K`: Skipped (`CORRESP` had `0/100` PDFs in EFTS and private issuer copyright; replaced `Letter` with `17 U.S.C. § 105` FEC Final Advisory Opinion PDFs and fulfilled `Unknown` without `10-K`).
  - `naver-clova-ix/cord-v2` / `Voxel51/consolidated_receipt_dataset` additional slice: Skipped after hitting Hugging Face `datasets-server` HTTP 422 (`491.5 MB` Parquet scan > `300 MB` viewer limit); filled `+50` genuine `train_additional` receipts using unused `ICDAR2019-SROIE` official `train` samples.
- **Combined V3 Totals (`2,227` Manifest Rows -> `2,122` Eligible + `105` Excluded):**
  - Historical V2 partitions remain locked verbatim (`train: 718`, `validation_genuine: 95`, `validation_synthetic: 89`, `test_genuine: 102`, `test_synthetic: 186`, `unknown_val: 51`, `unknown_test: 85`).
  - Fresh untouched independent test coverage (`262` docs): `test_fresh_genuine = 104` (`Receipt: 44`, `Letter: 30`, `Form: 30`), `test_fresh_synthetic = 40` (`Invoice: 40` held-out FATURA2 templates), `unknown_test_fresh = 118` (`CUAD`, `Panhapich`, `PubLayNet` — zero `DocLayNet` overlap).
  - Additional V3 exclusions (`29` new docs): `empty_text: 12`, `v3_group_cross_split: 8`, `non_english_language: 7`, `insufficient_text: 1`, `v2_exact_text_duplicate: 1`.
- **Remaining Honest Gaps:** Genuine commercial/institutional `Invoice` documents, genuine full-document training `Resume` documents (`7` `ResumeBench` PDFs remain test-only), educational fee receipts, and hospital payment receipts remain absent publicly due to format, privacy (FERPA/HIPAA), and licensing barriers.
- **Fresh Test Consumption Lock (Phase 1.7.4):** The `262` fresh independent test records (`fresh_eval_manifest.json`, SHA-256 `2ee47b009ff366cbe9333df540ea8c6a706d1cafeb212258b6424ee0fd2bf818`; V3 `splits.csv`, SHA-256 `727b97c9cd17ef0905bf3b9677189bebedac919f5efd8117004175923272cbd7`; `manifest_v3.csv`, SHA-256 `7bda82b822757e40ade31a9d70446851a32b394d5241f2ba7d9c0c157b4fd6c3`; V2 `documents.csv`, SHA-256 `2b09ef818bd8f47b8e900620562c7232f65788ce7a1f78191ba408ce5a4bd00a`) were evaluated one time in [ml/evaluate_v3_final.py](ml/evaluate_v3_final.py) under frozen protocol commit `95d8ca5` with zero retraining or threshold tuning; do not repurpose these splits for training or hyperparameter tuning.
- **Re-Running V3 Scripts:**

  ```powershell
  .\.venv\Scripts\python.exe -u -m ml.expand_data_v3
  .\.venv\Scripts\python.exe -u -m ml.preprocess_v3
  .\.venv\Scripts\python.exe -m pytest -v
  ```

---

## Stage 2 PII Detection Dataset (`<PII_DATA_DIR>`, Phase 2.2)

- **Separate Workspace:** Stored entirely outside Git under `DOCUSAFE_PII_DATA_DIR` (defaults to `<DATA_DIR parent>/DocuSafe_PII_Data`), with `{raw,interim,processed,external,reports}` subdirectories, leaving Stage 1 `<DATA_DIR>` and `<DATA_DIR_V3>` completely untouched.
- **Acquired & Verified Sources (`30,000` Acquired -> `29,621` Eligible, `355.79 MiB` Total Disk):**
  - `nvidia/Nemotron-PII` (`CC-BY-4.0`, `rev: b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`, `293.07 MiB`, `17,964` eligible): `train = 12,987`, `validation = 2,232`, `test_in_domain = 2,651`, `test_template_heldout = 94`. *(Resolved `100k/100k` actual HF Parquet shards vs. `50k/50k` README card count; missing `PASSPORT` labels handled via partial-label bitmask.)*
  - `gretelai/synthetic_pii_finance_multilingual` (`Apache-2.0`, `rev: 7b844d16738527a04264f50214cb426a4cea0897`, English shards only `25.86 MiB`, `9,919` eligible): `train = 6,956`, `validation = 1,232`, `test_in_domain = 1,444`, `test_template_heldout = 287`.
  - `ai4privacy/pii-masking-openpii-1m` (`CC-BY-4.0` card README / YAML `other`, `rev: ecfdc547f4a0955600cfe6ab98ba2a162207fcc0`, bounded EN validation slice `963` eligible): isolated **`test_source_heldout` only** (unseen publisher; missing `DOB`/`BANK_ACCOUNT`).
  - `somukandula/maskara-indian-pii-200k` (`MIT`, `rev: 0146bc560e657a52a17113b9fb227498b751901a`, `template_disjoint_eval` `en-IN`/`en-US` `775` eligible): isolated **`test_indian_stress` only** (`real_world_eval` excluded; preserves unsupported `AADHAAR`, `PAN_CARD`, `UPI_ID` separately).
- **Exclusions & Leakage Verification:** `379` records excluded (`36` Nemotron + `76` Gretel suspect negatives failing secondary regex screening, `37` OpenPII + `225` Maskara empty-canonical rows excluded so incomplete schemas never poison negative `O` labels, and `5` exact duplicates in Gretel Finance). Includes `5,010` verified zero-PII negatives (`3,575` train, `626` val, `739` `test_in_domain`, `70` `test_template_heldout`). Post-split checks confirmed `0` exact-text, `template_sha256`, or held-out `document_type` leaks between train/val and any `test_*` split.
- **Partitions & Integrity (`frozen_test_manifest.json` SHA-256 `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`):** `train = 19,943`, `validation = 3,464`, `test_in_domain = 4,095`, `test_template_heldout = 381`, `test_source_heldout = 963`, `test_indian_stress = 775`.
- **Re-Running PII Acquisition & Preprocessing:**

  ```powershell
  .\.venv\Scripts\python.exe -u -m ml.pii.acquire_data
  .\.venv\Scripts\python.exe -u -m ml.pii.preprocess
  .\.venv\Scripts\python.exe -m pytest -v
  ```

---

## Stage 2 Preprocessed Training Data, Schema Contract & Colab Reproducibility (`<PII_DATA_DIR>/processed`)

- **Strict Isolation & Fingerprints:** Only `train` (`19,943` docs -> `27,169` windows, `28.86 MiB` ZSTD Parquet, SHA-256 `098f1e96ff060049af66a95a10ecf5d08bb94bd77402a08df6943824a40f2e5d`) and `validation` (`3,464` docs -> `4,692` windows, `4.96 MiB` ZSTD Parquet, SHA-256 `3e7eda0a1011130537d80a37cf23115be9e32612f9bf478a7057a892959ff030`) are preprocessed. All four frozen test partitions remain untouched.
- **Tokenizer Cache (`0.619 MiB`):** Pinned `distilbert/distilbert-base-cased` (`rev 6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, `do_lower_case=False`): `tokenizer.json` (`5b3360be30cdf39081153cf9d30bfb0503c011462fc9f77f097127c83ef0f4d9`), `tokenizer_config.json` (`0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8`), `vocab.txt` (`eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02`). Stage 1 `clean_and_mask_text()` is **never** applied before Stage 2 tokenization so `[start, end)` offsets align 1:1.
- **Canonical 9-Category BIO Schema (`19` tags, [ml/pii/schema.py](ml/pii/schema.py)):** `0`: `O`, `1–2`: `PERSON`, `3–4`: `EMAIL`, `5–6`: `PHONE`, `7–8`: `ADDRESS`, `9–10`: `DOB`, `11–12`: `ID_NUMBER`, `13–14`: `PASSPORT`, `15–16`: `BANK_ACCOUNT`, `17–18`: `CREDIT_CARD`, `-100`: `IGNORE_LABEL_ID`. Indian identifiers (`AADHAAR`, `PAN`, `UPI_ID`) remain outside the learned DistilBERT schema and are handled via deterministic hybrid rules (`ml/pii/hybrid.py`).
- **Partial-Label Bitmask & Sliding-Window Contract ([ml/pii/tokenization.py](ml/pii/tokenization.py)):**
  - `allowed_label_masks` (19-bit int): `0` = ignored (`[CLS]`, `[SEP]`, unsupported spans, non-owner overlap tokens); `1 << bio_label` = verified entity token; `1` = fully supervised `O` (`gretel_finance`); `24577` (`1 | (1<<13) | (1<<14)`) = category-restricted `O` for `nemotron_pii` (missing `PASSPORT` labels) so unannotated passports are not penalized as negatives.
  - Sliding windows (`max_length=384`, `usable_content=382`, `stride=64`, `step=318`) assign every entity span and background token to **exactly one owner window** (non-owners keep `attention_mask=1` context with `bio_labels=-100`, `supervision_mask=0`).
  - Nested subsets (`training_subset_manifest.json`): `smoke` (`300/60` docs, `418/88` windows), `representative` (`5,000/900` docs, `6,797/1,240` windows), `full` (`19,943/3,464` docs, `27,169/4,692` windows).
- **Reconciliation & Audit Fidelity (`100%` Exact Accounting):** `30,000` raw records (`206,739` raw annotations) -> `-713` OpenPII merged sub-spans = `206,026` (`104,027` canonical + `101,999` unsupported) -> `-212` overlapping canonical dropped (`206` Gretel + `6` Maskara) - `374` unverified negatives (`818` unsupported) - `5` exact duplicates (`7` canonical, `3` unsupported) = **`29,621` surviving records with `204,986` surviving annotations (`103,808` canonical + `101,178` unsupported)**.
- **Standalone Colab Training Bundle Export CLI ([ml/pii/export_training_bundle.py](ml/pii/export_training_bundle.py)):**
  Generates the minimal, test-excluded GPU bundle (`<PII_DATA_DIR>/external/colab_training_bundle.zip`, `34.07 MiB`, `28` files, zero raw document text, zero frozen test records, zero credentials) for upload to Google Colab T4 GPU:

  ```powershell
  .\.venv\Scripts\python.exe -m ml.pii.export_training_bundle
  ```

  1. Open [notebooks/DocuSafe_PII_Training.ipynb](notebooks/DocuSafe_PII_Training.ipynb) in Google Colab (**T4 GPU** runtime; dependencies documented in [requirements-stage2-gpu.txt](requirements-stage2-gpu.txt)).
  2. Upload `colab_training_bundle.zip` (note: keep Colab's native CUDA `torch` install; notebook defaults to **stable FP32 `fp16=False`** and `RUN_FULL_TRAINING = False` until Stage B smoke checks pass).
  3. Export allowlisted artifacts (`colab_trained_pii_artifacts.zip`) and import safely locally via:

     ```powershell
     .\.venv\Scripts\python.exe -m ml.pii.import_model --archive <path_to_colab_trained_pii_artifacts.zip>
     ```
- **Known Stage 2 Data Limitations:** Training and evaluation corpora are `100%` synthetic (no real scanned customer documents). `PASSPORT` validation support is small (`80` entities). `somukandula/maskara-indian-pii-200k` consists largely of short Hinglish/JSON text with synthetic 12-digit numbers that frequently fail real ISO Verhoeff Aadhaar checksums.
