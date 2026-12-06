# DocuSafe AI — Stage 1 Dataset Documentation

## Revised Academic & Portfolio Scope

- DocuSafe AI is exclusively a **non-commercial academic and portfolio project** (no monetization or commercial distribution).
- Non-commercial research datasets are acceptable for local academic training and evaluation where permitted by upstream terms, **provided privacy, authorization, and redistribution rules are satisfied**.
- Public model redistribution and hosted web demonstrations require separate permission verification; local academic demonstration is acceptable when public hosting is restricted.

## Storage & Configuration

- **Configured `DATA_DIR`:** `E:/DocuSafe_Data_V2` (configured via local `.env`, excluded from Git).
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
- **Eligible Processed Dataset (`1,326` documents in `E:/DocuSafe_Data_V2/processed/`):**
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

1. Ensure `.env` sets `DATA_DIR=E:/DocuSafe_Data_V2` (or your desired local non-synced directory).
2. Acquire raw documents (seed `42`, max `2` workers, `1 GB` download budget):

   ```powershell
   .\.venv\Scripts\python.exe -m ml.download_data
   .\.venv\Scripts\python.exe -m ml.download_data --resumebench-real
   ```

3. Run OCR, cleaning, deduplication, and group-aware partitioning:

   ```powershell
   .\.venv\Scripts\python.exe -m ml.preprocess
   ```

4. Verify the dataset, preprocessing, and splits:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
