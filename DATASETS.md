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
- **Resume:** 250 (`jpg`: 234, `pdf`: 16)
- **Letter:** 250 (`pdf`: 250)
- **Form:** 250 (`jpg`: 184, `pdf`: 66)
- **Known Subtotal:** 1,250
- **Unknown (Evaluation Only):** 145 (`pdf`: 72, `jpg`: 73) across `scientific_articles` (62), `financial_reports` (43), `patents` (18), `government_tenders` (8), `manuals` (8), `laws_and_regulations` (6)
- **Total Acquired:** 1,395 documents

## Known Limitations & Privacy Considerations

- **Format & Source Skew:** `Letter` consists solely of digital PDFs from two U.S. regulatory agencies (SEC and Federal Reserve), and `Resume` relies heavily on synthetic rendered JPEGs (`sukhrobnurali/resume-parsing-vision`, 234 of 250) plus 16 placeholder template PDFs (`LithiVR/Resumes`). Scanned personal/informal letters and scanned resumes are underrepresented.
- **Language Coverage:** While sources were filtered toward English where metadata permitted (`locale=US`, `USA`/`United Kingdom`, `"English"` in `languages`), `Voxel51/consolidated_receipt_dataset` (CORD v1) contains Indonesian/mixed-language store items alongside English headers, and `jbarrow/CommonForms` contains ~1/3 non-English web forms.
- **Template Grouping:** Some synthetic/derived datasets share underlying generator templates (for example, `drew-ipp` degraded variants sharing `base_id`, `sukhrobnurali/resume-parsing-vision` sharing 3 base layout templates, and `AyoubChLin/Company-document-dataset-v2` sharing company/variant templates). `group_id` is recorded in `manifest.csv` so Phase 1.3 can apply group-aware deduplication and splitting.
- **Privacy & PII:** Resumes use synthetic identities (`@example.com`, `+1 555-...`, `First Last`, `@email.com`); OPM forms are blank; NIST SD2 tax forms use NIST synthetic fill data; SEC `UPLOAD` letters and Federal Reserve `SR` letters are official public regulatory correspondence containing public corporate officer/counsel business contact blocks rather than private consumer PII.

## Data Origin Audit & Preprocessing Summary (Phase 1.3)

During Phase 1.3 source auditing (`ml/preprocess.py`), each acquired source was classified by `data_origin`:

- **Genuine (626 raw):** `Voxel51/consolidated_receipt_dataset` (`Receipt`, 100), SEC EDGAR `UPLOAD` (`Letter`, 190), Federal Reserve `SR Letters` (`Letter`, 60), U.S. OPM Forms (`Form`, 66), `jbarrow/CommonForms` (`Form`, 65), `docling-project/DocLayNet-v1.2` (`Unknown`, 145).
- **Synthetic (753 raw):** `katanaml-org/invoices-donut-data-v1` (100 — upstream Mendeley `10.17632/tnj49gpmtz.2` consists of Python-generated synthetic invoices), `drew-ipp/invoice-extraction-benchmark` (100), `AyoubChLin/Company-document-dataset-v2` (50 invoice, 50 receipt), `albertobarnabo/synthetic-receipts-ocr` (100), `sukhrobnurali/resume-parsing-vision` (234), `hyturing/US_tax_forms_donut` (119 NIST-filled synthetic tax forms).
- **Placeholder (16 raw):** `LithiVR/Resumes` (16 template resumes with placeholder contacts such as `First Last` and `(123) 456-7890`).

### Partitioning Rules & Outcomes

- Synthetic and placeholder documents are strictly restricted to `train`; synthetic/placeholder samples from official `validation` or `test` splits (`282` documents) were excluded (`synthetic_official_eval_boundary_excluded`) to preserve official evaluation boundaries without leaking synthetic data into genuine evaluation.
- Quality, page-limit (`>20` pages), and lightweight English checks excluded `69` additional documents (`empty_text`: 25, `non_english_language`: 20, `insufficient_text`: 16, `exceeds_page_limit`: 8).
- **Eligible Processed Dataset (`1,044` documents in `E:/DocuSafe_Data_V2/processed/`):**
  - `Invoice`: `94` (`train`: 94 synthetic; `validation`: 0; `test`: 0)
  - `Receipt`: `177` (`train`: 14 genuine + 109 synthetic = 123; `validation`: 27 genuine; `test`: 27 genuine)
  - `Resume`: `188` (`train`: 172 synthetic + 16 placeholder = 188; `validation`: 0; `test`: 0)
  - `Letter`: `245` (`train`: 171 genuine; `validation`: 37 genuine; `test`: 37 genuine)
  - `Form`: `204` (`train`: 48 genuine + 94 synthetic = 142; `validation`: 31 genuine; `test`: 31 genuine)
  - `Unknown`: `136` (`unknown_val`: 51 genuine; `unknown_test`: 85 genuine)
- **Calibration Strategy for Phase 1.5:** Because genuine validation subsets contain 27–37 documents for supported classes, Phase 1.5 should use training-only out-of-fold (OOF) probability calibration (e.g., group-aware cross-validation on `train`) rather than splitting `validation` into tiny sub-partitions.
- **Privacy Note:** `clean_and_mask_text` applies conservative regex masking (`[EMAIL]`, `[PHONE]`, `[PAN]`, `[SSN]`, `[IBAN]`, `[CARD]`), which reduces recognizable PII exposure in processed CSVs but does not guarantee complete anonymization.
- **Evaluation Coverage Blocker (Unresolved):** `Invoice` (`94` synthetic train) and `Resume` (`172` synthetic + `16` placeholder train) currently have **zero genuine training, validation, or test samples** in `E:/DocuSafe_Data_V2`.
  - **Academic-Scope Reassessment (`RVL-CDIP` & `DocILE`):** Under the revised non-commercial academic scope, `RVL-CDIP` (`aharley/rvl_cdip`) was halted due to unredacted personal PII in `Resume` scans on unencrypted storage, `36.10 GiB` monolithic `.tar.gz` sequential transfer constraints, and UCSF Fair Use / non-redistribution limits. `DocILE` (`docile.rossum.ai`) was reconsidered solely as a non-commercial research alternative for genuine `Invoice` PDFs, but was not requested or downloaded because its unredacted payment/bank/personal PII on unencrypted storage and monolithic `>100 MB` ZIP distribution (`labeled-trainval.zip`) remain unresolved.
  - **Other Invoice candidates previously audited (rejected):** `Lukaszl/clearocr-invoice-document-ai`, `mychen76/invoices-and-receipts_ocr_v1`, `wizenheimer/invoices_receipts_ocr_v1`, `Winuim/invoice-sft-dataset`, `GokulRajaR/invoice-ocr-json`, `kaustubh049/invoice-ocr-dataset`, `Navneetkumar11/rvl-cdip-invoice-extracted`, `jstray/deepform`, `Divya52/indian-gst-invoices`, `SalorWorks/shopify-invoice-test-pack`, `Zenodo 7213544` & `6371710` (Portuguese), `Zenodo 5113009` MIDD (IOB text only), `Zenodo 6373179` IDSEM (`30.9 GB`), `DocumentCloud`, `Kleister`, `XFUND`, `SROIE`/`CORD`/`WildReceipt`/`CORU` (receipts), `mouadhamri/invoice_dataset`, `Ananthu01/7000_invoice_images_with_json_1`, and `Archive.org` (`<20` modern items).
  - **Resume candidates audited:** `Careerflow/ResumeBench` (`CC-BY-4.0`; authenticated HF public subset has `7` `real-anonymized` evaluation-only PDFs + `2` handwritten + `11` synthetic, kept reserved for potential independent evaluation only and NOT downloaded/used for training or validation; full benchmark requires a commercial agreement and is not used here), plus previously rejected unauthorized scraped/synthetic/non-English sets (`srbhr/Resume-Project-Dataset`, `yashpwr/resume-ner-training-data`, `florex/resume_corpus`, `CareerCorpus`, `Neuralframe AI`, `sumin-yu/PopResume`, `PassbyGrocer/resume-ner`, `Majinuub/Resume_Parsing`, `netsol/resume-score-details`, `datasetmaster/resumes`, `capitaletech/real-resumes-section-detection-annotations`).
- **Manual Actions / Next Options:** (1) Approve an encrypted storage / image-level PII redaction workflow if historical non-commercial datasets (`RVL-CDIP` or `DocILE`) are to be processed locally for academic experimentation (still restricted from public deployment/redistribution); (2) reserve the `7` `Careerflow/ResumeBench` `real-anonymized` PDFs strictly for final evaluation alongside any consented/anonymized resumes; (3) supply a small authorized, PII-redacted set of modern English invoices and consented anonymized resumes for unrestricted local + portfolio demonstration.

## Acquisition & Preprocessing Instructions

1. Ensure `.env` sets `DATA_DIR=E:/DocuSafe_Data_V2` (or your desired local non-synced directory).
2. Acquire raw documents (seed `42`, max `2` workers, `1 GB` download budget):

   ```powershell
   .\.venv\Scripts\python.exe -m ml.download_data
   ```

3. Run OCR, cleaning, deduplication, and group-aware partitioning:

   ```powershell
   .\.venv\Scripts\python.exe -m ml.preprocess
   ```

4. Verify the dataset, preprocessing, and splits:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
