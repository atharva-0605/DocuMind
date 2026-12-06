# DocuSafe AI — Stage 2 PII & NER Dataset Research Report (Phase 2.1)

> **Research Bounds Respected:** Verified metadata, dataset cards, licenses, splits, and <= 5 schema rows via official Hugging Face Hub / competition docs (`<< 1 MiB` transferred; zero bulk downloads; zero leaked/scraped private datasets selected).

---

## 1. Verified Dataset Candidate Evaluation Matrix (`12` Serious Candidates)

| # | Dataset Name & ID | Publisher | Official Source | License & Usage | Origin & Languages | Scale & Download Size | Official Splits | Annotation Format | Relevant Classes | Decision |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | **`nvidia/Nemotron-PII`** (`rev: b70ffaf5`) | NVIDIA | [HF Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | **CC-BY-4.0** (academic & commercial OK; attribution) | **Synthetic** persona-grounded; `en` (`us` + `intl`) | `100k` train + `100k` test in HF info (`293.07 MiB` total; `50k/50k` cited in card) | `train`, `test` | Char spans (`start, end, label`) + `document_type` | `PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD` | **ACCEPT (Primary Backbone)** |
| 2 | **`gretelai/synthetic_pii_finance_multilingual`** (`rev: 7b844d16`) | Gretel AI | [HF Gretel Finance](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) | **Apache-2.0** (academic & commercial OK) | **Synthetic** (`Gretel Navigator`); `en` (`28,910`) + 6 EU langs | `55,940` total (`51.31 MiB` total; full docs `~1,357` chars avg) | `train` (`50,346`), `test` (`5,594`) | Char spans `pii_spans` + `document_type` + quality scores | All 9 canonical classes (`iban`/`bban`, `credit_card_number`, `passport_number`, `ssn`, `date_of_birth`, etc.) | **ACCEPT (Financial Doc Backbone)** |
| 3 | **`somukandula/maskara-indian-pii-200k`** (`rev: 0146bc56`) | Somu Kandula | [HF Maskara Indian PII](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k) | **MIT** | **Synthetic** (`en`, Hinglish `hi-IN`); has `real_world_eval` (`maskara-v2-real-world`) | `249,963` train + `15k` tpl-disjoint + `2.6k` real_world (`31.67 MiB`) | `train`, `template_disjoint_eval`, `real_world_eval` | Char spans `entities` + `domain` + `template_family` | All core + `AADHAAR`, `PAN_CARD`, `UPI_ID` | **CONDITIONAL** (Audit `real_world_eval` PII & chat bias in Phase 2.2) |
| 4 | **`ai4privacy/pii-masking-openpii-1m`** (`rev: main`) | AI4Privacy | [HF OpenPII-1M](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) | Card cites **CC-BY-4.0** (`license: other` YAML header; verify repo terms) | **Synthetic** (`23` langs, `en` filterable, `29` regions incl. `IN`) | `1,143,397` train + `284,746` val (`4,397 MiB` full; stream/filter `en`!) | `train`, `validation` | Char `privacy_mask` + `mbert_token_classes` | `GIVENNAME`/`SURNAME`, `EMAIL`, `TELEPHONENUM`, `STREET`/`BUILDINGNUM`, `IDCARDNUM`/`SOCIALNUM`, `PASSPORTNUM`, `CREDITCARDNUMBER` (no isolated `DOB`) | **CONDITIONAL** (Selective English streaming subset only) |
| 5 | **`gretelai/gretel-pii-masking-en-v1`** | Gretel AI | [HF Gretel EN-v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | **Apache-2.0** | **Synthetic** domain docs (`en`) | `60,000` (`23.24 MiB`) | `train` (`50k`), `validation` (`5k`), `test` (`5k`) | String `{entity, types}` (lacks char `start/end` indices; minor leading-space quirks) | `name`, `date_of_birth`, `ssn`, `account_number`, etc. | **CONDITIONAL** (Use only if offset matcher passes >=99.9% ambiguity check) |
| 6 | **The Learning Agency Lab — PII Data Detection (PIILO)** | Vanderbilt / Learning Agency Lab | [Kaggle Comp](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data) | **Kaggle Competition Rules** (non-commercial research / academic) | Surrogate-anonymized student essays (`en`) | `~22,000` essays (`train` public; private test) | `train` (public subset) | Word-level BIO tags | `NAME_STUDENT`, `EMAIL`, `PHONE_NUM`, `STREET_ADDRESS`, `ID_NUM` (missing `DOB`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) | **CONDITIONAL** (Long prose & real-style writing benchmark only; partial label mask!) |
| 7 | **`ai4privacy/open-pii-masking-500k-ai4privacy`** (`506996d6`) | AI4Privacy | [HF OpenPII-500K](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy) | `license: other` + restrictive commercial/redistribution clauses | Synthetic (`8` langs, `150,693` `en`) | `580,227` (`674.85 MiB`) | `train`, `validation` | `privacy_mask` + BIO | Similar to OpenPII-1M | **REJECT** (Superseded by `openpii-1m` & cleaner `CC-BY-4.0`/`Apache-2.0` datasets) |
| 8 | **`ai4privacy/pii-masking-200k` / `300k` / `400k`** | AI4Privacy | [HF pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) | Custom Academic-Only / Restricted `LICENSE.md` | Synthetic multilingual prose | `209k`–`406k` (`363–491 MiB`) | `train` (`validation` in 300k/400k) | `privacy_mask` + mBERT BIO | 27–50+ noisy/fine classes | **REJECT** (Restrictive custom license + superseded) |
| 9 | **`beki/privy`** (`dc137a6a`) | OpenAPI / Pixie | [HF privy](https://huggingface.co/datasets/beki/privy) | **MIT** | Synthetic API OpenAPI traces (`JSON/SQL/XML/HTML`; `en`) | Large Parquet (`dl` metadata unavailable on Hub API) | — | Char `spans` | Banking/PII types in JSON/SQL | **REJECT** (Code/API logs only; poor match for business/legal prose PDFs) |
| 10 | **`Babelscape/wikineural`** & **`DFKI-SLT/few-nerd`** | Babelscape / Tsinghua-DFKI | [HF WikiNEURAL](https://huggingface.co/datasets/Babelscape/wikineural) / [Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) | `CC-BY-NC-SA-4.0` / `CC-BY-SA-4.0` | Wikipedia/encyclopedic prose (`en`) | `~116k` `en` / `163k` `en` (`19–77 MiB`) | `train`, `val`, `test` | Word-level BIO / IOB2 | **General NER only (`PER`/`LOC`/`ORG`)** — omits `EMAIL`, `PHONE`, `DOB`, `ID_NUMBER`, financial IDs | **REJECT AS PRIMARY** (Incomplete supervision; negative poisoning risk) |
| 11 | **Dataturks Resume NER** | Web-scraped (Kaggle mirrors) | Kaggle mirrors | **Unknown / Unspecified** | **Real unredacted resumes scraped from Indeed** | `~220–420` resumes | Single file | Doccano/char spans | `Name`, `Email`, `Location` | **REJECT (Privacy & License Risk)** — real personal PII without consent |
| 12 | **`bigcode/bigcode-pii-dataset`** | BigCode | [HF BigCode PII](https://huggingface.co/datasets/bigcode/bigcode-pii-dataset) | Manual Gated Terms (PII removal research only, zero sharing) | Source code snippets | Gated | Gated | Code spans | Names, Emails, IPs, Secrets | **REJECT** (Gated + source-code domain mismatch) |

*(Note: Phase 2.2 verification on 2026-12-06 acquired selective subsets (`323.38 MiB` raw transferred -> `29,621` eligible records in `E:/DocuSafe_PII_Data`) resolving `Nemotron-PII`'s `100k/100k` actual Parquet rows vs `50k/50k` card prose and `Nemotron`'s lack of `PASSPORT` labels — see [docs/pii_dataset_acquisition.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_dataset_acquisition.md).)*

---

## 2. Canonical Entity Coverage Matrix (Shortlisted Candidates)

| Canonical Entity | `Nemotron-PII` | `Gretel Finance (EN)` | `Maskara Indian` (`MIT`) | `OpenPII-1M` (`EN`) | `Learning Agency Lab` |
|---|:---:|:---:|:---:|:---:|:---:|
| `PERSON` | Yes (`first/last_name`) | Yes (`name`, `first/last`) | Yes (`PERSON_NAME`) | Yes (`GIVENNAME`/`SURNAME`) | Partial (`NAME_STUDENT` only) |
| `EMAIL` | Yes | Yes | Yes | Yes | Yes |
| `PHONE` | Yes | Yes | Yes | Yes | Yes |
| `ADDRESS` | Yes | Yes | Yes | Yes (`STREET+BUILDINGNUM+CITY+ZIP`) | Yes (`STREET_ADDRESS`) |
| `DOB` | Yes (`date_of_birth`) | Yes (`date_of_birth`) | Yes (`DATE_OF_BIRTH`) | No (`DATE` conflated) | No |
| `ID_NUMBER` | Yes (`ssn`, `mrn`, etc.) | Yes (`ssn`, `dl`, `emp`, `cust`) | Yes (`SSN`, `DRIVER_LICENSE`) | Yes (`SOCIALNUM`, `IDCARDNUM`, `DL`) | Partial (`ID_NUM` only) |
| `PASSPORT` | Yes | Yes (`passport_number`) | Yes (`PASSPORT`) | Yes (`PASSPORTNUM`) | No |
| `BANK_ACCOUNT` | Yes (`routing`, `swift`) | Yes (`iban`, `bban`, `routing`) | No (uses `UPI_ID`) | No | No |
| `CREDIT_CARD` | Yes (`credit_debit_card`) | Yes (`credit_card_number`) | Yes (`CREDIT_CARD`) | Yes (`CREDITCARDNUMBER`) | No |
| Indian (`AADHAAR/PAN/UPI`) | Absent | Absent | **Yes (Synthetic/Hinglish)** | Coarse/Regional only | Absent |

---

## 3. Recommended Dataset Combination, Storage & Partition Strategy

### Recommended Core Acquisition Subset (Phase 2.2 Target — Compact & High-Diversity)
Do **not** download full 4.4 GB archives. Stream/filter selectively into `E:/DocuSafe_PII_Data`:
1. **Primary Document-Centric Backbone:** `nvidia/Nemotron-PII` (`CC-BY-4.0`) — filter a diverse bounded subset covering Forms, Invoices, Resumes, Correspondence, Medical/Identity apps (~`12,000` train / `2,000` val / `3,000` test preserving official `train`/`test` split separation!).
2. **Primary Financial Document Supplement:** `gretelai/synthetic_pii_finance_multilingual` (`Apache-2.0`, `51.31 MiB`) — filter strictly `language == "English"` (`28,910` docs total), selecting a bounded ~`8,000` train / `1,500` val / `2,500` test across distinct `document_type`s (keeping entire `document_type` / format families held-out for source/format generalization!).
3. **Zero-PII Negatives:** Explicit hard-negative documents containing NO PII (`10%–15%` ratio) sourced from Stage 1-disjoint clean non-PII templates / `Nemotron-PII` empty-span records + verified public blank texts — strictly preventing Stage 1 benchmark overlap!
4. **Conditional Extensions / Specialized Evaluation (`Phase 2.2 Audit First`):**
   - `somukandula/maskara-indian-pii-200k` (`31.67 MiB`): Keep isolated for **Indian format stress testing (`AADHAAR`/`PAN`/`UPI_ID`) & OCR-noise slices**, conditioned on Phase 2.2 verifying that `real_world_eval` contains strictly non-real/surrogate strings.
   - `Learning Agency Lab` (`PIILO`, if Kaggle download authorized) or `gretelai/gretel-pii-masking-en-v1` (held-out `test`): Use strictly as **source-held-out general prose evaluation benchmarks** (with category masking for partial labels).

### Estimated Storage & Compute Footprint
- **Total Phase 2.2 Storage Estimate (`E:/DocuSafe_PII_Data`):** `~350–500 MiB` compressed Parquet/processed JSONL (`<< 40.67 GiB` free on `E:\`).
- **Curated Modeling Subset Scale:** `~20,000` diverse English training samples + `~3,500` dev + `~5,500` source/split/template-isolated test samples (feasible for bounded GPU notebook training in `< 20 min` or controlled CPU subsets).

### Diversity, Leakage & Generalization Safeguards
- **Never** split overlapping sliding-window chunks of the same source document across train and val/test splits (split strictly by `document_id` / `uid` FIRST, chunk AFTER!).
- Enforce exact text SHA-256 + MinHash near-duplicate deduplication across all merged sources prior to split locking.
- Isolate unseen `document_type` templates (`Nemotron-PII` & `Gretel` financial sub-formats) and held-out sources (`Learning Agency Lab`, `Maskara` `template_disjoint_eval`) exclusively for generalization evaluation.
- Inject controlled synthetic **OCR-noise simulation only in dev/test stress slices** during Phase 2.5 (never claim synthetic clean conversation performance proves OCR PDF generalization!).

---

## 4. Remaining Honest Coverage Gaps

1. **Lack of Authentic Real-World OCR Document PII Benchmarks:** Publicly compliant PII datasets (`Nemotron-PII`, `Gretel Finance`, `OpenPII`) are overwhelmingly **clean LLM/synthetic text**. Real-world scanned invoices/resumes/letters with authentic layout-induced OCR line breaks remain unavailable publicly due to privacy/GDPR/DPDP laws.
2. **Indian Identifiers (`AADHAAR`, `PAN`, `UPI_ID`):** Absent from clean US/EU/global document corpora; Phase 2 must rely on hybrid deterministic rules plus conditional Hinglish/Indian synthetic stress sets rather than claiming production Indian-KYC precision.
3. **Genuine Unmasked Resumes & Financial Statements:** Rejected scraped datasets (`Dataturks`) due to privacy/consent violations; synthetic persona-grounded `Nemotron-PII` resumes/applications safely substitute for training without exposing real citizens.
