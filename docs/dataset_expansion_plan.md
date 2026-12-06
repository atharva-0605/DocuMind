# DocuSafe AI — Phase 1.7.1: Targeted Dataset Expansion & Fresh Evaluation Plan

> **Status & Scope:** Planning deliverable only (zero bulk downloads performed; `E:/DocuSafe_Data_V2` remains `1,402` raw / `1,326` partitioned documents on drive `E:` with **`40.82 GiB` free space** out of `48.83 GiB`). Non-commercial academic/portfolio scope.

---

## 1. Final Research Decision: `PARTIAL GO`

- **Verdict:** **`PARTIAL GO`** — Meaningful, verified dataset expansion IS achievable for **`Receipt`**, **`Letter`**, **`Form`**, and **`Unknown`** (enabling both stronger source generalization and genuinely fresh untouched independent evaluation partitions for those categories).
- **Critical Unresolved Gaps:** **Zero verified, selectively downloadable, genuine English `Invoice` or genuine anonymized full-document `Resume` datasets** were identified across public repositories without encountering synthetic generators, PII violations, commercial-license blocks, or monolithic archive restrictions. Further **Receipt subtype gaps** (educational fee receipts, hospital/medical payment receipts) also remain unavailable publicly due to FERPA/HIPAA privacy restrictions.

---

## 2. Candidate Dataset Verification Matrix (14 Serious Candidates Audited)

*(All metadata, licenses, splits, and sizes verified directly via Hugging Face API, `datasets-server`, SEC EDGAR EFTS API, IRS `irs.gov`, GitHub API, and upstream documentation during Phase 1.7.1.)*

| # | Candidate Name & Direct URL | Class / Role | Origin & Subtypes Verified | Count / Formats / Lang | Upstream License & Non-Commercial Academic Permission | Access & Size (Total / Selective) | Overlap Risk & PII Status | Recommendation |
|---:|---|---|---|---|---|---|---|---|
| **1** | **ICDAR 2019 SROIE** (`jsdnrs/ICDAR2019-SROIE`, [HF](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), [RRC](https://rrc.cvc.uab.es/?ch=13)) | `Receipt` | **Genuine** scanned retail, hardware, petrol (`PETRON`), restaurant (`GERBANG ALAF`) thermal receipts (NO fee/hospital receipts) | `987` (`626 tr / 361 te`) / JPG / EN (MY) | `CC-BY-4.0` in repo `NOTICE`; ICDAR RRC academic/non-commercial allowed; verify merchant logos before public hosting | `datasets-server` Parquet; `542.9 MiB` total / **`~120 MiB`** for `250` docs; `gated=False` | Zero overlap with CORD/V1; merchant addresses/totals, rare masked card digits | **ACCEPT** (`+250` genuine) |
| **2** | **CORD v1 Unused Split** (`Voxel51/consolidated_receipt_dataset`, [HF](https://huggingface.co/datasets/Voxel51/consolidated_receipt_dataset)) | `Receipt` *(supplement)* | **Genuine** Indonesian/English cafe & retail POS receipts | `~900` unused (`1,000` total) / JPG / EN+ID | `CC-BY-4.0` (commercial & academic allowed with attribution) | HF direct/Parquet; **`~40 MiB`** for `100` docs | **Existing V1 source** (dedup strictly vs existing `100`; do NOT count as new source) | **ACCEPT (Secondary)** (`+100` genuine, train/val only) |
| **3** | **WildReceipt** (`podbilabs/wildreceipt-donut`, [OpenMMLab](https://github.com/open-mmlab/mmocr)) | `Receipt` | **Genuine** in-the-wild receipts (`1,267 tr / 472 te`) | `1,739–1,740` / JPG / EN | **Upstream license `N/A`** (web search-engine scraped; mirrors list conflicting `Apache-2.0` vs `None`) | `167.2 MiB` | Unverified upstream scraping rights | **REJECTED (Unverified License)** |
| **4** | **`useKled/utility-bills`** ([HF](https://huggingface.co/datasets/useKled/utility-bills)) | `Invoice`/`Receipt` | Utility statements | Unverified | `license: other`, `gated: "manual"` | Blocked | Cannot verify without manual gate approval | **BLOCKED / REJECTED** |
| **5** | **`devpatel18042004/receipts-invoices-bank-statements`** ([HF](https://huggingface.co/datasets/devpatel18042004/receipts-invoices-bank-statements)) | `Invoice`/`Receipt`/`Unknown` | Unverified `50k/50k/50k` image dump | `150,000` / unverified | **No declared license**; third-party monolithic `dataset.rar` | Monolithic `.rar` | Unverified origin, license, & PII | **REJECTED** |
| **6** | **FATURA2** (`mathieu1256/FATURA2-invoices`, [Zenodo 10371464](https://zenodo.org/records/10371464), [HF](https://huggingface.co/datasets/mathieu1256/FATURA2-invoices)) | `Invoice` *(synthetic only)* | **Synthetic** (`10,000` rendered from **`50` annotated templates**) | `10,000` (`8,600 tr / 1,400 te`) / JPG / EN | `CC-BY-4.0` (academic & commercial allowed with attribution) | `datasets-server` Parquet; `567.7 MiB` total / **`~25 MiB`** for `120` docs | Distinct from `katanaml`/`drew-ipp`/`AyoubChLin`; synthetic text only (zero PII) | **OPTIONAL SYNTHETIC ONLY** (`+120` train/test_syn, NOT genuine) |
| **7** | **High-Quality Invoice Images OCR** (`Voxel51/high-quality-invoice-images-for-ocr`, [HF](https://huggingface.co/datasets/Voxel51/high-quality-invoice-images-for-ocr)) | `Invoice` *(synthetic only)* | **Synthetic** computer-generated tabular invoices (Kaggle port) | `8,106` (`train` only) / JPG / EN | `ODbL` | `datasets-server`; `2,263.5 MiB` total / **`~45 MiB`** for `80` docs | Synthetic only; zero PII | **OPTIONAL SYNTHETIC ONLY** (`+80` train supplement, NOT genuine) |
| **8** | **DeepForm** (`jstray/deepform`, [GitHub](https://github.com/jstray/deepform)) | `Invoice` | **Mixed Genuine** FCC political TV ad buy disclosures, orders, contracts & invoices | `9,018+` / PDF / EN | **No OSS license (`None` on GitHub API)**; FCC public disclosures | Custom clone (`114 MiB`) + PDF downloader | Mixed non-invoice ad disclosure forms; unclear repo license | **REJECTED** |
| **9** | **OpenResume** ([IEEE BigData 2024](https://doi.org/10.1109/BigData62323.2024.10825519) / Zenodo) | `Resume` | `301` DP-anonymized + `3,000` synthetic career sequences | `3,301` records / JSON/tabular (not PDF/doc prose) | Research paper release (Zenodo API timed out) | Structured tuples only | **Not full-document resumes** for OCR/text classification | **REJECTED (Schema Mismatch)** |
| **10** | **`datasetmaster/resumes`** ([HF](https://huggingface.co/datasets/datasetmaster/resumes)) | `Resume` | Structured JSON parsed real+synthetic resumes | `4,817` / JSON (`14.6 MiB`) | `MIT` mirror | HF Parquet | Already rejected in `DATASETS.md`; JSON schema without consent/doc layout | **REJECTED (Repeat Exclusion)** |
| **11** | **SEC EDGAR `CORRESP` Letters** ([SEC EFTS API](https://efts.sec.gov/LATEST/search-index?forms=CORRESP)) | `Letter` | **Genuine** private-company / law-firm corporate correspondence letters to SEC | `1,664` in Jan–Mar 2024 (`1000s` total) / PDF / EN | **U.S. Public Domain (`17 U.S.C. § 105`)** — unrestricted | Selective individual SEC EDGAR HTTP (`~15 MiB` for `80` PDFs) | Distinct author domain vs existing SEC `UPLOAD` staff letters; corporate office contacts only | **ACCEPT** (`+80` genuine) |
| **12** | **U.S. IRS Public Blank Forms** ([`irs.gov/pub/irs-pdf/`](https://www.irs.gov/forms-instructions)) | `Form` | **Genuine** blank federal tax/compliance forms (`W-4`, `W-9`, `SS-4`, `1040`, `1099`, etc.) | `100s` public PDFs / PDF / EN | **U.S. Public Domain (`17 U.S.C. § 105`)** — unrestricted | Direct selective HTTP PDF (`~20 MiB` for `65` distinct forms) | Zero template overlap with OPM `SF`/`OF` HR forms; blank PDFs (zero PII) | **ACCEPT** (`+65` genuine) |
| **13** | **FUNSD** (`nielsr/funsd`, [Official](https://guillaumejaume.github.io/FUNSD/)) | `Form` | **Genuine** noisy scanned archival forms (`149 tr / 50 te`) | `199` / PNG / EN | EPFL-LTS5 **non-commercial research only**; underlying images from RVL-CDIP (UCSF archival limits) | `datasets-server`; `16.0 MiB` total | Historical 1980s scans; UCSF no-redistribution restriction | **CONDITIONAL (Academic Fallback)** — prefer clean IRS PDFs first; use locally only if needed |
| **14a** | **CUAD Commercial Contracts** (`theatticusproject/cuad`, [HF](https://huggingface.co/datasets/theatticusproject/cuad)) | `Unknown` | **Genuine** SEC-filed commercial contracts (affiliate, IP, license, hosting agreements) | `510` PDFs / PDF / EN | **`CC-BY-4.0`** (The Atticus Project) | Selective individual PDFs (`~15 MiB` for `80` PDFs; `< 20` pages filter) | Non-DocLayNet; hard financial/legal Unknowns | **ACCEPT** (`+80` genuine Unknown) |
| **14b** | **Bank Statement Structure Recognition** (`Panhapich/bank-statement-structure-recognition`, [HF](https://huggingface.co/datasets/Panhapich/bank-statement-structure-recognition)) | `Unknown` | **Synthetic** tabular bank statements (dates, balances, credits/debits) | `15,120` / JPG / EN | **`MIT`** | `datasets-server` selective (`~20 MiB` for `60` imgs) | Non-DocLayNet; hard financial Unknown resembling Invoices/Receipts | **ACCEPT** (`+60` Unknown probe) |
| **14c** | **PubLayNet (`jordanparker6/publaynet`) & SEC `10-K` Reports** ([HF](https://huggingface.co/datasets/jordanparker6/publaynet), [SEC](https://efts.sec.gov/LATEST/search-index?forms=10-K)) | `Unknown` | **Genuine** PubMed open-access scientific articles & SEC `10-K` corporate annual reports | `27,385` PubLayNet + `2,289` SEC 10-K / JPG & PDF / EN | `CDLA-Permissive-1.0` (PubLayNet) + `17 U.S.C. § 105` (`10-K`) | Selective `datasets-server` + SEC HTTP (`~20 MiB` for `60` docs; do NOT download `104 GB` full archive) | Non-DocLayNet; broad academic & financial report diversity | **ACCEPT** (`+60` genuine Unknown) |

*(Repeated exclusions preserved without re-downloading: `RVL-CDIP`, `DocILE`, `FUNSD` archival privacy/fair-use limits noted above, `opensporks/resumes`, `d4rk3r/resumes-raw-pdf`, `srbhr/Resume-Project-Dataset`, `yashpwr/resume-ner-training-data`, `Careerflow/ResumeBench` commercial full pack.)*

---

## 3. Targeted Expansion Plan & Partition Allocation

All **`1,326` existing Phase 1.3–1.6 partitions stay completely frozen and untouched**. New additions are partitioned strictly into **expansion train/dev** and **fresh independent test** splits respecting official dataset boundaries (`train` / `test`):

| Class | Recommended Verified Sources | Origin | Target Add | Proposed Allocation (`train_exp / val_exp / test_fresh`) | Est. Download | Est. OCR Effort | Expected Generalization Impact |
|---|---|---|---:|---|---:|---|---|
| **Receipt** | `jsdnrs/ICDAR2019-SROIE` + `CORD` unused (train/dev) | Genuine | **+350** | `SROIE` train -> `200 tr / 50 val_fresh`; `SROIE` test -> **`50 test_fresh_genuine`**; `CORD` unused -> `50 tr` *(deduped)* | `~160 MiB` | `350` JPGs (`~4 min` OCR) | High boost on genuine English commercial/retail/service receipts & noisy scans |
| **Invoice** | `mathieu1256/FATURA2-invoices` (`50` templates) + `Voxel51/hq-invoice` *(optional synthetic only)* | **Synthetic** | **+200** *(syn)* | `FATURA2` train -> `80 tr`; `FATURA2` test -> `40 test_fresh_synthetic`; `Voxel51/hq` -> `80 tr` | `~70 MiB` | `200` JPGs (`~2.5 min` OCR) | Adds 50+ template styles; **still ZERO genuine Invoice validation/test coverage** |
| **Resume** | *None verified beyond existing `7` ResumeBench test PDFs* | Blocked | **+0** | Keep `7` `Careerflow/ResumeBench` locked in `test_genuine`; document genuine Resume training/val gap | `0 MiB` | `0` | Prevents privacy/license violations; honest blocker reported |
| **Letter** | `SEC EDGAR CORRESP` (2024 company response letters) | Genuine | **+80** | `35 tr / 15 val_fresh /` **`30 test_fresh_genuine`** | `~15 MiB` | Native PDFs (`< 15s`) | Breaks SEC-staff-only formatting; adds diverse corporate & legal counsel letters |
| **Form** | `U.S. IRS Public Blank PDFs` (`irs.gov/pub/irs-pdf/`) | Genuine | **+65** | `25 tr / 10 val_fresh /` **`30 test_fresh_genuine`** | `~20 MiB` | Native PDFs (`< 15s`) | Non-OPM tax & compliance forms (`W-4`, `W-9`, `SS-4`, `1099`, etc.) |
| **Unknown** | `theatticusproject/cuad` (`80`), `Panhapich/bank-stmt` (`60` syn), `PubLayNet` (`30`), `SEC 10-K` (`30`) | Mixed (`140` gen, `60` syn) | **+200** | `80 unknown_val_fresh` + **`120 unknown_test_fresh`** *(eval-only)* | `~55 MiB` | `90` OCR imgs + `110` PDFs (`~2 min`) | Direct hard-OOD coverage (contracts, bank statements, financial 10-K reports, articles) |
| **Total** | **6 newly verified genuine/open sources + 3 synthetic supplements** | **~635 Gen / ~260 Syn** | **+895** | **`420` new train / `155` dev-val / `320` fresh test** | **`~320 MiB`** *(well below 2 GiB cap)* | **`~9 min`** on Core i5-7200U (`2` workers) | Strong fresh test for `Receipt`, `Letter`, `Form`, `Unknown`; synthetic diversity for `Invoice` |

---

## 4. Fresh Independent Evaluation Strategy (Phase 1.7.4)

1. **Zero Contamination:** Existing `1,326` partitions (`test_genuine`, `test_synthetic`, `unknown_test`) remain archived as the Phase 1.5 historical benchmark and NEVER touch V3 training or fresh test metrics.
2. **Fresh Partition Guarantees:**
   - **Fresh Genuine Known Test (`test_fresh_genuine`, `n=110`):** `Receipt` (`50` strictly from `SROIE` official `test` split), `Letter` (`30` held-out 2024 `SEC CORRESP` companies/CIKs), `Form` (`30` held-out `IRS` form series).
   - **Fresh Synthetic Known Test (`test_fresh_synthetic`, `n=40`):** `Invoice` (`40` from `FATURA2` official `test` split / held-out templates).
   - **Fresh Unknown Test (`unknown_test_fresh`, `n=120`):** `>= 100` diverse OOD documents (`CUAD` contracts, `Panhapich` bank statements, `PubLayNet`, `SEC 10-K`) — completely disjoint from `DocLayNet` and untouched by threshold calibration.
3. **Deduplication & Leakage Controls:** Reuse `ml/preprocess.py` SHA-256 exact dedup, MinHash near-duplicate filtering (`Jaccard >= 0.85`), official split preservation, and cross-source `group_id` isolation across **all `~2,221` combined records**.
4. **Honest Evaluation Boundary:** Fresh `test_fresh_genuine` reaches `30–50` docs per class for `Receipt`, `Letter`, `Form`, and `120` for `Unknown`, while explicitly flagging **`0` fresh genuine `Invoice` and `0` fresh genuine `Resume` test docs** (and keeping the user's college fee receipt strictly outside all training/test sets).
5. **Storage & Resource Check:** Drive `E:` has **`40.82 GiB` free**; `~320 MiB` planned raw additions keep total `DATA_DIR` raw size around **`~730 MiB`** (`< 0.75 GiB`, well under the `2 GiB` limit) and require `~9` CPU minutes of OCR/preprocessing.

---

## 5. Phase 1.7.2 Pre-Acquisition Verification & Reconciled V3 Allocation Addendum

Before running any V3 downloads, upstream verification checks were performed for every candidate dataset:

### Source Permission & Quality Adjustments
1. **`SEC EDGAR CORRESP` (`Letter`) — SKIPPED & REPLACED:** Verification of SEC EFTS (`forms=CORRESP`, 2020–2024) showed `0/100` sampled filings in PDF format (CORRESP submissions are `.htm`/`.xml`), and private corporate/law-firm authorship falls outside `17 U.S.C. § 105`. Replaced with **Federal Election Commission (`FEC`) Advisory Opinions — Final Opinions** (`api.open.fec.gov`, `2,096` AOs available, verified PDF letters under `17 U.S.C. § 105` U.S. Federal Government Public Domain).
2. **`SEC EDGAR 10-K` (`Unknown`) — SKIPPED:** Private issuer filings are excluded because `theatticusproject/cuad` (`CC-BY-4.0`, verified `14/16` sampled Part I PDFs `<= 20` pages), `Panhapich/bank-statement-structure-recognition` (`MIT`), and `jordanparker6/publaynet` (`CDLA-Permissive-1.0` / PMC Open Access `CC-BY`) cleanly satisfy the entire `+200` `Unknown` target without private `10-K` copyright reliance.
3. **`Voxel51/high-quality-invoice-images-for-ocr` (`Invoice`) — REJECTED:** Sample inspection revealed `4/8` exact binary SHA-256 duplicates across consecutive rows (`0=1`, `2=3`, `4=5`, `6=7`) and zero template-family metadata. Adjusted synthetic `Invoice` expansion from `+200` to **`+120`** using only `mathieu1256/FATURA2-invoices` (`CC-BY-4.0`, `8` unique images in `8` sampled rows) partitioned with disjoint bounding-box layout template clusters across `train` (`~70%` clusters, official `train` split) and `test_fresh_synthetic` (`~30%` held-out clusters, official `test` split).
4. **`U.S. IRS Public Blank Forms` (`Form`):** Verified `135` distinct English blank `f*.pdf` forms via IRS Picklist `productNumber` queries (`17 U.S.C. § 105` Public Domain), filtering out Spanish (`*sp.pdf`/`*s.pdf`), Instructions (`i*.pdf`), Publications (`p*.pdf`), and PDFs `> 20` pages, grouped strictly by root form family (e.g., `1040` series stays in one partition).
5. **`ICDAR 2019 SROIE` & `CORD` (`Receipt`):** Verified `jsdnrs/ICDAR2019-SROIE` (`CC-BY-4.0` in repo `NOTICE`, academic/non-commercial RRC benchmark). `naver-clova-ix/cord-v2` and `Voxel51/consolidated_receipt_dataset` hit Hugging Face `datasets-server` HTTP 422 (`Scan size limit exceeded: 491.5 MB > 300 MB` Parquet row-group limit), so to honor selective non-monolithic acquisition, the `+50` `train_additional` receipt allocation was filled using unused official `train` samples from `ICDAR2019-SROIE` (`350` total: `250 train_additional`, `50 val_additional_known`, `50 test_fresh_genuine`).

### Reconciled V3 New-Document Acquisition & Partition Plan (`815` New Documents)

*(All rows and columns sum exactly; existing `1,326` eligible V2 documents in `E:/DocuSafe_Data_V2` remain completely frozen and are imported by metadata/text reference into V3 with zero re-OCR or test contamination.)*

| Class | Verified Sources (V3 Additions) | Origin | Target Add | `train_additional` | `val_additional_known` | `unknown_val_additional` | `test_fresh_genuine` | `test_fresh_synthetic` | `unknown_test_fresh` | `fresh_test` Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Receipt`** | `jsdnrs/ICDAR2019-SROIE` (`350`: `300 train split`, `50 test split`) | Genuine | **350** | 250 | 50 | 0 | 50 | 0 | 0 | **50** |
| **`Invoice`** | `mathieu1256/FATURA2-invoices` *(template-cluster isolated)* | Synthetic | **120** | 80 | 0 | 0 | 0 | 40 | 0 | **40** |
| **`Resume`** | *None verified (blocker documented)* | — | **0** | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| **`Letter`** | `FEC Advisory Opinions` (`api.open.fec.gov`, Final Opinion PDFs) | Genuine | **80** | 35 | 15 | 0 | 30 | 0 | 0 | **30** |
| **`Form`** | `U.S. IRS Public Blank Forms` (`irs.gov/pub/irs-pdf/f*.pdf`) | Genuine | **65** | 25 | 10 | 0 | 30 | 0 | 0 | **30** |
| **`Unknown`** | `theatticusproject/cuad` (`80`), `Panhapich/bank-stmt` (`60` syn), `jordanparker6/publaynet` (`60`) | Mixed (`140` Gen / `60` Syn) | **200** | 0 | 0 | 80 | 0 | 0 | 120 | **120** |
| **Total** | **7 Newly Verified/Supplemented Sources** | **635 Gen / 180 Syn** | **815** | **390** | **75** | **80** | **110** | **40** | **120** | **270** |

### Executed V3 Acquisition & Preprocessing Results (`E:/DocuSafe_Data_V3`)
During execution, `IRS Blank Forms` raw acquisition was topped up (`+10` blank forms -> `75` raw acquired) to compensate cleanly for `8` form-family cross-split exclusions (`f4506` series) and `4` non-English form exclusions so `test_fresh_genuine` reached the exact **`>= 30`** `Form` floor:
- **New Raw Acquired:** **`825`** (`143.07 MiB`, zero collector failures) -> **`796`** newly eligible (`29` excluded: `12 empty_text`, `8 v3_group_cross_split`, `7 non_english_language`, `1 insufficient_text`, `1 v2_exact_text_duplicate`).
- **Combined V3 Dataset:** **`2,227`** manifest rows (`1,402` V2 preserved + `825` V3 new) -> **`2,122`** eligible (`1,326` V2 locked + `796` V3 new) + `105` excluded (`76` V2 + `29` V3).
- **Fresh Independent Test Totals (`262`):** `test_fresh_genuine = 104` (`Receipt: 44`, `Letter: 30`, `Form: 30`), `test_fresh_synthetic = 40` (`Invoice: 40`), `unknown_test_fresh = 118` (`CUAD`, `Panhapich`, `PubLayNet`).
- **Additional Dev Partitions:** `train_additional = 380` (`Receipt: 242`, `Invoice: 80`, `Letter: 35`, `Form: 23`), `val_additional_known = 74` (`Receipt: 50`, `Letter: 15`, `Form: 9`), `unknown_val_additional = 80`.
