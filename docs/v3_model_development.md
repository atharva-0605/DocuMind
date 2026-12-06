# DocuSafe AI — Phase 1.7.3: Version 3 Model Development & Reliability Report

> **Scope & Preservation Notice:** Phase 1.7.3 developed and froze candidate **Version 3** under `models/v3/` using strictly training (`1,098`) and development (`258` known + `131` Unknown) partitions from `E:/DocuSafe_Data_V3`. Historical (`373`) and fresh (`262`) independent test partitions were never evaluated or inspected. Version 1 (`models/`), Version 2 (`models/v2/`), `models/active_model.json` (`active_model_version: "v2"`), `E:/DocuSafe_Data_V2`, and FastAPI code remain completely unmodified.

---

## 1. Phase 1.7.2 Discrepancy Resolution & Verified V3 Partitions

- **20-Document Extraction Reporting Discrepancy Resolved:** All `825` newly acquired V3 raw files extracted cleanly (`status="ok"`, raw extraction methods: `ocr_image = 590`, `native_pdf = 223`, `hybrid_pdf = 11`, `ocr_pdf = 1`; sum = `825`). The previously reported `805` sum in Phase 1.7.2 counted documents *after* `evaluate_text_quality()` excluded `20` extracted documents (`12` `ocr_image` `empty_text`, `3` `ocr_image` `non_english_language`, `1` `ocr_image` `insufficient_text`, `4` `native_pdf` `non_english_language`), before `9` deduplication/cross-split exclusions left `796` eligible additions. Reporting in `ml/preprocess_v3.py` and `E:/DocuSafe_Data_V3/processed/integrity_report.json` now separates raw (`825`), quality-passed (`805`), and eligible (`796`) counts without altering any partition CSV.
- **Verified Partition Counts (`2,122` Eligible Combined):**
  - **Training (`1,098` = `718` V2 + `380` V3):** `Invoice = 174`, `Receipt = 365`, `Resume = 188`, `Letter = 206`, `Form = 165`.
  - **Known Development (`258`):** `validation_genuine = 95`, `validation_synthetic = 89`, `val_additional_known = 74` (`169` combined genuine, `89` synthetic). Genuine `Invoice` and genuine `Resume` development data remain unavailable (`0` samples).
  - **Unknown Development (`131`):** `unknown_val = 51` (`DocLayNet`), `unknown_val_additional = 80` (`CUAD = 30`, `PubLayNet = 25`, `Panhapich Bank = 25`).
  - **Excluded Held-Out Test Pools (Untouched):** Historical (`373`: `102` gen / `186` syn / `85` unk) + Fresh (`262`: `104` gen / `40` syn / `118` unk).

---

## 2. Training-Only EDA & Native PDF Quality Diagnostic

- **Structural Signals & Shared Class Vocabulary (`n=1,098` train):** Line breaks (`\n`) are preserved across `1,098/1,098` (`100%`) training texts (median line counts: `Receipt = 27`, `Invoice = 37`, `Letter = 46`, `Resume = 50`, `Form = 66`). Heavy vocabulary overlap exists between `Receipt` vs. `Form` (`tax`: `0.76` vs `0.75`, `total`: `0.90` vs `0.73`), `Invoice` vs. `Receipt` (`invoice`: `1.00` vs `0.47`), and `Letter` vs. `Form` (`form`: `0.78` vs `0.97`), confirming naive single-keyword rules fail.
- **24-PDF Native vs. OCR Quality Check:** Across `24` sampled train/dev `native_pdf` docs (`IRS`, `FEC`, `SEC UPLOAD`, `Fed SR`, `OPM`, `Company-v2`), PyMuPDF native text and Tesseract OCR achieved `0.9653` mean token Jaccard (`0` Unicode replacement chars `\ufffd`, `20/24` V2 native accuracy = `20/24` V2 OCR accuracy; all `4` errors were unseen `FEC AO` domain shift, not text corruption). A general replacement-char / fragmentation OCR fallback heuristic is recommended as an optional Phase 1.7.4/API ingestion hardening step rather than mutating existing training/eval text extraction mid-stage.

---

## 3. Feature Groups & Controlled Candidate Comparison

Implemented in [ml/features_v3.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/features_v3.py) with fold-only fitting inside `5-fold StratifiedGroupKFold`:
- **Group A:** Word TF-IDF `(1, 2)`-grams (`max_features=20,000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`).
- **Group B:** Character `char_wb` TF-IDF `(3, 5)`-grams (`max_features=25,000`, `min_df=2`, `sublinear_tf=True`).
- **Group C:** Early-Text / Heading TF-IDF (`EarlyTextExtractor(max_lines=10, max_words=120)`, max `6,000` word `(1,2)`-grams).
- **Group D:** `19` domain-agnostic normalized sparse structural scalars (`DocumentStructureTransformer` + fold-fitted `MaxAbsScaler` weight `0.35`: length/line ratios, monetary/currency/date/pct/tx-ref density, repeated amounts, payment acknowledgment vs. obligation density, contact/key-value/form-field/salutation density). Zero dataset/source/path/template identifiers exist.

| Candidate (`C`, Features) | Features | 5-Fold CV Acc (`±std`) | 5-Fold CV Macro F1 | Single-Src Mean / Weighted Acc (`16` splits) | V3 Multi-Src Mean Acc (`3` splits) | V2 3-Split Protocol Mean Acc | Genuine Dev Acc (`169`) | Known Dev F1 (`258`) | Model Avg Lat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_word_char_C2.0`** *(Selected)* | 45,000 | `0.9973 ± 0.0037` | 0.9971 | **`0.5909` / `0.5519`** | **`0.7177`** | **`0.6750`** | 0.9586 | 0.9726 | 5.50 ms |
| `B_word_char_C1.0` | 45,000 | `0.9973 ± 0.0037` | 0.9971 | `0.5858` / `0.5474` | `0.7169` | `0.6716` | 0.9586 | 0.9726 | 4.90 ms |
| `B_word_char_C0.5` | 45,000 | `0.9973 ± 0.0037` | 0.9971 | `0.5827` / `0.5519` | `0.7135` | `0.6682` | 0.9586 | 0.9726 | 5.47 ms |
| `D_all_groups_C1.0` | 51,019 | `0.9982 ± 0.0022` | 0.9982 | `0.5809` / `0.5173` | `0.6984` | `0.6539` | **`0.9704`** | `0.9812` | 8.64 ms |
| `A_word_C1.0` | 20,000 | `0.9973 ± 0.0037` | 0.9971 | `0.5249` / `0.4900` | `0.6925` | `0.6657` | 0.9586 | 0.9726 | 2.82 ms |
| `C_word_head_struct_C1.0` | 26,019 | `0.9982 ± 0.0022` | 0.9980 | `0.5395` / `0.4781` | `0.6711` | `0.6741` | **`0.9763`** | **`0.9833`** | 9.74 ms |

*(Note: After `D_all_groups_C1.0` trailed `B_word_char_C1.0` on all source-held-out benchmarks, regularization variants `C=0.5` and `C=2.0` were evaluated strictly for top-1 core winner `B_word_char` -> `6` bounded configs total, completing in `34.7 min` on CPU.)*

- **Selection Rationale & Honest Source Holdout Findings:** `B_word_char_C2.0` was selected because it led **every source-held-out metric** (`+6.6 pp` mean single-source accuracy over Word-only baseline `A`, strongest 3-split multi-source accuracy `71.77%`, `93.43%` on `V3_MultiHoldout_New_and_Diverse`), zero convergence warnings, lower memory/artifact footprint, and cleaner calibrated text features. Adding Heading/Structural features (`C`/`D`) nudged same-distribution `CommonForms` dev slightly higher (`97.0–97.6%` genuine dev) *before* calibration, but slightly **degraded** unseen-source generalization (`D` `51.73%` vs `B` `55.19%` weighted single-source) because linear structural weights still over-indexed on training source layout lengths; they were therefore rejected for V3. Under extreme single-source holdout stress (`16` feasible single-source leave-one-out runs), leaving only synthetic/foreign-template generators predicts unseen synthetic invoice formats as `Receipt` (`0.0000` recall when holding out `katanaml`, `FATURA2`, or `Company_v2` invoice alone, and `0.1765` on `SEC UPLOAD` when only `Fed SR`/`FEC` remain).

---

## 4. Confidence Calibration & Unknown Rejection Findings

- **3-Method Calibration Study (Training-Only OOF + `5x4` Nested CV):**
  - `Raw LR` (`dev_all_258`): `Acc = 0.9729`, `ECE = 0.0993`, `NLL = 0.1746`, `Brier = 0.0628`, `ErrConf = 0.4030`.
  - `Temperature Scaling (T = 0.31108)` *(less aggressive than V2 `T=0.1202`)*: `Acc = 0.9729` (`0` argmax changes), `ECE = 0.0264`, `NLL = 0.0806`, `Brier = 0.0409`, `ErrConf = 0.7267`.
  - **`OOF Sigmoid Calibration` *(Selected)***: **`Acc = 0.9884`** (`+4` net genuine dev fixes on `CommonForms`), **`ECE = 0.0063`**, **`NLL = 0.0444`**, **`Brier = 0.0220`**, `Genuine Dev Acc = 0.9822`, `Synthetic Dev Acc = 1.0000`.
- **Unknown Rejection Strategy Comparison (`389` Dev Docs = `258` Known + `131` Unknown):**
  - Continuous AUROC (`Known vs. Unknown`): `max_probability = 0.8954`, `pred_max_train_similarity = 0.8867` (computed strictly in L2-normalized `Word + Char` text space), **`max_p * pred_max_sim = 0.9420`** (`AUPRC Known+ = 0.9762`, `AUPRC Unknown+ = 0.8260`).
  - Best Operating Points:
    - `A_max_probability` (`p>=0.95`): `Accept = 92.64%`, `AccAcc = 100.00%`, `UnkRej = 46.56%`, `OpenSet = 77.12%`
    - `B_prob_margin` (`p>=0.85, m>=0.05`): `Accept = 98.45%`, `AccAcc = 99.21%`, `UnkRej = 29.77%`, `OpenSet = 74.81%`
    - `C_prob_margin_sim`: `Accept = 97.67%`, `AccAcc = 99.60%`, `UnkRej = 55.73%`, `OpenSet = 83.29%`
    - **`D_class_familiarity_consensus` *(Selected)*** (`max_p>=0.65`, `margin>=0.05`, `soft_p=0.99`, `min_pred_max_sim=0.24`, `min_centroid_sim=0.12`):
      - Model-gate Dev Score (`n=258`/`131`): `Known Accept = 96.12%`, `AccAcc = 100.00%`, `UnkRej = 72.52%`, `OpenSet = 88.17%` (`10x` group bootstrap: `Accept = 0.9642 ± 0.0081`, `AccAcc = 1.0000 ± 0.0000`, `UnkRej = 0.7298 ± 0.0256`, `OpenSet = 0.8850 ± 0.0130`).
      - End-to-End `predict_v3_batch` Runtime (`258` Known + `131` Unknown, including text quality gate which filters `2` ultra-short CORD receipts as `insufficient_text`): **`Known Accept = 95.35%`**, **`Accepted Acc = 100.00%` (`246/246`)**, **`Unknown Rejection = 72.52%` (`95/131`)**, **`Open-Set Accuracy = 87.66%`**.
      - Per-Unknown Subtype Rejection: `CUAD Contracts = 90.00%` (`27/30`), `Bank Statements = 88.00%` (`22/25`), `PubLayNet = 72.00%` (`18/25`), `DocLayNet = 54.90%` (`28/51` — includes financial reports lexically closer to Forms/Letters). Per-class known acceptance: `Invoice 100%`, `Resume 100%`, `Receipt 99.09%`, `Letter 98.08%`, `Form 80.00%` (`CommonForms` diversity).

---

## 5. Fair V2 vs. V3 Development Comparison (`389` Identical Dev Docs)

| Metric (Dev `258` Known + `131` Unknown) | V2 (`models/v2/`) | V3 Candidate (`models/v3/`) | Abs Delta (`V3 - V2`) | Target Status |
|---|---:|---:|---:|---|
| **Known Closed-Set Accuracy** | 92.64% | **98.06%** | **+5.42 pp** | Improved strongly |
| **Known Macro F1-Score** | 92.95% | **98.67%** | **+5.72 pp** | Improved strongly |
| **Genuine Known Accuracy (`169`)** | 88.76% | **97.04%** | **+8.28 pp** | Exceeds `~95%` target |
| **Synthetic Known Accuracy (`89`)** | 100.00% | **100.00%** | `0.00 pp` | Maintained |
| **Known Acceptance Rate (`258`)** | 94.19% | **95.35%** | **+1.16 pp** | Exceeds `>= 90%` target |
| **Accepted Known Accuracy** | 93.83% | **100.00%** | **+6.17 pp** | Exceeds `>= 95%` target |
| **Unknown Rejection Rate (`131`)** | 54.96% | **72.52%** | **+17.56 pp** | Improved (+17.6 pp), below `90%` target (`DocLayNet` OOD gap) |
| **Unknown False Acceptance Rate** | 45.04% | **27.48%** | **-17.56 pp** | Reduced markedly |
| **Open-Set Accuracy (`389`)** | 77.12% | **87.66%** | **+10.54 pp** | Improved strongly |
| **ECE / NLL / Brier** | 0.0599 / 0.2442 / 0.1273 | **0.0078 / 0.0569 / 0.0282** | `-0.0521` / `-0.1873` / `-0.0991` | Strong calibration gain |
| **`FEC Advisory Opinions` (`Letter`, `n=15`)** | 6.67% | **100.00%** | **+93.33 pp** | Domain gap resolved |
| **Latency (Avg / P95 single-doc end-to-end)** | 16.03 / 45.67 ms | 101.70 / 228.54 ms | `+85.67 ms` | Slightly over `< 100 ms` target (`char_wb` + familiarity) |
| **Artifact Binary Size (`joblib` total)** | 2.62 MiB | 16.06 MiB | `+13.44 MiB` | Compact CPU footprint |

---

## 6. Frozen Artifacts (`models/v3/`) & Phase 1.7.4 Protocol

- Saved & SHA-256-indexed under `models/v3/` ([candidate_manifest.json](file:///c:/Users/DELL/Desktop/RAG%20Project/models/v3/candidate_manifest.json), [rejection_config.json](file:///c:/Users/DELL/Desktop/RAG%20Project/models/v3/rejection_config.json)) and callable via [ml/predict_v3.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/predict_v3.py); `models/active_model.json` remains pinned to **Version 2**.
- **Phase 1.7.4 Protocol:** Evaluate the frozen Version 3 predictor once against the untouched historical (`373`) and fresh (`262`: `test_fresh_genuine = 104`, `test_fresh_synthetic = 40`, `unknown_test_fresh = 118`) test partitions without modifying any thresholds, alongside evaluating genuine `Invoice`/`Resume`/fee-receipt caveats prior to deciding whether to switch active API serving from Version 2 to Version 3.
