# DocuSafe AI — Stage 1 Final Evaluation & Completion Report (Phase 1.7.4)

> **Stage 1 Final Outcome:** **`PARTIAL GO` (Hardened Local Stage 1 System; `v2` Kept Default Active, `v3` Preserved as Verified Experimental Candidate)**
> **Protocol Lock Commit:** `95d8ca5` ([docs/v3_final_evaluation_protocol.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/v3_final_evaluation_protocol.md), frozen BEFORE untouched fresh or historical test evaluation).

---

## 1. Pre-Evaluation Integrity & Parity Verification

| Artifact | Verified SHA-256 | Match |
| --- | --- | --- |
| Active Manifest (`models/active_model.json`) | Active `v2` (`4f22cd9f...` logical config hash) | Verified |
| V1 Pipeline (`models/logistic_regression_pipeline.joblib`) | `f3ea2465833ffbdc4e48bf2b7ff74f95135de078c0ed1c1e08ecb5fb687c9e98` | Verified |
| V2 Pipeline (`models/v2/logistic_regression_ts_pipeline.joblib`) | `58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da` | Verified |
| V2 Similarity (`models/v2/similarity_index.joblib`) | `0045691d853fc3d79c737d6fd3980a1e498ce3f9d85853e3e0a245a14acf6553` | Verified |
| V2 Rejection Config (`models/v2/rejection_config.json`) | `d81b21feaec0f385a317f206e4e1bb69d6d85f4bb4acc7c76b85d8491f79ecbb` | Verified |
| V3 Pipeline (`models/v3/v3_calibrated_pipeline.joblib`) | `929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c` | Verified |
| V3 Similarity (`models/v3/v3_similarity_index.joblib`) | `ec16854397a7f3bafed5540c09af5a592cde0b58e45feb9eb6091d56fd9ee677` | Verified |
| V3 Rejection Config (`models/v3/rejection_config.json`) | `9a5c8c1da29c6b22cd67d5a2735d3799c58cb7f7b405b73ece9306a7338718b6` | Verified |
| Fresh Eval Manifest (`E:/DocuSafe_Data_V3/processed/fresh_eval_manifest.json`) | `2ee47b009ff366cbe9333df540ea8c6a706d1cafeb212258b6424ee0fd2bf818` | Verified |
| V3 Splits (`E:/DocuSafe_Data_V3/processed/splits.csv`) | `727b97c9cd17ef0905bf3b9677189bebedac919f5efd8117004175923272cbd7` | Verified |

### Pre-Test Dev Discrepancy Resolution & Inference Optimization
1. **`98.84%` vs `98.06%` Known Dev Accuracy Discrepancy (`n=258`):** Pure `SigmoidCalibratedPipeline.predict()` scored `255/258 = 98.84%`, whereas runtime `predict_v3_batch()` scored `253/258 = 98.06%` candidate accuracy because two legitimate `ICDAR2019-SROIE` dev receipts (`rec_00286`, `rec_00283`) correctly triggered the runtime quality gate (`insufficient_text`) before linear inference.
2. **V3 Latency Optimization (`ml/predict_v3.py`, no retraining/no artifact modification):** Eliminated duplicate FeatureUnion TF-IDF transformations across feature prediction and text similarity slices, and precomputed load-time transposed CSR per-class slices (`_class_train_T`) and dense `_centroids_T` inside `load_verified_v3_predictor()`.
   - Dev (`n=389`) single-document latency improved from `101.70 ms` (`P95 = 228.54 ms`) to **`22.03 ms`** (`median = 11.78 ms`, `P95 = 78.01 ms`) with `0` label/rejection mismatches and `0.00e+00` max numerical difference.

---

## 2. Fresh Independent Evaluation (`E:/DocuSafe_Data_V3`, `n = 262`)

Dataset composition: `test_fresh_genuine = 104` (`Receipt = 44`, `Letter = 30`, `Form = 30`), `test_fresh_synthetic = 40` (`Invoice = 40`), `unknown_test_fresh = 118` (`theatticusproject/cuad = 50`, `Panhapich/bank-statement = 35`, `jordanparker6/publaynet = 33`). Note that genuine `Resume` and genuine `Invoice` are absent from the fresh set.

| Metric | Version 2 (`v2`) | Version 3 (`v3`) | Delta (`V3 - V2`) | 95% Group-Bootstrap CI |
| --- | ---: | ---: | ---: | --- |
| **Fresh Open-Set Accuracy (`n=262`)** | `51.15%` (`134/262`) | **`90.84%`** (`238/262`) | **`+39.69 pp`** | `[+32.96, +46.25 pp]` |
| **Fresh Genuine End-to-End (`n=104`)** | `68.27%` (`71/104`) | **`100.00%`** (`104/104`) | **`+31.73 pp`** | — |
| Fresh Genuine Runtime Candidate (`n=104`) | `75.00%` (`78/104`) | **`100.00%`** (`104/104`) | `+25.00 pp` | — |
| Fresh Synthetic Invoice E2E (`n=40`) | `32.50%` (`13/40`) | **`100.00%`** (`40/40`) | **`+67.50 pp`** | — |
| Combined Fresh Known Acceptance (`n=144`) | `77.78%` (`112/144`) | **`100.00%`** (`144/144`) | `+22.22 pp` | — |
| Combined Fresh Accepted Known Accuracy | `75.00%` (`84/112`) | **`100.00%`** (`144/144`) | `+25.00 pp` | — |
| **Fresh Combined Known E2E (`n=144`)** | `58.33%` | **`100.00%`** | **`+41.67 pp`** | `[+32.68, +51.41 pp]` |
| **Fresh Unknown Rejection (`n=118`)** | `42.37%` (`50/118`) | **`79.66%`** (`94/118`) | **`+37.29 pp`** | `[+27.97, +45.78 pp]` |
| Fresh Unknown False Acceptance (`n=118`) | `57.63%` (`68/118`) | **`20.34%`** (`24/118`) | `-37.29 pp` | — |
| Known ECE / NLL (`n=144`) | `0.1662` / `0.6686` | **`0.0058`** / **`0.0060`** | `-0.1604` / `-0.6626` | — |
| Known vs Unknown AUROC (`Conf` / `Conf*Sim`) | `0.6113` / `0.6242` | **`0.9506`** / **`0.9986`** | `+0.3393` / `+0.3744` | — |
| Single-Doc Fresh Avg / P95 Latency | `22.40 ms` / `71.33 ms` | `34.68 ms` / `117.35 ms` | `+12.28 ms` | — |

### Source-Specific Fresh Breakdown (`n = 262`)

| Fresh Source Dataset | Class / Role | Origin | Exposure Type | V2 Metric | V3 Metric | V3 Errors |
| --- | --- | --- | --- | ---: | ---: | --- |
| `jsdnrs/ICDAR2019-SROIE` (`n=44`) | Receipt (E2E) | Genuine | Familiar source test split | `84.09%` (`97.73%` closed) | **`100.00%`** | `0` |
| `mathieu1256/FATURA2-invoices` (`n=40`) | Invoice (E2E) | Synthetic | Held-out templates & test split | `32.50%` (`67.50%` closed) | **`100.00%`** | `0` |
| `FEC Advisory Opinions` (`n=30`) | Letter (E2E) | Genuine | Temporal 2023–2026 & requester holdout | `13.33%` (`16.67%` closed) | **`100.00%`** | `0` |
| `U.S. IRS Public Blank Forms` (`n=30`) | Form (E2E) | Genuine | Held-out root form families | `100.00%` | **`100.00%`** | `0` |
| `theatticusproject/cuad` (`n=50`) | Unknown Rej | Genuine | Unseen Unknown source | `12.00%` | **`84.00%`** | `8 FA` (`7 Form, 1 Letter`) |
| `Panhapich/bank-statement` (`n=35`) | Unknown Rej | Synthetic | Unseen Unknown source | `51.43%` | **`77.14%`** | `8 FA` (`8 Receipt`) |
| `jordanparker6/publaynet` (`n=33`) | Unknown Rej | Genuine | Unseen Unknown source | **`78.79%`** | `75.76%` | `8 FA` (`7 Form, 1 Receipt`) |

---

## 3. Historical Benchmark Comparison (`n = 373` incl. `ResumeBench = 7`)

| Metric | Version 2 (`v2`) | Version 3 (`v3`) | Delta (`V3 - V2`) |
| --- | ---: | ---: | ---: |
| Historical Open-Set Accuracy (`n=373`) | **`80.70%`** (`301/373`) | `62.47%` (`233/373`) | `-18.23 pp` |
| Historical Genuine Known E2E (`n=102`) | `89.22%` (`91/102`) | **`90.20%`** | `+0.98 pp` |
| **Historical Synthetic Known E2E (`n=186`)** | **`86.02%`** (`160/186`) | `50.00%` (`93/186`) | **`-36.02 pp` (Gate #8 FAIL)** |
| Historical Unknown Rejection (`n=85`) | **`58.82%`** (`50/85`) | `56.47%` (`48/85`) | `-2.35 pp` |
| `Careerflow/ResumeBench` (`n=7` genuine PDFs) | **`100.00%`** (`7/7`, mean conf `1.0000`) | **`100.00%`** (`7/7`, mean conf `0.9959`) | `0.00 pp` |

**Failure Root Cause on `test_synthetic` (`Gate #8`):** Inside `test_synthetic`, `123` degraded invoices come from unseen `drew-ipp` synthetic scans. Because `v3` trained on `katanaml` + clean `FATURA2` invoices and tightened `min_max_train_similarity` (`0.24`), `v3` misclassified `44/123` degraded `drew-ipp` invoices as `Receipt` in closed set (`64.23%` Invoice recall) and rejected `91/186` synthetic known docs (`48.92%` false rejection). `v3` achieved `97.89%` accuracy on the synthetic items it *did* accept (`93/95`), confirming safe abstention behavior rather than confident wrong predictions, but still violated frozen Gate #8 (`>= -5.0 pp`).

*(Note on the original real-world college fee receipt trigger from Phase 1.7.1: per repository privacy policy and [docs/real_world_failure_analysis.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/real_world_failure_analysis.md), that third-party personal receipt was never stored on disk and was not fabricated.)*

---

## 4. Promotion Gate Verification & Final Model Selection Decision

| # | Frozen Criterion | Threshold | Actual | Result |
| --- | --- | --- | --- | --- |
| 1 | Fresh Open-Set Accuracy delta | `>= +3.0 pp` | `+39.69 pp` | PASS |
| 2 | Fresh Unknown Rejection delta | `>= +5.0 pp` | `+37.29 pp` | PASS |
| 3 | Fresh Genuine Closed-Set no regression | `>= -3.0 pp` | `+25.00 pp` | PASS |
| 4 | Fresh Genuine E2E no regression | `>= -3.0 pp` | `+31.73 pp` | PASS |
| 5 | Fresh Known Acceptance | `>= 85.0%` | `100.00%` | PASS |
| 6 | Fresh Accepted Known Accuracy | `>= 95.0%` | `100.00%` | PASS |
| 7 | Historical Genuine E2E no regression | `>= -5.0 pp` | `+0.98 pp` | PASS |
| 8 | Historical Synthetic E2E no regression | `>= -5.0 pp` | **`-36.02 pp`** | **FAIL** |
| 9 | No severe per-class collapse (Fresh/Hist) | Verified | Verified | PASS |
| 10 | CPU latency & RAM suitability | `< 100 ms` avg, low RAM | `34.68 ms` avg, `299.42 MiB` eval RSS | PASS |
| 11 | SHA-256 integrity & serialization | Verified | All hashes match | PASS |
| 12 | API integration & hardening | Complete | Tested + live uvicorn verified | PASS |

**Final Decision:** Retain **`v2`** as the active default model in [models/active_model.json](file:///c:/Users/DELL/Desktop/RAG%20Project/models/active_model.json), preserve **`v3`** cleanly under `models/v3/` as an opt-in verified experimental candidate, support manifest-driven `v2`/`v3` switching + rollback via [ml/manage_active_model.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/manage_active_model.py), and deploy all Phase 1.7.4 API hardening fixes cleanly in production code.

---

## 5. Artifacts & Plots Generated (`models/final_evaluation/`)

- JSON Reports: `fresh_evaluation_results.json`, `fresh_document_predictions.json`, `historical_benchmark_results.json`, `v2_vs_v3_final_comparison.json`
- Visual Plots (9 PNGs): `v2_vs_v3_performance_comparison.png`, `fresh_genuine_confusion_matrix.png`, `fresh_synthetic_confusion_matrix.png`, `historical_v3_confusion_matrix.png`, `roc_and_latency_comparison.png`, `source_specific_fresh_performance.png`, `calibration_reliability_diagrams.png`, `unknown_rejection_comparison.png`, `risk_coverage_curve.png`

---

## 6. Stage 1 Residual Limitations & Stage 2–6 Recommendations

1. **Dataset Coverage Gaps:** Genuine real-world `Invoice`, genuine training `Resume` (>7 docs), medical receipts, and institutional fee receipts remain unavailable due to third-party licensing/privacy boundaries.
2. **Domain Shift Tradeoff:** `v2` fails heavily on modern unseen distributions (`51.15%` fresh open-set, `13.33%` modern FEC letters), whereas `v3` fails on degraded synthetic `drew-ipp` scans (`50.00%` historical synthetic). Future Stage 1 maintenance (or Stage 2+ hybrid routing) should add synthetic camera-degradation augmentation for `v3` invoices or lightweight OCR noise adaptation.
3. **Tabular Unknown False Acceptances:** Even `v3` still accepts `22.86%` (`8/35`) of synthetic bank statements as `Receipt` and `24.24%` (`8/33`) of PubLayNet academic/layout pages (`7 Form, 1 Receipt`), confirming the need for layout/semantic transformer stages (Stage 2–3) and human review flags.
4. **Public Deployment Guardrails:** Currently a local single-worker academic server (`127.0.0.1:8000`); public hosting requires auth, HTTPS/TLS termination, distributed rate limiting, audit logging, and license clearance.
