# DocuSafe AI — Phase 1.7.4 Frozen Evaluation & Final Model Selection Protocol

> **Freeze Rule:** This protocol is written and committed locally **before** loading cleaned text or generating predictions on any fresh independent (`n=262`) or historical (`n=373`) test document. Frozen Version 2 (`models/v2/`) and Version 3 (`models/v3/`) model weights, calibration parameters, similarity indices, and rejection thresholds remain completely unmodified throughout evaluation.

---

## 1. Verified Pre-Evaluation Model & Dataset Fingerprints

- **Active Model Manifest (`models/active_model.json`):** `active_model_version = "v2"` (`sha256: 247ec7ab2fa48b0b23c05ab1779ba38c2d1451cab2992af58817fc19fe2e31e5`).
- **Version 1 Reference Checksums (`models/`):**
  - `logistic_regression_pipeline.joblib`: `f3ea2465833ffbdc4e48bf2b7ff74f95135de078c0ed1c1e08ecb5fb687c9e98`
- **Version 2 Frozen Artifacts (`models/v2/`):**
  - `logistic_regression_ts_pipeline.joblib`: `58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da`
  - `similarity_index.joblib`: `0045691d853fc3d79c737d6fd3980a1e498ce3f9d85853e3e0a245a14acf6553`
  - `rejection_config.json`: `d81b21feaec0f385a317f206e4e1bb69d6d85f4bb4acc7c76b85d8491f79ecbb` (`config_sha256: 4f22cd9f2630f5d65c23cb7a36b18c69be9906e0b69bed3bb92e2a798d37335e`)
  - V2 Policy (`T=0.120224`, `Word TF-IDF 20k + LR C=1.0`): `max_prob=0.70`, `margin=0.05`, `soft_prob=0.95`, `min_max_train_sim=0.12` (`consensus_with_prob`).
- **Version 3 Frozen Candidate Artifacts (`models/v3/`):**
  - `v3_calibrated_pipeline.joblib`: `929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c`
  - `v3_similarity_index.joblib`: `ec16854397a7f3bafed5540c09af5a592cde0b58e45feb9eb6091d56fd9ee677`
  - `rejection_config.json`: `9a5c8c1da29c6b22cd67d5a2735d3799c58cb7f7b405b73ece9306a7338718b6` (`config_sha256: 71c437445d18be7e8cc724d114578e1dadc4fd27dc85163d55c62290a07b0b44`)
  - V3 Policy (`B_word_char_C2.0`: Word `(1,2)` `20k` + `char_wb` `(3,5)` `25k`, LR `C=2.0`, OOF Sigmoid Calibration, normalized `Word+Char` similarity): `max_prob=0.65`, `margin=0.05`, `soft_prob=0.99`, `min_max_train_sim=0.24`, `min_centroid_sim=0.12` (`class_familiarity_consensus`).
- **Dataset Fingerprints (`E:/DocuSafe_Data_V3`):**
  - `manifest_v3_csv`: `7bda82b822757e40ade31a9d70446851a32b394d5241f2ba7d9c0c157b4fd6c3`
  - `documents_csv`: `2b09ef818bd8f47b8e900620562c7232f65788ce7a1f78191ba408ce5a4bd00a`
  - `splits_csv`: `727b97c9cd17ef0905bf3b9677189bebedac919f5efd8117004175923272cbd7`
  - `fresh_eval_manifest.json`: `2ee47b009ff366cbe9333df540ea8c6a706d1cafeb212258b6424ee0fd2bf818`

---

## 2. Evaluation Datasets & Exact Untouched Partition Counts

- **Fresh Independent Test Set (`n=262`):**
  - `test_fresh_genuine` (`n=104`): `Receipt = 44` (`ICDAR2019-SROIE` official `test` split — note SROIE `train` was used in V3 training), `Letter = 30` (`FEC Advisory Opinions` 2023–2026 temporal & requester holdout), `Form = 30` (`U.S. IRS Blank Forms` held-out form families). Zero genuine `Invoice` or `Resume`.
  - `test_fresh_synthetic` (`n=40`): `Invoice = 40` (`FATURA2` official `test` split + held-out layout template clusters).
  - `unknown_test_fresh` (`n=118`): `theatticusproject/cuad` commercial contracts, `Panhapich` bank statements, and `jordanparker6/publaynet` `validation` articles (`0` `DocLayNet` overlap).
- **Historical Benchmark Set (`n=373`):** Preserved V1/V2 partitions (`test_genuine = 102` [`27` Receipt, `37` Letter, `31` Form, `7` `Careerflow/ResumeBench`], `test_synthetic = 186` [`123` Invoice, `8` Receipt, `30` Resume, `25` Form], `unknown_test = 85` `DocLayNet`). Labeled strictly as historical regression reference (previously evaluated in Phase 1.5/1.5.1).

---

## 3. Consistent Metric Definitions (Resolving `98.84%` vs `98.06%`)

- **Phase 1.7.3 Discrepancy Resolution:** On dev (`258` known docs), pure calibrated `SigmoidCalibratedPipeline.predict()` scored `255/258 = 98.84%`, whereas end-to-end runtime `predict_v3_batch()` scored `253/258 = 98.06%` because `rec_00286` and `rec_00283` (`Voxel51/consolidated_receipt_dataset`) failed `check_inference_text_quality()` (`insufficient_text`) before classification (`candidate_known_class = None`).
- **Frozen Phase 1.7.4 Definitions (Identical for V2 & V3):**
  1. **Closed-Set Accuracy (Pure Classifier):** Accuracy of `model.predict()` over all known docs (reported separately from runtime quality exclusions).
  2. **Closed-Set Runtime Candidate Accuracy:** Matches of `candidate_known_class == y_true` over all known docs (counting quality-rejected docs with `None` as non-matches, and reporting quality-gate rejections explicitly).
  3. **Known Acceptance Rate:** `accepted_known / total_known` (`FRR = 1 - Known Acceptance`).
  4. **Accepted Known Accuracy:** `correct_accepted_known / accepted_known` (`0.0` if `0` accepted).
  5. **End-to-End Known Accuracy:** `correct_accepted_known / total_known` (rejected known docs NEVER count as correct).
  6. **Unknown Rejection Rate & False Acceptance Rate:** `rejected_unknown / total_unknown` and `1 - Unknown Rejection Rate`.
  7. **Open-Set Accuracy:** `(correct_accepted_known + rejected_unknown) / (total_known + total_unknown)`.
  8. **Macro / Weighted Metrics & Uncertainty:** Computed strictly over supported ground-truth classes present in each subset, paired with 1,000-draw group-aware bootstrap 95% CIs and paired V3-minus-V2 delta CIs.

---

## 4. Latency Measurement Methodology

- Timed identically single-document (`batch=1`, sequential `time.perf_counter()` in ms) on `i5-7200U` CPU using pre-loaded verified artifacts (`cold-start` load time measured once separately): reporting **average**, **median**, **P95**, model-only forward time vs. complete prediction wrapper latency.

---

## 5. Frozen Final Model Selection Criteria (12 Promotion Gates)

Version 3 replaces Version 2 as the active FastAPI model **if and only if all 12 criteria pass without modifying frozen models or thresholds**:
1. Fresh combined open-set accuracy improves by **`>= +3.0 pp`** (`V3 - V2 >= +3.0 pp`).
2. Fresh Unknown rejection improves by **`>= +5.0 pp`** (`V3 - V2 >= +5.0 pp`).
3. Fresh genuine closed-set accuracy (`n=104`) does not decline by more than `3.0 pp`.
4. Fresh genuine end-to-end known accuracy (`n=104`) does not decline by more than `3.0 pp`.
5. Fresh known acceptance (`n=144`) is **`>= 85.0%`**.
6. Fresh accepted known accuracy (`n=144`) is **`>= 95.0%`**.
7. Historical genuine end-to-end accuracy (`n=102`) does not decline by more than `5.0 pp`.
8. Historical synthetic end-to-end accuracy (`n=186`) does not decline by more than `5.0 pp`.
9. No material unexplained per-class regression or severe new failure pattern is introduced.
10. Local CPU inference latency & RAM stay practical (aspirational `< 100 ms` complete latency).
11. All artifact SHA-256 integrity, serialization, and equivalence checks pass.
12. Complete FastAPI integration and API hardening tests pass.

---

## 6. Known Pre-Evaluation Limitations
- **Zero fresh genuine `Invoice` (`0`) or `Resume` (`0`) test coverage** (independent generalization for real commercial invoices and real resumes remains unproven beyond `7` historical `ResumeBench` PDFs).
- **No established educational fee receipt or hospital payment receipt datasets.**
- **Historical vs. Fresh Scope:** Historical (`373`) partitions carry prior test exposure and remain regression guards only.
