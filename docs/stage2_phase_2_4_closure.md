# DocuSafe AI — Stage 2, Phase 2.4 Closure Report (Colab Model Import & Verification)

**Decision:** **`PARTIAL GO`**  
**Phase Status:** Phase 2.4 Closed (Local Artifact Import, Verification, Smoke Testing, and Synchronization Complete)  
**Active Production Document Classifier (Stage 1):** Version 2 (`models/v2/`, `models/active_model.json`) — **Unchanged**  
**Imported PII Candidate (Stage 2):** `models/pii/full/best_model/` (`distilbert/distilbert-base-cased`, FP32, `65,205,523` parameters)  
**Independent Held-Out Test Status (`6,214` docs):** **Untouched / Strictly Isolated** (`frozen_test_manifest.json` SHA-256 unchanged; Phase 2.5 pending)  

---

## 1. Executive Summary

Phase 2.4 fine-tuned a DistilBERT token classifier across the full authorized synthetic Stage 2 training split (`19,943` documents / `27,169` sliding windows) using Google Colab GPU (`Tesla T4`, stable FP32), exported the verified `24`-entry artifact archive (`colab_trained_pii_artifacts.zip`), and safely imported and verified the selected model locally inside `models/pii/`.

On the complete `3,464`-document (`4,692`-window) validation partition, the selected **`full`** candidate achieved **`0.925892` (`92.59%`) exact entity-level micro-F1**, **`0.909782` (`90.98%`) macro-F1**, **`0.909253` precision**, **`0.943152` recall**, and **`0.953508` partial-span F1**—outperforming the Stage 2 deterministic baseline (`0.410897` micro-F1, `+51.50 pp`) and the `5,000`-document `representative` DistilBERT candidate (`0.901848` micro-F1, `+2.40 pp`).

Because `3` of `14` development targets remain below threshold (`PERSON` recall `93.36% < 95%`, `EMAIL` recall `94.57% < 95%`, `PASSPORT` recall `76.25% < 80%`), source generalization on `gretel_finance` trails `nemotron_pii`, reliable negative FPR (`6.89%`) exceeds the deterministic baseline (`0.98%`), the standalone positive-entity overfit diagnostic was skipped during Colab execution, and independent held-out evaluation (`6,214` docs) has not started, Phase 2.4 closes with a **`PARTIAL GO`** decision.

---

## 2. Colab Training Execution & Candidate Selection Summary

All Colab training cells (`16` total) executed sequentially on a `Tesla T4` GPU using stable `FP32` precision (`fp16=False`, `seed=42`, `max_length=384`, `stride=64`, `effective_batch_size=16`, `lr=5e-5`):

| Run Stage | Scope (`train / val` docs & windows) | Epochs / Steps | Precision | Validation Peak (`micro_f1 / macro_f1`) | Notes |
| --- | --- | --- | --- | --- | --- |
| **Cell 8 Intermediate Check** | `1,000` (`1,685` win) / `200` (`336` win) | `5` / `530` (peak Ep 4, step `424`) | FP32 | `0.721576` / `0.645740` | `P=69.72%`, `R=74.77%`, `partial=84.69%`, `val_loss=0.042266`. Replaced original `run_positive_entity_overfit_diagnostic`; `SMOKE_GATE_PASSED=False`. |
| **Stage C (`representative`)** | `5,000` (`6,797` win) / `900` (`1,240` win) -> evaluated on full `3,464` (`4,692` win) | `5` / `2,125` | FP32 | Full val: `0.901848` / `0.886685` | `P=0.882566`, `R=0.921992`, `partial=0.942012`, `val_loss=0.026736`, reliable neg FPR `0.088525`, avg GPU latency `18.365 ms/doc`. Weights remained in Colab. |
| **Stage D (`full`, Selected)** | `19,943` (`27,169` win) / `3,464` (`4,692` win) | `2` / `3,398` (Ep 1: `0.913213`, Ep 2: `0.925892`) | FP32 | Full val: **`0.925892`** / **`0.909782`** | `P=0.909253`, `R=0.943152`, `partial=0.953508`, `val_loss=0.016248`, `skipped_overflow_updates=0`, `T4` peak memory `2,097.56 MiB` alloc (`2,528.0 MiB` reserved), compute `2,105.74s` (`2,385.79s` total), `61.315s` eval (`17.701 ms/doc`). |

### Colab vs. Local Environment Versions

- **Colab GPU Runtime (`colab_dependency_versions.json`):** `torch 2.14.1+cu130`, `transformers 5.24.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `pyarrow 23.0.1`, `pandas 2.2.3`, `numpy 2.4.6`, `huggingface-hub 1.33.0`, `matplotlib 3.10.0`.
- **Local CPU Runtime:** Python `3.12.0`, `torch 2.15.0+cpu`, `transformers 5.26.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `pyarrow 26.0.1`, `pandas 3.1.2`, `numpy 2.5.5`, `huggingface-hub 2.6.0`, `matplotlib 3.11.2` (`pip check`: `No broken requirements found.`).

---

## 3. Archive Verification, Safe Extraction & Dataset Integrity Reconciliation

Module: [`ml/pii/import_model.py`](../ml/pii/import_model.py)  
Verification Report: `E:/DocuSafe_PII_Data/reports/phase24_local_import_verification.json`

- **Source Archive (`C:/Users/DELL/Downloads/colab_trained_pii_artifacts.zip`):** Preserved intact (`242,909,418` bytes / `231.66 MiB`).
  - Verified SHA-256: `d14322c48afd9e453e2d7b6fb7de2c1b1fe0e3868647faa7898a78ebbfc51766` (exact match to `.sha256` sidecar and expected digest).
  - Pre-extraction checks: `zipfile.testzip()` CRC = `None`; `24` unique entries (`24` casefold unique); zero directory entries, zero symlinks, zero `..`/absolute/drive-colon paths; exact match to the `24`-entry allowlist (`261,942,288` bytes uncompressed).
- **Staged & Post-Import Verification:**
  - All `23` payload files matched `export_checksums.json` before and after import into `models/pii/`.
  - All `10` internal checkpoint files under `models/pii/full/best_model/` matched `full/best_model/checksums.json`.
  - Imported weights (`models/pii/full/best_model/model.safetensors`): `260,834,428` bytes (`248.75 MiB`), SHA-256 `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`.
  - Zero forbidden artifacts present inside the archive or imported tree (zero optimizer states, trainer checkpoints, `.parquet`, `.csv`, `.env`, or `representative/best_model` weights).
- **Stage 2 Dataset Fingerprint Reconciliation (Exact Match):**
  - `train.parquet` SHA-256: `098f1e96...`
  - `validation.parquet` SHA-256: `3e7eda0a...`
  - `frozen_test_manifest.json` SHA-256: `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`
  - `validated_records.parquet` SHA-256: `41117294...`
  - `preprocessing_config.json` SHA-256: `81651688...`
  - `training_subset_manifest.json` SHA-256: `133a9054...`

---

## 4. Full Validation Benchmark & Development Target Assessment (`3,464` Docs)

### 4.1 Overall Metrics & Baseline / Representative Gains

| System | Precision | Recall | Micro-F1 | Macro-F1 | Partial-Span F1 | Reliable Neg FPR (`305` docs) |
| --- | --- | --- | --- | --- | --- | --- |
| Deterministic Baseline (Stage 2) | `0.881703` | `0.267865` | `0.410897` | `0.491132` | — | **`0.009836`** (`0.98%`) |
| Representative DistilBERT (`5,000` docs) | `0.882566` | `0.921992` | `0.901848` | `0.886685` | `0.942012` | `0.088525` (`8.85%`) |
| **Selected Full DistilBERT (`19,943` docs)** | **`0.909253`** | **`0.943152`** | **`0.925892`** | **`0.909782`** | **`0.953508`** | `0.068852` (`6.89%`, `21/305`) |

- Full counts on `3,464` validation docs (`11,909` gold entities): `TP = 11,232`, `FP = 1,121`, `FN = 677`, `predicted_entity_count = 14,505`.
- Unscorable predictions due to partial source annotation coverage (`allow_unannotated_mask`): `2,152` total (`17` missing category predictions + `2,135` unsupported overlap predictions).
- Category-restricted negative FPR (`321` docs): `0.021807` (`7/321`); all negative docs (`626` docs): `0.044728` (`28/626`).
- BIO decoding health (`1,028,952` total tokens, `82,215` non-`O` predicted tokens, `92.01%` predicted `O`): `989` raw invalid BIO transitions repaired cleanly during decoding (`invalid_bio_rate_tokens = 0.000961`, `invalid_bio_rate_non_o = 0.012029`).

### 4.2 Per-Entity Performance & Development Target Status (`11/14` Passed)

| Metric / Entity | Precision | Recall | F1 | Support | Development Target | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Overall Micro-F1 / Macro-F1 / P / R | `0.909253` | `0.943152` | `0.925892` / `0.909782` | `11,909` | Micro-F1≥`0.90`, Macro-F1≥`0.85`, P≥`0.90`, R≥`0.90` | **PASS (4/4)** |
| `PERSON` | `0.909740` | `0.933632` | `0.921531` | `4,912` | Recall ≥ `0.95` | **FAIL** (`-1.64 pp`) |
| `EMAIL` | `0.917038` | `0.945722` | `0.931159` | `1,087` | Recall ≥ `0.95` | **FAIL** (`-0.43 pp`) |
| `PHONE` | `0.920814` | `0.972521` | `0.945962` | `837` | Recall ≥ `0.95` | **PASS** |
| `ADDRESS` | `0.821716` | `0.894891` | `0.856744` | `1,370` | Recall ≥ `0.85` | **PASS** |
| `DOB` | `0.979458` | `0.994162` | `0.986755` | `1,199` | Recall ≥ `0.85` | **PASS** |
| `ID_NUMBER` | `0.953715` | `0.981203` | `0.967264` | `1,596` | Recall ≥ `0.85` | **PASS** |
| `PASSPORT` | `0.835616` | `0.762500` | `0.797386` | `80` | Recall ≥ `0.80` | **FAIL** (`-3.75 pp`) |
| `BANK_ACCOUNT` | `0.852751` | `0.913345` | `0.882008` | `577` | Recall ≥ `0.85` | **PASS** |
| `CREDIT_CARD` | `0.875472` | `0.924303` | `0.899225` | `251` | Recall ≥ `0.85` | **PASS** |
| Reliable Negative FPR (`305` docs) | — | — | — | `305` | FPR ≤ `0.10` | **PASS** (`0.068852`) |

### 4.3 Source & Document-Length Breakdown (`full_validation_metrics.json`)

- **By Source:**
  - `nemotron_pii` (`2,232` docs, `8,216` entities): `P=0.973897`, `R=0.980891`, `micro_f1=0.977382`, `macro_f1=0.864557`.
  - `gretel_finance` (`1,232` docs, `3,693` entities): `P=0.778077`, `R=0.859193`, `micro_f1=0.816626`, `macro_f1=0.797697` (notably weaker on `EMAIL` `0.598007` F1, `PERSON` `0.813362` F1, `ADDRESS` `0.830370` F1).
- **By Document Length:**
  - `short_single_window` (`2,326` docs, `8,438` entities): `P=0.944477`, `R=0.965632`, `micro_f1=0.954937`, `macro_f1=0.912539`.
  - `long_multi_window` (`1,138` docs, `3,471` entities): `P=0.827697`, `R=0.888505`, `micro_f1=0.857024`, `macro_f1=0.879531` (`-9.79 pp` micro-F1 drop vs. single-window).

---

## 5. Local CPU Reload, Smoke Inference & Performance Verification

Verified offline (`local_files_only=True`, `cpu_threads=2`, FP32 `torch.float32`):

- **Model & Tokenizer Reload Integrity:**
  - Architecture: `distilbert`, `65,205,523` finite parameters (`19` BIO labels exact inverse matching [`ml/pii/schema.py`](../ml/pii/schema.py)).
  - Fast tokenizer: `hf_is_fast=True`, `vocab_size=28,996`, special token IDs `PAD=0`, `CLS=101`, `SEP=102`, `UNK=100`.
- **15 Fictional Smoke Cases (`all_structural_checks_passed=True`):**
  - Verified finite logits, valid character offsets + exact substring alignment, zero duplicate overlapping spans across single-window (`[1, L, 19]`) and multi-window (`[3, 384, 19]`, `[2, 384, 19]`) documents, deterministic identical repeat outputs, and safe empty/whitespace handling (`0` windows, `[]`).
  - Qualitative smoke findings: standalone IBAN phrase (`08_bank_account`) produced a false negative (`[]`); `10_multi_pii` exhibited `2` raw invalid BIO transitions cleanly repaired by `decode_doc_bio_tokens` (`8` spans including `ADDRESS` split into `3` adjacent chunks); `01_person` split a full name into `2` `PERSON` spans; `11_negative_text` returned `[]`.
- **Local CPU Latency & Memory Benchmark (`cpu_threads=2`):**
  - Tokenizer load: `3,044.83 ms`; Cold model load (`248.75 MiB`): `47,864.07 ms` (`~47.9s`).
  - First single-window inference: `288.27 ms`; Warm mean: `226.39 ms` (warm median: `53.89 ms`); All cases mean: `230.52 ms` (median: `55.50 ms`, P95: `695.68 ms`; `3`-window doc: `1,793.49 ms`).
  - Process Peak RSS: `845.52 MiB`; Verification runtime: `58.715s`.

---

## 6. Colab Notebook Synchronization & Verification Tests

- **Synchronized Notebook:** [`notebooks/DocuSafe_PII_Training.ipynb`](../notebooks/DocuSafe_PII_Training.ipynb) (`16` cells) was synchronized from the executed Colab notebook (`C:/Users/DELL/Downloads/DocuSafe_PII_Training.ipynb`), with all outputs, execution counts, and bloated `metadata.widgets` stripped for clean Git diffs and `RUN_FULL_TRAINING = False` restored as a safe opt-in default. The prior pre-execution 14-cell notebook (including Cell 8's standalone `run_positive_entity_overfit_diagnostic`) remains preserved in Git history at commit `8297dba`.
- **Attribution & Licenses (`models/pii/ATTRIBUTION_AND_LICENSES.txt`):** Preserves Nemotron-PII (`CC-BY-4.0`), Gretel Finance (`Apache-2.0`), and DistilBERT (`Apache-2.0`) notices locally alongside the imported artifacts.
- **Automated Verification (`87 passed`):**
  - Added [`tests/test_stage2_pii_import.py`](../tests/test_stage2_pii_import.py) covering synthetic archive hash/sidecar/ZipSlip/symlink/duplicate/collision rejection, payload/checkpoint/manifest tamper & forbidden-file rejection, fingerprint mismatch detection, and offline CPU reload/smoke verification while confirming Stage 1 `models/active_model.json` remains `v2`.
  - Updated notebook contract assertions in [`tests/test_stage2_pii_training.py`](../tests/test_stage2_pii_training.py).
  - Executed `pytest -v` -> **`87 passed, 1 warning in 107.25s`** (`0` failures, `0` skipped); `pip check` -> `No broken requirements found.`; Stage 1 `GET /api/v1/ready` -> HTTP `200` (`active_model_version='v2'`).

---

## 7. Mandatory Known Limitations & Non-Blocking Risks (`PARTIAL GO` Rationale)

1. **Synthetic training & validation data:** Training and validation documents originate from synthetic corpora (`nemotron_pii` and `gretel_finance`), not real customer documents.
2. **Validation reuse across model selection:** The same `3,464`-document validation partition was used for hyperparameter/epoch checkpoints and `representative` vs. `full` candidate selection.
3. **Partial label coverage / unscorable predictions:** `2,152` predictions on validation (`17` missing category + `2,135` unsupported overlaps) are unscorable under source-restricted masks (`allow_unannotated_mask`).
4. **Three unmet development recall targets:** `PERSON` (`93.36% < 95.0%`), `EMAIL` (`94.57% < 95.0%`), and `PASSPORT` (`76.25% < 80.0%`) missed predefined Phase 2.4 targets.
5. **Low `PASSPORT` validation sample size:** Only `80` `PASSPORT` validation entities exist (`61 TP / 12 FP / 19 FN`, `0.7974` F1).
6. **Weak `gretel_finance` generalization:** `gretel_finance` micro-F1 (`0.8166`) substantially trails `nemotron_pii` (`0.9774`), especially on `EMAIL` (`0.5980` F1), `PERSON` (`0.8134` F1), and `ADDRESS` (`0.8304` F1).
7. **Long multi-window degradation:** Multi-window documents (`>384` tokens, `1,138` docs) drop `-9.79 pp` in micro-F1 compared with short single-window documents (`0.8570` vs. `0.9549`).
8. **Higher negative-document false positives:** Reliable negative FPR is `6.89%` (`21/305`), higher than the deterministic baseline (`0.98%`).
9. **Skipped positive-entity overfit diagnostic:** The original `run_positive_entity_overfit_diagnostic` check remained skipped during Colab execution (`original_positive_entity_diagnostic_completed = false`), replaced by the intermediate `1,000/200` 5-epoch verification (`72.16%` micro-F1).
10. **Standalone `BANK_ACCOUNT` smoke false negative:** Local CPU verification observed a false negative (`[]`) on a short standalone IBAN phrase (`08_bank_account`).
11. **CPU inference latency & footprint:** Cold weight loading requires `~47.9s`, short single-window warm median is `53.89 ms` (multi-window `3`-window doc `~1.79s`), and peak RSS reaches `~845.5 MiB` on `2` CPU threads.
12. **Representative weights not stored locally:** Only validation metrics and comparison reports for `representative` were exported; its checkpoint weights remained in Colab.
13. **Independent held-out test set untouched:** All `6,214` frozen test documents (`test_in_domain=4,095`, `test_template_heldout=381`, `test_source_heldout=963`, `test_indian_stress=775`) remain unevaluated until Phase 2.5.
14. **Calibration & post-processing pending:** Confidence calibration, probability thresholding, and false-positive mitigation are deferred to Phase 2.5.
15. **OCR noise robustness unmeasured:** Performance on noisy Tesseract/image-extracted OCR text has not been measured yet.
16. **Not approved for irreversible redaction:** The imported candidate (`production_approved = false`) must not be used for automated production PII redaction before Phases 2.5–2.7.
17. **No Stage 2 FastAPI integration yet:** Production API endpoints continue serving Stage 1 `v2` only until Phase 2.7.

---

## 8. Next Step Recommendation

Proceed (upon explicit user instruction) to **Phase 2.5: Independent Model Evaluation & Reliability Improvement**—evaluating the imported `models/pii/full/best_model` checkpoint once on the frozen `6,214`-document Stage 2 test suite (`test_in_domain`, `test_template_heldout`, `test_source_heldout`, `test_indian_stress`), analyzing `PERSON`/`EMAIL`/`PASSPORT`/`gretel_finance` error modes, tuning confidence/hybrid post-processing, and measuring OCR robustness before Phase 2.6 redaction.
