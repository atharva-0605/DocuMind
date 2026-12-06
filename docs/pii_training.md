# DocuSafe AI — Stage 2, Phase 2.4: PII Baseline & DistilBERT Training Infrastructure

**Phase Status:** **PHASE 2.4 — CORRECTED TRAINING PIPELINE READY FOR GPU VERIFICATION**  
**Modules Added:** [baseline.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/baseline.py), [dataset.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/dataset.py), [losses.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/losses.py), [metrics.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/metrics.py), [train.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/train.py), [export_training_bundle.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/export_training_bundle.py)  
**Colab GPU Notebook:** [DocuSafe_PII_Training.ipynb](file:///c:/Users/DELL/Desktop/RAG%20Project/notebooks/DocuSafe_PII_Training.ipynb) (`42,175` B, SHA-256 `21e1a760cb618a03c6a68029a9ca68966c745ff3bfc2055be8eb37243f20df88`)  
**Colab Bundle Outside Git:** `E:/DocuSafe_PII_Data/external/colab_training_bundle.zip` (`34.07 MiB`, `28` files, SHA-256 `abb30a418dc4519174a3d8b25850db8767682d4adb02bf3cd6eebec006f931c7`)  

---

## 1. Pre-Training Preprocessing Closure Verification (`preprocessing_closure_checks.json`)

### 1.1 Check A — Entity Reconstruction Discrepancies

Investigated all `15` train (`27` entities: `19 PERSON`, `5 BANK_ACCOUNT`, `1 PASSPORT`, `1 CREDIT_CARD`, `1 ADDRESS`) and `2` validation (`6` entities: `5 CREDIT_CARD`, `1 BANK_ACCOUNT`) documents where reconstructed spans differed from raw character spans:

- **`32` of `33` deltas (`26` train, `6` validation):** `1–4` characters attached directly to an entity span with zero delimiter (`alpha` plurals/stems or adjacent unspaced synthetic digits) fused by WordPiece pre-tokenization.
- **`1` of `33` deltas (`gre_tr_7600_7600`, train `BANK_ACCOUNT`):** A synthetic `514`-character uninterrupted alphanumeric string collapsed into a single `[UNK]` token `[0, 514)` because WordPiece enforces a `100`-character `max_input_chars_per_word` limit.
- **Finding:** **Zero** preprocessing implementation defects exist. No original annotations were modified and `train.parquet` / `validation.parquet` required **no regeneration** (`train` SHA-256 `098f1e96...f2e5d`, `validation` SHA-256 `3e7eda0a...ff030` preserved).

### 1.2 Check B — Partial-Label Bitmask Integrity

Verified across every row and token in `train.parquet` (`27,169` windows, `6,486,332` tokens: `5,502,478` supervised + `983,854` ignored) and `validation.parquet` (`4,692` windows, `1,116,928` tokens: `947,444` supervised + `169,484` ignored):

- Nemotron `'O'` mask **`24577`** confirmed programmatically from [schema.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/schema.py) as `['O', 'B-PASSPORT', 'I-PASSPORT']`.
- All `19` BIO singleton masks encode/decode 1:1.
- **`0` errors** for special-token exclusion (`[CLS]`, `[SEP]`), empty ignored masks, singleton canonical masks, or partial `O` masks.

---

## 2. Deterministic PII Baseline Evaluation (`deterministic_baseline_validation.json`)

Implemented format, checksum (`Luhn`, `ISO-7064 IBAN Mod-97`), and context-aware regex rules in [baseline.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/baseline.py) for `7` structured categories (`EMAIL`, `PHONE`, `CREDIT_CARD`, `BANK_ACCOUNT`, `DOB`, `PASSPORT`, `ID_NUMBER`). **`PERSON` and `ADDRESS` are explicitly unsupported** (`52.75%` of validation spans).

Evaluated identically via [metrics.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/metrics.py) on the **full `3,464`-document validation partition** (`7.109 s`, `2.052 ms/doc`):

| Metric | Overall (9 Classes) | `EMAIL` | `PHONE` | `DOB` | `PASSPORT` | `BANK_ACCOUNT` | `CREDIT_CARD` | `ID_NUMBER` | `PERSON` / `ADDRESS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precision** | `88.17%` | `79.56%` | `93.02%` | `99.87%` | `100.00%` | `77.99%` | `94.92%` | `93.13%` | Unsupported |
| **Recall** | `26.79%` | `97.06%` | `78.02%` | `64.39%` | `43.75%` | `48.53%` | `22.31%` | `21.24%` | Unsupported (`0%`) |
| **Exact F1** | `41.09%` | `87.44%` | `84.86%` | `78.30%` | `60.87%` | `59.83%` | `36.13%` | `34.59%` | Unsupported (`0%`) |

- **Macro-F1 (all 9 classes):** `49.11%` | **Supported-7 Macro-F1:** `63.15%` | **Partial-Span F1:** `41.67%`
- **Coverage Handling:** `24` predictions excluded cleanly as unscorable (`1` missing-category Nemotron `PASSPORT`, `23` overlapping unsupported spans).
- **Negative-Doc FPR:** `0.98%` reliable Gretel negatives (`3/305`), `0.00%` category-restricted Nemotron negatives (`0/321`), `0.48%` combined (`3/626`).

---

## 3. Neural Architecture, Partial-Label Loss & Training Design

- **Checkpoint & Revision:** `distilbert/distilbert-base-cased` pinned to revision `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0` (`license: apache-2.0`, safetensors `251.07 MiB`).
- **Measured Architecture:** `6` transformer layers, hidden dim `768`, `12` attention heads, `19` BIO outputs, **`65,205,523`** total & trainable parameters (`trust_remote_code=False`).
- **Dataset & Dynamic Batching ([dataset.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/dataset.py)):** Unpadded ZSTD Parquets loaded cleanly with split guards rejecting any `test_*` split; `PIIDynamicCollator` dynamically pads batches (`max_length <= 384`, optional GPU `pad_to_multiple_of=8`) and keeps reconstruction metadata isolated from model inputs.
- **Partial-Label Loss ([losses.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/losses.py)):** Computed stably in `float32` via `logsumexp(all_logits) - logsumexp(allowed_logits)` using the 19-bit `allowed_label_masks`. Normalized across accumulation windows by total supervised tokens (`run_microbatch_accumulation_step`) so variable sequence length / `-100` density never distorts step weighting.
- **Validation Metrics & Model Selection ([metrics.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/metrics.py)):** Prediction-time midpoint-proximity aggregation across overlapping windows (without gold entity ownership), raw invalid BIO transition tracking before deterministic `I-` promotion, strict entity micro-F1 primary selection criterion (`early_stopping_patience=2`), and coverage-aware unscorable accounting.
- **Provisional Starting Hyperparameters:** `AdamW`, `lr=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.10`, `max_grad_norm=1.0`, `train_batch_size=8`, `grad_accum=2` (`effective=16`), `fp16=True` on CUDA T4 GPU, `num_epochs <= 3`, `seed=42`.

---

## 4. Stage A — Bounded Local CPU Smoke Verification (`stage_a_local_cpu_smoke_report.json`)

Executed locally on CPU (`i5-7200U`, `cpu_threads=2`, `torch==2.15.0+cpu`, `transformers==5.26.0`, `safetensors==0.8.0`):

- **Slice:** `8` train documents (`12` windows), `8` validation documents (`12` windows), `batch_size=2`, `grad_accum=2`, `max_steps=4`.
- **Measured Performance:** Model load **`6.826 s`**, Peak RSS **`2,223.01 MiB`**, Forward **`12.18 s`**, Backward **`13.162 s`**, Optimizer **`2.856 s`**, Avg step **`7.05 s`**, Throughput **`0.567 windows/s`** (`145.4 supervised tokens/s`), Total runtime **`54.02 s`**.
- **Verification:** Finite gradients (`parameters_updated: True`), safetensors export (`best_model/model.safetensors`, zero optimizer state), verified `local_files_only=True` reload (`19` labels), post-4-step smoke validation loss **`2.379369`** (`micro_f1: 0.0` expected before full GPU training).
- *(Smoke checkpoint in `models/pii/local_smoke_test/` is a verification artifact only and is ignored by `.gitignore` and NOT promoted to inference/FastAPI.)*

---

## 5. GPU Failure Root Cause, Zero-F1 Investigation & Pipeline Corrections

### 5.1 Original T4 GPU FP16 Failure vs Verified FP32 Run
- **Original Error (Cell 8):** `FloatingPointError: Non-finite gradient norm detected at step 0: inf` inside [train.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/train.py). `scaler.unscale_(optimizer)` was already called before gradient inspection, **but** `train.py` raised `FloatingPointError` unconditionally before `scaler.step(optimizer)` and `scaler.update()` could detect the initial `65536.0` scale overflow, skip the invalid step cleanly, and back off the loss scale.
- **Confirmed T4 FP32 Workaround Results (User Executed):** Switching Cell 8 to `fp16=False` completed 2 epochs of the 300-doc / 60-val smoke subset cleanly (`128.39 s`, `35.223 windows/s`, `7,242.1 tokens/s`, `0.652 s/step`, `2,676.18 MB` peak allocated / `3,044 MB` peak reserved VRAM), returning `micro-F1 = 0.0`.
- **Pipeline Fix Applied:** Default precision across notebook Cells 1–14 and `PIITrainingConfig` is now **FP32 (`fp16=False`)**; optional FP16 AMP recovery was fixed via unified `_execute_accumulated_optimizer_step(...)` (skips overflowed updates cleanly, halves `GradScaler` scale without stepping `scheduler` or `global_step`, and aborts cleanly after `max_consecutive_overflows=8`).

### 5.2 Systematic Zero Micro-F1 Investigation (Controlled Local Diagnostic)
- Audited `smoke` token distribution: **`92.87%`** of supervised tokens (`79,813 / 85,944`) belong to class `'O'`. Over only `2` epochs (`54` steps at `eff_batch=16`, `10%` warmup) with `lr=2e-5`, early optimization collapses onto `'O'` predictions before breaking into minority entity spans.
- **Controlled 12-Document Positive Overfit Test (Local CPU, FP32, `lr=5e-5`, `8` epochs / `40` steps):**
  - Epoch 1 (`5` steps, `%O = 100.0%`, `micro-F1 = 0.0`) -> Epoch 4 (`20` steps, `micro-F1 = 0.0278`, `2 TP`) -> Epoch 5 (`25` steps, `micro-F1 = 0.4172`, `34 TP`) -> **Epoch 8 (`40` steps, `micro-F1 = 0.7299`, `50 / 65 TP`, `loss = 0.1324`)**.
- **Conclusion:** Partial-label loss, DistilBERT gradients, window midpoint aggregation, and entity reconstruction work end-to-end; zero `micro-F1` on 2-epoch smoke resulted from insufficient optimization steps under `'O'` dominance. Added an automated training-only overfit diagnostic and progression gate (`SMOKE_GATE_PASSED`) in Cell 8.

### 5.3 Hardening Fixes Across Modules & Notebook
- [losses.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/losses.py): Validated bitmask range & binary supervision masks, checked finite supervised logits, and neutralized `inf * 0.0 -> NaN` on empty-supervision microbatches.
- [dataset.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/dataset.py): Enforced Parquet column/doc-ID completeness, window index completeness (`0..num_windows-1`), offset/token invariants, and strict failure on oversized windows (`> 384`, zero silent truncation).
- [metrics.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/metrics.py): Fixed `overlaps_any_gold` so wrong-label spans touching adjacent unsupported tokens stay penalized as `FP`, enforced complete validation doc coverage, and exposed BIO/`% O` prediction telemetry.
- [train.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/train.py): Unified normal/tail step handling, skipped zero-supervision steps cleanly (no unintended AdamW weight decay), fixed full validated checkpoint resumption (`model.safetensors` + `trainer_state.pt` with revision/precision/subset/fingerprint checks), and isolated training-only vs validation/checkpoint runtime estimation.

---

## 6. Pending GPU Execution (Stages B, C, D)

GPU fine-tuning (`Stage B` diagnostic + FP32 smoke `300/60`, `Stage C` representative `5,000/900` + full `3,464` validation eval, optional `Stage D` full `19,943/3,464` defaulting `RUN_FULL_TRAINING = False`) awaits fresh execution by the user on Google Colab T4 GPU following [pii_colab_training_guide.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_colab_training_guide.md).
