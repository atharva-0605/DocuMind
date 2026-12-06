# DocuSafe AI — Stage 2, Phase 2.4: PII Baseline & DistilBERT Training Infrastructure

**Phase Status:** **TRAINING READY (`PHASE 2.4 — GPU TRAINING PENDING`)**  
**Modules Added:** [baseline.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/baseline.py), [dataset.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/dataset.py), [losses.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/losses.py), [metrics.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/metrics.py), [train.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/train.py), [export_training_bundle.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/export_training_bundle.py)  
**Colab GPU Notebook:** [DocuSafe_PII_Training.ipynb](file:///c:/Users/DELL/Desktop/RAG%20Project/notebooks/DocuSafe_PII_Training.ipynb)  
**Colab Bundle Outside Git:** `E:/DocuSafe_PII_Data/external/colab_training_bundle.zip` (`34.06 MiB`, SHA-256 `3e59594b119d9e98fc60d816c256ce74b4a157552d1ab4e680b4d499aed33fd9`)  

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

## 5. Pending GPU Training Stages (Stages B, C, D)

GPU fine-tuning (`Stage B` smoke on `300/60`, `Stage C` representative on `5,000/900` + full `3,464` validation eval, optional `Stage D` full `19,943/3,464`) **has NOT yet been executed** because no local CUDA GPU is available (`0.567 windows/s` CPU rate would require `~10 hours` for representative `3` epochs and `~40 hours` for full `3` epochs). Follow [pii_colab_training_guide.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_colab_training_guide.md) to execute [DocuSafe_PII_Training.ipynb](file:///c:/Users/DELL/Desktop/RAG%20Project/notebooks/DocuSafe_PII_Training.ipynb) on Google Colab T4 GPU.
