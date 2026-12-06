# DocuSafe AI — Stage 2 PII Training Guide (Google Colab GPU)

This guide explains how to fine-tune `distilbert/distilbert-base-cased` in **Google Colab (T4 GPU)** using the corrected [DocuSafe_PII_Training.ipynb](file:///c:/Users/DELL/Desktop/RAG%20Project/notebooks/DocuSafe_PII_Training.ipynb) notebook and matching `colab_training_bundle.zip` archive.

> **Important:** If you previously uploaded an earlier version of the notebook or bundle, choose **Runtime -> Disconnect and delete runtime** (or clear `/content/`), and upload the freshly generated files below so zero stale Python code or `fp16=True` caches remain.

---

## 1. Verified Files & SHA-256 Checksums

- **Colab Notebook:** `notebooks/DocuSafe_PII_Training.ipynb` (`42,175` B, SHA-256 `21e1a760cb618a03c6a68029a9ca68966c745ff3bfc2055be8eb37243f20df88`)
- **Colab Bundle Outside Git:** `E:/DocuSafe_PII_Data/external/colab_training_bundle.zip` (`34.07 MiB`, `28` files, SHA-256 `abb30a418dc4519174a3d8b25850db8767682d4adb02bf3cd6eebec006f931c7`)
- **Privacy & Scope Notice:** Zero frozen independent test data (`6,214` docs excluded), zero credentials, and zero raw document text columns are included. Tokenized `input_ids` remain derived strictly from synthetic PII sources (`Nemotron-PII`, `Gretel Finance`) permitted for research training.

---

## 2. Opening a Clean Colab GPU Runtime

1. Open [Google Colab](https://colab.research.google.com/), click **File -> Upload notebook**, and upload the updated `notebooks/DocuSafe_PII_Training.ipynb`.
2. Select **Runtime -> Change runtime type -> T4 GPU -> Save**.
3. Run **Cell 1** to verify CUDA is active (`torch.cuda.is_available() == True`), check VRAM (`~15 GiB`), and confirm the notebook runs **stable FP32 (`fp16=False`)** by default.

---

## 3. Uploading Bundle, Preserving CUDA Torch & Checking Data (Cells 2–5)

1. **Cell 2:** Upload `colab_training_bundle.zip`. Cell 2 verifies exact filename + SHA-256 `abb30a41...`, checks ZipSlip & archive allowlist safety, removes any stale `/content/docusafe_pii_bundle`, sets paths, and clears stale `ml.*` module imports. *(Never paste HF tokens or `.env` files.)*
2. **Cell 3:** Preserves Colab's working CUDA-enabled `torch` installation (filtering `torch` out before running `pip install` on supporting dependencies), runs `pip check`, and warns cleanly if any binary dependency update requires `Runtime -> Restart session`.
3. **Cell 4:** Verifies SHA-256 checksums for `train.parquet`, `validation.parquet`, `training_subset_manifest.json`, `validation_ground_truth.parquet`, and all 3 `tokenizer_cache` files, plus exact counts (`19,943`/`27,169` train; `3,464`/`4,692` val), disjoint IDs, subset nesting, and `0` test records.
4. **Cell 5:** Loads `distilbert/distilbert-base-cased` (`rev 6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, safetensors, `trust_remote_code=False`, `28,996` vocab, `19` BIO labels), confirms canonical `label2id`/`id2label`, and releases the check model.

---

## 4. Configuration, GPU Numerical Checks & Stage B Smoke Gate (Cells 6–8)

1. **Cell 6:** Sets shared **FP32 (`fp16=False`)** policy (`lr=2e-5`, `weight_decay=0.01`, `warmup=0.10`, `grad_clip=1.0`, `batch=8`, `grad_accum=2`, `effective=16`, `num_epochs=3`, `seed=42`). Do NOT toggle `OPTIONAL_ENABLE_FP16 = True` unless testing AMP explicitly.
2. **Cell 7:** Verifies finite forward loss, finite backward gradients, singleton cross-entropy equivalence, zero ignored-token gradients, Nemotron mask `24577`, zero-supervision safety, gradient accumulation normalization, and GPU parameter updates.
3. **Cell 8 (Stage B):**
   - Runs a controlled 16-document positive-entity training overfit diagnostic first (`learning_verified == True`) so model learnability and BIO decoding are confirmed before longer runs.
   - Runs the `300`-train / `60`-val FP32 GPU smoke run (`num_epochs=2.0`) logging step stats, predicted vs GT BIO distribution, `% O`, entity counts, GPU memory, and realistic Stage C / Stage D runtime ranges.
   - Blocks Cell 9 unless `SMOKE_GATE_PASSED` is `True`.

---

## 5. Representative Training, Full Validation & Optional Full Training (Cells 9–11)

1. **Cell 9 (Stage C):** Trains from fresh pretrained DistilBERT (`seed=42`, FP32, up to `3` epochs) on `5,000` train / `900` validation docs with early stopping patience `2`.
2. **Cell 10 (Full Validation):** Evaluates `representative/best_model` under the **same FP32 precision (`use_fp16=BASE_CFG['fp16']`)** on all **`3,464` validation documents** and compares against the deterministic baseline (`88.17%` precision, `26.79%` recall, `41.09%` micro-F1, `49.11%` macro-F1; `PERSON`/`ADDRESS` unsupported).
3. **Cell 11 (Stage D Optional Full Training):** Defaults `RUN_FULL_TRAINING = False`. Set `RUN_FULL_TRAINING = True` **only** after inspecting Cell 10 metrics and confirming GPU session headroom. Resumption of an interrupted run requires passing the full `resume_checkpoint/` folder (containing both `model.safetensors` and `trainer_state.pt`).

---

## 6. Candidate Selection & Strict Allowlist Artifact Export (Cells 12–14)

1. **Cell 12:** Selects between `representative` and (if run) `full` exclusively on full `3,464`-doc validation metrics (`micro_f1 > 0`, recall, `macro_f1`, `val_loss` tie-breaker), writes `selection_manifest.json`, verifies `safetensors` reload, and plots measured curves.
2. **Cells 13–14:** Exports only allowlisted files (inference weights, configs, tokenizer, mappings, metrics, comparison, plots, fingerprints, attribution, dependency snapshot, `export_checksums.json`) into `/content/colab_trained_pii_artifacts.zip` — zero optimizer states, smoke/diagnostic artifacts, datasets, or test data.
3. Extract the downloaded archive locally into `C:/Users/DELL/Desktop/RAG Project/models/pii/`, verify `export_checksums.json`, and stop before Phase 2.5 independent test evaluation.
