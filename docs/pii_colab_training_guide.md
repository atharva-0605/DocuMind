# DocuSafe AI — Stage 2 PII Training Guide (Google Colab GPU)

This guide explains how to fine-tune the `distilbert/distilbert-base-cased` PII token classifier in **Google Colab (free T4 GPU or similar)** using the verified `colab_training_bundle.zip` exported locally by `ml/pii/export_training_bundle.py`.

---

## 1. Prerequisites & Bundle Verification

Before starting Colab:
- Confirm `E:/DocuSafe_PII_Data/external/colab_training_bundle.zip` exists locally (`34.06 MiB`, `26` files, zero raw document text, zero frozen test data, zero credentials).
- Expected SHA-256 (verified in `E:/DocuSafe_PII_Data/reports/colab_training_bundle_report.json`):
  `3e59594b119d9e98fc60d816c256ce74b4a157552d1ab4e680b4d499aed33fd9`

---

## 2. Opening Colab & Enabling a GPU Runtime

1. Open [Google Colab](https://colab.research.google.com/) in your browser.
2. Choose **File -> Upload notebook** and select `notebooks/DocuSafe_PII_Training.ipynb` from your local workspace.
3. Select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU** (or available CUDA GPU) -> **Save**.
4. Run **Cell 1 (GPU Availability Verification)** — verify CUDA is active and VRAM is `>= 14 GiB`. (The notebook deliberately refuses to silently run full training on CPU.)

---

## 3. Uploading the Training Bundle & Installing Dependencies

1. Run **Cell 2**: Upload `E:/DocuSafe_PII_Data/external/colab_training_bundle.zip` when prompted (or copy it first to `/content/colab_training_bundle.zip`).
   - Do **NOT** paste GitHub tokens, HF tokens, passwords, or `.env` files into Colab. Public `distilbert/distilbert-base-cased` downloads cleanly without credentials.
2. Run **Cell 3** to install `requirements-colab.txt` dependencies cleanly.
3. Run **Cell 4** to verify SHA-256 checksums of `train.parquet`, `validation.parquet`, `training_subset_manifest.json`, and `validation_ground_truth.parquet` (confirms 0 independent test records exist).

---

## 4. Initializing DistilBERT & Verifying Partial-Label Loss

1. Run **Cell 5**: Initializes `distilbert/distilbert-base-cased` (`rev 6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, `trust_remote_code=False`, safetensors) paired with the exact 19-label BIO schema.
2. Run **Cell 6**: Displays the baseline hyperparameters (`lr=2e-5`, `weight_decay=0.01`, `warmup=0.10`, `grad_clip=1.0`, `batch=8`, `grad_accum=2`, `effective=16`, `fp16=True`, `seed=42`, early stopping patience `2` on validation strict entity micro-F1).
3. Run **Cell 7**: Executes mathematical self-checks on CUDA for singleton equivalence, Nemotron `PASSPORT` partial-label bitmask (`24577`), zero ignored-token gradient, and empty-supervision safety.

---

## 5. Stage B -> Stage C -> Stage D Training Execution

1. **Stage B — GPU Smoke Test (Cell 8):** Runs on the `smoke` subset (`300` train / `60` validation docs) for `2` epochs, measures real GPU VRAM (`peak_allocated_mb`, `peak_reserved_mb`), throughput (`windows/sec`, `tokens/sec`), and prints a realistic time estimate for Stages C & D.
2. **Stage C — Representative Fine-Tuning (Cell 9 & Cell 10):**
   - Cell 9 trains up to `3` epochs on `5,000` train / `900` dev docs, saving the best checkpoint to `/content/models_pii/representative/best_model`.
   - Cell 10 evaluates that selected representative checkpoint across **all `3,464` validation documents** (`full_validation_metrics.json`) so metrics compare fairly against the deterministic baseline (`3,464` docs) and any full-data candidate.
3. **Stage D — Optional Full-Data Fine-Tuning (Cell 11):**
   - Set `RUN_FULL_TRAINING = True` ONLY if Stage C converged cleanly and Colab GPU time remains.
   - Re-initializes cleanly from the pretrained `distilbert-base-cased` base with `seed=42` (`19,943` train / `3,464` val docs, up to `3` epochs, saving `resume_checkpoint/optimizer_state.pt` after every epoch).
   - **Resuming Interrupted Training:** If Colab disconnects mid-epoch/mid-run, pass `resume_from_checkpoint='/content/models_pii/full/resume_checkpoint'` in `PIITrainingConfig` rather than restarting from epoch 0.

---

## 6. Exporting Checkpoints Back to Local Project

1. Run **Cell 12** to verify `AutoModelForTokenClassification.from_pretrained(..., local_files_only=True)` reloads the selected `safetensors` checkpoint cleanly and plot the real measured loss & F1 curves.
2. Run **Cell 13–14** to package `colab_trained_pii_artifacts.zip` (weights, configs, tokenizer files, `checksums.json`, `training_summary.json`, `full_validation_metrics.json`, `training_curves.png` — zero optimizer states!) and download it locally.
3. Locally, extract the trained artifacts into:
   `C:/Users/DELL/Desktop/RAG Project/models/pii/`
   (Verify `checksums.json` SHA-256s match before Phase 2.5 independent test evaluation! Do **NOT** commit model weights to Git or modify `models/active_model.json`.)
