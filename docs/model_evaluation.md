# DocuMind — Model Evaluation & Test Results

This document consolidates historical model benchmarks, artifact checksums, model selection criteria, the current test inventory, and recent verification results. **No models were retrained or re-evaluated during repository cleanup.**

---

## 1. Document Classification (`models/v2/` active vs. `models/v3/` experimental)

### Models & Datasets
- **Active Default (`models/v2/`):** Word TF-IDF (1,2-grams, 20k features) + Temperature-Scaled Logistic Regression (`T = 0.1202`), cosine similarity `Unknown` rejection (`max_prob_threshold=0.70`, `margin_threshold=0.05`, `soft_prob_threshold=0.95`, `min_max_train_similarity=0.12`, `review_confidence_threshold=0.85`), enhanced with `structural_checks_enabled=True` (`ml/structural.py`).
- **Experimental Candidate (`models/v3/`, inactive):** Word + char-ngram FeatureUnion + Sigmoid-Calibrated LinearSVC (`ml/predict_v3.py`), retained for comparison/rollback via `ml/manage_active_model.py`.
- **Historical Benchmark (`n = 373`):** `test_genuine` (`102`: Receipt 27, Letter 37, Form 31, Resume 7 from `Careerflow/ResumeBench` eval-only), `test_synthetic` (`186`: Invoice 123 mostly `drew-ipp`, Receipt 8, Resume 30, Form 25), `unknown_test` (`85` genuine `DocLayNet-v1.2`).
- **Fresh Independent Benchmark (`n = 262`, protocol `95d8ca5`):** `test_fresh_genuine` (`104`: `ICDAR2019-SROIE` Receipt 44, FEC Letter 30, IRS Form 30), `test_fresh_synthetic` (`40`: held-out `FATURA2` Invoice), `unknown_test_fresh` (`118`: `CUAD` 50, `Panhapich` bank stmt 35, `PubLayNet` 33).

### Baseline `v2` vs. Experimental `v3` (Before Structural Conflict Checks)

*Pure `SigmoidCalibratedPipeline.predict()` scored `255/258` (`98.84%`) on known dev docs vs. `253/258` (`98.06%`) runtime candidate accuracy because 2 legitimate `ICDAR2019-SROIE` receipts triggered the runtime `insufficient_text` gate.*

| Benchmark Metric | `v2` (Active Default) | `v3` (Experimental) | Notes |
|---|---:|---:|---|
| **Fresh Open-Set Accuracy (`n=262`)** | `51.15%` (`134/262`) | **`90.84%`** (`238/262`) | `+39.69 pp` (95% CI `[+32.96, +46.25 pp]`) |
| **Fresh Genuine E2E (`n=104`)** | `68.27%` (`71/104`) | **`100.00%`** (`104/104`) | `v2` closed-set `75.00%` (`78/104`) |
| **Fresh Synthetic Invoice E2E (`n=40`)** | `32.50%` (`13/40`) | **`100.00%`** (`40/40`) | `v2` closed-set `67.50%` |
| **Fresh Combined Known E2E (`n=144`)** | `58.33%` | **`100.00%`** | `+41.67 pp` (95% CI `[+32.68, +51.41 pp]`) |
| **Fresh `Unknown` Rejection (`n=118`)** | `42.37%` (`50/118`) | **`79.66%`** (`94/118`) | `v3` false accepts: `8` CUAD, `8` Bank Stmt, `8` PubLayNet |
| **Fresh Known ECE / NLL (`n=144`)** | `0.1662` / `0.6686` | **`0.0058`** / **`0.0060`** | AUROC (`Conf*Sim`): `0.6242` → **`0.9986`** |
| **Fresh Avg / P95 Latency** | `22.40 ms` / `71.33 ms` | `34.68 ms` / `117.35 ms` | Optimized `v3` dev latency: `101.70 ms` → `22.03 ms` |
| **Historical Open-Set Accuracy (`n=373`)** | **`80.70%`** (`301/373`) | `62.47%` (`233/373`) | `v2` retained due to Criterion #8 failure |
| **Historical Genuine E2E (`n=102`)** | `89.22%` (`91/102`) | **`90.20%`** | Both `100.00%` (`7/7`) on `ResumeBench` |
| **Historical Synthetic E2E (`n=186`)** | **`86.02%`** (`160/186`) | `50.00%` (`93/186`) | **FAIL (`-36.02 pp`)** on degraded `drew-ipp` invoices |
| **Historical `Unknown` Rejection (`n=85`)** | **`58.82%`** (`50/85`) | `56.47%` (`48/85`) | — |

**Source-Specific Fresh Breakdown (`n=262`):** `ICDAR2019-SROIE` Receipt (`n=44`): `v2` `84.09%` / `v3` `100.00%`; `FATURA2` Invoice (`n=40`): `v2` `32.50%` / `v3` `100.00%`; FEC Letter (`n=30`): `v2` `13.33%` / `v3` `100.00%`; IRS Form (`n=30`): both `100.00%`; `CUAD` Unknown (`n=50`): `v2` `12.00%` / `v3` `84.00%`; `Panhapich` Bank Stmt (`n=35`): `v2` `51.43%` / `v3` `77.14%`; `PubLayNet` (`n=33`): `v2` `78.79%` / `v3` `75.76%`.

**Model Selection Criteria (`11/12` Passed — `v2` Retained Active):** `v3` passed 11 criteria (fresh accuracy/rejection gains, fresh genuine non-regression, acceptance ≥ 85%, accepted accuracy ≥ 95%, historical genuine ≥ -5.0 pp, no class collapse, CPU latency `< 100 ms` / `299.42 MiB` RSS, SHA-256 integrity, API hardening). It failed **Criterion #8** (historical synthetic E2E ≥ -5.0 pp; actual `-36.02 pp` because `v3` rejected `91/186` degraded `drew-ipp` invoices under `min_max_train_similarity=0.24`, though accepted synthetic accuracy was `93/95 = 97.89%`).

### Structural Evidence Checks on Active `v2` (`ml/structural.py`)
- **Validation (`val_additional_known`, Letter `n=15`):** Wrong high-confidence `Letter → Form` accepts dropped from **`14/15`** to **`0/15`** (`0` regressions on Form, Resume, Unknown).
- **Fresh Held-Out (`n=262`):** E2E accuracy unchanged at `51.15%` (conflicted docs reject to `Unknown` + manual review). Coverage: `68.70% → 60.69%`. **Accepted accuracy:** `46.67% (84/180)` → **`52.83% (84/159, +6.16 pp)`**, eliminating all **`21/21`** `Letter → Form` wrong accepts (`0` regressions on Form/Invoice/Receipt). Manual review rate: `41.60% → 48.47%`.
- **Historical Held-Out (`n=373`):** `0` regressions (`80.70%` E2E, `85.08%` accepted accuracy, `58.82%` Unknown rejection). CPU overhead: `+0.33` to `+5.20 ms/doc`.

### Classification Artifact SHA-256 Checksums
- Active manifest (`models/active_model.json`, `v2`): `247ec7ab2fa48b0b23c05ab1779ba38c2d1451cab2992af58817fc19fe2e31e`
- V1 pipeline: `f3ea2465833ffbdc4e48bf2b7ff74f95135de078c0ed1c1e08ecb5fb687c9e98`
- V2 pipeline / similarity / config: `58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da` / `0045691d853fc3d79c737d6fd3980a1e498ce3f9d85853e3e0a245a14acf6553` / `d81b21feaec0f385a317f206e4e1bb69d6d85f4bb4acc7c76b85d8491f79ecbb` (`config_sha256: 4f22cd9f...`)
- V3 pipeline / similarity / config: `929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c` / `ec16854397a7f3bafed5540c09af5a592cde0b58e45feb9eb6091d56fd9ee677` / `9a5c8c1da29c6b22cd67d5a2735d3799c58cb7f7b405b73ece9306a7338718b6` (`config_sha256: 71c43744...`)

---

## 2. PII Detection (`distilbert-base-cased` & Hybrid Profiles)

- **Checkpoint (`models/pii/full/best_model/`):** `distilbert/distilbert-base-cased` (rev `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, `65,205,523` params, FP32, `max_length=384`, `stride=64`, partial-label marginal loss across `19` BIO tags / `9` canonical categories). Weights: `260,834,428` B, SHA-256 `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`.
- **Training Run:** Google Colab Tesla T4 (`fp16=False`, `seed=42`, `effective_batch_size=16`, `lr=5e-5`, `19,943` synthetic docs, `2` epochs / `3,398` steps, `2,105.74s` compute, `2,097.56 MiB` peak VRAM). Export archive SHA-256: `d14322c48afd9e453e2d7b6fb7de2c1b1fe0e3868647faa7898a78ebbfc51766`. Local CPU reload (`cpu_threads=2`): cold load `47.86s`, warm mean `226.39 ms` (median `53.89 ms`), peak RSS `845.52 MiB`.
- **Detector Profiles:** `hybrid_default` (frozen benchmarked profile with EMAIL repair, Luhn+IIN, IBAN Mod-97, Verhoeff Aadhaar, PAN, UPI_ID) and `hybrid_document_aware` (API default adding layout-aware contextual rules and fee/scheme/institution false-positive suppression).

### Validation Set (`3,464` Synthetic Docs, `11,909` Gold Entities)

| System | Precision | Recall | Micro-F1 | Macro-F1 | Partial-Span F1 | Reliable Neg FPR (`305` docs) |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic Regex/Checksum Baseline | `88.17%` | `26.79%` | `41.09%` | `49.11%` | `41.67%` | **`0.98%`** |
| Representative DistilBERT (`5,000` train docs) | `88.26%` | `92.20%` | `90.18%` | `88.67%` | `94.20%` | `8.85%` |
| **Selected Full DistilBERT (`19,943` docs)** | **`90.93%`** | **`94.32%`** | **`92.59%`** | **`90.98%`** | **`95.35%`** | `6.89%` (`21/305`) |

*Per-entity validation (`11/14` targets passed; `val_loss=0.016248`, `TP=11,232`, `FP=1,121`, `FN=677`, `2,152` unscorable):* `PERSON` `90.97% P / 93.36% R / 92.15% F1` (below `95%` R target), `EMAIL` `91.70% P / 94.57% R / 93.12% F1` (below `95%` R target), `PHONE` `92.08% P / 97.25% R / 94.60% F1`, `ADDRESS` `82.17% P / 89.49% R / 85.67% F1`, `DOB` `97.95% P / 99.42% R / 98.68% F1`, `ID_NUMBER` `95.37% P / 98.12% R / 96.73% F1`, `PASSPORT` `83.56% P / 76.25% R / 79.74% F1` (`n=80`, below `80%` R target), `BANK_ACCOUNT` `85.28% P / 91.33% R / 88.20% F1`, `CREDIT_CARD` `87.55% P / 92.43% R / 89.92% F1`. By source: `nemotron_pii` `97.74%` vs. `gretel_finance` `81.66%` micro-F1. Deterministic baseline (`PERSON`/`ADDRESS` unsupported): `63.15%` supported-7 macro-F1, `0.48%` combined neg FPR (`3/626`), `2.05 ms/doc`.

### Frozen Independent Held-Out Test (`6,214` Synthetic Docs, `21,873` Gold Entities)
CPU FP32 (`cpu_threads=2`, `252.3 ms/doc` neural + `1.39 ms/doc` hybrid overhead, `1,228.99 MiB` peak RSS):

| Partition (`Docs / Gold`) | System | Precision | Recall | Micro-F1 | Macro-F1 | Partial F1 | Rel Neg FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **Combined All (`6,214 / 21,873`)** | Original Neural | `78.57%` | `83.70%` | `81.05%` | `81.92%` | `90.99%` | `6.52%` (`27/414`) |
| **Combined All (`6,214 / 21,873`)** | **`hybrid_default`** | **`78.82%`** | **`83.83%`** | **`81.25%`** | **`82.25%`** | **`91.05%`** | `6.52%` (`27/414`) |
| `test_in_domain` (`4,095 / 15,113`) | `hybrid_default` | `91.97%` | `94.77%` | **`93.35%`** | `90.98%` | `96.04%` | `4.82%` (`17/353`) |
| `test_template_heldout` (`381 / 1,313`) | `hybrid_default` | `75.53%` | `86.98%` | **`80.85%`** | `79.62%` | `86.80%` | `16.39%` (`10/61`) |
| `test_source_heldout` (`OpenPII-1M`, `963 / 3,592`) | `hybrid_default` | `60.35%` | `58.10%` | **`59.21%`** | `47.54%` | `83.89%` | — |
| `test_indian_stress` (`Maskara`, `775 / 1,855`) | `hybrid_default` | `28.89%` | `42.37%` | **`34.35%`** | `42.52%` | `71.28%` | — |

- **Entity highlights (`hybrid_default`, `TP/FP/FN` `18,337/4,927/3,536`):** `EMAIL` F1 `93.69% → 95.50%`, `CREDIT_CARD` `80.80% → 81.78%`, `BANK_ACCOUNT` `88.42%`, `PHONE` `85.19%`, `ID_NUMBER` `84.00%`, `PERSON` `77.52%`, `DOB` `94.59%`, `ADDRESS` `67.68%`, `PASSPORT` `65.53%`; category-restricted neg FPR `1.01%` (`4/395`).
- **Indian subtypes (`test_indian_stress`, `n=775`):** `UPI_ID` (`n=31`) **`100.00%` F1** (`31/31`); `PAN` (`n=31`) `100.00%` P / `12.90%` R (`22.86%` F1); `AADHAAR` (`n=243`) `28.57%` P / `2.47%` R (`4.55%` F1 — mostly non-Verhoeff synthetic 12-digit IDs in Maskara).
- **Functional check (`hybrid_document_aware`):** Verified on a real scrambled multi-column fee receipt PDF and fictional fixtures (recovering Student Name, Student-ID, Operator Name; removing 3 fee/scheme FPs in `942.87 ms`). No aggregate F1 benchmark is claimed for `hybrid_document_aware`.

---

## 3. Synthetic OCR Retry Benchmark

Evaluated on **synthetic ground-truth PNG scans** rendered with TrueType fonts and programmatic corruptions (native digital PDFs are untouched):

| Synthetic Scan Case | Action | CER (`base → sel`) | WER (`base → sel`) | Conf (`base → sel`) | CPU Time |
|---|---|---:|---:|---:|---:|
| `clean_scan` | 0 retries | `0.000 → 0.000` | `0.000 → 0.000` | `95.71 → 95.71` | `880 ms` |
| `low_res` (`720x520`) | 0 retries | `0.004 → 0.004` | `0.053 → 0.053` | `90.73 → 90.73` | `1,287 ms` |
| `blurred` / `low_contrast` | Retry ran, retained baseline | `0.000 → 0.000` | `0.000 → 0.000` | `95.13` / `95.80` | `2,005–2,064 ms` |
| `dark_uneven` | `illumination_normalize`, `contrast_stretch` (accepted) | `0.216 → 0.000` | `0.391 → 0.000` | `82.48 → 95.74` | `2,482 ms` |
| `skewed_4.5deg` | `deskew` (accepted) | `0.527 → 0.000` | `0.419 → 0.000` | `87.99 → 95.70` | `1,883 ms` |
| `noisy_salt_pepper` | `denoise` (accepted) | `0.143 → 0.000` | `0.403 → 0.000` | `77.76 → 94.73` | `1,857 ms` |

*Limitation: Real camera captures with perspective distortion, stains, handwriting, or sub-`50px` fonts were not independently benchmarked.*

---

## 4. End-to-End Runtime Latency & Functional Checks

- **Structured Extraction & Validation (Gemini `gemini-3.5-flash-lite`):** Verified across all 5 extraction schemas + `Unknown` bypass (`1,914–4,156 ms` per Gemini call; `consistent` `13/13` & `15/15` checks, `inconsistent` arithmetic caught, `0` leaked PII/keys, `25.8–26.1s` total E2E across dual approvals).
- **RAG Indexing & Q&A (`all-MiniLM-L6-v2` + PostgreSQL `16.16` / `pgvector 0.8.6`):** PDF upload + index `348–352 ms`, semantic search `122.3 ms`, `qa/prepare` `226.1 ms`, live Gemini Q&A `2,837–4,703 ms`, combined server RSS `1,069 MiB`.
- **Agent Orchestration (LangGraph + ADK):** Local classify `113.8 ms`, PDF index `519.2 ms`, search `179.9 ms`, combined RSS `1,323–1,345 MiB`; upstream `503`/`504` responses degraded cleanly to `clarification_required` / `partial_success`.
- **Permanent PDF & Image Redaction (`TestClient`, PII model loaded):** `digital_3page_pdf` (`prepare 411.8 ms`, `generate+verify 114.5 ms`), `scanned_1page_pdf` (`967.5 ms` / `268.7 ms`), `skewed_png_with_meta` (`1,240.4 ms` / `161.3 ms`), `multipage_2page_tiff` (`2,091.6 ms` / `200.0 ms`).

---

## 5. Test Results & Verification Limitations

### Current Test Suite Inventory (`49` files, `250` test functions)
- **Classification & API (11):** `test_environment.py`, `test_dataset.py`, `test_preprocessing.py`, `test_training.py`, `test_evaluation.py`, `test_v2_reliability.py`, `test_v3_dataset.py`, `test_v3_model.py`, `test_phase174_eval.py`, `test_api.py`, `test_api_hardening.py`.
- **PII Detection & Masking (11):** `test_stage2_pii_init.py`, `test_stage2_pii_data.py`, `test_stage2_pii_preprocess.py`, `test_stage2_pii_training.py`, `test_stage2_pii_import.py`, `test_stage2_pii_error_analysis.py`, `test_stage2_pii_hybrid.py`, `test_stage2_pii_independent_eval.py`, `test_stage2_pii_masking.py`, `test_stage2_pii_reliability_fixes.py`, `test_stage2_pii_api.py`.
- **GenAI Extraction & Validation (5):** `test_stage3_genai_init.py`, `test_stage3_genai_extraction.py`, `test_stage3_genai_validation_summary.py`, `test_stage3_genai_workflow.py`, `test_stage3_genai_api.py`.
- **RAG & pgvector (5):** `test_stage4_rag_chunking.py`, `test_stage4_rag_embeddings.py`, `test_stage4_rag_pgvector.py`, `test_stage4_rag_qa.py`, `test_stage4_rag_api.py`.
- **Agents (5):** `test_stage5_agent_tools.py`, `test_stage5_langgraph.py`, `test_stage5_adk.py`, `test_stage5_agent_integration.py`, `test_stage5_agent_api.py`.
- **Frontend, Auth, Redaction & Deployment (8):** `test_stage6_frontend.py`, `test_stage6_auth.py`, `test_stage6_integration.py`, `test_stage6_classification_ocr_improvements.py`, `test_stage6_redaction.py`, `test_stage6_ai_reliability.py`, `test_stage6_cloud_config.py`, `test_stage6_model_provisioning.py`.
- **UI Refinements & Fixes (4):** `test_phase1_ui_refinement.py`, `test_phase2_ui_refinement.py`, `test_phase11_1_fixes.py`, `test_phase11_2_fixes.py`.

### Historical Verification Summary (Prior Runs, Not Re-Executed During Cleanup)
- Prior feature/closure runs passed across classification/API hardening (`58 passed`), PII data/masking/eval (`87 passed`), GenAI & RAG mocked + live PostgreSQL suites, agent orchestration (`41 passed`), auth (`32 passed`), integration (`34 passed`), UI polish (`13 + 5 passed` + Chromium E2E), structural/OCR (`25 + 6 + 7 passed`), permanent redaction + canvas (`17 + 7 passed` + Chromium E2E), AI reliability (`28 passed`), and the `2026-12-13` smoke suite (`21 passed, 1 warning in 171.41s`). Detailed historical logs remain in Git history.

### Recent Cleanup Regression Runs (`2026-12-29`, PostgreSQL Stopped Locally)
- **Light CPU/config/UI/notebook subset:** **`35 passed, 1 failed in 206.52s`**. Passed: `test_environment.py` (`7/7`), `test_stage2_pii_init.py` (`3/3`), `test_stage2_pii_training.py` (`9/9`, including notebook contract), `test_stage6_frontend.py` (`5/5`), `test_stage6_cloud_config.py` (`8/8`), `test_stage6_model_provisioning.py` (`3/4`).
  - Failed: `test_stage6_model_provisioning.py::test_lazy_model_loading_preserves_readiness_thread_safety_and_predictions` hit `ml.rag.database.DatabaseConnectionError: ConnectionTimeout` during FastAPI lifespan startup (`backend/main.py:267` → `auth_svc.ensure_schema_ready(raise_on_failure=False)`). Confirmed pre-existing on `main` because `ensure_schema_ready` catches `(DatabaseConfigurationError, psycopg.Error, OSError)` but omits `DatabaseConnectionError` (`RuntimeError`).
- **Touched-module subset:** **`25 passed, 6 errors in 129.54s`**. Passed: `test_dataset.py` (`4/4`), `test_stage3_genai_init.py` (`5/5`), `test_stage5_adk.py` (`3/3`), `test_stage6_frontend.py` (`5/5`), `test_stage6_cloud_config.py` (`8/8`). Errored at fixture setup: `test_stage4_rag_qa.py` (`0/6`, PostgreSQL not running on `127.0.0.1:5432`).
- **Verification Limitation:** Full 49-file regression and live PostgreSQL/browser E2E suites were not re-executed during cleanup because no local PostgreSQL service was running.

*(Dataset provenance, pinned revisions, and Colab retraining instructions live in [../DATASETS.md](../DATASETS.md).)*
