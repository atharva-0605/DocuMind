# DocuMind — Consolidated Model Evaluation Report

This document consolidates previously measured evaluation metrics across Stages 1–6. **No models were retrained or re-evaluated during Phase 6.6.** Evaluation partitions, origin types (genuine vs. synthetic), historical vs. fresh benchmarks, closed-set vs. accepted metrics, and active vs. experimental models are kept strictly separated.

---

## 1. Stage 1 — Classical ML Document Classification

### Active vs. Candidate Models
- **Active Production Default (`models/v2/`):** Word-level TF-IDF (1,2-grams, max 20,000 features) + Temperature-Scaled Logistic Regression (`T = 0.1202`), paired with cosine similarity `Unknown` rejection (`max_prob_threshold=0.70`, `margin_threshold=0.05`, `soft_prob_threshold=0.95`, `min_max_train_similarity=0.12`, `review_confidence_threshold=0.85`). Enhanced in Phase 6.5.3.1 with `structural_checks_enabled=True` (`ml/structural.py`).
- **Experimental Candidate (`models/v3/`, Inactive):** Word + char-ngram FeatureUnion + Sigmoid-Calibrated LinearSVC (`ml/predict_v3.py`), preserved under `models/v3/` for comparison/rollback via `ml/manage_active_model.py`.

### Dataset Composition (`<DATA_DIR>` & `<DATA_DIR_V3>`)
- **Historical Benchmark (`n = 373`):** `test_genuine` (`102`: `Receipt 27`, `Letter 37`, `Form 31`, `Resume 7` from `Careerflow/ResumeBench` final-eval-only), `test_synthetic` (`186`: `Invoice 123` mostly `drew-ipp`, `Receipt 8`, `Resume 30`, `Form 25`), `unknown_test` (`85` genuine `DocLayNet-v1.2`).
- **Fresh Independent Benchmark (`n = 262`, Protocol `95d8ca5`):** `test_fresh_genuine` (`104`: `ICDAR2019-SROIE Receipt 44`, `FEC Advisory Opinions Letter 30`, `IRS Blank Forms 30`), `test_fresh_synthetic` (`40`: held-out `FATURA2` `Invoice`), `unknown_test_fresh` (`118`: `CUAD 50`, `Panhapich bank-statement 35` synthetic, `PubLayNet 33`). Genuine `Invoice` and genuine training `Resume` remain unavailable publicly.

### Baseline V2 vs. Experimental V3 (Without Phase 6.5.3.1 Structural Checks)

*Protocol lock commit `95d8ca5`. Note: pure `SigmoidCalibratedPipeline.predict()` scored `255/258` (`98.84%`) on known dev docs vs. `253/258` (`98.06%`) runtime candidate accuracy because 2 legitimate `ICDAR2019-SROIE` receipts triggered the runtime `insufficient_text` gate.*

| Benchmark Split & Metric | V2 (Active Default Baseline) | V3 (Experimental Candidate) | Notes |
|---|---:|---:|---|
| **Fresh Open-Set Accuracy (`n=262`)** | `51.15%` (`134/262`) | **`90.84%`** (`238/262`) | `+39.69 pp` (95% CI `[+32.96, +46.25 pp]`) |
| **Fresh Genuine E2E (`n=104`)** | `68.27%` (`71/104`) | **`100.00%`** (`104/104`) | V2 candidate closed-set `75.00%` (`78/104`) |
| **Fresh Synthetic Invoice E2E (`n=40`)** | `32.50%` (`13/40`) | **`100.00%`** (`40/40`) | V2 candidate closed-set `67.50%` |
| **Fresh Combined Known E2E (`n=144`)** | `58.33%` | **`100.00%`** | `+41.67 pp` (95% CI `[+32.68, +51.41 pp]`) |
| **Fresh `Unknown` Rejection (`n=118`)** | `42.37%` (`50/118`) | **`79.66%`** (`94/118`) | V3 false accepts: `8` CUAD, `8` Bank Stmt, `8` PubLayNet |
| **Fresh Known ECE / NLL (`n=144`)** | `0.1662` / `0.6686` | **`0.0058`** / **`0.0060`** | AUROC (`Conf*Sim`): `0.6242` -> **`0.9986`** |
| **Fresh Avg / P95 Latency** | `22.40 ms` / `71.33 ms` | `34.68 ms` / `117.35 ms` | Optimized V3 dev latency: `101.70 ms` -> `22.03 ms` |
| **Historical Open-Set Accuracy (`n=373`)** | **`80.70%`** (`301/373`) | `62.47%` (`233/373`) | V2 kept active because V3 failed Gate #8 |
| **Historical Genuine E2E (`n=102`)** | `89.22%` (`91/102`) | **`90.20%`** | Both `100.00%` (`7/7`) on `ResumeBench` |
| **Historical Synthetic E2E (`n=186`)** | **`86.02%`** (`160/186`) | `50.00%` (`93/186`) | **Gate #8 FAIL (`-36.02 pp`)** on degraded `drew-ipp` invoices |
| **Historical `Unknown` Rejection (`n=85`)** | **`58.82%`** (`50/85`) | `56.47%` (`48/85`) | — |

**Source-Specific Fresh Breakdown (`n=262`):** `ICDAR2019-SROIE` Receipt (`n=44`): V2 `84.09%` / V3 `100.00%`; `FATURA2` Invoice (`n=40`): V2 `32.50%` / V3 `100.00%`; `FEC Advisory Opinions` Letter (`n=30`): V2 `13.33%` / V3 `100.00%`; `U.S. IRS Blank Forms` (`n=30`): both `100.00%`; `CUAD` Unknown (`n=50`): V2 `12.00%` / V3 `84.00%`; `Panhapich` Bank Stmt Unknown (`n=35`): V2 `51.43%` / V3 `77.14%`; `PubLayNet` Unknown (`n=33`): V2 `78.79%` / V3 `75.76%`.

**Frozen Promotion Gates (`11/12` Passed — `v2` Retained Default):** V3 passed Gates #1–#7 and #9–#12 (fresh open-set delta `>= +3.0 pp`, fresh unknown rejection `>= +5.0 pp`, fresh genuine non-regression, known acceptance `>= 85%`, accepted accuracy `>= 95%`, historical genuine `>= -5.0 pp`, no class collapse, CPU latency `< 100 ms` / `299.42 MiB` RSS, SHA-256 integrity, API hardening). **Gate #8 FAILED** (`historical synthetic E2E >= -5.0 pp`; actual `-36.02 pp` because `v3` rejected `91/186` degraded `drew-ipp` synthetic invoices under `min_max_train_similarity=0.24`, though accepted synthetic accuracy was `93/95 = 97.89%`).

**Stage 1 Verified Artifact SHA-256 Checksums:**
- Active manifest (`models/active_model.json`, `v2`): `247ec7ab2fa48b0b23c05ab1779ba38c2d1451cab2992af58817fc19fe2e31e`
- V1 pipeline: `f3ea2465833ffbdc4e48bf2b7ff74f95135de078c0ed1c1e08ecb5fb687c9e98`
- V2 pipeline / similarity / config: `58b037765895763789a9e960d500eec8cec8d8a3241adb8bbe4c9521f0dac1da` / `0045691d853fc3d79c737d6fd3980a1e498ce3f9d85853e3e0a245a14acf6553` / `d81b21feaec0f385a317f206e4e1bb69d6d85f4bb4acc7c76b85d8491f79ecbb` (`config_sha256: 4f22cd9f...`)
- V3 pipeline / similarity / config: `929c485e19645f35317433becbccb0fe881762c2f17340a0602247c583c8632c` / `ec16854397a7f3bafed5540c09af5a592cde0b58e45feb9eb6091d56fd9ee677` / `9a5c8c1da29c6b22cd67d5a2735d3799c58cb7f7b405b73ece9306a7338718b6` (`config_sha256: 71c43744...`)

### Phase 6.5.3.1 Structural Evidence Checks on Active V2 (`ml/structural.py`)
Enabled by default (`structural_checks_enabled=True`) without altering frozen `models/v2/` weights:
- **Validation (`val_additional_known`, `Letter n=15`):** Wrong high-confidence `Letter -> Form` accepts dropped from **`14/15`** to **`0/15`** (`0` regressions on `Form n=40`, `Resume n=28`, `Unknown n=131`).
- **Fresh Held-Out (`n=262`):**
  - End-to-End Open-Set Accuracy: `51.15%` (`134/262`) unchanged (conflicted docs reject to `Unknown` + manual review rather than guessing).
  - Coverage (`accepted / total`): `68.70%` (`180/262`) -> `60.69%` (`159/262`).
  - **Accepted Prediction Accuracy (`correct_accepted / accepted`):** `46.67%` (`84/180`) -> **`52.83%`** (`84/159`, `+6.16 pp`), eliminating all **`21/21`** fresh `Letter -> Form` wrong accepts with `0` regressions on Form (`30/30`), Invoice (`13/40`), or Receipt (`37/44`).
  - Manual Review Rate (`rejected + accepted < 0.85`): `41.60%` (`109/262`) -> `48.47%` (`127/262`).
- **Historical Held-Out (`n=373`):** `0` regressions across all metrics (`80.70%` E2E, `85.08%` accepted accuracy, `58.82%` `Unknown` rejection, `37/37` Letter & Resume).
- **CPU Overhead:** `+0.33` to `+5.20 ms/doc` (`5.98–18.09 ms/doc`).

### Stage 1 Classification Limitations
- Under modern domain shift, `v2` retains `13.33%` fresh `Letter` E2E accuracy, `32.50%` fresh `Invoice` accuracy, and `42.37%` fresh `Unknown` rejection; tabular `Unknown` documents (bank statements, layout pages) still cause moderate false acceptances, deferred to Stage 3 semantic fallback + human confirmation.

---

## 2. Stage 2 — DistilBERT & Hybrid PII Detection

### Model & Training Context
- **Active Checkpoint (`models/pii/full/best_model/`):** `distilbert/distilbert-base-cased` (rev `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`, `65,205,523` params, FP32, `max_length=384`, `stride=64`, partial-label marginal loss across `19` BIO tags / `9` canonical categories, `model.safetensors` `260,834,428` B, SHA-256 `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`). Fine-tuned on Google Colab **Tesla T4** (`fp16=False`, `seed=42`, `effective_batch_size=16`, `lr=5e-5`, `19,943` synthetic train docs, `2` epochs / `3,398` steps, `2,105.74s` compute, `2,097.56 MiB` peak alloc VRAM). Note: FP32 default avoided T4 FP16 initial `65536` scale overflow; `92.87%` `'O'` token dominance motivated longer runs than 2-epoch smoke checks.
- **Colab Artifact Import Integrity:** Imported from allowlisted `colab_trained_pii_artifacts.zip` (`24` entries, `242,909,418` B, SHA-256 `d14322c48afd9e453e2d7b6fb7de2c1b1fe0e3868647faa7898a78ebbfc51766`). Local CPU reload (`cpu_threads=2`, FP32): cold load `47.86s`, warm mean `226.39 ms` (median `53.89 ms`), peak RSS `845.52 MiB`.
- **Detector Profiles:**
  - `hybrid_default` (`ml/pii/hybrid.py`): Frozen benchmarked profile adding EMAIL boundary repair, Luhn+IIN `CREDIT_CARD`, IBAN Mod-97, Verhoeff `AADHAAR`, `PAN`, and `UPI_ID`.
  - `hybrid_document_aware` (`ml/pii/contextual.py`, default in API routes since Phase 2.8): Adds layout-aware contextual `PERSON`/`ID_NUMBER` rules and conservative fee/scheme/institution FP suppression while flagging ambiguous cases for review.

### Validation Set (`3,464` Synthetic Docs, `11,909` Gold Entities)

| System | Precision | Recall | Micro-F1 | Macro-F1 | Partial-Span F1 | Reliable Neg FPR (`305` docs) |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic Regex/Checksum Baseline | `88.17%` | `26.79%` | `41.09%` | `49.11%` | `41.67%` | **`0.98%`** |
| Representative DistilBERT (`5,000` train docs, Colab-only) | `88.26%` | `92.20%` | `90.18%` | `88.67%` | `94.20%` | `8.85%` |
| **Selected Full DistilBERT (Neural, `19,943` train docs)** | **`90.93%`** | **`94.32%`** | **`92.59%`** | **`90.98%`** | **`95.35%`** | `6.89%` (`21/305`) |

*Per-entity validation summary (`11/14` dev targets passed; `val_loss=0.016248`, `TP=11,232`, `FP=1,121`, `FN=677`, `2,152` unscorable partial-annotation predictions):* `PERSON` `90.97% P / 93.36% R / 92.15% F1` (missed `95%` R target), `EMAIL` `91.70% P / 94.57% R / 93.12% F1` (missed `95%` R target), `PHONE` `92.08% P / 97.25% R / 94.60% F1`, `ADDRESS` `82.17% P / 89.49% R / 85.67% F1`, `DOB` `97.95% P / 99.42% R / 98.68% F1`, `ID_NUMBER` `95.37% P / 98.12% R / 96.73% F1`, `PASSPORT` `83.56% P / 76.25% R / 79.74% F1` (`n=80`, missed `80%` R target), `BANK_ACCOUNT` `85.28% P / 91.33% R / 88.20% F1`, `CREDIT_CARD` `87.55% P / 92.43% R / 89.92% F1`. By source: `nemotron_pii` achieved `97.74%` micro-F1 vs. `gretel_finance` `81.66%`; single-window docs (`95.49%`) outperformed multi-window docs (`85.70%`). Deterministic baseline (`PERSON`/`ADDRESS` unsupported): `63.15%` supported-7 macro-F1, `0.48%` combined neg FPR (`3/626`), `2.05 ms/doc`.

### Frozen Independent Held-Out Test Evaluation (`6,214` Synthetic Docs, `7,883` Windows, `21,873` Gold Entities)
Evaluated single-pass on CPU (`FP32`, `cpu_threads=2`, `252.3 ms/doc` neural + `1.39 ms/doc` hybrid overhead, `1,228.99 MiB` peak RSS):

| Partition (`Docs / Gold`) | System | Precision | Recall | Micro-F1 | Macro-F1 | Partial F1 | Rel Neg FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| **Combined All (`6,214 / 21,873`)** | Original Neural | `78.57%` | `83.70%` | `81.05%` | `81.92%` | `90.99%` | `6.52%` (`27/414`) |
| **Combined All (`6,214 / 21,873`)** | **`hybrid_default`** | **`78.82%`** | **`83.83%`** | **`81.25%`** | **`82.25%`** | **`91.05%`** | `6.52%` (`27/414`) |
| `test_in_domain` (`4,095 / 15,113`) | `hybrid_default` | `91.97%` | `94.77%` | **`93.35%`** | `90.98%` | `96.04%` | `4.82%` (`17/353`) |
| `test_template_heldout` (`381 / 1,313`) | `hybrid_default` | `75.53%` | `86.98%` | **`80.85%`** | `79.62%` | `86.80%` | `16.39%` (`10/61`) |
| `test_source_heldout` (`OpenPII-1M`, `963 / 3,592`) | `hybrid_default` | `60.35%` | `58.10%` | **`59.21%`** | `47.54%` | `83.89%` | — |
| `test_indian_stress` (`Maskara`, `775 / 1,855`) | `hybrid_default` | `28.89%` | `42.37%` | **`34.35%`** | `42.52%` | `71.28%` | — |

- **Priority Entity Gains (`hybrid_default` vs. Neural on `6,214` docs, `TP/FP/FN` `18,337/4,927/3,536`):** `EMAIL` F1 `93.69% -> 95.50%` (`n=2,210`); `CREDIT_CARD` F1 `80.80% -> 81.78%` (`n=526`); `BANK_ACCOUNT` `88.42%`, `PHONE` `85.19%`, `ID_NUMBER` `84.00%`, `PERSON` `77.52%`, `DOB` `94.59%`, `ADDRESS` `67.68%`, `PASSPORT` `65.53%`; category-restricted negative FPR `1.01%` (`4/395`). Indian subtypes (`test_indian_stress`, `n=775`): `UPI_ID` (`n=31`) **`100.00%` F1** (`31/31`, neural misclassified `30/31` as `EMAIL`); `PAN` (`n=31`) `100.00%` precision / `12.90%` recall (`22.86%` F1); `AADHAAR` (`n=243`) `28.57%` precision / `2.47%` recall (`4.55%` F1, due to synthetic non-Verhoeff 12-digit strings in Maskara).
- **Phase 2.8 `hybrid_document_aware` Verification:** Verified functionally on a real scrambled multi-column fee receipt PDF and fictional fixtures (recovering missed Student Name, Student-ID, and Operator Name while eliminating `3` fee/scheme false positives and enabling `review_required=true` in `942.87 ms`). No aggregate F1 benchmark was claimed for `hybrid_document_aware` over the 6,214-doc synthetic set.

---

## 3. Phase 6.5.3.1 — Quality-Aware OCR Improvements (Synthetic Ground Truth)

Evaluated on **synthetic ground-truth PNG scans** rendered with TrueType fonts and programmatic corruptions (native digital PDFs remain untouched):

| Synthetic Scan Case | Detected Flags | Selected Action | Baseline -> Selected CER | Baseline -> Selected WER | Conf (`base -> sel`) | CPU Time |
|---|---|---|---:|---:|---:|---:|
| `clean_scan` | `[]` | 0 retries | `0.000 -> 0.000` | `0.000 -> 0.000` | `95.71 -> 95.71` | `880 ms` |
| `low_res` (`720x520`) | `['low_resolution']` | 0 retries | `0.004 -> 0.004` | `0.053 -> 0.053` | `90.73 -> 90.73` | `1,287 ms` |
| `blurred` / `low_contrast` | `['blurred_text']` / `['low_contrast']` | Retry ran, retained baseline | `0.000 -> 0.000` | `0.000 -> 0.000` | `95.13` / `95.80` | `2,005–2,064 ms` |
| `dark_uneven` | `['low_contrast', 'excessive_darkness']` | `illumination_normalize`, `contrast_stretch` (**accepted**) | `0.216 -> 0.000` | `0.391 -> 0.000` | `82.48 -> 95.74` | `2,482 ms` |
| `skewed_4.5deg` | `['skewed_orientation']` | `deskew` (**accepted**) | `0.527 -> 0.000` | `0.419 -> 0.000` | `87.99 -> 95.70` | `1,883 ms` |
| `noisy_salt_pepper` | `['excessive_noise']` | `denoise` (**accepted**) | `0.143 -> 0.000` | `0.403 -> 0.000` | `77.76 -> 94.73` | `1,857 ms` |

*Limitation:* Real-world perspective keystone distortion, handwritten overlays, heavy stains, or sub-`50px` fonts were not independently benchmarked.

---

## 4. Stages 3, 4, 5 & 6 — Functional Verification & Measured Latency

Unlike Stages 1 and 2, Stages 3–5 do not introduce new trained weights; they are verified via automated mocked/PostgreSQL test suites and live fictional end-to-end runs (`gemini-3.5-flash-lite`, CPU `all-MiniLM-L6-v2`):

- **Stage 3 GenAI Extraction, Validation & Summary:**
  - Verified live across all 5 extraction schemas (`Commercial Invoice`, `Retail Receipt`, `Educational Fee Receipt`, `Resume`, `Formal Letter`, `Application Form`) plus `Unknown` bypass (`1,914–4,156 ms` per Gemini extraction call, `0` schema hallucinations, `0` leaked PII/keys).
  - Live E2E resumable workflow (`uvicorn` + `gemini-3.5-flash-lite` on fictional fee challan & inconsistent invoice): `consistent` (`13/13` & `15/15` checks), `inconsistent` (`subtotal + tax != total` flagged accurately), `is_deterministic_validation_overridden=False`, `25.8–26.1s` total E2E latency across dual checkpoints.
- **Stage 4 RAG Indexing, Retrieval & Citation Grounding:**
  - Local `all-MiniLM-L6-v2` (384-D) + PostgreSQL `16.16` / `pgvector 0.8.6` live E2E (`uvicorn`): PDF upload + index `348.3–351.8 ms`, semantic search `122.3 ms`, `qa/prepare` `226.1 ms`, live Gemini Q&A `2,837–4,703 ms`, `insufficient_evidence` local fast-path `0.0 ms` Gemini time, combined server RSS **`1,069.13 MiB`** (`1,071.61 MiB` tree).
  - Citation verifier deterministically rejects fabricated `chunk_id`/`document_id`/quotes and downgrades ungrounded claims to `insufficient_evidence`.
- **Stage 5 Agentic Orchestration (LangGraph + Google ADK):**
  - Live `uvicorn` + PostgreSQL 16.16 (`AGENT_ENABLED=true`): session `63.25 ms`, local classification `113.83 ms`, PDF index `519.19 ms`, search `179.94 ms`, combined Stage 1–5 server RSS **`1,322.63–1,345.08 MiB`**.
  - Live ADK (`gemini-3.5-flash-lite`, `max_adk_attempts=1`) verified in Phase 5.3; transient upstream `503 UNAVAILABLE` / `504 DEADLINE_EXCEEDED` spikes observed in Phases 5.5 and 6.5.3.3 degraded cleanly to `clarification_required` / `partial_success`.
- **Stage 6 Permanent PDF & Image Redaction (`TestClient`, Stage 2 Loaded):**
  - `digital_3page_pdf` (`10` regions): `prepare = 411.8 ms`, `generate + verify = 114.49 ms`.
  - `scanned_1page_pdf` (`4` regions): `prepare = 967.47 ms`, `generate + verify = 268.7 ms`.
  - `skewed_png_with_meta` (`4` regions): `prepare = 1,240.4 ms`, `generate + verify = 161.28 ms`.
  - `multipage_2page_tiff` (`2` regions): `prepare = 2,091.57 ms`, `generate + verify = 200.0 ms`.

*(Dataset provenance, pinned revisions, schemas, and Colab reproducibility live in [DATASETS.md](../DATASETS.md). Consolidated test inventory and verification records live in [final_test_report.md](final_test_report.md). Detailed prior stage-wise reports are preserved in Git history.)*
