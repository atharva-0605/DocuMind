# DocuSafe AI — Stage 2, Phase 2.5.1 Validation Error Analysis Report

**Subphase Decision:** **`GO`** (Diagnostic complete; all integrity, reproduction, reconciliation, privacy, and regression checks pass; ready for Phase 2.5.2 upon user approval)  
**Model Under Analysis:** `models/pii/full/best_model/` (`distilbert/distilbert-base-cased`, FP32, `65,205,523` parameters, SHA-256 `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`)  
**Dataset Partition:** Validation Only (`3,464` docs / `4,692` windows / `11,909` gold entities) — **zero held-out test access**  
**Stage 1 Active Model:** `v2` (`models/active_model.json`) — **unchanged** (`GET /api/v1/ready` HTTP `200`)  

---

## 1. Methodology & Integrity Verification

1. **Strict Diagnostic Isolation:** No weights, thresholds, BIO decoding rules, window aggregation rules, preprocessing mappings, frozen splits, or Stage 1 endpoints were modified.
2. **Pre-Flight Cryptographic Verification (`validation_reproduction.json`):**
   - `models/pii/full/best_model/model.safetensors`: `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`
   - `train.parquet`: `098f1e96ff060049af66a95a10ecf5d08bb94bd77402a08df6943824a40f2e5d`
   - `validation.parquet`: `3e7eda0a1011130537d80a37cf23115be9e32612f9bf478a7057a892959ff030`
   - `frozen_test_manifest.json`: `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`
3. **Privacy-Safe Instrumentation (`ml/pii/error_analysis.py`):** All structural/context checks run transiently in RAM; `assert_privacy_safe_payload()` blocks raw text, raw span strings, or identifying fields from every generated JSON artifact and visualization (`E:/DocuSafe_PII_Data/reports/phase_2_5_1/`).

---

## 2. Local CPU Validation Reproduction (`validation_reproduction.json`)

- **Runtime Setup:** CPU-only FP32, `model.eval()`, `torch.inference_mode()`, `cpu_threads=2`, `batch_size=16`, length-sorted batching (`294` batches over `4,692` windows).
- **Duration & Memory:** Full validation inference duration **`1,372.8s`** (`~22.9 min`; `396.3 ms/doc` amortized, `3.42 win/s`), start RSS `295.37 MiB`, peak RSS **`1,195.19 MiB`**.
- **Exact Parity with Colab GPU:** Zero metric or count drift across every reported validation statistic:

| Metric | Colab GPU (`T4`) | Local CPU (`i5-7200U`) | Delta (`CPU - Colab`) |
| --- | ---: | ---: | ---: |
| Validation Loss | `0.016248` | `0.016248` | `0.0` |
| Precision | `0.909253` | `0.909253` | `0.0` |
| Recall | `0.943152` | `0.943152` | `0.0` |
| Exact Micro-F1 | `0.925892` | `0.925892` | `0.0` |
| Macro-F1 | `0.909782` | `0.909782` | `0.0` |
| Partial-Span F1 | `0.953508` | `0.953508` | `0.0` |
| TP / FP / FN | `11,232 / 1,121 / 677` | `11,232 / 1,121 / 677` | `0 / 0 / 0` |
| Unscorable Predictions | `2,152` (`17` missing + `2,135` unsup) | `2,152` (`17` missing + `2,135` unsup) | `0` |

---

## 3. Entity-Level Error Analysis & Taxonomy (`per_entity_error_analysis.json`, `error_taxonomy_summary.json`)

### 3.1 Reconciled Per-Entity Metrics (`exact_reconciled = true`, `14,505 = 11,232 TP + 1,121 FP + 2,152 Unscorable`)

| Entity | Support | Total Preds | TP | FP | FN | Precision | Recall | Exact F1 | Partial F1 | Unscorable | FN Share | FP Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PERSON` | `4,912` | `5,605` | `4,586` | `455` | `326` | `90.97%` | `93.36%` | `92.15%` | `94.77%` | `564` | `48.15%` | `40.59%` |
| `EMAIL` | `1,087` | `1,228` | `1,028` | `93` | `59` | `91.70%` | `94.57%` | `93.12%` | `96.20%` | `107` | `8.71%` | `8.30%` |
| `PHONE` | `837` | `894` | `814` | `70` | `23` | `92.08%` | `97.25%` | `94.60%` | `96.46%` | `10` | `3.40%` | `6.24%` |
| `ADDRESS` | `1,370` | `1,703` | `1,226` | `266` | `144` | `82.17%` | `89.49%` | `85.67%` | `92.31%` | `211` | `21.27%` | `23.73%` |
| `DOB` | `1,199` | `1,543` | `1,192` | `25` | `7` | `97.95%` | `99.42%` | `98.68%` | `98.92%` | `326` | `1.03%` | `2.23%` |
| `ID_NUMBER` | `1,596` | `2,461` | `1,566` | `76` | `30` | `95.37%` | `98.12%` | `96.73%` | `97.78%` | `819` | `4.43%` | `6.78%` |
| `PASSPORT` | `80` | `92` | `61` | `12` | `19` | `83.56%` | `76.25%` | `79.74%` | `86.27%` | `19` (`17` miss) | `2.81%` | `1.07%` |
| `BANK_ACCOUNT` | `577` | `713` | `527` | `91` | `50` | `85.28%` | `91.33%` | `88.20%` | `92.38%` | `95` | `7.39%` | `8.12%` |
| `CREDIT_CARD` | `251` | `266` | `232` | `33` | `19` | `87.55%` | `92.43%` | `89.92%` | `93.80%` | `1` | `2.81%` | `2.94%` |

### 3.2 Primary Non-Overlapping Error Taxonomy & Dual Wrong-Category Mechanism

- **False Negatives (`677` total reconciled):** `completely_missed` (`279`, `41.2%`), `entity_fragmentation` (`121` gold entities, `17.9%`), `ends_too_early` (`64`), `incorrect_merging` (`59` gold entities), `starts_too_late` (`46`), `ends_too_late` (`45`), `both_boundaries_shifted` (`25`), `incorrect_category_exact_span` (`21`), `incorrect_category_boundary_shift` (`10`), `starts_too_early` (`4`), `unresolved_or_overlap_conflict` (`3`).
- **False Positives (`1,121` total reconciled):** `prediction_on_non_sensitive_text` (`622`, `55.5%`), `entity_fragmentation` (`255` excess fragments across `121` gold spans -> net `+134` extra FP count), `ends_too_early` (`64`), `starts_too_late` (`46`), `ends_too_late` (`45`), `incorrect_merging` (`29` merged spans covering `59` gold spans), `both_boundaries_shifted` (`25`), `incorrect_category_exact_span` (`21`), `incorrect_category_boundary_shift` (`10`), `starts_too_early` (`4`).
- **Wrong-Category Double Counting:** All `31` wrong-category pairs (`21` exact span + `10` shifted boundary) create `1 FN` on the gold category and `1 FP` on the predicted category simultaneously (`PASSPORT -> BANK_ACCOUNT=4, CREDIT_CARD=3, ID_NUMBER=2`; `CREDIT_CARD <-> BANK_ACCOUNT` `4`/`3`; `PERSON -> ADDRESS=4`).
- **Secondary Diagnostic Tags (Non-additive Co-occurrence):** `context_missing_cue` (`490` FN / `784` FP), `tokenization_subword_boundary` (`329` FN / `431` FP), `near_window_boundary` (`207` FN / `306` FP), `crosses_overlap_disagreement` (`47` FN / `40` FP).

### 3.3 Priority Entity Investigation Findings

- **`PERSON` (`48.15%` of all FNs, `40.59%` of all FPs):** Recall (`93.36% < 95%`) is driven nearly equally by completely missed names (`159` FN, `78.8%` lacking explicit person keyword cues) and **boundary/cardinality errors (`159` FN)**—specifically `61` fragmented names (`123` FP pieces), `59` merged adjacent names (`29` FP), and `39` boundary shifts (`boundary_adjacent_punct=136`, `subword=147`, `near_window_boundary=125`). Meanwhile `263` FPs occur on non-sensitive alphabetic phrases (`has_org_keyword=35`).
- **`EMAIL` (`94.57%` recall, target `95%`):** Only `25` emails are completely missed while **`34` FNs are fragmentation/boundary defects** (`11` fragmented producing `24` FPs, `9` `starts_too_late`, `8` `both_boundaries_shifted`, `4` `ends_too_late`, `2` `ends_too_early`, with `trailing_punct=19` and `boundary_adjacent_punct=45`, `email_unusual_local_chars=15`). Nemotron `EMAIL` reaches `98.37%` F1 vs. Gretel `59.80%` F1 (`77` FPs / `44` FNs on `134` support).
- **`PASSPORT` (`76.25%` recall, target `80%`, `n=80` Gretel-only):** Only `61/80` detected (`19` missed); **Wilson 95% CI = `[0.6586, 0.8424]`** — sample size is too small for reliable international passport generalization claims. Dominant failure modes are category confusion (`9` FNs: `4` predicted as `BANK_ACCOUNT`, `3` as `CREDIT_CARD`, `2` as `ID_NUMBER`), shifted boundaries (`5`), and missed un-cued numbers (`5`, `sec_context_missing_cue=14`).
- **`BANK_ACCOUNT` (`91.33%` R, `85.28%` P) & `CREDIT_CARD` (`92.43%` R, `87.55%` P):** Both exhibit context-cue misses (`42` of `50` `BANK_ACCOUNT` FNs and `13` of `19` `CREDIT_CARD` FNs lack explicit keyword cues), inter-financial confusion (`3 BANK -> CREDIT_CARD`, `4 CREDIT_CARD -> BANK_ACCOUNT`, `3 BANK -> ID_NUMBER`), and `54` `BANK_ACCOUNT` non-sensitive FPs on alphanumeric/symbolic references. Among missed `CREDIT_CARD` gold entities, **`17/19` have valid IIN prefixes and `14/19` pass Luhn checksums** (`luhn_valid=14`), directly supporting deterministic checksum augmentation.

---

## 4. Source-Wise Generalization (`source_wise_analysis.json`)

Verified sources via `source_registry.json` (`2` validation sources):

| Source | Docs | Multi-Win % | Avg Tok | Precision | Recall | Micro-F1 | Common-8 F1 | Short (1-Win) F1 | Long (2+ Win) F1 | Unscorable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nemotron_pii` | `2,232` | `16.13%` | `233.69` | `97.39%` | `98.09%` | **`97.74%`** | `97.74%` | `98.23%` (`n=1,872`) | `95.16%` (`n=360`) | `1,967` |
| `gretel_finance` | `1,232` | `63.15%` | `411.82` | `77.81%` | `85.92%` | **`81.66%`** | `81.70%` | `83.65%` (`n=454`) | `80.27%` (`n=778`) | `185` |

- **Confirmed Findings:** Controlling for `PASSPORT` (`Common-8 F1`: `81.70%` vs `97.74%`) and length (`Short 1-Window`: `83.65%` vs `98.23%`, **`-14.58 pp`**; `Long Multi-Window`: `80.27%` vs `95.16%`, **`-14.89 pp`**) proves the **`16.08 pp` source gap** is **primarily an intrinsic domain/format/annotation-density difference** (`gretel_finance` dense narrative finance documents trigger `905` FPs & `520` FNs), amplified secondarily by `63.15%` of Gretel docs exceeding `382` content tokens.

---

## 5. Long-Document & Window-Boundary Analysis (`window_boundary_analysis.json`)

- **By Window Count:**
  - `1` window (`n=2,326`, `8,438` entities): `P=94.45%`, `R=96.56%`, **`micro_f1=95.49%`**
  - `2` windows (`n=1,063`, `3,246` entities): `P=83.11%`, `R=88.66%`, **`micro_f1=85.80%`**
  - `3+` windows (`n=75`, `225` entities): `P=78.33%`, `R=91.56%`, **`micro_f1=84.43%`**
- **Monotonic Token-Length Trend:** `<=128` (`98.26%`, `n=701`) -> `129–256` (`96.61%`, `n=946`) -> `257–382` (`91.23%`, `n=679`) -> `383–700` (`85.80%`, `n=1,063`) -> `>700` (`84.43%`, `n=75`). Notice `257–382` already drops `-5.38 pp` *inside a single window*, showing complexity/density contributes alongside windowing!
- **Window Edge, Overlap & BIO Mechanics:**
  - Gold recall by position: `single_window_interior` (`96.53%`, `n=7,293`) vs. `multi_window_interior` (`91.15%`, `n=2,442`) vs. **`multi_window_near_edge` (`85.03%`, `n=668`)** vs. **`multi_window_in_overlap` (`80.33%`, `n=361`)**.
  - **Overlap Disagreements:** Out of `78,592` overlap-zone tokens, `357` tokens (`0.454%`) had conflicting predictions between adjacent windows; on the `68` gold entities touching those `357` disagreement tokens, **recall collapses to `30.88%` (`21/68`)**!
  - **Raw Invalid BIO Transitions:** `989` total across `1,028,952` tokens (`182` near-edge / overlap, `807` interior).

---

## 6. Annotation Coverage & Unscorable Sensitivity (`annotation_coverage_analysis.json`)

- **Breakdown (`2,152` total excluded from official precision):** `2,135` `unsupported_overlap` (`1,950` `nemotron_pii`, `185` `gretel_finance`) + `17` `missing_category` (`17` `nemotron_pii` `PASSPORT`).
- **Top Predicted Canonical Labels Hitting Unsupported Spans:** `ID_NUMBER` (`819`), `PERSON` (`564`), `DOB` (`326`), `ADDRESS` (`211`), `EMAIL` (`107`), `BANK_ACCOUNT` (`95`), `PASSPORT` (`19`), `PHONE` (`10`), `CREDIT_CARD` (`1`).
- **Top Overlapping Unannotated Source Labels:** `biometric_identifier` (`353`), `date` (`301`), `user_name` (`285`), `company_name` (`217`), `company` (`143`), `vehicle_identifier` (`121`), `city` (`114`), `device_identifier` (`108`), `password` (`59`), `api_key` (`57`).
- **Conservative Precision Sensitivity Bound (Hypothetical Worst-Case Only):** Official precision `90.93%` (`11,232 / 12,353`) would fall to **`77.44%` (`-13.49 pp`, `11,232 / 14,505`)** *if and only if* every unscorable prediction were treated as a false positive. Real deployment risk lies between those bounds where genuine `user_name`/`company_name`/`date`/`password` predictions trigger downstream masking on non-target spans.

---

## 7. Negative Document Analysis (`negative_document_analysis.json`)

- **Reliable Negatives (`305` docs, Gretel Finance):** **`21` FP docs (`FPR = 6.89%`, `45` FP spans)** — dominated by `PERSON` (`20`, `19` alphabetic phrases), `ADDRESS` (`9`), `ID_NUMBER` (`7`), `BANK_ACCOUNT` (`7`), `PHONE` (`1`), `PASSPORT` (`1`). Zero `DOB`, `EMAIL`, or `CREDIT_CARD` FPs occurred on reliable negatives.
- **Category-Restricted Negatives (`321` docs, Nemotron):** **`7` FP docs (`FPR = 2.18%`, `13` scorable FP spans)** — `PERSON` (`9`), `ID_NUMBER` (`3`), `BANK_ACCOUNT` (`1`), while `187` restricted-negative docs contained masked unscorable predictions onto unsupported fields (`biometric_identifier`, `company`, etc.).

---

## 8. Confidence Diagnostics (`confidence_diagnostics.json`)

- **Definition:** Uncalibrated raw softmax `mean_conf` (mean predicted-tag probability over span tokens) and `min_token` (minimum token probability).
- **Clear Separation Between Correct vs. Error Predictions:**
  - `Exact TP` (`n=11,232`): `mean = 0.9874`, `median (p50) = 0.9982`, **`97.2%` (`10,915`) have `mean_conf >= 0.90`** (`min_token` `mean=0.9789`, `p50=0.9974`).
  - `No-Overlap FP` (`n=622`): `mean = 0.7381`, `p50 = 0.7419` (only `27.0%` >= `0.90`).
  - `Boundary Error FP` (`n=468`): `mean = 0.8042`, `p50 = 0.8644`.
  - `Wrong-Category FP` (`n=31`): `mean = 0.6333`, `p50 = 0.5964`.
  - `Missed Gold Supervised Tokens` (`n=677`): true gold BIO tag probability averages only `0.4258` (`p50=0.3737`, `59.2%` < `0.50`) against `O` probability `mean = 0.4612` (`p50=0.4632`).

---

## 9. Baseline Complementarity (`baseline_complementarity.json`)

- Across all `7` baseline-supported categories (`5,837` gold entities): existing deterministic rules uniquely recover **`64` neural FNs** (`EMAIL +35`, `PHONE +12`, `ID_NUMBER +8`, `CREDIT_CARD +7`, `BANK_ACCOUNT +2`, `DOB +0`, `PASSPORT +0`).
- **Theoretical Oracle Union Recall** (`96.32% -> 97.46%` overall; **`EMAIL`: `94.57% -> 97.79%`**, **`CREDIT_CARD`: `92.43% -> 95.22%`**) shows `EMAIL` and `CREDIT_CARD` misses are largely recoverable deterministically, **but naive union adds `384` baseline-only FPs** (`264` `EMAIL`, `72` `BANK_ACCOUNT`, `26` `PHONE`, `20` `ID_NUMBER`, `2` `CREDIT_CARD`) unless arbitration and stricter format gating are designed in Phase 2.5.2.

---

## 10. Prioritized Reliability Improvement Plan (`reliability_improvement_priorities.json`)

| ID | Priority | Target Subphase | Scope & Measured Evidence |
| --- | --- | --- | --- |
| `REC-01` | **P0** | `2.5.2` | Hybrid `EMAIL`, `BANK_ACCOUNT` (IBAN mod-97), `CREDIT_CARD` (Luhn+IIN), `ID_NUMBER` augmentation (`52` directly recoverable neural FNs; `14–17` `CREDIT_CARD` FNs valid checksum/IIN; gate against `384` baseline FPs). |
| `REC-02` | **P0** | `2.5.2` | Contextual `PASSPORT` & `PASSPORT` vs `ID_NUMBER`/`BANK_ACCOUNT`/`CREDIT_CARD` disambiguation (`19` FNs, `n=80` small-sample caveat). |
| `REC-03` | **P0** | `2.5.2` | Indian PII deterministic support (Aadhaar Verhoeff, PAN, UPI) prepared on synthetic unit tests ahead of Phase 2.5.5 `775`-doc stress test. |
| `REC-04` | **P1** | `2.5.3` | Conservative intra-entity fragment bridging & punctuation trimming (`121` fragmentation clusters + `184` boundary-shift pairs = `305` error events across `PERSON`/`ADDRESS`/`EMAIL`/`BANK_ACCOUNT`). |
| `REC-05` | **P1** | `2.5.3` | Overlap logit blending + Viterbi/constrained BIO decoding (`357` overlap-disagreement tokens causing `30.88%` recall on touched entities; `989` raw invalid BIO transitions). |
| `REC-06` | **P1** | `2.5.3` | Controlled OCR perturbation check & safe offset-preserving normalization (addresses unmeasured Tesseract OCR noise risk). |
| `REC-07` | **P1** | `2.5.4` | Temperature scaling & class-specific threshold calibration to suppress `1,121` FPs and `6.89%` reliable negative FPR (`TP 0.987` vs `no-overlap FP 0.738` raw softmax gap). |
| `REC-08` | **P2** | `2.5.2 / 2.5.4` | `gretel_finance` organization/header FP mitigation (`905` FPs driving `-16.08 pp` source gap). |
| `REC-09` | **Deferred** | Post-2.5.5 | Any further DistilBERT retraining deferred unless 2.5.2–2.5.4 proves insufficient on Phase 2.5.5 independent held-out evaluation. |

---

## 11. Visualizations, Regression Tests & Remaining Limitations

- **Generated Reports (`E:/DocuSafe_PII_Data/reports/phase_2_5_1/`):** `validation_reproduction.json`, `per_entity_error_analysis.json`, `error_taxonomy_summary.json`, `source_wise_analysis.json`, `window_boundary_analysis.json`, `annotation_coverage_analysis.json`, `negative_document_analysis.json`, `confidence_diagnostics.json`, `baseline_complementarity.json`, `reliability_improvement_priorities.json`, and 8-panel [`error_analysis_plots.png`](file:///E:/DocuSafe_PII_Data/reports/phase_2_5_1/error_analysis_plots.png).
- **Remaining Limitations:** Validation corpora remain synthetic; `PASSPORT` (`n=80`) confidence interval stays wide; `6,214`-doc independent held-out test suite (`test_in_domain`, `test_template_heldout`, `test_source_heldout`, `test_indian_stress`) remains untouched until Phase 2.5.5; `production_approved = false`.
