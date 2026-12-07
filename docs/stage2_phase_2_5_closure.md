# DocuSafe AI — Stage 2, Phase 2.5 Final Closure Report (Independent Evaluation)

**Final Phase 2.5 Decision:** **`PARTIAL GO`**  
**Selected Stage 2 PII System:** **`hybrid_default`** (`ml/pii/hybrid.py`, DistilBERT FP32 + validated selective hybrid rules & boundary repair; neural fallback `predict_pii_neural` preserved)  
**Pre-Evaluation Freeze Commit:** `e70ae2d` / `ed9c374` ([Protocol](stage2_phase_2_5_3_eval_protocol.md))  
**Stage 1 Active Model:** `v2` (`models/active_model.json`, `GET /api/v1/ready` HTTP `200`) — **Unchanged**  
**Production Approval:** **`false`** (Not approved for irreversible production redaction; ready for Phase 2.6 masking/redaction development)

---

## 1. Frozen Evaluation Scope & Integrity

Evaluated once on CPU (`FP32`, `cpu_threads=2`, `batch_size=16`, dynamic padding, length-sorted windows) across all **`6,214` frozen test documents (`7,883` windows, `21,873` canonical gold entities)** matching `frozen_test_manifest.json` (`1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`) and `model.safetensors` (`a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`) cleanly:
- Tokenization time: `5.782s` | Single-pass neural CPU inference: **`1,567.948s` (`~26.1 min`, `252.3 ms/doc`)** | Hybrid post-processing overhead: **`8.627s` (`1.388 ms/doc`)** | Peak RSS: **`1,228.99 MiB`**.
- External Machine Report (privacy-verified, zero raw PII): `E:/DocuSafe_PII_Data/reports/phase253_independent_test_evaluation.json`.

---

## 2. Original DistilBERT vs. Frozen Hybrid (`n=6,214` Combined & Per-Partition)

| Partition (Docs / Wins / Gold) | System | Precision | Recall | Micro-F1 | Macro-F1 | Partial F1 | TP / FP / FN | Unscorable | Rel Neg FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Combined All (`6,214` / `7,883` / `21,873`)** | Original Neural | `78.57%` | `83.70%` | `81.05%` | `81.92%` | `90.99%` | `18,308 / 4,995 / 3,565` | `4,073` | `6.52%` (`27/414`) |
| **Combined All (`6,214` / `7,883` / `21,873`)** | **Hybrid Default** | **`78.82%`** | **`83.83%`** | **`81.25%`** | **`82.25%`** | **`91.05%`** | **`18,337 / 4,927 / 3,536`** | `4,021` | `6.52%` (`27/414`) |
| `test_in_domain` (`4,095` / `5,629` / `15,113`) | Original Neural | `91.70%` | `94.65%` | `93.15%` | `90.63%` | `95.96%` | `14,304 / 1,295 / 809` | `2,283` | `4.82%` (`17/353`) |
| `test_in_domain` (`4,095` / `5,629` / `15,113`) | **Hybrid Default** | **`91.97%`** | **`94.77%`** | **`93.35%`** | **`90.98%`** | **`96.04%`** | **`14,322 / 1,251 / 791`** | `2,284` | `4.82%` (`17/353`) |
| `test_template_heldout` (`381` / `516` / `1,313`) | Original Neural | `75.10%` | `86.82%` | `80.54%` | `79.11%` | `86.68%` | `1,140 / 378 / 173` | `136` | `16.39%` (`10/61`) |
| `test_template_heldout` (`381` / `516` / `1,313`) | **Hybrid Default** | **`75.53%`** | **`86.98%`** | **`80.85%`** | **`79.62%`** | **`86.80%`** | **`1,142 / 370 / 171`** | `136` | `16.39%` (`10/61`) |
| `test_source_heldout` (`963` / `963` / `3,592`) | Original Neural | `60.12%` | `57.96%` | `59.02%` | `47.31%` | `83.86%` | `2,082 / 1,381 / 1,510` | `1,157` | — |
| `test_source_heldout` (`963` / `963` / `3,592`) | **Hybrid Default** | **`60.35%`** | **`58.10%`** | **`59.21%`** | **`47.54%`** | **`83.89%`** | **`2,087 / 1,371 / 1,505`** | `1,145` | — |
| `test_indian_stress` (`775` / `775` / `1,855`) | Original Neural | `28.72%` | `42.16%` | `34.16%` | `42.03%` | `71.25%` | `782 / 1,941 / 1,073` | `497` | — |
| `test_indian_stress` (`775` / `775` / `1,855`) | **Hybrid Default** | **`28.89%`** | **`42.37%`** | **`34.35%`** | **`42.52%`** | **`71.28%`** | **`786 / 1,935 / 1,069`** | `456` | — |

### Key Per-Entity Improvements (`Hybrid Default` vs. Original Combined `6,214` Docs)
- **`EMAIL` (`n=2,210`):** Precision `92.09% -> 94.47%`, Recall `95.34% -> 96.56%`, **F1 `93.69% -> 95.50%` (`+1.81 pp`)**, exceeding `95%` overall (`96.47%` F1 in-domain, `99.07%` unseen-source, `92.08%` Indian stress).
- **`CREDIT_CARD` (`n=526`):** Precision `84.76% -> 85.33%`, Recall `77.19% -> 78.52%`, **F1 `80.80% -> 81.78%` (`+0.98 pp`)** (`95.81%` in-domain).
- **`BANK_ACCOUNT` (`n=846`):** F1 `88.32% -> 88.42%`; **`PHONE` (`n=1,892`):** `85.17% -> 85.19%`; **`PERSON` (`n=9,241`):** `77.51% -> 77.52%`; **`ID_NUMBER` (`n=2,807`):** `84.01% -> 84.00%`; **`DOB` (`n=1,690`):** `94.59%`; **`ADDRESS` (`n=2,400`):** `67.68%`; **`PASSPORT` (`n=261`):** `65.53%`.
- **Unscorable Predictions (`4,021` on hybrid):** `773` missing category + `3,248` unsupported overlap across unseen/partial-coverage test corpora (`OpenPII-1M` missing `DOB`/`BANK_ACCOUNT`; `Maskara Indian` missing `BANK_ACCOUNT` and placing Indian subtypes in `unsupported_spans_json`).
- **Category-Restricted Negative FPR (`n=395`):** `1.01%` (`4/395`) unchanged between neural and hybrid.

---

## 3. Indian PII Subtype Results (`test_indian_stress`, `n=775`)

Evaluated cleanly against `unsupported_spans_json` `source_label` annotations without mixing supplemental `UPI_ID` into canonical classes:
- **`UPI_ID` (`support=31`, supplemental):** **`TP=31, FP=0, FN=0` -> Precision `100.00%`, Recall `100.00%`, F1 `100.00%`** (`original_distilbert` misclassified `30/31` as `EMAIL` overlap).
- **`PAN` (`PAN_CARD`, `support=31`, `ID_NUMBER` subtype):** **`TP=4, FP=0, FN=27` -> Precision `100.00%`, Recall `12.90%`, F1 `22.86%`** (`0` FPs; synthetic un-cued/lowercase or non-standard 4th-char PAN strings skipped by strict context+4th-char rules).
- **`AADHAAR` (`support=243`, `ID_NUMBER` subtype):** **`TP=6, FP=15, FN=237` -> Precision `28.57%`, Recall `2.47%`, F1 `4.55%`** — reflects that `somukandula/maskara-indian-pii-200k` contains synthetic 12-digit sequences that mostly fail the real **ISO Verhoeff checksum** enforced by `verhoeff_is_valid()`.

---

## 4. Pre-Registered Acceptance Decision & Remaining Limitations

All four pre-registered criteria (`c1` overall & in-domain micro-F1/precision, `c2` priority `EMAIL`/`CREDIT_CARD`/`ID_NUMBER`, `c3` negative FPR, `c4` Indian stress non-regression) **PASSED** (`all_criteria_passed = true`), confirming **`hybrid_default`** over `original_distilbert`.

**Why Phase 2.5 Closes as `PARTIAL GO`:**
1. Evaluation used `100%` synthetic corpora (`Nemotron`, `Gretel`, `OpenPII-1M`, `Maskara`), not real scanned customer files.
2. Strong in-domain reliability (`93.35%`) drops under unseen template shift (`80.85%`), unseen publisher annotation conventions (`59.21%` exact / `83.89%` partial on OpenPII-1M), and Hinglish JSON Indian stress data (`34.35%` exact / `71.28%` partial; weak `PERSON` `6.95%` & `ADDRESS` `4.41%`).
3. Synthetic non-Verhoeff 12-digit numbers in Maskara yielded `2.47%` Aadhaar Verhoeff recall, and un-cued/non-standard synthetic PANs yielded `12.90%` PAN recall.
4. `test_template_heldout` reliable negative FPR (`16.39%`) and real-world Tesseract OCR noise robustness remain unmitigated (`production_approved = false`).

**Next Phase:** Ready for **Phase 2.6 — Sensitive Information Masking and Redaction** upon explicit user instruction.
