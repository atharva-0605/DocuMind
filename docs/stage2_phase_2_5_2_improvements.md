# DocuSafe AI — Stage 2, Phase 2.5.2: Essential Reliability Improvements

**Decision:** **`GO`** (Essential hybrid, Indian PII, and precision-validated post-processing complete; all regression, functional, privacy, and integrity checks pass; ready for Phase 2.5.3 independent evaluation)  
**Model:** `models/pii/full/best_model/` (SHA-256 `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1` — **unchanged**)  
**Stage 1 Active Model:** `v2` (`models/active_model.json`, `GET /api/v1/ready` HTTP `200`) — **unchanged**  
**Held-Out Test Set (`6,214` docs):** **Untouched / Isolated** (`frozen_test_manifest.json` unchanged)

---

## 1. Improvements Implemented (`ml/pii/hybrid.py`)

Keeping complexity minimal and retaining purely neural fallback via `predict_pii_neural(...)`, `predict_pii_hybrid(...)` layers four empirically verified improvements onto existing DistilBERT outputs while preserving all `9` canonical entity classes and `19` BIO labels:

1. **Email Boundary Repair & Contiguous Merging (`_repair_email_span`, empty-gap `EMAIL` join):**
   - Repairs truncated neural `EMAIL` usernames/domains across contiguous `[A-Za-z0-9.!#$%&'*+/=?^_`{|}~@-]` characters and merges adjacent `@`-split `EMAIL` fragments without invoking unconstrained standalone email regexes.
2. **Checksum-Validated Credit Card & IBAN Augmentation (`ml/pii/baseline.py` reuse):**
   - Adds `IIN + Luhn` (`CREDIT_CARD`) and `IBAN mod-97` (`BANK_ACCOUNT`) spans with precedence conflict resolution over noisy neural guesses (`_resolve_canonical_overlaps`).
3. **Essential Indian PII Support (`detect_aadhaar_spans`, `detect_pan_spans`, `detect_upi_spans`):**
   - **Aadhaar (`ID_NUMBER`, `subtype="AADHAAR"`):** Exact `12`-digit `4-4-4` / contextual format + **ISO Verhoeff checksum validation**, guarded by negative lookahead/lookbehind `(?<![A-Za-z0-9+])(?<!\d[\s-])` and `(?![A-Za-z0-9]|[\s-]\d)` so 12-digit prefixes of 16-digit credit cards are never misclassified as Aadhaar, plus commercial-reference exclusions (`invoice`, `order`, `txn`, `ref`).
   - **PAN (`ID_NUMBER`, `subtype="PAN"`):** `[A-Z]{5}\d{4}[A-Z]` requiring valid 4th-character holder codes `[ABCFGHLJPT]` or explicit PAN/tax context while excluding SKU/part/invoice markers.
   - **UPI ID (`supplemental_entities`, `label="UPI_ID"`, `subtype="UPI_ID"`):** `[id]@[handle]` without TLD dot (handling sentence-ending `.` cleanly) gated by known PSP handles (`okicici`, `ybl`, `ibl`, `axl`, `paytm`, `sbi`, etc.) or explicit UPI/VPA context, explicitly separated from canonical `EMAIL` and `BANK_ACCOUNT`.
4. **Targeted Conflict, Contextual Disambiguation & Reference Guardrails:**
   - Excludes explicit `UPI_ID` handles from canonical `EMAIL`/`BANK_ACCOUNT` predictions; promotes numeric/financial neural spans directly preceded by `"passport"` cues to `PASSPORT` with `review_required=True`; suppresses unverified neural `ID_NUMBER`/`BANK_ACCOUNT` directly preceded by invoice/order/tracking cues; retains uncertain predictions (`mean_conf < 0.70`) with `review_required=True`.

---

## 2. Ablation-Driven Pruning (Rejected Rules Disabled by Default)

Tested across a deterministic stratified **`400`-document (`624`-window, `1,333` gold entities, `80` negatives)** validation subset ([ml/pii/hybrid_eval.py](../../ml/pii/hybrid_eval.py)):

| Rule / Variant (on 400 validation docs) | Precision | Recall | Micro-F1 | TP / FP / FN | Status & Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| `original_distilbert` (Baseline) | `85.06%` | `90.10%` | `87.50%` | `1,201 / 211 / 132` | Preserved fallback (`predict_pii_neural`) |
| `only_email_boundary_repair` | `85.39%` | `90.32%` | `87.79%` | `1,204 / 206 / 129` | **RETAINED** (`+0.29 pp` F1, `-5` FP, `-3` FN) |
| `only_credit_card_luhn` | `85.32%` | `90.25%` | `87.71%` | `1,203 / 207 / 130` | **RETAINED** (`+0.21 pp` F1, `-4` FP, `-2` FN) |
| `only_iban_mod97` | `85.06%` | `90.10%` | `87.50%` | `1,201 / 211 / 132` | **RETAINED** (`0` FP cost; fixes standalone IBANs) |
| `only_indian_pii` (post 16-digit CC fix) | `85.06%` | `90.10%` | `87.50%` | `1,201 / 211 / 132` | **RETAINED** (`0` Western FP regressions) |
| `only_passport_disambig` & `only_commercial_suppression` | `85.06%` | `90.10%` | `87.50%` | `1,201 / 211 / 132` | **RETAINED** (`0` FP regressions; context-safe) |
| **`hybrid_default` (Combined Retained)** | **`85.65%`** | **`90.47%`** | **`88.00%`** | **`1,206 / 202 / 127`** | **ACTIVE DEFAULT (`+0.50 pp` F1, `-9` FP, `-5` FN)** |
| `only_person_merge` | `80.81%` | `81.17%` | `80.99%` | `1,082 / 257 / 251` | **REJECTED / OFF** (`-6.51 pp`; merges distinct names) |
| `only_address_merge` | `85.00%` | `89.72%` | `87.30%` | `1,196 / 211 / 137` | **REJECTED / OFF** (`-0.20 pp`; merges adjacent parts) |
| `only_punctuation_trim` | `85.10%` | `89.95%` | `87.45%` | `1,199 / 210 / 134` | **REJECTED / OFF** (`-0.05 pp`; hurts gold offsets) |
| `only_conservative_phone` | `85.00%` | `90.10%` | `87.47%` | `1,201 / 212 / 132` | **REJECTED / OFF** (`+1` FP, `0` TP) |
| `rejected_unconstrained_all_rules` (w/ email/bank regexes + merges) | `78.53%` | `80.95%` | `79.72%` | `1,079 / 295 / 254` | **REJECTED / OFF** (`-7.78 pp` precision collapse) |

---

## 3. Original vs. Improved Validation Subset Comparison (`n=400`, `1,333` Gold Entities)

- **Overall:** Micro-F1 **`87.50% -> 88.00%` (`+0.50 pp`)**, Macro-F1 **`87.28% -> 88.41%` (`+1.13 pp`)**, Precision **`85.06% -> 85.65%` (`+0.59 pp`)**, Recall **`90.10% -> 90.47%` (`+0.37 pp`)**.
- **Priority Category Gains:**
  - `EMAIL` (`n=78`): `P 83.75% -> 88.61%`, `R 85.90% -> 89.74%`, **F1 `84.81% -> 89.17%` (`+4.36 pp`)** — reaching `100.00%` P/R/F1 (`52/52`) on the `nemotron_pii` slice.
  - `CREDIT_CARD` (`n=40`): `P 70.59% -> 76.00%`, `R 90.00% -> 95.00%`, **F1 `79.12% -> 84.44%` (`+5.32 pp`)**.
  - `BANK_ACCOUNT` (`n=112`): `P 78.69% -> 79.34%`, **F1 `82.05% -> 82.40%` (`+0.35 pp`)**.
  - `PERSON` (`n=535`): `FP 88 -> 87`, F1 `87.14% -> 87.22%` (`+0.08 pp`).
  - `PASSPORT` (`n=80`): `81.33%` F1 (`61 TP / 9 FP / 19 FN`; Gretel passwords lacked contextual `"passport no"` strings for rule firing).
- **Source & Negative Rates:** `gretel_finance` (`n=241`) `81.33% -> 81.99%` micro-F1 (`+0.66 pp`), `nemotron_pii` (`n=159`) `97.77% -> 97.96%`; reliable negative FPR held steady at `10.0%` (`4/40`), restricted negative FPR `0.0%` (`0/40`).
- **Overhead:** Single-pass CPU neural inference = `171.307s` (`428.3 ms/doc`); hybrid rules + post-processing = **`0.34 ms/doc`** (`<0.1%` overhead).
- **Fictional Indian PII Functional Benchmark (`6` fixtures):** Canonical Aadhaar/PAN/Email = **`5/5 TP, 0 FP, 0 FN`**; Supplemental UPI = **`2/2 TP, 0 FP, 0 FN`**, rejecting bad Verhoeff checksums, invoice numbers, SKU codes, and non-UPI `@team` mentions.

---

## 4. Remaining Limitations

- Validation gains were measured on the clean English synthetic `400`-document subset (and `6` fictional Indian fixtures); Phase 2.5.3 will measure true generalization on all `6,214` frozen held-out test documents including `test_indian_stress` (`775` docs).
- `PASSPORT` recall (`76.25%`) and `PERSON`/`gretel_finance` reliable-negative false positives remain unchanged because confidence calibration and model retraining were excluded from Phase 2.5.2.
- OCR noise, masking/redaction (Phase 2.6), and FastAPI PII routes (Phase 2.7) remain pending (`production_approved = false`).
