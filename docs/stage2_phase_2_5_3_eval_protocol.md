# DocuSafe AI — Stage 2, Phase 2.5.3: Frozen Candidate & Independent Evaluation Protocol

**Protocol Status:** Frozen prior to accessing any independent test document (`6,214` docs untouched)  
**Model Artifact:** `models/pii/full/best_model/` (`distilbert/distilbert-base-cased`, FP32, `65,205,523` params)  
**Expected Weights SHA-256:** `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`  
**Expected Frozen Test Manifest SHA-256:** `1ad721f73556479c25e5bb5329c9eef79d9a3322ec82019f7f3409c02ad414ad`  

---

## 1. Frozen Candidate Configuration (`HybridPIIConfig`)

- **Neural Model Inference Path (Fallback):** Pure DistilBERT FP32 (`max_length=384`, `stride=64`, existing window-center aggregation + BIO decoding; no weight or threshold modification).
- **Retained Hybrid Rules & Post-Processing (Active):**
  - `enable_email_boundary_repair = True`
  - `enable_credit_card_luhn = True`
  - `enable_iban_mod97 = True`
  - `enable_passport_disambiguation = True`
  - `enable_indian_pii = True` (Verhoeff Aadhaar & PAN mapped to `ID_NUMBER`; supplemental `UPI_ID` kept separate)
  - `enable_commercial_ref_suppression = True`
  - `review_conf_threshold = 0.70` (retains uncertain spans with `review_required = True`)
- **Disabled / Rejected Rules (Preserved OFF):**
  - `enable_selective_email = False`
  - `enable_strict_contextual_bank = False`
  - `enable_conservative_phone = False`
  - `enable_ssn_and_strict_id = False`
  - `enable_person_fragment_merge = False`
  - `enable_address_fragment_merge = False`
  - `enable_punctuation_trim = False`

---

## 2. Independent Held-Out Test Partitions (`total = 6,214` docs)

Verified against `E:/DocuSafe_PII_Data/reports/frozen_test_manifest.json`:
- `test_in_domain`: `4,095` docs
- `test_template_heldout`: `381` docs
- `test_source_heldout`: `963` docs (`ai4privacy/pii-masking-openpii-1m`, missing `DOB` & `BANK_ACCOUNT`)
- `test_indian_stress`: `775` docs (`somukandula/maskara-indian-pii-200k`, missing `BANK_ACCOUNT`; `AADHAAR`/`PAN_CARD`/`UPI_ID` stored in `unsupported_spans_json`)

---

## 3. Single-Pass Evaluation Policy

1. Run **one** CPU FP32 neural pass over all `6,214` documents (`load_verified_imported_pii_model`, `cpu_threads=2`, `batch_size=16`, dynamic padding, sorted by sequence length for CPU efficiency).
2. Evaluate both `original_distilbert` and `frozen_hybrid` on exact identical document predictions using existing `evaluate_corpus_predictions` (annotation-aware partial-label exclusion).
3. Evaluate Indian subtype detection (`AADHAAR`, `PAN`, `UPI_ID`) separately against `unsupported_spans_json` `source_label` annotations on `test_indian_stress` without mixing `UPI_ID` into canonical 9-class scores.

---

## 4. Pre-Registered Acceptance Criteria (`hybrid` vs. `original_distilbert`)

`hybrid` is selected over `original_distilbert` iff all 4 criteria pass without post-hoc tuning:
1. **Overall & In-Domain Micro-F1 Preservation/Improvement:** `hybrid` Micro-F1 ≥ `neural - 0.0010` on both `all_6214` and `test_in_domain` (`4,095` docs), and Precision ≥ `neural - 0.0050`.
2. **Priority Category Integrity:** `EMAIL` F1 ≥ `neural - 0.0020` and `CREDIT_CARD` F1 ≥ `neural - 0.0020` on `test_in_domain`, without regressing `ID_NUMBER` precision by `> 0.0100`.
3. **Negative Document Guard:** Combined test `reliable_negative_fpr` ≤ `neural + 0.0050`.
4. **Indian Stress-Test Non-Regression:** On `test_indian_stress`, `hybrid` canonical Micro-F1 ≥ `neural - 0.0020` and canonical `ID_NUMBER` precision ≥ `neural - 0.0100`, plus non-negative functional Indian subtype recovery where ground-truth support exists.

If any criterion fails, `original_distilbert` is retained as the conservative fallback without adjusting rules against test data.
