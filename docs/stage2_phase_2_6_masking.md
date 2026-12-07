# DocuSafe AI — Stage 2, Phase 2.6: Sensitive Information Masking and Redaction

## 1. Overview & Status

- **Phase Decision:** `GO` (implemented and verified locally with real checkpoint smoke inference; `production_approved` remains `false` until Phase 2.7 FastAPI integration & final Stage 2 validation).
- **Module:** [`ml/pii/masking.py`](../ml/pii/masking.py)
- **Unit, Edge-Case & Smoke Tests:** [`tests/test_stage2_pii_masking.py`](../tests/test_stage2_pii_masking.py)
- **Model Reuse:** Uses a singleton-cached verified handle (`get_cached_pii_model()` / `PIIMaskingService.from_local_checkpoint()`) loaded once from [`models/pii/full/best_model/`](../models/pii/full/best_model/) (`model.safetensors` SHA-256 verified against `a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1`).
- **Default Detector:** `hybrid_default` (`predict_pii_hybrid` in [`ml/pii/hybrid.py`](../ml/pii/hybrid.py)), with explicit `use_neural_fallback=True` option preserving untouched `predict_pii_neural` fallback.

---

## 2. Supported Masking Modes

1. **`entity_replacement`** (Default)
   - Replaces each detected sensitive span with a canonical bracketed placeholder: `[PERSON]`, `[EMAIL]`, `[PHONE]`, `[ADDRESS]`, `[DOB]`, `[ID_NUMBER]`, `[PASSPORT]`, `[BANK_ACCOUNT]`, `[CREDIT_CARD]`, or subtype placeholders `[AADHAAR]`, `[PAN]`, `[UPI_ID]` (when `preserve_subtype_placeholders=True`; otherwise `[ID_NUMBER]` for Aadhaar/PAN).
2. **`partial_masking`**
   - Preserves limited trailing characters or domain/handle suffixes **only** for lower-structural-ambiguity types (`EMAIL`, `UPI_ID`, `PHONE`, `CREDIT_CARD`, `AADHAAR`, `PAN`):
     - `EMAIL`: `r***@example.com`
     - `UPI_ID`: `r***@okaxis`
     - `PHONE`: `********1223` (last 4 digits)
     - `CREDIT_CARD`: `************4444` (last 4 digits)
     - `AADHAAR`: `********2346` (last 4 digits)
     - `PAN`: `******234F` (last 4 alphanumeric characters)
   - High-identification / free-form types (`PERSON`, `ADDRESS`, `DOB`, `PASSPORT`, `BANK_ACCOUNT`, and generic `ID_NUMBER`) fall back to full `[CATEGORY]` placeholders.
   - Always sets `"review_required": true` and includes an explicit disclaimer that partial masking is **not** anonymization.
3. **`complete_redaction`**
   - Replaces every masked span uniformly with `[REDACTED]`.

---

## 3. Supported Entity Categories & Selective Filtering

- **9 Canonical Categories:** `PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`.
- **Indian PII Extensions:**
  - `AADHAAR` (canonical `ID_NUMBER` with subtype `AADHAAR`, Verhoeff-validated context rule)
  - `PAN` (canonical `ID_NUMBER` with subtype `PAN`, cue-gated)
  - `UPI_ID` (supplemental `UPI_ID`)
- **Selective Filtering:** Pass `categories=[...]` (any subset of canonical categories or Indian subtypes) and/or `include_indian_pii=False` to control which detected categories are redacted.

---

## 4. Architecture & Operational Guarantees

- **Non-Mutating & Offset-Accurate:** Input `text` is never mutated; surrounding whitespace, punctuation, newlines, and Unicode (including Devanagari/Indic characters) are preserved untouched. Metadata reports both `[original_start, original_end)` and `[masked_start, masked_end)`.
- **Deterministic Overlap & Duplicate Resolution (`_merge_covered_intervals`):** Exact duplicates keep the higher-confidence record; overlapping spans are merged into their full union interval `[start, end)` ranked by category specificity (`CREDIT_CARD > BANK_ACCOUNT > AADHAAR > PAN > UPI_ID > EMAIL > PASSPORT > ID_NUMBER > PHONE > DOB > ADDRESS > PERSON`) with zero uncovered overlap leakage.
- **Uncertain Spans & Manual Review (`reviewed_spans`):**
  - Low-confidence / uncertain entities (`review_required=True`) are **masked by default** and tallied in `uncertain_detections`.
  - Callers can supply `reviewed_spans` actions (`add`, `replace`, `relabel`, `suppress`, `reject`); bounds/type errors fail fast with `SpanValidationError`.
- **Fail-Closed Detection & Privacy-Safe Output:**
  - Detection execution errors raise `DetectionExecutionError` instead of silently returning unmasked text.
  - All payloads pass `assert_privacy_safe_payload()` (`entities_metadata` never contains raw sensitive text strings, logs, or uncalibrated confidence claims).

---

## 5. End-to-End Fictional Smoke Examples (Local CPU Verification)

Running `PIIMaskingService.from_local_checkpoint()` on synthetic fictional input:

```text
Applicant: Riya Sharma
Email: riya.sharma@example.com
Mobile: +91 9822011223
Aadhaar: 2341 2341 2346
PAN: ABCPK1234F
UPI: riya.s@okaxis
```

Observed results (`7` detected & `7` masked entities: `EMAIL: 1`, `ID_NUMBER: 2`, `PERSON: 2`, `PHONE: 1`, `UPI_ID: 1`; Indian subtypes `AADHAAR: 1`, `PAN: 1`, `UPI_ID: 1`):

- **`entity_replacement`** (`85.209 ms`, `review_required=false`):
  ```text
  Applicant: [PERSON] [PERSON]
  Email: [EMAIL]
  Mobile: [PHONE]
  Aadhaar: [AADHAAR]
  PAN: [PAN]
  UPI: [UPI_ID]
  ```
- **`partial_masking`** (`99.006 ms`, `review_required=true`):
  ```text
  Applicant: [PERSON] [PERSON]
  Email: r***@example.com
  Mobile: ********1223
  Aadhaar: ********2346
  PAN: ******234F
  UPI: r***@okaxis
  ```
- **`complete_redaction`** (`140.196 ms`, `review_required=false`):
  ```text
  Applicant: [REDACTED] [REDACTED]
  Email: [REDACTED]
  Mobile: [REDACTED]
  Aadhaar: [REDACTED]
  PAN: [REDACTED]
  UPI: [REDACTED]
  ```

---

## 6. Known Limitations

1. **Text-Level Redaction Only:** Phase 2.6 performs deterministic character-span text redaction only; it does **not** perform irreversible PDF content-stream scrubbing or raster image pixel redaction.
2. **Partial Masking Is Not Anonymization:** Retained last-4 digits or email/UPI domains can aid linkage attacks; manual review is flagged whenever `partial_masking` is selected.
3. **Upstream Detection Inherited Limits:** Uncalibrated neural confidence scores (`confidence_is_calibrated: false`), synthetic training/eval boundaries, low recall on non-Verhoeff synthetic Aadhaar or un-cued PAN patterns, and unmeasured OCR noise carry over from the frozen Phase 2.5 `hybrid_default` detector.
4. **No FastAPI Integration Yet:** HTTP upload/redaction endpoints, schemas, and API tests are deferred to Phase 2.7.
