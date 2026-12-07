# DocuSafe AI — Stage 3, Phase 3.2: Structured Document Information Extraction (`GO`)

## 1. Phase Status & Overview

- **Decision:** **`GO`** (`production_approved = false`).
- **Scope:** Document-specific Pydantic extraction schemas (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, plus `Unknown` rejection) integrated with the Phase 3.1 Gemini Flash client (`gemini-3.5-flash-lite`), two-stage external privacy sanitization, and cryptographic SHA-256 authorization gate.
- **Modules:** [`ml/genai/schemas.py`](../ml/genai/schemas.py), [`ml/genai/extractor.py`](../ml/genai/extractor.py), and [`tests/test_stage3_genai_extraction.py`](../tests/test_stage3_genai_extraction.py).

---

## 2. Implemented Schemas & Extraction Safeguards

1. **Five Document-Specific Pydantic Schemas (`EXTRACTION_SCHEMA_BY_CLASS`):**
   - **`InvoiceExtraction`**: `invoice_reference`, `invoice_date`, `due_date`, `seller_name`/`seller_details`, `buyer_name`/`buyer_details`, `currency`, `line_items` (`description`, `quantity`, `unit_price`, `amount`), `subtotal`, `tax`, `discount`, `total_amount`, `amount_due`, `payment_terms`.
   - **`ReceiptExtraction`**: covers both retail receipts and institutional fee receipts cleanly (`receipt_or_voucher_reference`, `payment_date`, `issuing_organization`, `payer_or_recipient_placeholder`, `payment_method`, `currency`, `items_or_fees`, `total_amount`, `amount_paid`, `outstanding_balance`, `payment_reference`).
   - **`ResumeExtraction`**: `candidate_name_placeholder`, `contact_placeholders`, `professional_summary`, `technical_skills`, `education`, `work_experience`, `projects`, `certifications`, `achievements` (guards against masked name reconstruction).
   - **`LetterExtraction`**: `sender`, `recipient`, `date`, `subject`, `letter_purpose`, `summary`, `key_points`, `requested_actions`, `mentioned_deadlines`.
   - **`FormExtraction`**: dynamic sections and fields (`form_title`, `form_purpose`, `issuing_organization`, `sections`, `field_labels`, `fields: list[FormFieldItem]` tracking `present`/`masked`/`missing`/`ambiguous`, `required_missing_fields`, `submission_instructions`).
   - **`Unknown` Handling:** Skips Gemini immediately and returns `extraction_status="unsupported_document_type"`.
2. **Decimal Precision, Grounded Evidence & Privacy:**
   - All monetary/quantity scalars normalize cleanly via `decimal.Decimal` validation (`"450.00"`, `"47500.00"`) without float rounding or synthetic calculation.
   - `DocumentExtractionService.extract_structured(...)` enforces `verify_transmission_authorization`, preserves placeholders (`[PERSON]`, `[DOCUMENT_REF]`, `[PAYMENT_REF]`, `[ACCOUNT_REF]`, `[ID_NUMBER]`), verifies `supporting_evidence` verbatim substrings against authorized input (`rejected_unsupported_evidence` on fabricated evidence), and rejects schema/timeout/disabled failures cleanly.

---

## 3. Live `gemini-3.5-flash-lite` Verification Summary (Fictional Fixtures Only)

All live calls were preceded by real DistilBERT `entity_replacement` + reference sanitization and explicit SHA-256 authorization, with `GENAI_ENABLED=false` restored afterwards:

| Document Fixture | Status | Latency | Key Extracted Fields Verified vs. Source | Missing / Observed Behavior |
| --- | --- | --- | --- | --- |
| **Commercial Invoice** | `completed` | `4,156.18 ms` | `invoice_reference="[DOCUMENT_REF]"`, `buyer_name="[PERSON]"`, `currency="USD"`, 2 items (`400.00`, `50.00`), `subtotal="450.00"`, `tax="45.00"`, `amount_due="495.00"`, `payment_terms="Net 30"` | `discount`, `seller_details` correctly `null`; 0 hallucinations |
| **Retail Receipt** | `completed` *(retry)* | `3,337.99 ms` | `receipt_or_voucher_reference="[DOCUMENT_REF]"`, `issuing_organization="FRESH MARKET GROCERS"`, items (`4.50`, `6.25`), `total_amount="10.75"`, `amount_paid="10.75"`, `payment_reference="[PAYMENT_REF]"` | First attempt hit transient `503 UNAVAILABLE` high-demand error; retry succeeded cleanly |
| **Educational Fee Receipt** | `completed` | `2,348.39 ms` | `issuing_organization="NORTHBRIDGE COLLEGE OF ENGINEERING"`, `payer_or_recipient_placeholder="[PERSON]"`, `currency="INR"`, fee items (`47500.00`, `1400.00`), `amount_paid="48900.00"`, `outstanding_balance="0.00"`, `payment_reference="[PAYMENT_REF]"` | 0 hallucinations; all masked placeholders preserved |
| **Resume** | `completed` | `2,772.32 ms` | `candidate_name_placeholder="[PERSON] [PERSON]"`, `contact_placeholders=["[EMAIL]","[PHONE]"]`, skills (`4`), education, work experience, projects, certs, achievements | Zero masked name reconstruction |
| **Formal Letter** | `completed` | `2,190.62 ms` | `sender="[PERSON] [PERSON], Compliance Lead"`, `recipient="Operations Manager"`, `date="2026-10-12"`, `requested_actions`, `mentioned_deadlines=["2026-10-20"]` | 0 hallucinations |
| **Application Form** | `completed` | `1,914.34 ms` | `form_title`, `sections` (`2`), dynamic `fields` distinguishing masked (`Applicant Name`, `Student-ID`) vs `missing` (`Annual Family Income`), `required_missing_fields` | 0 hallucinations |
| **Unknown Doc** | `unsupported_document_type` | `0.02 ms` | `{}` (Gemini bypassed cleanly) | Clean unsupported status |

---

## 4. Remaining Limitations
- No arithmetic or cross-field document validation rules (`Phase 3.3`), FastAPI extraction endpoints, RAG, or LangGraph orchestration are implemented yet.
- Live Gemini API availability remains subject to upstream transient demand (`503 UNAVAILABLE` observed once on initial retail receipt call before clean retry).
- `production_approved` remains `false`.
