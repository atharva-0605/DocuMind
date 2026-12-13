# DocuMind — User Guide

DocuMind provides nine integrated workspace views accessible from the collapsible left sidebar (`Expanded 254px` or `Collapsed 74px` icon rail). All workspace views require an active authenticated session.

---

## 1. Sign In & Register

- **Creating an Account:** Open the **Create Account** tab, enter your full name, email address, and a strong password (minimum 8 characters; passphrases supported), and click **Create Account**.
- **Signing In:** Enter your registered email and password on the **Sign In** tab. Repeated failed logins (`5` attempts within `60s`) trigger temporary rate limiting (`429`).
- **Session Isolation:** Every account has an isolated document library, activity ledger, and preference profile. Signing out immediately revokes the active session token and clears transient workflow state without deleting your indexed documents.

---

## 2. Dashboard

The Dashboard provides a real-time overview of your workspace backed by PostgreSQL:

- **KPI Summary Cards:** Displays `Documents Indexed`, `PII Entities Masked`, `Document Categories`, and `Backend Connectivity`.
- **Quick Workspace Actions:** One-click navigation cards into `Document Classification`, `Privacy Protection`, `Document Analysis`, and `AI Chatbot`.
- **Document Category Distribution:** Interactive Plotly chart reflecting your indexed document breakdown.
- **Recent Document Activity Ledger:** Sanitized audit log of classifications, masking/redaction runs, analyses, indexing, Q&A, and agent workflows (no raw document text or PII is stored).
- **AI Service Readiness:** Live status indicators for Stage 1–5 services (`Refresh Status` updates the snapshot on demand).

---

## 3. Document Classification

Sort uploaded files or raw text into `Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, or `Unknown` (rejected/uncertain).

- **Supported Inputs:**
  - **Single Upload:** `PDF`, `PNG`, `JPG`, `JPEG`, `TIFF` (max `10 MiB`, `20` pages, `25 MP`).
  - **Batch Upload:** Up to `5` files (`30 MiB` total combined limit).
  - **Paste Raw Text:** Direct text payload (up to `100,000` characters).
- **Understanding Outputs:**
  - **Model Prediction & Review Status:** Shows the final label, `Candidate Class`, `Estimated Score`, `Probability Margin`, `Centroid Similarity`, `Max Train Similarity`, and `Latency`.
  - **Quality & Structural Advisories:** Surfaces warnings if OCR preprocessing retry was applied (`ocr_preprocessing_applied`), scan quality was low (`potentially_unreliable_ocr`), or structural cues contradicted the ML prediction (`conflicting_structural_evidence`), triggering `Manual Review Recommended`.
  - **User-Selected Category Override:** Lets you record an explicit manual category for downstream indexing or analysis without falsifying the model's recorded prediction.

---

## 4. Privacy Protection

Privacy Protection offers two distinct local modes via the top mode selector:

### Mode A: Text Privacy Protection (Default)
- **Inputs:** Paste raw text or upload a `PDF`/`PNG`/`JPG`/`JPEG`/`TIFF` file.
- **Masking Modes:**
  - `Entity Replacement` (default): Replaces detected spans with typed placeholders (`[PERSON]`, `[EMAIL]`, `[PHONE]`, `[ADDRESS]`, `[DOB]`, `[ID_NUMBER]`, `[PASSPORT]`, `[BANK_ACCOUNT]`, `[CREDIT_CARD]`, plus `[AADHAAR]`, `[PAN]`, `[UPI_ID]`).
  - `Partial Masking`: Retains limited trailing characters/domains (e.g., `r***@example.com`, `********1223`). **Not anonymization** — always flags `review_required`.
  - `Complete Redaction`: Replaces all sensitive spans with `[REDACTED]`.
- **Detector Profile & Category Controls:** Choose `hybrid_document_aware` (default), `hybrid_default`, or `neural_fallback`, filter specific categories, or toggle Indian PII detection.
- **Outputs:** Displays detected/masked counts, color-coded entity breakdown pills, `Side-by-Side` or `Full-Width Stacked` comparison, XSS-safe highlighted spans, and `.txt` export.

> **Important Privacy Precaution:** Text Privacy Protection masks extracted strings only; it does **not** alter binary PDFs or images. Switch to **Document Redaction (PDF & Image)** for permanent file redaction.

### Mode B: Document Redaction (PDF & Image)
1. **Upload & Prepare:** Upload a `PDF`, `PNG`, `JPG`, `JPEG`, or `TIFF` file. DocuMind detects PII locally, maps spans to page coordinates, and renders a side-by-side preview.
2. **Inspect & Edit Regions:**
   - Review detected boxes (`Teal` = selected, `Amber` = deselected, `Indigo` = manual) and toggle per-region checkboxes or use `Select All` / `Deselect All`.
   - **Interactive Mouse Redaction:** Drag directly across the **Original** page preview image to draw a custom redaction box (`Coral` dashed draft), then click **Add Selected Region** (or **Cancel Selection** / **Undo Last Manual**). Duplicate regions are blocked automatically; manual numeric entry remains available under **Advanced Coordinate Entry**.
3. **Confirm & Generate Permanently:** Check the explicit confirmation box and click **Apply Permanent Redaction**. DocuMind permanently removes PDF text/images/links/metadata or burns opaque black pixels into rasterized outputs, then runs automated verification.
4. **Download or Purge:** Once **Verification Passed (Selected Regions)** appears, download the sanitized file or click **Clear & Purge** to wipe transient buffers. *(Note: Verification confirms selected regions were removed; it cannot guarantee zero undetected PII outside selected regions.)*

---

## 5. Document Analysis

Executes the resumable, privacy-gated Stage 3 pipeline:

1. **Upload & Start:** Upload a `PDF` or image and choose optional masking controls (`masking_mode`, `mask_dates`, `mask_institution_names`, `caller_redactions`). DocuMind runs local extraction, Stage 1 classification, and Stage 2 PII masking once, then drops raw text.
2. **Checkpoint A (Privacy Review):** Inspect the exact sanitized payload and SHA-256 digest before any external Gemini call. Optionally add literal `additional_redactions` (which forces a fresh payload review) or decline to stop cleanly with local Stage 1+2 results preserved.
3. **Classification Confirmation (if triggered):** When Stage 1 rejects a document as `Unknown` and Gemini suggests a category, explicitly confirm the suggestion or pick a manual category before extraction runs.
4. **Extraction & Deterministic Validation:** View structured fields in a key-value grid alongside grouped validation checks (**Passed**, **Warnings / Not Checkable**, **Failed**).
5. **Checkpoint B (Summary Review):** Inspect the combined derived payload and SHA-256 digest before authorizing AI summarization. If Gemini is disabled or unavailable, deterministic validation source facts remain available cleanly.

---

## 6. Document Library

Manage your owner-isolated `pgvector` knowledge base (`RAG_ENABLED=true` required):

- **Index Documents:** Upload `PDF`/`PNG`/`JPG`/`JPEG`/`TIFF` files (with optional manual category override). Documents are classified, PII-masked per page, chunked, embedded locally (`all-MiniLM-L6-v2`), and stored in PostgreSQL.
- **Browse & Search:** Switch between **Grid** and **Table** views, filter by category, or run local semantic similarity search across your indexed chunks (no external LLM calls).
- **Document Inspector & Delete:** Inspect chunk counts, masked PII totals, and content hashes, or permanently delete a document (with two-step confirmation; cascades chunks and invalidates affected pending Q&A preparations).

---

## 7. AI Chatbot

Ask questions over your indexed Document Library (`RAG_ENABLED=true` required):

1. **Configure Scope & Ask:** Optionally filter by category or specific documents under **Scope & Filters**, choose a quick prompt template or type your question, and click **Prepare Evidence & Review**.
2. **Local Retrieval & Privacy Gate:** DocuMind masks PII in your question, retrieves matching masked chunks locally, strips filenames from the outbound payload, and pauses at the **Outbound Q&A Privacy Gate**. If evidence is insufficient, DocuMind reports `insufficient_evidence` locally without queuing a Gemini call.
3. **Authorize & Inspect Citations:** Review the exact masked chunks and SHA-256 digest, then authorize generation (`GENAI_ENABLED=true` required) to receive a citation-grounded answer (`document_id`, `chunk_id`, `page_number`, similarity indicator, and verified excerpt). If Gemini is unavailable, retrieved local evidence remains inspectable.

---

## 8. AI Agent

Coordinate multi-step Stage 1–4 tasks through LangGraph and optional Google ADK (`AGENT_ENABLED=true` required):

- **Two Input Modes:**
  - **Natural Language Request:** Describe your goal (clear keyword requests route locally; ambiguous requests pause at an `adk_intent_interpretation` privacy gate if `ADK_ENABLED=true`, or offer a one-click **Switch to Explicit Operation Selection** fallback).
  - **Explicit Operation Selection:** Directly choose one of the 9 workflow intents (e.g., *Document Classification*, *Privacy Inspection & Masking*, *Document Indexing*, *Grounded Question Answering*, *Combined End-to-End Analysis*).
- **Input Sources:** Upload a file, paste raw text, or select an already-indexed `document_id`.
- **HITL Checkpoints:** Every external gate (`adk_intent_interpretation`, `stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`) requires independent explicit review and SHA-256 authorization.

---

## 9. Settings

- **Profile & Privacy Preferences:** Update your display name and default preferences (`default_masking_mode`, `include_indian_pii`, `detection_profile`, `always_require_human_approval`, `ui_density`) persisted to PostgreSQL.
- **Change Password:** Verify your current password and set a new Argon2id password, automatically revoking all active sessions.
- **AI Service Availability & Diagnostics:** View live readiness across Stages 1–5 and inspect/test trusted localhost backend connection settings under **Advanced Diagnostics & Endpoint Configuration**.
