# DocuMind — Project Overview

**Full Title:** DocuMind — Intelligent Document Management & Privacy Protection  
**Tagline:** Understand. Protect. Analyze. Automate.  
**Scope:** Non-commercial academic and AI/ML engineering portfolio project (Stages 1–6 implemented and feature-frozen)

---

## 1. Problem Statement

Individuals, academic researchers, and small teams routinely handle heterogeneous document collections—invoices, receipts, resumes, formal letters, and administrative forms—stored as digital PDFs, scanned PDFs, or camera/scanner images. Processing these files manually creates four recurring challenges:

1. **Manual Triage & Classification Overhead:** Mixed document batches require manual sorting, while automated classifiers often force out-of-distribution documents (such as academic papers, legal contracts, or bank statements) into incorrect categories at high confidence.
2. **Sensitive Data Exposure (PII):** Documents frequently contain personal names, email addresses, phone numbers, residential addresses, dates of birth, passport numbers, financial account identifiers, and regional identifiers (`AADHAAR`, `PAN`, `UPI_ID`). Sending unmasked documents directly to external LLMs risks unnecessary privacy exposure, and naive text masking does not remove sensitive content from binary PDF streams or raster images.
3. **Unreliable & Unverified AI Extraction:** Unconstrained LLM outputs can hallucinate monetary totals, fabricate citations, or misread arithmetic on invoices and receipts unless paired with schema constraints and deterministic verification.
4. **Fragmented Search & Multi-Step Workflows:** Searching across personal document archives requires semantic indexing isolated per user, and multi-step pipelines (classify -> mask -> extract -> validate -> index -> answer) require strict human-in-the-loop (HITL) control before any external API transmission occurs.

DocuMind addresses these problems in a modular, CPU-friendly, privacy-first full-stack platform where local classical ML, deep learning, OCR, permanent binary redaction, deterministic validation, local embeddings, and PostgreSQL/pgvector storage work completely offline, while optional external Gemini features remain gated behind explicit human SHA-256 authorization checkpoints.

---

## 2. Project Objectives

- **Open-Set Document Classification:** Classify PDF, PNG, JPG/JPEG, and TIFF documents (or raw text) into five canonical categories (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`) while rejecting uncertain or unsupported inputs as `Unknown`.
- **Quality-Aware OCR & Layout Extraction:** Preserve native digital PDF text extraction with reading-order repair while applying CPU-lightweight image quality checks and bounded single-retry preprocessing for degraded scans.
- **Local PII Detection, Masking & Permanent Redaction:** Detect and mask sensitive entities locally using a fine-tuned DistilBERT token classifier paired with deterministic hybrid/contextual rules, and perform verified permanent black-box PDF and image redaction.
- **Grounded Generative AI Analysis & Deterministic Validation:** Extract structured fields into document-specific Pydantic schemas, verify arithmetic/dates/evidence deterministically in Python (`Decimal`), and generate privacy-gated summaries using Gemini (`gemini-3.5-flash-lite`) via LangChain.
- **Owner-Isolated RAG Search & Cited Q&A:** Chunk privacy-masked documents, embed them locally (`all-MiniLM-L6-v2`, 384-D), store vectors in PostgreSQL + `pgvector`, and answer questions with verified chunk citations after explicit outbound payload authorization.
- **Controlled Agentic Orchestration:** Coordinate multi-step workflows through a 9-node LangGraph `StateGraph` and a bounded, recommend-only Google ADK intent layer without exposing destructive tools or bypassing approval gates.
- **Authenticated Full-Stack Delivery:** Deliver all capabilities through a FastAPI backend and a modern light-theme Streamlit interface backed by Argon2id authentication and persistent PostgreSQL storage.

---

## 3. Target Users & Use Cases

| Target User | Primary Use Cases |
|---|---|
| **Operations & Finance Analysts** | Sorting incoming invoices and receipts, verifying line-item arithmetic and balances deterministically, and masking customer/vendor PII before external review. |
| **HR & Administrative Reviewers** | Screening resumes, letters, and forms; flagging missing required form fields; permanently redacting personal contact details from PDFs and scanned IDs before sharing. |
| **Researchers & Knowledge Workers** | Indexing masked documents into an owner-isolated vector library, running local semantic search, and asking citation-grounded questions across multi-document collections. |
| **AI/ML & Security Evaluators** | Inspecting a reproducible, end-to-end ML -> DL -> GenAI -> RAG -> Agentic -> Full-Stack engineering architecture with transparent model evaluation and fail-closed privacy controls. |

---

## 4. Six-Stage Implementation Overview

DocuMind was engineered incrementally across six stages, keeping earlier verified models intact as the system scaled:

| Stage | Focus Area | Key Implementation & Deliverables |
|---|---|---|
| **Stage 1 — Classical Machine Learning** | Document Classification & Rejection | Word-level TF-IDF + temperature-scaled Logistic Regression (`v2`, active default) and LinearSVC/FeatureUnion experimental candidate (`v3`), centroid/max-train similarity `Unknown` rejection, structural conflict checks (`ml/structural.py`), adaptive OCR quality retry (`ml/ocr_quality.py`), and hardened FastAPI API (`backend/`). |
| **Stage 2 — Deep Learning** | Sensitive Information Detection & Masking | Fine-tuned `distilbert-base-cased` BIO token classifier (`65.2M` params, partial-label supervision over 9 canonical categories), selective `hybrid_default` & `hybrid_document_aware` validators (`Luhn`, `IBAN Mod-97`, `Verhoeff Aadhaar`, `PAN`, `UPI_ID`), 3 text masking modes, and permanent verified PDF/image redaction (`ml/pii/redaction.py`). |
| **Stage 3 — Generative AI** | Extraction, Validation & Summarization | Opt-in LangChain + `gemini-3.5-flash-lite` integration (`GENAI_ENABLED=false` default), two-layer PII + reference sanitization, Checkpoint A & Checkpoint B SHA-256 human gates, document-specific Pydantic extraction schemas, deterministic `Decimal` arithmetic/date/evidence validation, and privacy-gated summarization. |
| **Stage 4 — RAG & Vector Database** | Local Embeddings, pgvector & Grounded Q&A | Page-boundary-preserving chunking (`RecursiveCharacterTextSplitter`), offline 384-D `all-MiniLM-L6-v2` embeddings, PostgreSQL 16 + `pgvector 0.8.6` exact cosine search (`<=>`), `<RETRIEVED_CONTEXT_UNTRUSTED>` prompt-injection escaping, two-step Q&A privacy gate, and deterministic citation verification. |
| **Stage 5 — Agentic AI** | LangGraph & Google ADK Orchestration | Central `AgentToolRegistry` (9 typed non-destructive Stage 1–4 tools), 9-node compiled LangGraph `StateGraph` with `InMemorySaver` metadata-only checkpoints and `interrupt`/`Command(resume=...)` HITL gates, plus a bounded recommend-only Google ADK (`LlmAgent`) intent interpreter. |
| **Stage 6 — Production Engineering** | Full-Stack UI, Auth & Hardening | Modular 9-page light-theme Streamlit UI (`frontend/`), PostgreSQL versioned migrations (`users`, `auth_sessions`, `document_history`), Argon2id credential hashing, SHA-256 Bearer sessions, interactive Custom Component v2 mouse redaction canvas, and retry/timeout/fallback reliability hardening. |

---

## 5. Core Application Capabilities

- **Document Classification:** Single-file upload (`PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`), multi-file batch upload (up to 5 files / 30 MiB), and raw text classification with confidence margins, similarity indicators, structural advisories, and `Unknown` rejection.
- **Privacy Protection (Text & Binary):**
  - *Text Privacy Protection:* Entity detection (offsets/counts only), `entity_replacement`, `partial_masking`, and `complete_redaction` with XSS-safe highlighted span inspection.
  - *Document Redaction (PDF & Image):* Coordinate localization, interactive mouse-drag bounding-box canvas (`redaction_canvas`), duplicate-region prevention, irreversible PyMuPDF/raster black-box scrubbing, metadata/XMP/attachment stripping, and automated post-redaction verification before download.
- **Document Analysis:** Resumable Stage 3 workflow with Checkpoint A review, optional semantic fallback confirmation or manual category override, structured extraction, grouped deterministic validation (`Passed`, `Warnings / Not Checkable`, `Failed`), Checkpoint B review, and AI summary showcase.
- **Document Library & AI Chatbot:** Persistent owner-isolated pgvector library with semantic similarity search, metadata inspector, cascade delete, two-step RAG Q&A outbound payload preview, and grounded citations.
- **AI Agent Workspace:** Natural-language or explicit-intent execution across 9 workflow intents with independent HITL checkpoints and automatic fallback to explicit operation selection if ADK is disabled or unavailable.

---

## 6. Practical Value & Current Posture

DocuMind demonstrates how to integrate classical ML, deep learning, generative AI, vector search, agentic orchestration, and full-stack web engineering into a single resource-bounded CPU-compatible system without sacrificing privacy transparency or deterministic verification.

> **Current Posture:** Feature-frozen academic portfolio build (`production_approved = false`). External AI and optional Stage 4/5 features (`GENAI_ENABLED`, `RAG_ENABLED`, `AGENT_ENABLED`, `ADK_ENABLED`) default to `false`, and legacy unauthenticated dev sessions (`ALLOW_LEGACY_DEV_SESSIONS`) default to `false`. Optional Streamlit Community Cloud + Neon PostgreSQL deployment configuration (`packages.txt`, `ml/provision_models.py`, `DOCUSAFE_EMBEDDED_BACKEND`) is included and disabled by default for local runs.

---

## Related Documentation

- [System Architecture](architecture.md)
- [Setup Guide](setup_guide.md)
- [User Guide](user_guide.md)
- [API Reference](api_reference.md)
- [Model Evaluation](model_evaluation.md)
- [Security & Privacy](security_privacy.md)
- [Final Test Report](final_test_report.md)
