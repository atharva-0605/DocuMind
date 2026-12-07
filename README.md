# DocuSafe AI

An AI-powered document intelligence and privacy protection platform built from scratch with a modular, lightweight, CPU-friendly architecture.

> **Project Scope:** DocuSafe AI is exclusively a **non-commercial academic and portfolio project** intended for learning, placements, and demonstrating AI engineering skills (with no intent to monetize or sell the application). Non-commercial research datasets may be considered where their terms permit academic training and evaluation, while privacy safeguards, dataset redistribution limits, and public-deployment restrictions remain strictly enforced. Local academic demonstrations are acceptable when public hosting is restricted.

## Problem Statement

Organizations and individuals routinely handle mixed document types (invoices, receipts, resumes, letters, and forms) containing sensitive personal and financial information. Manual sorting, privacy screening, data extraction, and document querying are slow and error-prone. DocuSafe AI aims to automate document classification, sensitive-data detection, structured extraction, citation-backed Q&A, and workflow orchestration in an incremental, resource-efficient system.

## Project Objectives

- Classify uploaded PDF, JPG, and PNG documents into five canonical categories (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`) while rejecting unsupported or uncertain inputs as `Unknown`.
- Detect sensitive information (PII) using a fine-tuned lightweight transformer model.
- Extract structured fields and validate documents using generative AI.
- Enable citation-grounded question answering over documents via RAG.
- Orchestrate multi-step document workflows using an agentic pipeline.
- Deliver the complete platform through a full-stack web application.

## Six Development Stages

1. **Stage 1 — Machine Learning:** Classical ML document classification (TF-IDF + Logistic Regression, Multinomial Naive Bayes, Linear SVM) with `Unknown` rejection.
2. **Stage 2 — Deep Learning:** Sensitive information detection using fine-tuned DistilBERT.
3. **Stage 3 — Generative AI:** Structured document extraction and validation using Gemini and LangChain.
4. **Stage 4 — RAG:** Document chunking, embeddings, vector retrieval, and Q&A with citations.
5. **Stage 5 — Agentic AI:** Intelligent workflow orchestration using LangGraph.
6. **Stage 6 — Full-Stack Development:** FastAPI backend, PostgreSQL, React frontend, Docker, and cloud deployment.

## Stage 1 Technology Stack

- **Language:** Python 3.12
- **Data & ML:** `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`
- **Document & OCR:** `pymupdf`, `pytesseract`, `Pillow`, Tesseract OCR (`tesseract`)
- **Local API & Validation:** `fastapi`, `uvicorn`, `python-multipart`, `pydantic`, `pydantic-settings`, `httpx`
- **Configuration & Testing:** `python-dotenv`, `pytest`

## Project Structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── dependencies.py
│   ├── main.py
│   ├── schemas.py
│   ├── routes/
│   │   ├── classification.py
│   │   ├── health.py
│   │   └── model.py
│   ├── services/
│   │   ├── classification_service.py
│   │   ├── document_service.py
│   │   └── model_service.py
│   └── utils/
│       ├── exceptions.py
│       └── file_validation.py
├── ml/
│   ├── __init__.py
│   ├── pii/
│   │   ├── __init__.py
│   │   ├── acquire_data.py
│   │   ├── config.py
│   │   ├── schema.py
│   │   └── source_mappings.py
│   ├── calibrate.py
│   ├── config.py
│   ├── download_data.py
│   ├── evaluate.py
│   ├── evaluate_v3_final.py
│   ├── expand_data_v3.py
│   ├── features_v3.py
│   ├── improve_v2.py
│   ├── manage_active_model.py
│   ├── predict_v3.py
│   ├── preprocess.py
│   ├── preprocess_v3.py
│   ├── rejection.py
│   ├── train.py
│   └── train_v3.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── v2/
├── tests/
│   ├── test_api.py
│   ├── test_api_hardening.py
│   ├── test_dataset.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_phase174_eval.py
│   ├── test_preprocessing.py
│   ├── test_stage2_pii_data.py
│   ├── test_stage2_pii_init.py
│   ├── test_training.py
│   ├── test_v2_reliability.py
│   ├── test_v3_dataset.py
│   └── test_v3_model.py
├── .env.example
├── .gitignore
├── DATASETS.md
├── requirements.txt
├── README.md
└── task.md
```

## Environment Setup

1. Create and activate the virtual environment (Python 3.12):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install Stage 1 dependencies:

   ```powershell
   pip install -r requirements.txt
   pip check
   ```

3. Configure environment variables (optional):

   Copy `.env.example` to `.env` if you want to customize `DATA_DIR`, `MODELS_DIR`, or `TESSERACT_CMD` (for example, to store datasets on another drive).

4. Verify Tesseract OCR availability:

   Ensure Tesseract OCR with English (`eng`) support is installed and available on `PATH` or at `C:\Program Files\Tesseract-OCR\tesseract.exe`.

5. Run the environment smoke test:

   ```powershell
   pytest
   ```

## Current Project Status

- **Current Phase:** Stage 1 **Officially Closed (`PARTIAL GO`, Phases 1.1–1.7.4 Verified)** — Closure verification ([docs/stage1_closure_verification.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage1_closure_verification.md)) confirmed frozen protocol chronology (`95d8ca5`), live V2 -> V3 -> V2 activation/rollback fidelity, hardened OCR worker/subprocess/ASGI protections (`58` passing tests), and retained SHA-256-verified **Version 2** (`models/v2/`, `models/active_model.json`) as the active default model while preserving verified **Version 3** (`models/v3/`) as an experimental candidate ([ml/manage_active_model.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/manage_active_model.py)). Ready to proceed to Stage 2.
- **Phase 1.7.4 Independent Evaluation & Selection ([docs/stage1_final_report.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage1_final_report.md)):**
  - **Fresh Independent Test (`n=262`, unseen sources):** V3 improved open-set accuracy `51.15% -> 90.84%` (`+39.69 pp`, 95% CI `[+32.96, +46.25 pp]`), Unknown rejection `42.37% -> 79.66%` (`+37.29 pp`, 95% CI `[+27.97, +45.78 pp]`), and fresh genuine E2E accuracy `68.27% -> 100.00%` (`104/104`).
  - **Historical Benchmark (`n=373`):** V3 maintained historical genuine E2E (`89.22% -> 90.20%`) and `ResumeBench` (`7/7 = 100.00%`), **but failed Promotion Gate #8** on historical degraded synthetic invoices (`test_synthetic`: `86.02% -> 50.00%`, `-36.02 pp`). Accordingly, `v2` remains the default active model.
  - **V3 Runtime Optimization (`ml/predict_v3.py`):** Dev single-doc latency reduced from `101.70 ms` (`P95 228.54 ms`) to `22.03 ms` (`P95 78.01 ms`) with exact mathematical parity (`0` mismatches).
- **Phase 1.7.4 Hardened FastAPI Backend ([docs/api_hardening_report.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/api_hardening_report.md)):**
  - Pre-multipart pure ASGI body-limit middleware (`RequestContextAndBodyLimitMiddleware`: `11 MiB` single, `32 MiB` batch, `1 MiB` text JSON) plus bounded `request.form(...)` part/field limits.
  - Cancellable `subprocess.Popen` Tesseract execution + shielded reaper task ensuring OCR semaphore slots and temp files are never released before worker threads terminate, plus graceful lifespan drainage.
  - All `58` automated tests pass and live `uvicorn` smoke/closure tests (`6.50s` cold startup, `206.48 MiB` RSS, `13.69 ms` warm `/classify/text`, `0` temp leaks) verified cleanly.
- **Stage 1 Documented Limitations (Non-Production Academic Baseline):**
  - Genuine real-world `Invoice` and broad genuine `Resume` training datasets remain blocked; tabular Unknown documents (`22.86%` bank statements, `24.24%` PubLayNet pages in V3) still produce moderate false acceptances; V2 struggles under modern distribution shift (`51.15%` fresh open-set) while V3 struggles on unseen degraded `drew-ipp` scans (`50.00%` historical synthetic). Authentication, HTTPS, distributed rate limiting, and dataset license review are required before any public exposure.
- Stage 2 **Phases 2.1–2.3 Completed (`PARTIAL GO`)**:
  - **Phase 2.1–2.2:** Initialized isolated PII package ([ml/pii/](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/acquire_data.py)), 9-category (`19` BIO tag) schema, and acquired/validated **`29,621`** eligible synthetic English PII & verified negative documents into `E:/DocuSafe_PII_Data` (`355.79 MiB` total; `train = 19,943`, `validation = 3,464`, `test_in_domain = 4,095`, `test_template_heldout = 381`, `test_source_heldout = 963`, `test_indian_stress = 775`; `0` train/test overlaps; [docs/pii_dataset_acquisition.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_dataset_acquisition.md)).
  - **Phase 2.3:** Downloaded pinned `distilbert/distilbert-base-cased` tokenizer files only (`0.619 MiB`, `rev 6ea81172`, `do_lower_case=False`, zero weights/PyTorch), built sliding-window tokenization (`max_length=384`, `stride=64`, strict single-window ownership), BIO alignment (`70,026/70,026` train & `11,909/11,909` validation entities aligned, `0` BIO errors, `>99.95%` exact char round-trip), partial-label 19-bit supervision masks (`allowed_label_masks` + unsupported-span `-100` masking), and coverage-aware subsets (`smoke=300/60`, `representative=5,000/900`, `full=19,943/3,464`) into `E:/DocuSafe_PII_Data/processed/` (`train.parquet` `28.86 MiB`, `validation.parquet` `4.96 MiB`). See [docs/pii_preprocessing.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_preprocessing.md) and [docs/pii_training_data_contract.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_training_data_contract.md).
  - **Phase 2.4 (`PARTIAL GO` — Colab GPU Training & Local Model Import Verified):** Executed full 16-cell FP32 DistilBERT fine-tuning on Colab `Tesla T4` (`19,943` train / `3,464` val docs, `2` epochs, `lr=5e-5`, `seed=42`, `3,398` steps), imported the verified `24`-entry artifact archive ([import_model.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/import_model.py)) into untracked `models/pii/full/best_model/` (`248.75 MiB`, SHA-256 `a350ac38...`), and synchronized [DocuSafe_PII_Training.ipynb](file:///c:/Users/DELL/Desktop/RAG%20Project/notebooks/DocuSafe_PII_Training.ipynb) (`RUN_FULL_TRAINING = False`, `8297dba` preserved prior). On `3,464` validation docs, selected **`full`** achieved **`0.925892` (`92.59%`) exact micro-F1**, **`0.909782` macro-F1**, **`0.909253` precision**, **`0.943152` recall**, and **`0.953508` partial-span F1** (`11/14` targets passed vs. baseline `0.410897` micro-F1 and representative `0.901848`; `6.89%` reliable negative FPR; offline CPU reload `53.89 ms` warm median, `845.52 MiB` RSS; `87/87` automated tests passing). Known `PARTIAL GO` limitations: `PERSON` (`93.36%`), `EMAIL` (`94.57%`), and `PASSPORT` (`76.25%`) recall below targets, weaker `gretel_finance` (`0.8166`) and multi-window (`0.8570`) F1, skipped standalone positive-entity diagnostic (`72.16%` 1k/200 check run instead), and `6,214`-doc frozen test set untouched. See [docs/stage2_phase_2_4_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_4_closure.md), [docs/pii_training.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_training.md), and [docs/pii_colab_training_guide.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/pii_colab_training_guide.md).
  - **Phase 2.5 (`PARTIAL GO` — `hybrid_default` Evaluated Across All `6,214` Frozen Held-Out Test Documents):** Completed error analysis ([docs/stage2_phase_2_5_1_error_analysis.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_5_1_error_analysis.md)), selective hybrid + Indian PII implementation ([hybrid.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/hybrid.py), [docs/stage2_phase_2_5_2_improvements.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_5_2_improvements.md)), and pre-registered single-pass CPU evaluation ([independent_eval.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/independent_eval.py), [docs/stage2_phase_2_5_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_5_closure.md)). Across `6,214` test docs (`7,883` windows, `21,873` gold entities, `1.39 ms/doc` hybrid overhead), **`hybrid_default`** outperformed `original_distilbert` on all 4 criteria & partitions (`81.05% -> 81.25%` combined micro-F1; `test_in_domain=93.35%`, `test_template_heldout=80.85%`, `test_source_heldout=59.21%` exact / `83.89%` partial, `test_indian_stress=34.35%` canonical + `100.00%` `UPI_ID` F1 `31/31`, `EMAIL 93.69% -> 95.50%`, `CREDIT_CARD 80.80% -> 81.78%`, `6.52%` reliable negative FPR unchanged). Remaining `PARTIAL GO` limits: synthetic data only, cross-domain/Hinglish degradation, non-Verhoeff synthetic Aadhaar (`2.47%` recall) / un-cued PAN (`12.90%` recall), and unmeasured OCR noise.
  - **Phase 2.6 (`GO` — Text-Level PII Masking & Redaction Service Ready):** Implemented [`ml/pii/masking.py`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/masking.py) (`PIIMaskingService`, `mask_sensitive_text`, `get_cached_pii_model`) wrapping `hybrid_default` and `predict_pii_neural` fallback across `entity_replacement`, `partial_masking`, and `complete_redaction` modes for all 9 canonical categories + `AADHAAR`/`PAN`/`UPI_ID`, with selective category filtering, deterministic overlap merging, uncertain-span default masking, `reviewed_spans` corrections, and privacy-safe metadata (`assert_privacy_safe_payload`). Verified in [tests/test_stage2_pii_masking.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage2_pii_masking.py) and local synthetic CPU smoke runs (`85.2–140.2 ms/doc`; [docs/stage2_phase_2_6_masking.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_6_masking.md)). Text-level redaction only (no binary PDF/image scrubbing).
  - **Phase 2.7 & Stage 2 Closure (`PARTIAL GO` — FastAPI Integration Complete):** Integrated Stage 2 DistilBERT + `hybrid_default` into the local single-worker FastAPI backend ([backend/routes/pii.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/pii.py), [backend/routes/documents.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/documents.py), [backend/services/pii_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/pii_service.py)) with `/api/v1/pii/ready`, `/api/v1/pii/detect`, `/api/v1/pii/mask`, and unified `/api/v1/documents/process` (PDF/PNG/JPG/JPEG/TIFF OCR + Stage 1 `v2` classification on cleaned text + Stage 2 masking on original raw text, singleton `lru_cache` CPU DistilBERT, 1-slot PII semaphore with timeout reaper, `Cache-Control: no-store`, `928.83 MiB` combined RSS, live `/docs` verified; [docs/stage2_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_closure.md)).
  - **Phase 2.8 (`PARTIAL GO` — Real-World Extraction & Document-Aware Contextual PII Fix):** Added PyMuPDF visual baseline/column-gutter layout text reconstruction ([document_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py)), opt-in `hybrid_document_aware` (`DOCUMENT_AWARE_PII_CONFIG`) contextual `PERSON`/`ID_NUMBER` field rules and conservative fee/scheme/institution FP suppression ([contextual.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/contextual.py)), plus explicit `review_reasons` (`pdf_stream_reading_order_repaired`, `unresolved_sensitive_field_label`, `contextual_neural_conflict`, `unknown_document_classification`) and `manual_review_recommended=true`. Frozen `hybrid_default` (`81.25%` Phase 2.5 benchmark) and Stage 1 `v2` (`Unknown` rejection deferred to Stage 3 semantic fallback) remain completely unchanged ([docs/stage2_phase_2_8_reliability.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_8_reliability.md)).
- **Stage 3 Closed (`PARTIAL GO` — Phases 3.1–3.5 Complete: Gemini Fallback, Extraction, Validation, Summarization & FastAPI Workflow Endpoints Ready):**
  - Added [`ml/genai/`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/__init__.py) (`config.py`, `privacy.py`, `client.py`, `classifier.py`, `schemas.py`, `extractor.py`, `validator.py`, `summarizer.py`, `workflow.py`) and FastAPI Stage 3 integration ([backend/routes/analysis.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/analysis.py), [backend/services/genai_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/genai_service.py)) with `GENAI_ENABLED=false` by default, configurable `GEMINI_MODEL=gemini-3.5-flash-lite`, disabled LangChain/LangSmith tracing, two-layer PII + voucher/payment/application reference sanitization, server-side **Checkpoint A** & **Checkpoint B** SHA-256 authorization binding, scoped `X-Workflow-Token` verification, bounded transient sessions (`max=16`, `TTL=900s`), `Cache-Control: no-store`, concurrent duplicate rejection (`409`), semantic fallback confirmation gate, document-specific extraction (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`), deterministic `Decimal` validation (`consistent`/`incomplete`/`inconsistent`), and privacy-gated summarization. See [docs/stage3_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_closure.md).
- **Stage 4 Closed (`PARTIAL GO` — Phases 4.1–4.5 Complete: RAG Chunking, Local MiniLM Embeddings, PostgreSQL/pgvector Storage, Privacy-Gated Grounded Q&A & FastAPI Integration Ready):**
  - **Phase 4.1 (`GO` — Privacy-Safe Document Chunking):** Added [`ml/rag/`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/__init__.py) (`config.py`, `schemas.py`, `chunking.py`) using `langchain-text-splitters==1.2.0` (`RecursiveCharacterTextSplitter`) with CPU-only defaults (`RAG_ENABLED=false`, `chunk_size=800`, `chunk_overlap=150`, `min_chunk_chars=20`, `max_chunks_per_document=256`, `max_chunking_chars=100,000`, `preserve_page_boundaries=true`, tracing disabled). Supports all 5 categories (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`) plus `Unknown`, reuses Stage 2 `hybrid_document_aware` masking and [ExtractedDocument.raw_page_texts](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py), preserves PII placeholders (`[PERSON]`, `[EMAIL]`, `[PHONE]`), and never fabricates missing pages or offsets ([tests/test_stage4_rag_chunking.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage4_rag_chunking.py)).
  - **Phase 4.2 (`GO` — Local CPU Embedding Generation):** Added [`ml/rag/embeddings.py`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/embeddings.py) (`EmbeddingService`, `get_cached_embedding_model`, `cosine_similarity`, plus optional `max_chunk_tokens` token guard in [chunking.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/chunking.py)) using `sentence-transformers==6.3.0` with pinned `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0, cached locally under untracked `models/embeddings/all-MiniLM-L6-v2/`, `174.07 MiB` total snapshot / `86.66 MiB` `model.safetensors`). Generates normalized `384`-D float vectors offline on CPU (`batch_size=8`, `cpu_threads=2`, `max_seq_length=256` enforced without silent truncation, singleton cache, zero external API calls or text logging; [tests/test_stage4_rag_embeddings.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage4_rag_embeddings.py)).
  - **Phase 4.3 (`GO` — PostgreSQL 16 + pgvector Persistent Storage):** Added [database.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/database.py), [repository.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/repository.py), and [indexing.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/indexing.py) using `psycopg[binary]==3.3.9` and `pgvector==0.5.1` connected to local PostgreSQL `16.16` + `pgvector 0.8.6` (`E:\DocuSafe_PG16`, `127.0.0.1:5432`). Repeatable non-destructive schema creates `documents` and `document_chunks` (`VECTOR(384)`, `ON DELETE CASCADE`, owner-scoped `(owner_id, content_hash)` duplicate check, transaction rollback safety), exact cosine similarity search (`<=>`, no HNSW/IVFFlat yet, `top_k=5`, document/category filters, embedding model/revision compatibility enforcement), and live DB integration tests in [tests/test_stage4_rag_pgvector.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage4_rag_pgvector.py).
  - **Phase 4.4 (`GO` — Retrieval & Grounded Question Answering):** Added [retrieval.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/retrieval.py) (`RetrievalService`) and [qa.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/qa.py) (`RAGQuestionAnsweringService`). Provides owner-scoped cosine retrieval (`top_k=5`, `min_score=0.30`, `max_context_chars=6000`, `scores_calibrated=False`, overlap trimming, authentic page preservation), two-step human privacy gate (`prepare_qa_request` -> explicit `authorize_qa_request` -> `answer_authorized_question`) binding SHA-256 hashes of owner/question/context with TTL (`900s`) and live document-integrity re-checks (invalidates pending authorization on deletion/modification), Stage 2 PII + reference sanitization on queries, filename exclusion from external prompts, `<RETRIEVED_CONTEXT_UNTRUSTED>` boundary escaping against prompt injection, deterministic `chunk_id`/`document_id`/quote citation verification (rejects fabricated citations and downgrades ungrounded claims to `insufficient_evidence`), conflict disclosure (`conflicting_evidence`), and graceful `unavailable` fallback when `GENAI_ENABLED=false` or Gemini times out. Verified in [tests/test_stage4_rag_qa.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage4_rag_qa.py).
  - **Phase 4.5 (`GO` — FastAPI Integration & Stage 4 Closure):** Added [backend/routes/rag.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/rag.py) and [backend/services/rag_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/rag_service.py) exposing `/api/v1/rag/ready`, `/session`, `/documents`, `/search`, and two-step `/qa/prepare` + `/qa/{preparation_id}/authorize` + `DELETE /qa/{preparation_id}` under `Cache-Control: no-store`, bounded `ocr_semaphore`/`pii_semaphore`/`rag_semaphore`/`genai_semaphore` execution, ephemeral server-generated `dev_owner_*` session tokens (SHA-256 digests only, bounded 16 sessions, `1800s` TTL, automatic purge on expiry/shutdown), single-use concurrent-safe Q&A authorization, and full isolation so RAG/PostgreSQL outages never affect Stage 1–3 endpoints. Verified in [tests/test_stage4_rag_api.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage4_rag_api.py) and live `uvicorn` + PostgreSQL + `gemini-3.5-flash-lite` E2E verification (`1069.13 MiB` server RSS / `1071.61 MiB` total tree). See [docs/stage4_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage4_closure.md).
  - **Local PostgreSQL Startup, Citation Disclaimers & Known Limits:** Start localhost PostgreSQL (`pg_ctl -D "E:\DocuSafe_PG16\data" -l "E:\DocuSafe_PG16\postgres.log" start`), configure `RAG_DATABASE_URL` / `RAG_TEST_DATABASE_URL` in untracked `.env`, initialize schema via `.\.venv\Scripts\python.exe -m ml.rag.database`, and run `pytest tests/test_stage4_rag_pgvector.py tests/test_stage4_rag_qa.py tests/test_stage4_rag_api.py`. Known limits: `POST /api/v1/rag/session` provides temporary local-dev session isolation (not Stage 6 persistent user auth, so orphaned `dev_owner_*` docs purge on session expiry/shutdown rather than persisting unauthenticated across restarts), citation validation checks retrieved masked chunks (not external truth), similarity scores remain uncalibrated cosine indicators, exact `<=>` scan without HNSW/reranking, and `RAG_ENABLED=false`, `GENAI_ENABLED=false`, `production_approved = false`.
- **Stage 5 Closed (`PARTIAL GO` — Phases 5.1–5.5 Complete: Controlled Tool Registry, LangGraph Workflow, Bounded Google ADK, HITL Verification & FastAPI Integration Ready):**
  - **Phase 5.1 (`GO` — Agentic Architecture & Controlled Tool Registry):** Added [`ml/agents/`](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/__init__.py) (`config.py`, `schemas.py`, `tools.py`, `registry.py`) with `AGENT_ENABLED=false` default, disabled external tracing, execution/duration bounds (`max_tool_executions=8`, `max_workflow_duration=120s`), and 9 typed, permission-checked tool wrappers (`classify_document`, `detect_pii`, `mask_pii`, `prepare_document_analysis`, `validate_document`, `index_document`, `search_documents`, `prepare_document_qa`, `list_documents`) reusing cached Stage 1–4 services cleanly. Excludes destructive deletion, shell, SQL, file I/O, or direct Gemini execution tools; keeps raw text out of `AgentWorkflowState` and logs via transient `AgentArtifactStore` ([tests/test_stage5_agent_tools.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_agent_tools.py)).
  - **Phase 5.2 (`GO` — Compiled LangGraph Conditional Workflow & HITL):** Added [router.py](file:///c:///Users/DELL/Desktop/RAG%20Project/ml/agents/router.py), [nodes.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/nodes.py), [graph.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/graph.py), and [workflow.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/workflow.py) (`AgentWorkflowOrchestrator`) using LangGraph `1.2.25` (`StateGraph`, `InMemorySaver`, `interrupt`, `Command(resume=...)`) across 9 workflow nodes supporting the seven core workflow intents (`classification`, `privacy inspection/masking`, `document analysis & validation`, `document indexing`, `document search`, `grounded Q&A`, and `combined analysis` — with `privacy_inspection` and `privacy_masking` canonical sub-modes), artifact reuse, multi-checkpoint pause/resume, strict owner/single-use/SHA-256 verification, separate active (`120s`) vs approval (`900s`) budgets, bounded concurrency, and automatic thread/artifact cleanup ([tests/test_stage5_langgraph.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_langgraph.py)).
  - **Phase 5.3 (`GO` — Bounded Google ADK Intent Integration):** Added [adk_agent.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/adk_agent.py) (`DocuSafeADKIntentAgent`, `google-adk==2.16.0` using `gemini-3.5-flash-lite` recommend-only `LlmAgent` + ephemeral `InMemorySessionService` with `OTEL_SDK_DISABLED=true` and `ADK_ENABLED=false` default) and [intent_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/agents/intent_service.py) (`ADKIntentService`). Integrates into LangGraph `determine_intent` cleanly: explicit and clear requests route locally without ADK calls; unresolved natural language requests pause at an `adk_intent_interpretation` privacy gate (stripping PII, filenames, owner IDs, document text, and credentials before hashing `payload_sha256`), allow max `1` attempt per workflow, validate recommendations strictly against `AgentToolRegistry` / `INTENT_ALLOWED_TOOLS` (rejecting unknown/destructive tools and falling back cleanly on timeout/unavailable/disabled), and never auto-authorize downstream Stage 3/4 checkpoints ([tests/test_stage5_adk.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_adk.py)).
  - **Phase 5.4 (`GO` — Human-in-the-Loop & Integrated Agent Testing):** Verified end-to-end HITL checkpoint separation (`adk_intent_interpretation`, `stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`), cross-owner isolation, single-use/non-reusable hashes, concurrent resume protection (`CONCURRENT_RESUME_CONFLICT`), `8`-tool & `120s` active execution limits (`900s` approval TTL), preserved partial outputs on rejection, and graceful degradation under PostgreSQL outages, Gemini HTTP `503`/timeouts, and invalid ADK outputs ([tests/test_stage5_agent_integration.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_agent_integration.py)). Fixed three defects discovered during auditing: full-package ADK instruction+tools pre-transmission SHA-256 verification, metadata-only checkpoints (removing `sanitized_preview` from persistent interrupt payloads), and daemon reaper purging expired abandoned workflows + timeout ADK worker-slot holds.
  - **Phase 5.5 (`GO` — FastAPI Integration & Stage 5 Closure):** Exposed seven Swagger-documented `/api/v1/agents/*` endpoints ([backend/routes/agents.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/agents.py), [backend/services/agent_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/agent_service.py)) supporting natural-language JSON, explicit intent, raw text, indexed `document_id`, and multipart PDF/image uploads under `Cache-Control: no-store`, pre-parser body caps, bounded `asyncio.to_thread` worker semaphores, shared localhost-dev sessions + `dev_owner_*` PostgreSQL scope (`rag_service.py` purge fix verified), session-expiry workflow invalidation, and FastAPI lifespan cleanup (`AGENT_ENABLED=false`, `ADK_ENABLED=false`, `RAG_ENABLED=false`, `GENAI_ENABLED=false`, `production_approved=false`; verified in [tests/test_stage5_agent_api.py](file:///c:/Users/DELL/Desktop/RAG%20Project/tests/test_stage5_agent_api.py) & `uvicorn` live E2E; see [docs/stage5_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage5_closure.md)).

## Running the Local Classification & PII API (Stage 1 + Stage 2)

Start the single-worker local server on `127.0.0.1:8000` (requires `models/active_model.json`, `models/v2/*`, `models/pii/full/best_model/*`, and Tesseract OCR with `eng`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs` (Swagger UI), `http://127.0.0.1:8000/redoc`, `http://127.0.0.1:8000/openapi.json`
- **Stage 1 Endpoints:**
  - `GET /api/v1/health` — Process liveness check
  - `GET /api/v1/ready` — Verifies V2 model SHA-256 integrity and Tesseract `eng` availability (HTTP `503` if unavailable)
  - `GET /api/v1/model/info` — Public classifier metadata, thresholds, supported formats, and limitations
  - `POST /api/v1/classify` — Single multipart upload (`PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`)
  - `POST /api/v1/classify/batch` — Multi-file upload (up to `5` files, `30 MiB` total)
  - `POST /api/v1/classify/text` — JSON raw text classification (`{"text": "..."}`)
- **Stage 2 PII & Unified Endpoints (`Cache-Control: no-store`, `production_approved=false`):**
  - `GET /api/v1/pii/ready` — Verifies DistilBERT + hybrid PII model integrity (`hybrid_default`, CPU 2 threads, 1-slot concurrency) and lists canonical categories + `AADHAAR`/`PAN`/`UPI_ID`
  - `POST /api/v1/pii/detect` — Scans JSON text and returns offset/category/confidence/review metadata without returning raw PII substrings
  - `POST /api/v1/pii/mask` — Masks JSON text via `entity_replacement`, `partial_masking`, or `complete_redaction` (supports `categories`, `include_indian_pii`, and `reviewed_spans`)
  - `POST /api/v1/documents/process` — Unified multipart upload: validates & extracts PDF/image text (`PyMuPDF`/`Tesseract`), classifies cleaned text via Stage 1 `v2` (`Unknown` still proceeds to PII scanning), and masks original extracted text via Stage 2
- **Stage 3 GenAI & Resumable Document Analysis Endpoints (`Cache-Control: no-store`, `GENAI_ENABLED=false` default, `production_approved=false`):**
  - `GET /api/v1/genai/ready` — Sanitized Stage 3 readiness (enabled flag, key configured bool without leaking secret, model, workflow readiness, tracing disabled, session caps)
  - `POST /api/v1/analysis/start` — Multipart upload -> bounded PDF/OCR extraction -> single-pass Stage 1 & Stage 2 -> drops raw text -> returns scoped `X-Workflow-Token` and pauses at Checkpoint A
  - `GET /api/v1/analysis/{workflow_id}` — Current workflow status, completed steps, pending actions & intermediate results (`X-Workflow-Token` required)
  - `GET /api/v1/analysis/{workflow_id}/review` — Inspect exact sanitized Checkpoint A or Checkpoint B payload, SHA-256 & warnings before authorization
  - `POST /api/v1/analysis/{workflow_id}/authorize` — Server-side authorization against exact `expected_payload_sha256` (supports `additional_redactions` forcing fresh `/review`, or rejection preserving partial results)
  - `POST /api/v1/analysis/{workflow_id}/confirm-classification` — Confirm semantic suggestion or supply explicit manual category before extraction & validation
  - `DELETE /api/v1/analysis/{workflow_id}` — Purge transient session memory cleanly (`external_transmission_recallable=false`)
- **Stage 4 RAG Document Search & Grounded Q&A Endpoints (`Cache-Control: no-store`, `RAG_ENABLED=false` & `GENAI_ENABLED=false` defaults, `production_approved=false`):**
  - `GET /api/v1/rag/ready` — Sanitized RAG, MiniLM (`all-MiniLM-L6-v2` 384-D), and PostgreSQL/pgvector readiness without exposing DSNs
  - `POST /api/v1/rag/session` — Create protected ephemeral local-dev session returning `session_id`, server-generated `owner_id`, and single-disclosure `X-RAG-Session-Token`
  - `POST /api/v1/rag/documents` — Bounded PDF/image upload -> PyMuPDF/OCR -> Stage 1 classification -> Stage 2 `hybrid_document_aware` masking -> chunking -> MiniLM 384-D pgvector indexing (`X-RAG-Session-ID` & `X-RAG-Session-Token`)
  - `GET /api/v1/rag/documents` & `GET /api/v1/rag/documents/{document_id}` — List or inspect masked documents in the authorized session owner scope
  - `DELETE /api/v1/rag/documents/{document_id}` — Delete document + cascaded chunks/embeddings (`ON DELETE CASCADE`) and invalidate affected pending Q&A preparations
  - `POST /api/v1/rag/search` — Local owner-scoped exact pgvector cosine similarity search (`<=>`, no LLM call)
  - `POST /api/v1/rag/qa/prepare` — Retrieve evidence, mask question/context, strip identifying filenames, return `preparation_id` and `payload_sha256`
  - `POST /api/v1/rag/qa/{preparation_id}/authorize` — Single-use concurrency-safe SHA-256 verification -> grounded Gemini Q&A (skips Gemini cleanly on insufficient evidence) & citation verification
  - `DELETE /api/v1/rag/qa/{preparation_id}` — Cancel pending question preparation cleanly (`docs/stage4_closure.md` details Swagger usage & session policy)
- **Stage 5 Agentic Workflow Endpoints (`Cache-Control: no-store`, `AGENT_ENABLED=false` & `ADK_ENABLED=false` defaults, `production_approved=false`):**
  - `GET /api/v1/agents/ready` — Sanitized LangGraph, Google ADK, Stage 1–4 dependency, and active budget/session readiness
  - `POST /api/v1/agents/session` — Create protected localhost-dev session returning `session_id`, shared `dev_owner_*`, and single-disclosure `X-Agent-Session-Token`
  - `POST /api/v1/agents/workflows` — Start bounded workflow from JSON (natural language, explicit intent, text, `document_id`) or multipart PDF/image upload
  - `GET /api/v1/agents/workflows/{workflow_id}` — Retrieve session-scoped workflow status and operation-relevant outputs (`response_model_exclude_none=True`)
  - `GET /api/v1/agents/workflows/{workflow_id}/review` — Inspect exact sanitized outbound payload, `payload_sha256`, `checkpoint_id`, and privacy warnings before external transmission
  - `POST /api/v1/agents/workflows/{workflow_id}/resume` — Verify SHA-256, apply `additional_redactions` (requiring fresh `/review` if payload changes), approve/reject, or apply `manual_category_override`
  - `DELETE /api/v1/agents/workflows/{workflow_id}` — Cancel workflow and immediately purge checkpoints, Stage 3 sub-sessions, and transient artifacts (`docs/stage5_closure.md`)

**Fictional PII Detection, Masking & Document Processing Examples:**

```powershell
# 1. Text-based PII detection (metadata only, no raw entities returned)
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/pii/detect `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"Applicant: Riya Sharma\nEmail: riya.sharma@example.com\nPAN: ABCPK1234F\"}"

# 2. Text masking (entity_replacement | partial_masking | complete_redaction)
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/pii/mask `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"Applicant: Riya Sharma\nEmail: riya.sharma@example.com\nPAN: ABCPK1234F\",\"mode\":\"partial_masking\"}"

# 3. Unified PDF / image classification + PII masking
curl.exe -s -F "file=@sample_invoice.pdf" -F "mode=entity_replacement" `
  http://127.0.0.1:8000/api/v1/documents/process
```

**Interpreting Metadata & Limitations:**
- **`classification`:** Shows Stage 1 predicted class (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`, or `Unknown`), familiarity/confidence metrics, and `manual_review_recommended`.
- **`entities` / `entities_metadata`:** Reports `label`, optional Indian `subtype` (`AADHAAR`, `PAN`, `UPI_ID`), original `[start, end)` (and `[masked_start, masked_end)` when masking), `detection_method`, and uncalibrated `confidence` (`confidence_is_calibrated: false`).
- **`review_required`:** `true` when low-confidence spans appear, `use_neural_fallback=true`, or `partial_masking` is used; `review_required: false` does **not** guarantee zero remaining sensitive entities. Text-level redaction does **not** permanently redact binary PDFs or images, and `partial_masking` is **not** anonymization.

**Example Request & Illustrative Response (`POST /api/v1/classify`):**

```powershell
curl.exe -s -F "file=@sample_letter.pdf" http://127.0.0.1:8000/api/v1/classify
```

```json
{
  "request_id": "example-uuid",
  "status": "success",
  "filename": "sample_letter.pdf",
  "predicted_label": "Letter",
  "candidate_known_class": "Letter",
  "confidence": 1.0,
  "probability_margin": 1.0,
  "document_familiarity": {"centroid_similarity": 0.74, "max_train_similarity": 0.83},
  "accepted": true,
  "rejection_reasons": [],
  "manual_review_recommended": false,
  "review_status": "Classification suggested",
  "model_version": "v2",
  "extraction_method": "native_pdf",
  "page_count": 1,
  "processing_time_ms": 52.6,
  "confidence_disclaimer": "Model confidence is an estimated baseline score, not a guarantee of correctness, document authenticity, or supported-category membership."
}
```
*(Illustrative documentation example matching actual runtime schema; all live responses come from the verified V2 model and return `400`/`413`/`415`/`422`/`429`/`503`/`504` structured `ErrorResponse` JSON on invalid/over-limit/unavailable requests.)*
