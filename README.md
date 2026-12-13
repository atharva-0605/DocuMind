# DocuMind — Intelligent Document Management & Privacy Protection

> **Project Scope:** DocuMind is a non-commercial academic and AI/ML engineering portfolio project (`production_approved = false`). Local classification, OCR, PII detection, text masking, permanent PDF/image redaction, deterministic validation, and vector search execute completely offline; optional external Gemini and Google ADK capabilities default to disabled (`false`) and require explicit human SHA-256 authorization before outbound transmission.

---

## Project Overview

Organizations, researchers, and everyday users routinely process mixed documents—invoices, receipts, resumes, letters, and forms—that contain sensitive personal and financial identifiers. Handling these documents manually is slow and error-prone, while sending unredacted documents directly to external LLMs introduces privacy exposure, ungrounded outputs, and opaque decision-making.

**DocuMind** solves this end-to-end in a modular, CPU-friendly, privacy-first full-stack platform:

- **Who It Is For:** Operations/finance analysts screening invoices and receipts, HR/administrative reviewers redacting resumes and forms, researchers indexing private document collections for grounded Q&A, and engineering teams evaluating a transparent multi-stage AI system.
- **Practical Value:** Combines calibrated classical ML, fine-tuned deep learning, adaptive OCR, irreversible PDF/image redaction, deterministic arithmetic/date validation, local vector search, and bounded agentic orchestration behind persistent user authentication and human-in-the-loop (HITL) cryptographic approval gates.

---

## Key Features

- **Automatic Document Classification:** Classifies uploaded `PDF`, `PNG`, `JPG`, `JPEG`, `TIFF` files (single or up to 5-file batch) and raw text into `Invoice`, `Receipt`, `Resume`, `Letter`, or `Form`, while rejecting out-of-distribution or structurally conflicted inputs as `Unknown`.
- **Adaptive OCR & Document Preprocessing:** Preserves native digital PDF text extraction with PyMuPDF reading-order repair (`±4.5 pt` baseline clustering and column-gutter splitting) while applying CPU-lightweight image quality checks and at most 1 bounded preprocessing retry (`upscale`, `deskew`, `denoise`, `illumination_normalize`, `contrast_stretch`, `sharpen`) on degraded scans.
- **PII Detection & Privacy Masking:** Runs fine-tuned DistilBERT + hybrid/contextual rules locally across 9 canonical categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) and Indian PII extensions (`AADHAAR` Verhoeff, `PAN`, `UPI_ID`), supporting metadata-only `/detect` and three masking modes (`entity_replacement`, `partial_masking`, `complete_redaction`).
- **Permanent PDF & Image Redaction:** Scrubs digital PDF text glyphs, overlapping image pixels, line art, annotations, links, Info metadata, XMP streams, and embedded attachments via PyMuPDF—or burns opaque black rectangles into sanitized raster PDFs/PNGs/TIFFs—followed by an automated fail-closed verification check before download.
- **Interactive Mouse-Based Redaction:** Custom Streamlit Component v2 canvas (`redaction_canvas`) supporting pointer-capture dragging in any direction over page previews, live `ResizeObserver` coordinate mapping, duplicate-box rejection (`409`), and single-click manual region controls.
- **Generative AI Document Analysis:** Resumable Stage 3 workflow executing local Stage 1 & 2 once, applying secondary reference sanitization (`[DOCUMENT_REF]`, `[PAYMENT_REF]`, `[ACCOUNT_REF]`), and pausing at explicit human review checkpoints before calling `gemini-3.5-flash-lite`.
- **Structured Information Extraction:** Category-specific Pydantic extraction schemas (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`) with `Decimal` monetary precision, masked placeholder preservation, and verbatim evidence verification.
- **Deterministic Document Validation:** Independent Python `Decimal` verification of line-item arithmetic, currency-aware rounding tolerances, payment balances, chronological resume/letter dates, required form fields, and field-level evidence alignment—never overridden by LLM summaries.
- **Document Summarization:** Privacy-gated Checkpoint B summarization over combined sanitized text, extracted fields, and deterministic validation findings (`is_deterministic_validation_overridden = false`).
- **Semantic Document Search:** Page-boundary-preserving chunking (`RecursiveCharacterTextSplitter`), offline 384-D `all-MiniLM-L6-v2` embeddings, and owner-scoped exact cosine similarity search (`<=>`) in PostgreSQL + `pgvector`.
- **RAG-Based Question Answering with Citations:** Two-step `prepare -> authorize` Q&A workflow with PII-masked queries, filename omission, `<RETRIEVED_CONTEXT_UNTRUSTED>` prompt-injection escaping, deterministic `chunk_id`/`document_id`/quote citation verification, and automatic downgrade of fabricated citations to `insufficient_evidence`.
- **Agentic Document Automation:** 9-node compiled LangGraph `StateGraph` coordinating 9 non-destructive Stage 1–4 tools (`AgentToolRegistry`) with metadata-only `InMemorySaver` checkpoints and a bounded, recommend-only Google ADK intent layer (`max_adk_attempts = 1`).
- **Human-in-the-Loop Authorization:** Server-side constant-time (`hmac.compare_digest`) verification against single-use SHA-256 payload digests across all external gates (`stage3_checkpoint_a`, `stage3_classification_confirmation`, `stage3_checkpoint_b`, `stage4_rag_qa`, `adk_intent_interpretation`).
- **Authentication & Persistent Document Management:** Versioned PostgreSQL migrations (`users`, `auth_sessions`, `document_history`), Argon2id password hashing, sliding-window login rate limiting, SHA-256 Bearer tokens, and owner-isolated document libraries.

---

## Technology Stack

| Category | Verified Technologies |
|---|---|
| **Classical Machine Learning** | `scikit-learn==1.9.1` (TF-IDF, Logistic Regression with temperature scaling, LinearSVC, cosine similarity), `numpy==2.5.5`, `pandas==3.1.2`, `joblib==1.6.0`, `ml/structural.py` |
| **Deep Learning** | `torch==2.15.0+cpu`, `transformers==5.26.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, fine-tuned `distilbert/distilbert-base-cased` (`65.2M` params, partial-label BIO loss) |
| **Generative AI** | `langchain==1.5.2`, `langchain-google-genai==4.5.4`, `google-genai`, `gemini-3.5-flash-lite` (opt-in, deadline-aware retry/backoff & deterministic `Decimal` validator) |
| **Retrieval-Augmented Generation** | `langchain-text-splitters==1.2.0`, `sentence-transformers==6.3.0` (`all-MiniLM-L6-v2`, 384-D offline snapshot), `pgvector==0.5.1` (`<=>` exact cosine search) |
| **Agentic AI** | `langgraph==1.2.25` (9-node `StateGraph`, `InMemorySaver`, `interrupt`/`Command`), `google-adk==2.16.0` (recommend-only `LlmAgent`, ephemeral `InMemorySessionService`, `OTEL_SDK_DISABLED=true`) |
| **Backend Engineering** | `fastapi==0.165.2`, `uvicorn==0.55.0` (single-worker), `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `python-multipart==0.0.34`, `pymupdf==2.2`, `pytesseract==0.3.13`, `Pillow==13.0.0`, Tesseract OCR |
| **Frontend Development** | `streamlit==1.68.0` (including Custom Components v2 canvas), `plotly==7.2.0`, `httpx==0.29.0`, custom CSS design tokens |
| **Database & Vector Storage** | PostgreSQL `16.16` + `pgvector 0.8.6`, `psycopg[binary]==3.3.9` |
| **Security & Privacy** | `argon2-cffi==25.1.0` (Argon2id), SHA-256 session & payload authorization digests, `Cache-Control: no-store`, ASGI pre-parser byte limits, PyMuPDF permanent scrubbing & automated post-redaction verifier |

---

## Six-Stage Development Journey

1. **Stage 1 — Classical Machine Learning:** Built a reproducible document acquisition and group-aware splitting pipeline (`1,402` V2 + `825` V3 documents), trained TF-IDF + Logistic Regression (`v2`, active default) and FeatureUnion + LinearSVC (`v3`, preserved experimental candidate) with temperature/sigmoid calibration and `Unknown` rejection, and hardened a single-worker FastAPI server with pre-multipart ASGI byte caps and cancellable Tesseract `subprocess.Popen` workers.
2. **Stage 2 — Deep Learning:** Curated `29,621` eligible synthetic English/Indian PII documents across four partitioned corpora, implemented sliding-window tokenization with 19-bit partial-label supervision masks, fine-tuned `distilbert-base-cased` on Colab T4 (`92.59%` validation micro-F1), evaluated `hybrid_default` across all `6,214` frozen test documents (`81.25%` combined micro-F1), added text masking (`entity_replacement`, `partial_masking`, `complete_redaction`), and delivered layout-aware reading-order extraction + `hybrid_document_aware` contextual rules.
3. **Stage 3 — Generative AI & Document Validation:** Integrated opt-in Gemini (`gemini-3.5-flash-lite`) via LangChain behind two-layer PII + reference sanitization and mandatory Checkpoint A/B SHA-256 gates, built 5 category-specific Pydantic extraction schemas, added deterministic Python `Decimal` arithmetic/date/evidence validation, and exposed resumable `/api/v1/analysis/*` workflow endpoints.
4. **Stage 4 — RAG & Vector Database:** Added page-preserving recursive chunking, offline 384-D `all-MiniLM-L6-v2` CPU embeddings, PostgreSQL 16 + `pgvector` schema persistence (`documents`, `document_chunks`), owner-scoped exact cosine search, `<RETRIEVED_CONTEXT_UNTRUSTED>` injection escaping, two-step Q&A authorization, and deterministic citation verification.
5. **Stage 5 — Agentic AI (LangGraph & Google ADK):** Built a central `AgentToolRegistry` wrapping 9 non-destructive Stage 1–4 tools, a 9-node LangGraph `StateGraph` with metadata-only checkpoints and transient RAM artifact storage, and a bounded recommend-only Google ADK intent interpreter (`max_adk_attempts=1`) exposed via `/api/v1/agents/*`.
6. **Stage 6 — Production Engineering:** Built the 9-page light-theme Streamlit UI (`frontend/`), added PostgreSQL migrations (`users`, `auth_sessions`, `document_history`) with Argon2id authentication and cross-user isolation (`ALLOW_LEGACY_DEV_SESSIONS=false`), resolved manual E2E workflow defects, added structural classification conflict guards + adaptive OCR quality retry, implemented permanent PDF/image redaction with an interactive mouse-based CCv2 canvas, and hardened external AI retry/timeout/fallback handling.

---

## Application Screenshots

All screenshots below show the final **DocuMind** interface using fictional inputs only, with zero credentials, API keys, or real personal information.

### Sign In & Registration
![DocuMind Sign In & Register](docs/assets/screenshots/01_login_register.png)

### Authenticated Workspace Dashboard
![DocuMind Dashboard](docs/assets/screenshots/02_dashboard.png)

### Document Classification (Stage 1 V2 + Structural Checks)
![DocuMind Document Classification](docs/assets/screenshots/03_document_classification.png)

### Privacy Protection & Redaction Workspace
![DocuMind Privacy Protection](docs/assets/screenshots/04_privacy_protection.png)

---

## System Architecture

![DocuMind System Architecture](docs/assets/architecture/system_architecture.png)

> **Interactive Architecture:** Open [architecture.html](architecture.html) directly in a web browser for interactive zoom, Light/Dark themes, Semantic Lens filtering, component inspection, and full vector/PNG export.
>
> **Connection Legend:** **Solid lines** represent Web UI interaction, direct REST dispatch to independent Stage 1–5 services, `pgvector` storage, and local model loading. **Rose dashed lines** represent security boundaries and independent per-operation SHA-256 human-approval checkpoints before external Gemini calls. **Purple dashed lines** represent LangGraph tool orchestration (`Stage 5 -> Stages 1–4`) and transient in-memory workflow/session state.

DocuMind follows a strict three-tier separation designed for privacy isolation and CPU efficiency:

- **Frontend (`frontend/`)** handles presentation, authentication state, interactive canvas drawing, and HITL approval UI. It communicates exclusively with FastAPI via `DocuSafeAPIClient` (`httpx`) and contains zero ML, OCR, database, or LLM dependencies.
- **Backend (`backend/`) & ML Engine (`ml/`)** run inside a single-worker FastAPI process (`--workers 1`) protected by `RequestContextAndBodyLimitMiddleware`, `Cache-Control: no-store` headers, and bounded `asyncio.Semaphore` pools (`ocr=1`, `pii=1`, `genai=2`, `rag=2`, `agent=2`) with worker-exit cleanup reapers. Local Stage 1 (`v2` Logistic Regression + TF-IDF), Stage 2 (`DistilBERT` + `hybrid_document_aware`), Stage 4 (`all-MiniLM-L6-v2`), and permanent PDF/image redaction run entirely in-process without external network calls.
- **Persistence & Optional External AI:** PostgreSQL `16.16` + `pgvector 0.8.6` persists user accounts, hashed Bearer sessions, preferences, sanitized `document_history`, masked `documents`, and 384-D `document_chunks` (never raw uploaded files). Optional Stage 3–5 external calls to `gemini-3.5-flash-lite` remain disabled by default and execute only after explicit, independent server-side SHA-256 approval per operation.

For detailed component workflows, see [docs/architecture.md](docs/architecture.md).

---

## Project Structure

```text
.
├── .streamlit/                 # Root Streamlit theme & 10 MiB upload configuration
├── backend/                    # FastAPI app, ASGI body-limit middleware, schemas & services
│   ├── routes/                 # /auth, /health, /ready, /model, /classify, /pii, /documents, /analysis, /rag, /agents
│   ├── services/               # Auth, classification, document/OCR, PII, redaction, GenAI, RAG, agent services
│   ├── utils/                  # File signature/size validation & typed API exceptions
│   ├── config.py               # Environment-driven Pydantic settings & operational caps
│   ├── dependencies.py         # Bearer auth, semaphores & service dependency injection
│   ├── main.py                 # FastAPI lifespan, middleware, CORS & error handlers
│   └── schemas.py              # Request/response Pydantic contracts
├── data/                       # Placeholder directories (.gitkeep); raw/processed datasets excluded from Git
├── docs/                       # Consolidated technical docs, historical closure reports & visuals
│   ├── assets/
│   │   ├── architecture/       # Static high-res architecture preview (system_architecture.png)
│   │   └── screenshots/        # Verified DocuMind UI screenshots (fictional data only)
│   ├── api_reference.md
│   ├── architecture.md
│   ├── final_test_report.md
│   ├── model_evaluation.md
│   ├── project_overview.md
│   ├── security_privacy.md
│   ├── setup_guide.md
│   └── user_guide.md
├── frontend/                   # Modular Streamlit UI (zero ML/DB/LLM imports)
│   ├── assets/                 # CSS design tokens, gradients, SVG logo & animations
│   ├── components/             # Layout shell, cards, charts, workflows & CCv2 redaction_canvas
│   ├── services/               # Authenticated httpx API client
│   ├── utils/                  # Session state, XSS-safe formatting & action helpers
│   ├── views/                  # 9 application views (auth, dashboard, classification, privacy, analysis, library, chatbot, agent, settings)
│   ├── app.py                  # Streamlit entrypoint & authenticated route guard
│   └── config.py               # DocuMind branding tokens, limits & page registry
├── ml/                         # ML, DL, OCR, GenAI, RAG & Agentic modules
│   ├── agents/                 # LangGraph StateGraph, AgentToolRegistry, transient store & bounded Google ADK
│   ├── genai/                  # Gemini client, privacy sanitization, extraction schemas, Decimal validator & workflow
│   ├── pii/                    # DistilBERT training/import, hybrid/contextual rules, masking & permanent redaction
│   ├── rag/                    # Chunking, MiniLM embeddings, PostgreSQL/pgvector schema, retrieval & citation QA
│   ├── ocr_quality.py          # CPU image quality assessment, bounded OCR retry & TSV coordinate mapping
│   ├── rejection.py            # Calibrated open-set rejection & structural conflict integration
│   ├── structural.py           # Correspondence / CV / Form structural evidence checks
│   └── ...                     # Stage 1 dataset, preprocessing, calibration, training & evaluation scripts
├── models/                     # Model manifests & evaluation plots (.joblib/.safetensors excluded from Git)
├── notebooks/                  # Colab GPU training notebook (DocuSafe_PII_Training.ipynb)
├── tests/                      # 43 pytest suites (205 test functions across Stages 1–6)
├── .env.example                # Safe environment variable template
├── .gitignore                  # Excludes .env, model weights, datasets, caches & raw media
├── architecture.html           # Interactive standalone system architecture diagram (Archify)
├── DATASETS.md                 # Dataset provenance, splits, exclusions & license audit
├── requirements.txt            # Pinned CPU-first runtime dependencies
├── requirements-stage2-gpu.txt # Colab/CUDA training dependencies
└── task.md                     # Six-stage development roadmap & completion status
```

---

## Installation and Configuration

Full cross-platform setup instructions (including Tesseract OCR, PostgreSQL + `pgvector`, and model artifact setup) are documented in [docs/setup_guide.md](docs/setup_guide.md).

**Quickstart Summary (Python 3.12):**

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate

# 2. Install pinned CPU dependencies & verify compatibility
pip install -r requirements.txt
pip check

# 3. Configure local environment variables
cp .env.example .env
# Edit .env: set RAG_DATABASE_URL (PostgreSQL + pgvector) and optionally GOOGLE_API_KEY

# 4. Initialize PostgreSQL v1 + v2 schema
python -m ml.rag.database
```

---

## Application Usage

Start the single-worker FastAPI backend and Streamlit UI in separate terminals:

```bash
# Terminal 1 — FastAPI backend (enable optional flags per process when using RAG/Agent/GenAI)
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — Streamlit frontend
streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```

- **Web Application:** `http://127.0.0.1:8501`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

See [docs/user_guide.md](docs/user_guide.md) for a walkthrough of all nine UI views and [docs/api_reference.md](docs/api_reference.md) for endpoint contracts.

---

## Model Performance Summary

| Pipeline Component | Evaluation Dataset / Scope | Key Measured Result | Notes |
|---|---|---|---|
| **Stage 1 Active Classifier (`v2` + structural checks)** | Fresh Held-Out (`n=262`, unseen sources) | `51.15%` open-set E2E, **`52.83%` accepted acc.** (`+6.16 pp` from structural checks; `0/21` `Letter->Form` wrong accepts) | Conservative `v2` kept active over `v3` (`90.84%` fresh, `50.00%` historical degraded `drew-ipp` synthetic FAIL Gate #8) |
| **Stage 1 Active Classifier (`v2` + structural checks)** | Historical Benchmark (`n=373`, incl. `7` ResumeBench) | `80.70%` open-set E2E, `85.08%` accepted acc., `89.22%` genuine E2E, `100%` ResumeBench (`7/7`) | Zero historical regressions from Phase 6.5.3.1 structural checks |
| **Stage 2 DistilBERT PII (Neural Validation)** | Synthetic Validation (`3,464` docs, `11,909` entities) | `92.59%` exact micro-F1, `90.98%` macro-F1, `95.35%` partial F1 (`6.89%` reliable neg FPR) | Fine-tuned on `19,943` Nemotron + Gretel docs; Colab T4 FP32 |
| **Stage 2 Frozen Hybrid (`hybrid_default`)** | Frozen Independent Test (`6,214` docs, `21,873` entities) | **`81.25%` combined micro-F1** (`93.35%` in-domain, `80.85%` template-heldout, `59.21%` source-heldout, `100%` `UPI_ID`) | API default `hybrid_document_aware` adds layout/contextual rules verified on real/fictional receipts |
| **Phase 6.5.3.1 Adaptive OCR Retry** | Synthetic Ground-Truth Degraded PNGs | CER `0.216->0.000` (dark uneven), `0.527->0.000` (skewed `4.5°`), `0.143->0.000` (salt-pepper noise) | `0` retries on clean scans; max `1` retry on degraded scans |

Detailed breakdowns, partition definitions, and limitations are documented in [docs/model_evaluation.md](docs/model_evaluation.md).

---

## Security and Privacy

- **Authentication:** Argon2id password hashing, SHA-256 session token digests, sliding-window login rate limiting (`429`), and password-change revocation of all sessions.
- **Owner Isolation:** `ALLOW_LEGACY_DEV_SESSIONS=false` default; every Stage 3–6 document, redaction session, and workflow is bound to authenticated `user_id` (`403`/`404` cross-user isolation).
- **Permanent Redaction Verification:** Digital PDF scrubbing and raster pixel blackout run locally and pass an automated fail-closed verifier (`422` on residual exposure; auto-escalates affected PDF pages to raster sanitization).
- **Cryptographic HITL Gates:** Every external Gemini/ADK step requires explicit SHA-256 verification against the exact reviewed sanitized payload; single-use locks (`409`) block stale approvals or cross-checkpoint reuse.
- **Honest Non-Claims:** `production_approved = false`. Automated PII detection does not guarantee 100% anonymization, and selected-region redaction verification does not guarantee zero undetected PII outside approved boxes.

See [docs/security_privacy.md](docs/security_privacy.md) for the full security and privacy posture.

---

## Testing and Reliability

- **Comprehensive Test Suite:** `43` test files (`205` test functions) across Stages 1–6 covering model checksums, preprocessing, PII alignment/masking/redaction, GenAI validation/workflows, PostgreSQL/pgvector RAG, LangGraph/ADK HITL & security, API hardening, auth isolation, AI reliability, and Streamlit `AppTest`.
- **Phase 6.6 Lightweight Smoke Verification (Latest Build):**
  - `pip check`: `No broken requirements found.`
  - Focused smoke suite (`test_stage6_frontend.py`, `test_stage6_auth.py`, `test_api.py`, `test_stage2_pii_api.py`): **`21 passed` (`171.41s`)**.
  - Live PostgreSQL `16.16` + `pgvector 0.8.6` (`v1`+`v2` migrations), FastAPI readiness (`7/7` endpoints `HTTP 200`), live classification & PII masking, and full-page Chromium (`1440x900`) verification across all 9 Streamlit pages completed with zero errors.

See [docs/final_test_report.md](docs/final_test_report.md) for stage-wise and Phase 6.6 verification details.

---

## Known Limitations

- **Domain Shift & Dataset Gaps:** Stage 1 `v2` degrades on unseen modern distributions (`13.33%` fresh `Letter`, `32.50%` fresh `Invoice`, `42.37%` fresh `Unknown` rejection), and public training data lacks genuine commercial invoices and broad genuine resumes.
- **Synthetic PII Training Boundary:** Stage 2 DistilBERT was trained on synthetic English corpora; recall drops under noisy real-world scans, Hinglish text, and non-Verhoeff/un-cued Indian IDs.
- **Transient Workflow Storage:** Stage 3 analysis workflows, Stage 5 LangGraph `InMemorySaver` checkpoints, and Stage 6 redaction sessions reside in single-worker process memory and do not persist across server restarts.
- **External API Dependency:** Optional Gemini features depend on upstream quota/availability (gracefully degrading to local `partial_success`/`unavailable` states).

---

## Project Documentation Links

| Document | Description |
|---|---|
| [docs/project_overview.md](docs/project_overview.md) | Problem statement, objectives, target users, and six-stage overview |
| [docs/architecture.md](docs/architecture.md) | Detailed textual architecture across frontend, backend, ML/DL, GenAI, RAG, and Agents |
| [docs/setup_guide.md](docs/setup_guide.md) | Reproducible local setup, Tesseract, PostgreSQL/pgvector, and model artifacts |
| [docs/user_guide.md](docs/user_guide.md) | Page-by-page usage instructions and privacy precautions for all 9 UI views |
| [docs/api_reference.md](docs/api_reference.md) | Complete FastAPI endpoint reference, auth requirements, limits, and error codes |
| [docs/model_evaluation.md](docs/model_evaluation.md) | Consolidated Stage 1–6 model metrics, OCR benchmarks, and latency measurements |
| [docs/security_privacy.md](docs/security_privacy.md) | Authentication, isolation, redaction verification, HITL SHA-256 gates & residual risks |
| [docs/final_test_report.md](docs/final_test_report.md) | Historical stage test summaries and Phase 6.6 final smoke-test results |
| [DATASETS.md](DATASETS.md) | Complete dataset provenance, split isolation, exclusions, and licensing audit |

---

## Author Information

- **Author:** `atharva-0605`
- **Project Type:** Non-commercial academic and AI/ML engineering portfolio project.

---

## Licensing and Acknowledgments

- **Original Project Source Code:** Authored as part of the DocuMind portfolio project. *(No repository-wide open-source `LICENSE` file has been selected yet; license choice is deferred to the repository owner before public distribution.)*
- **Third-Party Libraries:** Built with open-source Python packages listed in [requirements.txt](requirements.txt) (FastAPI, Streamlit, scikit-learn, PyTorch, Hugging Face Transformers, SentenceTransformers, LangChain, LangGraph, Google ADK, PyMuPDF, Tesseract/pytesseract, psycopg, pgvector, argon2-cffi, Plotly).
- **Pretrained & Fine-Tuned Models:**
  - `distilbert/distilbert-base-cased` (Apache-2.0) fine-tuned on authorized synthetic PII corpora (`models/pii/ATTRIBUTION_AND_LICENSES.txt`); fine-tuned weights are excluded from Git and subject to upstream dataset/model terms.
  - `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, Hugging Face rev `1110a243...`), loaded offline from local cache.
  - Google `gemini-3.5-flash-lite` accessed optionally via user-supplied API credentials under Google API terms.
- **Datasets & Attribution:** Training and evaluation datasets (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CDLA-Permissive-1.0`, and `17 U.S.C. § 105` public domain sources) are documented with full attribution and redistribution restrictions in [DATASETS.md](DATASETS.md). Raw/processed datasets and trained binary weights are excluded from Git.

---

