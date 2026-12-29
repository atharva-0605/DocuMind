# DocuMind

Privacy-first document classification, PII redaction, grounded Q&A, and user-approved AI workflows.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI 0.165](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

**[Live Demo](https://documind-suite.streamlit.app/)** *(Streamlit Community Cloud free tier — inactive apps may sleep and wake on visit.)*

## Overview

Mixed document archives (invoices, receipts, resumes, letters, and forms) create three practical problems: out-of-distribution misclassifications, personal data exposure when calling external LLMs, and unverified AI-generated totals or citations.

**DocuMind** is an academic AI/ML portfolio project built around a decoupled FastAPI backend, Streamlit UI, and PostgreSQL + `pgvector` store. OCR, classification, PII detection, text masking, permanent PDF/image redaction, deterministic validation, and local vector search run locally on CPU. Optional Gemini and Google ADK features stay disabled by default and pause for explicit user approval of the sanitized SHA-256 payload before leaving the backend.

## Key Features

- **Document Classification:** Classifies PDF, PNG, JPG/JPEG, TIFF, and raw text (`max 10 MiB`/file, `5` files / `30 MiB` batch, `20` pages) into `Invoice`, `Receipt`, `Resume`, `Letter`, or `Form`, rejecting uncertain or unseen inputs as `Unknown` via TF-IDF + Logistic Regression, similarity thresholds, structural conflict checks, and single-retry Tesseract OCR.
- **PII Detection & Redaction:** Detects 9 canonical categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) plus Indian IDs (`AADHAAR`, `PAN`, `UPI_ID`) using fine-tuned DistilBERT + rule validators. Offers 3 text masking modes, an interactive mouse-drawn redaction canvas, PyMuPDF/raster black-box scrubbing, metadata/XMP/attachment stripping, and fail-closed selected-region verification.
- **Structured Analysis & Validation:** Extracts category-specific fields via opt-in Gemini after PII/reference sanitization, then runs Python `Decimal` arithmetic, date-order, and verbatim evidence checks.
- **Vector Library & Cited Q&A:** Indexes only masked page chunks with offline 384-D `all-MiniLM-L6-v2` embeddings in PostgreSQL + `pgvector` per authenticated user, verifying citations against retrieved chunks.
- **Agent Workflows & Security:** Coordinates 9 non-destructive tools with LangGraph and optional Google ADK intent routing behind per-checkpoint user approval. Uses Argon2id password hashing, SHA-256 session digests, login rate limiting, `Cache-Control: no-store`, and temporary upload cleanup.

## Screenshots

| Sign In & Register | Dashboard |
| :---: | :---: |
| ![DocuMind sign in and registration screen](docs/assets/screenshots/01_login_register.png) | ![DocuMind dashboard](docs/assets/screenshots/02_dashboard.png) |

| Document Classification | Privacy Protection & Redaction |
| :---: | :---: |
| ![DocuMind document classification view](docs/assets/screenshots/03_document_classification.png) | ![DocuMind privacy protection and redaction view](docs/assets/screenshots/04_privacy_protection.png) |

## Architecture

![DocuMind system architecture diagram](docs/assets/architecture/system_architecture.png)

Interactive diagram: [docs/architecture.html](docs/architecture.html)

## Tech Stack

- **ML & OCR:** scikit-learn, PyMuPDF, Tesseract OCR, Pillow, SciPy
- **Deep Learning:** PyTorch (CPU), Hugging Face Transformers & Tokenizers (`distilbert-base-cased`), Safetensors
- **GenAI & RAG:** LangChain, Google Gemini (`gemini-3.5-flash-lite`, opt-in), SentenceTransformers (`all-MiniLM-L6-v2`), PostgreSQL 16 + `pgvector`
- **Agents:** LangGraph, Google ADK (opt-in)
- **Web & Security:** FastAPI, Uvicorn, Pydantic v2, Streamlit, Plotly, Argon2id (`argon2-cffi`), `psycopg`

## Evaluation Highlights

Historical benchmarks measured on frozen datasets (not re-run during cleanup). Full metrics, OCR results, and test status are in [docs/model_evaluation.md](docs/model_evaluation.md).

| Task & Split | Model | Result | Notes |
|---|---|---|---|
| Classification — Historical (`n=373`) | `v2` Logistic Regression (**active**) | **80.70%** open-set | `58.82%` `Unknown` rejection |
| Classification — Fresh (`n=262`) | `v2` Logistic Regression (**active**) | **51.15%** E2E (`52.83%` accepted w/ checks) | Removed `21/21` `Letter → Form` errors |
| Classification — Fresh (`n=262`) | `v3` LinearSVC (**experimental, inactive**) | **90.84%** open-set | Not promoted: `-36.02 pp` on degraded synthetic invoices |
| PII — Validation (`3,464` synthetic) | DistilBERT FP32 (vs. regex `41.09%`) | **92.59%** micro-F1 | `90.98%` macro-F1, `95.35%` partial F1 |
| PII — Test (`6,214` synthetic) | `hybrid_default` | **81.25%** micro-F1 | In-domain `93.35%`, template `80.85%`, `OpenPII-1M` `59.21%`, Indian `34.35%` |
| OCR Retry (synthetic PNGs) | Single-retry preprocessing | CER `0.216–0.527 → 0.000` | On darkened, skewed, and noisy fixtures |

The test suite contains `49` pytest files (`250` functions). Recent cleanup runs passed all selected non-DB suites; PostgreSQL-dependent tests could not run locally because no PostgreSQL service was active on `127.0.0.1:5432`.

## Local Setup

**Prerequisites:** Python `3.12`, PostgreSQL `16+` with `pgvector`, and Tesseract OCR (`eng`).

### 1. Clone & Install

```bash
git clone https://github.com/atharva-0605/DocuMind.git
cd DocuMind
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

*CPU-only PyTorch (`torch==2.15.0+cpu`) is pinned in `requirements.txt`. Colab GPU training deps are in `requirements-training.txt`.*

### 2. Install Tesseract OCR (`eng`)

- **Windows:** `winget install UB-Mannheim.TesseractOCR` (or set `TESSERACT_CMD` in `.env`).
- **Ubuntu/Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng`
- **macOS:** `brew install tesseract`

### 3. Configure PostgreSQL & `pgvector`

Create a local database and enable `vector`, update `RAG_DATABASE_URL` in `.env`, then initialize the schema:

```sql
CREATE USER docusafe WITH PASSWORD 'YOUR_LOCAL_PASSWORD';
CREATE DATABASE docusafe_rag OWNER docusafe;
\c docusafe_rag
CREATE EXTENSION IF NOT EXISTS vector;
```

```bash
python -m ml.rag.database
```

### 4. Model Artifacts

Large weights are excluded from Git. Place verified local artifacts under:

- `models/v2/` + `models/active_model.json` — active classifier (`python -m ml.manage_active_model verify --version v2`).
- `models/pii/full/best_model/` — DistilBERT PII weights (train/import via [DATASETS.md](DATASETS.md) and `notebooks/pii_model_training.ipynb`).
- `models/embeddings/all-MiniLM-L6-v2/` — pinned `sentence-transformers/all-MiniLM-L6-v2` snapshot (`rev 1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) for offline RAG.

For headless cloud startup, `ml/provision_models.py` supports opt-in download from a SHA-256-verified archive URL you configure (`DOCUSAFE_MODELS_AUTO_PROVISION=true`, `DOCUSAFE_MODELS_ARCHIVE_URL`, `DOCUSAFE_MODELS_ARCHIVE_SHA256`) and pinned MiniLM provisioning (`RAG_EMBEDDING_AUTO_PROVISION=true`). All provisioning flags default to `false`.

### 5. Run the Application

Start PostgreSQL, then launch FastAPI (keep `--workers 1` for in-memory workflow buffers) and Streamlit in separate terminals:

```bash
# Terminal 1 — Backend API (local-only defaults; add RAG/AGENT/GENAI/ADK flags + GOOGLE_API_KEY for full features)
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — Streamlit UI
streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` for the web UI and `http://127.0.0.1:8000/docs` for interactive Swagger API docs. To enable optional features locally, set `RAG_ENABLED=true`, `AGENT_ENABLED=true`, `GENAI_ENABLED=true`, `ADK_ENABLED=true`, and `GOOGLE_API_KEY` in `.env` (or export them for the session).

## Known Limitations

- Academic portfolio prototype (`production_approved = false`), not certified for regulated compliance (HIPAA, GDPR, PCI-DSS, FERPA).
- Automated PII detection can miss entities (especially on noisy scans, unseen domains, or non-Verhoeff IDs); manual review is always recommended.
- Permanent redaction verification checks only **approved bounding boxes** and document metadata/attachments (`all_document_pii_guaranteed_removed = false`).
- External Gemini calls cannot be recalled once approved and sent (`external_transmission_recallable = false`).
- Single-worker local architecture stores transient analysis, agent, and redaction buffers in memory. If PostgreSQL is unreachable at startup, `AuthService.ensure_schema_ready(raise_on_failure=False)` currently lets `DatabaseConnectionError` propagate.
- Legacy `DOCUSAFE_*` environment variables and default `docusafe` database identifiers are kept for backward compatibility. Dataset attribution and licenses are in [DATASETS.md](DATASETS.md).

## Author

**Atharva Pawar** — AI & Data Science Undergraduate · [GitHub](https://github.com/atharva-0605)
