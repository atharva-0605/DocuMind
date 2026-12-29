# DocuMind

Privacy-first document classification, PII redaction, grounded Q&A, and user-approved AI workflows.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI 0.165](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

**[Live Demo](https://documind-suite.streamlit.app/)** *(Streamlit Community Cloud free tier — inactive apps may sleep and wake on visit.)*

## Overview

Working with mixed document archives (invoices, receipts, resumes, letters, and forms) poses three common challenges: out-of-distribution misclassifications, accidental exposure of personal data when calling external LLMs, and unverified AI-generated totals or citations.

**DocuMind** is an academic AI/ML portfolio project that runs OCR, classification, PII detection, text masking, permanent PDF/image redaction, deterministic validation, and local vector search entirely locally on CPU. Optional Gemini and Google ADK features are disabled by default and pause for explicit user approval of the sanitized SHA-256 payload before anything leaves the backend.

## Key Features

- **Document Classification:** Classifies PDF, PNG, JPG/JPEG, TIFF, and raw text into `Invoice`, `Receipt`, `Resume`, `Letter`, or `Form`, rejecting uncertain or unseen inputs as `Unknown` using TF-IDF + Logistic Regression, similarity thresholds, structural conflict checks, and adaptive single-retry Tesseract OCR.
- **PII Detection & Redaction:** Detects 9 personal data categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) plus Indian IDs (`AADHAAR`, `PAN`, `UPI_ID`) using fine-tuned DistilBERT + rule validators. Includes 3 text masking modes, an interactive canvas for manual boxes, permanent PDF/image scrubbing, metadata stripping, and selected-region verification.
- **Structured Analysis & Validation:** Extracts category-specific fields via opt-in Gemini after PII/reference sanitization, then runs Python `Decimal` arithmetic, date-order, and verbatim evidence checks.
- **Vector Library & Cited Q&A:** Indexes only masked page chunks with offline 384-D `all-MiniLM-L6-v2` embeddings in PostgreSQL + `pgvector` per authenticated user, verifying returned citations against retrieved chunks.
- **Agent Workflows & Auth:** Coordinates 9 non-destructive tools with LangGraph and optional Google ADK intent routing behind per-checkpoint user approval, backed by Argon2id passwords and SHA-256 session tokens.

## Screenshots

| Sign In & Register | Dashboard |
| :---: | :---: |
| ![DocuMind sign in and registration screen](docs/assets/screenshots/01_login_register.png) | ![DocuMind dashboard](docs/assets/screenshots/02_dashboard.png) |

| Document Classification | Privacy Protection & Redaction |
| :---: | :---: |
| ![DocuMind document classification view](docs/assets/screenshots/03_document_classification.png) | ![DocuMind privacy protection and redaction view](docs/assets/screenshots/04_privacy_protection.png) |

## Architecture

![DocuMind system architecture diagram](docs/assets/architecture/system_architecture.png)

Interactive diagram: [docs/architecture.html](docs/architecture.html) · Technical details: [docs/architecture.md](docs/architecture.md)

## Tech Stack

- **ML & OCR:** scikit-learn, PyMuPDF, Tesseract OCR, Pillow, SciPy
- **Deep Learning:** PyTorch (CPU), Hugging Face Transformers & Tokenizers (`distilbert-base-cased`), Safetensors
- **GenAI & RAG:** LangChain, Google Gemini (`gemini-3.5-flash-lite`, opt-in), SentenceTransformers (`all-MiniLM-L6-v2`), PostgreSQL 16 + `pgvector`
- **Agents:** LangGraph, Google ADK (opt-in)
- **Web & Security:** FastAPI, Uvicorn, Pydantic v2, Streamlit, Plotly, Argon2id (`argon2-cffi`), `psycopg`

## Evaluation Highlights

Historical benchmarks measured on frozen datasets (not re-run during cleanup). Full metrics, checksums, and test logs are in [docs/model_evaluation.md](docs/model_evaluation.md).

| Task & Benchmark | Active / Evaluated Model | Result | Notes |
|---|---|---|---|
| Classification — Historical (`n=373`) | `v2` Logistic Regression (**active**) | **80.70%** open-set | `58.82%` `Unknown` rejection |
| Classification — Fresh (`n=262`) | `v2` Logistic Regression (**active**) | **51.15%** E2E (`52.83%` accepted w/ checks) | Structural checks removed `21/21` `Letter → Form` errors |
| Classification — Fresh (`n=262`) | `v3` LinearSVC (**experimental, inactive**) | **90.84%** open-set | Rejected due to `-36.02 pp` drop on historical degraded synthetic invoices |
| PII Detection — Val (`3,464` synthetic) | DistilBERT FP32 (vs. regex `41.09%`) | **92.59%** micro-F1 | `90.98%` macro-F1, `95.35%` partial F1 |
| PII Detection — Test (`6,214` synthetic) | `hybrid_default` | **81.25%** micro-F1 | In-domain `93.35%`, template-heldout `80.85%`, `OpenPII-1M` `59.21%`, Indian stress `34.35%` |
| Synthetic OCR Retry (PNG scans) | Single-retry preprocessing | CER `0.216–0.527 → 0.000` | On darkened, skewed, and noisy synthetic fixtures |

**Tests:** The suite contains `49` test files (`250` functions). Recent cleanup runs passed all selected non-DB suites; PostgreSQL-dependent tests could not be run locally because no PostgreSQL service was running on `127.0.0.1:5432` (details in [docs/model_evaluation.md](docs/model_evaluation.md)).

## Local Setup

Requires Python `3.12`, PostgreSQL `16+` with `pgvector`, and Tesseract OCR (`eng`). See [docs/setup_guide.md](docs/setup_guide.md) for platform instructions, workspace usage, and troubleshooting.

```bash
git clone https://github.com/atharva-0605/DocuMind.git
cd DocuMind
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

1. Create the PostgreSQL database, enable `vector`, and run `python -m ml.rag.database`.
2. Place verified model weights under `models/` (or train/import via [DATASETS.md](DATASETS.md) and `notebooks/pii_model_training.ipynb`). Verify active classifier weights with `python -m ml.manage_active_model verify --version v2`.
3. Start the backend (single worker): `uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1`
4. Start the UI in a second terminal: `streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1`

Access the app at `http://127.0.0.1:8501` and interactive API docs at `http://127.0.0.1:8000/docs`. Optional RAG, agent, and Gemini features default to `false` in `.env`.

## Known Limitations

- Academic portfolio prototype (`production_approved = false`), not certified for regulatory compliance (HIPAA, GDPR, PCI-DSS, FERPA).
- Automated PII detection can miss entities (especially on noisy real scans, unseen domains, or non-Verhoeff IDs); manual review is always recommended.
- Permanent redaction verification checks only **approved bounding boxes** and document metadata/attachments.
- Single-worker local architecture keeps transient analysis, agent, and redaction buffers in memory; if PostgreSQL is unreachable at startup, `AuthService.ensure_schema_ready(raise_on_failure=False)` currently lets `DatabaseConnectionError` propagate (known issue).
- Dataset attribution, licenses, and pinned revisions are documented in [DATASETS.md](DATASETS.md). Legacy `DOCUSAFE_*` environment variable names and default `docusafe` database identifiers are kept for backward compatibility.

## Author

**Atharva Pawar** — AI & Data Science Undergraduate · [GitHub](https://github.com/atharva-0605)
