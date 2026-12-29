# DocuMind — Setup & Local Installation Guide

This guide provides reproducible instructions to install and run DocuMind locally from a fresh repository clone on Windows, Linux, or macOS.

---

## 1. System Prerequisites

- **Python:** Python `3.12` (verified on Python `3.12.0`).
- **PostgreSQL + `pgvector`:** PostgreSQL `16+` with the `pgvector` extension (`0.8+` verified; required for authentication, persistent document history, Document Library, AI Chatbot, and AI Agent features).
- **Tesseract OCR:** Tesseract binary (`tesseract`) with the English language pack (`eng`).
- **Hardware Baseline:** CPU-only execution supported (`torch==2.15.0+cpu`, 2+ cores, ~1.5–2.0 GB free RAM when all Stage 1–5 models are loaded). GPU is not required for inference.

---

## 2. Clone Repository & Create Virtual Environment

```bash
git clone https://github.com/atharva-0605/DocuMind.git
cd DocuMind
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

> **Note:** `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `torch==2.15.0+cpu` so local installations stay CPU-friendly without CUDA downloads. (`requirements-training.txt` is reserved only for Colab/CUDA PII retraining.)

> **Note on Legacy Identifiers:** `DOCUSAFE_*` environment variable names and default `docusafe` / `docusafe_rag` PostgreSQL identifiers are intentionally preserved for backward compatibility with local `.env` files, tests, and Streamlit Community Cloud secrets.

> **Optional Cloud Provisioning:** For headless cloud deployments, `ml/provision_models.py` supports opt-in SHA-256-verified archive download (`DOCUSAFE_MODELS_AUTO_PROVISION=true`) and pinned `all-MiniLM-L6-v2` provisioning (`RAG_EMBEDDING_AUTO_PROVISION=true`), plus optional managed single-worker Uvicorn startup (`DOCUSAFE_EMBEDDED_BACKEND=true`). All default to `false` for local development.

---

## 3. Install Tesseract OCR (`eng`)

- **Windows:** Install Tesseract OCR (e.g., via official installer or `winget install UB-Mannheim.TesseractOCR`) and ensure `tesseract` is on `PATH` or installed at `C:\Program Files\Tesseract-OCR\tesseract.exe` (or set `TESSERACT_CMD` in `.env`).
- **Ubuntu / Debian:**
  ```bash
  sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
  ```
- **macOS (Homebrew):**
  ```bash
  brew install tesseract
  ```

Verify installation:

```bash
tesseract --version
tesseract --list-langs
```

---

## 4. Configure PostgreSQL & `pgvector`

1. Install PostgreSQL 16+ and the `pgvector` extension (`vector`).
2. Create a local database role and database (or databases if running live DB tests):
   ```sql
   CREATE USER docusafe WITH PASSWORD 'YOUR_LOCAL_PASSWORD';
   CREATE DATABASE docusafe_rag OWNER docusafe;
   CREATE DATABASE docusafe_rag_test OWNER docusafe;
   ```
3. Enable the `vector` extension inside each database (as a superuser if required by your PostgreSQL setup):
   ```sql
   \c docusafe_rag
   CREATE EXTENSION IF NOT EXISTS vector;
   \c docusafe_rag_test
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
4. Initialize DocuMind's versioned schema (`v1` + `v2`):
   ```bash
   python -m ml.rag.database
   ```
   *(FastAPI lifespan startup also runs `AuthService.ensure_schema_ready()` automatically if PostgreSQL is reachable.)*

---

## 5. Model Artifacts & Acquisition

Large binary weights (`.joblib`, `.safetensors`, `.bin`) are excluded from Git via `.gitignore`. Before starting the API, ensure the required local model directories exist under `./models` (or set `MODELS_DIR` / `DOCUSAFE_PII_MODELS_DIR` in `.env`):

| Model Component | Expected Directory | Required Artifacts | Acquisition / Verification |
|---|---|---|---|
| **Document Classifier (`v2` active)** | `models/v2/` + `models/active_model.json` | `logistic_regression_ts_pipeline.joblib`, `similarity_index.joblib`, `rejection_config.json` | Train locally via `python -m ml.train` + `python -m ml.improve_v2` (after dataset acquisition per [DATASETS.md](../DATASETS.md)) or copy verified `models/v2/` artifacts. Verify with `python -m ml.manage_active_model verify --version v2`. |
| **PII Detector (`full`)** | `models/pii/full/best_model/` | `model.safetensors` (SHA-256 `a350ac38...`), `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `label_mappings.json`, `checksums.json` | Export bundle via `python -m ml.pii.export_training_bundle`, fine-tune via [notebooks/pii_model_training.ipynb](../notebooks/pii_model_training.ipynb) (Colab deps in [requirements-training.txt](../requirements-training.txt)), and import via `python -m ml.pii.import_model --archive <zip_path>`, or place verified artifacts in `models/pii/full/best_model/`. |
| **Embedding Model** | `models/embeddings/all-MiniLM-L6-v2/` | Snapshot of `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) | Download once via `huggingface_hub.snapshot_download("sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", local_dir="models/embeddings/all-MiniLM-L6-v2")` so runtime remains 100% offline (`RAG_EMBEDDING_LOCAL_FILES_ONLY=true`). |

---

## 6. Environment Configuration (`.env`)

Copy `.env.example` to `.env` (never commit `.env` to Git):

```bash
cp .env.example .env
```

Key configuration variables (all defaults keep external AI and legacy dev sessions disabled):

| Variable | Default | Purpose |
|---|---|---|
| `DATA_DIR` / `MODELS_DIR` | `./data`, `./models` | Optional overrides for dataset and model artifact directories. |
| `TESSERACT_CMD` | Auto-detected | Optional explicit path to `tesseract` executable. |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI bind host and port. |
| `RAG_DATABASE_URL` | `postgresql://docusafe:CHANGE_ME_LOCAL_PASSWORD@127.0.0.1:5432/docusafe_rag` | PostgreSQL + `pgvector` DSN for auth, history, and vector storage. |
| `RAG_TEST_DATABASE_URL` | `postgresql://docusafe:CHANGE_ME_LOCAL_PASSWORD@127.0.0.1:5432/docusafe_rag_test` | Isolated test database DSN used by PostgreSQL pytest suites. |
| `RAG_ENABLED` | `false` | Set `true` to enable Document Library indexing, semantic search, and AI Chatbot Q&A. |
| `AGENT_ENABLED` | `false` | Set `true` to enable Stage 5 LangGraph agent workflows. |
| `ADK_ENABLED` | `false` | Set `true` (with `AGENT_ENABLED=true` and `GOOGLE_API_KEY`) to enable bounded Google ADK intent interpretation. |
| `GENAI_ENABLED` | `false` | Set `true` (with `GOOGLE_API_KEY`) to enable Gemini extraction, summarization, Q&A generation, and semantic fallback. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID used by Stage 3–5 external calls. |
| `GOOGLE_API_KEY` | *(empty)* | Your Google Gemini API key (keep strictly in local `.env`). |
| `ALLOW_LEGACY_DEV_SESSIONS` | `false` | Keep `false` to require persistent user authentication across all endpoints. |

---

## 7. Starting the Application

Start PostgreSQL first, then run the single-worker FastAPI backend and the Streamlit frontend in separate terminals.

### Terminal 1 — FastAPI Backend (`127.0.0.1:8000`)

Run with local-only defaults (Classification + PII Masking + Permanent Redaction + Auth):

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Or enable RAG / Agent / GenAI features for a full-feature local session:

**Windows (PowerShell):**

```powershell
$env:RAG_ENABLED="true"; $env:AGENT_ENABLED="true"; $env:GENAI_ENABLED="true"; $env:ADK_ENABLED="true"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**Linux / macOS:**

```bash
RAG_ENABLED=true AGENT_ENABLED=true GENAI_ENABLED=true ADK_ENABLED=true \
  uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

> **Important:** Keep `--workers 1` for local operation because transient Stage 3/5/redaction workflow sessions and CPU model semaphores live in single-process memory.

### Terminal 2 — Streamlit Frontend (`127.0.0.1:8501`)

```bash
streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```

### Application Access URLs

- **DocuMind Web UI (Streamlit):** `http://127.0.0.1:8501`
- **FastAPI Swagger UI (OpenAPI):** `http://127.0.0.1:8000/docs`
- **FastAPI ReDoc:** `http://127.0.0.1:8000/redoc`
- **Process Liveness Probe:** `http://127.0.0.1:8000/api/v1/health`

---

## 8. Workspace Pages & Quick Usage

All 9 pages in the sidebar require an authenticated account (Argon2id password hashing; 5 failed logins / `60s` triggers temporary rate limiting):

| Page | Usage |
|---|---|
| **Sign In & Register** | Create an account or sign in. Signing out revokes the session and clears transient buffers without deleting saved documents. |
| **Dashboard** | Overview of indexed documents, masked PII totals, category chart, and recent sanitized activity. |
| **Document Classification** | Upload single/batch files (`PDF`, `PNG`, `JPG`, `TIFF`; max `10 MiB`/file, `5` files / `30 MiB` batch) or paste text. Inspect prediction scores, OCR/structural warnings, or override the category manually. |
| **Privacy Protection** | **Text Privacy Protection** masks extracted text only (`entity_replacement`, `partial_masking`, `complete_redaction`). Switch to **Document Redaction (PDF & Image)** to draw/toggle boxes on the interactive canvas, apply permanent redaction, verify selected regions, and download. |
| **Document Analysis** | Upload a document, review the sanitized text and SHA-256 hash (**User Approval**), confirm any suggested category, inspect structured extraction and deterministic validation checks, and optionally generate a summary. |
| **Document Library** | Index masked documents (`RAG_ENABLED=true`), browse or filter by category, run local semantic search, inspect chunk metadata, or delete documents. |
| **AI Chatbot** | Ask questions over indexed documents (`RAG_ENABLED=true`). Review retrieved masked chunks before authorizing Gemini (`GENAI_ENABLED=true`) to generate citation-backed answers. |
| **AI Agent** | Run natural-language requests or select from 9 explicit workflows (`AGENT_ENABLED=true`). Optional ADK intent routing (`ADK_ENABLED=true`) always pauses for user approval. |
| **Settings** | Manage display name, default masking preferences, password rotation, and service readiness indicators. |

---

## 9. Troubleshooting

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `GET /api/v1/ready` returns `503` | Missing `models/v2/` artifacts, SHA-256 mismatch, or `tesseract` not found | Verify `models/active_model.json` and `models/v2/*` checksums (`python -m ml.manage_active_model verify --version v2`), and confirm `TESSERACT_CMD` / `PATH` includes `tesseract` with `eng`. |
| `GET /api/v1/pii/ready` returns `503` | Missing `models/pii/full/best_model/` weights | Ensure `model.safetensors`, tokenizer files, and `checksums.json` are present under `models/pii/full/best_model/`. |
| Login / Register returns `503` or `DatabaseConnectionError` | PostgreSQL is stopped or `RAG_DATABASE_URL` is misconfigured | Start PostgreSQL on `127.0.0.1:5432`, verify `RAG_DATABASE_URL` credentials in `.env`, confirm `vector` extension is enabled, and run `python -m ml.rag.database`. |
| Document Library / Chatbot / Agent shows disabled notice | `RAG_ENABLED` / `AGENT_ENABLED` is `false` | Restart FastAPI with `RAG_ENABLED=true` and `AGENT_ENABLED=true` (keep `.env` defaults `false` if desired). |
| External Gemini step returns `unavailable` / `timeout` / `503` | `GENAI_ENABLED=false`, invalid `GOOGLE_API_KEY`, quota exhausted, or upstream Gemini outage | Confirm `GENAI_ENABLED=true` and a valid `GOOGLE_API_KEY` in `.env`. Local Stage 1, Stage 2, permanent redaction, deterministic validation, and local vector search continue operating offline. |
| Large file upload rejected (`413`) | File exceeds `10 MiB` (`10,485,760` bytes) | Split multi-page PDFs or compress scans under `10 MiB` (`20` pages max, `25 MP` max). |
