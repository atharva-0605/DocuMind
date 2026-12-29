<div align="center">

# DocuMind

**Privacy-first document classification, PII redaction, grounded RAG, and human-approved agent workflows.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)

**[Live Demo](https://documind-suite.streamlit.app/)** · **[Interactive Architecture](architecture.html)** · **[Setup Guide](docs/setup_guide.md)** · **[Evaluation Report](docs/model_evaluation.md)**

*Hosted on Streamlit Community Cloud (free tier — inactive apps may sleep and wake on visit).*

</div>

---

## Overview

Mixed document archives (invoices, receipts, resumes, letters, and forms) create three practical engineering challenges:

1. **Out-of-distribution misclassifications** — standard classifiers frequently assign unseen document types (academic papers, contracts, bank statements) to known classes with high confidence.
2. **Sensitive data exposure** — sending unmasked documents to external LLMs risks leaking personal identifiers, while text-only masking leaves sensitive content embedded in PDF streams, links, metadata, and raster images.
3. **Unverified AI outputs** — unconstrained LLM extraction can fabricate totals or citations without schema enforcement, deterministic arithmetic checks, and source verification.

**DocuMind** addresses these challenges with a decoupled, CPU-compatible full-stack architecture. OCR, classification, PII detection, text masking, permanent PDF/image redaction, deterministic validation, and local vector search execute entirely locally without external API calls. Optional Gemini and Google ADK features default to disabled (`false`) and pause behind single-use **SHA-256 human approval gates** before any sanitized payload leaves the backend.

> **Scope Notice:** DocuMind is a non-commercial academic portfolio prototype (`production_approved = false`), not a certified production privacy or compliance product.

---

## Key Features

- **Open-Set Document Classification** — Classifies PDF, PNG, JPG/JPEG, TIFF, and raw text into `Invoice`, `Receipt`, `Resume`, `Letter`, or `Form`, rejecting uncertain or unsupported inputs as `Unknown` using TF-IDF + temperature-scaled Logistic Regression, cosine similarity thresholds, structural conflict checks, and adaptive single-retry Tesseract OCR.
- **PII Detection & Permanent Redaction** — Detects 9 canonical categories (`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DOB`, `ID_NUMBER`, `PASSPORT`, `BANK_ACCOUNT`, `CREDIT_CARD`) plus regional Indian identifiers (`AADHAAR` with Verhoeff checksum, `PAN`, `UPI_ID`) using fine-tuned DistilBERT + hybrid/contextual rules. Supports 3 text masking modes, an interactive mouse-drawn redaction canvas (Streamlit Custom Components v2), PyMuPDF/raster black-box scrubbing, metadata/XMP/attachment stripping, and fail-closed selected-region verification.
- **Structured Analysis & Deterministic Validation** — Extracts category-specific Pydantic fields via opt-in Gemini after two-layer PII/reference sanitization, then runs Python `Decimal` arithmetic, date-order, and verbatim evidence checks alongside privacy-gated summarization.
- **Owner-Isolated RAG & Cited Q&A** — Indexes only privacy-masked page chunks with offline 384-D `all-MiniLM-L6-v2` embeddings in PostgreSQL + `pgvector` (exact cosine search `<=>`, strict per-user isolation). Q&A wraps retrieved chunks in untrusted delimiters and deterministically rejects fabricated citations.
- **Human-Approved Agent Workflows** — Coordinates 9 non-destructive tools across a 9-node LangGraph `StateGraph` (`InMemorySaver`, metadata-only checkpoints) and optional recommend-only Google ADK intent routing with independent approval gates.
- **Authenticated Workspace** — Nine-page Streamlit UI backed by Argon2id password hashing, SHA-256 session token digests, sliding-window login rate limiting, `Cache-Control: no-store` headers, and automatic transient buffer cleanup on logout or password change.

---

## Screenshots

| Sign In & Registration | Dashboard |
| :---: | :---: |
| ![DocuMind sign in and registration screen](docs/assets/screenshots/01_login_register.png) | ![DocuMind authenticated workspace dashboard](docs/assets/screenshots/02_dashboard.png) |

| Document Classification | Privacy Protection & Redaction |
| :---: | :---: |
| ![DocuMind document classification view](docs/assets/screenshots/03_document_classification.png) | ![DocuMind privacy protection and redaction view](docs/assets/screenshots/04_privacy_protection.png) |

---

## Architecture

![DocuMind system architecture diagram](docs/assets/architecture/system_architecture.png)

Open [architecture.html](architecture.html) in a browser for the interactive, zoomable architecture diagram, or see [docs/architecture.md](docs/architecture.md) for pipeline details, API boundaries, and local fallback behavior.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Classical ML & OCR** | scikit-learn (TF-IDF, Logistic Regression, LinearSVC candidate), PyMuPDF (`pymupdf`), Tesseract OCR (`pytesseract`), Pillow, SciPy |
| **Deep Learning (PII)** | PyTorch (CPU), Hugging Face Transformers & Tokenizers (`distilbert-base-cased`), Safetensors |
| **GenAI & RAG** | LangChain, Google Gemini (`gemini-3.5-flash-lite`, opt-in), SentenceTransformers (`all-MiniLM-L6-v2`), PostgreSQL 16 + `pgvector` |
| **Agent Orchestration** | LangGraph (`StateGraph`), Google ADK (recommend-only, opt-in) |
| **Backend & Frontend** | FastAPI, Uvicorn, Pydantic v2, httpx, Streamlit (Custom Components v2), Plotly, `psycopg` |
| **Security & Integrity** | Argon2id (`argon2-cffi`), SHA-256 session & approval payload digests, `hmac.compare_digest`, pre-parser ASGI body limits |

---

## Evaluation Summary

> **Note:** The metrics below are **historical model evaluation results** recorded on frozen splits prior to repository cleanup. No models were retrained or re-evaluated during cleanup. Full breakdowns, checksums, and promotion gates are in [docs/model_evaluation.md](docs/model_evaluation.md).

### Stage 1 — Document Classification (`v2` active default vs. `v3` experimental candidate)

| Benchmark | `v2` (Active Default) | `v3` (Experimental, Inactive) | Key Finding |
|---|---:|---:|---|
| Historical Open-Set (`n = 373`) | **80.70%** (`301/373`) | 62.47% (`233/373`) | `v2` retained: `v3` failed Gate #8 (`-36.02 pp` on degraded `drew-ipp` synthetic invoices) |
| Fresh Open-Set (`n = 262`) | 51.15% (`134/262`) | **90.84%** (`238/262`) | Domain shift degrades `v2` auto-acceptance on modern letters/invoices |
| Fresh Accepted Acc. (`v2` + structural guards) | 46.67% → **52.83%** | — | Eliminated `21/21` fresh `Letter → Form` wrong accepts with `0` historical regressions |
| Single-Doc CPU Avg Latency (fresh) | **22.40 ms** | 34.68 ms | Optimized `v3` dev latency: `22.03 ms` |

### Stage 2 — PII Detection (`distilbert-base-cased`, FP32, `65.2M` params)

| Evaluation Set | System | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Validation (`3,464` synthetic docs) | Deterministic regex baseline | 88.17% | 26.79% | 41.09% | 49.11% |
| Validation (`3,464` synthetic docs) | Fine-tuned DistilBERT (neural) | **90.93%** | **94.32%** | **92.59%** | **90.98%** |
| Independent Test (`6,214` synthetic docs) | `hybrid_default` (combined) | 78.82% | 83.83% | **81.25%** | **82.25%** |
| — `test_in_domain` (`4,095` docs) | `hybrid_default` | 91.97% | 94.77% | **93.35%** | 90.98% |
| — `test_template_heldout` (`381` docs) | `hybrid_default` | 75.53% | 86.98% | **80.85%** | 79.62% |
| — `test_source_heldout` (`OpenPII-1M`, `963`) | `hybrid_default` | 60.35% | 58.10% | **59.21%** | 47.54% |
| — `test_indian_stress` (`Maskara`, `775`) | `hybrid_default` | 28.89% | 42.37% | **34.35%** | 42.52% |

*`UPI_ID` (`n = 31`, Indian stress) reached `100.00%` F1 under `hybrid_default`; `AADHAAR` Verhoeff recall was `2.47%` due to non-Verhoeff synthetic 12-digit IDs in Maskara. The runtime default `hybrid_document_aware` profile adds layout-aware contextual rules verified functionally without claiming an aggregate F1 benchmark.*

### Synthetic OCR Retry Benchmark (Ground-Truth PNG Scans)

On programmatically degraded synthetic scans, bounded single-retry preprocessing reduced CER from `0.216 → 0.000` (`dark_uneven`), `0.527 → 0.000` (`skewed_4.5deg`), and `0.143 → 0.000` (`noisy_salt_pepper`), while leaving clean scans untouched (`0` retries).

### Regression Test Status

The repository contains **49 test files** (`250` test functions). Historical phase closure results and detailed cleanup regression logs are in [docs/final_test_report.md](docs/final_test_report.md). During repository cleanup, lightweight non-DB suites passed without modifying runtime startup logic; PostgreSQL-dependent checks could not be executed locally because no PostgreSQL service was running on `127.0.0.1:5432` (so full 49-file passing status is **not** claimed here).

---

## Local Installation & Execution

**Prerequisites:** Python `3.12`, PostgreSQL `16+` with `pgvector`, and Tesseract OCR (`eng`). Full platform-specific instructions and troubleshooting live in [docs/setup_guide.md](docs/setup_guide.md).

```bash
git clone https://github.com/atharva-0605/DocuMind.git
cd DocuMind

# Create virtualenv & install CPU-only dependencies
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure environment (external AI & legacy dev sessions stay disabled by default)
cp .env.example .env
```

1. **Initialize PostgreSQL + `pgvector`** (after creating database and `CREATE EXTENSION IF NOT EXISTS vector;` per [docs/setup_guide.md](docs/setup_guide.md)):
   ```bash
   python -m ml.rag.database
   ```
2. **Model artifacts:** Large weights are excluded from Git. Place verified artifacts under `models/v2/`, `models/pii/full/best_model/`, and `models/embeddings/all-MiniLM-L6-v2/`, or train/export via [DATASETS.md](DATASETS.md) and `notebooks/DocuSafe_PII_Training.ipynb`. Verify active Stage 1 weights with:
   ```bash
   python -m ml.manage_active_model verify --version v2
   ```
   *(Optional cloud startup provisioning is available via `ml/provision_models.py` with `DOCUSAFE_MODELS_AUTO_PROVISION=true` and `RAG_EMBEDDING_AUTO_PROVISION=true`.)*
3. **Start FastAPI backend** (single worker required for in-memory workflow buffers):
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```
   To enable optional RAG/Agent/Gemini features for a local session, set `RAG_ENABLED=true`, `AGENT_ENABLED=true`, `GENAI_ENABLED=true`, `ADK_ENABLED=true`, and a valid `GOOGLE_API_KEY` in `.env` or your shell.
4. **Start Streamlit frontend** in a second terminal:
   ```bash
   streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
   ```

Local URLs: Web UI `http://127.0.0.1:8501` · Swagger UI `http://127.0.0.1:8000/docs` · Health `http://127.0.0.1:8000/api/v1/health`.

---

## Repository Structure

```text
DocuMind/
├── backend/              # FastAPI app, routes, services, schemas, ASGI limits
├── frontend/             # Streamlit 9-page UI, API client, CCv2 redaction canvas, assets
├── ml/                   # Stage 1–5 ML, OCR, PII, GenAI, RAG, LangGraph/ADK, provisioning
├── notebooks/            # Colab GPU PII fine-tuning notebook (DocuSafe_PII_Training.ipynb)
├── tests/                # 49 pytest files (250 test functions)
├── docs/                 # Permanent docs + screenshots & architecture image
├── .streamlit/           # Streamlit theme & server configuration
├── architecture.html     # Interactive system architecture diagram
├── DATASETS.md           # Dataset sources, licenses, pinned revisions & data contracts
├── packages.txt          # System packages for Streamlit Community Cloud (tesseract-ocr)
├── requirements.txt      # Pinned CPU runtime & test dependencies
└── requirements-stage2-gpu.txt  # Colab/CUDA retraining dependencies
```

---

## Documentation

| Document | Contents |
|---|---|
| [Project Overview](docs/project_overview.md) | Problem statement, objectives, use cases, and six-stage architecture summary |
| [Setup Guide](docs/setup_guide.md) | Prerequisites, PostgreSQL/`pgvector`, Tesseract, model setup, and troubleshooting |
| [User Guide](docs/user_guide.md) | Walkthrough of all 9 Streamlit workspace pages |
| [Architecture](docs/architecture.md) | Component boundaries, OCR/redaction/RAG/agent workflows, and fallbacks |
| [API Reference](docs/api_reference.md) | FastAPI endpoints, headers, upload limits, and error codes |
| [Model Evaluation](docs/model_evaluation.md) | Classification, PII, OCR, latency benchmarks, checksums, and promotion gates |
| [Security & Privacy](docs/security_privacy.md) | Auth, isolation, redaction verification, HITL gates, and residual risks |
| [Final Test Report](docs/final_test_report.md) | 49-file test inventory, historical results, and cleanup validation notes |
| [Dataset Documentation](DATASETS.md) | Sources, licenses, pinned revisions, schemas, and Colab reproducibility |

---

## Security, Privacy & Known Limitations

- **Not guaranteed anonymization:** Automated PII detection has non-zero false negatives (`81.25%` combined synthetic micro-F1); `review_required = false` does not guarantee zero remaining PII, and `partial_masking` retains partial identifiers.
- **Selected-region redaction boundary:** Automated redaction verification validates **approved bounding boxes** and document-level metadata/XMP/attachments (`all_document_pii_guaranteed_removed = false`); unboxed regions remain untouched.
- **Not certified for regulated production:** `production_approved = false`. Not certified for HIPAA, GDPR, PCI-DSS, or FERPA compliance.
- **External AI transmission:** Once a human approves a checkpoint's SHA-256 payload digest, the sanitized text is sent to Google Gemini and cannot be recalled (`external_transmission_recallable = false`).
- **Local runtime posture:** Single-worker `127.0.0.1` architecture with in-memory transient workflow state (lost on restart). Note: `AuthService.ensure_schema_ready(raise_on_failure=False)` currently lets `DatabaseConnectionError` propagate during FastAPI startup when PostgreSQL is unreachable.
- **Legacy compatibility identifiers:** `DOCUSAFE_*` environment variable names, internal class names, and default `docusafe` / `docusafe_rag` DB names are intentionally preserved for backward compatibility.

---

## Dataset Attribution

All training and evaluation datasets are public, permissively licensed, and excluded from Git:

- **Document Classification:** `katanaml-org/invoices-donut-data-v1` (MIT), `drew-ipp/invoice-extraction-benchmark` (MIT / CC-BY-4.0), `AyoubChLin/Company-document-dataset-v2` (Apache-2.0), `mathieu1256/FATURA2-invoices` (CC-BY-4.0), `Voxel51/consolidated_receipt_dataset` / CORD v1 (CC-BY-4.0), `albertobarnabo/synthetic-receipts-ocr` (Apache-2.0), `jsdnrs/ICDAR2019-SROIE` (CC-BY-4.0), `sukhrobnurali/resume-parsing-vision` (CC-BY-4.0), `LithiVR/Resumes` (Apache-2.0), `Careerflow/ResumeBench` (CC-BY-4.0, eval-only), `hyturing/US_tax_forms_donut` (MIT / NIST PD), `jbarrow/CommonForms` (Apache-2.0), U.S. SEC EDGAR / Federal Reserve / OPM / IRS public documents (`17 U.S.C. § 105`), `docling-project/DocLayNet-v1.2` (CDLA-Permissive-1.0), `theatticusproject/cuad` (CC-BY-4.0), `Panhapich/bank-stmt` (MIT), `jordanparker6/publaynet` (CDLA-Permissive-1.0 / CC-BY).
- **PII Detection (100% synthetic):** `nvidia/Nemotron-PII` (CC-BY-4.0), `gretelai/synthetic_pii_finance_multilingual` (Apache-2.0), `ai4privacy/pii-masking-openpii-1m` (CC-BY-4.0, eval-only), `somukandula/maskara-indian-pii-200k` (MIT, eval-only).

See [DATASETS.md](DATASETS.md) for full URLs, pinned Hugging Face revisions, partition counts, exclusions, and licensing notes.

---

## Author

**Atharva Pawar** — AI & Data Science Undergraduate · [GitHub](https://github.com/atharva-0605)
