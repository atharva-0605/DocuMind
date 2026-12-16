<div align="center">

# DocuMind — Intelligent Document Management & Privacy Protection

*Understand. Protect. Analyze. Automate.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![AI%2FML](https://img.shields.io/badge/AI%2FML-ML%20%E2%80%A2%20DL%20%E2%80%A2%20RAG%20%E2%80%A2%20Agents-6366F1?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Academic%20Portfolio%20Prototype-0EA5E9?style=for-the-badge)

**[Live Demo](https://documind-suite.streamlit.app/)** • **[GitHub Repository](https://github.com/atharva-0605/DocuMind)** • **[Interactive Architecture](architecture.html)**

*Hosted on Streamlit Community Cloud (free tier — the app may sleep after inactivity and wake on visit).*

</div>

---

## About

**DocuMind** is a privacy-first document intelligence workspace that combines **Classical Machine Learning**, **Deep Learning**, **Generative AI**, **Retrieval-Augmented Generation (RAG)**, and **Agentic AI** to classify, protect, analyze, and search documents end-to-end.

Core local workflows—OCR, document classification, PII detection, text masking, permanent PDF/image redaction, deterministic validation, and vector search—run locally without calling external APIs. Optional Gemini and Google ADK features pause behind explicit, single-use **SHA-256 human approval gates** before any sanitized text leaves the workspace.

> **Scope Notice:** DocuMind is a non-commercial academic portfolio prototype (`production_approved = false`), not a certified production privacy or compliance solution. Automated classification and PII detection are imperfect and cannot guarantee complete anonymization; manual review is always recommended.

---

## Key Features

- **Intelligent Document Classification** — Classifies PDFs, scanned images, and raw text into `Invoice`, `Receipt`, `Resume`, `Letter`, or `Form` using TF-IDF + calibrated Logistic Regression, adaptive Tesseract OCR retry, structural checks, and open-set `Unknown` rejection.
- **PII Detection & Document Redaction** — Detects sensitive canonical and Indian identifiers (`AADHAAR`, `PAN`, `UPI_ID`) locally using fine-tuned DistilBERT + contextual rules, supporting text masking, interactive mouse-drawn boxes, and verified permanent PDF/image redaction via PyMuPDF.
- **AI Document Analysis & Validation** — Extracts category-specific structured fields via opt-in Gemini after privacy sanitization and runs independent Python `Decimal` arithmetic, date, and evidence checks.
- **Semantic Search & Document Library** — Stores only privacy-masked chunks and offline 384-D `all-MiniLM-L6-v2` embeddings in PostgreSQL + `pgvector` with strict per-user account isolation.
- **RAG Chatbot with Citations** — Answers questions strictly from retrieved saved document excerpts with prompt-injection guards and verbatim citation verification.
- **AI Agent with Human Approval** — Orchestrates multi-step document workflows using LangGraph (`StateGraph`) and optional Google ADK intent routing with independent per-checkpoint approval.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Classical ML & OCR** | scikit-learn (TF-IDF, Logistic Regression), PyMuPDF, Tesseract OCR (`pytesseract`), Pillow |
| **Deep Learning (PII)** | PyTorch (CPU), Hugging Face Transformers & Tokenizers (fine-tuned `distilbert-base-cased`), Safetensors |
| **Generative AI & RAG** | LangChain, Google Gemini (`gemini-3.5-flash-lite`), SentenceTransformers (`all-MiniLM-L6-v2`), PostgreSQL + `pgvector` |
| **Agentic Orchestration** | LangGraph (`StateGraph`), Google ADK (recommend-only intent routing) |
| **App & Persistence** | FastAPI, Uvicorn, Pydantic, Streamlit (including Custom Components v2 canvas), Plotly, PostgreSQL (`psycopg`) |
| **Security & Privacy** | Argon2id (`argon2-cffi`), SHA-256 session & payload approval digests, `Cache-Control: no-store` isolation |

---

## Application Screenshots

| Sign In & Registration | Authenticated Workspace Dashboard |
| :---: | :---: |
| ![DocuMind Sign In & Register](docs/assets/screenshots/01_login_register.png) | ![DocuMind Dashboard](docs/assets/screenshots/02_dashboard.png) |

| Document Classification | Privacy Protection & Redaction |
| :---: | :---: |
| ![DocuMind Document Classification](docs/assets/screenshots/03_document_classification.png) | ![DocuMind Privacy Protection](docs/assets/screenshots/04_privacy_protection.png) |

---

## System Architecture

![DocuMind System Architecture](docs/assets/architecture/system_architecture.png)

Open [architecture.html](architecture.html) in a browser for interactive exploration, or see [docs/architecture.md](docs/architecture.md) for component-level workflows.

---

## Documentation

| Document | Description |
|---|---|
| [Project Overview](docs/project_overview.md) | Problem statement, objectives, and six-stage engineering scope |
| [Setup Guide](docs/setup_guide.md) | Local prerequisites, environment variables, PostgreSQL + `pgvector`, Tesseract OCR, and startup |
| [User Guide](docs/user_guide.md) | Walkthrough of all 9 Streamlit workspace pages and privacy precautions |
| [Model Evaluation](docs/model_evaluation.md) | Classification, DistilBERT/hybrid PII, OCR quality, RAG citation, and agent benchmarks |
| [Security & Privacy](docs/security_privacy.md) | Authentication, isolation, permanent redaction verification, SHA-256 HITL gates, and residual risks |
| [API Reference](docs/api_reference.md) | FastAPI endpoints, authentication, upload limits, and error codes |
| [Architecture](docs/architecture.md) | Detailed component architecture, data flows, and fallback design |

---

## Author

**Atharva Pawar** — AI & Data Science Undergraduate  
GitHub: [https://github.com/atharva-0605](https://github.com/atharva-0605)

*Built as an academic AI/ML engineering portfolio project (`production_approved = false`).*
