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
- **Data & ML:** `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`
- **Document & OCR:** `pymupdf`, `pytesseract`, `Pillow`, Tesseract OCR (`tesseract`)
- **Configuration & Testing:** `python-dotenv`, `pytest`

## Project Structure

```text
.
├── ml/
│   ├── __init__.py
│   ├── config.py
│   ├── download_data.py
│   └── preprocess.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── tests/
│   ├── test_dataset.py
│   ├── test_environment.py
│   └── test_preprocessing.py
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

- **Current Phase:** Stage 1, Phase 1.3 — OCR, Preprocessing, and Data Splitting (completed for existing `1,044` eligible documents; genuine `Invoice` and `Resume` blocker remains unresolved).
- Extracted, cleaned, privacy-masked, deduplicated, and partitioned `1,044` eligible documents (`351` excluded with documented reasons) into `E:/DocuSafe_Data_V2/processed/` (`documents.csv`, `splits.csv`, `excluded.csv`).
- **RVL-CDIP Academic Audit:** Investigated `aharley/rvl_cdip` (`https://adamharley.com/rvl-cdip/`) under the revised non-commercial academic scope. Acquisition was halted prior to writing files because: (1) historical `Resume` samples contain unredacted personal PII (DOBs, personal phones, family details) unsuitable for unencrypted `E:/DocuSafe_Data_V2` without an approved encrypted/redaction workflow, (2) `aharley/rvl_cdip` lacks Parquet shards and distributes a single `36.10 GiB` `.tar.gz` archive (streaming `40 MiB` yielded `0` `val` invoices and `1` `val` resume), and (3) UCSF Legacy Tobacco Document Library terms restrict redistribution and public deployment.
- **Known Blocker for Phase 1.4/1.5:** `Invoice` (`94` synthetic train) and `Resume` (`172` synthetic + `16` placeholder train) still lack genuine real-world training, validation, and test coverage (`7` `Careerflow/ResumeBench` `real-anonymized` PDFs are reserved for independent evaluation only while awaiting Careerflow's response).
- TF-IDF feature engineering, model training, calibration, and API endpoints are not yet implemented.
