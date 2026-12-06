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
│   ├── calibrate.py
│   ├── config.py
│   ├── download_data.py
│   ├── evaluate.py
│   ├── improve_v2.py
│   ├── preprocess.py
│   ├── rejection.py
│   └── train.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── v2/
├── tests/
│   ├── test_dataset.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   └── test_v2_reliability.py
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

- **Current Phase:** Stage 1, Phase 1.5.1 — Reliability, Temperature Calibration, Multi-Signal Unknown Detection, and Local Deployment Readiness (completed; active model `v2` in `models/v2/`, preserving `v1` untouched in `models/`).
- **Dataset & Partitions (Phase 1.3):** `1,326` eligible documents (`76` excluded) in `E:/DocuSafe_Data_V2/processed/`: `718` `train`, `95` `validation_genuine`, `89` `validation_synthetic`, `102` `test_genuine` (including `7` `Careerflow/ResumeBench` `real-anonymized` PDFs), `186` `test_synthetic`, `51` `unknown_val`, and `85` `unknown_test`. No untouched local files remain for fresh independent V2 testing.
- **Version 1 Baseline (Phase 1.4 & 1.5):** Word TF-IDF `(1,2)` + uncalibrated `LogisticRegression` (`max_prob >= 0.30, margin >= 0.05`): CV macro-F1 `0.9970`, source-held-out `63.49%` (`macro_f1=0.5808`), `validation_genuine` log loss `0.6138` (ECE `0.3945`, accuracy `97.89%`), `unknown_val` rejection `50.98%`, and historical `unknown_test` rejection `38.82%`.
- **Version 2 Reliability Improvement (Phase 1.5.1):**
  - **Features & Source Diagnostic:** Word TF-IDF `(1,2)` + `LogisticRegression(C=1.0)` retained over `word+char_wb` candidates (which reduced `validation_genuine` accuracy `97.89% -> 95.79%`, slowed training `~4x`, and reduced genuine similarity AUROC `0.911 -> 0.839`). Multi-split source-held-out mean accuracy was `61.15%`.
  - **Temperature Scaling (`T=0.1202`, OOF-fitted):** Preserved `100%` of argmax rankings (`validation_genuine` accuracy `97.89%`) while reducing `validation_genuine` log loss `0.6138 -> 0.1083` and ECE `0.3945 -> 0.0398`.
  - **Multi-Signal Rejection (`Strategy 2: max_prob + margin + OOF TF-IDF familiarity consensus`):** Frozen thresholds (`max_prob >= 0.70`, `margin >= 0.05`, and consensus reject if `max_prob < 0.95 AND max_train_similarity < 0.12`) raised `unknown_val` rejection from **`50.98%` -> `70.59%`** while maintaining `validation_genuine` acceptance `90.53%`, accepted accuracy `98.84%`, and `validation_synthetic` `100.00%`.
  - **Historical Benchmark Comparison (reused V1 test partitions, NOT fresh independent validation):** `unknown_test` rejection improved from `38.82%` -> **`58.82%`** (`50/85`), `test_genuine` acceptance was `90.20%` (`98.91%` accepted accuracy), and `Careerflow/ResumeBench` scored `7/7` (`100.00%`).
  - **Local Integration Readiness:** [rejection.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rejection.py) provides `load_verified_predictor` (SHA-256 verification) and `predict_documents` (input checks, zero-text logging privacy, confidence caveat, and manual review flags).
- **Known Limitations (Not Production-Certified):** `Invoice` remains synthetic (`0` genuine samples), `Resume` training remains synthetic/placeholder (`7` real test PDFs), cross-source generalization remains limited (`61.15%` 3-split mean), `unknown_test` false acceptance remains `41.18%` under historical comparison, and public deployment requires separate upstream license review.
- Classification API (`Phase 1.6`), DistilBERT PII detection, Gemini extraction, RAG, and LangGraph orchestration are not yet implemented.
