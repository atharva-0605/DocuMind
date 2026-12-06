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
│   ├── preprocess.py
│   ├── rejection.py
│   └── train.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── tests/
│   ├── test_dataset.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_preprocessing.py
│   └── test_training.py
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

- **Current Phase:** Stage 1, Phase 1.5 — Calibration, Source Diagnostic, Unknown Detection, and Final Held-Out Evaluation (completed).
- **Dataset & Partitions (Phase 1.3):** `1,326` eligible documents (`76` excluded) in `E:/DocuSafe_Data_V2/processed/`: `718` `train`, `95` `validation_genuine`, `89` `validation_synthetic`, `102` `test_genuine` (including `7` `Careerflow/ResumeBench` `real-anonymized` PDFs), `186` `test_synthetic`, `51` `unknown_val`, and `85` `unknown_test`.
- **Training CV & Dev Validation (Phase 1.4):** Selected `LogisticRegression` (`5`-fold `StratifiedGroupKFold` CV accuracy `99.72%`, macro-F1 `0.9970 ± 0.0037`; `validation_genuine` closed-set accuracy `97.89%`, macro-F1 `0.9770`; `validation_synthetic` accuracy `100.00%`).
- **Calibration, Thresholding & Independent Final Test (Phase 1.5):**
  - Retained `uncalibrated_logistic_regression` (sigmoid OOF calibration reduced log loss `0.6138 -> 0.1452` and ECE `0.3945 -> 0.0203` on `validation_genuine`, but decreased genuine accuracy `0.9789 -> 0.9684`) with frozen thresholds `max_prob >= 0.30` and `margin >= 0.05` (`models/rejection_config.json`, hash `d3059786...`).
  - **`test_genuine` (`n=102`; `Invoice` support `0`):** closed-set accuracy `94.12%` (macro-F1 `0.9487`), acceptance `92.16%`, accepted accuracy `98.94%`, end-to-end accuracy `91.18%`; **`Careerflow/ResumeBench` (`n=7` inside `test_genuine`):** `7/7` (`100.00%`).
  - **`test_synthetic` (`n=186`; `Letter` support `0`):** closed-set accuracy `90.86%` (macro-F1 `0.8527`), acceptance `87.63%`, accepted accuracy `97.55%`, end-to-end accuracy `85.48%`.
  - **`unknown_test` (`n=85`, DocLayNet OOD):** `38.82%` rejection (`33/85`), `61.18%` false acceptance (`45` misrouted to `Form`), with open-set AUROC `0.8979` (genuine+unknown) / `0.9352` (synthetic+unknown).
- **Known Limitations (Not Production-Ready):** `Invoice` remains entirely synthetic (`0` genuine samples), `Resume` training remains synthetic/placeholder (`Careerflow/ResumeBench` has only `7` real test PDFs), source/template bias persists (`63.49%` 5-class source-held-out transfer on `train`), Unknown rejection is weak under the uncalibrated `0.30` threshold on DocLayNet documents, and public hosting requires upstream dataset license review.
- Classification API (`Phase 1.6`), DistilBERT PII detection, Gemini extraction, RAG, and LangGraph orchestration are not yet implemented.
