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
│   ├── calibrate.py
│   ├── config.py
│   ├── download_data.py
│   ├── evaluate.py
│   ├── expand_data_v3.py
│   ├── features_v3.py
│   ├── improve_v2.py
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
│   ├── test_dataset.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_preprocessing.py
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

- **Current Phase:** Stage 1 **Phases 1.1–1.7.3 Completed** — Local FastAPI Document Classification API remains pinned to SHA-256-verified **Version 2** (`models/v2/`, `models/active_model.json`), while **Phase 1.7.3** trained, calibrated, tuned Unknown rejection on, and froze candidate **Version 3** under `models/v3/` ready for Phase 1.7.4 independent evaluation.
- **Phase 1.7.3 Version 3 Candidate Summary (`models/v3/`, `B_word_char_C2.0` + OOF Sigmoid Calibration + Class Familiarity Consensus):** Evaluated strictly on `1,098` training and `389` development documents (`258` known + `131` Unknown; zero test leakage). On identical development partitions vs. Version 2: known closed-set accuracy rose `92.64% -> 98.06%` (`+5.42 pp`), genuine known accuracy `88.76% -> 97.04%` (`+8.28 pp`), accepted known accuracy `93.83% -> 100.00%` (`+6.17 pp` at `95.35%` acceptance), Unknown rejection `54.96% -> 72.52%` (`+17.56 pp`), open-set dev accuracy `77.12% -> 87.66%` (`+10.54 pp`), and ECE improved `0.0599 -> 0.0078` (with single-source holdout and latency tradeoffs documented in [docs/v3_model_development.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/v3_model_development.md)). Version 2 remains active until Phase 1.7.4 independent evaluation.
- **Phase 1.7.2 Dataset Expansion Summary (`E:/DocuSafe_Data_V3`):** Preserves all `1,402` raw / `1,326` eligible Version 2 documents untouched by reference and adds `825` newly acquired (`796` eligible, `143.07 MiB`) documents across `ICDAR2019-SROIE` (`Receipt`), `FATURA2` (`Invoice`, synthetic template-isolated), `FEC Advisory Opinions` (`Letter`), `U.S. IRS Blank Forms` (`Form`), and `CUAD` / `Panhapich Bank Statements` / `PubLayNet` (`Unknown`), establishing `262` fresh independent test documents (`test_fresh_genuine = 104`, `test_fresh_synthetic = 40`, `unknown_test_fresh = 118`). Genuine `Invoice`, genuine training `Resume`, educational fee receipts, and medical receipts remain documented blockers. See [DATASETS.md](file:///c:/Users/DELL/Desktop/RAG%20Project/DATASETS.md) and [docs/dataset_expansion_plan.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/dataset_expansion_plan.md).
- **Local Integration & Readiness (Phase 1.6):** Implemented modular FastAPI server ([backend/main.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/main.py)) with one-time lifespan verification (`load_verified_predictor`), streaming upload limits (`10 MiB` file / `30 MiB` batch / `5` files / `20` pages / `25 MP` / `100,000` chars / `60s` timeout / `1` concurrent OCR op), magic-byte validation (`PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`), training-consistent normalization + PII masking (`clean_and_mask_text`), temporary file cleanup, and standardized HTTP error handling.
- **Stage 1 Baseline Performance Summary (V2 Active):**
  - Training 5-fold CV accuracy `99.72%` (`macro_f1 = 0.9970`), 3-split source-held-out mean accuracy `61.15%`.
  - Genuine dev validation (`n=95`): closed-set accuracy `97.89%`, log loss `0.1083` (`T=0.1202`), acceptance `90.53%`, accepted accuracy `98.84%`; Synthetic dev validation (`n=89`): `100.00%` acceptance and accuracy; `unknown_val` (`n=51`): rejection `70.59%`.
  - Historical test benchmark (reused V1 splits, not fresh independent validation): `unknown_test` rejection `58.82%` (`41.18%` false acceptance), `test_genuine` acceptance `90.20%` (`98.91%` accepted accuracy), `Careerflow/ResumeBench` `7/7` (`100.00%`).
- **Documented Version 2 Limitations (Functional Local Baseline — Not Production-Certified):**
  - Genuine `Invoice` training and evaluation coverage is unavailable (`Invoice` relies on synthetic data); `Resume` training remains synthetic/placeholder-based with only `7` real test PDFs evaluated.
  - Cross-source generalization remains limited (`61.15%` mean source-held-out accuracy), `unknown_val` rejection is `70.59%` (historical `unknown_test` rejection `58.82%`, false acceptance `41.18%`), and Version 2 lacks fresh independent evaluation on untouched held-out data.
  - Model confidence is an estimated score, not a guarantee of correctness or document authenticity. Authentication, HTTPS, deployment-level rate limiting, monitoring, and upstream dataset license/privacy review are required before any public exposure.
- Stage 2 (DistilBERT PII detection), Stage 3 (Gemini extraction), Stage 4 (RAG), and Stage 5 (LangGraph) are not yet implemented.

## Running the Local Classification API (Phase 1.6)

Start the single-worker local server on `127.0.0.1:8000` (requires `models/active_model.json`, `models/v2/*`, and Tesseract OCR with `eng`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs` (Swagger UI), `http://127.0.0.1:8000/redoc`, `http://127.0.0.1:8000/openapi.json`
- **Endpoints:**
  - `GET /api/v1/health` — Process liveness check
  - `GET /api/v1/ready` — Verifies V2 model SHA-256 integrity and Tesseract `eng` availability (HTTP `503` if unavailable)
  - `GET /api/v1/model/info` — Public classifier metadata, thresholds, supported formats, and limitations
  - `POST /api/v1/classify` — Single multipart upload (`PDF`, `PNG`, `JPG`, `JPEG`, `TIFF`)
  - `POST /api/v1/classify/batch` — Multi-file upload (up to `5` files, `30 MiB` total)
  - `POST /api/v1/classify/text` — JSON raw text classification (`{"text": "..."}`)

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
