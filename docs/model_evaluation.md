
# Model Evaluation

The following results were obtained during model development using fixed evaluation datasets. Models were not retrained or re-evaluated during repository cleanup.

Dataset sources and preparation instructions are available in [DATASETS.md](../DATASETS.md).

## Document Classification

Two classification models were developed and evaluated:

- **V2 (Active):** TF-IDF with temperature-scaled Logistic Regression, similarity-based unknown document rejection and structural validation.
- **V3 (Experimental):** Word and character-level TF-IDF with calibrated Linear SVM.

### Performance Comparison

| Metric | V2 (Active) | V3 (Experimental) |
|---|---:|---:|
| Historical open-set accuracy (373 documents) | **80.70%** | 62.47% |
| Historical genuine document accuracy | 89.22% | **90.20%** |
| Historical synthetic document accuracy | **86.02%** | 50.00% |
| Historical unknown rejection | **58.82%** | 56.47% |
| Independent open-set accuracy (262 documents) | 51.15% | **90.84%** |
| Independent genuine document accuracy | 68.27% | **100.00%** |
| Independent synthetic invoice accuracy | 32.50% | **100.00%** |
| Independent unknown rejection | 42.37% | **79.66%** |
| Average CPU inference time | **22.40 ms** | 34.68 ms |

### Model Selection

V2 remains the default model because V3 showed a significant performance regression on historical synthetic documents despite performing better on the independent dataset.

Structural validation was added to V2 to reduce incorrect high-confidence predictions. It eliminated 21 incorrect Letter-to-Form predictions on the independent test set and improved accepted prediction accuracy from 46.67% to 52.83%. Overall open-set accuracy remained unchanged.

## PII Detection

A DistilBERT model was fine-tuned for nine PII categories using Google Colab.

| Training Configuration | Value |
|---|---|
| Base model | DistilBERT Base Cased |
| Parameters | 65.2 million |
| Training documents | 19,943 |
| Epochs | 2 |
| Effective batch size | 16 |
| Learning rate | 5e-5 |
| Hardware | NVIDIA Tesla T4 |
| Training time | Approximately 35 minutes |

### Validation Results

Evaluated on 3,464 synthetic documents.

| Model | Precision | Recall | Micro-F1 |
|---|---:|---:|---:|
| Regex and checksum baseline | 88.17% | 26.79% | 41.09% |
| DistilBERT (5,000 training samples) | 88.26% | 92.20% | 90.18% |
| DistilBERT (full training dataset) | **90.93%** | **94.32%** | **92.59%** |

### Independent Test Results

| Test Dataset | Documents | Precision | Recall | Micro-F1 |
|---|---:|---:|---:|---:|
| Combined — neural model | 6,214 | 78.57% | 83.70% | 81.05% |
| Combined — hybrid detector | 6,214 | 78.82% | 83.83% | 81.25% |
| In-domain | 4,095 | 91.97% | 94.77% | 93.35% |
| Unseen templates | 381 | 75.53% | 86.98% | 80.85% |
| Unseen dataset source | 963 | 60.35% | 58.10% | 59.21% |
| Indian PII stress test | 775 | 28.89% | 42.37% | 34.35% |

The hybrid detector combines neural predictions with rule-based validation for structured identifiers.

The application uses an extended document-aware detector with layout-based improvements. This profile was functionally tested but has not received a separate aggregate F1 benchmark.

## OCR Evaluation

OCR preprocessing was evaluated using synthetic scans with controlled image degradation.

| Scan Condition | Character Error Rate Before | After |
|---|---:|---:|
| Clean scan | 0.0% | 0.0% |
| Low resolution | 0.4% | 0.4% |
| Uneven illumination | 21.6% | 0.0% |
| Skewed document | 52.7% | 0.0% |
| Image noise | 14.3% | 0.0% |

Quality-aware preprocessing improves selected degraded scans while avoiding unnecessary processing of clean documents.

These results are limited to synthetic test images.

## Runtime Performance

| Operation | Measured Time |
|---|---:|
| Document classification (V2) | 22.40 ms |
| PII inference (warm CPU average) | 226.4 ms |
| Digital PDF redaction preparation | 412 ms |
| Digital PDF redaction and verification | 114 ms |
| Document indexing | 348–352 ms |
| Semantic search | 122 ms |
| Gemini structured extraction | 1.9–4.2 s |
| Gemini document Q&A | 2.8–4.7 s |

Results reflect the original evaluation environment and may vary across hardware and deployment platforms.

## Application Testing

The repository contains 49 pytest files with 250 test functions covering classification, PII detection, redaction, authentication, RAG, AI agents, frontend integration and deployment configuration.

Recent cleanup verification:

- Configuration, UI and model provisioning subset: 35 passed, 1 failed.
- Additional module tests: 25 passed, 6 setup errors.

The failure and setup errors were associated with unavailable local PostgreSQL and an existing database startup exception-handling issue. Full regression testing was not repeated during documentation cleanup.

## Limitations

- Classification performance varies across unseen document sources.
- PII detection performs substantially better on in-domain data than unfamiliar templates and datasets.
- Indian identifier detection, particularly Aadhaar and PAN, requires further improvement.
- PII evaluation is based on synthetic datasets.
- OCR benchmarks do not cover handwriting or complex real-world camera distortions.
- Automated PII detection does not guarantee complete anonymization.
- Permanent redaction verification applies only to approved regions.
- The application is an academic portfolio project, not a certified production privacy solution.
