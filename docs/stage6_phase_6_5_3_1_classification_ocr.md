# Phase 6.5.3.1 — Document Classification & OCR Improvements

## 1. Objective

Improve reliability across two targeted areas while keeping Stage 1 V2 (`v2`), Stage 2 PII (`distilbert`), Stage 3 GenAI, Stage 4 pgvector RAG, Stage 5 LangGraph/ADK, PostgreSQL schemas, and the finalized Phase 6.5.2 light-theme UI intact:

1. **Letter / Resume & Letter / Form Classification Reliability**: Add lightweight, generalizable multi-signal structural evidence checks that preserve frozen V2 outputs while catching structural contradictions and ambiguous documents.
2. **Quality-Aware OCR & Adaptive Image Preprocessing**: Preserve native PyMuPDF text extraction for digital PDFs while adding CPU-lightweight image quality assessment and bounded (at most 1 retry) preprocessing for degraded scans and images.

---

## 2. Classification Investigation & Structural Evidence Solution

### Root-Cause Findings
Evaluating the frozen Stage 1 V2 TF-IDF + Logistic Regression model (`models/v2`) on separate validation splits (`E:\DocuSafe_Data_V3`) revealed:
- On `val_additional_known` (`Letter`, `n=15`, modern regulatory correspondence), V2 predicted **14/15 as `Form`** at high confidence (`0.87–0.99`) and `1/15` as `Unknown (candidate=Letter)`.
- Structural analysis across validation splits (`Form n=40`, `Resume n=28`, `Unknown n=131`) confirmed strong separation between correspondence structure (salutations, closings, subject headers, correspondence prose), CV section structure (standalone `EDUCATION`, `EXPERIENCE`, `SKILLS`, `PROJECTS` headers + timelines), and fillable form directives (checkboxes, `"for official use only"`, form headers).

### Implemented Controls (`ml/structural.py` & `ml/rejection.py`)
- Added `analyze_document_structure(text) -> StructuralAssessment` and `evaluate_structural_conflict(candidate_class, accepted, assessment)` in `ml/structural.py`.
- Wired `structural_checks_enabled: bool = True` into `ml/rejection.py::predict_documents()`:
  - **Preserves original frozen V2 outputs** (`candidate_known_class`, `estimated_confidence`, `probabilities`, `rejection_reasons`).
  - Rejects to `Unknown` (`manual_review_recommended = True`) when ML predicts `Form` or `Resume` on documents with strong correspondence (`Letter`) structure and missing `Form`/`Resume` structure, or predicts `Letter` on strong CV (`Resume`) hierarchy without correspondence structure.
  - Flags co-occurring Letter + Resume structure with `structural_conflict_detected = True` and routes into Stage 3 semantic fallback + human confirmation (`ml/genai/workflow.py`) without altering any model weights.

### Before vs. After Classification Evaluation (`E:\DocuSafe_Data_V3`, Frozen V2)

Metric definitions & exact overlap:
- **Coverage**: `accepted / total` (`1 - overall_rejection_rate`).
- **Overall Rejection Rate**: `rejected / total` (`final_label == "Unknown"`, comprising both true `Unknown` documents and known-class abstentions).
- **Accepted Prediction Accuracy**: `correct_accepted / accepted`.
- **`Unknown`-Class Rejection Rate**: `rejected_true_unknown / total_true_unknown`.
- **Manual Review Rate**: `manual_review_recommended / total`. Note the exact subset relationship `rejected ⊆ manual_review_recommended`: every rejected document requires manual review, plus accepted documents with estimated score `< 0.85` (`review_confidence_threshold`) or `structural_conflict_detected == True`.
  - *Fresh (`n=262`) overlap*: Baseline `109` manual reviews = `82` rejected + `27` accepted `< 0.85`. Structural V2 `127` manual reviews = `103` rejected + `24` accepted `< 0.85` (`3` of the `21` newly rejected `Letter -> Form` docs were already in `< 0.85` manual review, and `18` were previously high-confidence false accepts).
  - *Historical (`n=373`) overlap*: Both versions `97` manual reviews = `78` rejected + `19` accepted `< 0.85`.

| Split / Metric | Baseline V2 (`structural_checks_enabled=False`) | Structural-Enhanced V2 (`structural_checks_enabled=True`) |
|---|---:|---:|
| **Validation `val_additional_known` Letter (`n=15`) wrong accepts** | `14` | **`0`** (`0` correct lost) |
| **Fresh Held-Out (`n=262`) End-to-End Accuracy** | `134/262` (`51.15%`) | `134/262` (`51.15%`) |
| **Fresh Held-Out Coverage (`accepted / total`)** | `180/262` (`68.70%`) | `159/262` (`60.69%`) |
| **Fresh Held-Out Overall Rejection Rate (`rejected / total`)** | `82/262` (`31.30%`) | `103/262` (`39.31%`) |
| **Fresh Held-Out Accepted Prediction Accuracy (`acc_ok / accepted`)** | `84/180` (`46.67%`) | **`84/159` (`52.83%`, `+6.16%`)** |
| **Fresh Held-Out Wrong Accepted Predictions** | `96` | **`75`** (`-21`) |
| **Fresh Held-Out Letter -> Form Wrong Accepts** | `21` | **`0`** |
| **Fresh Held-Out `Unknown`-Class Rejection (`n=118`)** | `50/118` (`42.37%`) | `50/118` (`42.37%`) |
| **Fresh Held-Out Manual Review Rate (`rejected + <0.85`)** | `109/262` (`41.60%`) | `127/262` (`48.47%`) |
| **Fresh Form / Invoice / Receipt Accepted Correct** | `30/30` / `13/40` / `37/44` | `30/30` / `13/40` / `37/44` (**0 regressions**) |
| **Historical Held-Out (`n=373`) End-to-End Accuracy** | `301/373` (`80.70%`) | `301/373` (`80.70%`) |
| **Historical Held-Out Coverage / Rejection / Accepted Acc.** | `295/373` (`79.09%`) / `78/373` (`20.91%`) / `251/295` (`85.08%`) | `295/373` (`79.09%`) / `78/373` (`20.91%`) / `251/295` (`85.08%`) (**0 regressions**) |
| **Historical Held-Out Manual Review / `Unknown` Rejection (`n=85`)** | `97/373` (`26.01%`) / `50/85` (`58.82%`) | `97/373` (`26.01%`) / `50/85` (`58.82%`) |
| **Historical Held-Out Letter & Resume (`n=37` each)** | `37/37` / `37/37` | `37/37` / `37/37` |
| **CPU Latency per Document** | `5.65–12.89 ms/doc` | `5.98–18.09 ms/doc` (`+0.33 to +5.20 ms/doc`) |

### Remaining Stage 1 V2 Generalization Limitations
- Stage 1 (`models/v2`) weights and vocabulary were intentionally left frozen without retraining; therefore, structural conflict guards prevent silent misclassifications by routing conflicted cases to `Unknown` + `manual_review_recommended = True` (and Stage 3 semantic fallback + human confirmation), rather than autonomously predicting a positive class.
- Consequently, fresh held-out `Letter` end-to-end auto-acceptance remains `4/30` (`13.33%`), fresh `Invoice` accuracy remains `13/40` (`32.50%`), and fresh `Unknown` rejection remains `50/118` (`42.37%`).

---

## 3. Quality-Aware OCR & Adaptive Image Preprocessing

### Implemented Pipeline (`ml/ocr_quality.py` & `backend/services/document_service.py`)
- **Digital PDFs (`native_pdf`)**: Native PyMuPDF text extraction runs unchanged with `ocr_quality_report = None`.
- **Single-Pass Confidence Extraction**: Scanned PDF pages, `PNG`/`JPG` images, and `TIFF` frames invoke Tesseract TSV once (`--psm 3 tsv`) to reconstruct reading order and compute per-word OCR confidence (`mean_confidence`, `low_conf_word_ratio`, `key_token_count`, `alpha_word_count`, `composite_score`) while preserving unit-test `_run_tesseract` monkeypatch compatibility.
- **CPU-Lightweight Quality Assessment (`assess_image_quality`)**: Uses Pillow, NumPy, and SciPy (`laplace`, `median_filter`, `gaussian_filter`, coarse-to-fine projection skew) to flag `low_resolution`, `blurred_text`, `low_contrast`, `excessive_darkness`, `excessive_brightness`, `skewed_orientation`, and `excessive_noise`.
- **Bounded Selective Retry**: Clean scans (`not quality.flags` and strong baseline OCR) perform **0 retries**. Degraded or weak scans run **at most 1 bounded retry** on an in-memory copy using only indicated transforms (`upscale`, `deskew`, `denoise`, `illumination_normalize`, `contrast_stretch`, `sharpen`), and `should_accept_enhanced_ocr` chooses enhanced text only when confidence, readable structure, and key tokens (`dates`, `currency`, `IDs`, `emails`) actually improve or recover sparse text.

### Synthetic Ground-Truth OCR Benchmark Scope & Limitations

> [!NOTE]
> The CER/WER and CPU timing benchmark below evaluates **synthetic ground-truth PNG documents** rendered with Windows TrueType fonts (`arial.ttf`/`calibri.ttf`) and programmatic corruptions (downscaling, Gaussian blur, linear contrast compression, sinusoidal dark shading, `4.5°` rotation, and 3% salt-and-pepper impulses). Real-world camera captures or legacy physical scans with perspective keystone distortion, heavy stains, handwritten overlays, or sub-`50px` tiny fonts were not independently benchmarked; for such inputs, `should_accept_enhanced_ocr` retains baseline text on ties/regressions and surfaces `potentially_unreliable_ocr` warnings in UI/API responses.

| Synthetic Scan Case | Detected Flags | Operations Selected | Baseline -> Selected CER | Baseline -> Selected WER | Conf (`base -> sel`) | Retry / Outcome | Total CPU Time |
|---|---|---|---:|---:|---:|---|---:|
| `clean_scan` | `[]` | `[]` | `0.000 -> 0.000` | `0.000 -> 0.000` | `95.71 -> 95.71` | `False` (`baseline_clean_no_retry`) | `880 ms` (`base 769 ms`) |
| `low_res` (`720x520`) | `['low_resolution']` | `[]` | `0.004 -> 0.004` | `0.053 -> 0.053` | `90.73 -> 90.73` | `False` (`baseline_clean_no_retry`) | `1287 ms` |
| `blurred` | `['blurred_text']` | `['sharpen']` | `0.000 -> 0.000` | `0.000 -> 0.000` | `95.13 -> 95.13` | `True`, retained baseline | `2064 ms` |
| `low_contrast` | `['low_contrast']` | `['illumination_normalize', 'contrast_stretch']` | `0.000 -> 0.000` | `0.000 -> 0.000` | `95.80 -> 95.80` | `True`, retained baseline | `2005 ms` |
| `dark_uneven` | `['low_contrast', 'excessive_darkness']` | `['illumination_normalize', 'contrast_stretch']` | `0.216 -> 0.000` | `0.391 -> 0.000` | `82.48 -> 95.74` | `True`, **accepted** | `2482 ms` |
| `skewed_4.5deg` | `['skewed_orientation']` | `['deskew']` | `0.527 -> 0.000` | `0.419 -> 0.000` | `87.99 -> 95.70` | `True`, **accepted** | `1883 ms` |
| `noisy_salt_pepper` | `['excessive_noise']` | `['denoise']` | `0.143 -> 0.000` | `0.403 -> 0.000` | `77.76 -> 94.73` | `True`, **accepted** | `1857 ms` |

---

## 4. Backend & Minimal Frontend Integration

- Added backwards-compatible optional structural and OCR quality metadata fields across `backend/schemas.py`, `backend/services/classification_service.py`, `backend/services/pii_service.py`, `backend/services/genai_service.py`, `backend/services/rag_service.py`, `backend/services/agent_service.py`, `ml/genai/workflow.py`, `ml/agents/schemas.py`, and `ml/agents/tools.py`.
- Added shared UI helper `render_quality_and_structural_advisories` in `frontend/components/cards.py` and wired it into `classification.py`, `privacy.py`, `analysis.py`, `library.py`, and `agent.py`, preserving the Phase 6.5.2 light theme while displaying status badges (`Low Document Quality`, `OCR Preprocessing Applied`, `Potentially Unreliable OCR`, `Conflicting Structural Evidence`, `Manual Review Recommended`) and a collapsed technical details expander when relevant.

---

## 5. Verification Results

- **Focused Verification Pytest Run**: `tests/test_stage6_classification_ocr_improvements.py` (`6`), `tests/test_v2_reliability.py` (`4`), `tests/test_stage6_frontend.py` (`5`), `tests/test_stage6_integration.py` (`4`), `tests/test_api.py` (`6`) -> **`25 passed`** in `101.19s` (plus re-verified `tests/test_stage6_classification_ocr_improvements.py` -> **`6 passed`** in `22.53s` after final `document_service.py` adjustment).
- **Updated API Hardening Suite (`tests/test_api_hardening.py`)**: Updated outdated unauthenticated calls to use isolated registered Bearer sessions while retaining explicit `401 AUTHENTICATION_REQUIRED` checks and all ASGI limit / timeout / semaphore / subprocess kill / live uvicorn assertions -> **`7 passed`** in `78.14s` (with local PostgreSQL running).
- **Authenticated FastAPI Endpoint Smoke Check**: `POST /api/v1/classify/text`, `POST /api/v1/classify` (skewed PNG scan & native digital PDF bypass) verified returning `200 OK` with structural and OCR quality metadata.
- **Active Defaults Confirmation**: `ml/rejection.py::predict_documents` defaults `structural_checks_enabled: bool = True` across all callers (`classification_service.py`, `pii_service.py`, `rag_service.py`, `ml/genai/workflow.py`, `ml/agents/tools.py`) with `models/active_model.json` pointing to `v2`, and `backend/services/document_service.py` runs `_extract_ocr_page_with_quality_awareness` on all scanned PDF/image/TIFF inputs while keeping native digital PDFs untouched.
- **Dependency & Frozen Model Checks**: `pip check` passed (`No broken requirements found`); `load_verified_predictor(models/v2)` integrity checksums verified intact (`v2`).

