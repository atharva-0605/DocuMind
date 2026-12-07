# DocuSafe AI — Development Roadmap

> **Scope:** Non-commercial academic and portfolio project (six-stage technical roadmap unchanged; **Stage 1 OFFICIALLY CLOSED with `PARTIAL GO`** after final closure verification across Phases 1.1–1.7.4: Version 2 retained active, Version 3 preserved as verified candidate, `58`-test suite & live rollback/hardening checks passing, ready for Stage 2).

## Stage 1 — Machine Learning

- [x] Phase 1.1: Project initialization.
- [x] Phase 1.2: Dataset selection and acquisition.
- [x] Phase 1.3: OCR, preprocessing and data splitting.
- [x] Phase 1.4: TF-IDF and model training.
- [x] Phase 1.5: Evaluation, calibration and Unknown detection.
- [x] Phase 1.5.1: Model reliability, temperature calibration and multi-signal Unknown detection.
- [x] Phase 1.6: Model persistence and classification API.
- [x] Phase 1.7.1: Failure analysis and targeted dataset research.
- [x] Phase 1.7.2: Dataset expansion and preprocessing.
- [x] Phase 1.7.3: Version 3 model development.
- [x] Phase 1.7.4: Fresh evaluation, API integration and backend hardening.

## Stage 2 — Deep Learning (Sensitive Information Detection)

- [x] Phase 2.1: Project initialization, entity schema and dataset research.
- [x] Phase 2.2: Dataset acquisition and organization.
- [x] Phase 2.3: Data preprocessing, tokenization and label alignment.
- [x] Phase 2.4: Baseline development and DistilBERT fine-tuning *(PARTIAL GO — Colab FP32 full DistilBERT imported & verified locally: `92.59%` micro-F1, `11/14` targets passed, `87` tests passing; `PERSON`/`EMAIL`/`PASSPORT` recall gaps & independent Phase 2.5 test pending)*.
- [x] Phase 2.5: Model evaluation and reliability improvement *(PARTIAL GO — `hybrid_default` selected across all 4 frozen independent test partitions (`6,214` docs): `93.35%` in-domain, `80.85%` template-heldout, `59.21%` exact / `83.89%` partial source-heldout, `34.35%` canonical / `100%` UPI Indian stress; synthetic & unseen-domain limits remain)*.
  - [x] Phase 2.5.1: Detailed validation error analysis *(GO — exact CPU FP32 reproduction `0.925892` micro-F1 `0.0` delta, 9-entity & taxonomy reconciliation, source/window/confidence/baseline diagnostics & P0–Deferred plan complete)*.
  - [x] Phase 2.5.2: Essential reliability improvements *(GO — selective hybrid EMAIL boundary repair `+4.36 pp` F1, Luhn+IIN CREDIT_CARD `+5.32 pp` F1, IBAN mod-97, Verhoeff Aadhaar/PAN/UPI support, `0.34 ms/doc` overhead, harmful merges/unconstrained regexes rejected)*.
  - [x] Phase 2.5.3: Independent evaluation and final closure *(PARTIAL GO — single-pass 6,214-doc evaluation confirms `hybrid_default` over original neural on all 4 partitions & acceptance criteria with `1.39 ms/doc` overhead; ready for Phase 2.6 masking/redaction)*.
- [x] Phase 2.6: Sensitive information masking and redaction *(GO — implemented [masking.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/masking.py) supporting `entity_replacement`, `partial_masking`, and `complete_redaction` across all 9 canonical categories + `AADHAAR`/`PAN`/`UPI_ID`, selective category filtering, `reviewed_spans` corrections, uncertain-span default masking, singleton model caching, neural fallback, and privacy-safe metadata; verified with 6 unit/smoke tests and local CPU smoke runs in 85–140 ms; see [docs/stage2_phase_2_6_masking.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_6_masking.md))*.
- [x] Phase 2.7: FastAPI integration, testing and documentation *(Stage 2 Closed with `PARTIAL GO` — integrated `/api/v1/pii/ready`, `/api/v1/pii/detect`, `/api/v1/pii/mask`, and unified `/api/v1/documents/process` with dual raw/cleaned extraction, singleton CPU DistilBERT caching, bounded single-slot semaphore + reaper cleanup, `Cache-Control: no-store`, and Swagger `/docs`; Stage 1 `v2` & checksums intact, `production_approved = false`; see [docs/stage2_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_closure.md))*.
- [x] Phase 2.8: Real-world document reliability fix *(PARTIAL GO — added baseline-clustered/gutter-split PyMuPDF layout reading-order extraction in [document_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/document_service.py), opt-in `hybrid_document_aware` contextual `PERSON`/`ID_NUMBER` rules and conservative fee/scheme/institution FP suppression in [contextual.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/pii/contextual.py), and explicit `review_reasons` safety signaling while keeping frozen `hybrid_default` (`81.25%`) and Stage 1 `v2` untouched; see [docs/stage2_phase_2_8_reliability.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage2_phase_2_8_reliability.md))*.

## Stage 3 — Generative AI

- [x] Phase 3.1: Gemini and LangChain integration *(GO — added `ml/genai/` with opt-in `GenAISettings` disabled by default, LangChain + `gemini-3.5-flash-lite` structured client replacing deprecated `gemini-2.5-flash`, two-stage privacy sanitization + SHA-256 authorization gate, and semantic fallback; `5` mocked tests + live Gemini API verification on `Receipt`/`Invoice`/`Unknown` + Stage 1 accepted bypass passed with zero PII/key leaks; see [docs/stage3_phase_3_1_genai_init.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_phase_3_1_genai_init.md))*.
- [x] Phase 3.2: Structured information extraction *(GO — implemented document-specific Pydantic schemas (`Invoice`, `Receipt`, `Resume`, `Letter`, `Form`) and `DocumentExtractionService` in [extractor.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/extractor.py) with Decimal-precision normalization, placeholder preservation, grounded evidence verification, `Unknown` rejection, and privacy/auth gating; verified across mocked suites and live `gemini-3.5-flash-lite` calls on all 5 categories + educational fee receipt; see [docs/stage3_phase_3_2_extraction.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_phase_3_2_extraction.md))*.
- [x] Phase 3.3: Document validation and summarization *(GO — implemented deterministic `Decimal` arithmetic, rounding tolerance, date-consistency, required-field, and field-level evidence verification in [validator.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/validator.py), plus privacy-gated combined-payload `DocumentSummaryService` in [summarizer.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/summarizer.py); verified across deterministic/mocked test scenarios and live `gemini-3.5-flash-lite` summaries with zero leaks and `GENAI_ENABLED=false` restored; see [docs/stage3_phase_3_3_validation_summary.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_phase_3_3_validation_summary.md))*.
- [x] Phase 3.4: Semantic fallback and privacy-aware workflow integration *(GO — fixed Form missing-required-field `incomplete` status precedence in [validator.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/validator.py), implemented resumable `DocumentAnalysisService` in [workflow.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/genai/workflow.py) with Checkpoint A & B gates, explicit category confirmation, single-pass local inference, bounded transient state, and partial-result preservation; verified across 7 integrated mocked scenarios and 2 live `gemini-3.5-flash-lite` end-to-end fictional runs with zero leaks; see [docs/stage3_phase_3_4_workflow.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_phase_3_4_workflow.md))*.
- [x] Phase 3.5: Stage 3 FastAPI integration, final verification, and Stage 3 closure *(Stage 3 Closed with `PARTIAL GO` — integrated `/api/v1/genai/ready` and `/api/v1/analysis/*` resumable privacy-gated workflow endpoints in [analysis.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/analysis.py) & [genai_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/genai_service.py) with `X-Workflow-Token` scoped SHA-256 verification, 16-session cap, 900s TTL expiration, concurrent duplicate `409` rejection, server-side Checkpoint A/B hash binding, `Cache-Control: no-store`, Swagger `/docs` flow, mocked API suite + live `uvicorn` end-to-end `gemini-3.5-flash-lite` fictional receipt verification with `0` leaks and `GENAI_ENABLED=false` preserved; see [docs/stage3_closure.md](file:///c:/Users/DELL/Desktop/RAG%20Project/docs/stage3_closure.md))*.

## Stage 4 — RAG

- [ ] Phase 4.1: Chunking and embeddings.
- [ ] Phase 4.2: Vector database and retrieval.
- [ ] Phase 4.3: Document Q&A with citations.

## Stage 5 — Agentic AI

- [ ] Phase 5.1: AI service tools.
- [ ] Phase 5.2: LangGraph conditional workflow.
- [ ] Phase 5.3: Workflow integration and testing.

## Stage 6 — Full-Stack Development

- [ ] Phase 6.1: Backend integration.
- [ ] Phase 6.2: Database, authentication and security.
- [ ] Phase 6.3: React frontend.
- [ ] Phase 6.4: Docker and cloud deployment.
