# DocuSafe AI — Stage 4 Closure Report (Phases 4.1–4.5)

**Phase 4.5 Decision:** `GO`  
**Overall Stage 4 Decision:** `PARTIAL GO` *(Working end-to-end localhost RAG pipeline integrated with FastAPI, local MiniLM 384-D embeddings, PostgreSQL 16 + pgvector 0.8.6, Stage 1–2 classification/masking, and privacy-gated `gemini-3.5-flash-lite` Q&A; non-production local-dev session scope with `RAG_ENABLED=false`, `GENAI_ENABLED=false`, and `production_approved=false`)*  
**Stage 5 Readiness:** **Ready for Stage 5 (Agentic AI)** when explicitly requested.

---

## 1. Stage 4 Architecture Overview (Phases 4.1–4.5)

- **Phase 4.1 — Privacy-Safe Document Chunking ([config.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/config.py), [schemas.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/schemas.py), [chunking.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/chunking.py)):**
  - Configured `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`, `min_chunk_chars=20`, `max_chunks_per_document=256`, `max_chunking_chars=100,000`), reusing Stage 2 `hybrid_document_aware` PII masking and `ExtractedDocument.raw_page_texts` without inventing missing pages or offsets.
- **Phase 4.2 — Local CPU Embedding Generation ([embeddings.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/embeddings.py)):**
  - Pinned offline `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384-D normalized vectors, `batch_size=8`, `cpu_threads=2`, `max_seq_length=256` token-limit guard preventing silent truncation).
- **Phase 4.3 — PostgreSQL 16 + pgvector Persistence ([database.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/database.py), [repository.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/repository.py), [indexing.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/indexing.py)):**
  - Local PostgreSQL `16.16` + `pgvector 0.8.6` (`E:\DocuSafe_PG16`, `127.0.0.1:5432`) storing `documents` and `document_chunks` (`VECTOR(384)`, `ON DELETE CASCADE`, owner-scoped `(owner_id, content_hash)` duplicate check, filename sanitization, exact `<=>` cosine search).
- **Phase 4.4 — Retrieval & Grounded Question Answering ([retrieval.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/retrieval.py), [qa.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/qa.py)):**
  - Owner-scoped pgvector retrieval (`top_k=5`, `min_score=0.30`, `max_context_chars=6000`, overlap trimming, `scores_calibrated=False`), two-step privacy gate (`prepare_qa_request` -> `authorize_qa_request` -> `answer_authorized_question`), `<RETRIEVED_CONTEXT_UNTRUSTED>` injection escaping, filename omission from outbound prompts, deterministic `chunk_id`/`document_id`/quote citation verification with fabrication downgrade to `insufficient_evidence`, conflict disclosure, and graceful `unavailable` degradation.
- **Phase 4.5 — FastAPI Integration & Security Hardening ([rag.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/rag.py), [rag_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/rag_service.py), [schemas.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/schemas.py), [main.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/main.py)):**
  - Exposed 10 `/api/v1/rag/*` endpoints under bounded `ocr_semaphore`/`pii_semaphore`/`rag_semaphore`/`genai_semaphore` execution, `Cache-Control: no-store`, pre-parser body caps, and fault isolation guaranteeing PostgreSQL or RAG unavailability never disrupts Stage 1–3 routes.

---

## 2. Implemented RAG FastAPI Endpoints

| Method & Path | Purpose | Auth / Controls |
|---|---|---|
| `GET /api/v1/rag/ready` | Sanitized RAG, MiniLM, DB & GenAI readiness | Zero secrets/DSNs exposed; HTTP `200` when disabled cleanly (`RAG_ENABLED=false`), `503` if enabled & DB/model degraded |
| `POST /api/v1/rag/session` | Open protected local-dev session | Server generates `session_id`, `owner_id` (`dev_owner_*`), and single-disclosure token; stores SHA-256 digest only |
| `POST /api/v1/rag/documents` | Upload, extract, classify, mask, chunk, embed & index | Requires `X-RAG-Session-ID` + `X-RAG-Session-Token`; reports duplicates (`is_duplicate`) |
| `GET /api/v1/rag/documents` | List indexed documents in owner scope | Derived strictly from verified server session `owner_id` |
| `GET /api/v1/rag/documents/{document_id}` | Inspect indexed document metadata | Returns `404` when missing or owned by another session |
| `DELETE /api/v1/rag/documents/{document_id}` | Delete document + cascaded chunks/embeddings | Cascades `document_chunks` & invalidates pending Q&A preparations referencing `document_id` |
| `POST /api/v1/rag/search` | Owner-scoped local semantic search | Exact pgvector `<=>` search without external LLM calls |
| `POST /api/v1/rag/qa/prepare` | Retrieve evidence & prepare privacy-reviewed payload | Stage 2 PII masks question; omits identifying filenames; returns `preparation_id` & `payload_sha256` |
| `POST /api/v1/rag/qa/{preparation_id}/authorize` | Authorize exact `expected_payload_sha256` -> grounded Gemini Q&A | Single-use concurrency lock (`409`), tamper block (`409`), cross-owner block (`403`), insufficient-evidence Gemini skip |
| `DELETE /api/v1/rag/qa/{preparation_id}` | Cancel pending Q&A preparation | Releases preparation state unless currently in flight (`409`) |

---

## 3. Session Security, Owner Isolation & Persistence Policy

- **No Caller-Trusted `owner_id`:** Request schemas set `extra="forbid"` and omit `owner_id`; every operation derives `owner_id` solely from the verified `(X-RAG-Session-ID, X-RAG-Session-Token)` pair compared in constant time (`hmac.compare_digest`) against stored SHA-256 digests.
- **Bounded & Single-Use Guarantees:** Max `16` concurrent sessions (`TTL=1800s`), max `16` Q&A preparations per session, per-preparation `asyncio.Lock` + `in_flight`/`consumed` flags rejecting duplicate or concurrent authorizations (`409 Conflict`).
- **Temporary-Owner Cleanup Policy (Local-Dev Boundary):** `POST /api/v1/rag/session` provides local-development session isolation, **not** production user authentication. Because session token digests live in bounded server memory rather than a Stage 6 user account database, orphaned `dev_owner_*` documents cannot be reclaimed by passing an old `owner_id` after restart and are automatically purged from PostgreSQL on session expiration, LRU eviction, or clean shutdown. True multi-session persistence across application restarts is explicitly deferred to **Stage 6**.

---

## 4. Database Setup & Swagger Testing Sequence

1. **Start Local PostgreSQL 16 + pgvector:**
   ```powershell
   & "E:\DocuSafe_PG16\pgsql\bin\pg_ctl.exe" -D "E:\DocuSafe_PG16\data" -l "E:\DocuSafe_PG16\postgres.log" start
   ```
2. **Initialize Schema (when needed):** `.\.venv\Scripts\python.exe -m ml.rag.database`
3. **Start Local API Server (with temporary RAG/GenAI env for manual verification only):**
   ```powershell
   $env:RAG_ENABLED="true"; $env:GENAI_ENABLED="true"
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```
4. **Swagger UI (`http://127.0.0.1:8000/docs`):**
   - `GET /api/v1/rag/ready` -> confirm `status="ready"`
   - `POST /api/v1/rag/session` -> copy `session_id` and `session_access_token`
   - Pass `X-RAG-Session-ID` and `X-RAG-Session-Token` on:
     - `POST /api/v1/rag/documents` (upload PDF/image)
     - `GET /api/v1/rag/documents`
     - `POST /api/v1/rag/search`
     - `POST /api/v1/rag/qa/prepare` -> review `proposed_outbound_payload`, copy `preparation_id` & `payload_sha256`
     - `POST /api/v1/rag/qa/{preparation_id}/authorize` -> supply `approved: true` and `expected_payload_sha256`
     - `DELETE /api/v1/rag/documents/{document_id}` -> confirm removal (`GET /documents/{document_id}` returns `404`)
5. **Restore Defaults & Stop PostgreSQL Cleanly:**
   ```powershell
   Remove-Item Env:RAG_ENABLED, Env:GENAI_ENABLED -ErrorAction SilentlyContinue
   & "E:\DocuSafe_PG16\pgsql\bin\pg_ctl.exe" -D "E:\DocuSafe_PG16\data" stop -m fast
   ```

---

## 5. Verification Summary & Known Limitations

- **Unit & Integration Suites:** Stage 1–4 suites verify chunking, local MiniLM embeddings, live pgvector operations, retrieval/Q&A safety, and FastAPI RAG endpoints cleanly (`tests/test_stage4_rag_chunking.py`, `tests/test_stage4_rag_embeddings.py`, `tests/test_stage4_rag_pgvector.py`, `tests/test_stage4_rag_qa.py`, `tests/test_stage4_rag_api.py`).
- **Live E2E Server (`uvicorn` + PostgreSQL 16.16 + `gemini-3.5-flash-lite`):** Verified full upload/OCR/Stage-1/Stage-2/embedding/pgvector/search/prepare/authorize/citation-check/delete lifecycle cleanly across fictional PDFs (`upload_receipt_ms=351.82`, `upload_invoice_ms=348.33`, `search_ms=122.27`, `qa_prepare_ms=226.09`, live Gemini calls `2837.07 ms` and `4702.57 ms`, insufficient-evidence fast-path `generation_time_ms=0.0`, combined `uvicorn` server RSS `1069.13 MiB` / `1071.61 MiB` total tree with Stage 1, Stage 2, and Stage 4 models loaded).
- **Known Limitations:** Ephemeral local-dev sessions only (no Stage 6 user DB auth or cross-restart persistent ownership); exact `<=>` scan without HNSW/IVFFlat or reranking; uncalibrated similarity scores (`scores_calibrated=False`); citation validation checks retrieved masked text rather than external factual truth; all Stage 1–4 model weights remain unmodified (`RAG_ENABLED=false`, `GENAI_ENABLED=false`, `production_approved=false`).
