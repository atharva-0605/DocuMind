# Stage 6 — Phase 6.2: Authentication and Persistent Storage

> **Status:** Complete (`GO` — PostgreSQL + Argon2id user authentication, opaque SHA-256 digested Bearer sessions, persistent document history, cross-user ownership isolation across Stages 3–5, and live Streamlit UI integration verified; `production_approved = false`, `GENAI_ENABLED=false`, `RAG_ENABLED=false`, `AGENT_ENABLED=false`, `ADK_ENABLED=false`, `ALLOW_LEGACY_DEV_SESSIONS=false`).

## 1. PostgreSQL Schema Extensions (Versioned & Non-Destructive)

Updated [database.py](file:///c:/Users/DELL/Desktop/RAG%20Project/ml/rag/database.py) (`initialize_database_schema` and `get_applied_migrations`) with repeatable, transactional schema migrations (`schema_migrations`):

- **Migration `v1` (`stage4_documents_and_chunks`):** Preserves existing `documents` and `document_chunks` (`VECTOR(384)`) non-destructively.
- **Migration `v2` (`stage6_auth_users_sessions_and_history`):**
  - `users`: `user_id` (`UUID` PK), `full_name`, `email`, `normalized_email` (`UNIQUE`), `password_hash` (Argon2id), `account_status` (`active` | `disabled`), `preferences` (`JSONB`), `created_at`, `updated_at`.
  - `auth_sessions`: `session_id` (`TEXT` PK), `user_id` (`UUID` FK `ON DELETE CASCADE`), `token_digest` (`TEXT UNIQUE`, SHA-256 hex digest of raw Bearer token), `created_at`, `expires_at`, `revoked_at`.
  - `document_history`: `history_id` (`TEXT` PK), `user_id` (`UUID` FK `ON DELETE CASCADE`), `document_id` (`TEXT` FK `ON DELETE SET NULL`), `document_name`, `operation_type` (`classification`, `pii_masking`, `analysis`, `rag_index`, `rag_qa`, `agent_workflow`, `document_delete`), `document_category`, `processing_status`, `pii_entities_masked`, `chunk_count`, `created_at`.

## 2. FastAPI Authentication & Ownership Architecture

Implemented in [auth_service.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/services/auth_service.py), [auth.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/routes/auth.py), [schemas.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/schemas.py), [dependencies.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/dependencies.py), and [main.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/main.py):

- **Endpoints (`Cache-Control: no-store`, `Pragma: no-cache`):**
  - `POST /api/v1/auth/register` — Normalizes email, validates password strength (supports passphrases >100 chars cleanly), hashes with Argon2id (`argon2-cffi==25.1.0`), stores SHA-256 token digest, returns `AuthSessionResponse` (`201`). Rejects duplicate emails with HTTP `409`.
  - `POST /api/v1/auth/login` — Enforces per-IP+email sliding-window rate limiting (`429 AUTH_RATE_LIMITED` after 5 failures / 60s), performs constant-time verification against dummy Argon2 hash on missing accounts, and returns generic `401 INVALID_CREDENTIALS`.
  - `POST /api/v1/auth/logout` — Revokes active session in PostgreSQL and triggers registered invalidation callbacks to clear transient Stage 3/4/5 in-memory workflows without deleting persistent `documents`.
  - `GET /api/v1/auth/me` & `PATCH /api/v1/auth/me` — Returns or updates authenticated profile `full_name` and `preferences` (`default_masking_mode`, `include_indian_pii`, `detection_profile`, `always_require_human_approval`, `ui_density`).
  - `POST /api/v1/auth/change-password` — Verifies current password, updates Argon2id hash, revokes **all** existing `auth_sessions` for the user, and clears active transient workflows across revoked sessions.
  - `GET /api/v1/auth/dashboard` — Queries real PostgreSQL counts (`total_documents`, `total_chunks`, category breakdown, recent documents, `document_history`) strictly scoped to `auth.user_id`.
- **Stage 3–5 Authenticated Ownership & Legacy Dev Gating:**
  - `ALLOW_LEGACY_DEV_SESSIONS=false` by default ([config.py](file:///c:/Users/DELL/Desktop/RAG%20Project/backend/config.py), [.env.example](file:///c:/Users/DELL/Desktop/RAG%20Project/.env.example)).
  - Legacy `POST /api/v1/rag/session` and `POST /api/v1/agents/session` reject with `403 LEGACY_DEV_SESSIONS_DISABLED` when disabled.
  - `/api/v1/analysis/*`, `/api/v1/rag/*` (`/documents*`, `/search`, `/qa/*`), and `/api/v1/agents/workflows*` resolve `owner_id = str(auth.user_id)` and enforce cross-user isolation (`403` / owner-scoped `404`).
  - Persistent authenticated users' PostgreSQL documents are explicitly protected from `_best_effort_purge_owner` cleanup during session eviction or shutdown (`persistent_owner=True`).
  - Workflows interrupted by server restarts return explicit `404` (`AGENT_WORKFLOW_NOT_FOUND` / `WORKFLOW_NOT_FOUND`) rather than fabricating resumed state.

## 3. Streamlit Frontend Integration

Connected [state.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/utils/state.py), [api_client.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/services/api_client.py), [app.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/app.py), [layout.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/components/layout.py), [auth.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/views/auth.py), [settings.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/views/settings.py), and [dashboard.py](file:///c:/Users/DELL/Desktop/RAG%20Project/frontend/views/dashboard.py):

- Unauthenticated visitors are gated behind `Sign In & Register` across all protected routes with no guest fallback or auth bypass.
- Active sessions validate against `GET /api/v1/auth/me` on render, clearing session state immediately upon logout, expiration, or server-side password-change revocation.
- Tokens and passwords are kept strictly server-side / in Streamlit session state and never serialized into URLs, rendered HTML, or logs.
- Dashboard reflects authentic PostgreSQL metrics (`0` / empty-state banners for new accounts; live Plotly category bar chart and document history ledger once real documents exist).

## 4. Verification Summary

- `pytest tests/test_stage6_auth.py tests/test_stage6_frontend.py tests/test_stage5_agent_api.py tests/test_stage4_rag_api.py tests/test_stage3_genai_api.py tests/test_stage2_pii_api.py tests/test_api.py -v`: **32 passed, 0 failed**.
- `pip check`: `No broken requirements found.`
- Live E2E browser + PostgreSQL 16.16 + FastAPI + Streamlit check verified registration, login, invalid credentials, profile update, document persistence across PostgreSQL/FastAPI restart, multi-user isolation (`0` vs `1` doc), password change session revocation, clean logout, and post-test cleanup (`0` temporary test accounts/docs left in `public`).
