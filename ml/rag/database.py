"""Stage 4, Phase 4.3 PostgreSQL + pgvector connection management and repeatable schema setup."""

from __future__ import annotations

import argparse
import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rag.schemas import DatabaseReadinessStatus

_logger = logging.getLogger("docusafe.rag.database")
_SAFE_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class DatabaseConfigurationError(RuntimeError):
    """Raised when PostgreSQL database connection URL or schema settings are missing/invalid."""


class DatabaseConnectionError(RuntimeError):
    """Raised when connecting to PostgreSQL or registering pgvector fails."""


def _validate_identifier(name: str) -> str:
    cand = str(name or "").strip()
    if not _SAFE_IDENT_RE.match(cand):
        raise DatabaseConfigurationError(f"Unsafe PostgreSQL identifier {name!r}.")
    return cand


def _resolve_dsn(settings: RAGSettings, dsn_override: str | None = None) -> str:
    if dsn_override is not None and dsn_override.strip():
        return dsn_override.strip()
    if settings.database_url is None or not settings.has_database_url:
        raise DatabaseConfigurationError(
            "RAG_DATABASE_URL is not configured in environment or .env."
        )
    return settings.database_url.get_secret_value().strip()


def _resolve_connect_kwargs(cfg: RAGSettings, eff_dsn: str) -> dict[str, Any]:
    """Build PostgreSQL connection kwargs with configurable timeout and Neon TLS safety."""
    kwargs: dict[str, Any] = {
        "connect_timeout": cfg.db_connect_timeout_seconds,
    }
    has_dsn_sslmode = False
    host = ""
    if "://" in eff_dsn:
        parsed = urlparse(eff_dsn)
        host = (parsed.hostname or "").lower()
        qs = {k.lower(): v for k, v in parse_qs(parsed.query).items()}
        has_dsn_sslmode = "sslmode" in qs
    else:
        has_dsn_sslmode = bool(re.search(r"(?:^|\s)sslmode\s*=", eff_dsn, re.IGNORECASE))
        host_match = re.search(r"(?:^|\s)host\s*=\s*([^\s]+)", eff_dsn, re.IGNORECASE)
        if host_match:
            host = host_match.group(1).strip("'\"").lower()

    if not has_dsn_sslmode:
        if cfg.db_sslmode:
            kwargs["sslmode"] = cfg.db_sslmode
        elif host.endswith(".neon.tech"):
            kwargs["sslmode"] = "require"
    return kwargs


@contextmanager
def get_db_connection(
    *,
    settings: RAGSettings | None = None,
    dsn: str | None = None,
    register_pgvector: bool = True,
    autocommit: bool = False,
) -> Iterator[psycopg.Connection]:
    """Open a short-lived PostgreSQL connection without logging credentials."""
    cfg = settings or resolve_rag_settings()
    eff_dsn = _resolve_dsn(cfg, dsn)
    conn_kwargs = _resolve_connect_kwargs(cfg, eff_dsn)
    try:
        conn = psycopg.connect(
            eff_dsn,
            autocommit=autocommit,
            **conn_kwargs,
        )
    except Exception as exc:
        raise DatabaseConnectionError(
            f"Failed to connect to PostgreSQL instance: {type(exc).__name__}"
        ) from exc

    try:
        if register_pgvector:
            register_vector(conn)
        yield conn
    finally:
        conn.close()


def initialize_database_schema(
    *,
    settings: RAGSettings | None = None,
    dsn: str | None = None,
    schema_name: str | None = None,
    embedding_dimensions: int | None = None,
) -> DatabaseReadinessStatus:
    """Repeatable, non-destructive PostgreSQL + pgvector DDL initializer."""
    cfg = settings or resolve_rag_settings()
    schema = _validate_identifier(schema_name or cfg.db_schema)
    dim = int(embedding_dimensions or cfg.embedding_dimensions)
    if dim < 64 or dim > 4096:
        raise DatabaseConfigurationError(f"Unsupported embedding dimension {dim}.")

    with get_db_connection(settings=cfg, dsn=dsn, register_pgvector=False) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT n.nspname
                    FROM pg_extension e
                    JOIN pg_namespace n ON n.oid = e.extnamespace
                    WHERE e.extname = 'vector';
                    """
                )
                ext_row = cur.fetchone()
                if ext_row is None:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    cur.execute(
                        """
                        SELECT n.nspname
                        FROM pg_extension e
                        JOIN pg_namespace n ON n.oid = e.extnamespace
                        WHERE e.extname = 'vector';
                        """
                    )
                    ext_row = cur.fetchone()
                vec_schema = _validate_identifier(str(ext_row[0]) if ext_row and ext_row[0] else "public")

                if schema != "public":
                    cur.execute(
                        sql.SQL("CREATE SCHEMA IF NOT EXISTS {schema};").format(
                            schema=sql.Identifier(schema)
                        )
                    )

                cur.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {schema}.documents (
                            document_id TEXT PRIMARY KEY,
                            owner_id TEXT NOT NULL CHECK (char_length(trim(owner_id)) >= 1),
                            document_name TEXT NOT NULL CHECK (char_length(trim(document_name)) >= 1),
                            document_category TEXT NOT NULL CHECK (
                                document_category IN ('Invoice', 'Receipt', 'Resume', 'Letter', 'Form', 'Unknown')
                            ),
                            content_hash TEXT NOT NULL CHECK (char_length(content_hash) = 64),
                            chunk_count INTEGER NOT NULL CHECK (chunk_count >= 0),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            CONSTRAINT uq_documents_owner_content_hash UNIQUE (owner_id, content_hash)
                        );
                        """
                    ).format(schema=sql.Identifier(schema))
                )

                cur.execute(
                    sql.SQL(
                        f"""
                        CREATE TABLE IF NOT EXISTS {{schema}}.document_chunks (
                            chunk_id TEXT PRIMARY KEY,
                            document_id TEXT NOT NULL REFERENCES {{schema}}.documents(document_id) ON DELETE CASCADE,
                            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                            chunk_text TEXT NOT NULL CHECK (char_length(chunk_text) >= 1),
                            page_number INTEGER NULL CHECK (page_number IS NULL OR page_number >= 1),
                            char_start INTEGER NULL CHECK (char_start IS NULL OR char_start >= 0),
                            char_end INTEGER NULL CHECK (char_end IS NULL OR char_end > 0),
                            offset_scope TEXT NOT NULL CHECK (
                                offset_scope IN ('page_text', 'document_text', 'unavailable')
                            ),
                            content_hash TEXT NOT NULL CHECK (char_length(content_hash) = 64),
                            embedding_model TEXT NOT NULL CHECK (char_length(trim(embedding_model)) >= 1),
                            embedding_revision TEXT NOT NULL CHECK (char_length(trim(embedding_revision)) >= 7),
                            embedding {vec_schema}.vector({dim}) NOT NULL,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            CONSTRAINT uq_document_chunks_doc_idx UNIQUE (document_id, chunk_index)
                        );
                        """
                    ).format(schema=sql.Identifier(schema), vec_schema=sql.Identifier(vec_schema))
                )

                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_documents_owner_created ON {schema}.documents (owner_id, created_at DESC);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_documents_owner_category ON {schema}.documents (owner_id, document_category);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id ON {schema}.document_chunks (document_id, chunk_index);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_document_chunks_model_rev ON {schema}.document_chunks (embedding_model, embedding_revision);"
                    ).format(schema=sql.Identifier(schema))
                )

                # Versioned non-destructive migration tracking (v1: RAG base, v2: Stage 6 Auth + Document History)
                cur.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {schema}.schema_migrations (
                            version INTEGER PRIMARY KEY,
                            migration_name TEXT NOT NULL,
                            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        """
                        INSERT INTO {schema}.schema_migrations (version, migration_name)
                        VALUES (1, 'stage4_documents_and_chunks')
                        ON CONFLICT (version) DO NOTHING;
                        """
                    ).format(schema=sql.Identifier(schema))
                )

                # Migration v2: Users, Auth Sessions, and Persistent Document History
                cur.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {schema}.users (
                            user_id UUID PRIMARY KEY,
                            full_name TEXT NOT NULL CHECK (char_length(trim(full_name)) >= 2 AND char_length(full_name) <= 120),
                            email TEXT NOT NULL CHECK (char_length(trim(email)) >= 5 AND char_length(email) <= 254),
                            normalized_email TEXT NOT NULL UNIQUE,
                            password_hash TEXT NOT NULL CHECK (char_length(password_hash) >= 20),
                            account_status TEXT NOT NULL DEFAULT 'active' CHECK (account_status IN ('active', 'disabled')),
                            preferences JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {schema}.auth_sessions (
                            session_id TEXT PRIMARY KEY,
                            user_id UUID NOT NULL REFERENCES {schema}.users(user_id) ON DELETE CASCADE,
                            token_digest TEXT NOT NULL UNIQUE CHECK (char_length(token_digest) = 64),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            expires_at TIMESTAMPTZ NOT NULL,
                            revoked_at TIMESTAMPTZ NULL
                        );
                        """
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        """
                        CREATE TABLE IF NOT EXISTS {schema}.document_history (
                            history_id TEXT PRIMARY KEY,
                            user_id UUID NOT NULL REFERENCES {schema}.users(user_id) ON DELETE CASCADE,
                            document_id TEXT NULL REFERENCES {schema}.documents(document_id) ON DELETE SET NULL,
                            document_name TEXT NOT NULL CHECK (char_length(trim(document_name)) >= 1),
                            operation_type TEXT NOT NULL CHECK (
                                operation_type IN (
                                    'classification', 'pii_masking', 'analysis',
                                    'rag_index', 'rag_qa', 'agent_workflow', 'document_delete'
                                )
                            ),
                            document_category TEXT NOT NULL CHECK (
                                document_category IN ('Invoice', 'Receipt', 'Resume', 'Letter', 'Form', 'Unknown')
                            ),
                            processing_status TEXT NOT NULL CHECK (char_length(trim(processing_status)) >= 1),
                            pii_entities_masked INTEGER NOT NULL DEFAULT 0 CHECK (pii_entities_masked >= 0),
                            chunk_count INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_users_normalized_email ON {schema}.users (normalized_email);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_auth_sessions_user_active ON {schema}.auth_sessions (user_id, expires_at DESC);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_auth_sessions_token_digest ON {schema}.auth_sessions (token_digest);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        "CREATE INDEX IF NOT EXISTS idx_document_history_user_created ON {schema}.document_history (user_id, created_at DESC);"
                    ).format(schema=sql.Identifier(schema))
                )
                cur.execute(
                    sql.SQL(
                        """
                        INSERT INTO {schema}.schema_migrations (version, migration_name)
                        VALUES (2, 'stage6_auth_users_sessions_and_history')
                        ON CONFLICT (version) DO NOTHING;
                        """
                    ).format(schema=sql.Identifier(schema))
                )

    _logger.info("Initialized RAG + Auth PostgreSQL schema=%s vector_dim=%d", schema, dim)
    return check_database_readiness(settings=cfg, dsn=dsn, schema_name=schema)


def get_applied_migrations(
    *,
    settings: RAGSettings | None = None,
    dsn: str | None = None,
    schema_name: str | None = None,
) -> list[dict[str, object]]:
    """Return applied versioned schema migrations without leaking credentials."""
    cfg = settings or resolve_rag_settings()
    schema = _validate_identifier(schema_name or cfg.db_schema)
    with get_db_connection(settings=cfg, dsn=dsn, register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "SELECT version, migration_name, applied_at FROM {schema}.schema_migrations ORDER BY version ASC;"
                ).format(schema=sql.Identifier(schema))
            )
            return [
                {
                    "version": int(row[0]),
                    "migration_name": str(row[1]),
                    "applied_at": row[2].isoformat(),
                }
                for row in cur.fetchall()
            ]


def check_database_readiness(
    *,
    settings: RAGSettings | None = None,
    dsn: str | None = None,
    schema_name: str | None = None,
) -> DatabaseReadinessStatus:
    """Verify PostgreSQL connectivity, pgvector extension, tables, and vector dimension compatibility."""
    cfg = settings or resolve_rag_settings()
    schema = _validate_identifier(schema_name or cfg.db_schema)
    try:
        _resolve_dsn(cfg, dsn)
    except DatabaseConfigurationError as exc:
        return DatabaseReadinessStatus(
            ready=False,
            configured=False,
            schema_name=schema,
            reason=str(exc),
        )

    try:
        with get_db_connection(settings=cfg, dsn=dsn, register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                pg_ver = str(cur.fetchone()[0])

                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                ext_row = cur.fetchone()
                if ext_row is None:
                    return DatabaseReadinessStatus(
                        ready=False,
                        configured=True,
                        schema_name=schema,
                        pgvector_installed=False,
                        postgres_version=pg_ver,
                        reason="pgvector extension is not installed in target database.",
                    )
                vec_ver = str(ext_row[0])

                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_name IN ('documents', 'document_chunks');
                    """,
                    (schema,),
                )
                tbl_cnt = int(cur.fetchone()[0])
                if tbl_cnt < 2:
                    return DatabaseReadinessStatus(
                        ready=False,
                        configured=True,
                        schema_name=schema,
                        pgvector_installed=True,
                        pgvector_version=vec_ver,
                        postgres_version=pg_ver,
                        schema_ready=False,
                        reason=f"Required tables missing in schema {schema!r}; run initialize_database_schema.",
                    )

                cur.execute(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = %s AND c.relname = 'document_chunks' AND a.attname = 'embedding' AND NOT a.attisdropped;
                    """,
                    (schema,),
                )
                dim_row = cur.fetchone()
                actual_dim: int | None = None
                if dim_row and dim_row[0]:
                    m = re.search(r"vector\((\d+)\)", str(dim_row[0]))
                    if m:
                        actual_dim = int(m.group(1))
                if actual_dim != cfg.embedding_dimensions:
                    return DatabaseReadinessStatus(
                        ready=False,
                        configured=True,
                        schema_name=schema,
                        pgvector_installed=True,
                        pgvector_version=vec_ver,
                        postgres_version=pg_ver,
                        schema_ready=False,
                        vector_dimensions=actual_dim,
                        reason=(
                            f"Vector dimension mismatch: schema has {actual_dim}, "
                            f"configured embedding_dimensions={cfg.embedding_dimensions}."
                        ),
                    )

                return DatabaseReadinessStatus(
                    ready=True,
                    configured=True,
                    schema_name=schema,
                    pgvector_installed=True,
                    pgvector_version=vec_ver,
                    postgres_version=pg_ver,
                    schema_ready=True,
                    vector_dimensions=actual_dim,
                    reason=None,
                )
    except Exception as exc:
        return DatabaseReadinessStatus(
            ready=False,
            configured=True,
            schema_name=schema,
            reason=f"PostgreSQL readiness check failed: {type(exc).__name__}",
        )


if __name__ == "__main__":  # pragma: no cover - CLI initialization utility
    parser = argparse.ArgumentParser(description="Initialize DocuSafe AI RAG PostgreSQL + pgvector schema safely.")
    parser.add_argument("--schema", default=None, help="Target PostgreSQL schema (default from settings).")
    args = parser.parse_args()
    status = initialize_database_schema(schema_name=args.schema)
    print(status.model_dump_json(indent=2))
