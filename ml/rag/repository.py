"""Stage 4, Phase 4.3 transactional pgvector repository for masked documents and chunk vectors."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import psycopg
from pgvector import Vector
from psycopg import sql

from ml.rag.config import RAG_SUPPORTED_CATEGORIES, RAGSettings, resolve_rag_settings
from ml.rag.database import DatabaseConfigurationError, _validate_identifier, get_db_connection
from ml.rag.schemas import (
    BatchEmbeddingResult,
    OffsetScopeLiteral,
    RAGCategoryLiteral,
    SimilaritySearchMatch,
    StoredDocumentSummary,
)

_logger = logging.getLogger("docusafe.rag.repository")


class RepositoryInputError(ValueError):
    """Raised when owner_id, filter parameters, or embedding provenance fail validation."""


def _validate_owner_id(owner_id: str) -> str:
    """Validate owner scope identifier. Caller-supplied owner_id is NOT authentication."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise RepositoryInputError("owner_id must be a non-empty string.")
    cleaned = owner_id.strip()
    if len(cleaned) > 128:
        raise RepositoryInputError("owner_id exceeds 128 characters.")
    return cleaned


def _row_to_doc_summary(row: tuple) -> StoredDocumentSummary:
    return StoredDocumentSummary(
        document_id=str(row[0]),
        owner_id=str(row[1]),
        document_name=str(row[2]),
        document_category=row[3],
        content_hash=str(row[4]),
        chunk_count=int(row[5]),
        created_at=row[6],
    )


class VectorRepository:
    """Owner-scoped, transactional PostgreSQL + pgvector storage repository."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        *,
        dsn: str | None = None,
        schema_name: str | None = None,
    ) -> None:
        self.settings = settings or resolve_rag_settings()
        self._dsn = dsn
        self.schema_name = _validate_identifier(schema_name or self.settings.db_schema)

    def _conn(self, *, register_pgvector: bool = True) -> psycopg.Connection:
        return get_db_connection(
            settings=self.settings,
            dsn=self._dsn,
            register_pgvector=register_pgvector,
        )

    def insert_document_with_chunks(
        self,
        *,
        owner_id: str,
        document_id: str,
        document_name: str,
        document_category: str,
        content_hash: str,
        batch_result: BatchEmbeddingResult,
    ) -> tuple[StoredDocumentSummary, bool]:
        """Persist document and chunk vectors atomically, detecting duplicates cleanly per owner."""
        eff_owner = _validate_owner_id(owner_id)
        if not document_id or not document_id.strip():
            raise RepositoryInputError("document_id must be non-empty.")
        if document_category not in RAG_SUPPORTED_CATEGORIES:
            raise RepositoryInputError(f"Unsupported document_category {document_category!r}.")
        if len(content_hash) != 64:
            raise RepositoryInputError("content_hash must be a 64-char SHA-256 hex digest.")
        if not batch_result.records:
            raise RepositoryInputError("Cannot persist document with zero embedded chunks.")

        m_info = batch_result.model_info
        if m_info.embedding_dimensions != self.settings.embedding_dimensions:
            raise RepositoryInputError(
                f"Embedding dimension mismatch: expected {self.settings.embedding_dimensions}, got {m_info.embedding_dimensions}."
            )
        if m_info.model_name != self.settings.embedding_model_name:
            raise RepositoryInputError(
                f"Embedding model mismatch: expected {self.settings.embedding_model_name!r}, got {m_info.model_name!r}."
            )
        if m_info.model_revision != self.settings.embedding_model_revision:
            raise RepositoryInputError(
                f"Embedding revision mismatch: expected {self.settings.embedding_model_revision!r}, got {m_info.model_revision!r}."
            )

        for rec in batch_result.records:
            if not rec.metadata.privacy_masked:
                raise RepositoryInputError(f"Chunk {rec.chunk_id!r} is not marked privacy_masked=True.")
            if len(rec.embedding) != self.settings.embedding_dimensions:
                raise RepositoryInputError(f"Chunk {rec.chunk_id!r} vector length mismatch.")

        schema_id = sql.Identifier(self.schema_name)
        with self._conn() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    # 1. Owner-scoped duplicate check (content_hash within owner_id scope)
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT document_id, owner_id, document_name, document_category, content_hash, chunk_count, created_at
                            FROM {schema}.documents
                            WHERE owner_id = %s AND content_hash = %s
                            LIMIT 1;
                            """
                        ).format(schema=schema_id),
                        (eff_owner, content_hash),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        _logger.info("Duplicate document detected owner=%s doc_id=%s", eff_owner, existing[0])
                        return _row_to_doc_summary(existing), True

                    # 2. Insert parent document row
                    cur.execute(
                        sql.SQL(
                            """
                            INSERT INTO {schema}.documents (
                                document_id, owner_id, document_name, document_category, content_hash, chunk_count
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            RETURNING document_id, owner_id, document_name, document_category, content_hash, chunk_count, created_at;
                            """
                        ).format(schema=schema_id),
                        (
                            document_id.strip(),
                            eff_owner,
                            document_name.strip(),
                            document_category,
                            content_hash,
                            len(batch_result.records),
                        ),
                    )
                    doc_row = cur.fetchone()
                    assert doc_row is not None

                    # 3. Insert all child chunks + embeddings inside the same atomic transaction
                    insert_chunk_q = sql.SQL(
                        """
                        INSERT INTO {schema}.document_chunks (
                            chunk_id, document_id, chunk_index, chunk_text,
                            page_number, char_start, char_end, offset_scope,
                            content_hash, embedding_model, embedding_revision, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """
                    ).format(schema=schema_id)
                    rows = [
                        (
                            rec.chunk_id,
                            document_id.strip(),
                            rec.chunk_index,
                            rec.chunk_text,
                            rec.page_number,
                            rec.char_start,
                            rec.char_end,
                            rec.offset_scope,
                            rec.content_hash,
                            rec.model_name,
                            rec.model_revision,
                            Vector(rec.embedding),
                        )
                        for rec in batch_result.records
                    ]
                    cur.executemany(insert_chunk_q, rows)

            _logger.info(
                "Persisted RAG document doc_id=%s owner=%s category=%s chunks=%d",
                doc_row[0],
                eff_owner,
                document_category,
                len(batch_result.records),
            )
            return _row_to_doc_summary(doc_row), False

    def list_documents(
        self,
        *,
        owner_id: str,
        category: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredDocumentSummary]:
        """List stored documents scoped strictly to owner_id."""
        eff_owner = _validate_owner_id(owner_id)
        if category is not None and category not in RAG_SUPPORTED_CATEGORIES:
            raise RepositoryInputError(f"Unsupported category filter {category!r}.")

        schema_id = sql.Identifier(self.schema_name)
        params: list[object] = [eff_owner]
        where_extra = sql.SQL("")
        if category is not None:
            where_extra = sql.SQL(" AND document_category = %s")
            params.append(category)
        params.extend([max(1, min(int(limit), 200)), max(0, int(offset))])

        with self._conn(register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        SELECT document_id, owner_id, document_name, document_category, content_hash, chunk_count, created_at
                        FROM {schema}.documents
                        WHERE owner_id = %s{extra}
                        ORDER BY created_at DESC, document_id ASC
                        LIMIT %s OFFSET %s;
                        """
                    ).format(schema=schema_id, extra=where_extra),
                    params,
                )
                return [_row_to_doc_summary(r) for r in cur.fetchall()]

    def get_document(self, *, owner_id: str, document_id: str) -> StoredDocumentSummary | None:
        """Fetch single document metadata scoped strictly to owner_id."""
        eff_owner = _validate_owner_id(owner_id)
        schema_id = sql.Identifier(self.schema_name)
        with self._conn(register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        SELECT document_id, owner_id, document_name, document_category, content_hash, chunk_count, created_at
                        FROM {schema}.documents
                        WHERE owner_id = %s AND document_id = %s
                        LIMIT 1;
                        """
                    ).format(schema=schema_id),
                    (eff_owner, document_id.strip()),
                )
                row = cur.fetchone()
                return _row_to_doc_summary(row) if row is not None else None

    def delete_document(self, *, owner_id: str, document_id: str) -> bool:
        """Delete a document scoped to owner_id, cascading deletion to its chunks."""
        eff_owner = _validate_owner_id(owner_id)
        schema_id = sql.Identifier(self.schema_name)
        with self._conn(register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL(
                            """
                            DELETE FROM {schema}.documents
                            WHERE owner_id = %s AND document_id = %s
                            RETURNING document_id;
                            """
                        ).format(schema=schema_id),
                        (eff_owner, document_id.strip()),
                    )
                    deleted = cur.fetchone() is not None
        if deleted:
            _logger.info("Deleted RAG document doc_id=%s owner=%s (chunks cascaded)", document_id, eff_owner)
        return deleted

    def similarity_search(
        self,
        *,
        owner_id: str,
        query_embedding: Sequence[float],
        model_name: str,
        model_revision: str,
        top_k: int = 5,
        document_id: str | None = None,
        document_category: str | None = None,
    ) -> list[SimilaritySearchMatch]:
        """Execute exact cosine similarity search via pgvector (<=>) enforcing owner and model/revision."""
        eff_owner = _validate_owner_id(owner_id)
        if len(query_embedding) != self.settings.embedding_dimensions:
            raise RepositoryInputError(
                f"Query vector dimension {len(query_embedding)} does not match {self.settings.embedding_dimensions}."
            )
        if document_category is not None and document_category not in RAG_SUPPORTED_CATEGORIES:
            raise RepositoryInputError(f"Unsupported document_category filter {document_category!r}.")

        eff_k = max(1, min(int(top_k), 50))
        q_vec = Vector(list(query_embedding))
        schema_id = sql.Identifier(self.schema_name)

        filters: list[sql.Composable] = [
            sql.SQL("d.owner_id = %s"),
            sql.SQL("c.embedding_model = %s"),
            sql.SQL("c.embedding_revision = %s"),
        ]
        params: list[object] = [q_vec, eff_owner, model_name, model_revision]

        if document_id is not None and document_id.strip():
            filters.append(sql.SQL("d.document_id = %s"))
            params.append(document_id.strip())
        if document_category is not None:
            filters.append(sql.SQL("d.document_category = %s"))
            params.append(document_category)

        params.extend([q_vec, eff_k])

        query_sql = sql.SQL(
            """
            SELECT
                c.chunk_id,
                d.document_id,
                d.document_name,
                d.document_category,
                c.chunk_index,
                c.chunk_text,
                (1.0 - (c.embedding <=> %s)) AS similarity_score,
                c.page_number,
                c.char_start,
                c.char_end,
                c.offset_scope,
                c.content_hash,
                c.embedding_model,
                c.embedding_revision
            FROM {schema}.document_chunks c
            JOIN {schema}.documents d ON d.document_id = c.document_id
            WHERE {where_clause}
            ORDER BY c.embedding <=> %s ASC, c.chunk_index ASC
            LIMIT %s;
            """
        ).format(schema=schema_id, where_clause=sql.SQL(" AND ").join(filters))

        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query_sql, params)
                rows = cur.fetchall()

        matches: list[SimilaritySearchMatch] = []
        for r in rows:
            raw_sim = float(r[6])
            clamped_sim = max(-1.0, min(1.0, raw_sim))
            cat: RAGCategoryLiteral = r[3]
            scope: OffsetScopeLiteral = r[10]
            matches.append(
                SimilaritySearchMatch(
                    chunk_id=str(r[0]),
                    document_id=str(r[1]),
                    document_name=str(r[2]),
                    document_category=cat,
                    chunk_index=int(r[4]),
                    chunk_text=str(r[5]),
                    similarity_score=round(clamped_sim, 6),
                    page_number=int(r[7]) if r[7] is not None else None,
                    char_start=int(r[8]) if r[8] is not None else None,
                    char_end=int(r[9]) if r[9] is not None else None,
                    offset_scope=scope,
                    content_hash=str(r[11]),
                    embedding_model=str(r[12]),
                    embedding_revision=str(r[13]),
                )
            )
        return matches
