"""Stage 4, Phase 4.3 document indexing & similarity search orchestration service."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ml.config import UNKNOWN_CLASS
from ml.genai.config import disable_external_tracing_env
from ml.rag.chunking import DocumentChunker
from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rag.database import check_database_readiness
from ml.rag.embeddings import EmbeddingService
from ml.rag.repository import VectorRepository
from ml.rag.schemas import (
    RAG_PRIVACY_WARNINGS,
    BatchEmbeddingResult,
    ChunkingResult,
    DatabaseReadinessStatus,
    IndexingResult,
    PageInput,
    SimilaritySearchResult,
    StoredDocumentSummary,
)

if TYPE_CHECKING:
    from backend.services.document_service import ExtractedDocument

_logger = logging.getLogger("docusafe.rag.indexing")

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{6,}(?!\d)")


def sanitize_document_name(name: str | None, *, category: str = UNKNOWN_CLASS) -> str:
    """Sanitize display/file names so directories, emails, or numeric IDs are not stored raw."""
    if not name or not name.strip():
        return f"masked_{category.lower()}_document"
    base = Path(name.strip()).name
    base = _EMAIL_RE.sub("[EMAIL]", base)
    base = _LONG_DIGITS_RE.sub("[REF]", base)
    cleaned = re.sub(r"[^A-Za-z0-9._ \-\[\]]+", "_", base).strip(" ._")
    if not cleaned:
        return f"masked_{category.lower()}_document"
    return cleaned[:120]


class DocumentRAGIndexService:
    """High-level indexing, management, and similarity search service reusing Phase 4.1 & 4.2."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        *,
        chunker: DocumentChunker | None = None,
        embedder: EmbeddingService | None = None,
        repository: VectorRepository | None = None,
        dsn: str | None = None,
        schema_name: str | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings or resolve_rag_settings()
        self.chunker = chunker or DocumentChunker(self.settings)
        self.embedder = embedder or EmbeddingService(self.settings)
        self.repository = repository or VectorRepository(
            self.settings,
            dsn=dsn,
            schema_name=schema_name,
        )

    def check_readiness(self) -> DatabaseReadinessStatus:
        """Verify PostgreSQL, pgvector, schema, and embedding dimension alignment without querying raw data."""
        return check_database_readiness(
            settings=self.settings,
            dsn=self.repository._dsn,
            schema_name=self.repository.schema_name,
        )

    def _check_embedding_compatibility(self, batch: BatchEmbeddingResult) -> None:
        bundle = self.embedder.get_model_bundle()
        if batch.model_info.model_name != bundle.model_name:
            raise ValueError(
                f"Incompatible embedding model {batch.model_info.model_name!r}; expected {bundle.model_name!r}."
            )
        if batch.model_info.model_revision != bundle.model_revision:
            raise ValueError(
                f"Incompatible embedding revision {batch.model_info.model_revision!r}; expected {bundle.model_revision!r}."
            )
        if batch.model_info.embedding_dimensions != bundle.embedding_dimensions:
            raise ValueError(
                f"Incompatible vector dimension {batch.model_info.embedding_dimensions}; expected {bundle.embedding_dimensions}."
            )

    def index_prepared_document(
        self,
        *,
        owner_id: str,
        document_name: str | None = None,
        document_category: str = UNKNOWN_CLASS,
        document_id: str | None = None,
        masked_text: str | None = None,
        masked_pages: Sequence[str | PageInput] | None = None,
        precomputed_chunks: ChunkingResult | None = None,
        precomputed_embeddings: BatchEmbeddingResult | None = None,
    ) -> IndexingResult:
        """Index already-masked document text, chunks, or embeddings without repeating OCR/PII."""
        t0 = time.perf_counter()
        provided = sum(
            x is not None
            for x in (masked_text, masked_pages, precomputed_chunks, precomputed_embeddings)
        )
        if provided != 1:
            raise ValueError(
                "Provide exactly one of masked_text, masked_pages, precomputed_chunks, or precomputed_embeddings."
            )

        bundle = self.embedder.get_model_bundle()
        eff_cat = document_category
        eff_doc_id = (document_id or f"rag_{secrets.token_hex(12)}").strip()

        if precomputed_embeddings is not None:
            batch_res = precomputed_embeddings
            self._check_embedding_compatibility(batch_res)
            eff_cat = batch_res.document_category
            eff_doc_id = batch_res.document_id
            # Compute deterministic content hash across chunk hashes when caller supplies embeddings directly
            combined_chunk_hashes = "|".join(r.content_hash for r in batch_res.records)
            content_hash = hashlib.sha256(combined_chunk_hashes.encode("utf-8")).hexdigest()
        elif precomputed_chunks is not None:
            chunk_res = precomputed_chunks
            eff_cat = chunk_res.document_category
            eff_doc_id = chunk_res.document_id
            content_hash = chunk_res.masked_source_sha256
            batch_res = self.embedder.embed_chunks(chunk_res)
        else:
            chunk_res = self.chunker.chunk_masked_document(
                masked_text=masked_text,
                pages=masked_pages,
                document_id=eff_doc_id,
                document_category=document_category,
                max_chunk_tokens=bundle.max_seq_length,
                token_counter=self.embedder.count_tokens,
            )
            eff_cat = chunk_res.document_category
            eff_doc_id = chunk_res.document_id
            content_hash = chunk_res.masked_source_sha256
            batch_res = self.embedder.embed_chunks(chunk_res)

        safe_name = sanitize_document_name(document_name, category=eff_cat)
        stored_doc, is_dup = self.repository.insert_document_with_chunks(
            owner_id=owner_id,
            document_id=eff_doc_id,
            document_name=safe_name,
            document_category=eff_cat,
            content_hash=content_hash,
            batch_result=batch_res,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexingResult(
            document=stored_doc,
            is_duplicate=is_dup,
            model_info=batch_res.model_info,
            processing_time_ms=elapsed_ms,
            privacy_warnings=list(RAG_PRIVACY_WARNINGS),
        )

    def index_raw_document(
        self,
        *,
        owner_id: str,
        document_name: str | None = None,
        document_category: str = UNKNOWN_CLASS,
        document_id: str | None = None,
        raw_text: str | None = None,
        raw_pages: Sequence[str] | None = None,
        extracted_doc: ExtractedDocument | None = None,
        model: Any = None,
        tokenizer: Any = None,
        skip_stage2_model: bool = False,
    ) -> IndexingResult:
        """Mask raw text/pages/ExtractedDocument locally, split with 256-token guard, embed, and persist."""
        t0 = time.perf_counter()
        bundle = self.embedder.get_model_bundle()
        eff_doc_id = (document_id or f"rag_{secrets.token_hex(12)}").strip()

        # Pass through Stage 2 masking cleanly; pre-check token limits during chunking
        chunk_res_initial = self.chunker.prepare_and_chunk_document(
            raw_text=raw_text,
            raw_pages=raw_pages,
            extracted_doc=extracted_doc,
            document_id=eff_doc_id,
            document_category=document_category,
            model=model,
            tokenizer=tokenizer,
            skip_stage2_model=skip_stage2_model,
        )
        # Re-split masked chunks strictly under 256 tokens if any masked unit happened to exceed token cap
        needs_resplit = any(
            self.embedder.count_tokens(c.chunk_text) > bundle.max_seq_length
            for c in chunk_res_initial.chunks
        )
        if needs_resplit:
            if chunk_res_initial.page_boundaries_preserved:
                by_page: dict[int, list[str]] = {}
                for c in chunk_res_initial.chunks:
                    pno = c.metadata.page_number or 1
                    by_page.setdefault(pno, []).append(c.chunk_text)
                pages_in = [PageInput(page_number=k, text="\n\n".join(v)) for k, v in sorted(by_page.items())]
                chunk_res_initial = self.chunker.chunk_masked_document(
                    pages=pages_in,
                    document_id=eff_doc_id,
                    document_category=chunk_res_initial.document_category,
                    max_chunk_tokens=bundle.max_seq_length,
                    token_counter=self.embedder.count_tokens,
                    extra_privacy_warnings=chunk_res_initial.privacy_warnings,
                )
            else:
                chunk_res_initial = self.chunker.chunk_masked_document(
                    masked_text="\n\n".join(c.chunk_text for c in chunk_res_initial.chunks),
                    document_id=eff_doc_id,
                    document_category=chunk_res_initial.document_category,
                    max_chunk_tokens=bundle.max_seq_length,
                    token_counter=self.embedder.count_tokens,
                    extra_privacy_warnings=chunk_res_initial.privacy_warnings,
                )

        res = self.index_prepared_document(
            owner_id=owner_id,
            document_name=document_name,
            document_category=chunk_res_initial.document_category,
            document_id=chunk_res_initial.document_id,
            precomputed_chunks=chunk_res_initial,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res.model_copy(update={"processing_time_ms": total_ms})

    def search_similar_chunks(
        self,
        *,
        owner_id: str,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
        document_category: str | None = None,
    ) -> SimilaritySearchResult:
        """Embed query locally and retrieve exact owner-scoped cosine similarity matches via pgvector."""
        t0 = time.perf_counter()
        eff_k = int(top_k if top_k is not None else self.settings.search_default_top_k)
        q_res = self.embedder.embed_query(query)
        matches = self.repository.similarity_search(
            owner_id=owner_id,
            query_embedding=q_res.embedding,
            model_name=q_res.model_info.model_name,
            model_revision=q_res.model_info.model_revision,
            top_k=eff_k,
            document_id=document_id,
            document_category=document_category,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _logger.info(
            "RAG similarity search owner=%s top_k=%d matches=%d elapsed_ms=%.2f",
            owner_id,
            eff_k,
            len(matches),
            elapsed_ms,
        )
        return SimilaritySearchResult(
            query_sha256=q_res.query_sha256,
            owner_id=owner_id,
            top_k=eff_k,
            document_id_filter=document_id,
            document_category_filter=document_category,  # type: ignore[arg-type]
            model_info=q_res.model_info,
            matches=matches,
            processing_time_ms=elapsed_ms,
            privacy_warnings=list(RAG_PRIVACY_WARNINGS),
        )

    def list_documents(
        self,
        *,
        owner_id: str,
        category: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StoredDocumentSummary]:
        return self.repository.list_documents(
            owner_id=owner_id,
            category=category,
            limit=limit,
            offset=offset,
        )

    def get_document(self, *, owner_id: str, document_id: str) -> StoredDocumentSummary | None:
        return self.repository.get_document(owner_id=owner_id, document_id=document_id)

    def delete_document(self, *, owner_id: str, document_id: str) -> bool:
        return self.repository.delete_document(owner_id=owner_id, document_id=document_id)
