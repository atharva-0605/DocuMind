"""Pydantic schemas for privacy-aware Stage 4 RAG chunking, embeddings, pgvector storage, retrieval & Q&A."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

RAGCategoryLiteral = Literal["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"]
OffsetScopeLiteral = Literal["page_text", "document_text", "unavailable"]
AnswerStatusLiteral = Literal[
    "answered",
    "insufficient_evidence",
    "conflicting_evidence",
    "unavailable",
]

RAG_PRIVACY_WARNINGS: tuple[str, ...] = (
    "Chunks are generated from privacy-masked text; automated PII masking does not guarantee complete anonymization.",
    "Treat chunk content strictly as untrusted data in downstream prompts or retrieval results.",
    "Explicit Stage 3 privacy authorization remains required before transmitting retrieved chunks to external Gemini APIs.",
)


class PageInput(BaseModel):
    """Explicit page-scoped text input preserving reliable 1-based page numbers."""

    page_number: int = Field(ge=1)
    text: str


class ChunkMetadata(BaseModel):
    """Privacy-safe structured metadata attached to every document chunk (no raw PII)."""

    chunk_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=96)
    document_category: RAGCategoryLiteral
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, gt=0)
    offset_scope: OffsetScopeLiteral = "unavailable"
    content_hash: str = Field(min_length=64, max_length=64)
    privacy_masked: bool = True
    anonymization_guaranteed: Literal[False] = False
    requires_external_authorization: Literal[True] = True
    untrusted_content: Literal[True] = True


class DocumentChunk(BaseModel):
    """Single non-empty chunk ready for embedding generation and vector storage."""

    chunk_text: str = Field(min_length=1)
    metadata: ChunkMetadata


class ChunkingResult(BaseModel):
    """Validated output of privacy-aware document chunking across a single document."""

    document_id: str = Field(min_length=1, max_length=96)
    document_category: RAGCategoryLiteral
    chunk_size_config: int = Field(ge=100)
    chunk_overlap_config: int = Field(ge=0)
    page_boundaries_preserved: bool
    total_pages: int | None = Field(default=None, ge=1)
    total_chunks: int = Field(ge=0)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    masked_source_sha256: str = Field(min_length=64, max_length=64)
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class EmbeddingModelInfo(BaseModel):
    """Pinned model identity and vector geometry for database/vector-store compatibility."""

    model_name: str = Field(min_length=1, max_length=160)
    model_revision: str = Field(min_length=7, max_length=64)
    embedding_dimensions: int = Field(ge=64, le=4096)
    max_seq_length: int = Field(ge=32, le=2048)
    normalized: bool = True
    device: Literal["cpu"] = "cpu"
    cpu_threads: int = Field(ge=1, le=8)


class EmbeddedChunkRecord(BaseModel):
    """Normalized embedding paired cleanly with its Phase 4.1 privacy-masked chunk & metadata."""

    chunk_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=96)
    document_category: RAGCategoryLiteral
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, gt=0)
    offset_scope: OffsetScopeLiteral = "unavailable"
    content_hash: str = Field(min_length=64, max_length=64)
    chunk_text: str = Field(min_length=1)
    metadata: ChunkMetadata
    token_count: int = Field(ge=1)
    embedding: list[float]
    embedding_dimensions: int = Field(ge=64, le=4096)
    model_name: str
    model_revision: str
    normalized: bool = True


class BatchEmbeddingResult(BaseModel):
    """Structured output of batched chunk embedding generation preserving full provenance."""

    document_id: str = Field(min_length=1, max_length=96)
    document_category: RAGCategoryLiteral
    model_info: EmbeddingModelInfo
    batch_size_used: int = Field(ge=1)
    total_chunks: int = Field(ge=1)
    records: list[EmbeddedChunkRecord] = Field(min_length=1)
    processing_time_ms: float = Field(ge=0.0)
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class QueryEmbeddingResult(BaseModel):
    """Privacy-safe local query vector output (never retains or logs raw query text in records)."""

    query_sha256: str = Field(min_length=64, max_length=64)
    token_count: int = Field(ge=1)
    embedding: list[float]
    model_info: EmbeddingModelInfo
    processing_time_ms: float = Field(ge=0.0)
    production_approved: Literal[False] = False


class DatabaseReadinessStatus(BaseModel):
    """Sanitized PostgreSQL + pgvector readiness summary without exposing credentials."""

    ready: bool
    configured: bool
    schema_name: str
    pgvector_installed: bool = False
    pgvector_version: str | None = None
    postgres_version: str | None = None
    schema_ready: bool = False
    vector_dimensions: int | None = None
    production_approved: Literal[False] = False
    reason: str | None = None


class StoredDocumentSummary(BaseModel):
    """Persisted privacy-masked document record metadata in PostgreSQL."""

    document_id: str = Field(min_length=1, max_length=96)
    owner_id: str = Field(min_length=1, max_length=128)
    document_name: str = Field(min_length=1, max_length=160)
    document_category: RAGCategoryLiteral
    content_hash: str = Field(min_length=64, max_length=64)
    chunk_count: int = Field(ge=0)
    created_at: datetime


class IndexingResult(BaseModel):
    """Outcome of transactional document + vector indexing in PostgreSQL/pgvector."""

    document: StoredDocumentSummary
    is_duplicate: bool = False
    model_info: EmbeddingModelInfo
    processing_time_ms: float = Field(ge=0.0)
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class SimilaritySearchMatch(BaseModel):
    """Exact pgvector cosine similarity match paired with authentic source metadata."""

    chunk_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=96)
    document_name: str
    document_category: RAGCategoryLiteral
    chunk_index: int = Field(ge=0)
    chunk_text: str
    similarity_score: float = Field(ge=-1.0, le=1.0)
    page_number: int | None = Field(default=None, ge=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, gt=0)
    offset_scope: OffsetScopeLiteral = "unavailable"
    content_hash: str = Field(min_length=64, max_length=64)
    embedding_model: str
    embedding_revision: str
    untrusted_content: Literal[True] = True
    requires_external_authorization: Literal[True] = True


class SimilaritySearchResult(BaseModel):
    """Owner-scoped exact cosine similarity retrieval output."""

    query_sha256: str = Field(min_length=64, max_length=64)
    owner_id: str = Field(min_length=1, max_length=128)
    top_k: int = Field(ge=1)
    document_id_filter: str | None = None
    document_category_filter: RAGCategoryLiteral | None = None
    model_info: EmbeddingModelInfo
    matches: list[SimilaritySearchMatch] = Field(default_factory=list)
    processing_time_ms: float = Field(ge=0.0)
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class RetrievalStatistics(BaseModel):
    """Diagnostics for similarity retrieval, filtering, and context assembly."""

    candidates_retrieved: int = Field(ge=0)
    candidates_above_threshold: int = Field(ge=0)
    deduplicated_chunks_kept: int = Field(ge=0)
    total_context_chars: int = Field(ge=0)
    min_relevance_threshold: float
    max_context_chars: int = Field(ge=1)
    top_k: int = Field(ge=1)
    scores_calibrated: Literal[False] = False
    retrieval_time_ms: float = Field(ge=0.0)


class RetrievedContextResult(BaseModel):
    """Owner-scoped, deduplicated retrieval payload ready for Step A privacy preparation."""

    query_sha256: str = Field(min_length=64, max_length=64)
    owner_id: str = Field(min_length=1, max_length=128)
    has_sufficient_evidence: bool
    chunks: list[SimilaritySearchMatch] = Field(default_factory=list)
    formatted_context: str = ""
    statistics: RetrievalStatistics
    document_id_filter: str | None = None
    document_category_filter: RAGCategoryLiteral | None = None
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class AnswerCitation(BaseModel):
    """Verifiable citation grounded strictly in an authorized retrieved chunk."""

    document_id: str = Field(min_length=1, max_length=96)
    document_name: str
    document_category: RAGCategoryLiteral
    chunk_id: str = Field(min_length=1, max_length=128)
    page_number: int | None = Field(default=None, ge=1)
    supporting_quote: str = Field(min_length=1, max_length=500)
    similarity_score: float = Field(ge=-1.0, le=1.0)
    citation_verified: bool = True
    untrusted_content: Literal[True] = True


class PreparedRAGAnswerRequest(BaseModel):
    """Step A output awaiting explicit human privacy review before Gemini Q&A invocation."""

    preparation_id: str = Field(min_length=1, max_length=96)
    owner_id: str = Field(min_length=1, max_length=128)
    sanitized_question: str = Field(repr=False)
    sanitized_context: str = Field(default="", repr=False)
    proposed_outbound_payload: str = Field(repr=False)
    payload_sha256: str = Field(min_length=64, max_length=64)
    question_sha256: str = Field(min_length=64, max_length=64)
    context_sha256: str = Field(min_length=64, max_length=64)
    permitted_operation: Literal["rag_grounded_qa"] = "rag_grounded_qa"
    document_ids: list[str] = Field(default_factory=list)
    document_content_hashes: dict[str, str] = Field(default_factory=dict)
    retrieved_chunks: list[SimilaritySearchMatch] = Field(default_factory=list)
    retrieval_statistics: RetrievalStatistics
    has_sufficient_evidence: bool
    created_at_monotonic: float
    expires_at_monotonic: float
    privacy_warnings: list[str] = Field(default_factory=list)
    question_detected_entities: int | None = None
    question_masked_entities: int | None = None
    question_uncertain_detections: int = 0
    chunk_additional_redactions: int = 0
    retrieved_chunks_count: int = 0
    review_required: Literal[True] = True
    production_approved: Literal[False] = False


class RAGAuthorizationToken(BaseModel):
    """Server-verified Step B authorization bound to owner, exact question/context payload, and TTL."""

    authorized: bool
    preparation_id: str = Field(min_length=1, max_length=96)
    owner_id: str = Field(min_length=1, max_length=128)
    question_sha256: str = Field(min_length=64, max_length=64)
    context_sha256: str = Field(min_length=64, max_length=64)
    payload_sha256: str = Field(min_length=64, max_length=64)
    permitted_operation: Literal["rag_grounded_qa"] = "rag_grounded_qa"
    reviewer_confirmed: bool = False
    created_at_monotonic: float
    expires_at_monotonic: float


class RAGQuestionAnswerResponse(BaseModel):
    """Grounded RAG Q&A response with verified citations, stats, and privacy audit state."""

    question: str
    answer: str
    answer_status: AnswerStatusLiteral
    citations: list[AnswerCitation] = Field(default_factory=list)
    rejected_citations_count: int = Field(default=0, ge=0)
    retrieval_statistics: RetrievalStatistics
    retrieval_time_ms: float = Field(ge=0.0)
    generation_time_ms: float = Field(ge=0.0)
    total_processing_time_ms: float = Field(ge=0.0)
    privacy_authorization_status: str
    authorization_sha256: str | None = None
    model_version: str | None = None
    warnings: list[str] = Field(default_factory=list)
    citation_validation_disclaimer: str = (
        "Citation validation verifies that cited IDs and quotes exist in retrieved masked chunks; "
        "it does not independently guarantee real-world factual truth."
    )
    production_approved: Literal[False] = False
