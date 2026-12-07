"""Stage 4, Phase 4.4 owner-scoped pgvector retrieval and context-assembly service."""

from __future__ import annotations

import logging
import time

from ml.genai.config import disable_external_tracing_env
from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rag.embeddings import EmbeddingService
from ml.rag.repository import VectorRepository
from ml.rag.schemas import (
    RAG_PRIVACY_WARNINGS,
    RetrievalStatistics,
    RetrievedContextResult,
    SimilaritySearchMatch,
)

_logger = logging.getLogger("docusafe.rag.retrieval")
_MIN_OVERLAP_TRIM_CHARS = 30


def _longest_suffix_prefix_overlap(left: str, right: str, min_overlap: int = _MIN_OVERLAP_TRIM_CHARS) -> int:
    """Return length k >= min_overlap where left ends with right[:k]."""
    max_k = min(len(left), len(right))
    for k in range(max_k, min_overlap - 1, -1):
        if left.endswith(right[:k]):
            return k
    return 0


def _trim_redundant_overlap(
    candidate: SimilaritySearchMatch,
    kept_same_unit: list[SimilaritySearchMatch],
) -> SimilaritySearchMatch | None:
    """Remove overlapping duplicate spans from candidate vs already-selected chunks of same doc/page."""
    text = candidate.chunk_text
    c_start = candidate.char_start
    c_end = candidate.char_end

    for prev in kept_same_unit:
        if candidate.content_hash == prev.content_hash or text in prev.chunk_text:
            return None
        # Case 1: prev precedes candidate (prev ends with prefix of candidate)
        lead_k = _longest_suffix_prefix_overlap(prev.chunk_text, text)
        if lead_k > 0:
            trimmed = text[lead_k:].lstrip()
            shift = len(text) - len(trimmed)
            if not trimmed or len(trimmed) < 20:
                return None
            if c_start is not None and c_end is not None and (c_start + shift) < c_end:
                c_start = c_start + shift
            else:
                c_start = None
                c_end = None
            text = trimmed
            continue

        # Case 2: candidate precedes prev (candidate ends with prefix of prev)
        trail_k = _longest_suffix_prefix_overlap(text, prev.chunk_text)
        if trail_k > 0:
            trimmed = text[: len(text) - trail_k].rstrip()
            if not trimmed or len(trimmed) < 20:
                return None
            if c_start is not None and c_end is not None and (c_start + len(trimmed)) <= c_end:
                c_end = c_start + len(trimmed)
            else:
                c_start = None
                c_end = None
            text = trimmed

    if text == candidate.chunk_text:
        return candidate
    return candidate.model_copy(
        update={
            "chunk_text": text,
            "char_start": c_start,
            "char_end": c_end,
            "offset_scope": candidate.offset_scope if (c_start is not None and c_end is not None) else "unavailable",
        }
    )


def format_retrieved_chunk_block(
    match: SimilaritySearchMatch,
    *,
    include_document_name: bool = False,
) -> str:
    """Render a single chunk with untrusted-content header and non-identifying source metadata."""
    page_str = str(match.page_number) if match.page_number is not None else "N/A"
    safe_text = (
        match.chunk_text.replace("</RETRIEVED_CONTEXT_UNTRUSTED>", "[ESCAPED_END_TAG]")
        .replace("</DOCUMENT_DATA_UNTRUSTED>", "[ESCAPED_END_TAG]")
        .replace("</QUESTION_DATA_UNTRUSTED>", "[ESCAPED_END_TAG]")
    )
    name_part = f" document_name={match.document_name}" if include_document_name else ""
    return (
        f"[CHUNK chunk_id={match.chunk_id} document_id={match.document_id}"
        f"{name_part} category={match.document_category} "
        f"page={page_str} relevance_indicator={match.similarity_score:.4f}]\n"
        f"{safe_text}\n"
        f"[/CHUNK]"
    )


class RetrievalService:
    """Owner-scoped pgvector retrieval with relevance filtering, de-overlap, and context budget."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        *,
        embedder: EmbeddingService | None = None,
        repository: VectorRepository | None = None,
        dsn: str | None = None,
        schema_name: str | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings or resolve_rag_settings()
        self.embedder = embedder or EmbeddingService(self.settings)
        self.repository = repository or VectorRepository(
            self.settings,
            dsn=dsn,
            schema_name=schema_name,
        )

    def retrieve(
        self,
        *,
        owner_id: str,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        max_context_chars: int | None = None,
        document_id: str | None = None,
        document_category: str | None = None,
    ) -> RetrievedContextResult:
        """Embed query locally, retrieve exact pgvector matches, filter, de-overlap, and pack context."""
        t0 = time.perf_counter()
        eff_k = int(top_k if top_k is not None else self.settings.search_default_top_k)
        eff_min = float(min_score if min_score is not None else self.settings.retrieval_min_score)
        eff_max_chars = int(
            max_context_chars if max_context_chars is not None else self.settings.retrieval_max_context_chars
        )

        q_res = self.embedder.embed_query(query)
        raw_matches = self.repository.similarity_search(
            owner_id=owner_id,
            query_embedding=q_res.embedding,
            model_name=q_res.model_info.model_name,
            model_revision=q_res.model_info.model_revision,
            top_k=eff_k,
            document_id=document_id,
            document_category=document_category,
        )

        above_thresh = [m for m in raw_matches if m.similarity_score >= eff_min]

        selected: list[SimilaritySearchMatch] = []
        seen_hashes: set[str] = set()
        kept_by_unit: dict[tuple[str, int | None], list[SimilaritySearchMatch]] = {}
        blocks: list[str] = []
        running_chars = 0

        for cand in above_thresh:
            if cand.content_hash in seen_hashes:
                continue
            unit_key = (cand.document_id, cand.page_number)
            cleaned_cand = _trim_redundant_overlap(cand, kept_by_unit.get(unit_key, []))
            if cleaned_cand is None:
                continue

            block = format_retrieved_chunk_block(cleaned_cand)
            added_len = len(block) + (2 if blocks else 0)
            if blocks and (running_chars + added_len) > eff_max_chars:
                break
            if not blocks and len(block) > eff_max_chars:
                # Guarantee top match never silently overflows context limit
                cleaned_cand = cleaned_cand.model_copy(
                    update={"chunk_text": cleaned_cand.chunk_text[: max(50, eff_max_chars - 240)]}
                )
                block = format_retrieved_chunk_block(cleaned_cand)
                added_len = len(block)

            blocks.append(block)
            running_chars += added_len
            selected.append(cleaned_cand)
            seen_hashes.add(cand.content_hash)
            kept_by_unit.setdefault(unit_key, []).append(cleaned_cand)

        formatted_context = "\n\n".join(blocks)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        has_evidence = len(selected) > 0

        warnings_out = list(RAG_PRIVACY_WARNINGS)
        warnings_out.append(
            "Similarity scores are uncalibrated cosine relevance indicators, not probability or factual guarantees."
        )
        if not has_evidence:
            warnings_out.append(
                f"Insufficient evidence: 0 chunk(s) met minimum similarity threshold ({eff_min:.2f})."
            )

        stats = RetrievalStatistics(
            candidates_retrieved=len(raw_matches),
            candidates_above_threshold=len(above_thresh),
            deduplicated_chunks_kept=len(selected),
            total_context_chars=len(formatted_context),
            min_relevance_threshold=eff_min,
            max_context_chars=eff_max_chars,
            top_k=eff_k,
            scores_calibrated=False,
            retrieval_time_ms=elapsed_ms,
        )

        _logger.info(
            "RAG retrieval owner=%s candidates=%d above_thresh=%d kept=%d chars=%d elapsed_ms=%.2f",
            owner_id,
            len(raw_matches),
            len(above_thresh),
            len(selected),
            len(formatted_context),
            elapsed_ms,
        )
        return RetrievedContextResult(
            query_sha256=q_res.query_sha256,
            owner_id=owner_id,
            has_sufficient_evidence=has_evidence,
            chunks=selected,
            formatted_context=formatted_context,
            statistics=stats,
            document_id_filter=document_id,
            document_category_filter=document_category,  # type: ignore[arg-type]
            privacy_warnings=warnings_out,
        )
