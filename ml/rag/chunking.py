"""Stage 4, Phase 4.1 privacy-aware document chunking built on LangChain RecursiveCharacterTextSplitter."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ml.config import UNKNOWN_CLASS
from ml.genai.config import disable_external_tracing_env
from ml.genai.privacy import sanitize_external_references
from ml.pii.error_analysis import assert_privacy_safe_payload
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG, HybridPIIConfig, predict_pii_neural
from ml.pii.masking import get_cached_pii_model, mask_sensitive_text
from ml.rag.config import RAG_SUPPORTED_CATEGORIES, RAGSettings, resolve_rag_settings
from ml.rag.schemas import (
    RAG_PRIVACY_WARNINGS,
    ChunkingResult,
    ChunkMetadata,
    DocumentChunk,
    OffsetScopeLiteral,
    PageInput,
    RAGCategoryLiteral,
)

if TYPE_CHECKING:
    from backend.services.document_service import ExtractedDocument

_logger = logging.getLogger("docusafe.rag.chunking")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    ", ",
    " ",
    "",
)


class ChunkingInputError(ValueError):
    """Raised when input document text or category is empty, invalid, or unusable for chunking."""


class ChunkingLimitError(ValueError):
    """Raised when input text exceeds safe character or chunk-count bounds."""


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_category(category: str | None) -> RAGCategoryLiteral:
    if category is None or not str(category).strip():
        return "Unknown"
    cand = str(category).strip()
    if cand not in RAG_SUPPORTED_CATEGORIES:
        raise ChunkingInputError(
            f"Unsupported document_category {category!r}; expected one of {sorted(RAG_SUPPORTED_CATEGORIES)}."
        )
    return cand  # type: ignore[return-value]


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    if chunk_size < 100 or chunk_size > 8000:
        raise ChunkingInputError(f"chunk_size must be within [100, 8000], got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ChunkingInputError(
            f"chunk_overlap ({chunk_overlap}) must be >= 0 and strictly < chunk_size ({chunk_size})."
        )
    return RecursiveCharacterTextSplitter(
        separators=list(DEFAULT_SEPARATORS),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
        keep_separator=True,
        strip_whitespace=True,
        add_start_index=True,
    )


def _subsplit_if_over_token_limit(
    raw_items: list[tuple[str, int]],
    *,
    source_text: str,
    max_chunk_tokens: int | None,
    token_counter: Callable[[str], int] | None,
) -> list[tuple[str, int]]:
    """Refinement pass preventing silent embedding truncation when dense chunks exceed token limits."""
    if max_chunk_tokens is None or token_counter is None:
        return raw_items
    out: list[tuple[str, int]] = []
    for piece, rep_start in raw_items:
        tok_cnt = token_counter(piece)
        if tok_cnt <= max_chunk_tokens:
            out.append((piece, rep_start))
            continue
        # Estimate safer character ceiling proportionally, bounded >= 100 chars
        ratio = max(0.2, min(0.85, (max_chunk_tokens - 8) / max(1, tok_cnt)))
        sub_size = max(100, int(len(piece) * ratio))
        sub_overlap = min(max(0, sub_size // 5), sub_size - 1)
        sub_splitter = _build_splitter(sub_size, sub_overlap)
        base_offset = (
            rep_start
            if (rep_start >= 0 and source_text[rep_start : rep_start + len(piece)] == piece)
            else source_text.find(piece)
        )
        for sub_doc in sub_splitter.create_documents([piece]):
            sub_txt = (sub_doc.page_content or "").strip()
            if not sub_txt:
                continue
            sub_start = sub_doc.metadata.get("start_index", -1)
            eff_start = (
                base_offset + int(sub_start)
                if (base_offset >= 0 and isinstance(sub_start, int) and sub_start >= 0)
                else -1
            )
            out.append((sub_txt, eff_start))
    return out


def _split_single_unit(
    text: str,
    *,
    splitter: RecursiveCharacterTextSplitter,
    min_chunk_chars: int,
    offset_scope: OffsetScopeLiteral,
    max_chunk_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[tuple[str, int | None, int | None, OffsetScopeLiteral]]:
    """Split normalized unit text while verifying offsets and filtering empty/duplicate remnants."""
    clean_unit = text.strip()
    if not clean_unit or not _ALNUM_RE.search(clean_unit):
        return []

    lc_docs = splitter.create_documents([text])
    raw_items: list[tuple[str, int]] = []
    for doc in lc_docs:
        piece = (doc.page_content or "").strip()
        if not piece:
            continue
        start_idx = doc.metadata.get("start_index", -1)
        raw_items.append((piece, int(start_idx) if isinstance(start_idx, int) else -1))

    # Fallback when short valid text produced zero usable chunks under whitespace stripping
    if not raw_items and len(clean_unit) > 0:
        idx = text.find(clean_unit)
        raw_items = [(clean_unit, idx if idx >= 0 else -1)]

    raw_items = _subsplit_if_over_token_limit(
        raw_items,
        source_text=text,
        max_chunk_tokens=max_chunk_tokens,
        token_counter=token_counter,
    )

    cleaned: list[tuple[str, int | None, int | None, OffsetScopeLiteral]] = []
    search_cursor = 0

    for piece, reported_start in raw_items:
        if not _ALNUM_RE.search(piece):
            continue
        if cleaned:
            prev_txt = cleaned[-1][0]
            if piece == prev_txt:
                continue
            if len(piece) < min_chunk_chars and prev_txt.endswith(piece):
                continue

        char_start: int | None = None
        char_end: int | None = None
        scope: OffsetScopeLiteral = "unavailable"

        if (
            reported_start >= 0
            and reported_start + len(piece) <= len(text)
            and text[reported_start : reported_start + len(piece)] == piece
        ):
            char_start = reported_start
            char_end = reported_start + len(piece)
            scope = offset_scope
            search_cursor = max(search_cursor, char_start + 1)
        else:
            found_at = text.find(piece, search_cursor)
            if found_at >= 0:
                char_start = found_at
                char_end = found_at + len(piece)
                scope = offset_scope
                search_cursor = found_at + 1

        cleaned.append((piece, char_start, char_end, scope))

    return cleaned


class DocumentChunker:
    """CPU-only, memory-bounded document chunker producing metadata-rich masked RAG chunks."""

    def __init__(self, settings: RAGSettings | None = None) -> None:
        disable_external_tracing_env()
        self.settings = settings or resolve_rag_settings()

    def chunk_masked_document(
        self,
        *,
        masked_text: str | None = None,
        pages: Sequence[str | PageInput] | None = None,
        document_id: str | None = None,
        document_category: str = UNKNOWN_CLASS,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        max_chunk_tokens: int | None = None,
        token_counter: Callable[[str], int] | None = None,
        extra_privacy_warnings: Sequence[str] = (),
    ) -> ChunkingResult:
        """Chunk already-masked text or page-scoped masked text without inventing offsets/pages."""
        if (masked_text is None and pages is None) or (masked_text is not None and pages is not None):
            raise ChunkingInputError("Provide exactly one of masked_text or pages.")

        eff_cat = _normalize_category(document_category)
        eff_size = int(chunk_size if chunk_size is not None else self.settings.chunk_size)
        eff_overlap = int(chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap)
        splitter = _build_splitter(eff_size, eff_overlap)

        normalized_units: list[tuple[int | None, str]] = []
        page_boundaries_preserved = False
        total_pages: int | None = None

        if pages is not None:
            raw_pages: list[PageInput] = []
            for idx, item in enumerate(pages, start=1):
                if isinstance(item, PageInput):
                    raw_pages.append(PageInput(page_number=item.page_number, text=_normalize_text(item.text)))
                else:
                    if not isinstance(item, str):
                        raise ChunkingInputError(f"Page entry {idx} must be str or PageInput.")
                    raw_pages.append(PageInput(page_number=idx, text=_normalize_text(item)))

            if not raw_pages:
                raise ChunkingInputError("Cannot chunk empty pages sequence.")

            total_pages = len(raw_pages)
            usable_pages = [p for p in raw_pages if p.text.strip() and _ALNUM_RE.search(p.text)]
            if not usable_pages:
                raise ChunkingInputError("No usable alphanumeric text present across provided pages.")

            combined_source = "\n\n".join(p.text for p in usable_pages)
            if len(combined_source) > self.settings.max_chunking_chars:
                raise ChunkingLimitError(
                    f"Combined page text ({len(combined_source):,} chars) exceeds max_chunking_chars ({self.settings.max_chunking_chars:,})."
                )

            if self.settings.preserve_page_boundaries:
                page_boundaries_preserved = True
                for p in usable_pages:
                    normalized_units.append((p.page_number, p.text))
            else:
                normalized_units.append((None, combined_source))
        else:
            assert masked_text is not None
            if not isinstance(masked_text, str):
                raise ChunkingInputError(f"Expected masked_text to be str, got {type(masked_text).__name__}.")
            norm_txt = _normalize_text(masked_text)
            if not norm_txt.strip() or not _ALNUM_RE.search(norm_txt):
                raise ChunkingInputError("Cannot chunk empty, whitespace-only, or non-usable document text.")
            if len(norm_txt) > self.settings.max_chunking_chars:
                raise ChunkingLimitError(
                    f"Document text ({len(norm_txt):,} chars) exceeds max_chunking_chars ({self.settings.max_chunking_chars:,})."
                )
            combined_source = norm_txt
            normalized_units.append((None, norm_txt))

        source_hash = _sha256_hex(combined_source)
        safe_doc_id = (document_id or f"doc_{source_hash[:16]}").strip()
        if not safe_doc_id:
            safe_doc_id = f"doc_{source_hash[:16]}"

        chunks_out: list[DocumentChunk] = []
        chunk_idx = 0

        for page_num, unit_text in normalized_units:
            scope: OffsetScopeLiteral = "page_text" if page_num is not None else "document_text"
            unit_chunks = _split_single_unit(
                unit_text,
                splitter=splitter,
                min_chunk_chars=self.settings.min_chunk_chars,
                offset_scope=scope,
                max_chunk_tokens=max_chunk_tokens,
                token_counter=token_counter,
            )
            for piece_text, c_start, c_end, verified_scope in unit_chunks:
                c_hash = _sha256_hex(piece_text)
                chunk_id = f"{safe_doc_id}_c{chunk_idx:04d}_{c_hash[:12]}"
                meta = ChunkMetadata(
                    chunk_id=chunk_id,
                    document_id=safe_doc_id,
                    document_category=eff_cat,
                    chunk_index=chunk_idx,
                    page_number=page_num,
                    char_start=c_start,
                    char_end=c_end,
                    offset_scope=verified_scope,
                    content_hash=c_hash,
                    privacy_masked=True,
                )
                assert_privacy_safe_payload(meta.model_dump(), "rag_chunk_metadata")
                chunks_out.append(DocumentChunk(chunk_text=piece_text, metadata=meta))
                chunk_idx += 1
                if len(chunks_out) > self.settings.max_chunks_per_document:
                    raise ChunkingLimitError(
                        f"Chunk count exceeded max_chunks_per_document ({self.settings.max_chunks_per_document})."
                    )

        if not chunks_out:
            raise ChunkingInputError("Document produced zero non-empty usable chunks.")

        warnings_out = list(RAG_PRIVACY_WARNINGS)
        for w in extra_privacy_warnings:
            ws = str(w).strip()
            if ws and ws not in warnings_out:
                warnings_out.append(ws)

        _logger.info(
            "Chunked masked document doc_id=%s category=%s chunks=%d page_boundaries=%s size=%d overlap=%d",
            safe_doc_id,
            eff_cat,
            len(chunks_out),
            page_boundaries_preserved,
            eff_size,
            eff_overlap,
        )
        return ChunkingResult(
            document_id=safe_doc_id,
            document_category=eff_cat,
            chunk_size_config=eff_size,
            chunk_overlap_config=eff_overlap,
            page_boundaries_preserved=page_boundaries_preserved,
            total_pages=total_pages,
            total_chunks=len(chunks_out),
            chunks=chunks_out,
            masked_source_sha256=source_hash,
            privacy_warnings=warnings_out,
        )

    def prepare_and_chunk_document(
        self,
        *,
        raw_text: str | None = None,
        raw_pages: Sequence[str] | None = None,
        extracted_doc: ExtractedDocument | None = None,
        document_id: str | None = None,
        document_category: str = UNKNOWN_CLASS,
        model: Any = None,
        tokenizer: Any = None,
        hybrid_config: HybridPIIConfig | None = None,
        skip_stage2_model: bool = False,
        include_external_reference_sanitization: bool = False,
        caller_redactions: Sequence[str] = (),
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> ChunkingResult:
        """Mask raw text/pages/ExtractedDocument using Stage 2 PII service and chunk without external calls."""
        provided = sum(x is not None for x in (raw_text, raw_pages, extracted_doc))
        if provided != 1:
            raise ChunkingInputError("Provide exactly one of raw_text, raw_pages, or extracted_doc.")

        eff_cfg = hybrid_config or DOCUMENT_AWARE_PII_CONFIG
        eff_model = model
        eff_tok = tokenizer
        if not skip_stage2_model and (eff_model is None or eff_tok is None):
            bundle = get_cached_pii_model()
            eff_model = bundle.model
            eff_tok = bundle.tokenizer

        extra_notes: list[str] = []

        def _mask_unit(txt: str) -> str:
            pre_spans = (
                predict_pii_neural(txt, model=eff_model, tokenizer=eff_tok)
                if not skip_stage2_model and txt.strip()
                else None
            )
            masked_res = mask_sensitive_text(
                txt,
                mode="entity_replacement",
                include_indian_pii=True,
                preserve_subtype_placeholders=True,
                model=eff_model,
                tokenizer=eff_tok,
                precomputed_neural_spans=pre_spans,
                hybrid_config=eff_cfg,
                skip_automated_detection=skip_stage2_model,
            )
            for reason in masked_res.get("review_reasons", []):
                rs = str(reason).strip()
                if rs and rs not in extra_notes:
                    extra_notes.append(rs)

            out_txt = str(masked_res["masked_text"])
            if include_external_reference_sanitization or caller_redactions:
                out_txt, _, _ = sanitize_external_references(
                    out_txt,
                    mask_dates=False,
                    mask_institution_names=False,
                    caller_redactions=caller_redactions,
                )
            return out_txt

        target_pages: Sequence[str] | None = raw_pages
        target_text: str | None = raw_text

        if extracted_doc is not None:
            for flg in extracted_doc.extraction_quality_flags:
                extra_notes.append(f"extraction_flag:{flg}")
            if extracted_doc.raw_page_texts:
                target_pages = extracted_doc.raw_page_texts
                target_text = None
            else:
                target_text = extracted_doc.raw_text or extracted_doc.cleaned_text
                target_pages = None

        if target_pages is not None:
            if not target_pages:
                raise ChunkingInputError("Cannot mask and chunk empty raw_pages.")
            masked_pages: list[PageInput] = []
            for p_idx, p_txt in enumerate(target_pages, start=1):
                if not isinstance(p_txt, str):
                    raise ChunkingInputError(f"Page {p_idx} must be str.")
                if not p_txt.strip() or not _ALNUM_RE.search(p_txt):
                    masked_pages.append(PageInput(page_number=p_idx, text=""))
                    continue
                masked_pages.append(PageInput(page_number=p_idx, text=_mask_unit(p_txt)))
            return self.chunk_masked_document(
                pages=masked_pages,
                document_id=document_id,
                document_category=document_category,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                extra_privacy_warnings=extra_notes,
            )

        assert target_text is not None
        if not target_text.strip() or not _ALNUM_RE.search(target_text):
            raise ChunkingInputError("Cannot mask and chunk empty or non-usable raw_text.")
        masked_single = _mask_unit(target_text)
        return self.chunk_masked_document(
            masked_text=masked_single,
            document_id=document_id,
            document_category=document_category,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            extra_privacy_warnings=extra_notes,
        )


def chunk_document_text(
    masked_text: str,
    *,
    document_id: str | None = None,
    document_category: str = UNKNOWN_CLASS,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    settings: RAGSettings | None = None,
) -> ChunkingResult:
    """Convenience function chunking already-masked document text cleanly."""
    return DocumentChunker(settings=settings).chunk_masked_document(
        masked_text=masked_text,
        document_id=document_id,
        document_category=document_category,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
