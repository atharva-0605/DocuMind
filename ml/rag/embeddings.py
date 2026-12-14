"""Stage 4, Phase 4.2 local CPU SentenceTransformer embedding service for RAG."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ml.genai.config import disable_external_tracing_env
from ml.pii.error_analysis import assert_privacy_safe_payload
from ml.rag.config import RAGSettings, resolve_rag_settings
from ml.rag.schemas import (
    RAG_PRIVACY_WARNINGS,
    BatchEmbeddingResult,
    ChunkingResult,
    DocumentChunk,
    EmbeddedChunkRecord,
    EmbeddingModelInfo,
    QueryEmbeddingResult,
)

_logger = logging.getLogger("docusafe.rag.embeddings")


class EmbeddingInputError(ValueError):
    """Raised when input text, query, or chunk payload is empty, invalid, or non-masked."""


class EmbeddingTokenLimitError(ValueError):
    """Raised when input exceeds the embedding model max_seq_length instead of silently truncating."""


class EmbeddingValidationError(RuntimeError):
    """Raised when generated vectors fail dimension, finiteness, or normalization checks."""


class EmbeddingModelLoadError(RuntimeError):
    """Raised when loading or verifying the cached SentenceTransformer embedding model fails."""


@dataclass(frozen=True)
class CachedEmbeddingBundle:
    """Singleton CPU SentenceTransformer handle and pinned identity metadata."""

    model: SentenceTransformer
    model_name: str
    model_revision: str
    embedding_dimensions: int
    max_seq_length: int
    cpu_threads: int
    load_time_ms: float


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _model_dimension(st_model: Any) -> int:
    if hasattr(st_model, "get_embedding_dimension"):
        dim = st_model.get_embedding_dimension()
    else:  # pragma: no cover - older sentence-transformers fallback
        dim = st_model.get_sentence_embedding_dimension()
    if dim is None:
        raise EmbeddingModelLoadError("Loaded SentenceTransformer returned None embedding dimension.")
    return int(dim)


@lru_cache(maxsize=2)
def get_cached_embedding_model(
    model_source: str,
    *,
    model_name: str,
    model_revision: str,
    expected_dimensions: int = 384,
    expected_max_seq_length: int = 256,
    local_files_only: bool = True,
    cpu_threads: int = 2,
) -> CachedEmbeddingBundle:
    """Load the pinned SentenceTransformer on CPU once and reuse it across calls."""
    disable_external_tracing_env()
    t0 = time.perf_counter()

    torch.set_num_threads(max(1, int(cpu_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch disallows changing interop threads after parallel work has initialized.
        pass

    src_path = Path(model_source)
    use_local_dir = src_path.is_dir()
    resolved_source = str(src_path) if use_local_dir else model_name
    kwargs: dict[str, Any] = {
        "device": "cpu",
        "local_files_only": local_files_only,
    }
    if not use_local_dir and model_revision:
        kwargs["revision"] = model_revision

    try:
        st_model = SentenceTransformer(resolved_source, **kwargs)
    except Exception as exc:
        raise EmbeddingModelLoadError(
            f"Failed to load local embedding model {resolved_source!r}: {type(exc).__name__}"
        ) from exc

    st_model.eval()
    actual_dim = _model_dimension(st_model)
    if actual_dim != int(expected_dimensions):
        raise EmbeddingModelLoadError(
            f"Embedding dimension mismatch: expected {expected_dimensions}, got {actual_dim}."
        )

    model_max_len = int(getattr(st_model, "max_seq_length", expected_max_seq_length))
    eff_max_len = min(model_max_len, int(expected_max_seq_length))
    st_model.max_seq_length = eff_max_len

    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _logger.info(
        "Loaded embedding model name=%s rev=%s dim=%d max_seq_len=%d threads=%d load_ms=%.2f",
        model_name,
        model_revision,
        actual_dim,
        eff_max_len,
        cpu_threads,
        load_ms,
    )
    return CachedEmbeddingBundle(
        model=st_model,
        model_name=model_name,
        model_revision=model_revision,
        embedding_dimensions=actual_dim,
        max_seq_length=eff_max_len,
        cpu_threads=cpu_threads,
        load_time_ms=load_ms,
    )


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute finite cosine similarity between two equal-length numeric vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise EmbeddingInputError(
            f"Vectors must share positive equal length; got {len(vec_a)} and {len(vec_b)}."
        )
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise EmbeddingValidationError("Cosine similarity received non-finite vector values.")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        raise EmbeddingValidationError("Cannot compute cosine similarity on zero-norm vector.")
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, sim))


class EmbeddingService:
    """Privacy-safe local CPU embedding service for Phase 4.1 masked chunks and queries."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        *,
        bundle: CachedEmbeddingBundle | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings or resolve_rag_settings()
        self._bundle = bundle
        self._load_lock = threading.Lock()

    def is_loaded(self) -> bool:
        """Return True if the SentenceTransformer bundle is already loaded in memory."""
        return self._bundle is not None

    def get_model_bundle(self) -> CachedEmbeddingBundle:
        """Return lazily loaded cached SentenceTransformer bundle without reloading."""
        if self._bundle is not None:
            return self._bundle
        with self._load_lock:
            if self._bundle is None:
                model_dir = self.settings.resolved_embedding_model_dir()
                source = str(model_dir) if model_dir.is_dir() else self.settings.embedding_model_name
                self._bundle = get_cached_embedding_model(
                    source,
                    model_name=self.settings.embedding_model_name,
                    model_revision=self.settings.embedding_model_revision,
                    expected_dimensions=self.settings.embedding_dimensions,
                    expected_max_seq_length=self.settings.embedding_max_seq_length,
                    local_files_only=self.settings.embedding_local_files_only,
                    cpu_threads=self.settings.embedding_cpu_threads,
                )
        return self._bundle

    def model_info(self) -> EmbeddingModelInfo:
        bundle = self.get_model_bundle()
        return EmbeddingModelInfo(
            model_name=bundle.model_name,
            model_revision=bundle.model_revision,
            embedding_dimensions=bundle.embedding_dimensions,
            max_seq_length=bundle.max_seq_length,
            normalized=self.settings.embedding_normalize,
            device="cpu",
            cpu_threads=bundle.cpu_threads,
        )

    def count_tokens(self, text: str) -> int:
        """Count exact tokenizer sequence length without silent truncation."""
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingInputError("Input text must be a non-empty string.")
        bundle = self.get_model_bundle()
        tokenizer = bundle.model.tokenizer
        encoded = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        return len(encoded)

    def _validate_texts_and_tokens(self, texts: Sequence[str], *, context_label: str) -> list[int]:
        if not texts:
            raise EmbeddingInputError(f"Cannot embed empty sequence of {context_label}.")
        bundle = self.get_model_bundle()
        tokenizer = bundle.model.tokenizer
        max_len = bundle.max_seq_length
        token_counts: list[int] = []

        for idx, txt in enumerate(texts):
            if not isinstance(txt, str) or not txt.strip():
                raise EmbeddingInputError(f"{context_label}[{idx}] cannot be empty or whitespace-only.")
            if len(txt) > self.settings.max_chunking_chars:
                raise EmbeddingInputError(
                    f"{context_label}[{idx}] length ({len(txt)}) exceeds max_chunking_chars ({self.settings.max_chunking_chars})."
                )
            tok_ids = tokenizer.encode(txt, add_special_tokens=True, truncation=False)
            t_cnt = len(tok_ids)
            if t_cnt > max_len:
                raise EmbeddingTokenLimitError(
                    f"{context_label}[{idx}] has {t_cnt} tokens, exceeding model limit max_seq_length={max_len}; "
                    "silent truncation is blocked."
                )
            token_counts.append(t_cnt)
        return token_counts

    def _encode_and_validate(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        bundle = self.get_model_bundle()
        torch.set_num_threads(max(1, int(bundle.cpu_threads)))
        with torch.inference_mode():
            arr = bundle.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=self.settings.embedding_normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        vectors = np.asarray(arr, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        expected_shape = (len(texts), bundle.embedding_dimensions)
        if vectors.shape != expected_shape:
            raise EmbeddingValidationError(
                f"Invalid embedding shape: expected {expected_shape}, got {vectors.shape}."
            )
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingValidationError("Embedding inference returned NaN or Inf values.")

        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= 1e-6) or np.any(~np.isfinite(norms)):
            raise EmbeddingValidationError("Embedding inference produced zero-norm or invalid vector.")
        if self.settings.embedding_normalize and np.any(np.abs(norms - 1.0) > 1e-3):
            raise EmbeddingValidationError("Normalized embeddings failed unit L2 norm tolerance.")
        return vectors

    def embed_text(self, text: str) -> list[float]:
        """Embed a single validated text within token limit into a finite normalized 384-D vector."""
        self._validate_texts_and_tokens([text], context_label="text")
        t0 = time.perf_counter()
        vectors = self._encode_and_validate([text], batch_size=1)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _logger.info(
            "Embedded single text dim=%d elapsed_ms=%.2f",
            vectors.shape[1],
            elapsed_ms,
        )
        return [float(x) for x in vectors[0].tolist()]

    def embed_query(self, query: str) -> QueryEmbeddingResult:
        """Embed a search query locally without logging or storing raw query text."""
        token_counts = self._validate_texts_and_tokens([query], context_label="query")
        t0 = time.perf_counter()
        vectors = self._encode_and_validate([query], batch_size=1)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        info = self.model_info()
        _logger.info(
            "Embedded query model=%s dim=%d tokens=%d elapsed_ms=%.2f",
            info.model_name,
            info.embedding_dimensions,
            token_counts[0],
            elapsed_ms,
        )
        return QueryEmbeddingResult(
            query_sha256=_sha256_text(query),
            token_count=token_counts[0],
            embedding=[float(x) for x in vectors[0].tolist()],
            model_info=info,
            processing_time_ms=elapsed_ms,
        )

    def embed_chunks(
        self,
        chunks_or_result: ChunkingResult | Sequence[DocumentChunk],
        *,
        batch_size: int | None = None,
        require_privacy_masked: bool = True,
    ) -> BatchEmbeddingResult:
        """Generate normalized 384-D embeddings for privacy-masked document chunks in bounded batches."""
        if isinstance(chunks_or_result, ChunkingResult):
            chunks = list(chunks_or_result.chunks)
            doc_id = chunks_or_result.document_id
            doc_cat = chunks_or_result.document_category
            warnings_out = list(chunks_or_result.privacy_warnings)
        else:
            chunks = list(chunks_or_result)
            if not chunks:
                raise EmbeddingInputError("Cannot generate embeddings for empty chunk list.")
            doc_id = chunks[0].metadata.document_id
            doc_cat = chunks[0].metadata.document_category
            warnings_out = list(RAG_PRIVACY_WARNINGS)

        if not chunks:
            raise EmbeddingInputError("Cannot generate embeddings when total_chunks is zero.")

        if require_privacy_masked:
            unmasked = [c.metadata.chunk_id for c in chunks if not c.metadata.privacy_masked]
            if unmasked:
                raise EmbeddingInputError(
                    f"Refusing to embed chunk(s) not marked privacy_masked=True: {unmasked[:3]}"
                )

        eff_batch = int(batch_size if batch_size is not None else self.settings.embedding_batch_size)
        if eff_batch < 1 or eff_batch > 64:
            raise EmbeddingInputError(f"batch_size must be within [1, 64], got {eff_batch}.")

        texts = [c.chunk_text for c in chunks]
        token_counts = self._validate_texts_and_tokens(texts, context_label="chunk")

        t0 = time.perf_counter()
        vectors = self._encode_and_validate(texts, batch_size=eff_batch)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        info = self.model_info()

        records: list[EmbeddedChunkRecord] = []
        for idx, (chunk, tok_cnt) in enumerate(zip(chunks, token_counts)):
            vec_list = [float(x) for x in vectors[idx].tolist()]
            rec_meta = chunk.metadata
            assert_privacy_safe_payload(rec_meta.model_dump(), "rag_embedded_chunk_metadata")
            records.append(
                EmbeddedChunkRecord(
                    chunk_id=rec_meta.chunk_id,
                    document_id=rec_meta.document_id,
                    document_category=rec_meta.document_category,
                    chunk_index=rec_meta.chunk_index,
                    page_number=rec_meta.page_number,
                    char_start=rec_meta.char_start,
                    char_end=rec_meta.char_end,
                    offset_scope=rec_meta.offset_scope,
                    content_hash=rec_meta.content_hash,
                    chunk_text=chunk.chunk_text,
                    metadata=rec_meta,
                    token_count=tok_cnt,
                    embedding=vec_list,
                    embedding_dimensions=info.embedding_dimensions,
                    model_name=info.model_name,
                    model_revision=info.model_revision,
                    normalized=info.normalized,
                )
            )

        _logger.info(
            "Embedded chunk batch doc_id=%s category=%s chunks=%d batch_size=%d dim=%d elapsed_ms=%.2f",
            doc_id,
            doc_cat,
            len(records),
            eff_batch,
            info.embedding_dimensions,
            elapsed_ms,
        )
        return BatchEmbeddingResult(
            document_id=doc_id,
            document_category=doc_cat,
            model_info=info,
            batch_size_used=eff_batch,
            total_chunks=len(records),
            records=records,
            processing_time_ms=elapsed_ms,
            privacy_warnings=warnings_out,
        )
