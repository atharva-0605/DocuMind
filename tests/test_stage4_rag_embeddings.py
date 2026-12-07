"""Stage 4, Phase 4.2 unit & semantic similarity tests for local MiniLM embeddings."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from ml.rag import (
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_CPU_THREADS,
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL_NAME,
    PINNED_EMBEDDING_MODEL_REVISION,
    DocumentChunker,
    EmbeddingInputError,
    EmbeddingService,
    EmbeddingTokenLimitError,
    EmbeddingValidationError,
    RAGSettings,
    cosine_similarity,
    get_cached_embedding_model,
)


def _service() -> EmbeddingService:
    return EmbeddingService(RAGSettings(_env_file=None))


def test_embedding_config_caching_single_and_batch_mapping() -> None:
    """Verify singleton model cache, 384-D finite normalized vectors, and chunk metadata provenance."""
    svc1 = _service()
    svc2 = _service()
    b1 = svc1.get_model_bundle()
    b2 = svc2.get_model_bundle()
    assert b1 is b2  # Cached singleton instance reused without reload
    assert b1.model_name == DEFAULT_EMBEDDING_MODEL_NAME
    assert b1.model_revision == PINNED_EMBEDDING_MODEL_REVISION
    assert b1.embedding_dimensions == DEFAULT_EMBEDDING_DIMENSIONS == 384
    assert b1.cpu_threads == DEFAULT_EMBEDDING_CPU_THREADS == 2
    assert svc1.settings.embedding_batch_size == DEFAULT_EMBEDDING_BATCH_SIZE == 8

    # Single-text embedding check
    vec = svc1.embed_text("Monthly cloud invoice subtotal USD 400.00 tax USD 40.00 total USD 440.00.")
    assert len(vec) == 384
    assert all(math.isfinite(x) for x in vec)
    assert abs(float(np.linalg.norm(vec)) - 1.0) <= 1e-4

    # Batch chunk embedding preserving exact Phase 4.1 chunk provenance
    chunker = DocumentChunker(RAGSettings(_env_file=None))
    clauses = "\n\n".join(
        f"Clause {i}: Quarterly SLA billing settlement for [PERSON] ([EMAIL]) ref [DOCUMENT_REF]."
        for i in range(1, 14)
    )
    chunk_res = chunker.chunk_masked_document(
        masked_text=clauses,
        document_id="doc_embed_001",
        document_category="Invoice",
    )
    batch_res = svc1.embed_chunks(chunk_res, batch_size=2)
    assert batch_res.document_id == "doc_embed_001"
    assert batch_res.document_category == "Invoice"
    assert batch_res.batch_size_used == 2
    assert batch_res.total_chunks == chunk_res.total_chunks
    assert batch_res.model_info.model_name == DEFAULT_EMBEDDING_MODEL_NAME
    assert batch_res.model_info.model_revision == PINNED_EMBEDDING_MODEL_REVISION
    assert batch_res.model_info.embedding_dimensions == 384
    assert batch_res.production_approved is False

    for src_chunk, rec in zip(chunk_res.chunks, batch_res.records):
        assert rec.chunk_id == src_chunk.metadata.chunk_id
        assert rec.document_id == src_chunk.metadata.document_id
        assert rec.chunk_index == src_chunk.metadata.chunk_index
        assert rec.char_start == src_chunk.metadata.char_start
        assert rec.char_end == src_chunk.metadata.char_end
        assert rec.content_hash == src_chunk.metadata.content_hash
        assert rec.metadata == src_chunk.metadata
        assert rec.embedding_dimensions == 384
        assert len(rec.embedding) == 384
        assert rec.normalized is True
        assert abs(float(np.linalg.norm(rec.embedding)) - 1.0) <= 1e-4


def test_empty_token_limit_unmasked_and_invalid_vector_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject empty inputs, token overflow (no silent truncation), unmasked chunks, and NaN/Inf vectors."""
    svc = _service()

    for bad in ("", "   \n\t "):
        with pytest.raises(EmbeddingInputError):
            svc.embed_text(bad)
        with pytest.raises(EmbeddingInputError):
            svc.embed_query(bad)

    with pytest.raises(EmbeddingInputError):
        svc.embed_chunks([])

    # Reject chunks not marked privacy_masked=True
    chunker = DocumentChunker(RAGSettings(_env_file=None))
    c_res = chunker.chunk_masked_document(masked_text="Test document content for check.", document_category="Letter")
    unmasked_chunk = c_res.chunks[0].model_copy(
        update={"metadata": c_res.chunks[0].metadata.model_copy(update={"privacy_masked": False})}
    )
    with pytest.raises(EmbeddingInputError):
        svc.embed_chunks([unmasked_chunk])

    # Token limit guard prevents silent truncation on >256-token inputs
    overlong_text = " ".join(f"invoice_token_{i}" for i in range(180))
    assert svc.count_tokens(overlong_text) > 256
    with pytest.raises(EmbeddingTokenLimitError):
        svc.embed_text(overlong_text)

    # Chunking with token_counter + max_chunk_tokens=256 sub-splits safely so embed_chunks works cleanly
    dense_safe_chunks = chunker.chunk_masked_document(
        masked_text=overlong_text,
        document_category="Invoice",
        chunk_size=750,
        chunk_overlap=100,
        max_chunk_tokens=256,
        token_counter=svc.count_tokens,
    )
    dense_vecs = svc.embed_chunks(dense_safe_chunks)
    assert all(rec.token_count <= 256 for rec in dense_vecs.records)

    # Non-finite vector output raises EmbeddingValidationError instead of silently succeeding
    bundle = svc.get_model_bundle()
    orig_encode = bundle.model.encode

    def _nan_encode(*_args, **_kwargs):
        arr = np.zeros((1, 384), dtype=np.float32)
        arr[0, 0] = np.nan
        return arr

    monkeypatch.setattr(bundle.model, "encode", _nan_encode)
    with pytest.raises(EmbeddingValidationError):
        svc.embed_text("Valid query text.")
    monkeypatch.setattr(bundle.model, "encode", orig_encode)


def test_semantic_similarity_ranking_and_log_privacy(caplog: pytest.LogCaptureFixture) -> None:
    """Relevant masked chunks rank strictly above unrelated categories; logs never leak raw text/queries."""
    svc = _service()
    chunker = DocumentChunker(RAGSettings(_env_file=None))

    corpus = [
        (
            "doc_fee_rcpt",
            "Receipt",
            "SEMESTER TUITION FEE RECEIPT\nStudent [PERSON] ([EMAIL]) remitted INR 45000.00 via UPI Ref [PAYMENT_REF].\nTotal Paid: INR 45000.00 | Balance Due: INR 0.00.",
        ),
        (
            "doc_invoice_cloud",
            "Invoice",
            "COMMERCIAL CLOUD HOSTING INVOICE\nSeller: Northwind Compute Ltd | Bill To: [PERSON].\nManaged Kubernetes cluster nodes 12 months USD 2400.00 tax USD 240.00.",
        ),
        (
            "doc_resume_ml",
            "Resume",
            "CANDIDATE RESUME - [PERSON]\nSkills: Python, FastAPI, scikit-learn, DistilBERT, PostgreSQL.\nExperience: Built document classification and PII redaction services.",
        ),
        (
            "doc_letter_hr",
            "Letter",
            "EMPLOYMENT VERIFICATION LETTER\nDear [PERSON], please report to the compliance desk on November 15 regarding onboarding badge renewal.",
        ),
    ]

    embedded_records = []
    for doc_id, cat, masked in corpus:
        c_res = chunker.chunk_masked_document(masked_text=masked, document_id=doc_id, document_category=cat)
        e_res = svc.embed_chunks(c_res)
        embedded_records.extend(e_res.records)

    secret_query = "How much tuition fee was paid and what is the balance due on the fee receipt?"
    with caplog.at_level(logging.INFO, logger="docusafe.rag.embeddings"):
        q_res = svc.embed_query(secret_query)

    scored = sorted(
        ((cosine_similarity(q_res.embedding, rec.embedding), rec) for rec in embedded_records),
        key=lambda item: item[0],
        reverse=True,
    )
    top_sim, top_rec = scored[0]
    second_sim, _ = scored[1]

    assert top_rec.document_id == "doc_fee_rcpt"
    assert top_rec.document_category == "Receipt"
    assert top_sim > second_sim + 0.10

    # Secondary semantic query verifying Resume beats Letter/Receipt
    q2 = svc.embed_query("Which candidate knows Python, scikit-learn, and DistilBERT?")
    scored2 = sorted(
        ((cosine_similarity(q2.embedding, rec.embedding), rec) for rec in embedded_records),
        key=lambda item: item[0],
        reverse=True,
    )
    assert scored2[0][1].document_id == "doc_resume_ml"

    # Zero raw text or raw query text leaked in logs
    logs_blob = "\n".join(r.message for r in caplog.records)
    assert "tuition fee was paid" not in logs_blob
    assert "Northwind Compute" not in logs_blob
