"""Stage 4, Phase 4.1 unit tests for RAG configuration, privacy-safe chunking, and metadata."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pymupdf
import pytest

from backend.config import Settings
from backend.services.document_service import _extract_from_temp_file_sync
from ml.rag import (
    DEFAULT_RAG_CHUNK_OVERLAP,
    DEFAULT_RAG_CHUNK_SIZE,
    ChunkingInputError,
    ChunkingLimitError,
    DocumentChunker,
    PageInput,
    RAGSettings,
    chunk_document_text,
    resolve_rag_settings,
)


def test_rag_settings_defaults_and_validation() -> None:
    """Verify centralized defaults (800/150), tracing off, and overlap < size enforcement."""
    cfg = RAGSettings(_env_file=None)
    assert cfg.rag_enabled is False
    assert cfg.chunk_size == DEFAULT_RAG_CHUNK_SIZE == 800
    assert cfg.chunk_overlap == DEFAULT_RAG_CHUNK_OVERLAP == 150
    assert cfg.preserve_page_boundaries is True
    san = resolve_rag_settings().sanitized_summary()
    assert san["tracing_disabled"] is True
    assert san["chunk_size"] == 800
    assert san["chunk_overlap"] == 150

    with pytest.raises(ValueError):
        RAGSettings(_env_file=None, chunk_size=300, chunk_overlap=300)


def test_chunking_all_categories_unknown_and_short_docs() -> None:
    """Support all 5 known categories plus Unknown, plus very short single-chunk docs."""
    for category in ("Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"):
        res = chunk_document_text(
            f"DOCUMENT TYPE: {category}. Issued to [PERSON] at [EMAIL]. Reference [DOCUMENT_REF]. "
            "Total payable USD 250.00 settled cleanly.",
            document_category=category,
        )
        assert res.document_category == category
        assert res.total_chunks == 1
        assert res.page_boundaries_preserved is False
        c0 = res.chunks[0]
        assert c0.metadata.page_number is None  # Never fabricated when page structure is unavailable
        assert c0.metadata.offset_scope == "document_text"
        assert c0.metadata.char_start == 0
        assert c0.metadata.char_end == len(c0.chunk_text)
        assert c0.metadata.content_hash == hashlib.sha256(c0.chunk_text.encode("utf-8")).hexdigest()
        assert c0.metadata.anonymization_guaranteed is False
        assert c0.metadata.requires_external_authorization is True
        assert c0.metadata.untrusted_content is True
        assert res.production_approved is False

    # Short text below min_chunk_chars (20) still yields 1 valid chunk cleanly
    short_res = chunk_document_text("Receipt #42 Paid", document_category="Receipt")
    assert short_res.total_chunks == 1
    assert short_res.chunks[0].chunk_text == "Receipt #42 Paid"


def test_long_document_overlap_offsets_and_no_empty_or_duplicate_chunks() -> None:
    """Verify multi-chunk splitting preserves paragraphs, overlap continuity, verified offsets, and unique IDs."""
    paragraphs = [
        (
            f"Section {i}: This commercial agreement outlines service level commitments for client [PERSON] "
            f"(contact [EMAIL], phone [PHONE]). Invoice allocation tranche {i} covers cloud compute, encrypted "
            f"storage, and automated compliance verification across quarterly review cycles. "
            f"Payment terms specify settlement within 30 calendar days referencing [DOCUMENT_REF]."
        )
        for i in range(1, 10)
    ]
    long_doc = "\n\n".join(paragraphs)
    assert len(long_doc) > 2200

    chunker = DocumentChunker(RAGSettings(_env_file=None, chunk_size=800, chunk_overlap=150))
    res = chunker.chunk_masked_document(masked_text=long_doc, document_id="doc_long_001", document_category="Invoice")

    assert res.total_chunks >= 3
    seen_ids: set[str] = set()
    for idx, ch in enumerate(res.chunks):
        assert ch.chunk_text.strip() != ""
        assert ch.metadata.chunk_index == idx
        assert ch.metadata.document_id == "doc_long_001"
        assert ch.metadata.chunk_id not in seen_ids
        seen_ids.add(ch.metadata.chunk_id)
        assert ch.metadata.page_number is None
        assert ch.metadata.char_start is not None and ch.metadata.char_end is not None
        assert long_doc[ch.metadata.char_start : ch.metadata.char_end] == ch.chunk_text
        assert ch.metadata.content_hash == hashlib.sha256(ch.chunk_text.encode("utf-8")).hexdigest()
        assert len(ch.chunk_text) <= 800
        # PII placeholders preserved unbroken
        for tok in ("[PERSON]", "[EMAIL]", "[PHONE]", "[DOCUMENT_REF]"):
            if tok[:4] in ch.chunk_text and "[" in ch.chunk_text:
                assert tok in ch.chunk_text or ("[PERSON" not in ch.chunk_text and "[EMAIL" not in ch.chunk_text)

    # Verify adjacent chunk overlap continuity when clauses fit within chunk_overlap (150)
    clause_doc = "\n\n".join(
        f"Clause {i}: Monthly managed cluster allocation for [PERSON] ([EMAIL]) under ref [DOCUMENT_REF]."
        for i in range(1, 14)
    )
    overlap_res = chunker.chunk_masked_document(
        masked_text=clause_doc,
        document_id="doc_overlap_001",
        document_category="Invoice",
    )
    assert overlap_res.total_chunks >= 2
    for c_prev, c_next in zip(overlap_res.chunks, overlap_res.chunks[1:]):
        assert c_prev.chunk_text != c_next.chunk_text
        assert c_prev.metadata.char_end is not None and c_next.metadata.char_start is not None
        assert c_next.metadata.char_start < c_prev.metadata.char_end
        overlap_len = c_prev.metadata.char_end - c_next.metadata.char_start
        assert 1 <= overlap_len <= 150


def test_empty_invalid_and_oversized_inputs() -> None:
    """Empty, whitespace-only, punctuation-only, invalid category, and oversized inputs fail cleanly."""
    chunker = DocumentChunker(RAGSettings(_env_file=None, max_chunking_chars=1200, max_chunks_per_document=3))

    for bad in ("", "   \n\t  ", "--- === ***"):
        with pytest.raises(ChunkingInputError):
            chunker.chunk_masked_document(masked_text=bad, document_category="Letter")

    with pytest.raises(ChunkingInputError):
        chunker.chunk_masked_document(masked_text="Valid text.", document_category="InvalidType")

    with pytest.raises(ChunkingLimitError):
        chunker.chunk_masked_document(masked_text="word " * 300, document_category="Form")

    with pytest.raises(ChunkingLimitError):
        chunker.chunk_masked_document(
            masked_text=" ".join(f"Clause {i} covers compliance obligations." for i in range(1, 25)),
            document_category="Form",
            chunk_size=150,
            chunk_overlap=20,
        )


def test_page_boundary_preservation_and_stage2_pii_masking(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Real multi-page PDF extraction preserves page boundaries; PII masking strips personal info cleanly."""
    pdf_path = tmp_path / "fictional_multi_page_notice.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text((50, 72), "LETTER OF FEE NOTICE - PAGE 1", fontsize=12)
    p1.insert_text((50, 96), "Recipient: Rohan Deshmukh", fontsize=11)
    p1.insert_text((50, 118), "Email: rohan.deshmukh@example.edu | Phone: +91 9820123456", fontsize=11)
    p1.insert_text((50, 140), "Please settle semester housing dues before October 30.", fontsize=11)

    doc.new_page()  # Intentionally blank page 2 -> omitted from chunks without misnumbering page 3!

    p3 = doc.new_page()
    p3.insert_text((50, 72), "DETAILED SCHEDULE - PAGE 3", fontsize=12)
    p3.insert_text((50, 96), "Hostel Caution Deposit: INR 5000.00 | Mess Advance: INR 12000.00", fontsize=11)
    p3.insert_text((50, 118), "Contact Hostel Office for verification.", fontsize=11)
    doc.save(pdf_path)
    doc.close()

    extracted = _extract_from_temp_file_sync(pdf_path, "pdf", pdf_path.name, Settings(_env_file=None))
    assert extracted.page_count == 3
    assert len(extracted.raw_page_texts) == 3

    chunker = DocumentChunker(RAGSettings(_env_file=None, chunk_size=800, chunk_overlap=150))
    with caplog.at_level(logging.INFO, logger="docusafe.rag.chunking"):
        res = chunker.prepare_and_chunk_document(
            extracted_doc=extracted,
            document_id="doc_pdf_pages_01",
            document_category="Letter",
        )

    assert res.page_boundaries_preserved is True
    assert res.total_pages == 3
    assert res.total_chunks == 2
    assert res.chunks[0].metadata.page_number == 1
    assert res.chunks[1].metadata.page_number == 3
    assert res.chunks[0].metadata.offset_scope == "page_text"
    assert res.chunks[1].metadata.offset_scope == "page_text"

    serialized = json.dumps(res.model_dump(mode="json"))
    logs_blob = "\n".join(r.message for r in caplog.records)
    for sensitive in ("Rohan Deshmukh", "rohan.deshmukh@example.edu", "9820123456"):
        assert sensitive not in serialized
        assert sensitive not in logs_blob
    assert "[PERSON]" in res.chunks[0].chunk_text
    assert "[EMAIL]" in res.chunks[0].chunk_text
    assert "[PHONE]" in res.chunks[0].chunk_text

    # Page chunks never merge when split via explicit PageInput list even if pages are short
    p_res = chunker.chunk_masked_document(
        pages=[
            PageInput(page_number=1, text="Page one statement from [PERSON]."),
            PageInput(page_number=2, text="Page two annex details for [DOCUMENT_REF]."),
        ],
        document_category="Unknown",
    )
    assert [c.metadata.page_number for c in p_res.chunks] == [1, 2]
