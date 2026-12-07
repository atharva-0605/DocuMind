"""Stage 4, Phase 4.3 real PostgreSQL + pgvector integration tests (no mocks)."""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator

import pytest
from dotenv import load_dotenv
from psycopg import sql

from ml.rag import (
    DocumentRAGIndexService,
    RAGSettings,
    RepositoryInputError,
    check_database_readiness,
    get_db_connection,
    initialize_database_schema,
)
from ml.rag.config import DEFAULT_EMBEDDING_MODEL_NAME, PINNED_EMBEDDING_MODEL_REVISION

load_dotenv(".env")


def _resolve_test_dsn() -> str:
    dsn = os.getenv("RAG_TEST_DATABASE_URL", "").strip()
    if not dsn:
        pytest.skip("RAG_TEST_DATABASE_URL not configured in local environment.")
    return dsn


@pytest.fixture()
def isolated_pg_service() -> Iterator[tuple[DocumentRAGIndexService, str]]:
    """Create an isolated schema in docusafe_rag_test, yield service, and drop test schema safely."""
    dsn = _resolve_test_dsn()
    schema = f"test_rag_{secrets.token_hex(4)}"
    settings = RAGSettings(_env_file=None, database_url=dsn, db_schema=schema)

    status = initialize_database_schema(settings=settings, schema_name=schema)
    assert status.ready is True
    assert status.pgvector_installed is True
    assert status.vector_dimensions == 384

    svc = DocumentRAGIndexService(settings=settings, schema_name=schema)
    try:
        yield svc, schema
    finally:
        with svc.repository._conn(register_pgvector=False) as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("DROP SCHEMA IF EXISTS {schema} CASCADE;").format(
                            schema=sql.Identifier(schema)
                        )
                    )


def test_schema_repeatability_and_pgvector_384_persistence(
    isolated_pg_service: tuple[DocumentRAGIndexService, str],
) -> None:
    """Repeatable schema init preserves rows; persists 384-D vectors and masks raw PII cleanly."""
    svc, schema = isolated_pg_service

    # Index a fictional raw fee receipt (PII must be stripped before PostgreSQL storage!)
    raw_receipt = (
        "HORIZON INSTITUTE - SEMESTER TUITION FEE RECEIPT\n"
        "Student: Kiran Deshmukh | Email: kiran.d@example.edu | Contact: +91 9820112233\n"
        "Tuition Fees: INR 42000.00 | Lab Fee: INR 3000.00\n"
        "Total Paid: INR 45000.00 | Balance Due: INR 0.00"
    )
    res1 = svc.index_raw_document(
        owner_id="owner_alice",
        document_name="C:/tmp/kiran.d@example.edu_fee_98201122.pdf",
        document_category="Receipt",
        raw_text=raw_receipt,
    )
    assert res1.is_duplicate is False
    assert res1.document.owner_id == "owner_alice"
    assert res1.document.chunk_count >= 1
    assert "kiran.d@example.edu" not in res1.document.document_name
    assert "98201122" not in res1.document.document_name

    # Re-running schema initialization is non-destructive and retains existing rows
    status_again = initialize_database_schema(settings=svc.settings, schema_name=schema)
    assert status_again.ready is True
    docs_after = svc.list_documents(owner_id="owner_alice")
    assert len(docs_after) == 1
    assert docs_after[0].document_id == res1.document.document_id

    # Verify authentic 384-D vector persistence & no raw PII in PostgreSQL tables
    with svc.repository._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("SELECT vector_dims(embedding), chunk_text FROM {schema}.document_chunks WHERE document_id = %s;").format(
                    schema=sql.Identifier(schema)
                ),
                (res1.document.document_id,),
            )
            rows = cur.fetchall()
            assert len(rows) == res1.document.chunk_count
            for dim, txt in rows:
                assert int(dim) == 384
                assert "Kiran Deshmukh" not in txt
                assert "kiran.d@example.edu" not in txt
                assert "9820112233" not in txt


def test_similarity_ranking_filters_token_guard_and_incompatible_revisions(
    isolated_pg_service: tuple[DocumentRAGIndexService, str],
) -> None:
    """Verify exact cosine ranking, document/category filters, 256-token guard, and revision isolation."""
    svc, _ = isolated_pg_service

    # Index prepared masked docs across multiple categories
    r_rcpt = svc.index_prepared_document(
        owner_id="owner_alice",
        document_name="fee_receipt.pdf",
        document_category="Receipt",
        masked_text=(
            "SEMESTER FEE RECEIPT FOR [PERSON]. Tuition Fees INR 42000.00, Lab Fee INR 3000.00. "
            "Total Paid INR 45000.00 via UPI [PAYMENT_REF]. Balance Due INR 0.00."
        ),
    )
    r_inv = svc.index_prepared_document(
        owner_id="owner_alice",
        document_name="cloud_invoice.pdf",
        document_category="Invoice",
        masked_text=(
            "COMMERCIAL CLOUD INVOICE. Seller: Northwind Compute Ltd. Bill To: [PERSON]. "
            "Managed Kubernetes nodes 12 months USD 2400.00, tax USD 240.00, total USD 2640.00."
        ),
    )
    # Token-dense document (>256 WordPiece tokens inside ~1,400 chars) auto-subsplits cleanly!
    dense_resume = " ".join(f"skill_token_{i}" for i in range(180)) + " Python PostgreSQL FastAPI DistilBERT."
    r_res = svc.index_prepared_document(
        owner_id="owner_alice",
        document_name="candidate_resume.pdf",
        document_category="Resume",
        masked_text=dense_resume,
    )
    assert r_res.document.chunk_count >= 2

    # 1. Exact cosine search ranks Receipt #1 for fee receipt question
    search_rcpt = svc.search_similar_chunks(
        owner_id="owner_alice",
        query="How much total tuition fee was paid and what is the balance due on the receipt?",
        top_k=5,
    )
    assert len(search_rcpt.matches) >= 3
    assert search_rcpt.matches[0].document_id == r_rcpt.document.document_id
    assert search_rcpt.matches[0].document_category == "Receipt"
    assert search_rcpt.matches[0].similarity_score > search_rcpt.matches[1].similarity_score
    assert search_rcpt.matches[0].untrusted_content is True
    assert search_rcpt.matches[0].requires_external_authorization is True

    # 2. Category filter returns ONLY Invoice chunks
    inv_only = svc.search_similar_chunks(
        owner_id="owner_alice",
        query="tuition fee balance due",
        top_k=5,
        document_category="Invoice",
    )
    assert inv_only.matches and all(m.document_category == "Invoice" for m in inv_only.matches)
    assert inv_only.matches[0].document_id == r_inv.document.document_id

    # 3. Document ID filter returns ONLY Resume chunks
    doc_only = svc.search_similar_chunks(
        owner_id="owner_alice",
        query="Kubernetes USD 2640",
        top_k=5,
        document_id=r_res.document.document_id,
    )
    assert doc_only.matches and all(m.document_id == r_res.document.document_id for m in doc_only.matches)

    # 4. Incompatible embedding model/revision NEVER retrieved!
    stale_matches = svc.repository.similarity_search(
        owner_id="owner_alice",
        query_embedding=svc.embedder.embed_query("tuition fee").embedding,
        model_name=DEFAULT_EMBEDDING_MODEL_NAME,
        model_revision="0000000000000000000000000000000000000000",
        top_k=5,
    )
    assert stale_matches == []


def test_owner_isolation_duplicates_rollback_and_cascading_delete(
    isolated_pg_service: tuple[DocumentRAGIndexService, str],
) -> None:
    """Enforce owner isolation, duplicate detection, rollback on chunk error, and CASCADE delete."""
    svc, schema = isolated_pg_service
    sample_masked = "EMPLOYMENT LETTER FOR [PERSON]. Start date 2026-11-15 at compliance desk."

    # 1. Index for Alice; re-indexing exact content for Alice returns duplicate cleanly without creating 2nd row
    alice_1 = svc.index_prepared_document(
        owner_id="owner_alice",
        document_name="letter_v1.pdf",
        document_category="Letter",
        masked_text=sample_masked,
    )
    alice_dup = svc.index_prepared_document(
        owner_id="owner_alice",
        document_name="letter_duplicate.pdf",
        document_category="Letter",
        masked_text=sample_masked,
    )
    assert alice_1.is_duplicate is False
    assert alice_dup.is_duplicate is True
    assert alice_dup.document.document_id == alice_1.document.document_id
    assert len(svc.list_documents(owner_id="owner_alice")) == 1

    # 2. Same masked content indexed for Bob succeeds independently (owner-scoped duplicate check!)
    bob_1 = svc.index_prepared_document(
        owner_id="owner_bob",
        document_name="letter_bob.pdf",
        document_category="Letter",
        masked_text=sample_masked,
    )
    assert bob_1.is_duplicate is False
    assert bob_1.document.document_id != alice_1.document.document_id

    # Owner isolation: Bob cannot search, get, or delete Alice's document
    assert svc.get_document(owner_id="owner_bob", document_id=alice_1.document.document_id) is None
    assert svc.delete_document(owner_id="owner_bob", document_id=alice_1.document.document_id) is False
    bob_search = svc.search_similar_chunks(
        owner_id="owner_bob",
        query="compliance desk start date",
        document_id=alice_1.document.document_id,
    )
    assert bob_search.matches == []

    # 3. Transaction rollback: force a chunk_index collision across two records in batch -> parent row MUST roll back!
    multi_chunks = svc.chunker.chunk_masked_document(
        masked_text="\n\n".join(f"Clause {i}: Obligation terms for [PERSON]." for i in range(1, 20)),
        document_id="doc_rollback_target",
        document_category="Form",
    )
    emb_batch = svc.embedder.embed_chunks(multi_chunks)
    assert len(emb_batch.records) >= 2
    bad_rec2 = emb_batch.records[1].model_copy(update={"chunk_index": emb_batch.records[0].chunk_index})
    bad_batch = emb_batch.model_copy(update={"records": [emb_batch.records[0], bad_rec2]})

    with pytest.raises(Exception):
        svc.repository.insert_document_with_chunks(
            owner_id="owner_alice",
            document_id="doc_rollback_target",
            document_name="broken.pdf",
            document_category="Form",
            content_hash="f" * 64,
            batch_result=bad_batch,
        )
    assert svc.get_document(owner_id="owner_alice", document_id="doc_rollback_target") is None

    # 4. Incompatible revision persistence rejected cleanly
    stale_batch = emb_batch.model_copy(
        update={"model_info": emb_batch.model_info.model_copy(update={"model_revision": PINNED_EMBEDDING_MODEL_REVISION[::-1]})}
    )
    with pytest.raises(RepositoryInputError):
        svc.repository.insert_document_with_chunks(
            owner_id="owner_alice",
            document_id="doc_bad_rev",
            document_name="badrev.pdf",
            document_category="Form",
            content_hash="e" * 64,
            batch_result=stale_batch,
        )

    # 5. Cascading delete removes document AND all child chunks cleanly
    deleted = svc.delete_document(owner_id="owner_alice", document_id=alice_1.document.document_id)
    assert deleted is True
    assert svc.get_document(owner_id="owner_alice", document_id=alice_1.document.document_id) is None
    with svc.repository._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL("SELECT COUNT(*) FROM {schema}.document_chunks WHERE document_id = %s;").format(
                    schema=sql.Identifier(schema)
                ),
                (alice_1.document.document_id,),
            )
            assert int(cur.fetchone()[0]) == 0
