"""Offline unit tests for Stage 2, Phase 2.2 dataset acquisition, validation, dedup, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import DATA_DIR, V3_DATA_DIR
from ml.pii.acquire_data import (
    _parse_spans,
    _select_stratified_rows,
    compute_template_fingerprint,
    deduplicate_and_partition_records,
    passes_negative_pii_screen,
    validate_and_map_record,
)
from ml.pii.config import PII_DATA_DIR, PII_MODELS_DIR, ensure_pii_workspace_dirs
from ml.pii.schema import PII_ENTITY_TYPES
from ml.pii.source_mappings import (
    MAPPING_SPEC_VERSION,
    SCHEMA_VERSION,
    SOURCE_SPECS,
    map_source_label,
    merge_contiguous_openpii_address_spans,
)


def test_dataset_path_isolation_and_specs(tmp_path: Path) -> None:
    """Verify Stage 2 PII directories stay isolated from Stage 1 and specs define completeness."""
    assert PII_DATA_DIR != DATA_DIR
    assert PII_DATA_DIR != V3_DATA_DIR
    assert PII_MODELS_DIR != DATA_DIR

    dirs = ensure_pii_workspace_dirs(tmp_path / "pii_ws")
    assert set(dirs.keys()) == {"raw", "interim", "processed", "external", "reports"}

    assert SCHEMA_VERSION == "2.1.0"
    assert MAPPING_SPEC_VERSION == "2.2.0"
    assert SOURCE_SPECS["gretel_finance"].suitable_for_full_training is True
    assert SOURCE_SPECS["openpii_1m"].suitable_for_full_training is False
    assert "DOB" in SOURCE_SPECS["openpii_1m"].unannotated_canonical
    assert "BANK_ACCOUNT" in SOURCE_SPECS["maskara_indian"].unannotated_canonical


def test_deterministic_stratified_selection() -> None:
    """Verify sample selection is deterministic under fixed seed and prioritizes rare categories."""
    rows = []
    for i in range(60):
        lbl = "passport_number" if i % 10 == 0 else "name"
        rows.append(
            {
                "document_type": f"Type_{i % 4}",
                "text": f"Doc {i}",
                "spans": json.dumps([{"start": 0, "end": 3, "label": lbl}]),
            }
        )
    df = pd.DataFrame(rows)
    sel_a = _select_stratified_rows(
        df,
        source_key="gretel_finance",
        target_total=20,
        rare_labels=("passport_number",),
        text_col="text",
        spans_col="spans",
        seed=42,
    )
    sel_b = _select_stratified_rows(
        df,
        source_key="gretel_finance",
        target_total=20,
        rare_labels=("passport_number",),
        text_col="text",
        spans_col="spans",
        seed=42,
    )
    assert sel_a == sel_b
    assert len(sel_a) == 20
    # Rare indices (multiples of 10) must be included cleanly
    assert sum(1 for i in sel_a if i % 10 == 0) == 6


def test_offset_validation_unicode_repeated_and_invalid_spans() -> None:
    """Verify [start, end) Unicode offsets, repeated entities, conflicts, and strict rejections."""
    # Valid Unicode multi-byte text with repeated PERSON entity and unsupported label
    text = "José 😊 met José at Acme Corp; email: jose@example.test."
    st1 = text.index("José")
    st2 = text.index("José", st1 + 1)
    st_org = text.index("Acme Corp")
    st_em = text.index("jose@example.test")

    rec, reason, stats = validate_and_map_record(
        document_id="u_001",
        source_key="nemotron_pii",
        source_doc_id="src_1",
        text=text,
        raw_annotations=[
            {"start": st1, "end": st1 + 4, "label": "first_name", "text": "José"},
            {"start": st2, "end": st2 + 4, "label": "first_name", "text": "José"},
            {"start": st_org, "end": st_org + 9, "label": "company_name", "text": "Acme Corp"},
            {"start": st_em, "end": st_em + 17, "label": "email", "text": "jose@example.test"},
            # Exact duplicate annotation should be deduplicated cleanly
            {"start": st_em, "end": st_em + 17, "label": "email", "text": "jose@example.test"},
        ],
        official_split="train",
        document_type="Correspondence",
        domain="business",
        locale="us",
        template_group="nemotron:Correspondence",
    )
    assert reason is None and rec is not None
    cspans = json.loads(rec["canonical_spans_json"])
    uspans = json.loads(rec["unsupported_spans_json"])
    assert len(cspans) == 3  # 2 repeated PERSON + 1 EMAIL (duplicate removed)
    assert len(uspans) == 1 and uspans[0]["source_label"] == "company_name"
    assert stats["duplicate_annotations_removed"] == 1

    # Invalid out-of-bounds offset
    bad_rec, bad_reason, _ = validate_and_map_record(
        document_id="u_bad1",
        source_key="nemotron_pii",
        source_doc_id="src_2",
        text="Short text",
        raw_annotations=[{"start": 0, "end": 999, "label": "first_name"}],
        official_split="train",
        document_type="Form",
        domain="test",
        locale="us",
        template_group="g",
    )
    assert bad_rec is None and bad_reason == "out_of_bounds_offset"

    # Canonical span text mismatch
    bad_rec2, bad_reason2, _ = validate_and_map_record(
        document_id="u_bad2",
        source_key="nemotron_pii",
        source_doc_id="src_3",
        text="Alice contacted support.",
        raw_annotations=[{"start": 0, "end": 5, "label": "first_name", "text": "Wrong"}],
        official_split="train",
        document_type="Form",
        domain="test",
        locale="us",
        template_group="g",
    )
    assert bad_rec2 is None and bad_reason2 == "canonical_span_text_mismatch"

    # Conflicting labels on same span keep higher-priority entity and flag conflict
    c_txt = "Contact ID 1234567890"
    conf_rec, _, conf_stats = validate_and_map_record(
        document_id="u_conf",
        source_key="nemotron_pii",
        source_doc_id="src_4",
        text=c_txt,
        raw_annotations=[
            {"start": 11, "end": 21, "label": "account_number"},
            {"start": 11, "end": 21, "label": "phone_number"},
        ],
        official_split="train",
        document_type="Form",
        domain="test",
        locale="us",
        template_group="g",
    )
    assert conf_rec is not None
    assert conf_rec["has_conflict"] is True
    assert conf_stats["conflicting_span_labels"] == 1
    assert json.loads(conf_rec["canonical_spans_json"])[0]["label"] == "BANK_ACCOUNT"


def test_source_mappings_and_openpii_address_policy() -> None:
    """Verify non-mapping of date/company/aadhaar and safe OpenPII address merging."""
    assert map_source_label("gretel_finance", "date") == (None, True)
    assert map_source_label("gretel_finance", "date_of_birth") == ("DOB", True)
    assert map_source_label("gretel_finance", "company") == (None, True)
    assert map_source_label("maskara_indian", "AADHAAR") == (None, True)
    assert map_source_label("nemotron_pii", "email") == ("EMAIL", True)

    txt = "Lives at 42 Oak St, Austin 78701 after visiting Boston."
    raw = [
        {"start": 9, "end": 11, "label": "BUILDINGNUM"},
        {"start": 12, "end": 18, "label": "STREET"},
        {"start": 20, "end": 26, "label": "CITY"},
        {"start": 27, "end": 32, "label": "ZIPCODE"},
        {"start": 48, "end": 54, "label": "CITY"},  # standalone city without street anchor
    ]
    merged = merge_contiguous_openpii_address_spans(txt, raw)
    assert len(merged) == 2
    assert merged[0]["text"] == "42 Oak St, Austin 78701"
    assert merged[0]["label"] in ("STREET", "BUILDINGNUM")
    # Standalone city stays CITY (unsupported -> None)
    assert merged[1]["label"] == "CITY"
    assert map_source_label("openpii_1m", merged[1]["label"])[0] is None


def test_negative_screen_template_fingerprint_and_official_test_precedence() -> None:
    """Verify negative screening, template hashing, MinHash/exact dedup, and test-first precedence."""
    assert passes_negative_pii_screen("Invoice #INV-2026-004 | Date: 2026-04-01 | Subtotal $100.00") is True
    assert passes_negative_pii_screen("Contact user@example.test or SSN 123-45-6789") is False

    rec_train_dup, _, _ = validate_and_map_record(
        document_id="tr_1",
        source_key="nemotron_pii",
        source_doc_id="t1",
        text="Dear Alice Johnson, please call +1-555-010-2000 today.",
        raw_annotations=[
            {"start": 5, "end": 18, "label": "first_name"},
            {"start": 32, "end": 47, "label": "phone_number"},
        ],
        official_split="train",
        document_type="Letter",
        domain="business",
        locale="us",
        template_group="g1",
    )
    rec_test_same_tpl, _, _ = validate_and_map_record(
        document_id="te_1",
        source_key="nemotron_pii",
        source_doc_id="t2",
        text="Dear Robert Miller, please call +1-555-019-9999 today.",
        raw_annotations=[
            {"start": 5, "end": 18, "label": "first_name"},
            {"start": 32, "end": 47, "label": "phone_number"},
        ],
        official_split="test",
        document_type="Letter",
        domain="business",
        locale="us",
        template_group="g1",
    )
    assert rec_train_dup is not None and rec_test_same_tpl is not None
    # Swapping names/phones on the exact same skeleton must produce identical template_sha256!
    assert rec_train_dup["template_sha256"] == rec_test_same_tpl["template_sha256"]

    rec_train_ok, _, _ = validate_and_map_record(
        document_id="tr_ok",
        source_key="gretel_finance",
        source_doc_id="g_ok",
        text="Account statement for IBAN DE00370400440532013000 issued.",
        raw_annotations=[{"start": 27, "end": 49, "label": "iban"}],
        official_split="train",
        document_type="Statement",
        domain="finance",
        locale="en",
        template_group="st1",
    )
    assert rec_train_ok is not None

    surviving, excluded, dup_summary = deduplicate_and_partition_records(
        [rec_train_dup, rec_test_same_tpl, rec_train_ok],
        heldout_doc_types_by_source={"gretel_finance": {"OtherDoc"}},
        seed=42,
    )
    surv_ids = {r["document_id"] for r in surviving}
    # Official test MUST survive; colliding train duplicate MUST be excluded!
    assert "te_1" in surv_ids
    assert "tr_1" not in surv_ids
    assert "tr_ok" in surv_ids
    assert dup_summary["duplicate_reasons"]["cross_partition_template_leak"] == 1
    assert any(e["document_id"] == "tr_1" and e["exclusion_reason"] == "cross_partition_template_leak" for e in excluded)

    # Parquet numpy.ndarray span container parses identically to Python list
    arr_spans = np.array([{"start": 0, "end": 5, "label": "PERSON"}], dtype=object)
    assert _parse_spans(arr_spans) == [{"start": 0, "end": 5, "label": "PERSON"}]
