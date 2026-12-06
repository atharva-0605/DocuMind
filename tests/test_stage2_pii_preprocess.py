"""Offline unit and artifact verification tests for Stage 2 Phase 2.3 preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from ml.pii.alignment import (
    ALL_CANONICAL_ALLOWED_MASK,
    FULL_O_ALLOWED_MASK,
    IGNORE_LABEL_ID,
    align_document_tokens,
    build_o_allowed_mask,
    build_window_supervision,
    decode_allowed_label_mask,
    encode_allowed_label_mask,
    reconstruct_document_entities_from_windows,
    reconstruct_entities_from_bio,
    validate_bio_sequence,
)
from ml.pii.config import PII_DATA_DIR
from ml.pii.preprocess import EXPECTED_PHASE22_HASHES, PREPROCESSING_VERSION, build_training_subsets
from ml.pii.schema import LABEL_TO_ID, PII_ENTITY_TYPES
from ml.pii.tokenization import tokenize_document_windows, tokenize_records_for_eval


def _build_offline_cased_tokenizer() -> Tokenizer:
    """Create a deterministic in-memory cased WordPiece tokenizer with zero HF network calls."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "John": 4,
        "Doe": 5,
        "john": 6,
        "Mary": 7,
        "José": 8,
        "García": 9,
        "paid": 10,
        "for": 11,
        "with": 12,
        "12": 13,
        "##34": 14,
        "##56": 15,
        "pass": 16,
        "##port": 17,
        "tok": 18,
        "##en": 19,
        "@": 20,
        ".": 21,
        "-": 22,
        ":": 23,
        "a": 24,
        "b": 25,
        "c": 26,
        "word": 27,
        "key": 28,
        "alpha": 29,
        "beta": 30,
        "gamma": 31,
        "delta": 32,
        "epsilon": 33,
    }
    tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(
        clean_text=True,
        handle_chinese_chars=True,
        strip_accents=False,
        lowercase=False,
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tok


def test_cased_unicode_newlines_and_offset_alignment() -> None:
    tok = _build_offline_cased_tokenizer()
    text = "John john\nJosé García\tpaid 😊 123456"
    tres = tokenize_document_windows(text, tok, max_length=64, stride=8)
    assert tres["doc_token_ids"][0] != tres["doc_token_ids"][1]  # John != john
    for t_str, (st, en) in zip(tres["doc_tokens"], tres["doc_offsets"]):
        if t_str != "[UNK]":
            clean = t_str[2:] if t_str.startswith("##") else t_str
            assert text[st:en] == clean

    # Entity spans on accented name + multi-subword number
    spans = [
        {"start": 10, "end": 21, "label": "PERSON"},
        {"start": 29, "end": 35, "label": "ID_NUMBER"},
    ]
    al = align_document_tokens(text=text, doc_offsets=tres["doc_offsets"], canonical_spans=spans)
    wins, _ = build_window_supervision(tok_result=tres, doc_alignment=al)
    recon = reconstruct_document_entities_from_windows(text, wins, strict=True)
    assert [(r["start"], r["end"], r["label"], r["text"]) for r in recon] == [
        (10, 21, "PERSON", "José García"),
        (29, 35, "ID_NUMBER", "123456"),
    ]


def test_repeated_and_adjacent_entities_alignment_and_round_trip() -> None:
    tok = _build_offline_cased_tokenizer()
    text = "John Doe Mary Doe paid word"
    spans = [
        {"start": 0, "end": 8, "label": "PERSON"},
        {"start": 9, "end": 17, "label": "PERSON"},
    ]
    tres = tokenize_document_windows(text, tok, max_length=64, stride=8)
    al = align_document_tokens(text=text, doc_offsets=tres["doc_offsets"], canonical_spans=spans)
    assert al["doc_bio_labels"][:4] == [
        LABEL_TO_ID["B-PERSON"],
        LABEL_TO_ID["I-PERSON"],
        LABEL_TO_ID["B-PERSON"],
        LABEL_TO_ID["I-PERSON"],
    ]
    wins, _ = build_window_supervision(tok_result=tres, doc_alignment=al)
    recon = reconstruct_document_entities_from_windows(text, wins, strict=True)
    assert [(r["start"], r["end"], r["label"]) for r in recon] == [(0, 8, "PERSON"), (9, 17, "PERSON")]


def test_invalid_or_overlapping_spans_rejected() -> None:
    tok = _build_offline_cased_tokenizer()
    text = "John Doe paid"
    tres = tokenize_document_windows(text, tok, max_length=32, stride=4)
    with pytest.raises(ValueError, match="Invalid canonical span offsets"):
        align_document_tokens(
            text=text,
            doc_offsets=tres["doc_offsets"],
            canonical_spans=[{"start": 5, "end": 99, "label": "PERSON"}],
        )
    with pytest.raises(ValueError, match="Overlapping canonical spans"):
        align_document_tokens(
            text=text,
            doc_offsets=tres["doc_offsets"],
            canonical_spans=[
                {"start": 0, "end": 8, "label": "PERSON"},
                {"start": 4, "end": 10, "label": "EMAIL"},
            ],
        )


def test_partial_label_bitmask_encoding_and_negative_supervision() -> None:
    # Bitmask round-trip across all 19 labels
    all_mask = encode_allowed_label_mask(range(len(LABEL_TO_ID)))
    assert all_mask == ALL_CANONICAL_ALLOWED_MASK
    assert len(decode_allowed_label_mask(all_mask)) == len(LABEL_TO_ID)

    # Category-restricted O mask (missing PASSPORT)
    nem_o = build_o_allowed_mask(["PASSPORT"])
    assert nem_o == (1 | (1 << LABEL_TO_ID["B-PASSPORT"]) | (1 << LABEL_TO_ID["I-PASSPORT"]))
    assert decode_allowed_label_mask(nem_o) == ["O", "B-PASSPORT", "I-PASSPORT"]

    tok = _build_offline_cased_tokenizer()
    text = "word token key passport"
    tres = tokenize_document_windows(text, tok, max_length=32, stride=4)

    # 1. Pure fully supervised negative
    al_pure = align_document_tokens(
        text=text,
        doc_offsets=tres["doc_offsets"],
        canonical_spans=[],
        unsupported_spans=[],
        missing_categories=[],
    )
    assert all(lbl == 0 for lbl in al_pure["doc_bio_labels"])
    assert all(m == FULL_O_ALLOWED_MASK for m in al_pure["doc_allowed_label_masks"])

    # 2. Category-restricted negative with unsupported sensitive span on 'key' ([11, 14))
    al_nem = align_document_tokens(
        text=text,
        doc_offsets=tres["doc_offsets"],
        canonical_spans=[],
        unsupported_spans=[{"start": 11, "end": 14, "source_label": "api_key"}],
        missing_categories=["PASSPORT"],
    )
    key_idx = tres["doc_tokens"].index("key")
    assert al_nem["doc_bio_labels"][key_idx] == IGNORE_LABEL_ID
    assert al_nem["doc_supervision_mask"][key_idx] == 0
    assert al_nem["doc_allowed_label_masks"][key_idx] == 0
    for idx, lbl in enumerate(al_nem["doc_bio_labels"]):
        if idx != key_idx:
            assert lbl == 0
            assert al_nem["doc_supervision_mask"][idx] == 1
            assert al_nem["doc_allowed_label_masks"][idx] == nem_o


def test_sliding_window_ownership_dedup_and_boundary_safety() -> None:
    tok = _build_offline_cased_tokenizer()
    # Build 22 tokens so max_length=12 (usable=10), stride=4 creates 3 overlapping windows:
    # W0: [0..10), W1: [6..16), W2: [12..22)
    tokens_src = [
        "alpha", "beta", "gamma", "delta", "epsilon", "word",
        "John", "Doe", "123456", "key",
        "alpha", "beta", "John", "Doe", "delta", "epsilon",
        "word", "word", "beta", "gamma",
    ]
    text = " ".join(tokens_src)
    # Place canonical entities specifically in boundary/overlap positions:
    # Span 1: second "John Doe" inside W1..W2 overlap region; Span 2: "123456" inside W0..W1 overlap!
    s1_start = text.index("123456")
    s1_end = s1_start + len("123456")
    s2_start = text.rindex("John Doe")
    s2_end = s2_start + len("John Doe")

    tres = tokenize_document_windows(text, tok, max_length=12, stride=4)
    assert len(tres["windows"]) >= 3
    for w in tres["windows"]:
        assert w["sequence_length"] <= 12
        assert w["input_ids"][0] == tok.token_to_id("[CLS]")
        assert w["input_ids"][-1] == tok.token_to_id("[SEP]")
        assert all(m == 1 for m in w["attention_mask"])

    al = align_document_tokens(
        text=text,
        doc_offsets=tres["doc_offsets"],
        canonical_spans=[
            {"start": s1_start, "end": s1_end, "label": "ID_NUMBER"},
            {"start": s2_start, "end": s2_end, "label": "PERSON"},
        ],
        unsupported_spans=[],
        missing_categories=[],
    )
    wins, wstats = build_window_supervision(tok_result=tres, doc_alignment=al)
    assert wstats["split_long_entity_spans"] == 0
    # Every document token must be supervised in at most 1 window!
    owned_per_doc_tok: dict[int, int] = {}
    for w in wins:
        ok, errs = validate_bio_sequence(w["bio_labels"], w["supervision_mask"])
        assert ok, errs
        for d_idx, sm in zip(w["doc_token_indices"], w["supervision_mask"]):
            if d_idx >= 0 and sm == 1:
                owned_per_doc_tok[d_idx] = owned_per_doc_tok.get(d_idx, 0) + 1
    assert all(cnt == 1 for cnt in owned_per_doc_tok.values())
    assert len(owned_per_doc_tok) == tres["total_doc_tokens"]

    # Round-trip across owned windows recovers exact 2 entities once each
    recon = reconstruct_document_entities_from_windows(text, wins, strict=True)
    assert [(r["start"], r["end"], r["label"]) for r in recon] == [
        (s1_start, s1_end, "ID_NUMBER"),
        (s2_start, s2_end, "PERSON"),
    ]


def test_long_span_exceeding_window_promotes_to_valid_bio() -> None:
    tok = _build_offline_cased_tokenizer()
    text = " ".join(["alpha"] * 18)
    tres = tokenize_document_windows(text, tok, max_length=10, stride=2)  # usable=8 < 18
    al = align_document_tokens(
        text=text,
        doc_offsets=tres["doc_offsets"],
        canonical_spans=[{"start": 0, "end": len(text), "label": "ADDRESS"}],
    )
    wins, wstats = build_window_supervision(tok_result=tres, doc_alignment=al)
    assert wstats["split_long_entity_spans"] == 1
    for w in wins:
        ok, errs = validate_bio_sequence(w["bio_labels"], w["supervision_mask"])
        assert ok, errs


def test_bio_sequence_validator_and_reconstruct_reject_invalid() -> None:
    bad_orphan = [IGNORE_LABEL_ID, LABEL_TO_ID["I-PERSON"], 0]
    ok, errs = validate_bio_sequence(bad_orphan, [0, 1, 1])
    assert not ok and len(errs) >= 1
    with pytest.raises(ValueError, match="Illegal orphan"):
        reconstruct_entities_from_bio("John", [(0, 0), (0, 4), (0, 0)], bad_orphan, strict=True)

    bad_cross = [LABEL_TO_ID["B-EMAIL"], LABEL_TO_ID["I-PERSON"]]
    ok2, errs2 = validate_bio_sequence(bad_cross, [1, 1])
    assert not ok2 and len(errs2) >= 1


def test_determinism_subsets_and_eval_helper() -> None:
    tok = _build_offline_cased_tokenizer()
    text = "John Doe paid with 123456"
    r1 = tokenize_document_windows(text, tok, max_length=16, stride=4)
    r2 = tokenize_document_windows(text, tok, max_length=16, stride=4)
    assert r1 == r2

    eval_wins = tokenize_records_for_eval([{"document_id": "d1", "text": text}], tok, max_length=16, stride=4)
    assert len(eval_wins) >= 1 and eval_wins[0]["document_id"] == "d1"

    rows = []
    for i in range(40):
        ent = PII_ENTITY_TYPES[i % len(PII_ENTITY_TYPES)]
        sp = "train" if i < 30 else "validation"
        rows.append(
            {
                "document_id": f"doc_{i:03d}",
                "split": sp,
                "source_key": "gretel_finance" if i % 2 == 0 else "nemotron_pii",
                "is_negative": i % 5 == 0,
                "text_length": 1500 if i % 3 == 0 else 400,
                "canonical_spans_json": "[]" if i % 5 == 0 else json.dumps([{"start": 0, "end": 4, "label": ent}]),
            }
        )
    df = pd.DataFrame(rows)
    s1 = build_training_subsets(df, smoke_train_target=15, smoke_val_target=5, rep_train_target=25, rep_val_target=8, seed=123)
    s2 = build_training_subsets(df, smoke_train_target=15, smoke_val_target=5, rep_train_target=25, rep_val_target=8, seed=123)
    assert s1 == s2
    assert set(s1["subsets"]["smoke"]["train_document_ids"]).issubset(
        set(s1["subsets"]["representative"]["train_document_ids"])
    )


@pytest.mark.skipif(
    not (PII_DATA_DIR / "processed/train.parquet").exists(),
    reason="External Phase 2.3 processed parquet not present in this environment.",
)
def test_external_phase23_artifacts_and_zero_leakage() -> None:
    # 1. Verify Phase 2.2 frozen hashes are 100% preserved
    for rel, expected in EXPECTED_PHASE22_HASHES.items():
        fp = PII_DATA_DIR / rel
        assert fp.exists(), f"Missing frozen Phase 2.2 file: {fp}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, f"Frozen artifact modified: {rel}"

    # 2. Verify all required processed manifests & reports exist
    processed = PII_DATA_DIR / "processed"
    for fname in (
        "train.parquet",
        "validation.parquet",
        "preprocessing_manifest.json",
        "preprocessing_config.json",
        "tokenizer_manifest.json",
        "training_subset_manifest.json",
    ):
        assert (processed / fname).exists(), f"Missing processed artifact: {fname}"

    cfg = json.loads((processed / "preprocessing_config.json").read_text(encoding="utf-8"))
    assert cfg["preprocessing_version"] == PREPROCESSING_VERSION
    assert cfg["max_length"] == 384
    assert cfg["stride"] == 64
    assert cfg["do_lower_case"] is False

    # 3. Verify train/validation Parquets have zero frozen test leakage & valid sequence lengths
    frozen_ids = set(pd.read_parquet(PII_DATA_DIR / "interim/validated_records.parquet")
                     .query("split not in ['train', 'validation']")["document_id"]
                     .astype(str))
    for split_name in ("train", "validation"):
        pf = pq.ParquetFile(processed / f"{split_name}.parquet")
        meta_df = pd.read_parquet(processed / f"{split_name}.parquet", columns=["document_id", "sequence_length", "supervised_token_count"])
        doc_ids = set(meta_df["document_id"].astype(str))
        assert len(doc_ids & frozen_ids) == 0, f"Test leakage detected in {split_name}.parquet!"
        assert int(meta_df["sequence_length"].max()) <= 384
        assert pf.metadata.num_rows > 0

        # Sample one batch to check parallel array shapes & BIO legality
        first_batch = next(pf.iter_batches(batch_size=64)).to_pylist()
        for row in first_batch:
            n = len(row["input_ids"])
            assert len(row["attention_mask"]) == n
            assert len(row["bio_labels"]) == n
            assert len(row["supervision_mask"]) == n
            assert len(row["allowed_label_masks"]) == n
            ok, errs = validate_bio_sequence(row["bio_labels"], row["supervision_mask"])
            assert ok, errs
