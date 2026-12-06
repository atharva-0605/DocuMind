"""Model-ready Parquet dataset loading and dynamic batch collation for Stage 2 PII training.

Supports loading 'train' and 'validation' splits and deterministic coverage-aware subsets
('smoke', 'representative', 'full') from E:/DocuSafe_PII_Data/processed/ with strict validation
of columns, completeness, BIO/bitmask invariants, and explicit failure on oversized windows.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ml.pii.alignment import ALL_CANONICAL_ALLOWED_MASK, IGNORE_LABEL_ID, NUM_BIO_LABELS
from ml.pii.config import DEFAULT_PII_MAX_SEQ_LENGTH, PII_DATA_DIR

ALLOWED_TRAIN_VAL_SPLITS: frozenset[str] = frozenset(("train", "validation"))
SUPPORTED_SUBSETS: frozenset[str] = frozenset(("smoke", "representative", "full"))

_REQUIRED_PARQUET_COLUMNS: tuple[str, ...] = (
    "window_id",
    "document_id",
    "split",
    "source_key",
    "is_negative",
    "window_index",
    "num_windows",
    "sequence_length",
    "content_start_token",
    "content_end_token",
    "input_ids",
    "attention_mask",
    "bio_labels",
    "supervision_mask",
    "allowed_label_masks",
    "token_char_starts",
    "token_char_ends",
    "doc_token_indices",
)
_OPTIONAL_PARQUET_COLUMNS: tuple[str, ...] = (
    "negative_supervision_type",
    "missing_categories",
)


def load_subset_document_ids(
    *,
    split: str,
    subset: str = "full",
    data_dir: Path | None = None,
) -> list[str]:
    """Load deterministic document_id list for ('smoke', 'representative', 'full')."""
    if split not in ALLOWED_TRAIN_VAL_SPLITS:
        raise ValueError(
            f"Dataset loader only permits train/validation splits; got {split!r}."
        )
    if subset not in SUPPORTED_SUBSETS:
        raise ValueError(f"Unsupported subset {subset!r}; expected one of {sorted(SUPPORTED_SUBSETS)}")

    root = (data_dir or PII_DATA_DIR).resolve()
    manifest_path = root / "processed/training_subset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing subset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = "train_document_ids" if split == "train" else "validation_document_ids"
    return [str(d) for d in manifest["subsets"][subset][key]]


class PIIWindowDataset(Dataset):
    """Map-style PyTorch dataset of unpadded bounded DistilBERT window sequences."""

    def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
        self._records: list[dict[str, Any]] = [dict(r) for r in records]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._records[idx]

    @property
    def document_ids(self) -> list[str]:
        seen: list[str] = []
        seen_set: set[str] = set()
        for r in self._records:
            did = str(r["document_id"])
            if did not in seen_set:
                seen_set.add(did)
                seen.append(did)
        return seen


def _validate_window_record(
    r: Mapping[str, Any],
    *,
    expected_split: str,
    max_length: int,
    vocab_size: int | None,
) -> None:
    if str(r["split"]) != expected_split:
        raise ValueError(f"Row split mismatch: expected {expected_split!r}, got {r['split']!r}")

    seq_len = int(r["sequence_length"])
    if seq_len <= 0 or seq_len > max_length:
        raise ValueError(
            f"Window {r['window_id']} invalid sequence_length={seq_len} (allowed 1..{max_length})."
        )

    ids = r["input_ids"]
    attn = r["attention_mask"]
    bio = r["bio_labels"]
    sup = r["supervision_mask"]
    allow = r["allowed_label_masks"]
    ch_st = r["token_char_starts"]
    ch_en = r["token_char_ends"]
    d_idx = r["doc_token_indices"]

    for name, arr in (
        ("input_ids", ids),
        ("attention_mask", attn),
        ("bio_labels", bio),
        ("supervision_mask", sup),
        ("allowed_label_masks", allow),
        ("token_char_starts", ch_st),
        ("token_char_ends", ch_en),
        ("doc_token_indices", d_idx),
    ):
        if len(arr) != seq_len:
            raise ValueError(
                f"Window {r['window_id']} length mismatch in {name}: {len(arr)} != {seq_len}"
            )

    if any(int(tid) < 0 or (vocab_size is not None and int(tid) >= vocab_size) for tid in ids):
        raise ValueError(f"Window {r['window_id']} contains invalid token ID.")

    for b_val, s_val, a_val, cs, ce in zip(bio, sup, allow, ch_st, ch_en):
        bi, si, ai = int(b_val), int(s_val), int(a_val)
        if si not in (0, 1):
            raise ValueError(f"Window {r['window_id']} invalid supervision_mask={si}")
        if ai < 0 or ai > ALL_CANONICAL_ALLOWED_MASK:
            raise ValueError(f"Window {r['window_id']} invalid allowed_label_mask={ai}")
        if bi != IGNORE_LABEL_ID and (bi < 0 or bi >= NUM_BIO_LABELS):
            raise ValueError(f"Window {r['window_id']} invalid bio_label={bi}")
        if bi == IGNORE_LABEL_ID and (si != 0 or ai != 0):
            raise ValueError(f"Window {r['window_id']} ignored token must have sup=0 and allow=0")
        if bi >= 0 and (si != 1 or ai == 0 or not ((ai >> bi) & 1)):
            raise ValueError(f"Window {r['window_id']} supervised token mask inconsistency")
        if int(cs) < 0 or int(ce) < int(cs):
            raise ValueError(f"Window {r['window_id']} invalid char offsets ({cs}, {ce})")


def load_pii_window_dataset(
    *,
    split: str,
    subset: str = "full",
    data_dir: Path | None = None,
    max_docs: int | None = None,
    document_ids: Sequence[str] | None = None,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    vocab_size: int | None = 28996,
    validate_records: bool = True,
) -> PIIWindowDataset:
    """Load preprocessed window rows from Parquet with strict integrity & completeness guards."""
    if split not in ALLOWED_TRAIN_VAL_SPLITS:
        raise ValueError(
            f"Refusing to load non-development split {split!r}; test splits are frozen for Phase 2.5."
        )

    root = (data_dir or PII_DATA_DIR).resolve()
    parquet_path = root / f"processed/{split}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing processed split file: {parquet_path}")

    if document_ids is not None:
        target_ids_ordered = [str(d) for d in document_ids]
        if len(target_ids_ordered) != len(set(target_ids_ordered)):
            raise ValueError("Duplicate document_ids passed to load_pii_window_dataset.")
    else:
        target_ids_ordered = load_subset_document_ids(split=split, subset=subset, data_dir=root)

    if max_docs is not None:
        if max_docs <= 0:
            raise ValueError(f"max_docs must be positive, got {max_docs}")
        target_ids_ordered = target_ids_ordered[:max_docs]

    if not target_ids_ordered:
        raise ValueError(f"Requested {split}/{subset} dataset has 0 document IDs.")

    pf = pq.ParquetFile(parquet_path)
    schema_cols = set(pf.schema_arrow.names)
    missing_cols = [c for c in _REQUIRED_PARQUET_COLUMNS if c not in schema_cols]
    if missing_cols:
        raise ValueError(f"Parquet {parquet_path} missing required columns: {missing_cols}")

    load_cols = list(_REQUIRED_PARQUET_COLUMNS) + [
        c for c in _OPTIONAL_PARQUET_COLUMNS if c in schema_cols
    ]
    allowed_doc_set = set(target_ids_ordered)
    rows: list[dict[str, Any]] = []
    seen_window_ids: set[str] = set()
    doc_windows_seen: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for batch in pf.iter_batches(batch_size=2048, columns=load_cols):
        for r in batch.to_pylist():
            did = str(r["document_id"])
            if did not in allowed_doc_set:
                continue
            wid = str(r["window_id"])
            if wid in seen_window_ids:
                raise ValueError(f"Duplicate window_id encountered in {parquet_path}: {wid}")
            seen_window_ids.add(wid)
            if validate_records:
                _validate_window_record(
                    r,
                    expected_split=split,
                    max_length=max_length,
                    vocab_size=vocab_size,
                )
            doc_windows_seen[did].append((int(r["window_index"]), int(r["num_windows"])))
            rows.append(r)

    if not rows:
        raise ValueError(f"Loaded dataset {split}/{subset} is empty.")

    missing_docs = allowed_doc_set - set(doc_windows_seen.keys())
    if missing_docs:
        sample = sorted(missing_docs)[:5]
        raise ValueError(
            f"Missing {len(missing_docs)} requested document_id(s) in {parquet_path}, e.g. {sample}"
        )

    for did, wlist in doc_windows_seen.items():
        num_wins_vals = {nw for _, nw in wlist}
        if len(num_wins_vals) != 1:
            raise ValueError(f"Inconsistent num_windows values for {did}: {num_wins_vals}")
        expected_nw = next(iter(num_wins_vals))
        indices = sorted(wi for wi, _ in wlist)
        if indices != list(range(expected_nw)):
            raise ValueError(
                f"Incomplete window coverage for document {did}: got {indices}, expected 0..{expected_nw - 1}"
            )

    return PIIWindowDataset(rows)


@dataclass
class PIIDynamicCollator:
    """Dynamically pad window batches up to longest item (or multiple of 8), failing on oversized inputs."""

    pad_token_id: int = 0
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH
    pad_to_multiple_of: int | None = None
    include_metadata: bool = True

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        raw_max = max(len(f["input_ids"]) for f in features)
        if raw_max <= 0:
            raise ValueError(f"Invalid empty sequence length in batch: {raw_max}")
        if raw_max > self.max_length:
            raise ValueError(
                f"Oversized window sequence detected in batch: length={raw_max} exceeds max_length={self.max_length}."
            )

        target_len = raw_max
        if self.pad_to_multiple_of is not None and self.pad_to_multiple_of > 1:
            mult = self.pad_to_multiple_of
            rounded = ((target_len + mult - 1) // mult) * mult
            target_len = min(self.max_length, rounded)

        batch_size = len(features)
        input_ids = torch.full((batch_size, target_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, target_len), dtype=torch.long)
        bio_labels = torch.full((batch_size, target_len), IGNORE_LABEL_ID, dtype=torch.long)
        supervision_mask = torch.zeros((batch_size, target_len), dtype=torch.long)
        allowed_label_masks = torch.zeros((batch_size, target_len), dtype=torch.long)
        sequence_lengths = torch.zeros(batch_size, dtype=torch.long)

        metadata: list[dict[str, Any]] = []
        for i, feat in enumerate(features):
            ids = feat["input_ids"]
            seq_len = len(ids)
            for name in ("attention_mask", "bio_labels", "supervision_mask", "allowed_label_masks"):
                if len(feat[name]) != seq_len:
                    raise ValueError(
                        f"Feature array mismatch for {feat.get('window_id')}: {name} len={len(feat[name])} != {seq_len}"
                    )

            sequence_lengths[i] = seq_len
            input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(feat["attention_mask"], dtype=torch.long)
            bio_labels[i, :seq_len] = torch.tensor(feat["bio_labels"], dtype=torch.long)
            supervision_mask[i, :seq_len] = torch.tensor(feat["supervision_mask"], dtype=torch.long)
            allowed_label_masks[i, :seq_len] = torch.tensor(feat["allowed_label_masks"], dtype=torch.long)

            if self.include_metadata:
                metadata.append(
                    {
                        "window_id": feat.get("window_id"),
                        "document_id": feat["document_id"],
                        "source_key": feat.get("source_key"),
                        "is_negative": feat.get("is_negative"),
                        "window_index": int(feat["window_index"]),
                        "num_windows": int(feat["num_windows"]),
                        "content_start_token": int(feat["content_start_token"]),
                        "content_end_token": int(feat["content_end_token"]),
                        "sequence_length": seq_len,
                        "token_char_starts": list(feat["token_char_starts"][:seq_len]),
                        "token_char_ends": list(feat["token_char_ends"][:seq_len]),
                        "doc_token_indices": list(feat["doc_token_indices"][:seq_len]),
                    }
                )

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "bio_labels": bio_labels,
            "supervision_mask": supervision_mask,
            "allowed_label_masks": allowed_label_masks,
            "sequence_lengths": sequence_lengths,
        }
        if self.include_metadata:
            batch["metadata"] = metadata
        return batch
