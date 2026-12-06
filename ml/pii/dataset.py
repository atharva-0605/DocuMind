"""Model-ready Parquet dataset loading and dynamic batch collation for Stage 2 PII training.

Supports loading 'train' and 'validation' splits and deterministic coverage-aware subsets
('smoke', 'representative', 'full') from E:/DocuSafe_PII_Data/processed/ without loading
or exposing any frozen independent test partition or passing metadata into model features.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ml.pii.alignment import IGNORE_LABEL_ID
from ml.pii.config import DEFAULT_PII_MAX_SEQ_LENGTH, PII_DATA_DIR

ALLOWED_TRAIN_VAL_SPLITS: frozenset[str] = frozenset(("train", "validation"))
SUPPORTED_SUBSETS: frozenset[str] = frozenset(("smoke", "representative", "full"))

_MODEL_LOAD_COLUMNS: tuple[str, ...] = (
    "window_id",
    "document_id",
    "split",
    "source_key",
    "is_negative",
    "negative_supervision_type",
    "window_index",
    "num_windows",
    "sequence_length",
    "content_start_token",
    "content_end_token",
    "missing_categories",
    "input_ids",
    "attention_mask",
    "bio_labels",
    "supervision_mask",
    "allowed_label_masks",
    "token_char_starts",
    "token_char_ends",
    "doc_token_indices",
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


def load_pii_window_dataset(
    *,
    split: str,
    subset: str = "full",
    data_dir: Path | None = None,
    max_docs: int | None = None,
    document_ids: Sequence[str] | None = None,
) -> PIIWindowDataset:
    """Load preprocessed window rows from Parquet with bounded memory and strict split guard."""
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
    else:
        target_ids_ordered = load_subset_document_ids(split=split, subset=subset, data_dir=root)

    if max_docs is not None:
        if max_docs <= 0:
            raise ValueError(f"max_docs must be positive, got {max_docs}")
        target_ids_ordered = target_ids_ordered[:max_docs]

    allowed_doc_set = set(target_ids_ordered)
    pf = pq.ParquetFile(parquet_path)
    rows: list[dict[str, Any]] = []
    available_cols = [c for c in _MODEL_LOAD_COLUMNS if c in pf.schema_arrow.names]

    for batch in pf.iter_batches(batch_size=2048, columns=available_cols):
        for r in batch.to_pylist():
            if str(r.get("split", split)) != split:
                raise ValueError(f"Row split mismatch inside {parquet_path}: {r.get('split')!r}")
            if str(r["document_id"]) in allowed_doc_set:
                rows.append(r)

    return PIIWindowDataset(rows)


@dataclass
class PIIDynamicCollator:
    """Dynamically pad window batches up to longest item (or multiple of 8), keeping metadata separate."""

    pad_token_id: int = 0
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH
    pad_to_multiple_of: int | None = None
    include_metadata: bool = True

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        raw_max = max(len(f["input_ids"]) for f in features)
        target_len = min(self.max_length, raw_max)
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
            seq_len = min(len(ids), target_len)
            sequence_lengths[i] = seq_len

            input_ids[i, :seq_len] = torch.tensor(ids[:seq_len], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(feat["attention_mask"][:seq_len], dtype=torch.long)
            bio_labels[i, :seq_len] = torch.tensor(feat["bio_labels"][:seq_len], dtype=torch.long)
            supervision_mask[i, :seq_len] = torch.tensor(feat["supervision_mask"][:seq_len], dtype=torch.long)
            allowed_label_masks[i, :seq_len] = torch.tensor(
                feat["allowed_label_masks"][:seq_len], dtype=torch.long
            )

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
