"""Bounded sliding-window DistilBERT cased tokenization for Stage 2 Phase 2.3.

Uses the lightweight Hugging Face ``tokenizers`` library (no PyTorch or Transformers runtime
dependency) pinned to the verified ``distilbert/distilbert-base-cased`` revision. All text is
passed cleanly without Stage 1 regex masking so character offsets align 1:1 with canonical
[start, end) entity annotations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from ml.pii.config import (
    DEFAULT_PII_MAX_SEQ_LENGTH,
    DEFAULT_PII_STRIDE_TOKENS,
    PII_DATA_DIR,
    PROPOSED_BASE_CHECKPOINT,
)

PINNED_TOKENIZER_REPO_ID: str = PROPOSED_BASE_CHECKPOINT
PINNED_TOKENIZER_REVISION: str = "6ea81172465e8b0ad3fddeed32b986cdcdcffcf0"
PINNED_TOKENIZER_FILES: dict[str, dict[str, Any]] = {
    "tokenizer.json": {
        "bytes": 435797,
        "sha256": "5b3360be30cdf39081153cf9d30bfb0503c011462fc9f77f097127c83ef0f4d9",
    },
    "tokenizer_config.json": {
        "bytes": 49,
        "sha256": "0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8",
    },
    "vocab.txt": {
        "bytes": 213450,
        "sha256": "eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02",
    },
}

DEFAULT_TOKENIZER_CACHE_SUBDIR: str = "processed/tokenizer_cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def resolve_tokenizer_cache_dir(pii_data_dir: Path | None = None) -> Path:
    """Resolve the local tokenizer cache directory inside E:/DocuSafe_PII_Data/processed."""
    root = (pii_data_dir or PII_DATA_DIR).resolve()
    return root / DEFAULT_TOKENIZER_CACHE_SUBDIR


def download_tokenizer_files(
    cache_dir: Path | None = None,
    *,
    repo_id: str = PINNED_TOKENIZER_REPO_ID,
    revision: str = PINNED_TOKENIZER_REVISION,
) -> dict[str, dict[str, Any]]:
    """Download and verify ONLY tokenizer artifacts (never model weights)."""
    target_dir = (cache_dir or resolve_tokenizer_cache_dir()).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    verified: dict[str, dict[str, Any]] = {}
    for fname, expected in PINNED_TOKENIZER_FILES.items():
        fpath = target_dir / fname
        needs_download = not fpath.exists()
        if not needs_download:
            actual_sha = _sha256_file(fpath)
            if actual_sha != expected["sha256"] or fpath.stat().st_size != expected["bytes"]:
                needs_download = True
        if needs_download:
            dl_path = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                revision=revision,
                local_dir=str(target_dir),
            )
            fpath = Path(dl_path)

        actual_bytes = fpath.stat().st_size
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected["sha256"] or actual_bytes != expected["bytes"]:
            raise ValueError(
                f"Tokenizer file verification failed for {fname}: "
                f"got ({actual_bytes} B, {actual_sha}), expected ({expected['bytes']} B, {expected['sha256']})."
            )
        verified[fname] = {
            "path": str(fpath),
            "bytes": actual_bytes,
            "sha256": actual_sha,
        }
    return verified


def verify_tokenizer_cache(cache_dir: Path | None = None) -> dict[str, Any]:
    """Verify locally cached tokenizer files match pinned checksums without network access."""
    target_dir = (cache_dir or resolve_tokenizer_cache_dir()).resolve()
    files_info: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for fname, expected in PINNED_TOKENIZER_FILES.items():
        fpath = target_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing local tokenizer artifact {fpath}. Run Phase 2.3 tokenizer download first."
            )
        actual_bytes = fpath.stat().st_size
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected["sha256"] or actual_bytes != expected["bytes"]:
            raise ValueError(
                f"Checksum/size mismatch for {fpath}: "
                f"got ({actual_bytes} B, {actual_sha}), expected ({expected['bytes']} B, {expected['sha256']})."
            )
        files_info[fname] = {
            "path": str(fpath),
            "bytes": actual_bytes,
            "sha256": actual_sha,
        }
        total_bytes += actual_bytes

    cfg = json.loads((target_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if cfg.get("do_lower_case") is not False:
        raise ValueError(f"Expected cased tokenizer (do_lower_case=False), got: {cfg}")

    return {
        "repo_id": PINNED_TOKENIZER_REPO_ID,
        "revision": PINNED_TOKENIZER_REVISION,
        "cache_dir": str(target_dir),
        "total_bytes": total_bytes,
        "tokenizer_config": cfg,
        "files": files_info,
    }


def load_distilbert_cased_tokenizer(
    cache_dir: Path | None = None,
    *,
    allow_download: bool = False,
) -> Tokenizer:
    """Load the pinned DistilBERT cased fast WordPiece tokenizer with truncation/padding disabled."""
    target_dir = (cache_dir or resolve_tokenizer_cache_dir()).resolve()
    if allow_download:
        download_tokenizer_files(target_dir)
    else:
        verify_tokenizer_cache(target_dir)

    tokenizer = Tokenizer.from_file(str(target_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def inspect_tokenizer(tokenizer: Tokenizer) -> dict[str, Any]:
    """Verify special tokens, cased preservation, and character-offset edge cases."""
    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    pad_id = tokenizer.token_to_id("[PAD]")
    unk_id = tokenizer.token_to_id("[UNK]")

    cased_upper = tokenizer.encode("John", add_special_tokens=False).ids
    cased_lower = tokenizer.encode("john", add_special_tokens=False).ids
    casing_preserved = cased_upper != cased_lower

    probes = {
        "unicode_accents": "José García-López",
        "emoji": "Alert 😊 verified",
        "newlines_tabs_spaces": "Line1\nLine2\tIndented   End",
        "email_punctuation": "john.doe+work@example.co.uk",
        "currency_hyphens": "Paid $120.50 & ₹5,000 for 1234-5678",
    }
    probe_results: dict[str, dict[str, Any]] = {}
    for name, sample in probes.items():
        enc = tokenizer.encode(sample, add_special_tokens=False)
        invalid_offsets = [
            off for off in enc.offsets if off[0] < 0 or off[1] > len(sample) or off[0] > off[1]
        ]
        probe_results[name] = {
            "char_length": len(sample),
            "token_count": len(enc.ids),
            "tokens": enc.tokens,
            "offsets": [list(off) for off in enc.offsets],
            "unk_count": sum(1 for tid in enc.ids if tid == unk_id),
            "invalid_offset_count": len(invalid_offsets),
        }

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_token_ids": {
            "[CLS]": cls_id,
            "[SEP]": sep_id,
            "[PAD]": pad_id,
            "[UNK]": unk_id,
        },
        "casing_preserved": casing_preserved,
        "cased_probe_ids": {"John": cased_upper, "john": cased_lower},
        "edge_case_probes": probe_results,
    }


def _resolve_special_token_ids(tokenizer: Tokenizer) -> tuple[int, int]:
    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must define both [CLS] and [SEP] tokens.")
    return int(cls_id), int(sep_id)


def tokenize_document_windows(
    text: str,
    tokenizer: Tokenizer,
    *,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> dict[str, Any]:
    """Tokenize a raw document cleanly and split into overlapping [CLS]...[SEP] windows.

    Returns both document-level WordPiece arrays and bounded window dictionaries so BIO alignment
    can be computed once at document level and projected deterministically onto windows.
    """
    if max_length < 8:
        raise ValueError(f"max_length must be >= 8, got {max_length}")
    usable_len = max_length - 2
    if stride < 0 or stride >= usable_len:
        raise ValueError(f"stride must satisfy 0 <= stride < {usable_len}, got {stride}")

    cls_id, sep_id = _resolve_special_token_ids(tokenizer)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    enc = tokenizer.encode(text, add_special_tokens=False)
    doc_ids = [int(i) for i in enc.ids]
    doc_tokens = list(enc.tokens)
    doc_offsets = [(int(st), int(en)) for st, en in enc.offsets]
    total_tokens = len(doc_ids)
    step = usable_len - stride

    if total_tokens == 0:
        windows = [
            {
                "window_index": 0,
                "num_windows": 1,
                "content_start_token": 0,
                "content_end_token": 0,
                "content_token_count": 0,
                "sequence_length": 2,
                "char_start": 0,
                "char_end": 0,
                "input_ids": [cls_id, sep_id],
                "attention_mask": [1, 1],
                "special_tokens_mask": [1, 1],
                "offsets": [(0, 0), (0, 0)],
                "doc_token_indices": [-1, -1],
            }
        ]
    else:
        starts = [0]
        while starts[-1] + usable_len < total_tokens:
            starts.append(starts[-1] + step)

        num_windows = len(starts)
        windows: list[dict[str, Any]] = []
        for w_idx, start_tok in enumerate(starts):
            end_tok = min(total_tokens, start_tok + usable_len)
            sub_ids = doc_ids[start_tok:end_tok]
            sub_offsets = doc_offsets[start_tok:end_tok]
            seq_len = len(sub_ids) + 2
            windows.append(
                {
                    "window_index": w_idx,
                    "num_windows": num_windows,
                    "content_start_token": start_tok,
                    "content_end_token": end_tok,
                    "content_token_count": end_tok - start_tok,
                    "sequence_length": seq_len,
                    "char_start": sub_offsets[0][0],
                    "char_end": sub_offsets[-1][1],
                    "input_ids": [cls_id, *sub_ids, sep_id],
                    "attention_mask": [1] * seq_len,
                    "special_tokens_mask": [1, *([0] * (end_tok - start_tok)), 1],
                    "offsets": [(0, 0), *sub_offsets, (0, 0)],
                    "doc_token_indices": [-1, *list(range(start_tok, end_tok)), -1],
                }
            )

    return {
        "doc_token_ids": doc_ids,
        "doc_tokens": doc_tokens,
        "doc_offsets": doc_offsets,
        "total_doc_tokens": total_tokens,
        "max_length": max_length,
        "usable_content_length": usable_len,
        "stride": stride,
        "step": step,
        "windows": windows,
    }


def tokenize_records_for_eval(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Tokenizer,
    *,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> list[dict[str, Any]]:
    """Reusable evaluation/inference window tokenizer helper (for Phase 2.5+, not test-run here)."""
    output: list[dict[str, Any]] = []
    for rec in records:
        doc_id = str(rec["document_id"])
        text = str(rec["text"])
        tok_out = tokenize_document_windows(
            text,
            tokenizer,
            max_length=max_length,
            stride=stride,
        )
        for win in tok_out["windows"]:
            output.append(
                {
                    "document_id": doc_id,
                    "window_index": win["window_index"],
                    "num_windows": win["num_windows"],
                    "input_ids": win["input_ids"],
                    "attention_mask": win["attention_mask"],
                    "special_tokens_mask": win["special_tokens_mask"],
                    "offsets": win["offsets"],
                    "doc_token_indices": win["doc_token_indices"],
                    "char_start": win["char_start"],
                    "char_end": win["char_end"],
                }
            )
    return output
