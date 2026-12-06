"""Character-to-subword BIO label alignment, partial-label masks, and round-trip checks.

Implements:
- Half-open [start, end) character span alignment to DistilBERT WordPiece offsets.
- Explicit masking of unsupported sensitive spans (-100 / supervision_mask=0 / allowed_mask=0)
  inside both positive and negative documents.
- 19-bit integer partial-label allowed masks encoding verified 'O' + unannotated source
  categories (e.g., PASSPORT on nvidia/Nemotron-PII) for marginal supervision in Phase 2.4.
- Deterministic single-window ownership preventing duplicate gradient updates and boundary splits
  while keeping attention_mask=1 across full window context.
- Exact round-trip BIO entity reconstruction and discrepancy verification.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

from ml.pii.schema import (
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    PII_ENTITY_TYPES,
    is_valid_bio_transition,
)

IGNORE_LABEL_ID: int = -100
NUM_BIO_LABELS: int = len(BIO_LABELS)
O_LABEL_ID: int = LABEL_TO_ID["O"]
FULL_O_ALLOWED_MASK: int = 1 << O_LABEL_ID
ALL_CANONICAL_ALLOWED_MASK: int = (1 << NUM_BIO_LABELS) - 1
_CANONICAL_SET: frozenset[str] = frozenset(PII_ENTITY_TYPES)


def encode_allowed_label_mask(label_ids: Iterable[int]) -> int:
    """Encode a set of permitted BIO label IDs into a non-negative 19-bit integer mask."""
    mask = 0
    for lid in label_ids:
        idx = int(lid)
        if idx < 0 or idx >= NUM_BIO_LABELS:
            raise ValueError(f"BIO label ID out of range [0, {NUM_BIO_LABELS}): {idx}")
        mask |= 1 << idx
    return mask


def decode_allowed_label_mask(mask: int) -> list[str]:
    """Decode an integer bitmask back into ordered BIO tag names."""
    if mask < 0 or mask > ALL_CANONICAL_ALLOWED_MASK:
        raise ValueError(f"Invalid allowed_label_mask {mask}; expected 0..{ALL_CANONICAL_ALLOWED_MASK}")
    return [ID_TO_LABEL[i] for i in range(NUM_BIO_LABELS) if (mask >> i) & 1]


def build_o_allowed_mask(missing_categories: Iterable[str]) -> int:
    """Build 19-bit allowed mask for 'O' tokens under category-restricted supervision."""
    mask = FULL_O_ALLOWED_MASK
    for cat in missing_categories:
        norm = str(cat).strip()
        if not norm:
            continue
        if norm not in _CANONICAL_SET:
            raise ValueError(f"Unknown missing canonical category {norm!r}")
        mask |= 1 << LABEL_TO_ID[f"B-{norm}"]
        mask |= 1 << LABEL_TO_ID[f"I-{norm}"]
    return mask


def _overlap_chars(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    return max(0, hi - lo)


def align_document_tokens(
    *,
    text: str,
    doc_offsets: Sequence[tuple[int, int]],
    canonical_spans: Sequence[Mapping[str, Any]],
    unsupported_spans: Sequence[Mapping[str, Any]] = (),
    missing_categories: Sequence[str] = (),
) -> dict[str, Any]:
    """Align half-open canonical & unsupported spans onto document WordPiece token offsets."""
    text_len = len(text)
    sorted_can = sorted(
        [
            {
                "start": int(s["start"]),
                "end": int(s["end"]),
                "label": str(s["label"]),
            }
            for s in canonical_spans
        ],
        key=lambda s: (s["start"], s["end"]),
    )

    for idx, sp in enumerate(sorted_can):
        if sp["label"] not in _CANONICAL_SET:
            raise ValueError(f"Unsupported canonical entity label {sp['label']!r}")
        if sp["start"] < 0 or sp["end"] > text_len or sp["start"] >= sp["end"]:
            raise ValueError(f"Invalid canonical span offsets {sp} for text length {text_len}")
        if idx > 0 and sp["start"] < sorted_can[idx - 1]["end"]:
            raise ValueError(
                f"Overlapping canonical spans must be resolved before alignment: "
                f"{sorted_can[idx - 1]} vs {sp}"
            )

    norm_unsup: list[tuple[int, int]] = []
    for sp in unsupported_spans:
        st, en = int(sp["start"]), int(sp["end"])
        if 0 <= st < en <= text_len:
            norm_unsup.append((st, en))

    num_tokens = len(doc_offsets)
    span_tokens: list[list[int]] = [[] for _ in range(len(sorted_can))]
    doc_token_span_ids = [-1] * num_tokens

    partial_boundary_tokens = 0
    boundary_collisions = 0
    canonical_unsupported_touch_collisions = 0

    for tok_idx, (t_st, t_en) in enumerate(doc_offsets):
        if t_st >= t_en:
            continue
        overlapping_cans: list[tuple[int, int, int]] = []
        for sp_idx, sp in enumerate(sorted_can):
            ov = _overlap_chars(t_st, t_en, sp["start"], sp["end"])
            if ov > 0:
                overlapping_cans.append((ov, -sp_idx, sp_idx))

        if overlapping_cans:
            if len(overlapping_cans) > 1:
                boundary_collisions += 1
            overlapping_cans.sort(reverse=True)
            chosen_ov, _, chosen_sp_idx = overlapping_cans[0]
            if chosen_ov < (t_en - t_st):
                partial_boundary_tokens += 1
            for u_st, u_en in norm_unsup:
                if _overlap_chars(t_st, t_en, u_st, u_en) > 0:
                    canonical_unsupported_touch_collisions += 1
                    break
            doc_token_span_ids[tok_idx] = chosen_sp_idx
            span_tokens[chosen_sp_idx].append(tok_idx)

    o_mask = build_o_allowed_mask(missing_categories)
    doc_bio_labels = [O_LABEL_ID] * num_tokens
    doc_supervision_mask = [1] * num_tokens
    doc_allowed_label_masks = [o_mask] * num_tokens

    # Mark unsupported non-canonical tokens as -100 / unsupervised.
    unsupported_tokens_masked = 0
    for tok_idx, (t_st, t_en) in enumerate(doc_offsets):
        if doc_token_span_ids[tok_idx] != -1 or t_st >= t_en:
            continue
        for u_st, u_en in norm_unsup:
            if _overlap_chars(t_st, t_en, u_st, u_en) > 0:
                doc_bio_labels[tok_idx] = IGNORE_LABEL_ID
                doc_supervision_mask[tok_idx] = 0
                doc_allowed_label_masks[tok_idx] = 0
                unsupported_tokens_masked += 1
                break

    unaligned_canonical_spans = 0
    multi_subword_canonical_spans = 0
    span_token_ranges: list[dict[str, Any]] = []

    for sp_idx, sp in enumerate(sorted_can):
        toks = span_tokens[sp_idx]
        if not toks:
            unaligned_canonical_spans += 1
            continue
        if len(toks) > 1:
            multi_subword_canonical_spans += 1
        label = sp["label"]
        b_id = LABEL_TO_ID[f"B-{label}"]
        i_id = LABEL_TO_ID[f"I-{label}"]
        for pos, tok_idx in enumerate(toks):
            lbl_id = b_id if pos == 0 else i_id
            doc_bio_labels[tok_idx] = lbl_id
            doc_supervision_mask[tok_idx] = 1
            doc_allowed_label_masks[tok_idx] = 1 << lbl_id

        span_token_ranges.append(
            {
                "span_index": sp_idx,
                "label": label,
                "char_start": sp["start"],
                "char_end": sp["end"],
                "token_indices": toks,
                "token_start": toks[0],
                "token_end": toks[-1] + 1,
            }
        )

    o_count = sum(1 for lid in doc_bio_labels if lid == O_LABEL_ID)
    return {
        "doc_bio_labels": doc_bio_labels,
        "doc_supervision_mask": doc_supervision_mask,
        "doc_allowed_label_masks": doc_allowed_label_masks,
        "doc_token_span_ids": doc_token_span_ids,
        "span_token_ranges": span_token_ranges,
        "o_allowed_mask": o_mask,
        "stats": {
            "canonical_spans_total": len(sorted_can),
            "canonical_spans_aligned": len(sorted_can) - unaligned_canonical_spans,
            "unaligned_canonical_spans": unaligned_canonical_spans,
            "multi_subword_canonical_spans": multi_subword_canonical_spans,
            "partial_boundary_tokens": partial_boundary_tokens,
            "boundary_collisions": boundary_collisions,
            "unsupported_spans_total": len(norm_unsup),
            "unsupported_tokens_masked": unsupported_tokens_masked,
            "canonical_unsupported_touch_collisions": canonical_unsupported_touch_collisions,
            "o_tokens_supervised": o_count,
            "o_tokens_partial_supervision": o_count if o_mask != FULL_O_ALLOWED_MASK else 0,
            "o_tokens_full_supervision": o_count if o_mask == FULL_O_ALLOWED_MASK else 0,
        },
    }


def build_window_supervision(
    *,
    tok_result: Mapping[str, Any],
    doc_alignment: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Project document-level BIO & masks onto windows with strict single-window ownership."""
    windows = tok_result["windows"]
    doc_bio = doc_alignment["doc_bio_labels"]
    doc_sup = doc_alignment["doc_supervision_mask"]
    doc_allow = doc_alignment["doc_allowed_label_masks"]
    doc_span_ids = doc_alignment["doc_token_span_ids"]
    span_ranges = doc_alignment["span_token_ranges"]
    total_doc_tokens = int(tok_result["total_doc_tokens"])

    # 1. Assign unique owning window to each complete canonical entity span.
    span_owner: dict[int, int] = {}
    split_long_entity_spans = 0
    truncated_boundary_occurrences = 0

    for sr in span_ranges:
        sp_idx = int(sr["span_index"])
        sp_start = int(sr["token_start"])
        sp_end = int(sr["token_end"])
        tok_set = set(sr["token_indices"])

        complete_candidates: list[tuple[int, int]] = []
        partial_candidates: list[tuple[int, int]] = []
        for w in windows:
            ws = int(w["content_start_token"])
            we = int(w["content_end_token"])
            w_idx = int(w["window_index"])
            all_inside = all(ws <= t < we for t in tok_set)
            if all_inside:
                margin = min(sp_start - ws, we - sp_end)
                complete_candidates.append((margin, -w_idx))
            elif any(ws <= t < we for t in tok_set):
                covered = sum(1 for t in tok_set if ws <= t < we)
                partial_candidates.append((covered, -w_idx))
                truncated_boundary_occurrences += 1

        if complete_candidates:
            complete_candidates.sort(reverse=True)
            span_owner[sp_idx] = -complete_candidates[0][1]
        elif partial_candidates:
            split_long_entity_spans += 1
            partial_candidates.sort(reverse=True)
            span_owner[sp_idx] = -partial_candidates[0][1]

    # 2. Assign unique owning window to each non-canonical document token (closest to center).
    non_entity_owner: list[int] = [-1] * total_doc_tokens
    for t in range(total_doc_tokens):
        if doc_span_ids[t] != -1:
            continue
        best: tuple[float, int] | None = None
        for w in windows:
            ws = int(w["content_start_token"])
            we = int(w["content_end_token"])
            if ws <= t < we:
                center = 0.5 * (ws + we - 1)
                cand = (abs(t - center), int(w["window_index"]))
                if best is None or cand < best:
                    best = cand
        if best is not None:
            non_entity_owner[t] = best[1]

    # Track split-long-span B-promotion per owning window.
    split_span_seen_first_tok: dict[int, bool] = defaultdict(bool)

    window_rows: list[dict[str, Any]] = []
    supervised_token_total = 0
    masked_overlap_token_total = 0

    for w in windows:
        w_idx = int(w["window_index"])
        doc_indices = w["doc_token_indices"]
        bio_labels: list[int] = []
        sup_mask: list[int] = []
        allowed_masks: list[int] = []

        for d_idx in doc_indices:
            if d_idx < 0:
                bio_labels.append(IGNORE_LABEL_ID)
                sup_mask.append(0)
                allowed_masks.append(0)
                continue

            sp_id = doc_span_ids[d_idx]
            if sp_id != -1:
                owner = span_owner.get(sp_id, -1)
                if owner == w_idx:
                    lbl_id = doc_bio[d_idx]
                    # If an unusually long (>usable_len) entity could not fit in any window cleanly,
                    # ensure its first supervised token starts with B-<LABEL> rather than orphan I-.
                    if not split_span_seen_first_tok[sp_id]:
                        split_span_seen_first_tok[sp_id] = True
                        tag = ID_TO_LABEL[lbl_id]
                        if tag.startswith("I-"):
                            lbl_id = LABEL_TO_ID[f"B-{tag[2:]}"]
                    bio_labels.append(lbl_id)
                    sup_mask.append(1)
                    allowed_masks.append(1 << lbl_id)
                    supervised_token_total += 1
                else:
                    bio_labels.append(IGNORE_LABEL_ID)
                    sup_mask.append(0)
                    allowed_masks.append(0)
                    masked_overlap_token_total += 1
            else:
                if non_entity_owner[d_idx] == w_idx:
                    bio_labels.append(doc_bio[d_idx])
                    sup_mask.append(doc_sup[d_idx])
                    allowed_masks.append(doc_allow[d_idx])
                    if doc_sup[d_idx] == 1:
                        supervised_token_total += 1
                else:
                    bio_labels.append(IGNORE_LABEL_ID)
                    sup_mask.append(0)
                    allowed_masks.append(0)
                    if doc_sup[d_idx] == 1:
                        masked_overlap_token_total += 1

        is_valid, bio_errors = validate_bio_sequence(bio_labels, sup_mask)
        if not is_valid:
            raise ValueError(f"Window {w_idx} produced invalid BIO sequence: {bio_errors}")

        row = dict(w)
        row["bio_labels"] = bio_labels
        row["supervision_mask"] = sup_mask
        row["allowed_label_masks"] = allowed_masks
        row["supervised_token_count"] = sum(sup_mask)
        window_rows.append(row)

    stats = {
        "num_windows": len(windows),
        "split_long_entity_spans": split_long_entity_spans,
        "truncated_boundary_occurrences": truncated_boundary_occurrences,
        "supervised_token_total": supervised_token_total,
        "masked_overlap_token_total": masked_overlap_token_total,
    }
    return window_rows, stats


def validate_bio_sequence(
    bio_labels: Sequence[int],
    supervision_mask: Sequence[int] | None = None,
) -> tuple[bool, list[str]]:
    """Verify strict BIO transition legality and mask consistency on a label sequence."""
    errors: list[str] = []
    if supervision_mask is not None and len(supervision_mask) != len(bio_labels):
        errors.append(
            f"Length mismatch: bio_labels={len(bio_labels)} vs supervision_mask={len(supervision_mask)}"
        )
        return False, errors

    prev_tag = "O"
    for pos, lid in enumerate(bio_labels):
        if lid == IGNORE_LABEL_ID:
            if supervision_mask is not None and supervision_mask[pos] != 0:
                errors.append(f"pos={pos}: label=-100 requires supervision_mask=0")
            prev_tag = "O"
            continue

        if lid < 0 or lid >= NUM_BIO_LABELS:
            errors.append(f"pos={pos}: out-of-range label id {lid}")
            prev_tag = "O"
            continue

        if supervision_mask is not None and supervision_mask[pos] != 1:
            errors.append(f"pos={pos}: active label {lid} requires supervision_mask=1")

        curr_tag = ID_TO_LABEL[lid]
        if not is_valid_bio_transition(prev_tag, curr_tag):
            errors.append(f"pos={pos}: invalid transition {prev_tag} -> {curr_tag}")
        prev_tag = curr_tag

    return len(errors) == 0, errors


def reconstruct_entities_from_bio(
    text: str,
    offsets: Sequence[tuple[int, int]],
    bio_labels: Sequence[int],
    *,
    strict: bool = True,
) -> list[dict[str, Any]]:
    """Reconstruct contiguous [start, end, label, text] entities from a BIO label sequence."""
    if len(offsets) != len(bio_labels):
        raise ValueError(f"offsets ({len(offsets)}) and bio_labels ({len(bio_labels)}) must match.")

    entities: list[dict[str, Any]] = []
    active_label: str | None = None
    active_start: int | None = None
    active_end: int | None = None

    def _flush() -> None:
        nonlocal active_label, active_start, active_end
        if active_label is not None and active_start is not None and active_end is not None:
            entities.append(
                {
                    "start": active_start,
                    "end": active_end,
                    "label": active_label,
                    "text": text[active_start:active_end],
                }
            )
        active_label = None
        active_start = None
        active_end = None

    for idx, (lid, (st, en)) in enumerate(zip(bio_labels, offsets)):
        if lid == IGNORE_LABEL_ID or st >= en:
            _flush()
            continue

        tag = ID_TO_LABEL[lid]
        if tag == "O":
            _flush()
            continue

        prefix, ent_type = tag[:2], tag[2:]
        if prefix == "B-":
            _flush()
            active_label = ent_type
            active_start = st
            active_end = en
        elif prefix == "I-":
            if active_label == ent_type and active_start is not None:
                active_end = en
            else:
                if strict:
                    raise ValueError(
                        f"Illegal orphan I-{ent_type} at token {idx} (active={active_label})"
                    )
                _flush()
                active_label = ent_type
                active_start = st
                active_end = en

    _flush()
    return entities


def reconstruct_document_entities_from_windows(
    text: str,
    windows: Sequence[Mapping[str, Any]],
    *,
    strict: bool = True,
) -> list[dict[str, Any]]:
    """Reconstruct document entities from owned window BIO labels (sorted by char_start)."""
    all_ents: list[dict[str, Any]] = []
    for win in windows:
        all_ents.extend(
            reconstruct_entities_from_bio(
                text,
                win["offsets"],
                win["bio_labels"],
                strict=strict,
            )
        )
    all_ents.sort(key=lambda s: (int(s["start"]), int(s["end"]), str(s["label"])))
    return all_ents
