"""Document-level BIO decoding, window aggregation, and coverage-aware evaluation metrics.

Shared identically by the deterministic baseline and learned DistilBERT models so comparisons
remain exact and unbiased across validation splits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from ml.pii.alignment import IGNORE_LABEL_ID
from ml.pii.schema import ID_TO_LABEL, PII_ENTITY_TYPES, is_valid_bio_transition


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def decode_doc_bio_tokens(
    doc_offsets: Sequence[tuple[int, int]],
    doc_pred_label_ids: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode document-level BIO label IDs into character spans, counting raw invalid BIO transitions."""
    if len(doc_offsets) != len(doc_pred_label_ids):
        raise ValueError("doc_offsets and doc_pred_label_ids must have identical length.")

    raw_invalid_transitions = 0
    total_non_o_tokens = 0
    total_tokens = 0
    tag_counts: Counter[str] = Counter()

    spans: list[dict[str, Any]] = []
    active_label: str | None = None
    active_start: int | None = None
    active_end: int | None = None
    prev_raw_tag = "O"

    def _flush() -> None:
        nonlocal active_label, active_start, active_end
        if active_label is not None and active_start is not None and active_end is not None:
            spans.append({"start": active_start, "end": active_end, "label": active_label})
        active_label = None
        active_start = None
        active_end = None

    for lid, (st, en) in zip(doc_pred_label_ids, doc_offsets):
        if lid == IGNORE_LABEL_ID or lid < 0 or st >= en:
            _flush()
            prev_raw_tag = "O"
            continue

        total_tokens += 1
        tag = ID_TO_LABEL[int(lid)]
        tag_counts[tag] += 1
        if tag != "O":
            total_non_o_tokens += 1
        if not is_valid_bio_transition(prev_raw_tag, tag):
            raw_invalid_transitions += 1
        prev_raw_tag = tag

        if tag == "O":
            _flush()
            continue

        prefix, ent = tag[:2], tag[2:]
        if prefix == "B-":
            _flush()
            active_label = ent
            active_start = int(st)
            active_end = int(en)
        elif prefix == "I-":
            if active_label == ent and active_start is not None:
                active_end = int(en)
            else:
                # Deterministic prediction-time repair after recording invalid transition count.
                _flush()
                active_label = ent
                active_start = int(st)
                active_end = int(en)

    _flush()
    bio_stats = {
        "total_tokens": total_tokens,
        "total_non_o_tokens": total_non_o_tokens,
        "raw_invalid_bio_transitions": raw_invalid_transitions,
        "tag_counts": dict(tag_counts),
    }
    return spans, bio_stats


def aggregate_window_predictions_to_document(
    window_predictions: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Combine overlapping window BIO predictions using window-center proximity (no gold info).

    For any document token t covered by multiple sliding windows, selects the prediction from
    the window whose content midpoint sits closest to t (tie-break: lowest window_index).
    """
    if not window_predictions:
        return [], {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0}

    tok_choices: dict[int, tuple[float, int, int, tuple[int, int]]] = {}
    max_doc_tok = -1

    for w in window_predictions:
        w_idx = int(w["window_index"])
        c_start = int(w["content_start_token"])
        c_end = int(w["content_end_token"])
        midpoint = 0.5 * (c_start + c_end - 1)
        doc_indices = w["doc_token_indices"]
        pred_ids = w["pred_label_ids"]
        if "offsets" in w:
            offsets = w["offsets"]
        else:
            offsets = list(zip(w["token_char_starts"], w["token_char_ends"]))

        for d_idx, lid, (st, en) in zip(doc_indices, pred_ids, offsets):
            d_i = int(d_idx)
            if d_i < 0 or int(st) >= int(en):
                continue
            max_doc_tok = max(max_doc_tok, d_i)
            score = (abs(d_i - midpoint), w_idx)
            prev = tok_choices.get(d_i)
            if prev is None or score < (prev[0], prev[1]):
                tok_choices[d_i] = (score[0], score[1], int(lid), (int(st), int(en)))

    if max_doc_tok < 0:
        return [], {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0}

    doc_offsets: list[tuple[int, int]] = [(0, 0)] * (max_doc_tok + 1)
    doc_pred_ids: list[int] = [0] * (max_doc_tok + 1)
    for d_i, (_, _, lid, off) in tok_choices.items():
        doc_offsets[d_i] = off
        doc_pred_ids[d_i] = lid

    return decode_doc_bio_tokens(doc_offsets, doc_pred_ids)


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _score_bucket(
    doc_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    per_ent_exact: dict[str, Counter[str]] = {ent: Counter() for ent in PII_ENTITY_TYPES}
    exact_tp = exact_fp = exact_fn = 0
    partial_tp = partial_fp = partial_fn = 0
    unscorable_missing = 0
    unscorable_unsupported = 0

    reliable_neg_total = reliable_neg_fp_docs = 0
    restricted_neg_total = restricted_neg_fp_docs = 0
    all_neg_total = all_neg_fp_docs = 0

    for item in doc_items:
        gold = sorted(
            [(int(s["start"]), int(s["end"]), str(s["label"])) for s in item.get("canonical_spans", [])]
        )
        preds = sorted(
            [(int(s["start"]), int(s["end"]), str(s["label"])) for s in item.get("predicted_spans", [])]
        )
        unsup = [(int(s["start"]), int(s["end"])) for s in item.get("unsupported_spans", [])]
        missing = set(str(x) for x in item.get("missing_categories", []))
        is_neg = bool(item.get("is_negative", len(gold) == 0))

        # 1. Strict exact-match matching (1-to-1)
        matched_gold: set[int] = set()
        scorable_unmatched_preds: list[tuple[int, int, str]] = []
        doc_fp_exact = 0

        gold_by_tuple: dict[tuple[int, int, str], list[int]] = defaultdict(list)
        for g_idx, g in enumerate(gold):
            gold_by_tuple[g].append(g_idx)

        unmatched_pred_indices: list[int] = []
        for p_idx, p in enumerate(preds):
            g_cands = [gi for gi in gold_by_tuple.get(p, []) if gi not in matched_gold]
            if g_cands:
                matched_gold.add(g_cands[0])
                exact_tp += 1
                per_ent_exact[p[2]]["tp"] += 1
            else:
                unmatched_pred_indices.append(p_idx)

        remaining_gold = [gold[gi] for gi in range(len(gold)) if gi not in matched_gold]
        for gi, g in enumerate(gold):
            if gi not in matched_gold:
                exact_fn += 1
                per_ent_exact[g[2]]["fn"] += 1

        for p_idx in unmatched_pred_indices:
            p = preds[p_idx]
            p_st, p_en, p_lbl = p
            if p_lbl in missing:
                unscorable_missing += 1
                continue
            overlaps_any_gold = any(
                _overlaps(p_st, p_en, g[0], g[1]) > 0 for g in gold
            )
            overlaps_unsup = any(_overlaps(p_st, p_en, u[0], u[1]) > 0 for u in unsup)
            if overlaps_unsup and not overlaps_any_gold:
                unscorable_unsupported += 1
                continue
            exact_fp += 1
            doc_fp_exact += 1
            if p_lbl in per_ent_exact:
                per_ent_exact[p_lbl]["fp"] += 1
            scorable_unmatched_preds.append(p)

        # Negative-document FPR separation
        if is_neg:
            all_neg_total += 1
            if doc_fp_exact > 0:
                all_neg_fp_docs += 1
            if missing:
                restricted_neg_total += 1
                if doc_fp_exact > 0:
                    restricted_neg_fp_docs += 1
            else:
                reliable_neg_total += 1
                if doc_fp_exact > 0:
                    reliable_neg_fp_docs += 1

        # 2. Partial-span overlap matching (1-to-1 greedy by largest overlap, same coverage exclusion)
        scorable_preds_all: list[tuple[int, int, str]] = []
        for p in preds:
            p_st, p_en, p_lbl = p
            if p_lbl in missing:
                continue
            overlaps_any_gold = any(
                _overlaps(p_st, p_en, g[0], g[1]) > 0 for g in gold
            )
            overlaps_unsup = any(_overlaps(p_st, p_en, u[0], u[1]) > 0 for u in unsup)
            if overlaps_unsup and not overlaps_any_gold:
                continue
            scorable_preds_all.append(p)

        overlap_pairs: list[tuple[int, int, int]] = []
        for gi, g in enumerate(gold):
            for pi, p in enumerate(scorable_preds_all):
                if g[2] == p[2]:
                    ov = _overlaps(g[0], g[1], p[0], p[1])
                    if ov > 0:
                        overlap_pairs.append((ov, gi, pi))
        overlap_pairs.sort(reverse=True)
        used_g_part: set[int] = set()
        used_p_part: set[int] = set()
        for _, gi, pi in overlap_pairs:
            if gi not in used_g_part and pi not in used_p_part:
                used_g_part.add(gi)
                used_p_part.add(pi)
        p_tp = len(used_g_part)
        partial_tp += p_tp
        partial_fn += len(gold) - p_tp
        partial_fp += len(scorable_preds_all) - len(used_p_part)

    overall_exact = _prf(exact_tp, exact_fp, exact_fn)
    overall_partial = _prf(partial_tp, partial_fp, partial_fn)
    per_entity = {
        ent: _prf(per_ent_exact[ent]["tp"], per_ent_exact[ent]["fp"], per_ent_exact[ent]["fn"])
        for ent in PII_ENTITY_TYPES
    }
    macro_f1 = round(
        sum(float(per_entity[ent]["f1"]) for ent in PII_ENTITY_TYPES) / len(PII_ENTITY_TYPES),
        6,
    )

    pred_entity_total = sum(len(item.get("predicted_spans", [])) for item in doc_items)
    return {
        "documents": len(doc_items),
        "precision": overall_exact["precision"],
        "recall": overall_exact["recall"],
        "micro_f1": overall_exact["f1"],
        "macro_f1": macro_f1,
        "tp": exact_tp,
        "fp": exact_fp,
        "fn": exact_fn,
        "support": exact_tp + exact_fn,
        "predicted_entity_count": pred_entity_total,
        "ground_truth_entity_count": exact_tp + exact_fn,
        "per_entity": per_entity,
        "partial_span": {
            "precision": overall_partial["precision"],
            "recall": overall_partial["recall"],
            "f1": overall_partial["f1"],
            "tp": partial_tp,
            "fp": partial_fp,
            "fn": partial_fn,
        },
        "unscorable_predictions": {
            "total": unscorable_missing + unscorable_unsupported,
            "missing_category_predictions": unscorable_missing,
            "unsupported_overlap_predictions": unscorable_unsupported,
        },
        "negative_document_fpr": {
            "reliable_negative_docs": reliable_neg_total,
            "reliable_negative_fp_docs": reliable_neg_fp_docs,
            "reliable_negative_fpr": round(_safe_div(reliable_neg_fp_docs, reliable_neg_total), 6),
            "category_restricted_negative_docs": restricted_neg_total,
            "category_restricted_negative_fp_docs": restricted_neg_fp_docs,
            "category_restricted_negative_fpr": round(
                _safe_div(restricted_neg_fp_docs, restricted_neg_total), 6
            ),
            "all_negative_docs": all_neg_total,
            "all_negative_fp_docs": all_neg_fp_docs,
            "all_negative_fpr": round(_safe_div(all_neg_fp_docs, all_neg_total), 6),
        },
    }


def evaluate_corpus_predictions(
    doc_records: Sequence[Mapping[str, Any]],
    bio_diagnostics: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute full coverage-aware entity evaluation metrics across validation documents."""
    overall = _score_bucket(doc_records)

    by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    short_docs: list[Mapping[str, Any]] = []
    long_docs: list[Mapping[str, Any]] = []
    for rec in doc_records:
        by_source[str(rec.get("source_key", "unknown"))].append(rec)
        if int(rec.get("num_windows", 1)) > 1:
            long_docs.append(rec)
        else:
            short_docs.append(rec)

    source_metrics = {sk: _score_bucket(items) for sk, items in sorted(by_source.items())}
    length_metrics = {
        "short_single_window": _score_bucket(short_docs),
        "long_multi_window": _score_bucket(long_docs),
    }

    bio_summary: dict[str, Any] = {
        "raw_invalid_bio_transitions": 0,
        "total_non_o_tokens": 0,
        "total_tokens": 0,
        "invalid_bio_rate_tokens": 0.0,
        "invalid_bio_rate_non_o": 0.0,
    }
    if bio_diagnostics:
        inv = int(bio_diagnostics.get("raw_invalid_bio_transitions", 0))
        tot = int(bio_diagnostics.get("total_tokens", 0))
        non_o = int(bio_diagnostics.get("total_non_o_tokens", 0))
        tag_counts = dict(bio_diagnostics.get("tag_counts", {}))
        o_cnt = int(tag_counts.get("O", 0))
        bio_summary = {
            "raw_invalid_bio_transitions": inv,
            "total_non_o_tokens": non_o,
            "total_tokens": tot,
            "predicted_o_pct": round(100.0 * _safe_div(o_cnt, tot), 2),
            "invalid_bio_rate_tokens": round(_safe_div(inv, tot), 6),
            "invalid_bio_rate_non_o": round(_safe_div(inv, non_o), 6),
            "predicted_bio_distribution": tag_counts,
        }

    return {
        "overall": overall,
        "by_source": source_metrics,
        "by_document_length": length_metrics,
        "bio_decoding": bio_summary,
    }
