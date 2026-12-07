"""Privacy-safe diagnostic plotting for Stage 2 Phase 2.5.1 validation error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.pii.schema import PII_ENTITY_TYPES


def generate_error_analysis_plots(
    reports: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Render an 8-panel measured visualization dashboard to PNG without raw PII."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ent_rep = reports["per_entity_error_analysis.json"]["per_entity"]
    tax_rep = reports["error_taxonomy_summary.json"]
    src_rep = reports["source_wise_analysis.json"]["sources"]
    win_rep = reports["window_boundary_analysis.json"]["by_window_count"]
    cov_rep = reports["annotation_coverage_analysis.json"]
    conf_rep = reports["confidence_diagnostics.json"]["distributions_mean_token_prob"]
    base_rep = reports["baseline_complementarity.json"]["per_category"]

    fig, axes = plt.subplots(4, 2, figsize=(16, 22), dpi=140)
    fig.suptitle(
        "DocuSafe AI — Stage 2 Phase 2.5.1 Validation Error Analysis (n=3,464 Docs, Full DistilBERT FP32)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    entities = list(PII_ENTITY_TYPES)
    x = np.arange(len(entities))

    # 1. FP & FN by Entity
    ax = axes[0, 0]
    fps = [ent_rep[e]["fp"] for e in entities]
    fns = [ent_rep[e]["fn"] for e in entities]
    w = 0.38
    ax.bar(x - w / 2, fps, width=w, label="False Positives", color="#d95f02")
    ax.bar(x + w / 2, fns, width=w, label="False Negatives", color="#7570b3")
    for xi, (fp_v, fn_v) in enumerate(zip(fps, fns)):
        ax.text(xi - w / 2, fp_v + 5, str(fp_v), ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w / 2, fn_v + 5, str(fn_v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(entities, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title("1. False Positives and False Negatives by Entity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 2. Precision, Recall & Exact F1 by Entity
    ax = axes[0, 1]
    precs = [ent_rep[e]["precision"] * 100.0 for e in entities]
    recs = [ent_rep[e]["recall"] * 100.0 for e in entities]
    f1s = [ent_rep[e]["exact_f1"] * 100.0 for e in entities]
    w3 = 0.26
    ax.bar(x - w3, precs, width=w3, label="Precision %", color="#1b9e77")
    ax.bar(x, recs, width=w3, label="Recall %", color="#386cb0")
    ax.bar(x + w3, f1s, width=w3, label="Exact F1 %", color="#66a61e")
    ax.axhline(95.0, color="#999999", linestyle="--", linewidth=0.9, label="95% target")
    ax.axhline(85.0, color="#cccccc", linestyle=":", linewidth=0.9, label="85% target")
    ax.set_xticks(x)
    ax.set_xticklabels(entities, rotation=32, ha="right", fontsize=8)
    ax.set_ylim(55, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("2. Precision, Recall, and Exact F1 by Entity")
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # 3. Source-Wise Performance Comparison
    ax = axes[1, 0]
    src_names = sorted(src_rep.keys())
    metric_keys = ["precision", "recall", "micro_f1", "macro_f1"]
    metric_labels = ["Precision", "Recall", "Micro-F1", "Macro-F1"]
    xm = np.arange(len(metric_keys))
    sw = 0.35
    colors_src = ["#2b8cbe", "#e66101"]
    for idx, sk in enumerate(src_names):
        vals = [src_rep[sk]["overall"][mk] * 100.0 for mk in metric_keys]
        offset = (idx - (len(src_names) - 1) / 2.0) * sw
        bars = ax.bar(xm + offset, vals, width=sw, label=f"{sk} (n={src_rep[sk]['documents']})", color=colors_src[idx % len(colors_src)])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_ylim(60, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("3. Source-Wise Validation Performance")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 4. Single-Window vs Multi-Window Performance
    ax = axes[1, 1]
    wb_keys = ["1_window", "2_windows", "3plus_windows"]
    wb_labels = [
        f"1 Window\n(n={win_rep[k]['documents']})" if k == "1_window"
        else (f"2 Windows\n(n={win_rep[k]['documents']})" if k == "2_windows" else f"3+ Windows\n(n={win_rep[k]['documents']})")
        for k in wb_keys
    ]
    xw = np.arange(len(wb_keys))
    for idx, (mk, ml, col) in enumerate(zip(["precision", "recall", "micro_f1"], ["Precision", "Recall", "Micro-F1"], ["#1b9e77", "#386cb0", "#7570b3"])):
        vals = [(win_rep[wk][mk] or 0.0) * 100.0 for wk in wb_keys]
        bars = ax.bar(xw + (idx - 1) * w3, vals, width=w3, label=ml, color=col)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xw)
    ax.set_xticklabels(wb_labels, fontsize=8.5)
    ax.set_ylim(60, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("4. Single-Window vs. Multi-Window Performance")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 5. Primary Error Taxonomy Distribution (FN + FP)
    ax = axes[2, 0]
    fn_tax = tax_rep["fn_primary_counts"]
    fp_tax = tax_rep["fp_primary_counts"]
    all_cats = sorted(set(fn_tax.keys()) | set(fp_tax.keys()), key=lambda k: fn_tax.get(k, 0) + fp_tax.get(k, 0))
    yt = np.arange(len(all_cats))
    bh = 0.38
    ax.barh(yt - bh / 2, [fn_tax.get(c, 0) for c in all_cats], height=bh, label="FN count", color="#7570b3")
    ax.barh(yt + bh / 2, [fp_tax.get(c, 0) for c in all_cats], height=bh, label="FP count", color="#d95f02")
    for yi, c in enumerate(all_cats):
        fn_v, fp_v = fn_tax.get(c, 0), fp_tax.get(c, 0)
        if fn_v:
            ax.text(fn_v + 4, yi - bh / 2, str(fn_v), va="center", fontsize=7.5)
        if fp_v:
            ax.text(fp_v + 4, yi + bh / 2, str(fp_v), va="center", fontsize=7.5)
    ax.set_yticks(yt)
    ax.set_yticklabels(all_cats, fontsize=8)
    ax.set_xlabel("Count")
    ax.set_title("5. Error Taxonomy Distribution (Primary Non-Overlapping Counts)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    # 6. Confidence Distributions (Share of predictions per raw-softmax bucket)
    ax = axes[2, 1]
    bucket_keys = ["lt_0.50", "0.50_0.70", "0.70_0.90", "ge_0.90"]
    bucket_labels = ["<0.50", "0.50-0.70", "0.70-0.90", ">=0.90"]
    conf_groups = [
        ("tp", f"Exact TP (n={conf_rep.get('tp', {}).get('count', 0)})", "#1b9e77"),
        ("boundary_error_fp", f"Boundary FP (n={conf_rep.get('boundary_error_fp', {}).get('count', 0)})", "#386cb0"),
        ("wrong_category_fp", f"Wrong Cat FP (n={conf_rep.get('wrong_category_fp', {}).get('count', 0)})", "#e6ab02"),
        ("no_gold_overlap_fp", f"No-Overlap FP (n={conf_rep.get('no_gold_overlap_fp', {}).get('count', 0)})", "#d95f02"),
    ]
    xb = np.arange(len(bucket_keys))
    cw = 0.2
    for g_idx, (gk, gl, col) in enumerate(conf_groups):
        gdata = conf_rep.get(gk, {})
        tot = max(1, int(gdata.get("count", 0)))
        pcts = [100.0 * gdata.get("buckets", {}).get(bk, 0) / tot for bk in bucket_keys]
        ax.bar(xb + (g_idx - 1.5) * cw, pcts, width=cw, label=gl, color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(bucket_labels, fontsize=9)
    ax.set_ylabel("Share Within Group (%)")
    ax.set_title("6. Raw Softmax Mean Confidence Distribution")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # 7. Unscorable Predictions by Entity Label
    ax = axes[3, 0]
    uns_miss = [ent_rep[e]["unscorable_missing_category"] for e in entities]
    uns_unsp = [ent_rep[e]["unscorable_unsupported_overlap"] for e in entities]
    ax.bar(x, uns_unsp, width=0.55, label="Unsupported Overlap", color="#66c2a5")
    ax.bar(x, uns_miss, width=0.55, bottom=uns_unsp, label="Missing Category", color="#fc8d62")
    for xi, (u1, u2) in enumerate(zip(uns_unsp, uns_miss)):
        if u1 + u2 > 0:
            ax.text(xi, u1 + u2 + 5, str(u1 + u2), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(entities, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Predictions")
    max_uns = max((u1 + u2 for u1, u2 in zip(uns_unsp, uns_miss)), default=10)
    ax.set_ylim(0, max(10.0, max_uns * 1.18))
    ax.set_title(f"7. Unscorable Predictions Distribution (Total={cov_rep['unscorable_total']})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 8. Deterministic Baseline Complementarity
    ax = axes[3, 1]
    base_cats = list(base_rep.keys())
    xbc = np.arange(len(base_cats))
    both = [base_rep[c]["both_correct"] for c in base_cats]
    neural_only = [base_rep[c]["neural_only_correct"] for c in base_cats]
    base_only = [base_rep[c]["baseline_only_correct_recoverable_fn"] for c in base_cats]
    missed_both = [base_rep[c]["missed_by_both"] for c in base_cats]
    bw = 0.55
    b1 = np.array(both)
    b2 = b1 + np.array(neural_only)
    b3 = b2 + np.array(base_only)
    ax.bar(xbc, both, width=bw, label="Both Correct", color="#1b9e77")
    ax.bar(xbc, neural_only, width=bw, bottom=b1, label="DistilBERT Only", color="#386cb0")
    ax.bar(xbc, base_only, width=bw, bottom=b2, label="Baseline Only (Recoverable FN)", color="#e6ab02")
    ax.bar(xbc, missed_both, width=bw, bottom=b3, label="Missed by Both", color="#d95f02")
    for xi, bo in enumerate(base_only):
        if bo > 0:
            ax.text(xi, b3[xi] + missed_both[xi] + 15, f"+{bo}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xbc)
    ax.set_xticklabels(base_cats, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Gold Entities")
    ax.set_title("8. Baseline Complementarity (+k = Recoverable Neural FNs)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    fig.subplots_adjust(hspace=0.45, wspace=0.22, top=0.955, bottom=0.055)
    fig.savefig(out, dpi=140, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out
