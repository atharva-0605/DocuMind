"""Interactive Plotly light-theme chart components for DocuMind."""

from __future__ import annotations

from typing import Mapping

import plotly.graph_objects as go
import streamlit as st

from frontend.components.cards import render_empty_state
from frontend.config import CLASSIFICATION_OUTCOMES, COLORS

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0.62)",
    font=dict(family="Inter, Plus Jakarta Sans, sans-serif", color=COLORS["text_primary"], size=12),
    margin=dict(l=16, r=16, t=26, b=24),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12)),
)


def render_category_distribution_chart(
    counts: Mapping[str, int] | None,
    *,
    key: str = "chart_category_distribution",
) -> None:
    """Render document category distribution chart or an explicit empty state when 0 docs exist."""
    total = sum(int(v) for v in (counts or {}).values())
    if not counts or total <= 0:
        render_empty_state(
            title="No Category Distribution Data Yet",
            description=(
                "Category breakdown populates automatically once documents are classified or indexed in your account."
            ),
            icon="activity",
            badge="Awaiting Real Documents",
        )
        return

    labels = [cls for cls in CLASSIFICATION_OUTCOMES if cls in counts or counts.get(cls, 0) > 0]
    values = [int(counts.get(lbl, 0)) for lbl in labels]
    palette = ["#6366F1", "#8B5CF6", "#0EA5E9", "#10B981", "#F59E0B", "#94A3B8"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=palette[: len(labels)], line=dict(width=0)),
                text=values,
                textposition="auto",
                hovertemplate="%{x}: %{y} document(s)<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=270,
        xaxis=dict(title=None, showgrid=False),
        yaxis=dict(title="Documents", gridcolor=COLORS["border"], zeroline=True, zerolinecolor=COLORS["border"]),
    )
    with st.container(border=True):
        st.plotly_chart(
            fig,
            width="stretch",
            key=key,
            config={"displayModeBar": False},
            alt="Document category breakdown across uploaded and indexed files",
        )


def render_confidence_probability_chart(
    probabilities: Mapping[str, float] | None,
    *,
    key: str = "chart_confidence_probabilities",
) -> None:
    """Render horizontal category confidence/probability bar chart when backend scores are present."""
    if not probabilities:
        render_empty_state(
            title="No Classification Probabilities Available",
            description="Upload a document or run raw text classification to inspect class probability scores.",
            icon="file-check",
            badge="No Result Loaded",
        )
        return

    sorted_items = sorted(probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
    labels = [k for k, _ in sorted_items]
    vals = [round(float(v) * 100.0, 2) for _, v in sorted_items]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color="#6366F1"),
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
            hovertemplate="%{y}: %{x:.2f}% (uncalibrated baseline score)<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=245,
        xaxis=dict(title="Uncalibrated Baseline Score (%)", range=[0, 108], gridcolor=COLORS["border"]),
        yaxis=dict(autorange="reversed", showgrid=False),
    )
    with st.container(border=True):
        st.plotly_chart(
            fig,
            width="stretch",
            key=key,
            config={"displayModeBar": False},
            alt="Class probability breakdown across document categories",
        )


def render_pii_breakdown_chart(
    entity_counts: Mapping[str, int] | None,
    *,
    key: str = "chart_pii_breakdown",
) -> None:
    """Render interactive Plotly donut chart of detected PII entity categories."""
    total = sum(int(v) for v in (entity_counts or {}).values())
    if not entity_counts or total <= 0:
        render_empty_state(
            title="No PII Entity Counts Recorded",
            description="Entity category distribution appears after Stage 2 PII scanning completes.",
            icon="shield-check",
            badge="Zero Scans Executed",
        )
        return

    labels = list(entity_counts.keys())
    values = [int(entity_counts[k]) for k in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.60,
                marker=dict(colors=["#6366F1", "#8B5CF6", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444"]),
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(**_BASE_LAYOUT, height=265, showlegend=True)
    with st.container(border=True):
        st.plotly_chart(
            fig,
            width="stretch",
            key=key,
            config={"displayModeBar": False},
            alt="Detected PII entity distribution by category",
        )
