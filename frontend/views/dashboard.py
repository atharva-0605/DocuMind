"""Page B: Authenticated Executive Overview Dashboard (live PostgreSQL stats & zero fabricated metrics)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.components import (
    lucide_icon,
    render_ai_processing_indicator,
    render_category_distribution_chart,
    render_empty_state,
    render_error_box,
    render_feature_card,
    render_hero_banner,
    render_page_header,
    render_stat_cards,
    status_badge_html,
)
from frontend.config import PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot, DocuSafeAPIClient
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import clear_auth_state, set_active_page


def _load_dashboard_summary() -> dict[str, Any] | None:
    token = str(st.session_state.get("auth_token") or "")
    if not token:
        return None
    client = DocuSafeAPIClient(
        base_url=st.session_state.get("backend_base_url"),
        api_prefix=st.session_state.get("backend_api_prefix"),
        timeout_seconds=5.0,
    )
    res = client.get_dashboard_summary(auth_token=token)
    if res.ok:
        st.session_state["dashboard_summary"] = res.data
        return res.data
    if res.status_code in (401, 403):
        clear_auth_state(notice="Your session expired or was revoked. Sign in again to view your workspace.")
        set_active_page("auth")
        st.rerun()
    return st.session_state.get("dashboard_summary")


def render_dashboard_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render personalized SaaS overview with real PostgreSQL counts and honest empty states."""
    user = st.session_state.get("auth_user") or {}
    user_name = str(user.get("full_name") or "User")
    summary = _load_dashboard_summary()

    total_docs = int(summary.get("total_documents", 0)) if summary else 0
    total_chunks = int(summary.get("total_chunks", 0)) if summary else 0
    total_history = int(summary.get("total_history_events", 0)) if summary else 0
    total_pii_masked = int(summary.get("total_pii_entities_masked", 0)) if summary else 0
    categories_list = list(summary.get("categories", [])) if summary else []
    recent_history = list(summary.get("recent_history", [])) if summary else []
    recent_docs = list(summary.get("recent_documents", [])) if summary else []

    cat_counts: dict[str, int] | None = (
        {str(c["category"]): int(c["document_count"]) for c in categories_list}
        if categories_list
        else None
    )

    status_tone = "success" if snapshot.overall_status == "Connected" else ("warning" if snapshot.backend_online else "neutral")
    render_page_header(
        PAGE_MAP["dashboard"],
        right_badge_label=f"Backend: {snapshot.overall_status}",
        right_badge_tone=status_tone,
    )

    render_hero_banner(
        eyebrow="DocuMind Workspace",
        title=f"Welcome back, {user_name}",
        description=(
            "Your indexed documents, activity history, and privacy preferences are isolated under your "
            "authenticated account with human approval checkpoints before any external AI request."
        ),
        eyebrow_icon="shield-check",
        right_badge=f"Last Check: {snapshot.checked_at_utc}",
    )

    with st.container(key="dash_kpi_row"):
        render_stat_cards(
            [
                {
                    "label": "Documents Indexed",
                    "value": str(total_docs),
                    "caption": f"{total_chunks} searchable chunks stored" if total_docs > 0 else "No documents indexed yet",
                    "icon": "folder-search",
                    "tone": "primary",
                },
                {
                    "label": "PII Entities Masked",
                    "value": str(total_pii_masked),
                    "caption": f"{total_history} operations across {len(categories_list)} classes",
                    "icon": "shield-check",
                    "tone": "secondary",
                },
                {
                    "label": "Document Categories",
                    "value": str(len(categories_list)),
                    "caption": f"{total_history} recorded workspace events",
                    "icon": "lock",
                    "tone": "accent",
                },
                {
                    "label": "Backend Connectivity",
                    "value": snapshot.overall_status,
                    "caption": snapshot.base_url,
                    "icon": "activity",
                    "tone": "success" if snapshot.backend_online else "warning",
                },
            ]
        )

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    col_chart, col_privacy = st.columns([1.15, 0.85], gap="large")
    with col_chart:
        st.markdown("#### Document Category Distribution")
        render_category_distribution_chart(cat_counts)

    with col_privacy:
        st.markdown("#### Privacy Protection Overview")
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
                    <span style="font-weight:700;">Owner-Isolated Privacy Controls</span>
                    {status_badge_html("Human-Gated", tone="success")}
                  </div>
                  <p style="font-size:0.85rem;color:var(--ds-text-secondary);line-height:1.55;margin-bottom:0.85rem;">
                    Every uploaded document, masked chunk, and workflow checkpoint is scoped exclusively to your
                    authenticated workspace with Argon2id sessions and zero browser credential leakage.
                  </p>
                  <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                    {status_badge_html("PostgreSQL Owner Isolation", tone="primary")}
                    {status_badge_html("No-Store Headers", tone="secondary")}
                    {status_badge_html("Text-Level Masking", tone="accent")}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        render_ai_processing_indicator(
            label="Authenticated Workspace Ready (Stages 1–5 Integrated)",
            progress_percent=100 if snapshot.backend_online else 25,
        )

    st.space("small")
    st.markdown("#### Quick Workspace Actions")
    quick_actions = [
        ("classification", "Classify Document", "Sort PDFs or scans into 5 categories or Unknown.", "file-check", "Open Classifier", "#6366F1", "rgba(99,102,241,0.14)"),
        ("privacy", "Mask Sensitive PII", "Scan and redact 9 entity types & regional IDs.", "shield-check", "Open Privacy Tool", "#0D9488", "rgba(16,185,129,0.14)"),
        ("chatbot", "Ask Cited Chatbot", "Query indexed documents with privacy review.", "message-square", "Open AI Chatbot", "#9333EA", "rgba(168,85,247,0.14)"),
        ("agent", "Launch AI Agent", "Run multi-step intelligent document workflows.", "workflow", "Open AI Agent", "#4F46E5", "rgba(79,70,229,0.14)"),
    ]
    with st.container(key="dash_qa_row"):
        qa_cols = st.columns(4, gap="medium")
        for col, (page_key, title, desc, icon, btn_lbl, fg_hex, bg_rgba) in zip(qa_cols, quick_actions):
            with col:
                with st.container(border=True, height="stretch", key=f"dash_qa_card_{page_key}"):
                    st.markdown(
                        clean_html(
                            f"""
                            <div class="ds-qa-header">
                              <span class="ds-stat-icon" style="background:{bg_rgba};">
                                {lucide_icon(icon, size=18, color=fg_hex)}
                              </span>
                              <h4 class="ds-qa-title">{escape_html(title)}</h4>
                            </div>
                            <p class="ds-qa-desc">{escape_html(desc)}</p>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                    st.space("stretch")
                    if st.button(btn_lbl, key=f"dash_qa_{page_key}", type="secondary", width="stretch", wrap=True):
                        set_active_page(page_key)
                        st.rerun()

    st.markdown("<div style='height:1.15rem;'></div>", unsafe_allow_html=True)
    col_act, col_srv = st.columns([1.0, 1.0], gap="large")

    with col_act:
        st.markdown("#### Recent Document Activity")
        if recent_history:
            hist_rows = []
            for ev in recent_history[:8]:
                dname = escape_html(str(ev.get("document_name") or "Document"))
                op = escape_html(str(ev.get("operation_type") or "operation"))
                cat = escape_html(str(ev.get("document_category") or "Unknown"))
                st_lbl = escape_html(str(ev.get("processing_status") or "completed"))
                ts = escape_html(str(ev.get("created_at") or "")[:19].replace("T", " "))
                hist_rows.append(
                    clean_html(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;padding:0.55rem 0;border-bottom:1px solid #E2E8F0;gap:0.5rem;">
                          <div>
                            <div style="font-size:0.84rem;font-weight:700;">{dname}</div>
                            <div style="font-size:0.72rem;color:var(--ds-text-muted);">{op} • {cat} • {ts}</div>
                          </div>
                          {status_badge_html(st_lbl, tone="primary")}
                        </div>
                        """
                    )
                )
            st.markdown(clean_html(f'<div class="ds-card" style="padding:0.65rem 1.05rem;">{"".join(hist_rows)}</div>'), unsafe_allow_html=True)
        elif recent_docs:
            doc_rows = []
            for doc in recent_docs[:8]:
                dname = escape_html(str(doc.get("document_name") or "Document"))
                cat = escape_html(str(doc.get("document_category") or "Unknown"))
                chunks = int(doc.get("chunk_count") or 0)
                doc_rows.append(
                    clean_html(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;padding:0.55rem 0;border-bottom:1px solid #E2E8F0;gap:0.5rem;">
                          <div>
                            <div style="font-size:0.84rem;font-weight:700;">{dname}</div>
                            <div style="font-size:0.72rem;color:var(--ds-text-muted);">{chunks} chunk(s)</div>
                          </div>
                          {status_badge_html(cat, tone="accent")}
                        </div>
                        """
                    )
                )
            st.markdown(clean_html(f'<div class="ds-card" style="padding:0.65rem 1.05rem;">{"".join(doc_rows)}</div>'), unsafe_allow_html=True)
        else:
            render_empty_state(
                title="No Recent Document Activity",
                description=(
                    "Your account has 0 stored documents and 0 history events. Real uploads, PII scans, "
                    "and RAG queries executed under your login appear here automatically."
                ),
                icon="file-text",
                badge="Real User Ledger (0 Items)",
            )

    with col_srv:
        st.markdown("#### AI Service Readiness (Live FastAPI Probe)")
        if not snapshot.backend_online:
            render_error_box(
                title="FastAPI Backend Not Reachable",
                message=(
                    f"Could not connect to {snapshot.base_url} ({snapshot.error_message or 'offline'}). "
                    "Start uvicorn locally on port 8000 and click 'Check Backend Status' in the sidebar."
                ),
                tone="info",
                icon="info",
            )
        rows_html: list[str] = []
        service_labels = {
            "health": ("API Server", "activity"),
            "classification": ("Stage 1 Classifier", "file-check"),
            "pii": ("Stage 2 DistilBERT PII", "shield-check"),
            "genai": ("Stage 3 Gemini Analysis", "sparkles"),
            "rag": ("Stage 4 pgvector RAG", "database"),
            "agents": ("Stage 5 LangGraph & ADK", "workflow"),
        }
        for key, (label, ic) in service_labels.items():
            diag = snapshot.services.get(key)
            if diag is None or not diag.reachable:
                badge = status_badge_html("Offline", tone="neutral", dot=True)
                detail = "Unreachable"
            elif diag.status_code == 200 and ("Ready" in diag.summary or "Running" in diag.summary or "Enabled" in diag.summary):
                badge = status_badge_html(diag.summary, tone="success", dot=True)
                detail = diag.path
            elif diag.status_code == 200:
                badge = status_badge_html(diag.summary, tone="primary", dot=True)
                detail = diag.path
            else:
                badge = status_badge_html(diag.summary, tone="warning", dot=True)
                detail = f"HTTP {diag.status_code}"

            rows_html.append(
                clean_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;padding:0.55rem 0;border-bottom:1px solid #E2E8F0;gap:0.5rem;">
                      <div style="display:flex;align-items:center;gap:0.5rem;">
                        {lucide_icon(ic, size=15, color="#6366F1")}
                        <div>
                          <div style="font-size:0.84rem;font-weight:600;">{escape_html(label)}</div>
                          <div style="font-size:0.72rem;color:var(--ds-text-muted);">{escape_html(detail)}</div>
                        </div>
                      </div>
                      {badge}
                    </div>
                    """
                )
            )
        st.markdown(clean_html(f'<div class="ds-card" style="padding:0.65rem 1.05rem;">{"".join(rows_html)}</div>'), unsafe_allow_html=True)
