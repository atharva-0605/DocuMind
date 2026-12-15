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
from frontend.utils.formatting import clean_html, escape_html, format_ist_timestamp
from frontend.utils.state import clear_auth_state, set_active_page

_OPERATION_LABELS: dict[str, str] = {
    "classification": "Document Classification",
    "classification_batch": "Batch Classification",
    "pii_detect": "Privacy Scan",
    "pii_masking": "Text Privacy Masking",
    "document_process": "Document Masking",
    "redaction_prepare": "PDF Redaction Prep",
    "redaction_generate": "Permanent PDF Redaction",
    "analysis": "Document Analysis",
    "rag_index": "Document Indexing",
    "rag_search": "Document Search",
    "rag_qa": "Document Q&A",
    "agent_workflow": "AI Agent Workflow",
}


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
    last_check_ist = format_ist_timestamp(snapshot.checked_at_utc, include_seconds=True)
    render_page_header(
        PAGE_MAP["dashboard"],
        right_badge_label=f"Service Status: {snapshot.overall_status}",
        right_badge_tone=status_tone,
    )

    render_hero_banner(
        eyebrow="DocuMind Workspace",
        title=f"Welcome back, {user_name}",
        description=(
            "Your indexed documents, activity history, and privacy settings stay private to your "
            "account, with your explicit approval required before any external AI step."
        ),
        eyebrow_icon="shield-check",
        right_badge=f"Last Check: {last_check_ist}",
    )

    with st.container(key="dash_kpi_row"):
        render_stat_cards(
            [
                {
                    "label": "Documents Indexed",
                    "value": str(total_docs),
                    "caption": f"{total_chunks} searchable sections stored" if total_docs > 0 else "No documents indexed yet",
                    "icon": "folder-search",
                    "tone": "primary",
                },
                {
                    "label": "Sensitive Items Masked",
                    "value": str(total_pii_masked),
                    "caption": f"Across {total_history} completed action(s)",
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
                    <span style="font-weight:700;">Account-Isolated Privacy Controls</span>
                    {status_badge_html("Approval Required", tone="success")}
                  </div>
                  <p style="font-size:0.85rem;color:var(--ds-text-secondary);line-height:1.55;margin-bottom:0.85rem;">
                    Uploaded documents, masked excerpts, and workflow checkpoints remain isolated inside your
                    signed-in workspace without storing credentials in the browser.
                  </p>
                  <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                    {status_badge_html("Account Isolation", tone="primary")}
                    {status_badge_html("Local Redaction", tone="secondary")}
                    {status_badge_html("Text Masking", tone="accent")}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        render_ai_processing_indicator(
            label="Workspace Ready for Document Processing" if snapshot.backend_online else "Document Service Offline",
            progress_percent=100 if snapshot.backend_online else 25,
        )

    st.space("small")
    st.markdown("#### Quick Workspace Actions")
    quick_actions = [
        ("classification", "Classify Document", "Sort PDFs or images into categories or flag uncertain items.", "file-check", "Open Classifier", "#6366F1", "rgba(99,102,241,0.14)"),
        ("privacy", "Protect Sensitive Info", "Mask personal text or permanently redact PDFs and images.", "shield-check", "Open Privacy Tool", "#0D9488", "rgba(16,185,129,0.14)"),
        ("chatbot", "Ask Document Q&A", "Ask questions about indexed files with source citations.", "message-square", "Open AI Chatbot", "#9333EA", "rgba(168,85,247,0.14)"),
        ("agent", "Launch AI Agent", "Run guided multi-step document workflows with approvals.", "workflow", "Open AI Agent", "#4F46E5", "rgba(79,70,229,0.14)"),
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
    st.markdown("#### Recent Document Activity")
    if not snapshot.backend_online:
        render_error_box(
            title="Document Service Temporarily Offline",
            message=(
                f"Could not connect to {snapshot.base_url} ({snapshot.error_message or 'offline'}). "
                "Start the backend service and click 'Refresh Status' in the sidebar."
            ),
            tone="warning",
            icon="alert-triangle",
        )

    if recent_history:
        hist_rows = []
        for ev in recent_history[:10]:
            dname = escape_html(str(ev.get("document_name") or "Document"))
            raw_op = str(ev.get("operation_type") or "operation")
            op_label = escape_html(_OPERATION_LABELS.get(raw_op, raw_op.replace("_", " ").title()))
            cat = escape_html(str(ev.get("document_category") or "Unknown"))
            st_lbl = escape_html(str(ev.get("processing_status") or "completed").replace("_", " ").title())
            ts_ist = escape_html(format_ist_timestamp(str(ev.get("created_at") or "")))
            hist_rows.append(
                clean_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;padding:0.65rem 0;border-bottom:1px solid #E2E8F0;gap:0.75rem;flex-wrap:wrap;">
                      <div style="display:flex;align-items:center;gap:0.65rem;min-width:0;">
                        <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);width:34px;height:34px;flex-shrink:0;">
                          {lucide_icon("file-text", size=16, color="#6366F1")}
                        </span>
                        <div style="min-width:0;">
                          <div style="font-size:0.86rem;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{dname}</div>
                          <div style="font-size:0.75rem;color:var(--ds-text-muted);">{op_label} • {cat} • {ts_ist}</div>
                        </div>
                      </div>
                      <div style="display:flex;align-items:center;gap:0.45rem;flex-shrink:0;">
                        {status_badge_html(cat, tone="neutral")}
                        {status_badge_html(st_lbl, tone="primary")}
                      </div>
                    </div>
                    """
                )
            )
        st.markdown(clean_html(f'<div class="ds-card" style="padding:0.65rem 1.15rem;">{"".join(hist_rows)}</div>'), unsafe_allow_html=True)
    elif recent_docs:
        doc_rows = []
        for doc in recent_docs[:10]:
            dname = escape_html(str(doc.get("document_name") or "Document"))
            cat = escape_html(str(doc.get("document_category") or "Unknown"))
            chunks = int(doc.get("chunk_count") or 0)
            doc_rows.append(
                clean_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;padding:0.65rem 0;border-bottom:1px solid #E2E8F0;gap:0.75rem;flex-wrap:wrap;">
                      <div style="display:flex;align-items:center;gap:0.65rem;min-width:0;">
                        <span class="ds-stat-icon" style="background:rgba(14,165,233,0.10);width:34px;height:34px;flex-shrink:0;">
                          {lucide_icon("folder-search", size=16, color="#0EA5E9")}
                        </span>
                        <div style="min-width:0;">
                          <div style="font-size:0.86rem;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{dname}</div>
                          <div style="font-size:0.75rem;color:var(--ds-text-muted);">{chunks} indexed section(s)</div>
                        </div>
                      </div>
                      {status_badge_html(cat, tone="accent")}
                    </div>
                    """
                )
            )
        st.markdown(clean_html(f'<div class="ds-card" style="padding:0.65rem 1.15rem;">{"".join(doc_rows)}</div>'), unsafe_allow_html=True)
    else:
        render_empty_state(
            title="No Recent Document Activity",
            description=(
                "Your account has 0 stored documents and 0 recorded actions. Real uploads, privacy scans, "
                "and Q&A queries executed under your login appear here automatically."
            ),
            icon="file-text",
            badge="0 Recorded Activities",
        )
