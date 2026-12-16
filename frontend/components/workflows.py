"""Reusable upload, unified HITL approval, timeline, chat, and confirmation workflow components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st

from frontend.components.cards import (
    render_consolidated_notices,
    render_error_box,
    status_badge_html,
)
from frontend.components.icons import lucide_icon
from frontend.config import SUPPORTED_UPLOAD_EXTENSIONS
from frontend.utils.formatting import clean_html, escape_html, format_bytes


def render_upload_area(
    *,
    key: str,
    label: str = "Drop PDF or document scan here",
    help_text: str = "Supported formats: PDF, PNG, JPG, JPEG, TIFF (max 10 MiB enforced by FastAPI backend).",
    show_preview: bool = True,
) -> Any:
    """Render a consistent upload zone with format badges and non-AI file metadata preview."""
    st.markdown(
        clean_html(
            f"""
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
              <div style="display:flex;align-items:center;gap:0.45rem;font-weight:700;font-size:0.9rem;">
                {lucide_icon("upload", size=16, color="#6366F1")}
                <span>{escape_html(label)}</span>
              </div>
              <div style="display:flex;gap:0.3rem;flex-wrap:wrap;">
                {status_badge_html("PDF", tone="primary")}
                {status_badge_html("PNG / JPG", tone="secondary")}
                {status_badge_html("TIFF", tone="accent")}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        label,
        type=list(SUPPORTED_UPLOAD_EXTENSIONS),
        key=key,
        help=help_text,
        label_visibility="collapsed",
    )
    if uploaded is not None and show_preview:
        size_bytes = getattr(uploaded, "size", None)
        ext = (uploaded.name.rsplit(".", 1)[-1] if "." in uploaded.name else "file").upper()
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card" style="margin-top:0.55rem;padding:0.85rem 1rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div style="display:flex;align-items:center;gap:0.55rem;min-width:0;flex:1;">
                      {lucide_icon("file-text", size=17, color="#6366F1")}
                      <div style="min-width:0;flex:1;">
                        <div style="font-weight:700;font-size:0.88rem;overflow-wrap:anywhere;">{escape_html(uploaded.name)}</div>
                        <div style="font-size:0.76rem;color:var(--ds-text-secondary);">
                          Type: {escape_html(ext)} | Size: {escape_html(format_bytes(size_bytes))}
                        </div>
                      </div>
                    </div>
                    {status_badge_html("Ready for Backend Upload", tone="accent")}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        if ext in {"PNG", "JPG", "JPEG"}:
            with st.expander("Preview uploaded image", expanded=False):
                st.image(uploaded, width="stretch", alt=f"Uploaded document preview for {uploaded.name}")
    return uploaded


def render_workflow_timeline(steps: Sequence[Mapping[str, Any]]) -> None:
    """Render an accessible pipeline progress timeline with crisp status pills."""
    tone_styles = {
        "completed": ("#ECFDF5", "#047857", "check-circle"),
        "active": ("#EEF2FF", "#4F46E5", "activity"),
        "running": ("#EEF2FF", "#4F46E5", "activity"),
        "awaiting_approval": ("#FFFBEB", "#B45309", "shield-check"),
        "partial": ("#FFFBEB", "#B45309", "alert-triangle"),
        "skipped": ("#F1F5F9", "#64748B", "info"),
        "expired": ("#FEF2F2", "#B91C1C", "alert-triangle"),
        "cancelled": ("#F1F5F9", "#64748B", "x-circle"),
        "error": ("#FEF2F2", "#B91C1C", "x-circle"),
        "failed": ("#FEF2F2", "#B91C1C", "x-circle"),
        "pending": ("#F1F5F9", "#64748B", "clock"),
    }
    badge_tone_map = {
        "completed": "success",
        "active": "primary",
        "running": "primary",
        "awaiting_approval": "warning",
        "partial": "warning",
        "skipped": "neutral",
        "expired": "error",
        "cancelled": "neutral",
        "error": "error",
        "failed": "error",
        "pending": "neutral",
    }
    rows_html: list[str] = []
    for idx, step in enumerate(steps, start=1):
        st_name = str(step.get("status", "pending"))
        bg, fg, icon_name = tone_styles.get(st_name, tone_styles["pending"])
        b_tone = badge_tone_map.get(st_name, "neutral")
        rows_html.append(
            clean_html(
                f"""
                <div class="ds-timeline-step">
                  <span class="ds-timeline-index" style="background:{bg};color:{fg};">{idx}</span>
                  <div style="flex:1 1 170px;min-width:0;">
                    <div style="display:flex;align-items:center;gap:0.45rem;font-weight:700;font-size:0.88rem;">
                      {lucide_icon(icon_name, size=15, color=fg)}
                      <span>{escape_html(step.get("title", ""))}</span>
                    </div>
                    <div style="font-size:0.78rem;color:var(--ds-text-secondary);margin-top:0.15rem;overflow-wrap:anywhere;">
                      {escape_html(step.get("detail", ""))}
                    </div>
                  </div>
                  {status_badge_html(st_name.replace("_", " ").title(), tone=b_tone)}
                </div>
                """
            )
        )
    st.markdown(clean_html(f'<div class="ds-timeline">{"".join(rows_html)}</div>'), unsafe_allow_html=True)


def render_hitl_approval_panel(
    *,
    title: str,
    why_required: str,
    requested_operation: str,
    outbound_payload: str | None,
    payload_sha256: str | None = None,
    workflow_id: str | None = None,
    checkpoint_id: str | None = None,
    status_label: str = "Awaiting Approval",
    status_tone: str = "warning",
    privacy_warnings: Sequence[str] = (),
    security_badges: Sequence[tuple[str, str]] = (),
    show_operation_badge: bool = False,
    show_warnings_box: bool = False,
    show_security_details: bool = False,
    privacy_reminder: str | None = None,
    payload_heading: str = "Information to Be Shared with AI",
    readable_preview: str | None = None,
    request_details: Mapping[str, Any] | None = None,
    redactions_key: str | None = None,
    redactions_label: str = "Remove Additional Sensitive Words or Values (comma-separated, optional)",
    redactions_placeholder: str = "e.g. Acme Vendor LLC, INV-9921",
    apply_redactions_key: str | None = None,
    apply_redactions_label: str = "Apply Additional Redactions",
    approve_key: str,
    approve_label: str = "Approve & Continue",
    reject_key: str,
    reject_label: str = "Decline & Keep Local",
    cancel_key: str | None = None,
    cancel_label: str = "Cancel",
    extra_approve_disabled: bool = False,
) -> dict[str, Any]:
    """Unified, wide, fail-closed Human-in-the-Loop privacy authorization panel."""
    payload_text = str(outbound_payload or "")
    has_payload = bool(payload_text.strip())
    readable_text = str(readable_preview or "").strip()
    using_clean_preview = bool(has_payload and readable_text and readable_text != payload_text.strip())
    approve_disabled = (not has_payload) or extra_approve_disabled

    badges_html = "".join(status_badge_html(lbl, tone=tn) for lbl, tn in security_badges if lbl)
    op_badge_html = (
        status_badge_html(f"Operation: {requested_operation}", tone="primary")
        if show_operation_badge and requested_operation
        else ""
    )
    badges_row_html = (
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.4rem;">{op_badge_html}{badges_html}</div>'
        if (op_badge_html or badges_html)
        else ""
    )
    st.markdown(
        clean_html(
            f"""
            <div class="ds-hitl-banner">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.55rem;margin-bottom:0.55rem;">
                <div style="display:flex;align-items:center;gap:0.5rem;font-family:var(--ds-font-display);font-weight:800;font-size:1.0rem;color:var(--ds-text-primary);">
                  {lucide_icon("shield-check", size=19, color="#D97706")}
                  <span>{escape_html(title)}</span>
                </div>
                {status_badge_html(status_label, tone=status_tone)}
              </div>
              <p style="margin:0 0 {"0.65rem" if badges_row_html else "0.1rem"};font-size:0.86rem;color:var(--ds-text-secondary);line-height:1.5;">
                {escape_html(why_required)}
              </p>
              {badges_row_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if privacy_reminder:
        render_error_box(
            title="Privacy Reminder",
            message=privacy_reminder,
            tone="info",
            icon="shield-check",
        )

    if show_warnings_box and privacy_warnings:
        render_consolidated_notices(privacy_warnings, title="Privacy & Redaction Notices", tone="warning")

    st.markdown(
        f'<div style="font-size:0.84rem;font-weight:700;color:var(--ds-text-primary);margin-top:0.2rem;">'
        f"{escape_html(payload_heading)}"
        "</div>",
        unsafe_allow_html=True,
    )
    if has_payload:
        if using_clean_preview:
            st.caption("Readable preview of what will be reviewed before sharing with AI.")
            st.markdown(
                f'<div class="ds-hitl-payload-box">{escape_html(readable_text)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="ds-hitl-payload-box">{escape_html(payload_text)}</div>',
                unsafe_allow_html=True,
            )
    else:
        render_error_box(
            title="Information Not Available for Review",
            message=(
                "The privacy-checked text could not be loaded or this review session has expired. "
                "Approval stays disabled until a fresh review is prepared."
            ),
            tone="error",
        )

    redactions_val = ""
    apply_clicked = False
    if redactions_key and apply_redactions_key:
        r_col1, r_col2 = st.columns([3, 1.3], vertical_alignment="bottom")
        with r_col1:
            redactions_val = st.text_input(
                redactions_label,
                placeholder=redactions_placeholder,
                key=redactions_key,
            )
        with r_col2:
            apply_clicked = st.button(
                apply_redactions_label,
                key=apply_redactions_key,
                type="secondary",
                width="stretch",
                disabled=not has_payload,
            )

    has_request_details = bool(using_clean_preview or request_details or (show_security_details and (payload_sha256 or workflow_id or checkpoint_id)))
    if has_payload and has_request_details:
        with st.expander("Exact Request Details", expanded=False):
            st.caption(
                "Exact untruncated outbound request bound to your approval hash. "
                "Approving transmits this exact request verbatim."
            )
            if requested_operation:
                st.caption(f"Operation: `{requested_operation}`")
            if workflow_id:
                st.caption(f"Workflow Reference: `{workflow_id}`")
            if checkpoint_id:
                st.caption(f"Checkpoint Reference: `{checkpoint_id}`")
            if payload_sha256:
                st.caption(f"Payload Verification Digest (SHA-256): `{payload_sha256}`")
            if isinstance(request_details, Mapping):
                for dk, dv in request_details.items():
                    if dv not in (None, "", []):
                        st.caption(f"{str(dk)}: `{dv}`")
            st.markdown(
                f'<div class="ds-hitl-payload-box">{escape_html(payload_text)}</div>',
                unsafe_allow_html=True,
            )

    if cancel_key:
        c1, c2, c3 = st.columns([1.45, 1.2, 0.95])
    else:
        c1, c2 = st.columns([1.35, 1.15])
        c3 = None

    with c1:
        approved = st.button(
            approve_label,
            key=approve_key,
            type="primary",
            width="stretch",
            disabled=approve_disabled,
        )
    with c2:
        rejected = st.button(
            reject_label,
            key=reject_key,
            type="secondary",
            width="stretch",
        )
    cancelled = False
    if c3 is not None and cancel_key:
        with c3:
            cancelled = st.button(
                cancel_label,
                key=cancel_key,
                type="secondary",
                width="stretch",
            )

    return {
        "approved": approved,
        "rejected": rejected,
        "cancelled": cancelled,
        "apply_redactions": apply_clicked,
        "redactions_value": redactions_val,
    }


def render_approval_dialog(
    *,
    checkpoint_title: str,
    gate_type: str | None,
    payload_sha256: str | None,
    outbound_preview: str | None,
    privacy_warnings: Sequence[str] = (),
    key_prefix: str = "approval",
) -> None:
    """Backward-compatible wrapper around render_hitl_approval_panel for standby previews."""
    render_hitl_approval_panel(
        title=checkpoint_title,
        why_required="External Gemini/ADK transmission requires explicit human inspection of the exact sanitized payload.",
        requested_operation=gate_type or "Awaiting Backend Session",
        outbound_payload=outbound_preview,
        payload_sha256=payload_sha256,
        status_label=gate_type or "Standby",
        status_tone="warning" if gate_type else "neutral",
        privacy_warnings=privacy_warnings,
        approve_key=f"{key_prefix}_approve_btn",
        approve_label="Approve Payload",
        reject_key=f"{key_prefix}_reject_btn",
        reject_label="Reject Payload",
        extra_approve_disabled=True,
    )


def render_chat_message(
    *,
    role: str,
    content: str,
    citations: Sequence[Mapping[str, Any]] = (),
    idx: int = 0,
) -> None:
    """Render a modern light-theme user or assistant chat bubble with structured citation cards."""
    is_user = role == "user"
    cls = "ds-chat-user" if is_user else "ds-chat-assistant"
    avatar_icon = "user" if is_user else "bot"
    avatar_bg = "rgba(99,102,241,0.14)" if is_user else "rgba(14,165,233,0.14)"
    avatar_fg = "#4F46E5" if is_user else "#0284C7"
    badge = status_badge_html("You" if is_user else "DocuMind Assistant", tone="primary" if is_user else "accent")
    st.markdown(
        clean_html(
            f"""
            <div class="ds-chat-msg {cls}">
              <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.45rem;">
                <span class="ds-stat-icon" style="width:28px;height:28px;border-radius:8px;background:{avatar_bg};">
                  {lucide_icon(avatar_icon, size=15, color=avatar_fg)}
                </span>
                {badge}
              </div>
              <div style="color:var(--ds-text-primary);white-space:pre-wrap;">{escape_html(content)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    if not is_user and citations:
        with st.expander(f"Supporting Citations ({len(citations)})", expanded=False):
            for c_idx, cit in enumerate(citations, start=1):
                doc_name = str(cit.get("document_name") or "Unknown Document")
                page_txt = f"Page {cit['page_number']}" if cit.get("page_number") is not None else ""
                quote = str(cit.get("supporting_quote") or "")
                pills = "".join(
                    [
                        status_badge_html(f"Source {c_idx}", tone="accent"),
                        status_badge_html(page_txt, tone="neutral") if page_txt else "",
                    ]
                )
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-citation-card">
                          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.35rem;">
                            <div style="font-weight:700;font-size:0.86rem;color:var(--ds-text-primary);">
                              {escape_html(doc_name)}
                            </div>
                            <div style="display:flex;flex-wrap:wrap;gap:0.3rem;">{pills}</div>
                          </div>
                          <div style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;">
                            &ldquo;{escape_html(quote)}&rdquo;
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )


def render_confirmation_dialog(
    *,
    title: str,
    description: str,
    confirm_label: str = "Confirm Action",
    key_prefix: str = "confirm",
) -> tuple[bool, bool]:
    """Render an accessible two-step confirmation panel returning (confirmed, cancelled)."""
    render_error_box(title=title, message=description, tone="warning", icon="alert-triangle")
    c1, c2 = st.columns(2)
    with c1:
        confirmed = st.button(confirm_label, key=f"{key_prefix}_yes", type="primary", width="stretch")
    with c2:
        cancelled = st.button("Cancel", key=f"{key_prefix}_no", type="secondary", width="stretch")
    return confirmed, cancelled
