"""Page I: Settings, Authenticated Profile Management, Privacy Preferences & Password Rotation."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    lucide_icon,
    render_error_box,
    render_page_header,
    status_badge_html,
)
from frontend.config import APP_VERSION, MASKING_MODES, PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot, DocuSafeAPIClient
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    clear_auth_state,
    is_authenticated,
    set_active_page,
    sync_preferences_to_widgets,
)


def _humanize_service_status(svc_key: str, d: Any) -> tuple[str, str]:
    """Translate internal readiness diagnostics into readable status badges (Ready / Enabled / Unavailable)."""
    if not d or not d.reachable:
        return "Unavailable", "neutral"
    payload = getattr(d, "payload", None) or {}
    if svc_key in ("classification", "pii"):
        return ("Ready", "success") if (d.status_code == 200 and payload.get("ready", True)) else ("Unavailable", "warning")
    if svc_key == "genai":
        if payload.get("genai_enabled") and payload.get("api_key_configured"):
            return "Enabled", "success"
        return "Unavailable", "neutral"
    if svc_key == "rag":
        if payload.get("rag_enabled") and payload.get("vector_store_ready", True):
            return "Ready", "success"
        return "Unavailable", "neutral"
    if svc_key == "agents":
        if payload.get("agent_enabled"):
            return "Ready", "success"
        return "Unavailable", "neutral"
    return "Ready" if d.status_code == 200 else "Unavailable", "success" if d.status_code == 200 else "neutral"


def _api_client() -> DocuSafeAPIClient:
    return DocuSafeAPIClient(
        base_url=st.session_state.get("backend_base_url"),
        api_prefix=st.session_state.get("backend_api_prefix"),
        timeout_seconds=5.0,
    )


def render_settings_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render persistent user profile editor, password rotation, privacy preferences, and live diagnostics."""
    render_page_header(
        PAGE_MAP["settings"],
        right_badge_label=f"Build {APP_VERSION}",
        right_badge_tone="primary",
    )

    user = st.session_state.get("auth_user") or {}
    token = str(st.session_state.get("auth_token") or "")
    authed = is_authenticated()

    col_left, col_right = st.columns([1.0, 1.0], gap="large")

    if st.session_state.pop("settings_profile_saved_flash", False):
        render_error_box(
            title="Profile & Preferences Saved",
            message="Updated account profile and persisted preferences in PostgreSQL cleanly.",
            tone="success",
        )
        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    with col_left:
        st.markdown("#### Account Profile")
        profile_badge_html = (
            ""
            if authed
            else status_badge_html("Sign In Required", tone="warning")
        )
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card" style="margin-bottom:1rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;">
                    <div style="display:flex;align-items:center;gap:0.65rem;">
                      <span class="ds-stat-icon" style="background:rgba(99,102,241,0.12);width:42px;height:42px;">
                        {lucide_icon("user", size=20, color="#6366F1")}
                      </span>
                      <div>
                        <div style="font-weight:800;font-size:0.98rem;">{escape_html(str(user.get("full_name") or "User"))}</div>
                        <div style="font-size:0.78rem;color:var(--ds-text-secondary);">{escape_html(str(user.get("email") or ""))}</div>
                      </div>
                    </div>
                    {profile_badge_html}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown("#### Profile &amp; Privacy Preferences")
        prefs = st.session_state["privacy_preferences"]
        mode_opts = [m[0] for m in MASKING_MODES]
        mode_labels = {m[0]: m[1] for m in MASKING_MODES}
        cur_mode = prefs.get("default_masking_mode", "entity_replacement")
        mode_idx = mode_opts.index(cur_mode) if cur_mode in mode_opts else 0

        with st.form("settings_profile_prefs_form"):
            edit_name = st.text_input(
                "Full Name",
                value=str(user.get("full_name") or ""),
                max_chars=120,
            )
            mode_val = st.selectbox(
                "Preferred Masking Mode",
                options=mode_opts,
                index=mode_idx,
                format_func=lambda k: mode_labels.get(k, k),
            )
            indian_val = st.checkbox(
                "Enable Indian ID & Payment Rules (Aadhaar, PAN, UPI ID)",
                value=bool(prefs.get("include_indian_pii", True)),
            )
            hitl_val = st.checkbox(
                "Always Require Human Approval Before External AI Calls",
                value=True,
                disabled=True,
                help="Mandatory privacy safety policy enforced on the server before sending any content to external AI.",
            )
            if st.form_submit_button("Save Profile & Preferences", type="primary", width="stretch"):
                clean_name = " ".join(edit_name.split())
                new_prefs = {
                    "default_masking_mode": mode_val,
                    "detection_profile": "hybrid_document_aware",
                    "include_indian_pii": indian_val,
                    "always_require_human_approval": hitl_val,
                }
                if len(clean_name) < 2:
                    render_error_box(
                        title="Validation Error",
                        message="Full name must be at least 2 characters.",
                        tone="error",
                    )
                else:
                    with st.spinner("Saving profile and preferences to PostgreSQL..."):
                        res = _api_client().update_me(
                            auth_token=token,
                            full_name=clean_name,
                            preferences=new_prefs,
                        )
                    if res.ok:
                        st.session_state["auth_user"] = res.data
                        saved_prefs = dict(res.data.get("preferences") or new_prefs)
                        st.session_state["privacy_preferences"] = saved_prefs
                        st.session_state["_last_synced_server_prefs"] = dict(saved_prefs)
                        sync_preferences_to_widgets(saved_prefs)
                        st.session_state["settings_profile_saved_flash"] = True
                        st.rerun()
                    elif res.status_code in (401, 403):
                        clear_auth_state(notice="Session expired or revoked. Please sign in again.")
                        set_active_page("auth")
                        st.rerun()
                    else:
                        render_error_box(
                            title="Update Failed",
                            message=res.error_message or "Could not save profile updates.",
                            tone="error",
                        )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Change Password")
        st.caption("Updating your password revokes all active sessions and signs you out.")
        with st.form("settings_change_password_form", clear_on_submit=True):
            cur_pw = st.text_input("Current Password", type="password", placeholder="Enter current password")
            new_pw1 = st.text_input("New Password", type="password", placeholder="Minimum 8 characters")
            new_pw2 = st.text_input("Confirm New Password", type="password", placeholder="Repeat new password")
            pw_submit = st.form_submit_button("Update Password & Sign Out", type="secondary", width="stretch")

        if pw_submit:
            if not cur_pw:
                render_error_box(title="Validation Error", message="Current password is required.", tone="error")
            elif len(new_pw1) < 8 or not new_pw1.strip():
                render_error_box(title="Validation Error", message="New password must be at least 8 non-space characters.", tone="error")
            elif new_pw1 != new_pw2:
                render_error_box(title="Validation Error", message="New password confirmation does not match.", tone="error")
            else:
                with st.spinner("Rotating Argon2id password and revoking sessions..."):
                    pw_res = _api_client().change_password(
                        auth_token=token,
                        current_password=cur_pw,
                        new_password=new_pw1,
                    )
                if pw_res.ok:
                    clear_auth_state(
                        notice="Password updated and all existing sessions revoked. Sign in with your new password."
                    )
                    set_active_page("auth")
                    st.rerun()
                elif pw_res.status_code == 401 and pw_res.error_code != "INVALID_CURRENT_PASSWORD":
                    clear_auth_state(notice="Session expired or revoked. Please sign in again.")
                    set_active_page("auth")
                    st.rerun()
                else:
                    render_error_box(
                        title="Password Change Failed",
                        message=pw_res.error_message or "Could not update password.",
                        tone="error",
                    )

    with col_right:
        st.markdown("#### Service Availability")
        for svc_key, svc_title in (
            ("classification", "Document Classification"),
            ("pii", "Privacy & Redaction"),
            ("genai", "Gemini Document Analysis"),
            ("rag", "Document Library & Search"),
            ("agents", "AI Agent Workflows"),
        ):
            d = snapshot.services.get(svc_key)
            status_text, tone = _humanize_service_status(svc_key, d)
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static" style="padding:0.75rem 1rem;margin-bottom:0.55rem;display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                      <span style="font-size:0.85rem;font-weight:600;">{escape_html(svc_title)}</span>
                      {status_badge_html(status_text, tone=tone, dot=True)}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
