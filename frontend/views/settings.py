"""Page I: Settings, Authenticated Profile Management, Privacy Preferences & Password Rotation."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    ensure_backend_snapshot,
    lucide_icon,
    render_error_box,
    render_page_header,
    status_badge_html,
)
from frontend.config import APP_NAME, APP_VERSION, MASKING_MODES, PAGE_MAP, is_trusted_backend_url
from frontend.services.api_client import BackendReadinessSnapshot, DocuSafeAPIClient
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    clear_auth_state,
    is_authenticated,
    set_active_page,
    sync_preferences_to_widgets,
)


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
        st.markdown("#### Authenticated Account Profile")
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
                    {status_badge_html("Verified Account" if authed else "Sign In Required", tone="success" if authed else "warning")}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown("#### Profile &amp; Privacy Preferences")
        prefs = st.session_state["privacy_preferences"]
        mode_opts = [m[0] for m in MASKING_MODES]
        cur_mode = prefs.get("default_masking_mode", "entity_replacement")
        mode_idx = mode_opts.index(cur_mode) if cur_mode in mode_opts else 0
        prof_opts = ["hybrid_document_aware", "hybrid_default", "neural_fallback"]
        cur_prof = prefs.get("detection_profile", "hybrid_document_aware")
        prof_idx = prof_opts.index(cur_prof) if cur_prof in prof_opts else 0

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
            )
            profile_val = st.selectbox(
                "Preferred Hybrid PII Profile",
                options=prof_opts,
                index=prof_idx,
            )
            indian_val = st.checkbox(
                "Enable Indian PII Rules (AADHAAR, PAN, UPI_ID)",
                value=bool(prefs.get("include_indian_pii", True)),
            )
            hitl_val = st.checkbox(
                "Always Require Human SHA-256 Approval Before External AI Calls",
                value=True,
                disabled=True,
                help="Mandatory safety policy enforced server-side across Stages 3–5.",
            )
            if st.form_submit_button("Save Profile & Preferences", type="primary", width="stretch"):
                clean_name = " ".join(edit_name.split())
                new_prefs = {
                    "default_masking_mode": mode_val,
                    "detection_profile": profile_val,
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
        st.markdown("#### Change Password (Revokes Active Sessions)")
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
        st.markdown("#### AI Service Availability")
        for svc_key, svc_title in (
            ("classification", "Stage 1 Classical ML Classifier"),
            ("pii", "Stage 2 DistilBERT + Hybrid PII"),
            ("genai", "Stage 3 GenAI Extraction & Summary"),
            ("rag", "Stage 4 PostgreSQL + pgvector RAG"),
            ("agents", "Stage 5 LangGraph + Google ADK"),
        ):
            d = snapshot.services.get(svc_key)
            summary = d.summary if d else "Unchecked"
            tone = "success" if (d and d.reachable and ("Ready" in summary or "Enabled" in summary)) else ("primary" if (d and d.reachable) else "neutral")
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static" style="padding:0.75rem 1rem;margin-bottom:0.55rem;display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                      <span style="font-size:0.85rem;font-weight:600;">{escape_html(svc_title)}</span>
                      {status_badge_html(summary, tone=tone, dot=True)}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        with st.expander("Advanced Diagnostics & Endpoint Configuration", expanded=False):
            m_info = snapshot.model_info or {}
            rag_p = (snapshot.services.get("rag").payload if snapshot.services.get("rag") else {}) or {}
            ge_p = (snapshot.services.get("genai").payload if snapshot.services.get("genai") else {}) or {}
            ag_p = (snapshot.services.get("agents").payload if snapshot.services.get("agents") else {}) or {}

            diag_rows = [
                ("Application", f"{APP_NAME} ({APP_VERSION})"),
                ("User Scope ID", str(user.get("user_id") or "-")),
                ("Backend Connectivity", f"{snapshot.overall_status} ({snapshot.base_url})"),
                ("Active Classifier", str(m_info.get("active_model_version", "v2 (offline/pending)"))),
                ("Embedding Model", str(rag_p.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2 (384-D)"))),
                ("Configured Gemini Model", str(ge_p.get("configured_model", ag_p.get("configured_gemini_model", "gemini-3.5-flash-lite")))),
                ("External Tracing", "Disabled" if ge_p.get("external_tracing_enabled") is False else "Disabled by default"),
                ("Production Approved", "false (Local Academic / Portfolio Build)"),
            ]
            rows_markup = "".join(
                clean_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;gap:0.65rem;padding:0.5rem 0;border-bottom:1px solid #E2E8F0;font-size:0.82rem;">
                      <span style="color:var(--ds-text-secondary);font-weight:600;">{escape_html(k)}</span>
                      <span style="font-weight:700;text-align:right;overflow-wrap:anywhere;">{escape_html(v)}</span>
                    </div>
                    """
                )
                for k, v in diag_rows
            )
            st.markdown(clean_html(f'<div style="margin-bottom:0.85rem;">{rows_markup}</div>'), unsafe_allow_html=True)

            new_url = st.text_input(
                "FastAPI Backend Base URL",
                value=st.session_state.get("backend_base_url", "http://127.0.0.1:8000"),
                key="settings_backend_url_input",
            )
            if st.button("Update URL & Probe Readiness", key="settings_probe_btn", type="primary", width="stretch"):
                cleaned = (new_url or "").strip().rstrip("/") or "http://127.0.0.1:8000"
                trusted, reason = is_trusted_backend_url(cleaned)
                if not trusted:
                    render_error_box(
                        title="Untrusted Backend Endpoint Rejected",
                        message=reason or "Backend endpoint override restricted to trusted local dev URLs.",
                        tone="error",
                    )
                else:
                    st.session_state["backend_base_url"] = cleaned
                    ensure_backend_snapshot(force_refresh=True)
                    st.rerun()
