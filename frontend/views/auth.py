"""Page A: Split-screen Login & Registration workspace connected to FastAPI /api/v1/auth/*."""

from __future__ import annotations

import re

import streamlit as st

from frontend.components import (
    brand_logo_svg,
    lucide_icon,
    render_error_box,
    render_page_header,
    status_badge_html,
)
from frontend.config import APP_NAME, APP_TAGLINE, PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot, DocuSafeAPIClient
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    apply_auth_session,
    clear_auth_state,
    is_authenticated,
    set_active_page,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _api_client() -> DocuSafeAPIClient:
    return DocuSafeAPIClient(
        base_url=st.session_state.get("backend_base_url"),
        api_prefix=st.session_state.get("backend_api_prefix"),
        timeout_seconds=5.0,
    )


def render_auth_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render persistent PostgreSQL Sign In & Register interface without guest bypass."""
    authed = is_authenticated()
    badge_label = "Authenticated Session" if authed else (
        "Workspace Access" if snapshot.backend_online else "Backend Offline"
    )
    badge_tone = "success" if authed else ("primary" if snapshot.backend_online else "warning")
    render_page_header(
        PAGE_MAP["auth"],
        right_badge_label=badge_label,
        right_badge_tone=badge_tone,
    )

    notice = st.session_state.get("auth_notice")
    if isinstance(notice, str) and notice.strip():
        render_error_box(title="Authentication Notice", message=notice, tone="info", icon="info")
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    if authed:
        user = st.session_state.get("auth_user") or {}
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card" style="margin-bottom:1rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;">
                    <div>
                      <div style="font-weight:800;font-size:1.05rem;">Signed in as {escape_html(str(user.get("full_name", "")))}</div>
                      <div style="font-size:0.84rem;color:var(--ds-text-secondary);">{escape_html(str(user.get("email", "")))}</div>
                    </div>
                    {status_badge_html("Active Session", tone="success", dot=True)}
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Open Dashboard", key="auth_goto_dash", type="primary", width="stretch"):
                set_active_page("dashboard")
                st.rerun()
        with c2:
            if st.button("Sign Out", key="auth_view_signout", type="secondary", width="stretch"):
                token = str(st.session_state.get("auth_token") or "")
                if token:
                    _api_client().logout(auth_token=token)
                clear_auth_state(notice="Signed out cleanly.")
                st.rerun()
        return

    if not snapshot.backend_online:
        render_error_box(
            title="FastAPI Authentication Backend Unreachable",
            message=(
                f"Cannot reach FastAPI at {snapshot.base_url}. "
                "Start the backend server locally before signing in or creating an account."
            ),
            tone="warning",
            icon="alert-triangle",
        )
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.08, 1.0], gap="large")

    with left_col:
        st.markdown(
            clean_html(
                f"""
                <div class="ds-auth-brand-panel">
                  <div style="display:flex;align-items:center;gap:0.85rem;margin-bottom:1.35rem;">
                    <div style="background:rgba(255,255,255,0.95);padding:0.4rem;border-radius:14px;">
                      {brand_logo_svg(size=42)}
                    </div>
                    <div>
                      <div style="font-family:var(--ds-font-display);font-size:1.45rem;font-weight:800;line-height:1.1;">
                        {escape_html(APP_NAME)}
                      </div>
                      <div style="font-size:0.82rem;opacity:0.9;">{escape_html(APP_TAGLINE)}</div>
                    </div>
                  </div>
                  <h2 style="font-size:1.42rem;font-weight:800;margin:0 0 0.75rem;line-height:1.3;">
                    Privacy-First Document Intelligence Built for Human Control
                  </h2>
                  <p style="font-size:0.92rem;opacity:0.94;line-height:1.6;margin-bottom:1.25rem;">
                    Every workspace is backed by private account ownership, protected session controls,
                    and explicit human approval checkpoints before any external AI transmission.
                  </p>
                  <div style="display:grid;gap:0.7rem;font-size:0.86rem;">
                    <div style="display:flex;align-items:center;gap:0.55rem;">
                      {lucide_icon("file-check", size=17, color="#E0F2FE")}
                      <span>Private Owner-Isolated Document Workspace</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:0.55rem;">
                      {lucide_icon("shield-check", size=17, color="#E0F2FE")}
                      <span>Encrypted Credentials &amp; Protected Session Tokens</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:0.55rem;">
                      {lucide_icon("sparkles", size=17, color="#E0F2FE")}
                      <span>Local PII Redaction &amp; Citation-Grounded Q&amp;A</span>
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with right_col:
        with st.container(border=True):
            tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                st.markdown(
                    clean_html(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                          <div style="font-weight:700;font-size:1.05rem;">Welcome Back</div>
                          {status_badge_html("Secure Sign In", tone="primary")}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                with st.form("auth_login_form", clear_on_submit=False):
                    email = st.text_input(
                        "Email Address",
                        placeholder="Enter your email address",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                    )
                    submitted = st.form_submit_button(
                        "Sign In to Workspace", type="primary", width="stretch"
                    )

                if submitted:
                    errors: list[str] = []
                    clean_email = email.strip().lower()
                    if not _EMAIL_RE.match(clean_email):
                        errors.append("Enter a valid email address.")
                    if len(password) < 1:
                        errors.append("Enter your password.")
                    if errors:
                        render_error_box(title="Validation Failed", message=" ".join(errors), tone="error")
                    else:
                        with st.spinner("Verifying credentials..."):
                            res = _api_client().login(email=clean_email, password=password)
                        if res.ok:
                            apply_auth_session(res.data)
                            if str(st.session_state.get("active_page", "auth")) == "auth":
                                set_active_page("dashboard")
                            st.rerun()
                        else:
                            render_error_box(
                                title="Sign In Failed",
                                message=res.error_message or "Unable to sign in.",
                                tone="error",
                                icon="lock",
                            )

            with tab_register:
                st.markdown(
                    clean_html(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                          <div style="font-weight:700;font-size:1.05rem;">Create Your Account</div>
                          {status_badge_html("New Account", tone="accent")}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                with st.form("auth_register_form", clear_on_submit=False):
                    full_name = st.text_input("Full Name", placeholder="Enter your full name")
                    reg_email = st.text_input("Email Address", placeholder="Enter your email address")
                    pw1 = st.text_input(
                        "Create Password",
                        type="password",
                        placeholder="Create your password",
                    )
                    st.caption("Password requirements: minimum 8 non-space characters. Long passphrases are supported.")
                    pw2 = st.text_input(
                        "Confirm Password",
                        type="password",
                        placeholder="Confirm your password",
                    )
                    reg_submit = st.form_submit_button(
                        "Create Account", type="primary", width="stretch"
                    )

                if reg_submit:
                    reg_errors: list[str] = []
                    clean_name = " ".join(full_name.split())
                    clean_reg_email = reg_email.strip().lower()
                    if len(clean_name) < 2:
                        reg_errors.append("Enter your full name (at least 2 characters).")
                    if not _EMAIL_RE.match(clean_reg_email):
                        reg_errors.append("Enter a valid email address.")
                    if len(pw1) < 8 or not pw1.strip():
                        reg_errors.append("Password must be at least 8 non-space characters.")
                    if pw1 != pw2:
                        reg_errors.append("Password confirmation does not match.")
                    if reg_errors:
                        render_error_box(
                            title="Registration Validation Failed",
                            message=" ".join(reg_errors),
                            tone="error",
                        )
                    else:
                        with st.spinner("Creating encrypted PostgreSQL account..."):
                            res = _api_client().register(
                                full_name=clean_name,
                                email=clean_reg_email,
                                password=pw1,
                            )
                        if res.ok:
                            apply_auth_session(res.data)
                            set_active_page("dashboard")
                            st.rerun()
                        else:
                            render_error_box(
                                title="Registration Failed",
                                message=res.error_message or "Could not register account.",
                                tone="error",
                                icon="lock",
                            )
