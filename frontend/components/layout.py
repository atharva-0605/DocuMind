"""Shared application shell: global styles, collapsible sidebar rail, functional themes, and headers."""

from __future__ import annotations

import streamlit as st

from frontend.components.cards import render_error_box, status_badge_html
from frontend.components.icons import brand_logo_svg, lucide_icon
from frontend.config import APP_NAME, APP_SIDEBAR_SUBTITLE, ASSETS_DIR, NAV_PAGES, PAGE_MAP, NavPage
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import api_client
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    clear_auth_state,
    get_active_page,
    is_authenticated,
    set_active_page,
)

_NAV_MATERIAL_ICONS: dict[str, str] = {
    "dashboard": "dashboard",
    "classification": "description",
    "privacy": "shield",
    "analysis": "auto_awesome",
    "library": "folder_open",
    "chatbot": "chat",
    "agent": "account_tree",
    "settings": "settings",
    "auth": "lock",
}

_AREA_THEME_VARS: dict[str, tuple[str, str]] = {
    "classification": ("--ds-grad-classification", "--ds-border-classification"),
    "privacy": ("--ds-grad-privacy", "--ds-border-privacy"),
    "analysis": ("--ds-grad-analysis", "--ds-border-analysis"),
    "library": ("--ds-grad-library", "--ds-border-library"),
    "chatbot": ("--ds-grad-chatbot", "--ds-border-chatbot"),
    "agent": ("--ds-grad-agent", "--ds-border-agent"),
    "settings": ("--ds-grad-settings", "--ds-border-settings"),
}


def _read_css_file(filename: str) -> str:
    path = ASSETS_DIR / "styles" / filename
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def inject_global_styles() -> None:
    """Inject centralized pastel light-theme tokens, functional page gradients, and collapsible sidebar CSS."""
    tokens_css = _read_css_file("tokens.css")
    app_css = _read_css_file("app.css")

    active = get_active_page() if is_authenticated() else "auth"
    grad_var, border_var = _AREA_THEME_VARS.get(active, ("--ds-grad-surface", "--ds-border"))
    collapsed = bool(st.session_state.get("sidebar_collapsed", False))

    if collapsed:
        sidebar_css = """
        @media (min-width: 641px) {
          [data-testid="stSidebar"],
          [data-testid="stSidebar"][aria-expanded="true"] {
            width: 74px !important;
            min-width: 74px !important;
            max-width: 74px !important;
          }
          [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-left: 0.48rem !important;
            padding-right: 0.48rem !important;
          }
          [data-testid="stSidebar"] .stButton > button {
            justify-content: center !important;
            padding: 0.48rem 0.35rem !important;
          }
          [data-testid="stSidebar"] .stButton > button[kind="primary"]::after {
            display: none !important;
          }
        }
        """
    else:
        sidebar_css = """
        @media (min-width: 641px) {
          [data-testid="stSidebar"],
          [data-testid="stSidebar"][aria-expanded="true"] {
            width: 254px !important;
            min-width: 254px !important;
            max-width: 254px !important;
          }
        }
        """

    dynamic_css = f"""
    :root {{
      --ds-area-grad: var({grad_var});
      --ds-area-border: var({border_var});
    }}
    {sidebar_css}
    """
    st.markdown(f"<style>{tokens_css}\n{app_css}\n{dynamic_css}</style>", unsafe_allow_html=True)


def ensure_backend_snapshot(*, force_refresh: bool = False) -> BackendReadinessSnapshot:
    """Fetch live FastAPI readiness snapshot on first render or explicit refresh."""
    snapshot = st.session_state.get("backend_snapshot")
    if snapshot is None or force_refresh:
        snapshot = api_client().fetch_readiness_snapshot()
        st.session_state["backend_snapshot"] = snapshot
    return snapshot


def _user_initials(name: str | None, email: str | None) -> str:
    src = (name or "").strip() or (email or "U").split("@", 1)[0]
    parts = [p for p in src.replace(".", " ").replace("_", " ").split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return (src[:2] or "DM").upper()


def _nav_group_for_key(key: str) -> str:
    if key == "dashboard":
        return "Workspace"
    if key in {"classification", "privacy", "analysis", "library"}:
        return "Document Pipelines"
    if key in {"chatbot", "agent"}:
        return "Intelligence & Agents"
    return "Account"


def render_sidebar(snapshot: BackendReadinessSnapshot | None = None) -> str:
    """Render collapsible sidebar (254px expanded <-> 74px icon rail) with tooltips & user controls."""
    snapshot = snapshot or ensure_backend_snapshot(force_refresh=False)
    active_page = get_active_page()
    if active_page not in PAGE_MAP:
        active_page = "dashboard"
        set_active_page(active_page)

    collapsed = bool(st.session_state.get("sidebar_collapsed", False))
    authed = is_authenticated()
    user = st.session_state.get("auth_user") or {}
    user_name = user.get("full_name")
    user_email = user.get("email")

    if snapshot.backend_online:
        status_tone = "success"
        status_short = "API Online"
        ready_cnt = sum(1 for svc in snapshot.services.values() if svc.reachable)
        sub_txt = f"{ready_cnt}/{len(snapshot.services)} services active"
    else:
        status_tone = "error"
        status_short = "API Offline"
        sub_txt = "Start FastAPI on :8000"

    with st.sidebar:
        if not collapsed:
            c_brand, c_tog = st.columns([4.4, 1.0], vertical_alignment="center", gap="small")
            with c_brand:
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-sidebar-brand">
                          {brand_logo_svg(size=28)}
                          <div style="min-width:0;">
                            <div class="ds-sidebar-brand-title">{escape_html(APP_NAME)}</div>
                            <div class="ds-sidebar-brand-sub">{escape_html(APP_SIDEBAR_SUBTITLE)}</div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
            with c_tog:
                if st.button(
                    "",
                    icon=":material/left_panel_close:",
                    key="sidebar_toggle_btn",
                    help="Collapse sidebar",
                    type="secondary",
                    width="stretch",
                ):
                    st.session_state["sidebar_collapsed"] = True
                    st.rerun()

            visible_pages = [p for p in NAV_PAGES if not (authed and p.key == "auth")]
            last_group: str | None = None
            for page in visible_pages:
                group = _nav_group_for_key(page.key)
                if group != last_group:
                    st.markdown(f'<div class="ds-nav-section-label">{escape_html(group)}</div>', unsafe_allow_html=True)
                    last_group = group
                is_active = active_page == page.key
                btn_type = "primary" if is_active else "secondary"
                mat_icon = _NAV_MATERIAL_ICONS.get(page.key, "circle")
                if st.button(
                    page.title,
                    icon=f":material/{mat_icon}:",
                    key=f"nav_btn_{page.key}",
                    type=btn_type,
                    width="stretch",
                ):
                    set_active_page(page.key)
                    st.rerun()

            st.space("small")
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static" style="padding:0.68rem 0.82rem;margin-bottom:0.35rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                        <span style="font-size:0.75rem;font-weight:700;color:var(--ds-text-primary);">System Link</span>
                        {status_badge_html(status_short, tone=status_tone, dot=True)}
                      </div>
                      <div style="font-size:0.71rem;color:var(--ds-text-muted);margin-top:0.22rem;">
                        {escape_html(sub_txt)}
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "Refresh Status",
                icon=":material/refresh:",
                key="sidebar_refresh_backend",
                type="secondary",
                width="stretch",
            ):
                ensure_backend_snapshot(force_refresh=True)
                st.rerun()

            if authed:
                initials = _user_initials(user_name, user_email)
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-user-card">
                          <span class="ds-avatar-initials">{escape_html(initials)}</span>
                          <div style="min-width:0;flex:1;">
                            <div style="font-size:0.81rem;font-weight:700;color:var(--ds-text-primary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                              {escape_html(str(user_name or "Authenticated User"))}
                            </div>
                            <div style="font-size:0.70rem;color:var(--ds-text-muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                              {escape_html(str(user_email or "Active session"))}
                            </div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Sign Out",
                    icon=":material/logout:",
                    key="sidebar_logout_or_signin",
                    type="secondary",
                    width="stretch",
                ):
                    tok = str(st.session_state.get("auth_token") or "")
                    if tok:
                        api_client().logout(auth_token=tok)
                    clear_auth_state(notice="Signed out cleanly.")
                    set_active_page("auth")
                    st.rerun()
            else:
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-user-card">
                          <span class="ds-avatar-initials" style="background:#CBD5E1;color:#334155;box-shadow:none;">
                            {lucide_icon("lock", size=14, color="#334155")}
                          </span>
                          <div style="min-width:0;flex:1;">
                            <div style="font-size:0.79rem;font-weight:700;color:var(--ds-text-primary);">Not Signed In</div>
                            <div style="font-size:0.70rem;color:var(--ds-text-muted);">Sign in to unlock workspace</div>
                          </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                btn_footer_type = "secondary" if active_page == "auth" else "primary"
                if st.button(
                    "Sign In / Register",
                    icon=":material/login:",
                    key="sidebar_logout_or_signin",
                    type=btn_footer_type,
                    width="stretch",
                ):
                    set_active_page("auth")
                    st.rerun()

        else:
            # Compact Icon Rail (~74px) preserving all nav keys, tooltips, active highlighting, and controls
            st.markdown(
                clean_html(
                    f"""
                    <div title="DocuMind" style="display:flex;justify-content:center;padding:0.25rem 0 0.35rem;">
                      {brand_logo_svg(size=36)}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "",
                icon=":material/left_panel_open:",
                key="sidebar_toggle_btn",
                help="Expand sidebar",
                type="secondary",
                width="stretch",
            ):
                st.session_state["sidebar_collapsed"] = False
                st.rerun()

            visible_pages_c = [p for p in NAV_PAGES if not (authed and p.key == "auth")]
            last_group_c: str | None = None
            for page in visible_pages_c:
                group = _nav_group_for_key(page.key)
                if last_group_c is not None and group != last_group_c:
                    st.markdown(
                        '<hr style="margin:0.28rem 0.2rem;border:none;border-top:1px solid #D8DDF0;">',
                        unsafe_allow_html=True,
                    )
                last_group_c = group
                is_active = active_page == page.key
                btn_type = "primary" if is_active else "secondary"
                mat_icon = _NAV_MATERIAL_ICONS.get(page.key, "circle")
                if st.button(
                    "",
                    icon=f":material/{mat_icon}:",
                    key=f"nav_btn_{page.key}",
                    help=page.title,
                    type=btn_type,
                    width="stretch",
                ):
                    set_active_page(page.key)
                    st.rerun()

            st.markdown(
                '<hr style="margin:0.35rem 0.2rem;border:none;border-top:1px solid #D8DDF0;">',
                unsafe_allow_html=True,
            )
            dot_cls = "ds-dot-success" if status_tone == "success" else "ds-dot-error"
            st.markdown(
                clean_html(
                    f"""
                    <div title="{escape_html(f'{status_short} ({sub_txt})')}" style="display:flex;justify-content:center;padding:0.28rem 0;">
                      <span class="ds-dot {dot_cls}" style="width:10px;height:10px;"></span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "",
                icon=":material/refresh:",
                key="sidebar_refresh_backend",
                help=f"Refresh Status ({status_short})",
                type="secondary",
                width="stretch",
            ):
                ensure_backend_snapshot(force_refresh=True)
                st.rerun()

            if authed:
                initials = _user_initials(user_name, user_email)
                st.markdown(
                    clean_html(
                        f"""
                        <div title="{escape_html(str(user_name or 'Authenticated User'))}" style="display:flex;justify-content:center;padding:0.25rem 0;">
                          <span class="ds-avatar-initials" style="width:32px;height:32px;font-size:0.74rem;">{escape_html(initials)}</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                if st.button(
                    "",
                    icon=":material/logout:",
                    key="sidebar_logout_or_signin",
                    help=f"Sign Out ({user_name or 'User'})",
                    type="secondary",
                    width="stretch",
                ):
                    tok = str(st.session_state.get("auth_token") or "")
                    if tok:
                        api_client().logout(auth_token=tok)
                    clear_auth_state(notice="Signed out cleanly.")
                    set_active_page("auth")
                    st.rerun()
            else:
                btn_footer_type = "secondary" if active_page == "auth" else "primary"
                if st.button(
                    "",
                    icon=":material/login:",
                    key="sidebar_logout_or_signin",
                    help="Sign In / Register",
                    type=btn_footer_type,
                    width="stretch",
                ):
                    set_active_page("auth")
                    st.rerun()

    return get_active_page()


def render_page_header(
    page: NavPage,
    *,
    right_badge_label: str,
    right_badge_tone: str = "primary",
) -> None:
    """Render standardized page breadcrumb, heading, subtitle, and status indicator."""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-page-header">
              <div>
                <div class="ds-breadcrumb">
                  {lucide_icon(page.icon, size=13, color="#6366F1")}
                  <span>{escape_html(page.breadcrumb)}</span>
                </div>
                <h1 class="ds-page-title">{escape_html(page.title)}</h1>
                <p class="ds-page-subtitle">{escape_html(page.subtitle)}</p>
              </div>
              <div>
                {status_badge_html(right_badge_label, tone=right_badge_tone)}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_pending_integration_notice(
    *,
    feature_name: str,
    target_endpoints: list[str],
    phase_note: str = "Ready when FastAPI backend services are reachable.",
) -> None:
    """Clearly label service connection notices when endpoints are offline."""
    joined = ", ".join(target_endpoints)
    render_error_box(
        title=f"{feature_name} — Backend Connection Info",
        message=f"Target FastAPI endpoints: {joined}. {phase_note}",
        tone="info",
        icon="info",
    )
