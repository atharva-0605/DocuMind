"""DocuMind — Stage 6 Streamlit Frontend Entry Point with Enforced Authentication."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when launched via `streamlit run frontend/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from frontend.components import (
    ensure_backend_snapshot,
    inject_global_styles,
    render_error_box,
    render_sidebar,
)
from frontend.config import APP_FULL_TITLE, ASSETS_DIR, PAGE_MAP, is_embedded_backend_enabled
from frontend.services.api_client import DocuSafeAPIClient
from frontend.services.backend_launcher import (
    BackendLaunchStatus,
    ensure_embedded_backend_running,
    get_managed_backend_manager,
    sync_streamlit_secrets_to_env,
)
from frontend.utils.state import (
    clear_auth_state,
    get_active_page,
    init_session_state,
    is_authenticated,
    sync_preferences_to_widgets,
)
from frontend.views import (
    render_agent_view,
    render_analysis_view,
    render_auth_view,
    render_chatbot_view,
    render_classification_view,
    render_dashboard_view,
    render_library_view,
    render_privacy_view,
    render_settings_view,
)

_LOGO_PATH = ASSETS_DIR / "icons" / "logo.svg"

st.set_page_config(
    page_title=APP_FULL_TITLE,
    page_icon=str(_LOGO_PATH) if _LOGO_PATH.is_file() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_authenticated_session() -> None:
    """Verify stored auth token against FastAPI /auth/me; revoke/clear immediately if expired or invalid."""
    if not is_authenticated():
        return
    token = str(st.session_state.get("auth_token") or "")
    client = DocuSafeAPIClient(
        base_url=st.session_state.get("backend_base_url"),
        api_prefix=st.session_state.get("backend_api_prefix"),
        timeout_seconds=5.0,
    )
    res = client.get_me(auth_token=token)
    if res.ok:
        st.session_state["auth_user"] = res.data
        prefs = res.data.get("preferences")
        if isinstance(prefs, dict):
            cur_prefs = dict(st.session_state.get("privacy_preferences") or {})
            cur_prefs.update(prefs)
            cur_prefs["detection_profile"] = "hybrid_document_aware"
            st.session_state["privacy_preferences"] = cur_prefs
            if cur_prefs != st.session_state.get("_last_synced_server_prefs"):
                st.session_state["_last_synced_server_prefs"] = dict(cur_prefs)
                sync_preferences_to_widgets(cur_prefs)
    elif res.status_code in (401, 403):
        clear_auth_state(
            notice="Your authentication session expired or was revoked. Please sign in again."
        )


def main() -> None:
    """Initialize state, optionally start managed backend, validate auth session, and render view."""
    secrets_applied = sync_streamlit_secrets_to_env()
    init_session_state()
    inject_global_styles()

    launch_status: BackendLaunchStatus | None = None
    if is_embedded_backend_enabled():
        mgr = get_managed_backend_manager()
        if mgr.is_warm:
            launch_status = ensure_embedded_backend_running()
        else:
            with st.spinner("Starting DocuMind backend services..."):
                launch_status = ensure_embedded_backend_running()

    force_snapshot_refresh = bool(
        secrets_applied > 0 or (launch_status is not None and launch_status.just_started)
    )
    snapshot = ensure_backend_snapshot(force_refresh=force_snapshot_refresh)
    _sync_authenticated_session()
    render_sidebar(snapshot)

    if launch_status is not None and not launch_status.running:
        render_error_box(
            title="Managed Backend Startup Notice",
            message=launch_status.detail or "Managed FastAPI startup did not complete cleanly.",
            tone="warning",
            icon="alert-triangle",
        )
    elif launch_status is not None and launch_status.running and not launch_status.ready:
        render_error_box(
            title="Backend Partially Ready",
            message=(
                launch_status.detail
                or "FastAPI is online, but /api/v1/ready reported missing model artifacts or Tesseract OCR."
            ),
            tone="info",
            icon="info",
        )

    page_renderers = {
        "dashboard": render_dashboard_view,
        "classification": render_classification_view,
        "privacy": render_privacy_view,
        "analysis": render_analysis_view,
        "library": render_library_view,
        "chatbot": render_chatbot_view,
        "agent": render_agent_view,
        "settings": render_settings_view,
        "auth": render_auth_view,
    }
    active = get_active_page()

    if not is_authenticated():
        if active != "auth":
            target_title = PAGE_MAP[active].title if active in PAGE_MAP else "Workspace"
            render_error_box(
                title="Sign In Required",
                message=(
                    f"Sign in or create an account to access {target_title}. "
                    "Workspace views and document history are protected behind persistent authentication."
                ),
                tone="info",
                icon="lock",
            )
        render_auth_view(snapshot)
        return

    if active == "auth":
        set_active_page("dashboard")
        active = "dashboard"

    renderer = page_renderers.get(active, render_dashboard_view)
    renderer(snapshot)


if __name__ == "__main__":
    main()
