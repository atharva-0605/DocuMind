"""Centralized Streamlit session-state initialization, auth helpers, and rerun guards."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.config import PAGE_MAP, resolve_api_prefix, resolve_backend_base_url

_DEFAULT_PREFERENCES: dict[str, Any] = {
    "default_masking_mode": "entity_replacement",
    "include_indian_pii": True,
    "detection_profile": "hybrid_document_aware",
    "always_require_human_approval": True,
}


def init_session_state() -> None:
    """Initialize bounded, non-fabricated session state keys once per Streamlit session."""
    defaults: dict[str, Any] = {
        "active_page": "dashboard",
        "sidebar_collapsed": False,
        "backend_base_url": resolve_backend_base_url(),
        "backend_api_prefix": resolve_api_prefix(),
        "backend_snapshot": None,
        "auth_preview_tab": "login",
        # Authenticated user session state (server-verified tokens; never serialized into URL/HTML)
        "auth_token": None,
        "auth_session_id": None,
        "auth_expires_at": None,
        "auth_user": None,
        "auth_notice": None,
        "dashboard_summary": None,
        # User preferences and workspace operation state (cleared on logout/expiry)
        "privacy_preferences": dict(_DEFAULT_PREFERENCES),
        "_last_synced_server_prefs": None,
        "classification_manual_override": None,
        "cls_single_result": None,
        "cls_batch_result": None,
        "privacy_text_draft": "",
        "privacy_upload_nonce": 0,
        "_privacy_clear_requested": False,
        "privacy_mask_mode": "entity_replacement",
        "pii_detect_result": None,
        "pii_mask_result": None,
        "pii_process_result": None,
        "pii_last_input_text": "",
        "privacy_mode_selector": "Text Privacy Protection",
        "redaction_upload_nonce": 0,
        "redaction_session": None,
        "redaction_page": 1,
        "redaction_draw_mode": True,
        "redaction_pending_draw": None,
        "_redaction_last_box_seq": None,
        "redaction_feedback": None,
        "redaction_generate_result": None,
        "redaction_download_bytes": None,
        "redaction_download_meta": None,
        "redaction_confirm_check": False,
        "analysis_workflow": None,
        "analysis_workflow_token": None,
        "analysis_review": None,
        "analysis_expired_msg": None,
        "library_view_mode": "Grid",
        "library_docs": None,
        "library_search_results": None,
        "library_index_result": None,
        "library_selected_doc_id": None,
        "library_selected_doc_detail": None,
        "library_delete_confirm_id": None,
        "chat_history": [],
        "chat_draft_prompt": "",
        "chat_prompt_textarea": "",
        "_chat_pending_template": None,
        "_chat_clear_prompt_requested": False,
        "chat_pending_prep": None,
        "chat_last_qa_result": None,
        "agent_workflow": None,
        "agent_review": None,
        "agent_expired_msg": None,
        "handled_approval_keys": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def is_authenticated() -> bool:
    """Return True only when a non-empty auth token and user record exist in session state."""
    tok = st.session_state.get("auth_token")
    usr = st.session_state.get("auth_user")
    return isinstance(tok, str) and bool(tok.strip()) and isinstance(usr, dict) and bool(usr.get("user_id"))


def get_auth_token() -> str:
    """Return authenticated Bearer token from session state or empty string."""
    tok = st.session_state.get("auth_token")
    return str(tok) if isinstance(tok, str) else ""


def invalidate_dashboard_cache() -> None:
    """Force Dashboard to re-query fresh PostgreSQL counts/history after a completed operation."""
    st.session_state["dashboard_summary"] = None


def sync_preferences_to_widgets(prefs: dict[str, Any]) -> None:
    """Apply saved account privacy preferences cleanly to workspace widget session defaults."""
    mode = str(prefs.get("default_masking_mode", "entity_replacement"))
    if mode in ("entity_replacement", "partial_masking", "complete_redaction"):
        st.session_state["privacy_mask_mode"] = mode
        st.session_state["analysis_mask_mode"] = mode
        st.session_state["agent_mask_mode"] = mode
    prof = str(prefs.get("detection_profile", "hybrid_document_aware"))
    if prof in ("hybrid_document_aware", "hybrid_default", "neural_fallback"):
        st.session_state["privacy_profile_select"] = prof
    st.session_state["privacy_indian_toggle"] = bool(prefs.get("include_indian_pii", True))


def apply_auth_session(payload: dict[str, Any]) -> None:
    """Store authenticated user session metadata returned by FastAPI /auth/login or /auth/register."""
    user = payload.get("user") if isinstance(payload.get("user"), dict) else {}
    st.session_state["auth_token"] = payload.get("access_token")
    st.session_state["auth_session_id"] = payload.get("session_id")
    st.session_state["auth_expires_at"] = payload.get("expires_at")
    st.session_state["auth_user"] = user
    st.session_state["auth_notice"] = None
    st.session_state["dashboard_summary"] = None

    user_prefs = user.get("preferences")
    if isinstance(user_prefs, dict):
        merged = dict(_DEFAULT_PREFERENCES)
        merged.update(user_prefs)
        st.session_state["privacy_preferences"] = merged
        st.session_state["_last_synced_server_prefs"] = dict(merged)
        sync_preferences_to_widgets(merged)


def clear_auth_state(*, notice: str | None = None) -> None:
    """Clear authenticated credentials and all user-scoped workspace buffers cleanly on logout/expiry."""
    st.session_state["auth_token"] = None
    st.session_state["auth_session_id"] = None
    st.session_state["auth_expires_at"] = None
    st.session_state["auth_user"] = None
    st.session_state["auth_notice"] = notice
    st.session_state["dashboard_summary"] = None
    st.session_state["privacy_preferences"] = dict(_DEFAULT_PREFERENCES)
    st.session_state["_last_synced_server_prefs"] = None
    st.session_state["classification_manual_override"] = None
    st.session_state["cls_single_result"] = None
    st.session_state["cls_batch_result"] = None
    st.session_state["privacy_text_draft"] = ""
    st.session_state["privacy_upload_nonce"] = int(st.session_state.get("privacy_upload_nonce", 0)) + 1
    st.session_state["_privacy_clear_requested"] = False
    st.session_state["pii_detect_result"] = None
    st.session_state["pii_mask_result"] = None
    st.session_state["pii_process_result"] = None
    st.session_state["pii_last_input_text"] = ""
    st.session_state["redaction_upload_nonce"] = int(st.session_state.get("redaction_upload_nonce", 0)) + 1
    st.session_state["redaction_session"] = None
    st.session_state["redaction_page"] = 1
    st.session_state["redaction_draw_mode"] = True
    st.session_state["redaction_pending_draw"] = None
    st.session_state["_redaction_last_box_seq"] = None
    st.session_state["redaction_feedback"] = None
    st.session_state["redaction_generate_result"] = None
    st.session_state["redaction_download_bytes"] = None
    st.session_state["redaction_download_meta"] = None
    st.session_state["redaction_confirm_check"] = False
    st.session_state["analysis_workflow"] = None
    st.session_state["analysis_workflow_token"] = None
    st.session_state["analysis_review"] = None
    st.session_state["analysis_expired_msg"] = None
    st.session_state["library_docs"] = None
    st.session_state["library_search_results"] = None
    st.session_state["library_index_result"] = None
    st.session_state["library_selected_doc_id"] = None
    st.session_state["library_selected_doc_detail"] = None
    st.session_state["library_delete_confirm_id"] = None
    st.session_state["chat_history"] = []
    st.session_state["chat_draft_prompt"] = ""
    st.session_state["_chat_clear_prompt_requested"] = True
    st.session_state["chat_pending_prep"] = None
    st.session_state["chat_last_qa_result"] = None
    st.session_state["agent_workflow"] = None
    st.session_state["agent_review"] = None
    st.session_state["agent_expired_msg"] = None
    st.session_state["handled_approval_keys"] = set()


def mark_approval_key_handled(key: str) -> None:
    """Record a single-use approval action key in session state to guard against rerun replays."""
    keys = st.session_state.get("handled_approval_keys")
    if not isinstance(keys, set):
        keys = set()
    keys.add(key)
    st.session_state["handled_approval_keys"] = keys


def is_approval_key_handled(key: str) -> bool:
    """Check whether an approval action key was already submitted."""
    keys = st.session_state.get("handled_approval_keys")
    return isinstance(keys, set) and key in keys


def set_active_page(page_key: str) -> None:
    """Switch active page only if registered in PAGE_MAP."""
    if page_key in PAGE_MAP:
        st.session_state["active_page"] = page_key


def get_active_page() -> str:
    """Return active registered page key."""
    cur = str(st.session_state.get("active_page", "dashboard"))
    return cur if cur in PAGE_MAP else "dashboard"
