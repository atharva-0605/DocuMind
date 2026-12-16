"""Page F: Searchable Document Library connected to Stage 4 pgvector & PostgreSQL storage."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_confirmation_dialog,
    render_document_card,
    render_empty_state,
    render_error_box,
    render_key_value_grid,
    render_page_header,
    render_section_heading,
    render_upload_area,
    status_badge_html,
)
from frontend.config import CLASSIFICATION_OUTCOMES, PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import clean_html, escape_html, format_ist_timestamp
from frontend.utils.state import invalidate_dashboard_cache


def _refresh_library_docs() -> None:
    res = api_client().list_rag_documents(auth_token=require_token())
    if res.ok:
        st.session_state["library_docs"] = res.data.get("documents", [])
    elif res.status_code != 503:
        handle_api_error(res, title="Failed to Load Document Library")


def render_library_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render document upload, persistent collection, search, details, and deletion."""
    rag_diag = snapshot.services.get("rag")
    rag_ready = bool(rag_diag and rag_diag.reachable and rag_diag.payload.get("status") == "ready")
    rag_enabled = bool(rag_diag and rag_diag.payload.get("rag_enabled"))

    render_page_header(
        PAGE_MAP["library"],
        right_badge_label="Library Ready" if rag_ready else ("Search Disabled" if not rag_enabled else "Library Unavailable"),
        right_badge_tone="success" if rag_ready else "warning",
    )

    if not rag_ready:
        render_error_box(
            title="Document Library Currently Unavailable",
            message="Saving and searching documents requires an active backend and database connection.",
            tone="warning",
        )
    elif st.session_state.get("library_docs") is None:
        _refresh_library_docs()

    render_error_box(
        title="Your Document Privacy",
        message=(
            "Saved documents are private to your account and are not shared across users. "
            "Automatic privacy masking is applied before saving text for search, though automated masking cannot catch every detail. "
            "Original uploaded files are discarded once processing completes."
        ),
        tone="info",
        icon="info",
    )

    with st.expander("Protect & Save a New Document", expanded=False):
        up_file = render_upload_area(
            key="lib_upload_file",
            label="Upload a PDF or image to classify, mask personal details, and save to your library",
        )
        default_ovr = st.session_state.get("classification_manual_override")
        cat_opts = ["Auto-Detect Category", *CLASSIFICATION_OUTCOMES]
        cat_idx = cat_opts.index(default_ovr) if default_ovr in cat_opts else 0
        chosen_cat = st.selectbox(
            "Document Category (Optional)",
            options=cat_opts,
            index=cat_idx,
            key="lib_index_cat_select",
        )
        if st.button(
            "Protect & Save Document",
            key="lib_index_submit_btn",
            type="primary",
            width="stretch",
            disabled=(up_file is None or not rag_ready),
        ):
            up_err = validate_upload_limits([up_file])
            if up_err:
                render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
            else:
                cat_arg = None if chosen_cat.startswith("Auto-Detect") else chosen_cat
                with st.spinner("Protecting sensitive details and saving to your library..."):
                    r_idx = api_client().upload_rag_document(
                        auth_token=require_token(),
                        filename=up_file.name,
                        content=up_file.getvalue(),
                        mime_type=up_file.type or guess_upload_mime(up_file.name),
                        document_category=cat_arg,
                    )
                if r_idx.ok:
                    st.session_state["library_index_result"] = r_idx.data
                    _refresh_library_docs()
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_idx, title="Save to Library Failed")

    idx_res = st.session_state.get("library_index_result")
    if isinstance(idx_res, dict) and idx_res.get("document"):
        d_info = idx_res["document"]
        is_dup = bool(idx_res.get("is_duplicate"))
        doc_name = str(d_info.get("document_name") or "Document")
        doc_cat = str(d_info.get("document_category") or "Unknown")
        masked_cnt = int(idx_res.get("pii_entities_masked", 0))
        if is_dup:
            render_error_box(
                title="Already in Your Library",
                message=f"'{doc_name}' ({doc_cat}) matches an existing saved document, so your existing copy was kept.",
                tone="info",
                icon="info",
            )
        else:
            render_error_box(
                title="Document Protected & Saved",
                message=f"Saved '{doc_name}' under {doc_cat} with {masked_cnt} sensitive item(s) masked.",
                tone="success",
            )

    st.space("small")
    query_val = st.text_input(
        "Search Documents",
        placeholder="Ask or search by topic, name, or phrase...",
        key="lib_search_query",
    )
    c_cat, c_layout = st.columns([1.2, 0.8], gap="small")
    with c_cat:
        cat_filter = st.selectbox("Category Filter", options=["All Categories", *CLASSIFICATION_OUTCOMES], key="lib_cat_filter")
    with c_layout:
        seg_kwargs = {} if "library_view_mode" in st.session_state else {"default": "Grid"}
        layout_mode = (
            st.segmented_control(
                "View",
                options=["Grid", "Table"],
                key="library_view_mode",
                **seg_kwargs,
            )
            or "Grid"
        )

    act1, act2, act3 = st.columns([1.2, 1.0, 1.0])
    with act1:
        if st.button(
            "Search",
            key="lib_run_search_btn",
            type="primary",
            width="stretch",
            disabled=(not (query_val or "").strip() or not rag_ready),
        ):
            with st.spinner("Searching your saved documents..."):
                r_s = api_client().search_rag_documents(
                    auth_token=require_token(),
                    query=query_val.strip(),
                    top_k=5,
                    document_category=(None if cat_filter == "All Categories" else cat_filter),
                )
            if r_s.ok:
                st.session_state["library_search_results"] = r_s.data
                st.rerun()
            else:
                handle_api_error(r_s, title="Document Search Failed")
    with act2:
        if st.button(
            "Refresh Library",
            key="lib_refresh_btn",
            type="secondary",
            width="stretch",
            disabled=not rag_ready,
        ):
            _refresh_library_docs()
            st.rerun()
    with act3:
        if st.button("Clear Search Results", key="lib_clear_search_btn", type="secondary", width="stretch"):
            st.session_state["library_search_results"] = None
            st.rerun()

    search_res = st.session_state.get("library_search_results")
    if isinstance(search_res, dict):
        matches = search_res.get("matches") or []
        suff = bool(search_res.get("has_sufficient_evidence"))
        match_word = "match" if len(matches) == 1 else "matches"
        st.markdown(f"#### Search Results ({len(matches)} {match_word})")
        if matches and not suff:
            st.caption("Only partial or low-relevance matches were found in your saved documents.")
        if not matches:
            render_empty_state(
                title="No Matching Content Found",
                description="Try different keywords or clear the category filter.",
                icon="folder-search",
                badge="0 Matches",
            )
        else:
            for idx_m, m in enumerate(matches, start=1):
                page_txt = f"Page {m['page_number']}" if m.get("page_number") is not None else ""
                loc_html = f'<span style="color:var(--ds-text-muted);font-weight:500;">({escape_html(page_txt)})</span>' if page_txt else ""
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-card" style="margin-bottom:0.6rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.35rem;">
                            <div style="font-weight:700;font-size:0.9rem;">
                              #{idx_m} • {escape_html(str(m.get("document_name", "")))} {loc_html}
                            </div>
                          </div>
                          <div style="font-size:0.83rem;color:var(--ds-text-secondary);line-height:1.5;white-space:pre-wrap;">{escape_html(str(m.get("chunk_text", "")))}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    docs = st.session_state.get("library_docs") or []
    if cat_filter != "All Categories":
        docs = [d for d in docs if d.get("document_category") == cat_filter]

    col_main, col_detail = st.columns([1.35, 0.85], gap="large")
    sel_id = st.session_state.get("library_selected_doc_id")
    with col_main:
        render_section_heading(
            f"My Documents ({len(docs)})",
            icon="folder-search",
            badge=f"{layout_mode} View",
        )
        if not docs:
            render_empty_state(
                title="No Documents Saved Yet",
                description="Use Protect & Save a New Document above to store privacy-masked documents in your library.",
                icon="folder-search",
                badge="Empty Library",
            )
        elif layout_mode == "Table":
            rows = [
                {
                    "Document": d.get("document_name"),
                    "Category": d.get("document_category"),
                    "Added": format_ist_timestamp(d.get("created_at")),
                }
                for d in docs
            ]
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                alt="Saved documents in your library",
            )
        else:
            for d in docs:
                did = str(d.get("document_id", ""))
                render_document_card(
                    title=str(d.get("document_name", "Document")),
                    category=str(d.get("document_category", "Unknown")),
                    subtitle=f"Added {format_ist_timestamp(d.get('created_at'))}",
                    status_label="Saved to Library",
                    status_tone="success",
                    selected=(did == sel_id),
                )
                c_sel1, c_sel2 = st.columns([1.0, 1.0])
                with c_sel1:
                    if st.button("View Details", key=f"lib_inspect_{did}", type="secondary", width="stretch"):
                        r_det = api_client().get_rag_document(auth_token=require_token(), document_id=did)
                        if r_det.ok:
                            st.session_state["library_selected_doc_id"] = did
                            st.session_state["library_selected_doc_detail"] = r_det.data.get("document")
                            st.session_state["library_delete_confirm_id"] = None
                            st.rerun()
                        else:
                            handle_api_error(r_det, title="Could Not Load Document Details")
                with c_sel2:
                    if st.button("Delete Document", key=f"lib_ask_del_{did}", type="secondary", width="stretch"):
                        st.session_state["library_selected_doc_id"] = did
                        st.session_state["library_delete_confirm_id"] = did
                        st.rerun()
                st.space("small")

    with col_detail:
        render_section_heading("Document Details", icon="file-check")
        detail = st.session_state.get("library_selected_doc_detail")
        if isinstance(detail, dict) and sel_id:
            render_key_value_grid(
                title=str(detail.get("document_name", "Document")),
                data={
                    "Filename": detail.get("document_name", "Document"),
                    "Category": detail.get("document_category", "Unknown"),
                    "Added": format_ist_timestamp(detail.get("created_at")),
                },
                icon="file-text",
                badge="Saved to Library",
                badge_tone="success",
            )
        else:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static" style="margin-bottom:0.75rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                        <span style="font-weight:700;">No Document Selected</span>
                        {status_badge_html("Private Library", tone="primary")}
                      </div>
                      <p style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;margin:0;">
                        Select <strong>View Details</strong> on any document to view its category and added time, or delete it from your library.
                      </p>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        del_target = st.session_state.get("library_delete_confirm_id")
        if del_target:
            conf, canc = render_confirmation_dialog(
                title="Delete Saved Document?",
                description=(
                    "This permanently removes the saved document and its searchable excerpts from your library."
                ),
                confirm_label="Confirm Permanent Delete",
                key_prefix=f"lib_del_{del_target}",
            )
            if conf:
                r_del = api_client().delete_rag_document(
                    auth_token=require_token(), document_id=str(del_target)
                )
                st.session_state["library_delete_confirm_id"] = None
                if r_del.ok:
                    st.session_state["library_selected_doc_id"] = None
                    st.session_state["library_selected_doc_detail"] = None
                    st.session_state["library_search_results"] = None
                    # Clear any pending Chatbot Q&A preparation that may reference the deleted document
                    st.session_state["chat_pending_prep"] = None
                    _refresh_library_docs()
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_del, title="Deletion Failed")
            elif canc:
                st.session_state["library_delete_confirm_id"] = None
                st.rerun()
