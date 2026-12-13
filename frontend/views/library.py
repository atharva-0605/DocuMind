"""Page F: Searchable Document Library connected to Stage 4 pgvector & PostgreSQL storage."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components import (
    render_confirmation_dialog,
    render_document_card,
    render_empty_state,
    render_error_box,
    render_key_value_grid,
    render_page_header,
    render_quality_and_structural_advisories,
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
from frontend.utils.formatting import clean_html, escape_html, format_timestamp
from frontend.utils.state import invalidate_dashboard_cache


def _refresh_library_docs() -> None:
    res = api_client().list_rag_documents(auth_token=require_token())
    if res.ok:
        st.session_state["library_docs"] = res.data.get("documents", [])
    elif res.status_code != 503:
        handle_api_error(res, title="Failed to Load Document Library")


def render_library_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render document upload/indexing, persistent owner listing, semantic search, inspector, and deletion."""
    rag_diag = snapshot.services.get("rag")
    rag_ready = bool(rag_diag and rag_diag.reachable and rag_diag.payload.get("status") == "ready")
    rag_enabled = bool(rag_diag and rag_diag.payload.get("rag_enabled"))

    render_page_header(
        PAGE_MAP["library"],
        right_badge_label="pgvector Ready" if rag_ready else ("RAG_ENABLED=false" if not rag_enabled else "pgvector Degraded"),
        right_badge_tone="success" if rag_ready else "warning",
    )

    if not rag_ready:
        reason = (rag_diag.payload.get("reason") if rag_diag else None) or "Start FastAPI with RAG_ENABLED=true and PostgreSQL running."
        render_error_box(
            title="Stage 4 Document Indexing & Semantic Search Unavailable",
            message=str(reason),
            tone="warning",
        )
    elif st.session_state.get("library_docs") is None:
        _refresh_library_docs()

    render_error_box(
        title="Storage Privacy Disclosure",
        message=(
            "PostgreSQL retains PII-masked chunks, metadata, SHA-256 content hashes, and 384-D MiniLM embeddings "
            "scoped strictly to your authenticated user ID. Original unmasked uploaded binaries are discarded after extraction."
        ),
        tone="info",
        icon="info",
    )

    with st.expander("Upload & Index Document into PostgreSQL / pgvector", expanded=False):
        up_file = render_upload_area(
            key="lib_upload_file",
            label="Upload PDF/Image to extract, Stage 1 classify, Stage 2 mask PII, and index",
        )
        default_ovr = st.session_state.get("classification_manual_override")
        cat_opts = ["Auto-Detect (Stage 1 V2)", *CLASSIFICATION_OUTCOMES]
        cat_idx = cat_opts.index(default_ovr) if default_ovr in cat_opts else 0
        chosen_cat = st.selectbox(
            "Optional Document Category Override",
            options=cat_opts,
            index=cat_idx,
            key="lib_index_cat_select",
        )
        if st.button(
            "Mask & Index Document",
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
                with st.spinner("Extracting, Stage 1 classifying, Stage 2 masking, and indexing 384-D vectors..."):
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
                    handle_api_error(r_idx, title="Document Indexing Failed")

    idx_res = st.session_state.get("library_index_result")
    if isinstance(idx_res, dict) and idx_res.get("document"):
        d_info = idx_res["document"]
        dup_txt = "Duplicate detected (reused existing owner hash)" if idx_res.get("is_duplicate") else "Newly indexed"
        render_error_box(
            title=f"Indexing Outcome: {dup_txt}",
            message=(
                f"Document ID: {d_info.get('document_id')} | Category: {d_info.get('document_category')} | "
                f"Chunks: {d_info.get('chunk_count')} | PII Masked: {idx_res.get('pii_entities_masked', 0)} | "
                f"Model: {idx_res.get('embedding_model', 'all-MiniLM-L6-v2')}"
            ),
            tone="success",
        )
        lib_cls = idx_res.get("classification") or {}
        render_quality_and_structural_advisories(
            ocr_quality_report=idx_res.get("ocr_quality_report"),
            extraction_quality_flags=idx_res.get("extraction_quality_flags"),
            structural_conflict_detected=bool(lib_cls.get("structural_conflict_detected")),
            conflicting_evidence=lib_cls.get("conflicting_evidence"),
            structural_advisory_note=lib_cls.get("structural_advisory_note"),
            structural_assessment=lib_cls.get("structural_assessment"),
            manual_review_recommended=bool(lib_cls.get("manual_review_recommended", False)),
            expander_title="Technical Quality & Indexing Classification Details",
        )

    st.space("small")
    query_val = st.text_input(
        "Semantic Search (384-D pgvector cosine)",
        placeholder="Search masked document chunks by semantic meaning...",
        key="lib_search_query",
    )
    c_cat, c_topk, c_layout = st.columns([1.2, 0.8, 1.0], gap="small")
    with c_cat:
        cat_filter = st.selectbox("Category Filter", options=["All Categories", *CLASSIFICATION_OUTCOMES], key="lib_cat_filter")
    with c_topk:
        top_k = st.number_input("Top-K", min_value=1, max_value=20, value=5, key="lib_search_topk")
    with c_layout:
        layout_mode = (
            st.segmented_control(
                "View",
                options=["Grid", "Table"],
                default="Grid",
                key="library_view_mode",
            )
            or "Grid"
        )

    act1, act2, act3 = st.columns([1.2, 1.0, 1.0])
    with act1:
        if st.button(
            "Run Semantic Search",
            key="lib_run_search_btn",
            type="primary",
            width="stretch",
            disabled=(not (query_val or "").strip() or not rag_ready),
        ):
            with st.spinner("Running local MiniLM embedding + exact pgvector search..."):
                r_s = api_client().search_rag_documents(
                    auth_token=require_token(),
                    query=query_val.strip(),
                    top_k=int(top_k),
                    document_category=(None if cat_filter == "All Categories" else cat_filter),
                )
            if r_s.ok:
                st.session_state["library_search_results"] = r_s.data
                st.rerun()
            else:
                handle_api_error(r_s, title="Semantic Search Failed")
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
        st.markdown(f"#### Semantic Search Results ({len(matches)} match(es))")
        st.caption(
            f"Sufficient evidence threshold met: {suff} | Similarity scores are uncalibrated cosine indicators."
        )
        if not matches:
            render_empty_state(
                title="No Matching Chunks Found",
                description="Try broadening your query or removing the category filter.",
                icon="folder-search",
                badge="0 Matches",
            )
        else:
            for idx_m, m in enumerate(matches, start=1):
                page_txt = f"Page {m['page_number']}" if m.get("page_number") is not None else "Page n/a"
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ds-card" style="margin-bottom:0.6rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.35rem;">
                            <div style="font-weight:700;font-size:0.9rem;">
                              #{idx_m} • {escape_html(str(m.get("document_name", "")))}
                              <span style="color:var(--ds-text-muted);font-weight:500;">({escape_html(page_txt)}, Chunk #{escape_html(str(m.get("chunk_index", 0)))})</span>
                            </div>
                            {status_badge_html(f"Score {float(m.get('similarity_score', 0.0)):.3f}", tone="primary")}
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
            f"Owned Indexed Collection ({len(docs)} doc(s))",
            icon="folder-search",
            badge=f"{layout_mode} View",
        )
        if not docs:
            render_empty_state(
                title="No Indexed Documents Found",
                description=(
                    "Your authenticated PostgreSQL library currently has 0 matching documents. "
                    "Upload a file above (with RAG_ENABLED=true) to persist masked chunks and 384-D vectors."
                ),
                icon="folder-search",
                badge="0 Documents",
            )
        elif layout_mode == "Table":
            rows = [
                {
                    "Document": d.get("document_name"),
                    "Category": d.get("document_category"),
                    "Chunks": d.get("chunk_count"),
                    "Created": format_timestamp(d.get("created_at")),
                }
                for d in docs
            ]
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                alt="Indexed documents in authenticated PostgreSQL library",
            )
        else:
            for d in docs:
                did = str(d.get("document_id", ""))
                render_document_card(
                    title=str(d.get("document_name", "Document")),
                    category=str(d.get("document_category", "Unknown")),
                    subtitle=f"{d.get('chunk_count', 0)} chunk(s) • Indexed {format_timestamp(d.get('created_at'))}",
                    status_label="Indexed in pgvector",
                    status_tone="success",
                    selected=(did == sel_id),
                )
                c_sel1, c_sel2 = st.columns([1.0, 1.0])
                with c_sel1:
                    if st.button("Inspect Details", key=f"lib_inspect_{did}", type="secondary", width="stretch"):
                        r_det = api_client().get_rag_document(auth_token=require_token(), document_id=did)
                        if r_det.ok:
                            st.session_state["library_selected_doc_id"] = did
                            st.session_state["library_selected_doc_detail"] = r_det.data.get("document")
                            st.session_state["library_delete_confirm_id"] = None
                            st.rerun()
                        else:
                            handle_api_error(r_det, title="Inspect Failed")
                with c_sel2:
                    if st.button("Delete Document", key=f"lib_ask_del_{did}", type="secondary", width="stretch"):
                        st.session_state["library_selected_doc_id"] = did
                        st.session_state["library_delete_confirm_id"] = did
                        st.rerun()
                st.space("small")

    with col_detail:
        render_section_heading("Document Inspector", icon="file-check")
        detail = st.session_state.get("library_selected_doc_detail")
        if isinstance(detail, dict) and sel_id:
            render_key_value_grid(
                title=str(detail.get("document_name", "Document")),
                data={
                    "Category": detail.get("document_category", "Unknown"),
                    "Chunks Stored": detail.get("chunk_count", 0),
                    "Indexed At": format_timestamp(detail.get("created_at")),
                },
                icon="file-text",
                badge="Owned Record",
                badge_tone="success",
            )
            with st.expander("Technical Identifiers & Integrity Hashes", expanded=False):
                st.caption(f"Document ID: `{detail.get('document_id', '')}`")
                st.caption(f"Content SHA-256: `{detail.get('content_hash', '')}`")
                st.caption("Vector Dimension: `384-D all-MiniLM-L6-v2`")
        else:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static" style="margin-bottom:0.75rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                        <span style="font-weight:700;">Document Inspector Ready</span>
                        {status_badge_html("Owner-Scoped", tone="primary")}
                      </div>
                      <p style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;margin:0;">
                        Select <strong>Inspect Details</strong> on any indexed record to review metadata, hashes, or trigger safe cascade deletion.
                      </p>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        del_target = st.session_state.get("library_delete_confirm_id")
        if del_target:
            conf, canc = render_confirmation_dialog(
                title=f"Confirm Permanent Cascade Delete ({del_target})",
                description=(
                    "Deleting removes the document metadata, all masked chunk rows, and 384-D vectors from PostgreSQL "
                    "and invalidates any pending Q&A preparations referencing it."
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
