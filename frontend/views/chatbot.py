"""Page G: Citation-Grounded AI Chatbot connected to Stage 4 privacy-gated RAG Q&A."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_ai_processing_indicator,
    render_chat_message,
    render_consolidated_notices,
    render_empty_state,
    render_error_box,
    render_hitl_approval_panel,
    render_page_header,
    render_section_heading,
)
from frontend.config import CLASSIFICATION_OUTCOMES, PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import api_client, handle_api_error, parse_redactions_list, require_token
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    invalidate_dashboard_cache,
    is_approval_key_handled,
    mark_approval_key_handled,
)

_SUGGESTED_PROMPTS: tuple[str, ...] = (
    "What is the total amount due and payment deadline on this invoice?",
    "Summarize the tuition fees paid and remaining balance across indexed receipts.",
    "Which technical skills and dates appear in the uploaded candidate resume?",
    "Are there conflicting payment figures across indexed documents?",
)


def render_chatbot_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render conversational RAG Q&A with /qa/prepare review, SHA-256 authorization, and verified citations."""
    rag_diag = snapshot.services.get("rag")
    rag_ready = bool(rag_diag and rag_diag.reachable and rag_diag.payload.get("status") == "ready")
    ge_diag = snapshot.services.get("genai")
    ge_enabled = bool(ge_diag and ge_diag.payload.get("genai_enabled"))

    render_page_header(
        PAGE_MAP["chatbot"],
        right_badge_label="RAG Q&A Ready" if rag_ready else "RAG_ENABLED=false",
        right_badge_tone="success" if rag_ready else "warning",
    )

    if rag_ready and st.session_state.get("library_docs") is None:
        r_docs = api_client().list_rag_documents(auth_token=require_token())
        if r_docs.ok:
            st.session_state["library_docs"] = r_docs.data.get("documents", [])

    if not rag_ready:
        render_error_box(
            title="Stage 4 Retrieval & Q&A Unavailable",
            message="Start FastAPI with RAG_ENABLED=true and PostgreSQL running to prepare and query indexed chunks.",
            tone="warning",
        )
    elif not ge_enabled:
        render_error_box(
            title="GENAI_ENABLED=false (Safe Retrieval-Only Mode)",
            message=(
                "You can prepare Q&A retrieval locally via /qa/prepare. Authorizing when evidence exists with GENAI_ENABLED=false "
                "returns an honest 'unavailable' response rather than fabricating an answer."
            ),
            tone="info",
            icon="info",
        )

    owned_docs = st.session_state.get("library_docs") or []
    doc_choices: dict[str, str | None] = {"All Indexed Documents": None}
    for d in owned_docs:
        label = f"{d.get('document_name', 'doc')} ({str(d.get('document_id', ''))[:12]}…)"
        doc_choices[label] = str(d.get("document_id"))

    prep = st.session_state.get("chat_pending_prep")
    render_ai_processing_indicator(
        label="Awaiting Outbound Q&A Authorization" if prep else "Citation Verifier Ready",
        progress_percent=60 if prep else 100 if st.session_state.get("chat_last_qa_result") else 0,
    )

    with st.expander("Scope, Document Filter & Extra Literal Redactions", expanded=False):
        sc1, sc2, sc3 = st.columns([1.0, 1.25, 0.9], gap="medium")
        with sc1:
            cat_scope = st.selectbox(
                "Target Category Scope",
                options=["All Indexed Categories", *CLASSIFICATION_OUTCOMES],
                key="chat_cat_scope",
            )
        with sc2:
            sel_doc_label = st.selectbox(
                "Filter to Specific Indexed Document",
                options=list(doc_choices.keys()),
                key="chat_doc_select",
            )
        with sc3:
            top_k = st.slider("Top-K Evidence Chunks", min_value=1, max_value=10, value=5, key="chat_top_k")
        selected_doc_id = doc_choices[sel_doc_label]
        caller_red_str = st.text_input(
            "Extra Literal Redactions (comma-separated)",
            placeholder="Optional terms to scrub before Q&A prep",
            key="chat_caller_redactions",
        )

    if isinstance(prep, dict):
        st.space("small")
        prep_id = str(prep.get("preparation_id", ""))
        sha = str(prep.get("payload_sha256", ""))
        suff = bool(prep.get("has_sufficient_evidence"))
        payload_text = str(prep.get("proposed_outbound_payload") or "")
        qa_key = f"qa:{prep_id}:{sha}"
        handled = is_approval_key_handled(qa_key)
        exp_sec = round(float(prep.get("expires_in_seconds", 0.0)))

        gate_act = render_hitl_approval_panel(
            title="Outbound RAG Q&A Privacy Gate",
            why_required=(
                "Inspect the sanitized question and retrieved masked chunks below before authorizing external Gemini synthesis."
            ),
            requested_operation="grounded_rag_qa",
            outbound_payload=payload_text,
            payload_sha256=sha,
            checkpoint_id=prep_id,
            status_label="Evidence Found" if suff else "Insufficient Evidence",
            status_tone="success" if suff else "warning",
            privacy_warnings=prep.get("privacy_warnings") or (),
            security_badges=[
                (f"Expires ~{exp_sec}s", "neutral"),
                ("Citation-Grounded", "primary"),
            ],
            approve_key="chat_qa_approve_btn",
            approve_label="Approve & Answer",
            reject_key="chat_qa_reject_btn",
            reject_label="Reject & Stay Local",
            cancel_key="chat_qa_cancel_btn",
            cancel_label="Cancel",
            extra_approve_disabled=(not sha or not suff or handled),
        )
        if gate_act["approved"]:
            mark_approval_key_handled(qa_key)
            with st.spinner("Verifying SHA-256 and generating citation-verified answer..."):
                r_auth = api_client().authorize_rag_qa(
                    auth_token=require_token(),
                    preparation_id=prep_id,
                    approved=True,
                    expected_payload_sha256=sha,
                )
            st.session_state["chat_pending_prep"] = None
            if r_auth.ok:
                d = r_auth.data
                st.session_state["chat_last_qa_result"] = d
                note = ""
                if d.get("rejected_citations_count"):
                    note = f"\n\n*(Verification notice: {d['rejected_citations_count']} ungrounded citation(s) were automatically rejected.)*"
                ans_st = str(d.get("answer_status", ""))
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": f"[{ans_st}] {d.get('answer', '')}{note}",
                        "citations": d.get("citations") or [],
                        "warnings": d.get("warnings") or [],
                        "local_evidence": (
                            str(prep.get("sanitized_context") or "")
                            if ans_st == "unavailable"
                            else ""
                        ),
                        "retrieval_statistics": (
                            dict(prep.get("retrieval_statistics") or {})
                            if ans_st == "unavailable"
                            else {}
                        ),
                    }
                )
                invalidate_dashboard_cache()
                st.rerun()
            else:
                handle_api_error(r_auth, title="RAG Authorization Failed")
        elif gate_act["rejected"]:
            mark_approval_key_handled(qa_key)
            r_rej = api_client().authorize_rag_qa(
                auth_token=require_token(),
                preparation_id=prep_id,
                approved=False,
                expected_payload_sha256=sha,
            )
            st.session_state["chat_pending_prep"] = None
            if r_rej.ok:
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": str(r_rej.data.get("answer") or "Transmission rejected; no external request sent."),
                        "citations": [],
                    }
                )
                st.rerun()
            else:
                handle_api_error(r_rej, title="Rejection Failed")
        elif gate_act["cancelled"]:
            api_client().cancel_rag_qa(auth_token=require_token(), preparation_id=prep_id)
            st.session_state["chat_pending_prep"] = None
            st.rerun()

    st.space("small")
    history = st.session_state.get("chat_history", [])
    render_section_heading("Session Conversation Workspace", icon="message-square", badge=f"{len(history)} turn(s)")

    if not history:
        st.caption("Quick question templates:")
        t_cols = st.columns(2)
        for idx, tmpl in enumerate(_SUGGESTED_PROMPTS):
            with t_cols[idx % 2]:
                if st.button(tmpl, key=f"chat_tmpl_{idx}", type="secondary", width="stretch", wrap=True):
                    st.session_state["chat_draft_prompt"] = tmpl
                    st.session_state["_chat_pending_template"] = tmpl
                    st.rerun()
        render_empty_state(
            title="Start a Privacy-Reviewed Document Question",
            description="Prepared queries retrieve owner-scoped masked chunks locally and require SHA-256 review before calling Gemini.",
            icon="message-square",
            badge="Citation-Grounded RAG",
        )
    else:
        for i, msg in enumerate(history):
            render_chat_message(
                role=msg["role"],
                content=msg["content"],
                citations=msg.get("citations", ()),
                idx=i,
            )
            if msg.get("local_evidence"):
                stats = msg.get("retrieval_statistics") or {}
                matched_n = stats.get("total_chunks_matched", 0)
                with st.expander(
                    f"Inspect Retrieved Local Evidence ({matched_n} masked chunk(s) preserved while Gemini was unavailable)",
                    expanded=True,
                ):
                    st.code(str(msg["local_evidence"]), language="text")
            if msg.get("warnings"):
                render_consolidated_notices(msg.get("warnings") or [], title="Answer Grounding Advisories", tone="warning")

    last_qa = st.session_state.get("chat_last_qa_result")
    if isinstance(last_qa, dict) and last_qa.get("answer_status"):
        st.caption(
            f"Latest Q&A Status: {last_qa.get('answer_status')} | "
            f"Auth: {last_qa.get('privacy_authorization_status')} | "
            f"Total time: {last_qa.get('total_processing_time_ms', 0)} ms"
        )

    st.space("small")
    # Update widget-bound prompt textarea cleanly BEFORE instantiating st.form / text_area
    if st.session_state.pop("_chat_clear_prompt_requested", False):
        st.session_state["chat_draft_prompt"] = ""
        st.session_state["chat_prompt_textarea"] = ""
    pending_tmpl = st.session_state.pop("_chat_pending_template", None)
    if pending_tmpl:
        st.session_state["chat_draft_prompt"] = pending_tmpl
        st.session_state["chat_prompt_textarea"] = pending_tmpl
    with st.form("chat_prompt_form", clear_on_submit=False):
        prompt_val = st.text_area(
            "Ask a question about your indexed documents",
            height=96,
            max_chars=2000,
            placeholder="Example: What is the total amount due and payment deadline on this invoice?",
            key="chat_prompt_textarea",
        )
        c_send, c_clr = st.columns([2.4, 1.0])
        with c_send:
            submitted = st.form_submit_button(
                "Prepare Privacy-Reviewed Question",
                type="primary",
                width="stretch",
                disabled=not rag_ready,
            )
        with c_clr:
            cleared = st.form_submit_button("Clear Thread", type="secondary", width="stretch")

    if cleared:
        pending_p = st.session_state.get("chat_pending_prep")
        if isinstance(pending_p, dict) and pending_p.get("preparation_id"):
            api_client().cancel_rag_qa(
                auth_token=require_token(),
                preparation_id=str(pending_p["preparation_id"]),
            )
        st.session_state["chat_history"] = []
        st.session_state["chat_draft_prompt"] = ""
        st.session_state["_chat_clear_prompt_requested"] = True
        st.session_state["chat_pending_prep"] = None
        st.session_state["chat_last_qa_result"] = None
        st.rerun()

    if submitted:
        cleaned = (prompt_val or "").strip()
        if not cleaned:
            render_error_box(title="Question Required", message="Enter a question before preparing a Q&A request.", tone="warning")
        else:
            target_cat = None if cat_scope == "All Indexed Categories" else cat_scope
            red_list = parse_redactions_list(caller_red_str)
            submit_sig = (cleaned, selected_doc_id, target_cat, int(top_k), tuple(red_list))
            active_prep = st.session_state.get("chat_pending_prep")
            if isinstance(active_prep, dict) and active_prep.get("_submit_sig") == submit_sig:
                render_error_box(
                    title="Pending Authorization Already Active",
                    message="Review and approve, reject, or cancel the active Outbound RAG Q&A Privacy Gate above instead of resubmitting.",
                    tone="info",
                )
            else:
                if isinstance(active_prep, dict) and active_prep.get("preparation_id"):
                    api_client().cancel_rag_qa(
                        auth_token=require_token(),
                        preparation_id=str(active_prep["preparation_id"]),
                    )
                    st.session_state["chat_pending_prep"] = None

                with st.spinner("Retrieving relevant masked chunks and preparing outbound payload SHA-256..."):
                    r_prep = api_client().prepare_rag_qa(
                        auth_token=require_token(),
                        question=cleaned,
                        top_k=int(top_k),
                        document_id=selected_doc_id,
                        document_category=target_cat,
                        caller_redactions=red_list,
                    )
                if r_prep.ok:
                    prep_data = r_prep.data
                    st.session_state["chat_history"].append({"role": "user", "content": cleaned})
                    st.session_state["chat_draft_prompt"] = ""
                    st.session_state["_chat_clear_prompt_requested"] = True
                    if not bool(prep_data.get("has_sufficient_evidence")):
                        # Immediate local handling: cancel preparation slot & avoid any external Gemini prompt
                        if prep_data.get("preparation_id"):
                            api_client().cancel_rag_qa(
                                auth_token=require_token(),
                                preparation_id=str(prep_data["preparation_id"]),
                            )
                        st.session_state["chat_pending_prep"] = None
                        ret_stats = prep_data.get("retrieval_statistics") or {}
                        local_msg = (
                            "Insufficient relevant evidence was found in the selected indexed documents "
                            f"(matched chunks: {ret_stats.get('total_chunks_matched', 0)}). "
                            "No external Gemini API call or privacy approval was requested."
                        )
                        st.session_state["chat_last_qa_result"] = {
                            "answer_status": "insufficient_evidence",
                            "privacy_authorization_status": "skipped_no_evidence",
                            "total_processing_time_ms": round(float(ret_stats.get("retrieval_time_ms", 0.0)), 2),
                            "citation_validation_disclaimer": (
                                "Local pgvector retrieval threshold was not met; no external model call occurred."
                            ),
                        }
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": f"[insufficient_evidence] {local_msg}",
                                "citations": [],
                                "warnings": prep_data.get("privacy_warnings") or [],
                            }
                        )
                    else:
                        prep_data["_submit_sig"] = submit_sig
                        st.session_state["chat_pending_prep"] = prep_data
                    st.rerun()
                else:
                    handle_api_error(r_prep, title="Q&A Preparation Failed")

        st.markdown(
            f'<div style="margin-top:0.5rem;">{status_badge_html("Insufficient Evidence & Untrusted Context Guard Active", tone="secondary")}</div>',
            unsafe_allow_html=True,
        )
