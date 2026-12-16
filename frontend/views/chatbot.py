"""Page G: Citation-Grounded AI Chatbot connected to Stage 4 privacy-gated RAG Q&A."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_ai_processing_indicator,
    render_chat_message,
    render_empty_state,
    render_error_box,
    render_hitl_approval_panel,
    render_page_header,
    render_section_heading,
)
from frontend.config import CLASSIFICATION_OUTCOMES, PAGE_MAP
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import api_client, handle_api_error, parse_redactions_list, require_token
from frontend.utils.state import (
    invalidate_dashboard_cache,
    is_approval_key_handled,
    mark_approval_key_handled,
)

_SUGGESTED_PROMPTS: tuple[str, ...] = (
    "What is the total amount due and payment deadline on this invoice?",
    "Summarize the fees paid and remaining balance across my saved receipts.",
    "Which technical skills and dates appear in the saved candidate resume?",
    "Are there conflicting payment figures across my saved documents?",
)


def _build_readable_rag_preview(prep: dict) -> str:
    """Format a clean human-readable Q&A preview without internal chunk IDs or operation tags."""
    question = str(prep.get("sanitized_question") or "").strip()
    if not question:
        raw_payload = str(prep.get("proposed_outbound_payload") or "")
        if "QUESTION:\n" in raw_payload and "\n\nRETRIEVED_CONTEXT:" in raw_payload:
            question = raw_payload.split("QUESTION:\n", 1)[1].split("\n\nRETRIEVED_CONTEXT:", 1)[0].strip()

    chunks = prep.get("retrieved_chunks") or []
    parts: list[str] = []
    if question:
        parts.append(f"Question:\n{question}")
    if chunks:
        excerpt_lines: list[str] = []
        for idx_c, ch in enumerate(chunks, start=1):
            if not isinstance(ch, dict):
                continue
            dname = str(ch.get("document_name") or "Saved Document").strip()
            pnum = ch.get("page_number")
            hdr = f"{idx_c}. {dname}" + (f" (Page {pnum})" if pnum is not None else "")
            body = str(ch.get("chunk_text") or "").strip()
            if body:
                excerpt_lines.append(f"{hdr}\n{body}")
        if excerpt_lines:
            parts.append("Relevant Document Content:\n" + "\n\n".join(excerpt_lines))
    return "\n\n".join(parts).strip()


def render_chatbot_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render conversational document Q&A with privacy review, mandatory approval, and verified citations."""
    rag_diag = snapshot.services.get("rag")
    rag_ready = bool(rag_diag and rag_diag.reachable and rag_diag.payload.get("status") == "ready")
    ge_diag = snapshot.services.get("genai")
    ge_enabled = bool(ge_diag and ge_diag.payload.get("genai_enabled"))

    render_page_header(
        PAGE_MAP["chatbot"],
        right_badge_label="Assistant Ready" if rag_ready else "Search Unavailable",
        right_badge_tone="success" if rag_ready else "warning",
    )

    if rag_ready and st.session_state.get("library_docs") is None:
        r_docs = api_client().list_rag_documents(auth_token=require_token())
        if r_docs.ok:
            st.session_state["library_docs"] = r_docs.data.get("documents", [])

    if not rag_ready:
        render_error_box(
            title="Document Search & Chat Currently Unavailable",
            message="Answering questions from your saved documents requires an active backend and database connection.",
            tone="warning",
        )
    elif not ge_enabled:
        render_error_box(
            title="AI Answer Generation Disabled",
            message=(
                "External AI responses are currently turned off. You can still search your saved documents locally, "
                "and any retrieved excerpts will remain visible without AI-generated answers."
            ),
            tone="info",
            icon="info",
        )

    owned_docs = st.session_state.get("library_docs") or []
    doc_choices: dict[str, str | None] = {"All Saved Documents": None}
    name_counts: dict[str, int] = {}
    for d in owned_docs:
        base_name = str(d.get("document_name") or "Document")
        name_counts[base_name] = name_counts.get(base_name, 0) + 1
        if name_counts[base_name] > 1:
            cat_lbl = str(d.get("document_category") or "Doc")
            label = f"{base_name} ({cat_lbl} #{name_counts[base_name]})"
        else:
            label = base_name
        doc_choices[label] = str(d.get("document_id"))

    prep = st.session_state.get("chat_pending_prep")
    render_ai_processing_indicator(
        label="Waiting for Your Approval" if prep else "Document Assistant Ready",
        progress_percent=60 if prep else 100 if st.session_state.get("chat_last_qa_result") else 0,
    )

    with st.expander("Filter Documents & Additional Redactions", expanded=False):
        sc1, sc2 = st.columns(2, gap="medium")
        with sc1:
            cat_scope = st.selectbox(
                "Document Category",
                options=["All Categories", *CLASSIFICATION_OUTCOMES],
                key="chat_cat_scope",
            )
        with sc2:
            sel_doc_label = st.selectbox(
                "Specific Document",
                options=list(doc_choices.keys()),
                key="chat_doc_select",
            )
        selected_doc_id = doc_choices[sel_doc_label]
        caller_red_str = st.text_input(
            "Additional Words or Values to Hide (comma-separated, optional)",
            placeholder="Optional terms to mask before AI review",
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

        gate_act = render_hitl_approval_panel(
            title="Review & Approve AI Response",
            why_required=(
                "Review your question and the privacy-masked document excerpts below before sending them to AI to generate an answer."
            ),
            requested_operation="grounded_rag_qa",
            outbound_payload=payload_text,
            readable_preview=_build_readable_rag_preview(prep),
            request_details={
                "Excerpts Selected": prep.get("retrieved_chunks_count"),
                "Preparation Reference": prep_id,
            },
            payload_sha256=sha,
            checkpoint_id=prep_id,
            status_label="Ready to Approve" if suff else "Insufficient Evidence",
            status_tone="success" if suff else "warning",
            privacy_warnings=prep.get("privacy_warnings") or (),
            security_badges=[],
            show_operation_badge=False,
            show_warnings_box=False,
            show_security_details=False,
            privacy_reminder=(
                "Automated privacy masking reduces personal details, but may not catch everything. "
                "Please verify the text below before approving."
            ),
            payload_heading="Information to Be Shared with AI",
            approve_key="chat_qa_approve_btn",
            approve_label="Approve & Answer",
            reject_key="chat_qa_reject_btn",
            reject_label="Decline & Keep Local",
            cancel_key="chat_qa_cancel_btn",
            cancel_label="Cancel",
            extra_approve_disabled=(not sha or not suff or handled),
        )
        if gate_act["approved"]:
            mark_approval_key_handled(qa_key)
            with st.spinner("Generating citation-verified answer..."):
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
                    note = f"\n\n*(Note: {d['rejected_citations_count']} unverified citation(s) were filtered out.)*"
                ans_st = str(d.get("answer_status", ""))
                raw_warnings = [str(w) for w in (d.get("warnings") or []) if w]
                conflict_notes = [
                    w.split("conflict_note:", 1)[1].strip()
                    for w in raw_warnings
                    if w.startswith("conflict_note:")
                ]
                conflict_notice = "; ".join(conflict_notes) if conflict_notes else (
                    "Conflicting details were found across your saved documents."
                    if ans_st == "conflicting_evidence"
                    else ""
                )
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": f"{d.get('answer', '')}{note}",
                        "citations": d.get("citations") or [],
                        "conflict_notice": conflict_notice,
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
                handle_api_error(r_auth, title="AI Answer Request Failed")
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
                        "content": str(r_rej.data.get("answer") or "Request declined; nothing was sent to external AI."),
                        "citations": [],
                    }
                )
                st.rerun()
            else:
                handle_api_error(r_rej, title="Decline Request Failed")
        elif gate_act["cancelled"]:
            api_client().cancel_rag_qa(auth_token=require_token(), preparation_id=prep_id)
            st.session_state["chat_pending_prep"] = None
            st.rerun()

    st.space("small")
    history = st.session_state.get("chat_history", [])
    render_section_heading("Conversation", icon="message-square", badge=f"{len(history)} message(s)")

    if not history:
        st.caption("Suggested questions:")
        t_cols = st.columns(2)
        for idx, tmpl in enumerate(_SUGGESTED_PROMPTS):
            with t_cols[idx % 2]:
                if st.button(tmpl, key=f"chat_tmpl_{idx}", type="secondary", width="stretch", wrap=True):
                    st.session_state["chat_draft_prompt"] = tmpl
                    st.session_state["_chat_pending_template"] = tmpl
                    st.rerun()
        render_empty_state(
            title="Ask a Question About Your Documents",
            description="DocuMind searches your saved privacy-masked documents and lets you review excerpts before sending to AI.",
            icon="message-square",
            badge="Citation-Backed Q&A",
        )
    else:
        for i, msg in enumerate(history):
            render_chat_message(
                role=msg["role"],
                content=msg["content"],
                citations=msg.get("citations", ()),
                idx=i,
            )
            if msg.get("conflict_notice"):
                render_error_box(
                    title="Conflicting Information Found",
                    message=str(msg["conflict_notice"]),
                    tone="warning",
                )
            if msg.get("local_evidence"):
                stats = msg.get("retrieval_statistics") or {}
                matched_n = stats.get("total_chunks_matched", 0)
                with st.expander(
                    f"Retrieved Document Excerpts ({matched_n} section(s) found while AI is unavailable)",
                    expanded=True,
                ):
                    st.code(str(msg["local_evidence"]), language="text")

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
            "Ask a question about your saved documents",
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
            render_error_box(title="Question Required", message="Please enter a question first.", tone="warning")
        else:
            target_cat = None if cat_scope == "All Categories" else cat_scope
            red_list = parse_redactions_list(caller_red_str)
            top_k = 5
            submit_sig = (cleaned, selected_doc_id, target_cat, top_k, tuple(red_list))
            active_prep = st.session_state.get("chat_pending_prep")
            if isinstance(active_prep, dict) and active_prep.get("_submit_sig") == submit_sig:
                render_error_box(
                    title="Approval Already Waiting",
                    message="Please approve, decline, or cancel the pending Review & Approve AI Response panel above.",
                    tone="info",
                )
            else:
                if isinstance(active_prep, dict) and active_prep.get("preparation_id"):
                    api_client().cancel_rag_qa(
                        auth_token=require_token(),
                        preparation_id=str(active_prep["preparation_id"]),
                    )
                    st.session_state["chat_pending_prep"] = None

                with st.spinner("Searching your saved documents and preparing privacy review..."):
                    r_prep = api_client().prepare_rag_qa(
                        auth_token=require_token(),
                        question=cleaned,
                        top_k=top_k,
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
                            "Not enough relevant information was found in your selected saved documents "
                            "to answer this question reliably. No information was sent to external AI."
                        )
                        st.session_state["chat_last_qa_result"] = {
                            "answer_status": "insufficient_evidence",
                            "privacy_authorization_status": "skipped_no_evidence",
                            "total_processing_time_ms": round(float(ret_stats.get("retrieval_time_ms", 0.0)), 2),
                        }
                        st.session_state["chat_history"].append(
                            {
                                "role": "assistant",
                                "content": local_msg,
                                "citations": [],
                            }
                        )
                    else:
                        prep_data["_submit_sig"] = submit_sig
                        st.session_state["chat_pending_prep"] = prep_data
                    st.rerun()
                else:
                    handle_api_error(r_prep, title="Could Not Prepare Question")
