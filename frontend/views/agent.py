"""Page H: LangGraph + Google ADK AI Agent Workspace connected to Stage 5 APIs."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    lucide_icon,
    render_ai_processing_indicator,
    render_chat_message,
    render_consolidated_notices,
    render_empty_state,
    render_entity_breakdown_pills,
    render_error_box,
    render_hitl_approval_panel,
    render_key_value_grid,
    render_page_header,
    render_section_heading,
    render_structured_extraction_panel,
    render_summary_showcase_card,
    render_upload_area,
    render_validation_results_panel,
    render_workflow_timeline,
    status_badge_html,
)
from frontend.config import (
    CLASSIFICATION_OUTCOMES,
    EXPLICIT_AGENT_WORKFLOWS,
    MASKING_MODES,
    PAGE_MAP,
    SUPPORTED_DOCUMENT_CLASSES,
    WORKFLOW_INTENTS,
)
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    parse_redactions_list,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import (
    invalidate_dashboard_cache,
    is_approval_key_handled,
    mark_approval_key_handled,
)


def _sync_agent_review_if_needed(wf: dict) -> None:
    """Fetch exact pending HITL review payload when Stage 5 workflow is awaiting approval."""
    wf_id = str(wf.get("workflow_id", ""))
    status = str(wf.get("status", ""))
    pend = wf.get("pending_approval")
    if status != "awaiting_approval" or not isinstance(pend, dict) or not wf_id:
        return
    rev = st.session_state.get("agent_review")
    if (
        isinstance(rev, dict)
        and rev.get("workflow_id") == wf_id
        and rev.get("gate_type") == pend.get("gate_type")
        and rev.get("payload_sha256") == pend.get("payload_sha256")
        and not wf.get("fresh_review_required")
    ):
        return
    r_rev = api_client().get_agent_workflow_review(auth_token=require_token(), workflow_id=wf_id)
    if r_rev.ok:
        st.session_state["agent_review"] = r_rev.data
    elif r_rev.status_code in (404, 410):
        st.session_state["agent_workflow"] = None
        st.session_state["agent_review"] = None
        st.session_state["agent_expired_msg"] = r_rev.error_message or "Workflow expired or interrupted; please restart."
    else:
        handle_api_error(r_rev, title="Failed to Load Agent Checkpoint Review")


_TASK_LABELS: dict[str, str] = {k: lbl for k, lbl, _ in WORKFLOW_INTENTS}
for _k, _lbl, _ in EXPLICIT_AGENT_WORKFLOWS:
    _TASK_LABELS[_k] = _lbl

_TOOL_ACTION_LABELS: dict[str, str] = {
    "adk_interpret_intent": "Interpreted request with AI",
    "classify_document": "Classified document category",
    "detect_pii": "Scanned for personal information",
    "mask_pii": "Masked sensitive information",
    "prepare_document_analysis": "Prepared privacy-checked text for review",
    "authorize_checkpoint_a": "Approved document analysis",
    "extract_and_validate": "Extracted information & verified consistency",
    "authorize_checkpoint_b": "Approved AI summary",
    "generate_summary": "Generated AI summary",
    "index_document": "Saved document to library",
    "search_documents": "Searched saved documents",
    "prepare_rag_qa": "Retrieved document excerpts for review",
    "authorize_rag_qa": "Approved & answered document question",
}

_AGENT_STATUS_LABELS: dict[str, str] = {
    "pending": "Starting",
    "running": "In Progress",
    "awaiting_approval": "Waiting for Your Approval",
    "clarification_required": "Clarification Needed",
    "completed": "Completed",
    "partial_success": "Completed Locally (Remaining AI Steps Stopped)",
    "rejected": "Declined by User",
    "cancelled": "Cancelled",
    "expired": "Session Expired",
    "failed": "Failed",
}


def _humanize_tool_actions(tools: list[str]) -> list[str]:
    return [_TOOL_ACTION_LABELS.get(t, str(t).replace("_", " ").title()) for t in tools]


def _humanize_error_text(raw: str) -> str:
    txt = str(raw or "").strip()
    low = txt.lower()
    if "quota" in low:
        return "AI service quota limit reached. Local results remain available; please retry later."
    if "rate limit" in low or "429" in low:
        return "AI service rate limit reached. Please wait briefly and try again."
    if "timeout" in low or "timed out" in low:
        return "The AI service took too long to respond. Any completed local checks were preserved."
    if "disabled" in low or "api key" in low or "genai" in low and "unavailable" in low:
        return "External AI service is currently disabled or unconfigured. Local checks remain available."
    return txt


def _build_agent_timeline(wf: dict | None) -> tuple[list[dict[str, str]], int, str]:
    """Derive human-readable task timeline and progress strictly from backend state."""
    if not wf:
        return (
            [
                {"title": "Understand Task", "detail": "Identifies the selected task or interprets your request.", "status": "pending"},
                {"title": "Classification & Privacy Protection", "detail": "Runs local category detection and PII masking first.", "status": "pending"},
                {"title": "Review & Approval Before AI", "detail": "Lets you inspect and approve text before external AI runs.", "status": "pending"},
                {"title": "Extract & Verify / Answer", "detail": "Produces structured results, validation checks, or citations.", "status": "pending"},
                {"title": "Review & Generate AI Summary", "detail": "Optional second approval when generating an executive summary.", "status": "pending"},
            ],
            0,
            "Ready — Choose a task or write instructions to begin",
        )

    status = str(wf.get("status", ""))
    tools = list(wf.get("executed_tools") or [])
    intent = str(wf.get("detected_intent") or "")
    intent_human = _TASK_LABELS.get(intent, intent.replace("_", " ").title() or "Pending")
    pend = wf.get("pending_approval")
    gate_name = str(pend.get("gate_type", "")) if isinstance(pend, dict) else ""

    # 1. Task understanding step
    if status == "awaiting_approval" and gate_name == "adk_intent_interpretation":
        intent_step_status = "awaiting_approval"
    elif status == "clarification_required":
        intent_step_status = "partial"
    elif intent:
        intent_step_status = "completed"
    elif status in ("cancelled", "expired", "failed"):
        intent_step_status = status
    else:
        intent_step_status = "running"

    # 2. Local preparation / tools step
    local_tools_done = any(
        t in tools
        for t in ("classify_document", "detect_pii", "mask_pii", "prepare_document_analysis", "index_document", "search_documents", "prepare_rag_qa")
    )
    if local_tools_done or wf.get("classification_result") or wf.get("pii_result"):
        local_step_status = "completed"
    elif status in ("cancelled", "expired", "failed"):
        local_step_status = "skipped" if status == "cancelled" else status
    elif status == "clarification_required" or gate_name == "adk_intent_interpretation":
        local_step_status = "pending" if gate_name == "adk_intent_interpretation" else "skipped"
    else:
        local_step_status = "running"

    # 3. Primary HITL approval checkpoint (Analysis / Category / Q&A)
    local_only_intent = intent in (
        "document_classification",
        "privacy_inspection_and_masking",
        "privacy_inspection",
        "privacy_masking",
        "document_indexing",
        "document_search",
    )
    if status == "awaiting_approval" and gate_name in ("stage3_checkpoint_a", "stage3_classification_confirmation", "stage4_rag_qa"):
        gate_a_status = "awaiting_approval"
    elif "authorize_checkpoint_a" in tools or "authorize_rag_qa" in tools or wf.get("extraction_result") is not None or wf.get("qa_result") is not None or gate_name == "stage3_checkpoint_b":
        gate_a_status = "completed"
    elif local_only_intent and status in ("completed", "partial_success"):
        gate_a_status = "skipped"
    elif status == "partial_success":
        gate_a_status = "partial"
    elif status in ("clarification_required", "cancelled", "rejected"):
        gate_a_status = "skipped"
    elif status in ("expired", "failed"):
        gate_a_status = status
    else:
        gate_a_status = "pending"

    # 4. Extraction & Validation / Q&A execution step
    has_primary_ai_out = wf.get("extraction_result") is not None or wf.get("validation_result") is not None or wf.get("qa_result") is not None
    if ("extract_and_validate" in tools or "authorize_rag_qa" in tools) and has_primary_ai_out:
        ext_res = wf.get("extraction_result") or {}
        if str(ext_res.get("extraction_status", "")).startswith("failed"):
            exec_step_status = "failed"
        else:
            exec_step_status = "completed"
    elif status == "failed":
        exec_step_status = "failed"
    elif local_only_intent and status == "completed":
        exec_step_status = "skipped"
    elif status in ("partial_success", "clarification_required", "rejected", "cancelled"):
        exec_step_status = "skipped"
    elif status == "expired":
        exec_step_status = "expired"
    else:
        exec_step_status = "pending"

    # 5 & 6. Checkpoint B + Summary generation tracking
    summary_flow_relevant = (
        gate_name == "stage3_checkpoint_b"
        or "authorize_checkpoint_b" in tools
        or "generate_summary" in tools
        or wf.get("summary_result") is not None
        or intent == "combined_document_analysis"
    )
    steps = [
        {"title": "Select & Confirm Task", "detail": f"Task: {intent_human}", "status": intent_step_status},
        {"title": "Classification & Privacy Protection", "detail": "Runs local document detection and sensitive-data masking.", "status": local_step_status},
        {
            "title": "Review & Approve Before AI",
            "detail": (
                "Waiting for your approval to share masked content."
                if gate_a_status == "awaiting_approval"
                else ("Not needed for local-only tasks." if gate_a_status == "skipped" else f"Status: {gate_a_status.replace('_', ' ').title()}")
            ),
            "status": gate_a_status,
        },
        {
            "title": "Extract Details & Check Consistency" if intent != "grounded_question_answering" else "Generate Grounded Answer",
            "detail": "Structured fields & validation" if intent != "grounded_question_answering" else "Citation-verified answer",
            "status": exec_step_status,
        },
    ]

    if summary_flow_relevant:
        sum_res = wf.get("summary_result")
        if status == "awaiting_approval" and gate_name == "stage3_checkpoint_b":
            cp_b_status = "awaiting_approval"
            gen_sum_status = "pending"
        elif "authorize_checkpoint_b" in tools:
            cp_b_status = "completed"
            if isinstance(sum_res, dict) and sum_res.get("ai_summary") is not None:
                gen_sum_status = "completed"
            elif "generate_summary" in tools:
                gen_sum_status = "completed"
            elif status == "failed" or (isinstance(sum_res, dict) and sum_res.get("summarization_status") in ("unavailable", "failed")):
                gen_sum_status = "failed"
            else:
                gen_sum_status = "partial"
        elif isinstance(sum_res, dict) and sum_res.get("ai_summary") is not None:
            cp_b_status = "completed"
            gen_sum_status = "completed"
        elif status in ("partial_success", "rejected", "cancelled", "clarification_required", "completed"):
            cp_b_status = "skipped"
            gen_sum_status = "skipped"
        elif status == "expired":
            cp_b_status = "expired"
            gen_sum_status = "expired"
        elif status == "failed":
            cp_b_status = "failed"
            gen_sum_status = "failed"
        else:
            cp_b_status = "pending"
            gen_sum_status = "pending"

        steps.append(
            {
                "title": "Review & Approve AI Summary",
                "detail": (
                    "Waiting for your approval before summarizing."
                    if cp_b_status == "awaiting_approval"
                    else f"Summary approval: {cp_b_status.replace('_', ' ').title()}"
                ),
                "status": cp_b_status,
            }
        )
        steps.append(
            {
                "title": "Generate AI Summary",
                "detail": (
                    "Summary generated successfully."
                    if gen_sum_status == "completed"
                    else (
                        "AI summary unavailable or failed."
                        if gen_sum_status == "failed"
                        else f"Summary step: {gen_sum_status.replace('_', ' ').title()}"
                    )
                ),
                "status": gen_sum_status,
            }
        )

    pct_map = {
        "pending": 10,
        "running": 35,
        "awaiting_approval": 75 if gate_name == "stage3_checkpoint_b" else 55,
        "clarification_required": 40,
        "completed": 100,
        "partial_success": 100,
        "rejected": 100,
        "cancelled": 100,
        "expired": 100,
        "failed": 100,
    }
    pct = pct_map.get(status, 40)
    lbl = _AGENT_STATUS_LABELS.get(status, status.replace("_", " ").title() or "In Progress")
    return steps, pct, lbl


def render_agent_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render AI Agent workspace with natural language or explicit preset tasks."""
    ag_diag = snapshot.services.get("agents")
    ag_payload = ag_diag.payload if ag_diag else {}
    ag_enabled = bool(ag_payload.get("agent_enabled"))
    adk_enabled = bool(ag_payload.get("adk_enabled"))
    rag_enabled = bool(ag_payload.get("rag_enabled"))

    render_page_header(
        PAGE_MAP["agent"],
        right_badge_label="Agent Ready" if ag_enabled else "Agent Unavailable",
        right_badge_tone="success" if ag_enabled else "warning",
    )

    if not ag_enabled:
        render_error_box(
            title="AI Agent Unavailable",
            message="The workflow orchestrator is currently turned off on the server.",
            tone="warning",
        )
    elif rag_enabled and st.session_state.get("library_docs") is None:
        r_docs = api_client().list_rag_documents(auth_token=require_token())
        if r_docs.ok:
            st.session_state["library_docs"] = r_docs.data.get("documents", [])

    if st.session_state.get("agent_expired_msg"):
        render_error_box(
            title="Workflow Closed or Expired",
            message=str(st.session_state["agent_expired_msg"]),
            tone="warning",
        )

    wf = st.session_state.get("agent_workflow")
    if isinstance(wf, dict):
        _sync_agent_review_if_needed(wf)
        wf = st.session_state.get("agent_workflow")

    if st.session_state.pop("_agent_switch_to_explicit", False):
        st.session_state["agent_route_mode"] = "Explicit Operation Selection"

    col_cfg, col_orch = st.columns([1.0, 1.1], gap="large")

    with col_cfg:
        st.markdown("#### Task Setup")
        route_mode = st.radio(
            "How would you like to choose a task?",
            options=["Natural Language Request", "Explicit Operation Selection"],
            key="agent_route_mode",
        )
        nl_request = ""
        explicit_intent = None
        if route_mode.startswith("Natural"):
            nl_request = st.text_area(
                "Describe what you want to do",
                height=95,
                max_chars=4000,
                placeholder="Example: Analyze this invoice, mask personal details, or answer a question from my saved documents...",
                key="agent_nl_input",
            )
        else:
            intent_keys = [w[0] for w in EXPLICIT_AGENT_WORKFLOWS]
            intent_labels = {w[0]: w[1] for w in EXPLICIT_AGENT_WORKFLOWS}
            intent_descs = {w[0]: w[2] for w in EXPLICIT_AGENT_WORKFLOWS}
            if st.session_state.get("agent_explicit_intent") not in intent_keys:
                st.session_state["agent_explicit_intent"] = intent_keys[0]
            explicit_intent = st.selectbox(
                "Choose a Task",
                options=intent_keys,
                format_func=lambda k: intent_labels[k],
                key="agent_explicit_intent",
            )
            st.caption(intent_descs[explicit_intent])

        uploaded = render_upload_area(
            key="agent_upload_file",
            label="Upload Document (Optional — PDF, PNG, JPG, or TIFF)",
        )
        raw_text_in = st.text_area(
            "Or Paste Document Text (Optional)",
            height=80,
            max_chars=100_000,
            placeholder="Paste text here if you are not uploading a file...",
            key="agent_raw_text_input",
        )
        query_in = st.text_input(
            "Question for Saved Documents (Optional)",
            placeholder="Enter a question when asking about documents in your library...",
            key="agent_query_input",
        )

        owned_docs = st.session_state.get("library_docs") or []
        doc_choices: dict[str, str | None] = {"None": None}
        name_counts: dict[str, int] = {}
        for d in owned_docs:
            base_name = str(d.get("document_name") or "Document")
            name_counts[base_name] = name_counts.get(base_name, 0) + 1
            lbl = f"{base_name} ({d.get('document_category', 'Doc')} #{name_counts[base_name]})" if name_counts[base_name] > 1 else base_name
            doc_choices[lbl] = str(d.get("document_id"))
        c1, c2 = st.columns(2)
        with c1:
            sel_doc_lbl = st.selectbox("Saved Document (Optional)", options=list(doc_choices.keys()), key="agent_doc_sel")
            sel_doc_id = doc_choices[sel_doc_lbl]
        with c2:
            default_ovr = st.session_state.get("classification_manual_override")
            ovr_opts = ["Auto-Detect", *CLASSIFICATION_OUTCOMES]
            ovr_idx = ovr_opts.index(default_ovr) if default_ovr in ovr_opts else 0
            manual_cat = st.selectbox("Category Override (Optional)", options=ovr_opts, index=ovr_idx, key="agent_manual_cat")

        c3, c4 = st.columns(2)
        mode_labels = {m[0]: m[1] for m in MASKING_MODES}
        with c3:
            mask_mode = st.selectbox(
                "Privacy Masking Style",
                options=[m[0] for m in MASKING_MODES],
                format_func=lambda v: mode_labels.get(v, str(v)),
                key="agent_mask_mode",
            )
        with c4:
            inc_sum = st.checkbox("Include AI Summary (Extra Approval)", value=False, key="agent_inc_summary")

        has_req = bool((nl_request or "").strip()) or explicit_intent is not None
        if st.button(
            "Run Task",
            key="agent_launch_btn",
            type="primary",
            width="stretch",
            wrap=True,
            disabled=(not has_req or not ag_enabled),
        ):
            up_err = validate_upload_limits([uploaded]) if uploaded is not None else None
            if up_err:
                render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
            else:
                st.session_state["agent_workflow"] = None
                st.session_state["agent_review"] = None
                st.session_state["agent_expired_msg"] = None
                eff_cat = None if manual_cat.startswith("Auto") else manual_cat
                with st.spinner("Starting workflow..."):
                    if uploaded is not None:
                        form_fields: dict[str, str] = {"masking_mode": mask_mode}
                        if (nl_request or "").strip():
                            form_fields["user_request"] = nl_request.strip()
                        if explicit_intent:
                            form_fields["explicit_intent"] = explicit_intent
                        if (query_in or "").strip():
                            form_fields["query"] = query_in.strip()
                        if sel_doc_id:
                            form_fields["document_id"] = sel_doc_id
                        if eff_cat:
                            form_fields["manual_category_override"] = eff_cat
                        if inc_sum:
                            form_fields["include_summary_checkpoint"] = "true"
                        r_wf = api_client().start_agent_workflow_upload(
                            auth_token=require_token(),
                            filename=uploaded.name,
                            content=uploaded.getvalue(),
                            mime_type=uploaded.type or guess_upload_mime(uploaded.name),
                            form_fields=form_fields,
                        )
                    else:
                        payload: dict = {
                            "masking_mode": mask_mode,
                            "include_summary_checkpoint": inc_sum,
                        }
                        if (nl_request or "").strip():
                            payload["user_request"] = nl_request.strip()
                        if explicit_intent:
                            payload["explicit_intent"] = explicit_intent
                        if (raw_text_in or "").strip():
                            payload["text"] = raw_text_in
                        if (query_in or "").strip():
                            payload["query"] = query_in.strip()
                        if sel_doc_id:
                            payload["document_id"] = sel_doc_id
                        if eff_cat:
                            payload["manual_category_override"] = eff_cat
                        r_wf = api_client().start_agent_workflow_json(
                            auth_token=require_token(), payload=payload
                        )
                if r_wf.ok:
                    st.session_state["agent_workflow"] = r_wf.data
                    st.session_state["agent_review"] = None
                    st.session_state["agent_expired_msg"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_wf, title="Agent Workflow Start Failed")
        b2, b3 = st.columns(2)
        with b2:
            if st.button(
                "Refresh",
                key="agent_refresh_btn",
                type="secondary",
                width="stretch",
                wrap=True,
                disabled=(not wf or not ag_enabled),
            ):
                r_st = api_client().get_agent_workflow_status(
                    auth_token=require_token(), workflow_id=str(wf["workflow_id"])
                )
                if r_st.ok:
                    st.session_state["agent_workflow"] = r_st.data
                    if r_st.data.get("status") != "awaiting_approval":
                        st.session_state["agent_review"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                elif r_st.status_code in (404, 410):
                    st.session_state["agent_workflow"] = None
                    st.session_state["agent_review"] = None
                    st.session_state["agent_expired_msg"] = r_st.error_message
                    st.rerun()
                else:
                    handle_api_error(r_st, title="Agent Refresh Failed")
        with b3:
            if st.button(
                "Cancel",
                key="agent_cancel_btn",
                type="secondary",
                width="stretch",
                wrap=True,
                disabled=(not wf),
            ):
                r_can = api_client().cancel_agent_workflow(
                    auth_token=require_token(), workflow_id=str(wf["workflow_id"])
                )
                if r_can.ok or r_can.status_code in (404, 410):
                    st.session_state["agent_workflow"] = None
                    st.session_state["agent_review"] = None
                    st.session_state["agent_expired_msg"] = (
                        r_can.data.get("message") if r_can.ok else (r_can.error_message or "Workflow closed.")
                    )
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_can, title="Agent Cancellation Failed")

    with col_orch:
        st.markdown("#### Agent Workflow Progress")
        adk_live = bool(adk_enabled and ag_payload.get("genai_enabled") and ag_payload.get("api_key_configured") is not False)
        if adk_live:
            adk_badge = status_badge_html("Smart Request Routing Ready", tone="primary")
        elif adk_enabled:
            adk_badge = status_badge_html("Smart Routing Needs AI Key", tone="warning")
        else:
            adk_badge = status_badge_html("Preset & Keyword Routing", tone="neutral")
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card" style="margin-bottom:0.85rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
                    <div style="display:flex;align-items:center;gap:0.5rem;font-weight:700;">
                      {lucide_icon("workflow", size=17, color="#6366F1")}
                      <span>AI Agent Overview</span>
                    </div>
                    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                      {adk_badge}
                    </div>
                  </div>
                  <div style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;">
                    AI Agent guides multi-step document tasks automatically: it checks documents and protects sensitive details locally first,
                    and always pauses for your review before sending any information to external AI.
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        tl_steps, pct, lbl = _build_agent_timeline(wf)
        render_ai_processing_indicator(label=lbl, progress_percent=pct)
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        render_workflow_timeline(tl_steps)

    if isinstance(wf, dict):
        if wf.get("clarification_required") and wf.get("clarification_message"):
            render_error_box(
                title="Please Clarify Your Request (or Use Explicit Operation Selection)",
                message=str(wf["clarification_message"]),
                tone="info",
            )
            if route_mode.startswith("Natural"):
                if st.button(
                    "Switch to Explicit Operation Selection",
                    key="agent_switch_explicit_btn",
                    type="secondary",
                ):
                    st.session_state["_agent_switch_to_explicit"] = True
                    st.rerun()
        if wf.get("errors"):
            friendly_errs = [_humanize_error_text(e) for e in (wf.get("errors") or [])]
            render_consolidated_notices(friendly_errs, title="Task Issues", tone="error")
        elif wf.get("status") == "partial_success":
            render_error_box(
                title="Local Checks Completed — External AI Step Not Finished",
                message=(
                    "Your local classification and privacy checks completed safely, while remaining external AI steps "
                    "were declined or did not finish."
                ),
                tone="warning",
            )

    st.space("small")
    tab_hitl, tab_tools, tab_out = st.tabs(
        ["Review & Approval", "Task Progress", "Final & Partial Results"]
    )

    with tab_hitl:
        if isinstance(wf, dict) and wf.get("status") == "awaiting_approval":
            rev = st.session_state.get("agent_review") or {}
            gate = str(rev.get("gate_type", ""))
            cp_id = str(rev.get("checkpoint_id", ""))
            sha = str(rev.get("payload_sha256", ""))
            op = str(rev.get("permitted_operation", ""))
            preview = str(rev.get("proposed_outbound_payload", ""))
            sug_lbl = rev.get("suggested_label")
            requires_payload = gate in (
                "stage3_checkpoint_a",
                "stage3_checkpoint_b",
                "stage4_rag_qa",
                "adk_intent_interpretation",
            )
            payload_missing = (not isinstance(rev, dict) or not rev) or (
                requires_payload and not preview.strip()
            )

            blocking = list(rev.get("blocking_concerns") or [])
            if blocking:
                render_consolidated_notices(blocking, title="Action Required Before Sharing", tone="error")

            ag_key = f"agent:{wf['workflow_id']}:{cp_id}:{sha}"
            handled = is_approval_key_handled(ag_key)

            if gate == "stage3_classification_confirmation":
                suggested = str(sug_lbl or "Unknown")
                render_error_box(
                    title=f"Confirm Document Category (Suggested: {suggested})",
                    message=(
                        "Confirm the suggested document category or choose a different category before continuing."
                    ),
                    tone="warning",
                )
                if preview.strip():
                    st.markdown(
                        f'<div class="ds-hitl-payload-box">{escape_html(preview)}</div>',
                        unsafe_allow_html=True,
                    )
                c_g1, c_g2 = st.columns([1.2, 1.0])
                with c_g1:
                    chosen_conf_cat = st.selectbox(
                        "Or select a different document category",
                        options=list(CLASSIFICATION_OUTCOMES),
                        index=(list(CLASSIFICATION_OUTCOMES).index(suggested) if suggested in CLASSIFICATION_OUTCOMES else 0),
                        key="agent_confirm_cat_select",
                    )
                with c_g2:
                    if st.button(
                        f"Confirm Suggested ({suggested})",
                        key="agent_confirm_suggested_btn",
                        type="primary",
                        width="stretch",
                        disabled=(not sha or payload_missing or handled or suggested not in SUPPORTED_DOCUMENT_CLASSES),
                    ):
                        mark_approval_key_handled(ag_key)
                        with st.spinner("Confirming category and extracting details..."):
                            r_res = api_client().resume_agent_workflow(
                                auth_token=require_token(),
                                workflow_id=str(wf["workflow_id"]),
                                approved=True,
                                expected_payload_sha256=sha,
                                confirm_semantic_suggestion=True,
                            )
                        if r_res.ok:
                            st.session_state["agent_workflow"] = r_res.data
                            st.session_state["agent_review"] = None
                            invalidate_dashboard_cache()
                            st.rerun()
                        else:
                            handle_api_error(r_res, title="Category Confirmation Failed")
                c_man, c_rej2 = st.columns(2)
                with c_man:
                    if st.button(
                        f"Use Selected Category ({chosen_conf_cat})",
                        key="agent_apply_manual_conf_btn",
                        type="secondary",
                        width="stretch",
                        disabled=(not sha or payload_missing or handled),
                    ):
                        mark_approval_key_handled(ag_key)
                        r_man = api_client().resume_agent_workflow(
                            auth_token=require_token(),
                            workflow_id=str(wf["workflow_id"]),
                            approved=True,
                            expected_payload_sha256=sha,
                            manual_category_override=chosen_conf_cat,
                            confirm_semantic_suggestion=False,
                        )
                        if r_man.ok:
                            st.session_state["agent_workflow"] = r_man.data
                            st.session_state["agent_review"] = None
                            invalidate_dashboard_cache()
                            st.rerun()
                        else:
                            handle_api_error(r_man, title="Category Update Failed")
                with c_rej2:
                    if st.button(
                        "Decline & Keep Local Results",
                        key="agent_reject_cls_conf_btn",
                        type="secondary",
                        width="stretch",
                        disabled=(not sha or handled),
                    ):
                        mark_approval_key_handled(ag_key)
                        r_rej = api_client().resume_agent_workflow(
                            auth_token=require_token(),
                            workflow_id=str(wf["workflow_id"]),
                            approved=False,
                            expected_payload_sha256=sha,
                            confirm_semantic_suggestion=False,
                        )
                        if r_rej.ok:
                            st.session_state["agent_workflow"] = r_rej.data
                            st.session_state["agent_review"] = None
                            invalidate_dashboard_cache()
                            st.rerun()
                        else:
                            handle_api_error(r_rej, title="Decline Request Failed")
            else:
                supports_redactions = gate in ("stage3_checkpoint_a", "stage3_checkpoint_b", "stage4_rag_qa")
                resume_cat_override = None
                confirm_sem = False
                if gate == "stage3_checkpoint_a":
                    c_g1, c_g2 = st.columns(2)
                    with c_g1:
                        opts = ["Keep Detected Category", *CLASSIFICATION_OUTCOMES]
                        chosen = st.selectbox("Category Override (Optional)", options=opts, key=f"agent_resume_cat_{gate}")
                        resume_cat_override = None if chosen.startswith("Keep") else chosen
                    with c_g2:
                        confirm_sem = st.checkbox(
                            "Accept suggested category automatically if needed",
                            value=False,
                            key=f"agent_resume_sem_{gate}",
                        )

                title_map = {
                    "adk_intent_interpretation": "Review & Approve AI Task Routing",
                    "stage3_checkpoint_a": "Review & Approve Document Analysis",
                    "stage3_checkpoint_b": "Review & Approve AI Summary",
                    "stage4_rag_qa": "Review & Approve AI Response",
                }
                why_map = {
                    "adk_intent_interpretation": (
                        "Allow AI to interpret your written request and select the best matching task. "
                        "You will still review any document or question text separately before it is shared."
                    ),
                    "stage3_checkpoint_a": "Review the privacy-masked document text below before approving AI extraction.",
                    "stage3_checkpoint_b": "Review the verified facts below before approving AI summary generation.",
                    "stage4_rag_qa": "Review your question and the privacy-masked document excerpts below before generating an answer.",
                }
                reminder_map = {
                    "adk_intent_interpretation": "Only your written instruction text below is used to identify the right task.",
                    "stage3_checkpoint_a": "Automated privacy masking reduces personal details, but may not catch every identifier. Please inspect the text carefully.",
                    "stage3_checkpoint_b": "Only verified extracted facts shown below will be sent to create the summary.",
                    "stage4_rag_qa": "Only the masked excerpts shown below and your question will be sent to generate a citation-backed answer.",
                }
                approve_lbl_map = {
                    "adk_intent_interpretation": "Approve & Route Task",
                    "stage3_checkpoint_a": "Approve & Analyze Document",
                    "stage3_checkpoint_b": "Approve & Generate Summary",
                    "stage4_rag_qa": "Approve & Answer",
                }
                gate_act = render_hitl_approval_panel(
                    title=title_map.get(gate, "Review & Approve AI Action"),
                    why_required=why_map.get(gate, "Please review the text below before sharing with external AI."),
                    requested_operation=op or gate or "pending",
                    outbound_payload=preview,
                    payload_sha256=sha,
                    workflow_id=str(wf["workflow_id"]),
                    checkpoint_id=cp_id,
                    status_label="Awaiting Approval",
                    status_tone="warning",
                    privacy_warnings=rev.get("privacy_warnings") or (),
                    security_badges=[],
                    show_operation_badge=False,
                    show_warnings_box=False,
                    show_security_details=False,
                    privacy_reminder=reminder_map.get(gate),
                    payload_heading="Information to Be Shared with AI",
                    redactions_key=f"agent_extra_red_{gate}" if supports_redactions else None,
                    redactions_label="Remove Additional Words or Values Before Approval (comma-separated, optional)",
                    redactions_placeholder="Comma-separated exact strings to hide",
                    apply_redactions_key=f"agent_apply_red_{gate}_btn" if supports_redactions else None,
                    apply_redactions_label="Apply Redactions",
                    approve_key=f"agent_approve_{gate}_btn",
                    approve_label=approve_lbl_map.get(gate, "Approve & Continue"),
                    reject_key=f"agent_reject_{gate}_btn",
                    reject_label="Decline & Keep Local",
                    extra_approve_disabled=(not sha or payload_missing or handled),
                )

                if supports_redactions and gate_act["apply_redactions"]:
                    reds = parse_redactions_list(gate_act["redactions_value"])
                    if reds and sha:
                        r_red = api_client().resume_agent_workflow(
                            auth_token=require_token(),
                            workflow_id=str(wf["workflow_id"]),
                            approved=False,
                            expected_payload_sha256=sha,
                            additional_redactions=reds,
                        )
                        if r_red.ok:
                            st.session_state["agent_workflow"] = r_red.data
                            st.session_state["agent_review"] = None
                            st.rerun()
                        else:
                            handle_api_error(r_red, title="Redaction Update Failed")

                if gate_act["approved"]:
                    mark_approval_key_handled(ag_key)
                    with st.spinner("Running approved step..."):
                        r_res = api_client().resume_agent_workflow(
                            auth_token=require_token(),
                            workflow_id=str(wf["workflow_id"]),
                            approved=True,
                            expected_payload_sha256=sha,
                            manual_category_override=resume_cat_override,
                            confirm_semantic_suggestion=confirm_sem,
                        )
                    if r_res.ok:
                        st.session_state["agent_workflow"] = r_res.data
                        st.session_state["agent_review"] = None
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(r_res, title="Approval Failed")
                elif gate_act["rejected"]:
                    mark_approval_key_handled(ag_key)
                    r_rej = api_client().resume_agent_workflow(
                        auth_token=require_token(),
                        workflow_id=str(wf["workflow_id"]),
                        approved=False,
                        expected_payload_sha256=sha,
                        manual_category_override=resume_cat_override,
                        confirm_semantic_suggestion=False,
                    )
                    if r_rej.ok:
                        st.session_state["agent_workflow"] = r_rej.data
                        st.session_state["agent_review"] = None
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(r_rej, title="Decline Request Failed")
        else:
            render_empty_state(
                title="No Approval Needed Right Now",
                description="Whenever a step asks permission to share masked text with external AI, the review panel appears here.",
                icon="shield-check",
                badge="Ready",
            )

    with tab_tools:
        if isinstance(wf, dict):
            tools = list(wf.get("executed_tools") or [])
            human_actions = _humanize_tool_actions(tools)
            intent_code = str(wf.get("detected_intent") or "")
            intent_display = _TASK_LABELS.get(intent_code, intent_code.replace("_", " ").title() or "Pending")
            st_code = str(wf.get("status") or "unknown")
            st_display = _AGENT_STATUS_LABELS.get(st_code, st_code.replace("_", " ").title())
            render_key_value_grid(
                title="Task Summary",
                data={
                    "Selected Task": intent_display,
                    "Task Status": st_display,
                    "Actions Performed": ", ".join(human_actions) if human_actions else "None completed yet",
                },
                icon="workflow",
                badge=f"{len(human_actions)} action(s)",
                badge_tone="primary" if human_actions else "neutral",
            )
            adk_rec = wf.get("adk_recommendation")
            if isinstance(adk_rec, dict) and adk_rec.get("recommended_intent"):
                rec_intent = str(adk_rec.get("recommended_intent"))
                rec_label = _TASK_LABELS.get(rec_intent, rec_intent.replace("_", " ").title())
                render_key_value_grid(
                    title="Request Interpretation",
                    data={
                        "Matched Task": rec_label,
                        "Clarification Needed": "Yes" if adk_rec.get("clarification_required") else "No",
                        "Reason": adk_rec.get("reasoning") or "Matched from your instructions.",
                    },
                    icon="bot",
                    badge="Ready" if adk_rec.get("adk_status") == "validated" else "Needs Review",
                    badge_tone="success" if adk_rec.get("adk_status") == "validated" else "warning",
                )
        else:
            render_empty_state(
                title="No Task Progress Recorded Yet",
                description="Completed actions and step status will appear here once you start a task.",
                icon="activity",
                badge="Ready",
            )

    with tab_out:
        if isinstance(wf, dict):
            any_rendered = False

            cls_res = wf.get("classification_result")
            if isinstance(cls_res, dict):
                any_rendered = True
                est_conf = cls_res.get("estimated_confidence")
                conf_display = f"{float(est_conf) * 100:.1f}%" if est_conf is not None else "Not available"
                accepted = bool(cls_res.get("accepted"))
                render_key_value_grid(
                    title="Classification Result",
                    data={
                        "Category": cls_res.get("predicted_label") or "Unknown",
                        "Status": "Accepted" if accepted else "Needs Review / Uncertain",
                        "Estimated Confidence": conf_display,
                    },
                    icon="file-check",
                    badge=str(cls_res.get("predicted_label") or "Unknown"),
                    badge_tone="success" if accepted else "warning",
                )

            pii_res = wf.get("pii_result")
            priv_stat = wf.get("privacy_review_status") if isinstance(wf.get("privacy_review_status"), dict) else {}
            if isinstance(pii_res, dict) or priv_stat.get("pii_inspected") or priv_stat.get("pii_masked"):
                any_rendered = True
                pii_dict = pii_res if isinstance(pii_res, dict) else {}
                det_raw = max(
                    int(priv_stat.get("total_entities_detected") or 0),
                    int(pii_dict.get("total_detected_entities") or 0),
                )
                mask_raw = max(
                    int(priv_stat.get("total_entities_masked") or 0),
                    int(pii_dict.get("total_masked_entities") or 0),
                )
                if priv_stat.get("pii_masked") and det_raw == 0 and mask_raw > 0:
                    det_raw = mask_raw
                uncertain_cnt = max(
                    int(priv_stat.get("uncertain_detections") or 0),
                    int(pii_dict.get("uncertain_detections") or 0),
                )
                review_req = bool(priv_stat.get("review_required") or pii_dict.get("review_required"))
                mode_lbl = mode_labels.get(str(pii_dict.get("mode") or mask_mode), str(pii_dict.get("mode") or "Applied"))
                render_key_value_grid(
                    title="Privacy & Masking Summary",
                    data={
                        "Sensitive Items Detected": det_raw,
                        "Sensitive Items Masked": mask_raw,
                        "Items Needing Review": (
                            f"{uncertain_cnt} uncertain (manual review recommended)"
                            if review_req and uncertain_cnt > 0
                            else ("Manual review recommended" if review_req else "0")
                        ),
                        "Masking Style": mode_lbl,
                    },
                    icon="shield-check",
                    badge=f"{mask_raw} masked",
                    badge_tone="success" if mask_raw > 0 else "neutral",
                )
                if pii_dict.get("entities_metadata"):
                    render_entity_breakdown_pills(pii_dict["entities_metadata"])

            ext_res = wf.get("extraction_result")
            if isinstance(ext_res, dict) and ext_res:
                any_rendered = True
                ext_st = str(ext_res.get("extraction_status") or "")
                if ext_st.startswith("failed_") or ext_st == "rejected_unsupported_evidence":
                    render_error_box(
                        title="AI Extraction Unavailable",
                        message=(
                            f"Local checks remained safe, but AI extraction stopped: "
                            f"{_humanize_error_text(str(ext_res.get('blocker_reason') or 'Unable to extract verified details.'))}"
                        ),
                        tone="warning",
                    )
                else:
                    doc_cat = str((cls_res or {}).get("predicted_label") or ext_res.get("document_type") or "")
                    render_structured_extraction_panel(ext_res, document_category=doc_cat)

            val_res = wf.get("validation_result")
            if isinstance(val_res, dict) and val_res:
                any_rendered = True
                render_validation_results_panel(val_res)

            sum_res = wf.get("summary_result")
            if isinstance(sum_res, dict) and sum_res:
                any_rendered = True
                if "ai_summary" in sum_res or "summarization_status" in sum_res:
                    render_summary_showcase_card(sum_res)
                else:
                    render_key_value_grid(title="AI Summary", data=sum_res, icon="file-text", badge="Summary", badge_tone="primary")

            idx_res = wf.get("indexing_result")
            if isinstance(idx_res, dict) and idx_res:
                any_rendered = True
                idx_doc = idx_res.get("document") if isinstance(idx_res.get("document"), dict) else idx_res
                render_key_value_grid(
                    title="Saved to Document Library",
                    data={
                        "Document": idx_doc.get("document_name") or "Saved Document",
                        "Category": idx_doc.get("document_category") or "Unknown",
                        "Sensitive Items Masked": idx_res.get("pii_entities_masked", 0),
                    },
                    icon="database",
                    badge="Saved",
                    badge_tone="success",
                )

            srch_res = wf.get("search_result")
            if isinstance(srch_res, dict) and srch_res:
                any_rendered = True
                matches = srch_res.get("matches") or []
                render_section_heading("Matching Document Sections", icon="search", badge=f"{len(matches)} match(es)")
                for m_idx, m in enumerate(matches, start=1):
                    page_txt = f" (Page {m['page_number']})" if m.get("page_number") is not None else ""
                    st.markdown(
                        clean_html(
                            f"""
                            <div class="ds-citation-card">
                              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.3rem;">
                                <strong>#{m_idx} • {escape_html(str(m.get("document_name", "Document")))}{escape_html(page_txt)}</strong>
                              </div>
                              <div style="font-size:0.84rem;color:var(--ds-text-secondary);">{escape_html(str(m.get("chunk_text", "")))}</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )

            qa_res = wf.get("qa_result")
            cits = wf.get("verified_citations") or (qa_res.get("citations") if isinstance(qa_res, dict) else None) or []
            if isinstance(qa_res, dict) and qa_res:
                any_rendered = True
                ans_text = str(qa_res.get("answer") or "No answer was returned.")
                render_chat_message(
                    role="assistant",
                    content=ans_text,
                    citations=cits,
                    idx=0,
                )

            if not any_rendered:
                st_lbl = _AGENT_STATUS_LABELS.get(str(wf.get("status", "")), str(wf.get("status", "")).replace("_", " ").title())
                st.info(f"Current task status: {st_lbl}. Results will appear here once processing completes.")
        else:
            render_empty_state(
                title="No Results Yet",
                description="Classification, privacy masking, extraction, validation, summaries, or citations appear here after your task runs.",
                icon="sparkles",
                badge="Ready",
            )
