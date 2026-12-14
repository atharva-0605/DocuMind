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
    render_quality_and_structural_advisories,
    render_section_heading,
    render_summary_showcase_card,
    render_upload_area,
    render_validation_results_panel,
    render_workflow_timeline,
    status_badge_html,
)
from frontend.config import (
    CLASSIFICATION_OUTCOMES,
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


def _build_agent_timeline(wf: dict | None) -> tuple[list[dict[str, str]], int, str]:
    """Derive Stage 5 timeline and progress strictly from actual backend response state."""
    if not wf:
        return (
            [
                {"title": "Initialize & Validate Scope", "detail": "Verify authenticated owner scope and 8-tool budget.", "status": "pending"},
                {"title": "Determine Intent (Local / ADK Gate)", "detail": "Deterministic match first; optional ADK intent gate.", "status": "pending"},
                {"title": "Execute Controlled Stage 1–4 Tools", "detail": "Non-destructive wrappers reusing cached models.", "status": "pending"},
                {"title": "Human Privacy Checkpoint Review", "detail": "Pauses before external Gemini / ADK calls with SHA-256.", "status": "pending"},
                {"title": "Assemble Final Result & Scrub Memory", "detail": "Returns operation outputs & purges transient state.", "status": "pending"},
            ],
            0,
            "LangGraph StateGraph Standby (No Active Run)",
        )

    status = str(wf.get("status", ""))
    tools = list(wf.get("executed_tools") or [])
    intent = str(wf.get("detected_intent") or "pending")
    pend = wf.get("pending_approval")
    gate_name = str(pend.get("gate_type", "checkpoint")) if isinstance(pend, dict) else "none"
    adk_rec = wf.get("adk_recommendation")
    adk_status = str(adk_rec.get("adk_status", "")) if isinstance(adk_rec, dict) else ""

    if status == "clarification_required":
        intent_step_status = "partial" if adk_status else "awaiting_approval"
    elif wf.get("detected_intent"):
        intent_step_status = "completed"
    elif status == "awaiting_approval" and gate_name == "adk_intent_interpretation":
        intent_step_status = "awaiting_approval"
    elif status in ("cancelled", "expired", "failed"):
        intent_step_status = status
    else:
        intent_step_status = "running"

    if status in ("cancelled", "expired", "failed") and not tools:
        tools_step_status = "skipped" if status == "cancelled" else status
    elif tools and status in ("completed", "partial_success"):
        tools_step_status = "completed"
    elif tools:
        tools_step_status = "running"
    elif status in ("completed", "partial_success", "clarification_required"):
        tools_step_status = "skipped"
    else:
        tools_step_status = "pending"

    if status == "awaiting_approval":
        gate_step_status = "awaiting_approval"
    elif status == "partial_success":
        gate_step_status = "partial"
    elif status == "clarification_required":
        gate_step_status = "skipped"
    elif status in ("cancelled", "expired", "failed"):
        gate_step_status = status
    elif status == "completed":
        gate_step_status = "completed" if any("authorize" in t for t in tools) else "skipped"
    else:
        gate_step_status = "pending"

    final_step_status = {
        "completed": "completed",
        "partial_success": "partial",
        "clarification_required": "partial",
        "rejected": "partial",
        "cancelled": "cancelled",
        "expired": "expired",
        "failed": "failed",
        "awaiting_approval": "pending",
        "running": "running",
    }.get(status, "pending")

    steps = [
        {"title": "Initialize & Validate Scope", "detail": f"Workflow {wf.get('workflow_id', '')} authenticated.", "status": "completed"},
        {"title": "Determine Intent", "detail": f"Intent: {intent}" + (f" (ADK: {adk_status})" if adk_status else ""), "status": intent_step_status},
        {"title": "Execute Controlled Tools", "detail": f"Executed ({len(tools)}): {', '.join(tools) if tools else 'none'}", "status": tools_step_status},
        {
            "title": "Human Approval Checkpoint",
            "detail": f"Paused at {gate_name}" if status == "awaiting_approval" else f"Gate status: {gate_step_status}",
            "status": gate_step_status,
        },
        {
            "title": "Final Workflow Assembly",
            "detail": f"Status: {status} ({wf.get('processing_time_ms', 0)} ms)",
            "status": final_step_status,
        },
    ]
    pct_map = {
        "pending": 10,
        "running": 35,
        "awaiting_approval": 55,
        "clarification_required": 40,
        "completed": 100,
        "partial_success": 100,
        "rejected": 100,
        "cancelled": 100,
        "expired": 100,
        "failed": 100,
    }
    pct = pct_map.get(status, 40)
    return steps, pct, f"Workflow {wf.get('workflow_id', '')}: {status}"


def render_agent_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render Stage 5 LangGraph + ADK agent workspace reflecting real backend state only."""
    ag_diag = snapshot.services.get("agents")
    ag_payload = ag_diag.payload if ag_diag else {}
    ag_enabled = bool(ag_payload.get("agent_enabled"))
    adk_enabled = bool(ag_payload.get("adk_enabled"))
    rag_enabled = bool(ag_payload.get("rag_enabled"))

    render_page_header(
        PAGE_MAP["agent"],
        right_badge_label="Agent Ready" if ag_enabled else "AGENT_ENABLED=false",
        right_badge_tone="success" if ag_enabled else "warning",
    )

    if not ag_enabled:
        render_error_box(
            title="Stage 5 Agent Orchestrator Disabled (AGENT_ENABLED=false)",
            message="Start FastAPI with AGENT_ENABLED=true to execute LangGraph and optional Google ADK workflows.",
            tone="warning",
        )
    elif rag_enabled and st.session_state.get("library_docs") is None:
        r_docs = api_client().list_rag_documents(auth_token=require_token())
        if r_docs.ok:
            st.session_state["library_docs"] = r_docs.data.get("documents", [])

    if st.session_state.get("agent_expired_msg"):
        render_error_box(
            title="Agent Workflow Closed or Expired",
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
        st.markdown("#### Request & Operation Mode")
        route_mode = st.radio(
            "Routing Input",
            options=["Natural Language Request (Google ADK Gated)", "Explicit Operation Selection"],
            key="agent_route_mode",
        )
        nl_request = ""
        explicit_intent = None
        if route_mode.startswith("Natural"):
            nl_request = st.text_area(
                "Natural Language Instructions",
                height=95,
                max_chars=4000,
                placeholder="Example: Classify this uploaded invoice, mask PII, or answer questions about indexed receipts...",
                key="agent_nl_input",
            )
        else:
            intent_keys = [w[0] for w in WORKFLOW_INTENTS]
            intent_labels = {w[0]: w[1] for w in WORKFLOW_INTENTS}
            intent_descs = {w[0]: w[2] for w in WORKFLOW_INTENTS}
            explicit_intent = st.selectbox(
                "Select Workflow Intent",
                options=intent_keys,
                format_func=lambda k: intent_labels[k],
                key="agent_explicit_intent",
            )
            st.caption(intent_descs[explicit_intent])

        uploaded = render_upload_area(
            key="agent_upload_file",
            label="Optional File Upload (PDF / PNG / JPG / TIFF)",
        )
        raw_text_in = st.text_area(
            "Optional Raw Document Text",
            height=80,
            max_chars=100_000,
            placeholder="Optional raw text payload if not uploading a file...",
            key="agent_raw_text_input",
        )
        query_in = st.text_input(
            "Optional Search / Q&A Query",
            placeholder="Required for document_search or grounded_question_answering...",
            key="agent_query_input",
        )

        owned_docs = st.session_state.get("library_docs") or []
        doc_choices: dict[str, str | None] = {"None": None}
        for d in owned_docs:
            doc_choices[f"{d.get('document_name', 'doc')} ({str(d.get('document_id', ''))[:12]}…)"] = str(d.get("document_id"))
        c1, c2 = st.columns(2)
        with c1:
            sel_doc_lbl = st.selectbox("Existing Indexed Document (Optional)", options=list(doc_choices.keys()), key="agent_doc_sel")
            sel_doc_id = doc_choices[sel_doc_lbl]
        with c2:
            default_ovr = st.session_state.get("classification_manual_override")
            ovr_opts = ["Auto / Unspecified", *CLASSIFICATION_OUTCOMES]
            ovr_idx = ovr_opts.index(default_ovr) if default_ovr in ovr_opts else 0
            manual_cat = st.selectbox("Category Override (Optional)", options=ovr_opts, index=ovr_idx, key="agent_manual_cat")

        c3, c4 = st.columns(2)
        with c3:
            mask_mode = st.selectbox("Masking Mode", options=[m[0] for m in MASKING_MODES], key="agent_mask_mode")
        with c4:
            inc_sum = st.checkbox("Include Summary Checkpoint B", value=False, key="agent_inc_summary")

        has_req = bool((nl_request or "").strip()) or explicit_intent is not None
        if st.button(
            "Launch Agent Workflow",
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
                # Clear previous workflow state upfront so stale results never display under a new launch
                st.session_state["agent_workflow"] = None
                st.session_state["agent_review"] = None
                st.session_state["agent_expired_msg"] = None
                eff_cat = None if manual_cat.startswith("Auto") else manual_cat
                with st.spinner("Executing bounded LangGraph workflow..."):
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
        st.markdown("#### LangGraph State & Google ADK Status")
        adk_live = bool(adk_enabled and ag_payload.get("genai_enabled") and ag_payload.get("api_key_configured") is not False)
        if adk_live:
            adk_badge = status_badge_html("ADK Enabled", tone="primary")
        elif adk_enabled:
            adk_badge = status_badge_html("ADK Gated (Needs GenAI + Key)", tone="warning")
        else:
            adk_badge = status_badge_html("ADK_ENABLED=false", tone="neutral")
        last_adk = (wf.get("adk_recommendation") if isinstance(wf, dict) else None) or {}
        last_adk_st = str(last_adk.get("adk_status") or "")
        last_adk_badge = (
            status_badge_html(
                f"Last ADK Run: {last_adk_st}",
                tone="success" if last_adk_st == "validated" else "warning",
            )
            if last_adk_st
            else ""
        )
        st.markdown(
            clean_html(
                f"""
                <div class="ds-card" style="margin-bottom:0.85rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
                    <div style="display:flex;align-items:center;gap:0.5rem;font-weight:700;">
                      {lucide_icon("workflow", size=17, color="#6366F1")}
                      <span>LangGraph Authority &amp; Bounded Google ADK</span>
                    </div>
                    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                      {adk_badge}
                      {last_adk_badge}
                    </div>
                  </div>
                  <div style="font-size:0.82rem;color:var(--ds-text-secondary);line-height:1.5;">
                    ADK only recommends intent for ambiguous natural-language requests (<code>max_attempts=1</code>,
                    <code>max_tools={escape_html(ag_payload.get("max_tool_executions", 8))}</code>,
                    <code>budget={escape_html(ag_payload.get("max_workflow_duration_seconds", 120.0))}s</code>).
                    ADK approval never auto-authorizes Stage 3 or Stage 4 external calls.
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
                title="Clarification Requested (Fallback to Explicit Operation Selection Supported)",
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
        if wf.get("warnings"):
            render_consolidated_notices(wf.get("warnings") or [], title="Agent Advisories", tone="warning")
        if wf.get("errors"):
            render_consolidated_notices(wf.get("errors") or [], title="Agent Errors", tone="error")

    st.space("small")
    tab_hitl, tab_tools, tab_out = st.tabs(
        ["Human Approval & Outbound Payload", "Tool Timeline & ADK Status", "Final / Partial Results"]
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
                render_consolidated_notices(blocking, title="Blocking Privacy Concerns", tone="error")

            ag_key = f"agent:{wf['workflow_id']}:{cp_id}:{sha}"
            handled = is_approval_key_handled(ag_key)

            if gate == "stage3_classification_confirmation":
                suggested = str(sug_lbl or "Unknown")
                render_error_box(
                    title=f"Classification Confirmation Gate (Suggested: {suggested})",
                    message=(
                        "Confirm the suggested document classification or apply a manual category before "
                        "continuing to Stage 3 extraction."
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
                        "Or select explicit manual document category",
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
                        with st.spinner("Confirming category and running extraction & validation..."):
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
                        f"Apply Manual Category ({chosen_conf_cat})",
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
                            handle_api_error(r_man, title="Manual Override Failed")
                with c_rej2:
                    if st.button(
                        "Reject Classification & Preserve Partial Results",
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
                            handle_api_error(r_rej, title="Rejection Failed")
            else:
                supports_redactions = gate in ("stage3_checkpoint_a", "stage3_checkpoint_b", "stage4_rag_qa")
                resume_cat_override = None
                confirm_sem = False
                if gate == "stage3_checkpoint_a":
                    c_g1, c_g2 = st.columns(2)
                    with c_g1:
                        opts = ["Keep / Auto", *CLASSIFICATION_OUTCOMES]
                        chosen = st.selectbox("Manual Category Override (Optional)", options=opts, key=f"agent_resume_cat_{gate}")
                        resume_cat_override = None if chosen.startswith("Keep") else chosen
                    with c_g2:
                        confirm_sem = st.checkbox(
                            "Auto-confirm Gemini semantic suggestion (if fallback runs)",
                            value=False,
                            key=f"agent_resume_sem_{gate}",
                        )

                why_map = {
                    "adk_intent_interpretation": (
                        "Approving permits Google ADK (bounded 1-step planner) to recommend an intent/tool plan ONLY. "
                        "Downstream Stage 3 or Stage 4 external calls still require separate authorization."
                    ),
                    "stage3_checkpoint_a": "Authorizes sending sanitized document text to Gemini for structured extraction.",
                    "stage3_checkpoint_b": "Authorizes sending verified masked facts to Gemini for executive summary generation.",
                    "stage4_rag_qa": "Authorizes sending sanitized query and retrieved masked chunks for citation-grounded Q&A.",
                }
                gate_act = render_hitl_approval_panel(
                    title=f"Pending Agent Checkpoint: {gate.replace('_', ' ').title()}",
                    why_required=why_map.get(gate, "External AI transmission requires explicit SHA-256 inspection."),
                    requested_operation=op or gate or "pending",
                    outbound_payload=preview,
                    payload_sha256=sha,
                    workflow_id=str(wf["workflow_id"]),
                    checkpoint_id=cp_id,
                    status_label="Awaiting Approval",
                    status_tone="warning",
                    privacy_warnings=rev.get("privacy_warnings") or (),
                    security_badges=[(f"Suggested: {sug_lbl}", "primary")] if sug_lbl else (),
                    redactions_key=f"agent_extra_red_{gate}" if supports_redactions else None,
                    redactions_label="Additional Literal Redactions Before Approval (forces fresh review)",
                    redactions_placeholder="Comma-separated exact strings to scrub",
                    apply_redactions_key=f"agent_apply_red_{gate}_btn" if supports_redactions else None,
                    apply_redactions_label="Apply Redactions",
                    approve_key=f"agent_approve_{gate}_btn",
                    approve_label=f"Approve & Resume ({gate})",
                    reject_key=f"agent_reject_{gate}_btn",
                    reject_label=f"Reject ({gate})",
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
                            handle_api_error(r_red, title="Redaction Failed")

                if gate_act["approved"]:
                    mark_approval_key_handled(ag_key)
                    with st.spinner("Verifying SHA-256 and resuming LangGraph workflow..."):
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
                        handle_api_error(r_res, title="Agent Resume Failed")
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
                        handle_api_error(r_rej, title="Agent Rejection Failed")
        else:
            render_empty_state(
                title="No Pending Agent Checkpoint",
                description="When a workflow pauses before ADK or Stage 3/4 external calls, exact SHA-256 controls render here.",
                icon="shield-check",
                badge="Standby",
            )

    with tab_tools:
        if isinstance(wf, dict):
            tools = wf.get("executed_tools") or []
            adk_rec = wf.get("adk_recommendation")
            render_key_value_grid(
                title="LangGraph Execution Summary",
                data={
                    "Detected Intent": str(wf.get("detected_intent") or "pending"),
                    "Workflow Status": str(wf.get("status") or "unknown").replace("_", " ").title(),
                    "Executed Tools": f"{len(tools)} ({', '.join(tools) if tools else 'none yet'})",
                    "Routing Mode": str(wf.get("routing_mode") or "deterministic / bounded"),
                },
                icon="workflow",
                badge=f"{len(tools)} tool(s)",
                badge_tone="primary" if tools else "neutral",
            )
            if isinstance(adk_rec, dict) and adk_rec:
                render_key_value_grid(
                    title="Google ADK Recommendation Record",
                    data=adk_rec,
                    icon="bot",
                    badge=str(adk_rec.get("adk_status") or "adk"),
                    badge_tone="success" if adk_rec.get("adk_status") == "validated" else "warning",
                )
            with st.expander("Advanced Technical Details (Raw Tool & ADK JSON)", expanded=False):
                st.json({"executed_tools": tools, "adk_recommendation": adk_rec})
        else:
            render_empty_state(
                title="No Tool Executions Recorded",
                description="Actual executed Stage 1–4 tools appear here from live workflow state.",
                icon="activity",
                badge="0 / 8 Tools Executed",
            )

    with tab_out:
        if isinstance(wf, dict):
            any_rendered = False

            cls_res = wf.get("classification_result")
            if isinstance(cls_res, dict):
                any_rendered = True
                render_key_value_grid(
                    title="Classification Result",
                    data={
                        "Predicted Label": cls_res.get("predicted_label"),
                        "Accepted": cls_res.get("accepted"),
                        "Top Score": cls_res.get("confidence"),
                        "Classifier Version": cls_res.get("model_version"),
                    },
                    icon="file-check",
                    badge=str(cls_res.get("predicted_label") or "Classified"),
                    badge_tone="success" if cls_res.get("accepted") else "warning",
                )
                render_quality_and_structural_advisories(
                    ocr_quality_report=wf.get("ocr_quality_report"),
                    extraction_quality_flags=wf.get("extraction_quality_flags"),
                    structural_conflict_detected=bool(cls_res.get("structural_conflict_detected")),
                    conflicting_evidence=cls_res.get("conflicting_evidence"),
                    structural_advisory_note=cls_res.get("structural_advisory_note"),
                    structural_assessment=cls_res.get("structural_assessment"),
                    manual_review_recommended=bool(cls_res.get("manual_review_recommended", False)),
                    expander_title="Technical Quality & Classification Details",
                )

            pii_res = wf.get("pii_result")
            if isinstance(pii_res, dict):
                any_rendered = True
                render_key_value_grid(
                    title="Privacy & PII Masking Outcome",
                    data={
                        "Detected Entities": pii_res.get("total_detected_entities", 0),
                        "Masked Entities": pii_res.get("total_masked_entities", 0),
                        "Masking Mode": pii_res.get("mode"),
                        "Privacy Review Status": wf.get("privacy_review_status"),
                    },
                    icon="shield-check",
                    badge=f"{pii_res.get('total_masked_entities', 0)} masked",
                    badge_tone="success",
                )
                if pii_res.get("entities_metadata"):
                    render_entity_breakdown_pills(pii_res["entities_metadata"])

            ext_res = wf.get("extraction_result")
            if isinstance(ext_res, dict) and ext_res:
                any_rendered = True
                ext_st = str(ext_res.get("extraction_status") or "")
                if ext_st.startswith("failed_") or ext_st == "rejected_unsupported_evidence":
                    render_error_box(
                        title=f"AI Extraction Unavailable ({ext_st})",
                        message=(
                            f"Completed local workflow steps remain preserved cleanly, while external AI extraction stopped: "
                            f"{ext_res.get('blocker_reason') or ext_st}"
                        ),
                        tone="warning",
                    )
                else:
                    render_key_value_grid(
                        title="Structured Field Extraction",
                        data=ext_res,
                        icon="sparkles",
                        badge="Extracted",
                        badge_tone="primary",
                    )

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
                    render_key_value_grid(title="Document Summary", data=sum_res, icon="file-text", badge="Summary", badge_tone="primary")

            idx_res = wf.get("indexing_result")
            if isinstance(idx_res, dict) and idx_res:
                any_rendered = True
                render_key_value_grid(title="Knowledge Base Indexing Outcome", data=idx_res, icon="database", badge="Indexed", badge_tone="success")

            srch_res = wf.get("search_result")
            if isinstance(srch_res, dict) and srch_res:
                any_rendered = True
                matches = srch_res.get("matches") or []
                render_section_heading("Semantic Search Matches", icon="search", badge=f"{len(matches)} match(es)")
                for m_idx, m in enumerate(matches, start=1):
                    st.markdown(
                        clean_html(
                            f"""
                            <div class="ds-citation-card">
                              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.3rem;">
                                <strong>#{m_idx} • {escape_html(str(m.get("document_name", "Document")))}</strong>
                                {status_badge_html(f"Score {float(m.get('similarity_score', 0.0)):.3f}", tone="primary")}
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
                render_chat_message(
                    role="assistant",
                    content=str(qa_res.get("answer") or f"[{qa_res.get('answer_status', 'completed')}]"),
                    citations=cits,
                    idx=0,
                )

            if any_rendered:
                with st.expander("Advanced Technical Details (Raw Workflow Output JSON)", expanded=False):
                    st.json(
                        {
                            k: wf.get(k)
                            for k in (
                                "classification_result",
                                "privacy_review_status",
                                "pii_result",
                                "extraction_result",
                                "validation_result",
                                "summary_result",
                                "indexing_result",
                                "search_result",
                                "qa_result",
                                "verified_citations",
                            )
                            if wf.get(k) is not None
                        }
                    )
            else:
                st.info(f"Workflow status: {wf.get('status')} (no final output payload assembled yet).")
        else:
            render_empty_state(
                title="No Final Workflow Results",
                description="Classification, PII masking, extraction, search matches, or verified RAG citations appear after execution.",
                icon="sparkles",
                badge="Idle Workspace",
            )
