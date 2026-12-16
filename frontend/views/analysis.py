"""Page E: Resumable Stage 3 Document Analysis, Extraction, Validation & HITL Checkpoints."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_ai_processing_indicator,
    render_consolidated_notices,
    render_empty_state,
    render_error_box,
    render_hitl_approval_panel,
    render_page_header,
    render_structured_extraction_panel,
    render_summary_showcase_card,
    render_upload_area,
    render_validation_results_panel,
    render_workflow_timeline,
    status_badge_html,
)
from frontend.config import CLASSIFICATION_OUTCOMES, MASKING_MODES, PAGE_MAP, SUPPORTED_DOCUMENT_CLASSES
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


def _sync_analysis_review_if_needed(wf: dict, wf_token: str) -> None:
    """Fetch exact /review payload automatically when paused at Checkpoint A or B."""
    status = str(wf.get("workflow_status", ""))
    wf_id = str(wf.get("workflow_id", ""))
    if status not in ("awaiting_privacy_review", "awaiting_summary_authorization") or not wf_id or not wf_token:
        return
    expected_cp = "checkpoint_a" if status == "awaiting_privacy_review" else "checkpoint_b"
    rev = st.session_state.get("analysis_review")
    if (
        isinstance(rev, dict)
        and rev.get("workflow_id") == wf_id
        and rev.get("checkpoint") == expected_cp
        and not wf.get("fresh_review_required")
    ):
        return
    res = api_client().get_analysis_review(
        auth_token=require_token(), workflow_id=wf_id, workflow_token=wf_token
    )
    if res.ok:
        st.session_state["analysis_review"] = res.data
    elif res.status_code in (404, 410):
        st.session_state["analysis_workflow_token"] = None
        st.session_state["analysis_review"] = None
        if isinstance(wf, dict):
            wf["workflow_status"] = "expired"
            wf["pending_actions"] = []
            st.session_state["analysis_workflow"] = wf
        else:
            st.session_state["analysis_workflow"] = None
        st.session_state["analysis_expired_msg"] = res.error_message or "Analysis workflow expired; start a new run."
    else:
        handle_api_error(res, title="Failed to Load Checkpoint Review")


_STATUS_LABELS: dict[str, str] = {
    "awaiting_privacy_review": "Awaiting Document Analysis Approval",
    "awaiting_classification_confirmation": "Awaiting Category Confirmation",
    "awaiting_summary_authorization": "Awaiting AI Summary Approval",
    "completed": "Completed",
    "completed_with_warnings": "Completed with Warnings",
    "partial_success": "Completed Locally (AI Step Incomplete)",
    "unsupported_document": "Unsupported Document Type",
    "rejected": "Declined by User",
    "cancelled": "Cancelled",
    "expired": "Session Expired",
    "failed": "Failed",
    "paused_external_unavailable": "AI Service Temporarily Unavailable",
}


def _build_stage3_timeline(wf: dict | None) -> tuple[list[dict[str, str]], int, str]:
    """Derive document analysis timeline & progress cleanly from backend workflow state."""
    if not wf:
        return (
            [
                {"title": "Classification & Privacy Protection", "detail": "Identifies the document type and masks personal details locally.", "status": "pending"},
                {"title": "Review & Approve Document Analysis", "detail": "Review the privacy-checked text before sending to AI.", "status": "pending"},
                {"title": "Extract Information & Validate Consistency", "detail": "Extracts structured fields and checks arithmetic and dates.", "status": "pending"},
                {"title": "Review & Approve AI Summary", "detail": "Independent approval before generating a concise summary.", "status": "pending"},
            ],
            0,
            "Ready — Upload a document to start",
        )

    status = str(wf.get("workflow_status", ""))
    completed = set(wf.get("completed_steps") or [])

    cp_a_done = (
        "checkpoint_a_privacy_review" in completed
        or "privacy_authorized_a" in completed
        or "structured_extraction" in completed
        or status in ("awaiting_classification_confirmation", "awaiting_summary_authorization", "completed", "completed_with_warnings")
    )
    if cp_a_done:
        s_a = "completed"
    elif status == "awaiting_privacy_review":
        s_a = "awaiting_approval"
    elif status == "expired":
        s_a = "expired"
    elif status == "cancelled":
        s_a = "cancelled"
    elif status in ("partial_success", "rejected"):
        s_a = "partial"
    else:
        s_a = "pending"

    if status == "awaiting_classification_confirmation":
        s_cls_conf = "awaiting_approval"
    elif (
        "classification_confirmation" in completed
        or "semantic_fallback" in completed
        or "structured_extraction" in completed
        or wf.get("structured_extraction") is not None
    ):
        s_cls_conf = "completed"
    elif status in ("completed", "partial_success", "completed_with_warnings", "awaiting_summary_authorization"):
        s_cls_conf = "skipped"
    elif status == "expired":
        s_cls_conf = "expired"
    else:
        s_cls_conf = "pending"

    if "structured_extraction" in completed or wf.get("structured_extraction") is not None:
        ext_status = str((wf.get("structured_extraction") or {}).get("extraction_status", ""))
        s_ext = "partial" if "failed" in ext_status or ext_status == "unavailable" else "completed"
    elif status == "paused_external_unavailable":
        s_ext = "error"
    elif status == "expired":
        s_ext = "expired"
    elif status in ("partial_success", "rejected", "unsupported_document", "cancelled"):
        s_ext = "skipped"
    else:
        s_ext = "pending"

    dsum = wf.get("document_summary")
    if isinstance(dsum, dict):
        sum_st = str(dsum.get("summarization_status", ""))
        s_b = "completed" if (sum_st == "completed" and dsum.get("ai_summary") is not None) else "partial"
    elif status == "awaiting_summary_authorization":
        s_b = "awaiting_approval"
    elif status == "expired":
        s_b = "expired"
    elif status in ("completed_with_warnings", "partial_success", "rejected", "unsupported_document", "cancelled"):
        s_b = "skipped"
    elif status == "completed":
        s_b = "completed"
    else:
        s_b = "pending"

    steps = [
        {
            "title": "Classification & Privacy Protection",
            "detail": f"Detected category: {wf.get('selected_document_type', 'Unknown')}",
            "status": "completed",
        },
        {
            "title": "Review & Approve Document Analysis",
            "detail": "Confirm masked text before external AI extraction.",
            "status": s_a,
        },
    ]
    if s_cls_conf in ("awaiting_approval", "completed"):
        steps.append(
            {
                "title": "Category Confirmation",
                "detail": "Verify suggested category for accurate field extraction.",
                "status": s_cls_conf,
            }
        )
    steps.extend(
        [
            {
                "title": "Extract Information & Validate Consistency",
                "detail": "Structured field extraction and consistency checks.",
                "status": s_ext,
            },
            {
                "title": "Review & Approve AI Summary",
                "detail": "Separate confirmation before generating the final summary.",
                "status": s_b,
            },
        ]
    )

    pct_map = {
        "awaiting_privacy_review": 35,
        "awaiting_classification_confirmation": 55,
        "awaiting_summary_authorization": 78,
        "completed": 100,
        "completed_with_warnings": 100,
        "partial_success": 100,
        "unsupported_document": 100,
        "rejected": 100,
        "cancelled": 100,
        "expired": 100,
        "failed": 100,
        "paused_external_unavailable": 60,
    }
    pct = pct_map.get(status, 40)
    readable_status = _STATUS_LABELS.get(status, status.replace("_", " ").title() or "In Progress")
    return steps, pct, readable_status


def render_analysis_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render Stage 3 analysis upload, workflow progress, extraction/validation cards, and HITL controls."""
    ge_diag = snapshot.services.get("genai")
    ge_payload = ge_diag.payload if ge_diag else {}
    ge_enabled = bool(ge_payload.get("genai_enabled"))
    ge_key_ok = ge_payload.get("api_key_configured") is not False
    if ge_enabled and ge_key_ok:
        ge_badge = "AI Ready"
        ge_tone = "success"
    elif ge_enabled:
        ge_badge = "AI Configuration Incomplete"
        ge_tone = "warning"
    else:
        ge_badge = "Local Privacy Mode"
        ge_tone = "neutral"
    render_page_header(
        PAGE_MAP["analysis"],
        right_badge_label=ge_badge,
        right_badge_tone=ge_tone,
    )

    expired_msg = st.session_state.get("analysis_expired_msg")
    if expired_msg:
        render_error_box(
            title="Workflow Expired or Closed",
            message=str(expired_msg),
            tone="warning",
        )

    wf = st.session_state.get("analysis_workflow")
    wf_token = str(st.session_state.get("analysis_workflow_token") or "")
    if isinstance(wf, dict) and wf_token:
        _sync_analysis_review_if_needed(wf, wf_token)
        wf = st.session_state.get("analysis_workflow")
        wf_token = str(st.session_state.get("analysis_workflow_token") or "")

    col_up, col_flow = st.columns([1.0, 1.05], gap="large")
    with col_up:
        st.markdown("#### Upload Document & Privacy Options")
        uploaded = render_upload_area(
            key="analysis_upload_file",
            label="Upload a PDF or image to classify, mask personal details, extract fields, and summarize",
        )
        mode_labels = {m[0]: m[1] for m in MASKING_MODES}
        mode_sel = st.selectbox(
            "Privacy Masking Style",
            options=[m[0] for m in MASKING_MODES],
            format_func=lambda v: mode_labels.get(v, str(v)),
            key="analysis_mask_mode",
        )
        c1, c2 = st.columns(2)
        with c1:
            mask_dates = st.checkbox("Also Mask Dates", value=False, key="analysis_mask_dates")
        with c2:
            mask_inst = st.checkbox("Also Mask Organization Names", value=False, key="analysis_mask_orgs")
        caller_red_str = st.text_input(
            "Additional Words or IDs to Mask (comma-separated, optional)",
            placeholder="e.g., REC-551100, Tuition Account",
            key="analysis_caller_redactions",
        )
        if st.button(
            "Start Analysis Workflow",
            key="analysis_start_btn",
            type="primary",
            width="stretch",
            wrap=True,
            disabled=(uploaded is None or not snapshot.backend_online),
        ):
            up_err = validate_upload_limits([uploaded])
            if up_err:
                render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
            else:
                st.session_state["analysis_workflow"] = None
                st.session_state["analysis_workflow_token"] = None
                st.session_state["analysis_review"] = None
                st.session_state["analysis_expired_msg"] = None
                with st.spinner("Classifying document and protecting sensitive details locally..."):
                    res = api_client().start_analysis(
                        auth_token=require_token(),
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        mime_type=uploaded.type or guess_upload_mime(uploaded.name),
                        masking_mode=mode_sel,
                        mask_dates=mask_dates,
                        mask_institution_names=mask_inst,
                        caller_redactions=caller_red_str,
                    )
                if res.ok:
                    data = res.data
                    st.session_state["analysis_workflow"] = data
                    st.session_state["analysis_workflow_token"] = data.get("workflow_access_token")
                    st.session_state["analysis_review"] = None
                    st.session_state["analysis_expired_msg"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="Analysis Workflow Start Failed")
        b_refresh, b_cancel = st.columns(2)
        with b_refresh:
            if st.button(
                "Refresh Status",
                key="analysis_refresh_btn",
                type="secondary",
                width="stretch",
                wrap=True,
                disabled=(not wf or not wf_token),
            ):
                res = api_client().get_analysis_status(
                    auth_token=require_token(), workflow_id=wf["workflow_id"], workflow_token=wf_token
                )
                if res.ok:
                    st.session_state["analysis_workflow"] = res.data
                    st.rerun()
                elif res.status_code in (404, 410):
                    # Preserve already-received completed/partial results & explicitly mark session expired instead of resetting to pending
                    st.session_state["analysis_workflow_token"] = None
                    st.session_state["analysis_review"] = None
                    prior_status = str(wf.get("workflow_status", ""))
                    terminal_Statuses = {"completed", "completed_with_warnings", "partial_success", "rejected", "unsupported_document"}
                    if prior_status in terminal_Statuses:
                        st.session_state["analysis_expired_msg"] = (
                            "Transient backend workflow session expired after completion; preserved final results remain displayed below."
                        )
                    else:
                        wf["workflow_status"] = "expired"
                        wf["pending_actions"] = []
                        st.session_state["analysis_workflow"] = wf
                        st.session_state["analysis_expired_msg"] = (
                            res.error_message or "Workflow session expired or evicted on backend; start a new analysis workflow."
                        )
                    st.rerun()
                else:
                    handle_api_error(res, title="Status Refresh Failed")
        with b_cancel:
            if st.button(
                "Clear & Reset",
                key="analysis_cancel_btn",
                type="secondary",
                width="stretch",
                wrap=True,
                disabled=(not wf or not wf_token),
            ):
                res = api_client().delete_analysis(
                    auth_token=require_token(), workflow_id=wf["workflow_id"], workflow_token=wf_token
                )
                st.session_state["analysis_workflow"] = None
                st.session_state["analysis_workflow_token"] = None
                st.session_state["analysis_review"] = None
                if res.ok:
                    st.session_state["analysis_expired_msg"] = res.data.get("message")
                st.rerun()

    with col_flow:
        st.markdown("#### Analysis Progress")
        tl_steps, pct, lbl = _build_stage3_timeline(wf)
        st_top = str((wf or {}).get("workflow_status") or "")
        an_tone = (
            "success"
            if st_top == "completed"
            else (
                "error"
                if st_top == "failed"
                else (
                    "warning"
                    if st_top in ("partial_success", "paused_external_unavailable", "awaiting_privacy_review", "awaiting_summary_authorization", "awaiting_classification_confirmation", "unsupported_document")
                    else ("neutral" if st_top in ("cancelled", "expired") else "primary")
                )
            )
        )
        render_ai_processing_indicator(label=lbl, progress_percent=pct, tone=an_tone)
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        render_workflow_timeline(tl_steps)

    if isinstance(wf, dict):
        wf_st_top = str(wf.get("workflow_status", ""))
        if wf_st_top == "partial_success":
            render_error_box(
                title="Local Processing Complete — AI Step Not Finished",
                message=(
                    "Your document classification and privacy protection results remain available. "
                    "The external AI step did not run or was declined, and no details were guessed."
                ),
                tone="warning",
            )
        elif wf_st_top == "paused_external_unavailable":
            render_error_box(
                title="External AI Service Temporarily Unavailable",
                message=(
                    "Local classification and privacy masking completed safely, but the AI service "
                    "could not be reached. Please try again later."
                ),
                tone="warning",
            )
        elif wf_st_top == "unsupported_document":
            render_error_box(
                title="Unsupported Document Category",
                message="Automatic analysis supports Invoice, Receipt, Resume, Letter, and Form documents.",
                tone="warning",
            )
        elif wf_st_top == "failed":
            render_error_box(
                title="Analysis Could Not Complete",
                message="An unexpected error occurred during processing. Check the status details below or upload again.",
                tone="error",
            )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    tab_hitl, tab_ext, tab_val, tab_sum = st.tabs(
        ["Privacy Review & Approval", "Structured Extraction", "Document Validation", "AI Summary"]
    )

    with tab_hitl:
        if not wf:
            render_empty_state(
                title="No Active Analysis",
                description="Upload a document and click Start Analysis Workflow to begin.",
                icon="shield-check",
                badge="Ready",
            )
        elif wf.get("workflow_status") == "awaiting_classification_confirmation":
            sem = wf.get("semantic_classification") or {}
            orig = wf.get("original_classification") or {}
            score_val = sem.get("confidence")
            score_str = f"{float(score_val) * 100:.0f}%" if score_val is not None else "Not available"
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.85rem;">
                      <div style="font-weight:800;font-size:1.0rem;margin-bottom:0.45rem;">Confirm Document Category</div>
                      <div style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;">
                        <strong>Initial Prediction:</strong> {escape_html(str(orig.get("predicted_label", "Unknown")))}<br>
                        <strong>AI Suggested Category:</strong> {escape_html(str(sem.get("suggested_label", "None")))}
                        (Confidence: {escape_html(score_str)})<br>
                        <strong>Reason:</strong> {escape_html(str(sem.get("reasoning", "No reasoning provided.")))}
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            suggested = str(sem.get("suggested_label") or "Unknown")
            c_conf1, c_conf2 = st.columns([1.2, 1.0])
            with c_conf1:
                chosen_cat = st.selectbox(
                    "Or choose a different category",
                    options=list(CLASSIFICATION_OUTCOMES),
                    index=(list(CLASSIFICATION_OUTCOMES).index(suggested) if suggested in CLASSIFICATION_OUTCOMES else 0),
                    key="analysis_confirm_cat_select",
                )
            with c_conf2:
                if st.button(
                    f"Confirm Suggested ({suggested})",
                    key="analysis_confirm_suggested_btn",
                    type="primary",
                    width="stretch",
                    disabled=(suggested not in SUPPORTED_DOCUMENT_CLASSES),
                ):
                    with st.spinner("Extracting details and validating consistency..."):
                        r_conf = api_client().confirm_analysis_classification(
                            auth_token=require_token(),
                            workflow_id=wf["workflow_id"],
                            workflow_token=wf_token,
                            confirm_suggested_label=True,
                        )
                    if r_conf.ok:
                        st.session_state["analysis_workflow"] = r_conf.data
                        st.session_state["analysis_review"] = None
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(r_conf, title="Classification Confirmation Failed")
            if st.button(
                f"Use Selected Category ({chosen_cat})",
                key="analysis_apply_manual_cat_btn",
                type="secondary",
                width="stretch",
            ):
                with st.spinner("Extracting details with selected category..."):
                    r_man = api_client().confirm_analysis_classification(
                        auth_token=require_token(),
                        workflow_id=wf["workflow_id"],
                        workflow_token=wf_token,
                        confirm_suggested_label=False,
                        manual_document_type=chosen_cat,
                    )
                if r_man.ok:
                    st.session_state["analysis_workflow"] = r_man.data
                    st.session_state["analysis_review"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_man, title="Manual Override Failed")

        elif wf.get("workflow_status") in ("awaiting_privacy_review", "awaiting_summary_authorization"):
            rev = st.session_state.get("analysis_review") or {}
            cp = str(rev.get("checkpoint", ""))
            op = str(rev.get("permitted_operation", ""))
            sha = str(rev.get("payload_sha256", ""))
            preview = str(rev.get("proposed_outbound_payload", ""))
            payload_missing = not preview.strip() or not isinstance(rev, dict) or not rev

            blocking = list(rev.get("blocking_privacy_concerns") or [])
            if blocking:
                render_consolidated_notices(blocking, title="Action Required Before Sharing", tone="error")

            man_override_opt = None
            confirm_sem = False
            if cp == "checkpoint_a":
                c_opt1, c_opt2 = st.columns(2)
                with c_opt1:
                    default_ovr = st.session_state.get("classification_manual_override")
                    opts = ["None (Use Detected Category)", *SUPPORTED_DOCUMENT_CLASSES]
                    def_idx = opts.index(default_ovr) if default_ovr in opts else 0
                    chosen_a_cat = st.selectbox(
                        "Optional Category Override",
                        options=opts,
                        index=def_idx,
                        key="analysis_cp_a_cat_ovr",
                    )
                    man_override_opt = None if chosen_a_cat.startswith("None") else chosen_a_cat
                with c_opt2:
                    confirm_sem = st.checkbox(
                        "Accept suggested category automatically if needed",
                        value=False,
                        key="analysis_cp_a_confirm_sem",
                    )

            approval_key = f"analysis:{wf['workflow_id']}:{cp}:{sha}"
            already_handled = is_approval_key_handled(approval_key)
            is_cp_a = cp == "checkpoint_a"
            gate_title = "Review & Approve Document Analysis" if is_cp_a else "Review & Approve AI Summary"
            why_txt = (
                "Review the privacy-masked document text below before approving AI extraction."
                if is_cp_a
                else "Review the verified facts below before approving AI summary generation."
            )
            privacy_note = (
                "Automated masking reduces personal details, but may not catch every identifier. "
                "Please review the text carefully and remove anything you do not want shared with external AI."
            )
            approve_btn_lbl = "Approve & Analyze Document" if is_cp_a else "Approve & Generate Summary"
            reject_btn_lbl = "Decline & Keep Local"

            gate_act = render_hitl_approval_panel(
                title=gate_title,
                why_required=why_txt,
                requested_operation=op or "pending",
                outbound_payload=preview,
                payload_sha256=sha,
                workflow_id=wf["workflow_id"],
                checkpoint_id=cp,
                status_label="Awaiting Approval",
                status_tone="warning",
                privacy_warnings=rev.get("privacy_warnings") or (),
                security_badges=[
                    (f"Category: {wf.get('selected_document_type', 'Unknown')}", "neutral"),
                ],
                show_operation_badge=False,
                show_warnings_box=False,
                show_security_details=False,
                privacy_reminder=privacy_note,
                payload_heading="Information to Be Shared with AI",
                redactions_key=f"analysis_extra_red_{cp}",
                redactions_label="Remove Additional Words or Values Before Approval (comma-separated, optional)",
                redactions_placeholder="Comma-separated exact strings to hide",
                apply_redactions_key=f"analysis_apply_red_{cp}_btn",
                apply_redactions_label="Apply Redactions",
                approve_key=f"analysis_approve_{cp}_btn",
                approve_label=approve_btn_lbl,
                reject_key=f"analysis_reject_{cp}_btn",
                reject_label=reject_btn_lbl,
                extra_approve_disabled=(not sha or payload_missing or already_handled),
            )

            if gate_act["apply_redactions"]:
                red_list = parse_redactions_list(gate_act["redactions_value"])
                if red_list and sha:
                    r_red = api_client().authorize_analysis(
                        auth_token=require_token(),
                        workflow_id=wf["workflow_id"],
                        workflow_token=wf_token,
                        approved=False,
                        expected_payload_sha256=sha,
                        checkpoint=cp,
                        expected_operation=op,
                        additional_redactions=red_list,
                    )
                    if r_red.ok:
                        st.session_state["analysis_workflow"] = r_red.data
                        st.session_state["analysis_review"] = None
                        st.rerun()
                    else:
                        handle_api_error(r_red, title="Redaction Update Failed")

            if gate_act["approved"]:
                mark_approval_key_handled(approval_key)
                with st.spinner("Running authorized AI step..."):
                    r_ok = api_client().authorize_analysis(
                        auth_token=require_token(),
                        workflow_id=wf["workflow_id"],
                        workflow_token=wf_token,
                        approved=True,
                        expected_payload_sha256=sha,
                        checkpoint=cp,
                        expected_operation=op,
                        manual_document_type=man_override_opt,
                        confirm_semantic_suggestion=confirm_sem,
                    )
                if r_ok.ok:
                    st.session_state["analysis_workflow"] = r_ok.data
                    st.session_state["analysis_review"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_ok, title="Approval Failed")
            elif gate_act["rejected"]:
                mark_approval_key_handled(approval_key)
                r_no = api_client().authorize_analysis(
                    auth_token=require_token(),
                    workflow_id=wf["workflow_id"],
                    workflow_token=wf_token,
                    approved=False,
                    expected_payload_sha256=sha,
                    checkpoint=cp,
                    expected_operation=op,
                )
                if r_no.ok:
                    st.session_state["analysis_workflow"] = r_no.data
                    st.session_state["analysis_review"] = None
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(r_no, title="Decline Request Failed")
        else:
            st_code = str(wf.get("workflow_status", ""))
            st_human = _STATUS_LABELS.get(st_code, st_code.replace("_", " ").title())
            st_tone = (
                "success"
                if st_code in ("completed", "completed_with_warnings")
                else ("error" if st_code == "failed" else "warning")
            )
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.35rem;">
                        <span style="font-weight:700;">Analysis Status</span>
                        {status_badge_html(st_human, tone=st_tone)}
                      </div>
                      <div style="font-size:0.86rem;color:var(--ds-text-secondary);">
                        Document Category: <strong>{escape_html(str(wf.get("selected_document_type", "Unknown")))}</strong>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    with tab_ext:
        ext = wf.get("structured_extraction") if isinstance(wf, dict) else None
        if isinstance(ext, dict) and ext:
            ext_st = str(ext.get("extraction_status") or "")
            if ext_st.startswith("failed_") or ext_st == "rejected_unsupported_evidence":
                render_error_box(
                    title="AI Extraction Unavailable",
                    message=(
                        f"Local classification and privacy protection completed, but AI extraction stopped safely: "
                        f"{ext.get('blocker_reason') or 'Unable to verify extracted details against the document.'}"
                    ),
                    tone="warning",
                )
            else:
                doc_cat = str(wf.get("selected_document_type") or "Document")
                render_structured_extraction_panel(ext, document_category=doc_cat)
        elif ext:
            render_error_box(
                title="Structured Extraction Unavailable",
                message="Extracted details were not in a displayable format.",
                tone="warning",
            )
        else:
            render_empty_state(
                title="No Extracted Information Yet",
                description="Structured fields and supporting evidence appear here after you approve document analysis.",
                icon="sparkles",
                badge="Waiting for Approval",
            )

    with tab_val:
        val = wf.get("validation_result") if isinstance(wf, dict) else None
        if isinstance(val, dict) and val:
            render_validation_results_panel(val)
        elif val:
            render_error_box(
                title="Document Validation Unavailable",
                message="Validation details were not available.",
                tone="warning",
            )
        else:
            render_empty_state(
                title="No Validation Results Yet",
                description="Totals, tax, and date consistency checks run automatically after document extraction.",
                icon="check-circle",
                badge="Pending",
            )

    with tab_sum:
        dsum = wf.get("document_summary") if isinstance(wf, dict) else None
        if isinstance(dsum, dict):
            render_summary_showcase_card(dsum)
        else:
            render_empty_state(
                title="No AI Summary Yet",
                description="Generate an AI summary after approving extraction and confirming the summary review step.",
                icon="file-text",
                badge="Waiting for Approval",
            )
