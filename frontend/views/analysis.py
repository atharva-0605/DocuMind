"""Page E: Resumable Stage 3 Document Analysis, Extraction, Validation & HITL Checkpoints."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_ai_processing_indicator,
    render_consolidated_notices,
    render_empty_state,
    render_error_box,
    render_hitl_approval_panel,
    render_key_value_grid,
    render_page_header,
    render_quality_and_structural_advisories,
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


def _build_stage3_timeline(wf: dict | None) -> tuple[list[dict[str, str]], int, str]:
    """Derive Stage 3 timeline & progress strictly from actual backend workflow state."""
    if not wf:
        return (
            [
                {"title": "Stage 1 Classical ML Classification", "detail": "Sorts PDF/OCR text locally into 5 classes or Unknown.", "status": "pending"},
                {"title": "Stage 2 Hybrid PII Masking", "detail": "Masks personal identifiers & references prior to review.", "status": "pending"},
                {"title": "Checkpoint A: Privacy Review & Authorization", "detail": "Caller inspects sanitized payload & approves SHA-256.", "status": "pending"},
                {"title": "Structured Extraction & Decimal Validation", "detail": "Extracts schema fields & verifies totals/dates.", "status": "pending"},
                {"title": "Checkpoint B: Derived Summary Authorization", "detail": "Independent approval required before summarization.", "status": "pending"},
            ],
            0,
            "Idle (No Active Analysis Workflow)",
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
        {"title": "Stage 1 Classification & Stage 2 PII Masking", "detail": f"Selected type: {wf.get('selected_document_type', 'Unknown')}", "status": "completed"},
        {"title": "Checkpoint A: Outbound Privacy Review", "detail": "Inspect sanitized text & SHA-256 before extraction/fallback.", "status": s_a},
        {"title": "Category Confirmation (If Semantic Fallback)", "detail": f"Classification source: {wf.get('classification_source', 'stage1')}", "status": s_cls_conf},
        {"title": "Structured Extraction & Deterministic Validation", "detail": "Schema-bound extraction and Decimal/date verification.", "status": s_ext},
        {"title": "Checkpoint B: Derived Summary Authorization", "detail": "Independent SHA-256 authorization for executive summary.", "status": s_b},
    ]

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
    return steps, pct, f"Workflow {wf.get('workflow_id', '')}: {status}"


def render_analysis_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render Stage 3 analysis upload, workflow progress, extraction/validation cards, and HITL controls."""
    ge_diag = snapshot.services.get("genai")
    ge_payload = ge_diag.payload if ge_diag else {}
    ge_enabled = bool(ge_payload.get("genai_enabled"))
    ge_key_ok = ge_payload.get("api_key_configured") is not False
    if ge_enabled and ge_key_ok:
        ge_badge = "Gemini Enabled"
        ge_tone = "success"
    elif ge_enabled:
        ge_badge = "Gemini API Key Missing"
        ge_tone = "warning"
    else:
        ge_badge = "GENAI_ENABLED=false (Local Checkpoint Gate Active)"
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
        st.markdown("#### Upload Document & Privacy Gate Options")
        uploaded = render_upload_area(
            key="analysis_upload_file",
            label="Upload PDF/Image for single-pass Stage 1 + Stage 2 + Stage 3 analysis",
        )
        mode_sel = st.selectbox(
            "Masking Mode",
            options=[m[0] for m in MASKING_MODES],
            key="analysis_mask_mode",
        )
        c1, c2 = st.columns(2)
        with c1:
            mask_dates = st.checkbox("Mask Dates", value=False, key="analysis_mask_dates")
        with c2:
            mask_inst = st.checkbox("Mask Orgs / Headers", value=False, key="analysis_mask_orgs")
        caller_red_str = st.text_input(
            "Additional Literal Redactions (comma-separated)",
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
                with st.spinner("Running local Stage 1 & Stage 2 and preparing Checkpoint A..."):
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
                "Cancel & Purge",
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
        st.markdown("#### Analysis Pipeline Progress")
        tl_steps, pct, lbl = _build_stage3_timeline(wf)
        render_ai_processing_indicator(label=lbl, progress_percent=pct)
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        render_workflow_timeline(tl_steps)

    if isinstance(wf, dict):
        if wf.get("workflow_status") == "partial_success":
            done_steps = ", ".join(wf.get("completed_steps") or []) or "local classification/PII"
            render_error_box(
                title="Local Processing Completed — External AI Step Incomplete",
                message=(
                    f"Completed steps ({done_steps}) remain preserved cleanly. "
                    "External Gemini processing did not complete or was declined; no unverified AI fields were fabricated."
                ),
                tone="warning",
            )
        for w in wf.get("warnings") or []:
            render_error_box(title="Workflow Advisory", message=str(w), tone="warning")
        orig_cls = wf.get("original_classification") or {}
        render_quality_and_structural_advisories(
            ocr_quality_report=wf.get("ocr_quality_report"),
            extraction_quality_flags=wf.get("extraction_quality_flags"),
            structural_conflict_detected=bool(orig_cls.get("structural_conflict_detected")),
            conflicting_evidence=orig_cls.get("conflicting_evidence"),
            structural_advisory_note=orig_cls.get("structural_advisory_note"),
            structural_assessment=orig_cls.get("structural_assessment"),
            manual_review_recommended=bool(orig_cls.get("manual_review_recommended", False)),
            expander_title="Technical Quality & Classification Details",
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    tab_hitl, tab_ext, tab_val, tab_sum = st.tabs(
        ["Privacy Review & Approval", "Structured Extraction", "Deterministic Validation", "AI Summary"]
    )

    with tab_hitl:
        if not wf:
            render_empty_state(
                title="No Active Analysis Workflow",
                description="Upload a document and click Start Analysis Workflow to begin Checkpoint A inspection.",
                icon="shield-check",
                badge="Standby",
            )
        elif wf.get("workflow_status") == "awaiting_classification_confirmation":
            sem = wf.get("semantic_classification") or {}
            orig = wf.get("original_classification") or {}
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.85rem;">
                      <div style="font-weight:800;font-size:1.0rem;margin-bottom:0.45rem;">Manual Category Confirmation Required</div>
                      <div style="font-size:0.84rem;color:var(--ds-text-secondary);line-height:1.5;">
                        <strong>Stage 1 Outcome:</strong> {escape_html(str(orig.get("predicted_label", "Unknown")))}<br>
                        <strong>Gemini Semantic Suggestion:</strong> {escape_html(str(sem.get("suggested_label", "None")))}
                        (Score: {escape_html(str(sem.get("confidence", "n/a")))})<br>
                        <strong>Reasoning:</strong> {escape_html(str(sem.get("reasoning", "No reasoning provided.")))}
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
                    "Or override category manually",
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
                    with st.spinner("Running Stage 3 extraction & validation..."):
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
                f"Apply Manual Category ({chosen_cat})",
                key="analysis_apply_manual_cat_btn",
                type="secondary",
                width="stretch",
            ):
                with st.spinner("Running Stage 3 extraction with manual category..."):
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
                render_consolidated_notices(blocking, title="Blocking Privacy Concerns", tone="error")

            man_override_opt = None
            confirm_sem = False
            if cp == "checkpoint_a":
                c_opt1, c_opt2 = st.columns(2)
                with c_opt1:
                    default_ovr = st.session_state.get("classification_manual_override")
                    opts = ["None (Use Workflow Default)", *SUPPORTED_DOCUMENT_CLASSES]
                    def_idx = opts.index(default_ovr) if default_ovr in opts else 0
                    chosen_a_cat = st.selectbox(
                        "Optional Category Override on Authorization",
                        options=opts,
                        index=def_idx,
                        key="analysis_cp_a_cat_ovr",
                    )
                    man_override_opt = None if chosen_a_cat.startswith("None") else chosen_a_cat
                with c_opt2:
                    confirm_sem = st.checkbox(
                        "Auto-confirm Gemini semantic suggestion (if fallback runs)",
                        value=False,
                        key="analysis_cp_a_confirm_sem",
                    )

            approval_key = f"analysis:{wf['workflow_id']}:{cp}:{sha}"
            already_handled = is_approval_key_handled(approval_key)
            why_txt = (
                "Checkpoint A authorizes sending ONLY the sanitized Stage 2 document text below to Gemini for structured extraction."
                if cp == "checkpoint_a"
                else "Checkpoint B authorizes sending ONLY verified masked facts below to Gemini for executive summarization."
            )
            gate_act = render_hitl_approval_panel(
                title=f"Human Authorization Gate: {cp.replace('_', ' ').title()}",
                why_required=why_txt,
                requested_operation=op or "pending",
                outbound_payload=preview,
                payload_sha256=sha,
                workflow_id=wf["workflow_id"],
                checkpoint_id=cp,
                status_label=str(wf.get("workflow_status", "")).replace("_", " ").title(),
                status_tone="warning",
                privacy_warnings=rev.get("privacy_warnings") or (),
                security_badges=[
                    (f"Doc Type: {wf.get('selected_document_type', 'Unknown')}", "neutral"),
                ],
                redactions_key=f"analysis_extra_red_{cp}",
                redactions_label="Apply Additional Literal Redactions Before Approval (forces fresh review)",
                redactions_placeholder="Comma-separated exact strings to scrub",
                apply_redactions_key=f"analysis_apply_red_{cp}_btn",
                apply_redactions_label="Apply Redactions",
                approve_key=f"analysis_approve_{cp}_btn",
                approve_label=f"Approve & Execute {cp.replace('_', ' ').title()}",
                reject_key=f"analysis_reject_{cp}_btn",
                reject_label=f"Reject {cp.replace('_', ' ').title()} (Preserve Local Results)",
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
                with st.spinner("Verifying SHA-256 server-side and executing authorized Stage 3 step..."):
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
                    handle_api_error(r_ok, title="Checkpoint Authorization Failed")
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
                    handle_api_error(r_no, title="Rejection Request Failed")
        else:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card-static">
                      <div style="font-weight:700;margin-bottom:0.35rem;">Workflow Status: {escape_html(str(wf.get("workflow_status", "")))}</div>
                      <div style="font-size:0.84rem;color:var(--ds-text-secondary);">
                        Category: <strong>{escape_html(str(wf.get("selected_document_type", "Unknown")))}</strong> |
                        Source: <strong>{escape_html(str(wf.get("classification_source", "")))}</strong> |
                        Completed steps: {escape_html(", ".join(wf.get("completed_steps") or []))}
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
                    title=f"AI Extraction Unavailable ({ext_st})",
                    message=(
                        f"Local classification and PII protection completed, but AI extraction stopped safely: "
                        f"{ext.get('blocker_reason') or ext_st}"
                    ),
                    tone="warning",
                )
            else:
                doc_cat = str(wf.get("selected_document_type") or "Document")
                render_key_value_grid(
                    title=f"Extracted {doc_cat} Fields",
                    data=ext,
                    icon="sparkles",
                    badge=doc_cat,
                    badge_tone="primary",
                )
            with st.expander("Advanced Technical Details (Raw Extraction JSON)", expanded=False):
                st.json(ext)
        elif ext:
            st.json(ext)
        else:
            st.markdown(
                '<div style="margin-bottom:0.75rem;display:flex;gap:0.35rem;flex-wrap:wrap;">'
                + "".join(status_badge_html(f"{c} Schema", tone="primary") for c in SUPPORTED_DOCUMENT_CLASSES)
                + "</div>",
                unsafe_allow_html=True,
            )
            render_empty_state(
                title="No Structured Extraction Data Yet",
                description="Extraction results, supporting quotes, and missing-field indicators appear after Checkpoint A authorization succeeds.",
                icon="sparkles",
                badge="Awaiting Authorized Extraction",
            )

    with tab_val:
        val = wf.get("validation_result") if isinstance(wf, dict) else None
        if isinstance(val, dict) and val:
            render_validation_results_panel(val)
            with st.expander("Advanced Technical Details (Raw Validation JSON)", expanded=False):
                st.json(val)
        elif val:
            st.json(val)
        else:
            render_empty_state(
                title="No Validation Checks Executed Yet",
                description="Deterministic Decimal arithmetic, tax/subtotal totals, and date consistency checks run after extraction.",
                icon="check-circle",
                badge="Pending Extraction",
            )

    with tab_sum:
        dsum = wf.get("document_summary") if isinstance(wf, dict) else None
        if isinstance(dsum, dict):
            render_summary_showcase_card(dsum)
            with st.expander("Advanced Technical Details (Raw Summary JSON)", expanded=False):
                st.json(dsum)
        else:
            render_empty_state(
                title="No AI-Generated Summary Available",
                description="Summary generation requires explicit Checkpoint B approval and GENAI_ENABLED=true.",
                icon="file-text",
                badge="Awaiting Checkpoint B",
            )
