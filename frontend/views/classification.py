"""Page C: Document Classification view connected to Stage 1 FastAPI APIs."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    category_icon_style,
    lucide_icon,
    render_confidence_probability_chart,
    render_empty_state,
    render_error_box,
    render_page_header,
    render_quality_and_structural_advisories,
    render_upload_area,
    status_badge_html,
)
from frontend.config import CLASSIFICATION_OUTCOMES, PAGE_MAP, SUPPORTED_DOCUMENT_CLASSES
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import invalidate_dashboard_cache


def _build_real_score_bars(res: dict) -> dict[str, float] | None:
    """Build score breakdown dictionary strictly from real backend numerical metrics."""
    bars: dict[str, float] = {}
    if res.get("confidence") is not None:
        bars["Candidate Confidence"] = float(res["confidence"])
    if res.get("probability_margin") is not None:
        bars["Probability Margin"] = float(res["probability_margin"])
    fam = res.get("document_familiarity")
    if isinstance(fam, dict):
        if fam.get("centroid_similarity") is not None:
            bars["Centroid Similarity"] = max(0.0, min(1.0, float(fam["centroid_similarity"])))
        if fam.get("max_train_similarity") is not None:
            bars["Max Train Similarity"] = max(0.0, min(1.0, float(fam["max_train_similarity"])))
    return bars or None


def render_classification_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render drag-and-drop upload, batch & raw-text classification, real scores, and manual override."""
    cls_diag = snapshot.services.get("classification")
    cls_ready = bool(cls_diag and cls_diag.reachable and cls_diag.status_code == 200)
    render_page_header(
        PAGE_MAP["classification"],
        right_badge_label="Stage 1 Ready" if cls_ready else "Classifier Unavailable",
        right_badge_tone="success" if cls_ready else "warning",
    )

    if not cls_ready:
        render_error_box(
            title="Stage 1 Classifier Unavailable",
            message="The FastAPI /api/v1/ready endpoint is not reporting ready. Verify backend startup before classifying.",
            tone="warning",
        )

    st.markdown(
        clean_html(
            f"""
            <div class="ds-card" style="padding:0.85rem 1.15rem;margin-bottom:1rem;">
              <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.6rem;">
                <div style="display:flex;align-items:center;gap:0.5rem;font-weight:700;font-size:0.88rem;">
                  {lucide_icon("file-check", size=17, color="#6366F1")}
                  <span>Supported Categories &amp; Rejection Policy</span>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                  {"".join(status_badge_html(c, tone="primary") for c in SUPPORTED_DOCUMENT_CLASSES)}
                  {status_badge_html("Unknown (Rejected)", tone="warning")}
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.0, 1.05], gap="large")

    with left_col:
        st.markdown("#### Input Document or Raw Text")
        tab_file, tab_batch, tab_text = st.tabs(
            ["Single Upload (PDF / Image)", "Batch Upload (Up to 5 Files)", "Paste Raw Text"]
        )

        with tab_file:
            uploaded_file = render_upload_area(
                key="cls_upload_file",
                label="Upload PDF, PNG, JPG, JPEG, or TIFF for Stage 1 V2 classification",
            )
            if st.button(
                "Classify Uploaded Document",
                key="cls_run_file_btn",
                type="primary",
                width="stretch",
                disabled=(uploaded_file is None or not cls_ready),
            ):
                up_err = validate_upload_limits([uploaded_file])
                if up_err:
                    render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
                else:
                    with st.spinner("Extracting text cleanly and running Stage 1 V2 classifier..."):
                        res = api_client().classify_file(
                            auth_token=require_token(),
                            filename=uploaded_file.name,
                            content=uploaded_file.getvalue(),
                            mime_type=uploaded_file.type or guess_upload_mime(uploaded_file.name),
                        )
                    if res.ok:
                        st.session_state["cls_single_result"] = res.data
                        st.session_state["cls_batch_result"] = None
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(res, title="Document Classification Failed")

        with tab_batch:
            batch_files = st.file_uploader(
                "Select up to 5 PDF/image files (30 MiB total)",
                type=["pdf", "png", "jpg", "jpeg", "tiff"],
                accept_multiple_files=True,
                key="cls_batch_files",
            )
            if batch_files and len(batch_files) > 5:
                render_error_box(
                    title="Batch Limit Warning",
                    message="Stage 1 batch endpoint accepts at most 5 files per request.",
                    tone="warning",
                )
            if st.button(
                f"Classify Batch ({len(batch_files) if batch_files else 0} file(s))",
                key="cls_run_batch_btn",
                type="primary",
                width="stretch",
                disabled=(not batch_files or len(batch_files) > 5 or not cls_ready),
            ):
                batch_err = validate_upload_limits(batch_files or [], is_batch=True)
                if batch_err:
                    render_error_box(title="Batch Upload Validation", message=batch_err, tone="error")
                else:
                    payload_files = [
                        (f.name, f.getvalue(), f.type or guess_upload_mime(f.name)) for f in batch_files
                    ]
                    with st.spinner("Running Stage 1 batch classification cleanly..."):
                        res = api_client().classify_batch(auth_token=require_token(), files=payload_files)
                    if res.ok:
                        st.session_state["cls_batch_result"] = res.data
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(res, title="Batch Classification Failed")

        with tab_text:
            with st.form("cls_raw_text_form", clear_on_submit=False):
                raw_text_val = st.text_area(
                    "Document Text Payload",
                    height=165,
                    max_chars=100_000,
                    placeholder="Paste raw document text to classify via POST /api/v1/classify/text...",
                    key="cls_raw_text_input",
                )
                run_text_clicked = st.form_submit_button(
                    "Classify Raw Text",
                    type="primary",
                    width="stretch",
                    disabled=not cls_ready,
                )
            if run_text_clicked:
                if not (raw_text_val or "").strip():
                    render_error_box(
                        title="Text Required",
                        message="Paste document text before running classification.",
                        tone="warning",
                    )
                else:
                    with st.spinner("Normalizing text and running Stage 1 V2 classifier..."):
                        res = api_client().classify_text(
                            auth_token=require_token(),
                            text=raw_text_val,
                        )
                    if res.ok:
                        st.session_state["cls_single_result"] = res.data
                        st.session_state["cls_batch_result"] = None
                        invalidate_dashboard_cache()
                        st.rerun()
                    else:
                        handle_api_error(res, title="Text Classification Failed")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### User-Selected Category Override")
        override_opts = ["Keep Model Outcome", *CLASSIFICATION_OUTCOMES]
        cur_override = st.session_state.get("classification_manual_override")
        idx = override_opts.index(cur_override) if cur_override in override_opts else 0
        override_choice = st.selectbox(
            "Manual category for subsequent indexing / analysis workflows",
            options=override_opts,
            index=idx,
            key="cls_manual_override_select",
            help="Distinct from Stage 1 ML prediction. Applied only when explicitly chosen by you in downstream workflows.",
        )
        if override_choice == "Keep Model Outcome":
            st.session_state["classification_manual_override"] = None
        else:
            st.session_state["classification_manual_override"] = override_choice
            render_error_box(
                title="User-Selected Category Override Active (Non-Model)",
                message=(
                    f"You manually selected '{override_choice}' for subsequent workflows. "
                    "This user selection is separate from Stage 1 model predictions and does not represent ML confidence."
                ),
                tone="info",
            )

    with right_col:
        st.markdown("#### Classification Result")
        single = st.session_state.get("cls_single_result")
        batch = st.session_state.get("cls_batch_result")

        if single:
            pred_label = str(single.get("predicted_label", "Unknown"))
            accepted = bool(single.get("accepted"))
            manual_rev = bool(single.get("manual_review_recommended"))
            rev_status = str(single.get("review_status", ""))
            cand = single.get("candidate_known_class")
            conf = single.get("confidence")
            margin = single.get("probability_margin")
            reasons = list(single.get("rejection_reasons") or [])
            user_ovr = st.session_state.get("classification_manual_override")

            tone = "success" if (accepted and not manual_rev) else ("warning" if accepted else "error")
            conf_str = f"{float(conf) * 100:.1f}%" if conf is not None else "N/A (Rejected)"
            margin_str = f"{float(margin) * 100:.1f}%" if margin is not None else "N/A"
            pages_str = str(single.get("page_count")) if single.get("page_count") is not None else "Text"

            cat_icon, cat_color = category_icon_style(pred_label)
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.85rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                        <div style="display:flex;align-items:center;gap:0.65rem;">
                          <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);width:40px;height:40px;">
                            {lucide_icon(cat_icon, size=20, color=cat_color)}
                          </span>
                          <div>
                            <div style="font-size:0.74rem;font-weight:700;color:var(--ds-text-secondary);">MODEL PREDICTION</div>
                            <div style="font-size:1.35rem;font-weight:800;">{escape_html(pred_label)}</div>
                          </div>
                        </div>
                        {status_badge_html(rev_status or ("Accepted" if accepted else "Unknown Rejected"), tone=tone, dot=True)}
                      </div>
                      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.55rem;font-size:0.82rem;margin-bottom:0.65rem;">
                        <div><strong>Candidate Class:</strong> {escape_html(str(cand or "None"))}</div>
                        <div><strong>Estimated Score:</strong> {escape_html(conf_str)}</div>
                        <div><strong>Probability Margin:</strong> {escape_html(margin_str)}</div>
                        <div><strong>Extraction:</strong> {escape_html(str(single.get("extraction_method", "n/a")))} ({escape_html(pages_str)})</div>
                        <div><strong>Model Version:</strong> {escape_html(str(single.get("model_version", "v2")))}</div>
                        <div><strong>Latency:</strong> {escape_html(str(single.get("processing_time_ms", 0)))} ms</div>
                      </div>
                      {f"<div style='font-size:0.80rem;color:#B45309;margin-top:0.35rem;'><strong>Rejection / Review Reasons:</strong> {escape_html(', '.join(reasons))}</div>" if reasons else ""}
                      {f"<div style='margin-top:0.5rem;'>{status_badge_html(f'User Override Selected: {user_ovr}', tone='accent')}</div>" if user_ovr else ""}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            if not accepted:
                render_error_box(
                    title="Unknown / Unsupported Document Rejected",
                    message=(
                        "Stage 1 rejected forced categorization cleanly because confidence, margin, or training domain "
                        "similarity fell below safety thresholds. Select a manual category override on the left if needed."
                    ),
                    tone="warning",
                )
            elif manual_rev:
                render_error_box(
                    title="Manual Review Recommended",
                    message="Model suggested a category, but borderline margin or familiarity signals require human verification.",
                    tone="warning",
                )

            render_quality_and_structural_advisories(
                ocr_quality_report=single.get("ocr_quality_report"),
                extraction_quality_flags=single.get("extraction_quality_flags"),
                structural_conflict_detected=bool(single.get("structural_conflict_detected")),
                conflicting_evidence=single.get("conflicting_evidence"),
                structural_advisory_note=single.get("structural_advisory_note"),
                structural_assessment=single.get("structural_assessment"),
                manual_review_recommended=manual_rev,
                expander_title="Technical Quality & Classification Details",
            )

            st.caption(str(single.get("confidence_disclaimer") or ""))
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            st.markdown("#### Classifier Diagnostic Metrics")
            bars = _build_real_score_bars(single)
            if bars:
                render_confidence_probability_chart(bars)
            else:
                render_empty_state(
                    title="No Class Scores Returned",
                    description="Rejected Unknown outcomes omit candidate probability scores to avoid false certainty.",
                    icon="info",
                    badge="Rejected Outcome",
                )
        else:
            render_empty_state(
                title="No Classification Run Executed",
                description="Upload a file or submit raw text to view real Stage 1 V2 predictions, scores, and Unknown checks.",
                icon="file-check",
                badge="Awaiting Backend Execution",
            )
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            render_confidence_probability_chart(None)

        if batch:
            st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
            st.markdown("#### Batch Classification Summary")
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.65rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                        <strong>Status: {escape_html(str(batch.get("status", "")))}</strong>
                        {status_badge_html(f"{batch.get('accepted_count', 0)} accepted / {batch.get('unknown_count', 0)} unknown / {batch.get('failed_count', 0)} failed", tone="primary")}
                      </div>
                      <div style="font-size:0.78rem;color:var(--ds-text-secondary);">
                        Processed {escape_html(str(batch.get("successfully_processed_count", 0)))} of {escape_html(str(batch.get("total_documents", 0)))} file(s) in {escape_html(str(batch.get("total_processing_time_ms", 0)))} ms.
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            for item in batch.get("results", []):
                fname = escape_html(str(item.get("filename") or f"Item {item.get('index')}"))
                if item.get("status") == "success":
                    lbl = str(item.get("predicted_label", "Unknown"))
                    cval = item.get("confidence")
                    c_txt = f"{float(cval) * 100:.1f}%" if cval is not None else "Unknown/Rejected"
                    st.markdown(
                        clean_html(
                            f"""
                            <div class="ds-card" style="padding:0.6rem 0.9rem;margin-bottom:0.4rem;display:flex;justify-content:space-between;align-items:center;">
                              <span style="font-size:0.84rem;font-weight:600;">{fname}</span>
                              {status_badge_html(f"{lbl} ({c_txt})", tone="success" if item.get("accepted") else "warning")}
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    render_error_box(
                        title=f"{fname} — Failed ({item.get('error_code', 'ERROR')})",
                        message=str(item.get("error_message") or "Processing failed."),
                        tone="error",
                    )

        model_ver = escape_html((snapshot.model_info or {}).get("active_model_version", "v2"))
        st.caption(f"Active Stage 1 classifier metadata: {model_ver}. Model confidence is an estimated baseline score, not guaranteed accuracy.")
