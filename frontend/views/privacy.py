"""Page D: Privacy Protection & Text-Level PII Masking workspace connected to Stage 2 APIs."""

from __future__ import annotations

import streamlit as st

from frontend.components import (
    render_consolidated_notices,
    render_empty_state,
    render_entity_breakdown_pills,
    render_error_box,
    render_page_header,
    render_pii_breakdown_chart,
    render_quality_and_structural_advisories,
    render_upload_area,
    status_badge_html,
)
from frontend.config import (
    MASKING_MODES,
    PAGE_MAP,
    PII_CANONICAL_CATEGORIES,
    PII_INDIAN_SUBTYPES,
)
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import build_highlighted_pii_html, clean_html, escape_html
from frontend.utils.state import invalidate_dashboard_cache
from frontend.views.privacy_redaction import (
    clear_redaction_working_state,
    render_document_redaction_workspace,
)


def render_privacy_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render Stage 2 Text Privacy Protection and Local PDF/Image Permanent Redaction."""
    pii_diag = snapshot.services.get("pii")
    pii_ready = bool(pii_diag and pii_diag.reachable and pii_diag.status_code == 200)
    render_page_header(
        PAGE_MAP["privacy"],
        right_badge_label="Stage 2 PII Ready" if pii_ready else "PII Service Unavailable",
        right_badge_tone="success" if pii_ready else "warning",
    )

    mode_view = (
        st.segmented_control(
            "Privacy Protection Mode",
            options=["Text Privacy Protection", "Document Redaction (PDF & Image)"],
            default="Text Privacy Protection",
            key="privacy_mode_selector",
        )
        or "Text Privacy Protection"
    )
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    if mode_view == "Document Redaction (PDF & Image)":
        render_document_redaction_workspace(snapshot, pii_ready)
        return

    render_error_box(
        title="Important Distinction: Character-Level Text Masking vs. Permanent PDF Redaction",
        message=(
            "Text Privacy Protection performs character-level text masking on extracted strings without altering "
            "source files. Switch to Document Redaction (PDF & Image) above for permanent black-box PDF/image scrubbing."
        ),
        tone="warning",
        icon="alert-triangle",
    )

    col_left, col_right = st.columns([1.0, 1.05], gap="large")

    # Reset widget-bound inputs cleanly BEFORE instantiating text_area / file_uploader
    if st.session_state.pop("_privacy_clear_requested", False):
        st.session_state["privacy_text_draft"] = ""
        st.session_state["privacy_upload_nonce"] = int(st.session_state.get("privacy_upload_nonce", 0)) + 1

    with col_left:
        st.markdown("#### Input Source & Masking Configuration")
        tab_text, tab_upload = st.tabs(["Raw Text Input", "Upload Document"])
        with tab_text:
            text_val = st.text_area(
                "Text to scan and mask",
                height=170,
                max_chars=100_000,
                placeholder="Paste text containing personal names, emails, phones, Aadhaar, PAN, or UPI IDs...",
                key="privacy_text_draft",
            )
        with tab_upload:
            upload_nonce = int(st.session_state.get("privacy_upload_nonce", 0))
            uploaded = render_upload_area(
                key=f"privacy_upload_file_{upload_nonce}",
                label="Upload PDF/Image for extraction + Stage 2 PII masking (/documents/process)",
            )

        mode_options = [m[0] for m in MASKING_MODES]
        mode_labels = {m[0]: m[1] for m in MASKING_MODES}
        mode_descs = {m[0]: m[2] for m in MASKING_MODES}
        selected_mode = st.selectbox(
            "Masking Mode",
            options=mode_options,
            format_func=lambda k: f"{mode_labels[k]} ({k})",
            key="privacy_mask_mode",
        )
        st.caption(mode_descs[selected_mode])

        with st.expander("Entity Categories & Detector Profile", expanded=False):
            prefs = st.session_state.get("privacy_preferences") or {}
            prof_opts = ["hybrid_document_aware", "hybrid_default", "neural_fallback"]
            default_prof = str(prefs.get("detection_profile", "hybrid_document_aware"))
            prof_idx = prof_opts.index(default_prof) if default_prof in prof_opts else 0
            selected_profile = st.selectbox(
                "Detection Profile",
                options=prof_opts,
                index=prof_idx,
                key="privacy_profile_select",
            )
            cat_filter = st.multiselect(
                "Canonical Categories & Indian Subtypes (empty = all)",
                options=[*PII_CANONICAL_CATEGORIES, *PII_INDIAN_SUBTYPES],
                key="privacy_cat_filter",
            )
            include_indian = st.checkbox(
                "Enable Indian PII Rules (AADHAAR, PAN, UPI_ID)",
                value=bool(prefs.get("include_indian_pii", True)),
                key="privacy_indian_toggle",
            )

        eff_profile = "hybrid_document_aware" if selected_profile == "neural_fallback" else selected_profile
        use_neural_only = selected_profile == "neural_fallback"

        st.markdown(
            clean_html(
                f"""
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin:0.5rem 0 0.85rem;">
                  {"".join(status_badge_html(c, tone="secondary") for c in PII_INDIAN_SUBTYPES)}
                  {status_badge_html("9 Canonical Types", tone="primary")}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        has_text = bool((text_val or "").strip())
        if st.button(
            "Mask Sensitive Text",
            key="privacy_mask_btn",
            type="primary",
            width="stretch",
            wrap=True,
            disabled=(not pii_ready),
        ):
            if not has_text:
                render_error_box(title="Text Required", message="Enter text in Raw Text Input before masking.", tone="warning")
            else:
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_process_result"] = None
                with st.spinner(f"Applying {selected_mode} masking on Stage 2 DistilBERT + hybrid detector..."):
                    res = api_client().mask_pii(
                        auth_token=require_token(),
                        text=text_val,
                        mode=selected_mode,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                    )
                if res.ok:
                    st.session_state["pii_mask_result"] = res.data
                    st.session_state["pii_detect_result"] = None
                    st.session_state["pii_process_result"] = None
                    st.session_state["pii_last_input_text"] = text_val
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="PII Masking Failed")
        if st.button(
            "Detect PII Metadata Only",
            key="privacy_detect_btn",
            type="secondary",
            width="stretch",
            wrap=True,
            disabled=(not pii_ready),
        ):
            if not has_text:
                render_error_box(title="Text Required", message="Enter text in Raw Text Input before scanning.", tone="warning")
            else:
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_process_result"] = None
                with st.spinner("Scanning text for PII entities (metadata only)..."):
                    res = api_client().detect_pii(
                        auth_token=require_token(),
                        text=text_val,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                    )
                if res.ok:
                    st.session_state["pii_detect_result"] = res.data
                    st.session_state["pii_mask_result"] = None
                    st.session_state["pii_process_result"] = None
                    st.session_state["pii_last_input_text"] = text_val
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="PII Detection Failed")

        if st.button(
            "Extract, Classify & Mask Uploaded Document",
            key="privacy_process_doc_btn",
            type="primary",
            width="stretch",
            disabled=(uploaded is None or not pii_ready),
        ):
            up_err = validate_upload_limits([uploaded])
            if up_err:
                render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
            else:
                st.session_state["pii_process_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_last_input_text"] = ""
                with st.spinner("Extracting document text, classifying (Stage 1), and masking PII (Stage 2)..."):
                    res = api_client().process_document(
                        auth_token=require_token(),
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        mime_type=uploaded.type or guess_upload_mime(uploaded.name),
                        mode=selected_mode,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                    )
                if res.ok:
                    st.session_state["pii_process_result"] = res.data
                    st.session_state["pii_mask_result"] = None
                    st.session_state["pii_detect_result"] = None
                    st.session_state["pii_last_input_text"] = ""
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="Document PII Processing Failed")

        if st.button(
            "Clear Sensitive Working Text & Results",
            key="privacy_clear_all_btn",
            type="secondary",
            width="stretch",
        ):
            st.session_state["_privacy_clear_requested"] = True
            st.session_state["pii_detect_result"] = None
            st.session_state["pii_mask_result"] = None
            st.session_state["pii_process_result"] = None
            st.session_state["pii_last_input_text"] = ""
            clear_redaction_working_state(call_backend_delete=True)
            st.rerun()

    with col_right:
        st.markdown("#### PII Detection & Comparison Panel")
        det_res = st.session_state.get("pii_detect_result")
        mask_res = st.session_state.get("pii_mask_result")
        proc_res = st.session_state.get("pii_process_result")

        active_pii = None
        cls_summary = None
        if proc_res:
            active_pii = proc_res.get("pii_masking") or {}
            cls_summary = proc_res.get("classification")
        elif mask_res:
            active_pii = mask_res
        elif det_res:
            active_pii = det_res

        if active_pii:
            total_det = int(active_pii.get("total_detected_entities", 0))
            total_masked = int(active_pii.get("total_masked_entities", total_det if mask_res or proc_res else 0))
            uncertain = int(active_pii.get("uncertain_detections", 0))
            review_req = bool(active_pii.get("review_required", False))
            review_reasons = list(active_pii.get("review_reasons") or [])
            counts = dict(active_pii.get("entity_counts_by_category") or {})
            indian_counts = {
                k: int(v)
                for k, v in (active_pii.get("supplemental_indian_pii_counts") or {}).items()
                if int(v) > 0
            }
            entities_meta = list(active_pii.get("entities_metadata") or active_pii.get("entities") or [])
            masked_text = active_pii.get("masked_text")

            cls_line = ""
            if cls_summary:
                cls_line = (
                    f"<div style='margin-bottom:0.45rem;font-size:0.82rem;'>"
                    f"<strong>Document ({escape_html(str(proc_res.get('filename', '')))}):</strong> "
                    f"{escape_html(str(cls_summary.get('predicted_label', 'Unknown')))} "
                    f"({escape_html(str(proc_res.get('extraction_method', '')))} • {escape_html(str(proc_res.get('page_count', 1)))} page(s))"
                    f"</div>"
                )

            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.85rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.55rem;">
                        <div style="font-weight:800;font-size:1.05rem;">
                          {total_det} Detected • {total_masked if (mask_res or proc_res) else 0} Masked
                        </div>
                        {status_badge_html("Manual Review Recommended" if review_req else "No Low-Confidence Flags", tone="warning" if review_req else "success", dot=True)}
                      </div>
                      {cls_line}
                      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.45rem;font-size:0.82rem;">
                        <div><strong>Uncertain Spans:</strong> {uncertain}</div>
                        <div><strong>Profile:</strong> {escape_html(str(active_pii.get("detection_mode", "n/a")))}</div>
                        <div><strong>Mode:</strong> {escape_html(str(active_pii.get("mode", "detect_only")))}</div>
                        <div><strong>Latency:</strong> {escape_html(str(active_pii.get("processing_time_ms", 0)))} ms</div>
                      </div>
                      {f"<div style='margin-top:0.5rem;font-size:0.78rem;color:#B45309;'><strong>Review Reasons:</strong> {escape_html(', '.join(review_reasons))}</div>" if review_reasons else ""}
                      {f"<div style='margin-top:0.45rem;font-size:0.78rem;'><strong>Indian Subtypes:</strong> {escape_html(', '.join(f'{k}: {v}' for k, v in indian_counts.items()))}</div>" if indian_counts else ""}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            render_entity_breakdown_pills(entities_meta)
            if proc_res:
                cls_info = cls_summary or {}
                render_quality_and_structural_advisories(
                    ocr_quality_report=proc_res.get("ocr_quality_report"),
                    extraction_quality_flags=proc_res.get("extraction_quality_flags"),
                    structural_conflict_detected=bool(cls_info.get("structural_conflict_detected")),
                    conflicting_evidence=cls_info.get("conflicting_evidence"),
                    structural_advisory_note=cls_info.get("structural_advisory_note"),
                    structural_assessment=cls_info.get("structural_assessment"),
                    manual_review_recommended=bool(cls_info.get("manual_review_recommended", review_req)),
                    expander_title="Technical OCR & Classification Details",
                )
            tab_comp, tab_hi, tab_chart, tab_warn = st.tabs(
                ["Masked Output & Export", "Highlighted Spans", "Category Breakdown", "Warnings & Span Metadata"]
            )

            with tab_comp:
                last_src = st.session_state.get("pii_last_input_text") or ""
                req_tag = str(
                    (proc_res or mask_res or det_res or {}).get("request_id") or "active"
                )[:16]
                if last_src:
                    view_mode = st.segmented_control(
                        "Comparison View Layout",
                        options=["Side-by-Side", "Full-Width Stacked"],
                        default="Side-by-Side",
                        key=f"privacy_cmp_layout_{req_tag}",
                    )
                    if view_mode == "Full-Width Stacked":
                        st.text_area(
                            "Original Working Text",
                            value=last_src,
                            height=150,
                            disabled=True,
                            key=f"privacy_orig_preview_{req_tag}",
                        )
                        st.text_area(
                            "Masked Output Text",
                            value=masked_text if masked_text is not None else "(Detect-only scan; run Mask Sensitive Text to generate redacted output.)",
                            height=150,
                            disabled=True,
                            key=f"privacy_masked_preview_{req_tag}",
                        )
                    else:
                        c_orig, c_mask = st.columns(2)
                        with c_orig:
                            st.text_area(
                                "Original Working Text",
                                value=last_src,
                                height=180,
                                disabled=True,
                                key=f"privacy_orig_preview_{req_tag}",
                            )
                        with c_mask:
                            st.text_area(
                                "Masked Output Text",
                                value=masked_text if masked_text is not None else "(Detect-only scan; run Mask Sensitive Text to generate redacted output.)",
                                height=180,
                                disabled=True,
                                key=f"privacy_masked_preview_{req_tag}",
                            )
                elif masked_text is not None:
                    st.text_area(
                        "Masked Document Text",
                        value=masked_text,
                        height=200,
                        disabled=True,
                        key=f"privacy_masked_doc_preview_{req_tag}",
                    )

                if masked_text is not None:
                    with st.expander("Copyable Masked Text Block", expanded=False):
                        st.code(masked_text, language="text")
                    dl_stem = str((proc_res or {}).get("filename") or "masked_output")
                    st.download_button(
                        "Download Masked Text (.txt)",
                        data=masked_text.encode("utf-8"),
                        file_name=f"{dl_stem}_masked.txt" if proc_res else "masked_output.txt",
                        mime="text/plain",
                        width="stretch",
                        key=f"privacy_download_btn_{req_tag}",
                    )

            with tab_hi:
                last_src = st.session_state.get("pii_last_input_text") or ""
                if det_res and last_src:
                    st.caption("Original input with detected PII span offsets highlighted safely (HTML-escaped):")
                    st.markdown(build_highlighted_pii_html(last_src, entities_meta, use_masked_offsets=False), unsafe_allow_html=True)
                elif masked_text is not None:
                    st.caption("Masked output with replacement offsets highlighted safely (HTML-escaped):")
                    st.markdown(build_highlighted_pii_html(masked_text, entities_meta, use_masked_offsets=True), unsafe_allow_html=True)
                else:
                    render_empty_state(
                        title="No Highlight Spans Available",
                        description="Submit raw text or upload a document to highlight entity positions.",
                        icon="shield-check",
                    )

            with tab_chart:
                merged_counts = dict(counts)
                for k, v in indian_counts.items():
                    if v > 0 and k not in merged_counts:
                        merged_counts[k] = v
                render_pii_breakdown_chart(merged_counts)

            with tab_warn:
                warns = active_pii.get("pii_warnings") or []
                if warns:
                    render_consolidated_notices(warns, title="Stage 2 Privacy Advisories", tone="warning")
                if entities_meta:
                    import pandas as pd

                    span_rows = [
                        {
                            "Entity Category": str(e.get("subtype") or e.get("label") or e.get("entity_type") or "UNKNOWN"),
                            "Base Type": str(e.get("label") or "UNKNOWN"),
                            "Confidence": round(float(e.get("confidence", 0.0)), 3) if e.get("confidence") is not None else "n/a",
                            "Detection Method": str(e.get("detection_method") or e.get("source") or "detector"),
                            "Review Flag": "Yes" if e.get("review_required") else "No",
                        }
                        for e in entities_meta
                    ]
                    st.caption(f"Span metadata ({len(entities_meta)} item(s); raw PII substrings omitted):")
                    st.dataframe(
                        pd.DataFrame(span_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Detected PII entity metadata summary without raw sensitive substrings",
                    )
                    with st.expander("Advanced Technical Details (Raw Span Metadata JSON)", expanded=False):
                        st.json(entities_meta)
        else:
            render_empty_state(
                title="No PII Scan Results Loaded",
                description="Run text detection, text masking, or uploaded document processing to view actual entity counts and masked text.",
                icon="shield-check",
                badge="Zero Spans Processed",
            )
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            render_pii_breakdown_chart(None)
