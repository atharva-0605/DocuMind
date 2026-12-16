"""Reusable DocuMind card, banner, badge, skeleton, and structured result components."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

import streamlit as st

from frontend.components.icons import category_icon_style, lucide_icon
from frontend.config import ANIMATIONS_DIR
from frontend.utils.formatting import clean_html, escape_html


def render_hero_banner(
    *,
    eyebrow: str,
    title: str,
    description: str,
    eyebrow_icon: str = "sparkles",
    right_badge: str | None = None,
) -> None:
    """Render an animated light-gradient SaaS hero banner."""
    badge_html = (
        f'<div style="margin-top:0.85rem;">{status_badge_html(right_badge, tone="primary")}</div>'
        if right_badge
        else ""
    )
    st.markdown(
        clean_html(
            f"""
            <div class="ds-hero">
              <div class="ds-hero-eyebrow">
                {lucide_icon(eyebrow_icon, size=14, color="#6366F1")}
                <span>{escape_html(eyebrow)}</span>
              </div>
              <h2 class="ds-hero-title">{escape_html(title)}</h2>
              <p class="ds-hero-desc">{escape_html(description)}</p>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def status_badge_html(label: str, *, tone: str = "neutral", dot: bool = False) -> str:
    """Build a crisp pill status badge using centralized palette classes."""
    tone_cls = (
        tone
        if tone in {"primary", "secondary", "accent", "success", "warning", "error", "neutral"}
        else "neutral"
    )
    dot_cls = tone if tone in {"success", "warning", "error"} else "neutral"
    dot_html = f'<span class="ds-dot ds-dot-{dot_cls}"></span>' if dot else ""
    return f'<span class="ds-badge ds-badge-{tone_cls}">{dot_html}{escape_html(label)}</span>'


def render_status_badge(label: str, *, tone: str = "neutral", dot: bool = False) -> None:
    """Render a standalone status pill badge."""
    st.markdown(status_badge_html(label, tone=tone, dot=dot), unsafe_allow_html=True)


def render_section_heading(
    title: str,
    *,
    icon: str = "layers",
    badge: str | None = None,
    badge_tone: str = "neutral",
) -> None:
    """Render a compact SaaS section heading with optional status pill."""
    badge_html = status_badge_html(badge, tone=badge_tone) if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-section-head">
              <div class="ds-section-title">
                {lucide_icon(icon, size=17, color="#6366F1")}
                <span>{escape_html(title)}</span>
              </div>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_stat_cards(items: Sequence[dict[str, Any]]) -> None:
    """Render responsive metric cards in equal columns."""
    if not items:
        return
    cols = st.columns(len(items))
    tone_colors = {
        "primary": ("rgba(99,102,241,0.12)", "#6366F1"),
        "secondary": ("rgba(139,92,246,0.12)", "#8B5CF6"),
        "accent": ("rgba(14,165,233,0.12)", "#0EA5E9"),
        "success": ("rgba(16,185,129,0.12)", "#10B981"),
        "warning": ("rgba(245,158,11,0.12)", "#F59E0B"),
        "error": ("rgba(239,68,68,0.12)", "#EF4444"),
    }
    for col, item in zip(cols, items):
        tone = str(item.get("tone", "primary"))
        bg, fg = tone_colors.get(tone, tone_colors["primary"])
        icon_name = str(item.get("icon", "activity"))
        with col:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-stat-card">
                      <div class="ds-stat-top">
                        <span class="ds-stat-label">{escape_html(item.get("label", ""))}</span>
                        <span class="ds-stat-icon" style="background:{bg};">
                          {lucide_icon(icon_name, size=17, color=fg)}
                        </span>
                      </div>
                      <div class="ds-stat-value">{escape_html(item.get("value", "0"))}</div>
                      <div class="ds-stat-caption">{escape_html(item.get("caption", ""))}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )


def render_feature_card(
    *,
    title: str,
    description: str,
    icon: str = "sparkles",
    badge: str | None = None,
    badge_tone: str = "neutral",
    accent_color: str = "#6366F1",
) -> None:
    """Render a layered feature card with icon, title, description, and optional badge."""
    badge_block = f'<div style="margin-top:0.75rem;">{status_badge_html(badge, tone=badge_tone)}</div>' if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card" style="height:100%;">
              <div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.55rem;">
                <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);">
                  {lucide_icon(icon, size=18, color=accent_color)}
                </span>
                <h4 style="margin:0;font-size:1.0rem;font-weight:700;">{escape_html(title)}</h4>
              </div>
              <p style="margin:0;font-size:0.86rem;color:var(--ds-text-secondary);line-height:1.5;">
                {escape_html(description)}
              </p>
              {badge_block}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_empty_state(
    *,
    title: str,
    description: str,
    icon: str = "folder-search",
    badge: str | None = None,
) -> None:
    """Render a polished empty state without fabricating sample data."""
    badge_html = f'<div style="margin-top:0.85rem;">{status_badge_html(badge, tone="neutral")}</div>' if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-empty-state">
              <div class="ds-empty-icon">{lucide_icon(icon, size=22, color="#6366F1")}</div>
              <h4 class="ds-empty-title">{escape_html(title)}</h4>
              <p class="ds-empty-desc">{escape_html(description)}</p>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_error_box(
    *,
    title: str,
    message: str,
    tone: str = "error",
    icon: str | None = None,
) -> None:
    """Render an accessible styled error, warning, info, or success callout."""
    default_icons = {
        "error": ("x-circle", "#DC2626"),
        "warning": ("alert-triangle", "#D97706"),
        "info": ("info", "#0284C7"),
        "success": ("check-circle", "#059669"),
    }
    eff_icon, fg = default_icons.get(tone, default_icons["info"])
    chosen_icon = icon or eff_icon
    st.markdown(
        clean_html(
            f"""
            <div class="ds-alert ds-alert-{escape_html(tone)}">
              <div style="margin-top:1px;">{lucide_icon(chosen_icon, size=18, color=fg)}</div>
              <div style="min-width:0;flex:1;">
                <div style="font-weight:700;margin-bottom:0.15rem;">{escape_html(title)}</div>
                <div style="overflow-wrap:anywhere;">{escape_html(message)}</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_consolidated_notices(
    notices: Iterable[Any],
    *,
    title: str = "Privacy & Grounding Notices",
    tone: str = "warning",
) -> None:
    """Deduplicate repeated notices and render them once in a clean consolidated callout."""
    seen: list[str] = []
    for raw in notices:
        txt = str(raw or "").strip()
        if txt and txt not in seen:
            seen.append(txt)
    if not seen:
        return
    if len(seen) == 1:
        render_error_box(title=title, message=seen[0], tone=tone)
        return
    bullets = "".join(f"<li style='margin-bottom:0.25rem;'>{escape_html(item)}</li>" for item in seen)
    icon_name = "alert-triangle" if tone == "warning" else "info"
    fg = "#D97706" if tone == "warning" else "#0284C7"
    st.markdown(
        clean_html(
            f"""
            <div class="ds-alert ds-alert-{escape_html(tone)}">
              <div style="margin-top:1px;">{lucide_icon(icon_name, size=18, color=fg)}</div>
              <div style="min-width:0;flex:1;">
                <div style="font-weight:700;margin-bottom:0.35rem;">{escape_html(title)}</div>
                <ul style="margin:0;padding-left:1.15rem;line-height:1.45;">{bullets}</ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_skeleton_block(*, lines: int = 3) -> None:
    """Render lightweight CSS shimmer skeleton lines for async UI states."""
    widths = ["42%", "88%", "74%", "92%", "60%"]
    rows = "".join(
        f'<div class="ds-skeleton" style="height:13px;width:{widths[i % len(widths)]};margin-bottom:0.55rem;"></div>'
        for i in range(max(1, lines))
    )
    st.markdown(
        f'<div class="ds-card">{rows}</div>',
        unsafe_allow_html=True,
    )


def render_ai_processing_indicator(
    *,
    label: str = "Pipeline Ready (Standby)",
    progress_percent: int = 0,
    tone: str = "primary",
) -> None:
    """Render lightweight animated SVG pulse + status-aware gradient progress track."""
    svg_path = ANIMATIONS_DIR / "pipeline_pulse.svg"
    pulse_svg = svg_path.read_text(encoding="utf-8").strip() if svg_path.is_file() else ""
    pct = max(0, min(100, int(progress_percent)))
    tone_cfg = {
        "success": ("check-circle", "#059669", "ds-progress-fill ds-progress-fill-success", "#065F46", False),
        "error": ("x-circle", "#DC2626", "ds-progress-fill ds-progress-fill-error", "#991B1B", False),
        "warning": ("alert-triangle", "#D97706", "ds-progress-fill ds-progress-fill-warning", "#92400E", False),
        "neutral": ("info", "#475569", "ds-progress-fill ds-progress-fill-neutral", "#334155", False),
        "primary": ("cpu", "#6366F1", "ds-progress-fill", "var(--ds-text-primary)", True),
    }.get(tone, ("cpu", "#6366F1", "ds-progress-fill", "var(--ds-text-primary)", True))
    icon_name, icon_color, fill_cls, label_color, show_pulse = tone_cfg
    pulse_html = f'<div style="max-width:155px;">{pulse_svg}</div>' if (show_pulse and pulse_svg) else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-glass">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.55rem;">
                <div style="display:flex;align-items:center;gap:0.5rem;">
                  {lucide_icon(icon_name, size=17, color=icon_color)}
                  <span style="font-weight:700;font-size:0.86rem;color:{label_color};">{escape_html(label)}</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.55rem;">
                  <span style="font-size:0.76rem;font-weight:700;color:{icon_color};">{pct}%</span>
                  {pulse_html}
                </div>
              </div>
              <div class="ds-progress-track">
                <div class="{fill_cls}" style="width:{pct}%;"></div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_document_card(
    *,
    title: str,
    category: str,
    subtitle: str,
    status_label: str = "Indexed",
    status_tone: str = "success",
    extra_badges: Sequence[tuple[str, str]] = (),
    selected: bool = False,
) -> None:
    """Render a consistent document summary card with category icon and metadata pills."""
    icon_name, accent = category_icon_style(category)
    border_style = "border:1.5px solid #6366F1;box-shadow:var(--ds-shadow-md);" if selected else ""
    extra_html = "".join(status_badge_html(lbl, tone=tn) for lbl, tn in extra_badges if lbl)
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card" style="{border_style}">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap;">
                <div style="display:flex;align-items:center;gap:0.65rem;min-width:0;flex:1;">
                  <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);">
                    {lucide_icon(icon_name, size=17, color=accent)}
                  </span>
                  <div style="min-width:0;flex:1;">
                    <div style="font-weight:700;font-size:0.93rem;overflow-wrap:anywhere;">{escape_html(title)}</div>
                    <div style="font-size:0.78rem;color:var(--ds-text-secondary);overflow-wrap:anywhere;">{escape_html(subtitle)}</div>
                  </div>
                </div>
                {status_badge_html(status_label, tone=status_tone)}
              </div>
              <div style="margin-top:0.75rem;display:flex;flex-wrap:wrap;gap:0.35rem;">
                {status_badge_html(category, tone="primary")}
                {extra_html}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def entity_category_tone(entity_type: str | None) -> str:
    """Map PII entity categories to consistent visual badge tones."""
    norm = str(entity_type or "").upper()
    if any(k in norm for k in ("PAN", "AADHAAR", "PASSPORT", "SSN", "TAX", "GOV", "LICENSE")):
        return "error"
    if any(k in norm for k in ("CARD", "BANK", "ACCOUNT", "IBAN", "IFSC", "UPI", "FINANC")):
        return "warning"
    if any(k in norm for k in ("EMAIL", "PHONE", "URL", "IP")):
        return "accent"
    if any(k in norm for k in ("PERSON", "NAME")):
        return "primary"
    if any(k in norm for k in ("ORG", "LOCATION", "ADDRESS", "DATE")):
        return "secondary"
    return "neutral"


def render_entity_breakdown_pills(
    entities_metadata: Sequence[Mapping[str, Any]],
    *,
    title: str = "Detected Entity Breakdown",
) -> None:
    """Summarize real detected PII entities as color-coded category pills."""
    if not entities_metadata:
        return
    counts: dict[str, int] = {}
    masked_counts: dict[str, int] = {}
    for ent in entities_metadata:
        etype = str(
            ent.get("subtype")
            or ent.get("label")
            or ent.get("entity_type")
            or ent.get("category")
            or "UNKNOWN"
        )
        counts[etype] = counts.get(etype, 0) + 1
        if ent.get("masked", True):
            masked_counts[etype] = masked_counts.get(etype, 0) + 1
    pills = []
    for etype, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        tone = entity_category_tone(etype)
        mc = masked_counts.get(etype, 0)
        label = f"{etype}: {cnt}" if mc == cnt else f"{etype}: {mc}/{cnt} masked"
        pills.append(status_badge_html(label, tone=tone))
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-static" style="margin-bottom:0.75rem;">
              <div style="font-weight:700;font-size:0.84rem;margin-bottom:0.5rem;color:var(--ds-text-primary);">
                {escape_html(title)}
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                {"".join(pills)}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


_MONETARY_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "subtotal",
        "tax",
        "tax_amount",
        "discount",
        "discount_amount",
        "total_amount",
        "amount_due",
        "amount_paid",
        "outstanding_balance",
        "unit_price",
        "amount",
        "fee",
    }
)
_CURRENCY_SYMBOLS: dict[str, str] = {
    "INR": "₹",
    "RS": "₹",
    "RS.": "₹",
    "RUPEES": "₹",
    "₹": "₹",
    "USD": "$",
    "US$": "$",
    "$": "$",
    "EUR": "€",
    "€": "€",
    "GBP": "£",
    "£": "£",
}


def _group_indian_integer(int_digits: str) -> str:
    if len(int_digits) <= 3:
        return int_digits
    last3 = int_digits[-3:]
    rem = int_digits[:-3]
    groups: list[str] = []
    while len(rem) > 2:
        groups.append(rem[-2:])
        rem = rem[:-2]
    if rem:
        groups.append(rem)
    groups.reverse()
    return ",".join(groups) + "," + last3


def format_monetary_value(val: Any, *, currency: str | None = None) -> str:
    """Format finite numeric amounts using the document's actual currency and digit grouping without fabricating values."""
    if val is None or val == "" or isinstance(val, (bool, list, dict)):
        return _format_field_value(val)
    raw = str(val).strip()
    if not raw or (raw.startswith("[") and raw.endswith("]")):
        return _format_field_value(val)

    cleaned = re.sub(r"^[\s$\u20b9\u20ac\u00a3]+|[\s]+$", "", raw).replace(",", "")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return _format_field_value(val)
    if not dec.is_finite():
        return _format_field_value(val)

    sign = "-" if cleaned.startswith("-") else ""
    unsigned = cleaned[1:] if cleaned.startswith(("-", "+")) else cleaned
    if "." in unsigned:
        int_part, frac_part = unsigned.split(".", 1)
        frac_str = "." + frac_part
    else:
        int_part, frac_str = unsigned, ""
    int_part = int_part or "0"

    cur_raw = str(currency or "").strip()
    cur_norm = cur_raw.upper()
    sym = _CURRENCY_SYMBOLS.get(cur_norm)
    use_indian = cur_norm in {"INR", "RS", "RS.", "RUPEES", "₹"}
    grouped_int = _group_indian_integer(int_part) if use_indian else f"{int(int_part):,}"
    num_str = f"{grouped_int}{frac_str}"

    if sym:
        return f"{sign}{sym}{num_str}"
    if cur_raw and not (cur_raw.startswith("[") and cur_raw.endswith("]")):
        return f"{sign}{cur_raw} {num_str}"
    return f"{sign}{num_str}"


def _humanize_validation_field_name(raw_name: str) -> str:
    """Convert internal validation paths such as line_items[0].amount into readable labels."""
    text = str(raw_name or "").strip()
    m = re.match(
        r"^(line[\s_]+items|items[\s_]+or[\s_]+fees)\[(\d+)\](?:\.([A-Za-z0-9_\s]+))?$",
        text,
        re.IGNORECASE,
    )
    if m:
        kind_raw = m.group(1).lower().replace(" ", "_")
        prefix = "Line Item" if "line" in kind_raw else "Item / Fee"
        idx_num = int(m.group(2)) + 1
        sub = (m.group(3) or "").strip()
        if sub:
            sub_lbl = sub.replace("_", " ").strip().title()
            return f"{prefix} {idx_num} — {sub_lbl}"
        return f"{prefix} {idx_num}"
    return text.replace("_", " ").strip().title()


def _format_field_value(val: Any) -> str:
    """Format extracted values cleanly for structured cards without fabricating content."""
    if val is None or val == "" or val == []:
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        formatted_items: list[str] = []
        for item in val:
            if isinstance(item, Mapping):
                parts = [f"{k.replace('_', ' ').title()}: {v}" for k, v in item.items() if v not in (None, "")]
                if parts:
                    formatted_items.append(" | ".join(parts))
            else:
                formatted_items.append(str(item))
        return "; ".join(formatted_items) if formatted_items else "—"
    if isinstance(val, Mapping):
        parts = [f"{str(k).replace('_', ' ').title()}: {v}" for k, v in val.items() if v not in (None, "")]
        return " | ".join(parts) if parts else "—"
    return str(val)


def render_key_value_grid(
    *,
    title: str,
    data: Mapping[str, Any] | None,
    icon: str = "file-text",
    badge: str | None = None,
    badge_tone: str = "primary",
    skip_keys: Sequence[str] = ("supporting_evidence",),
    currency: str | None = None,
) -> None:
    """Render extracted structured data as clean readable SaaS cards instead of raw JSON."""
    if not data:
        return
    skip_set = set(skip_keys)
    eff_currency = currency or (str(data.get("currency")).strip() if data.get("currency") else None)
    cells: list[str] = []
    for k, v in data.items():
        if str(k) in skip_set:
            continue
        k_norm = str(k).strip().lower()
        label = str(k).replace("_", " ").strip().title()
        formatted = (
            format_monetary_value(v, currency=eff_currency)
            if k_norm in _MONETARY_FIELD_KEYS
            else _format_field_value(v)
        )
        cells.append(
            f'<div class="ds-kv-item">'
            f'<div class="ds-kv-label">{escape_html(label)}</div>'
            f'<div class="ds-kv-val">{escape_html(formatted)}</div>'
            f"</div>"
        )
    if not cells:
        return
    badge_html = status_badge_html(badge, tone=badge_tone) if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-static" style="margin-bottom:0.85rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div style="display:flex;align-items:center;gap:0.45rem;font-weight:700;font-size:0.95rem;">
                  {lucide_icon(icon, size=17, color="#6366F1")}
                  <span>{escape_html(title)}</span>
                </div>
                {badge_html}
              </div>
              <div class="ds-kv-grid">{"".join(cells)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    evidence = data.get("supporting_evidence") if isinstance(data, Mapping) else None
    if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes)) and evidence:
        with st.expander(f"Supporting Field Evidence ({len(evidence)})", expanded=False):
            for ev in evidence:
                if isinstance(ev, Mapping):
                    fname = str(ev.get("field_name") or "Field").replace("_", " ").title()
                    quote = str(ev.get("evidence_quote") or "")
                    st.markdown(f"- **{escape_html(fname)}:** `{escape_html(quote)}`")


_EXTRACTION_META_KEYS: frozenset[str] = frozenset(
    {
        "document_type",
        "extraction_status",
        "extracted_fields",
        "missing_fields",
        "masked_fields",
        "ambiguous_fields",
        "supporting_evidence",
        "model_version",
        "classification_source",
        "authorization_sha256",
        "processing_time_ms",
        "warnings",
        "blocker_reason",
        "raw_payload",
        "error",
    }
)

_CATEGORY_EXTRACTION_LAYOUTS: dict[str, dict[str, Any]] = {
    "Invoice": {
        "groups": (
            (
                "Invoice Overview",
                (
                    "seller_name",
                    "vendor_name",
                    "seller_details",
                    "buyer_name",
                    "recipient_name",
                    "buyer_details",
                    "invoice_reference",
                    "invoice_number",
                    "invoice_date",
                    "due_date",
                    "payment_terms",
                    "currency",
                ),
            ),
            ("Financial Summary", ("subtotal", "tax", "tax_amount", "discount", "discount_amount", "total_amount", "amount_due")),
            ("Notes", ("notes",)),
        ),
        "tables": (("line_items", "Line Items"),),
    },
    "Receipt": {
        "groups": (
            (
                "Merchant & Transaction",
                (
                    "issuing_organization",
                    "merchant_name",
                    "payer_or_recipient_placeholder",
                    "receipt_or_voucher_reference",
                    "receipt_number",
                    "payment_date",
                    "transaction_date",
                    "transaction_time",
                    "payment_method",
                    "payment_reference",
                    "currency",
                ),
            ),
            ("Financial Summary", ("subtotal", "tax", "tax_amount", "discount", "discount_amount", "total_amount", "amount_paid", "amount_due", "outstanding_balance")),
            ("Notes", ("notes",)),
        ),
        "tables": (("items_or_fees", "Items & Fees"),),
    },
    "Resume": {
        "groups": (
            ("Candidate Overview", ("candidate_name_placeholder", "contact_placeholders", "professional_summary")),
            ("Skills & Credentials", ("technical_skills", "certifications", "achievements")),
        ),
        "tables": (
            ("work_experience", "Work Experience"),
            ("education", "Education"),
            ("projects", "Projects"),
        ),
    },
    "Letter": {
        "groups": (
            ("Letter Details", ("sender", "recipient", "date", "subject", "letter_purpose")),
            ("Summary & Next Steps", ("summary", "key_points", "requested_actions", "mentioned_deadlines")),
        ),
        "tables": (),
    },
    "Form": {
        "groups": (
            ("Form Overview", ("form_title", "form_purpose", "issuing_organization", "sections", "submission_instructions")),
            ("Field Summary", ("field_labels", "required_missing_fields")),
        ),
        "tables": (("fields", "Extracted Form Fields"),),
    },
}


def _render_compact_table(title: str, rows_raw: Sequence[Any], *, currency: str | None = None) -> None:
    """Render a list of structured item dictionaries as a clean dataframe table."""
    dict_rows = [dict(r) for r in rows_raw if isinstance(r, Mapping)]
    if not dict_rows:
        return
    clean_rows: list[dict[str, Any]] = []
    for row in dict_rows:
        formatted_row: dict[str, Any] = {}
        for col, val in row.items():
            col_norm = str(col).strip().lower()
            col_label = str(col).replace("_", " ").strip().title()
            if isinstance(val, bool):
                formatted_row[col_label] = "Yes" if val else "No"
            elif isinstance(val, (list, dict)):
                formatted_row[col_label] = _format_field_value(val)
            elif val is None or val == "":
                formatted_row[col_label] = "—"
            elif col_norm in _MONETARY_FIELD_KEYS:
                formatted_row[col_label] = format_monetary_value(val, currency=currency)
            else:
                formatted_row[col_label] = val
        clean_rows.append(formatted_row)

    st.markdown(
        f'<div style="font-size:0.86rem;font-weight:700;color:var(--ds-text-primary);margin:0.55rem 0 0.3rem;">'
        f"{escape_html(title)} ({len(clean_rows)})"
        "</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(clean_rows, width="stretch", hide_index=True)


def render_structured_extraction_panel(
    extraction: Mapping[str, Any] | None,
    *,
    document_category: str | None = None,
) -> None:
    """Render category-aware structured extraction cards, line-item tables, and source evidence."""
    if not extraction:
        return

    fields_map = extraction.get("extracted_fields")
    if isinstance(fields_map, Mapping):
        fields = dict(fields_map)
    else:
        fields = {
            str(k): v
            for k, v in extraction.items()
            if str(k) not in _EXTRACTION_META_KEYS
        }

    ext_status = str(extraction.get("extraction_status") or "").strip().lower()
    cat = str(document_category or extraction.get("document_type") or "").strip()

    if not fields:
        blocker = str(
            extraction.get("blocker_reason")
            or extraction.get("error")
            or "No structured details could be extracted from this document."
        )
        render_error_box(
            title="Structured Extraction Unavailable",
            message=blocker,
            tone="warning" if ext_status in {"unavailable", "partial", "skipped"} else "info",
        )
        return

    badge_txt = cat if cat else None
    render_section_heading(
        "Extracted Information",
        icon="sparkles",
        badge=badge_txt,
        badge_tone="primary",
    )

    layout = _CATEGORY_EXTRACTION_LAYOUTS.get(cat, {"groups": (), "tables": ()})
    doc_currency = str(fields.get("currency")).strip() if fields.get("currency") else None
    consumed_keys: set[str] = {"supporting_evidence"}

    for group_title, keys in layout.get("groups", ()):
        group_data = {k: fields[k] for k in keys if k in fields}
        consumed_keys.update(group_data.keys())
        non_empty = {
            k: v
            for k, v in group_data.items()
            if not (isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v))
        }
        if non_empty:
            render_key_value_grid(
                title=group_title,
                data=non_empty,
                icon="file-text",
                skip_keys=("supporting_evidence",),
                currency=doc_currency,
            )

    for table_key, table_title in layout.get("tables", ()):
        if table_key in fields:
            consumed_keys.add(table_key)
            val = fields.get(table_key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and val:
                _render_compact_table(table_title, val, currency=doc_currency)

    # Render any unmapped remaining fields dynamically so no real extracted data is dropped.
    remaining_kv: dict[str, Any] = {}
    remaining_tables: list[tuple[str, Sequence[Any]]] = []
    for k, v in fields.items():
        if k in consumed_keys:
            continue
        if isinstance(v, list) and v and any(isinstance(item, Mapping) for item in v):
            remaining_tables.append((str(k).replace("_", " ").strip().title(), v))
        else:
            remaining_kv[k] = v

    if remaining_kv:
        render_key_value_grid(
            title="Extracted Details" if not layout.get("groups") else "Additional Details",
            data=remaining_kv,
            icon="file-text",
            skip_keys=("supporting_evidence",),
            currency=doc_currency,
        )
    for t_title, t_rows in remaining_tables:
        _render_compact_table(t_title, t_rows, currency=doc_currency)

    masked_fields = [str(f).replace("_", " ").title() for f in (extraction.get("masked_fields") or []) if str(f).strip()]
    missing_fields = [str(f).replace("_", " ").title() for f in (extraction.get("missing_fields") or []) if str(f).strip()]
    ambiguous_fields = [str(f).replace("_", " ").title() for f in (extraction.get("ambiguous_fields") or []) if str(f).strip()]

    if masked_fields or missing_fields or ambiguous_fields:
        flags_data: dict[str, str] = {}
        if masked_fields:
            flags_data["Masked for Privacy"] = ", ".join(masked_fields)
        if missing_fields:
            flags_data["Not Found in Document"] = ", ".join(missing_fields)
        if ambiguous_fields:
            flags_data["Needs Manual Review"] = ", ".join(ambiguous_fields)
        render_key_value_grid(
            title="Field Status & Review Notes",
            data=flags_data,
            icon="shield-check",
            badge="Review Recommended" if (missing_fields or ambiguous_fields) else "Privacy Protected",
            badge_tone="warning" if (missing_fields or ambiguous_fields) else "success",
        )

    evidence = extraction.get("supporting_evidence")
    if not evidence and isinstance(fields.get("supporting_evidence"), Sequence):
        evidence = fields.get("supporting_evidence")
    if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes)) and evidence:
        with st.expander(f"View Source Evidence ({len(evidence)})", expanded=False):
            for ev in evidence:
                if isinstance(ev, Mapping):
                    fname = str(ev.get("field_name") or "Field").replace("_", " ").title()
                    quote = str(ev.get("evidence_quote") or "")
                    st.markdown(f"- **{escape_html(fname)}:** `{escape_html(quote)}`")


def render_validation_results_panel(validation: Mapping[str, Any] | None) -> None:
    """Display document consistency checks cleanly into counts, findings, and non-authenticity note."""
    if not validation:
        return

    overall = str(
        validation.get("validation_status")
        or validation.get("status")
        or "unknown"
    )
    overall_label_map = {
        "consistent": "Consistent",
        "passed": "Consistent",
        "valid": "Consistent",
        "incomplete": "Partially Checked",
        "partial": "Partially Checked",
        "warning": "Needs Review",
        "needs_review": "Needs Review",
        "inconsistent": "Issues Found",
        "failed": "Issues Found",
        "error": "Issues Found",
        "unsupported": "Not Supported",
    }
    overall_tone = {
        "consistent": "success",
        "passed": "success",
        "valid": "success",
        "warning": "warning",
        "needs_review": "warning",
        "partial": "warning",
        "incomplete": "warning",
        "unsupported": "neutral",
        "inconsistent": "error",
        "failed": "error",
        "error": "error",
    }.get(overall.lower(), "neutral")
    overall_label = overall_label_map.get(overall.lower(), overall.replace("_", " ").title())

    passed_items: list[tuple[str, str]] = []
    warning_items: list[tuple[str, str]] = []
    failed_items: list[tuple[str, str]] = []

    checks = validation.get("validation_checks")
    if checks is None:
        checks = validation.get("checks")

    if isinstance(checks, Sequence) and not isinstance(checks, (str, bytes)):
        for idx, ch in enumerate(checks, start=1):
            if not isinstance(ch, Mapping):
                continue
            cname = str(
                ch.get("check_name")
                or ch.get("rule_name")
                or ch.get("name")
                or ch.get("field")
                or f"Check {idx}"
            )
            cst = str(ch.get("status") or ch.get("result") or "unknown").lower()
            detail = str(
                ch.get("message")
                or ch.get("detail")
                or ch.get("reason")
                or cst.replace("_", " ").title()
            )
            entry = (_humanize_validation_field_name(cname), detail)
            if cst in {"passed", "pass", "ok", "valid", "consistent", "true"}:
                passed_items.append(entry)
            elif cst in {"failed", "fail", "error", "inconsistent", "invalid", "mismatch"}:
                failed_items.append(entry)
            else:
                warning_items.append(entry)
    elif isinstance(checks, Mapping):
        for k, v in checks.items():
            label = _humanize_validation_field_name(str(k))
            if isinstance(v, Mapping):
                cst = str(v.get("status") or "unknown").lower()
                detail = str(v.get("message") or v.get("detail") or cst)
            else:
                cst = str(v).lower()
                detail = str(v)
            if cst in {"passed", "pass", "ok", "true", "consistent"}:
                passed_items.append((label, detail))
            elif cst in {"failed", "fail", "error", "false", "inconsistent"}:
                failed_items.append((label, detail))
            else:
                warning_items.append((label, detail))

    for key_name, bucket in (
        ("warnings", warning_items),
        ("not_checkable", warning_items),
        ("issues", failed_items),
        ("errors", failed_items),
        ("discrepancies", failed_items),
    ):
        seq = validation.get(key_name)
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                text_item = str(item).strip()
                if text_item and all(text_item != existing_msg for _, existing_msg in bucket):
                    bucket.append((key_name.replace("_", " ").title(), text_item))

    passed_count = validation.get("checks_passed")
    failed_count = validation.get("checks_failed")
    uncheckable_count = validation.get("checks_not_checkable")
    warning_count = validation.get("checks_warning")

    n_passed = int(passed_count) if passed_count is not None else len(passed_items)
    n_failed = int(failed_count) if failed_count is not None else len(failed_items)
    if uncheckable_count is not None or warning_count is not None:
        n_other = int(uncheckable_count or 0) + int(warning_count or 0)
    else:
        n_other = len(warning_items)

    render_section_heading(
        "Document Validation",
        icon="check-circle",
        badge=overall_label,
        badge_tone=overall_tone,
    )

    st.markdown(
        clean_html(
            f"""
            <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.65rem;margin-bottom:0.75rem;">
              <div class="ds-kv-item" style="text-align:center;padding:0.55rem 0.65rem;">
                <div class="ds-kv-label">Passed</div>
                <div class="ds-kv-val" style="color:#059669;font-size:1.15rem;font-weight:800;">{n_passed}</div>
              </div>
              <div class="ds-kv-item" style="text-align:center;padding:0.55rem 0.65rem;">
                <div class="ds-kv-label">Failed</div>
                <div class="ds-kv-val" style="color:#DC2626;font-size:1.15rem;font-weight:800;">{n_failed}</div>
              </div>
              <div class="ds-kv-item" style="text-align:center;padding:0.55rem 0.65rem;">
                <div class="ds-kv-label">Uncheckable / Warnings</div>
                <div class="ds-kv-val" style="color:#D97706;font-size:1.15rem;font-weight:800;">{n_other}</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    def _render_group(title: str, rows: list[tuple[str, str]], icon: str, color: str, badge_tone: str) -> None:
        if not rows:
            return
        items_html = "".join(
            f'<div class="ds-val-item">'
            f'{lucide_icon(icon, size=15, color=color)}'
            f'<div style="min-width:0;flex:1;"><strong>{escape_html(name)}:</strong> {escape_html(msg)}</div>'
            f"</div>"
            for name, msg in rows
        )
        st.markdown(
            clean_html(
                f"""
                <div class="ds-val-group">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                    <span style="font-weight:700;font-size:0.86rem;">{escape_html(title)}</span>
                    {status_badge_html(str(len(rows)), tone=badge_tone)}
                  </div>
                  {items_html}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    _render_group("Failed Checks", failed_items, "x-circle", "#DC2626", "error")
    _render_group("Could Not Verify / Warnings", warning_items, "alert-triangle", "#D97706", "warning")
    _render_group("Passed Checks", passed_items, "check-circle", "#059669", "success")

    missing_fields = [str(f).replace("_", " ").title() for f in (validation.get("missing_fields") or []) if str(f).strip()]
    ambiguous_fields = [str(f).replace("_", " ").title() for f in (validation.get("ambiguous_fields") or []) if str(f).strip()]
    if missing_fields or ambiguous_fields:
        missing_info: dict[str, str] = {}
        if missing_fields:
            missing_info["Missing Information"] = ", ".join(missing_fields)
        if ambiguous_fields:
            missing_info["Unclear Values"] = ", ".join(ambiguous_fields)
        render_key_value_grid(
            title="Additional Review Notes",
            data=missing_info,
            icon="alert-triangle",
            badge="Manual Check Recommended",
            badge_tone="warning",
        )

    disclaimer = str(
        validation.get("non_authenticity_disclaimer")
        or "These validation checks verify internal numbers, dates, and consistency only. They do not verify document authenticity."
    )
    st.caption(disclaimer)


def render_summary_showcase_card(summary_doc: Mapping[str, Any]) -> None:
    """Render completed AI Summary cleanly (title, concise summary, key info, actions, warnings, dates)."""
    if not summary_doc:
        return
    sum_status = str(summary_doc.get("summarization_status") or "unknown")
    ai_summary = summary_doc.get("ai_summary")
    if isinstance(ai_summary, Mapping) and ai_summary:
        doc_title = str(ai_summary.get("document_title") or "Generated Document Summary")
        concise = str(ai_summary.get("concise_summary") or "")
        key_info = [str(x) for x in (ai_summary.get("key_information") or []) if x]
        dates = [str(x) for x in (ai_summary.get("important_dates") or []) if x]
        warnings = [str(x) for x in (ai_summary.get("contextual_warnings") or []) if x]
        actions = [str(x) for x in (ai_summary.get("recommended_review_actions") or []) if x]

        key_list = "".join(f"<li>{escape_html(x)}</li>" for x in key_info) or "<li>No additional highlights reported.</li>"
        act_list = "".join(f"<li>{escape_html(x)}</li>" for x in actions) or "<li>Standard human verification completed.</li>"
        date_pills = "".join(status_badge_html(d, tone="accent") for d in dates)
        warn_html = "".join(f"<li>{escape_html(w)}</li>" for w in warnings)

        dates_block = (
            f'<div style="margin-top:0.85rem;">'
            f'<div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;color:var(--ds-text-secondary);margin-bottom:0.35rem;">Important Dates</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:0.35rem;">{date_pills}</div></div>'
            if date_pills
            else ""
        )
        warnings_block = (
            f'<div class="ds-alert ds-alert-warning" style="margin-top:0.85rem;margin-bottom:0;">'
            f'<div style="margin-top:1px;">{lucide_icon("alert-triangle", size=17, color="#D97706")}</div>'
            f'<div><div style="font-weight:700;margin-bottom:0.2rem;">Contextual Warnings</div>'
            f'<ul style="margin:0;padding-left:1.15rem;">{warn_html}</ul></div></div>'
            if warn_html
            else ""
        )

        st.markdown(
            clean_html(
                f"""
                <div class="ds-summary-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                    <div style="display:flex;align-items:center;gap:0.5rem;">
                      {lucide_icon("sparkles", size=18, color="#6366F1")}
                      <span style="font-family:var(--ds-font-display);font-size:1.08rem;font-weight:800;">
                        {escape_html(doc_title)}
                      </span>
                    </div>
                    {status_badge_html(f"AI Summary: {sum_status.replace('_', ' ').title()}", tone="success")}
                  </div>
                  <p style="font-size:0.94rem;color:var(--ds-text-primary);line-height:1.6;margin:0 0 0.9rem;">
                    {escape_html(concise)}
                  </p>
                  <div class="ds-kv-grid">
                    <div class="ds-kv-item">
                      <div class="ds-kv-label">Key Information</div>
                      <ul style="margin:0.2rem 0 0;padding-left:1.1rem;font-size:0.85rem;line-height:1.5;">{key_list}</ul>
                    </div>
                    <div class="ds-kv-item">
                      <div class="ds-kv-label">Recommended Review Actions</div>
                      <ul style="margin:0.2rem 0 0;padding-left:1.1rem;font-size:0.85rem;line-height:1.5;">{act_list}</ul>
                    </div>
                  </div>
                  {dates_block}
                  {warnings_block}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        reason = summary_doc.get("blocker_reason") or "Summary unavailable or awaiting authorization."
        render_error_box(
            title=f"AI Summary Unavailable ({sum_status})",
            message=f"{reason} Source facts remain visible below without fabricated prose.",
            tone="warning",
        )
        facts = summary_doc.get("source_facts")
        if isinstance(facts, Mapping) and facts:
            render_key_value_grid(
                title="Verified Source Facts (No External AI Prose)",
                data=facts,
                icon="database",
                badge="Local Grounded Facts",
                badge_tone="neutral",
            )


def render_quality_and_structural_advisories(
    *,
    ocr_quality_report: Mapping[str, Any] | None = None,
    extraction_quality_flags: Sequence[str] | None = None,
    structural_conflict_detected: bool = False,
    conflicting_evidence: Sequence[str] | None = None,
    structural_advisory_note: str | None = None,
    structural_assessment: Mapping[str, Any] | None = None,
    manual_review_recommended: bool = False,
    expander_title: str = "Technical Quality & Structural Details",
) -> None:
    """Render concise quality/structural badges, optional warning notice, and collapsed diagnostics."""
    flags_set = {str(f) for f in (extraction_quality_flags or []) if str(f).strip()}
    ocr_rep = dict(ocr_quality_report) if isinstance(ocr_quality_report, Mapping) else {}
    low_quality = bool(ocr_rep.get("low_document_quality")) or ("low_document_quality" in flags_set)
    preproc_applied = bool(ocr_rep.get("ocr_preprocessing_applied")) or ("ocr_preprocessing_applied" in flags_set)
    unreliable_ocr = bool(ocr_rep.get("potentially_unreliable_ocr")) or ("potentially_unreliable_ocr" in flags_set)
    conflicts = [str(c) for c in (conflicting_evidence or []) if str(c).strip()]
    conflict_active = bool(structural_conflict_detected or conflicts or structural_advisory_note)

    has_any_details = bool(ocr_rep or flags_set or conflict_active or structural_assessment)
    if not has_any_details:
        return

    badges: list[str] = []
    if low_quality:
        badges.append(status_badge_html("Low Document Quality", tone="warning", dot=True))
    if preproc_applied:
        badges.append(status_badge_html("OCR Preprocessing Applied", tone="accent", dot=True))
    if unreliable_ocr:
        badges.append(status_badge_html("Potentially Unreliable OCR", tone="error", dot=True))
    if conflict_active:
        badges.append(status_badge_html("Conflicting Structural Evidence", tone="warning", dot=True))
    if manual_review_recommended and (low_quality or unreliable_ocr or conflict_active):
        badges.append(status_badge_html("Manual Review Recommended", tone="warning"))

    if badges:
        st.markdown(
            f"<div style='display:flex;flex-wrap:wrap;gap:0.45rem;margin:0.35rem 0 0.55rem;'>{''.join(badges)}</div>",
            unsafe_allow_html=True,
        )

    if conflict_active:
        render_error_box(
            title="Conflicting Classification Structural Evidence",
            message=structural_advisory_note
            or "Document formatting/section cues conflict with the model prediction; manual confirmation is recommended.",
            tone="warning",
        )
    if unreliable_ocr:
        render_error_box(
            title="Potentially Unreliable Text Extraction",
            message=(
                "OCR confidence or readable text density remained low even after quality inspection. "
                "Please inspect extracted content or upload a clearer scan."
            ),
            tone="warning",
        )
    elif low_quality and not preproc_applied:
        render_error_box(
            title="Low Document Image Quality Detected",
            message="Quality checks detected scan degradation (blur, low resolution, low contrast, skew, or noise).",
            tone="warning",
        )

    if ocr_rep or conflict_active or structural_assessment:
        with st.expander(expander_title, expanded=False):
            if ocr_rep:
                st.caption(
                    f"OCR Quality Summary • Mean Confidence: {ocr_rep.get('mean_ocr_confidence', 'n/a')} • "
                    f"Image Flags: {', '.join(ocr_rep.get('image_quality_flags') or []) or 'None'} • "
                    f"Applied Preprocessing: {', '.join(ocr_rep.get('applied_operations') or []) or 'None'}"
                )
            if conflicts:
                st.caption(f"Conflicting Structural Cues: {', '.join(conflicts)}")
            details_payload: dict[str, Any] = {}
            if ocr_rep:
                details_payload["ocr_quality_report"] = ocr_rep
            if flags_set:
                details_payload["extraction_quality_flags"] = sorted(flags_set)
            if structural_assessment:
                details_payload["structural_assessment"] = dict(structural_assessment)
            if conflicts:
                details_payload["conflicting_evidence"] = conflicts
            st.json(details_payload)
