"""Lightweight Streamlit Custom Component v2 (CCv2) canvas for mouse-based redaction region selection."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import streamlit as st

_CANVAS_HTML = """
<div class="rc-shell">
  <div class="rc-stage" id="rc-stage">
    <img class="rc-img" id="rc-img" alt="Original page preview for interactive redaction selection" draggable="false" />
    <canvas class="rc-canvas" id="rc-canvas" aria-label="Interactive mouse redaction canvas"></canvas>
  </div>
</div>
"""

_CANVAS_CSS = """
.rc-shell {
  width: 100%;
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}
.rc-stage {
  position: relative;
  display: block;
  width: 100%;
  margin: 0;
  padding: 0;
  line-height: 0;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid #CBD5E1;
  background: #FFFFFF;
  user-select: none;
  -webkit-user-select: none;
}
.rc-img {
  display: block;
  width: 100%;
  height: auto;
  margin: 0;
  padding: 0;
  pointer-events: none;
  -webkit-user-drag: none;
}
.rc-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  cursor: default;
  touch-action: auto;
}
.rc-canvas.draw-active {
  cursor: crosshair;
  touch-action: none;
}
"""

_CANVAS_JS = """
const INSTANCES = new WeakMap();

function clamp01(v) {
  return Math.max(0.0, Math.min(1.0, v));
}

function round5(v) {
  return Math.round(v * 100000) / 100000;
}

function getContentRect(img, stageRect) {
  const natW = img.naturalWidth || stageRect.width || 1;
  const natH = img.naturalHeight || stageRect.height || 1;
  const stW = stageRect.width || 1;
  const stH = stageRect.height || 1;
  const natAspect = natW / natH;
  const stAspect = stW / stH;

  // Handle exact scaling as well as any CSS letterboxing/pillarboxing cleanly
  if (Math.abs(natAspect - stAspect) < 0.005) {
    return { x: 0, y: 0, w: stW, h: stH };
  }
  if (natAspect > stAspect) {
    const h = stW / natAspect;
    return { x: 0, y: (stH - h) / 2, w: stW, h };
  }
  const w = stH * natAspect;
  return { x: (stW - w) / 2, y: 0, w, h: stH };
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const stage = parentElement.querySelector("#rc-stage");
  const img = parentElement.querySelector("#rc-img");
  const canvas = parentElement.querySelector("#rc-canvas");
  if (!stage || !img || !canvas) return;

  let st = INSTANCES.get(parentElement);
  if (!st) {
    st = {
      ro: null,
      lastSrc: "",
      dragging: false,
      pointerId: null,
      startNorm: null,
      curNorm: null,
      localDraft: null,
      drawEnabled: true,
      redactionId: "",
      page: 1,
    };
    INSTANCES.set(parentElement, st);
  }

  const nextData = data || {};
  st.drawEnabled = Boolean(nextData.draw_enabled);
  st.redactionId = String(nextData.redaction_id || "");
  st.page = Number(nextData.page || 1);
  st.setTriggerValue = setTriggerValue;

  if (st.drawEnabled) {
    canvas.classList.add("draw-active");
  } else {
    canvas.classList.remove("draw-active");
  }

  // Always synchronize proposed temporary box from Python unless actively mid-drag
  if (!st.dragging) {
    const db = nextData.draft_box || null;
    if (
      db &&
      String(db.redaction_id || "") === st.redactionId &&
      Number(db.page || 0) === st.page
    ) {
      st.localDraft = {
        x0: Number(db.x0),
        y0: Number(db.y0),
        x1: Number(db.x1),
        y1: Number(db.y1),
      };
    } else {
      st.localDraft = null;
    }
  }

  const drawOverlay = () => {
    const rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    let box = null;
    let isDraggingNow = false;
    if (st.dragging && st.startNorm && st.curNorm) {
      box = {
        x0: Math.min(st.startNorm.x, st.curNorm.x),
        y0: Math.min(st.startNorm.y, st.curNorm.y),
        x1: Math.max(st.startNorm.x, st.curNorm.x),
        y1: Math.max(st.startNorm.y, st.curNorm.y),
      };
      isDraggingNow = true;
    } else if (st.localDraft) {
      box = st.localDraft;
    }

    if (!box) return;
    const content = getContentRect(img, rect);
    const px0 = content.x + box.x0 * content.w;
    const py0 = content.y + box.y0 * content.h;
    const pw = Math.max(1, (box.x1 - box.x0) * content.w);
    const ph = Math.max(1, (box.y1 - box.y0) * content.h);

    ctx.save();
    ctx.fillStyle = isDraggingNow ? "rgba(244, 63, 94, 0.20)" : "rgba(244, 63, 94, 0.16)";
    ctx.fillRect(px0, py0, pw, ph);

    ctx.strokeStyle = "#E11D48";
    ctx.lineWidth = 2.25;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(px0, py0, pw, ph);
    ctx.setLineDash([]);

    // Small corner handles so the temporary box is visually unmistakable from committed Teal/Amber/Indigo boxes
    const hs = 5;
    ctx.fillStyle = "#E11D48";
    for (const [hx, hy] of [
      [px0, py0],
      [px0 + pw, py0],
      [px0, py0 + ph],
      [px0 + pw, py0 + ph],
    ]) {
      ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
    }

    const label = `${isDraggingNow ? "Selecting" : "Proposed"} (${box.x0.toFixed(2)}, ${box.y0.toFixed(2)} -> ${box.x1.toFixed(2)}, ${box.y1.toFixed(2)})`;
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    const tw = Math.ceil(ctx.measureText(label).width) + 10;
    const th = 18;
    const lx = Math.max(2, Math.min(rect.width - tw - 2, px0));
    const ly = py0 >= th + 4 ? py0 - th - 2 : Math.min(rect.height - th - 2, py0 + ph + 3);
    ctx.fillStyle = "#BE123C";
    ctx.fillRect(lx, ly, tw, th);
    ctx.fillStyle = "#FFFFFF";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx + 5, ly + th / 2);
    ctx.restore();
  };

  st.drawOverlay = drawOverlay;

  const eventToNorm = (e) => {
    const rect = img.getBoundingClientRect();
    const content = getContentRect(img, rect);
    const nx = clamp01((e.clientX - (rect.left + content.x)) / Math.max(1, content.w));
    const ny = clamp01((e.clientY - (rect.top + content.y)) / Math.max(1, content.h));
    return { x: nx, y: ny };
  };

  img.onload = () => {
    drawOverlay();
  };

  const nextSrc = String(nextData.image_data_url || "");
  if (nextSrc && st.lastSrc !== nextSrc) {
    st.lastSrc = nextSrc;
    img.src = nextSrc;
  }

  if (!st.ro && typeof ResizeObserver !== "undefined") {
    st.ro = new ResizeObserver(() => {
      if (st.drawOverlay) st.drawOverlay();
    });
    st.ro.observe(img);
  }

  canvas.onpointerdown = (e) => {
    if (!st.drawEnabled) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    e.preventDefault();
    st.dragging = true;
    st.pointerId = e.pointerId;
    if (canvas.setPointerCapture) {
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch (_err) {}
    }
    const pt = eventToNorm(e);
    st.startNorm = pt;
    st.curNorm = pt;
    drawOverlay();
  };

  canvas.onpointermove = (e) => {
    if (!st.dragging) return;
    e.preventDefault();
    st.curNorm = eventToNorm(e);
    drawOverlay();
  };

  const finishDrag = (e, commit) => {
    if (!st.dragging) return;
    if (canvas.releasePointerCapture && st.pointerId !== null) {
      try {
        canvas.releasePointerCapture(st.pointerId);
      } catch (_err) {}
    }
    const endPt = commit ? eventToNorm(e) : st.curNorm;
    const startPt = st.startNorm;
    st.dragging = false;
    st.pointerId = null;
    st.startNorm = null;
    st.curNorm = null;

    if (!commit || !startPt || !endPt) {
      drawOverlay();
      return;
    }

    const x0 = clamp01(Math.min(startPt.x, endPt.x));
    const y0 = clamp01(Math.min(startPt.y, endPt.y));
    const x1 = clamp01(Math.max(startPt.x, endPt.x));
    const y1 = clamp01(Math.max(startPt.y, endPt.y));

    if ((x1 - x0) < 0.004 || (y1 - y0) < 0.004) {
      // Ignore zero-area / accidental single clicks cleanly
      drawOverlay();
      return;
    }

    const boxPayload = {
      redaction_id: st.redactionId,
      page: st.page,
      box_seq: Date.now() + Math.random(),
      x0: round5(x0),
      y0: round5(y0),
      x1: round5(x1),
      y1: round5(y1),
    };
    st.localDraft = {
      x0: boxPayload.x0,
      y0: boxPayload.y0,
      x1: boxPayload.x1,
      y1: boxPayload.y1,
    };
    drawOverlay();
    if (st.setTriggerValue) {
      st.setTriggerValue("drawn_rect", boxPayload);
    }
  };

  canvas.onpointerup = (e) => finishDrag(e, true);
  canvas.onpointercancel = (e) => finishDrag(e, false);

  drawOverlay();

  return () => {
    if (st.ro) {
      st.ro.disconnect();
      st.ro = null;
    }
    canvas.onpointerdown = null;
    canvas.onpointermove = null;
    canvas.onpointerup = null;
    canvas.onpointercancel = null;
    INSTANCES.delete(parentElement);
  };
}
"""

_REDACTION_CANVAS = st.components.v2.component(
    "docusafe_redaction_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


def render_redaction_drawing_canvas(
    *,
    image_bytes: bytes,
    redaction_id: str,
    page: int,
    draw_enabled: bool = True,
    draft_box: dict[str, Any] | None = None,
    key: str = "redaction_draw_canvas",
    on_drawn_rect_change: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Mount the interactive CCv2 mouse-drawing redaction canvas over the rendered page PNG."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "image_data_url": f"data:image/png;base64,{b64}",
        "redaction_id": str(redaction_id),
        "page": int(page),
        "draw_enabled": bool(draw_enabled),
        "draft_box": draft_box,
    }
    res = _REDACTION_CANVAS(
        data=payload,
        key=key,
        width="stretch",
        on_drawn_rect_change=on_drawn_rect_change or (lambda: None),
    )
    drawn = getattr(res, "drawn_rect", None)
    return dict(drawn) if isinstance(drawn, dict) else None
