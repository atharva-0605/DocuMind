"""Lightweight, CPU-friendly OCR image quality assessment, adaptive preprocessing, and pass selection.

Uses only Pillow, NumPy, and SciPy (already installed in the runtime environment).
Designed for scanned PDF pages and uploaded images:
- Preserves native digital PDF text extraction untouched elsewhere.
- Runs 0 preprocessing / 0 retries when image quality and baseline OCR are already strong.
- Applies at most 1 bounded enhancement retry pass when image degradation or weak OCR is detected.
- Compares baseline vs enhanced OCR using confidence, readable structure, and key tokens rather
  than raw character count alone.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

MAX_OCR_ENHANCED_DIM = 3000
MIN_RECOMMENDED_SHORT_DIM = 1000
STRONG_BASELINE_CONFIDENCE = 78.0
MIN_ALPHA_WORDS_FOR_STRONG_OCR = 8
KEY_TOKEN_RE = re.compile(
    r"(?:"
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
    r"|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"
    r"|[$₹€£]\s*\d[\d,]*(?:\.\d{1,2})?"
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d{2})\b"
    r"|\b[A-Z]{2,6}-\d{2,10}\b"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\b[A-Z]{5}\d{4}[A-Z]\b"
    r"|\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"
    r")"
)
ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
WORD_TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class ImageQualityReport:
    """Non-sensitive image quality metrics and degradation flags."""

    width: int
    height: int
    min_dimension: int
    blur_score: float
    edge_sharpness: float
    contrast_std: float
    dynamic_range: float
    mean_brightness: float
    noise_estimate: float
    estimated_skew_deg: float
    flags: tuple[str, ...]

    @property
    def low_document_quality(self) -> bool:
        return bool(self.flags)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "min_dimension": self.min_dimension,
            "blur_score": round(self.blur_score, 2),
            "edge_sharpness": round(self.edge_sharpness, 3),
            "contrast_std": round(self.contrast_std, 2),
            "dynamic_range": round(self.dynamic_range, 2),
            "mean_brightness": round(self.mean_brightness, 2),
            "noise_estimate": round(self.noise_estimate, 2),
            "estimated_skew_deg": round(self.estimated_skew_deg, 2),
            "flags": list(self.flags),
            "low_document_quality": self.low_document_quality,
        }


@dataclass(frozen=True)
class OcrPassMetrics:
    """Quality metrics for a single OCR pass (never persisted with raw text in logs)."""

    text: str
    word_count: int
    alpha_word_count: int
    mean_confidence: float | None
    low_conf_word_ratio: float | None
    alnum_char_ratio: float
    garbage_symbol_ratio: float
    key_token_count: int
    insufficient_text: bool
    composite_score: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "word_count": self.word_count,
            "alpha_word_count": self.alpha_word_count,
            "mean_confidence": round(self.mean_confidence, 2) if self.mean_confidence is not None else None,
            "low_conf_word_ratio": round(self.low_conf_word_ratio, 3) if self.low_conf_word_ratio is not None else None,
            "alnum_char_ratio": round(self.alnum_char_ratio, 3),
            "garbage_symbol_ratio": round(self.garbage_symbol_ratio, 3),
            "key_token_count": self.key_token_count,
            "insufficient_text": self.insufficient_text,
            "composite_score": round(self.composite_score, 4),
        }


@dataclass(frozen=True)
class TsvWordBox:
    """Word token localized in Tesseract OCR output coordinates and reconstructed page text offsets."""

    text: str
    char_start: int
    char_end: int
    left: float
    top: float
    width: float
    height: float
    conf: float
    line_key: tuple[str, str, str, str] = ("1", "0", "0", "0")


def _estimate_skew_angle(gray_arr: np.ndarray) -> float:
    """Estimate document skew angle in degrees using fast coarse-to-fine projection variance."""
    h, w = gray_arr.shape
    scale = min(1.0, 360.0 / max(1, max(h, w)))
    if scale < 1.0:
        small = ndimage.zoom(gray_arr, scale, order=1)
    else:
        small = gray_arr

    # Local high-pass foreground mask so uneven illumination does not spoof skew
    bg_smooth = ndimage.gaussian_filter(small, sigma=18.0, mode="nearest")
    fg = ((bg_smooth - small) > 10.0).astype(np.float32)
    fg_ratio = float(np.mean(fg))
    if fg_ratio < 0.004 or fg_ratio > 0.65:
        return 0.0

    def _proj_var(angle: float) -> float:
        if abs(angle) < 1e-6:
            rot = fg
        else:
            rot = ndimage.rotate(fg, -angle, reshape=False, order=1, mode="constant", cval=0.0)
        row_sums = rot.mean(axis=1)
        return float(np.var(row_sums))

    base_var = _proj_var(0.0)
    if base_var <= 1e-9:
        return 0.0

    best_angle = 0.0
    best_var = base_var
    for angle in (-10.0, -8.0, -6.0, -4.5, -3.0, -1.5, 1.5, 3.0, 4.5, 6.0, 8.0, 10.0):
        v = _proj_var(angle)
        if v > best_var:
            best_var = v
            best_angle = angle

    if best_angle == 0.0 or best_var < base_var * 1.04:
        return 0.0

    # Fine search around coarse winner
    fine_best = best_angle
    fine_var = best_var
    for delta in (-0.8, -0.4, 0.4, 0.8):
        cand = best_angle + delta
        if abs(cand) > 12.0:
            continue
        v = _proj_var(cand)
        if v > fine_var:
            fine_var = v
            fine_best = cand

    return float(fine_best) if abs(fine_best) >= 1.5 and fine_var >= base_var * 1.04 else 0.0


def assess_image_quality(img: Image.Image) -> ImageQualityReport:
    """Assess image quality efficiently on CPU using PIL + NumPy + SciPy."""
    oriented = ImageOps.exif_transpose(img)
    width, height = oriented.size
    min_dim = min(width, height)

    gray_img = oriented.convert("L")
    max_side = max(width, height)
    if max_side > 900:
        ratio = 900.0 / max_side
        preview = gray_img.resize(
            (max(1, int(width * ratio)), max(1, int(height * ratio))),
            Image.Resampling.BILINEAR,
        )
    else:
        preview = gray_img

    arr = np.asarray(preview, dtype=np.float32)
    med = ndimage.median_filter(arr, size=3)
    # Use tail percentiles of 3x3-median image so sparse text on white paper is measured accurately
    # while isolated 1px noise spikes do not inflate dynamic range.
    p_low, _, p_high = np.percentile(med, [0.2, 50.0, 99.5])
    dynamic_range = float(p_high - p_low)
    contrast_std = float(np.std(arr))
    mean_brightness = float(np.mean(arr))

    # Impulse-noise ratio (% pixels differing strongly from 3x3 local median)
    residual = np.abs(arr - med)
    noise_estimate = 100.0 * float(np.mean(residual > 35.0))

    # Density-agnostic blur / edge sharpness around text/edges
    lap = np.abs(ndimage.laplace(arr))
    blur_score = float(np.var(lap))
    high_grad = float(np.percentile(lap, 99.0))
    edge_sharpness = high_grad / max(20.0, dynamic_range)

    skew_deg = _estimate_skew_angle(arr)

    flags: list[str] = []
    if min_dim < MIN_RECOMMENDED_SHORT_DIM:
        flags.append("low_resolution")
    if edge_sharpness < 0.48 or (blur_score < 40.0 and dynamic_range >= 40.0):
        flags.append("blurred_text")
    if dynamic_range < 90.0:
        flags.append("low_contrast")
    if mean_brightness < 110.0:
        flags.append("excessive_darkness")
    elif mean_brightness > 248.0 and dynamic_range < 75.0:
        flags.append("excessive_brightness")
    if abs(skew_deg) >= 1.5:
        flags.append("skewed_orientation")
    if noise_estimate > 1.8:
        flags.append("excessive_noise")

    return ImageQualityReport(
        width=width,
        height=height,
        min_dimension=min_dim,
        blur_score=blur_score,
        edge_sharpness=edge_sharpness,
        contrast_std=contrast_std,
        dynamic_range=dynamic_range,
        mean_brightness=mean_brightness,
        noise_estimate=noise_estimate,
        estimated_skew_deg=skew_deg,
        flags=tuple(flags),
    )


def score_ocr_text(
    text: str,
    *,
    mean_confidence: float | None = None,
    low_conf_word_ratio: float | None = None,
) -> OcrPassMetrics:
    """Compute a balanced OCR quality score combining confidence, readability, and key tokens."""
    stripped = (text or "").strip()
    tokens = WORD_TOKEN_RE.findall(stripped)
    alpha_words = ALPHA_WORD_RE.findall(stripped)
    word_count = len(tokens)
    alpha_word_count = len(alpha_words)

    non_ws = re.sub(r"\s+", "", stripped)
    total_non_ws = len(non_ws)
    if total_non_ws == 0:
        alnum_ratio = 0.0
        garbage_ratio = 1.0
    else:
        alnum_cnt = sum(1 for ch in non_ws if ch.isalnum())
        garbage_cnt = sum(1 for ch in non_ws if not ch.isalnum() and ch not in ".,;:'\"-()/\\$₹€£@#%&+*!?=[]{}")
        alnum_ratio = alnum_cnt / total_non_ws
        garbage_ratio = garbage_cnt / total_non_ws

    key_token_count = len(KEY_TOKEN_RE.findall(stripped))
    insufficient = (
        len(stripped) < 15
        or alpha_word_count < 3
        or (mean_confidence is not None and mean_confidence < 45.0 and alpha_word_count < 12)
    )

    # Composite quality score in ~[0.0, 1.5]: prioritizes confidence, readable structure, and key tokens
    conf_component = (mean_confidence / 100.0) if mean_confidence is not None else min(1.0, alpha_word_count / 25.0)
    readability_component = max(0.0, alnum_ratio - 1.5 * garbage_ratio)
    density_component = min(1.0, math.log1p(alpha_word_count) / math.log1p(40))
    token_component = min(0.25, 0.05 * key_token_count)
    low_conf_penalty = (0.25 * low_conf_word_ratio) if low_conf_word_ratio is not None else 0.0

    composite = (
        0.45 * conf_component
        + 0.25 * readability_component
        + 0.20 * density_component
        + token_component
        - low_conf_penalty
    )
    if insufficient:
        composite *= 0.4

    return OcrPassMetrics(
        text=stripped,
        word_count=word_count,
        alpha_word_count=alpha_word_count,
        mean_confidence=mean_confidence,
        low_conf_word_ratio=low_conf_word_ratio,
        alnum_char_ratio=alnum_ratio,
        garbage_symbol_ratio=garbage_ratio,
        key_token_count=key_token_count,
        insufficient_text=insufficient,
        composite_score=composite,
    )


def parse_tesseract_tsv_with_boxes(
    tsv_text: str,
) -> tuple[str, OcrPassMetrics, tuple[TsvWordBox, ...]]:
    """Reconstruct ordered text, compute word confidence metrics, and preserve exact word bounding boxes."""
    reader = csv.DictReader(io.StringIO(tsv_text or ""), delimiter="\t")
    lines_map: dict[tuple[str, str, str, str], list[tuple[str, float, float, float, float, float]]] = {}
    ordered_keys: list[tuple[str, str, str, str]] = []
    confs: list[float] = []

    def _safe_float(val: str | None, default: float = 0.0) -> float:
        try:
            return float(val) if val is not None else default
        except ValueError:
            return default

    for row in reader:
        word = (row.get("text") or "").strip()
        if not word:
            continue
        conf_val = _safe_float(row.get("conf"), -1.0)
        if conf_val >= 0.0:
            confs.append(conf_val)

        key = (
            row.get("page_num") or "1",
            row.get("block_num") or "0",
            row.get("par_num") or "0",
            row.get("line_num") or "0",
        )
        if key not in lines_map:
            lines_map[key] = []
            ordered_keys.append(key)
        lines_map[key].append(
            (
                word,
                _safe_float(row.get("left"), 0.0),
                _safe_float(row.get("top"), 0.0),
                max(0.0, _safe_float(row.get("width"), 0.0)),
                max(0.0, _safe_float(row.get("height"), 0.0)),
                conf_val,
            )
        )

    reconstructed_lines: list[str] = []
    word_boxes: list[TsvWordBox] = []
    prev_par: tuple[str, str, str] | None = None
    cursor = 0
    for idx_k, key in enumerate(ordered_keys):
        par = key[:3]
        if prev_par is not None and par != prev_par:
            reconstructed_lines.append("")
            cursor += 1  # blank paragraph separator newline
        line_words = lines_map[key]
        line_parts: list[str] = []
        for idx_w, (w_txt, lf, tp, wd, ht, c_val) in enumerate(line_words):
            if idx_w > 0:
                line_parts.append(" ")
                cursor += 1
            w_start = cursor
            w_end = cursor + len(w_txt)
            line_parts.append(w_txt)
            word_boxes.append(
                TsvWordBox(
                    text=w_txt,
                    char_start=w_start,
                    char_end=w_end,
                    left=lf,
                    top=tp,
                    width=wd,
                    height=ht,
                    conf=c_val,
                    line_key=key,
                )
            )
            cursor = w_end
        reconstructed_lines.append("".join(line_parts))
        if idx_k + 1 < len(ordered_keys):
            cursor += 1  # newline after this line
        prev_par = par

    reconstructed_text = "\n".join(reconstructed_lines).strip()
    mean_conf = (sum(confs) / len(confs)) if confs else None
    low_conf_ratio = (sum(1 for c in confs if c < 60.0) / len(confs)) if confs else None
    metrics = score_ocr_text(
        reconstructed_text,
        mean_confidence=mean_conf,
        low_conf_word_ratio=low_conf_ratio,
    )
    return reconstructed_text, metrics, tuple(word_boxes)


def parse_tesseract_tsv(tsv_text: str) -> tuple[str, OcrPassMetrics]:
    """Reconstruct ordered plain text and compute per-word confidence stats from Tesseract TSV output."""
    reconstructed_text, metrics, _ = parse_tesseract_tsv_with_boxes(tsv_text)
    return reconstructed_text, metrics


def select_preprocessing_strategy(
    quality: ImageQualityReport,
    baseline_ocr: OcrPassMetrics,
) -> tuple[str, ...]:
    """Choose targeted preprocessing operations, or () to skip unnecessary retries on clean docs."""
    baseline_strong = (
        not baseline_ocr.insufficient_text
        and baseline_ocr.alpha_word_count >= MIN_ALPHA_WORDS_FOR_STRONG_OCR
        and (baseline_ocr.mean_confidence is None or baseline_ocr.mean_confidence >= STRONG_BASELINE_CONFIDENCE)
        and (baseline_ocr.low_conf_word_ratio is None or baseline_ocr.low_conf_word_ratio <= 0.18)
    )
    if not quality.flags and baseline_strong:
        return ()

    # Mild resolution warning alone when OCR is already very crisp -> skip unnecessary retry
    severe_flags = set(quality.flags) - {"low_resolution"}
    if not severe_flags and baseline_strong and baseline_ocr.mean_confidence is not None and baseline_ocr.mean_confidence >= 85.0:
        return ()

    ops: list[str] = []
    if "low_resolution" in quality.flags:
        ops.append("upscale")
    if "skewed_orientation" in quality.flags:
        ops.append("deskew")
    if "excessive_noise" in quality.flags:
        ops.append("denoise")
    if any(f in quality.flags for f in ("low_contrast", "excessive_darkness", "excessive_brightness")):
        if "excessive_darkness" in quality.flags or quality.dynamic_range < 75.0 or (
            baseline_ocr.mean_confidence is not None and baseline_ocr.mean_confidence < 70.0
        ):
            ops.append("illumination_normalize")
        ops.append("contrast_stretch")
    elif not baseline_strong and baseline_ocr.insufficient_text and not ops:
        # Unknown weak baseline without obvious geometric flag -> mild contrast stretch fallback
        ops.append("contrast_stretch")

    if "blurred_text" in quality.flags and "adaptive_binarize" not in ops:
        ops.append("sharpen")

    return tuple(ops)


def apply_targeted_preprocessing_with_transform(
    img: Image.Image,
    operations: tuple[str, ...],
    quality: ImageQualityReport,
    *,
    orig_size: tuple[int, int] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply selected preprocessing ops and return exact geometric transform metadata for inverse box mapping."""
    work = ImageOps.exif_transpose(img).convert("L")
    prep_w, prep_h = work.size
    eff_orig_w, eff_orig_h = orig_size if orig_size is not None else (prep_w, prep_h)
    steps: list[dict[str, Any]] = []

    for op in operations:
        if op == "upscale":
            w, h = work.size
            short_side = max(1, min(w, h))
            target_scale = min(2.2, max(1.3, 1500.0 / short_side))
            new_w = min(MAX_OCR_ENHANCED_DIM, int(round(w * target_scale)))
            new_h = min(MAX_OCR_ENHANCED_DIM, int(round(h * target_scale)))
            if new_w > w and new_h > h:
                work = work.resize((new_w, new_h), Image.Resampling.LANCZOS)
                steps.append(
                    {
                        "op": "upscale",
                        "before_size": (w, h),
                        "after_size": (new_w, new_h),
                    }
                )
        elif op == "deskew":
            if abs(quality.estimated_skew_deg) >= 1.5:
                before_size = work.size
                angle_deg = -float(quality.estimated_skew_deg)
                work = work.rotate(
                    angle_deg,
                    resample=Image.Resampling.BICUBIC,
                    expand=True,
                    fillcolor=255,
                )
                steps.append(
                    {
                        "op": "deskew",
                        "angle_deg": angle_deg,
                        "before_size": before_size,
                        "after_size": work.size,
                    }
                )
        elif op == "denoise":
            work = work.filter(ImageFilter.MedianFilter(size=3))
        elif op == "illumination_normalize":
            arr = np.asarray(work, dtype=np.float32)
            # Fast downsampled background estimation (<10ms CPU) divides out shadows & uneven lighting
            h_w, w_w = arr.shape
            scale = min(1.0, 320.0 / max(1, max(h_w, w_w)))
            if scale < 1.0:
                small_arr = ndimage.zoom(arr, scale, order=1)
                small_bg = ndimage.gaussian_filter(ndimage.maximum_filter(small_arr, size=7), sigma=5.0, mode="nearest")
                bg_est = ndimage.zoom(small_bg, (h_w / small_bg.shape[0], w_w / small_bg.shape[1]), order=1)
            else:
                bg_est = ndimage.gaussian_filter(ndimage.maximum_filter(arr, size=11), sigma=9.0, mode="nearest")
            bg_est = np.maximum(bg_est, 12.0)
            flat = np.clip((arr / bg_est) * 245.0, 0.0, 255.0).astype(np.uint8)
            work = Image.fromarray(flat, mode="L")
        elif op == "contrast_stretch":
            arr = np.asarray(work, dtype=np.float32)
            lo, hi = np.percentile(arr, [0.2, 99.5])
            if hi - lo >= 8.0:
                scaled = np.clip((arr - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
                work = Image.fromarray(scaled, mode="L")
        elif op == "sharpen":
            work = work.filter(ImageFilter.UnsharpMask(radius=1.4, percent=150, threshold=3))

    transform_meta = {
        "orig_size": (int(eff_orig_w), int(eff_orig_h)),
        "prep_size": (int(prep_w), int(prep_h)),
        "ocr_size": work.size,
        "steps": steps,
    }
    return work, transform_meta


def apply_targeted_preprocessing(
    img: Image.Image,
    operations: tuple[str, ...],
    quality: ImageQualityReport,
) -> Image.Image:
    """Apply selected CPU-lightweight preprocessing operations on a fresh temporary Image copy."""
    work, _ = apply_targeted_preprocessing_with_transform(img, operations, quality)
    return work


def map_box_from_ocr_to_original(
    left: float,
    top: float,
    width: float,
    height: float,
    transform_meta: dict[str, Any] | None,
) -> tuple[float, float, float, float]:
    """Invert OCR preprocessing steps (deskew rotation, upscale, prep resize) to canonical original coords."""
    x0 = float(left)
    y0 = float(top)
    x1 = x0 + max(0.0, float(width))
    y1 = y0 + max(0.0, float(height))
    if not transform_meta:
        return x0, y0, x1, y1

    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    for step in reversed(transform_meta.get("steps") or []):
        op = step.get("op")
        bw, bh = step["before_size"]
        aw, ah = step["after_size"]
        if op == "deskew" and aw > 0 and ah > 0:
            rad = math.radians(float(step["angle_deg"]))
            cos_t, sin_t = math.cos(rad), math.sin(rad)
            mapped: list[tuple[float, float]] = []
            for rx, ry in corners:
                dx = rx - aw / 2.0
                dy = ry - ah / 2.0
                mapped.append((bw / 2.0 + dx * cos_t - dy * sin_t, bh / 2.0 + dx * sin_t + dy * cos_t))
            corners = mapped
        elif op == "upscale" and aw > 0 and ah > 0:
            sx = bw / float(aw)
            sy = bh / float(ah)
            corners = [(cx * sx, cy * sy) for cx, cy in corners]

    orig_w, orig_h = transform_meta["orig_size"]
    prep_w, prep_h = transform_meta["prep_size"]
    if prep_w > 0 and prep_h > 0 and (orig_w != prep_w or orig_h != prep_h):
        sx = orig_w / float(prep_w)
        sy = orig_h / float(prep_h)
        corners = [(cx * sx, cy * sy) for cx, cy in corners]

    ox0 = max(0.0, min(float(orig_w), min(cx for cx, _ in corners)))
    oy0 = max(0.0, min(float(orig_h), min(cy for _, cy in corners)))
    ox1 = max(ox0, min(float(orig_w), max(cx for cx, _ in corners)))
    oy1 = max(oy0, min(float(orig_h), max(cy for _, cy in corners)))
    return ox0, oy0, ox1, oy1


def should_accept_enhanced_ocr(
    baseline: OcrPassMetrics,
    enhanced: OcrPassMetrics,
) -> tuple[bool, str]:
    """Select between baseline and enhanced OCR outputs without chasing raw length alone."""
    if baseline.insufficient_text and not enhanced.insufficient_text:
        return True, "enhanced_recovered_readable_text"

    if baseline.insufficient_text and enhanced.insufficient_text:
        if enhanced.alpha_word_count > baseline.alpha_word_count and enhanced.composite_score > baseline.composite_score:
            return True, "enhanced_improved_sparse_text"
        return False, "retained_baseline_both_sparse"

    # Never replace strong baseline text with broken text that drops readable words or key tokens
    word_floor = max(3, int(baseline.alpha_word_count * 0.80))
    if enhanced.alpha_word_count < word_floor:
        return False, "retained_baseline_word_preservation"

    if enhanced.key_token_count + 1 < baseline.key_token_count and (
        enhanced.mean_confidence is None or baseline.mean_confidence is None or enhanced.mean_confidence < baseline.mean_confidence + 8.0
    ):
        return False, "retained_baseline_key_token_preservation"

    if enhanced.composite_score >= baseline.composite_score + 0.025:
        return True, "enhanced_higher_quality_score"

    if (
        enhanced.mean_confidence is not None
        and baseline.mean_confidence is not None
        and enhanced.mean_confidence >= baseline.mean_confidence + 5.0
        and enhanced.alpha_word_count >= baseline.alpha_word_count * 0.9
    ):
        return True, "enhanced_higher_ocr_confidence"

    return False, "retained_baseline_equal_or_better"
