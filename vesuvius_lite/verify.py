"""One-command First Letters ($50K) candidate verification card (`vesuvius-lite verify`).

Zero-PyTorch CPU pipeline that runs public MIT DynConv ONNX models (or audits an
existing probability map) with:
  1. Chiral orientation check (0 deg vs 180 deg / recto-verso depth reversal)
     computing exact Chiral Lift (p99, p995, mean, and active-stroke ratios).
  2. Off-sheet bleed localization check (-8, 0, +8 depth offsets) confirming ink
     is localized to a single writing surface rather than bleeding across wraps.
  3. Tile-seam-safe 2D Hann-windowed overlapping tiles (default stride = tile // 2).
  4. Publication-ready `verify_card.png` + machine-readable `verify_report.json`.
"""

from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__
from .audit import EPS, _colorize, load_array, to_prob_and_u8
from .ensemble import _peak_rss_mb, _render_ct_slice_rgb, _save_map_file, compute_stroke_sharpness
from .hub import DEFAULT_HF_REPO, resolve_onnx_model, sha256_file
from .onnx_runner import ONNXInkRunner, fit_stack_depth, load_stack_array, predict_stack_2d, sigmoid

DEFAULT_VERIFY_MODELS: tuple[str, ...] = ("argus-v3", "reader-v3", "reader-v4")
VERIFY_VERSION = __version__
MIN_OFFSHEET_BLEED_DEPTH: int = 21


def _load_font(size: int = 13) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    """Wrap text cleanly to fit inside max_width pixels without mid-number truncation."""
    if draw.textlength(text, font=font) <= max_width:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if draw.textlength(cand, font=font) <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur:
        rem_idx = len(" ".join(lines).split()) if lines else 0
        tail = " ".join(words[rem_idx:]) if lines else cur
        while tail and draw.textlength(tail, font=font) > max_width and len(tail) > 4:
            tail = tail[:-4].rstrip() + "..."
        lines.append(tail)
    return lines[:max_lines]


def extract_depth_offset_slab(
    stack_dhw: np.ndarray,
    offset_vx: int,
    *,
    target_depth: int = 17,
) -> tuple[np.ndarray, bool]:
    """Extract a (target_depth, H, W) slab shifted by offset_vx around center depth.

    Returns (slab, exact_unpadded), where exact_unpadded is True iff the shifted
    window lies completely inside [0, D) with zero edge padding.
    """
    if stack_dhw.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) stack, got shape {stack_dhw.shape}")
    depth = int(stack_dhw.shape[0])
    target_d = max(1, int(target_depth))
    center = depth // 2 + int(offset_vx)
    start = center - (target_d // 2)
    end = start + target_d

    if start >= 0 and end <= depth:
        return np.ascontiguousarray(stack_dhw[start:end]), True

    pad_before = max(0, -start)
    pad_after = max(0, end - depth)
    padded = np.pad(stack_dhw, ((pad_before, pad_after), (0, 0), (0, 0)), mode="edge")
    p_start = start + pad_before
    return np.ascontiguousarray(padded[p_start : p_start + target_d]), False


def crop_zyx_patch(
    stack_dhw: np.ndarray,
    center_zyx: tuple[int, int, int],
    *,
    patch_depth: int,
    patch_hw: tuple[int, int],
) -> np.ndarray:
    """Extract a (patch_depth, patch_h, patch_w) patch centered at (z, y, x)."""
    if stack_dhw.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) volume for ZYX crop, got {stack_dhw.shape}")
    cz, cy, cx = (int(center_zyx[0]), int(center_zyx[1]), int(center_zyx[2]))
    pd = max(1, int(patch_depth))
    ph, pw = max(1, int(patch_hw[0])), max(1, int(patch_hw[1]))

    d, h, w = stack_dhw.shape
    z0, y0, x0 = cz - pd // 2, cy - ph // 2, cx - pw // 2
    z1, y1, x1 = z0 + pd, y0 + ph, x0 + pw

    pz0, pz1 = max(0, -z0), max(0, z1 - d)
    py0, py1 = max(0, -y0), max(0, y1 - h)
    px0, px1 = max(0, -x0), max(0, x1 - w)

    sub = stack_dhw[max(0, z0) : min(d, z1), max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if sub.size == 0:
        raise ValueError(
            f"Requested crop center ({cz}, {cy}, {cx}) with size ({pd}, {ph}, {pw}) "
            f"does not intersect volume shape {stack_dhw.shape}."
        )
    if any((pz0, pz1, py0, py1, px0, px1)):
        sub = np.pad(sub, ((pz0, pz1), (py0, py1), (px0, px1)), mode="edge")
    return np.ascontiguousarray(sub)


def extract_zarr_zyx_patch(
    zarr_store: str | Path,
    center_zyx: tuple[int, int, int],
    *,
    patch_depth: int = 33,
    patch_hw: tuple[int, int] = (256, 256),
    level: str = "0",
    max_cache_mb: float = 512.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stream an axis-aligned (patch_depth, H, W) patch centered at (z, y, x) from Zarr v2."""
    from .s3_stream import ZarrV2Volume

    vol = ZarrV2Volume(zarr_store, level=level, max_cache_mb=max_cache_mb)
    cz, cy, cx = (int(center_zyx[0]), int(center_zyx[1]), int(center_zyx[2]))
    pd = max(1, int(patch_depth))
    ph, pw = max(1, int(patch_hw[0])), max(1, int(patch_hw[1]))

    zs = np.arange(cz - pd // 2, cz - pd // 2 + pd, dtype=np.float32)
    ys = np.arange(cy - ph // 2, cy - ph // 2 + ph, dtype=np.float32)
    xs = np.arange(cx - pw // 2, cx - pw // 2 + pw, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    slab = np.empty((pd, ph, pw), dtype=np.float32)
    for i, zv in enumerate(zs):
        zz = np.full((ph, pw), zv, dtype=np.float32)
        slab[i] = vol.sample_points(zz, yy, xx, interp="nearest")

    info = {
        "mode": "zarr_zyx_patch",
        "zarr_store": str(zarr_store),
        "center_zyx": [cz, cy, cx],
        "patch_shape": [pd, ph, pw],
        "zarr_stats": vol.stats(),
    }
    return slab, info


def _candidate_mask(
    prob_2d: np.ndarray,
    active_threshold: float = 0.25,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build spatial mask of top candidate strokes for stroke-locked lift/bleed metrics."""
    p = np.asarray(prob_2d, dtype=np.float32)
    vm = np.ones_like(p, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    vals = p[vm]
    if vals.size == 0:
        return np.ones_like(p, dtype=bool)
    p95 = float(np.percentile(vals, 95.0))
    thr = max(float(active_threshold), p95)
    mask = vm & (p >= thr)
    if int(np.sum(mask)) >= 16:
        return mask
    p98 = float(np.percentile(vals, 98.0))
    mask = vm & (p >= max(p98, EPS))
    if np.any(mask):
        return mask
    return vm


def compute_chiral_lift(
    fwd_prob: np.ndarray,
    rev_prob: np.ndarray,
    *,
    polarity: str = "auto",
    active_threshold: float = 0.25,
    valid_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact chiral lift (p99, p995, mean, and active-candidate ratios).

    Returns (metrics_dict, reading_map, control_map, clean_chiral_map).
    """
    if polarity not in ("auto", "forward", "reverse"):
        raise ValueError(f"Unsupported polarity: {polarity!r} (expected 'auto', 'forward', 'reverse')")

    f = np.clip(np.asarray(fwd_prob, dtype=np.float32), 0.0, 1.0)
    r = np.clip(np.asarray(rev_prob, dtype=np.float32), 0.0, 1.0)
    if f.shape != r.shape:
        raise ValueError(f"Shape mismatch between normal {f.shape} and control {r.shape}")

    vm = np.ones_like(f, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if not np.any(vm):
        vm = np.ones_like(f, dtype=bool)

    f_vals, r_vals = f[vm], r[vm]
    p99_f, p99_r = float(np.percentile(f_vals, 99.0)), float(np.percentile(r_vals, 99.0))
    sharp_f, sharp_r = compute_stroke_sharpness(f), compute_stroke_sharpness(r)

    if polarity == "forward":
        reading_side = "forward"
    elif polarity == "reverse":
        reading_side = "reverse"
    else:
        score_f = p99_f * (1.0 + sharp_f)
        score_r = p99_r * (1.0 + sharp_r)
        reading_side = "forward" if score_f >= score_r else "reverse"

    reading = f if reading_side == "forward" else r
    control = r if reading_side == "forward" else f
    chiral = np.maximum(0.0, reading - control)

    read_vals = reading[vm]
    ctrl_vals = control[vm]
    chiral_vals = chiral[vm]

    p99_read = float(np.percentile(read_vals, 99.0))
    p99_ctrl = float(np.percentile(ctrl_vals, 99.0))
    p995_read = float(np.percentile(read_vals, 99.5))
    p995_ctrl = float(np.percentile(ctrl_vals, 99.5))
    mean_read = float(np.mean(read_vals))
    mean_ctrl = float(np.mean(ctrl_vals))

    cmask = _candidate_mask(reading, active_threshold=active_threshold, valid_mask=vm)
    act_read = float(np.mean(reading[cmask]))
    act_ctrl = float(np.mean(control[cmask]))

    metrics: dict[str, Any] = {
        "reading_side": reading_side,
        "control_side": "reverse" if reading_side == "forward" else "forward",
        "p99_fwd": round(p99_f, 5),
        "p99_rev": round(p99_r, 5),
        "p99_reading": round(p99_read, 5),
        "p99_control": round(p99_ctrl, 5),
        "p995_reading": round(p995_read, 5),
        "p995_control": round(p995_ctrl, 5),
        "mean_reading": round(mean_read, 5),
        "mean_control": round(mean_ctrl, 5),
        "active_pixels": int(np.sum(cmask)),
        "active_mean_reading": round(act_read, 5),
        "active_mean_control": round(act_ctrl, 5),
        "chiral_lift_p99": round(float(p99_read / max(p99_ctrl, 1e-4)), 4),
        "chiral_lift_p995": round(float(p995_read / max(p995_ctrl, 1e-4)), 4),
        "chiral_lift_mean": round(float(mean_read / max(mean_ctrl, 1e-4)), 4),
        "chiral_lift_active": round(float(act_read / max(act_ctrl, 1e-4)), 4),
        "chiral_p99": round(float(np.percentile(chiral_vals, 99.0)), 5),
        "chiral_p995": round(float(np.percentile(chiral_vals, 99.5)), 5),
        "chiral_mean": round(float(np.mean(chiral_vals)), 5),
        "symmetric_mean": round(float(np.mean(np.minimum(read_vals, ctrl_vals))), 5),
        "sharpness_reading": round(sharp_f if reading_side == "forward" else sharp_r, 5),
        "sharpness_control": round(sharp_r if reading_side == "forward" else sharp_f, 5),
    }
    return metrics, reading, control, chiral


def compute_offsheet_localization(
    on_sheet_prob: np.ndarray,
    minus_prob: np.ndarray,
    plus_prob: np.ndarray,
    *,
    offset_vx: int = 8,
    active_threshold: float = 0.25,
    exact_unpadded: bool = True,
    stack_depth: int | None = None,
    min_bleed_depth: int = MIN_OFFSHEET_BLEED_DEPTH,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare on-sheet (0 vx) candidate ink against (-offset, +offset) off-sheet layers."""
    on = np.clip(np.asarray(on_sheet_prob, dtype=np.float32), 0.0, 1.0)
    mn = np.clip(np.asarray(minus_prob, dtype=np.float32), 0.0, 1.0)
    pl = np.clip(np.asarray(plus_prob, dtype=np.float32), 0.0, 1.0)
    if not (on.shape == mn.shape == pl.shape):
        raise ValueError(f"Off-sheet shape mismatch: on={on.shape}, minus={mn.shape}, plus={pl.shape}")

    vm = np.ones_like(on, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if not np.any(vm):
        vm = np.ones_like(on, dtype=bool)

    cmask = _candidate_mask(on, active_threshold=active_threshold, valid_mask=vm)
    act_on = float(np.mean(on[cmask]))
    act_minus = float(np.mean(mn[cmask]))
    act_plus = float(np.mean(pl[cmask]))
    act_off_max = max(act_minus, act_plus)
    act_off_mean = 0.5 * (act_minus + act_plus)

    p99_on = float(np.percentile(on[vm], 99.0))
    p99_minus = float(np.percentile(mn[vm], 99.0))
    p99_plus = float(np.percentile(pl[vm], 99.0))
    p99_off_max = max(p99_minus, p99_plus)

    loc_ratio_active = float(act_on / max(act_off_max, 1e-4))
    loc_ratio_mean = float(act_on / max(act_off_mean, 1e-4))
    loc_ratio_p99 = float(p99_on / max(p99_off_max, 1e-4))
    bleed_fraction = float(act_off_max / max(act_on, 1e-4))

    depth_int = int(stack_depth) if stack_depth is not None else None
    min_d = max(1, int(min_bleed_depth))
    short_stack_bleed_na = (
        not exact_unpadded
        and depth_int is not None
        and depth_int < min_d
    )

    return {
        "offset_vx": int(offset_vx),
        "mode": (
            "short_stack_na"
            if short_stack_bleed_na
            else ("exact_subslab" if exact_unpadded else "edge_padded_shift")
        ),
        "exact_unpadded": bool(exact_unpadded),
        "stack_depth": depth_int,
        "min_bleed_depth": min_d,
        "bleed_measurable": not short_stack_bleed_na,
        "bleed_display": f"N/A (depth<{min_d})" if short_stack_bleed_na else f"{bleed_fraction * 100:.0f}%",
        "p99_minus": round(p99_minus, 5),
        "p99_on": round(p99_on, 5),
        "p99_plus": round(p99_plus, 5),
        "active_mean_minus": round(act_minus, 5),
        "active_mean_on": round(act_on, 5),
        "active_mean_plus": round(act_plus, 5),
        "localization_ratio_active": None if short_stack_bleed_na else round(loc_ratio_active, 4),
        "localization_ratio_mean": None if short_stack_bleed_na else round(loc_ratio_mean, 4),
        "localization_ratio_p99": None if short_stack_bleed_na else round(loc_ratio_p99, 4),
        "bleed_fraction": None if short_stack_bleed_na else round(bleed_fraction, 4),
        "dominant_offsheet": "minus" if act_minus >= act_plus else "plus",
    }


def format_offsheet_card_text(
    off: dict[str, Any],
    input_shape: Sequence[int] | None = None,
    *,
    min_bleed_depth: int = MIN_OFFSHEET_BLEED_DEPTH,
) -> dict[str, str]:
    """Format off-sheet panel subtitles and footer text, guarding shallow edge-padded stacks."""
    dv = int(off["offset_vx"])
    min_d = max(1, int(off.get("min_bleed_depth", min_bleed_depth)))
    stack_d = off.get("stack_depth")
    if stack_d is None and input_shape is not None and len(input_shape) == 3:
        stack_d = int(input_shape[0])

    bleed_na = (
        off.get("bleed_measurable") is False
        or off.get("bleed_fraction") is None
        or (
            not bool(off.get("exact_unpadded", True))
            and stack_d is not None
            and int(stack_d) < min_d
        )
    )
    if bleed_na:
        depth_tag = f"depth={int(stack_d)}<{min_d} edge-pad" if stack_d is not None else f"depth<{min_d} edge-pad"
        return {
            "minus_title": f"4. Off-Sheet (-{dv} vx, edge-pad)",
            "minus_sub": f"p99={off['p99_minus']:.3f}  act={off['active_mean_minus']:.3f}",
            "on_sub": f"p99={off['p99_on']:.3f}  act={off['active_mean_on']:.3f}  loc=N/A",
            "plus_title": f"6. Off-Sheet (+{dv} vx, edge-pad)",
            "plus_sub": f"p99={off['p99_plus']:.3f} act={off['active_mean_plus']:.3f} bleed=N/A (depth<{min_d})",
            "footer": (
                f"OFF-SHEET (-{dv}/0/+{dv} vx, {depth_tag}): "
                f"-{dv}={off['active_mean_minus']:.3f}  0={off['active_mean_on']:.3f}  "
                f"+{dv}={off['active_mean_plus']:.3f} | loc_ratio=N/A  bleed=N/A (depth<{min_d})"
            ),
        }

    tag = "exact" if off.get("exact_unpadded", True) else "advisory/edge-pad"
    loc_act = float(off["localization_ratio_active"])
    bleed_pct = float(off["bleed_fraction"]) * 100.0
    return {
        "minus_title": f"4. Off-Sheet (-{dv} vx)",
        "minus_sub": f"p99={off['p99_minus']:.3f}  cand_mean={off['active_mean_minus']:.3f}",
        "on_sub": f"p99={off['p99_on']:.3f}  cand_mean={off['active_mean_on']:.3f}  loc={loc_act:.2f}x",
        "plus_title": f"6. Off-Sheet (+{dv} vx)",
        "plus_sub": f"p99={off['p99_plus']:.3f}  cand_mean={off['active_mean_plus']:.3f}  bleed={bleed_pct:.0f}%",
        "footer": (
            f"OFF-SHEET (-{dv}/0/+{dv} vx, {tag}): "
            f"-{dv}={off['active_mean_minus']:.3f}  0={off['active_mean_on']:.3f}  "
            f"+{dv}={off['active_mean_plus']:.3f} | loc_ratio={loc_act:.2f}x  "
            f"bleed={bleed_pct:.1f}%"
        ),
    }


def compute_tile_seam_score(prob_2d: np.ndarray, tile_size: int, stride: int) -> dict[str, Any]:
    """Check gradient continuity across actual tile boundaries to verify Hann blending."""
    p = np.asarray(prob_2d, dtype=np.float32)
    h, w = p.shape
    dy = np.abs(np.diff(p, axis=0))
    dx = np.abs(np.diff(p, axis=1))

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    y_seams = sorted({y for y in ys if 0 < y < h - 1})
    x_seams = sorted({x for x in xs if 0 < x < w - 1})
    seam_grads: list[float] = []
    for y in y_seams:
        band = [idx for idx in (y - 2, y - 1, y) if 0 <= idx < dy.shape[0]]
        if band:
            seam_grads.append(float(np.max(np.mean(dy[band, :], axis=1))))
    for x in x_seams:
        band = [idx for idx in (x - 2, x - 1, x) if 0 <= idx < dx.shape[1]]
        if band:
            seam_grads.append(float(np.max(np.mean(dx[:, band], axis=0))))

    interior_grad = float(0.5 * (float(np.mean(dy)) + float(np.mean(dx))))
    seam_grad = float(np.mean(seam_grads)) if seam_grads else interior_grad
    seam_ratio = 1.0 if not seam_grads else float(seam_grad / max(interior_grad, 1e-5))
    overlap_pct = round(100.0 * max(0.0, 1.0 - float(stride) / max(float(tile_size), 1.0)), 1)
    return {
        "tile_size": int(tile_size),
        "tile_stride": int(stride),
        "overlap_pct": overlap_pct,
        "hann_window": True,
        "n_internal_seams": len(y_seams) + len(x_seams),
        "seam_grad_ratio": round(seam_ratio, 4),
        "seam_safe": bool(not seam_grads or seam_ratio <= 1.35),
    }


def classify_verification(
    chiral_metrics: dict[str, Any],
    offsheet_metrics: dict[str, Any] | None,
    *,
    min_signal: float = 0.15,
    min_chiral_signal: float = 0.10,
    min_chiral_ratio: float = 1.5,
    min_offsheet_ratio: float = 1.35,
) -> dict[str, Any]:
    """Classify a candidate into PASS / BORDERLINE / FAIL with explicit reasons."""
    sig_p99 = float(chiral_metrics["p99_reading"])
    chiral_p99 = float(chiral_metrics["chiral_p99"])
    lift_p99 = float(chiral_metrics["chiral_lift_p99"])
    lift_act = float(chiral_metrics["chiral_lift_active"])
    best_lift = max(lift_p99, lift_act)

    signal_ok = sig_p99 >= min_signal and chiral_p99 >= min_chiral_signal
    signal_weak = sig_p99 >= 0.5 * min_signal and chiral_p99 >= 0.5 * min_chiral_signal
    chiral_ok = lift_p99 >= min_chiral_ratio and lift_act >= max(1.25, min_chiral_ratio - 0.15)
    chiral_border = best_lift >= 1.20

    reasons: list[str] = []
    if sig_p99 < 0.5 * min_signal:
        reasons.append(f"low ink signal (p99={sig_p99:.3f} < {0.5 * min_signal:.3f})")
    elif not signal_ok:
        reasons.append(f"moderate ink signal (p99={sig_p99:.3f}, chiral_p99={chiral_p99:.3f})")

    if not chiral_border:
        reasons.append(
            f"symmetric non-chiral response (p99_lift={lift_p99:.2f}x, active_lift={lift_act:.2f}x)"
        )
    elif not chiral_ok:
        reasons.append(
            f"borderline chiral lift (p99_lift={lift_p99:.2f}x, active_lift={lift_act:.2f}x)"
        )

    offsheet_enforced = offsheet_metrics is not None and bool(
        offsheet_metrics.get("exact_unpadded", True)
    )
    offsheet_ok = True
    offsheet_border = True
    if offsheet_enforced and offsheet_metrics is not None:
        loc_act = float(offsheet_metrics["localization_ratio_active"])
        loc_mean = float(offsheet_metrics.get("localization_ratio_mean", loc_act))
        bleed = float(offsheet_metrics["bleed_fraction"])
        offsheet_ok = loc_act >= min_offsheet_ratio
        # One-sided proximity (one offset drops sharply while the other stays close) -> BORDERLINE
        offsheet_border = loc_act >= 1.12 or (chiral_ok and loc_mean >= min_offsheet_ratio)
        if not offsheet_border:
            reasons.append(
                f"off-sheet bleed across +/-{offsheet_metrics['offset_vx']}vx "
                f"(loc_ratio={loc_act:.2f}x, bleed={bleed * 100:.0f}%)"
            )
        elif not offsheet_ok:
            dom = "-" if offsheet_metrics.get("dominant_offsheet") == "minus" else "+"
            reasons.append(
                f"one-sided {dom}{offsheet_metrics['offset_vx']}vx proximity "
                f"(worst_loc={loc_act:.2f}x, mean_loc={loc_mean:.2f}x; check surface snap)"
            )

    if signal_ok and chiral_ok and offsheet_ok:
        verdict = "PASS"
        if not reasons:
            if offsheet_enforced and offsheet_metrics is not None:
                reasons.append(
                    f"strong chiral lift ({lift_p99:.2f}x p99 / {lift_act:.2f}x active) "
                    f"and single-sheet lock ({offsheet_metrics['localization_ratio_active']:.2f}x vs +/-{offsheet_metrics['offset_vx']}vx)"
                )
            elif offsheet_metrics is not None:
                if offsheet_metrics.get("bleed_measurable") is False or offsheet_metrics.get("bleed_fraction") is None:
                    d_val = offsheet_metrics.get("stack_depth")
                    min_d = int(offsheet_metrics.get("min_bleed_depth", MIN_OFFSHEET_BLEED_DEPTH))
                    depth_note = f"depth={d_val}<{min_d}" if d_val is not None else f"depth<{min_d}"
                    reasons.append(
                        f"strong chiral lift ({lift_p99:.2f}x p99 / {lift_act:.2f}x active); "
                        f"off-sheet +/-{offsheet_metrics['offset_vx']}vx bleed=N/A ({depth_note}; provide >=33 layers for unpadded bleed gate)"
                    )
                else:
                    reasons.append(
                        f"strong chiral lift ({lift_p99:.2f}x p99 / {lift_act:.2f}x active); "
                        f"off-sheet +/-{offsheet_metrics['offset_vx']}vx advisory (provide >=33 layers for unpadded bleed gate)"
                    )
            else:
                reasons.append(
                    f"strong chiral lift ({lift_p99:.2f}x p99 / {lift_act:.2f}x active)"
                )
    elif signal_weak and chiral_border and offsheet_border:
        verdict = "BORDERLINE"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "passed": verdict == "PASS",
        "checks": {
            "signal_ok": signal_ok,
            "chiral_ok": chiral_ok,
            "offsheet_ok": offsheet_ok if offsheet_enforced else None,
        },
        "thresholds": {
            "min_signal": float(min_signal),
            "min_chiral_signal": float(min_chiral_signal),
            "min_chiral_ratio": float(min_chiral_ratio),
            "min_offsheet_ratio": float(min_offsheet_ratio),
        },
        "reasons": reasons,
    }


def _render_white_on_black_rgb(prob_2d: np.ndarray, max_dim: int = 320) -> Image.Image:
    """Render a crisp white-on-black [0, 1] ink probability map as RGB."""
    u8 = np.rint(np.clip(np.asarray(prob_2d, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="L").convert("RGB")
    h, w = u8.shape
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    return img


def _fit_panel(img: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    if img.size == target_size:
        return img
    return img.resize(target_size, Image.BILINEAR)


def save_verify_card_png(
    out_path: str | Path,
    *,
    ct_mid: np.ndarray | None,
    reading_prob: np.ndarray,
    control_prob: np.ndarray,
    chiral_prob: np.ndarray,
    minus_prob: np.ndarray | None,
    plus_prob: np.ndarray | None,
    report: dict[str, Any],
    max_panel_dim: int = 320,
) -> Path:
    """Render a crisp publication-ready PNG verification card (`verify_card.png`)."""
    pw_img = _render_white_on_black_rgb(reading_prob, max_dim=max_panel_dim)
    pw, ph = pw_img.size
    pw = max(pw, 224)
    ph = max(ph, 224)
    panel_size = (pw, ph)

    if ct_mid is not None:
        ct_panel = _fit_panel(_render_ct_slice_rgb(ct_mid, max_dim=max_panel_dim), panel_size)
        ct_title = "1. Raw CT Surface (0 vx)"
    else:
        ct_panel = Image.new("RGB", panel_size, (26, 30, 38))
        d_ct = ImageDraw.Draw(ct_panel)
        d_ct.text((16, ph // 2 - 8), "CT slice not supplied", fill=(150, 160, 175), font=_load_font(13))
        ct_title = "1. Raw CT Surface (n/a)"

    cm = report["chiral"]
    off = report.get("offsheet")
    verdict = str(report["verdict"])

    row1 = [
        (ct_title, f"shape={reading_prob.shape[0]}x{reading_prob.shape[1]}", ct_panel, (58, 66, 82)),
        (
            f"2. Ink Map ({cm['reading_side']}, White-on-Black)",
            f"p99={cm['p99_reading']:.3f}  act={cm['active_mean_reading']:.3f}  sharp={cm['sharpness_reading']:.3f}",
            _fit_panel(pw_img, panel_size),
            (72, 148, 212),
        ),
        (
            "3. Clean Chiral max(0, read - ctrl)",
            f"lift p99={cm['chiral_lift_p99']:.2f}x  act={cm['chiral_lift_active']:.2f}x  mean={cm['chiral_lift_mean']:.2f}x",
            _fit_panel(_colorize(chiral_prob, max_dim=max_panel_dim), panel_size),
            (58, 66, 82),
        ),
    ]

    off_text: dict[str, str] | None = None
    if minus_prob is not None and plus_prob is not None and off is not None:
        off_text = format_offsheet_card_text(off, report.get("input_shape"))
        row2 = [
            (
                off_text["minus_title"],
                off_text["minus_sub"],
                _fit_panel(_render_white_on_black_rgb(minus_prob, max_dim=max_panel_dim), panel_size),
                (58, 66, 82),
            ),
            (
                "5. On-Sheet Reference (0 vx)",
                off_text["on_sub"],
                _fit_panel(pw_img, panel_size),
                (46, 178, 108) if verdict == "PASS" else (210, 155, 35) if verdict == "BORDERLINE" else (215, 65, 75),
            ),
            (
                off_text["plus_title"],
                off_text["plus_sub"],
                _fit_panel(_render_white_on_black_rgb(plus_prob, max_dim=max_panel_dim), panel_size),
                (58, 66, 82),
            ),
        ]
    else:
        sym = np.minimum(reading_prob, control_prob)
        row2 = [
            (
                f"4. Control ({cm['control_side']} / 180 deg)",
                f"p99={cm['p99_control']:.3f}  cand_mean={cm['active_mean_control']:.3f}",
                _fit_panel(_render_white_on_black_rgb(control_prob, max_dim=max_panel_dim), panel_size),
                (58, 66, 82),
            ),
            (
                "5. Symmetric Artifact min(read, ctrl)",
                f"sym_mean={cm['symmetric_mean']:.4f}",
                _fit_panel(_colorize(sym, max_dim=max_panel_dim), panel_size),
                (58, 66, 82),
            ),
            (
                "6. Off-Sheet (-8 / +8 vx)",
                "not evaluated (pass 3D CT or --prob-minus/--prob-plus)",
                Image.new("RGB", panel_size, (22, 25, 32)),
                (58, 66, 82),
            ),
        ]

    pad = 16
    hdr_h = 68
    title_h = 36
    cols = 3
    cw = cols * pw + (cols + 1) * pad

    f_hdr = _load_font(17)
    f_badge = _load_font(18)
    f_sub = _load_font(12)
    f_title = _load_font(13)
    f_meta = _load_font(11)

    line1 = (
        f"CHIRAL LIFT: p99={cm['chiral_lift_p99']:.2f}x  mean={cm['chiral_lift_mean']:.2f}x  "
        f"active={cm['chiral_lift_active']:.2f}x | p99_read={cm['p99_reading']:.3f}  "
        f"p99_ctrl={cm['p99_control']:.3f}  chiral_p99={cm['chiral_p99']:.3f}  side={cm['reading_side']}"
    )
    if off is not None:
        line2 = (
            off_text["footer"]
            if off_text is not None
            else format_offsheet_card_text(off, report.get("input_shape"))["footer"]
        )
    else:
        line2 = "OFF-SHEET CHECK: skipped (provide 3D CT volume or --prob-minus / --prob-plus)"

    ts = report.get("tile_safety")
    ts_str = (
        f"Hann {ts['tile_size']}px / stride {ts['tile_stride']} ({ts['overlap_pct']:.0f}% overlap, seam={ts['seam_grad_ratio']:.2f})"
        if ts
        else "precomputed prob map"
    )
    reason_str = "; ".join(report.get("reasons", []))
    line3_raw = f"TILE SAFETY: {ts_str} | VERDICT: {reason_str}"

    probe_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_text_w = cw - 2 * pad - 20
    footer_lines: list[tuple[str, tuple[int, int, int]]] = []
    for ln in _wrap_text(probe_draw, line1, f_meta, max_text_w, max_lines=2):
        footer_lines.append((ln, (224, 232, 245)))
    for ln in _wrap_text(probe_draw, line2, f_meta, max_text_w, max_lines=2):
        footer_lines.append((ln, (190, 206, 226)))
    v_col = (120, 232, 155) if verdict == "PASS" else (246, 202, 86) if verdict == "BORDERLINE" else (255, 118, 124)
    for ln in _wrap_text(probe_draw, line3_raw, f_meta, max_text_w, max_lines=2):
        footer_lines.append((ln, v_col))

    ftr_h = 20 + len(footer_lines) * 19
    ch = hdr_h + 2 * (ph + title_h + pad) + pad + ftr_h

    canvas = Image.new("RGB", (cw, ch), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Top header banner
    draw.rectangle((0, 0, cw, hdr_h), fill=(21, 26, 35))
    draw.line((0, hdr_h - 1, cw, hdr_h - 1), fill=(48, 56, 72), width=1)
    title_str = f"VESUVIUS-LITE v{__version__}  |  FIRST LETTERS VERIFICATION CARD"
    draw.text((pad, 11), title_str, fill=(242, 246, 252), font=f_hdr)

    cand_label = str(report.get("candidate_label", "candidate"))
    models_str = ",".join(m["name"] for m in report.get("models", [])) or "precomputed-prob"
    sub_str = f"Target: {cand_label}   |   Models: {models_str}   |   Chiral mode: {report.get('chiral_mode', 'depth-reverse')}"
    draw.text((pad, 39), _wrap_text(draw, sub_str, f_sub, cw - 2 * pad - 170, max_lines=1)[0], fill=(158, 170, 190), font=f_sub)

    badge_colors = {
        "PASS": ((31, 136, 61), (255, 255, 255)),
        "BORDERLINE": ((184, 134, 11), (255, 255, 255)),
        "FAIL": ((207, 34, 46), (255, 255, 255)),
    }
    b_bg, b_fg = badge_colors.get(verdict, ((90, 96, 110), (255, 255, 255)))
    bw = 150
    bx0, by0, bx1, by1 = cw - pad - bw, 14, cw - pad, hdr_h - 14
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=8, fill=b_bg)
    bbox = draw.textbbox((0, 0), verdict, font=f_badge)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((bx0 + (bw - tw) // 2, by0 + (by1 - by0 - th) // 2 - 2), verdict, fill=b_fg, font=f_badge)

    # Paste 2x3 panels
    for r_idx, row in enumerate((row1, row2)):
        y_top = hdr_h + pad + r_idx * (ph + title_h + pad)
        for c_idx, (ptitle, psub, pimg, border_col) in enumerate(row):
            x0 = pad + c_idx * (pw + pad)
            draw.text((x0 + 2, y_top), _wrap_text(draw, ptitle, f_title, pw, max_lines=1)[0], fill=(235, 240, 248), font=f_title)
            draw.text((x0 + 2, y_top + 17), _wrap_text(draw, psub, f_meta, pw, max_lines=1)[0], fill=(152, 164, 182), font=f_meta)
            iy = y_top + title_h
            canvas.paste(pimg, (x0, iy))
            draw.rectangle((x0 - 1, iy - 1, x0 + pw, iy + ph), outline=border_col, width=2)

    # Bottom metrics card
    fy0 = ch - ftr_h - 4
    draw.rounded_rectangle((pad, fy0, cw - pad, ch - 10), radius=6, fill=(21, 26, 35), outline=(48, 56, 72))
    for i, (line_txt, line_col) in enumerate(footer_lines):
        draw.text((pad + 10, fy0 + 9 + i * 19), line_txt, fill=line_col, font=f_meta)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True, compress_level=9)
    return out_p


def _run_ensemble_on_slabs(
    model_specs: Sequence[str | Path],
    slabs: dict[str, np.ndarray],
    *,
    combine: str = "logit",
    antiflood: bool = False,
    antiflood_threshold: float = -2.0,
    threads: int = 2,
    tile_size: int = 256,
    stride: int = 128,
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    precision: str | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], int]:
    """Run each ONNX model sequentially across all requested slabs to cap peak RSS."""
    logits_acc: dict[str, list[np.ndarray]] = {k: [] for k in slabs}
    probs_acc: dict[str, list[np.ndarray]] = {k: [] for k in slabs}
    model_records: list[dict[str, Any]] = []
    model_depth = 17

    for spec in model_specs:
        m_path, resolve_meta = resolve_onnx_model(
            spec,
            hf_repo=hf_repo,
            cache_dir=cache_dir,
            local_dir=local_dir,
            base_url=base_url,
            precision=precision,
        )
        t0 = time.perf_counter()
        runner = ONNXInkRunner(m_path, threads=threads)
        if runner.expected_input_depth is not None:
            model_depth = int(runner.expected_input_depth)

        per_slab_p99: dict[str, float] = {}
        for key, slab in slabs.items():
            prob, logit = predict_stack_2d(
                runner,
                slab,
                tile_size=tile_size,
                stride=stride,
                antiflood=antiflood,
                antiflood_threshold=antiflood_threshold,
                return_logits=True,
            )
            logits_acc[key].append(logit)
            probs_acc[key].append(prob)
            per_slab_p99[key] = round(float(np.percentile(prob, 99.0)), 5)

        model_records.append(
            {
                "name": resolve_meta["name"],
                "path": str(m_path),
                "source": resolve_meta["source"],
                "precision_resolved": resolve_meta.get("precision_resolved"),
                "sha256": sha256_file(m_path),
                "size_mb": round(m_path.stat().st_size / (1024 * 1024), 2),
                "slab_p99": per_slab_p99,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        )
        del runner
        gc.collect()

    out_probs: dict[str, np.ndarray] = {}
    for key in slabs:
        if combine == "logit":
            out_probs[key] = sigmoid(np.mean(np.stack(logits_acc[key], axis=0), axis=0)).astype(
                np.float32
            )
        else:
            out_probs[key] = np.mean(np.stack(probs_acc[key], axis=0), axis=0).astype(np.float32)

    return out_probs, model_records, model_depth


def run_verify(
    *,
    out_dir: str | Path,
    stack_dhw: np.ndarray | None = None,
    input_path: str | Path | None = None,
    input_key: str | None = None,
    tifxyz_dir: str | Path | None = None,
    zarr_store: str | Path | None = None,
    zarr_level: str = "0",
    cache_mb: float = 512.0,
    mask_jumps: bool = True,
    max_jump_vx: float | None = None,
    upsample_to_1vx: bool = False,
    upsample_interp: str = "bilinear",
    crop_zyx: tuple[int, int, int] | None = None,
    patch_size: tuple[int, int] = (256, 256),
    prob_map_path: str | Path | None = None,
    prob_rev_path: str | Path | None = None,
    prob_minus_path: str | Path | None = None,
    prob_plus_path: str | Path | None = None,
    ct_path: str | Path | None = None,
    model_specs: Sequence[str | Path] = DEFAULT_VERIFY_MODELS,
    chiral_mode: str = "depth-reverse",
    polarity: str = "auto",
    depth_offset: int = 8,
    skip_offsheet: bool = False,
    model_depth: int | None = None,
    combine: str = "logit",
    tile_size: int = 256,
    tile_stride: int | None = None,
    antiflood: bool = False,
    antiflood_threshold: float = -2.0,
    min_signal: float = 0.15,
    min_chiral_signal: float = 0.10,
    min_chiral_ratio: float = 1.5,
    min_offsheet_ratio: float = 1.35,
    threads: int = 2,
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    precision: str | None = None,
    candidate_label: str | None = None,
) -> dict[str, Any]:
    """Run one-command First Letters candidate verification and write report + card PNG."""
    if chiral_mode not in ("depth-reverse", "rot180", "both"):
        raise ValueError(
            f"Unsupported chiral_mode: {chiral_mode!r} (expected 'depth-reverse', 'rot180', or 'both')"
        )

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stride = int(tile_stride) if tile_stride is not None else max(1, int(tile_size) // 2)
    off_vx = max(1, int(depth_offset))

    stream_info: dict[str, Any] | None = None
    model_records: list[dict[str, Any]] = []
    tile_safety: dict[str, Any] | None = None
    rot180_consistency: dict[str, Any] | None = None
    ct_mid: np.ndarray | None = None
    minus_prob: np.ndarray | None = None
    plus_prob: np.ndarray | None = None
    offsheet_metrics: dict[str, Any] | None = None
    label = candidate_label

    if prob_map_path is not None:
        # Precomputed probability map mode (bring-your-own-model)
        fwd_prob, _ = to_prob_and_u8(load_array(prob_map_path, key=input_key))
        if fwd_prob.ndim == 3:
            fwd_prob = fwd_prob.max(axis=0)
        if label is None:
            label = Path(prob_map_path).stem

        if prob_rev_path is not None:
            rev_prob, _ = to_prob_and_u8(load_array(prob_rev_path, key=input_key))
            if rev_prob.ndim == 3:
                rev_prob = rev_prob.max(axis=0)
        else:
            # Without an explicit control map, compare against 180-deg rotated map as fallback note
            rev_prob = np.rot90(fwd_prob, 2).copy()
            chiral_mode = "rot180-self-fallback"

        if ct_path is not None:
            ct_arr = load_array(ct_path, key=input_key)
            ct_mid = ct_arr[ct_arr.shape[0] // 2] if ct_arr.ndim == 3 else ct_arr

        chiral_metrics, reading_prob, control_prob, chiral_prob = compute_chiral_lift(
            fwd_prob, rev_prob, polarity=polarity
        )

        if not skip_offsheet and prob_minus_path is not None and prob_plus_path is not None:
            minus_prob, _ = to_prob_and_u8(load_array(prob_minus_path, key=input_key))
            plus_prob, _ = to_prob_and_u8(load_array(prob_plus_path, key=input_key))
            if minus_prob.ndim == 3:
                minus_prob = minus_prob.max(axis=0)
            if plus_prob.ndim == 3:
                plus_prob = plus_prob.max(axis=0)
            offsheet_metrics = compute_offsheet_localization(
                reading_prob,
                minus_prob,
                plus_prob,
                offset_vx=off_vx,
                exact_unpadded=True,
            )
    else:
        # Full ONNX DynConv inference mode on CT surface volume or ZYX patch
        if not model_specs:
            raise ValueError("model_specs must contain at least one ONNX model path or preset")

        # Peek first model's expected input depth when not explicitly specified
        resolved_depth = int(model_depth) if model_depth is not None else 17
        first_p, _ = resolve_onnx_model(
            model_specs[0],
            hf_repo=hf_repo,
            cache_dir=cache_dir,
            local_dir=local_dir,
            base_url=base_url,
            precision=precision,
        )
        if model_depth is None:
            peek = ONNXInkRunner(first_p, threads=1)
            if peek.expected_input_depth is not None:
                resolved_depth = int(peek.expected_input_depth)
            del peek

        needed_depth = resolved_depth + (0 if skip_offsheet else 2 * off_vx)

        active_surface_mask: np.ndarray | None = None
        if stack_dhw is None:
            if tifxyz_dir is not None and zarr_store is not None:
                from .s3_stream import extract_tifxyz_slab

                stack_dhw, stream_info, active_surface_mask = extract_tifxyz_slab(
                    tifxyz_dir,
                    zarr_store,
                    layers=needed_depth,
                    step=1.0,
                    direction="forward",
                    level=zarr_level,
                    max_cache_mb=cache_mb,
                    mask_jumps=mask_jumps,
                    max_jump_vx=max_jump_vx,
                    upsample_to_1vx=upsample_to_1vx,
                    upsample_interp=upsample_interp,
                    return_masks=True,
                )
                if label is None:
                    label = Path(tifxyz_dir).name
            elif zarr_store is not None and crop_zyx is not None:
                stack_dhw, stream_info = extract_zarr_zyx_patch(
                    zarr_store,
                    crop_zyx,
                    patch_depth=needed_depth,
                    patch_hw=patch_size,
                    level=zarr_level,
                    max_cache_mb=cache_mb,
                )
                if label is None:
                    label = f"zyx_{crop_zyx[0]}_{crop_zyx[1]}_{crop_zyx[2]}"
            elif input_path is not None:
                stack_dhw = load_stack_array(input_path, key=input_key)
                if crop_zyx is not None:
                    stack_dhw = crop_zyx_patch(
                        stack_dhw,
                        crop_zyx,
                        patch_depth=needed_depth,
                        patch_hw=patch_size,
                    )
                if label is None:
                    label = Path(input_path).stem
            else:
                raise ValueError(
                    "Provide --input, (--tifxyz and --zarr), (--zarr and --crop-zyx), or --prob-map."
                )
        elif crop_zyx is not None:
            stack_dhw = crop_zyx_patch(
                stack_dhw, crop_zyx, patch_depth=needed_depth, patch_hw=patch_size
            )

        if label is None:
            label = "volume_candidate"

        center_slab = fit_stack_depth(stack_dhw, resolved_depth)
        ct_mid = center_slab[center_slab.shape[0] // 2]

        slabs_to_run: dict[str, np.ndarray] = {"fwd": center_slab}
        if chiral_mode in ("depth-reverse", "both"):
            slabs_to_run["rev"] = np.ascontiguousarray(center_slab[::-1])
        if chiral_mode in ("rot180", "both"):
            slabs_to_run["rot180"] = np.ascontiguousarray(np.rot90(center_slab, 2, axes=(1, 2)))

        exact_off = True
        if not skip_offsheet:
            minus_slab, ex_m = extract_depth_offset_slab(
                stack_dhw, -off_vx, target_depth=resolved_depth
            )
            plus_slab, ex_p = extract_depth_offset_slab(
                stack_dhw, +off_vx, target_depth=resolved_depth
            )
            exact_off = bool(ex_m and ex_p)
            slabs_to_run["minus"] = minus_slab
            slabs_to_run["plus"] = plus_slab

        probs, model_records, resolved_depth = _run_ensemble_on_slabs(
            model_specs,
            slabs_to_run,
            combine=combine,
            antiflood=antiflood,
            antiflood_threshold=antiflood_threshold,
            threads=threads,
            tile_size=tile_size,
            stride=stride,
            hf_repo=hf_repo,
            cache_dir=cache_dir,
            local_dir=local_dir,
            base_url=base_url,
            precision=precision,
        )

        if active_surface_mask is not None and mask_jumps:
            for k in list(probs):
                probs[k] = np.where(active_surface_mask, probs[k], 0.0).astype(np.float32)

        fwd_prob = probs["fwd"]
        if "rot180" in probs:
            rot180_unrot = np.rot90(probs["rot180"], 2).copy()
            if active_surface_mask is not None and mask_jumps:
                rot180_unrot = np.where(active_surface_mask, rot180_unrot, 0.0).astype(np.float32)
            r_corr = (
                float(np.corrcoef(fwd_prob.ravel(), rot180_unrot.ravel())[0, 1])
                if np.std(fwd_prob) > EPS and np.std(rot180_unrot) > EPS
                else 0.0
            )
            rot180_consistency = {
                "pearson_r_0_vs_180": round(r_corr, 4),
                "p99_rot180": round(float(np.percentile(rot180_unrot, 99.0)), 5),
                "mean_abs_diff": round(float(np.mean(np.abs(fwd_prob - rot180_unrot))), 5),
            }
        else:
            rot180_unrot = None

        if chiral_mode == "rot180":
            assert rot180_unrot is not None
            ctrl_raw = rot180_unrot
        else:
            ctrl_raw = probs["rev"]

        metric_mask = active_surface_mask if (active_surface_mask is not None and mask_jumps) else None
        chiral_metrics, reading_prob, control_prob, chiral_prob = compute_chiral_lift(
            fwd_prob, ctrl_raw, polarity=polarity, valid_mask=metric_mask
        )

        # If reading side is reverse, run off-sheet slabs in reverse depth order too for parity!
        if not skip_offsheet:
            if chiral_metrics["reading_side"] == "reverse" and chiral_mode != "rot180":
                rev_off_slabs = {
                    "minus_r": np.ascontiguousarray(slabs_to_run["minus"][::-1]),
                    "plus_r": np.ascontiguousarray(slabs_to_run["plus"][::-1]),
                }
                rev_off_probs, _, _ = _run_ensemble_on_slabs(
                    model_specs,
                    rev_off_slabs,
                    combine=combine,
                    antiflood=antiflood,
                    antiflood_threshold=antiflood_threshold,
                    threads=threads,
                    tile_size=tile_size,
                    stride=stride,
                    hf_repo=hf_repo,
                    cache_dir=cache_dir,
                    local_dir=local_dir,
                    base_url=base_url,
                )
                minus_prob = rev_off_probs["minus_r"]
                plus_prob = rev_off_probs["plus_r"]
                if metric_mask is not None:
                    minus_prob = np.where(metric_mask, minus_prob, 0.0).astype(np.float32)
                    plus_prob = np.where(metric_mask, plus_prob, 0.0).astype(np.float32)
            else:
                minus_prob = probs["minus"]
                plus_prob = probs["plus"]

            offsheet_metrics = compute_offsheet_localization(
                reading_prob,
                minus_prob,
                plus_prob,
                offset_vx=off_vx,
                exact_unpadded=exact_off,
                stack_depth=int(stack_dhw.shape[0]),
                valid_mask=metric_mask,
            )

        tile_safety = compute_tile_seam_score(reading_prob, tile_size=tile_size, stride=stride)

    verdict_info = classify_verification(
        chiral_metrics,
        offsheet_metrics,
        min_signal=min_signal,
        min_chiral_signal=min_chiral_signal,
        min_chiral_ratio=min_chiral_ratio,
        min_offsheet_ratio=min_offsheet_ratio,
    )

    ink_png = out_root / "ink_prob.png"
    chiral_png = out_root / "chiral_prob.png"
    _save_map_file(reading_prob, ink_png)
    _save_map_file(chiral_prob, chiral_png)

    elapsed_s = round(time.perf_counter() - t0, 3)
    peak_rss = round(_peak_rss_mb(), 2)

    report: dict[str, Any] = {
        "command": "verify",
        "version": VERIFY_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_label": label,
        "verdict": verdict_info["verdict"],
        "passed": verdict_info["passed"],
        "checks": verdict_info["checks"],
        "reasons": verdict_info["reasons"],
        "thresholds": verdict_info["thresholds"],
        "chiral_mode": chiral_mode,
        "polarity_requested": polarity,
        "antiflood": bool(antiflood),
        "input_shape": list(stack_dhw.shape) if stack_dhw is not None else list(reading_prob.shape),
        "output_shape": list(reading_prob.shape),
        "chiral": chiral_metrics,
        "offsheet": offsheet_metrics,
        "rot180_check": rot180_consistency,
        "tile_safety": tile_safety,
        "models": model_records,
        "stream": stream_info,
        "elapsed_s": elapsed_s,
        "peak_rss_mb": peak_rss,
        "outputs": {
            "ink_prob": str(ink_png),
            "chiral_prob": str(chiral_png),
        },
    }

    card_path = out_root / "verify_card.png"
    save_verify_card_png(
        card_path,
        ct_mid=ct_mid,
        reading_prob=reading_prob,
        control_prob=control_prob,
        chiral_prob=chiral_prob,
        minus_prob=minus_prob,
        plus_prob=plus_prob,
        report=report,
    )
    report_path = out_root / "verify_report.json"
    report["outputs"]["verify_card"] = str(card_path)
    report["outputs"]["verify_report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
