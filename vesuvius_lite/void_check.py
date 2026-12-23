"""Zero-ML coherent subsurface delamination-cavity check (`vesuvius-lite void-check`).

High-scoring 2.5D ink false positives on unrolled Herculaneum papyrus sheets often
sit along the rim of subsurface delamination cavities (air splits located a few
voxels behind intact surface fibers) or open surface cracks.

This zero-PyTorch CPU check smooths the local normal-offset CT slab in-plane
(sigma=2.0) to isolate coherent voids while ignoring single-voxel CT shot noise,
projects minimum CT across the sheet wall and papyrus body, checks ink-vs-background
void overlap and enrichment, checks anti-flooding percentiles (p25 / p50), and
optionally renders a diagnostic RGB overlay PNG.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import __version__
from .audit import load_array, to_prob_and_u8
from .onnx_runner import load_stack_array
from .verify import _load_font

VOID_CHECK_VERSION = __version__


def _make_disk(radius: int) -> np.ndarray:
    r = max(0, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (yy * yy + xx * xx) <= (r * r)


def _norm_u8(arr: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(a, p_lo))
    hi = float(np.percentile(a, p_hi))
    if hi - lo < 1e-6:
        return np.zeros(a.shape, dtype=np.uint8)
    scaled = np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8)


def _prepare_ct_for_void_check(
    ct_slab: np.ndarray,
    *,
    void_threshold: float,
    ct_scale: str = "auto",
) -> tuple[np.ndarray, float, str]:
    """Convert CT slab to float32 and resolve threshold scaling for uint8/uint16/float scans."""
    mode = ct_scale.strip().lower()
    if mode not in ("auto", "raw", "u8"):
        raise ValueError(f"Unsupported ct_scale {ct_scale!r} (expected 'auto', 'raw', or 'u8')")

    arr = np.asarray(ct_slab)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) CT slab, got shape {arr.shape}")

    thr = float(void_threshold)
    if mode == "raw":
        return arr.astype(np.float32, copy=False), thr, "raw"

    if arr.dtype == np.uint8:
        return arr.astype(np.float32), thr, "u8"

    if arr.dtype == np.uint16:
        if mode == "u8" or (int(arr.max()) > 255 and thr <= 255.0):
            return (arr.astype(np.float32) / 257.0), thr, "uint16_to_u8"
        return arr.astype(np.float32), thr, "raw"

    f = arr.astype(np.float32, copy=False)
    if mode == "u8" or (
        np.isfinite(f).all() and float(f.min()) >= -0.5 and float(f.max()) <= 1.5 and thr > 1.5
    ):
        return (f * 255.0), thr, "unit_float_to_u8"
    return f, thr, "raw"


def compute_subsurface_void_check(
    ct_slab: np.ndarray,
    prob_2d: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    center_offset: int = 0,
    half_depth: int = 8,
    wall_half: int = 2,
    papyrus_side: str = "auto",
    sigma_xy: float = 2.0,
    void_threshold: float = 65.0,
    ct_scale: str = "auto",
    dilation_radius: int = 5,
    border_margin: int = 16,
    ink_threshold: float = 0.50,
    bg_threshold: float = 0.32,
    max_wall_void: float = 0.25,
    max_pap_void: float = 0.35,
    max_p25: float = 0.38,
    max_p50: float = 0.48,
    max_active_pct: float = 35.0,
    min_comp_area: int = 150,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run zero-ML coherent subsurface void / delamination-cavity check on a CT slab + ink map.

    Returns `(metrics_dict, arrays_dict)` where `arrays_dict` holds `wall_min_ct`,
    `pap_min_ct`, `all_min_ct`, `prob_2d`, and `interior` for optional overlay rendering.
    """
    prob, _ = to_prob_and_u8(prob_2d)
    if prob.ndim == 3:
        prob = prob.max(axis=0)
    if prob.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) ink probability map, got shape {prob.shape}")

    ct_f32, eff_thr, resolved_scale = _prepare_ct_for_void_check(
        ct_slab, void_threshold=void_threshold, ct_scale=ct_scale
    )
    depth, h, w = ct_f32.shape
    if prob.shape != (h, w):
        raise ValueError(
            f"Spatial shape mismatch: CT slab is {(h, w)} but probability map is {prob.shape}"
        )

    if valid_mask is None:
        valid = np.ones((h, w), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (h, w):
            raise ValueError(f"valid_mask shape {valid.shape} does not match {(h, w)}")
        if not np.any(valid):
            raise ValueError("valid_mask contains zero valid pixels")

    interior = valid.copy()
    bm = max(0, int(border_margin))
    if bm > 0 and h > 2 * bm and w > 2 * bm:
        interior[:bm, :] = False
        interior[-bm:, :] = False
        interior[:, :bm] = False
        interior[:, -bm:] = False
    if not np.any(interior):
        interior = valid.copy()

    c0 = depth // 2
    ci_b = int(np.clip(c0 + int(center_offset), 0, depth - 1))
    hd = max(1, int(half_depth))
    z_lo = max(0, ci_b - hd)
    z_hi = min(depth, ci_b + hd + 1)
    sub = ct_f32[z_lo:z_hi]

    sig = max(0.0, float(sigma_xy))
    if sig > 0.0:
        slab_sm = ndimage.gaussian_filter(sub, sigma=(0.0, sig, sig))
    else:
        slab_sm = sub.copy()

    d_loc = slab_sm.shape[0]
    c_loc = ci_b - z_lo

    neg_lo, neg_hi = max(0, c_loc - 6), max(1, c_loc - 1)
    pos_lo, pos_hi = min(d_loc - 1, c_loc + 2), min(d_loc, c_loc + 7)
    ct_neg = float(np.median(slab_sm[neg_lo:neg_hi, interior]))
    ct_pos = float(np.median(slab_sm[pos_lo:pos_hi, interior]))

    side_req = papyrus_side.strip().lower()
    if side_req not in ("auto", "+n", "-n"):
        raise ValueError(f"Unsupported papyrus_side {papyrus_side!r} (expected 'auto', '+n', or '-n')")
    if side_req == "+n" or (side_req == "auto" and ct_pos >= ct_neg):
        pap_sl = slab_sm[max(0, c_loc - 1) : min(d_loc, c_loc + 8)]
        pap_dir = "+n"
    else:
        pap_sl = slab_sm[max(0, c_loc - 7) : min(d_loc, c_loc + 2)]
        pap_dir = "-n"

    wh = max(0, int(wall_half))
    wall_min_ct = slab_sm[max(0, c_loc - wh) : min(d_loc, c_loc + wh + 1)].min(axis=0)
    pap_min_ct = pap_sl.min(axis=0)
    all_min_ct = slab_sm.min(axis=0)

    ink_thr = float(ink_threshold)
    bg_thr = float(bg_threshold)
    ink_mask = (prob > ink_thr) & interior
    ink_mask_fallback = False
    if int(ink_mask.sum()) < 50:
        p95 = float(np.percentile(prob[interior], 95.0))
        ink_mask = (prob >= p95) & interior
        ink_mask_fallback = True
    if not np.any(ink_mask):
        ink_mask = interior

    bg_mask = (prob < bg_thr) & interior
    bg_mask_fallback = False
    if int(bg_mask.sum()) < 100:
        p40 = float(np.percentile(prob[interior], 40.0))
        bg_mask = (prob <= p40) & interior
        bg_mask_fallback = True
    if not np.any(bg_mask):
        bg_mask = interior

    disk = _make_disk(dilation_radius)
    if dilation_radius > 0:
        v_wall = ndimage.binary_dilation(wall_min_ct < eff_thr, structure=disk)
        v_pap = ndimage.binary_dilation(pap_min_ct < eff_thr, structure=disk)
        v_all = ndimage.binary_dilation(all_min_ct < eff_thr, structure=disk)
    else:
        v_wall = wall_min_ct < eff_thr
        v_pap = pap_min_ct < eff_thr
        v_all = all_min_ct < eff_thr

    wall_void_ink = float(v_wall[ink_mask].mean())
    wall_void_bg = float(v_wall[bg_mask].mean())
    pap_void_ink = float(v_pap[ink_mask].mean())
    pap_void_bg = float(v_pap[bg_mask].mean())
    all_void_ink = float(v_all[ink_mask].mean())
    all_void_bg = float(v_all[bg_mask].mean())

    wall_enrichment = 0.0 if wall_void_ink == 0.0 else wall_void_ink / max(wall_void_bg, 0.01)
    pap_enrichment = 0.0 if pap_void_ink == 0.0 else pap_void_ink / max(pap_void_bg, 0.01)

    prob_p25 = float(np.percentile(prob[interior], 25.0))
    prob_p50 = float(np.percentile(prob[interior], 50.0))
    prob_p99 = float(np.percentile(prob[interior], 99.0))
    prob_gt_thr_pct = float(100.0 * (prob[interior] > ink_thr).mean())

    min_area = max(1, int(min_comp_area))
    lbl45, n45 = ndimage.label((prob > 0.45) & interior)
    sz45 = np.bincount(lbl45.ravel())[1:] if n45 > 0 else np.array([], dtype=np.int64)
    lbl55, n55 = ndimage.label((prob > 0.55) & interior)
    sz55 = np.bincount(lbl55.ravel())[1:] if n55 > 0 else np.array([], dtype=np.int64)

    anti_flood_pass = bool(
        prob_p25 < float(max_p25)
        and prob_p50 < float(max_p50)
        and prob_gt_thr_pct <= float(max_active_pct)
    )
    void_veto_pass = bool(
        wall_void_ink <= float(max_wall_void) and pap_void_ink <= float(max_pap_void)
    )
    passed = bool(void_veto_pass and anti_flood_pass)

    reasons: list[str] = []
    if wall_void_ink > float(max_wall_void):
        reasons.append(
            f"surface wall crack/hole overlap (wall_void_frac_ink={wall_void_ink:.3f} > {max_wall_void:.2f})"
        )
    if pap_void_ink > float(max_pap_void):
        reasons.append(
            f"subsurface delamination cavity overlap (pap_void_frac_ink={pap_void_ink:.3f} > {max_pap_void:.2f})"
        )
    if prob_p25 >= float(max_p25):
        reasons.append(f"flooded prediction floor (prob_p25={prob_p25:.3f} >= {max_p25:.2f})")
    if prob_p50 >= float(max_p50):
        reasons.append(f"flooded prediction median (prob_p50={prob_p50:.3f} >= {max_p50:.2f})")
    if prob_gt_thr_pct > float(max_active_pct):
        reasons.append(
            f"excess active ink coverage (prob_gt_thr_pct={prob_gt_thr_pct:.1f}% > {max_active_pct:.1f}%)"
        )

    metrics: dict[str, Any] = {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "void_veto_pass": void_veto_pass,
        "anti_flood_pass": anti_flood_pass,
        "reasons": reasons,
        "pap_dir": pap_dir,
        "ct_neg_median": round(ct_neg, 2),
        "ct_pos_median": round(ct_pos, 2),
        "ct_input_dtype": str(np.asarray(ct_slab).dtype),
        "ct_scale_resolved": resolved_scale,
        "effective_void_threshold": round(eff_thr, 3),
        "sigma_xy": round(sig, 3),
        "dilation_radius_vx": int(dilation_radius),
        "center_slice": ci_b,
        "depth_window": [z_lo, z_hi],
        "prob_p25": round(prob_p25, 4),
        "prob_p50": round(prob_p50, 4),
        "prob_p99": round(prob_p99, 4),
        "prob_gt_thr_pct": round(prob_gt_thr_pct, 2),
        "ink_threshold": round(ink_thr, 3),
        "ink_pixels": int(ink_mask.sum()),
        "ink_mask_fallback": ink_mask_fallback,
        "bg_pixels": int(bg_mask.sum()),
        "bg_mask_fallback": bg_mask_fallback,
        "wall_void_frac_ink": round(wall_void_ink, 4),
        "wall_void_frac_bg": round(wall_void_bg, 4),
        "wall_void_enrichment": round(wall_enrichment, 3),
        "wall_void_diff": round(wall_void_ink - wall_void_bg, 4),
        "pap_void_frac_ink": round(pap_void_ink, 4),
        "pap_void_frac_bg": round(pap_void_bg, 4),
        "pap_void_enrichment": round(pap_enrichment, 3),
        "pap_void_diff": round(pap_void_ink - pap_void_bg, 4),
        "all_void_frac_ink": round(all_void_ink, 4),
        "all_void_frac_bg": round(all_void_bg, 4),
        "wall_min_ct_ink_p10": round(float(np.percentile(wall_min_ct[ink_mask], 10.0)), 2),
        "pap_min_ct_ink_p10": round(float(np.percentile(pap_min_ct[ink_mask], 10.0)), 2),
        "pap_min_ct_bg_p10": round(float(np.percentile(pap_min_ct[bg_mask], 10.0)), 2),
        "n_comp_gt45": int((sz45 >= min_area).sum()),
        "n_comp_gt55": int((sz55 >= min_area).sum()),
        "min_comp_area": min_area,
    }
    arrays = {
        "wall_min_ct": wall_min_ct,
        "pap_min_ct": pap_min_ct,
        "all_min_ct": all_min_ct,
        "prob_2d": prob,
        "interior": interior,
    }
    return metrics, arrays


def render_void_check_overlay_rgb(
    pap_min_ct: np.ndarray,
    wall_min_ct: np.ndarray,
    prob_2d: np.ndarray,
    *,
    void_threshold: float = 65.0,
    ink_threshold: float = 0.50,
) -> np.ndarray:
    """Render an RGB diagnostic overlay of subsurface cavities, wall cracks, and ink outline.

    - Grayscale base: contrast-stretched papyrus-side min CT
    - Cyan: subsurface delamination cavity (`pap_min_ct < void_threshold`)
    - Magenta: open surface wall crack/hole (`wall_min_ct < void_threshold`)
    - Red 2px contour: predicted ink footprint (`prob_2d > ink_threshold`)
    """
    base = _norm_u8(pap_min_ct, 1.0, 99.0).astype(np.float32)
    rgb = np.stack([base, base, base], axis=-1)

    m_pap = pap_min_ct < float(void_threshold)
    m_wall = wall_min_ct < float(void_threshold)
    rgb[m_pap, 0] *= 0.25
    rgb[m_pap, 1] = np.clip(rgb[m_pap, 1] * 0.4 + 225.0 * 0.6, 0.0, 255.0)
    rgb[m_pap, 2] = np.clip(rgb[m_pap, 2] * 0.3 + 255.0 * 0.7, 0.0, 255.0)
    rgb[m_wall, 0] = 255.0
    rgb[m_wall, 1] = 40.0
    rgb[m_wall, 2] = 235.0

    m_ink = prob_2d > float(ink_threshold)
    er = ndimage.binary_erosion(m_ink, iterations=2)
    contour = m_ink & (~er)
    rgb[contour, 0] = 255.0
    rgb[contour, 1] = 55.0
    rgb[contour, 2] = 40.0
    return rgb.astype(np.uint8)


def save_void_check_overlay_png(
    metrics: dict[str, Any],
    arrays: dict[str, np.ndarray],
    out_path: str | Path,
    *,
    label: str | None = None,
) -> Path:
    """Save a labeled RGB diagnostic overlay PNG with header metrics and legend."""
    rgb = render_void_check_overlay_rgb(
        arrays["pap_min_ct"],
        arrays["wall_min_ct"],
        arrays["prob_2d"],
        void_threshold=float(metrics["effective_void_threshold"]),
        ink_threshold=float(metrics["ink_threshold"]),
    )
    img = Image.fromarray(rgb, mode="RGB")
    w, h = img.size
    canvas_w = max(w + 24, 520)
    hdr_h = 46
    ftr_h = 28
    canvas_h = h + hdr_h + ftr_h + 12

    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(12)

    tag = f" | {label}" if label else ""
    verdict = str(metrics["verdict"])
    hdr_color = (125, 238, 165) if verdict == "PASS" else (255, 130, 120)
    line1 = (
        f"[{verdict}] void-check v{VOID_CHECK_VERSION}{tag} | "
        f"wall={metrics['wall_void_frac_ink']:.2f} (bg={metrics['wall_void_frac_bg']:.2f}) | "
        f"pap={metrics['pap_void_frac_ink']:.2f} (bg={metrics['pap_void_frac_bg']:.2f}, "
        f"{metrics['pap_void_enrichment']:.2f}x)"
    )
    line2 = (
        f"p25={metrics['prob_p25']:.3f} p50={metrics['prob_p50']:.3f} "
        f"gt{metrics['ink_threshold']:.2f}={metrics['prob_gt_thr_pct']:.1f}% | "
        f"thr={metrics['effective_void_threshold']:.1f} sigma={metrics['sigma_xy']:.1f} "
        f"pap_dir={metrics['pap_dir']}"
    )
    draw.text((12, 6), line1, fill=hdr_color, font=font)
    draw.text((12, 24), line2, fill=(215, 226, 245), font=font)

    ox = (canvas_w - w) // 2
    canvas.paste(img, (ox, hdr_h))

    legend = "Legend: Gray=pap_min_CT | Cyan=subsurface cavity (<thr) | Magenta=wall hole (<thr) | Red=ink contour"
    draw.text((12, hdr_h + h + 8), legend, fill=(195, 208, 230), font=font)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return out_p


def run_void_check(
    *,
    ct_slab: np.ndarray | None = None,
    prob_map: np.ndarray | None = None,
    ct_path: str | Path | None = None,
    prob_path: str | Path | None = None,
    ct_key: str | None = None,
    prob_key: str | None = None,
    valid_mask: np.ndarray | None = None,
    valid_mask_path: str | Path | None = None,
    out_png: str | Path | None = None,
    out_dir: str | Path | None = None,
    label: str | None = None,
    center_offset: int = 0,
    half_depth: int = 8,
    wall_half: int = 2,
    papyrus_side: str = "auto",
    sigma_xy: float = 2.0,
    void_threshold: float = 65.0,
    ct_scale: str = "auto",
    dilation_radius: int = 5,
    border_margin: int = 16,
    ink_threshold: float = 0.50,
    bg_threshold: float = 0.32,
    max_wall_void: float = 0.25,
    max_pap_void: float = 0.35,
    max_p25: float = 0.38,
    max_p50: float = 0.48,
    max_active_pct: float = 35.0,
    min_comp_area: int = 150,
) -> dict[str, Any]:
    """Run zero-ML subsurface delamination-cavity check from arrays or files."""
    t0 = time.perf_counter()

    if ct_slab is None:
        if ct_path is None:
            raise ValueError("Provide either ct_slab or ct_path.")
        ct_slab = load_stack_array(ct_path, key=ct_key)

    if prob_map is None:
        if prob_path is None:
            raise ValueError("Provide either prob_map or prob_path.")
        prob_map = load_array(prob_path, key=prob_key)

    if valid_mask is None and valid_mask_path is not None:
        valid_mask = load_array(valid_mask_path) > 0

    metrics, arrays = compute_subsurface_void_check(
        ct_slab,
        prob_map,
        valid_mask=valid_mask,
        center_offset=center_offset,
        half_depth=half_depth,
        wall_half=wall_half,
        papyrus_side=papyrus_side,
        sigma_xy=sigma_xy,
        void_threshold=void_threshold,
        ct_scale=ct_scale,
        dilation_radius=dilation_radius,
        border_margin=border_margin,
        ink_threshold=ink_threshold,
        bg_threshold=bg_threshold,
        max_wall_void=max_wall_void,
        max_pap_void=max_pap_void,
        max_p25=max_p25,
        max_p50=max_p50,
        max_active_pct=max_active_pct,
        min_comp_area=min_comp_area,
    )

    outputs: dict[str, str] = {}
    png_target = Path(out_png) if out_png is not None else None
    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        if png_target is None:
            png_target = out_root / "void_check_overlay.png"

    if png_target is not None:
        saved_png = save_void_check_overlay_png(metrics, arrays, png_target, label=label)
        outputs["overlay_png"] = str(saved_png)

    report: dict[str, Any] = {
        "command": "void-check",
        "version": VOID_CHECK_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ct_shape": list(np.asarray(ct_slab).shape),
        "prob_shape": list(arrays["prob_2d"].shape),
        **metrics,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "outputs": outputs,
    }
    if label:
        report["label"] = label
    if ct_path is not None:
        report["ct_path"] = str(ct_path)
    if prob_path is not None:
        report["prob_path"] = str(prob_path)

    if out_dir is not None:
        rep_path = Path(out_dir) / "void_check_report.json"
        report["outputs"]["report_json"] = str(rep_path)
        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
