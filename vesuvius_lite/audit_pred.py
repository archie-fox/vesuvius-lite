"""Fast zero-PyTorch 3D ink prediction diagnostic & papyrology plate renderer (`vesuvius-lite audit-pred`).

Evaluates any 3D ink probability volume (.tif, .npy, .npz, .zarr, or slice dir)
with optional CT volume and optional Z-flipped prediction in under 2 seconds on CPU:
  1. +/-8 vx cross-ply bleed audit (per-column peak slice vs +/-6..10 vx off-sheet suppression + depth FWHM).
  2. Z2 flip-consistency check (exact Z-flip comparison if provided, plus depth-profile symmetry).
  3. Air-crack / void-rim false-positive audit (fraction of top-1% predicted ink on CT air voids/crack rims).
  4. Periodic tile-seam & histogram health check (50%-overlap tiling seams, saturation clipping, blank floor).
  5. Publication-grade White-on-Black Papyrology Plate + Orthogonal XZ/YZ Cross-Section PNG (Pillow-only).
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
from .audit import _colorize
from .ensemble import _peak_rss_mb
from .verify import _fit_panel, _load_font, _render_white_on_black_rgb, _wrap_text

AUDIT_PRED_VERSION = __version__
_AUTO_NPZ_KEYS: tuple[str, ...] = (
    "pred",
    "probs",
    "prob",
    "ink",
    "volume",
    "ct",
    "surface_volume",
    "stack_17",
)
_AUTO_SEAM_STRIDES: tuple[int, ...] = (32, 48, 64, 96, 128, 192, 256)
_MAX_ZARR_FULL_VOXELS = 512 * 1024 * 1024


def _is_zarr_source(path_or_url: str | Path) -> bool:
    s = str(path_or_url)
    if s.startswith(("http://", "https://", "s3://")):
        return True
    p = Path(path_or_url)
    if p.suffix.lower() == ".zarr":
        return True
    if p.is_dir() and ((p / ".zarray").is_file() or (p / "0" / ".zarray").is_file()):
        return True
    return False


def _crop_3d_array(
    arr: np.ndarray,
    center_zyx: tuple[int, int, int],
    crop_size: tuple[int, int, int],
) -> np.ndarray:
    """Extract a centered (cd, ch, cw) crop from a 3D array with bounds clamping."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array for --crop-zyx, got shape {arr.shape}")
    d, h, w = arr.shape
    cz, cy, cx = (int(center_zyx[0]), int(center_zyx[1]), int(center_zyx[2]))
    cd, ch, cw = (max(1, int(crop_size[0])), max(1, int(crop_size[1])), max(1, int(crop_size[2])))

    z0 = max(0, min(d - 1, cz - cd // 2))
    y0 = max(0, min(h - 1, cy - ch // 2))
    x0 = max(0, min(w - 1, cx - cw // 2))
    z1 = min(d, z0 + cd)
    y1 = min(h, y0 + ch)
    x1 = min(w, x0 + cw)
    return np.ascontiguousarray(arr[z0:z1, y0:y1, x0:x1])


def _load_zarr_volume(
    store: str | Path,
    *,
    level: str = "0",
    crop_zyx: tuple[int, int, int] | None = None,
    crop_size: tuple[int, int, int] = (64, 256, 256),
    cache_mb: float = 256.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    from .s3_stream import ZarrV2Volume

    vol = ZarrV2Volume(store, level=level, max_cache_mb=cache_mb)
    d, h, w = vol.shape
    if crop_zyx is not None:
        cz, cy, cx = (int(crop_zyx[0]), int(crop_zyx[1]), int(crop_zyx[2]))
        cd, ch, cw = (max(1, int(crop_size[0])), max(1, int(crop_size[1])), max(1, int(crop_size[2])))
        z0 = max(0, min(d - 1, cz - cd // 2))
        y0 = max(0, min(h - 1, cy - ch // 2))
        x0 = max(0, min(w - 1, cx - cw // 2))
        z1, y1, x1 = min(d, z0 + cd), min(h, y0 + ch), min(w, x0 + cw)
        cropped = True
    else:
        if d * h * w > _MAX_ZARR_FULL_VOXELS:
            raise ValueError(
                f"Zarr volume shape {vol.shape} exceeds full-load cap; pass --crop-zyx Z,Y,X and --crop-size D,H,W."
            )
        z0, y0, x0 = 0, 0, 0
        z1, y1, x1 = d, h, w
        cropped = False

    out = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=vol.dtype)
    cz_sz, cy_sz, cx_sz = vol.chunks
    for cz_i in range(z0 // cz_sz, (z1 - 1) // cz_sz + 1):
        gz0, gz1 = max(z0, cz_i * cz_sz), min(z1, (cz_i + 1) * cz_sz)
        for cy_i in range(y0 // cy_sz, (y1 - 1) // cy_sz + 1):
            gy0, gy1 = max(y0, cy_i * cy_sz), min(y1, (cy_i + 1) * cy_sz)
            for cx_i in range(x0 // cx_sz, (x1 - 1) // cx_sz + 1):
                gx0, gx1 = max(x0, cx_i * cx_sz), min(x1, (cx_i + 1) * cx_sz)
                chunk = vol.get_chunk(cz_i, cy_i, cx_i)
                lz0, lz1 = gz0 - cz_i * cz_sz, gz1 - cz_i * cz_sz
                ly0, ly1 = gy0 - cy_i * cy_sz, gy1 - cy_i * cy_sz
                lx0, lx1 = gx0 - cx_i * cx_sz, gx1 - cx_i * cx_sz
                out[gz0 - z0 : gz1 - z0, gy0 - y0 : gy1 - y0, gx0 - x0 : gx1 - x0] = chunk[
                    lz0:lz1, ly0:ly1, lx0:lx1
                ]

    meta = {
        "source": str(store),
        "format": "zarr_v2",
        "full_shape": list(vol.shape),
        "loaded_shape": list(out.shape),
        "raw_dtype": str(out.dtype),
        "cropped": cropped,
        "zarr_stats": vol.stats(),
    }
    return out, meta


def load_volume_3d(
    path_or_url: str | Path,
    *,
    key: str | None = None,
    zarr_level: str = "0",
    crop_zyx: tuple[int, int, int] | None = None,
    crop_size: tuple[int, int, int] = (64, 256, 256),
    cache_mb: float = 256.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a 3D (or 2D) prediction/CT volume from .tif, .npy, .npz, .zarr, or slice dir."""
    if _is_zarr_source(path_or_url):
        return _load_zarr_volume(
            path_or_url,
            level=zarr_level,
            crop_zyx=crop_zyx,
            crop_size=crop_size,
            cache_mb=cache_mb,
        )

    p = Path(path_or_url)
    if not p.exists():
        raise FileNotFoundError(f"Volume path not found: {p}")

    if p.is_dir():
        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if not files:
            raise ValueError(f"No slice images found in directory: {p}")
        frames: list[np.ndarray] = []
        for f in files:
            if f.suffix.lower() in (".tif", ".tiff"):
                try:
                    import tifffile

                    frames.append(np.asarray(tifffile.imread(str(f))))
                    continue
                except ImportError:
                    pass
            with Image.open(f) as im:
                frames.append(np.asarray(im.convert("L") if im.mode not in ("L", "I;16", "F") else im))
        arr = np.stack(frames, axis=0)
        fmt = "slice_dir"
    else:
        suf = p.suffix.lower()
        if suf == ".npy":
            if crop_zyx is not None:
                mm = np.load(p, mmap_mode="r", allow_pickle=False)
                full_shape = list(mm.shape)
                arr = _crop_3d_array(mm, crop_zyx, crop_size)
                return arr, {
                    "source": str(p),
                    "format": "npy",
                    "full_shape": full_shape,
                    "loaded_shape": list(arr.shape),
                    "raw_dtype": str(arr.dtype),
                    "cropped": True,
                }
            arr = np.load(p, allow_pickle=False)
            fmt = "npy"
        elif suf == ".npz":
            with np.load(p, allow_pickle=False) as d:
                if key is not None:
                    arr = d[key]
                else:
                    chosen = next((k for k in _AUTO_NPZ_KEYS if k in d.files), d.files[0])
                    arr = d[chosen]
            fmt = "npz"
        elif suf in (".tif", ".tiff"):
            try:
                import tifffile

                arr = np.asarray(tifffile.imread(str(p)))
            except ImportError:
                from PIL import ImageSequence

                with Image.open(p) as im:
                    seq = [
                        np.asarray(f.convert("L") if f.mode not in ("L", "I;16", "F") else f)
                        for f in ImageSequence.Iterator(im)
                    ]
                arr = np.stack(seq, axis=0) if len(seq) > 1 else seq[0]
            fmt = "tiff"
        elif suf in (".png", ".jpg", ".jpeg"):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("L") if im.mode not in ("L", "I;16", "F") else im)
            fmt = suf.lstrip(".")
        else:
            raise ValueError(f"Unsupported volume format: {p}")

    arr = np.asarray(arr)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 3D (D, H, W) or 2D (H, W) volume, got shape {arr.shape}")

    full_shape = list(arr.shape)
    cropped = False
    if crop_zyx is not None and arr.ndim == 3:
        arr = _crop_3d_array(arr, crop_zyx, crop_size)
        cropped = True

    return arr, {
        "source": str(p),
        "format": fmt,
        "full_shape": full_shape,
        "loaded_shape": list(arr.shape),
        "raw_dtype": str(arr.dtype),
        "cropped": cropped,
    }


def _normalize_prediction_volume(raw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize prediction volume to float32 [0, 1] while recording dtype/logit/NaN diagnostics."""
    arr = np.asarray(raw)
    dtype_str = str(arr.dtype)
    if arr.size == 0:
        raise ValueError("Prediction volume is empty")

    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr)
        non_finite = int(arr.size - int(np.sum(finite_mask)))
        clean = np.where(finite_mask, arr, 0.0).astype(np.float32, copy=False)
        raw_min = float(np.min(clean))
        raw_max = float(np.max(clean))
    else:
        non_finite = 0
        raw_min = float(np.min(arr))
        raw_max = float(np.max(arr))
        clean = arr.astype(np.float32, copy=False)

    looks_like_logits = bool(np.issubdtype(arr.dtype, np.floating) and raw_min < -1e-3)
    scale_mode = "float_0_1"
    if arr.dtype == np.uint8:
        prob = clean / 255.0
        scale_mode = "uint8_div_255"
    elif arr.dtype == np.uint16:
        prob = clean / 65535.0
        scale_mode = "uint16_div_65535"
    elif looks_like_logits:
        prob = 1.0 / (1.0 + np.exp(-np.clip(clean, -40.0, 40.0)))
        scale_mode = "logits_sigmoid_converted"
    elif raw_max > 1.0 + 1e-3:
        denom = 65535.0 if raw_max > 255.0 + 1e-3 else 255.0
        prob = np.clip(clean / denom, 0.0, 1.0)
        scale_mode = f"float_div_{int(denom)}"
    else:
        prob = np.clip(clean, 0.0, 1.0)

    return prob.astype(np.float32, copy=False), {
        "raw_dtype": dtype_str,
        "raw_min": round(raw_min, 5),
        "raw_max": round(raw_max, 5),
        "non_finite_voxels": non_finite,
        "looks_like_logits": looks_like_logits,
        "scale_mode": scale_mode,
    }


def _active_columns_mask(mip: np.ndarray, active_threshold: float = 0.25) -> np.ndarray:
    p95 = float(np.percentile(mip, 95.0))
    thr = max(float(active_threshold), p95)
    mask = mip >= thr
    if int(np.sum(mask)) >= 16:
        return mask
    p98 = float(np.percentile(mip, 98.0))
    mask = mip >= max(p98, 1e-4)
    if np.any(mask):
        return mask
    return np.ones_like(mip, dtype=bool)


def audit_cross_ply_bleed(
    prob_dhw: np.ndarray,
    *,
    ply_min: int = 6,
    ply_max: int = 10,
    nominal_offset: int = 8,
    active_threshold: float = 0.25,
    min_signal: float = 0.15,
    min_suppression_ratio: float = 2.0,
    warn_suppression_ratio: float = 1.4,
    voxel_um: float = 8.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Audit peak-slice vs +/-6..10 vx off-sheet cross-ply bleed and peak-aligned depth FWHM."""
    d, h, w = prob_dhw.shape
    mip = prob_dhw.max(axis=0).astype(np.float32, copy=False)
    z_peak = np.argmax(prob_dhw, axis=0).astype(np.int32)
    p99_mip = float(np.percentile(mip, 99.0))
    p995_mip = float(np.percentile(mip, 99.5))

    # Peak-slice +/-nominal_offset 2D bleed map for plate visualization
    yy, xx = np.indices((h, w), dtype=np.int32)
    zm = z_peak - int(nominal_offset)
    zp = z_peak + int(nominal_offset)
    vm = zm >= 0
    vp = zp < d
    p_minus_2d = np.where(vm, prob_dhw[np.clip(zm, 0, d - 1), yy, xx], 0.0).astype(np.float32)
    p_plus_2d = np.where(vp, prob_dhw[np.clip(zp, 0, d - 1), yy, xx], 0.0).astype(np.float32)
    offsheet_2d = np.maximum(p_minus_2d, p_plus_2d)

    arrays = {
        "mip": mip,
        "z_peak": z_peak,
        "offsheet_2d": offsheet_2d,
    }

    if d < 2 * int(ply_min) + 1:
        return (
            {
                "status": "SKIP",
                "evaluated": False,
                "reason": f"volume depth D={d} is too thin for +/-{ply_min}..{ply_max} vx cross-ply audit",
                "mip_p99": round(p99_mip, 5),
                "mip_p995": round(p995_mip, 5),
                "profile_offsets": [],
                "profile_values": [],
            },
            arrays,
        )

    cmask = _active_columns_mask(mip, active_threshold=active_threshold)
    ay, ax = np.nonzero(cmask)
    az = z_peak[ay, ax]

    max_prof = min(max(12, int(ply_max) + 2), d - 1)
    offsets = list(range(-max_prof, max_prof + 1))
    prof_vals: list[float | None] = []
    prof_cov: list[float] = []
    n_act = max(int(az.size), 1)
    for dz in offsets:
        z_idx = az + dz
        in_b = (z_idx >= 0) & (z_idx < d)
        cov = float(np.sum(in_b) / n_act)
        prof_cov.append(round(cov, 4))
        if np.any(in_b):
            prof_vals.append(float(np.mean(prob_dhw[z_idx[in_b], ay[in_b], ax[in_b]])))
        else:
            prof_vals.append(None)

    prof_map = {dz: val for dz, val in zip(offsets, prof_vals)}
    peak_mean = float(prof_map[0] or 0.0)

    minus_band = [prof_map[k] for k in range(-int(ply_max), -int(ply_min) + 1) if prof_map.get(k) is not None]
    plus_band = [prof_map[k] for k in range(int(ply_min), int(ply_max) + 1) if prof_map.get(k) is not None]
    band_both = minus_band + plus_band

    if not band_both:
        return (
            {
                "status": "SKIP",
                "evaluated": False,
                "reason": f"active peaks sit within {ply_min} vx of volume Z boundaries; no in-bounds off-sheet window",
                "mip_p99": round(p99_mip, 5),
                "mip_p995": round(p995_mip, 5),
                "profile_offsets": offsets,
                "profile_values": [round(v, 5) if v is not None else None for v in prof_vals],
            },
            arrays,
        )

    minus_mean = float(np.mean(minus_band)) if minus_band else 0.0
    plus_mean = float(np.mean(plus_band)) if plus_band else 0.0
    minus_max = float(np.max(minus_band)) if minus_band else 0.0
    plus_max = float(np.max(plus_band)) if plus_band else 0.0
    off_mean = float(np.mean(band_both))
    off_worst = max(minus_max, plus_max)

    pm_vals = [prof_map.get(-int(nominal_offset)), prof_map.get(int(nominal_offset))]
    pm_valid = [float(v) for v in pm_vals if v is not None]
    off_pm_nom = max(pm_valid) if pm_valid else off_worst

    supp_worst = float(peak_mean / max(off_worst, 1e-4))
    supp_mean = float(peak_mean / max(off_mean, 1e-4))
    supp_nom = float(peak_mean / max(off_pm_nom, 1e-4))
    bleed_worst = float(off_worst / max(peak_mean, 1e-4))
    bleed_mean = float(off_mean / max(peak_mean, 1e-4))

    # Estimate depth FWHM around dz=0
    bg_floor = float(np.percentile(prob_dhw, 50.0))
    half_lvl = bg_floor + 0.5 * max(0.0, peak_mean - bg_floor)

    def _half_cross(step: int) -> float:
        prev_v = peak_mean
        for dist in range(1, max_prof + 1):
            v = prof_map.get(step * dist)
            if v is None:
                return float(dist - 1)
            if v <= half_lvl:
                frac = (prev_v - half_lvl) / max(prev_v - v, 1e-6)
                return float((dist - 1) + np.clip(frac, 0.0, 1.0))
            prev_v = v
        return float(max_prof)

    fwhm_vx = _half_cross(-1) + _half_cross(+1)

    if p99_mip < min_signal:
        status = "WARN"
        reason = f"low ink signal (MIP p99={p99_mip:.3f} < {min_signal:.2f}); cross-ply ratio advisory"
    elif supp_worst >= min_suppression_ratio and bleed_mean <= 0.35:
        status = "PASS"
        reason = (
            f"clean single-ply lock ({supp_worst:.2f}x worst / {supp_mean:.2f}x mean suppression "
            f"across +/-{ply_min}..{ply_max} vx, FWHM={fwhm_vx:.1f} vx)"
        )
    elif supp_worst >= warn_suppression_ratio or supp_mean >= min_suppression_ratio:
        status = "WARN"
        reason = (
            f"moderate cross-ply bleed ({supp_worst:.2f}x worst / {supp_mean:.2f}x mean suppression "
            f"across +/-{ply_min}..{ply_max} vx, bleed={bleed_worst * 100:.0f}%)"
        )
    else:
        status = "FAIL"
        reason = (
            f"severe +/-{ply_min}..{ply_max} vx cross-ply bleed "
            f"(suppression={supp_worst:.2f}x, worst bleed={bleed_worst * 100:.0f}%, FWHM={fwhm_vx:.1f} vx)"
        )

    return (
        {
            "status": status,
            "evaluated": True,
            "ply_window_vx": [int(ply_min), int(ply_max)],
            "nominal_offset_vx": int(nominal_offset),
            "active_columns": int(az.size),
            "mip_p99": round(p99_mip, 5),
            "mip_p995": round(p995_mip, 5),
            "peak_active_mean": round(peak_mean, 5),
            "minus_band_mean": round(minus_mean, 5),
            "plus_band_mean": round(plus_mean, 5),
            "minus_band_max": round(minus_max, 5),
            "plus_band_max": round(plus_max, 5),
            "offsheet_band_mean": round(off_mean, 5),
            "offsheet_band_worst": round(off_worst, 5),
            "suppression_ratio_worst": round(supp_worst, 3),
            "suppression_ratio_mean": round(supp_mean, 3),
            "suppression_ratio_pm8": round(supp_nom, 3),
            "bleed_fraction_worst": round(bleed_worst, 4),
            "bleed_fraction_mean": round(bleed_mean, 4),
            "depth_fwhm_vx": round(fwhm_vx, 2),
            "depth_fwhm_um": round(fwhm_vx * float(voxel_um), 1),
            "profile_offsets": offsets,
            "profile_values": [round(v, 5) if v is not None else None for v in prof_vals],
            "profile_coverage": prof_cov,
            "reason": reason,
        },
        arrays,
    )


def audit_z2_and_symmetry(
    prob_dhw: np.ndarray,
    bleed_report: dict[str, Any],
    *,
    pred_zflip: np.ndarray | None = None,
    unflip: bool = True,
    z2_tol: float = 1e-3,
) -> dict[str, Any]:
    """Audit exact Z2 flip-consistency (when --pred-zflip supplied) and depth-profile symmetry."""
    offsets = bleed_report.get("profile_offsets", [])
    vals = bleed_report.get("profile_values", [])
    prof_map = {int(o): v for o, v in zip(offsets, vals) if v is not None}

    neg_v: list[float] = []
    pos_v: list[float] = []
    for k in range(1, 11):
        if -k in prof_map and k in prof_map:
            neg_v.append(float(prof_map[-k]))
            pos_v.append(float(prof_map[k]))

    if neg_v:
        nv = np.asarray(neg_v, dtype=np.float64)
        pv = np.asarray(pos_v, dtype=np.float64)
        mean_abs_asym = float(np.mean(np.abs(nv - pv)))
        sym_corr = (
            float(np.corrcoef(nv, pv)[0, 1])
            if (np.std(nv) > 1e-6 and np.std(pv) > 1e-6)
            else 1.0
        )
        m_mean = float(bleed_report.get("minus_band_mean", 0.0))
        p_mean = float(bleed_report.get("plus_band_mean", 0.0))
        tail_max = max(m_mean, p_mean)
        tail_min = min(m_mean, p_mean)
        tail_ratio = float(tail_max / max(tail_min, 1e-3)) if tail_max >= 0.05 else 1.0
        dominant_side = "minus" if m_mean > p_mean + 0.01 else ("plus" if p_mean > m_mean + 0.01 else "balanced")
    else:
        mean_abs_asym = 0.0
        sym_corr = 1.0
        tail_ratio = 1.0
        dominant_side = "balanced"

    sym_block = {
        "evaluated": bool(neg_v),
        "profile_mean_abs_asym": round(mean_abs_asym, 5),
        "profile_sym_corr": round(sym_corr, 4),
        "tail_asymmetry_ratio": round(tail_ratio, 3),
        "dominant_tail_side": dominant_side,
    }

    if pred_zflip is not None:
        b = np.asarray(pred_zflip, dtype=np.float32)
        if b.shape != prob_dhw.shape:
            raise ValueError(f"Shape mismatch: pred {prob_dhw.shape} vs pred_zflip {b.shape}")
        if unflip:
            b = np.flip(b, axis=0)
        diff = np.abs(prob_dhw.astype(np.float64) - b.astype(np.float64))
        max_abs = float(np.max(diff))
        mean_abs = float(np.mean(diff))
        p999_abs = float(np.percentile(diff, 99.9))
        a_flat, b_flat = prob_dhw.ravel(), b.ravel()
        r = (
            float(np.corrcoef(a_flat, b_flat)[0, 1])
            if (np.std(a_flat) > 1e-7 and np.std(b_flat) > 1e-7)
            else 1.0
        )
        ma, mb = prob_dhw >= 0.5, b >= 0.5
        union = int(np.sum(ma | mb))
        iou_05 = float(np.sum(ma & mb) / union) if union > 0 else 1.0

        if max_abs <= z2_tol:
            status = "PASS"
            reason = f"exact Z2 flip-consistency PASS (max_abs_diff={max_abs:.2e} <= {z2_tol:.1e}, r={r:.5f})"
        elif r >= 0.99 and mean_abs <= 0.01:
            status = "WARN"
            reason = f"minor Z2 flip drift (max_abs_diff={max_abs:.4f}, mean={mean_abs:.4f}, r={r:.4f})"
        else:
            status = "FAIL"
            reason = f"Z2 flip inconsistency (max_abs_diff={max_abs:.4f}, mean={mean_abs:.4f}, r={r:.4f}, IoU@0.5={iou_05:.3f})"

        return {
            "status": status,
            "mode": "exact_z2_pair",
            "unflipped": bool(unflip),
            "tolerance": float(z2_tol),
            "max_abs_diff": round(max_abs, 6),
            "mean_abs_diff": round(mean_abs, 6),
            "p999_abs_diff": round(p999_abs, 6),
            "pearson_r": round(r, 6),
            "iou_at_05": round(iou_05, 4),
            "depth_symmetry": sym_block,
            "reason": reason,
        }

    # Single-volume advisory mode (depth-profile symmetry)
    if not neg_v:
        status = "SKIP"
        reason = "no depth profile available for symmetry check (pass --pred-zflip for exact Z2 check)"
    elif mean_abs_asym <= 0.08 and tail_ratio <= 2.0:
        status = "PASS"
        reason = (
            f"depth profile symmetric (mean_asym={mean_abs_asym:.3f}, tail_ratio={tail_ratio:.2f}x; "
            "pass --pred-zflip for exact Z2 check)"
        )
    else:
        status = "WARN"
        reason = (
            f"one-sided depth profile skew toward {dominant_side} "
            f"(mean_asym={mean_abs_asym:.3f}, tail_ratio={tail_ratio:.2f}x; verify with --pred-zflip)"
        )

    return {
        "status": status,
        "mode": "depth_profile_symmetry",
        "depth_symmetry": sym_block,
        "reason": reason,
    }


def audit_air_crack_fp(
    prob_dhw: np.ndarray,
    ct_dhw: np.ndarray | None,
    *,
    top_pct: float = 1.0,
    rim_dilation: int = 2,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Audit fraction of top-1% predicted ink voxels landing on CT air voids or sharp void/crack rims."""
    if ct_dhw is None:
        return (
            {
                "status": "SKIP",
                "evaluated": False,
                "reason": "CT volume not supplied (pass --ct to enable air-crack/void-rim FP audit)",
            },
            None,
            None,
        )

    ct = np.asarray(ct_dhw, dtype=np.float32)
    if ct.shape != prob_dhw.shape:
        raise ValueError(f"CT shape {ct.shape} does not match prediction shape {prob_dhw.shape}")

    ct_p1, ct_p99 = float(np.percentile(ct, 1.0)), float(np.percentile(ct, 99.0))
    if ct_p99 - ct_p1 < 1e-5:
        return (
            {
                "status": "SKIP",
                "evaluated": False,
                "reason": "CT volume has near-zero dynamic range",
            },
            None,
            None,
        )

    body_floor = ct_p1 + 0.25 * (ct_p99 - ct_p1)
    pap_vals = ct[ct > body_floor]
    if pap_vals.size < 64:
        pap_vals = ct.ravel()
    pap_med = float(np.median(pap_vals))
    pap_mad = float(np.median(np.abs(pap_vals - pap_med))) * 1.4826
    pap_std = max(pap_mad, float(np.std(pap_vals)), 1e-4)

    # Air/crack threshold sits robustly below intact papyrus body
    air_thr = pap_med - 2.75 * pap_std
    air_mask = ct <= air_thr

    if np.any(air_mask):
        void_rim_mask = ndimage.binary_dilation(air_mask, iterations=max(1, int(rim_dilation))) & (~air_mask)
    else:
        void_rim_mask = np.zeros_like(air_mask, dtype=bool)
    air_or_rim = air_mask | void_rim_mask

    q_cut = float(np.percentile(prob_dhw, 100.0 - float(top_pct)))
    top_mask = prob_dhw >= max(q_cut, 1e-4)
    n_top = int(np.sum(top_mask))
    if n_top == 0:
        return (
            {
                "status": "WARN",
                "evaluated": True,
                "reason": "no positive predicted ink voxels above 1e-4 for air-crack audit",
                "top1_voxels": 0,
            },
            air_or_rim,
            top_mask,
        )

    vol_air_frac = float(np.mean(air_mask))
    vol_rim_frac = float(np.mean(void_rim_mask))
    vol_air_rim_frac = float(np.mean(air_or_rim))

    top_air_frac = float(np.mean(air_mask[top_mask]))
    top_rim_frac = float(np.mean(void_rim_mask[top_mask]))
    top_air_rim_frac = float(np.mean(air_or_rim[top_mask]))
    enrichment = float(top_air_rim_frac / max(vol_air_rim_frac, 1e-4)) if vol_air_rim_frac > 1e-4 else 0.0

    if top_air_frac > 0.15 or (top_air_rim_frac > 0.45 and enrichment > 1.8):
        status = "FAIL"
        reason = (
            f"high crack/void-rim false positives ({top_air_rim_frac * 100:.1f}% of top-{top_pct:g}% ink "
            f"on air/rim: {top_air_frac * 100:.1f}% air + {top_rim_frac * 100:.1f}% rim, {enrichment:.2f}x enrichment)"
        )
    elif top_air_frac > 0.08 or (top_air_rim_frac > 0.25 and enrichment > 1.5):
        status = "WARN"
        reason = (
            f"elevated void-rim ink concentration ({top_air_rim_frac * 100:.1f}% of top-{top_pct:g}% ink "
            f"on air/rim, {enrichment:.2f}x enrichment)"
        )
    else:
        status = "PASS"
        reason = (
            f"intact papyrus lock ({top_air_rim_frac * 100:.1f}% of top-{top_pct:g}% ink on air/rim "
            f"vs {vol_air_rim_frac * 100:.1f}% volume baseline, {enrichment:.2f}x)"
        )

    return (
        {
            "status": status,
            "evaluated": True,
            "top_pct": float(top_pct),
            "top_prob_threshold": round(q_cut, 5),
            "top_voxels": n_top,
            "ct_papyrus_median": round(pap_med, 2),
            "ct_papyrus_std": round(pap_std, 2),
            "ct_air_threshold": round(air_thr, 2),
            "volume_air_frac": round(vol_air_frac, 4),
            "volume_void_rim_frac": round(vol_rim_frac, 4),
            "volume_air_or_rim_frac": round(vol_air_rim_frac, 4),
            "top1_in_air_frac": round(top_air_frac, 4),
            "top1_on_void_rim_frac": round(top_rim_frac, 4),
            "top1_air_or_rim_frac": round(top_air_rim_frac, 4),
            "void_enrichment_ratio": round(enrichment, 3),
            "reason": reason,
        },
        air_or_rim,
        top_mask,
    )


def _detect_axis_tile_seams(
    prob_dhw: np.ndarray,
    axis: int,
    candidate_strides: tuple[int, ...],
) -> dict[str, Any]:
    """Detect sharp 1-voxel periodic gradient spikes along tile grid boundaries on one axis."""
    n = int(prob_dhw.shape[axis])
    axis_name = ("z", "y", "x")[axis]
    if n < 16:
        return {"axis": axis_name, "evaluated": False, "worst_stride": None, "seam_grad_ratio": 1.0, "seam_z_score": 0.0}

    other_axes = tuple(i for i in range(prob_dhw.ndim) if i != axis)
    g = np.mean(np.abs(np.diff(prob_dhw, axis=axis)), axis=other_axes).astype(np.float64)
    if g.size < 5 or float(np.max(g)) < 1e-4:
        return {"axis": axis_name, "evaluated": True, "worst_stride": None, "seam_grad_ratio": 1.0, "seam_z_score": 0.0}

    local_base = 0.5 * (g[:-2] + g[2:])
    center_g = g[1:-1]
    spike_ratio = center_g / np.maximum(local_base, 1e-4)
    delta = center_g - local_base
    d_med = float(np.median(delta))
    d_mad = float(np.median(np.abs(delta - d_med))) * 1.4826
    d_scale = max(d_mad, float(np.percentile(np.abs(delta), 75.0)) * 0.5, 1e-5)

    best_stride: int | None = None
    best_ratio = 1.0
    best_z = 0.0
    best_boundaries = 0
    best_score = -1.0

    for stride in candidate_strides:
        if stride < 8 or stride >= n - 1:
            continue
        # Boundary between voxel k*stride - 1 and k*stride sits at diff index k*stride - 1,
        # which corresponds to center_g index (k*stride - 1) - 1 = k*stride - 2.
        c_idxs = [k * stride - 2 for k in range(1, n // stride + 1) if 0 <= k * stride - 2 < center_g.size]
        if not c_idxs:
            continue
        b_vals = center_g[c_idxs]
        if float(np.mean(b_vals)) < 1e-3:
            continue
        r_vals = spike_ratio[c_idxs]
        z_vals = (delta[c_idxs] - d_med) / d_scale
        r_mean = float(np.mean(r_vals))
        z_mean = float(np.mean(z_vals))
        n_hit = int(np.sum((r_vals >= 1.35) & (z_vals >= 3.0)))
        frac_hit = float(n_hit / len(c_idxs))
        # Prefer the fundamental period: reward high hit fraction across grid lines and more matched seams
        score = r_mean * max(0.0, z_mean) * (frac_hit**2) * float(np.sqrt(max(n_hit, 1)))
        if score > best_score:
            best_score = score
            best_stride = int(stride)
            best_ratio = r_mean
            best_z = z_mean
            best_boundaries = len(c_idxs)

    return {
        "axis": axis_name,
        "evaluated": True,
        "worst_stride": best_stride,
        "n_boundaries": best_boundaries,
        "seam_grad_ratio": round(best_ratio, 3),
        "seam_z_score": round(best_z, 2),
    }


def audit_tile_seams_and_histogram(
    prob_dhw: np.ndarray,
    norm_meta: dict[str, Any],
    *,
    tile_size: int | None = None,
    tile_stride: int | None = None,
    blank_floor_p50_max: float = 0.08,
    blank_floor_p75_max: float = 0.20,
    sat_hi_warn_frac: float = 0.05,
) -> dict[str, Any]:
    """Audit 50%-overlap tiling seams across Z/Y/X, saturation clipping, and blank-floor calibration."""
    if tile_stride is not None:
        strides: list[int] = [int(tile_stride)]
        if tile_size is not None and int(tile_size) not in strides:
            strides.append(int(tile_size))
        cand_strides = tuple(strides)
        seam_mode = "explicit_grid"
    elif tile_size is not None:
        half = max(8, int(tile_size) // 2)
        cand_strides = (half, int(tile_size))
        seam_mode = "explicit_tile_50pct"
    else:
        cand_strides = _AUTO_SEAM_STRIDES
        seam_mode = "auto_periodic_scan"

    axis_results = [_detect_axis_tile_seams(prob_dhw, ax, cand_strides) for ax in range(prob_dhw.ndim)]
    worst_ax = max(
        axis_results,
        key=lambda r: (r["seam_grad_ratio"] if r["seam_z_score"] >= 3.0 else 1.0),
    )
    seam_ratio = float(worst_ax["seam_grad_ratio"])
    seam_z = float(worst_ax["seam_z_score"])

    if seam_ratio >= 1.75 and seam_z >= 5.0:
        seam_status = "FAIL"
        seam_detail = (
            f"periodic tile seam on {worst_ax['axis']}-axis at stride={worst_ax['worst_stride']} "
            f"(grad_ratio={seam_ratio:.2f}x, z={seam_z:.1f})"
        )
    elif seam_ratio >= 1.35 and seam_z >= 3.5:
        seam_status = "WARN"
        seam_detail = (
            f"mild tile-grid discontinuity on {worst_ax['axis']}-axis at stride={worst_ax['worst_stride']} "
            f"(grad_ratio={seam_ratio:.2f}x, z={seam_z:.1f})"
        )
    else:
        seam_status = "PASS"
        seam_detail = f"seam-free (worst grad_ratio={seam_ratio:.2f}x, z={seam_z:.1f})"

    # Histogram & calibration checks
    pcts = np.percentile(prob_dhw, [1.0, 5.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.5]).astype(np.float64)
    p1, p5, p50, p75, p90, p95, p99, p995 = [float(x) for x in pcts]
    sat_hi_frac = float(np.mean(prob_dhw >= 0.995))
    sat_lo_frac = float(np.mean(prob_dhw <= 0.005))
    active_voxels = prob_dhw >= 0.5
    n_active = int(np.sum(active_voxels))
    active_sat_hi_frac = float(np.mean(prob_dhw[active_voxels] >= 0.995)) if n_active > 0 else 0.0
    frac_ge_025 = float(np.mean(prob_dhw >= 0.25))
    frac_ge_050 = float(n_active / max(prob_dhw.size, 1))

    # Strided sample for unique-level check (avoid sorting 30M+ floats)
    step = max(1, prob_dhw.size // 200_000)
    sample = prob_dhw.ravel()[::step]
    n_unique = int(np.unique(np.round(sample, 4)).size)
    is_binary_mask = bool(n_unique <= 2 and float(np.max(sample)) > 0.0)

    hist_counts, _ = np.histogram(prob_dhw, bins=32, range=(0.0, 1.0))

    issues: list[str] = []
    severity = "PASS"

    def _bump(lvl: str, msg: str) -> None:
        nonlocal severity
        issues.append(msg)
        if lvl == "FAIL" or severity == "PASS":
            severity = lvl

    if norm_meta["non_finite_voxels"] > 0:
        _bump("FAIL", f"{norm_meta['non_finite_voxels']} non-finite NaN/Inf voxels")
    if norm_meta["looks_like_logits"]:
        _bump("FAIL", f"negative values ({norm_meta['raw_min']:.2f}..{norm_meta['raw_max']:.2f}) look like raw logits, not [0,1] probs")
    if seam_status != "PASS":
        _bump(seam_status, seam_detail)
    if p50 > max(0.15, blank_floor_p50_max * 1.8) or p75 > max(0.30, blank_floor_p75_max * 1.5):
        _bump("FAIL", f"blank-floor flooding (p50={p50:.3f}, p75={p75:.3f}; needs calibration / AF_Q75)")
    elif p50 > blank_floor_p50_max or p75 > blank_floor_p75_max:
        _bump("WARN", f"elevated background floor (p50={p50:.3f}, p75={p75:.3f})")
    if sat_hi_frac > 0.15:
        _bump("FAIL", f"severe upper saturation clipping ({sat_hi_frac * 100:.1f}% of volume >= 0.995)")
    elif sat_hi_frac > sat_hi_warn_frac or (n_active >= 64 and active_sat_hi_frac > 0.65):
        _bump(
            "WARN",
            f"upper saturation clipping ({sat_hi_frac * 100:.2f}% total, {active_sat_hi_frac * 100:.0f}% of active >= 0.995)",
        )
    if is_binary_mask:
        _bump("WARN", "binary {0, 1} mask detected (continuous probabilities preserve ROC-AUC/PR ranking)")

    reason = "; ".join(issues) if issues else (
        f"{seam_detail}; calibrated floor (p50={p50:.3f}, p99={p99:.3f}, sat_hi={sat_hi_frac * 100:.2f}%)"
    )

    return {
        "status": severity,
        "tile_seams": {
            "status": seam_status,
            "mode": seam_mode,
            "worst_axis": worst_ax["axis"],
            "worst_stride": worst_ax["worst_stride"],
            "seam_grad_ratio": round(seam_ratio, 3),
            "seam_z_score": round(seam_z, 2),
            "per_axis": axis_results,
            "detail": seam_detail,
        },
        "histogram": {
            "raw_dtype": norm_meta["raw_dtype"],
            "scale_mode": norm_meta["scale_mode"],
            "non_finite_voxels": norm_meta["non_finite_voxels"],
            "looks_like_logits": norm_meta["looks_like_logits"],
            "is_binary_mask": is_binary_mask,
            "unique_levels_sampled": n_unique,
            "min": round(float(np.min(prob_dhw)), 5),
            "p1": round(p1, 5),
            "p5": round(p5, 5),
            "p50": round(p50, 5),
            "p75": round(p75, 5),
            "p90": round(p90, 5),
            "p95": round(p95, 5),
            "p99": round(p99, 5),
            "p995": round(p995, 5),
            "max": round(float(np.max(prob_dhw)), 5),
            "mean": round(float(np.mean(prob_dhw)), 5),
            "frac_ge_025": round(frac_ge_025, 5),
            "frac_ge_050": round(frac_ge_050, 5),
            "sat_hi_frac": round(sat_hi_frac, 5),
            "sat_lo_frac": round(sat_lo_frac, 5),
            "active_sat_hi_frac": round(active_sat_hi_frac, 4),
            "hist_counts_32": [int(c) for c in hist_counts],
        },
        "reason": reason,
    }


def _render_ct_gray(ct_2d: np.ndarray) -> np.ndarray:
    a = np.asarray(ct_2d, dtype=np.float32)
    # Use p5..p99 so narrow dark air cracks do not wash out intact papyrus contrast
    lo, hi = float(np.percentile(a, 5.0)), float(np.percentile(a, 99.0))
    if hi - lo < 1e-6:
        lo, hi = float(np.percentile(a, 1.0)), float(np.percentile(a, 99.5))
    if hi - lo < 1e-6:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.rint(np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 215.0).astype(np.uint8)


def _render_ct_ink_overlay(
    ct_2d: np.ndarray,
    prob_2d: np.ndarray,
    crack_fp_2d: np.ndarray | None,
    panel_size: tuple[int, int],
) -> Image.Image:
    gray = _render_ct_gray(ct_2d).astype(np.float32)
    rgb = np.stack([gray, gray, gray], axis=-1)
    ink_w = np.clip((prob_2d - 0.25) / 0.75, 0.0, 1.0) * 0.78
    # Vivid cyan ink tint over dimmed grayscale CT for immediate stroke readability
    rgb[..., 0] = rgb[..., 0] * (1.0 - ink_w) + 20.0 * ink_w
    rgb[..., 1] = rgb[..., 1] * (1.0 - ink_w) + 230.0 * ink_w
    rgb[..., 2] = rgb[..., 2] * (1.0 - ink_w) + 255.0 * ink_w
    if crack_fp_2d is not None and np.any(crack_fp_2d):
        m = crack_fp_2d
        rgb[m, 0] = 0.20 * rgb[m, 0] + 0.80 * 255.0
        rgb[m, 1] = 0.20 * rgb[m, 1] + 0.80 * 58.0
        rgb[m, 2] = 0.20 * rgb[m, 2] + 0.80 * 64.0
    im = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")
    return _fit_panel(im, panel_size)


def _render_ortho_section(
    prob_zx: np.ndarray,
    ct_zx: np.ndarray | None,
    crack_zx: np.ndarray | None,
    *,
    panel_size: tuple[int, int],
    z_center: int,
    nominal_offset: int,
    axis_label: str,
) -> Image.Image:
    """Render an orthogonal (Z, X) or (Z, Y) cross-section with +/-8 vx ply guides."""
    d = prob_zx.shape[0]
    pw, ph = panel_size
    if ct_zx is not None:
        img = _render_ct_ink_overlay(ct_zx, prob_zx, crack_zx, panel_size)
    else:
        img = _fit_panel(_render_white_on_black_rgb(prob_zx, max_dim=max(pw, ph)), panel_size)

    draw = ImageDraw.Draw(img)
    f_tiny = _load_font(10)

    def _zy(z_val: float) -> int:
        return int(np.clip(round((z_val / max(d - 1, 1)) * (ph - 1)), 0, ph - 1))

    # Draw dashed +/-offset ply guide lines around z_center
    y_c = _zy(float(z_center))
    for x in range(0, pw, 10):
        draw.line((x, y_c, min(pw - 1, x + 5), y_c), fill=(80, 235, 165), width=1)
    for sign, tag in ((-1, f"-{nominal_offset}vx"), (1, f"+{nominal_offset}vx")):
        z_off = z_center + sign * nominal_offset
        if 0 <= z_off < d:
            yo = _zy(float(z_off))
            for x in range(0, pw, 8):
                draw.line((x, yo, min(pw - 1, x + 3), yo), fill=(250, 190, 65), width=1)
            draw.rectangle((pw - 42, max(2, yo - 12), pw - 3, min(ph - 2, yo + 1)), fill=(16, 20, 28))
            draw.text((pw - 39, max(2, yo - 12)), tag, fill=(250, 198, 86), font=f_tiny)

    draw.rectangle((4, 4, 88, 19), fill=(16, 20, 28))
    draw.text((7, 5), f"Z(0..{d - 1}) x {axis_label}", fill=(220, 230, 245), font=f_tiny)
    return img


def _render_analytics_panel(
    panel_size: tuple[int, int],
    bleed: dict[str, Any],
    z2: dict[str, Any],
    crack: dict[str, Any],
    seam_hist: dict[str, Any],
) -> Image.Image:
    """Render Panel 6: Peak-Aligned Depth Profile + Probability Histogram + 4-Check Status Pills."""
    pw, ph = panel_size
    img = Image.new("RGB", panel_size, (18, 22, 30))
    draw = ImageDraw.Draw(img)
    f_hdr = _load_font(12)
    f_sm = _load_font(10)

    # Top half: Peak-aligned depth profile
    gx0, gy0, gx1, gy1 = 34, 24, pw - 12, int(ph * 0.44)
    draw.text((10, 5), "Peak-Aligned Depth Profile (dz vx)", fill=(228, 236, 248), font=f_hdr)
    draw.rectangle((gx0, gy0, gx1, gy1), fill=(12, 15, 21), outline=(52, 60, 76), width=1)

    offsets = bleed.get("profile_offsets", [])
    vals = bleed.get("profile_values", [])
    valid_pts = [(int(o), float(v)) for o, v in zip(offsets, vals) if v is not None]
    if valid_pts:
        o_min = min(o for o, _ in valid_pts)
        o_max = max(o for o, _ in valid_pts)
        span_o = max(o_max - o_min, 1)
        pmin, pmax = bleed.get("ply_window_vx", [6, 10])

        def _px(o_val: float) -> int:
            return int(gx0 + ((o_val - o_min) / span_o) * (gx1 - gx0))

        def _py(v_val: float) -> int:
            return int(gy1 - np.clip(v_val, 0.0, 1.0) * (gy1 - gy0 - 4) - 2)

        # Shade +/-6..10 vx off-sheet bleed evaluation bands
        for lo_b, hi_b in ((-pmax, -pmin), (pmin, pmax)):
            bx0 = max(gx0 + 1, _px(float(lo_b)))
            bx1 = min(gx1 - 1, _px(float(hi_b)))
            if bx1 > bx0:
                draw.rectangle((bx0, gy0 + 1, bx1, gy1 - 1), fill=(48, 34, 22))

        # Center dz=0 reference line
        cx0 = _px(0.0)
        draw.line((cx0, gy0 + 1, cx0, gy1 - 1), fill=(54, 88, 72), width=1)
        # 0.5 horizontal guide
        hy = _py(0.5)
        draw.line((gx0 + 1, hy, gx1 - 1, hy), fill=(36, 42, 54), width=1)

        pts = [(_px(float(o)), _py(v)) for o, v in valid_pts]
        if len(pts) >= 2:
            draw.line(pts, fill=(80, 225, 255), width=2)
        for px, py in pts:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(180, 244, 255))

        draw.text((4, gy0 - 2), "1.0", fill=(140, 152, 170), font=f_sm)
        draw.text((4, gy1 - 10), "0.0", fill=(140, 152, 170), font=f_sm)
        draw.text((gx0, gy1 + 3), f"{o_min}", fill=(140, 152, 170), font=f_sm)
        draw.text((cx0 - 4, gy1 + 3), "0", fill=(120, 235, 165), font=f_sm)
        draw.text((gx1 - 22, gy1 + 3), f"+{o_max}", fill=(140, 152, 170), font=f_sm)

        if bleed.get("evaluated"):
            tag = f"loc={bleed['suppression_ratio_worst']:.1f}x  FWHM={bleed['depth_fwhm_vx']:.1f}vx"
            draw.text((gx0 + 4, gy0 + 4), tag, fill=(246, 212, 112), font=f_sm)
    else:
        draw.text((gx0 + 12, (gy0 + gy1) // 2 - 6), "Profile unavailable", fill=(140, 150, 168), font=f_sm)

    # Bottom-middle: Log-scale Probability Histogram (32 bins)
    hy0 = int(ph * 0.59)
    hy1 = int(ph * 0.80)
    draw.text((10, hy0 - 16), "Log-Density Probability Histogram [0..1]", fill=(228, 236, 248), font=f_hdr)
    draw.rectangle((gx0, hy0, gx1, hy1), fill=(12, 15, 21), outline=(52, 60, 76), width=1)
    counts = seam_hist["histogram"]["hist_counts_32"]
    if counts:
        logs = [float(np.log10(c + 1.0)) for c in counts]
        max_l = max(max(logs), 1e-6)
        bw = (gx1 - gx0 - 2) / float(len(counts))
        for i, lv in enumerate(logs):
            bx0 = int(gx0 + 1 + i * bw)
            bx1 = max(bx0 + 1, int(gx0 + 1 + (i + 1) * bw) - 1)
            bh = int((lv / max_l) * (hy1 - hy0 - 4))
            col = (242, 92, 92) if i == len(counts) - 1 and seam_hist["histogram"]["sat_hi_frac"] > 0.05 else (95, 175, 245)
            if bh > 0:
                draw.rectangle((bx0, hy1 - 1 - bh, bx1, hy1 - 1), fill=col)
    draw.text((gx0, hy1 + 2), "0.0", fill=(140, 152, 170), font=f_sm)
    draw.text(((gx0 + gx1) // 2 - 8, hy1 + 2), "0.5", fill=(140, 152, 170), font=f_sm)
    draw.text((gx1 - 18, hy1 + 2), "1.0", fill=(140, 152, 170), font=f_sm)

    # Bottom row: 4 compact status pills
    pill_y0 = ph - 34
    pill_y1 = ph - 8
    pills = [
        ("BLEED", bleed["status"]),
        ("Z2", z2["status"]),
        ("CRACK", crack["status"]),
        ("SEAM", seam_hist["status"]),
    ]
    pill_cols = {
        "PASS": (28, 128, 60),
        "WARN": (175, 124, 16),
        "FAIL": (196, 38, 48),
        "SKIP": (64, 72, 88),
    }
    gap = 6
    pill_w = (pw - 20 - 3 * gap) // 4
    for i, (lbl, st) in enumerate(pills):
        px0 = 10 + i * (pill_w + gap)
        px1 = px0 + pill_w
        draw.rounded_rectangle((px0, pill_y0, px1, pill_y1), radius=5, fill=pill_cols.get(st, (70, 76, 90)))
        txt = f"{lbl}:{st}"
        bbox = draw.textbbox((0, 0), txt, font=f_sm)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px0 + max(2, (pill_w - tw) // 2), pill_y0 + (pill_y1 - pill_y0 - th) // 2 - 1), txt, fill=(255, 255, 255), font=f_sm)

    return img


def save_audit_pred_plate_png(
    out_path: str | Path,
    *,
    prob_dhw: np.ndarray,
    ct_dhw: np.ndarray | None,
    bleed_arrays: dict[str, np.ndarray],
    air_or_rim_mask: np.ndarray | None,
    top_ink_mask: np.ndarray | None,
    report: dict[str, Any],
    max_panel_dim: int = 340,
) -> Path:
    """Render publication-grade White-on-Black Papyrology Plate + Orthogonal Cross-Section PNG."""
    d, h, w = prob_dhw.shape
    mip = bleed_arrays["mip"]
    z_peak = bleed_arrays["z_peak"]
    offsheet_2d = bleed_arrays["offsheet_2d"]
    voxel_um = float(report.get("voxel_um", 8.0))
    nom_off = int(report["cross_ply_bleed"].get("nominal_offset_vx", 8))

    # Choose focal crosshair at peak ink column (smoothed slightly to land on stroke core, not stray 1px noise)
    mip_smooth = ndimage.uniform_filter(mip, size=3)
    flat_idx = int(np.argmax(mip_smooth))
    fy, fx = divmod(flat_idx, w)
    fz = int(z_peak[fy, fx])

    pw = max(256, min(max_panel_dim, 340))
    ph = pw
    panel_size = (pw, ph)

    # Panel 1: Crisp White-on-Black Papyrology Plate (Depth MIP) + scale bar + crosshair
    p1 = _fit_panel(_render_white_on_black_rgb(mip, max_dim=pw), panel_size)
    d1 = ImageDraw.Draw(p1)
    sx, sy = pw / float(max(w, 1)), ph / float(max(h, 1))
    cx_p, cy_p = int(round(fx * sx)), int(round(fy * sy))
    for k in range(0, pw, 10):
        if abs(k - cx_p) > 8:
            d1.line((k, cy_p, min(pw - 1, k + 4), cy_p), fill=(60, 210, 235), width=1)
    for k in range(0, ph, 10):
        if abs(k - cy_p) > 8:
            d1.line((cx_p, k, cx_p, min(ph - 1, k + 4)), fill=(60, 210, 235), width=1)
    # Physical scale bar (choose 200 / 500 / 1000 um fitting ~20-35% width)
    fov_um = w * voxel_um
    bar_um = 1000.0 if fov_um >= 3000.0 else (500.0 if fov_um >= 1200.0 else 200.0)
    bar_px = max(24, min(int(pw * 0.4), int(round((bar_um / max(fov_um, 1.0)) * pw))))
    bar_lbl = f"{bar_um / 1000.0:.1f} mm" if bar_um >= 1000.0 else f"{int(bar_um)} um"
    d1.rectangle((10, ph - 24, 18 + bar_px, ph - 6), fill=(12, 15, 21))
    d1.line((14, ph - 11, 14 + bar_px, ph - 11), fill=(255, 255, 255), width=3)
    d1.text((14, ph - 23), bar_lbl, fill=(240, 245, 252), font=_load_font(10))

    # Panel 2: Peak-surface CT + Crack-FP Overlay (or Depth-of-Peak height map when CT omitted)
    crack_3d = (air_or_rim_mask & top_ink_mask) if (air_or_rim_mask is not None and top_ink_mask is not None) else None
    if ct_dhw is not None:
        yy, xx = np.indices((h, w), dtype=np.int32)
        # Smooth ink-weighted surface depth so background pixels stay on the papyrus sheet instead of argmax noise
        w_ink = np.clip(mip - float(np.percentile(mip, 60.0)), 0.0, 1.0) ** 2
        w_sum = ndimage.gaussian_filter(w_ink, sigma=18.0)
        z_num = ndimage.gaussian_filter(z_peak.astype(np.float32) * w_ink, sigma=18.0)
        z_surf = np.where(w_sum > 1e-5, z_num / np.maximum(w_sum, 1e-6), float(fz))
        z_surf_i = np.clip(np.rint(z_surf), 0, d - 1).astype(np.int32)
        ct_surf = ct_dhw[z_surf_i, yy, xx]
        crack_2d = np.any(crack_3d, axis=0) if crack_3d is not None else None
        p2 = _render_ct_ink_overlay(ct_surf, mip, crack_2d, panel_size)
        p2_title = "2. CT Peak Surface + Ink/Crack Overlay"
        ck = report["air_crack_audit"]
        p2_sub = (
            f"top1% air+rim={ck['top1_air_or_rim_frac'] * 100:.1f}%  enrich={ck['void_enrichment_ratio']:.2f}x"
            if ck.get("evaluated")
            else "CT overlay"
        )
    else:
        z_norm = z_peak.astype(np.float32) / float(max(d - 1, 1))
        z_vis = np.where(mip >= 0.15, z_norm, 0.0)
        p2 = _fit_panel(_colorize(z_vis, max_dim=pw), panel_size)
        p2_title = "2. Peak-Ink Depth Map z*(y,x)"
        p2_sub = f"focal z*={fz}/{d - 1}  (pass --ct for crack audit)"

    # Panel 3: Off-Sheet +/-8 vx Bleed Ghost Map
    p3 = _fit_panel(_colorize(offsheet_2d, max_dim=pw), panel_size)

    # Panel 4 & 5: Orthogonal XZ (y=fy) and YZ (x=fx) Cross-Sections
    p4 = _render_ortho_section(
        prob_dhw[:, fy, :],
        ct_dhw[:, fy, :] if ct_dhw is not None else None,
        crack_3d[:, fy, :] if crack_3d is not None else None,
        panel_size=panel_size,
        z_center=fz,
        nominal_offset=nom_off,
        axis_label="X",
    )
    p5 = _render_ortho_section(
        prob_dhw[:, :, fx],
        ct_dhw[:, :, fx] if ct_dhw is not None else None,
        crack_3d[:, :, fx] if crack_3d is not None else None,
        panel_size=panel_size,
        z_center=fz,
        nominal_offset=nom_off,
        axis_label="Y",
    )

    # Panel 6: Quantitative Analytics + 4-Check Status Pills
    p6 = _render_analytics_panel(
        panel_size,
        report["cross_ply_bleed"],
        report["z2_consistency"],
        report["air_crack_audit"],
        report["tile_seam_and_histogram"],
    )

    bleed = report["cross_ply_bleed"]
    hist = report["tile_seam_and_histogram"]["histogram"]
    seams = report["tile_seam_and_histogram"]["tile_seams"]
    verdict = str(report["verdict"])

    v_border = (46, 178, 108) if verdict == "PASS" else (210, 155, 35) if verdict == "WARN" else (215, 65, 75)
    row1 = [
        (
            "1. White-on-Black Papyrology Plate (MIP)",
            f"p99={hist['p99']:.3f}  max={hist['max']:.3f}  active>=0.5={hist['frac_ge_050'] * 100:.2f}%",
            p1,
            v_border,
        ),
        (p2_title, p2_sub, p2, (58, 66, 82)),
        (
            f"3. Off-Sheet +/-{nom_off} vx Bleed Residual",
            (
                f"supp={bleed['suppression_ratio_worst']:.2f}x  bleed={bleed['bleed_fraction_worst'] * 100:.0f}%  FWHM={bleed['depth_fwhm_vx']:.1f}vx"
                if bleed.get("evaluated")
                else "thin volume (bleed skipped)"
            ),
            p3,
            (58, 66, 82),
        ),
    ]
    row2 = [
        (
            f"4. Orthogonal XZ Cross-Section (y={fy})",
            f"focal peak z*={fz}  green=z*  amber=z*+/-{nom_off}vx",
            p4,
            (58, 66, 82),
        ),
        (
            f"5. Orthogonal YZ Cross-Section (x={fx})",
            f"seams={seams['status']} (grad_ratio={seams['seam_grad_ratio']:.2f}x)",
            p5,
            (58, 66, 82),
        ),
        (
            "6. Depth Profile, Histogram & Gate Checks",
            f"dtype={hist['raw_dtype']}  p50={hist['p50']:.3f}  sat_hi={hist['sat_hi_frac'] * 100:.2f}%",
            p6,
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

    l1 = f"BLEED: {bleed['reason']} | Z2/SYM: {report['z2_consistency']['reason']}"
    l2 = f"CRACK: {report['air_crack_audit']['reason']} | SEAM/CAL: {report['tile_seam_and_histogram']['reason']}"
    recs = report.get("recommendations", [])[:3]
    l3 = ("ACTION: " + " | ".join(recs)) if recs else "ACTION: Prediction volume passes all 3D ink diagnostic checks."

    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_tw = cw - 2 * pad - 20
    footer_lines: list[tuple[str, tuple[int, int, int]]] = []
    for ln in _wrap_text(probe, l1, f_meta, max_tw, max_lines=2):
        footer_lines.append((ln, (224, 232, 245)))
    for ln in _wrap_text(probe, l2, f_meta, max_tw, max_lines=2):
        footer_lines.append((ln, (192, 208, 228)))
    v_col = (120, 232, 155) if verdict == "PASS" else (246, 202, 86) if verdict == "WARN" else (255, 118, 124)
    for ln in _wrap_text(probe, l3, f_meta, max_tw, max_lines=2):
        footer_lines.append((ln, v_col))

    ftr_h = 20 + len(footer_lines) * 19
    ch = hdr_h + 2 * (ph + title_h + pad) + pad + ftr_h

    canvas = Image.new("RGB", (cw, ch), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Top header banner
    draw.rectangle((0, 0, cw, hdr_h), fill=(21, 26, 35))
    draw.line((0, hdr_h - 1, cw, hdr_h - 1), fill=(48, 56, 72), width=1)
    draw.text(
        (pad, 11),
        f"VESUVIUS-LITE v{AUDIT_PRED_VERSION}  |  3D INK PREDICTION AUDIT & PAPYROLOGY PLATE",
        fill=(242, 246, 252),
        font=f_hdr,
    )
    lbl_s = str(report.get("label", "prediction_3d"))
    sub_hdr = (
        f"Target: {lbl_s}  |  Shape: {d}x{h}x{w} ({voxel_um:.1f} um/vx)  |  "
        f"Dtype: {hist['raw_dtype']}  |  CPU: {report.get('elapsed_s', 0.0):.2f}s"
    )
    draw.text((pad, 39), _wrap_text(draw, sub_hdr, f_sub, cw - 2 * pad - 170, max_lines=1)[0], fill=(158, 170, 190), font=f_sub)

    badge_cols = {"PASS": (31, 136, 61), "WARN": (184, 134, 11), "FAIL": (207, 34, 46)}
    bw = 148
    bx0, by0, bx1, by1 = cw - pad - bw, 14, cw - pad, hdr_h - 14
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=8, fill=badge_cols.get(verdict, (80, 88, 102)))
    bb = draw.textbbox((0, 0), verdict, font=f_badge)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((bx0 + (bw - tw) // 2, by0 + (by1 - by0 - th) // 2 - 2), verdict, fill=(255, 255, 255), font=f_badge)

    # 2x3 panel grid
    for r_idx, row in enumerate((row1, row2)):
        y_top = hdr_h + pad + r_idx * (ph + title_h + pad)
        for c_idx, (ptitle, psub, pimg, bcol) in enumerate(row):
            x0 = pad + c_idx * (pw + pad)
            draw.text((x0 + 2, y_top), _wrap_text(draw, ptitle, f_title, pw, max_lines=1)[0], fill=(235, 240, 248), font=f_title)
            draw.text((x0 + 2, y_top + 17), _wrap_text(draw, psub, f_meta, pw, max_lines=1)[0], fill=(152, 164, 182), font=f_meta)
            iy = y_top + title_h
            canvas.paste(pimg, (x0, iy))
            draw.rectangle((x0 - 1, iy - 1, x0 + pw, iy + ph), outline=bcol, width=2)

    # Bottom footer card
    fy0 = ch - ftr_h - 4
    draw.rounded_rectangle((pad, fy0, cw - pad, ch - 10), radius=6, fill=(21, 26, 35), outline=(48, 56, 72))
    for i, (line_txt, line_col) in enumerate(footer_lines):
        draw.text((pad + 10, fy0 + 9 + i * 19), line_txt, fill=line_col, font=f_meta)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True)
    return out_p


def run_audit_pred(
    *,
    pred_path: str | Path,
    ct_path: str | Path | None = None,
    pred_zflip_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    pred_key: str | None = None,
    ct_key: str | None = None,
    zarr_level: str = "0",
    crop_zyx: tuple[int, int, int] | None = None,
    crop_size: tuple[int, int, int] = (64, 256, 256),
    cache_mb: float = 256.0,
    z_axis: int = 0,
    unflip_z: bool = True,
    z2_tol: float = 1e-3,
    ply_min: int = 6,
    ply_max: int = 10,
    nominal_offset: int = 8,
    min_suppression_ratio: float = 2.0,
    warn_suppression_ratio: float = 1.4,
    tile_size: int | None = None,
    tile_stride: int | None = None,
    voxel_um: float = 8.0,
    label: str | None = None,
    skip_plate: bool = False,
) -> dict[str, Any]:
    """Run full zero-PyTorch 3D ink prediction audit and render Papyrology Plate + Cross-Section PNG."""
    t0 = time.perf_counter()
    if z_axis not in (0, 1, 2):
        raise ValueError(f"z_axis must be 0, 1, or 2, got {z_axis}")

    raw_pred, pred_meta = load_volume_3d(
        pred_path,
        key=pred_key,
        zarr_level=zarr_level,
        crop_zyx=crop_zyx,
        crop_size=crop_size,
        cache_mb=cache_mb,
    )
    was_2d = raw_pred.ndim == 2
    if was_2d:
        raw_pred = raw_pred[None, ...]
    elif z_axis != 0:
        raw_pred = np.moveaxis(raw_pred, z_axis, 0)

    prob_dhw, norm_meta = _normalize_prediction_volume(raw_pred)

    ct_dhw: np.ndarray | None = None
    ct_meta: dict[str, Any] | None = None
    if ct_path is not None:
        raw_ct, ct_meta = load_volume_3d(
            ct_path,
            key=ct_key,
            zarr_level=zarr_level,
            crop_zyx=crop_zyx,
            crop_size=crop_size,
            cache_mb=cache_mb,
        )
        if raw_ct.ndim == 2:
            raw_ct = raw_ct[None, ...]
        elif z_axis != 0:
            raw_ct = np.moveaxis(raw_ct, z_axis, 0)
        ct_dhw = raw_ct.astype(np.float32, copy=False)

    zflip_dhw: np.ndarray | None = None
    if pred_zflip_path is not None:
        raw_zf, _ = load_volume_3d(
            pred_zflip_path,
            key=pred_key,
            zarr_level=zarr_level,
            crop_zyx=crop_zyx,
            crop_size=crop_size,
            cache_mb=cache_mb,
        )
        if raw_zf.ndim == 2:
            raw_zf = raw_zf[None, ...]
        elif z_axis != 0:
            raw_zf = np.moveaxis(raw_zf, z_axis, 0)
        zflip_dhw, _ = _normalize_prediction_volume(raw_zf)

    bleed_res, bleed_arrays = audit_cross_ply_bleed(
        prob_dhw,
        ply_min=ply_min,
        ply_max=ply_max,
        nominal_offset=nominal_offset,
        min_suppression_ratio=min_suppression_ratio,
        warn_suppression_ratio=warn_suppression_ratio,
        voxel_um=voxel_um,
    )
    z2_res = audit_z2_and_symmetry(
        prob_dhw,
        bleed_res,
        pred_zflip=zflip_dhw,
        unflip=unflip_z,
        z2_tol=z2_tol,
    )
    crack_res, air_or_rim_mask, top_ink_mask = audit_air_crack_fp(prob_dhw, ct_dhw)
    seam_hist_res = audit_tile_seams_and_histogram(
        prob_dhw,
        norm_meta,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )

    statuses = [
        bleed_res["status"],
        z2_res["status"],
        crack_res["status"],
        seam_hist_res["status"],
    ]
    if "FAIL" in statuses:
        verdict = "FAIL"
    elif "WARN" in statuses:
        verdict = "WARN"
    else:
        verdict = "PASS"

    recommendations: list[str] = []
    if bleed_res["status"] in ("FAIL", "WARN") and bleed_res.get("evaluated"):
        recommendations.append("Reduce cross-ply bleed with normal-ridge suppression or thinner depth supervision")
    if z2_res["status"] in ("FAIL", "WARN"):
        recommendations.append("Average forward + Z-flipped TTA predictions for exact Z2 polarity invariance")
    if crack_res["status"] in ("FAIL", "WARN"):
        recommendations.append("Mask or down-weight CT air/crack boundaries to eliminate void-rim FPs")
    if seam_hist_res["tile_seams"]["status"] in ("FAIL", "WARN"):
        recommendations.append("Use 50% tile overlap with Gaussian/Hann window blending to remove grid seams")
    if seam_hist_res["histogram"]["p50"] > 0.08 or seam_hist_res["histogram"]["p75"] > 0.20:
        recommendations.append("Apply monotonic AF_Q75 logit centering to suppress blank-papyrus floor flooding")
    if seam_hist_res["histogram"]["sat_hi_frac"] > 0.05 or seam_hist_res["histogram"]["is_binary_mask"]:
        recommendations.append("Export unclipped float16/uint16 probabilities to preserve ROC-AUC/PR ranking")

    target_label = label or Path(str(pred_path)).stem
    elapsed_s = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "mode": "audit-pred",
        "command": "audit-pred",
        "version": AUDIT_PRED_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": target_label,
        "verdict": verdict,
        "passed": verdict == "PASS",
        "was_2d_input": was_2d,
        "shape_dhw": list(prob_dhw.shape),
        "voxel_um": float(voxel_um),
        "input_pred": pred_meta,
        "input_ct": ct_meta,
        "checks": {
            "cross_ply_bleed": bleed_res["status"],
            "z2_consistency": z2_res["status"],
            "air_crack_audit": crack_res["status"],
            "tile_seam_and_histogram": seam_hist_res["status"],
        },
        "cross_ply_bleed": bleed_res,
        "z2_consistency": z2_res,
        "air_crack_audit": crack_res,
        "tile_seam_and_histogram": seam_hist_res,
        "recommendations": recommendations,
        "elapsed_s": elapsed_s,
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "outputs": {},
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        if not skip_plate:
            plate_path = out_root / "audit_plate.png"
            save_audit_pred_plate_png(
                plate_path,
                prob_dhw=prob_dhw,
                ct_dhw=ct_dhw,
                bleed_arrays=bleed_arrays,
                air_or_rim_mask=air_or_rim_mask,
                top_ink_mask=top_ink_mask,
                report=report,
            )
            report["outputs"]["audit_plate"] = str(plate_path)
            # Re-measure elapsed time including PNG render
            report["elapsed_s"] = round(time.perf_counter() - t0, 3)
            report["peak_rss_mb"] = round(_peak_rss_mb(), 2)

        report_path = out_root / "audit_pred_report.json"
        report["outputs"]["audit_pred_report"] = str(report_path)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
