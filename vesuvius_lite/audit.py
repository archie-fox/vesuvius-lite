"""Pure numpy/scipy/PIL ink sanity-check and chirality/Z2 audit tools.

Model-agnostic CPU-only audits for Vesuvius ink detection maps:
  1. chiral-check   Verify directional ink signal vs symmetric papyrus/bleed.
  2. z2-check       Verify exact Z2 depth-polarity invariance on 3D/2D pairs.
  3. blank-fp-check Audit false-positive rate and safety margin on blank controls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import pearsonr

EPS = 1e-8
LUT_STOPS = np.array(
    [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
    dtype=np.float32,
)


def load_array(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load a 2D/3D array from .npy, .npz, multi-page .tif, or image (.png/.jpg)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(p)
    if suf == ".npz":
        with np.load(p) as data:
            return data[key if key is not None else data.files[0]]
    if suf in (".tif", ".tiff"):
        try:
            import tifffile

            return np.asarray(tifffile.imread(str(p)))
        except ImportError:
            from PIL import ImageSequence

            with Image.open(p) as img:
                frames = [
                    np.asarray(f.convert("L") if f.mode not in ("L", "I;16", "F") else f)
                    for f in ImageSequence.Iterator(img)
                ]
            return np.stack(frames, axis=0) if len(frames) > 1 else frames[0]
    with Image.open(p) as img:
        return np.asarray(img.convert("L") if img.mode not in ("L", "I;16", "F") else img)


def to_prob_and_u8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an array to float32 [0, 1] probabilities and uint8 [0, 255]."""
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0, arr
    if arr.dtype == np.uint16:
        prob = arr.astype(np.float32) / 65535.0
        return prob, np.rint(prob * 255.0).astype(np.uint8)
    prob = arr.astype(np.float32)
    if prob.size > 0 and float(np.nanmax(prob)) > 1.0 + 1e-3:
        prob = prob / 255.0
    prob = np.clip(np.nan_to_num(prob, nan=0.0), 0.0, 1.0)
    return prob, np.rint(prob * 255.0).astype(np.uint8)


def _colorize(map_2d: np.ndarray, max_dim: int = 512) -> Image.Image:
    """Map a [0, 1] 2D array to an RGB inferno-style PIL image."""
    x = np.clip(map_2d, 0.0, 1.0) * (len(LUT_STOPS) - 1)
    lo = np.floor(x).astype(np.int32)
    hi = np.minimum(lo + 1, len(LUT_STOPS) - 1)
    frac = (x - lo)[..., None]
    rgb = np.rint(LUT_STOPS[lo] * (1.0 - frac) + LUT_STOPS[hi] * frac).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    h, w = map_2d.shape
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    return img


def save_chiral_diagnostic_png(
    fwd: np.ndarray,
    rev: np.ndarray,
    chiral: np.ndarray,
    out_path: str | Path,
    summary: dict[str, Any],
) -> None:
    """Render a 4-panel diagnostic PNG (fwd, rev, clean chiral, symmetric artifact)."""
    def _proj(a: np.ndarray) -> np.ndarray:
        return a.max(axis=0) if a.ndim == 3 else a

    f2, r2, c2 = _proj(fwd), _proj(rev), _proj(chiral)
    panels = [
        ("1. Forward (fwd)", _colorize(f2)),
        ("2. Reversed (rev)", _colorize(r2)),
        ("3. Clean Chiral max(0, fwd-rev)", _colorize(c2)),
        ("4. Symmetric Artifact min(fwd, rev)", _colorize(np.minimum(f2, r2))),
    ]
    pw, ph = panels[0][1].size
    pad, hdr, ftr = 10, 24, 30
    cw, ch = 2 * pw + 3 * pad, 2 * (ph + hdr) + 3 * pad + ftr
    canvas = Image.new("RGB", (cw, ch), (18, 18, 22))
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default()
    for i, (title, img) in enumerate(panels):
        x0 = pad + (i % 2) * (pw + pad)
        y0 = pad + (i // 2) * (ph + hdr + pad)
        draw.text((x0 + 2, y0 + 4), title, fill=(235, 235, 240), font=font)
        canvas.paste(img, (x0, y0 + hdr))

    status = "PASS" if summary["passed"] else "FAIL"
    footer = (
        f"[{status}] p995_fwd={summary['p995_fwd']:.4f}  p995_rev={summary['p995_rev']:.4f}  "
        f"ratio={summary['p995_ratio']:.2f}x  chiral_p995={summary['chiral_p995']:.4f}"
    )
    if summary.get("mean_pearson_r") is not None:
        footer += f"  mean_r={summary['mean_pearson_r']:.3f}"
    color = (130, 235, 160) if summary["passed"] else (255, 110, 110)
    draw.text((pad, ch - ftr + 8), footer, fill=color, font=font)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_chiral_check(
    fwd_path: str | Path,
    rev_path: str | Path,
    compare_paths: list[str | Path] | None = None,
    out_png: str | Path | None = None,
    out_chiral: str | Path | None = None,
    min_ratio: float = 1.5,
    min_signal: float = 0.05,
    key: str | None = None,
) -> dict[str, Any]:
    """Compute chirality asymmetry, clean chiral map, cross-model Pearson r, and PNG."""
    fwd, _ = to_prob_and_u8(load_array(fwd_path, key=key))
    rev, _ = to_prob_and_u8(load_array(rev_path, key=key))
    if fwd.shape != rev.shape:
        raise ValueError(f"Shape mismatch: fwd {fwd.shape} vs rev {rev.shape}")

    chiral = np.maximum(0.0, fwd - rev)
    p995_fwd, p995_rev = float(np.percentile(fwd, 99.5)), float(np.percentile(rev, 99.5))
    chiral_p995 = float(np.percentile(chiral, 99.5))
    p995_ratio = float(p995_fwd / max(p995_rev, EPS))

    pearson_pairs: dict[str, float] = {}
    if compare_paths:
        maps = [("primary_chiral", chiral.ravel())]
        for cp in compare_paths:
            arr, _ = to_prob_and_u8(load_array(cp, key=key))
            if arr.shape != chiral.shape:
                raise ValueError(f"Compare map shape mismatch: {cp} {arr.shape} vs {chiral.shape}")
            maps.append((Path(cp).name, arr.ravel()))
        for i in range(len(maps)):
            for j in range(i + 1, len(maps)):
                (n1, v1), (n2, v2) = maps[i], maps[j]
                r = 0.0 if (np.std(v1) < EPS or np.std(v2) < EPS) else float(pearsonr(v1, v2).statistic)
                pearson_pairs[f"{n1}__vs__{n2}"] = r

    mean_r = float(np.mean(list(pearson_pairs.values()))) if pearson_pairs else None
    result: dict[str, Any] = {
        "mode": "chiral-check",
        "passed": bool(p995_ratio >= min_ratio and chiral_p995 >= min_signal),
        "shape": list(fwd.shape),
        "p995_fwd": p995_fwd,
        "p995_rev": p995_rev,
        "p995_ratio": p995_ratio,
        "chiral_p995": chiral_p995,
        "chiral_mean": float(np.mean(chiral)),
        "symmetric_mean": float(np.mean(np.minimum(fwd, rev))),
        "min_ratio_threshold": min_ratio,
        "min_signal_threshold": min_signal,
        "pearson_r": pearson_pairs,
        "mean_pearson_r": mean_r,
    }

    if out_chiral:
        op = Path(out_chiral)
        op.parent.mkdir(parents=True, exist_ok=True)
        if op.suffix.lower() == ".npy":
            np.save(op, chiral.astype(np.float32))
        else:
            c2 = chiral.max(axis=0) if chiral.ndim == 3 else chiral
            Image.fromarray(np.rint(c2 * 255.0).astype(np.uint8), mode="L").save(op)
        result["out_chiral"] = str(op)
    if out_png:
        save_chiral_diagnostic_png(fwd, rev, chiral, out_png, result)
        result["out_png"] = str(out_png)
    return result


def run_z2_check(
    normal_path: str | Path,
    flipped_path: str | Path,
    tol: float = 1e-4,
    unflip: bool = False,
    z_axis: int = 0,
    key: str | None = None,
) -> dict[str, Any]:
    """Verify Z2 depth-polarity invariance between normal and z-flipped predictions."""
    a = load_array(normal_path, key=key).astype(np.float64)
    b = load_array(flipped_path, key=key).astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: normal {a.shape} vs flipped {b.shape}")
    if unflip:
        b = np.flip(b, axis=z_axis)
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    return {
        "mode": "z2-check",
        "passed": bool(max_abs <= tol),
        "shape": list(a.shape),
        "unflipped": unflip,
        "z_axis": z_axis,
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(np.mean(diff)),
        "p999_abs_diff": float(np.percentile(diff, 99.9)),
        "tolerance": tol,
    }


def run_blank_fp_check(
    pred_path: str | Path,
    threshold_u8: int = 64,
    max_fp_rate: float = 0.0,
    key: str | None = None,
) -> dict[str, Any]:
    """Audit false-positive rate at >=64/255, max_u8, and safety margin on blank papyrus."""
    prob, u8 = to_prob_and_u8(load_array(pred_path, key=key))
    fp_count, total = int(np.sum(u8 >= threshold_u8)), int(u8.size)
    fp_rate = float(fp_count / max(total, 1))
    max_u8 = int(np.max(u8)) if total else 0
    max_prob = float(np.max(prob)) if total else 0.0
    return {
        "mode": "blank-fp-check",
        "passed": bool(fp_rate <= max_fp_rate),
        "shape": list(u8.shape),
        "threshold_u8": threshold_u8,
        "threshold_prob": threshold_u8 / 255.0,
        "fp_count": fp_count,
        "total_voxels": total,
        "fp_rate": fp_rate,
        "max_fp_rate_allowed": max_fp_rate,
        "max_u8": max_u8,
        "max_prob": max_prob,
        "safety_margin_u8": int(threshold_u8 - max_u8),
        "safety_margin_prob": float((threshold_u8 / 255.0) - max_prob),
    }
