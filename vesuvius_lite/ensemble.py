"""Zero-PyTorch multi-model INT8 ONNX ensemble + auto forward/reverse chiral mosaic.

Runs each ONNX model sequentially on CPU to cap peak RAM (< 2 GB RSS),
optionally checks forward vs reverse depth polarity using chiral asymmetry
and stroke sharpness contrast, computes the mean logit/probability ensemble,
and saves per-model maps, a publication-grade comparison mosaic PNG, and a
JSON run record.
"""

from __future__ import annotations

import gc
import json
import resource
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__
from .audit import EPS, _colorize
from .hub import DEFAULT_HF_REPO, resolve_onnx_model, sha256_file
from .onnx_runner import ONNXInkRunner, predict_stack_2d, sigmoid


def _peak_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS returns bytes, Linux returns KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def compute_stroke_sharpness(prob_2d: np.ndarray) -> float:
    """Measure stroke edge sharpness / contrast on a 2D probability map.

    Computes mean gradient magnitude on the top-5% active pixels (or full map
    if tiny) weighted by signal contrast so crisp ink strokes score higher
    than diffuse bleed or flat background noise.
    """
    p = np.asarray(prob_2d, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        return 0.0
    gy, gx = np.gradient(p)
    grad = np.hypot(gy, gx)
    p95 = float(np.percentile(p, 95.0))
    mask = p >= p95
    if not np.any(mask):
        return float(np.mean(grad))
    return float(np.mean(grad[mask]))


def evaluate_polarity(
    fwd_prob: np.ndarray,
    rev_prob: np.ndarray,
    *,
    min_ratio: float = 1.5,
    min_signal: float = 0.05,
) -> dict[str, Any]:
    """Classify forward vs reverse reading side using chiral asymmetry + stroke sharpness."""
    p995_fwd = float(np.percentile(fwd_prob, 99.5))
    p995_rev = float(np.percentile(rev_prob, 99.5))
    sharp_fwd = compute_stroke_sharpness(fwd_prob)
    sharp_rev = compute_stroke_sharpness(rev_prob)

    fwd_over_rev = float(p995_fwd / max(p995_rev, EPS))
    rev_over_fwd = float(p995_rev / max(p995_fwd, EPS))
    sharp_ratio_fwd = float(sharp_fwd / max(sharp_rev, EPS))

    score_fwd = p995_fwd * (1.0 + sharp_fwd)
    score_rev = p995_rev * (1.0 + sharp_rev)
    max_sig = max(p995_fwd, p995_rev)

    if max_sig < min_signal:
        verdict = "blank_or_low_signal"
        reading_side = "forward" if p995_fwd >= p995_rev else "reverse"
        passed = False
    elif fwd_over_rev >= min_ratio:
        verdict = "forward_reading_side"
        reading_side = "forward"
        passed = True
    elif rev_over_fwd >= min_ratio:
        verdict = "reverse_reading_side"
        reading_side = "reverse"
        passed = True
    else:
        verdict = "ambiguous_symmetric"
        reading_side = "forward" if score_fwd >= score_rev else "reverse"
        passed = False

    reading_map = fwd_prob if reading_side == "forward" else rev_prob
    blind_map = rev_prob if reading_side == "forward" else fwd_prob
    chiral_clean = np.maximum(0.0, reading_map - blind_map)

    return {
        "verdict": verdict,
        "reading_side": reading_side,
        "blind_side": "reverse" if reading_side == "forward" else "forward",
        "chiral_passed": passed,
        "p995_fwd": round(p995_fwd, 5),
        "p995_rev": round(p995_rev, 5),
        "p995_ratio_fwd_over_rev": round(fwd_over_rev, 4),
        "p995_ratio_reading_over_blind": round(max(fwd_over_rev, rev_over_fwd), 4),
        "sharpness_fwd": round(sharp_fwd, 5),
        "sharpness_rev": round(sharp_rev, 5),
        "sharpness_ratio_fwd_over_rev": round(sharp_ratio_fwd, 4),
        "chiral_p995": round(float(np.percentile(chiral_clean, 99.5)), 5),
    }


def _render_ct_slice_rgb(ct_2d: np.ndarray, max_dim: int = 384) -> Image.Image:
    """Render a 2D CT slice with p1..p99 contrast stretching as an RGB PIL image."""
    a = np.asarray(ct_2d, dtype=np.float32)
    lo = float(np.percentile(a, 1.0))
    hi = float(np.percentile(a, 99.0))
    if hi - lo < 1e-6:
        norm = np.zeros_like(a, dtype=np.uint8)
    else:
        norm = np.rint(np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(norm, mode="L").convert("RGB")
    h, w = a.shape
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    return img


def _save_map_file(prob: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suf = path.suffix.lower()
    if suf == ".npy":
        np.save(path, prob.astype(np.float32))
    elif suf in (".tif", ".tiff"):
        try:
            import tifffile

            tifffile.imwrite(str(path), prob.astype(np.float32))
        except ImportError:
            u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(u8, mode="L").save(path)
    else:
        u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="L").save(path)


def save_ensemble_mosaic_png(
    ct_mid: np.ndarray,
    model_panels: Sequence[tuple[str, np.ndarray]],
    ensemble_fwd: np.ndarray,
    out_path: str | Path,
    *,
    ensemble_rev: np.ndarray | None = None,
    polarity_info: dict[str, Any] | None = None,
    footer_meta: dict[str, Any] | None = None,
    max_panel_dim: int = 384,
) -> Path:
    """Render a publication-grade side-by-side comparison mosaic PNG."""
    panels: list[tuple[str, Image.Image]] = [
        ("CT Mid-Slice", _render_ct_slice_rgb(ct_mid, max_dim=max_panel_dim))
    ]
    for title, arr in model_panels:
        panels.append((title, _colorize(arr, max_dim=max_panel_dim)))

    if ensemble_rev is not None:
        panels.append(
            (f"Ensemble Fwd (p995={np.percentile(ensemble_fwd, 99.5):.3f})", _colorize(ensemble_fwd, max_dim=max_panel_dim))
        )
        panels.append(
            (f"Ensemble Rev (p995={np.percentile(ensemble_rev, 99.5):.3f})", _colorize(ensemble_rev, max_dim=max_panel_dim))
        )
        reading_side = (polarity_info or {}).get("reading_side", "forward")
        reading = ensemble_fwd if reading_side == "forward" else ensemble_rev
        blind = ensemble_rev if reading_side == "forward" else ensemble_fwd
        chiral = np.maximum(0.0, reading - blind)
        panels.append(
            (f"Clean Chiral ({reading_side}-blind)", _colorize(chiral, max_dim=max_panel_dim))
        )
    else:
        panels.append(
            (f"Ensemble Mean (p995={np.percentile(ensemble_fwd, 99.5):.3f})", _colorize(ensemble_fwd, max_dim=max_panel_dim))
        )

    pw, ph = panels[0][1].size
    # Ensure all panels match the exact same tile size
    resized: list[tuple[str, Image.Image]] = []
    for title, img in panels:
        if img.size != (pw, ph):
            img = img.resize((pw, ph), Image.BILINEAR)
        resized.append((title, img))

    n = len(resized)
    cols = min(4, max(2, int(np.ceil(np.sqrt(n)))))
    rows = int(np.ceil(n / cols))
    pad, hdr, ftr = 12, 24, 34
    cw = cols * pw + (cols + 1) * pad
    ch = rows * (ph + hdr) + (rows + 1) * pad + ftr

    canvas = Image.new("RGB", (cw, ch), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (title, img) in enumerate(resized):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pw + pad)
        y0 = pad + r * (ph + hdr + pad)
        draw.text((x0 + 2, y0 + 5), title[:44], fill=(235, 238, 245), font=font)
        canvas.paste(img, (x0, y0 + hdr))

    # Footer summary line
    parts: list[str] = [f"vesuvius-lite v{__version__}"]
    if polarity_info:
        parts.append(
            f"polarity={polarity_info['verdict']} "
            f"(ratio={polarity_info['p995_ratio_reading_over_blind']:.2f}x, "
            f"sharp_f/r={polarity_info['sharpness_fwd']:.3f}/{polarity_info['sharpness_rev']:.3f})"
        )
    if footer_meta:
        if footer_meta.get("antiflood"):
            parts.append(f"AF_Q75(thr={footer_meta.get('antiflood_threshold', -2.0)})")
        if "total_elapsed_s" in footer_meta:
            parts.append(f"time={footer_meta['total_elapsed_s']:.2f}s")
        if "peak_rss_mb" in footer_meta:
            parts.append(f"rss={footer_meta['peak_rss_mb']:.0f}MB")

    footer_text = " | ".join(parts)
    color = (130, 235, 160)
    if polarity_info and not polarity_info.get("chiral_passed", True):
        color = (255, 195, 110)
    draw.text((pad, ch - ftr + 10), footer_text, fill=color, font=font)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return out_p


def run_onnx_ensemble(
    model_specs: Sequence[str | Path],
    stack_dhw: np.ndarray,
    out_dir: str | Path,
    *,
    out_ensemble: str | Path | None = None,
    combine: str = "logit",
    auto_polarity: bool = False,
    antiflood: bool = False,
    antiflood_threshold: float = -2.0,
    min_ratio: float = 1.5,
    min_signal: float = 0.05,
    threads: int = 4,
    tile_size: int = 256,
    stride: int = 192,
    norm: str = "zscore",
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    precision: str | None = None,
    spatial_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run a multi-model INT8 ONNX ensemble on CPU and save maps, mosaic, and JSON record."""
    if not model_specs:
        raise ValueError("model_specs must contain at least one ONNX model path or preset name")
    if combine not in ("logit", "prob"):
        raise ValueError(f"Unsupported combine mode: {combine!r} (expected 'logit' or 'prob')")

    t_start = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rev_stack = stack_dhw[::-1].copy() if auto_polarity else None

    fwd_logits_list: list[np.ndarray] = []
    fwd_probs_list: list[np.ndarray] = []
    rev_logits_list: list[np.ndarray] = []
    rev_probs_list: list[np.ndarray] = []
    model_records: list[dict[str, Any]] = []
    model_panels: list[tuple[str, np.ndarray]] = []

    for spec in model_specs:
        m_path, resolve_meta = resolve_onnx_model(
            spec,
            hf_repo=hf_repo,
            cache_dir=cache_dir,
            local_dir=local_dir,
            base_url=base_url,
            precision=precision,
        )
        m_name = resolve_meta["name"]
        m_norm = str(resolve_meta.get("recommended_norm", "zscore")) if norm == "auto" else norm
        m_t0 = time.perf_counter()
        runner = ONNXInkRunner(m_path, threads=threads)

        prob_f, logit_f = predict_stack_2d(
            runner,
            stack_dhw,
            tile_size=tile_size,
            stride=stride,
            antiflood=antiflood,
            antiflood_threshold=antiflood_threshold,
            return_logits=True,
            norm=m_norm,
        )
        if spatial_mask is not None:
            prob_f = np.where(spatial_mask, prob_f, 0.0).astype(np.float32)
        fwd_logits_list.append(logit_f)
        fwd_probs_list.append(prob_f)

        per_model_out = out_root / f"{m_name}_prob.png"
        _save_map_file(prob_f, per_model_out)

        rec: dict[str, Any] = {
            "name": m_name,
            "path": str(m_path),
            "source": resolve_meta["source"],
            "precision_requested": resolve_meta.get("precision_requested"),
            "precision_resolved": resolve_meta.get("precision_resolved"),
            "precision_fallback": bool(resolve_meta.get("precision_fallback", False)),
            "norm": m_norm,
            "sha256": sha256_file(m_path),
            "size_mb": round(m_path.stat().st_size / (1024 * 1024), 2),
            "prob_p995": round(float(np.percentile(prob_f, 99.5)), 5),
            "prob_max": round(float(prob_f.max()), 5),
            "out_prob": str(per_model_out),
        }
        if resolve_meta.get("precision_note"):
            rec["precision_note"] = resolve_meta["precision_note"]

        panel_title = f"{m_name} (p995={rec['prob_p995']:.3f})"
        if auto_polarity and rev_stack is not None:
            prob_r, logit_r = predict_stack_2d(
                runner,
                rev_stack,
                tile_size=tile_size,
                stride=stride,
                antiflood=antiflood,
                antiflood_threshold=antiflood_threshold,
                return_logits=True,
                norm=m_norm,
            )
            if spatial_mask is not None:
                prob_r = np.where(spatial_mask, prob_r, 0.0).astype(np.float32)
            rev_logits_list.append(logit_r)
            rev_probs_list.append(prob_r)
            per_model_rev = out_root / f"{m_name}_rev_prob.png"
            _save_map_file(prob_r, per_model_rev)
            m_pol = evaluate_polarity(prob_f, prob_r, min_ratio=min_ratio, min_signal=min_signal)
            rec["out_rev_prob"] = str(per_model_rev)
            rec["polarity"] = m_pol
            panel_title = f"{m_name} (f/r={m_pol['p995_ratio_fwd_over_rev']:.2f}x)"

        rec["elapsed_s"] = round(time.perf_counter() - m_t0, 3)
        model_records.append(rec)
        model_panels.append((panel_title, prob_f))

        # Release session before loading the next model to keep peak RAM low
        del runner
        gc.collect()

    if combine == "logit":
        ens_fwd_prob = sigmoid(np.mean(np.stack(fwd_logits_list, axis=0), axis=0))
        ens_rev_prob = (
            sigmoid(np.mean(np.stack(rev_logits_list, axis=0), axis=0)) if auto_polarity else None
        )
    else:
        ens_fwd_prob = np.mean(np.stack(fwd_probs_list, axis=0), axis=0).astype(np.float32)
        ens_rev_prob = (
            np.mean(np.stack(rev_probs_list, axis=0), axis=0).astype(np.float32)
            if auto_polarity
            else None
        )
    if spatial_mask is not None:
        ens_fwd_prob = np.where(spatial_mask, ens_fwd_prob, 0.0).astype(np.float32)
        if ens_rev_prob is not None:
            ens_rev_prob = np.where(spatial_mask, ens_rev_prob, 0.0).astype(np.float32)

    polarity_info: dict[str, Any] | None = None
    recommended_prob = ens_fwd_prob
    if auto_polarity and ens_rev_prob is not None:
        polarity_info = evaluate_polarity(
            ens_fwd_prob, ens_rev_prob, min_ratio=min_ratio, min_signal=min_signal
        )
        if polarity_info["reading_side"] == "reverse":
            recommended_prob = ens_rev_prob

    ens_path = Path(out_ensemble) if out_ensemble is not None else (out_root / "ensemble_prob.png")
    _save_map_file(recommended_prob, ens_path)

    outputs: dict[str, str] = {"ensemble_prob": str(ens_path)}
    if auto_polarity and ens_rev_prob is not None:
        fwd_p = out_root / "ensemble_fwd_prob.png"
        rev_p = out_root / "ensemble_rev_prob.png"
        _save_map_file(ens_fwd_prob, fwd_p)
        _save_map_file(ens_rev_prob, rev_p)
        outputs["ensemble_fwd_prob"] = str(fwd_p)
        outputs["ensemble_rev_prob"] = str(rev_p)

    total_elapsed = round(time.perf_counter() - t_start, 3)
    peak_rss = round(_peak_rss_mb(), 2)

    ct_mid = stack_dhw[stack_dhw.shape[0] // 2]
    mosaic_path = out_root / "comparison_mosaic.png"
    save_ensemble_mosaic_png(
        ct_mid,
        model_panels,
        ens_fwd_prob,
        mosaic_path,
        ensemble_rev=ens_rev_prob,
        polarity_info=polarity_info,
        footer_meta={
            "antiflood": antiflood,
            "antiflood_threshold": antiflood_threshold,
            "total_elapsed_s": total_elapsed,
            "peak_rss_mb": peak_rss,
        },
    )
    outputs["comparison_mosaic"] = str(mosaic_path)

    record: dict[str, Any] = {
        "command": "ensemble",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_shape": list(stack_dhw.shape),
        "combine": combine,
        "precision": precision or "auto",
        "norm": norm,
        "antiflood": bool(antiflood),
        "antiflood_threshold": float(antiflood_threshold),
        "auto_polarity": bool(auto_polarity),
        "polarity": polarity_info,
        "ensemble_prob_max": round(float(recommended_prob.max()), 5),
        "ensemble_prob_p995": round(float(np.percentile(recommended_prob, 99.5)), 5),
        "models": model_records,
        "total_elapsed_s": total_elapsed,
        "peak_rss_mb": peak_rss,
        "outputs": outputs,
    }

    record_path = out_root / "run_record.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    record["outputs"]["run_record"] = str(record_path)
    return record
