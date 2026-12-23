"""One-command reproducible precision benchmark (`vesuvius-lite bench`).

Reproduces the `onesheet-bench-pairs` FP32-vs-INT8 evaluation across public MIT
`Local3DStem2DUNet` models (Rectina M4-M6, Argus V3, Reader V3/V4, ScribblePU,
ink-9um) using pure NumPy + ONNX Runtime (zero PyTorch required):
  - Downloads and SHA-256 verifies `onesheet-bench-pairs` when `--fetch-bench` is set
  - Computes equal-scroll AP, ROC-AUC, FPR@80%rec, AP drop vs FP32, worst-chip AP delta
  - Computes Pearson r, MAE, logit SQNR (dB), and extra FPs @ 80% recall vs FP32
  - Records CPU latency (median ms/tile), peak RSS, and machine metadata
  - Writes `bench_report.json` and a copy-pasteable `bench_summary.md` table
"""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .ensemble import _peak_rss_mb
from .hub import (
    DEFAULT_HF_REPO,
    canonical_preset_name,
    resolve_onnx_model,
    sha256_file,
)
from .onnx_runner import (
    ONNXInkRunner,
    normalize_stack,
    predict_stack_2d,
    sigmoid,
)

DEFAULT_BENCH_URL = (
    "https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/"
    "onesheet-bench-pairs.zip"
)
DEFAULT_BENCH_MODELS: tuple[str, ...] = (
    "argus-v3",
    "reader-v3",
    "reader-v4",
    "scribble-pu",
    "ink-9um",
)
FOCUS_CHIP_SID = "20260220213127"
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def default_bench_dir() -> Path:
    env = os.environ.get("VESUVIUS_LITE_BENCH_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "vesuvius-lite" / "onesheet-bench-pairs"


def _resolve_bench_data_root(bench_dir: Path) -> Path | None:
    """Locate the directory containing `cases.json`, `ct/`, and `labels/`."""
    candidates = [
        bench_dir,
        bench_dir / "data" / "bench",
        bench_dir / "onesheet-bench-pairs" / "data" / "bench",
    ]
    for cand in candidates:
        if (cand / "cases.json").is_file() and (cand / "ct").is_dir() and (cand / "labels").is_dir():
            return cand
    if bench_dir.is_dir():
        for child in sorted(bench_dir.iterdir()):
            if child.is_dir():
                nested = child / "data" / "bench"
                if (nested / "cases.json").is_file() and (nested / "ct").is_dir():
                    return nested
    return None


def _download_file_with_retry(
    url: str,
    dest: Path,
    *,
    timeout: float = 180.0,
    max_retries: int = 3,
    backoff_base: float = 0.5,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": f"vesuvius-lite/{__version__}"}
    for attempt in range(max_retries + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
        tmp_path = Path(tmp_name)
        total = 0
        try:
            req = urllib.request.Request(url, headers=headers)
            with os.fdopen(fd, "wb") as out_f:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
                        total += len(buf)
            shutil.move(str(tmp_path), str(dest))
            return total
        except urllib.error.HTTPError as exc:
            tmp_path.unlink(missing_ok=True)
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                if backoff_base > 0.0:
                    time.sleep(backoff_base * ((1 << (attempt + 1)) - 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                if backoff_base > 0.0:
                    time.sleep(backoff_base * ((1 << (attempt + 1)) - 1))
                continue
            raise
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return 0  # pragma: no cover


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Unsafe zip member path detected: {member.filename!r}")
        zf.extractall(dest_dir)


def fetch_onesheet_bench(
    bench_dir: str | Path | None = None,
    *,
    url: str = DEFAULT_BENCH_URL,
    timeout: float = 180.0,
) -> Path:
    """Download and extract `onesheet-bench-pairs` if not already present on disk."""
    target_dir = Path(bench_dir) if bench_dir is not None else default_bench_dir()
    existing = _resolve_bench_data_root(target_dir)
    if existing is not None:
        return existing

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "onesheet-bench-pairs.zip"
    try:
        _download_file_with_retry(url, zip_path, timeout=timeout)
        _safe_extract_zip(zip_path, target_dir)
    finally:
        zip_path.unlink(missing_ok=True)

    resolved = _resolve_bench_data_root(target_dir)
    if resolved is None:
        raise FileNotFoundError(
            f"Downloaded and extracted {url}, but could not locate cases.json + ct/ + labels/ under {target_dir}"
        )
    return resolved


def prob_to_uint16(prob: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Convert float probabilities in [0, 1] (or u8/u16) on `keep` mask to uint16."""
    arr = np.asarray(prob)
    if arr.shape != keep.shape:
        raise ValueError(f"Shape mismatch between prediction {arr.shape} and mask {keep.shape}")
    if arr.dtype == np.uint16:
        return arr[keep]
    if arr.dtype == np.uint8:
        return (arr[keep].astype(np.uint16) * np.uint16(257)).astype(np.uint16)
    vals = arr[keep].astype(np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Prediction map contains non-finite values")
    return np.rint(np.clip(vals, 0.0, 1.0) * 65535.0).astype(np.uint16)


def score_uint16_map(truth: np.ndarray, scores_u16: np.ndarray) -> dict[str, float]:
    """Exact grouped-tie AP, ROC-AUC, and blank FPR at >=80% recall (onesheet-bench-pairs protocol).

    Supports ternary labels (`1 = blank, 2 = ink`, already filtered by `label > 0`) as well
    as binary `{0, 1}` labels.
    """
    t = np.asarray(truth)
    s = np.asarray(scores_u16)
    if s.dtype != np.uint16 or s.shape != t.shape or t.ndim != 1:
        raise ValueError("Expected 1D uint16 scores matching 1D truth labels")

    if int(t.min()) >= 1 and int(t.max()) <= 2:
        y_bin = (t.astype(np.int32) - 1).astype(np.int32)
    else:
        y_bin = (t > 0).astype(np.int32)

    joint = y_bin * 65536 + s.astype(np.int32)
    hist = np.bincount(joint, minlength=131072).reshape(2, 65536)
    n = hist[0, ::-1].astype(np.float64)
    p = hist[1, ::-1].astype(np.float64)
    tp = np.cumsum(p)
    fp = np.cumsum(n)
    total_p = float(tp[-1])
    total_n = float(fp[-1])
    if total_p <= 0.0 or total_n <= 0.0:
        raise ValueError("Both positive (ink) and negative (blank) pixels are required to score")

    split = int(np.argmax(tp >= 0.8 * total_p))
    fpr = float(fp[split] / total_n)
    ap = float(np.sum(p * tp / np.maximum(1.0, tp + fp)) / total_p)
    auc = float(1.0 - np.sum((fp - 0.5 * n) * p) / (total_p * total_n))
    return {"ap": ap, "auc": auc, "fpr": fpr}


def recall_counts_at_80(truth_bool: np.ndarray, prob: np.ndarray) -> dict[str, Any]:
    """Raw unrounded TP/FP/tie counts at exact 80% ink recall."""
    t = np.asarray(truth_bool, dtype=bool)
    p = np.asarray(prob, dtype=np.float64)
    if not t.any() or t.all() or not np.isfinite(p).all():
        raise ValueError("Expected both classes and finite probabilities for recall_counts_at_80")
    pos = p[t]
    k = len(pos) - int(np.ceil(0.8 * len(pos)))
    threshold = float(np.partition(pos, k)[k])
    called = p >= threshold
    return {
        "threshold": threshold,
        "tp": int(called[t].sum()),
        "fp": int(called[~t].sum()),
        "ties": int((p == threshold).sum()),
    }


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 * log10(E[ref^2] / E[(approx - ref)^2])."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    e = np.asarray(approx, dtype=np.float64).ravel() - r
    p_sig = float(np.mean(r * r))
    p_err = float(np.mean(e * e))
    if p_err <= 1e-18:
        return 999.0
    return float(10.0 * np.log10(max(p_sig, 1e-18) / p_err))


def compute_logit_sqnr_from_probs(
    ref_prob: np.ndarray,
    approx_logits: np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute logit-space SQNR (dB) from stored FP32 reference probabilities and model logits."""
    pr = np.clip(np.asarray(ref_prob, dtype=np.float64), eps, 1.0 - eps)
    z_ref = np.log(pr / (1.0 - pr))
    z_approx = np.clip(np.asarray(approx_logits, dtype=np.float64), np.log(eps / (1.0 - eps)), -np.log(eps / (1.0 - eps)))
    return compute_sqnr_db(z_ref, z_approx)


def _parse_model_spec(spec: str) -> tuple[str | None, str]:
    """Parse `'preset=path.onnx'`, `'preset'`, or `'path.onnx'` into `(explicit_name, model_arg)`."""
    if "=" in spec:
        left, right = spec.split("=", 1)
        if left.strip() and right.strip():
            return left.strip(), right.strip()
    return None, spec.strip()


def _ref_folder_candidates(name: str) -> list[str]:
    canon = canonical_preset_name(name)
    base = canon if canon is not None else name
    cands = [
        f"{base.replace('-', '_')}_fp32",
        f"{base}_fp32",
        f"{name.replace('-', '_')}_fp32",
        f"{name}_fp32",
    ]
    out: list[str] = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def _find_fp32_reference_dir(
    model_name: str,
    bench_root: Path,
    fp32_dir: Path | None = None,
) -> Path | None:
    roots = [r for r in (fp32_dir, bench_root) if r is not None]
    for root in roots:
        for cand in _ref_folder_candidates(model_name):
            p = root / cand
            if p.is_dir():
                return p
    return None


def _predict_single_chip_logits(
    runner: ONNXInkRunner,
    ct_dhw: np.ndarray,
    *,
    norm: str = "zscore",
) -> np.ndarray:
    """Run exact single-tile inference matching onesheet-bench-pairs, with tiled fallback."""
    x = normalize_stack(ct_dhw, mode=norm)[None, None].astype(np.float32)
    h, w = int(ct_dhw.shape[1]), int(ct_dhw.shape[2])
    exp_d = runner.expected_input_depth
    if exp_d is None or ct_dhw.shape[0] == exp_d:
        try:
            out = runner.predict_logits(x)
            if out.shape[-2:] == (h, w):
                return out[0, 0].astype(np.float32)
        except Exception:
            pass
    _, logits = predict_stack_2d(
        runner,
        ct_dhw,
        tile_size=min(256, max(h, w)),
        stride=min(256, max(h, w)),
        antiflood=False,
        return_logits=True,
        norm=norm,
    )
    return logits.astype(np.float32)


def _equal_scroll_mean(by_scroll: dict[str, list[dict[str, float]]], key: str) -> float:
    return float(np.mean([np.mean([row[key] for row in rows]) for rows in by_scroll.values()]))


def format_bench_summary_markdown(report: dict[str, Any]) -> str:
    """Format a copy-pasteable Markdown precision summary table."""
    sys_info = report.get("system", {})
    lines = [
        f"# vesuvius-lite v{report.get('version', __version__)} Precision Benchmark Summary",
        "",
        (
            f"- **Suite:** `{report.get('bench_root', '')}` "
            f"({report.get('num_cases', 0)} chips across {report.get('num_scrolls', 0)} scrolls)"
        ),
        (
            f"- **Runtime:** `onnxruntime {sys_info.get('onnxruntime_version', '?')}` | "
            f"CPU `{sys_info.get('machine', '?')}` ({sys_info.get('cpu_count', '?')} cores, "
            f"`threads={sys_info.get('threads', '?')}`, `precision={report.get('precision', 'auto')}`) | "
            f"Peak RSS `{report.get('peak_rss_mb', 0):.1f} MB`"
        ),
        "",
        (
            "| Model | Size (MB) | Median ms/tile | Equal-Scroll AUC | Equal-Scroll AP | AP Delta vs FP32 | "
            "Worst-Chip AP Delta | Mean Pearson `r` | Mean SQNR (dB) | Focus FP@80%rec (Delta) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in report.get("models", []):
        auc_s = f"{m['int8_eq_auc']:.5f}"
        ap_s = f"{m['int8_eq_ap']:.5f}"
        d_ap = f"{m['eq_ap_delta']:+.5f}" if m.get("eq_ap_delta") is not None else "n/a"
        w_ap = f"{m['worst_ap_delta']:+.5f}" if m.get("worst_ap_delta") is not None else "n/a"
        r_s = f"{m['mean_prob_r']:.6f}" if m.get("mean_prob_r") is not None else "n/a"
        sq_s = f"{m['mean_sqnr_db']:.2f}" if m.get("mean_sqnr_db") is not None else "n/a"
        if m.get("focus_fp80") is not None:
            if m.get("focus_extra_fp") is not None:
                fp_s = f"{m['focus_fp80']:,} ({m['focus_extra_fp']:+d})"
            else:
                fp_s = f"{m['focus_fp80']:,}"
        else:
            fp_s = "n/a"
        lines.append(
            f"| `{m['name']}` | {m['size_mb']:.2f} | {m['median_ms_per_tile']:.1f} | "
            f"{auc_s} | {ap_s} | {d_ap} | {w_ap} | {r_s} | {sq_s} | {fp_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_precision_benchmark(
    *,
    model_specs: Sequence[str | Path] = DEFAULT_BENCH_MODELS,
    bench_dir: str | Path | None = None,
    fetch_bench: bool = False,
    bench_url: str = DEFAULT_BENCH_URL,
    fp32_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    threads: int = 4,
    warmup: int = 1,
    timing_runs: int = 3,
    verify_sha256: bool = True,
    norm: str = "zscore",
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    precision: str | None = None,
) -> dict[str, Any]:
    """Run the zero-PyTorch `onesheet-bench-pairs` precision benchmark across requested models."""
    if not model_specs:
        raise ValueError("model_specs must contain at least one model preset or ONNX path")

    t_start = time.perf_counter()
    target_bench_dir = Path(bench_dir) if bench_dir is not None else default_bench_dir()
    bench_root = _resolve_bench_data_root(target_bench_dir)
    if bench_root is None:
        if fetch_bench:
            bench_root = fetch_onesheet_bench(target_bench_dir, url=bench_url)
        else:
            raise FileNotFoundError(
                f"Could not locate onesheet-bench-pairs (cases.json + ct/ + labels/) under "
                f"{target_bench_dir}. Pass --fetch-bench to download automatically."
            )

    cases: list[dict[str, Any]] = json.loads((bench_root / "cases.json").read_text(encoding="utf-8"))
    if not cases:
        raise ValueError(f"Empty cases.json in {bench_root}")

    ct_chips: dict[str, np.ndarray] = {}
    label_chips: dict[str, np.ndarray] = {}
    for c in cases:
        sid = str(c["sid"])
        ct_path = bench_root / "ct" / f"{sid}.npy"
        lbl_path = bench_root / "labels" / f"{sid}.npy"
        if verify_sha256:
            if c.get("ct_sha256"):
                actual_ct = sha256_file(ct_path)
                if actual_ct != c["ct_sha256"]:
                    raise ValueError(
                        f"CT SHA-256 mismatch for {sid}: expected {c['ct_sha256']}, got {actual_ct}"
                    )
            if c.get("label_sha256"):
                actual_lbl = sha256_file(lbl_path)
                if actual_lbl != c["label_sha256"]:
                    raise ValueError(
                        f"Label SHA-256 mismatch for {sid}: expected {c['label_sha256']}, got {actual_lbl}"
                    )
        ct_chips[sid] = np.load(ct_path, allow_pickle=False)
        label_chips[sid] = np.load(lbl_path, allow_pickle=False)

    focus_sid = FOCUS_CHIP_SID if FOCUS_CHIP_SID in ct_chips else str(cases[0]["sid"])
    fp32_root = Path(fp32_dir) if fp32_dir is not None else None
    scrolls = sorted({str(c["scroll"]) for c in cases})

    model_results: list[dict[str, Any]] = []
    for raw_spec in model_specs:
        explicit_name, model_arg = _parse_model_spec(str(raw_spec))
        model_path, resolve_meta = resolve_onnx_model(
            model_arg,
            hf_repo=hf_repo,
            cache_dir=cache_dir,
            local_dir=local_dir,
            base_url=base_url,
            precision=precision,
        )
        m_name = explicit_name or str(resolve_meta["name"])
        m_norm = str(resolve_meta.get("recommended_norm", "zscore")) if norm == "auto" else norm
        runner = ONNXInkRunner(model_path, threads=threads)

        # Warmup + latency benchmark on focus chip
        focus_ct = ct_chips[focus_sid]
        for _ in range(max(0, int(warmup))):
            _ = _predict_single_chip_logits(runner, focus_ct, norm=m_norm)
        timings_ms: list[float] = []
        for _ in range(max(1, int(timing_runs))):
            t0 = time.perf_counter()
            _ = _predict_single_chip_logits(runner, focus_ct, norm=m_norm)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        ref_dir = _find_fp32_reference_dir(m_name, bench_root, fp32_root)
        by_scroll_int8: dict[str, list[dict[str, float]]] = {}
        by_scroll_fp32: dict[str, list[dict[str, float]]] = {}
        views: dict[str, dict[str, Any]] = {}
        prob_rs: list[float] = []
        maes: list[float] = []
        sqnrs: list[float] = []
        prob_sqnrs: list[float] = []
        extra_fp_diffs: list[int] = []
        n_ap_drop = 0

        for c in cases:
            sid = str(c["sid"])
            scroll = str(c["scroll"])
            z = _predict_single_chip_logits(runner, ct_chips[sid], norm=m_norm)
            p = sigmoid(z)
            lbl = label_chips[sid]
            keep = lbl > 0
            y = lbl[keep]
            y_ink = (y == 2) if (int(y.min()) >= 1 and int(y.max()) <= 2) else (y > 0)

            m_int8 = score_uint16_map(y, prob_to_uint16(p, keep))
            raw80 = recall_counts_at_80(y_ink, p[keep])
            by_scroll_int8.setdefault(scroll, []).append(m_int8)

            vinfo: dict[str, Any] = {
                "scroll": scroll,
                "ap": round(m_int8["ap"], 5),
                "auc": round(m_int8["auc"], 5),
                "fpr": round(m_int8["fpr"], 5),
                "fp80": raw80["fp"],
                "tp80": raw80["tp"],
                "thr80": round(raw80["threshold"], 6),
            }

            ref_path = (ref_dir / f"{sid}.npy") if ref_dir is not None else None
            if ref_path is not None and ref_path.is_file():
                p_ref = np.load(ref_path, allow_pickle=False).astype(np.float32)
                m_fp32 = score_uint16_map(y, prob_to_uint16(p_ref, keep))
                ref_raw80 = recall_counts_at_80(y_ink, p_ref[keep])
                by_scroll_fp32.setdefault(scroll, []).append(m_fp32)

                d_ap = m_int8["ap"] - m_fp32["ap"]
                if d_ap < 0.0:
                    n_ap_drop += 1
                p_ref_k = p_ref[keep].astype(np.float64)
                p_k = p[keep].astype(np.float64)
                r_p = (
                    float(np.corrcoef(p_ref_k, p_k)[0, 1])
                    if (np.std(p_ref_k) > 1e-12 and np.std(p_k) > 1e-12)
                    else 1.0
                )
                mae = float(np.mean(np.abs(p_k - p_ref_k)))
                sq_logit = compute_logit_sqnr_from_probs(p_ref[keep], z[keep])
                sq_prob = compute_sqnr_db(p_ref[keep], p[keep])
                extra_fp = int(raw80["fp"] - ref_raw80["fp"])

                prob_rs.append(r_p)
                maes.append(mae)
                sqnrs.append(sq_logit)
                prob_sqnrs.append(sq_prob)
                extra_fp_diffs.append(extra_fp)

                vinfo.update(
                    {
                        "fp32_ap": round(m_fp32["ap"], 5),
                        "delta_ap": round(d_ap, 5),
                        "fp32_fpr": round(m_fp32["fpr"], 5),
                        "prob_r": round(r_p, 6),
                        "mae": round(mae, 6),
                        "sqnr_db": round(sq_logit, 2),
                        "prob_sqnr_db": round(sq_prob, 2),
                        "fp32_fp80": ref_raw80["fp"],
                        "extra_fp80": extra_fp,
                    }
                )
            views[sid] = vinfo

        int8_eq_ap = _equal_scroll_mean(by_scroll_int8, "ap")
        int8_eq_auc = _equal_scroll_mean(by_scroll_int8, "auc")
        int8_eq_fpr = _equal_scroll_mean(by_scroll_int8, "fpr")

        has_ref = len(by_scroll_fp32) == len(by_scroll_int8) and bool(prob_rs)
        fp32_eq_ap = _equal_scroll_mean(by_scroll_fp32, "ap") if has_ref else None
        fp32_eq_fpr = _equal_scroll_mean(by_scroll_fp32, "fpr") if has_ref else None
        worst_sid = (
            min((s for s in views if "delta_ap" in views[s]), key=lambda s: views[s]["delta_ap"])
            if has_ref
            else None
        )
        focus_v = views[focus_sid]

        model_results.append(
            {
                "name": m_name,
                "path": str(model_path),
                "source": resolve_meta["source"],
                "precision_requested": resolve_meta.get("precision_requested"),
                "precision_resolved": resolve_meta.get("precision_resolved"),
                "precision_fallback": bool(resolve_meta.get("precision_fallback", False)),
                "norm": m_norm,
                "sha256": sha256_file(model_path),
                "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
                "median_ms_per_tile": round(float(np.median(timings_ms)), 1),
                "has_fp32_reference": has_ref,
                "fp32_eq_ap": round(fp32_eq_ap, 5) if fp32_eq_ap is not None else None,
                "int8_eq_ap": round(int8_eq_ap, 5),
                "int8_eq_auc": round(int8_eq_auc, 5),
                "int8_eq_fpr": round(int8_eq_fpr, 5),
                "eq_ap_delta": round(int8_eq_ap - fp32_eq_ap, 5) if fp32_eq_ap is not None else None,
                "eq_fpr_delta_pp": (
                    round((int8_eq_fpr - fp32_eq_fpr) * 100.0, 3) if fp32_eq_fpr is not None else None
                ),
                "worst_sid": worst_sid,
                "worst_ap_delta": views[worst_sid]["delta_ap"] if worst_sid is not None else None,
                "n_ap_drop": n_ap_drop if has_ref else None,
                "mean_prob_r": round(float(np.mean(prob_rs)), 6) if prob_rs else None,
                "mean_mae": round(float(np.mean(maes)), 6) if maes else None,
                "mean_sqnr_db": round(float(np.mean(sqnrs)), 2) if sqnrs else None,
                "mean_prob_sqnr_db": round(float(np.mean(prob_sqnrs)), 2) if prob_sqnrs else None,
                "focus_sid": focus_sid,
                "focus_fp80": focus_v["fp80"],
                "focus_fp32_fp80": focus_v.get("fp32_fp80"),
                "focus_extra_fp": focus_v.get("extra_fp80"),
                "total_extra_fp80": int(sum(extra_fp_diffs)) if extra_fp_diffs else None,
                "views": views,
            }
        )
        del runner
        gc.collect()

    import onnxruntime as ort

    elapsed_s = round(time.perf_counter() - t_start, 3)
    peak_rss = round(_peak_rss_mb(), 2)
    with_ref = [m for m in model_results if m["has_fp32_reference"]]
    aggregate: dict[str, Any] = {
        "models_evaluated": len(model_results),
        "pairs_evaluated": len(model_results) * len(cases),
        "mean_prob_r": (
            round(float(np.mean([m["mean_prob_r"] for m in with_ref])), 6) if with_ref else None
        ),
        "mean_eq_ap_delta": (
            round(float(np.mean([m["eq_ap_delta"] for m in with_ref])), 5) if with_ref else None
        ),
        "mean_sqnr_db": (
            round(float(np.mean([m["mean_sqnr_db"] for m in with_ref])), 2) if with_ref else None
        ),
    }

    report: dict[str, Any] = {
        "command": "bench",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bench_root": str(bench_root),
        "num_cases": len(cases),
        "num_scrolls": len(scrolls),
        "scrolls": scrolls,
        "focus_sid": focus_sid,
        "precision": precision or "auto",
        "norm": norm,
        "sha256_verified": bool(verify_sha256),
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "threads": int(threads),
            "numpy_version": np.__version__,
            "onnxruntime_version": ort.__version__,
        },
        "aggregate": aggregate,
        "models": model_results,
        "elapsed_s": elapsed_s,
        "peak_rss_mb": peak_rss,
        "outputs": {},
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        report_path = out_root / "bench_report.json"
        summary_path = out_root / "bench_summary.md"
        report["outputs"]["bench_report"] = str(report_path)
        report["outputs"]["bench_summary"] = str(summary_path)
        summary_md = format_bench_summary_markdown(report)
        summary_path.write_text(summary_md, encoding="utf-8")
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
