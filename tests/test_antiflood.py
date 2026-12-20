"""Unit tests for monotonic AF_Q75 antiflood logit excess centering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from vesuvius_lite.cli import main
from vesuvius_lite.onnx_runner import apply_antiflood_q75, export_onnx_fp32, sigmoid


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank sum (pure numpy/scipy)."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = s[y]
    neg = s[~y]
    assert pos.size > 0 and neg.size > 0
    # Pairwise comparison for small synthetic arrays
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :])
    return float(np.mean(cmp))


def test_antiflood_q75_strict_monotonicity_zero_roc_loss() -> None:
    rng = np.random.default_rng(42)
    y_true = np.zeros((32, 32), dtype=bool)
    y_true[8:16, 8:24] = True
    # High-bias logits (+4.0 shift) where AF_Q75 actively shifts the map down
    logits = rng.normal(loc=3.5, scale=0.8, size=(32, 32)).astype(np.float32)
    logits[y_true] += 1.4

    centered = apply_antiflood_q75(logits, threshold=-2.0)
    assert float(np.percentile(centered, 75.0)) <= -2.0 + 1e-4

    # Strict monotonicity: identical ROC-AUC (0.0000 loss) and Spearman rho == 1.0
    auc_raw = _roc_auc(y_true, logits)
    auc_af = _roc_auc(y_true, centered)
    assert abs(auc_raw - auc_af) == 0.0
    assert float(spearmanr(logits.ravel(), centered.ravel()).statistic) > 0.999999


def test_antiflood_q75_slashes_ood_blank_sheet_flooding() -> None:
    rng = np.random.default_rng(123)
    # High-bias OOD blank sheet: raw logits centered at +2.5 -> ~99% flooded (> 0.5)
    blank_logits = rng.normal(loc=2.5, scale=0.6, size=(64, 64)).astype(np.float32)
    raw_flood_rate = float(np.mean(sigmoid(blank_logits) >= 0.5))
    assert raw_flood_rate > 0.95

    af_logits = apply_antiflood_q75(blank_logits, threshold=-2.0)
    af_flood_rate = float(np.mean(sigmoid(af_logits) >= 0.5))
    assert af_flood_rate < 0.01
    assert raw_flood_rate / max(af_flood_rate, 1e-6) > 20.0

    # Clean well-calibrated negative-bias sheet is untouched
    clean_logits = rng.normal(loc=-4.0, scale=0.5, size=(32, 32)).astype(np.float32)
    assert np.array_equal(apply_antiflood_q75(clean_logits, threshold=-2.0), clean_logits)


def test_cli_infer_antiflood_flag(tiny_model, tmp_path: Path, capsys) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)
    stack = np.random.default_rng(0).standard_normal((5, 16, 16)).astype(np.float32)
    in_p = tmp_path / "stack.npy"
    np.save(in_p, stack)

    out_raw = tmp_path / "raw.npy"
    out_af = tmp_path / "af.npy"
    assert (
        main(
            [
                "--json",
                "infer",
                "--model",
                str(onnx_p),
                "--input",
                str(in_p),
                "--out",
                str(out_raw),
                "--tile-size",
                "16",
                "--stride",
                "16",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        main(
            [
                "--json",
                "infer",
                "--model",
                str(onnx_p),
                "--input",
                str(in_p),
                "--out",
                str(out_af),
                "--tile-size",
                "16",
                "--stride",
                "16",
                "--antiflood",
                "--antiflood-thr",
                "-2.0",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["antiflood"] is True
    assert payload["antiflood_threshold"] == -2.0
    af_prob = np.load(out_af)
    # After AF_Q75(thr=-2.0), q75(prob) <= sigmoid(-2.0) ~ 0.1192
    assert float(np.percentile(af_prob, 75.0)) <= float(sigmoid(np.array(-2.0))) + 1e-3
