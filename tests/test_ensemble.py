"""Unit tests for zero-PyTorch multi-model ONNX ensemble and auto chiral mosaic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from vesuvius_lite.cli import main
from vesuvius_lite.ensemble import compute_stroke_sharpness, evaluate_polarity
from vesuvius_lite.onnx_runner import export_onnx_fp32


def test_polarity_classification_and_stroke_sharpness() -> None:
    # Sharp horizontal stroke on forward, near-zero on reverse
    fwd = np.full((64, 64), 0.02, dtype=np.float32)
    fwd[28:32, 10:54] = 0.92
    rev = np.full((64, 64), 0.03, dtype=np.float32)

    assert compute_stroke_sharpness(fwd) > compute_stroke_sharpness(rev) * 5.0

    pol_fwd = evaluate_polarity(fwd, rev)
    assert pol_fwd["verdict"] == "forward_reading_side"
    assert pol_fwd["reading_side"] == "forward"
    assert pol_fwd["chiral_passed"] is True

    pol_rev = evaluate_polarity(rev, fwd)
    assert pol_rev["verdict"] == "reverse_reading_side"
    assert pol_rev["reading_side"] == "reverse"
    assert pol_rev["chiral_passed"] is True

    pol_sym = evaluate_polarity(fwd, fwd)
    assert pol_sym["verdict"] == "ambiguous_symmetric"
    assert pol_sym["chiral_passed"] is False

    blank = np.full((64, 64), 0.01, dtype=np.float32)
    pol_blank = evaluate_polarity(blank, blank)
    assert pol_blank["verdict"] == "blank_or_low_signal"
    assert pol_blank["chiral_passed"] is False


def test_cli_ensemble_with_auto_polarity_and_mosaic(tiny_model, tmp_path: Path, capsys) -> None:
    m1 = export_onnx_fp32(tiny_model, tmp_path / "model_a.onnx", input_depth=5, tile_size=16)
    m2 = export_onnx_fp32(tiny_model, tmp_path / "model_b.onnx", input_depth=5, tile_size=16)

    stack = np.random.default_rng(11).standard_normal((5, 24, 24)).astype(np.float32)
    in_p = tmp_path / "stack.npy"
    np.save(in_p, stack)

    out_dir = tmp_path / "ens_out"
    rc = main(
        [
            "--json",
            "ensemble",
            "--models",
            f"{m1},{m2}",
            "--input",
            str(in_p),
            "--out-dir",
            str(out_dir),
            "--auto-polarity",
            "--antiflood",
            "--tile-size",
            "16",
            "--stride",
            "12",
            "--threads",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "ensemble"
    assert payload["auto_polarity"] is True
    assert payload["antiflood"] is True
    assert len(payload["models"]) == 2
    assert all(len(m["sha256"]) == 64 for m in payload["models"])
    assert payload["polarity"] is not None
    assert payload["peak_rss_mb"] > 0

    mosaic_p = Path(payload["outputs"]["comparison_mosaic"])
    assert mosaic_p.is_file()
    with Image.open(mosaic_p) as img:
        assert img.mode == "RGB"
        assert img.size[0] > 32 and img.size[1] > 32

    record_p = Path(payload["outputs"]["run_record"])
    assert record_p.is_file()
    rec = json.loads(record_p.read_text(encoding="utf-8"))
    assert rec["command"] == "ensemble"
    assert Path(payload["outputs"]["ensemble_prob"]).is_file()
    assert Path(payload["outputs"]["ensemble_fwd_prob"]).is_file()
    assert Path(payload["outputs"]["ensemble_rev_prob"]).is_file()
