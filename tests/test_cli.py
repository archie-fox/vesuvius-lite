"""Tests for vesuvius_lite.cli (audit, lora inspect, infer with ONNX)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lite.cli import main
from vesuvius_lite.model import Local3DStem2DUNet
from vesuvius_lite.onnx_runner import export_onnx_fp32


def test_cli_audit_subcommands_json_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fwd = np.full((64, 64), 0.02, dtype=np.float32)
    fwd[10:50, 20:26] = 0.85
    rev = np.full((64, 64), 0.02, dtype=np.float32)
    fp, rp = tmp_path / "f.npy", tmp_path / "r.npy"
    np.save(fp, fwd)
    np.save(rp, rev)

    rc = main(["--json", "audit", "chiral-check", "--fwd", str(fp), "--rev", str(rp)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True

    # Blank check failure returns exit code 1
    bad_blank = np.full((32, 32), 0.5, dtype=np.float32)
    bp = tmp_path / "bad.npy"
    np.save(bp, bad_blank)
    rc_fail = main(["--json", "audit", "blank-fp-check", "--pred", str(bp)])
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["passed"] is False
    assert out_fail["fp_rate"] == 1.0


def test_cli_lora_inspect(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--json", "lora", "inspect", "--scope", "decoder_and_late_enc", "--rank", "8"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["wrapped_conv2d"] == 41
    assert 0.9e6 < out["trainable_params"] < 1.1e6


def test_cli_infer_onnx_with_reversed_chiral_output(
    tiny_model: Local3DStem2DUNet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=32)
    stack = np.random.default_rng(9).integers(0, 255, size=(5, 40, 40), dtype=np.uint8)
    in_p = tmp_path / "stack.npy"
    out_fwd = tmp_path / "fwd.npy"
    out_rev = tmp_path / "rev.npy"
    np.save(in_p, stack)

    rc = main(
        [
            "--json",
            "infer",
            "--model",
            str(onnx_p),
            "--input",
            str(in_p),
            "--out",
            str(out_fwd),
            "--out-rev",
            str(out_rev),
            "--threads",
            "2",
            "--tile-size",
            "32",
            "--stride",
            "24",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["backend"] == "onnx"
    assert out_fwd.exists() and out_rev.exists()
    assert np.load(out_fwd).shape == (40, 40)
    assert np.load(out_rev).shape == (40, 40)


def test_cli_export_parser_accepts_quant_scope_and_dynconv_flags() -> None:
    from vesuvius_lite.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "export",
            "--checkpoint",
            "m.pth",
            "--out-fp32",
            "m.onnx",
            "--out-int8",
            "m_int8.onnx",
            "--avx2-safe",
            "--quant-scope",
            "encoder",
        ]
    )
    assert args.quant_scope == "encoder"
    assert args.quant_method == "dynconv"
    assert args.avx2_safe is True

    args_qdq = parser.parse_args(
        [
            "export",
            "--checkpoint",
            "m.pth",
            "--out-fp32",
            "m.onnx",
            "--out-int8",
            "m_qdq.onnx",
            "--quant-method",
            "static-qdq",
            "--synthetic-calib",
        ]
    )
    assert args_qdq.quant_method == "static-qdq"
    assert args_qdq.synthetic_calib is True

    args_default = parser.parse_args(
        ["export", "--checkpoint", "m.pth", "--out-fp32", "m.onnx"]
    )
    assert args_default.quant_scope == "auto"
    assert args_default.quant_method == "dynconv"
    assert args_default.avx2_safe is False


def test_cli_export_dynconv_zero_calib_end_to_end(
    tiny_model: Local3DStem2DUNet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch

    ckpt_p = tmp_path / "tiny.pth"
    torch.save({"model": tiny_model.state_dict()}, ckpt_p)
    fp32_p = tmp_path / "tiny_fp32.onnx"
    int8_p = tmp_path / "tiny_int8.onnx"

    # Patch load_public_reader to return tiny_model since tiny_model has smaller channels
    from unittest.mock import patch

    with patch("vesuvius_lite.model.load_public_reader", return_value=tiny_model):
        rc = main(
            [
                "--json",
                "export",
                "--checkpoint",
                str(ckpt_p),
                "--out-fp32",
                str(fp32_p),
                "--out-int8",
                str(int8_p),
                "--input-depth",
                "5",
                "--tile-size",
                "32",
                "--avx2-safe",
            ]
        )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["quant_method"] == "dynconv"
    assert out["avx2_safe"] is True
    assert out["calibration_tiles"] == 0
    assert out["quantized_convs"] > 0
    assert int8_p.is_file()
