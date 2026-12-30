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


def test_cli_export_rectina_presets_and_out_dir(
    tiny_model: Local3DStem2DUNet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import functools
    import http.server
    import threading
    from unittest.mock import patch

    import torch

    ckpt_dir = tmp_path / "upstream" / "m6"
    ckpt_dir.mkdir(parents=True)
    ckpt_p = ckpt_dir / "ckpt_020000.pth"
    torch.save({"model": tiny_model.state_dict()}, ckpt_p)

    # 1. Local checkpoint + --preset rectina-m5 + --out-dir
    out_dir_m5 = tmp_path / "exports_m5"
    with patch("vesuvius_lite.model.load_public_reader", return_value=tiny_model):
        rc = main(
            [
                "--json",
                "export",
                "--preset",
                "rectina-m5",
                "--checkpoint",
                str(ckpt_p),
                "--out-dir",
                str(out_dir_m5),
                "--input-depth",
                "5",
                "--tile-size",
                "32",
            ]
        )
    assert rc == 0
    out_m5 = json.loads(capsys.readouterr().out)
    assert out_m5["preset"] == "rectina-m5"
    assert out_m5["upstream_repo"] == "evilaliv3/rectina"
    assert out_m5["hub_hosted"] is True
    assert out_m5["dynamic_spatial"] is True
    assert (out_dir_m5 / "rectina-m5-fp32.onnx").is_file()
    assert (out_dir_m5 / "rectina-m5-int8.onnx").is_file()

    # 2. --preset rectina-m6 + --fetch-upstream against local HTTP server
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(_QuietHandler, directory=str(tmp_path / "upstream"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    out_dir_m6 = tmp_path / "exports_m6"
    try:
        with patch("vesuvius_lite.model.load_public_reader", return_value=tiny_model):
            rc6 = main(
                [
                    "--json",
                    "export",
                    "--preset",
                    "rectina-m6",
                    "--fetch-upstream",
                    "--upstream-base-url",
                    f"http://127.0.0.1:{port}",
                    "--cache-dir",
                    str(tmp_path / "ckpt_cache"),
                    "--out-dir",
                    str(out_dir_m6),
                    "--input-depth",
                    "5",
                    "--tile-size",
                    "32",
                ]
            )
    finally:
        server.shutdown()
        server.server_close()

    assert rc6 == 0
    out_m6 = json.loads(capsys.readouterr().out)
    assert out_m6["preset"] == "rectina-m6"
    assert out_m6["hub_hosted"] is True
    assert out_m6["dynamic_spatial"] is True
    assert out_m6["upstream_fetch"]["source"] == "download"
    assert (out_dir_m6 / "rectina-m6-int8.onnx").is_file()


def test_cli_run_and_ensemble_auto_norm_and_auto_stride(
    tiny_model: Local3DStem2DUNet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    local_dir = tmp_path / "exports"
    local_dir.mkdir()
    export_onnx_fp32(
        tiny_model,
        local_dir / "rectina-m6-int8.onnx",
        input_depth=5,
        tile_size=16,
        dynamic_spatial=True,
    )
    stack = np.random.default_rng(13).integers(30, 220, size=(5, 32, 32), dtype=np.uint8)
    in_p = tmp_path / "slab.npy"
    np.save(in_p, stack)

    out_p = tmp_path / "pred_m6.npy"
    rc = main(
        [
            "--json",
            "run",
            "--model",
            "rectina-m6",
            "--local-dir",
            str(local_dir),
            "--input",
            str(in_p),
            "--out",
            str(out_p),
            "--tile-size",
            "16",
            "--precision",
            "int8",
            "--norm",
            "auto",
            "--threads",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["norm"] == "robust_mad"
    assert payload["tile_size"] == 16
    assert payload["stride"] == 12
    assert np.load(out_p).shape == (32, 32)

    ens_dir = tmp_path / "ens_auto"
    rc_e = main(
        [
            "--json",
            "ensemble",
            "--models",
            "rectina-m6",
            "--local-dir",
            str(local_dir),
            "--input",
            str(in_p),
            "--out-dir",
            str(ens_dir),
            "--tile-size",
            "32",
            "--precision",
            "int8",
            "--norm",
            "auto",
            "--threads",
            "2",
        ]
    )
    assert rc_e == 0
    epayload = json.loads(capsys.readouterr().out)
    assert epayload["norm"] == "auto"
    assert epayload["models"][0]["norm"] == "robust_mad"


def test_cli_export_fp32_only_and_run_precision_flag(
    tiny_model: Local3DStem2DUNet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from unittest.mock import patch

    import torch

    ckpt_p = tmp_path / "m6.pth"
    torch.save({"model": tiny_model.state_dict()}, ckpt_p)
    out_dir = tmp_path / "fp32_exports"

    with patch("vesuvius_lite.model.load_public_reader", return_value=tiny_model):
        rc = main(
            [
                "--json",
                "export",
                "--preset",
                "rectina-m6",
                "--checkpoint",
                str(ckpt_p),
                "--out-dir",
                str(out_dir),
                "--fp32-only",
                "--input-depth",
                "5",
                "--tile-size",
                "16",
            ]
        )
    assert rc == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert (out_dir / "rectina-m6-fp32.onnx").is_file()
    assert not (out_dir / "rectina-m6-int8.onnx").exists()
    assert "out_int8" not in exp_out

    stack = np.random.default_rng(7).integers(20, 230, size=(5, 16, 16), dtype=np.uint8)
    in_p = tmp_path / "slab.npy"
    out_p = tmp_path / "pred_fp32.npy"
    np.save(in_p, stack)

    rc_run = main(
        [
            "--json",
            "run",
            "--model",
            "rectina-m6",
            "--precision",
            "fp32",
            "--local-dir",
            str(out_dir),
            "--input",
            str(in_p),
            "--out",
            str(out_p),
            "--tile-size",
            "16",
            "--norm",
            "auto",
            "--threads",
            "2",
        ]
    )
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["precision"] == "fp32"
    assert run_out["model_hub"]["precision_resolved"] == "fp32"
    assert run_out["norm"] == "robust_mad"
    assert out_p.is_file()
