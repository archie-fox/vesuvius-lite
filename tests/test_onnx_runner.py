"""Tests for vesuvius_lite.onnx_runner (ONNX export, INT8 QDQ, tiling, BF16 guard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius_lite.model import Local3DStem2DUNet
from vesuvius_lite.onnx_runner import (
    ONNXInkRunner,
    PyTorchInkRunner,
    export_onnx_fp32,
    load_stack_array,
    quantize_onnx_int8_qdq,
    tiled_predict_2d,
)


def test_onnx_fp32_export_and_parity(tiny_model: Local3DStem2DUNet, tmp_path: Path) -> None:
    fp32_path = export_onnx_fp32(
        tiny_model,
        tmp_path / "tiny_fp32.onnx",
        input_depth=5,
        tile_size=32,
        opset_version=18,
    )
    assert fp32_path.exists()

    rng = np.random.default_rng(12)
    x = rng.standard_normal((1, 1, 5, 32, 32)).astype(np.float32)

    pt_runner = PyTorchInkRunner(tiny_model, device="cpu", threads=2)
    ort_runner = ONNXInkRunner(fp32_path, threads=2)

    pt_logits = pt_runner.predict_logits(x)
    ort_logits = ort_runner.predict_logits(x)
    assert ort_logits.shape == (1, 1, 32, 32)
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-4, rtol=1e-4)


def test_onnx_static_int8_qdq_quantization(tiny_model: Local3DStem2DUNet, tmp_path: Path) -> None:
    fp32_path = export_onnx_fp32(
        tiny_model, tmp_path / "tiny_fp32.onnx", input_depth=5, tile_size=32
    )
    rng = np.random.default_rng(21)
    calib = [rng.standard_normal((1, 1, 5, 32, 32)).astype(np.float32) for _ in range(3)]

    int8_path = tmp_path / "tiny_int8_qdq.onnx"
    qinfo = quantize_onnx_int8_qdq(fp32_path, int8_path, calib, exclude_stem_and_head=True)
    assert int8_path.exists()
    assert qinfo["calibration_tiles"] == 3
    assert int(qinfo["excluded_nodes"]) > 0

    ort_int8 = ONNXInkRunner(int8_path, threads=2)
    out_probs = ort_int8.predict_probs(calib[0])
    assert out_probs.shape == (1, 1, 32, 32)
    assert np.all((out_probs >= 0.0) & (out_probs <= 1.0))


def test_pytorch_cpu_bfloat16_guard_warns_and_refuses(tiny_model: Local3DStem2DUNet) -> None:
    with pytest.warns(RuntimeWarning, match="144x"):
        with pytest.raises(ValueError, match="Refusing bfloat16 on CPU"):
            PyTorchInkRunner(tiny_model, device="cpu", threads=2, dtype="bfloat16")


def test_tiled_predict_2d_exact_blending_and_non_multiple_shape() -> None:
    # Constant predictor should reproduce exact constant across arbitrary HxW
    stack = np.random.default_rng(5).integers(0, 255, size=(5, 50, 70), dtype=np.uint8)

    def const_pred(x_b1dhw: np.ndarray) -> np.ndarray:
        b, _, _, h, w = x_b1dhw.shape
        return np.full((b, 1, h, w), 0.73, dtype=np.float32)

    out = tiled_predict_2d(const_pred, stack, tile_size=32, stride=24, input_depth=5)
    assert out.shape == (50, 70)
    np.testing.assert_allclose(out, 0.73, atol=1e-5)


def test_load_stack_array_npy_and_npz(tmp_path: Path) -> None:
    arr = np.zeros((17, 16, 16), dtype=np.uint8)
    npy_p = tmp_path / "s.npy"
    npz_p = tmp_path / "s.npz"
    np.save(npy_p, arr)
    np.savez(npz_p, stack_21=np.zeros((21, 16, 16), dtype=np.uint8))

    assert load_stack_array(npy_p).shape == (17, 16, 16)
    assert load_stack_array(npz_p).shape == (17, 16, 16)
