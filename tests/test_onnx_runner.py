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
    inspect_decoder_weight_max,
    load_stack_array,
    quantize_onnx_int8_qdq,
    select_nodes_to_exclude,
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


def test_quantize_excludes_ink_head_and_conv_transpose_in_graph(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    import onnx

    fp32_path = export_onnx_fp32(
        tiny_model, tmp_path / "tiny_fp32.onnx", input_depth=5, tile_size=32
    )
    fp32_model = onnx.load(str(fp32_path))
    excl, meta = select_nodes_to_exclude(fp32_model, quant_scope="all")
    assert any("/ink/" in name for name in excl), f"ink head missing from {excl}"
    assert any("transpconvs" in name for name in excl), f"ConvTranspose missing from {excl}"
    assert meta["quant_scope_resolved"] == "all"

    rng = np.random.default_rng(31)
    calib = [rng.standard_normal((1, 1, 5, 32, 32)).astype(np.float32) for _ in range(2)]
    int8_path = tmp_path / "tiny_all_int8.onnx"
    qinfo = quantize_onnx_int8_qdq(fp32_path, int8_path, calib, quant_scope="all")
    assert qinfo["quant_scope_resolved"] == "all"

    q_model = onnx.load(str(int8_path))
    ink_nodes = [n for n in q_model.graph.node if "/ink/" in n.name and n.op_type == "Conv"]
    assert len(ink_nodes) == 1
    ink_conv = ink_nodes[0]
    # Weight, bias, and output of /network/ink/Conv must stay FP32 (not QDQ-wrapped)
    assert "DequantizeLinear" not in ink_conv.input[1]
    assert "DequantizeLinear" not in ink_conv.input[2]
    assert list(ink_conv.output) == ["ink_logits"]
    # ConvTranspose weights must stay FP32
    ct_nodes = [n for n in q_model.graph.node if n.op_type == "ConvTranspose"]
    assert len(ct_nodes) > 0
    for ct in ct_nodes:
        assert "DequantizeLinear" not in ct.input[1]


def test_auto_decoder_fp32_guard_triggers_on_high_range_decoder(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    import copy
    import onnx

    rng = np.random.default_rng(42)
    calib = [rng.standard_normal((1, 1, 5, 32, 32)).astype(np.float32) for _ in range(2)]

    # 1. Benign decoder weights -> auto resolves to "all"
    benign = copy.deepcopy(tiny_model)
    with torch.no_grad():
        for name, p in benign.named_parameters():
            if "shared_decoder" in name and p.ndim == 4:
                p.clamp_(-0.05, 0.05)
    fp32_benign = export_onnx_fp32(benign, tmp_path / "benign.onnx", input_depth=5, tile_size=32)
    q_benign = quantize_onnx_int8_qdq(
        fp32_benign, tmp_path / "benign_int8.onnx", calib, quant_scope="auto"
    )
    assert q_benign["quant_scope_resolved"] == "all"
    assert q_benign["auto_decoder_fp32_triggered"] is False
    assert q_benign["decoder_max_abs_weight"] <= 0.051

    # 2. Reader-V4-like decoder weights (max |w| > 0.5) -> auto resolves to "encoder"
    extreme = copy.deepcopy(tiny_model)
    with torch.no_grad():
        extreme.network.shared_decoder.stages[0].convs[0].conv.weight.fill_(1.25)
    fp32_ext = export_onnx_fp32(extreme, tmp_path / "extreme.onnx", input_depth=5, tile_size=32)
    assert inspect_decoder_weight_max(onnx.load(str(fp32_ext))) >= 1.24

    int8_ext = tmp_path / "extreme_int8.onnx"
    q_ext = quantize_onnx_int8_qdq(fp32_ext, int8_ext, calib, quant_scope="auto")
    assert q_ext["quant_scope_resolved"] == "encoder"
    assert q_ext["auto_decoder_fp32_triggered"] is True
    assert q_ext["excluded_nodes"] > q_benign["excluded_nodes"]

    # Verify ZERO QDQ nodes inside shared_decoder or ink head, while shared_encoder IS quantized
    qm = onnx.load(str(int8_ext))
    dec_qdq = [
        n.name
        for n in qm.graph.node
        if n.op_type in ("QuantizeLinear", "DequantizeLinear")
        and any(k in n.name for k in ("shared_decoder", "transpconvs", "/ink/", "task_heads"))
    ]
    enc_qdq = [
        n.name
        for n in qm.graph.node
        if n.op_type in ("QuantizeLinear", "DequantizeLinear") and "shared_encoder" in n.name
    ]
    assert dec_qdq == [], f"Unexpected QDQ nodes in FP32 decoder/head: {dec_qdq}"
    assert len(enc_qdq) > 0, "Expected shared_encoder to remain INT8 quantized"

    # Invalid scope raises ValueError
    with pytest.raises(ValueError, match="Unsupported quant_scope"):
        quantize_onnx_int8_qdq(fp32_ext, tmp_path / "bad.onnx", calib, quant_scope="invalid")
