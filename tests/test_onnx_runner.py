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
    normalize_stack,
    normalize_stack_robust_mad,
    quantize_onnx_int8_dynconv,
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


def test_onnx_dynconv_int8_zero_calib_fp32_instancenorm_and_avx2_safe(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    import onnx
    from onnx import numpy_helper

    fp32_path = export_onnx_fp32(
        tiny_model, tmp_path / "tiny_fp32.onnx", input_depth=5, tile_size=32
    )
    rng = np.random.default_rng(77)
    x = rng.standard_normal((1, 1, 5, 32, 32)).astype(np.float32)

    # 1. Default 8-bit DynConv: zero calibration, exact FP32 into InstanceNorm2d
    dyn8_path = tmp_path / "tiny_dyn8.onnx"
    q8 = quantize_onnx_int8_dynconv(fp32_path, dyn8_path, quant_scope="all", avx2_safe=False)
    assert dyn8_path.is_file()
    assert q8["quant_method"] == "dynconv"
    assert q8["avx2_safe"] is False
    assert q8["weight_bits"] == 8
    assert q8["calibration_tiles"] == 0
    assert q8["quantized_convs"] > 0

    m8 = onnx.load(str(dyn8_path))
    op_types = {n.op_type for n in m8.graph.node}
    assert "DynamicQuantizeLinear" in op_types
    assert "ConvInteger" in op_types
    assert "QuantizeLinear" not in op_types
    assert "DequantizeLinear" not in op_types

    # Producer of every InstanceNormalization input must stay FP32 (never QDQ)
    prod = {out: n for n in m8.graph.node for out in n.output}
    in_nodes = [n for n in m8.graph.node if n.op_type == "InstanceNormalization"]
    assert len(in_nodes) > 0
    for inn in in_nodes:
        pnode = prod.get(inn.input[0])
        assert pnode is not None and pnode.op_type not in ("QuantizeLinear", "DequantizeLinear")

    # 3D stem, ConvTranspose, and final /ink/ head stay FP32
    ink_convs = [n for n in m8.graph.node if "/ink/" in n.name and n.op_type == "Conv"]
    assert len(ink_convs) == 1
    assert list(ink_convs[0].output) == ["ink_logits"]
    assert any(n.op_type == "ConvTranspose" for n in m8.graph.node)

    # Numerically finite and well-correlated with FP32
    ref_logits = ONNXInkRunner(fp32_path, threads=2).predict_logits(x)
    dyn8_logits = ONNXInkRunner(dyn8_path, threads=2).predict_logits(x)
    assert dyn8_logits.shape == ref_logits.shape
    assert np.all(np.isfinite(dyn8_logits))
    corr = float(np.corrcoef(ref_logits.ravel(), dyn8_logits.ravel())[0, 1])
    assert corr > 0.95

    # 2. AVX2-safe 7-bit weights strictly bounded in [-63, 63]
    dyn7_path = tmp_path / "tiny_dyn7.onnx"
    q7 = quantize_onnx_int8_dynconv(fp32_path, dyn7_path, quant_scope="all", avx2_safe=True)
    assert q7["avx2_safe"] is True
    assert q7["weight_bits"] == 7
    m7 = onnx.load(str(dyn7_path))
    i8_weights = [
        numpy_helper.to_array(t)
        for t in m7.graph.initializer
        if t.name.endswith("_i8")
    ]
    assert len(i8_weights) == q7["quantized_convs"]
    assert max(int(np.max(np.abs(w))) for w in i8_weights) <= 63
    dyn7_logits = ONNXInkRunner(dyn7_path, threads=2).predict_logits(x)
    assert np.all(np.isfinite(dyn7_logits))


def test_dynconv_auto_decoder_fp32_guard(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    import copy

    import onnx

    benign = copy.deepcopy(tiny_model)
    with torch.no_grad():
        for name, p in benign.named_parameters():
            if "shared_decoder" in name and p.ndim == 4:
                p.clamp_(-0.05, 0.05)
    fp32_benign = export_onnx_fp32(benign, tmp_path / "b_fp32.onnx", input_depth=5, tile_size=32)
    q_b = quantize_onnx_int8_dynconv(fp32_benign, tmp_path / "b_dyn.onnx", quant_scope="auto")
    assert q_b["quant_scope_resolved"] == "all"
    assert q_b["auto_decoder_fp32_triggered"] is False

    extreme = copy.deepcopy(tiny_model)
    with torch.no_grad():
        extreme.network.shared_decoder.stages[0].convs[0].conv.weight.fill_(1.25)
    fp32_ext = export_onnx_fp32(extreme, tmp_path / "e_fp32.onnx", input_depth=5, tile_size=32)
    out_ext = tmp_path / "e_dyn.onnx"
    q_e = quantize_onnx_int8_dynconv(fp32_ext, out_ext, quant_scope="auto")
    assert q_e["quant_scope_resolved"] == "encoder"
    assert q_e["auto_decoder_fp32_triggered"] is True
    assert q_e["quantized_convs"] < q_b["quantized_convs"]

    qm = onnx.load(str(out_ext))
    dec_ci = [n.name for n in qm.graph.node if n.op_type == "ConvInteger" and "shared_decoder" in n.name]
    enc_ci = [n.name for n in qm.graph.node if n.op_type == "ConvInteger" and "shared_encoder" in n.name]
    assert dec_ci == []
    assert len(enc_ci) > 0


def test_normalize_stack_robust_mad_and_dynamic_spatial_dynconv(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    rng = np.random.default_rng(19)
    raw = rng.integers(80, 180, size=(5, 32, 32), dtype=np.uint8)
    raw[0, 0, 0] = 255
    raw[0, 0, 1] = 0
    rmad = normalize_stack_robust_mad(raw)
    assert rmad.dtype == np.float32
    assert np.all(np.isfinite(rmad))
    assert abs(float(np.median(rmad))) < 1e-4

    # Scaling invariance between uint8 and uint16 * 256 (65280)
    raw_u16 = raw.astype(np.uint16) * np.uint16(256)
    np.testing.assert_allclose(normalize_stack_robust_mad(raw_u16), rmad, atol=1e-5)

    # Constant stack stays finite and zero
    zeros = np.zeros((5, 16, 16), dtype=np.uint8)
    assert np.all(normalize_stack_robust_mad(zeros) == 0.0)
    np.testing.assert_allclose(normalize_stack(raw, mode="robust-mad"), rmad, atol=1e-6)
    with pytest.raises(ValueError, match="Unsupported normalization mode"):
        normalize_stack(raw, mode="unknown")

    # Dynamic spatial DynConv INT8 handles multiple tile sizes (16x16 and 32x32)
    fp32_p = export_onnx_fp32(
        tiny_model,
        tmp_path / "tiny_dyn_fp32.onnx",
        input_depth=5,
        tile_size=16,
        dynamic_spatial=True,
    )
    i8_p = tmp_path / "tiny_dyn_int8.onnx"
    quantize_onnx_int8_dynconv(fp32_p, i8_p, quant_scope="auto")
    runner = ONNXInkRunner(i8_p, threads=2)
    assert runner.has_dynamic_spatial is True
    for sz in (16, 32):
        x = rng.standard_normal((1, 1, 5, sz, sz)).astype(np.float32)
        y = runner.predict_logits(x)
        assert y.shape == (1, 1, sz, sz)
        assert np.all(np.isfinite(y))


def _ref_robust_mad_float64(
    stack_dhw: np.ndarray,
    *,
    percentile_lower: float = 1.0,
    percentile_upper: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    import math

    arr = np.asarray(stack_dhw)
    if arr.size == 0:
        return arr.astype(np.float32)
    if arr.dtype == np.uint8:
        x = arr.astype(np.float64) / 255.0
    elif arr.dtype == np.uint16:
        x = arr.astype(np.float64) / 65280.0
    else:
        x = arr.astype(np.float64, copy=False)
    deviation = float(np.std(x))
    low, high = np.percentile(x, [float(percentile_lower), float(percentile_upper)])
    clipped = np.clip(x, float(low), float(high))
    center = float(np.percentile(clipped, 50.0))
    mad = float(np.percentile(np.abs(clipped - center), 50.0))
    scale = 1.4826 * mad
    if not (math.isfinite(scale) and scale >= eps):
        if math.isfinite(deviation) and abs(deviation) >= eps:
            scale = abs(deviation)
        elif math.isfinite(float(high - low)) and abs(float(high - low)) / 2.0 >= eps:
            scale = abs(float(high - low)) / 2.0
        else:
            scale = 1.0
    out = (clipped - center) / scale
    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32, copy=False)


def test_histogram_robust_mad_bit_exact_parity_uint8_and_uint16() -> None:
    rng = np.random.default_rng(2026)

    cases: list[tuple[str, np.ndarray, float, float]] = [
        ("u8_even_17x64x64", rng.integers(0, 256, size=(17, 64, 64), dtype=np.uint8), 1.0, 99.0),
        ("u8_odd_17x31x33", rng.integers(20, 230, size=(17, 31, 33), dtype=np.uint8), 1.0, 99.0),
        ("u8_frac_pct", rng.integers(40, 200, size=(17, 37, 41), dtype=np.uint8), 1.5, 98.5),
        ("u8_constant", np.full((5, 16, 16), 123, dtype=np.uint8), 1.0, 99.0),
        (
            "u8_binary_zero_mad",
            np.where(rng.random((5, 16, 16)) > 0.7, 200, 100).astype(np.uint8),
            1.0,
            99.0,
        ),
        ("u16_even_17x48x48", rng.integers(0, 65536, size=(17, 48, 48), dtype=np.uint16), 1.0, 99.0),
        ("u16_odd_7x19x23", rng.integers(1000, 50000, size=(7, 19, 23), dtype=np.uint16), 2.5, 97.5),
        ("u16_small_high_bin", np.array([[[0, 65000, 32000]]], dtype=np.uint16), 1.0, 99.0),
        ("f32_path", rng.normal(120.0, 25.0, size=(5, 24, 24)).astype(np.float32), 1.0, 99.0),
    ]

    for name, arr, p_lo, p_hi in cases:
        got = normalize_stack_robust_mad(arr, percentile_lower=p_lo, percentile_upper=p_hi)
        ref = _ref_robust_mad_float64(arr, percentile_lower=p_lo, percentile_upper=p_hi)
        assert got.dtype == np.float32, f"{name}: wrong dtype"
        assert np.array_equal(got, ref), (
            f"{name}: max abs diff = {float(np.max(np.abs(got - ref)))}"
        )
