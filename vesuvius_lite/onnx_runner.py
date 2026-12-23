"""ONNX export, zero-calibration DynConv INT8 / Static INT8 QDQ quantization, and tiled CPU/MPS inference.

Note on PyTorch CPU bfloat16:
  Never enable torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16) on
  Local3DStem2DUNet models on ARM64 CPUs. PyTorch falls back to a scalar Conv3d
  kernel that is ~144x slower (47,475 ms vs 329 ms per 256x256 tile on Apple M5 Pro).
  Use ONNX Runtime FP32/INT8 on CPU, or FP16 autocast on Apple Silicon MPS / CUDA.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image


def normalize_stack_zscore(stack_dhw: np.ndarray) -> np.ndarray:
    """Standard per-tile z-score normalization used by Reader V3/V4 and Argus V3."""
    x = stack_dhw.astype(np.float32, copy=False)
    mean = float(x.mean())
    std = float(x.std())
    return (x - mean) / max(std, 1e-6)


def _percentile_from_sorted_cdf(
    sorted_vals: np.ndarray,
    cdf: np.ndarray,
    n: int,
    percentile: float,
) -> float:
    """Bit-exact match for NumPy linear-interpolation percentile on a discrete histogram."""
    q = float(np.true_divide(float(percentile), 100.0))
    virtual_index = float(n * q + (1.0 - q) - 1.0)
    if virtual_index >= n - 1:
        i = n - 1
        j = n - 1
        gamma = 0.0
    elif virtual_index < 0.0:
        i = 0
        j = 0
        gamma = 0.0
    else:
        i = int(math.floor(virtual_index))
        j = min(i + 1, n - 1)
        gamma = virtual_index - i
    a = float(sorted_vals[int(np.searchsorted(cdf, i, side="right"))])
    b = float(sorted_vals[int(np.searchsorted(cdf, j, side="right"))])
    diff = b - a
    if gamma >= 0.5:
        return b - diff * (1.0 - gamma)
    return a + diff * gamma


def _normalize_stack_robust_mad_hist(
    arr: np.ndarray,
    *,
    denom: float,
    percentile_lower: float,
    percentile_upper: float,
    eps: float,
) -> np.ndarray:
    """Exact histogram + LUT implementation of robust_mad for uint8 / uint16 slabs."""
    n = int(arr.size)
    counts = np.bincount(arr.ravel())
    nz_bins = np.flatnonzero(counts)
    nz_counts = counts[nz_bins]
    cdf = np.cumsum(nz_counts, dtype=np.int64)
    x_bins = nz_bins.astype(np.float64) / denom

    low = _percentile_from_sorted_cdf(x_bins, cdf, n, percentile_lower)
    high = _percentile_from_sorted_cdf(x_bins, cdf, n, percentile_upper)

    clipped_bins = np.clip(x_bins, low, high)
    center = _percentile_from_sorted_cdf(clipped_bins, cdf, n, 50.0)

    dev_bins = np.abs(clipped_bins - center)
    order = np.argsort(dev_bins, kind="mergesort")
    dev_sorted = dev_bins[order]
    cdf_dev = np.cumsum(nz_counts[order], dtype=np.int64)
    mad = _percentile_from_sorted_cdf(dev_sorted, cdf_dev, n, 50.0)

    scale = 1.4826 * mad
    if not (math.isfinite(scale) and scale >= eps):
        # Rare degenerate slab (constant or bimodal MAD=0): compute exact std fallback
        deviation = float(np.std(arr.astype(np.float64) / denom))
        if math.isfinite(deviation) and abs(deviation) >= eps:
            scale = abs(deviation)
        elif math.isfinite(float(high - low)) and abs(float(high - low)) / 2.0 >= eps:
            scale = abs(float(high - low)) / 2.0
        else:
            scale = 1.0

    max_bin = int(nz_bins[-1])
    if arr.dtype == np.uint8 or n >= max_bin + 1:
        lut = np.zeros(max_bin + 1, dtype=np.float32)
        lut_vals = (clipped_bins - center) / scale
        lut_vals = np.where(np.isfinite(lut_vals), lut_vals, 0.0)
        lut[nz_bins] = lut_vals.astype(np.float32, copy=False)
        return lut[arr]

    x = arr.astype(np.float64) / denom
    out = (np.clip(x, low, high) - center) / scale
    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32, copy=False)


def normalize_stack_robust_mad(
    stack_dhw: np.ndarray,
    *,
    percentile_lower: float = 1.0,
    percentile_upper: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Per-tile [p1, p99] clipped median/MAD normalization matching villa / Rectina M4-M6.

    Uses an exact bincount histogram + LUT fast path for uint8 and uint16 slabs
    (bit-exact with NumPy float64 percentile math, avoiding full-tile float64 sorts).
    """
    arr = np.asarray(stack_dhw)
    if arr.size == 0:
        return arr.astype(np.float32)
    if arr.dtype == np.uint8:
        return _normalize_stack_robust_mad_hist(
            arr,
            denom=255.0,
            percentile_lower=float(percentile_lower),
            percentile_upper=float(percentile_upper),
            eps=float(eps),
        )
    if arr.dtype == np.uint16:
        return _normalize_stack_robust_mad_hist(
            arr,
            denom=65280.0,
            percentile_lower=float(percentile_lower),
            percentile_upper=float(percentile_upper),
            eps=float(eps),
        )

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


def normalize_stack(stack_dhw: np.ndarray, mode: str = "zscore") -> np.ndarray:
    """Normalize a CT stack using 'zscore' or 'robust_mad' ('robust-mad')."""
    key = mode.strip().lower().replace("-", "_")
    if key == "zscore":
        return normalize_stack_zscore(stack_dhw)
    if key == "robust_mad":
        return normalize_stack_robust_mad(stack_dhw)
    raise ValueError(f"Unsupported normalization mode: {mode!r} (expected 'zscore' or 'robust_mad')")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for numpy arrays."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def apply_antiflood_q75(logits: np.ndarray, threshold: float = -2.0) -> np.ndarray:
    """Monotonic logit excess centering (AF_Q75).

    Shifts logits down by max(0, q75(logits) - threshold). Because this is a
    constant additive shift across the map, it is strictly order-preserving
    (0.0000 within-patch ROC-AUC loss) while suppressing high-bias OOD
    blank-sheet flooding.
    """
    z = np.asarray(logits, dtype=np.float32)
    if z.size == 0:
        return z.copy()
    q75 = float(np.percentile(z, 75.0))
    excess = max(0.0, q75 - float(threshold))
    return (z - np.float32(excess)).astype(np.float32, copy=False)


def fit_stack_depth(stack_dhw: np.ndarray, target_depth: int | None) -> np.ndarray:
    """Center-crop or zero-pad a (D, H, W) stack along depth to match target_depth."""
    if target_depth is None or stack_dhw.shape[0] == target_depth:
        return stack_dhw
    d, h, w = stack_dhw.shape
    if d > target_depth:
        start = (d - target_depth) // 2
        return stack_dhw[start : start + target_depth]
    pad_total = target_depth - d
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return np.pad(stack_dhw, ((pad_before, pad_after), (0, 0), (0, 0)), mode="edge")

ARM64_BF16_CONV3D_WARNING = (
    "PyTorch CPU bfloat16 autocast triggers a ~144x slower scalar Conv3d fallback "
    "on ARM64 CPUs (47,475 ms vs 329 ms per 256x256 tile). Use ONNX Runtime FP32/INT8 "
    "on CPU, or FP16 autocast on Apple Silicon MPS / CUDA instead."
)


def load_stack_array(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load a (D, H, W) CT subvolume from .npy, .npz, multi-page .tif, or a slice folder."""
    p = Path(path)
    if p.is_dir():
        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if not files:
            raise ValueError(f"No slice images found in directory: {p}")
        slices = []
        for f in files:
            with Image.open(f) as img:
                slices.append(np.asarray(img.convert("L") if img.mode not in ("L", "I;16", "F") else img))
        return np.stack(slices, axis=0)
    suf = p.suffix.lower()
    if suf == ".npy":
        arr = np.load(p)
    elif suf == ".npz":
        with np.load(p) as data:
            if key is not None:
                arr = data[key]
            elif "stack_17" in data.files:
                arr = data["stack_17"]
            elif "stack_21" in data.files:
                arr = data["stack_21"][2:19]
            elif "surface_volume" in data.files:
                arr = data["surface_volume"]
            elif "ct_canonical" in data.files:
                arr = data["ct_canonical"]
            else:
                arr = data[data.files[0]]
    elif suf in (".tif", ".tiff"):
        try:
            import tifffile

            arr = np.asarray(tifffile.imread(str(p)))
        except ImportError:
            from PIL import ImageSequence

            with Image.open(p) as img:
                frames = [
                    np.asarray(f.convert("L") if f.mode not in ("L", "I;16", "F") else f)
                    for f in ImageSequence.Iterator(img)
                ]
            arr = np.stack(frames, axis=0) if len(frames) > 1 else frames[0]
    else:
        raise ValueError(f"Unsupported stack format: {p}")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) stack, got shape {arr.shape}")
    return arr


def export_onnx_fp32(
    model,
    out_path: str | Path,
    *,
    input_depth: int = 17,
    tile_size: int = 256,
    opset_version: int = 18,
    dynamic_spatial: bool = False,
) -> Path:
    """Export Local3DStem2DUNet to a single self-contained FP32 ONNX file."""
    import onnx
    import torch

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.zeros((1, 1, int(input_depth), int(tile_size), int(tile_size)), dtype=torch.float32)

    export_kwargs: dict = {
        "input_names": ["ct_slab"],
        "output_names": ["ink_logits"],
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "dynamo": False,
    }
    if dynamic_spatial:
        export_kwargs["dynamic_axes"] = {
            "ct_slab": {0: "batch", 3: "height", 4: "width"},
            "ink_logits": {0: "batch", 2: "height", 3: "width"},
        }

    with torch.inference_mode():
        torch.onnx.export(model_cpu, dummy, str(out_p), **export_kwargs)

    # Consolidate any external tensor data into one self-contained .onnx file
    onnx_model = onnx.load(str(out_p))
    onnx.save(onnx_model, str(out_p))
    return out_p


class PatchCalibrationReader:
    """CalibrationDataReader for ONNX Runtime Static INT8 QDQ quantization."""

    def __init__(self, input_name: str, tiles_b1dhw: Sequence[np.ndarray]) -> None:
        self.input_name = input_name
        self.tiles = [np.ascontiguousarray(t, dtype=np.float32) for t in tiles_b1dhw]
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.tiles):
            return None
        batch = {self.input_name: self.tiles[self.idx]}
        self.idx += 1
        return batch

    def rewind(self) -> None:
        self.idx = 0


DEFAULT_DECODER_WEIGHT_MAX_THRESHOLD = 0.5


def inspect_decoder_weight_max(onnx_model) -> float:
    """Return max |w| across Conv/ConvTranspose weights inside shared_decoder.

    Models with large decoder weights (e.g. Reader V4: max |w| ~ 2.06 vs ~0.16 in
    Argus V3 / Reader V3 / ScribblePU) produce extreme pre-InstanceNorm activation
    ranges under Static INT8 QDQ, causing coarse INT32 beta scales and severe SQNR
    degradation unless the decoder is kept in FP32.
    """
    from onnx import numpy_helper

    inits = {t.name: t for t in onnx_model.graph.initializer}
    max_abs = 0.0
    for node in onnx_model.graph.node:
        if "shared_decoder" not in node.name:
            continue
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        if len(node.input) < 2:
            continue
        w_init = inits.get(node.input[1])
        if w_init is None:
            continue
        arr = numpy_helper.to_array(w_init)
        if arr.size > 0:
            max_abs = max(max_abs, float(np.max(np.abs(arr))))
    return max_abs


def select_nodes_to_exclude(
    onnx_model,
    *,
    quant_scope: str = "auto",
    exclude_stem_and_head: bool = True,
    decoder_weight_threshold: float = DEFAULT_DECODER_WEIGHT_MAX_THRESHOLD,
) -> tuple[list[str], dict[str, Any]]:
    """Select ONNX node names to keep in FP32 during Static INT8 QDQ quantization.

    quant_scope:
      - 'auto': keep shared_decoder + ConvTranspose + ink head in FP32 whenever
        decoder Conv max |w| exceeds decoder_weight_threshold (e.g. Reader V4),
        otherwise quantize encoder + decoder while excluding stem, ConvTranspose,
        and the final ink head.
      - 'all': quantize encoder + decoder (excluding stem, ConvTranspose, and ink
        head when exclude_stem_and_head=True).
      - 'encoder': quantize only the heavy 2D encoder; keep stem, shared_decoder
        (including InstanceNormalization and ConvTranspose), and ink head in FP32.
    """
    scope = quant_scope.lower()
    if scope not in ("auto", "all", "encoder"):
        raise ValueError(
            f"Unsupported quant_scope: {quant_scope!r} (expected 'auto', 'all', or 'encoder')"
        )

    decoder_max_w = inspect_decoder_weight_max(onnx_model)
    auto_triggered = scope == "auto" and decoder_max_w > float(decoder_weight_threshold)
    resolved_scope = "encoder" if (scope == "encoder" or auto_triggered) else "all"

    graph_outputs = {o.name for o in onnx_model.graph.output}
    nodes_to_exclude: list[str] = []
    for node in onnx_model.graph.node:
        is_stem = "depth_fusion" in node.name
        is_head = (
            "task_heads" in node.name
            or "/ink/" in node.name
            or node.name.endswith("/ink")
            or any(out_name in graph_outputs for out_name in node.output)
        )
        is_conv_transpose = node.op_type == "ConvTranspose" or "transpconvs" in node.name
        is_decoder = "shared_decoder" in node.name

        if resolved_scope == "encoder":
            if (exclude_stem_and_head and is_stem) or is_decoder or is_conv_transpose or is_head:
                nodes_to_exclude.append(node.name)
        elif exclude_stem_and_head:
            if is_stem or is_head or is_conv_transpose:
                nodes_to_exclude.append(node.name)

    meta: dict[str, Any] = {
        "quant_scope_requested": scope,
        "quant_scope_resolved": resolved_scope,
        "decoder_max_abs_weight": round(decoder_max_w, 4),
        "auto_decoder_fp32_triggered": auto_triggered,
    }
    return nodes_to_exclude, meta


def quantize_onnx_int8_qdq(
    fp32_onnx_path: str | Path,
    out_int8_path: str | Path,
    calibration_tiles: Sequence[np.ndarray],
    *,
    exclude_stem_and_head: bool = True,
    per_channel: bool = True,
    quant_scope: str = "auto",
    decoder_weight_threshold: float = DEFAULT_DECODER_WEIGHT_MAX_THRESHOLD,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model to Static INT8 QDQ.

    By default (quant_scope='auto'), excludes the 3D depth-fusion stem,
    ConvTranspose2d upsampling, and final 1x1 ink head (/network/ink/Conv),
    and automatically keeps the entire shared_decoder in FP32 when decoder
    weights exceed safe INT8 dynamic range (e.g. Reader V4).
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    if not calibration_tiles:
        raise ValueError("calibration_tiles must contain at least one (1, 1, D, H, W) tile")

    fp32_p = Path(fp32_onnx_path)
    int8_p = Path(out_int8_path)
    int8_p.parent.mkdir(parents=True, exist_ok=True)

    onnx_model = onnx.load(str(fp32_p))
    input_name = onnx_model.graph.input[0].name

    nodes_to_exclude, scope_meta = select_nodes_to_exclude(
        onnx_model,
        quant_scope=quant_scope,
        exclude_stem_and_head=exclude_stem_and_head,
        decoder_weight_threshold=decoder_weight_threshold,
    )

    class _ORTReader(CalibrationDataReader):
        def __init__(self, inner: PatchCalibrationReader) -> None:
            self._inner = inner

        def get_next(self):
            return self._inner.get_next()

        def rewind(self):
            self._inner.rewind()

    reader = _ORTReader(PatchCalibrationReader(input_name, calibration_tiles))
    quantize_static(
        model_input=str(fp32_p),
        model_output=str(int8_p),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        nodes_to_exclude=nodes_to_exclude,
    )
    return {
        "fp32_path": str(fp32_p),
        "int8_path": str(int8_p),
        "quant_method": "static_qdq",
        "excluded_nodes": len(nodes_to_exclude),
        "calibration_tiles": len(calibration_tiles),
        **scope_meta,
    }


def quantize_onnx_int8_dynconv(
    fp32_onnx_path: str | Path,
    out_int8_path: str | Path,
    *,
    exclude_stem_and_head: bool = True,
    quant_scope: str = "auto",
    decoder_weight_threshold: float = DEFAULT_DECODER_WEIGHT_MAX_THRESHOLD,
    avx2_safe: bool = False,
) -> dict[str, Any]:
    """Quantize 2D Conv nodes to DynamicQuantizeLinear + per-channel ConvInteger -> FP32.

    Eliminates static calibration clipping before InstanceNorm2d (zero calibration
    dataset required) while keeping 3D depth-fusion stem, ConvTranspose2d, final
    1x1 ink head, and high-range decoders (e.g. Reader V4 under quant_scope='auto')
    in FP32.

    When avx2_safe=True, weights are quantized to symmetric 7-bit [-63, 63]
    (reduce_range), preventing x86 AVX2 VPMADDUBSW 16-bit saturation on pre-VNNI CPUs.
    """
    import onnx
    from onnx import helper, numpy_helper

    fp32_p = Path(fp32_onnx_path)
    int8_p = Path(out_int8_path)
    int8_p.parent.mkdir(parents=True, exist_ok=True)

    onnx_model = onnx.load(str(fp32_p))
    nodes_to_exclude, scope_meta = select_nodes_to_exclude(
        onnx_model,
        quant_scope=quant_scope,
        exclude_stem_and_head=exclude_stem_and_head,
        decoder_weight_threshold=decoder_weight_threshold,
    )
    excluded_set = set(nodes_to_exclude)

    inits = {t.name: t for t in onnx_model.graph.initializer}
    new_inits: list[Any] = []
    new_nodes: list[Any] = []
    replaced_inits: set[str] = set()
    dql_cache: dict[str, tuple[str, str, str]] = {}
    qmax = 63.0 if avx2_safe else 127.0
    n_quant_convs = 0

    for node in onnx_model.graph.node:
        w_init = inits.get(node.input[1]) if len(node.input) >= 2 else None
        if (
            node.op_type == "Conv"
            and node.name not in excluded_set
            and w_init is not None
            and len(w_init.dims) == 4
        ):
            n_quant_convs += 1
            x_name = node.input[0]
            w_name = node.input[1]
            b_name = node.input[2] if len(node.input) >= 3 and node.input[2] in inits else None
            y_name = node.output[0]

            if x_name not in dql_cache:
                xq, xs, xz = f"{x_name}_dq_u8", f"{x_name}_dq_sc", f"{x_name}_dq_zp"
                new_nodes.append(
                    helper.make_node(
                        "DynamicQuantizeLinear",
                        inputs=[x_name],
                        outputs=[xq, xs, xz],
                        name=f"{node.name}_dql",
                    )
                )
                dql_cache[x_name] = (xq, xs, xz)
            xq, xs, xz = dql_cache[x_name]

            w_arr = numpy_helper.to_array(w_init).astype(np.float32)
            c_out = w_arr.shape[0]
            flat = w_arr.reshape(c_out, -1)
            max_abs = np.max(np.abs(flat), axis=1)
            w_scales = np.maximum(max_abs / qmax, 1e-8).astype(np.float32)
            q_w = (
                np.clip(np.rint(flat / w_scales[:, None]), -int(qmax), int(qmax))
                .astype(np.int8)
                .reshape(w_arr.shape)
            )

            qw_name, ws_name, wzp_name = f"{w_name}_i8", f"{w_name}_sc", f"{w_name}_zp"
            if w_name not in replaced_inits:
                new_inits.append(numpy_helper.from_array(q_w, name=qw_name))
                new_inits.append(
                    numpy_helper.from_array(w_scales.reshape(1, c_out, 1, 1), name=ws_name)
                )
                new_inits.append(numpy_helper.from_array(np.int8(0), name=wzp_name))
                replaced_inits.add(w_name)

            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            conv_i32, conv_f32, mul_sc = f"{y_name}_i32", f"{y_name}_f32", f"{y_name}_sc"
            scaled_y = f"{y_name}_scaled" if b_name else y_name

            new_nodes.append(
                helper.make_node(
                    "ConvInteger",
                    inputs=[xq, qw_name, xz, wzp_name],
                    outputs=[conv_i32],
                    name=f"{node.name}_ci",
                    **attrs,
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[conv_i32],
                    outputs=[conv_f32],
                    to=onnx.TensorProto.FLOAT,
                    name=f"{node.name}_cast",
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Mul",
                    inputs=[xs, ws_name],
                    outputs=[mul_sc],
                    name=f"{node.name}_mulsc",
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Mul",
                    inputs=[conv_f32, mul_sc],
                    outputs=[scaled_y],
                    name=f"{node.name}_deq",
                )
            )
            if b_name is not None:
                b_arr = numpy_helper.to_array(inits[b_name]).astype(np.float32)
                b4_name = f"{b_name}_4d"
                if b_name not in replaced_inits:
                    new_inits.append(
                        numpy_helper.from_array(b_arr.reshape(1, -1, 1, 1), name=b4_name)
                    )
                    replaced_inits.add(b_name)
                new_nodes.append(
                    helper.make_node(
                        "Add",
                        inputs=[scaled_y, b4_name],
                        outputs=[y_name],
                        name=f"{node.name}_addb",
                    )
                )
        else:
            new_nodes.append(node)

    still_used = {inp for n in new_nodes for inp in n.input}
    kept_inits = [
        t
        for t in onnx_model.graph.initializer
        if t.name not in replaced_inits or t.name in still_used
    ] + new_inits
    del onnx_model.graph.initializer[:]
    onnx_model.graph.initializer.extend(kept_inits)
    del onnx_model.graph.node[:]
    onnx_model.graph.node.extend(new_nodes)
    onnx.save(onnx_model, str(int8_p))

    return {
        "fp32_path": str(fp32_p),
        "int8_path": str(int8_p),
        "quant_method": "dynconv",
        "avx2_safe": bool(avx2_safe),
        "weight_bits": 7 if avx2_safe else 8,
        "quantized_convs": n_quant_convs,
        "excluded_nodes": len(nodes_to_exclude),
        "calibration_tiles": 0,
        **scope_meta,
    }


class ONNXInkRunner:
    """Fast CPU ONNX Runtime runner for FP32, DynConv INT8, or Static INT8 QDQ models."""

    def __init__(self, onnx_path: str | Path, threads: int = 4) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.threads = max(1, int(threads))
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.expected_input_depth: int | None = (
            int(in_shape[2]) if len(in_shape) >= 3 and isinstance(in_shape[2], int) else None
        )
        self.expected_tile_hw: tuple[int | None, int | None] = (
            (
                int(in_shape[3]) if len(in_shape) >= 4 and isinstance(in_shape[3], int) else None,
                int(in_shape[4]) if len(in_shape) >= 5 and isinstance(in_shape[4], int) else None,
            )
        )
        self.has_dynamic_spatial: bool = self.expected_tile_hw[0] is None and self.expected_tile_hw[1] is None

    def predict_logits(self, x_b1dhw: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x_b1dhw, dtype=np.float32)
        return self.session.run(None, {self.input_name: x})[0]

    def predict_probs(self, x_b1dhw: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logits(x_b1dhw))


class PyTorchInkRunner:
    """PyTorch inference wrapper for CPU FP32 or Apple Silicon MPS FP16.

    Explicitly guards against PyTorch CPU bfloat16 autocast (144x slower on ARM64).
    """

    def __init__(
        self,
        model,
        *,
        device: str = "cpu",
        threads: int = 4,
        dtype: str = "auto",
    ) -> None:
        import torch

        self.device_name = device.lower()
        if self.device_name not in ("cpu", "mps", "cuda"):
            raise ValueError(f"Unsupported device: {device!r} (expected 'cpu', 'mps', or 'cuda')")

        if self.device_name == "cpu":
            torch.set_num_threads(max(1, int(threads)))
            if dtype.lower() in ("bf16", "bfloat16"):
                warnings.warn(ARM64_BF16_CONV3D_WARNING, RuntimeWarning, stacklevel=2)
                raise ValueError(
                    "Refusing bfloat16 on CPU due to 144x ARM64 Conv3d scalar fallback. "
                    "Use dtype='fp32' on CPU, ONNX Runtime, or device='mps' with fp16."
                )
            self.use_amp = False
            self.amp_dtype = torch.float32
        elif self.device_name == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("device='mps' requested, but torch.backends.mps.is_available() is False")
            self.use_amp = dtype.lower() in ("auto", "fp16", "float16")
            self.amp_dtype = torch.float16
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("device='cuda' requested, but CUDA is unavailable")
            self.use_amp = dtype.lower() in ("auto", "fp16", "float16", "bf16", "bfloat16")
            self.amp_dtype = torch.bfloat16 if dtype.lower() in ("bf16", "bfloat16") else torch.float16

        self.device = torch.device(self.device_name)
        self.model = model.to(self.device).eval()

    def predict_logits(self, x_b1dhw: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.ascontiguousarray(x_b1dhw, dtype=np.float32)).to(self.device)
        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast(device_type=self.device_name, dtype=self.amp_dtype):
                    out = self.model(x)
            else:
                out = self.model(x)
            if self.device_name == "mps":
                torch.mps.synchronize()
            return out.float().cpu().numpy()

    def predict_probs(self, x_b1dhw: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logits(x_b1dhw))


def tiled_predict_2d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    stack_dhw: np.ndarray,
    *,
    tile_size: int = 256,
    stride: int = 192,
    input_depth: int | None = None,
    norm: str = "zscore",
) -> np.ndarray:
    """Overlap-blended tiled streaming inference with Hann window to cap peak RAM."""
    if stack_dhw.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) stack, got shape {stack_dhw.shape}")
    depth, h, w = stack_dhw.shape
    expected_d = depth if input_depth is None else int(input_depth)
    if depth != expected_d:
        raise ValueError(f"Expected stack depth {expected_d}, got {depth}")
    if tile_size <= 0 or stride <= 0:
        raise ValueError("tile_size and stride must be positive integers")

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    wy = np.hanning(tile_size).astype(np.float32)
    wx = np.hanning(tile_size).astype(np.float32)
    win = np.maximum(np.outer(wy, wx), 1e-3)

    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            tile = stack_dhw[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
            th, tw = tile.shape[1], tile.shape[2]
            if th < tile_size or tw < tile_size:
                pad = np.zeros((depth, tile_size, tile_size), dtype=tile.dtype)
                pad[:, :th, :tw] = tile
                tile = pad
            x_norm = normalize_stack(tile, mode=norm)[None, None, :, :, :]
            pred = predict_fn(x_norm)[0, 0, :th, :tw]
            ww = win[:th, :tw]
            acc[y0 : y0 + th, x0 : x0 + tw] += pred * ww
            wsum[y0 : y0 + th, x0 : x0 + tw] += ww

    return acc / np.maximum(wsum, 1e-6)


def predict_stack_2d(
    runner: Any,
    stack_dhw: np.ndarray,
    *,
    tile_size: int = 256,
    stride: int = 192,
    antiflood: bool = False,
    antiflood_threshold: float = -2.0,
    return_logits: bool = False,
    norm: str = "zscore",
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run tiled 2D inference on a (D, H, W) stack with optional AF_Q75 antiflood.

    When antiflood=True (or return_logits=True), tiles are blended in logit space,
    AF_Q75 excess centering is applied to the stitched logit map, and sigmoid is
    applied once at the end.
    """
    expected_d = getattr(runner, "expected_input_depth", None)
    st = fit_stack_depth(stack_dhw, expected_d)
    if antiflood or return_logits:
        logits = tiled_predict_2d(
            runner.predict_logits,
            st,
            tile_size=tile_size,
            stride=stride,
            input_depth=st.shape[0],
            norm=norm,
        )
        if antiflood:
            logits = apply_antiflood_q75(logits, threshold=antiflood_threshold)
        prob = sigmoid(logits)
        return (prob, logits) if return_logits else prob

    return tiled_predict_2d(
        runner.predict_probs,
        st,
        tile_size=tile_size,
        stride=stride,
        input_depth=st.shape[0],
        norm=norm,
    )
