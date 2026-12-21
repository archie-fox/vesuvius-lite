"""vesuvius-lite: fast CPU/MPS inference, S3 Zarr streaming, ensembling, Conv-LoRA, and audits."""

from __future__ import annotations

__version__ = "0.3.1"

from .audit import (
    load_array,
    run_blank_fp_check,
    run_chiral_check,
    run_z2_check,
    save_chiral_diagnostic_png,
    to_prob_and_u8,
)
from .hub import DEFAULT_HF_REPO, ONNX_HUB_PRESETS, resolve_onnx_model
from .onnx_runner import (
    apply_antiflood_q75,
    normalize_stack_zscore,
    quantize_onnx_int8_dynconv,
    sigmoid,
)

__all__ = [
    "__version__",
    "DEFAULT_HF_REPO",
    "ONNX_HUB_PRESETS",
    "apply_antiflood_q75",
    "load_array",
    "normalize_stack_zscore",
    "quantize_onnx_int8_dynconv",
    "resolve_onnx_model",
    "run_blank_fp_check",
    "run_chiral_check",
    "run_z2_check",
    "save_chiral_diagnostic_png",
    "sigmoid",
    "to_prob_and_u8",
]
