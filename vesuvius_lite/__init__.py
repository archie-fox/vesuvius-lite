"""vesuvius-lite: zero-PyTorch multi-scroll CPU ink engine (DynConv INT8 ONNX), S3 Zarr streaming, Conv-LoRA, and 3D pre-submission checks."""

from __future__ import annotations

__version__ = "0.10.0"

from .audit import (
    load_array,
    run_blank_fp_check,
    run_chiral_check,
    run_z2_check,
    save_chiral_diagnostic_png,
    to_prob_and_u8,
)
from .audit_pred import (
    AUDIT_PRED_VERSION,
    audit_air_crack_fp,
    audit_cross_ply_bleed,
    audit_tile_seams_and_histogram,
    audit_z2_and_symmetry,
    load_volume_3d,
    run_audit_pred,
    save_audit_pred_plate_png,
)
from .bench import (
    DEFAULT_BENCH_MODELS,
    DEFAULT_BENCH_URL,
    fetch_onesheet_bench,
    format_bench_summary_markdown,
    run_precision_benchmark,
)
from .gt_audit import (
    GP2027_RESERVED_SCROLLS,
    audit_reserved_scroll_firewall,
    run_gt_audit,
    run_gt_disagreement_triage,
    save_gt_audit_strip_png,
)
from .hub import (
    DEFAULT_HF_REPO,
    ONNX_HUB_PRESETS,
    PRECISION_ENV_VAR,
    VALID_PRECISIONS,
    canonical_preset_name,
    detect_cpu_precision_profile,
    get_preset_spec,
    list_presets,
    resolve_onnx_model,
    resolve_precision,
)
from .onnx_runner import (
    apply_antiflood_q75,
    normalize_stack,
    normalize_stack_robust_mad,
    normalize_stack_zscore,
    quantize_onnx_int8_dynconv,
    sigmoid,
)
from .s3_stream import (
    TifXYZSurface,
    ZarrV2Volume,
    ZarrV3Volume,
    extract_tifxyz_slab,
    open_zarr_volume,
)
from .verify import (
    DEFAULT_VERIFY_MODELS,
    compute_chiral_lift,
    compute_offsheet_localization,
    run_verify,
    save_verify_card_png,
)
from .void_check import (
    VOID_CHECK_VERSION,
    compute_subsurface_void_check,
    render_void_check_overlay_rgb,
    run_void_check,
    save_void_check_overlay_png,
)

__all__ = [
    "AUDIT_PRED_VERSION",
    "DEFAULT_BENCH_MODELS",
    "DEFAULT_BENCH_URL",
    "DEFAULT_HF_REPO",
    "DEFAULT_VERIFY_MODELS",
    "GP2027_RESERVED_SCROLLS",
    "ONNX_HUB_PRESETS",
    "PRECISION_ENV_VAR",
    "TifXYZSurface",
    "VALID_PRECISIONS",
    "VOID_CHECK_VERSION",
    "ZarrV2Volume",
    "ZarrV3Volume",
    "__version__",
    "apply_antiflood_q75",
    "audit_air_crack_fp",
    "audit_cross_ply_bleed",
    "audit_reserved_scroll_firewall",
    "audit_tile_seams_and_histogram",
    "audit_z2_and_symmetry",
    "canonical_preset_name",
    "compute_chiral_lift",
    "compute_offsheet_localization",
    "compute_subsurface_void_check",
    "detect_cpu_precision_profile",
    "extract_tifxyz_slab",
    "fetch_onesheet_bench",
    "format_bench_summary_markdown",
    "get_preset_spec",
    "list_presets",
    "load_array",
    "load_volume_3d",
    "normalize_stack",
    "normalize_stack_robust_mad",
    "normalize_stack_zscore",
    "open_zarr_volume",
    "quantize_onnx_int8_dynconv",
    "render_void_check_overlay_rgb",
    "resolve_onnx_model",
    "resolve_precision",
    "run_audit_pred",
    "run_blank_fp_check",
    "run_chiral_check",
    "run_gt_audit",
    "run_gt_disagreement_triage",
    "run_precision_benchmark",
    "run_verify",
    "run_void_check",
    "run_z2_check",
    "save_audit_pred_plate_png",
    "save_chiral_diagnostic_png",
    "save_gt_audit_strip_png",
    "save_verify_card_png",
    "save_void_check_overlay_png",
    "sigmoid",
    "to_prob_and_u8",
]
