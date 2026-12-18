"""vesuvius-lite: fast CPU/MPS inference, Conv-LoRA, and audits for public MIT ink models."""

from __future__ import annotations

__version__ = "0.1.0"

from .audit import (
    load_array,
    run_blank_fp_check,
    run_chiral_check,
    run_z2_check,
    save_chiral_diagnostic_png,
    to_prob_and_u8,
)

__all__ = [
    "__version__",
    "load_array",
    "run_blank_fp_check",
    "run_chiral_check",
    "run_z2_check",
    "save_chiral_diagnostic_png",
    "to_prob_and_u8",
]
