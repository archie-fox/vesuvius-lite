"""Shared pytest fixtures (strictly CPU-only, <= 2 threads)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pytest
import torch

from vesuvius_lite.model import Local3DStem2DUNet


@pytest.fixture(autouse=True, scope="session")
def _limit_cpu_threads() -> None:
    torch.set_num_threads(2)


@pytest.fixture()
def tiny_model() -> Local3DStem2DUNet:
    """Lightweight Local3DStem2DUNet for fast CPU unit tests."""
    torch.manual_seed(0)
    m = Local3DStem2DUNet(
        input_depth=5,
        stem_channels=4,
        features_per_stage=(8, 16, 32),
        n_blocks_per_stage=(1, 1, 1),
        strides=(1, 2, 2),
    )
    m.eval()
    return m
