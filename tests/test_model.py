"""Tests for vesuvius_lite.model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vesuvius_lite.model import (
    PUBLIC_MODEL_REGISTRY,
    Local3DStem2DUNet,
    count_unique_params,
    load_public_reader,
    normalize_stack_zscore,
    sigmoid,
)


def test_registry_contains_eight_mit_models() -> None:
    expected = {
        "reader-v3",
        "reader-v4",
        "argus-v3",
        "scribble-pu",
        "ink_9um",
        "rectina-m4",
        "rectina-m5",
        "rectina-m6",
    }
    assert set(PUBLIC_MODEL_REGISTRY.keys()) == expected
    for meta in PUBLIC_MODEL_REGISTRY.values():
        assert meta["license"] == "MIT"
        assert meta["input_depth"] == 17
        assert meta["stem_channels"] == 16
    assert PUBLIC_MODEL_REGISTRY["rectina-m4"]["repo"] == "evilaliv3/rectina"
    assert PUBLIC_MODEL_REGISTRY["rectina-m4"]["recommended_norm"] == "robust_mad"
    assert PUBLIC_MODEL_REGISTRY["rectina-m5"]["recommended_tile_size"] == 128
    assert PUBLIC_MODEL_REGISTRY["rectina-m5"]["recommended_norm"] == "robust_mad"
    assert PUBLIC_MODEL_REGISTRY["rectina-m6"]["recommended_tile_size"] == 384
    assert PUBLIC_MODEL_REGISTRY["rectina-m6"]["recommended_norm"] == "robust_mad"


def test_full_architecture_param_count_matches_ink_9um() -> None:
    model = Local3DStem2DUNet()
    n_params = count_unique_params(model)
    assert 34_500_000 <= n_params <= 34_600_000


def test_tiny_model_forward_shape_and_checkpoint_roundtrip(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    x = torch.randn(1, 1, 5, 32, 32)
    with torch.inference_mode():
        y = tiny_model(x)
    assert y.shape == (1, 1, 32, 32)
    assert torch.isfinite(y).all()

    # Verify strict=True round-trip with full default model state_dict
    full_m = Local3DStem2DUNet()
    ckpt = tmp_path / "reader_dummy.pth"
    torch.save({"model": full_m.state_dict()}, ckpt)
    reloaded = load_public_reader(ckpt, strict=True)
    assert count_unique_params(reloaded) == count_unique_params(full_m)


def test_normalize_stack_zscore_and_sigmoid() -> None:
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 255, size=(17, 32, 32), dtype=np.uint8)
    norm = normalize_stack_zscore(raw)
    assert norm.dtype == np.float32
    assert abs(float(norm.mean())) < 1e-5
    assert abs(float(norm.std()) - 1.0) < 1e-4

    # Constant input should not divide by zero
    zeros = np.zeros((17, 16, 16), dtype=np.uint8)
    assert np.all(normalize_stack_zscore(zeros) == 0.0)

    s = sigmoid(np.array([-100.0, 0.0, 100.0], dtype=np.float32))
    assert np.all(np.isfinite(s))
    assert s[1] == 0.5
