"""Tests for vesuvius_lite.lora (LoRAConv2d, scopes, lossless merge, save/load, adapt)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from vesuvius_lite.lora import (
    LoRAConv2d,
    adapt_lora,
    estimate_gpu_vram_gb,
    inject_lora_adapters,
    load_lora_adapter,
    merge_lora_adapters,
    save_lora_adapter,
)
from vesuvius_lite.model import Local3DStem2DUNet


def test_lora_conv2d_forward_and_lossless_merge() -> None:
    torch.manual_seed(0)
    base = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)
    lora = LoRAConv2d(base, rank=4, alpha=8.0)
    # Set non-zero lora_b so delta is active
    with torch.no_grad():
        lora.lora_b.weight.normal_(0.0, 0.1)

    x = torch.randn(2, 8, 16, 16)
    with torch.inference_mode():
        y_lora = lora(x)
        merged = lora.merged_conv()
        y_merged = merged(x)

    assert isinstance(merged, nn.Conv2d)
    assert float(torch.max(torch.abs(y_lora - y_merged)).item()) < 1e-5


@pytest.mark.parametrize("scope", ["decoder_only", "decoder_and_late_enc", "all_conv2d"])
def test_inject_and_merge_all_scopes(tiny_model: Local3DStem2DUNet, scope: str) -> None:
    m = copy.deepcopy(tiny_model)
    info = inject_lora_adapters(m, rank=4, alpha=8.0, scope=scope)
    assert info["wrapped_conv2d"] > 0
    assert 0 < info["trainable_params"] < info["total_params"]

    # Perturb lora_b weights so merge is non-trivial
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, LoRAConv2d):
                mod.lora_b.weight.normal_(0.0, 0.05)

    x = torch.randn(1, 1, 5, 32, 32)
    m.eval()
    with torch.inference_mode():
        y_before = m(x)

    n_merged = merge_lora_adapters(m)
    assert n_merged == info["wrapped_conv2d"]
    assert not any(isinstance(mod, LoRAConv2d) for mod in m.modules())

    with torch.inference_mode():
        y_after = m(x)
    assert float(torch.max(torch.abs(y_before - y_after)).item()) < 1e-5


def test_adapt_lora_save_load_and_merge_roundtrip(
    tiny_model: Local3DStem2DUNet, tmp_path: Path
) -> None:
    rng = np.random.default_rng(42)
    patches = []
    for _ in range(4):
        st = rng.integers(0, 255, size=(5, 32, 32), dtype=np.uint8)
        ink = np.zeros((32, 32), dtype=np.uint8)
        ink[8:24, 10:14] = 1
        sup = np.ones((32, 32), dtype=np.uint8)
        patches.append({"stack_17": st, "ink_2d": ink, "sup_2d": sup})

    m = copy.deepcopy(tiny_model)
    stats = adapt_lora(
        m,
        patches,
        steps=2,
        batch_size=2,
        lr=1e-3,
        rank=4,
        alpha=8.0,
        scope="decoder_and_late_enc",
        device="cpu",
        threads=2,
    )
    assert stats["steps"] == 2
    assert np.isfinite(stats["train_loss_last"])

    adapter_p = save_lora_adapter(
        m, tmp_path / "adapter.pt", rank=4, alpha=8.0, scope="decoder_and_late_enc", fp16=False
    )
    assert adapter_p.exists()

    # Load into fresh copy and merge
    m2 = copy.deepcopy(tiny_model)
    load_info = load_lora_adapter(m2, adapter_p, merge=True)
    assert load_info["merged_layers"] == stats["wrapped_conv2d"]

    x = torch.randn(1, 1, 5, 32, 32)
    m.eval()
    m2.eval()
    with torch.inference_mode():
        y1 = m(x)
        y2 = m2(x)
    assert float(torch.max(torch.abs(y1 - y2)).item()) < 1e-5


def test_estimate_gpu_vram_gb_fits_consumer_hardware() -> None:
    est = estimate_gpu_vram_gb(total_params=34_550_000, trainable_params=1_000_000, batch_size=4, tile_size=256)
    assert est["total_vram_est_gb"] < 2.0
