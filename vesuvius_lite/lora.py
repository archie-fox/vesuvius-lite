"""Zero-dependency Conv2d LoRA adapters with lossless fold-back into nn.Conv2d.

Designed for lightweight scroll adaptation on Apple Silicon MPS (MacBook Pro M5 Pro
or 16 GB M2/M3/M4), free Google Colab T4 (15 GB), and 8 GB consumer GPUs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    Local3DStem2DUNet,
    _ConvDropoutNormReLU2d,
    count_unique_params,
    normalize_stack_zscore,
)


class LoRAConv2d(nn.Module):
    """Zero-dependency low-rank Conv2d adapter with lossless merge support."""

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        for p in self.base.parameters():
            p.requires_grad = False

        # Factorize (out_c, in_c, kH, kW) -> A: (r, in_c, kH, kW), B: (out_c, r, 1, 1)
        self.lora_a = nn.Conv2d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=base.groups,
            bias=False,
        )
        self.lora_b = nn.Conv2d(
            self.rank,
            base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling

    @torch.no_grad()
    def merged_conv(self) -> nn.Conv2d:
        """Fold LoRA delta into a plain nn.Conv2d (zero inference overhead)."""
        b_mat = self.lora_b.weight[:, :, 0, 0]  # [out_c, r]
        a_flat = self.lora_a.weight.flatten(1)  # [r, in_c * kH * kW]
        delta = (b_mat @ a_flat).view_as(self.base.weight) * self.scaling

        merged = nn.Conv2d(
            self.base.in_channels,
            self.base.out_channels,
            kernel_size=self.base.kernel_size,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
            bias=self.base.bias is not None,
        )
        merged.to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        merged.weight.copy_(self.base.weight + delta.to(dtype=self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _replace_conv_in_block(block: _ConvDropoutNormReLU2d, new_conv: nn.Module) -> None:
    block.conv = new_conv  # type: ignore[assignment]
    block.all_modules[0] = new_conv


def inject_lora_adapters(
    model: Local3DStem2DUNet,
    rank: int = 8,
    alpha: float = 16.0,
    scope: str = "decoder_and_late_enc",
    unfreeze_norms_and_head: bool = True,
) -> dict[str, int]:
    """Freeze base weights and inject Conv2d LoRA adapters into selected stages.

    Scopes:
      - "decoder_only": shared_decoder conv blocks + task head
      - "decoder_and_late_enc": encoder stages 3-5 + shared_decoder + task head
      - "all_conv2d": all encoder & decoder 3x3 Conv2d blocks + task head
    """
    if scope not in ("decoder_only", "decoder_and_late_enc", "all_conv2d"):
        raise ValueError(f"Unknown scope: {scope!r}")

    for p in model.parameters():
        p.requires_grad = False

    n_stages = len(model.network.shared_encoder.stages)
    late_start = max(0, n_stages - 3)
    late_indices = tuple(range(late_start, n_stages))

    n_wrapped = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, _ConvDropoutNormReLU2d):
            continue
        if isinstance(mod.conv, LoRAConv2d):
            continue
        if mod.conv.kernel_size != (3, 3):
            continue
        include = False
        if scope == "decoder_only":
            include = "shared_decoder" in name
        elif scope == "decoder_and_late_enc":
            include = ("shared_decoder" in name) or any(
                f"shared_encoder.stages.{idx}." in name for idx in late_indices
            )
        elif scope == "all_conv2d":
            include = True

        if include:
            _replace_conv_in_block(mod, LoRAConv2d(mod.conv, rank=rank, alpha=alpha))
            n_wrapped += 1

    if unfreeze_norms_and_head:
        for p in model.depth_fusion.parameters():
            p.requires_grad = True
        for p in model.network.task_heads.parameters():
            p.requires_grad = True
        for mod in model.modules():
            if isinstance(mod, (nn.InstanceNorm2d, nn.InstanceNorm3d)):
                for p in mod.parameters():
                    p.requires_grad = True

    return {
        "wrapped_conv2d": n_wrapped,
        "total_params": count_unique_params(model, trainable_only=False),
        "trainable_params": count_unique_params(model, trainable_only=True),
    }


def merge_lora_adapters(model: Local3DStem2DUNet) -> int:
    """Fold all LoRAConv2d layers back into plain nn.Conv2d layers."""
    n_merged = 0
    for mod in model.modules():
        if isinstance(mod, _ConvDropoutNormReLU2d) and isinstance(mod.conv, LoRAConv2d):
            _replace_conv_in_block(mod, mod.conv.merged_conv())
            n_merged += 1
    return n_merged


def save_lora_adapter(
    model: Local3DStem2DUNet,
    out_path: str | Path,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    scope: str = "decoder_and_late_enc",
    fp16: bool = True,
) -> Path:
    """Save only trainable adapter/norm/head tensors (~1.9 MB in FP16 for r=8)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    adapter_tensors: dict[str, torch.Tensor] = {}
    for k in sorted(trainable_names):
        if k in sd:
            t = sd[k].detach().cpu()
            adapter_tensors[k] = t.half() if (fp16 and t.is_floating_point()) else t.clone()
    payload = {
        "format": "vesuvius-lite-lora-v1",
        "rank": int(rank),
        "alpha": float(alpha),
        "scope": scope,
        "state_dict": adapter_tensors,
    }
    torch.save(payload, out_p)
    return out_p


def load_lora_adapter(
    model: Local3DStem2DUNet,
    adapter_path: str | Path,
    *,
    merge: bool = False,
) -> dict[str, Any]:
    """Inject LoRA adapters into model, load saved weights, and optionally fold back."""
    payload = torch.load(Path(adapter_path), map_location="cpu", weights_only=False)
    rank = int(payload["rank"])
    alpha = float(payload["alpha"])
    scope = str(payload["scope"])
    info = inject_lora_adapters(model, rank=rank, alpha=alpha, scope=scope)
    adapter_sd = {k: v.float() for k, v in payload["state_dict"].items()}
    missing, unexpected = model.load_state_dict(adapter_sd, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys in LoRA adapter: {unexpected[:5]}")
    n_merged = merge_lora_adapters(model) if merge else 0
    return {
        **info,
        "rank": rank,
        "alpha": alpha,
        "scope": scope,
        "loaded_tensors": len(adapter_sd),
        "merged_layers": n_merged,
    }


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked BCE + Dice loss for binary ink supervision."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * mask).sum() / mask.sum().clamp_min(1.0)
    probs = torch.sigmoid(logits) * mask
    tgt = target * mask
    inter = (probs * tgt).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + tgt.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


def estimate_gpu_vram_gb(
    total_params: int,
    trainable_params: int,
    batch_size: int = 4,
    tile_size: int = 256,
    grad_checkpoint: bool = True,
) -> dict[str, float]:
    """Conservative VRAM / unified RAM estimate for AMP FP16/BF16 training."""
    weights_mb = (total_params * 2.0) / (1024**2)
    train_state_mb = (trainable_params * 16.0) / (1024**2)
    stem_act_mb = (batch_size * 16 * 17 * tile_size * tile_size * 2 * 4) / (1024**2)
    unet_act_mb = (batch_size * 32 * tile_size * tile_size * 2 * (6 if grad_checkpoint else 18)) / (1024**2)
    overhead_mb = 450.0
    total_gb = (weights_mb + train_state_mb + stem_act_mb + unet_act_mb + overhead_mb) / 1024.0
    return {
        "weights_fp16_mb": round(weights_mb, 1),
        "trainable_adamw_mb": round(train_state_mb, 1),
        "activations_est_mb": round(stem_act_mb + unet_act_mb, 1),
        "total_vram_est_gb": round(total_gb, 2),
    }


def adapt_lora(
    model: Local3DStem2DUNet,
    train_patches: Sequence[dict[str, np.ndarray]],
    *,
    steps: int = 12,
    batch_size: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    rank: int = 8,
    alpha: float = 16.0,
    scope: str = "decoder_and_late_enc",
    device: str = "cpu",
    threads: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run lightweight Conv-LoRA fine-tuning on (stack_17, ink_2d, sup_2d) patches."""
    if not train_patches:
        raise ValueError("train_patches must be non-empty")

    dev_name = device.lower()
    if dev_name == "cpu":
        torch.set_num_threads(max(1, int(threads)))
    elif dev_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device='mps' requested, but MPS is unavailable")
    elif dev_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested, but CUDA is unavailable")

    torch.manual_seed(seed)
    info = inject_lora_adapters(model, rank=rank, alpha=alpha, scope=scope)
    dev = torch.device(dev_name)
    model.to(dev).train()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    use_amp = dev_name in ("mps", "cuda")
    amp_dtype = torch.float16
    bs = min(int(batch_size), len(train_patches))
    losses: list[float] = []

    for step in range(int(steps)):
        idx = np.random.default_rng(seed + step).choice(len(train_patches), size=bs, replace=False)
        xs = torch.from_numpy(
            np.stack([normalize_stack_zscore(train_patches[i]["stack_17"])[None] for i in idx])
        ).to(dev)
        ys = torch.from_numpy(
            np.stack([(train_patches[i]["ink_2d"] > 0).astype(np.float32)[None] for i in idx])
        ).to(dev)
        ms = torch.from_numpy(
            np.stack([(train_patches[i]["sup_2d"] > 0).astype(np.float32)[None] for i in idx])
        ).to(dev)

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev_name, dtype=amp_dtype):
                logits = model(xs)
                loss = bce_dice_loss(logits.float(), ys, ms)
        else:
            logits = model(xs)
            loss = bce_dice_loss(logits, ys, ms)
        loss.backward()
        opt.step()
        if dev_name == "mps":
            torch.mps.synchronize()
        losses.append(float(loss.item()))

    model.eval()
    return {
        **info,
        "steps": int(steps),
        "batch_size": bs,
        "device": dev_name,
        "train_loss_first": round(losses[0], 5),
        "train_loss_last": round(losses[-1], 5),
    }
