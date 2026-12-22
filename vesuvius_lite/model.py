"""Standalone MIT loader for public Vesuvius 2.5D ink detection models.

Drop-in compatible (strict=True) with public MIT checkpoints sharing the
scrollprize/ink_9um Local3DStem2DUNet architecture (34.55M unique parameters):
  - Rectina M4/M5/M6 (evilaliv3/rectina, m4/m5/m6 checkpoints)
  - Reader V3   (domenicor046/reader-v3, reader-v3.pth)
  - Reader V4   (domenicor046/reader-v4, reader-v4.pth)
  - Argus V3    (ruiconte/argus-v3, argus-v3.pth)
  - ScribblePU  (domenicor046/scribble-pu, reader-pu-*.pth)
  - ink_9um     (scrollprize/ink_9um, step-075000.pth)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

PUBLIC_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "reader-v3": {
        "repo": "domenicor046/reader-v3",
        "filename": "reader-v3.pth",
        "license": "MIT",
        "input_depth": 17,
        "stem_channels": 16,
    },
    "reader-v4": {
        "repo": "domenicor046/reader-v4",
        "filename": "reader-v4.pth",
        "license": "MIT",
        "input_depth": 17,
        "stem_channels": 16,
    },
    "argus-v3": {
        "repo": "ruiconte/argus-v3",
        "filename": "argus-v3.pth",
        "license": "MIT",
        "input_depth": 17,
        "stem_channels": 16,
    },
    "scribble-pu": {
        "repo": "domenicor046/scribble-pu",
        "filename": "reader-pu-bhand.pth",
        "license": "MIT",
        "input_depth": 17,
        "stem_channels": 16,
    },
    "ink_9um": {
        "repo": "scrollprize/ink_9um",
        "filename": "step-075000.pth",
        "license": "MIT",
        "input_depth": 17,
        "stem_channels": 16,
    },
    "rectina-m4": {
        "repo": "evilaliv3/rectina",
        "filename": "m4/ckpt_020000.pth",
        "license": "MIT",
        "author": "Giovanni Pellerano",
        "input_depth": 17,
        "stem_channels": 16,
        "recommended_tile_size": 256,
        "recommended_norm": "robust_mad",
    },
    "rectina-m5": {
        "repo": "evilaliv3/rectina",
        "filename": "m5/ckpt_040000.pth",
        "license": "MIT",
        "author": "Giovanni Pellerano",
        "input_depth": 17,
        "stem_channels": 16,
        "recommended_tile_size": 128,
        "recommended_norm": "robust_mad",
    },
    "rectina-m6": {
        "repo": "evilaliv3/rectina",
        "filename": "m6/ckpt_020000.pth",
        "license": "MIT",
        "author": "Giovanni Pellerano",
        "input_depth": 17,
        "stem_channels": 16,
        "recommended_tile_size": 384,
        "recommended_norm": "robust_mad",
    },
}


class _ConvDropoutNormReLU2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        conv_bias: bool = True,
        use_norm: bool = True,
        use_nonlin: bool = True,
    ) -> None:
        super().__init__()
        ops: list[nn.Module] = []
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            dilation=1,
            bias=conv_bias,
        )
        ops.append(self.conv)
        if use_norm:
            self.norm = nn.InstanceNorm2d(out_channels, eps=1e-5, affine=True)
            ops.append(self.norm)
        if use_nonlin:
            self.nonlin = nn.LeakyReLU(negative_slope=1e-2, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class _StackedConvBlocks2d(nn.Module):
    def __init__(
        self,
        num_convs: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        initial_stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        convs = [
            _ConvDropoutNormReLU2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
                use_norm=True,
                use_nonlin=True,
            )
        ]
        for _ in range(1, num_convs):
            convs.append(
                _ConvDropoutNormReLU2d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                    use_norm=True,
                    use_nonlin=True,
                )
            )
        self.convs = nn.Sequential(*convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _BasicBlockD2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = _ConvDropoutNormReLU2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            conv_bias=conv_bias,
            use_norm=True,
            use_nonlin=True,
        )
        self.conv2 = _ConvDropoutNormReLU2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            conv_bias=conv_bias,
            use_norm=True,
            use_nonlin=False,
        )
        self.nonlin2 = nn.LeakyReLU(negative_slope=1e-2, inplace=True)

        has_stride = stride != 1
        requires_proj = in_channels != out_channels
        if has_stride or requires_proj:
            ops: list[nn.Module] = []
            if has_stride:
                ops.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            if requires_proj:
                ops.append(
                    _ConvDropoutNormReLU2d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        stride=1,
                        conv_bias=False,
                        use_norm=True,
                        use_nonlin=False,
                    )
                )
            self.skip: nn.Module | None = nn.Sequential(*ops)
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        out = self.conv2(self.conv1(x))
        return self.nonlin2(out + residual)


class _StackedResidualBlocks2d(nn.Module):
    def __init__(
        self,
        n_blocks: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        initial_stride: int = 1,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        blocks = [
            _BasicBlockD2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
            )
        ]
        for _ in range(1, n_blocks):
            blocks.append(
                _BasicBlockD2d(
                    out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class _ResEncoder2d(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        kernel_size: int = 3,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.stem = _StackedConvBlocks2d(
            num_convs=1,
            in_channels=in_channels,
            out_channels=features_per_stage[0],
            kernel_size=kernel_size,
            initial_stride=1,
            conv_bias=conv_bias,
        )
        cur_ch = features_per_stage[0]
        stages = []
        for f, nb, st in zip(features_per_stage, n_blocks_per_stage, strides):
            stages.append(
                _StackedResidualBlocks2d(
                    n_blocks=nb,
                    in_channels=cur_ch,
                    out_channels=f,
                    kernel_size=kernel_size,
                    initial_stride=st,
                    conv_bias=conv_bias,
                )
            )
            cur_ch = f
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _ConvDecoder2d(nn.Module):
    def __init__(
        self,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage: tuple[int, ...] = (1, 1, 1, 1, 1),
        kernel_size: int = 3,
        conv_bias: bool = True,
    ) -> None:
        super().__init__()
        n_stages_enc = len(features_per_stage)
        stages = []
        transpconvs = []
        for s in range(1, n_stages_enc):
            in_below = features_per_stage[-s]
            out_skip = features_per_stage[-(s + 1)]
            st = strides[-s]
            transpconvs.append(
                nn.ConvTranspose2d(
                    in_below, out_skip, kernel_size=st, stride=st, bias=conv_bias
                )
            )
            stages.append(
                _StackedConvBlocks2d(
                    num_convs=n_conv_per_stage[s - 1],
                    in_channels=2 * out_skip,
                    out_channels=out_skip,
                    kernel_size=kernel_size,
                    initial_stride=1,
                    conv_bias=conv_bias,
                )
            )
        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            x = torch.cat((x, skips[-(s + 2)]), dim=1)
            x = self.stages[s](x)
        return x


class _UNet2DMultiTaskBody(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: tuple[int, ...] = (1, 1, 1, 1, 1),
    ) -> None:
        super().__init__()
        self.shared_encoder = _ResEncoder2d(
            in_channels=in_channels,
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
        )
        self.shared_decoder = _ConvDecoder2d(
            features_per_stage=features_per_stage,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage_decoder,
        )
        self.task_heads = nn.ModuleDict(
            {"ink": nn.Conv2d(features_per_stage[0], 1, kernel_size=1, bias=True)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.shared_encoder(x)
        feats = self.shared_decoder(skips)
        return self.task_heads["ink"](feats)


class _LocalDepthFusionStem(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.channels = int(channels)
        self.features = nn.Sequential(
            nn.Conv3d(1, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(self.channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )
        self.attention_logits = nn.Conv3d(self.channels, 1, kernel_size=1)

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        feats = self.features(image_bczyx)
        weights = torch.softmax(self.attention_logits(feats).float(), dim=2)
        attn_pooled = (feats * weights.to(feats.dtype)).sum(dim=2)
        max_pooled = feats.amax(dim=2)
        return torch.cat([attn_pooled, max_pooled], dim=1)


class Local3DStem2DUNet(nn.Module):
    """Standalone MIT Local3DStem2DUNet returning raw ink logits [B, 1, H, W]."""

    def __init__(
        self,
        input_depth: int = 17,
        stem_channels: int = 16,
        features_per_stage: tuple[int, ...] = (32, 64, 128, 256, 320, 320),
        n_blocks_per_stage: tuple[int, ...] = (1, 3, 4, 6, 6, 6),
        strides: tuple[int, ...] = (1, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.input_depth = int(input_depth)
        self.stem_channels = int(stem_channels)
        if n_conv_per_stage_decoder is None:
            n_conv_per_stage_decoder = tuple(1 for _ in range(len(features_per_stage) - 1))
        self.network = _UNet2DMultiTaskBody(
            in_channels=2 * int(stem_channels),
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            strides=strides,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
        )
        self.depth_fusion = _LocalDepthFusionStem(channels=int(stem_channels))

    def forward(self, image_bczyx: torch.Tensor) -> torch.Tensor:
        fused = self.depth_fusion(image_bczyx)
        return self.network(fused)


# Backwards-compatible alias
PublicInk2p5DReader = Local3DStem2DUNet


def load_public_reader(
    ckpt_path: str | Path,
    *,
    input_depth: int = 17,
    stem_channels: int = 16,
    strict: bool = True,
) -> Local3DStem2DUNet:
    """Load any public MIT ink_9um checkpoint (Rectina M4/M5/M6, Reader V3/V4, Argus V3, ScribblePU, ink_9um)."""
    p = Path(ckpt_path)
    if p.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading .safetensors checkpoints requires `safetensors` (`uv pip install safetensors`)."
            ) from exc
        sd = load_file(str(p), device="cpu")
    else:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    model = Local3DStem2DUNet(input_depth=input_depth, stem_channels=stem_channels)
    model.load_state_dict(sd, strict=strict)
    model.eval()
    return model


def count_unique_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Count unique parameters (deduplicating shared conv/all_modules references)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total


def normalize_stack_zscore(stack_dhw: np.ndarray) -> np.ndarray:
    """Standard per-tile z-score normalization used by Reader V3/V4 and Argus V3."""
    x = stack_dhw.astype(np.float32, copy=False)
    mean = float(x.mean())
    std = float(x.std())
    return (x - mean) / max(std, 1e-6)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for numpy arrays."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
