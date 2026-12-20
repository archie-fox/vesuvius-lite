# vesuvius-lite

Fast CPU/MPS inference, direct S3 OME-Zarr + `.tifxyz` streaming, zero-PyTorch multi-model INT8 ensembling, Conv-LoRA fine-tuning, and ink sanity-check audits for public MIT Vesuvius Challenge 2.5D ink models.

All major community MIT 2.5D ink checkpoints share the exact same `Local3DStem2DUNet` (`scrollprize/ink_9um`) architecture (34.55M unique parameters), so one lightweight toolkit works drop-in across the ecosystem:

- `domenicor046/reader-v3` (`reader-v3.pth`)
- `domenicor046/reader-v4` (`reader-v4.pth`)
- `ruiconte/argus-v3` (`argus-v3.pth`)
- `domenicor046/scribble-pu` (`reader-pu-*.pth`)
- `scrollprize/ink_9um` (`step-075000.pth`)

## Highlights (v0.3.0)

- **Zero-PyTorch 1-command INT8 runner (`run`)**: Downloads pre-quantized `36-46 MB` Static INT8 QDQ ONNX models (`argus-v3`, `reader-v3`, `reader-v4`, `scribble-pu`, `ink-9um`) via stdlib `urllib` (no PyTorch or `huggingface_hub` required) and caches them locally.
- **Direct S3/HTTP/local OME-Zarr v2 + `.tifxyz` streaming**: Pure Python + `urllib` + `numcodecs` + `tifffile` + `numpy` (no `s3fs`, `zarr`, or PyTorch). Streams only the bounding chunks touched by `x.tif, y.tif, z.tif` through a bounded LRU chunk cache (`< 512 MB` RAM), extracts the normal-offset slab (`--layers`, `--step`, `--direction forward|reverse|both`), and runs Hann-windowed ONNX INT8 tiled inference.
- **Multi-model INT8 ensemble + auto chiral mosaic (`ensemble`)**: Runs multiple INT8 ONNX models sequentially on CPU (`~708 MB` peak RSS, `1.62 s` for 4 models x fwd/rev on a `256x256` tile), optionally checks `--auto-polarity` using chiral asymmetry and stroke sharpness contrast, and writes per-model maps, the mean ensemble map, a side-by-side comparison mosaic PNG, and `run_record.json`.
- **Built-in `--antiflood` (`AF_Q75`)**: Monotonic logit excess centering (`z_out = z - max(0, q75(z) - thr)`, default `thr = -2.0`) with `0.0000` within-patch ROC-AUC loss while slashing OOD blank-sheet flooding >20x.
- **2.1x-3.85x faster on CPU, 6.8x lower RAM, 7.2x smaller disk**: Export any public MIT `.pth` checkpoint to FP32 or Static INT8 QDQ ONNX (`--quant-scope auto` automatically keeps `shared_decoder` in FP32 for high-range decoders like Reader V4).
- **ARM64 CPU `bfloat16` guard**: Blocks PyTorch CPU `bfloat16` autocast, which hits a ~144x slower scalar `Conv3d` fallback on ARM64 CPUs.
- **1.91 MB lossless-merge Conv-LoRA**: Adapt `Reader V3/V4` or `Argus V3` on Apple Silicon MPS, Colab T4, or 8 GB RTX GPU (`~1.15 GB` RAM/VRAM), then fold adapters back into plain `nn.Conv2d` with zero inference overhead.
- **Model-agnostic ink audits (`audit`)**: Pure `numpy`/`scipy`/`PIL` CLI for `chiral-check`, `z2-check`, and `blank-fp-check`.

## Install

Requires Python 3.10+.

```bash
# Audit CLI only (pure numpy/scipy/PIL)
uv pip install .

# Zero-PyTorch ONNX INT8 + S3 OME-Zarr streaming
uv pip install ".[onnx,stream]"

# Full toolkit (adds PyTorch for export & Conv-LoRA)
uv pip install ".[all]"
```

Or run directly with `uv`:

```bash
uv run --extra all vesuvius-lite --help
```

## Quickstart

### 1. Zero-PyTorch 1-Command Inference (`run`)

```bash
# Local CT stack
vesuvius-lite run \
  --model argus-v3 \
  --input subvolume_17hw.npy \
  --out pred.png \
  --antiflood

# Direct S3/HTTP OME-Zarr v2 + .tifxyz surface streaming
vesuvius-lite run \
  --model reader-v4 \
  --tifxyz ./segment.tifxyz \
  --zarr https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr \
  --layers 20 --step 1.0 --direction both \
  --out pred_fwd.png \
  --antiflood
```

### 2. Multi-Model INT8 Ensemble + Auto Chiral Mosaic (`ensemble`)

```bash
vesuvius-lite ensemble \
  --models argus-v3,reader-v3,reader-v4,scribble-pu \
  --input subvolume_17hw.npy \
  --out-dir ./ensemble_out \
  --auto-polarity \
  --antiflood \
  --threads 4
```

Also accepts `--tifxyz ... --zarr ...` in place of `--input`. Saves per-model maps, `ensemble_prob.png`, `comparison_mosaic.png`, and `run_record.json`.

### 3. Export & Local Tiled Inference (`export`, `infer`)

```bash
# Export with automatic FP32 decoder guard (--quant-scope auto)
vesuvius-lite export \
  --checkpoint reader-v4.pth \
  --out-fp32 reader_v4_fp32.onnx \
  --out-int8 reader_v4_int8_qdq.onnx \
  --calib-dir ./public_calib_patches/

# Tiled CPU inference from .npy/.npz or S3 OME-Zarr + .tifxyz
vesuvius-lite infer \
  --model reader_v4_int8_qdq.onnx \
  --tifxyz ./segment.tifxyz \
  --zarr ./local_volume.zarr \
  --layers 20 --step 1.0 --direction both \
  --out pred_fwd.png \
  --antiflood \
  --threads 4
```

### 4. Conv-LoRA Scroll Adaptation & Lossless Merge (`lora`)

```bash
vesuvius-lite lora inspect --scope decoder_and_late_enc --rank 8

vesuvius-lite lora adapt \
  --checkpoint reader-v3.pth \
  --patches-dir ./train_patches/ \
  --out-adapter scroll_lora.pt \
  --out-merged reader_v3_adapted.pth \
  --device mps \
  --steps 200

vesuvius-lite lora merge \
  --checkpoint reader-v3.pth \
  --adapter scroll_lora.pt \
  --out reader_v3_adapted.pth
```

### 5. Ink Sanity-Check Audits (`audit`)

Add `--json` before `audit` for machine-readable output (exit code `0` on PASS, `1` on FAIL).

```bash
vesuvius-lite audit chiral-check --fwd pred_fwd.png --rev pred_rev.png --out-png chiral_diag.png
vesuvius-lite audit z2-check --normal vol_normal.npy --flipped vol_zflipped.npy --unflip --z-axis 0
vesuvius-lite audit blank-fp-check --pred blank_margin_pred.npy --threshold-u8 64
```

## Benchmarks (Apple M5 Pro, 4-Thread CPU)

Measured on 16 real public `PHerc0841` patches stitched into `4x (17, 256, 256)` tiles; Static INT8 QDQ calibrated on disjoint public `PHerc0814` patches.

### Pre-Quantized MIT ONNX Suite (`--quant-scope auto`)

| Preset | Size | Resolved Scope | Pearson `r` (FP32 vs INT8) | Agree @0.5 | `PHerc0841` ROC-AUC (FP32 -> INT8) | CPU 4T Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `argus-v3` | 36.34 MB | `all` | 0.9974 | 97.40% | 0.8062 -> 0.8040 | 145.3 ms/tile |
| `reader-v3` | 36.34 MB | `all` | 0.9949 | 96.89% | 0.8027 -> 0.8019 | 139.7 ms/tile |
| `reader-v4` | 46.05 MB | `encoder` (auto FP32 dec) | 0.9979 | 99.01% | 0.7831 -> 0.7937 | 146.4 ms/tile |
| `scribble-pu` | 36.34 MB | `all` | 0.9907 | 97.70% | 0.7791 -> 0.7828 | 152.8 ms/tile |
| `ink-9um` | 36.34 MB | `all` | 0.9862 | 96.39% | 0.7800 -> 0.7821 | 147.9 ms/tile |

- **4-model INT8 ensemble (`argus-v3,reader-v3,reader-v4,scribble-pu`) with `--auto-polarity --antiflood`** on a real `256x256` `PHerc0841` tile: **`1.62 s` total wall time**, **`707.9 MB` peak RSS**, zero PyTorch, auto-flagged `forward_reading_side` (`ratio = 1.53x`, `sharpness_ratio = 1.72x`).
- **Tiled streaming (`512x512` `PHerc0841` mosaic, 4T CPU)**: `1,589 ms` vs `6,126 ms` PyTorch FP32 (**3.85x faster**, `~411 MB` vs `2,809 MB` peak RSS).
- **Conv-LoRA (`decoder_and_late_enc`, `r=8`, Apple M5 Pro MPS)**: `1.91 MB` FP16 adapter, `~1.15 GB` RAM/VRAM, `0.38 s/step`, lossless merge (`max abs logit diff = 5.72e-06`).

## Tests

```bash
OMP_NUM_THREADS=4 uv run pytest
```

## License

MIT License. Copyright (c) 2026 Archie Fox.
