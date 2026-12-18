# vesuvius-lite

Fast CPU/MPS inference, zero-dependency Conv-LoRA fine-tuning, and ink sanity-check audits for public MIT Vesuvius Challenge 2.5D ink models.

All major community MIT 2.5D ink checkpoints share the exact same `Local3DStem2DUNet` (`scrollprize/ink_9um`) architecture (34.55M unique parameters), so one lightweight toolkit works drop-in across the ecosystem:

- `domenicor046/reader-v3` (`reader-v3.pth`)
- `domenicor046/reader-v4` (`reader-v4.pth`)
- `ruiconte/argus-v3` (`argus-v3.pth`)
- `domenicor046/scribble-pu` (`reader-pu-*.pth`)
- `scrollprize/ink_9um` (`step-075000.pth`)

## Highlights

- **2.1x-3.85x faster on CPU, 6.8x lower RAM, 7.2x smaller disk**: Export any public MIT `.pth` checkpoint to FP32 or Static INT8 QDQ ONNX (`36.3 MB` on disk, `~411 MB` peak RSS) and run Hann-windowed tiled streaming inference without needing PyTorch installed.
- **ARM64 CPU `bfloat16` guard**: PyTorch CPU `bfloat16` autocast hits a ~144x slower scalar `Conv3d` fallback on ARM64 CPUs (`47,475 ms` vs `329 ms` per `256x256` tile on Apple M5 Pro). `vesuvius-lite` warns and blocks this path automatically.
- **1.91 MB Conv-LoRA**: Adapt `Reader V3/V4` or `Argus V3` to a new scroll on a MacBook Pro (Apple Silicon MPS), 16 GB MacBook Air, free Colab T4, or 8 GB RTX GPU (`~1.15 GB` RAM/VRAM), then fold adapters into plain `nn.Conv2d` (max absolute logit difference `~5.7e-6` MPS / `~6.9e-6` CPU in the reported check) with zero inference overhead.
- **Model-agnostic ink sanity-check audits (`audit`)**: Pure `numpy`/`scipy`/`PIL` CLI (no GPU or PyTorch required) for `chiral-check`, `z2-check`, and `blank-fp-check`, including 4-panel diagnostic PNGs.

## Install

Requires Python 3.10+.

```bash
# Audit CLI only (pure numpy/scipy/PIL)
uv pip install .

# Full toolkit (PyTorch + ONNX Runtime)
uv pip install ".[all]"
```

Or run directly with `uv`:

```bash
uv run --extra all vesuvius-lite --help
```

## Quickstart

### 1. Export to FP32 and Static INT8 QDQ ONNX

```bash
vesuvius-lite export \
  --checkpoint argus-v3.pth \
  --out-fp32 argus_v3_fp32.onnx \
  --out-int8 argus_v3_int8_qdq.onnx \
  --calib-dir ./public_calib_patches/
```

Static INT8 QDQ automatically keeps the 3D `depth_fusion` stem, `ConvTranspose2d` layers, and final `1x1` ink head in FP32 to preserve faint 3D ink contrast.

### 2. Tiled Streaming Inference (CPU ONNX or Apple Silicon MPS)

```bash
# Fast CPU inference with ONNX INT8 (also writes reversed-Z map for chiral-check)
vesuvius-lite infer \
  --model argus_v3_int8_qdq.onnx \
  --input subvolume_17hw.npy \
  --out pred_fwd.png \
  --out-rev pred_rev.png \
  --threads 4 \
  --tile-size 256 \
  --stride 192
```

### 3. Conv-LoRA Scroll Adaptation & Conv2d Fold-Back

```bash
# Inspect parameter counts and VRAM budget
vesuvius-lite lora inspect --scope decoder_and_late_enc --rank 8

# Adapt on labeled .npz patches (cpu, mps, or cuda) and save 1.9 MB adapter + merged .pth
vesuvius-lite lora adapt \
  --checkpoint reader-v3.pth \
  --patches-dir ./train_patches/ \
  --out-adapter scroll_lora.pt \
  --out-merged reader_v3_adapted.pth \
  --device mps \
  --steps 200

# Or merge a saved adapter later
vesuvius-lite lora merge \
  --checkpoint reader-v3.pth \
  --adapter scroll_lora.pt \
  --out reader_v3_adapted.pth
```

### 4. Ink Sanity-Check Audits (`audit`)

Works on `.npy`, `.npz`, `.png`, and `.tif` outputs from any 2D, 2.5D, or 3D detector. Add `--json` before `audit` for machine-readable output (exit code `0` on PASS, `1` on FAIL).

```bash
# Chirality check: directional ink vs symmetric papyrus/bleed + 4-panel PNG
vesuvius-lite audit chiral-check \
  --fwd pred_fwd.png \
  --rev pred_rev.png \
  --compare model_b_chiral.png \
  --out-chiral clean_chiral.npy \
  --out-png chiral_diagnostic.png

# Z2 depth-polarity invariance check (3D models)
vesuvius-lite audit z2-check \
  --normal vol_normal.npy \
  --flipped vol_zflipped.npy \
  --unflip --z-axis 0 \
  --tol 1e-4

# Blank-papyrus false-positive control check (e.g. uninked Scroll 1 / PHerc1447 margins)
vesuvius-lite audit blank-fp-check \
  --pred blank_margin_pred.npy \
  --threshold-u8 64
```

## Benchmarks (Single M5 Pro / Argus V3 Fixture)

Measured on a single MacBook Pro / `ruiconte/argus-v3` fixture (Apple M5 Pro, 18 CPU cores, 20-core GPU, 48 GB unified memory). Split & tiling details for reproducibility: `16` public `PHerc0841` eval patches stitched into `4x (17, 256, 256)` single-tile inputs and one `(17, 512, 512)` mosaic (`256x256` tiles, stride `192`, Hann window); Static INT8 QDQ calibrated on `16` disjoint public `PHerc0814` patches. CPU runs capped at 4 threads.

### Single-Tile (`17 x 256 x 256`) Inference

| Backend | Latency (ms/tile) | Speedup | Peak RSS | Disk Size | Pearson `r` (prob) | Agree @0.5 | `PHerc0841` ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (CPU, 4T baseline) | 328.8 ms | 1.00x | 2,808.6 MB | 260.3 MB | 1.000000 | 100.00% | 0.80385 |
| PyTorch FP32 `channels_last` (CPU, 4T) | 351.2 ms | 0.94x | - | 260.3 MB | 1.000000 | 100.00% | 0.80385 |
| PyTorch BF16 Autocast (CPU, 4T)* | 47,474.8 ms | 0.01x | - | 260.3 MB | 0.999992 | 99.90% | - |
| **ONNX Runtime FP32 (CPU, 4T)** | **155.3 ms** | **2.12x** | **661.2 MB (-76.5%)** | **131.9 MB** | **1.000000** | **99.9996%** | **0.80385** |
| **ONNX Runtime Static INT8 QDQ (CPU, 4T)** | **154.3 ms** | **2.13x** | **410.9 MB (-85.4%)** | **36.3 MB (-86.1%)** | **0.997142** | **97.64%** | **0.80928** |
| **Apple Silicon MPS FP16 (M5 Pro GPU)** | **28.6 ms** | **8.86x** | unified | 260.3 MB | **1.000000** | **100.00%** | **0.80385** |

*\*ARM64 CPU `bfloat16` autocast triggers a 144x slower scalar `Conv3d` fallback in PyTorch.*

### Streaming Tiled Inference (`512 x 512` Public `PHerc0841` Mosaic, 4-Thread CPU)

| Mode | Wall Time | Speedup | Peak RSS | `PHerc0841` Mosaic AUC |
| :--- | :---: | :---: | :---: | :---: |
| Single-Shot PyTorch FP32 (`512x512`) | 6,125.6 ms | 1.00x | 2,809 MB | 0.72336 |
| **Tiled ONNX INT8 (`256x256`, stride `192`, Hann)** | **1,589.4 ms** | **3.85x** | **~411 MB** | **0.72098** |

### Conv-LoRA Budget (`Reader V3`, `batch=4`, `256x256`, FP16 AMP + Checkpointing)

| Adapter Recipe | Trainable Params | % of Base | FP16 Adapter File | Est. Unified RAM / VRAM |
| :--- | :---: | :---: | :---: | :---: |
| Full Fine-Tune (Baseline) | 34.55M | 100.00% | 65.89 MB | 1.64 GB |
| `decoder_only` (r=8) | 0.16M | 0.45% | 0.30 MB | 1.13 GB |
| `decoder_and_late_enc` (r=4) | 0.52M | 1.50% | 0.99 MB | 1.14 GB |
| **`decoder_and_late_enc` (r=8, recommended)** | **1.00M** | **2.90%** | **1.91 MB** | **1.15 GB** |
| `all_conv2d` (r=8) | 1.12M | 3.23% | 2.13 MB | 1.15 GB |

On Apple M5 Pro MPS (`decoder_and_late_enc`, `r=8`), 12 adaptation steps on public `PHerc0841` run at **`0.38 s/step`** (`val loss 0.5761 -> 0.5638`, held-out `ROC-AUC 0.7139 -> 0.7199`, `+0.0059`). Merging (`merge_lora_adapters`) folds all 41 `LoRAConv2d` layers into plain `nn.Conv2d` (max absolute logit difference `5.72e-6` on MPS / `6.91e-6` on CPU in the reported check).

## Tests

```bash
uv run pytest
```

## License

MIT License. Copyright (c) 2026 Archie Fox.
