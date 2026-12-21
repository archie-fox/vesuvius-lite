# vesuvius-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/archie-fox/vesuvius-lite/blob/main/notebooks/vesuvius_lite_quickstart.ipynb)
[![HF ONNX Hub](https://img.shields.io/badge/HuggingFace-vesuvius--lite--onnx-yellow.svg)](https://huggingface.co/archie-fox/vesuvius-lite-onnx)
[![Tests](https://img.shields.io/badge/pytest-64%20passed-brightgreen.svg)](#tests)

Fast CPU/MPS inference, jump-masked S3 OME-Zarr + `.tifxyz` streaming, zero-PyTorch multi-model INT8 ensembling, one-command `onesheet-bench-pairs` precision benchmarks (`bench`), First Letters verification cards (`verify`), GP2027 reserved-scroll firewall & GT disagreement audits (`gt-audit`), and Conv-LoRA fine-tuning for public MIT Vesuvius Challenge 2.5D ink models.

All major community MIT 2.5D ink checkpoints share the exact same `Local3DStem2DUNet` (`scrollprize/ink_9um`) architecture (34.55M unique parameters), so one lightweight toolkit works drop-in across the ecosystem:

- `domenicor046/reader-v3` (`reader-v3.pth`)
- `domenicor046/reader-v4` (`reader-v4.pth`)
- `ruiconte/argus-v3` (`argus-v3.pth`)
- `domenicor046/scribble-pu` (`reader-pu-*.pth`)
- `scrollprize/ink_9um` (`step-075000.pth`)

## Visual Showcase (Real Public Scrolls, Zero PyTorch CPU)

### 1. Zero-Calibration `DynConv` INT8 Fix (`PHerc0841 20260220213127`, `ink-9um`)

![DynConv INT8 vs Static QDQ on PHerc0841](assets/dynconv_before_after_0841.png)

*Reproduce all 40 FP32-vs-INT8 pairs on CPU in one command via `vesuvius-lite bench --fetch-bench`.*

### 2. Built-In First Letters Verification Card (`verify`, Public `PHerc0841`)

![First Letters verification card on PHerc0841](assets/verify_card_pherc0841.png)

*3-model `DynConv` ONNX ensemble (`argus-v3,reader-v3,reader-v4`) on 2-thread CPU (`3.58 s`, `640 MB` peak RSS): `PASS`, `1.87x` p99 / `3.31x` active chiral lift, `seam_grad_ratio = 1.00`.*

### 3. GP2027 `0/13` Firewall & Read-Only GT Disagreement Triage (`gt-audit`, Public `PHerc0814`)

![GT audit disagreement triage strip on PHerc0814](assets/gt_audit_pherc0814.png)

*`0/13` GP2027 reserved-scroll firewall PASS (`3.56 s` CPU, strictly read-only on GT), separating an interior unlabeled ink stroke (`2.34x` chiral lift, `1.52x` off-sheet lock, `0%` air void).*

## Highlights (v0.5.0)

- **Jump-masked, scale-aware, retry-hardened `.tifxyz` + S3 OME-Zarr streaming (`s3_stream.py`, `run`, `infer`, `ensemble`, `verify`)**: Masks `(0,0,0)` / `<= 0` invalid sentinel nodes AND wrap-jump cliffs (`|grad| > 2 * step`, `--mask-jumps` enabled by default) using strictly valid one-sided/central finite differences so mesh tears never corrupt surface normals or CT resampling. Reads `meta.json` `scale` (`--upsample-to-1vx` jump-safe bilinear/bicubic upsampling for `scale < 1` coarse VC3D/HerculeX sheets) and retries transient HTTP `429/5xx` & timeouts with exponential backoff while returning immediately on sparse `403/404` chunks.
- **One-command reproducible precision benchmark (`bench`)**: Downloads and SHA-256 verifies `onesheet-bench-pairs` (`--fetch-bench` or `--bench-dir`) and evaluates all 5 `DynConv` ONNX models in pure NumPy + ONNX Runtime (zero PyTorch), reporting equal-scroll AP, AP drop vs FP32, worst-chip AP delta, Pearson `r`, logit SQNR (dB), extra FPs @ 80% recall, median `ms/tile`, and `bench_report.json` + `bench_summary.md`.
- **1-click zero-auth Colab notebook (`notebooks/vesuvius_lite_quickstart.ipynb`)**: Runs `verify`, `gt-audit`, and `bench` on free Colab CPU or T4 in under 60 seconds with zero login and zero Google Drive.
- **Zero-calibration `DynConv` INT8 default (`export`, `run`, `ensemble`, `verify`)**: Quantizes 2D `Conv` layers via `DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 directly into `InstanceNorm2d` (no static cross-scroll activation clipping, zero calibration dataset required, `-0.38 MB` smaller files), while keeping `--quant-scope auto` FP32 decoder protection for `reader-v4`. Add `--avx2-safe` for symmetric 7-bit weights (`[-63, 63]`) on pre-VNNI x86 AVX2 CPUs.
- **Zero-PyTorch 1-command INT8 runner (`run`)**: Downloads pre-quantized `35.96-45.70 MB` `DynConv` INT8 ONNX models (`argus-v3`, `reader-v3`, `reader-v4`, `scribble-pu`, `ink-9um`) from [`archie-fox/vesuvius-lite-onnx`](https://huggingface.co/archie-fox/vesuvius-lite-onnx) via stdlib `urllib` with SHA-256 verification (no PyTorch or `huggingface_hub` required).
- **Multi-model INT8 ensemble + auto chiral mosaic (`ensemble`)**: Runs multiple INT8 ONNX models sequentially on CPU (`~708 MB` peak RSS, `1.62 s` for 4 models x fwd/rev on a `256x256` tile), optionally checks `--auto-polarity` using chiral asymmetry and stroke sharpness contrast, and writes per-model maps, the mean ensemble map, a side-by-side comparison mosaic PNG, and `run_record.json`.
- **Built-in First Letters verification card (`verify`) & GP2027 firewall / read-only GT triage (`gt-audit`)**: Computes chiral lift (0 deg vs 180 deg / depth reversal), `-8 / 0 / +8 vx` off-sheet bleed localization, 50%-overlap Hann tile-seam checks, `0/13` GP2027 top-1/3 compliance checks, and read-only GT disagreement triage strips.
- **Built-in `--antiflood` (`AF_Q75`) & ARM64 `bfloat16` guard**: Monotonic logit excess centering (`0.0000` within-patch ROC-AUC loss, >20x blank-sheet flood reduction) plus hard guard against PyTorch's ~144x slower ARM64 CPU `bfloat16` scalar `Conv3d` fallback.
- **1.91 MB lossless-merge Conv-LoRA (`lora`)**: Adapt `Reader V3/V4` or `Argus V3` on Apple Silicon MPS, Colab T4, or 8 GB RTX GPU (`~1.15 GB` RAM/VRAM), then fold adapters back into plain `nn.Conv2d` with zero inference overhead.

## Install

Requires Python 3.10+.

```bash
# Audit CLI only (pure numpy/scipy/PIL)
uv pip install .

# Zero-PyTorch ONNX INT8 + S3 OME-Zarr streaming + bench
uv pip install ".[onnx,stream]"

# Full toolkit (adds PyTorch for export & Conv-LoRA)
uv pip install ".[all]"
```

Or run directly with `uv`:

```bash
uv run --extra all vesuvius-lite --help
```

## Quickstart

### 1. Zero-PyTorch 1-Command Inference & Jump-Safe S3 Streaming (`run`)

```bash
# Local CT stack
vesuvius-lite run \
  --model argus-v3 \
  --input subvolume_17hw.npy \
  --out pred.png \
  --antiflood

# Direct S3/HTTP OME-Zarr v2 + jump-masked, scale-aware .tifxyz streaming
vesuvius-lite run \
  --model reader-v4 \
  --tifxyz ./segment.tifxyz \
  --zarr https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr \
  --layers 20 --step 1.0 --direction both \
  --mask-jumps --upsample-to-1vx \
  --out pred_fwd.png \
  --antiflood
```

Use `--no-mask-jumps` to disable wrap-jump masking, `--max-jump-vx <float>` to override the automatic `2.0 * median_step` jump threshold, or `--upsample-interp bicubic` for smooth Catmull-Rom upsampling on curved `scale < 1` HerculeX/VC3D sheets.

### 2. One-Command 40-Pair Precision Benchmark (`bench`)

```bash
vesuvius-lite bench \
  --models argus-v3,reader-v3,reader-v4,scribble-pu,ink-9um \
  --bench-dir ./onesheet-bench-pairs \
  --fetch-bench \
  --threads 4 \
  --out-dir ./bench_out
```

Downloads `onesheet-bench-pairs` (`v0.9.0`), verifies per-chip `ct_sha256` and `label_sha256`, evaluates all 5 models in zero-PyTorch CPU, and writes `bench_report.json` + `bench_summary.md`. You can also benchmark a local custom ONNX export against an official FP32 reference using `preset=/path/to/custom.onnx` (for example `--models ink-9um=./ink9um_avx2.onnx`).

### 3. Multi-Model INT8 Ensemble + Auto Chiral Mosaic (`ensemble`)

```bash
vesuvius-lite ensemble \
  --models argus-v3,reader-v3,reader-v4,scribble-pu \
  --input subvolume_17hw.npy \
  --out-dir ./ensemble_out \
  --auto-polarity \
  --antiflood \
  --threads 4
```

Also accepts `--tifxyz ... --zarr ...` (with `--mask-jumps` and `--upsample-to-1vx`) in place of `--input`. Saves per-model maps, `ensemble_prob.png`, `comparison_mosaic.png`, and `run_record.json`.

### 4. Export & Local Tiled Inference (`export`, `infer`)

```bash
# Export zero-calibration DynConv INT8 with automatic FP32 decoder guard (--quant-scope auto)
# Add --avx2-safe for 7-bit weights [-63, 63] on pre-VNNI x86 AVX2 CPUs
vesuvius-lite export \
  --checkpoint reader-v4.pth \
  --out-fp32 reader-v4-fp32.onnx \
  --out-int8 reader-v4-int8.onnx

# Tiled CPU inference from .npy/.npz or S3 OME-Zarr + .tifxyz
vesuvius-lite infer \
  --model reader-v4-int8.onnx \
  --tifxyz ./segment.tifxyz \
  --zarr ./local_volume.zarr \
  --layers 20 --step 1.0 --direction both \
  --out pred_fwd.png \
  --antiflood \
  --threads 4
```

### 5. Conv-LoRA Scroll Adaptation & Lossless Merge (`lora`)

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

### 6. First Letters Candidate Verification Card (`verify`)

```bash
# Full zero-PyTorch CPU verification on a surface volume (.npy, .npz, multi-page .tif, or slice dir)
vesuvius-lite verify \
  --models argus-v3,reader-v3,reader-v4 \
  --input surface_slab_33hw.npy \
  --depth-offset 8 \
  --tile-size 256 --tile-stride 128 \
  --out-dir ./verify_out

# Or verify a precomputed probability map directly
vesuvius-lite verify \
  --prob-map pred_fwd.png --prob-rev pred_rev.png \
  --prob-minus pred_m8.png --prob-plus pred_p8.png \
  --ct ct_mid.png \
  --out-dir ./verify_card_out
```

Outputs `verify_card.png`, `verify_report.json`, `ink_prob.png`, and `chiral_prob.png`. Add `--strict` to exit `1` unless `verdict == PASS`.

### 7. GP2027 Reserved-Scroll Firewall & GT Disagreement Audit (`gt-audit`)

Runs both as `vesuvius-lite gt-audit` and `vesuvius-lite audit --gt-audit` (or `vesuvius-lite audit gt-audit`). Exit code `0` on `0/13` firewall PASS, `1` if any GP2027 reserved scroll is violated. Official GT files are strictly read-only.

```bash
# Check a training manifest or dataset folder against the 13 official GP2027 reserved scrolls
vesuvius-lite gt-audit --firewall ./training_manifest.json ./dataset_dir/

# Full firewall + 3D/2D GT disagreement triage using public DynConv ONNX models
vesuvius-lite audit --gt-audit \
  --firewall ./training_manifest.json \
  --ct public_patch_33hw.npy \
  --gt public_gt_mask.npy \
  --models argus-v3,reader-v3,reader-v4 \
  --out-dir ./gt_audit_out
```

### 8. Ink Sanity-Check Audits (`audit`)

Add `--json` before `audit` for machine-readable output (exit code `0` on PASS, `1` on FAIL).

```bash
vesuvius-lite audit chiral-check --fwd pred_fwd.png --rev pred_rev.png --out-png chiral_diag.png
vesuvius-lite audit z2-check --normal vol_normal.npy --flipped vol_zflipped.npy --unflip --z-axis 0
vesuvius-lite audit blank-fp-check --pred blank_margin_pred.npy --threshold-u8 64
```

## Benchmarks (`DynConv` INT8, `onesheet-bench-pairs` 40-Pair Suite)

Evaluated across all 5 public MIT checkpoints x 8 multi-scroll chips (40 FP32-vs-INT8 pairs) from `onesheet-bench-pairs` with zero calibration data (`--quant-scope auto`). Replacing v0.3.0 Static QDQ with `DynConv` (`DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 into `InstanceNorm2d`) eliminates cross-scroll pre-`InstanceNorm2d` activation clipping:

- **`ink-9um` on `PHerc0841 20260220213127`**: extra FPs at 80% recall drop from **`+4,004`** (v0.3.0 Static QDQ) to **`-59`** vs FP32 (`8,038` vs `8,097`), AP delta flips `-0.03845 -> +0.00168`, Pearson `r` rises `0.9884 -> 0.9989`, logit SQNR jumps `16.77 -> 26.22 dB`.
- **All 5 models (40 pairs)**: **`0.9993` mean Pearson `r`** (up from `0.9962`), average equal-scroll AP delta improves `-0.00285 -> -0.00068`, `28.8-34.2 dB` mean logit SQNR, zero calibration required.

| Preset | File (`vesuvius-lite-onnx`) | Size | Resolved Scope | Mean AP Delta (v0.3.0 -> v0.3.1+) | Worst-Chip AP Delta | Mean Prob `r` | Mean Logit SQNR | `20260220213127` FP@80%rec (vs FP32) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `argus-v3` | `argus-v3-int8.onnx` | 35.96 MB | `all` | -0.00140 -> **-0.00139** | -0.00418 | **0.9996** | 31.01 dB | 2,178 (**-34**) |
| `reader-v3` | `reader-v3-int8.onnx` | 35.96 MB | `all` | -0.00193 -> **+0.00094** | -0.00231 | **0.9994** | 30.94 dB | 4,107 (**+10**) |
| `reader-v4` | `reader-v4-int8.onnx` | 45.70 MB | `encoder` (auto FP32 dec) | -0.00405 -> **-0.00188** | -0.01666 | **0.9997** | 34.23 dB | 2,594 (**-16**) |
| `scribble-pu` | `scribble-pu-int8.onnx` | 35.96 MB | `all` | -0.00294 -> **-0.00081** | -0.00367 | **0.9995** | 31.60 dB | 6,093 (**-53**) |
| `ink-9um` | `ink-9um-int8.onnx` | 35.96 MB | `all` | -0.00394 -> **-0.00026** | -0.00669 | **0.9982** | 28.78 dB | **8,038 (-59)** |

- **CPU runtime (Apple M5 Pro, 4T CPU)**: `~181 ms/tile` (`ink-9um` `DynConv`, vs `329 ms` PyTorch FP32); 4-model INT8 ensemble with `--auto-polarity --antiflood` runs in `~1.6-2.0 s` (`~708 MB` peak RSS, zero PyTorch).
- **Verification & GT-Audit (2T CPU, zero PyTorch)**: `verify` completes in `~3.6 s` (`~640 MB` RSS); `gt-audit` completes in `~3.4-3.6 s` (`0/13` GP2027 firewall PASS).
- **Conv-LoRA (`decoder_and_late_enc`, `r=8`, Apple M5 Pro MPS)**: `1.91 MB` FP16 adapter, `~1.15 GB` RAM/VRAM, `0.38 s/step`, lossless merge (`max abs logit diff = 5.72e-06`).

## Tests

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
```

`64 passed` (49 existing + 15 new tests covering jump-masked `.tifxyz` normals, `scale < 1` upsampling, HTTP 429/503 retries, `vesuvius-lite bench` scoring/fetch/SHA-256, Colab notebook JSON/AST validity, README assets, and zero-leak release hygiene).

## License

MIT License. Copyright (c) 2026 Archie Fox.
