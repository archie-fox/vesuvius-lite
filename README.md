# vesuvius-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/archie-fox/vesuvius-lite/blob/main/notebooks/vesuvius_lite_quickstart.ipynb)
[![HF ONNX Hub](https://img.shields.io/badge/HuggingFace-vesuvius--lite--onnx-yellow.svg)](https://huggingface.co/archie-fox/vesuvius-lite-onnx)
[![Tests](https://img.shields.io/badge/pytest-71%20passed-brightgreen.svg)](#tests)

Zero-PyTorch CPU toolkit for Vesuvius Challenge ink detection: audit any 3D ink prediction volume in `< 1 s` (`audit-pred`), run all 5 public MIT 2.5D ink models directly from S3 OME-Zarr + `.tifxyz` on a laptop (`run`, `ensemble`), reproduce the 40-pair INT8 precision benchmark in 1 command (`bench`), verify candidates (`verify`, `gt-audit`), and adapt models with `1.91 MB` lossless-merge Conv-LoRA (`lora`).

| Workflow | Command | Needs PyTorch? | Built for |
| :--- | :--- | :---: | :--- |
| **3D Ink Prediction Audit + Plate** | `vesuvius-lite audit-pred` | No | Jan 10 `$150K` 3D Ink competitors & judges (`±8 vx` bleed, `Z2`, crack FPs, tile seams, papyrology plate) |
| **1-Command CPU / S3 Inference** | `vesuvius-lite run` / `ensemble` | No | Running `argus-v3`, `reader-v3/v4`, `scribble-pu`, `ink-9um` (`36-46 MB` `DynConv` INT8) on CPU |
| **40-Pair Precision Benchmark** | `vesuvius-lite bench --fetch-bench` | No | Reproducing `onesheet-bench-pairs` FP32-vs-INT8 metrics with SHA-256 verification |
| **Verification & GP2027 Firewall** | `vesuvius-lite verify` / `gt-audit` | No | First Letters chiral/off-sheet cards, `0/13` reserved-scroll compliance, read-only GT triage |
| **INT8 Export & Conv-LoRA** | `vesuvius-lite export` / `lora` | Yes | Zero-calib `DynConv` ONNX export + `1.91 MB` laptop MPS/T4 fine-tuning |

All five major public MIT 2.5D ink checkpoints share the exact same `Local3DStem2DUNet` (`scrollprize/ink_9um`) architecture (34.55M unique parameters): `ruiconte/argus-v3`, `domenicor046/reader-v3`, `domenicor046/reader-v4`, `domenicor046/scribble-pu`, and `scrollprize/ink_9um`.

## Visual Showcase (Zero PyTorch CPU)

### 1. New in v0.6.0: 3D Ink Prediction Diagnostic & Papyrology Plate (`audit-pred`, `< 0.6 s` CPU)

Audit any 3D ink prediction volume (`.tif`, `.npy`, `.npz`, `.zarr`, or slice dir) with optional CT volume and Z-flipped control before submitting to the Jan 10 3D Ink Prize. Catches `±8 vx` cross-ply bleed, `Z2` flip inconsistency, CT air-crack/void-rim false positives, 50%-overlap periodic tile seams, and saturation/floor-flood calibration bugs in one command:

![3D ink prediction audit PASS showcase](assets/audit_pred_pass_showcase.png)

*Single synthetic curved-sheet 3D fixture (`64x256x256`, `8.0 um/vx`, `0.51 s` on 2T CPU): `PASS`, `62.4x` `±6..10 vx` suppression (`FWHM = 3.1 vx`), `Z2 = 0.00e+00`, `0.0%` CT crack FPs, `seam_grad_ratio = 0.99x`.*

![3D ink prediction audit FAIL showcase](assets/audit_pred_fail_showcase.png)

*Same synthetic CT fixture with classic 3D bugs (`0.45 s` CPU): `FAIL` catches `±8 vx` cross-ply ghosting (`1.25x` suppression, `FWHM = 12.9 vx`), CT delamination crack FPs (`84.0%` of top-1% ink, `48.7x` enrichment), unblended 64-px tile seams (`grad_ratio = 5.89x`), and flooded floor (`p50 = 0.252`).*

### 2. Zero-Calibration `DynConv` INT8 Fix (Single-Chip Stress Test: `PHerc0841 20260220213127`, `ink-9um`)

![DynConv INT8 vs Static QDQ on PHerc0841](assets/dynconv_before_after_0841.png)

*Single-chip `PHerc0841` stress fixture from `@lazyyboyyy`'s `onesheet-bench-pairs` (independently replicated on CPU by `@jamiejmann`, see below). Reproduce all 40 FP32-vs-INT8 pairs on CPU in one command via `vesuvius-lite bench --fetch-bench`.*

### 3. Built-In First Letters Verification Card (`verify`, Single-Fixture Public `PHerc0841`)

![First Letters verification card on PHerc0841](assets/verify_card_pherc0841.png)

*Single-fixture `PHerc0841` 17-layer chip, 3-model `DynConv` ONNX ensemble (`argus-v3,reader-v3,reader-v4`) on 2T CPU (`~3.6-4.5 s`, `< 710 MB` peak RSS): `PASS`, `1.87x` p99 / `3.31x` active chiral lift, `seam_grad_ratio = 1.00`, and `bleed=N/A (depth<21)` guard on shallow `< 21`-slice chips.*

### 4. GP2027 `0/13` Firewall & Read-Only GT Disagreement Triage (`gt-audit`, Single-Fixture Public `PHerc0814`)

![GT audit disagreement triage strip on PHerc0814](assets/gt_audit_pherc0814.png)

*Single-fixture `PHerc0814` 33-layer slab (`0/13` GP2027 reserved-scroll firewall PASS, strictly read-only on GT), isolating an interior unlabeled ink stroke (`2.34x` chiral lift, `1.52x` off-sheet lock, `0%` air void).*

## What's New in v0.6.0

- **3D ink prediction auditor & papyrology plate renderer (`audit-pred` / `audit pred`)**: Pure NumPy/SciPy/Pillow (`0` PyTorch) CLI supporting `.tif`, `.npy`, `.npz`, `.zarr` (including `--crop-zyx`), and slice folders. Runs 4 automated gates (`±6..10 vx` cross-ply bleed + depth FWHM, `Z2` flip-consistency + depth symmetry, CT air-crack/void-rim FP enrichment, and 3D periodic tile-seam + saturation/blank-floor checks) and renders a 6-panel White-on-Black Papyrology Plate + Orthogonal XZ/YZ Cross-Section PNG in `~0.5 s` on 2T CPU.
- **Short-stack off-sheet bleed guard & dynamic `v0.6.0` cards**: `verify` now reports `bleed=N/A (depth<21)` and `loc=N/A` on shallow `< 21`-layer chips (where `±8 vx` cannot clear a single wrap without edge-padding) instead of displaying misleading edge-padded bleed percentages beside a green `PASS` badge, and both `verify` and `gt-audit` cards render dynamic `v0.6.0` banners.
- **Multi-page 3D TIFF & tile-seam bugfixes**: Fixed `audit.load_array()` to read all slices of multi-page 3D `.tif` volumes via `tifffile`/`ImageSequence` instead of frame 0 only, and fixed `verify.compute_tile_seam_score()` so real tile seams are never masked when `stride <= tile_size // 2`.
- **Clean CI & 0-lint hygiene**: Added Ruff config + GitHub Actions CI (`ruff check` + `pytest`, 71 passing tests, 0 warnings from linter).
- **Retains all v0.5.0 capabilities**: Jump-masked scale-aware `.tifxyz` + retry-hardened S3 OME-Zarr streaming, zero-calibration `DynConv` INT8 default (`--avx2-safe` 7-bit option + auto FP32 decoder guard for `reader-v4`), 1-command `bench --fetch-bench`, `verify`, `gt-audit`, `AF_Q75` antiflood, ARM64 `bfloat16` guard, and `1.91 MB` lossless-merge Conv-LoRA.

## Install

Requires Python 3.10+. Zero PyTorch needed for `audit-pred`, `run`, `ensemble`, `bench`, `verify`, and `gt-audit`:

```bash
# Direct zero-clone install (recommended: audit-pred + ONNX INT8 + S3 Zarr streaming)
uv pip install "vesuvius-lite[onnx,stream] @ git+https://github.com/archie-fox/vesuvius-lite.git@v0.6.0"

# Audit CLI only (pure numpy/scipy/PIL, zero ONNX/PyTorch)
uv pip install "vesuvius-lite @ git+https://github.com/archie-fox/vesuvius-lite.git@v0.6.0"

# From a local clone (full toolkit including PyTorch for export & Conv-LoRA)
git clone https://github.com/archie-fox/vesuvius-lite.git && cd vesuvius-lite
uv sync --extra all
```

## Quickstart

### 1. Audit Any 3D Ink Prediction Volume & Render Papyrology Plate (`audit-pred`)

```bash
# Audit a 3D ink prediction (.tif/.npy/.npz/.zarr) with optional CT & Z-flipped control
vesuvius-lite audit-pred \
  --pred pred_3d.tif \
  --ct ct_8um.tif \
  --pred-zflip pred_3d_zflip.tif \
  --voxel-um 8.0 \
  --out-dir ./audit_pred_out

# Crop a region directly from a large local or remote OME-Zarr v2 volume
vesuvius-lite audit-pred \
  --pred ./pred_volume.zarr \
  --ct ./ct_volume.zarr \
  --crop-zyx 256,512,512 \
  --crop-size 64,256,256 \
  --tile-size 128 --tile-stride 64 \
  --out-dir ./audit_zarr_out
```

Writes `audit_plate.png` and `audit_pred_report.json`. Returns exit code `0` on `PASS`/`WARN`, `1` on `FAIL` (pass `--strict` to also fail on `WARN`). Also available as `vesuvius-lite audit pred`.

### 2. Zero-PyTorch 1-Command Inference & Jump-Safe S3 Streaming (`run`)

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

### 3. One-Command 40-Pair Precision Benchmark (`bench`)

```bash
vesuvius-lite bench \
  --models argus-v3,reader-v3,reader-v4,scribble-pu,ink-9um \
  --bench-dir ./onesheet-bench-pairs \
  --fetch-bench \
  --threads 4 \
  --out-dir ./bench_out
```

Downloads `onesheet-bench-pairs` (`v0.9.0`), verifies per-chip `ct_sha256` and `label_sha256`, evaluates all 5 models in zero-PyTorch CPU, and writes `bench_report.json` + `bench_summary.md`. Benchmark a custom local export via `preset=/path/to/custom.onnx`.

### 4. Multi-Model INT8 Ensemble + Auto Chiral Mosaic (`ensemble`)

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

### 5. Export & Local Tiled Inference (`export`, `infer`)

```bash
# Zero-calibration DynConv INT8 with automatic FP32 decoder guard (--quant-scope auto)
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

### 6. Conv-LoRA Scroll Adaptation & Lossless Merge (`lora`)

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

### 7. First Letters Verification Card (`verify`) & GP2027 GT Audit (`gt-audit`)

```bash
# Zero-PyTorch CPU verification card (chiral lift + -8/0/+8 off-sheet + Hann seams)
vesuvius-lite verify \
  --models argus-v3,reader-v3,reader-v4 \
  --input surface_slab_33hw.npy \
  --depth-offset 8 \
  --tile-size 256 --tile-stride 128 \
  --out-dir ./verify_out

# GP2027 0/13 reserved-scroll firewall + read-only GT disagreement triage
vesuvius-lite gt-audit \
  --firewall ./training_manifest.json \
  --ct public_patch_33hw.npy \
  --gt public_gt_mask.npy \
  --models argus-v3,reader-v3,reader-v4 \
  --out-dir ./gt_audit_out
```

Standalone pairwise checks remain available under `vesuvius-lite audit {chiral-check,z2-check,blank-fp-check,gt-audit,pred}`. Add `--json` before any subcommand for machine-readable output.

## Benchmarks (`DynConv` INT8 & Independent Community Replication)

### 40-Pair Suite (`@lazyyboyyy`'s `onesheet-bench-pairs`, Apple M5 Pro ARM64 CPU)

Evaluated across all 5 public MIT checkpoints x 8 multi-scroll chips (40 FP32-vs-INT8 pairs) from `@lazyyboyyy`'s `onesheet-bench-pairs` with zero calibration data (`--quant-scope auto`). Replacing v0.3.0 Static QDQ with `DynConv` (`DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 into `InstanceNorm2d`) eliminates cross-scroll pre-`InstanceNorm2d` activation clipping:

- **Single-chip stress fixture (`ink-9um` on `PHerc0841 20260220213127`)**: extra FPs at 80% recall drop from **`+4,004`** (supplied v0.3.0 Static QDQ) to **`-59`** vs FP32 (`8,038` vs `8,097` on ARM64), AP delta flips `-0.03845 -> +0.00168`, Pearson `r` rises `0.9884 -> 0.9989`, and logit SQNR jumps **`16.77 -> 26.22 dB`** (`+9.45 dB`; ARM64 v0.3.0 baseline was `17.29 dB` / `+2,455` FPs).
- **All 5 models (40 pairs)**: **`0.9993` mean Pearson `r`** (up from `0.9962`), average equal-scroll AP delta improves `-0.00285 -> -0.00068`, `28.8-34.2 dB` mean logit SQNR, zero calibration required.

| Preset | Size | Scope | Mean AP Delta (`v0.3.0 -> DynConv`) | Worst-Chip Delta | Mean `r` | Mean SQNR | `20260220213127` FP@80%rec (single-chip) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `argus-v3` | 35.96 MB | `all` | -0.00140 -> **-0.00139** | -0.00418 | **0.9996** | 31.01 dB | 2,178 (**-34**) |
| `reader-v3` | 35.96 MB | `all` | -0.00193 -> **+0.00094** | -0.00231 | **0.9994** | 30.94 dB | 4,107 (**+10**) |
| `reader-v4` | 45.70 MB | `encoder` (FP32 dec) | -0.00405 -> **-0.00188** | -0.01666 | **0.9997** | 34.23 dB | 2,594 (**-16**) |
| `scribble-pu` | 35.96 MB | `all` | -0.00294 -> **-0.00081** | -0.00367 | **0.9995** | 31.60 dB | 6,093 (**-53**) |
| `ink-9um` | 35.96 MB | `all` | -0.00394 -> **-0.00026** | -0.00669 | **0.9982** | 28.78 dB | **8,038 (-59)** |

### Independent Community Replication (`@jamiejmann` & `@lazyyboyyy`)

Independently replicated on CPU by `@jamiejmann` (Dec 22) across all 4 labeled scrolls (`PHerc0841`, `PHerc1447`, `PHerc0009B`, `PHerc0500P2`) for `reader-v4` and on `@lazyyboyyy`'s `PHerc0841 (20260220213127)` `ink_9um` chip:

**1. `reader-v4` 4-Scroll Independent CPU Mean (`0841, 1447, 0009B, 0500P2` - `@jamiejmann`):**

| Export (`reader-v4`) | Size | 4-Scroll Mean AUC | Mean AP | Mean Dice | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ONNX FP32 | ~138 MB | 0.8793 | 0.7471 | 0.6418 | CPU FP32 reference |
| `v0.1` INT8 (old) | 36 MB | 0.8218 | 0.6448 | 0.5215 | Quantized decoder drop (`-0.0575` AUC) |
| `v0.3.0` HF Static QDQ | 47 MB | 0.8798 | 0.7456 | 0.6422 | FP32 decoder protection |
| **`v0.3.1` HF `DynConv`** | **46 MB** | **0.8793** | **0.7468** | **0.6461** | Per-scroll AUC: `0841` 0.8797, `1447` 0.8115, `0009B` 0.9469, `0500P2` 0.8792 |

`@jamiejmann` also confirmed local `--quant-scope auto` matched FP32 (`0.8795` 4-scroll AUC) while `--quant-scope all` reproduced the `0.8218` AUC drop.

**2. `PHerc0841 (20260220213127)` `ink_9um` Single-Chip Stress Test (`@lazyyboyyy`'s `onesheet-bench-pairs`, 80% recall = `25,556 TP`, replicated on CPU by `@jamiejmann`):**

| Export (`ink-9um`) | Size | FP @ 80% Recall | Delta vs FP32 | FPR | AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP32 (PyTorch & ONNX) | ~138 MB | 8,097 | 0 | 24.10% | 0.8583 |
| `v0.3.0` INT8 (supplied Static QDQ) | 36 MB | 12,101 | +4,004 | - | 0.8198 |
| **`v0.3.1` HF `DynConv` (`@jamiejmann` CPU)** | **36 MB** | **8,081** | **-16** | **24.06%** | **0.8610** |

### Single-Fixture Runtime & Memory Footprint

- **3D Prediction Audit (single synthetic `64x256x256` fixture, 2T CPU, zero PyTorch)**: `audit-pred` audits 4.19M voxels and renders `audit_plate.png` in **`~0.45-0.54 s`** (`< 220 MB` peak RSS).
- **2.5D CPU inference (single `256x256` tile fixture, Apple M5 Pro, 4T CPU)**: `~181 ms/tile` (`ink-9um` `DynConv`, vs `329 ms` PyTorch FP32); 4-model INT8 ensemble with `--auto-polarity --antiflood` runs in `~1.6-2.0 s` (`~708 MB` peak RSS, zero PyTorch).
- **Verification & GT-Audit (single-fixture `PHerc0841` / `PHerc0814`, 2T CPU, zero PyTorch)**: `verify` completes in `~3.6-4.5 s` (`~640-702 MB` RSS); `gt-audit` completes in `~3.4-4.9 s` (`0/13` GP2027 firewall PASS).
- **Conv-LoRA (single-fixture benchmark, `decoder_and_late_enc`, `r=8`, Apple M5 Pro MPS)**: `1.91 MB` FP16 adapter, `~1.15 GB` RAM/VRAM, `0.38 s/step`, lossless merge (`max abs logit diff = 5.72e-06`).

## Tests

```bash
uvx ruff check vesuvius_lite tests
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
```

`71 passed` (covering `audit-pred` 3D bleed/Z2/air-crack/seam/histogram diagnostics and multi-format `.tif`/`.npy`/`.npz`/`.zarr` loaders, jump-masked `.tifxyz` normals, `scale < 1` upsampling, HTTP 429/503 retries, `bench` scoring/SHA-256, `verify` including short-stack `depth<21` bleed=N/A guard, `gt-audit`, zero-PyTorch import checks, Colab notebook JSON/AST validity, README assets, and zero-leak release hygiene).

## License

MIT License. Copyright (c) 2026 Archie Fox.
