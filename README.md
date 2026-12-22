# vesuvius-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/archie-fox/vesuvius-lite/blob/main/notebooks/vesuvius_lite_quickstart.ipynb)
[![HF ONNX Hub](https://img.shields.io/badge/HuggingFace-vesuvius--lite--onnx-yellow.svg)](https://huggingface.co/archie-fox/vesuvius-lite-onnx)
[![Tests](https://img.shields.io/badge/pytest-74%20passed-brightgreen.svg)](#tests)

Zero-PyTorch multi-scroll CPU ink reading engine for the Vesuvius Challenge: run **6 hub-ready MIT 2.5D ink models** (`rectina-m4`, `argus-v3`, `reader-v4`, `reader-v3`, `scribble-pu`, `ink-9um`) as **`36-46 MB` zero-calibration `DynConv` INT8 ONNX** directly from S3 OME-Zarr + `.tifxyz` on any laptop (`run`, `ensemble`), export **`rectina-m5` & `rectina-m6`** locally in 1 command (`export --preset`), reproduce multi-scroll FP32-vs-INT8 parity (`bench`), adapt models with `1.91 MB` Conv-LoRA (`lora`), and run built-in pre-submission checks (`verify`, `audit-pred`, `gt-audit`).

Companion 3D post-processor: **[stad3d](https://github.com/archie-fox/stad3d)** (zero-weight, `Z2`-exact sheet-tangent 3D ink sharpening & cross-wrap bleed suppression with OME-Zarr/TIFF CLI).

## Real Multi-Scroll CPU Ink Reading (`DynConv` INT8, Zero PyTorch)

### 1. Four Real Herculaneum Scrolls: FP32 (`132 MB`) vs `vesuvius-lite` `DynConv` INT8 (`36 MB`, CPU)

![4-scroll real CPU ink reading with DynConv INT8](assets/hero_4scroll_dynconv_real.png)

*Public MIT `evilaliv3/rectina` (`rectina-m4`) evaluated on `@lazyyboyyy`'s public `onesheet-bench-pairs` across 4 real scrolls (`PHerc0841`, `PHerc1447` lower-2/3, `PHerc0306B`, `PHerc0846B`): zero calibration tiles, **3.7x smaller** (`131.9 -> 36.0 MB`), visually identical Greek letter strokes (`r = 0.9993`, `38.7 dB` prob SQNR, `30.7 dB` logit SQNR, equal-scroll AUC `0.9136 -> 0.9129`), `~354 ms/tile` on 2-thread CPU.*

### 2. Why Zero-Calibration `DynConv` Matters (`PHerc0841`, `scrollprize/ink_9um`)

![Static QDQ vs DynConv INT8 on real PHerc0841](assets/hero_ink9um_static_vs_dynconv_real.png)

*On `@lazyyboyyy`'s real `PHerc0841 (20260220213127)` stress chip, legacy Static QDQ INT8 clipped `0.02%` of extreme `stages.2` Conv outputs before `InstanceNorm2d`, adding **`+4,004` false positives** at 80% recall (`16.8 dB` SQNR). `vesuvius-lite` `DynConv` (`DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 into `InstanceNorm2d`) eliminates pre-`InstanceNorm2d` clipping with **zero calibration data**, cutting extra FPs to **`-59` vs FP32** (`26.2 dB` SQNR, `r = 0.9989`; independently replicated on CPU by `@jamiejmann`).*

## Supported MIT 2.5D Ink Readers (6 Hub-Ready + 2 Local-Export Presets)

All 8 public MIT checkpoints share the `Local3DStem2DUNet` (`scrollprize/ink_9um`, 34.55M parameters) architecture. Evaluated across all 8 multi-scroll chips (`PHerc0841`, `PHerc1447`, `PHerc0306B`, `PHerc0846B`) from `onesheet-bench-pairs` with zero calibration data (`--quant-scope auto`, ARM64 CPU):

| Preset | Upstream MIT Model | Availability | Size (`FP32 -> INT8`) | Scope | 4-Scroll AUC (`FP32 -> DynConv`) | 4-Scroll AP Delta | Mean `r` | Logit / Prob SQNR | `20260220213127` FP@80%rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rectina-m4`** | `evilaliv3/rectina` (`m4`) | Hub (`v0.7.0`) | 131.9 -> **36.0 MB** | `all` | 0.9136 -> **0.9129** | -0.00047 | **0.9993** | 30.7 / 38.7 dB | `1,891` (**-107**) |
| **`argus-v3`** | `ruiconte/argus-v3` | Hub | 131.9 -> **36.0 MB** | `all` | 0.9104 -> **0.9096** | -0.00139 | **0.9996** | 31.0 dB (z) | `2,178` (**-34**) |
| **`reader-v4`** | `domenicor046/reader-v4` | Hub | 131.9 -> **45.7 MB** | `encoder` | 0.9038 -> **0.9007** | -0.00188 | **0.9997** | 34.2 dB (z) | `2,594` (**-16**) |
| **`reader-v3`** | `domenicor046/reader-v3` | Hub | 131.9 -> **36.0 MB** | `all` | 0.8970 -> **0.8942** | **+0.00094** | **0.9994** | 30.9 dB (z) | `4,107` (**+10**) |
| **`scribble-pu`** | `domenicor046/scribble-pu` | Hub | 131.9 -> **36.0 MB** | `all` | 0.8570 -> **0.8520** | -0.00081 | **0.9995** | 31.6 dB (z) | `6,093` (**-53**) |
| **`ink-9um`** | `scrollprize/ink_9um` | Hub | 131.9 -> **36.0 MB** | `all` | 0.7217 -> **0.7190** | -0.00026 | **0.9982** | 28.8 dB (z) | **`8,038` (-59, vs +4,004)** |
| **`rectina-m5`** | `evilaliv3/rectina` (`m5`) | Local CLI `export`* | 131.9 -> **36.0 MB** | `all` | 0.9156 -> **0.9164** | **+0.00047** | **0.9992** | 37.6 dB (p) | `4,677` (**-24**) |
| **`rectina-m6`** | `evilaliv3/rectina` (`m6`) | Local CLI `export`* | 131.9 -> **36.0 MB** | `all` | 0.9246 -> **0.9241** | -0.00070 | **0.9994** | 39.0 dB (p) | `1,667` (+112) |

*\*Respecting upstream author Giovanni Pellerano (`evilaliv3`), `rectina-m5` and `rectina-m6` weights are **not** redistributed on `archie-fox/vesuvius-lite-onnx` until upstream sign-off. Export your own local `36.0 MB` `DynConv` INT8 ONNX in 1 command with `vesuvius-lite export --preset rectina-m6 --checkpoint <m6/ckpt_020000.pth> --out-dir ./exports`, then run/ensemble/bench with `--local-dir ./exports`.*

### Independent Community CPU Replication (`@jamiejmann` & `@lazyyboyyy`)

Independently replicated on CPU by `@jamiejmann` across 4 labeled scrolls (`PHerc0841`, `PHerc1447`, `PHerc0009B`, `PHerc0500P2`) and on `@lazyyboyyy`'s `PHerc0841 (20260220213127)` `ink_9um` stress chip:

- **`reader-v4` 4-Scroll Independent CPU Mean (`@jamiejmann`):** ONNX FP32 `0.8793` AUC / `0.7471` AP / `0.6418` Dice -> **`DynConv` INT8 (`46 MB`) `0.8793` AUC / `0.7468` AP / `0.6461` Dice** (vs old `v0.1` quantized-decoder drop `0.8218` AUC; per-scroll `DynConv` AUC: `0841` 0.8797, `1447` 0.8115, `0009B` 0.9469, `0500P2` 0.8792).
- **`ink-9um` `PHerc0841 (20260220213127)` (`@lazyyboyyy` fixture, `@jamiejmann` CPU):** FP32 `8,097` FPs / `0.8583` AP -> old Static QDQ `12,101` (`+4,004` FPs) / `0.8198` AP -> **`DynConv` INT8 (`36 MB`) `8,081` (`-16` FPs vs FP32) / `0.8610` AP**.

## Workflow Overview

| Workflow | Command | Needs PyTorch? | What It Does |
| :--- | :--- | :---: | :--- |
| **1-Command CPU / S3 Ink Reading** | `vesuvius-lite run` / `ensemble` | No | Stream `.tifxyz` + S3 OME-Zarr through 6 hub `DynConv` INT8 readers (`36-46 MB`) with jump masking & `AF_Q75` |
| **40+ Pair Precision Benchmark** | `vesuvius-lite bench --fetch-bench` | No | Reproduce `onesheet-bench-pairs` FP32-vs-INT8 AUC/AP/SQNR/FP@80% metrics with SHA-256 verification |
| **Local `DynConv` Export (`M4/M5/M6`)** | `vesuvius-lite export --preset` | Yes | Zero-calibration `DynConv` INT8 export (`--quant-scope auto`, `--avx2-safe` 7-bit option) |
| **Laptop Scroll Adaptation** | `vesuvius-lite lora` | Yes | `1.91 MB` FP16 Conv-LoRA fine-tuning (`~1.15 GB` RAM/VRAM) with lossless weight merge (`5.7e-6` diff) |
| **Pre-Submission Quality Helpers** | `vesuvius-lite verify` / `audit-pred` / `gt-audit` | No | Chiral/off-sheet cards, 3D bleed/Z2/crack/seam checks, and `0/13` GP2027 firewall compliance |

## Install

Requires Python 3.10+. Zero PyTorch needed for `run`, `ensemble`, `bench`, `verify`, `audit-pred`, and `gt-audit`:

```bash
# Recommended zero-PyTorch install (ONNX INT8 inference + S3 OME-Zarr streaming)
uv pip install "vesuvius-lite[onnx,stream] @ git+https://github.com/archie-fox/vesuvius-lite.git@v0.7.0"

# Full local clone (adds PyTorch for local export & Conv-LoRA)
git clone https://github.com/archie-fox/vesuvius-lite.git && cd vesuvius-lite
uv sync --extra all
```

## Quickstart

### 1. Zero-PyTorch Multi-Scroll Ink Inference & Jump-Safe S3 Streaming (`run`, `ensemble`)

```bash
# Single model on a local CT slab (uses SHA-256 verified DynConv INT8 from HF)
vesuvius-lite run \
  --model rectina-m4 \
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

# Multi-model CPU ensemble + automatic forward/reverse chirality mosaic (~708 MB RSS)
vesuvius-lite ensemble \
  --models rectina-m4,argus-v3,reader-v4,reader-v3 \
  --input subvolume_17hw.npy \
  --out-dir ./ensemble_out \
  --auto-polarity \
  --antiflood \
  --threads 4
```

### 2. Local Zero-Calibration `DynConv` Export (`rectina-m4`, `rectina-m5`, `rectina-m6`, or any MIT `.pth`)

```bash
# Export Rectina M5 or M6 locally to 36.0 MB DynConv INT8 ONNX (0 calibration tiles)
# Add --avx2-safe for 7-bit weights [-63, 63] on pre-VNNI x86 AVX2 CPUs
vesuvius-lite export \
  --preset rectina-m6 \
  --checkpoint ./m6/ckpt_020000.pth \
  --out-dir ./my_exports

# Run or benchmark your locally exported Rectina M6 immediately (zero PyTorch)
vesuvius-lite run \
  --model rectina-m6 \
  --local-dir ./my_exports \
  --input subvolume_17hw.npy \
  --out pred_m6.png \
  --antiflood
```

### 3. One-Command Multi-Scroll Precision Benchmark (`bench`)

```bash
vesuvius-lite bench \
  --models rectina-m4,argus-v3,reader-v3,reader-v4,scribble-pu,ink-9um \
  --bench-dir ./onesheet-bench-pairs \
  --fetch-bench \
  --threads 4 \
  --out-dir ./bench_out
```

Downloads `onesheet-bench-pairs` (`v0.9.0`), verifies per-chip `ct_sha256` and `label_sha256`, runs zero-PyTorch CPU inference, and writes `bench_report.json` + `bench_summary.md`. Benchmark any custom local export via `preset=/path/to/custom.onnx` or `--local-dir ./my_exports`.

### 4. Laptop Conv-LoRA Scroll Adaptation & Lossless Merge (`lora`)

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

`1.91 MB` FP16 adapter (`~1.15 GB` RAM/VRAM, `0.38 s/step` MPS) folding losslessly back into plain `nn.Conv2d` (`max abs logit diff = 5.72e-06`).

## Pre-Submission Helpers (`verify`, `audit-pred`, `gt-audit`)

Built-in zero-PyTorch utilities for verifying reading polarity, checking 3D prediction volumes before submission, and enforcing `0/13` GP2027 reserved-scroll compliance:

```bash
# First Letters chiral + off-sheet verification card (~3.6-4.5 s on 2T CPU)
vesuvius-lite verify \
  --models argus-v3,reader-v3,reader-v4 \
  --input surface_slab_33hw.npy \
  --depth-offset 8 \
  --out-dir ./verify_out

# Fast 3D ink prediction sanity check & papyrology plate (~0.5 s on 2T CPU, .tif/.npy/.npz/.zarr)
vesuvius-lite audit-pred \
  --pred pred_3d.tif \
  --ct ct_8um.tif \
  --pred-zflip pred_3d_zflip.tif \
  --voxel-um 8.0 \
  --out-dir ./audit_pred_out

# GP2027 0/13 reserved-scroll firewall + read-only GT disagreement triage
vesuvius-lite gt-audit \
  --firewall ./training_manifest.json \
  --ct public_patch_33hw.npy \
  --gt public_gt_mask.npy \
  --models argus-v3,reader-v3,reader-v4 \
  --out-dir ./gt_audit_out
```

<details>
<summary>Example helper outputs (verify card, read-only GT triage, and 3D pre-submission audit plates)</summary>

![First Letters verification card on PHerc0841](assets/verify_card_pherc0841.png)

*Single-fixture `PHerc0841` 17-layer chip (`verify`, 3-model `DynConv` ensemble, 2T CPU): `PASS`, `1.87x` p99 / `3.31x` active chiral lift, `seam_grad_ratio = 1.00`, `bleed=N/A (depth<21)` guard.*

![GT audit disagreement triage strip on PHerc0814](assets/gt_audit_pherc0814.png)

*Single-fixture `PHerc0814` 33-layer slab (`gt-audit`, `0/13` GP2027 firewall PASS, strictly read-only on GT), isolating an interior unlabeled stroke (`2.34x` chiral lift, `0%` air void).*

![3D ink prediction audit PASS showcase](assets/audit_pred_pass_showcase.png)
![3D ink prediction audit FAIL showcase](assets/audit_pred_fail_showcase.png)

*Synthetic curved-sheet 3D unit-test fixtures (`audit-pred`, `~0.5 s` on 2T CPU) demonstrating automated PASS vs FAIL detection for `±8 vx` cross-ply bleed, CT air-crack FPs, unblended tile seams, and flooded floors.*

</details>

## What's New in v0.7.0

- **6th Hub-Ready MIT Reader (`rectina-m4`) + CLI Export Presets (`rectina-m5`, `rectina-m6`)**: Added verified `36.0 MB` `DynConv` INT8 support for `evilaliv3/rectina` (`rectina-m4`: `0.9129` 4-scroll AUC, `r = 0.9993`, `38.7 dB` prob SQNR, `-107` FPs vs FP32 on `20260220213127`), plus 1-command local CLI export (`vesuvius-lite export --preset rectina-m5/m6 --out-dir ...`, `.pth` and `.safetensors` loading) without redistributing `M5/M6` weights ahead of upstream sign-off.
- **4-Scroll Real-Data Hero Visuals**: Replaced synthetic lead cards with real 4-scroll (`PHerc0841`, `PHerc1447`, `PHerc0306B`, `PHerc0846B`) FP32-vs-`DynConv` plates and real CT-grounded `ink-9um` Static QDQ vs `DynConv` visual proof.
- **Enhanced `bench` Summary**: Added equal-scroll ROC-AUC alongside AP/SQNR/FP@80% in `bench_summary.md` so all 8 models can be compared directly in 1 command.

## Runtime & Memory Footprint (CPU, Zero PyTorch)

- **2.5D CPU inference (`256x256` tile, Apple M5 Pro)**: `~181 ms/tile` (4T `ink-9um` `DynConv`, vs `329 ms` PyTorch FP32); `~354-390 ms/tile` (2T `rectina-m4` `DynConv`); 4-model ensemble with `--auto-polarity --antiflood` runs in `~1.6-2.0 s` (`~708 MB` peak RSS).
- **ARM64 `bfloat16` guard**: Explicitly blocks PyTorch CPU `bfloat16` autocast (which triggers a ~144x scalar `Conv3d` fallback on ARM64).
- **Pre-submission helpers (2T CPU)**: `verify` `~3.6-4.5 s` (`< 710 MB` RSS); `gt-audit` `~3.4-4.9 s`; `audit-pred` `~0.5 s` (`< 220 MB` RSS).

## Tests

```bash
uvx ruff check vesuvius_lite tests
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
```

## License

MIT License. Copyright (c) 2026 Archie Fox. Upstream model checkpoints remain under their respective MIT licenses (`evilaliv3/rectina` Copyright (c) 2026 Giovanni Pellerano, `ruiconte/argus-v3`, `domenicor046/reader-v3`, `domenicor046/reader-v4`, `domenicor046/scribble-pu`, `scrollprize/ink_9um`).
