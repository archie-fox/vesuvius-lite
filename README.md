# vesuvius-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/archie-fox/vesuvius-lite/blob/main/notebooks/vesuvius_lite_quickstart.ipynb)
[![Interactive Demo](https://img.shields.io/badge/🤗%20Spaces-vesuvius--lite--demo-blue.svg)](https://huggingface.co/spaces/archie-fox/vesuvius-lite-demo)
[![HF ONNX Hub](https://img.shields.io/badge/HuggingFace-vesuvius--lite--onnx-yellow.svg)](https://huggingface.co/archie-fox/vesuvius-lite-onnx)
[![Tests](https://img.shields.io/badge/pytest-85%20passed-brightgreen.svg)](#tests)

Zero-PyTorch multi-scroll CPU ink reading engine for the Vesuvius Challenge: run **8 hub-ready 2.5D ink models** (`rectina-m6`, `rectina-m5`, `rectina-m4`, `argus-v3`, `reader-v4`, `reader-v3`, `scribble-pu`, `ink-9um`; see [License](#license) for upstream checkpoint provenance) as **`36-46 MB` zero-calibration `DynConv` INT8 ONNX** or hosted/local **FP32 ONNX** (`--precision auto|fp32|int8`) directly from S3 OME-Zarr (v2 + optional Zarr v3 / `vc-delta3d`) + `.tifxyz` on any laptop (`run`, `ensemble`), try an interactive browser demo (pre-rendered 2-thread CPU outputs) at **[`vesuvius-lite-demo`](https://huggingface.co/spaces/archie-fox/vesuvius-lite-demo)**, export any compatible MIT `.pth`/`.safetensors` locally in 1 command (`export --preset`), reproduce multi-scroll FP32-vs-INT8 parity (`bench`), adapt models with `1.91 MB` Conv-LoRA (`lora`), and run built-in pre-submission checks (`verify`, `void-check`, `audit-pred`, `gt-audit`).

Companion tools: **[stad3d](https://github.com/archie-fox/stad3d)** (zero-weight, `Z2`-exact sheet-tangent 3D ink sharpening & cross-wrap bleed suppression with OME-Zarr/TIFF CLI) and **[sheet-guard](https://github.com/archie-fox/sheet-guard)** (zero-ML pure-CT wrap-switch detection and surface-sheet quarantine).

## Real Multi-Scroll CPU Ink Reading (`DynConv` INT8, Zero PyTorch)

### 1. Four Real Herculaneum Scrolls: FP32 (`132 MB`) vs `vesuvius-lite` `DynConv` INT8 (`36 MB`, CPU)

![4-scroll real CPU ink reading with DynConv INT8](assets/hero_4scroll_dynconv_real.png)

*Public MIT `evilaliv3/rectina` (`rectina-m4`) evaluated on `@lazyyboyyy`'s public `onesheet-bench-pairs` across 4 real scrolls (`PHerc0841`, `PHerc1447` lower-2/3, `PHerc0306B`, `PHerc0846B`): zero calibration tiles, **3.7x smaller** (`131.9 -> 36.0 MB`), visually identical Greek letter strokes (`r = 0.9993`, `38.7 dB` prob SQNR, `30.7 dB` logit SQNR, equal-scroll AUC `0.9136 -> 0.9129`), `~354 ms/tile` on 2-thread CPU.*

### 2. Why Zero-Calibration `DynConv` Matters (`PHerc0841`, `scrollprize/ink_9um`)

![Static QDQ vs DynConv INT8 on real PHerc0841](assets/hero_ink9um_static_vs_dynconv_real.png)

*On `@lazyyboyyy`'s real `PHerc0841 (20260220213127)` stress chip, legacy Static QDQ INT8 clipped `0.02%` of extreme `stages.2` Conv outputs before `InstanceNorm2d`, adding **`+4,004` false positives** at 80% recall (`16.8 dB` SQNR). `vesuvius-lite` `DynConv` (`DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 into `InstanceNorm2d`) eliminates pre-`InstanceNorm2d` clipping with **zero calibration data**, cutting extra FPs to **`-59` vs FP32** in our run (`26.2 dB` SQNR, `r = 0.9989`; `@jamiejmann`'s independent CPU replication on the same fixture measured **`-16` FPs vs FP32**, `8,097 -> 8,081`).*

## Supported 2.5D Ink Readers (8 Hub-Ready Models)

All 8 public checkpoints share the `Local3DStem2DUNet` (`scrollprize/ink_9um`, 34.55M parameters) architecture. Evaluated across all 8 multi-scroll chips (`PHerc0841`, `PHerc1447`, `PHerc0306B`, `PHerc0846B`) from `onesheet-bench-pairs` with zero calibration data (`--quant-scope auto`, `zscore` protocol, ARM64 CPU):

| Preset | Upstream Model | Availability | Size (`FP32 -> INT8`) | Scope | 4-Scroll AUC (`FP32 -> DynConv`) | 4-Scroll AP Delta | Mean `r` | Logit / Prob SQNR | `20260220213127` FP@80%rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rectina-m6`** | `evilaliv3/rectina` (`m6`)* | Hub (`INT8` + `FP32`) | 131.9 -> **36.0 MB** | `all` (dyn) | 0.9246 -> **0.9241** (`0.9262`†) | -0.00070 (`+0.00020`†) | **0.9994** (`0.9996`†) | 30.8 / 39.0 dB (`32.3 / 40.2`†) | **`1,667`** (+112) |
| **`rectina-m5`** | `evilaliv3/rectina` (`m5`)* | Hub (`INT8` + `FP32`) | 131.9 -> **36.0 MB** | `all` (dyn) | 0.9156 -> **0.9164** (`0.9193`†) | **+0.00047** (`+0.00014`†) | **0.9992** (`0.9994`†) | 29.5 / 37.6 dB (`30.4 / 38.5`†) | `4,677` (**-24**) |
| **`rectina-m4`** | `evilaliv3/rectina` (`m4`)* | Hub (`INT8`) | 131.9 -> **36.0 MB** | `all` | 0.9136 -> **0.9129** | -0.00047 | **0.9993** | 30.7 / 38.7 dB | `1,891` (**-107**) |
| **`argus-v3`** | `ruiconte/argus-v3` | Hub | 131.9 -> **36.0 MB** | `all` | 0.9104 -> **0.9096** | -0.00139 | **0.9996** | 31.0 dB (z) | `2,178` (**-34**) |
| **`reader-v4`** | `domenicor046/reader-v4` | Hub | 131.9 -> **45.7 MB** | `encoder` | 0.9038 -> **0.9007** | -0.00188 | **0.9997** | 34.2 dB (z) | `2,594` (**-16**) |
| **`reader-v3`** | `domenicor046/reader-v3` | Hub | 131.9 -> **36.0 MB** | `all` | 0.8970 -> **0.8942** | **+0.00094** | **0.9994** | 30.9 dB (z) | `4,107` (**+10**) |
| **`scribble-pu`** | `domenicor046/scribble-pu` | Hub | 131.9 -> **36.0 MB** | `all` | 0.8570 -> **0.8520** | -0.00081 | **0.9995** | 31.6 dB (z) | `6,093` (**-53**) |
| **`ink-9um`** | `scrollprize/ink_9um` | Hub | 131.9 -> **36.0 MB** | `all` | 0.7217 -> **0.7190** | -0.00026 | **0.9982** | 28.8 dB (z) | **`8,038` (-59, vs +4,004)** |

*\*`rectina-m4`, `rectina-m5`, and `rectina-m6` are `DynConv` INT8 exports of [`evilaliv3/rectina`](https://huggingface.co/evilaliv3/rectina) (Copyright (c) 2026 Giovanni Pellerano), hosted on `archie-fox/vesuvius-lite-onnx` with explicit upstream author permission. Upstream `evilaliv3/rectina` root `LICENSE` explicitly lists `(m1, m2, m3, m4)` under MIT; the `m5` and `m6` model cards declare MIT, while the author disclosed on Dec 28, 2026 that `m5` and `m6` were trained on `evilaliv3/vesuvius-supervised-labels` (CC BY-NC 4.0). `rectina-m5` and `rectina-m6` are exported with dynamic spatial axes (`['batch', 1, 17, 'height', 'width']`) so they run natively at `128px`, `256px`, and `384px` (`--tile-size 128|256|384`).*
*†With Rectina's native `[p1, p99]` `robust_mad` normalization (`--norm robust-mad` or `--norm auto`).*

### Independent Community CPU Replication (`@jamiejmann` & `@lazyyboyyy`)

Independently replicated on CPU by `@lazyyboyyy` (`OneSheet v0.14.0`, 8 windows across 4 scrolls, `15.68M` labeled pixels) and `@jamiejmann` (4 labeled scrolls: `PHerc0841`, `PHerc1447`, `PHerc0009B`, `PHerc0500P2`):

- **`rectina-m4/m5/m6` Full 4-Scroll Validation (`@lazyyboyyy`, `OneSheet v0.14.0`):** Mean absolute AP drift vs PyTorch FP32 was `0.00086` (`M4`), `0.00060` (`M5`), and `0.00097` (`M6`), with bit-for-bit normalization parity across all `3,437` tiles. On Intel `i7-14700` (4T, AVX2 without AVX-512), FP32 ONNX ran ~2.2x faster than INT8 (`478 ms` FP32 / `424 ms` with histogram norm vs `1,073 ms` INT8), motivating `v0.9.0`'s `--precision` switch and histogram `robust_mad`.
- **`reader-v4` 4-Scroll Independent CPU Mean (`@jamiejmann`):** ONNX FP32 `0.8793` AUC / `0.7471` AP / `0.6418` Dice -> **`DynConv` INT8 (`46 MB`) `0.8793` AUC / `0.7468` AP / `0.6461` Dice** (vs old `v0.1` quantized-decoder drop `0.8218` AUC; per-scroll `DynConv` AUC: `0841` 0.8797, `1447` 0.8115, `0009B` 0.9469, `0500P2` 0.8792).
- **`ink-9um` `PHerc0841 (20260220213127)` (`@lazyyboyyy` fixture, `@jamiejmann` CPU):** FP32 `8,097` FPs / `0.8583` AP -> old Static QDQ `12,101` (`+4,004` FPs) / `0.8198` AP -> **`DynConv` INT8 (`36 MB`) `8,081` (`-16` FPs vs FP32) / `0.8610` AP**.

## Workflow Overview

| Workflow | Command | Needs PyTorch? | What It Does |
| :--- | :--- | :---: | :--- |
| **1-Command CPU / S3 Ink Reading** | `vesuvius-lite run` / `ensemble` | No | Stream `.tifxyz` + S3 OME-Zarr through 8 hub readers with `--precision auto|fp32|int8`, `--norm auto` (fast histogram `robust_mad`), jump masking & `AF_Q75` |
| **Subsurface Cavity Veto** | `vesuvius-lite void-check` | No | Zero-ML coherent subsurface delamination-cavity check (`sigma=2.0`, `wall_void`, `pap_void`, enrichment, anti-flooding `p25/p50`, RGB overlay PNG) |
| **40+ Pair Precision Benchmark** | `vesuvius-lite bench --fetch-bench` | No | Reproduce `onesheet-bench-pairs` FP32-vs-INT8 AUC/AP/SQNR/FP@80% metrics with SHA-256 verification |
| **Local Export (`FP32` / `DynConv`)** | `vesuvius-lite export --preset` | Yes | Zero-calibration `DynConv` INT8 or `--fp32-only` ONNX export (`--quant-scope auto`, `--avx2-safe` 7-bit option) |
| **Laptop Scroll Adaptation** | `vesuvius-lite lora` | Yes | `1.91 MB` FP16 Conv-LoRA fine-tuning (`~1.15 GB` RAM/VRAM) with lossless weight merge (`5.7e-6` diff) |
| **Pre-Submission Quality Helpers** | `vesuvius-lite verify` / `audit-pred` / `gt-audit` | No | Chiral/off-sheet cards, 3D bleed/Z2/crack/seam checks, and `0/13` GP2027 firewall compliance |

## Install

Requires Python 3.10+. Zero PyTorch needed for `run`, `ensemble`, `bench`, `verify`, `void-check`, `audit-pred`, and `gt-audit`:

```bash
# Recommended zero-PyTorch install (ONNX inference + S3 OME-Zarr v2 streaming)
uv pip install "vesuvius-lite[onnx,stream] @ git+https://github.com/archie-fox/vesuvius-lite.git@v0.10.0"

# Optional Zarr v3 / vc-delta3d streaming (Python 3.12+ only)
uv pip install "vesuvius-lite[onnx,stream,vcd3d] @ git+https://github.com/archie-fox/vesuvius-lite.git@v0.10.0"

# Full local clone (adds PyTorch for local export & Conv-LoRA)
git clone https://github.com/archie-fox/vesuvius-lite.git && cd vesuvius-lite
uv sync --extra all
```

## Quickstart

### 1. Zero-PyTorch Multi-Scroll Ink Inference & Jump-Safe S3 Streaming (`run`, `ensemble`)

```bash
# Single model on a local CT slab (SHA-256 verified DynConv INT8 from HF; MIT rectina-m4)
vesuvius-lite run \
  --model rectina-m4 \
  --tile-size 256 \
  --norm auto \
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
  --models rectina-m6,rectina-m5,argus-v3,reader-v4 \
  --norm auto \
  --input subvolume_17hw.npy \
  --out-dir ./ensemble_out \
  --auto-polarity \
  --antiflood \
  --threads 4
```

### 2. Local Zero-Calibration `DynConv` Export (`rectina-m4`, `rectina-m5`, `rectina-m6`, or any compatible `.pth`)

```bash
# Export Rectina M5 or M6 locally to FP32 + 36.0 MB DynConv INT8 ONNX (0 calibration tiles)
# Add --fp32-only on x86 AVX2 CPUs (without AVX-512 VNNI) for faster FP32 inference,
# or --avx2-safe for 7-bit INT8 weights [-63, 63] on pre-VNNI CPUs
vesuvius-lite export \
  --preset rectina-m6 \
  --fetch-upstream \
  --out-dir ./my_exports

# Run locally with --precision auto|fp32|int8 (or VESUVIUS_LITE_PRECISION=fp32)
vesuvius-lite run \
  --model rectina-m6 \
  --precision auto \
  --local-dir ./my_exports \
  --input subvolume_17hw.npy \
  --out pred_m6.png \
  --antiflood
```

### 3. One-Command Multi-Scroll Precision Benchmark (`bench`)

```bash
vesuvius-lite bench \
  --models rectina-m6,rectina-m5,rectina-m4,argus-v3,reader-v3,reader-v4,scribble-pu,ink-9um \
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

## Pre-Submission Helpers (`verify`, `void-check`, `audit-pred`, `gt-audit`)

Built-in zero-PyTorch utilities for verifying reading polarity, catching subsurface delamination-cavity illusions, checking 3D prediction volumes before submission, and enforcing `0/13` GP2027 reserved-scroll compliance:

```bash
# Zero-ML coherent subsurface delamination-cavity check (< 0.1 s on CPU, optional RGB overlay PNG)
vesuvius-lite void-check \
  --ct surface_slab_17hw.npy \
  --prob pred_m6.npy \
  --void-thr 65 \
  --out-dir ./void_check_out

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

## What's New in v0.10.0

- **Hosted FP32 ONNX for `rectina-m5` & `rectina-m6`**: Dynamic-spatial FP32 ONNX exports (`131.9 MB`, pinned SHA-256) are now hosted alongside `DynConv` INT8 on [`archie-fox/vesuvius-lite-onnx`](https://huggingface.co/archie-fox/vesuvius-lite-onnx), so `--precision auto` downloads FP32 automatically on x86 AVX2 CPUs (without AVX-512 VNNI) with zero local PyTorch export needed.
- **Optional Zarr v3 / `vc-delta3d` Streaming (`vesuvius-lite[vcd3d]`)**: Added `ZarrV3Volume` and `open_zarr_volume()` behind an isolated Python `>= 3.12` extra so Zarr v3 stores work out of the box without breaking Python 3.10/3.11 installs.
- **Interactive Browser Demo Space**: Explore pre-rendered 2-thread CPU `vesuvius-lite` + `void-check` outputs across 4 real public Herculaneum scroll chips at https://huggingface.co/spaces/archie-fox/vesuvius-lite-demo (or open the Colab quickstart to run live on custom S3/local slabs).
- **Updated Colab Quickstart**: Runs real `PHerc0841` multi-model reading (`rectina-m6`, `argus-v3`, `reader-v4`) immediately after install.
- See [CHANGELOG.md](CHANGELOG.md) for earlier releases (`v0.9.0` - `v0.1.0`).

## Runtime & Memory Footprint (CPU, Zero PyTorch)

- **Apple Silicon ARM64 (`rectina-m5` / `rectina-m6`, 4T CPU):** `DynConv` INT8 (`36.0 MB`) beats FP32 ONNX (`131.9 MB`) at every tile size: `rectina-m6` `59.7 vs 72.5 ms` (`128px`, 1.21x), `225.9 vs 229.8 ms` (`256px`, 1.02x), `432.2 vs 503.1 ms` (`384px`, 1.16x); `rectina-m5` `61.5 vs 71.9 ms` (`128px`, 1.17x), `211.1 vs 228.1 ms` (`256px`, 1.08x), `517.8 vs 617.0 ms` (`384px`, 1.19x).
- **x86 AVX2 without VNNI (e.g. Intel `i7-14700`, 4T, `@lazyyboyyy`):** FP32 ONNX runs ~2.2x faster than INT8 (`478 ms` / `424 ms` with histogram norm vs `1,073 ms`); `--precision auto` downloads hosted FP32 ONNX automatically for `rectina-m5` and `rectina-m6` (for other presets, export locally with `vesuvius-lite export --preset <name> --fetch-upstream --fp32-only --out-dir ./exports`).
- **Fast `robust_mad` norm (bit-exact):** `0.6 ms` (`128px`), `2.4 ms` (`256px`), `5.2 ms` (`384px`) for `uint8` (`~12x` faster than float64 percentiles).
- **4-model ensemble + helpers:** 4-model ensemble with `--auto-polarity --antiflood` runs in `~1.6-2.0 s` (`~708 MB` peak RSS); `void-check` `< 0.1 s`; `audit-pred` `~0.5 s`; `verify` `~3.6-4.5 s`; `gt-audit` `~3.4-4.9 s`.
- **ARM64 `bfloat16` guard**: Explicitly blocks PyTorch CPU `bfloat16` autocast (which triggers a ~144x scalar `Conv3d` fallback on ARM64).

## Tests

```bash
uvx ruff check vesuvius_lite tests
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
```

## License

MIT License. Copyright (c) 2026 Archie Fox. The `vesuvius-lite` codebase is pure MIT with zero bundled model weights and zero bundled training data. Upstream model checkpoints remain governed by their respective repository licenses and author disclosures: `ruiconte/argus-v3`, `domenicor046/reader-v3`, `domenicor046/reader-v4`, `domenicor046/scribble-pu`, and `scrollprize/ink_9um` (MIT); `evilaliv3/rectina` (Copyright (c) 2026 Giovanni Pellerano — root `LICENSE` explicitly lists `(m1, m2, m3, m4)` under MIT; `m5` and `m6` model cards declare MIT, while the author disclosed on Dec 28, 2026 that `m5` and `m6` were trained on `evilaliv3/vesuvius-supervised-labels`, CC BY-NC 4.0).
