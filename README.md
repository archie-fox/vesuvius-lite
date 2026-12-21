# vesuvius-lite

Fast CPU/MPS inference, direct S3 OME-Zarr + `.tifxyz` streaming, zero-PyTorch multi-model INT8 ensembling, one-command First Letters verification cards (`verify`), GP2027 reserved-scroll firewall & GT disagreement audits (`gt-audit`), and Conv-LoRA fine-tuning for public MIT Vesuvius Challenge 2.5D ink models.

All major community MIT 2.5D ink checkpoints share the exact same `Local3DStem2DUNet` (`scrollprize/ink_9um`) architecture (34.55M unique parameters), so one lightweight toolkit works drop-in across the ecosystem:

- `domenicor046/reader-v3` (`reader-v3.pth`)
- `domenicor046/reader-v4` (`reader-v4.pth`)
- `ruiconte/argus-v3` (`argus-v3.pth`)
- `domenicor046/scribble-pu` (`reader-pu-*.pth`)
- `scrollprize/ink_9um` (`step-075000.pth`)

## Highlights (v0.4.0)

- **One-command First Letters candidate verification card (`verify`)**: Runs public `DynConv` ONNX ensembles (or audits a precomputed probability map) on local `.npy`/`.npz`/multi-page `.tif`/slice-dir surface volumes, `--tifxyz + --zarr` streams, or `--crop-zyx` patches. Computes **Chiral Lift** (0 deg vs 180 deg / recto-verso depth reversal), **Off-Sheet Bleed Localization** (`-8 / 0 / +8 vx` depth offsets), and **Tile-Seam Safety** (2D Hann-windowed overlapping tiles, default `stride = tile // 2` for 50% overlap), outputting `verify_report.json` + a publication-ready `verify_card.png` with a `PASS / BORDERLINE / FAIL` badge.
- **Public 3D/2D Ground-Truth Quality & GP2027 Reserved-Scroll Firewall (`gt-audit` / `audit --gt-audit`)**: Checks any dataset folder, CSV/TXT list, or JSON training manifest against the official 13-scroll Vesuvius 2027 Grand Prize top-1/3 z-range exclusion list (`0/13` firewall check before training or submission). Given a public CT patch + read-only GT ink mask + model map (or `--models`), triages high-confidence disagreements into `likely_missing_gt_stroke`, `true_model_fp` (symmetric crack/void, `+/-8 vx` bleed, or steep fold), and `likely_noisy_gt`, saving `gt_audit_report.json` + a Top-K visual zoom strip (`gt_audit_strip.png`). Strictly read-only on GT files.
- **Zero-calibration `DynConv` INT8 default (`export`, `run`, `ensemble`, `verify`)**: Quantizes 2D `Conv` layers via `DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 directly into `InstanceNorm2d` (no static cross-scroll activation clipping, zero calibration dataset required, `-0.38 MB` smaller files), while keeping `--quant-scope auto` FP32 decoder protection for `reader-v4`. Add `--avx2-safe` for symmetric 7-bit weights (`[-63, 63]`) on pre-VNNI x86 AVX2 CPUs.
- **Zero-PyTorch 1-command INT8 runner (`run`)**: Downloads pre-quantized `35.96-45.70 MB` `DynConv` INT8 ONNX models (`argus-v3`, `reader-v3`, `reader-v4`, `scribble-pu`, `ink-9um`) from [`archie-fox/vesuvius-lite-onnx`](https://huggingface.co/archie-fox/vesuvius-lite-onnx) via stdlib `urllib` with SHA-256 verification (no PyTorch or `huggingface_hub` required).
- **Direct S3/HTTP/local OME-Zarr v2 + `.tifxyz` streaming**: Pure Python + `urllib` + `numcodecs` + `tifffile` + `numpy` (no `s3fs`, `zarr`, or PyTorch). Streams only the bounding chunks touched by `x.tif, y.tif, z.tif` through a bounded LRU chunk cache (`< 512 MB` RAM), extracts the normal-offset slab (`--layers`, `--step`, `--direction forward|reverse|both`), and runs Hann-windowed ONNX INT8 tiled inference.
- **Multi-model INT8 ensemble + auto chiral mosaic (`ensemble`)**: Runs multiple INT8 ONNX models sequentially on CPU (`~708 MB` peak RSS, `1.62 s` for 4 models x fwd/rev on a `256x256` tile), optionally checks `--auto-polarity` using chiral asymmetry and stroke sharpness contrast, and writes per-model maps, the mean ensemble map, a side-by-side comparison mosaic PNG, and `run_record.json`.
- **Built-in `--antiflood` (`AF_Q75`)**: Monotonic logit excess centering (`z_out = z - max(0, q75(z) - thr)`, default `thr = -2.0`) with `0.0000` within-patch ROC-AUC loss while slashing OOD blank-sheet flooding >20x.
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

### 5. First Letters Candidate Verification Card (`verify`)

```bash
# Full zero-PyTorch CPU verification on a surface volume (.npy, .npz, multi-page .tif, or slice dir)
vesuvius-lite verify \
  --models argus-v3,reader-v3,reader-v4 \
  --input surface_slab_33hw.npy \
  --depth-offset 8 \
  --tile-size 256 --tile-stride 128 \
  --out-dir ./verify_out

# Or verify a (z, y, x) candidate directly from an OME-Zarr volume or existing probability map
vesuvius-lite verify \
  --prob-map pred_fwd.png --prob-rev pred_rev.png \
  --prob-minus pred_m8.png --prob-plus pred_p8.png \
  --ct ct_mid.png \
  --out-dir ./verify_card_out
```

Outputs `verify_card.png` (raw CT, sharp white-on-black ink map, clean chiral map, `-8 / 0 / +8 vx` comparison strip, and `PASS / BORDERLINE / FAIL` badge), `verify_report.json`, `ink_prob.png`, and `chiral_prob.png`. Add `--strict` to exit `1` unless `verdict == PASS`.

### 6. GP2027 Reserved-Scroll Firewall & GT Disagreement Audit (`gt-audit`)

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

Outputs `gt_audit_report.json` (`0/13` firewall status, ROC-AUC, and ranked per-component triage) and `gt_audit_strip.png` (overview + Top-K zoomed crops separating `likely_missing_gt_stroke`, `true_model_fp`, and `likely_noisy_gt`).

### 7. Ink Sanity-Check Audits (`audit`)

Add `--json` before `audit` for machine-readable output (exit code `0` on PASS, `1` on FAIL).

```bash
vesuvius-lite audit chiral-check --fwd pred_fwd.png --rev pred_rev.png --out-png chiral_diag.png
vesuvius-lite audit z2-check --normal vol_normal.npy --flipped vol_zflipped.npy --unflip --z-axis 0
vesuvius-lite audit blank-fp-check --pred blank_margin_pred.npy --threshold-u8 64
```

## Measured v0.4.0 Verification & GT-Audit Runs (2-Thread CPU, Zero PyTorch)

Measured with the 3-model public `DynConv` INT8 ensemble (`argus-v3,reader-v3,reader-v4`, `OMP_NUM_THREADS=2`, Hann `256px` tiles, `stride=128`):

- **Public `PHerc0841` (`20260220213127`, `17x256x256`)**: `verify` completes in **`3.58 s`** (`640 MB` peak RSS) with **`PASS`** (`chiral_lift_p99 = 1.87x`, `chiral_lift_active = 3.31x`, `seam_grad_ratio = 1.00`); `gt-audit` completes in **`3.35 s`** (`0/13` GP2027 firewall PASS, `ROC-AUC = 0.9522`, separating `1` air-void `true_model_fp` and `2` thin edge halos with `0` false missing-GT claims).
- **Public `PHerc0814` (`s222237`, `33x245x241` normal-offset slab)**: `verify` completes in **`3.81 s`** (`637 MB` peak RSS) with **`BORDERLINE`** (`chiral_lift_p99 = 2.24x`, `active = 2.72x`, catching one-sided `-8 vx` proximity `0.680` vs `+8 vx` `0.242`); `gt-audit` completes in **`3.56 s`** (`0/13` firewall PASS) and flags `1` interior `likely_missing_gt_stroke` (`2,096 px`, `12.0 px` from GT, `chiral_lift = 2.34x`, `offsheet_loc = 1.52x`, `air_void = 0%`).

## Benchmarks (v0.3.1+ `DynConv`, `onesheet-bench-pairs` 40-Pair Suite)

Evaluated across all 5 public MIT checkpoints x 8 multi-scroll chips (40 FP32-vs-INT8 pairs) from `onesheet-bench-pairs` with zero calibration data (`--quant-scope auto`). Replacing v0.3.0 Static QDQ with `DynConv` (`DynamicQuantizeLinear` + per-channel `ConvInteger` -> exact FP32 into `InstanceNorm2d`) eliminates cross-scroll pre-`InstanceNorm2d` activation clipping:

- **`ink-9um` on `PHerc0841 20260220213127`**: extra FPs at 80% recall drop from **`+4,004`** (v0.3.0 Static QDQ) to **`-59`** vs FP32 (`8,038` vs `8,097`), AP delta flips `-0.03845 -> +0.00168`, Pearson `r` rises `0.9884 -> 0.9989`, logit SQNR jumps `17.29 -> 26.22 dB`.
- **All 5 models (40 pairs)**: **`0.9993` mean Pearson `r`** (up from `0.9962`), average equal-object AP delta improves `-0.00285 -> -0.00068`, `28.8-34.2 dB` mean logit SQNR, zero calibration required.

| Preset | File (`vesuvius-lite-onnx`) | Size | Resolved Scope | Mean AP Delta (v0.3.0 -> v0.3.1) | Worst-Chip AP Delta | Mean Prob `r` | Mean Logit SQNR | `20260220213127` FP@80%rec (vs FP32) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `argus-v3` | `argus-v3-int8.onnx` | 35.96 MB | `all` | -0.00140 -> **-0.00139** | -0.00418 | **0.9996** | 31.01 dB | 2,178 (**-34**) |
| `reader-v3` | `reader-v3-int8.onnx` | 35.96 MB | `all` | -0.00193 -> **+0.00094** | -0.00231 | **0.9994** | 30.94 dB | 4,107 (**+10**) |
| `reader-v4` | `reader-v4-int8.onnx` | 45.70 MB | `encoder` (auto FP32 dec) | -0.00405 -> **-0.00188** | -0.01666 | **0.9997** | 34.23 dB | 2,594 (**-16**) |
| `scribble-pu` | `scribble-pu-int8.onnx` | 35.96 MB | `all` | -0.00294 -> **-0.00081** | -0.00367 | **0.9995** | 31.60 dB | 6,093 (**-53**) |
| `ink-9um` | `ink-9um-int8.onnx` | 35.96 MB | `all` | -0.00394 -> **-0.00026** | -0.00669 | **0.9982** | 28.78 dB | **8,038 (-59)** |

- **CPU runtime (Apple M5 Pro, 4T CPU)**: `~181 ms/tile` (`ink-9um` `DynConv`, vs `329 ms` PyTorch FP32); 4-model INT8 ensemble with `--auto-polarity --antiflood` runs in `~1.6-2.0 s` (`~708 MB` peak RSS, zero PyTorch).
- **Conv-LoRA (`decoder_and_late_enc`, `r=8`, Apple M5 Pro MPS)**: `1.91 MB` FP16 adapter, `~1.15 GB` RAM/VRAM, `0.38 s/step`, lossless merge (`max abs logit diff = 5.72e-06`).

## Tests

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run pytest -v
```

`49 passed` (42 existing + 7 new `verify` / `gt-audit` / GP2027 firewall / Hann tile-seam / torch-free import tests).

## License

MIT License. Copyright (c) 2026 Archie Fox.
