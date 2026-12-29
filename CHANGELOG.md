# Changelog

## v0.10.0 - 2026-12-24

- Hosted dynamic-spatial **FP32 ONNX** exports (`rectina-m5-fp32.onnx`, `rectina-m6-fp32.onnx`) on [`archie-fox/vesuvius-lite-onnx`](https://huggingface.co/archie-fox/vesuvius-lite-onnx) with pinned SHA-256 verification so `--precision auto` downloads FP32 automatically on x86 AVX2 CPUs without VNNI.
- Added optional Zarr v3 / `vc-delta3d` streaming reader (`ZarrV3Volume`, `open_zarr_volume`) behind an isolated Python `>= 3.12` optional extra (`vesuvius-lite[vcd3d]`), keeping Python 3.10/3.11 installs and zero-PyTorch CPU runs untouched.
- Launched the interactive browser demo Space (pre-rendered 2-thread CPU outputs) at https://huggingface.co/spaces/archie-fox/vesuvius-lite-demo.
- Updated the Colab quickstart notebook to lead with live real `PHerc0841` reading (`rectina-m6,argus-v3,reader-v4`) immediately after install.

## v0.9.0 - 2026-12-23

- Added `--precision {auto,fp32,int8}` (plus `VESUVIUS_LITE_PRECISION` env var and Python `precision=` arg across `run`, `ensemble`, `bench`, `verify`, `gt-audit`, and `resolve_onnx_model`).
  - `auto` selects `int8` on ARM64 and x86 VNNI CPUs, and prefers local/hosted `fp32` ONNX on x86 AVX2 CPUs without VNNI while falling back safely to hub INT8 when FP32 is not staged locally.
  - Added `--fp32-only` to `vesuvius-lite export` for 1-command local FP32 ONNX exports.
- Replaced `uint8` / `uint16` `normalize_stack_robust_mad` full-tile float64 sorts with a bit-exact `np.bincount` histogram + LUT fast path (`0.0` max abs diff vs float64 reference; `12.0x` faster on `uint8` 128/256/384px tiles, `5.1x-9.3x` faster on `uint16`).
- Added zero-ML `vesuvius-lite void-check` (and `audit void-check` alias) to detect subsurface delamination cavities behind intact surface fibers (`sigma=2.0` smoothed CT `< thr`, configurable `--void-thr` / `--ct-scale`, `wall_void_frac`, `pap_void_frac`, ink-vs-background enrichment, anti-flooding `p25/p50`, JSON output, and optional RGB diagnostic overlay PNG).
- Documented independent `@lazyyboyyy` (`OneSheet v0.14.0`, 15.68M pixels) validation and Apple Silicon ARM64 vs x86 AVX2 FP32/INT8 timings.

## v0.8.0 - 2026-12-23

- Added hub-ready dynamic-spatial `rectina-m5` and `rectina-m6` (`36.0 MB` `DynConv` INT8 ONNX on `archie-fox/vesuvius-lite-onnx`, bringing the hub to 8 2.5D readers; see `README.md` License section for upstream `m5`/`m6` provenance).
- Added `[p1, p99]` `robust_mad` normalization (`--norm robust-mad` / `--norm auto`) and automatic 75% tile stride default.

## v0.7.0 - 2026-12-22

- Added hub-ready `rectina-m4` (`36.0 MB` `DynConv` INT8), local `rectina-m5`/`m6` export presets, `.safetensors` export support, equal-scroll ROC-AUC in `bench`, and real 4-scroll Hero visuals.

## v0.6.0 - 2026-12-22

- Added zero-PyTorch `audit-pred` 3D pre-submission checks and Papyrology Plate renderer, GitHub Actions CI, and 4-scroll community CPU replication notes.

## v0.5.0 - 2026-12-22

- Added jump-masked, scale-aware `.tifxyz` S3 OME-Zarr streaming, 1-command `bench` on `onesheet-bench-pairs`, and zero-auth Colab quickstart notebook.

## v0.4.0 - 2026-12-21

- Added First Letters `verify` card (chiral lift + off-sheet localization) and `gt-audit` (`0/13` GP2027 reserved-scroll firewall + read-only GT disagreement triage).

## v0.3.1 - 2026-12-21

- Switched default INT8 export to zero-calibration `DynConv` (`DynamicQuantizeLinear` + `ConvInteger` -> exact FP32 into `InstanceNorm2d`) and added `--avx2-safe` 7-bit weight option.

## v0.3.0 - 2026-12-20

- Added direct S3/HTTP OME-Zarr + `.tifxyz` streaming, zero-PyTorch multi-model ONNX `ensemble` + chiral mosaic, `AF_Q75` antiflooding, and stdlib ONNX hub downloader (`run`).

## v0.2.0 - 2026-12-20

- Fixed `/ink/` head and `ConvTranspose` FP32 exclusion and added automatic FP32 decoder guard (`--quant-scope auto`) for high-weight-range decoders like Reader V4.

## v0.1.0 - 2026-12-18

- Initial MIT release: ONNX export/quantization, Conv-LoRA adaptation & lossless merge, ARM64 CPU `bfloat16` guard, and chiral/Z2/blank-FP audits.
