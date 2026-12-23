"""Unified CLI for vesuvius-lite: export, infer, run, ensemble, bench, verify, gt-audit, audit-pred, void-check, lora, and audit."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .audit import run_blank_fp_check, run_chiral_check, run_z2_check
from .hub import DEFAULT_HF_REPO


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if "passed" in payload and "mode" in payload:
        print(f"[{'PASS' if payload['passed'] else 'FAIL'}] {payload['mode']}")
    for k, v in payload.items():
        if k not in ("mode", "passed"):
            print(f"  {k}: {v}")


def _save_prob_map(prob: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suf = out_path.suffix.lower()
    if suf == ".npy":
        np.save(out_path, prob.astype(np.float32))
    elif suf in (".tif", ".tiff"):
        try:
            import tifffile

            tifffile.imwrite(str(out_path), prob.astype(np.float32))
        except ImportError:
            u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(u8, mode="L").save(out_path)
    else:
        u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="L").save(out_path)


def _load_input_stack(
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any] | None, np.ndarray | None]:
    """Load CT stack either from --input or by streaming --tifxyz + --zarr."""
    has_input = bool(getattr(args, "input", None))
    has_stream = bool(getattr(args, "tifxyz", None) or getattr(args, "zarr", None))
    if has_input and has_stream:
        raise ValueError("Provide either --input OR (--tifxyz and --zarr), not both.")
    if has_stream:
        if not (getattr(args, "tifxyz", None) and getattr(args, "zarr", None)):
            raise ValueError("Streaming mode requires both --tifxyz and --zarr.")
        from .s3_stream import extract_tifxyz_slab

        direction = getattr(args, "direction", "forward")
        extract_dir = "reverse" if direction == "reverse" else "forward"
        mask_jumps = bool(getattr(args, "mask_jumps", True))
        slab, stream_info, active_mask = extract_tifxyz_slab(
            args.tifxyz,
            args.zarr,
            layers=args.layers,
            step=args.step,
            direction=extract_dir,
            level=args.zarr_level,
            max_cache_mb=args.cache_mb,
            mask_jumps=mask_jumps,
            max_jump_vx=getattr(args, "max_jump_vx", None),
            upsample_to_1vx=bool(getattr(args, "upsample_to_1vx", False)),
            upsample_interp=str(getattr(args, "upsample_interp", "bilinear")),
            return_masks=True,
        )
        return slab, stream_info, (active_mask if mask_jumps else None)
    if not has_input:
        raise ValueError("Missing input: provide --input or (--tifxyz and --zarr).")

    from .onnx_runner import load_stack_array

    return load_stack_array(args.input, key=args.key), None, None


def _cmd_export(args: argparse.Namespace) -> int:
    from .hub import download_upstream_checkpoint, get_preset_spec
    from .model import load_public_reader
    from .onnx_runner import (
        export_onnx_fp32,
        load_stack_array,
        normalize_stack_zscore,
        quantize_onnx_int8_dynconv,
        quantize_onnx_int8_qdq,
    )

    preset_canon: str | None = None
    preset_meta: dict[str, Any] | None = None
    if args.preset:
        preset_canon, preset_meta = get_preset_spec(args.preset)

    ckpt_path: Path | None = Path(args.checkpoint) if args.checkpoint else None
    fetch_meta: dict[str, Any] | None = None
    if ckpt_path is None:
        if preset_canon is not None and args.fetch_upstream:
            ckpt_path, fetch_meta = download_upstream_checkpoint(
                preset_canon,
                cache_dir=args.cache_dir,
                base_url=args.upstream_base_url,
            )
        else:
            raise ValueError(
                "Missing checkpoint: pass --checkpoint <path.pth>, or pass --preset <name> --fetch-upstream."
            )

    out_fp32 = args.out_fp32
    out_int8 = args.out_int8
    if args.out_dir:
        out_root = Path(args.out_dir)
        stem = preset_canon or ckpt_path.stem
        if not out_fp32:
            out_fp32 = str(out_root / f"{stem}-fp32.onnx")
        if not out_int8 and not args.fp32_only:
            out_int8 = str(out_root / f"{stem}-int8.onnx")
    if args.fp32_only:
        out_int8 = None
    if not out_fp32:
        raise ValueError("Provide --out-fp32 <path.onnx> or --out-dir <dir>.")

    input_depth = int(args.input_depth) if args.input_depth is not None else int((preset_meta or {}).get("input_depth", 17))
    tile_size = int(args.tile_size) if args.tile_size is not None else 256
    dynamic_spatial = (
        bool(args.dynamic_spatial)
        if args.dynamic_spatial is not None
        else (args.quant_method == "dynconv")
    )

    model = load_public_reader(ckpt_path, input_depth=input_depth)
    fp32_path = export_onnx_fp32(
        model,
        out_fp32,
        input_depth=input_depth,
        tile_size=tile_size,
        opset_version=args.opset,
        dynamic_spatial=dynamic_spatial,
    )
    res: dict[str, Any] = {
        "command": "export",
        "checkpoint": str(ckpt_path),
        "input_depth": input_depth,
        "tile_size": tile_size,
        "dynamic_spatial": dynamic_spatial,
        "out_fp32": str(fp32_path),
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
    }
    if preset_canon is not None and preset_meta is not None:
        res["preset"] = preset_canon
        res["upstream_repo"] = preset_meta["upstream_repo"]
        res["upstream_file"] = preset_meta["upstream_file"]
        res["hub_hosted"] = bool(preset_meta.get("hub_hosted", True))
        if "recommended_tile_size" in preset_meta:
            res["recommended_tile_size"] = preset_meta["recommended_tile_size"]
    if fetch_meta is not None:
        res["upstream_fetch"] = fetch_meta

    if out_int8:
        if args.quant_method == "dynconv":
            qinfo = quantize_onnx_int8_dynconv(
                fp32_path,
                out_int8,
                quant_scope=args.quant_scope,
                avx2_safe=args.avx2_safe,
            )
        else:
            calib_tiles: list[np.ndarray] = []
            if args.calib_dir:
                files = sorted(glob.glob(str(Path(args.calib_dir) / "*.np*")))[: args.calib_limit]
                for f in files:
                    st = load_stack_array(f)
                    st = st[:, :tile_size, :tile_size]
                    if st.shape[1] < tile_size or st.shape[2] < tile_size:
                        pad = np.zeros((st.shape[0], tile_size, tile_size), dtype=st.dtype)
                        pad[:, : st.shape[1], : st.shape[2]] = st
                        st = pad
                    calib_tiles.append(normalize_stack_zscore(st)[None, None])
            elif args.synthetic_calib:
                rng = np.random.default_rng(0)
                for _ in range(args.calib_limit):
                    calib_tiles.append(
                        rng.standard_normal((1, 1, input_depth, tile_size, tile_size)).astype(np.float32)
                    )
            else:
                raise ValueError(
                    "--quant-method static-qdq requires either --calib-dir or --synthetic-calib"
                )

            qinfo = quantize_onnx_int8_qdq(
                fp32_path,
                out_int8,
                calib_tiles,
                quant_scope=args.quant_scope,
            )

        int8_p = Path(out_int8)
        res["out_int8"] = str(int8_p)
        res["int8_mb"] = round(int8_p.stat().st_size / (1024 * 1024), 2)
        res["quant_method"] = qinfo["quant_method"]
        if "avx2_safe" in qinfo:
            res["avx2_safe"] = qinfo["avx2_safe"]
        if "quantized_convs" in qinfo:
            res["quantized_convs"] = qinfo["quantized_convs"]
        res["excluded_nodes"] = qinfo["excluded_nodes"]
        res["calibration_tiles"] = qinfo["calibration_tiles"]
        res["quant_scope_requested"] = qinfo["quant_scope_requested"]
        res["quant_scope_resolved"] = qinfo["quant_scope_resolved"]
        res["decoder_max_abs_weight"] = qinfo["decoder_max_abs_weight"]
        res["auto_decoder_fp32_triggered"] = qinfo["auto_decoder_fp32_triggered"]

    _emit(res, args.json)
    return 0


def _run_single_model_infer(
    *,
    command_name: str,
    model_path: Path,
    backend: str,
    device: str,
    args: argparse.Namespace,
    extra_meta: dict[str, Any] | None = None,
) -> int:
    from .onnx_runner import ONNXInkRunner, predict_stack_2d

    stack, stream_info, active_mask = _load_input_stack(args)

    if backend == "onnx":
        runner: Any = ONNXInkRunner(model_path, threads=args.threads)
    else:
        from .model import load_public_reader
        from .onnx_runner import PyTorchInkRunner

        model = load_public_reader(model_path, input_depth=stack.shape[0])
        runner = PyTorchInkRunner(model, device=device, threads=args.threads)

    stride = int(args.stride) if args.stride is not None else max(1, (int(args.tile_size) * 3) // 4)
    norm_req = str(getattr(args, "norm", "zscore"))
    if norm_req == "auto":
        hub_meta = (extra_meta or {}).get("model_hub", {}) if extra_meta else {}
        norm_mode = str(hub_meta.get("recommended_norm", "zscore"))
    else:
        norm_mode = norm_req

    prob = predict_stack_2d(
        runner,
        stack,
        tile_size=args.tile_size,
        stride=stride,
        antiflood=args.antiflood,
        antiflood_threshold=args.antiflood_thr,
        norm=norm_mode,
    )
    if active_mask is not None:
        prob = np.where(active_mask, prob, 0.0).astype(np.float32)
    out_p = Path(args.out)
    _save_prob_map(prob, out_p)

    res: dict[str, Any] = {
        "command": command_name,
        "backend": backend,
        "device": "cpu" if backend == "onnx" else device,
        "input_shape": list(stack.shape),
        "tile_size": int(args.tile_size),
        "stride": stride,
        "norm": norm_mode,
        "antiflood": bool(args.antiflood),
        "out": str(out_p),
        "prob_max": round(float(prob.max()), 5),
        "prob_p995": round(float(np.percentile(prob, 99.5)), 5),
    }
    if args.antiflood:
        res["antiflood_threshold"] = float(args.antiflood_thr)
    if stream_info is not None:
        res["stream"] = stream_info
    if extra_meta:
        res.update(extra_meta)

    direction = getattr(args, "direction", "forward")
    out_rev = args.out_rev
    if direction == "both" and not out_rev:
        out_rev = str(out_p.with_name(f"{out_p.stem}_rev{out_p.suffix}"))

    if out_rev:
        rev_stack = stack[::-1].copy()
        prob_rev = predict_stack_2d(
            runner,
            rev_stack,
            tile_size=args.tile_size,
            stride=stride,
            antiflood=args.antiflood,
            antiflood_threshold=args.antiflood_thr,
            norm=norm_mode,
        )
        if active_mask is not None:
            prob_rev = np.where(active_mask, prob_rev, 0.0).astype(np.float32)
        out_rev_p = Path(out_rev)
        _save_prob_map(prob_rev, out_rev_p)
        res["out_rev"] = str(out_rev_p)
        res["rev_p995"] = round(float(np.percentile(prob_rev, 99.5)), 5)

    _emit(res, args.json)
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    backend = args.backend
    if backend == "auto":
        backend = "onnx" if model_path.suffix.lower() == ".onnx" else "pytorch"
    return _run_single_model_infer(
        command_name="infer",
        model_path=model_path,
        backend=backend,
        device=args.device,
        args=args,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    from .hub import resolve_onnx_model

    model_path, resolve_meta = resolve_onnx_model(
        args.model,
        hf_repo=args.hf_repo,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        base_url=args.base_url,
        precision=args.precision,
    )
    return _run_single_model_infer(
        command_name="run",
        model_path=model_path,
        backend="onnx",
        device="cpu",
        args=args,
        extra_meta={
            "precision": resolve_meta.get("precision_resolved"),
            "model_hub": resolve_meta,
        },
    )


def _cmd_ensemble(args: argparse.Namespace) -> int:
    from .ensemble import run_onnx_ensemble

    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_specs:
        raise ValueError("--models must contain at least one comma-separated model path or preset")

    stride = int(args.stride) if args.stride is not None else max(1, (int(args.tile_size) * 3) // 4)
    stack, stream_info, active_mask = _load_input_stack(args)
    res = run_onnx_ensemble(
        model_specs,
        stack,
        args.out_dir,
        out_ensemble=args.out,
        combine=args.combine,
        auto_polarity=args.auto_polarity,
        antiflood=args.antiflood,
        antiflood_threshold=args.antiflood_thr,
        min_ratio=args.min_ratio,
        min_signal=args.min_signal,
        threads=args.threads,
        tile_size=args.tile_size,
        stride=stride,
        norm=args.norm,
        hf_repo=args.hf_repo,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        base_url=args.base_url,
        precision=args.precision,
        spatial_mask=active_mask,
    )
    if stream_info is not None:
        res["stream"] = stream_info
    _emit(res, args.json)
    return 0


def _cmd_lora(args: argparse.Namespace) -> int:
    import torch

    from .lora import (
        adapt_lora,
        estimate_gpu_vram_gb,
        inject_lora_adapters,
        load_lora_adapter,
        merge_lora_adapters,
        save_lora_adapter,
    )
    from .model import Local3DStem2DUNet, count_unique_params, load_public_reader

    if args.lora_mode == "inspect":
        model = Local3DStem2DUNet()
        base_params = count_unique_params(model)
        info = inject_lora_adapters(model, rank=args.rank, alpha=args.alpha, scope=args.scope)
        t_params = info["trainable_params"]
        vram = estimate_gpu_vram_gb(
            info["total_params"], t_params, batch_size=args.batch_size, tile_size=args.tile_size
        )
        res = {
            "command": "lora inspect",
            "scope": args.scope,
            "rank": args.rank,
            "alpha": args.alpha,
            "base_params": base_params,
            "trainable_params": t_params,
            "trainable_pct": round(100.0 * t_params / base_params, 2),
            "adapter_fp16_mb": round((t_params * 2.0) / (1024**2), 2),
            "wrapped_conv2d": info["wrapped_conv2d"],
            "vram_estimate": vram,
        }
        _emit(res, args.json)
        return 0

    if args.lora_mode == "adapt":
        files = sorted(glob.glob(str(Path(args.patches_dir) / "*.npz")))[: args.max_patches]
        if not files:
            raise ValueError(f"No .npz training patches found in {args.patches_dir}")
        patches = []
        for f in files:
            with np.load(f) as d:
                st = d["stack_17"] if "stack_17" in d.files else d["stack_21"][2:19]
                patches.append(
                    {
                        "stack_17": st.copy(),
                        "ink_2d": d["ink_2d"].copy(),
                        "sup_2d": d["sup_2d"].copy(),
                    }
                )
        model = load_public_reader(args.checkpoint)
        stats = adapt_lora(
            model,
            patches,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            rank=args.rank,
            alpha=args.alpha,
            scope=args.scope,
            device=args.device,
            threads=args.threads,
        )
        out_adapter = save_lora_adapter(
            model, args.out_adapter, rank=args.rank, alpha=args.alpha, scope=args.scope
        )
        stats["command"] = "lora adapt"
        stats["out_adapter"] = str(out_adapter)
        stats["adapter_mb"] = round(out_adapter.stat().st_size / (1024 * 1024), 2)
        if args.out_merged:
            n_merged = merge_lora_adapters(model)
            out_m = Path(args.out_merged)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.to("cpu").state_dict()}, out_m)
            stats["merged_layers"] = n_merged
            stats["out_merged"] = str(out_m)
        _emit(stats, args.json)
        return 0

    if args.lora_mode == "merge":
        model = load_public_reader(args.checkpoint)
        info = load_lora_adapter(model, args.adapter, merge=True)
        out_m = Path(args.out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.to("cpu").state_dict()}, out_m)
        info["command"] = "lora merge"
        info["out"] = str(out_m)
        _emit(info, args.json)
        return 0

    raise ValueError(f"Unknown lora subcommand: {args.lora_mode}")


def _parse_int_tuple(raw: str | None, expected_len: int, flag_name: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if expected_len == 2 and len(parts) == 1:
        val = int(parts[0])
        return (val, val)
    if len(parts) != expected_len:
        raise ValueError(f"{flag_name} expects {expected_len} comma-separated integers, got {raw!r}")
    return tuple(int(p) for p in parts)


def _cmd_bench(args: argparse.Namespace) -> int:
    from .bench import format_bench_summary_markdown, run_precision_benchmark

    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_specs:
        raise ValueError("--models must contain at least one comma-separated model preset or path")

    res = run_precision_benchmark(
        model_specs=model_specs,
        bench_dir=args.bench_dir,
        fetch_bench=args.fetch_bench,
        bench_url=args.bench_url,
        fp32_dir=args.fp32_dir,
        out_dir=args.out_dir,
        threads=args.threads,
        warmup=args.warmup,
        timing_runs=args.timing_runs,
        verify_sha256=not args.skip_sha256,
        norm=args.norm,
        hf_repo=args.hf_repo,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        base_url=args.base_url,
        precision=args.precision,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_bench_summary_markdown(res))
        if res.get("outputs"):
            for k, v in res["outputs"].items():
                print(f"  {k}: {v}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .verify import run_verify

    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
    crop_zyx_raw = _parse_int_tuple(args.crop_zyx, 3, "--crop-zyx")
    patch_hw_raw = _parse_int_tuple(args.patch_size, 2, "--patch-size") or (256, 256)
    crop_zyx = (crop_zyx_raw[0], crop_zyx_raw[1], crop_zyx_raw[2]) if crop_zyx_raw else None
    patch_hw = (patch_hw_raw[0], patch_hw_raw[1])

    res = run_verify(
        out_dir=args.out_dir,
        input_path=args.input,
        input_key=args.key,
        tifxyz_dir=args.tifxyz,
        zarr_store=args.zarr,
        zarr_level=args.zarr_level,
        cache_mb=args.cache_mb,
        mask_jumps=args.mask_jumps,
        max_jump_vx=args.max_jump_vx,
        upsample_to_1vx=args.upsample_to_1vx,
        upsample_interp=args.upsample_interp,
        crop_zyx=crop_zyx,
        patch_size=patch_hw,
        prob_map_path=args.prob_map,
        prob_rev_path=args.prob_rev,
        prob_minus_path=args.prob_minus,
        prob_plus_path=args.prob_plus,
        ct_path=args.ct,
        model_specs=model_specs,
        chiral_mode=args.chiral_mode,
        polarity=args.polarity,
        depth_offset=args.depth_offset,
        skip_offsheet=args.skip_offsheet,
        combine=args.combine,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        antiflood=args.antiflood,
        antiflood_threshold=args.antiflood_thr,
        min_signal=args.min_signal,
        min_chiral_signal=args.min_chiral_signal,
        min_chiral_ratio=args.min_chiral_ratio,
        min_offsheet_ratio=args.min_offsheet_ratio,
        threads=args.threads,
        hf_repo=args.hf_repo,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        base_url=args.base_url,
        precision=args.precision,
        candidate_label=args.label,
    )
    _emit(res, args.json)
    if args.strict:
        return 0 if res["verdict"] == "PASS" else 1
    return 0


def _cmd_gt_audit(args: argparse.Namespace) -> int:
    from .gt_audit import run_gt_audit

    targets: list[str] = []
    for item in (args.firewall or []):
        targets.append(item)
    if args.manifest:
        targets.append(args.manifest)
    if args.dataset_dir:
        targets.append(args.dataset_dir)

    model_specs = [m.strip() for m in (args.models or "").split(",") if m.strip()]
    res = run_gt_audit(
        out_dir=args.out_dir,
        firewall_targets=targets,
        safety_margin_voxels=args.safety_margin,
        ct_path=args.ct,
        ct_key=args.ct_key,
        gt_path=args.gt,
        gt_key=args.gt_key,
        sup_path=args.sup_mask,
        gt_mode=args.gt_mode,
        prob_path=args.prob,
        prob_key=args.prob_key,
        prob_rev_path=args.prob_rev,
        prob_minus_path=args.prob_minus,
        prob_plus_path=args.prob_plus,
        normal_path=args.normal,
        model_specs=model_specs,
        depth_offset=args.depth_offset,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        antiflood=args.antiflood,
        antiflood_threshold=args.antiflood_thr,
        high_thr=args.high_thr,
        low_thr=args.low_thr,
        min_area=args.min_area,
        min_interior_dist=args.min_interior_dist,
        min_chiral_ratio=args.min_chiral_ratio,
        min_offsheet_ratio=args.min_offsheet_ratio,
        top_k=args.top_k,
        threads=args.threads,
        hf_repo=args.hf_repo,
        cache_dir=args.cache_dir,
        local_dir=args.local_dir,
        base_url=args.base_url,
        precision=args.precision,
    )
    _emit(res, args.json)
    return 0 if res["passed"] else 1


def _cmd_audit_pred(args: argparse.Namespace) -> int:
    from .audit_pred import run_audit_pred

    crop_zyx_raw = _parse_int_tuple(args.crop_zyx, 3, "--crop-zyx")
    crop_size_raw = _parse_int_tuple(args.crop_size, 3, "--crop-size") or (64, 256, 256)
    crop_zyx = (crop_zyx_raw[0], crop_zyx_raw[1], crop_zyx_raw[2]) if crop_zyx_raw else None
    crop_size = (crop_size_raw[0], crop_size_raw[1], crop_size_raw[2])

    res = run_audit_pred(
        pred_path=args.pred,
        ct_path=args.ct,
        pred_zflip_path=args.pred_zflip,
        out_dir=args.out_dir,
        pred_key=args.pred_key,
        ct_key=args.ct_key,
        zarr_level=args.zarr_level,
        crop_zyx=crop_zyx,
        crop_size=crop_size,
        cache_mb=args.cache_mb,
        z_axis=args.z_axis,
        unflip_z=not args.no_unflip,
        z2_tol=args.z2_tol,
        ply_min=args.ply_min,
        ply_max=args.ply_max,
        nominal_offset=args.nominal_offset,
        min_suppression_ratio=args.min_suppression,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        voxel_um=args.voxel_um,
        label=args.label,
        skip_plate=args.skip_plate,
    )
    _emit(res, args.json)
    if args.strict:
        return 0 if res["verdict"] == "PASS" else 1
    return 0 if res["verdict"] != "FAIL" else 1


def _cmd_void_check(args: argparse.Namespace) -> int:
    from .void_check import run_void_check

    res = run_void_check(
        ct_path=args.ct,
        prob_path=args.prob,
        ct_key=args.ct_key,
        prob_key=args.prob_key,
        valid_mask_path=args.valid_mask,
        out_png=args.out_png,
        out_dir=args.out_dir,
        label=args.label,
        center_offset=args.center_offset,
        half_depth=args.half_depth,
        wall_half=args.wall_half,
        papyrus_side=args.papyrus_side,
        sigma_xy=args.sigma,
        void_threshold=args.void_thr,
        ct_scale=args.ct_scale,
        dilation_radius=args.dilation_radius,
        border_margin=args.border_margin,
        ink_threshold=args.ink_thr,
        bg_threshold=args.bg_thr,
        max_wall_void=args.max_wall_void,
        max_pap_void=args.max_pap_void,
        max_p25=args.max_p25,
        max_p50=args.max_p50,
        max_active_pct=args.max_active_pct,
        min_comp_area=args.min_comp_area,
    )
    _emit(res, args.json)
    return 0 if res["passed"] else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.audit_mode == "gt-audit":
        return _cmd_gt_audit(args)
    if args.audit_mode == "pred":
        return _cmd_audit_pred(args)
    if args.audit_mode == "void-check":
        return _cmd_void_check(args)
    if args.audit_mode == "chiral-check":
        res = run_chiral_check(
            args.fwd,
            args.rev,
            args.compare,
            args.out_png,
            args.out_chiral,
            args.min_ratio,
            args.min_signal,
            args.key,
        )
    elif args.audit_mode == "z2-check":
        res = run_z2_check(args.normal, args.flipped, args.tol, args.unflip, args.z_axis, args.key)
    else:
        res = run_blank_fp_check(args.pred, args.threshold_u8, args.max_fp_rate, args.key)

    _emit(res, args.json)
    return 0 if res["passed"] else 1


def _add_input_and_stream_args(parser: argparse.ArgumentParser, *, include_direction: bool = True) -> None:
    parser.add_argument("--input", default=None, help="Input (D, H, W) .npy/.npz or slice directory.")
    parser.add_argument("--tifxyz", default=None, help="Surface mesh .tifxyz directory (x.tif, y.tif, z.tif).")
    parser.add_argument("--zarr", default=None, help="HTTP/S3 OME-Zarr v2 URL or local Zarr v2 directory.")
    parser.add_argument("--layers", type=int, default=17, help="Normal-offset slab layers for --tifxyz (default: 17).")
    parser.add_argument("--step", type=float, default=1.0, help="Normal-offset voxel step for --tifxyz (default: 1.0).")
    if include_direction:
        parser.add_argument(
            "--direction",
            choices=("forward", "reverse", "both"),
            default="forward",
            help="Normal-offset slab direction for --tifxyz (default: forward).",
        )
    parser.add_argument("--zarr-level", default="0", help="OME-Zarr multiscale resolution level (default: 0).")
    parser.add_argument("--cache-mb", type=float, default=512.0, help="Bounded LRU chunk cache cap in MB (default: 512).")
    parser.add_argument(
        "--mask-jumps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask (0,0,0)/<=0 invalid nodes and wrap-jump cliffs (|grad| > 2*step) during .tifxyz streaming (default: enabled).",
    )
    parser.add_argument(
        "--max-jump-vx",
        type=float,
        default=None,
        help="Optional explicit 3D jump threshold in voxels for .tifxyz jump masking (default: auto 2.0 * median_step).",
    )
    parser.add_argument(
        "--upsample-to-1vx",
        action="store_true",
        help="Upsample coarse .tifxyz sheets (meta.json scale < 1) to native 1-voxel resolution before sampling.",
    )
    parser.add_argument(
        "--upsample-interp",
        choices=("bilinear", "bicubic"),
        default="bilinear",
        help="Interpolation mode for --upsample-to-1vx (default: bilinear).",
    )
    parser.add_argument("--key", default=None, help="Array key when reading .npz files.")


def _add_antiflood_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--antiflood",
        action="store_true",
        help="Apply monotonic AF_Q75 logit excess centering (0.0000 ROC loss, suppresses blank-sheet flooding).",
    )
    parser.add_argument(
        "--antiflood-thr",
        type=float,
        default=-2.0,
        help="AF_Q75 logit excess threshold (default: -2.0).",
    )


def _add_hub_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_REPO,
        help=f"HuggingFace repo for pre-quantized INT8 ONNX models (default: {DEFAULT_HF_REPO}).",
    )
    parser.add_argument("--cache-dir", default=None, help="Local ONNX download cache directory.")
    parser.add_argument("--local-dir", default=None, help="Optional local directory with staged ONNX files.")
    parser.add_argument("--base-url", default=None, help="Optional custom HTTP base URL instead of HuggingFace.")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "int8"),
        default=None,
        help=(
            "ONNX precision: auto (default or $VESUVIUS_LITE_PRECISION; selects int8 on ARM64/VNNI "
            "and prefers local/hosted fp32 on x86 AVX2 with safe int8 fallback), fp32, or int8."
        ),
    )


def _add_void_check_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ct", required=True, help="Input 3D (D, H, W) CT surface slab (.npy, .npz, .tif, or slice dir).")
    parser.add_argument("--prob", required=True, help="Input 2D (H, W) ink probability map (.npy, .npz, .png, or .tif).")
    parser.add_argument("--ct-key", default=None, help="Array key when reading --ct .npz files.")
    parser.add_argument("--prob-key", default=None, help="Array key when reading --prob .npz files.")
    parser.add_argument("--valid-mask", default=None, help="Optional 2D valid/interior mask (.npy/.png/.tif).")
    parser.add_argument("--out-png", default=None, help="Optional path to save RGB diagnostic overlay PNG.")
    parser.add_argument("--out-dir", default=None, help="Optional directory for void_check_overlay.png and void_check_report.json.")
    parser.add_argument("--label", default=None, help="Optional sample label printed on the diagnostic overlay PNG.")
    parser.add_argument("--center-offset", type=int, default=0, help="Depth offset in voxels relative to D // 2 (default: 0).")
    parser.add_argument("--half-depth", type=int, default=8, help="Local half-depth window around center slice (default: 8).")
    parser.add_argument("--wall-half", type=int, default=2, help="Surface wall half-depth around center slice (default: 2).")
    parser.add_argument(
        "--papyrus-side",
        choices=("auto", "+n", "-n"),
        default="auto",
        help="Papyrus body direction relative to sheet center: auto (default), +n, or -n.",
    )
    parser.add_argument("--sigma", type=float, default=2.0, help="In-plane Gaussian smoothing sigma in px (default: 2.0).")
    parser.add_argument(
        "--void-thr",
        type=float,
        default=65.0,
        help="Smoothed CT void/cavity threshold (default: 65.0 on 8-bit scale; configurable for scan range).",
    )
    parser.add_argument(
        "--ct-scale",
        choices=("auto", "raw", "u8"),
        default="auto",
        help="CT intensity scaling: auto (maps uint16/[0,1] float to 0..255 when --void-thr<=255), raw, or u8.",
    )
    parser.add_argument("--dilation-radius", type=int, default=5, help="Disk dilation radius in px around cavities (default: 5).")
    parser.add_argument("--border-margin", type=int, default=16, help="Interior border margin in px (default: 16).")
    parser.add_argument("--ink-thr", type=float, default=0.50, help="Predicted ink probability threshold (default: 0.50).")
    parser.add_argument("--bg-thr", type=float, default=0.32, help="Background probability threshold (default: 0.32).")
    parser.add_argument("--max-wall-void", type=float, default=0.25, help="Max allowed wall void overlap on ink for PASS (default: 0.25).")
    parser.add_argument("--max-pap-void", type=float, default=0.35, help="Max allowed subsurface papyrus void overlap on ink for PASS (default: 0.35).")
    parser.add_argument("--max-p25", type=float, default=0.38, help="Anti-flood max p25 probability for PASS (default: 0.38).")
    parser.add_argument("--max-p50", type=float, default=0.48, help="Anti-flood max p50 probability for PASS (default: 0.48).")
    parser.add_argument("--max-active-pct", type=float, default=35.0, help="Anti-flood max active ink coverage pct for PASS (default: 35.0).")
    parser.add_argument("--min-comp-area", type=int, default=150, help="Minimum connected-component area in px for stroke count (default: 150).")


def _add_gt_audit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--firewall",
        nargs="+",
        default=[],
        help="Manifest(s), file(s), or dataset folder(s) to check against the 13 GP2027 reserved scrolls.",
    )
    parser.add_argument("--manifest", default=None, help="Alias for --firewall (JSON/CSV training manifest).")
    parser.add_argument("--dataset-dir", default=None, help="Alias for --firewall (dataset directory to scan).")
    parser.add_argument(
        "--safety-margin",
        type=int,
        default=128,
        help="Voxel safety buffer below reserved top-1/3 z-boundary (default: 128).",
    )
    parser.add_argument("--ct", default=None, help="Public 2D or 3D CT patch/stack (.npy/.npz/.tif/dir).")
    parser.add_argument("--ct-key", default=None, help="Array key for --ct .npz files.")
    parser.add_argument("--gt", default=None, help="Read-only GT ink mask (.npy/.npz/.png/.tif; never modified).")
    parser.add_argument("--gt-key", default=None, help="Array key for --gt .npz files.")
    parser.add_argument("--sup-mask", default=None, help="Optional supervision/valid mask matching --gt.")
    parser.add_argument(
        "--gt-mode",
        choices=("auto", "binary", "ternary"),
        default="auto",
        help="GT mask encoding: auto, binary (>0=ink), or ternary (0=ignore, 1=bg, 2=ink).",
    )
    parser.add_argument("--prob", default=None, help="Precomputed 2D/3D model probability map (.npy/.npz/.png/.tif).")
    parser.add_argument("--prob-key", default=None, help="Array key for --prob .npz files.")
    parser.add_argument("--prob-rev", default=None, help="Optional reversed-depth/180-deg control probability map.")
    parser.add_argument("--prob-minus", default=None, help="Optional -8vx off-sheet probability map.")
    parser.add_argument("--prob-plus", default=None, help="Optional +8vx off-sheet probability map.")
    parser.add_argument("--normal", default=None, help="Optional surface normal map (3,H,W) or (H,W,3) for fold triage.")
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated DynConv ONNX presets/paths to compute prob/rev/off-sheet automatically.",
    )
    parser.add_argument("--depth-offset", type=int, default=8, help="Off-sheet depth shift in voxels (default: 8).")
    parser.add_argument("--tile-size", type=int, default=256, help="ONNX tile size (default: 256).")
    parser.add_argument("--tile-stride", type=int, default=None, help="ONNX tile stride (default: tile_size // 2).")
    parser.add_argument("--high-thr", type=float, default=0.65, help="High-confidence model threshold (default: 0.65).")
    parser.add_argument("--low-thr", type=float, default=0.20, help="Low-confidence model threshold on GT=1 (default: 0.20).")
    parser.add_argument("--min-area", type=int, default=16, help="Minimum connected-component area in px (default: 16).")
    parser.add_argument("--min-interior-dist", type=float, default=4.0, help="Min distance from GT=1 for missing-GT stroke (default: 4.0).")
    parser.add_argument("--min-chiral-ratio", type=float, default=1.8, help="Min chiral lift for missing-GT stroke (default: 1.8).")
    parser.add_argument("--min-offsheet-ratio", type=float, default=1.35, help="Min off-sheet localization ratio (default: 1.35).")
    parser.add_argument("--top-k", type=int, default=6, help="Number of top disagreements in report/strip (default: 6).")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread cap when using --models (default: 4).")
    parser.add_argument("--out-dir", default=None, help="Output directory for gt_audit_report.json and gt_audit_strip.png.")
    _add_antiflood_args(parser)
    _add_hub_args(parser)


def _add_audit_pred_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pred", required=True, help="3D ink prediction volume (.tif, .npy, .npz, .zarr, or slice dir).")
    parser.add_argument("--ct", default=None, help="Optional matching 3D CT volume for air-crack/void-rim FP audit and overlay.")
    parser.add_argument("--pred-zflip", default=None, help="Optional Z-flipped prediction volume for exact Z2 flip-consistency check.")
    parser.add_argument("--out-dir", default=None, help="Output directory for audit_plate.png and audit_pred_report.json.")
    parser.add_argument("--pred-key", default=None, help="Array key when reading --pred / --pred-zflip .npz files.")
    parser.add_argument("--ct-key", default=None, help="Array key when reading --ct .npz files.")
    parser.add_argument("--zarr-level", default="0", help="OME-Zarr multiscale level (default: 0).")
    parser.add_argument("--crop-zyx", default=None, help="Optional Z,Y,X crop center for large volumes or .zarr stores.")
    parser.add_argument("--crop-size", default="64,256,256", help="Crop D,H,W shape for --crop-zyx (default: 64,256,256).")
    parser.add_argument("--cache-mb", type=float, default=256.0, help="LRU chunk cache cap in MB for .zarr inputs (default: 256).")
    parser.add_argument("--z-axis", type=int, choices=(0, 1, 2), default=0, help="Depth/sheet-normal axis (default: 0).")
    parser.add_argument("--no-unflip", action="store_true", help="Do not unflip --pred-zflip along --z-axis before comparison.")
    parser.add_argument("--z2-tol", type=float, default=1e-3, help="Max abs diff tolerance for exact Z2 PASS (default: 1e-3).")
    parser.add_argument("--ply-min", type=int, default=6, help="Min off-sheet cross-ply offset in voxels (default: 6).")
    parser.add_argument("--ply-max", type=int, default=10, help="Max off-sheet cross-ply offset in voxels (default: 10).")
    parser.add_argument("--nominal-offset", type=int, default=8, help="Nominal cross-ply offset for plate guides (default: 8).")
    parser.add_argument("--min-suppression", type=float, default=2.0, help="Min peak-to-offsheet suppression ratio for PASS (default: 2.0).")
    parser.add_argument("--tile-size", type=int, default=None, help="Optional inference tile size for seam checks (default: auto-scan).")
    parser.add_argument("--tile-stride", type=int, default=None, help="Optional tile stride for 50%%-overlap seam checks.")
    parser.add_argument("--voxel-um", type=float, default=8.0, help="Voxel size in microns for physical scale bar (default: 8.0).")
    parser.add_argument("--label", default=None, help="Optional sample label printed on audit_plate.png.")
    parser.add_argument("--skip-plate", action="store_true", help="Skip rendering audit_plate.png (write JSON report only).")
    parser.add_argument("--strict", action="store_true", help="Return exit code 1 on WARN as well as FAIL.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vesuvius-lite",
        description="Zero-PyTorch multi-scroll CPU ink engine (DynConv INT8 ONNX across Rectina M4-M6, Argus V3, Reader V3/V4, ScribblePU, ink-9um), S3 OME-Zarr streaming, Conv-LoRA, and 3D pre-submission checks.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--json", action="store_true", help="Print JSON output to stdout.")
    sub = p.add_subparsers(dest="command", required=True)

    # export
    pe = sub.add_parser("export", help="Export a public MIT .pth/.safetensors checkpoint (incl. rectina-m4/m5/m6) to FP32 / DynConv INT8 ONNX.")
    pe.add_argument(
        "--preset",
        default=None,
        help="Optional model preset (rectina-m4, rectina-m5, rectina-m6, argus-v3, reader-v3, reader-v4, scribble-pu, ink-9um).",
    )
    pe.add_argument("--checkpoint", default=None, help="Path to public MIT .pth or .safetensors checkpoint.")
    pe.add_argument(
        "--fetch-upstream",
        action="store_true",
        help="When --preset is set and --checkpoint is omitted, download the upstream MIT checkpoint via urllib.",
    )
    pe.add_argument("--cache-dir", default=None, help="Cache directory for --fetch-upstream downloads.")
    pe.add_argument("--upstream-base-url", default=None, help="Optional base URL override for --fetch-upstream.")
    pe.add_argument("--out-dir", default=None, help="Output directory to auto-write <preset>-fp32.onnx and <preset>-int8.onnx.")
    pe.add_argument("--out-fp32", default=None, help="Output FP32 .onnx path.")
    pe.add_argument("--out-int8", default=None, help="Optional output INT8 .onnx path.")
    pe.add_argument(
        "--fp32-only",
        action="store_true",
        help="Export only FP32 ONNX (skip INT8 quantization; useful for fast FP32 on x86 AVX2 CPUs).",
    )
    pe.add_argument(
        "--quant-method",
        choices=("dynconv", "static-qdq"),
        default="dynconv",
        help="INT8 quantization method: dynconv (default, zero calibration) or static-qdq (legacy).",
    )
    pe.add_argument(
        "--avx2-safe",
        action="store_true",
        help="Use 7-bit symmetric weights [-63, 63] in dynconv to prevent pre-VNNI x86 AVX2 saturation.",
    )
    pe.add_argument("--calib-dir", default=None, help="Directory of .npy/.npz CT stacks (static-qdq only).")
    pe.add_argument("--calib-limit", type=int, default=4, help="Max calibration tiles for static-qdq (default: 4).")
    pe.add_argument("--synthetic-calib", action="store_true", help="Random Gaussian calibration (static-qdq smoke tests).")
    pe.add_argument("--input-depth", type=int, default=17, help="Input Z depth (default: 17).")
    pe.add_argument("--tile-size", type=int, default=256, help="Export tile size (default: 256).")
    pe.add_argument(
        "--dynamic-spatial",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Export with dynamic batch/height/width axes (default: enabled for dynconv so 128/256/384px tiles all run natively).",
    )
    pe.add_argument("--opset", type=int, default=18, help="ONNX opset version (default: 18).")
    pe.add_argument(
        "--quant-scope",
        choices=("auto", "all", "encoder"),
        default="auto",
        help="INT8 quantization scope: auto (FP32 decoder guard for Reader V4), all, or encoder (default: auto).",
    )

    # infer
    pi = sub.add_parser("infer", help="Run tiled streaming ink inference on a CT stack or S3 Zarr + .tifxyz.")
    pi.add_argument("--model", required=True, help="Path to .onnx or .pth model.")
    _add_input_and_stream_args(pi, include_direction=True)
    pi.add_argument("--out", required=True, help="Output 2D probability map (.npy, .png, or .tif).")
    pi.add_argument("--out-rev", default=None, help="Optional reversed-Z probability map for chiral-check.")
    pi.add_argument("--backend", choices=("auto", "onnx", "pytorch"), default="auto")
    pi.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    pi.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4).")
    pi.add_argument("--tile-size", type=int, default=256, help="Tile size (default: 256).")
    pi.add_argument("--stride", type=int, default=None, help="Tile stride (default: 75%% of tile-size, e.g. 192 for 256px).")
    pi.add_argument(
        "--norm",
        choices=("zscore", "robust-mad", "auto"),
        default="zscore",
        help="Per-tile CT normalization: zscore (default), robust-mad ([p1, p99] villa/Rectina rule), or auto.",
    )
    _add_antiflood_args(pi)

    # run (zero-PyTorch 1-command pre-quantized ONNX hub runner)
    pr = sub.add_parser("run", help="Download a pre-quantized INT8 ONNX model and run CPU inference in 1 command.")
    pr.add_argument(
        "--model",
        required=True,
        help="Hub preset (rectina-m6, rectina-m5, rectina-m4, argus-v3, reader-v3, reader-v4, scribble-pu, ink-9um) or local .onnx path.",
    )
    _add_input_and_stream_args(pr, include_direction=True)
    pr.add_argument("--out", required=True, help="Output 2D probability map (.npy, .png, or .tif).")
    pr.add_argument("--out-rev", default=None, help="Optional reversed-Z probability map for chiral-check.")
    pr.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4).")
    pr.add_argument("--tile-size", type=int, default=256, help="Tile size (default: 256; rectina-m5/m6 also support native 128/384).")
    pr.add_argument("--stride", type=int, default=None, help="Tile stride (default: 75%% of tile-size, e.g. 192 for 256px).")
    pr.add_argument(
        "--norm",
        choices=("zscore", "robust-mad", "auto"),
        default="zscore",
        help="Per-tile CT normalization: zscore (default), robust-mad ([p1, p99] villa/Rectina rule), or auto (uses preset recommendation).",
    )
    _add_antiflood_args(pr)
    _add_hub_args(pr)

    # ensemble (zero-PyTorch multi-model INT8 ensemble + auto chiral mosaic)
    pens = sub.add_parser("ensemble", help="Run a zero-PyTorch multi-model INT8 ONNX ensemble + chiral mosaic.")
    pens.add_argument(
        "--models",
        required=True,
        help="Comma-separated .onnx paths or preset names (e.g. rectina-m6,rectina-m5,argus-v3,reader-v4).",
    )
    _add_input_and_stream_args(pens, include_direction=False)
    pens.add_argument("--out-dir", required=True, help="Output directory for maps, mosaic PNG, and run_record.json.")
    pens.add_argument("--out", default=None, help="Optional explicit path for ensemble probability map (.png/.tif/.npy).")
    pens.add_argument("--combine", choices=("logit", "prob"), default="logit", help="Ensemble averaging space (default: logit).")
    pens.add_argument("--auto-polarity", action="store_true", help="Run fwd & rev depth order and auto-flag reading side.")
    pens.add_argument("--min-ratio", type=float, default=1.5, help="Min fwd/rev p995 ratio for polarity pass (default: 1.5).")
    pens.add_argument("--min-signal", type=float, default=0.05, help="Min p995 signal for polarity pass (default: 0.05).")
    pens.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4).")
    pens.add_argument("--tile-size", type=int, default=256, help="Tile size (default: 256).")
    pens.add_argument("--stride", type=int, default=None, help="Tile stride (default: 75%% of tile-size, e.g. 192 for 256px).")
    pens.add_argument(
        "--norm",
        choices=("zscore", "robust-mad", "auto"),
        default="zscore",
        help="Per-tile CT normalization: zscore (default), robust-mad ([p1, p99] villa/Rectina rule), or auto (per-model recommendation).",
    )
    _add_antiflood_args(pens)
    _add_hub_args(pens)

    # bench (1-command zero-PyTorch precision benchmark on onesheet-bench-pairs)
    from .bench import DEFAULT_BENCH_MODELS, DEFAULT_BENCH_URL

    pb = sub.add_parser(
        "bench",
        help="Reproduce the 40-pair onesheet-bench-pairs FP32-vs-INT8 precision benchmark on CPU (zero PyTorch).",
    )
    pb.add_argument(
        "--models",
        default=",".join(DEFAULT_BENCH_MODELS),
        help=(
            "Comma-separated presets, local .onnx paths, or preset=path.onnx mappings "
            f"(default: {','.join(DEFAULT_BENCH_MODELS)})."
        ),
    )
    pb.add_argument(
        "--bench-dir",
        default=None,
        help="Path to onesheet-bench-pairs directory (default: ~/.cache/vesuvius-lite/onesheet-bench-pairs).",
    )
    pb.add_argument(
        "--fetch-bench",
        action="store_true",
        help="Automatically download and extract onesheet-bench-pairs v0.9.0 if missing.",
    )
    pb.add_argument(
        "--bench-url",
        default=DEFAULT_BENCH_URL,
        help="Optional custom URL for onesheet-bench-pairs.zip.",
    )
    pb.add_argument(
        "--fp32-dir",
        default=None,
        help="Optional directory with <model>_fp32 reference prediction folders.",
    )
    pb.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory for bench_report.json and bench_summary.md.",
    )
    pb.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4).")
    pb.add_argument("--warmup", type=int, default=1, help="Warmup forward passes before latency timing (default: 1).")
    pb.add_argument("--timing-runs", type=int, default=3, help="Timed forward passes for median ms/tile (default: 3).")
    pb.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification of benchmark chips.")
    pb.add_argument(
        "--norm",
        choices=("zscore", "robust-mad", "auto"),
        default="zscore",
        help="Per-tile CT normalization: zscore (default, matches onesheet-bench-pairs protocol), robust-mad, or auto.",
    )
    _add_hub_args(pb)

    # verify (one-command First Letters $50K candidate verification card)
    pv = sub.add_parser(
        "verify",
        help="Generate a First Letters candidate verification card (chiral lift + -8/0/+8 off-sheet + Hann tiles).",
    )
    _add_input_and_stream_args(pv, include_direction=False)
    pv.add_argument("--crop-zyx", default=None, help="Optional Z,Y,X patch center to crop from 3D volume or --zarr.")
    pv.add_argument("--patch-size", default="256,256", help="Patch H,W (or single int) for --crop-zyx (default: 256,256).")
    pv.add_argument("--prob-map", default=None, help="Optional precomputed ink probability map (skip ONNX inference).")
    pv.add_argument("--prob-rev", default=None, help="Optional precomputed reversed/180-deg control map for --prob-map.")
    pv.add_argument("--prob-minus", default=None, help="Optional precomputed -8vx off-sheet map for --prob-map.")
    pv.add_argument("--prob-plus", default=None, help="Optional precomputed +8vx off-sheet map for --prob-map.")
    pv.add_argument("--ct", default=None, help="Optional CT slice/stack background for --prob-map verification card.")
    pv.add_argument(
        "--models",
        default="argus-v3,reader-v3,reader-v4",
        help="Comma-separated DynConv ONNX presets or paths (default: argus-v3,reader-v3,reader-v4).",
    )
    pv.add_argument("--out-dir", required=True, help="Output directory for verify_card.png, verify_report.json, and maps.")
    pv.add_argument(
        "--chiral-mode",
        choices=("depth-reverse", "rot180", "both"),
        default="depth-reverse",
        help="Orientation control: depth-reverse (180 deg normal flip, default), rot180, or both.",
    )
    pv.add_argument(
        "--polarity",
        choices=("auto", "forward", "reverse"),
        default="auto",
        help="Reading-side selection for chiral lift (default: auto).",
    )
    pv.add_argument("--depth-offset", type=int, default=8, help="Off-sheet depth shift in voxels (default: 8).")
    pv.add_argument("--skip-offsheet", action="store_true", help="Skip +/-depth-offset off-sheet bleed evaluation.")
    pv.add_argument("--combine", choices=("logit", "prob"), default="logit", help="Ensemble averaging space (default: logit).")
    pv.add_argument("--tile-size", type=int, default=256, help="Hann-windowed tile size (default: 256).")
    pv.add_argument("--tile-stride", type=int, default=None, help="Tile stride (default: tile_size // 2 for 50%% Hann overlap).")
    pv.add_argument("--min-signal", type=float, default=0.15, help="Min p99 reading signal for PASS (default: 0.15).")
    pv.add_argument("--min-chiral-signal", type=float, default=0.10, help="Min p99 clean chiral signal for PASS (default: 0.10).")
    pv.add_argument("--min-chiral-ratio", type=float, default=1.5, help="Min chiral lift ratio for PASS (default: 1.5).")
    pv.add_argument("--min-offsheet-ratio", type=float, default=1.35, help="Min on/off-sheet localization ratio for PASS (default: 1.35).")
    pv.add_argument("--label", default=None, help="Optional candidate label printed on verify_card.png.")
    pv.add_argument("--strict", action="store_true", help="Return exit code 1 unless verdict is PASS.")
    pv.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4).")
    _add_antiflood_args(pv)
    _add_hub_args(pv)

    # gt-audit (top-level GP2027 firewall + GT disagreement triage)
    pgt = sub.add_parser(
        "gt-audit",
        help="Audit GP2027 reserved-scroll firewall (0/13) and 3D/2D GT vs model disagreements (read-only on GT).",
    )
    _add_gt_audit_args(pgt)

    # audit-pred (fast zero-PyTorch 3D ink prediction diagnostic + papyrology plate)
    pap = sub.add_parser(
        "audit-pred",
        help="Audit any 3D ink prediction volume (+/-8vx bleed, Z2, air-crack FPs, seams, calibration) + Papyrology Plate PNG.",
    )
    _add_audit_pred_args(pap)

    # void-check (zero-ML coherent subsurface delamination-cavity check)
    pvc = sub.add_parser(
        "void-check",
        help="Zero-ML coherent subsurface delamination-cavity & anti-flooding check for 2.5D ink maps on CT slabs.",
    )
    _add_void_check_args(pvc)

    # lora
    pl = sub.add_parser("lora", help="Inspect, fine-tune, or losslessly merge Conv-LoRA adapters.")
    lsub = pl.add_subparsers(dest="lora_mode", required=True)

    pli = lsub.add_parser("inspect", help="Show parameter counts, adapter size, and VRAM estimate.")
    pli.add_argument("--scope", choices=("decoder_only", "decoder_and_late_enc", "all_conv2d"), default="decoder_and_late_enc")
    pli.add_argument("--rank", type=int, default=8)
    pli.add_argument("--alpha", type=float, default=16.0)
    pli.add_argument("--batch-size", type=int, default=4)
    pli.add_argument("--tile-size", type=int, default=256)

    pla = lsub.add_parser("adapt", help="Fine-tune Conv-LoRA on a directory of labeled .npz patches.")
    pla.add_argument("--checkpoint", required=True, help="Base public MIT .pth checkpoint.")
    pla.add_argument("--patches-dir", required=True, help="Directory of .npz patches (stack_17/21, ink_2d, sup_2d).")
    pla.add_argument("--out-adapter", required=True, help="Output .pt adapter file.")
    pla.add_argument("--out-merged", default=None, help="Optional merged plain .pth output.")
    pla.add_argument("--scope", choices=("decoder_only", "decoder_and_late_enc", "all_conv2d"), default="decoder_and_late_enc")
    pla.add_argument("--rank", type=int, default=8)
    pla.add_argument("--alpha", type=float, default=16.0)
    pla.add_argument("--steps", type=int, default=12)
    pla.add_argument("--batch-size", type=int, default=4)
    pla.add_argument("--lr", type=float, default=1e-3)
    pla.add_argument("--max-patches", type=int, default=64)
    pla.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    pla.add_argument("--threads", type=int, default=4)

    plm = lsub.add_parser("merge", help="Fold a saved LoRA adapter losslessly back into a plain .pth.")
    plm.add_argument("--checkpoint", required=True, help="Base public MIT .pth checkpoint.")
    plm.add_argument("--adapter", required=True, help="Saved LoRA adapter .pt file.")
    plm.add_argument("--out", required=True, help="Output merged .pth file.")

    # audit
    pa = sub.add_parser("audit", help="Model-agnostic ink sanity checks (chiral, Z2, blank-FP).")
    pa.add_argument("--key", default=None, help="Array key when reading .npz files.")
    asub = pa.add_subparsers(dest="audit_mode", required=True)

    ac = asub.add_parser("chiral-check", help="Check fwd vs rev chirality asymmetry.")
    ac.add_argument("--fwd", required=True, help="Forward depth-order probability map.")
    ac.add_argument("--rev", required=True, help="Reversed depth-order probability map.")
    ac.add_argument("--compare", nargs="*", default=[], help="Extra model maps for Pearson r.")
    ac.add_argument("--out-png", default=None, help="Output path for 4-panel diagnostic PNG.")
    ac.add_argument("--out-chiral", default=None, help="Output path for clean chiral map (.npy/.png).")
    ac.add_argument("--min-ratio", type=float, default=1.5, help="Min p995 fwd/rev ratio (default: 1.5).")
    ac.add_argument("--min-signal", type=float, default=0.05, help="Min chiral p995 signal (default: 0.05).")

    az = asub.add_parser("z2-check", help="Verify Z2 depth-polarity invariance.")
    az.add_argument("--normal", required=True, help="Normal-orientation prediction array.")
    az.add_argument("--flipped", required=True, help="Z-flipped input prediction array.")
    az.add_argument("--tol", type=float, default=1e-4, help="Max abs diff tolerance (default: 1e-4).")
    az.add_argument("--unflip", action="store_true", help="Flip --flipped back along --z-axis first.")
    az.add_argument("--z-axis", type=int, default=0, help="Depth axis for --unflip (default: 0).")

    ab = asub.add_parser("blank-fp-check", help="Check false positives on a blank papyrus control.")
    ab.add_argument("--pred", required=True, help="Prediction volume or map on blank control.")
    ab.add_argument("--threshold-u8", type=int, default=64, help="FP uint8 threshold (default: 64).")
    ab.add_argument("--max-fp-rate", type=float, default=0.0, help="Max allowed FP rate (default: 0.0).")

    ag = asub.add_parser(
        "gt-audit",
        help="Audit GP2027 reserved-scroll firewall (0/13) and 3D/2D GT disagreements (alias for `vesuvius-lite gt-audit`).",
    )
    _add_gt_audit_args(ag)

    ap = asub.add_parser(
        "pred",
        help="Audit a 3D ink prediction volume + render Papyrology Plate PNG (alias for `vesuvius-lite audit-pred`).",
    )
    _add_audit_pred_args(ap)

    avc = asub.add_parser(
        "void-check",
        help="Zero-ML coherent subsurface delamination-cavity check (alias for `vesuvius-lite void-check`).",
    )
    _add_void_check_args(avc)

    return p


def _normalize_cli_argv(argv: list[str] | None) -> list[str] | None:
    """Allow `vesuvius-lite audit --gt-audit ...` as an alias for `vesuvius-lite audit gt-audit ...`."""
    if argv is None:
        raw = list(sys.argv[1:])
    else:
        raw = list(argv)
    for i, tok in enumerate(raw):
        if tok == "audit" and i + 1 < len(raw) and raw[i + 1] == "--gt-audit":
            raw[i + 1] = "gt-audit"
            break
    return raw


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(_normalize_cli_argv(argv))
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "infer":
        return _cmd_infer(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "ensemble":
        return _cmd_ensemble(args)
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "gt-audit":
        return _cmd_gt_audit(args)
    if args.command == "audit-pred":
        return _cmd_audit_pred(args)
    if args.command == "void-check":
        return _cmd_void_check(args)
    if args.command == "lora":
        return _cmd_lora(args)
    if args.command == "audit":
        return _cmd_audit(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
