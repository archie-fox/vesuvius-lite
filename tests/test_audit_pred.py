"""Comprehensive tests for `vesuvius-lite audit-pred` (3D ink prediction diagnostics & papyrology plate)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from vesuvius_lite.audit import load_array
from vesuvius_lite.audit_pred import (
    audit_air_crack_fp,
    audit_cross_ply_bleed,
    audit_tile_seams_and_histogram,
    audit_z2_and_symmetry,
    load_volume_3d,
    run_audit_pred,
)
from vesuvius_lite.cli import main


def _make_curved_3d_ink_and_ct(
    shape: tuple[int, int, int] = (48, 128, 128),
    *,
    bleed_amp: float = 0.0,
    crack_fp_amp: float = 0.0,
    seam_step: float = 0.0,
    seam_stride: int = 64,
    floor_bias: float = 0.015,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 3D curved-papyrus CT + ink prediction pair for controlled audit tests."""
    d, h, w = shape
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((h, w), dtype=np.float32)
    zz = np.arange(d, dtype=np.float32)[:, None, None]

    # Gently curved papyrus sheets spaced 8 vx apart
    sheet_z = (d * 0.5) + 3.0 * np.sin(2.0 * np.pi * xx / float(w)) + 2.0 * np.cos(2.0 * np.pi * yy / float(h))
    dz = zz - sheet_z[None, :, :]

    # Realistic multi-ply papyrus CT: bright sheets every 8 vx, darker gaps between plies
    ply_wave = np.cos(2.0 * np.pi * dz / 8.0)
    ct = 140.0 + 14.0 * ply_wave + rng.normal(0.0, 5.0, size=shape).astype(np.float32)

    # Diagonal delamination air crack running across bottom-right corner
    crack_dist = np.abs((yy - 0.85 * xx) - 34.0)
    crack_mask = (crack_dist <= 3.0)[None, :, :] & (np.abs(dz) <= 14.0)
    ct[crack_mask] = rng.uniform(5.0, 22.0, size=int(np.sum(crack_mask))).astype(np.float32)

    # Crisp Greek-letter-like ink strokes (Pi + Alpha) on intact center papyrus
    stroke_2d = np.zeros((h, w), dtype=np.float32)
    stroke_2d[24:76, 20:27] = 1.0
    stroke_2d[24:76, 52:59] = 1.0
    stroke_2d[24:31, 16:63] = 1.0
    stroke_2d[28:74, 78:85] = 1.0
    stroke_2d[28:35, 78:106] = 1.0
    stroke_2d[50:57, 78:104] = 1.0
    stroke_2d[28:74, 100:107] = 1.0

    # Clean thin ink sheet (~2.8 vx FWHM)
    ink_z = np.exp(-0.5 * (dz / 1.2) ** 2)
    pred = floor_bias + rng.uniform(0.0, 0.015, size=shape).astype(np.float32)
    pred += 0.86 * ink_z * stroke_2d[None, :, :]

    # Optional +/-8 vx cross-ply bleed
    if bleed_amp > 0.0:
        bleed_z = np.exp(-0.5 * ((dz - 8.0) / 1.6) ** 2) + np.exp(-0.5 * ((dz + 8.0) / 1.6) ** 2)
        pred += bleed_amp * bleed_z * stroke_2d[None, :, :]

    # Optional air-crack / void-rim false positives
    if crack_fp_amp > 0.0:
        rim_zone = (crack_dist <= 5.0)[None, :, :] & (np.abs(dz) <= 10.0)
        pred = np.where(rim_zone, np.maximum(pred, crack_fp_amp), pred)

    # Optional unblended periodic tile seam along X
    if seam_step > 0.0:
        for k in range(1, w // seam_stride):
            x0 = k * seam_stride
            if k % 2 == 1:
                pred[:, :, x0 : min(w, x0 + seam_stride)] += seam_step

    pred = np.clip(pred, 0.0, 0.98).astype(np.float32)
    return pred, ct.astype(np.float32)


def test_audit_pred_clean_3d_passes_and_renders_plate_fast(tmp_path: Path) -> None:
    pred, ct = _make_curved_3d_ink_and_ct(shape=(48, 128, 128), seed=1)
    pred_p = tmp_path / "clean_pred.npy"
    ct_p = tmp_path / "clean_ct.npy"
    zf_p = tmp_path / "clean_zflip.npy"
    np.save(pred_p, pred)
    np.save(ct_p, ct)
    np.save(zf_p, np.flip(pred, axis=0).copy())

    out_dir = tmp_path / "audit_clean"
    t0 = time.perf_counter()
    rep = run_audit_pred(
        pred_path=pred_p,
        ct_path=ct_p,
        pred_zflip_path=zf_p,
        out_dir=out_dir,
        voxel_um=8.0,
        label="synthetic_clean_curved",
    )
    wall = time.perf_counter() - t0

    assert wall < 2.0, f"audit-pred took {wall:.2f}s (expected < 2.0s on CPU)"
    assert rep["verdict"] == "PASS"
    assert rep["passed"] is True
    assert rep["checks"]["cross_ply_bleed"] == "PASS"
    assert rep["checks"]["z2_consistency"] == "PASS"
    assert rep["checks"]["air_crack_audit"] == "PASS"
    assert rep["checks"]["tile_seam_and_histogram"] == "PASS"

    assert rep["cross_ply_bleed"]["suppression_ratio_worst"] > 10.0
    assert rep["cross_ply_bleed"]["depth_fwhm_vx"] < 5.0
    assert rep["z2_consistency"]["max_abs_diff"] == 0.0
    assert rep["air_crack_audit"]["top1_air_or_rim_frac"] < 0.05
    assert rep["tile_seam_and_histogram"]["tile_seams"]["status"] == "PASS"

    plate_p = Path(rep["outputs"]["audit_plate"])
    json_p = Path(rep["outputs"]["audit_pred_report"])
    assert plate_p.is_file() and json_p.is_file()
    with Image.open(plate_p) as im:
        assert im.mode == "RGB"
        assert im.size[0] >= 800 and im.size[1] >= 600


def test_audit_pred_catches_cross_ply_bleed_crack_fp_and_tile_seams(tmp_path: Path) -> None:
    pred_bleed, ct = _make_curved_3d_ink_and_ct(
        shape=(48, 128, 128),
        bleed_amp=0.72,
        seed=2,
    )
    bleed_res, _ = audit_cross_ply_bleed(pred_bleed)
    assert bleed_res["status"] == "FAIL"
    assert bleed_res["suppression_ratio_worst"] < 1.35
    assert bleed_res["bleed_fraction_worst"] > 0.70

    # Air-crack / void-rim false positive failure
    pred_crack, ct_crack = _make_curved_3d_ink_and_ct(
        shape=(48, 128, 128),
        crack_fp_amp=0.95,
        seed=3,
    )
    crack_res, _, _ = audit_air_crack_fp(pred_crack, ct_crack)
    assert crack_res["status"] == "FAIL"
    assert crack_res["top1_air_or_rim_frac"] > 0.45
    assert crack_res["void_enrichment_ratio"] > 2.0

    # Periodic 64-px tile seam failure (missing 50%-overlap Gaussian blending)
    pred_seam, _ = _make_curved_3d_ink_and_ct(
        shape=(48, 128, 192),
        seam_step=0.14,
        seam_stride=64,
        seed=4,
    )
    seam_res = audit_tile_seams_and_histogram(
        pred_seam,
        {"raw_dtype": "float32", "non_finite_voxels": 0, "looks_like_logits": False, "scale_mode": "float_0_1"},
    )
    assert seam_res["tile_seams"]["status"] == "FAIL"
    assert seam_res["tile_seams"]["worst_axis"] == "x"
    assert seam_res["tile_seams"]["worst_stride"] == 64
    assert seam_res["tile_seams"]["seam_grad_ratio"] > 1.75


def test_audit_pred_catches_z2_asymmetry_saturation_blank_flood_and_logits() -> None:
    pred, _ = _make_curved_3d_ink_and_ct(shape=(40, 64, 64), seed=5)
    # Broken Z2 flip (shifted by 4 voxels instead of equivariant)
    broken_zf = np.roll(np.flip(pred, axis=0), shift=4, axis=0)
    bleed_res, _ = audit_cross_ply_bleed(pred)
    z2_fail = audit_z2_and_symmetry(pred, bleed_res, pred_zflip=broken_zf, unflip=True, z2_tol=1e-3)
    assert z2_fail["status"] == "FAIL"
    assert z2_fail["max_abs_diff"] > 0.5

    # Blank-floor flood + saturation clipping
    flooded = np.clip(pred + 0.35, 0.0, 1.0)
    flooded[10:25, :, :] = 1.0
    hist_fail = audit_tile_seams_and_histogram(
        flooded,
        {"raw_dtype": "uint8", "non_finite_voxels": 0, "looks_like_logits": False, "scale_mode": "uint8_div_255"},
    )
    assert hist_fail["status"] == "FAIL"
    assert hist_fail["histogram"]["p50"] > 0.30
    assert hist_fail["histogram"]["sat_hi_frac"] > 0.20

    # Binary {0, 1} mask warning
    binary = (pred >= 0.5).astype(np.float32)
    hist_bin = audit_tile_seams_and_histogram(
        binary,
        {"raw_dtype": "uint8", "non_finite_voxels": 0, "looks_like_logits": False, "scale_mode": "uint8_div_255"},
    )
    assert hist_bin["histogram"]["is_binary_mask"] is True
    assert hist_bin["status"] in ("WARN", "FAIL")

    # Raw logits detection
    hist_logit = audit_tile_seams_and_histogram(
        pred,
        {"raw_dtype": "float32", "raw_min": -6.0, "raw_max": 4.2, "non_finite_voxels": 0, "looks_like_logits": True, "scale_mode": "logits_sigmoid_converted"},
    )
    assert hist_logit["status"] == "FAIL"
    assert hist_logit["histogram"]["looks_like_logits"] is True


def test_audit_pred_multiformat_loaders_tif_npz_zarr_and_audit_load_array(tmp_path: Path) -> None:
    pred, _ = _make_curved_3d_ink_and_ct(shape=(32, 64, 64), seed=6)
    pred_u8 = np.rint(pred * 255.0).astype(np.uint8)

    # 1. Multi-page 3D TIFF (also verifies bugfix in audit.load_array!)
    tif_p = tmp_path / "vol.tif"
    tifffile.imwrite(str(tif_p), pred_u8)
    loaded_tif, meta_tif = load_volume_3d(tif_p)
    assert loaded_tif.shape == (32, 64, 64)
    assert meta_tif["format"] == "tiff"
    assert load_array(tif_p).shape == (32, 64, 64)

    # 2. NPZ with auto-key
    npz_p = tmp_path / "vol.npz"
    np.savez(npz_p, probs=pred)
    loaded_npz, meta_npz = load_volume_3d(npz_p)
    assert loaded_npz.shape == (32, 64, 64)
    assert meta_npz["format"] == "npz"

    # 3. Local Zarr v2 store (full + --crop-zyx)
    zroot = tmp_path / "pred.zarr"
    z0 = zroot / "0"
    z0.mkdir(parents=True)
    zmeta = {
        "zarr_format": 2,
        "shape": [32, 64, 64],
        "chunks": [16, 32, 32],
        "dtype": "|u1",
        "order": "C",
        "dimension_separator": ".",
        "fill_value": 0,
        "compressor": None,
        "filters": None,
    }
    (z0 / ".zarray").write_text(json.dumps(zmeta), encoding="utf-8")
    for cz in range(2):
        for cy in range(2):
            for cx in range(2):
                sub = pred_u8[cz * 16 : (cz + 1) * 16, cy * 32 : (cy + 1) * 32, cx * 32 : (cx + 1) * 32]
                (z0 / f"{cz}.{cy}.{cx}").write_bytes(sub.tobytes())

    loaded_zarr, meta_zarr = load_volume_3d(zroot)
    assert meta_zarr["format"] == "zarr_v2"
    np.testing.assert_array_equal(loaded_zarr, pred_u8)

    cropped_zarr, meta_crop = load_volume_3d(zroot, crop_zyx=(16, 32, 32), crop_size=(24, 40, 40))
    assert cropped_zarr.shape == (24, 40, 40)
    assert meta_crop["cropped"] is True

    # 4. Slice directory
    sdir = tmp_path / "slices"
    sdir.mkdir()
    for i in range(8):
        Image.fromarray(pred_u8[i], mode="L").save(sdir / f"{i:03d}.png")
    loaded_dir, meta_dir = load_volume_3d(sdir)
    assert loaded_dir.shape == (8, 64, 64)
    assert meta_dir["format"] == "slice_dir"


def test_cli_audit_pred_and_alias_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean, ct = _make_curved_3d_ink_and_ct(shape=(40, 96, 96), seed=7)
    bad, _ = _make_curved_3d_ink_and_ct(shape=(40, 96, 96), bleed_amp=0.80, crack_fp_amp=0.95, seed=8)
    clean_p = tmp_path / "clean.npy"
    bad_p = tmp_path / "bad.npy"
    ct_p = tmp_path / "ct.npy"
    np.save(clean_p, clean)
    np.save(bad_p, bad)
    np.save(ct_p, ct)

    # Top-level `vesuvius-lite audit-pred` -> PASS (exit 0)
    out_ok = tmp_path / "cli_ok"
    rc_ok = main(
        [
            "--json",
            "audit-pred",
            "--pred",
            str(clean_p),
            "--ct",
            str(ct_p),
            "--out-dir",
            str(out_ok),
            "--strict",
        ]
    )
    assert rc_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["verdict"] == "PASS"
    assert Path(payload_ok["outputs"]["audit_plate"]).is_file()

    # Alias `vesuvius-lite audit pred` on bad volume -> FAIL (exit 1)
    out_bad = tmp_path / "cli_bad"
    rc_bad = main(
        [
            "--json",
            "audit",
            "pred",
            "--pred",
            str(bad_p),
            "--ct",
            str(ct_p),
            "--out-dir",
            str(out_bad),
        ]
    )
    assert rc_bad == 1
    payload_bad = json.loads(capsys.readouterr().out)
    assert payload_bad["verdict"] == "FAIL"
    assert len(payload_bad["recommendations"]) >= 2


def test_audit_pred_z_axis_permutation_and_2d_fallback(tmp_path: Path) -> None:
    clean, ct = _make_curved_3d_ink_and_ct(shape=(40, 96, 96), seed=11)
    # Move Z depth to axis 1 -> (96, 40, 96)
    pred_y = np.moveaxis(clean, 0, 1)
    ct_y = np.moveaxis(ct, 0, 1)
    p_y, c_y = tmp_path / "pred_y.npy", tmp_path / "ct_y.npy"
    np.save(p_y, pred_y)
    np.save(c_y, ct_y)

    rep_y = run_audit_pred(pred_path=p_y, ct_path=c_y, z_axis=1, skip_plate=True)
    assert rep_y["verdict"] == "PASS"
    assert rep_y["shape_dhw"] == [40, 96, 96]

    # Graceful 2D fallback (skips 3D bleed, renders plate cleanly)
    mip_2d = clean.max(axis=0)
    p_2d = tmp_path / "mip2d.npy"
    np.save(p_2d, mip_2d)
    rep_2d = run_audit_pred(pred_path=p_2d, out_dir=tmp_path / "out_2d")
    assert rep_2d["was_2d_input"] is True
    assert rep_2d["checks"]["cross_ply_bleed"] == "SKIP"
    assert Path(rep_2d["outputs"]["audit_plate"]).is_file()
