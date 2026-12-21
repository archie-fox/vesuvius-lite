"""Tests for `vesuvius-lite verify` (First Letters verification card, chiral lift, -8/0/+8 bleed, Hann seams)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

import vesuvius_lite
from vesuvius_lite.cli import main
from vesuvius_lite.onnx_runner import export_onnx_fp32, load_stack_array, tiled_predict_2d
from vesuvius_lite.verify import (
    MIN_OFFSHEET_BLEED_DEPTH,
    classify_verification,
    compute_chiral_lift,
    compute_offsheet_localization,
    compute_tile_seam_score,
    extract_depth_offset_slab,
    format_offsheet_card_text,
    run_verify,
    save_verify_card_png,
)


def _make_letter_prob(shape: tuple[int, int] = (128, 128), peak: float = 0.88, bg: float = 0.03) -> np.ndarray:
    arr = np.full(shape, bg, dtype=np.float32)
    # Crisp Greek Pi-like letter strokes
    arr[30:96, 36:44] = peak
    arr[30:96, 82:90] = peak
    arr[30:38, 32:94] = peak
    return arr


def test_load_multipage_tif_and_depth_offset_slab(tmp_path: Path) -> None:
    vol = np.arange(33 * 24 * 24, dtype=np.uint16).reshape(33, 24, 24)
    tif_p = tmp_path / "surface_vol.tif"
    tifffile.imwrite(str(tif_p), vol)

    loaded = load_stack_array(tif_p)
    assert loaded.shape == (33, 24, 24)
    np.testing.assert_array_equal(loaded, vol)

    # Exact unpadded -8 / 0 / +8 on 33-layer volume with target_depth=17
    s_m, ex_m = extract_depth_offset_slab(loaded, -8, target_depth=17)
    s_0, ex_0 = extract_depth_offset_slab(loaded, 0, target_depth=17)
    s_p, ex_p = extract_depth_offset_slab(loaded, +8, target_depth=17)
    assert ex_m is True and ex_0 is True and ex_p is True
    assert s_m.shape == s_0.shape == s_p.shape == (17, 24, 24)
    np.testing.assert_array_equal(s_m, vol[0:17])
    np.testing.assert_array_equal(s_0, vol[8:25])
    np.testing.assert_array_equal(s_p, vol[16:33])

    # Edge-padded fallback on thin 17-layer volume
    thin = vol[8:25]
    s_thin_m, ex_thin_m = extract_depth_offset_slab(thin, -8, target_depth=17)
    assert ex_thin_m is False
    assert s_thin_m.shape == (17, 24, 24)
    np.testing.assert_array_equal(s_thin_m[8], thin[0])


def test_verify_verdict_pass_fail_symmetric_and_fail_bleed(tmp_path: Path) -> None:
    ct = np.random.default_rng(1).normal(120.0, 12.0, size=(128, 128)).astype(np.float32)
    ink = _make_letter_prob(peak=0.90, bg=0.02)
    quiet = np.full((128, 128), 0.04, dtype=np.float32)

    # 1. Clean PASS: strong chiral lift + clean single-layer localization
    ch, read, _, _ = compute_chiral_lift(ink, quiet)
    off = compute_offsheet_localization(read, quiet, quiet, offset_vx=8)
    v_pass = classify_verification(ch, off)
    assert v_pass["verdict"] == "PASS"
    assert v_pass["passed"] is True
    assert ch["chiral_lift_p99"] > 10.0
    assert off["localization_ratio_active"] > 10.0

    # 2. Symmetric crack / fiber artifact -> FAIL (chiral lift ~ 1.0x)
    ch_sym, read_sym, _, _ = compute_chiral_lift(ink, ink * 0.96)
    off_sym = compute_offsheet_localization(read_sym, quiet, quiet, offset_vx=8)
    v_sym = classify_verification(ch_sym, off_sym)
    assert v_sym["verdict"] == "FAIL"
    assert v_sym["passed"] is False
    assert ch_sym["chiral_lift_p99"] < 1.1

    # 3. Multi-layer bleed across BOTH -8 and +8 vx (exact unpadded) -> FAIL
    bleed_layer = _make_letter_prob(peak=0.86, bg=0.02)
    off_bleed = compute_offsheet_localization(read, bleed_layer, bleed_layer, offset_vx=8, exact_unpadded=True)
    v_bleed = classify_verification(ch, off_bleed)
    assert v_bleed["verdict"] == "FAIL"
    assert off_bleed["bleed_fraction"] > 0.90

    # 3a. One-sided proximity (-8 high, +8 quiet) with strong chiral lift -> BORDERLINE
    off_onesided = compute_offsheet_localization(read, bleed_layer, quiet, offset_vx=8, exact_unpadded=True)
    v_onesided = classify_verification(ch, off_onesided)
    assert v_onesided["verdict"] == "BORDERLINE"
    assert off_onesided["localization_ratio_mean"] > 1.5

    # 3b. Thin 17-layer edge-padded shift is advisory only (does not falsely fail real chiral ink)
    off_thin = compute_offsheet_localization(read, bleed_layer, bleed_layer, offset_vx=8, exact_unpadded=False)
    v_thin = classify_verification(ch, off_thin)
    assert v_thin["verdict"] == "PASS"
    assert v_thin["checks"]["offsheet_ok"] is None

    # 4. Precomputed --prob-map CLI end-to-end PASS + card PNG + --strict FAIL
    ct_p, ink_p, rev_p, m_p, p_p = (
        tmp_path / "ct.npy",
        tmp_path / "ink.npy",
        tmp_path / "rev.npy",
        tmp_path / "minus.npy",
        tmp_path / "plus.npy",
    )
    np.save(ct_p, ct)
    np.save(ink_p, ink)
    np.save(rev_p, quiet)
    np.save(m_p, quiet)
    np.save(p_p, quiet)

    out_pass = tmp_path / "card_pass"
    res = run_verify(
        out_dir=out_pass,
        prob_map_path=ink_p,
        prob_rev_path=rev_p,
        prob_minus_path=m_p,
        prob_plus_path=p_p,
        ct_path=ct_p,
        candidate_label="synthetic_pi_candidate",
    )
    assert res["verdict"] == "PASS"
    card_p = Path(res["outputs"]["verify_card"])
    rep_p = Path(res["outputs"]["verify_report"])
    assert card_p.is_file() and rep_p.is_file()
    with Image.open(card_p) as im:
        assert im.mode == "RGB"
        assert im.size[0] >= 600 and im.size[1] >= 500

    # CLI --strict returns exit code 1 on FAIL candidate
    out_fail = tmp_path / "card_fail"
    rc_fail = main(
        [
            "--json",
            "verify",
            "--prob-map",
            str(ink_p),
            "--prob-rev",
            str(ink_p),
            "--prob-minus",
            str(ink_p),
            "--prob-plus",
            str(ink_p),
            "--out-dir",
            str(out_fail),
            "--strict",
        ]
    )
    assert rc_fail == 1


def test_hann_tile_seam_safety_eliminates_grid_lines() -> None:
    stack = np.random.default_rng(7).normal(100.0, 10.0, size=(5, 48, 48)).astype(np.float32)

    # Predictor with strong artificial border bias per tile (simulates tile-edge artifact)
    def border_biased_pred(x_b1dhw: np.ndarray) -> np.ndarray:
        b, _, _, h, w = x_b1dhw.shape
        out = np.full((b, 1, h, w), 0.25, dtype=np.float32)
        out[:, :, 0, :] = 0.95
        out[:, :, -1, :] = 0.95
        out[:, :, :, 0] = 0.95
        out[:, :, :, -1] = 0.95
        return out

    # With 50% Hann overlap (stride = tile_size // 2), internal seams vanish cleanly
    blended = tiled_predict_2d(border_biased_pred, stack, tile_size=16, stride=8, input_depth=5)
    ts_safe = compute_tile_seam_score(blended, tile_size=16, stride=8)
    assert ts_safe["overlap_pct"] == 50.0
    assert ts_safe["seam_safe"] is True
    assert float(np.max(np.abs(blended[8:40, 8:40] - 0.25))) < 0.02

    # Unblended non-overlapping seams spike seam_grad_ratio >> 1.5
    raw_seamed = np.full((48, 48), 0.25, dtype=np.float32)
    raw_seamed[15:17, :] = 0.95
    raw_seamed[:, 15:17] = 0.95
    raw_seamed[31:33, :] = 0.95
    raw_seamed[:, 31:33] = 0.95
    ts_bad = compute_tile_seam_score(raw_seamed, tile_size=16, stride=16)
    assert ts_bad["seam_grad_ratio"] > 3.0


def test_cli_verify_onnx_end_to_end_with_crop_zyx_and_zarr(
    tiny_model, tmp_path: Path, capsys
) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)

    # 1. Local 3D .npy with --crop-zyx and --chiral-mode both
    vol = np.random.default_rng(19).integers(40, 200, size=(25, 48, 48), dtype=np.uint8)
    vol_p = tmp_path / "big_vol.npy"
    np.save(vol_p, vol)

    out_dir = tmp_path / "verify_onnx_out"
    rc = main(
        [
            "--json",
            "verify",
            "--models",
            str(onnx_p),
            "--input",
            str(vol_p),
            "--crop-zyx",
            "12,24,24",
            "--patch-size",
            "24,24",
            "--depth-offset",
            "4",
            "--chiral-mode",
            "both",
            "--tile-size",
            "16",
            "--tile-stride",
            "8",
            "--threads",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "verify"
    assert payload["verdict"] in ("PASS", "BORDERLINE", "FAIL")
    assert payload["offsheet"]["offset_vx"] == 4
    assert payload["offsheet"]["exact_unpadded"] is True
    assert payload["rot180_check"] is not None
    assert payload["tile_safety"]["tile_stride"] == 8
    assert payload["tile_safety"]["overlap_pct"] == 50.0
    assert Path(payload["outputs"]["verify_card"]).is_file()
    assert Path(payload["outputs"]["verify_report"]).is_file()

    # 2. Local Zarr v2 store + --crop-zyx streaming
    zroot = tmp_path / "mock.zarr"
    z0 = zroot / "0"
    z0.mkdir(parents=True)
    meta = {
        "zarr_format": 2,
        "shape": [24, 32, 32],
        "chunks": [24, 32, 32],
        "dtype": "|u1",
        "order": "C",
        "dimension_separator": ".",
        "fill_value": 0,
        "compressor": None,
        "filters": None,
    }
    (z0 / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    (z0 / "0.0.0").write_bytes(vol[:24, :32, :32].tobytes())

    out_zarr = tmp_path / "verify_zarr_out"
    rc_z = main(
        [
            "--json",
            "verify",
            "--models",
            str(onnx_p),
            "--zarr",
            str(zroot),
            "--crop-zyx",
            "12,16,16",
            "--patch-size",
            "16",
            "--depth-offset",
            "4",
            "--tile-size",
            "16",
            "--threads",
            "2",
            "--out-dir",
            str(out_zarr),
        ]
    )
    assert rc_z == 0
    pz = json.loads(capsys.readouterr().out)
    assert pz["stream"]["mode"] == "zarr_zyx_patch"
    assert pz["output_shape"] == [16, 16]
    assert Path(pz["outputs"]["verify_card"]).is_file()


def test_short_stack_offsheet_bleed_na_guard_and_dynamic_version(
    tiny_model, tmp_path: Path
) -> None:
    ink = _make_letter_prob(peak=0.90, bg=0.02)
    quiet = np.full((128, 128), 0.04, dtype=np.float32)
    bleed_like = _make_letter_prob(peak=0.83, bg=0.03)

    # 1. Shallow 17-layer chip (< 21 slices) cannot clear +/-8 vx without edge-padding -> bleed=N/A (depth<21)
    ch, read, ctrl, chiral = compute_chiral_lift(ink, quiet)
    off_short = compute_offsheet_localization(
        read,
        bleed_like,
        bleed_like,
        offset_vx=8,
        exact_unpadded=False,
        stack_depth=17,
    )
    assert MIN_OFFSHEET_BLEED_DEPTH == 21
    assert off_short["mode"] == "short_stack_na"
    assert off_short["bleed_measurable"] is False
    assert off_short["bleed_fraction"] is None
    assert off_short["localization_ratio_active"] is None
    assert off_short["bleed_display"] == "N/A (depth<21)"

    verdict = classify_verification(ch, off_short)
    assert verdict["verdict"] == "PASS"
    assert verdict["checks"]["offsheet_ok"] is None
    assert "bleed=N/A (depth=17<21" in verdict["reasons"][0]

    card_txt = format_offsheet_card_text(off_short, input_shape=[17, 128, 128])
    assert "bleed=N/A (depth<21)" in card_txt["plus_sub"]
    assert "loc=N/A" in card_txt["on_sub"]
    assert "bleed=N/A (depth<21)" in card_txt["footer"]
    assert "loc_ratio=N/A" in card_txt["footer"]
    assert "%" not in card_txt["plus_sub"]
    assert "%" not in card_txt["footer"]

    # Legacy/partial dict without bleed_measurable still guards when input_shape[0] < 21 and exact_unpadded=False
    legacy_short_off = {
        "offset_vx": 8,
        "exact_unpadded": False,
        "p99_minus": 0.87,
        "p99_on": 0.88,
        "p99_plus": 0.89,
        "active_mean_minus": 0.80,
        "active_mean_on": 0.87,
        "active_mean_plus": 0.70,
        "localization_ratio_active": 1.09,
        "bleed_fraction": 0.92,
    }
    legacy_txt = format_offsheet_card_text(legacy_short_off, input_shape=[17, 256, 256])
    assert "bleed=N/A (depth<21)" in legacy_txt["plus_sub"]
    assert "92%" not in legacy_txt["plus_sub"]
    assert "92%" not in legacy_txt["footer"]

    # Card render succeeds with dynamic package __version__ and short-stack N/A labels
    card_p = tmp_path / "short_stack_card.png"
    save_verify_card_png(
        card_p,
        ct_mid=np.full((128, 128), 120.0, dtype=np.float32),
        reading_prob=read,
        control_prob=ctrl,
        chiral_prob=chiral,
        minus_prob=bleed_like,
        plus_prob=bleed_like,
        report={
            "version": vesuvius_lite.__version__,
            "candidate_label": "short_17_chip",
            "verdict": verdict["verdict"],
            "reasons": verdict["reasons"],
            "chiral_mode": "depth-reverse",
            "input_shape": [17, 128, 128],
            "chiral": ch,
            "offsheet": off_short,
            "tile_safety": {"tile_size": 256, "tile_stride": 128, "overlap_pct": 50.0, "seam_grad_ratio": 1.0},
            "models": [{"name": "argus-v3"}],
        },
    )
    assert card_p.is_file()

    # 2. Exact unpadded 33-layer stack remains measurable and displays numeric bleed%
    off_full = compute_offsheet_localization(
        read,
        quiet,
        quiet,
        offset_vx=8,
        exact_unpadded=True,
        stack_depth=33,
    )
    assert off_full["bleed_measurable"] is True
    assert isinstance(off_full["bleed_fraction"], float)
    full_txt = format_offsheet_card_text(off_full, input_shape=[33, 128, 128])
    assert "bleed=" in full_txt["plus_sub"] and "%" in full_txt["plus_sub"]
    assert "N/A" not in full_txt["plus_sub"]

    # 3. End-to-end run_verify on a thin 17-layer ONNX stack triggers the short-stack bleed=N/A guard
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny_d17.onnx", input_depth=17, tile_size=16)
    thin_vol = np.random.default_rng(23).integers(40, 200, size=(17, 32, 32), dtype=np.uint8)
    rep = run_verify(
        out_dir=tmp_path / "verify_thin17",
        stack_dhw=thin_vol,
        model_specs=[onnx_p],
        depth_offset=8,
        tile_size=16,
        tile_stride=8,
        threads=2,
        candidate_label="thin_17_test",
    )
    assert rep["version"] == vesuvius_lite.__version__
    assert rep["offsheet"]["exact_unpadded"] is False
    assert rep["offsheet"]["stack_depth"] == 17
    assert rep["offsheet"]["bleed_measurable"] is False
    assert rep["offsheet"]["bleed_fraction"] is None
    assert rep["offsheet"]["bleed_display"] == "N/A (depth<21)"
    assert Path(rep["outputs"]["verify_card"]).is_file()
