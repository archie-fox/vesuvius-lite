"""Tests for vesuvius_lite.audit (chiral-check, z2-check, blank-fp-check)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vesuvius_lite.audit import run_blank_fp_check, run_chiral_check, run_z2_check


def _make_stroke_map(shape: tuple[int, int] = (128, 128), seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.0, 0.04, size=shape).astype(np.float32)
    base[20:100, 30:38] = 0.85
    base[20:28, 30:85] = 0.82
    base[56:64, 30:75] = 0.80
    return base


def test_chiral_check_real_ink_passes_and_renders_png(tmp_path: Path) -> None:
    fwd = _make_stroke_map(seed=1)
    rng = np.random.default_rng(2)
    rev = rng.uniform(0.0, 0.06, size=fwd.shape).astype(np.float32)

    fwd_p = tmp_path / "fwd.npy"
    rev_p = tmp_path / "rev.npy"
    png_p = tmp_path / "diag.png"
    chiral_p = tmp_path / "chiral.npy"
    np.save(fwd_p, fwd)
    np.save(rev_p, rev)

    res = run_chiral_check(fwd_p, rev_p, out_png=png_p, out_chiral=chiral_p)
    assert res["passed"] is True
    assert res["p995_ratio"] > 10.0
    assert res["chiral_p995"] > 0.70
    assert png_p.exists()
    assert chiral_p.exists()

    with Image.open(png_p) as img:
        assert img.mode == "RGB"
        assert img.size[0] >= 256 and img.size[1] >= 256

    saved_chiral = np.load(chiral_p)
    np.testing.assert_allclose(saved_chiral, np.maximum(0.0, fwd - rev), atol=1e-6)


def test_chiral_check_symmetric_artifact_fails(tmp_path: Path) -> None:
    artifact = _make_stroke_map(seed=3)
    rng = np.random.default_rng(4)
    fwd = np.clip(artifact + rng.normal(0.0, 0.01, artifact.shape), 0.0, 1.0).astype(np.float32)
    rev = np.clip(artifact + rng.normal(0.0, 0.01, artifact.shape), 0.0, 1.0).astype(np.float32)

    fwd_p, rev_p = tmp_path / "sym_fwd.npy", tmp_path / "sym_rev.npy"
    np.save(fwd_p, fwd)
    np.save(rev_p, rev)

    res = run_chiral_check(fwd_p, rev_p)
    assert res["passed"] is False
    assert 0.9 < res["p995_ratio"] < 1.15
    assert res["chiral_p995"] < 0.05


def test_chiral_check_zero_map_fails(tmp_path: Path) -> None:
    zeros = np.zeros((64, 64), dtype=np.float32)
    f_p, r_p = tmp_path / "z_fwd.npy", tmp_path / "z_rev.npy"
    np.save(f_p, zeros)
    np.save(r_p, zeros)

    res = run_chiral_check(f_p, r_p)
    assert res["passed"] is False
    assert res["chiral_p995"] == 0.0


def test_chiral_check_cross_model_pearson_r_and_png_inputs(tmp_path: Path) -> None:
    fwd = _make_stroke_map(seed=10)
    rev = np.full_like(fwd, 0.02)
    model_b = np.clip(fwd * 0.9 + 0.01, 0.0, 1.0)
    model_noise = np.random.default_rng(11).uniform(0.0, 0.5, fwd.shape).astype(np.float32)

    def _save_u8_png(arr: np.ndarray, path: Path) -> None:
        Image.fromarray(np.rint(arr * 255).astype(np.uint8), mode="L").save(path)

    f_p, r_p = tmp_path / "fwd.png", tmp_path / "rev.png"
    b_p, n_p = tmp_path / "model_b.png", tmp_path / "model_noise.png"
    _save_u8_png(fwd, f_p)
    _save_u8_png(rev, r_p)
    _save_u8_png(model_b, b_p)
    _save_u8_png(model_noise, n_p)

    res = run_chiral_check(f_p, r_p, compare_paths=[b_p, n_p])
    assert res["passed"] is True
    assert res["pearson_r"]["primary_chiral__vs__model_b.png"] > 0.98
    assert abs(res["pearson_r"]["primary_chiral__vs__model_noise.png"]) < 0.15
    assert res["mean_pearson_r"] is not None


def test_chiral_check_3d_volume_and_npz(tmp_path: Path) -> None:
    vol_fwd = np.zeros((8, 64, 64), dtype=np.float32)
    vol_fwd[3:6, 10:50, 20:28] = 0.9
    vol_rev = np.full_like(vol_fwd, 0.03)

    f_p, r_p, png_p = tmp_path / "fwd.npz", tmp_path / "rev.npz", tmp_path / "v3d.png"
    np.savez(f_p, pred=vol_fwd)
    np.savez(r_p, pred=vol_rev)

    res = run_chiral_check(f_p, r_p, out_png=png_p, key="pred")
    assert res["passed"] is True
    assert res["shape"] == [8, 64, 64]
    assert png_p.exists()


def test_z2_check_pass_and_unflip(tmp_path: Path) -> None:
    rng = np.random.default_rng(20)
    normal = rng.uniform(0.0, 1.0, size=(16, 32, 32)).astype(np.float32)
    flipped_inv = normal + rng.uniform(-1e-5, 1e-5, size=normal.shape).astype(np.float32)
    flipped_eq = np.flip(normal, axis=0).copy()

    n_p, inv_p, eq_p = tmp_path / "norm.npy", tmp_path / "inv.npy", tmp_path / "eq.npy"
    np.save(n_p, normal)
    np.save(inv_p, flipped_inv)
    np.save(eq_p, flipped_eq)

    res_inv = run_z2_check(n_p, inv_p, tol=1e-4)
    assert res_inv["passed"] is True
    assert res_inv["max_abs_diff"] < 1e-4

    res_eq_fail = run_z2_check(n_p, eq_p, tol=1e-4, unflip=False)
    assert res_eq_fail["passed"] is False

    res_eq_pass = run_z2_check(n_p, eq_p, tol=1e-4, unflip=True, z_axis=0)
    assert res_eq_pass["passed"] is True
    assert res_eq_pass["max_abs_diff"] == 0.0


def test_z2_check_fail_and_shape_mismatch(tmp_path: Path) -> None:
    a = np.zeros((8, 16, 16), dtype=np.float32)
    b = a.copy()
    b[2, 4, 4] = 5e-4
    c = np.zeros((4, 16, 16), dtype=np.float32)

    ap, bp, cp = tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "c.npy"
    np.save(ap, a)
    np.save(bp, b)
    np.save(cp, c)

    res = run_z2_check(ap, bp, tol=1e-4)
    assert res["passed"] is False
    assert res["max_abs_diff"] == pytest.approx(5e-4, rel=1e-4)

    with pytest.raises(ValueError, match="Shape mismatch"):
        run_z2_check(ap, cp)


def test_blank_fp_check_pass_and_fail(tmp_path: Path) -> None:
    rng = np.random.default_rng(30)
    clean_u8 = rng.integers(0, 22, size=(16, 64, 64), dtype=np.uint8)
    noisy_u8 = clean_u8.copy()
    noisy_u8[3, 10:15, 10:15] = 180

    clean_p, noisy_p = tmp_path / "clean_blank.npy", tmp_path / "noisy_blank.npy"
    np.save(clean_p, clean_u8)
    np.save(noisy_p, noisy_u8)

    res_pass = run_blank_fp_check(clean_p)
    assert res_pass["passed"] is True
    assert res_pass["fp_count"] == 0
    assert res_pass["safety_margin_u8"] >= 43

    res_fail = run_blank_fp_check(noisy_p)
    assert res_fail["passed"] is False
    assert res_fail["fp_count"] == 25
    assert res_fail["max_u8"] == 180
    assert res_fail["safety_margin_u8"] == 64 - 180
