"""Unit and CLI tests for zero-ML subsurface delamination-cavity check (`vesuvius-lite void-check`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vesuvius_lite.cli import main
from vesuvius_lite.void_check import (
    VOID_CHECK_VERSION,
    compute_subsurface_void_check,
    render_void_check_overlay_rgb,
    run_void_check,
)


def _make_intact_sheet_fixture(
    *,
    depth: int = 17,
    hw: int = 128,
    papyrus_positive: bool = True,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic intact papyrus CT slab + localized ink strokes (zero subsurface cavities)."""
    rng = np.random.default_rng(seed)
    c0 = depth // 2
    ct = np.empty((depth, hw, hw), dtype=np.float32)
    for z in range(depth):
        rel = (z - c0) if papyrus_positive else (c0 - z)
        if rel < -2:
            # Open air gap above the recto face (starts 3+ vx outside sheet center)
            base = 42.0
        elif rel <= 2:
            # Intact papyrus surface wall ([-2..+2] around sheet center)
            base = 135.0
        else:
            # Solid papyrus body below surface (no delamination split)
            base = 152.0
        ct[z] = base + rng.normal(0.0, 6.0, size=(hw, hw))
    ct_u8 = np.clip(np.rint(ct), 0.0, 255.0).astype(np.uint8)

    prob = np.clip(0.08 + rng.normal(0.0, 0.02, size=(hw, hw)), 0.0, 0.30).astype(np.float32)
    # Clean Greek-like strokes inside interior (away from 16px border)
    prob[32:96, 36:44] = 0.88
    prob[32:40, 36:84] = 0.86
    prob[32:96, 76:84] = 0.87
    return ct_u8, prob


def test_void_check_passes_intact_ink_on_both_papyrus_orientations() -> None:
    for pap_pos, expected_dir in ((True, "+n"), (False, "-n")):
        ct, prob = _make_intact_sheet_fixture(papyrus_positive=pap_pos)
        metrics, arrays = compute_subsurface_void_check(ct, prob)
        assert metrics["verdict"] == "PASS"
        assert metrics["passed"] is True
        assert metrics["void_veto_pass"] is True
        assert metrics["anti_flood_pass"] is True
        assert metrics["reasons"] == []
        assert metrics["pap_dir"] == expected_dir
        assert metrics["wall_void_frac_ink"] == 0.0
        assert metrics["pap_void_frac_ink"] == 0.0
        assert metrics["prob_p25"] < 0.20
        assert metrics["prob_p50"] < 0.20
        assert metrics["n_comp_gt45"] >= 1
        assert arrays["pap_min_ct"].shape == (128, 128)


def test_void_check_catches_subsurface_delamination_cavity_rim_fp() -> None:
    """Intact top surface wall (CT~135) with hidden cavity (CT~28) 3-5 vx behind sheet -> FAIL."""
    ct, _ = _make_intact_sheet_fixture(papyrus_positive=True, seed=11)
    c0 = ct.shape[0] // 2
    # Carve a coherent subsurface delamination cavity ONLY at slices c0+3..c0+5 (intact surface wall!)
    yy, xx = np.ogrid[:128, :128]
    cavity = ((yy - 64) ** 2 + (xx - 64) ** 2) <= (20 ** 2)
    for dz in (3, 4, 5):
        ct[c0 + dz, cavity] = 28

    # High-scoring false positive sitting directly on the rim of the subsurface cavity
    dist = np.hypot(yy - 64.0, xx - 64.0)
    rim = (dist >= 16.0) & (dist <= 23.0)
    prob = np.full((128, 128), 0.06, dtype=np.float32)
    prob[rim] = 0.85

    metrics, _ = compute_subsurface_void_check(ct, prob)
    assert metrics["verdict"] == "FAIL"
    assert metrics["passed"] is False
    assert metrics["void_veto_pass"] is False
    assert metrics["anti_flood_pass"] is True
    # Surface wall stayed intact -> wall void stays low, while subsurface papyrus void catches 100% of rim!
    assert metrics["wall_void_frac_ink"] < 0.05
    assert metrics["pap_void_frac_ink"] > 0.90
    assert metrics["pap_void_enrichment"] > 2.0
    assert any("subsurface delamination cavity" in r for r in metrics["reasons"])


def test_void_check_catches_surface_wall_crack_and_flooded_prediction() -> None:
    # 1. Surface wall crack / open hole
    ct, _ = _make_intact_sheet_fixture(seed=19)
    c0 = ct.shape[0] // 2
    ct[c0 - 1 : c0 + 2, 48:76, 54:66] = 22
    prob_crack = np.full((128, 128), 0.05, dtype=np.float32)
    prob_crack[46:78, 52:68] = 0.82
    m_crack, _ = compute_subsurface_void_check(ct, prob_crack)
    assert m_crack["passed"] is False
    assert m_crack["void_veto_pass"] is False
    assert m_crack["wall_void_frac_ink"] > 0.80
    assert any("surface wall crack/hole" in r for r in m_crack["reasons"])

    # 2. Flooded prediction map (high p25/p50 floor) even on intact papyrus
    ct_clean, _ = _make_intact_sheet_fixture(seed=23)
    prob_flood = np.full((128, 128), 0.55, dtype=np.float32)
    m_flood, _ = compute_subsurface_void_check(ct_clean, prob_flood)
    assert m_flood["passed"] is False
    assert m_flood["void_veto_pass"] is True
    assert m_flood["anti_flood_pass"] is False
    assert m_flood["prob_p25"] >= 0.38
    assert any("flooded" in r for r in m_flood["reasons"])


def test_void_check_uint16_auto_scale_and_custom_raw_threshold() -> None:
    ct_u8, prob = _make_intact_sheet_fixture(seed=31)
    ct_u16 = ct_u8.astype(np.uint16) * np.uint16(257)

    m_u8, _ = compute_subsurface_void_check(ct_u8, prob, void_threshold=65.0)
    m_u16, _ = compute_subsurface_void_check(ct_u16, prob, void_threshold=65.0, ct_scale="auto")
    assert m_u16["ct_scale_resolved"] == "uint16_to_u8"
    assert m_u16["passed"] is True
    assert m_u16["pap_void_frac_ink"] == m_u8["pap_void_frac_ink"]

    # Custom scan dynamic range (e.g. 0..1000 float with raw threshold 300)
    ct_raw = ct_u8.astype(np.float32) * 4.0
    c0 = ct_raw.shape[0] // 2
    ct_raw[c0 + 3 : c0 + 6, 30:98, 34:86] = 120.0
    m_raw, _ = compute_subsurface_void_check(
        ct_raw, prob, void_threshold=300.0, ct_scale="raw"
    )
    assert m_raw["ct_scale_resolved"] == "raw"
    assert m_raw["effective_void_threshold"] == 300.0
    assert m_raw["passed"] is False
    assert m_raw["pap_void_frac_ink"] > 0.85


def test_void_check_cli_overlay_png_and_audit_alias(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ct_ok, prob_ok = _make_intact_sheet_fixture(seed=41)
    ct_p = tmp_path / "ct_ok.npy"
    prob_p = tmp_path / "prob_ok.npy"
    np.save(ct_p, ct_ok)
    np.save(prob_p, prob_ok)

    out_dir = tmp_path / "vc_pass"
    rc = main(
        [
            "--json",
            "void-check",
            "--ct",
            str(ct_p),
            "--prob",
            str(prob_p),
            "--label",
            "synthetic_intact",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "void-check"
    assert payload["version"] == VOID_CHECK_VERSION
    assert payload["passed"] is True
    assert Path(payload["outputs"]["report_json"]).is_file()
    png_p = Path(payload["outputs"]["overlay_png"])
    assert png_p.is_file()
    with Image.open(png_p) as im:
        assert im.mode == "RGB"
        assert im.size[0] >= 128 and im.size[1] >= 128

    # Subsurface cavity FAIL returns exit code 1 via `audit void-check` alias
    ct_bad = ct_ok.copy()
    c0 = ct_bad.shape[0] // 2
    ct_bad[c0 + 3 : c0 + 6, 28:100, 32:88] = 20
    ct_bad_p = tmp_path / "ct_bad.npy"
    np.save(ct_bad_p, ct_bad)
    png_fail = tmp_path / "fail_overlay.png"
    rc_fail = main(
        [
            "--json",
            "audit",
            "void-check",
            "--ct",
            str(ct_bad_p),
            "--prob",
            str(prob_p),
            "--out-png",
            str(png_fail),
        ]
    )
    assert rc_fail == 1
    fail_out = json.loads(capsys.readouterr().out)
    assert fail_out["passed"] is False
    assert fail_out["verdict"] == "FAIL"
    assert png_fail.is_file()

    # Direct Python API + render helper smoke check
    rep = run_void_check(ct_slab=ct_ok, prob_map=prob_ok)
    assert rep["passed"] is True
    rgb = render_void_check_overlay_rgb(
        np.full((32, 32), 140.0, dtype=np.float32),
        np.full((32, 32), 140.0, dtype=np.float32),
        np.zeros((32, 32), dtype=np.float32),
    )
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
