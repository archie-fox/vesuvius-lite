"""Tests for `vesuvius-lite gt-audit` (GP2027 0/13 firewall + 3D/2D GT disagreement triage)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import vesuvius_lite
from vesuvius_lite.cli import main
from vesuvius_lite.gt_audit import (
    GP2027_RESERVED_SCROLLS,
    RESERVED_VOLUME_ID_TO_SCROLL,
    audit_reserved_scroll_firewall,
    run_gt_audit,
    run_gt_disagreement_triage,
)
from vesuvius_lite.onnx_runner import export_onnx_fp32


def test_gp2027_firewall_registry_and_clean_vs_violating_manifests(tmp_path: Path) -> None:
    assert len(GP2027_RESERVED_SCROLLS) == 13
    assert len(RESERVED_VOLUME_ID_TO_SCROLL) == 15  # 13 primary + 2 alternate scan IDs

    # 1. Clean non-reserved manifest + safe lower-2/3 region on a GP2027 scroll -> 0/13 PASS
    clean_manifest = {
        "safety_margin_voxels": 128,
        "training_regions": [
            {"scroll_id": "PHerc0814", "volume_id": "20250804134230", "z_min": 0, "z_max": 4000, "z_extent": 4000},
            {"scroll_id": "PHerc0841", "volume_id": "20250821151531", "z_min": 0, "z_max": 5000, "z_extent": 5000},
            # Lower 2/3 of PHerc0125 well below (2*9000)//3 - 128 = 5872 is explicitly permitted
            {"scroll_id": "PHerc0125", "volume_id": "20250821151825", "z_min": 0, "z_max": 5000, "z_extent": 9000},
        ],
    }
    clean_p = tmp_path / "clean_manifest.json"
    clean_p.write_text(json.dumps(clean_manifest), encoding="utf-8")

    fw_clean = audit_reserved_scroll_firewall([clean_p])
    assert fw_clean["passed"] is True
    assert fw_clean["firewall_score"] == "0/13"
    assert fw_clean["violations_count"] == 0

    # 2. Top-1/3 overlap on PHerc0125 + alternate volume ID on PHerc1203 -> 2/13 FAIL
    bad_manifest = {
        "safety_margin_voxels": 128,
        "training_regions": [
            {"scroll_id": "PHerc0125", "volume_id": "20250821151825", "z_min": 5500, "z_max": 6500, "z_extent": 9000},
            {"scroll_id": "unknown", "volume_id": "20260319130212", "z_min": 0, "z_max": 9000, "z_extent": 9000},
        ],
    }
    bad_p = tmp_path / "bad_manifest.json"
    bad_p.write_text(json.dumps(bad_manifest), encoding="utf-8")

    fw_bad = audit_reserved_scroll_firewall([bad_p])
    assert fw_bad["passed"] is False
    assert fw_bad["firewall_score"] == "2/13"
    assert set(fw_bad["triggered_scroll_ids"]) == {"PHerc0125", "PHerc1203"}
    assert all(v["code"] == "RESERVED_TOP_THIRD_OVERLAP" for v in fw_bad["violations"])

    # 3. Dataset folder scan catches unbounded reserved scroll filename AND alternate volume ID
    ds_dir = tmp_path / "dataset_scan"
    (ds_dir / "train_pherc0814").mkdir(parents=True)
    (ds_dir / "train_pherc0814" / "patch_0001.npy").write_bytes(b"ok")
    assert audit_reserved_scroll_firewall([ds_dir])["firewall_score"] == "0/13"

    (ds_dir / "leaked_pherc1447_tile.npy").write_bytes(b"leak")
    (ds_dir / "scan_20261202110721_crop.npy").write_bytes(b"alt_leak")
    fw_dir = audit_reserved_scroll_firewall([ds_dir])
    assert fw_dir["passed"] is False
    assert fw_dir["firewall_score"] == "2/13"
    assert set(fw_dir["triggered_scroll_ids"]) == {"PHerc0125", "PHerc1447"}


def test_gt_disagreement_triage_separates_missing_gt_model_fp_and_noisy_gt(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    h, w = 160, 160
    # Intact papyrus CT baseline ~130
    ct = rng.normal(130.0, 5.0, size=(h, w)).astype(np.float32)

    gt = np.zeros((h, w), dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    prob = np.full((h, w), 0.04, dtype=np.float32)
    prob_rev = np.full((h, w), 0.04, dtype=np.float32)
    prob_minus = np.full((h, w), 0.05, dtype=np.float32)
    prob_plus = np.full((h, w), 0.05, dtype=np.float32)

    # Region A: True Positive agreement (labeled stroke where model agrees)
    gt[15:45, 15:30] = 1
    prob[15:45, 15:30] = 0.88

    # Region B: Likely Missing GT stroke (GT=0, intact CT, high chiral lift 18x, locked to 0 vx)
    prob[20:42, 75:125] = 0.90
    prob_rev[20:42, 75:125] = 0.05
    prob_minus[20:42, 75:125] = 0.08
    prob_plus[20:42, 75:125] = 0.07

    # Region C: True Model FP #1 - symmetric crack / void (fails chiral lift ~1.0x + dark void)
    ct[75:95, 15:60] = 35.0
    prob[75:95, 15:60] = 0.86
    prob_rev[75:95, 15:60] = 0.84

    # Region D: True Model FP #2 - off-sheet bleed across +/-8 vx (passes chiral, fails off-sheet!)
    prob[75:95, 95:140] = 0.85
    prob_rev[75:95, 95:140] = 0.12
    prob_minus[75:95, 95:140] = 0.80
    prob_plus[75:95, 95:140] = 0.78

    # Region E: Likely Noisy GT - GT=1 sitting squarely over dark air void with near-zero prob
    ct[120:142, 60:105] = 28.0
    gt[120:142, 60:105] = 1
    prob[120:142, 60:105] = 0.03

    triage, label_map = run_gt_disagreement_triage(
        ct_arr=ct,
        gt_ink=gt > 0,
        gt_valid=valid,
        prob=prob,
        prob_rev=prob_rev,
        prob_minus=prob_minus,
        prob_plus=prob_plus,
        min_area=16,
    )
    cc = triage["category_counts"]
    assert cc["likely_missing_gt_stroke"] == 1
    assert cc["true_model_fp"] == 2
    assert cc["likely_noisy_gt"] == 1
    assert label_map.shape == (h, w)
    assert np.any(label_map == 2)  # missing GT
    assert np.any(label_map == 3)  # true model FP
    assert np.any(label_map == 4)  # noisy GT

    # Verify GT file is strictly read-only when running full run_gt_audit
    ct_p, gt_p, pr_p, rv_p, mn_p, pl_p = (
        tmp_path / "ct.npy",
        tmp_path / "gt.npy",
        tmp_path / "prob.npy",
        tmp_path / "rev.npy",
        tmp_path / "minus.npy",
        tmp_path / "plus.npy",
    )
    np.save(ct_p, ct)
    # Test ternary encoding {0=ignore, 1=bg, 2=ink}
    gt_ternary = np.where(gt > 0, 2, 1).astype(np.uint8)
    np.save(gt_p, gt_ternary)
    gt_sha_before = hashlib.sha256(gt_p.read_bytes()).hexdigest()

    np.save(pr_p, prob)
    np.save(rv_p, prob_rev)
    np.save(mn_p, prob_minus)
    np.save(pl_p, prob_plus)

    out_dir = tmp_path / "audit_out"
    report = run_gt_audit(
        out_dir=out_dir,
        ct_path=ct_p,
        gt_path=gt_p,
        prob_path=pr_p,
        prob_rev_path=rv_p,
        prob_minus_path=mn_p,
        prob_plus_path=pl_p,
    )
    assert hashlib.sha256(gt_p.read_bytes()).hexdigest() == gt_sha_before
    assert report["triage"]["gt_mode_resolved"] == "ternary_0ignore_1bg_2ink"
    assert report["triage"]["category_counts"]["likely_missing_gt_stroke"] == 1
    assert report["triage"]["category_counts"]["true_model_fp"] == 2
    assert report["triage"]["category_counts"]["likely_noisy_gt"] == 1
    strip_p = Path(report["outputs"]["gt_audit_strip"])
    assert strip_p.is_file()
    with Image.open(strip_p) as im:
        assert im.mode == "RGB"
        assert im.size[0] >= 800 and im.size[1] >= 400


def test_gt_audit_3d_volume_and_normal_fold_and_cli_aliases(
    tiny_model, tmp_path: Path, capsys
) -> None:
    # 1. 3D GT + 3D prob + surface normal fold detection
    ct3 = np.full((6, 48, 48), 125.0, dtype=np.float32)
    gt3 = np.zeros((6, 48, 48), dtype=bool)
    prob3 = np.full((6, 48, 48), 0.05, dtype=np.float32)
    rev3 = np.full((6, 48, 48), 0.05, dtype=np.float32)
    # Steep fold FP region where surface normals vary wildly
    prob3[2:4, 16:32, 16:32] = 0.85
    normals = np.zeros((3, 48, 48), dtype=np.float32)
    normals[0, :, :] = 1.0
    # Alternating normals inside the fold patch -> > 40 deg fold std
    normals[0, 16:32, 16:24] = 0.0
    normals[2, 16:32, 16:24] = 1.0
    normals[0, 16:32, 24:32] = 0.0
    normals[2, 16:32, 24:32] = -1.0

    tri3, _ = run_gt_disagreement_triage(
        ct_arr=ct3,
        gt_ink=gt3,
        gt_valid=np.ones_like(gt3),
        prob=prob3,
        prob_rev=rev3,
        normal_arr=normals,
        min_area=16,
    )
    assert tri3["is_3d"] is True
    assert tri3["category_counts"]["true_model_fp"] == 1
    assert tri3["top_k"][0]["normal_fold_std_deg"] > 25.0

    # 2. All 3 CLI aliases work: `gt-audit`, `audit gt-audit`, and `audit --gt-audit`
    safe_manifest = tmp_path / "safe.json"
    safe_manifest.write_text(
        json.dumps({"training_regions": [{"scroll_id": "PHerc0814", "z_min": 0, "z_max": 100, "z_extent": 1000}]}),
        encoding="utf-8",
    )
    bad_manifest = tmp_path / "leak.json"
    bad_manifest.write_text(
        json.dumps({"training_regions": [{"scroll_id": "PHerc1447", "z_min": 0, "z_max": 900, "z_extent": 1000}]}),
        encoding="utf-8",
    )

    assert main(["--json", "gt-audit", "--firewall", str(safe_manifest)]) == 0
    assert json.loads(capsys.readouterr().out)["firewall"]["firewall_score"] == "0/13"

    assert main(["--json", "audit", "gt-audit", "--firewall", str(bad_manifest)]) == 1
    assert json.loads(capsys.readouterr().out)["firewall"]["firewall_score"] == "1/13"

    assert main(["--json", "audit", "--gt-audit", "--manifest", str(safe_manifest)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # 3. Auto ONNX --models triage end-to-end
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)
    ct_stack = np.random.default_rng(5).integers(60, 180, size=(15, 24, 24), dtype=np.uint8)
    gt_2d = np.zeros((24, 24), dtype=np.uint8)
    gt_2d[4:12, 4:12] = 1
    ct_p, gt_p = tmp_path / "ct_stack.npy", tmp_path / "gt_2d.npy"
    np.save(ct_p, ct_stack)
    np.save(gt_p, gt_2d)

    out_m = tmp_path / "onnx_triage"
    rc_m = main(
        [
            "--json",
            "gt-audit",
            "--firewall",
            str(safe_manifest),
            "--ct",
            str(ct_p),
            "--gt",
            str(gt_p),
            "--models",
            str(onnx_p),
            "--depth-offset",
            "4",
            "--tile-size",
            "16",
            "--tile-stride",
            "8",
            "--threads",
            "2",
            "--out-dir",
            str(out_m),
        ]
    )
    assert rc_m == 0
    out_payload = json.loads(capsys.readouterr().out)
    assert out_payload["version"] == vesuvius_lite.__version__
    assert out_payload["firewall"]["firewall_score"] == "0/13"
    assert out_payload["triage"]["controls_used"]["chiral_rev"] is True
    assert out_payload["triage"]["controls_used"]["offsheet_pm"] is True
    assert Path(out_payload["outputs"]["gt_audit_strip"]).is_file()
    assert Path(out_payload["outputs"]["gt_audit_report"]).is_file()
