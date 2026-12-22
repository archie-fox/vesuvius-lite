"""Tests for `vesuvius-lite bench` (onesheet-bench-pairs precision benchmark CLI)."""

from __future__ import annotations

import functools
import http.server
import json
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vesuvius_lite.bench import (
    compute_logit_sqnr_from_probs,
    compute_sqnr_db,
    fetch_onesheet_bench,
    prob_to_uint16,
    recall_counts_at_80,
    run_precision_benchmark,
    score_uint16_map,
)
from vesuvius_lite.cli import main
from vesuvius_lite.hub import sha256_file
from vesuvius_lite.onnx_runner import (
    ONNXInkRunner,
    export_onnx_fp32,
    normalize_stack_zscore,
    sigmoid,
)


def _make_synthetic_bench_dir(
    root: Path,
    onnx_model_path: Path,
    *,
    model_ref_name: str = "argus_v3",
    depth: int = 5,
    hw: int = 16,
) -> Path:
    data_root = root / "data" / "bench"
    ct_dir = data_root / "ct"
    lbl_dir = data_root / "labels"
    ref_dir = data_root / f"{model_ref_name}_fp32"
    for d in (ct_dir, lbl_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    runner = ONNXInkRunner(onnx_model_path, threads=1)
    rng = np.random.default_rng(123)
    cases = []
    for sid, scroll in [("20260220213127", "0841"), ("w058", "1447")]:
        ct = rng.integers(30, 220, size=(depth, hw, hw), dtype=np.uint8)
        lbl = np.ones((hw, hw), dtype=np.uint8)
        lbl[0:2, :] = 0  # ignored border
        lbl[4:12, 4:10] = 2  # ink
        ct_p = ct_dir / f"{sid}.npy"
        lbl_p = lbl_dir / f"{sid}.npy"
        np.save(ct_p, ct)
        np.save(lbl_p, lbl)

        z = runner.predict_logits(normalize_stack_zscore(ct)[None, None].astype(np.float32))[0, 0]
        p_ref = sigmoid(z + rng.normal(0.0, 0.02, size=z.shape).astype(np.float32))
        np.save(ref_dir / f"{sid}.npy", p_ref.astype(np.float32))

        cases.append(
            {
                "sid": sid,
                "scroll": scroll,
                "shape": [hw, hw],
                "n": int(np.sum(lbl > 0)),
                "ink": int(np.sum(lbl == 2)),
                "ct_sha256": sha256_file(ct_p),
                "label_sha256": sha256_file(lbl_p),
            }
        )
    (data_root / "cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return root


def test_bench_scoring_metrics_ap_auc_fpr_recall_and_sqnr() -> None:
    lbl = np.ones((16, 16), dtype=np.uint8)
    lbl[:2, :] = 0
    lbl[4:12, 4:12] = 2
    keep = lbl > 0
    y = lbl[keep]

    # Perfect separation
    p_perf = np.where(lbl == 2, 0.92, 0.05).astype(np.float32)
    m = score_uint16_map(y, prob_to_uint16(p_perf, keep))
    assert abs(m["ap"] - 1.0) < 1e-6
    assert abs(m["auc"] - 1.0) < 1e-6
    assert m["fpr"] == 0.0

    rc = recall_counts_at_80(y == 2, p_perf[keep])
    assert rc["fp"] == 0
    assert rc["tp"] >= int(np.ceil(0.8 * np.sum(y == 2)))

    # Identical arrays give infinite-capped SQNR; noisy approx gives finite positive dB
    z = np.linspace(-3.0, 3.0, 256, dtype=np.float32)
    assert compute_sqnr_db(z, z) == 999.0
    sq_noisy = compute_sqnr_db(z, z + 0.05)
    assert 20.0 < sq_noisy < 40.0

    p_from_z = sigmoid(z)
    sq_logit = compute_logit_sqnr_from_probs(p_from_z, z + 0.05)
    assert abs(sq_logit - sq_noisy) < 0.2


def test_bench_end_to_end_synthetic_onesheet_dir_and_outputs(
    tiny_model, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "argus_tiny.onnx", input_depth=5, tile_size=16)
    bench_dir = _make_synthetic_bench_dir(tmp_path / "bench_suite", onnx_p, model_ref_name="argus_v3")
    out_dir = tmp_path / "bench_out"

    rc = main(
        [
            "--json",
            "bench",
            "--models",
            f"argus-v3={onnx_p}",
            "--bench-dir",
            str(bench_dir),
            "--out-dir",
            str(out_dir),
            "--threads",
            "2",
            "--warmup",
            "1",
            "--timing-runs",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "bench"
    assert payload["num_cases"] == 2
    assert payload["num_scrolls"] == 2
    assert payload["sha256_verified"] is True
    assert len(payload["models"]) == 1

    m0 = payload["models"][0]
    assert m0["name"] == "argus-v3"
    assert m0["has_fp32_reference"] is True
    assert m0["mean_prob_r"] > 0.90
    assert m0["mean_sqnr_db"] > 10.0
    assert m0["focus_sid"] == "20260220213127"
    assert m0["focus_extra_fp"] is not None
    assert Path(payload["outputs"]["bench_report"]).is_file()
    md_path = Path(payload["outputs"]["bench_summary"])
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "| `argus-v3` |" in md_text
    assert "Equal-Scroll AUC" in md_text
    assert "Mean SQNR (dB)" in md_text


def test_bench_rectina_preset_via_local_dir_without_fp32_ref(
    tiny_model, tmp_path: Path
) -> None:
    local_dir = tmp_path / "rectina_exports"
    local_dir.mkdir()
    onnx_p = export_onnx_fp32(tiny_model, local_dir / "rectina-m4-int8.onnx", input_depth=5, tile_size=16)
    bench_dir = _make_synthetic_bench_dir(tmp_path / "bench_rectina", onnx_p, model_ref_name="argus_v3")
    out_dir = tmp_path / "out_rectina"

    rep = run_precision_benchmark(
        model_specs=["rectina-m4"],
        bench_dir=bench_dir,
        local_dir=local_dir,
        out_dir=out_dir,
        threads=1,
        warmup=0,
        timing_runs=1,
        norm="auto",
    )
    assert len(rep["models"]) == 1
    m0 = rep["models"][0]
    assert m0["name"] == "rectina-m4"
    assert m0["norm"] == "robust_mad"
    assert m0["has_fp32_reference"] is False
    assert 0.0 <= m0["int8_eq_auc"] <= 1.0
    md = (out_dir / "bench_summary.md").read_text(encoding="utf-8")
    assert "| `rectina-m4` |" in md


def test_bench_sha256_mismatch_raises_and_skip_flag(tiny_model, tmp_path: Path) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "m.onnx", input_depth=5, tile_size=16)
    bench_dir = _make_synthetic_bench_dir(tmp_path / "bench_sha", onnx_p)
    cases_p = bench_dir / "data" / "bench" / "cases.json"
    cases = json.loads(cases_p.read_text(encoding="utf-8"))
    cases[0]["ct_sha256"] = "0" * 64
    cases_p.write_text(json.dumps(cases), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_precision_benchmark(
            model_specs=[f"argus-v3={onnx_p}"],
            bench_dir=bench_dir,
            threads=1,
            warmup=0,
            timing_runs=1,
            verify_sha256=True,
        )

    rep = run_precision_benchmark(
        model_specs=[f"argus-v3={onnx_p}"],
        bench_dir=bench_dir,
        threads=1,
        warmup=0,
        timing_runs=1,
        verify_sha256=False,
    )
    assert rep["sha256_verified"] is False
    assert len(rep["models"]) == 1


def test_bench_fetch_zip_from_local_http_server(tiny_model, tmp_path: Path) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "m.onnx", input_depth=5, tile_size=16)
    src_suite = _make_synthetic_bench_dir(tmp_path / "src_suite", onnx_p)

    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    zip_path = serve_dir / "onesheet-bench-pairs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src_suite.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=f"onesheet-bench-pairs/{f.relative_to(src_suite)}")

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/onesheet-bench-pairs.zip"
        dest_dir = tmp_path / "fetched_bench"
        data_root = fetch_onesheet_bench(dest_dir, url=url)
        assert (data_root / "cases.json").is_file()
        rep = run_precision_benchmark(
            model_specs=[f"argus-v3={onnx_p}"],
            bench_dir=dest_dir,
            fetch_bench=True,
            bench_url=url,
            threads=1,
            warmup=0,
            timing_runs=1,
        )
        assert rep["num_cases"] == 2
        assert rep["models"][0]["has_fp32_reference"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_bench_module_is_zero_pytorch() -> None:
    code = (
        "import sys; "
        "import vesuvius_lite.bench as b; "
        "assert 'torch' not in sys.modules, 'bench imported torch!'; "
        "print(b.FOCUS_CHIP_SID)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "20260220213127"
