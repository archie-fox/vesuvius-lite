"""Unit tests for zero-PyTorch ONNX hub downloader (`vesuvius-lite run`) and torch-free imports."""

from __future__ import annotations

import functools
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from vesuvius_lite.cli import main
from vesuvius_lite.hub import ONNX_HUB_PRESETS, resolve_onnx_model
from vesuvius_lite.onnx_runner import export_onnx_fp32


def test_cli_run_local_dir_and_http_hub_cache(tiny_model, tmp_path: Path, capsys) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    onnx_file = export_onnx_fp32(
        tiny_model,
        staging_dir / ONNX_HUB_PRESETS["argus-v3"]["filename"],
        input_depth=5,
        tile_size=16,
    )
    assert onnx_file.is_file()

    stack = np.random.default_rng(3).standard_normal((5, 16, 16)).astype(np.float32)
    in_p = tmp_path / "stack.npy"
    np.save(in_p, stack)

    # 1. Resolve from --local-dir (offline)
    out_local = tmp_path / "out_local.png"
    rc = main(
        [
            "--json",
            "run",
            "--model",
            "argus-v3",
            "--local-dir",
            str(staging_dir),
            "--input",
            str(in_p),
            "--out",
            str(out_local),
            "--tile-size",
            "16",
            "--stride",
            "16",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "run"
    assert payload["model_hub"]["source"] == "local_dir"
    assert out_local.is_file()

    # 2. Download via pure urllib from local mock HTTP server, then hit cache
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = functools.partial(_QuietHandler, directory=str(staging_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cache_dir = tmp_path / "cache"
    try:
        base_url = f"http://127.0.0.1:{port}"
        p1, meta1 = resolve_onnx_model("argus-v3", base_url=base_url, cache_dir=cache_dir)
        assert meta1["source"] == "download"
        assert p1.is_file()

        # Second call hits local cache without re-downloading
        p2, meta2 = resolve_onnx_model("argus-v3", base_url=base_url, cache_dir=cache_dir)
        assert meta2["source"] == "cache"
        assert p2 == p1
    finally:
        server.shutdown()
        server.server_close()


def test_zero_pytorch_import_for_onnx_stream_hub_ensemble() -> None:
    """Verify ONNX inference, S3 Zarr streaming, hub, ensemble, bench, verify, gt_audit, and audit_pred never import torch."""
    code = (
        "import sys; "
        "import vesuvius_lite; "
        "import vesuvius_lite.onnx_runner; "
        "import vesuvius_lite.s3_stream; "
        "import vesuvius_lite.hub; "
        "import vesuvius_lite.ensemble; "
        "import vesuvius_lite.bench; "
        "import vesuvius_lite.verify; "
        "import vesuvius_lite.gt_audit; "
        "import vesuvius_lite.audit_pred; "
        "import vesuvius_lite.cli; "
        "assert 'torch' not in sys.modules, 'torch was imported unexpectedly!'; "
        "print(vesuvius_lite.__version__)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "0.6.0"
