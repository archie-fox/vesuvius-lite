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
import pytest

from vesuvius_lite.cli import main
from vesuvius_lite.hub import (
    ONNX_HUB_PRESETS,
    canonical_preset_name,
    get_preset_spec,
    list_presets,
    resolve_onnx_model,
)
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
    assert proc.stdout.strip() == "0.8.0"


def test_rectina_m4_m5_m6_hub_presets_and_local_only_guard(
    tiny_model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Canonicalization & aliases
    assert canonical_preset_name("rectina-m4") == "rectina-m4"
    assert canonical_preset_name("rectina_m4") == "rectina-m4"
    assert canonical_preset_name("m4") == "rectina-m4"
    assert canonical_preset_name("rectina_m5") == "rectina-m5"
    assert canonical_preset_name("M6") == "rectina-m6"

    # All 8 presets (including rectina-m4/m5/m6) are hub-hosted in v0.8.0
    hub_only = set(list_presets(hub_only=True))
    all_presets = set(list_presets(hub_only=False))
    assert hub_only == all_presets
    assert {"rectina-m4", "rectina-m5", "rectina-m6"}.issubset(hub_only)

    for pname, tile_sz, is_dyn in (
        ("rectina-m4", 256, False),
        ("rectina-m5", 128, True),
        ("rectina-m6", 384, True),
    ):
        _, spec = get_preset_spec(pname)
        assert spec["upstream_repo"] == "evilaliv3/rectina"
        assert spec["author"] == "Giovanni Pellerano"
        assert spec["license"] == "MIT"
        assert spec["hub_hosted"] is True
        assert spec["recommended_tile_size"] == tile_sz
        assert spec["recommended_norm"] == "robust_mad"
        assert len(spec["sha256"]) == 64
        assert len(spec["upstream_commit"]) == 40
        if is_dyn:
            assert spec["dynamic_spatial"] is True
            assert len(spec["upstream_sha256"]) == 64

    # Local-only guard remains active for any preset marked hub_hosted=False
    monkeypatch.setitem(
        ONNX_HUB_PRESETS,
        "local-demo",
        {
            "filename": "local-demo-int8.onnx",
            "sha256": None,
            "upstream_repo": "example/demo",
            "upstream_file": "demo.pth",
            "license": "MIT",
            "input_depth": 17,
            "hub_hosted": False,
        },
    )
    assert "local-demo" not in list_presets(hub_only=True)
    with pytest.raises(FileNotFoundError, match="local-export preset"):
        resolve_onnx_model("local-demo", cache_dir=tmp_path / "empty_cache")

    # Resolving rectina-m5 / rectina-m6 via --local-dir works seamlessly offline and exposes metadata
    local_exports = tmp_path / "local_exports"
    local_exports.mkdir()
    export_onnx_fp32(
        tiny_model,
        local_exports / ONNX_HUB_PRESETS["rectina-m6"]["filename"],
        input_depth=5,
        tile_size=16,
        dynamic_spatial=True,
    )
    resolved_path, meta = resolve_onnx_model("rectina-m6", local_dir=local_exports)
    assert resolved_path.is_file()
    assert meta["name"] == "rectina-m6"
    assert meta["source"] == "local_dir"
    assert meta["upstream_repo"] == "evilaliv3/rectina"
    assert meta["recommended_norm"] == "robust_mad"
    assert meta["recommended_tile_size"] == 384
    assert meta["dynamic_spatial"] is True
