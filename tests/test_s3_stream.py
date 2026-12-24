"""Synthetic offline unit tests for S3/HTTP/local OME-Zarr v2 + .tifxyz streaming."""

from __future__ import annotations

import functools
import http.server
import json
import threading
from pathlib import Path

import numcodecs
import numpy as np
import pytest
import tifffile

from vesuvius_lite.cli import main
from vesuvius_lite.onnx_runner import export_onnx_fp32
from vesuvius_lite.s3_stream import TifXYZSurface, ZarrV2Volume, extract_tifxyz_slab, open_zarr_volume


def _make_mock_ome_zarr(
    root: Path,
    volume: np.ndarray,
    chunks: tuple[int, int, int] = (16, 16, 16),
    dim_sep: str = ".",
) -> Path:
    """Create a local OME-Zarr v2 multiscale directory with level '0' and blosc chunks."""
    level0 = root / "0"
    level0.mkdir(parents=True, exist_ok=True)
    compressor = numcodecs.Blosc(cname="zstd", clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
    zarray = {
        "chunks": list(chunks),
        "compressor": compressor.get_config(),
        "dtype": volume.dtype.str,
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": list(volume.shape),
        "zarr_format": 2,
        "dimension_separator": dim_sep,
    }
    (level0 / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")

    cz, cy, cx = chunks
    nz = (volume.shape[0] + cz - 1) // cz
    ny = (volume.shape[1] + cy - 1) // cy
    nx = (volume.shape[2] + cx - 1) // cx
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                sub = volume[
                    iz * cz : (iz + 1) * cz,
                    iy * cy : (iy + 1) * cy,
                    ix * cx : (ix + 1) * cx,
                ]
                buf = np.zeros(chunks, dtype=volume.dtype)
                buf[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                raw = compressor.encode(buf.tobytes(order="C"))
                chunk_path = level0 / f"{iz}{dim_sep}{iy}{dim_sep}{ix}"
                chunk_path.parent.mkdir(parents=True, exist_ok=True)
                chunk_path.write_bytes(raw)
    return root


def _make_mock_tifxyz(
    root: Path,
    *,
    h: int = 16,
    w: int = 16,
    z_plane: float = 16.0,
    y_offset: float = 4.0,
    x_offset: float = 4.0,
) -> Path:
    """Create a synthetic planar .tifxyz surface at z = z_plane with normal (0, 0, +1)."""
    root.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32) + y_offset,
        np.arange(w, dtype=np.float32) + x_offset,
        indexing="ij",
    )
    zz = np.full((h, w), z_plane, dtype=np.float32)
    tifffile.imwrite(str(root / "x.tif"), xx)
    tifffile.imwrite(str(root / "y.tif"), yy)
    tifffile.imwrite(str(root / "z.tif"), zz)
    (root / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}), encoding="utf-8")
    return root


def test_local_zarr_v2_bounding_chunk_streaming_and_lru_eviction(tmp_path: Path) -> None:
    # 32x48x48 volume -> 2 * 3 * 3 = 18 chunks of (16, 16, 16)
    zz, yy, xx = np.meshgrid(
        np.arange(32, dtype=np.float32),
        np.arange(48, dtype=np.float32),
        np.arange(48, dtype=np.float32),
        indexing="ij",
    )
    vol = (10.0 * zz + yy + 0.5 * xx).astype(np.float32)
    zarr_dir = _make_mock_ome_zarr(tmp_path / "vol.zarr", vol, chunks=(16, 16, 16))
    # Surface sits in x in [4..15], y in [4..15], z = 16 -> touches ONLY chunk (cz=0/1, cy=0, cx=0) = 2 chunks!
    tif_dir = _make_mock_tifxyz(tmp_path / "surf.tifxyz", h=12, w=12, z_plane=16.0, y_offset=4.0, x_offset=4.0)

    slab, info = extract_tifxyz_slab(tif_dir, zarr_dir, layers=5, step=1.0, direction="forward")
    assert slab.shape == (5, 12, 12)
    # Only 2 of 18 chunks should have been fetched!
    assert info["zarr_stats"]["chunks_fetched"] == 2
    assert info["zarr_stats"]["cache_hits"] > 0

    # Check exact analytical values for z in [14, 15, 16, 17, 18]
    for i, z_val in enumerate([14.0, 15.0, 16.0, 17.0, 18.0]):
        expected = 10.0 * z_val + (np.arange(12)[:, None] + 4.0) + 0.5 * (np.arange(12)[None, :] + 4.0)
        assert np.allclose(slab[i], expected, atol=1e-4)

    # Verify reverse direction flips depth order exactly
    slab_rev, _ = extract_tifxyz_slab(tif_dir, zarr_dir, layers=5, step=1.0, direction="reverse")
    assert np.allclose(slab_rev, slab[::-1], atol=1e-5)

    # Verify bounded LRU cache enforces tiny max_cache_mb cap (1 chunk = 16^3 * 4B = 16 KiB)
    zvol = ZarrV2Volume(zarr_dir, max_cache_mb=0.02)  # ~20 KiB -> holds at most 1 chunk
    surf = TifXYZSurface.from_dir(tif_dir)
    _ = surf.extract_slab(zvol, layers=5, step=1.0)
    assert zvol.peak_cache_bytes <= zvol.max_cache_bytes


def test_http_remote_zarr_v2_streaming_via_local_server(tmp_path: Path) -> None:
    vol = np.arange(32 * 32 * 32, dtype=np.uint16).reshape(32, 32, 32)
    zarr_dir = _make_mock_ome_zarr(tmp_path / "http_vol.zarr", vol, chunks=(16, 16, 16), dim_sep="/")
    tif_dir = _make_mock_tifxyz(tmp_path / "surf.tifxyz", h=8, w=8, z_plane=16.0, y_offset=2.0, x_offset=2.0)

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

    qhandler = functools.partial(_QuietHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), qhandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/http_vol.zarr"
        slab_http, info_http = extract_tifxyz_slab(tif_dir, url, layers=5, step=1.0)
        slab_local, _ = extract_tifxyz_slab(tif_dir, zarr_dir, layers=5, step=1.0)
        assert info_http["zarr_stats"]["remote"] is True
        assert info_http["zarr_stats"]["chunks_fetched"] == 2
        assert np.allclose(slab_http, slab_local, atol=1e-4)
    finally:
        server.shutdown()
        server.server_close()


def test_cli_infer_tifxyz_zarr_end_to_end(tiny_model, tmp_path: Path, capsys) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)
    rng = np.random.default_rng(7)
    vol = rng.integers(0, 65535, size=(32, 32, 32), dtype=np.uint16)
    zarr_dir = _make_mock_ome_zarr(tmp_path / "vol.zarr", vol, chunks=(16, 16, 16))
    tif_dir = _make_mock_tifxyz(tmp_path / "surf.tifxyz", h=16, w=16, z_plane=16.0, y_offset=4.0, x_offset=4.0)

    out_fwd = tmp_path / "pred.png"
    rc = main(
        [
            "--json",
            "infer",
            "--model",
            str(onnx_p),
            "--tifxyz",
            str(tif_dir),
            "--zarr",
            str(zarr_dir),
            "--layers",
            "7",  # > 5: verifies automatic center depth crop 7 -> 5 for fixed-depth ONNX
            "--step",
            "1.0",
            "--direction",
            "both",
            "--out",
            str(out_fwd),
            "--tile-size",
            "16",
            "--stride",
            "16",
            "--threads",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "infer"
    assert payload["backend"] == "onnx"
    assert payload["stream"]["layers"] == 7
    assert Path(payload["out"]).is_file()
    assert Path(payload["out_rev"]).is_file()


def test_open_zarr_volume_dispatches_v2_and_detects_v3_vcd3d_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    vol = np.zeros((16, 16, 16), dtype=np.uint8)
    z2 = _make_mock_ome_zarr(tmp_path / "v2.zarr", vol, chunks=(16, 16, 16))
    opened_v2 = open_zarr_volume(z2, level="0")
    assert isinstance(opened_v2, ZarrV2Volume)
    assert opened_v2.shape == (16, 16, 16)

    # Local Zarr v3 directory (`zarr.json`, no `.zarray`) routes to ZarrV3Volume and gives clean install hint if missing
    z3 = tmp_path / "mock.vcd3d.zarr"
    (z3 / "0").mkdir(parents=True)
    (z3 / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}), encoding="utf-8")
    (z3 / "0" / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "array"}), encoding="utf-8")

    real_import = builtins.__import__

    def _block_vcd3d(name: str, *args, **kwargs):
        if name in ("vc_delta3d", "zarr"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_vcd3d)
    with pytest.raises(ImportError, match="vesuvius-lite\\[vcd3d\\]"):
        open_zarr_volume(z3, level="0")
