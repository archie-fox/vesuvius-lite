"""Tests for v0.5.0 jump-masked, scale-aware, retry-hardened .tifxyz + Zarr streaming."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import numcodecs
import numpy as np
import tifffile

from vesuvius_lite.cli import build_parser, main
from vesuvius_lite.onnx_runner import export_onnx_fp32
from vesuvius_lite.s3_stream import TifXYZSurface, ZarrV2Volume, extract_tifxyz_slab


def _make_mock_zarr(root: Path, volume: np.ndarray, chunks: tuple[int, int, int] = (16, 16, 16)) -> Path:
    level0 = root / "0"
    level0.mkdir(parents=True, exist_ok=True)
    comp = numcodecs.Blosc(cname="zstd", clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
    zarray = {
        "chunks": list(chunks),
        "compressor": comp.get_config(),
        "dtype": volume.dtype.str,
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": list(volume.shape),
        "zarr_format": 2,
        "dimension_separator": ".",
    }
    (level0 / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")

    cz, cy, cx = chunks
    for iz in range((volume.shape[0] + cz - 1) // cz):
        for iy in range((volume.shape[1] + cy - 1) // cy):
            for ix in range((volume.shape[2] + cx - 1) // cx):
                sub = volume[iz * cz : (iz + 1) * cz, iy * cy : (iy + 1) * cy, ix * cx : (ix + 1) * cx]
                buf = np.zeros(chunks, dtype=volume.dtype)
                buf[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                (level0 / f"{iz}.{iy}.{ix}").write_bytes(comp.encode(buf.tobytes(order="C")))
    return root


def _write_tifxyz(
    root: Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    meta: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(root / "x.tif"), x.astype(np.float32))
    tifffile.imwrite(str(root / "y.tif"), y.astype(np.float32))
    tifffile.imwrite(str(root / "z.tif"), z.astype(np.float32))
    if meta is not None:
        (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_invalid_sentinel_and_wrap_jump_masking_preserves_clean_normals(tmp_path: Path) -> None:
    h, w = 16, 16
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32) + 5.0, np.arange(w, dtype=np.float32) + 5.0, indexing="ij")
    zz = np.full((h, w), 12.0, dtype=np.float32)
    # Introduce a 25-voxel wrap jump cliff between col 7 and col 8
    zz[:, 8:] = 37.0
    # Introduce (0,0,0) hole and (-1,-1,-1) sentinel nodes
    xx[0:3, 0:3] = 0.0
    yy[0:3, 0:3] = 0.0
    zz[0:3, 0:3] = 0.0
    xx[13:16, 13:16] = -1.0
    yy[13:16, 13:16] = -1.0
    zz[13:16, 13:16] = -1.0

    tif_dir = _write_tifxyz(tmp_path / "jump.tifxyz", xx, yy, zz, meta={"scale": [1.0, 1.0]})
    surf = TifXYZSurface.from_dir(tif_dir, mask_jumps=True)

    # Sentinel nodes (0,0,0) and <= 0 must be excluded from valid_mask
    assert not np.any(surf.valid_mask[0:3, 0:3])
    assert not np.any(surf.valid_mask[13:16, 13:16])
    assert surf.median_step_vx == 1.0
    assert surf.jump_threshold_vx == 2.0

    # Jump cliff cols 7 and 8 must be flagged in jump_mask; clean interiors remain unflagged
    assert surf.jump_mask is not None
    assert np.all(surf.jump_mask[:, 7])
    assert np.all(surf.jump_mask[:, 8])
    assert not np.any(surf.jump_mask[4:12, 1:7])
    assert not np.any(surf.jump_mask[4:12, 9:12])

    # Normals right next to the hole AND right on both sides of the wrap cliff must stay exact (0, 0, +1)!
    check_mask = surf.valid_mask.copy()
    assert np.allclose(surf.nx[check_mask], 0.0, atol=1e-5)
    assert np.allclose(surf.ny[check_mask], 0.0, atol=1e-5)
    assert np.allclose(surf.nz[check_mask], 1.0, atol=1e-5)


def test_jump_mask_zeros_ct_and_inference_probs_and_no_mask_jumps_opt_out(
    tiny_model, tmp_path: Path, capsys
) -> None:
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)
    vol = np.full((32, 32, 32), 180, dtype=np.uint8)
    zarr_dir = _make_mock_zarr(tmp_path / "vol.zarr", vol)

    yy, xx = np.meshgrid(np.arange(16, dtype=np.float32) + 4.0, np.arange(16, dtype=np.float32) + 4.0, indexing="ij")
    zz = np.full((16, 16), 8.0, dtype=np.float32)
    zz[:, 8:] = 22.0  # 14-vx wrap jump between col 7 and col 8
    tif_dir = _write_tifxyz(tmp_path / "cliff.tifxyz", xx, yy, zz, meta={"scale": [1.0, 1.0]})

    # 1. Default mask_jumps=True zeros CT along jump cliff pixels
    slab_masked, info_masked = extract_tifxyz_slab(tif_dir, zarr_dir, layers=5, mask_jumps=True)
    assert info_masked["jump_pixels"] == 32  # 16 rows * 2 cliff columns
    assert info_masked["mask_jumps"] is True
    assert np.all(slab_masked[:, :, 7:9] == 0.0)
    assert np.allclose(slab_masked[:, :, :7], 180.0, atol=1e-4)

    # 2. mask_jumps=False preserves CT on jump cliff pixels
    slab_raw, info_raw = extract_tifxyz_slab(tif_dir, zarr_dir, layers=5, mask_jumps=False)
    assert info_raw["mask_jumps"] is False
    assert np.allclose(slab_raw[:, :, 7:9], 180.0, atol=1e-4)

    # 3. CLI infer with default --mask-jumps zeros output probability along jump cliff
    out_masked = tmp_path / "pred_masked.npy"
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
            "5",
            "--out",
            str(out_masked),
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
    assert payload["stream"]["jump_pixels"] == 32
    pred = np.load(out_masked)
    assert np.all(pred[:, 7:9] == 0.0)


def test_meta_json_scale_lt_1_upsample_to_1vx_bilinear_and_bicubic(tmp_path: Path) -> None:
    # Coarse 10x10 sheet with VC3D/HerculeX scale = [0.5, 0.5] (spacing = 2 vx/px)
    h, w = 10, 10
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32) * 2.0 + 4.0,
        np.arange(w, dtype=np.float32) * 2.0 + 6.0,
        indexing="ij",
    )
    zz = np.full((h, w), 14.0, dtype=np.float32)
    # Add a (0,0,0) hole at top-left and a wrap jump between col 5 and col 6
    xx[0:2, 0:2] = 0.0
    yy[0:2, 0:2] = 0.0
    zz[0:2, 0:2] = 0.0
    zz[:, 6:] = 34.0

    tif_dir = _write_tifxyz(tmp_path / "coarse.tifxyz", xx, yy, zz, meta={"scale": [0.5, 0.5]})

    for mode in ("bilinear", "bicubic"):
        surf = TifXYZSurface.from_dir(tif_dir, upsample_to_1vx=True, upsample_interp=mode)
        assert surf.upsampled_to_1vx is True
        assert surf.source_scale_yx == (0.5, 0.5)
        assert surf.scale_yx == (1.0, 1.0)
        assert surf.shape == (19, 19)
        assert abs(surf.median_step_vx - 1.0) < 1e-4

        # Hole region stays invalid (zero sentinel pull-down onto adjacent valid interior!)
        assert not np.any(surf.valid_mask[0:3, 0:3])
        # Interior valid left-half region has exact 1-vx spacing and z == 14.0
        assert np.all(surf.valid_mask[4:16, 4:10])
        assert np.allclose(surf.z[4:16, 4:10], 14.0, atol=1e-4)
        assert np.allclose(np.diff(surf.x[6, 4:10]), 1.0, atol=1e-4)
        assert np.allclose(np.diff(surf.y[4:16, 6]), 1.0, atol=1e-4)
        # Right-half region after jump has z == 34.0 and NEVER blends intermediate z in (14, 34)!
        assert np.all(surf.valid_mask[4:16, 12:18])
        assert np.allclose(surf.z[4:16, 12:18], 34.0, atol=1e-4)
        # Bridged column 11 strictly between col 5 (x=10) and col 6 (x=12) must be invalid!
        assert not np.any(surf.valid_mask[:, 11])
        # Unit normals remain exact (0, 0, +1)
        assert np.allclose(surf.nz[surf.valid_mask], 1.0, atol=1e-4)


def test_http_zarr_retry_recovers_from_429_and_503(tmp_path: Path) -> None:
    vol = np.arange(16 * 16 * 16, dtype=np.uint16).reshape(16, 16, 16)
    _make_mock_zarr(tmp_path / "retry_vol.zarr", vol, chunks=(16, 16, 16))
    root_dir = tmp_path
    chunk_attempts = {"count": 0}

    class _FlakyHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root_dir), **kwargs)

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.endswith("/0.0.0"):
                chunk_attempts["count"] += 1
                if chunk_attempts["count"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                if chunk_attempts["count"] == 2:
                    self.send_response(503)
                    self.end_headers()
                    return
            super().do_GET()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        zvol = ZarrV2Volume(
            f"http://127.0.0.1:{port}/retry_vol.zarr",
            max_retries=3,
            backoff_base=0.01,
        )
        chunk = zvol.get_chunk(0, 0, 0)
        assert np.array_equal(chunk, vol)
        assert chunk_attempts["count"] == 3
        assert zvol.stats()["retries"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_http_zarr_404_returns_fill_value_without_retry(tmp_path: Path) -> None:
    vol = np.ones((16, 16, 16), dtype=np.uint8) * 7
    zdir = _make_mock_zarr(tmp_path / "sparse_vol.zarr", vol, chunks=(16, 16, 16))
    # Remove chunk 0.0.0 so server returns 404 (sparse empty chunk)
    (zdir / "0" / "0.0.0").unlink()
    root_dir = tmp_path
    hits = {"chunk": 0}

    class _CountingHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root_dir), **kwargs)

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.endswith("/0.0.0"):
                hits["chunk"] += 1
            super().do_GET()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CountingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        zvol = ZarrV2Volume(
            f"http://127.0.0.1:{port}/sparse_vol.zarr",
            max_retries=3,
            backoff_base=0.01,
        )
        chunk = zvol.get_chunk(0, 0, 0)
        assert np.all(chunk == 0)
        assert hits["chunk"] == 1
        assert zvol.stats()["retries"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_cli_stream_flags_and_upsample_end_to_end(tiny_model, tmp_path: Path, capsys) -> None:
    parser = build_parser()
    for cmd_base in (
        ["infer", "--model", "m.onnx", "--out", "o.png"],
        ["run", "--model", "argus-v3", "--out", "o.png"],
        ["ensemble", "--models", "argus-v3", "--out-dir", "o"],
        ["verify", "--out-dir", "o"],
    ):
        a_def = parser.parse_args(cmd_base)
        assert a_def.mask_jumps is True
        assert a_def.upsample_to_1vx is False
        a_opt = parser.parse_args(
            cmd_base + ["--no-mask-jumps", "--max-jump-vx", "5.5", "--upsample-to-1vx", "--upsample-interp", "bicubic"]
        )
        assert a_opt.mask_jumps is False
        assert a_opt.max_jump_vx == 5.5
        assert a_opt.upsample_to_1vx is True
        assert a_opt.upsample_interp == "bicubic"

    # End-to-end CLI infer with --upsample-to-1vx on a scale=[0.5, 0.5] coarse sheet
    onnx_p = export_onnx_fp32(tiny_model, tmp_path / "tiny.onnx", input_depth=5, tile_size=16)
    vol = np.random.default_rng(11).integers(20, 220, size=(32, 32, 32), dtype=np.uint8)
    zarr_dir = _make_mock_zarr(tmp_path / "vol.zarr", vol)
    yy, xx = np.meshgrid(np.arange(8, dtype=np.float32) * 2.0 + 4.0, np.arange(8, dtype=np.float32) * 2.0 + 4.0, indexing="ij")
    zz = np.full((8, 8), 16.0, dtype=np.float32)
    tif_dir = _write_tifxyz(tmp_path / "coarse8.tifxyz", xx, yy, zz, meta={"scale": [0.5, 0.5]})

    out_p = tmp_path / "upsampled_pred.npy"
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
            "5",
            "--upsample-to-1vx",
            "--out",
            str(out_p),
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
    assert payload["stream"]["upsampled_to_1vx"] is True
    assert payload["stream"]["surface_shape"] == [15, 15]
    assert np.load(out_p).shape == (15, 15)
