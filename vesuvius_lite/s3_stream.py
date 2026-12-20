"""Pure-Python S3/HTTP/local OME-Zarr v2 + .tifxyz surface streaming on CPU.

Zero PyTorch, zero s3fs, zero zarr dependency bloat:
  - Uses stdlib urllib.request for HTTP/HTTPS/S3 reads
  - Uses numcodecs for Zarr v2 chunk decompression (blosc, zstd, zlib, gzip, etc.)
  - Uses tifffile (with PIL fallback) for .tifxyz surface coordinate grids
  - Bounded LRU chunk cache (< 512 MB RAM by default)
"""

from __future__ import annotations

import gzip
import json
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _is_remote_url(path_or_url: str | Path) -> bool:
    s = str(path_or_url)
    return s.startswith(("http://", "https://", "s3://"))


def _normalize_remote_url(url: str) -> str:
    """Convert s3://bucket/prefix to https://bucket.s3.amazonaws.com/prefix."""
    s = url.rstrip("/")
    if s.startswith("s3://"):
        rest = s[len("s3://") :]
        parts = rest.split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""
        return f"https://{bucket}.s3.amazonaws.com/{key}".rstrip("/")
    return s


def _read_tif_2d(path: Path) -> np.ndarray:
    """Read a 2D float/int TIFF image via tifffile (with PIL fallback)."""
    try:
        import tifffile

        arr = tifffile.imread(str(path))
    except ImportError:
        from PIL import Image

        with Image.open(path) as img:
            arr = np.asarray(img)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D TIFF in {path}, got shape {arr.shape}")
    return arr


def _decode_chunk_bytes(
    raw: bytes,
    compressor: dict[str, Any] | None,
    filters: list[dict[str, Any]] | None,
) -> bytes:
    """Decompress and unfilter raw Zarr v2 chunk bytes."""
    buf: Any = raw
    if compressor is not None:
        cid = compressor.get("id", "")
        try:
            import numcodecs

            codec = numcodecs.get_codec(compressor)
            buf = codec.decode(buf)
        except ImportError as exc:
            if cid == "zlib":
                buf = zlib.decompress(buf)
            elif cid == "gzip":
                buf = gzip.decompress(buf)
            else:
                raise ImportError(
                    f"Zarr compressor {cid!r} requires 'numcodecs'. "
                    "Install with: uv pip install 'vesuvius-lite[stream]'"
                ) from exc

    if filters:
        import numcodecs

        for fcfg in reversed(filters):
            buf = numcodecs.get_codec(fcfg).decode(buf)

    if isinstance(buf, (bytes, bytearray, memoryview)):
        return bytes(buf)
    return np.asarray(buf).tobytes()


class ZarrV2Volume:
    """Lightweight OME-Zarr v2 3D volume reader with bounded LRU chunk cache.

    Supports both local Zarr v2 directories and HTTP/HTTPS/S3 URLs.
    Automatically descends into OME-Zarr multiscale level '0' (or `level`)
    when `.zarray` is not at the store root.
    """

    def __init__(
        self,
        store: str | Path,
        *,
        level: str = "0",
        max_cache_mb: float = 512.0,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.remote = _is_remote_url(store)
        self.timeout = float(timeout)
        self.headers = dict(headers) if headers else {"User-Agent": "vesuvius-lite/0.3.0"}
        self.max_cache_bytes = max(1, int(max_cache_mb * 1024 * 1024))

        if self.remote:
            base = _normalize_remote_url(str(store))
            zarray = self._try_fetch_json(f"{base}/.zarray")
            if zarray is None:
                base = f"{base}/{level.strip('/')}"
                zarray = self._try_fetch_json(f"{base}/.zarray")
            if zarray is None:
                raise FileNotFoundError(
                    f"Could not locate .zarray at {store} or {store}/{level}"
                )
            self.base_url = base
            self.base_path: Path | None = None
        else:
            base_p = Path(store)
            if (base_p / ".zarray").is_file():
                zarray = json.loads((base_p / ".zarray").read_text(encoding="utf-8"))
            elif (base_p / level / ".zarray").is_file():
                base_p = base_p / level
                zarray = json.loads((base_p / ".zarray").read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(
                    f"Could not locate .zarray in {store} or {base_p / level}"
                )
            self.base_url = ""
            self.base_path = base_p

        if int(zarray.get("zarr_format", 2)) != 2:
            raise ValueError(f"Only Zarr v2 is supported, got zarr_format={zarray.get('zarr_format')}")

        self.shape = tuple(int(s) for s in zarray["shape"])
        if len(self.shape) != 3:
            raise ValueError(f"Expected 3D (Z, Y, X) Zarr volume, got shape {self.shape}")
        self.chunks = tuple(int(c) for c in zarray["chunks"])
        self.dtype = np.dtype(zarray["dtype"])
        self.order = str(zarray.get("order", "C"))
        self.dim_sep = str(zarray.get("dimension_separator", "."))
        fv = zarray.get("fill_value", 0)
        self.fill_value = 0 if fv is None else fv
        self.compressor: dict[str, Any] | None = zarray.get("compressor")
        self.filters: list[dict[str, Any]] | None = zarray.get("filters")

        self._cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self.peak_cache_bytes = 0
        self.chunks_fetched = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.bytes_downloaded = 0

    def _try_fetch_bytes(self, url: str) -> bytes | None:
        req = urllib.request.Request(url, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None
            raise

    def _try_fetch_json(self, url: str) -> dict[str, Any] | None:
        raw = self._try_fetch_bytes(url)
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))

    def _chunk_key(self, cz: int, cy: int, cx: int) -> str:
        return f"{cz}{self.dim_sep}{cy}{self.dim_sep}{cx}"

    def get_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        """Fetch a single 3D chunk by chunk index, using the bounded LRU cache."""
        key = (int(cz), int(cy), int(cx))
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            return cached

        self.cache_misses += 1
        rel = self._chunk_key(key[0], key[1], key[2])
        raw: bytes | None
        if self.remote:
            raw = self._try_fetch_bytes(f"{self.base_url}/{rel}")
        else:
            assert self.base_path is not None
            chunk_file = self.base_path / rel
            raw = chunk_file.read_bytes() if chunk_file.is_file() else None

        if raw is None:
            arr = np.full(self.chunks, self.fill_value, dtype=self.dtype)
        else:
            self.chunks_fetched += 1
            self.bytes_downloaded += len(raw)
            decoded = _decode_chunk_bytes(raw, self.compressor, self.filters)
            arr = np.frombuffer(decoded, dtype=self.dtype).reshape(self.chunks, order=self.order)

        # Insert into bounded LRU cache (evict oldest while over budget)
        nbytes = int(arr.nbytes)
        if nbytes <= self.max_cache_bytes:
            while self._cache and (self._cache_bytes + nbytes > self.max_cache_bytes):
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= int(evicted.nbytes)
            self._cache[key] = arr
            self._cache_bytes += nbytes
            if self._cache_bytes > self.peak_cache_bytes:
                self.peak_cache_bytes = self._cache_bytes

        return arr

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def stats(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "chunks": list(self.chunks),
            "dtype": str(self.dtype),
            "remote": self.remote,
            "chunks_fetched": self.chunks_fetched,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "bytes_downloaded": self.bytes_downloaded,
            "peak_cache_mb": round(self.peak_cache_bytes / (1024 * 1024), 3),
            "max_cache_mb": round(self.max_cache_bytes / (1024 * 1024), 3),
        }

    def _gather_voxels(
        self,
        zi: np.ndarray,
        yi: np.ndarray,
        xi: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Gather integer-indexed voxels (zi, yi, xi) grouped by chunk index."""
        out = np.zeros(zi.shape, dtype=np.float32)
        if not np.any(valid):
            return out

        vz = zi[valid]
        vy = yi[valid]
        vx = xi[valid]
        cz_size, cy_size, cx_size = self.chunks

        cz = vz // cz_size
        cy = vy // cy_size
        cx = vx // cx_size
        lz = vz - cz * cz_size
        ly = vy - cy * cy_size
        lx = vx - cx * cx_size

        # Encode chunk triple into a single int64 key for fast grouping
        ny_chunks = (self.shape[1] + cy_size - 1) // cy_size + 1
        nx_chunks = (self.shape[2] + cx_size - 1) // cx_size + 1
        ckey = (cz.astype(np.int64) * ny_chunks + cy.astype(np.int64)) * nx_chunks + cx.astype(np.int64)

        order = np.argsort(ckey, kind="mergesort")
        ckey_sorted = ckey[order]
        split_idx = np.flatnonzero(np.diff(ckey_sorted)) + 1
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx, [ckey_sorted.size]))

        vals_valid = np.empty(vz.size, dtype=np.float32)
        for s, e in zip(starts, ends):
            group = order[s:e]
            first = group[0]
            chunk = self.get_chunk(int(cz[first]), int(cy[first]), int(cx[first]))
            vals_valid[group] = chunk[lz[group], ly[group], lx[group]].astype(np.float32, copy=False)

        out[valid] = vals_valid
        return out

    def sample_points(
        self,
        z_coords: np.ndarray,
        y_coords: np.ndarray,
        x_coords: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
        interp: str = "trilinear",
    ) -> np.ndarray:
        """Sample volume at floating-point (z, y, x) coordinates using only touched chunks."""
        zc = np.asarray(z_coords, dtype=np.float32)
        yc = np.asarray(y_coords, dtype=np.float32)
        xc = np.asarray(x_coords, dtype=np.float32)
        if not (zc.shape == yc.shape == xc.shape):
            raise ValueError(f"Coordinate shapes must match: {zc.shape}, {yc.shape}, {xc.shape}")

        in_bounds = (
            np.isfinite(zc)
            & np.isfinite(yc)
            & np.isfinite(xc)
            & (zc >= 0.0)
            & (yc >= 0.0)
            & (xc >= 0.0)
            & (zc <= self.shape[0] - 1)
            & (yc <= self.shape[1] - 1)
            & (xc <= self.shape[2] - 1)
        )
        valid = in_bounds if valid_mask is None else (in_bounds & np.asarray(valid_mask, dtype=bool))

        if interp == "nearest":
            zi = np.clip(np.rint(np.where(valid, zc, 0.0)).astype(np.int64), 0, self.shape[0] - 1)
            yi = np.clip(np.rint(np.where(valid, yc, 0.0)).astype(np.int64), 0, self.shape[1] - 1)
            xi = np.clip(np.rint(np.where(valid, xc, 0.0)).astype(np.int64), 0, self.shape[2] - 1)
            return self._gather_voxels(zi, yi, xi, valid)

        if interp != "trilinear":
            raise ValueError(f"Unsupported interp mode: {interp!r} (expected 'trilinear' or 'nearest')")

        z_safe = np.where(valid, zc, 0.0)
        y_safe = np.where(valid, yc, 0.0)
        x_safe = np.where(valid, xc, 0.0)

        z0 = np.floor(z_safe).astype(np.int64)
        y0 = np.floor(y_safe).astype(np.int64)
        x0 = np.floor(x_safe).astype(np.int64)

        dz = (z_safe - z0).astype(np.float32)
        dy = (y_safe - y0).astype(np.float32)
        dx = (x_safe - x0).astype(np.float32)

        # Avoid fetching neighboring chunks when fractional weight is exactly 0
        z1 = np.where(dz > 0.0, np.minimum(z0 + 1, self.shape[0] - 1), z0)
        y1 = np.where(dy > 0.0, np.minimum(y0 + 1, self.shape[1] - 1), y0)
        x1 = np.where(dx > 0.0, np.minimum(x0 + 1, self.shape[2] - 1), x0)

        c000 = self._gather_voxels(z0, y0, x0, valid)
        c001 = self._gather_voxels(z0, y0, x1, valid)
        c010 = self._gather_voxels(z0, y1, x0, valid)
        c011 = self._gather_voxels(z0, y1, x1, valid)
        c100 = self._gather_voxels(z1, y0, x0, valid)
        c101 = self._gather_voxels(z1, y0, x1, valid)
        c110 = self._gather_voxels(z1, y1, x0, valid)
        c111 = self._gather_voxels(z1, y1, x1, valid)

        c00 = c000 * (1.0 - dx) + c001 * dx
        c01 = c010 * (1.0 - dx) + c011 * dx
        c10 = c100 * (1.0 - dx) + c101 * dx
        c11 = c110 * (1.0 - dx) + c111 * dx

        c0 = c00 * (1.0 - dy) + c01 * dy
        c1 = c10 * (1.0 - dy) + c11 * dy

        out = c0 * (1.0 - dz) + c1 * dz
        out[~valid] = 0.0
        return out


@dataclass
class TifXYZSurface:
    """Loaded .tifxyz surface coordinate grid with unit surface normals."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid_mask: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    nz: np.ndarray
    meta: dict[str, Any]

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @classmethod
    def from_dir(cls, tifxyz_dir: str | Path) -> "TifXYZSurface":
        root = Path(tifxyz_dir)
        if not root.is_dir():
            raise FileNotFoundError(f".tifxyz directory not found: {root}")

        x = _read_tif_2d(root / "x.tif")
        y = _read_tif_2d(root / "y.tif")
        z = _read_tif_2d(root / "z.tif")
        if not (x.shape == y.shape == z.shape):
            raise ValueError(f"Mismatched .tifxyz shapes: x={x.shape}, y={y.shape}, z={z.shape}")

        meta_path = root / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        valid_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & (x >= 0.0)
            & (y >= 0.0)
            & (z >= 0.0)
            & ~((x == 0.0) & (y == 0.0) & (z == 0.0))
        )
        mask_tif = root / "mask.tif"
        if mask_tif.is_file():
            valid_mask = valid_mask & (_read_tif_2d(mask_tif) > 0)

        # Compute surface normals from finite differences along U (cols) and V (rows)
        # Replace invalid coordinates with 0 before gradient to avoid NaN propagation
        xs = np.where(valid_mask, x, 0.0)
        ys = np.where(valid_mask, y, 0.0)
        zs = np.where(valid_mask, z, 0.0)

        h, w = x.shape
        if h >= 2 and w >= 2:
            dv_x, du_x = np.gradient(xs)
            dv_y, du_y = np.gradient(ys)
            dv_z, du_z = np.gradient(zs)
            nx = du_y * dv_z - du_z * dv_y
            ny = du_z * dv_x - du_x * dv_z
            nz = du_x * dv_y - du_y * dv_x
            norm = np.sqrt(nx * nx + ny * ny + nz * nz)
            good_n = norm > 1e-8
            nx = np.where(good_n, nx / np.maximum(norm, 1e-8), 0.0).astype(np.float32)
            ny = np.where(good_n, ny / np.maximum(norm, 1e-8), 0.0).astype(np.float32)
            nz = np.where(good_n, nz / np.maximum(norm, 1e-8), 1.0).astype(np.float32)
        else:
            nx = np.zeros_like(x, dtype=np.float32)
            ny = np.zeros_like(y, dtype=np.float32)
            nz = np.ones_like(z, dtype=np.float32)

        return cls(x=x, y=y, z=z, valid_mask=valid_mask, nx=nx, ny=ny, nz=nz, meta=meta)

    def extract_slab(
        self,
        volume: ZarrV2Volume,
        *,
        layers: int = 17,
        step: float = 1.0,
        direction: str = "forward",
        interp: str = "trilinear",
    ) -> np.ndarray:
        """Extract an (layers, H, W) normal-offset CT slab from the Zarr volume."""
        if layers <= 0:
            raise ValueError(f"layers must be positive, got {layers}")
        if direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")

        offsets = (np.arange(layers, dtype=np.float32) - (layers - 1) / 2.0) * float(step)
        if direction == "reverse":
            offsets = offsets[::-1]

        h, w = self.shape
        slab = np.empty((layers, h, w), dtype=np.float32)
        for i, off in enumerate(offsets):
            xi = self.x + off * self.nx
            yi = self.y + off * self.ny
            zi = self.z + off * self.nz
            slab[i] = volume.sample_points(zi, yi, xi, valid_mask=self.valid_mask, interp=interp)
        return slab


def extract_tifxyz_slab(
    tifxyz_dir: str | Path,
    zarr_store: str | Path,
    *,
    layers: int = 17,
    step: float = 1.0,
    direction: str = "forward",
    level: str = "0",
    max_cache_mb: float = 512.0,
    interp: str = "trilinear",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stream a normal-offset CT slab directly from an S3/HTTP/local OME-Zarr v2 volume."""
    surface = TifXYZSurface.from_dir(tifxyz_dir)
    volume = ZarrV2Volume(zarr_store, level=level, max_cache_mb=max_cache_mb)
    slab = surface.extract_slab(
        volume,
        layers=layers,
        step=step,
        direction="reverse" if direction == "reverse" else "forward",
        interp=interp,
    )
    info = {
        "tifxyz_dir": str(tifxyz_dir),
        "zarr_store": str(zarr_store),
        "surface_shape": list(surface.shape),
        "valid_pixels": int(np.sum(surface.valid_mask)),
        "layers": int(layers),
        "step": float(step),
        "direction": direction,
        "zarr_stats": volume.stats(),
    }
    return slab, info
