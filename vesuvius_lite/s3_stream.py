"""Pure-Python S3/HTTP/local OME-Zarr v2 + .tifxyz surface streaming on CPU.

Zero PyTorch, zero s3fs, zero zarr dependency bloat:
  - Uses stdlib urllib.request for HTTP/HTTPS/S3 reads with exponential-backoff retries
  - Uses numcodecs for Zarr v2 chunk decompression (blosc, zstd, zlib, gzip, etc.)
  - Uses tifffile (with PIL fallback) for .tifxyz surface coordinate grids
  - Jump-masked, scale-aware normal estimation and optional 1-voxel upsampling
  - Bounded LRU chunk cache (< 512 MB RAM by default)
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__

RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
DEFAULT_HTTP_MAX_RETRIES: int = 3
DEFAULT_HTTP_BACKOFF_BASE: float = 0.5
DEFAULT_JUMP_FACTOR: float = 2.0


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


def _parse_meta_scale(meta: dict[str, Any]) -> tuple[float, float]:
    """Parse VC3D/HerculeX meta.json `scale` into `(scale_y, scale_x)`.

    VC3D stores `scale` as `[scale_x, scale_y]` where `scale < 1.0` means a coarse
    mesh with `1 / scale` voxels per grid pixel (e.g. `[0.05, 0.05]` -> 20 vx/px).
    """
    raw_scale = meta.get("scale")
    if isinstance(raw_scale, (list, tuple)) and len(raw_scale) >= 2:
        sx = float(raw_scale[0])
        sy = float(raw_scale[1])
    elif isinstance(raw_scale, (int, float)):
        sx = sy = float(raw_scale)
    else:
        return (1.0, 1.0)
    if not (np.isfinite(sx) and np.isfinite(sy) and sx > 0.0 and sy > 0.0):
        raise ValueError(f"Invalid meta.json scale: {raw_scale!r} (expected positive finite floats)")
    return (sy, sx)


def _compute_edge_steps_and_masks(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
    *,
    scale_yx: tuple[float, float] = (1.0, 1.0),
    max_jump_vx: float | None = None,
    jump_factor: float = DEFAULT_JUMP_FACTOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute valid 4-neighbor edge masks and wrap-jump cliff pixel mask.

    Returns `(h_ok, v_ok, jump_mask, median_step_vx, jump_threshold_vx)`.
    """
    h, w = x.shape
    sy, sx = scale_yx
    nom_step_y = 1.0 / max(sy, 1e-6)
    nom_step_x = 1.0 / max(sx, 1e-6)

    if w >= 2:
        h_both = valid_mask[:, :-1] & valid_mask[:, 1:]
        dh = np.sqrt(
            (x[:, 1:] - x[:, :-1]) ** 2
            + (y[:, 1:] - y[:, :-1]) ** 2
            + (z[:, 1:] - z[:, :-1]) ** 2
        )
        h_steps = dh[h_both & np.isfinite(dh) & (dh > 1e-6)]
    else:
        h_both = np.zeros((h, 0), dtype=bool)
        dh = np.zeros((h, 0), dtype=np.float32)
        h_steps = np.empty(0, dtype=np.float32)

    if h >= 2:
        v_both = valid_mask[:-1, :] & valid_mask[1:, :]
        dv = np.sqrt(
            (x[1:, :] - x[:-1, :]) ** 2
            + (y[1:, :] - y[:-1, :]) ** 2
            + (z[1:, :] - z[:-1, :]) ** 2
        )
        v_steps = dv[v_both & np.isfinite(dv) & (dv > 1e-6)]
    else:
        v_both = np.zeros((0, w), dtype=bool)
        dv = np.zeros((0, w), dtype=np.float32)
        v_steps = np.empty(0, dtype=np.float32)

    step_u = float(np.median(h_steps)) if h_steps.size > 0 else nom_step_x
    step_v = float(np.median(v_steps)) if v_steps.size > 0 else nom_step_y
    all_steps = np.concatenate([h_steps, v_steps]) if (h_steps.size + v_steps.size) > 0 else np.empty(0)
    median_step = float(np.median(all_steps)) if all_steps.size > 0 else 0.5 * (nom_step_x + nom_step_y)

    if max_jump_vx is not None:
        thr_u = thr_v = float(max_jump_vx)
        jump_threshold = float(max_jump_vx)
    else:
        jf = float(jump_factor)
        thr_u = jf * max(step_u, 1e-3)
        thr_v = jf * max(step_v, 1e-3)
        jump_threshold = jf * max(median_step, 1e-3)

    h_ok = h_both & np.isfinite(dh) & (dh <= thr_u)
    v_ok = v_both & np.isfinite(dv) & (dv <= thr_v)
    h_jump = h_both & (~h_ok)
    v_jump = v_both & (~v_ok)

    jump_mask = np.zeros((h, w), dtype=bool)
    if w >= 2:
        jump_mask[:, :-1] |= h_jump
        jump_mask[:, 1:] |= h_jump
    if h >= 2:
        jump_mask[:-1, :] |= v_jump
        jump_mask[1:, :] |= v_jump

    # Valid pixels without at least one valid non-jump u-neighbor and v-neighbor cannot form a clean tangent plane
    if h >= 2 and w >= 2:
        has_u = np.zeros((h, w), dtype=bool)
        has_u[:, :-1] |= h_ok
        has_u[:, 1:] |= h_ok
        has_v = np.zeros((h, w), dtype=bool)
        has_v[:-1, :] |= v_ok
        has_v[1:, :] |= v_ok
        jump_mask |= valid_mask & ~(has_u & has_v)

    return h_ok, v_ok, jump_mask, median_step, jump_threshold


def _compute_masked_normals(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    h_ok: np.ndarray,
    v_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit surface normals using strictly valid, jump-free one-sided/central differences."""
    h, w = x.shape
    if h < 2 or w < 2:
        return (
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
            np.ones((h, w), dtype=np.float32),
        )

    right_ok = np.zeros((h, w), dtype=bool)
    left_ok = np.zeros((h, w), dtype=bool)
    right_ok[:, :-1] = h_ok
    left_ok[:, 1:] = h_ok
    cnt_u = right_ok.astype(np.float32) + left_ok.astype(np.float32)

    down_ok = np.zeros((h, w), dtype=bool)
    up_ok = np.zeros((h, w), dtype=bool)
    down_ok[:-1, :] = v_ok
    up_ok[1:, :] = v_ok
    cnt_v = down_ok.astype(np.float32) + up_ok.astype(np.float32)

    def _derivs(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx_edge = np.where(h_ok, arr[:, 1:] - arr[:, :-1], 0.0).astype(np.float32)
        du_sum = np.zeros((h, w), dtype=np.float32)
        du_sum[:, :-1] += dx_edge
        du_sum[:, 1:] += dx_edge
        du = np.where(cnt_u > 0.0, du_sum / np.maximum(cnt_u, 1.0), 0.0)

        dy_edge = np.where(v_ok, arr[1:, :] - arr[:-1, :], 0.0).astype(np.float32)
        dv_sum = np.zeros((h, w), dtype=np.float32)
        dv_sum[:-1, :] += dy_edge
        dv_sum[1:, :] += dy_edge
        dv = np.where(cnt_v > 0.0, dv_sum / np.maximum(cnt_v, 1.0), 0.0)
        return du, dv

    du_x, dv_x = _derivs(x)
    du_y, dv_y = _derivs(y)
    du_z, dv_z = _derivs(z)

    nx = du_y * dv_z - du_z * dv_y
    ny = du_z * dv_x - du_x * dv_z
    nz = du_x * dv_y - du_y * dv_x

    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    good_n = (norm > 1e-8) & (cnt_u > 0.0) & (cnt_v > 0.0)
    denom = np.maximum(norm, 1e-8)
    nx_out = np.where(good_n, nx / denom, 0.0).astype(np.float32)
    ny_out = np.where(good_n, ny / denom, 0.0).astype(np.float32)
    nz_out = np.where(good_n, nz / denom, 1.0).astype(np.float32)
    return nx_out, ny_out, nz_out


def _catmull_rom_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    return w0, w1, w2, w3


def _upsample_surface_to_1vx(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
    h_ok: np.ndarray,
    v_ok: np.ndarray,
    *,
    scale_yx: tuple[float, float],
    interp: str = "bilinear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sentinel-safe, jump-safe bilinear/bicubic upsampling for coarse (scale < 1) .tifxyz sheets."""
    if interp not in ("bilinear", "bicubic"):
        raise ValueError(f"Unsupported upsample_interp: {interp!r} (expected 'bilinear' or 'bicubic')")

    h, w = x.shape
    sy, sx = scale_yx
    if (sy >= 1.0 - 1e-6 and sx >= 1.0 - 1e-6) or h < 2 or w < 2:
        return x, y, z, valid_mask

    out_h = max(1, int(round((h - 1) / sy)) + 1)
    out_w = max(1, int(round((w - 1) / sx)) + 1)

    v_coords = np.linspace(0.0, float(h - 1), out_h, dtype=np.float32)
    u_coords = np.linspace(0.0, float(w - 1), out_w, dtype=np.float32)

    r0 = np.floor(v_coords).astype(np.int64)
    c0 = np.floor(u_coords).astype(np.int64)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    fr = (v_coords - r0).astype(np.float32)
    fc = (u_coords - c0).astype(np.float32)

    r0g = r0[:, None]
    r1g = r1[:, None]
    c0g = c0[None, :]
    c1g = c1[None, :]
    frg = fr[:, None]
    fcg = fc[None, :]

    # A bilinear output pixel is valid only if every corner with positive weight is valid
    # and no crossed quad edge is a jump cliff.
    need_r1 = frg > 1e-6
    need_c1 = fcg > 1e-6
    v00 = valid_mask[r0g, c0g]
    v01 = np.where(need_c1, valid_mask[r0g, c1g], True)
    v10 = np.where(need_r1, valid_mask[r1g, c0g], True)
    v11 = np.where(need_r1 & need_c1, valid_mask[r1g, c1g], True)

    c0_edge = np.minimum(c0, max(0, w - 2))[None, :]
    r0_edge = np.minimum(r0, max(0, h - 2))[:, None]
    e_top = np.where(need_c1, h_ok[r0g, c0_edge], True)
    e_bot = np.where(need_r1 & need_c1, h_ok[r1g, c0_edge], True)
    e_left = np.where(need_r1, v_ok[r0_edge, c0g], True)
    e_right = np.where(need_r1 & need_c1, v_ok[r0_edge, c1g], True)

    out_valid = v00 & v01 & v10 & v11 & e_top & e_bot & e_left & e_right

    w00 = (1.0 - frg) * (1.0 - fcg)
    w01 = (1.0 - frg) * fcg
    w10 = frg * (1.0 - fcg)
    w11 = frg * fcg

    def _interp_bilinear(arr: np.ndarray) -> np.ndarray:
        res = (
            w00 * arr[r0g, c0g]
            + w01 * arr[r0g, c1g]
            + w10 * arr[r1g, c0g]
            + w11 * arr[r1g, c1g]
        ).astype(np.float32)
        return np.where(out_valid, res, 0.0).astype(np.float32)

    if interp == "bilinear" or h < 4 or w < 4:
        return _interp_bilinear(x), _interp_bilinear(y), _interp_bilinear(z), out_valid

    # Catmull-Rom 4x4 bicubic on strictly valid, jump-free 4x4 blocks with bilinear fallback elsewhere
    valid_4x4 = np.zeros((h - 3, w - 3), dtype=bool)
    for dr in range(4):
        for dc in range(4):
            patch = valid_mask[dr : h - 3 + dr, dc : w - 3 + dc]
            valid_4x4 = patch.copy() if (dr == 0 and dc == 0) else (valid_4x4 & patch)
    for dr in range(4):
        for dc in range(3):
            valid_4x4 &= h_ok[dr : h - 3 + dr, dc : w - 3 + dc]
    for dr in range(3):
        for dc in range(4):
            valid_4x4 &= v_ok[dr : h - 3 + dr, dc : w - 3 + dc]

    in_cubic_bounds = (r0g >= 1) & (r0g <= h - 3) & (c0g >= 1) & (c0g <= w - 3)
    rb = np.clip(r0g - 1, 0, h - 4)
    cb = np.clip(c0g - 1, 0, w - 4)
    use_cubic = out_valid & in_cubic_bounds & valid_4x4[rb, cb]

    wy = _catmull_rom_weights(frg)
    wx = _catmull_rom_weights(fcg)
    rr = [np.clip(r0g + k, 0, h - 1) for k in (-1, 0, 1, 2)]
    cc = [np.clip(c0g + k, 0, w - 1) for k in (-1, 0, 1, 2)]

    def _interp_bicubic(arr: np.ndarray) -> np.ndarray:
        bi = _interp_bilinear(arr)
        if not np.any(use_cubic):
            return bi
        acc = np.zeros((out_h, out_w), dtype=np.float32)
        for ky in range(4):
            row_acc = np.zeros((out_h, out_w), dtype=np.float32)
            for kx in range(4):
                row_acc += wx[kx] * arr[rr[ky], cc[kx]]
            acc += wy[ky] * row_acc
        return np.where(use_cubic, acc, bi).astype(np.float32)

    return _interp_bicubic(x), _interp_bicubic(y), _interp_bicubic(z), out_valid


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
        max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
        backoff_base: float = DEFAULT_HTTP_BACKOFF_BASE,
    ) -> None:
        self.remote = _is_remote_url(store)
        self.timeout = float(timeout)
        self.headers = dict(headers) if headers else {"User-Agent": f"vesuvius-lite/{__version__}"}
        self.max_cache_bytes = max(1, int(max_cache_mb * 1024 * 1024))
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = max(0.0, float(backoff_base))
        self.retries = 0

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

    def _retry_delay(self, attempt: int, retry_after_header: str | None = None) -> float:
        if self.backoff_base <= 0.0:
            return 0.0
        if retry_after_header is not None:
            try:
                val = float(retry_after_header)
                if np.isfinite(val) and val >= 0.0:
                    return min(val, 10.0)
            except ValueError:
                pass
        # Exponential backoff: e.g. 0.5s, 1.5s, 3.5s for backoff_base=0.5
        return float(self.backoff_base * ((1 << (attempt + 1)) - 1))

    def _try_fetch_bytes(self, url: str) -> bytes | None:
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, headers=self.headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    return None
                if exc.code in RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    self.retries += 1
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = self._retry_delay(attempt, retry_after)
                    if delay > 0.0:
                        time.sleep(delay)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < self.max_retries:
                    self.retries += 1
                    delay = self._retry_delay(attempt)
                    if delay > 0.0:
                        time.sleep(delay)
                    continue
                raise
        return None  # pragma: no cover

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
            self.peak_cache_bytes = max(self.peak_cache_bytes, self._cache_bytes)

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
            "retries": self.retries,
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


class ZarrV3Volume:
    """Optional Zarr v3 / `vc-delta3d` reader (`vesuvius-lite[vcd3d]`, Python >= 3.12, zero PyTorch).

    Provides the same `sample_points` / `stats` interface as `ZarrV2Volume` so `extract_tifxyz_slab`
    transparently reads sharded Zarr v3 (`vctomo` `.vcd3d.zarr`) volumes when `zarr>=3` + `vc_delta3d`
    are installed.
    """

    def __init__(
        self,
        store: str | Path,
        *,
        level: str = "0",
        max_cache_mb: float = 512.0,
    ) -> None:
        try:
            import vc_delta3d  # type: ignore[import-not-found]  # noqa: F401
            import zarr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Zarr v3 / vc-delta3d support requires Python >= 3.12 and the optional [vcd3d] extra: "
                "install with `uv pip install 'vesuvius-lite[vcd3d]'`."
            ) from exc

        self.remote = _is_remote_url(store)
        self.max_cache_bytes = max(1, int(max_cache_mb * 1024 * 1024))
        src = _normalize_remote_url(str(store)) if self.remote else str(store)
        root = zarr.open(src, mode="r")
        arr = root[str(level)] if hasattr(root, "keys") and str(level) in root else root
        self._arr = arr
        self.shape = tuple(int(s) for s in arr.shape[:3])
        self.chunks = tuple(int(c) for c in getattr(arr, "chunks", (64, 64, 64))[:3])
        self.dtype = np.dtype(arr.dtype)
        self.chunks_fetched = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.retries = 0
        self.bytes_downloaded = 0
        self.peak_cache_bytes = 0

    def stats(self) -> dict[str, Any]:
        return {
            "zarr_format": 3,
            "shape": list(self.shape),
            "chunks": list(self.chunks),
            "dtype": str(self.dtype),
            "remote": self.remote,
            "chunks_fetched": self.chunks_fetched,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "retries": self.retries,
            "bytes_downloaded": self.bytes_downloaded,
            "peak_cache_mb": round(self.peak_cache_bytes / (1024 * 1024), 3),
            "max_cache_mb": round(self.max_cache_bytes / (1024 * 1024), 3),
        }

    def sample_points(
        self,
        z_coords: np.ndarray,
        y_coords: np.ndarray,
        x_coords: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
        interp: str = "trilinear",
    ) -> np.ndarray:
        out = np.zeros(z_coords.shape, dtype=np.float32)
        m = np.ones(z_coords.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        m = m & np.isfinite(z_coords) & np.isfinite(y_coords) & np.isfinite(x_coords)
        if not np.any(m):
            return out
        d, h, w = self.shape
        zf = np.clip(z_coords[m].astype(np.float32), 0.0, float(d - 1))
        yf = np.clip(y_coords[m].astype(np.float32), 0.0, float(h - 1))
        xf = np.clip(x_coords[m].astype(np.float32), 0.0, float(w - 1))
        z0, z1 = max(0, int(np.floor(zf.min()))), min(d, int(np.ceil(zf.max())) + 1)
        y0, y1 = max(0, int(np.floor(yf.min()))), min(h, int(np.ceil(yf.max())) + 1)
        x0, x1 = max(0, int(np.floor(xf.min()))), min(w, int(np.ceil(xf.max())) + 1)
        sub = np.asarray(self._arr[z0:z1, y0:y1, x0:x1], dtype=np.float32)
        self.chunks_fetched += 1
        self.peak_cache_bytes = max(self.peak_cache_bytes, int(sub.nbytes))
        lz, ly, lx = zf - z0, yf - y0, xf - x0
        if interp == "nearest":
            zi = np.clip(np.rint(lz).astype(np.int32), 0, sub.shape[0] - 1)
            yi = np.clip(np.rint(ly).astype(np.int32), 0, sub.shape[1] - 1)
            xi = np.clip(np.rint(lx).astype(np.int32), 0, sub.shape[2] - 1)
            out[m] = sub[zi, yi, xi]
            return out
        zi0 = np.clip(np.floor(lz).astype(np.int32), 0, sub.shape[0] - 1)
        yi0 = np.clip(np.floor(ly).astype(np.int32), 0, sub.shape[1] - 1)
        xi0 = np.clip(np.floor(lx).astype(np.int32), 0, sub.shape[2] - 1)
        zi1 = np.minimum(zi0 + 1, sub.shape[0] - 1)
        yi1 = np.minimum(yi0 + 1, sub.shape[1] - 1)
        xi1 = np.minimum(xi0 + 1, sub.shape[2] - 1)
        dz, dy, dx = lz - zi0, ly - yi0, lx - xi0
        c00 = sub[zi0, yi0, xi0] * (1.0 - dx) + sub[zi0, yi0, xi1] * dx
        c01 = sub[zi0, yi1, xi0] * (1.0 - dx) + sub[zi0, yi1, xi1] * dx
        c10 = sub[zi1, yi0, xi0] * (1.0 - dx) + sub[zi1, yi0, xi1] * dx
        c11 = sub[zi1, yi1, xi0] * (1.0 - dx) + sub[zi1, yi1, xi1] * dx
        c0 = c00 * (1.0 - dy) + c01 * dy
        c1 = c10 * (1.0 - dy) + c11 * dy
        out[m] = c0 * (1.0 - dz) + c1 * dz
        return out


def _is_zarr_v3_store(store: str | Path, level: str = "0") -> bool:
    if _is_remote_url(store):
        s_low = str(store).lower()
        return ".vcd3d.zarr" in s_low or s_low.endswith(".zarr3")
    p = Path(store)
    if (p / ".zarray").is_file() or (p / level / ".zarray").is_file():
        return False
    return (p / "zarr.json").is_file() or (p / level / "zarr.json").is_file()


def open_zarr_volume(
    store: str | Path,
    *,
    level: str = "0",
    max_cache_mb: float = 512.0,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    backoff_base: float = DEFAULT_HTTP_BACKOFF_BASE,
) -> ZarrV2Volume | ZarrV3Volume:
    """Open either a Zarr v2 (`ZarrV2Volume`) or Zarr v3 / `vc-delta3d` (`ZarrV3Volume`) store."""
    if _is_zarr_v3_store(store, level=level):
        return ZarrV3Volume(store, level=level, max_cache_mb=max_cache_mb)
    return ZarrV2Volume(
        store,
        level=level,
        max_cache_mb=max_cache_mb,
        timeout=timeout,
        headers=headers,
        max_retries=max_retries,
        backoff_base=backoff_base,
    )


@dataclass
class TifXYZSurface:
    """Loaded .tifxyz surface coordinate grid with jump-masked unit surface normals."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid_mask: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    nz: np.ndarray
    meta: dict[str, Any]
    jump_mask: np.ndarray | None = None
    scale_yx: tuple[float, float] = (1.0, 1.0)
    source_scale_yx: tuple[float, float] = (1.0, 1.0)
    median_step_vx: float = 1.0
    jump_threshold_vx: float = 2.0
    upsampled_to_1vx: bool = False
    mask_jumps: bool = True

    def __post_init__(self) -> None:
        if self.jump_mask is None:
            self.jump_mask = np.zeros_like(self.valid_mask, dtype=bool)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.x.shape[0]), int(self.x.shape[1]))

    @property
    def active_mask(self) -> np.ndarray:
        """Boolean mask of valid surface pixels excluding masked jump cliffs."""
        assert self.jump_mask is not None
        return (self.valid_mask & ~self.jump_mask) if self.mask_jumps else self.valid_mask

    @classmethod
    def from_dir(
        cls,
        tifxyz_dir: str | Path,
        *,
        mask_jumps: bool = True,
        max_jump_vx: float | None = None,
        jump_factor: float = DEFAULT_JUMP_FACTOR,
        upsample_to_1vx: bool = False,
        upsample_interp: str = "bilinear",
    ) -> TifXYZSurface:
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
        source_scale_yx = _parse_meta_scale(meta)
        scale_yx = source_scale_yx

        # Mask NaN/inf, (0,0,0), and <= 0 sentinel nodes
        valid_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(z)
            & (x > 0.0)
            & (y > 0.0)
            & (z > 0.0)
        )
        mask_tif = root / "mask.tif"
        if mask_tif.is_file():
            valid_mask = valid_mask & (_read_tif_2d(mask_tif) > 0)

        h_ok, v_ok, jump_mask, median_step, jump_threshold = _compute_edge_steps_and_masks(
            x,
            y,
            z,
            valid_mask,
            scale_yx=scale_yx,
            max_jump_vx=max_jump_vx,
            jump_factor=jump_factor,
        )

        did_upsample = False
        if upsample_to_1vx and (scale_yx[0] < 1.0 - 1e-6 or scale_yx[1] < 1.0 - 1e-6):
            x, y, z, valid_mask = _upsample_surface_to_1vx(
                x,
                y,
                z,
                valid_mask,
                h_ok,
                v_ok,
                scale_yx=scale_yx,
                interp=upsample_interp,
            )
            scale_yx = (1.0, 1.0)
            did_upsample = True
            h_ok, v_ok, jump_mask, median_step, jump_threshold = _compute_edge_steps_and_masks(
                x,
                y,
                z,
                valid_mask,
                scale_yx=scale_yx,
                max_jump_vx=max_jump_vx,
                jump_factor=jump_factor,
            )

        if mask_jumps:
            nx, ny, nz = _compute_masked_normals(x, y, z, h_ok, v_ok)
        else:
            # Legacy unmasked finite differences across valid edges only
            h_valid = valid_mask[:, :-1] & valid_mask[:, 1:] if x.shape[1] >= 2 else np.zeros((x.shape[0], 0), dtype=bool)
            v_valid = valid_mask[:-1, :] & valid_mask[1:, :] if x.shape[0] >= 2 else np.zeros((0, x.shape[1]), dtype=bool)
            nx, ny, nz = _compute_masked_normals(x, y, z, h_valid, v_valid)

        return cls(
            x=x,
            y=y,
            z=z,
            valid_mask=valid_mask,
            nx=nx,
            ny=ny,
            nz=nz,
            meta=meta,
            jump_mask=jump_mask,
            scale_yx=scale_yx,
            source_scale_yx=source_scale_yx,
            median_step_vx=median_step,
            jump_threshold_vx=jump_threshold,
            upsampled_to_1vx=did_upsample,
            mask_jumps=bool(mask_jumps),
        )

    def extract_slab(
        self,
        volume: ZarrV2Volume,
        *,
        layers: int = 17,
        step: float = 1.0,
        direction: str = "forward",
        interp: str = "trilinear",
        mask_jumps: bool | None = None,
    ) -> np.ndarray:
        """Extract an (layers, H, W) normal-offset CT slab from the Zarr volume."""
        if layers <= 0:
            raise ValueError(f"layers must be positive, got {layers}")
        if direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")

        use_jump_mask = self.mask_jumps if mask_jumps is None else bool(mask_jumps)
        assert self.jump_mask is not None
        sample_mask = (self.valid_mask & ~self.jump_mask) if use_jump_mask else self.valid_mask

        offsets = (np.arange(layers, dtype=np.float32) - (layers - 1) / 2.0) * float(step)
        if direction == "reverse":
            offsets = offsets[::-1]

        h, w = self.shape
        slab = np.empty((layers, h, w), dtype=np.float32)
        for i, off in enumerate(offsets):
            xi = self.x + off * self.nx
            yi = self.y + off * self.ny
            zi = self.z + off * self.nz
            slab[i] = volume.sample_points(zi, yi, xi, valid_mask=sample_mask, interp=interp)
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
    mask_jumps: bool = True,
    max_jump_vx: float | None = None,
    upsample_to_1vx: bool = False,
    upsample_interp: str = "bilinear",
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    backoff_base: float = DEFAULT_HTTP_BACKOFF_BASE,
    return_masks: bool = False,
) -> tuple[np.ndarray, dict[str, Any]] | tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Stream a normal-offset CT slab directly from an S3/HTTP/local OME-Zarr v2 volume."""
    surface = TifXYZSurface.from_dir(
        tifxyz_dir,
        mask_jumps=mask_jumps,
        max_jump_vx=max_jump_vx,
        upsample_to_1vx=upsample_to_1vx,
        upsample_interp=upsample_interp,
    )
    volume = open_zarr_volume(
        zarr_store,
        level=level,
        max_cache_mb=max_cache_mb,
        max_retries=max_retries,
        backoff_base=backoff_base,
    )
    slab = surface.extract_slab(
        volume,
        layers=layers,
        step=step,
        direction="reverse" if direction == "reverse" else "forward",
        interp=interp,
        mask_jumps=mask_jumps,
    )
    assert surface.jump_mask is not None
    valid_px = int(np.sum(surface.valid_mask))
    jump_px = int(np.sum(surface.jump_mask))
    info = {
        "tifxyz_dir": str(tifxyz_dir),
        "zarr_store": str(zarr_store),
        "surface_shape": list(surface.shape),
        "valid_pixels": valid_px,
        "jump_pixels": jump_px,
        "jump_fraction": round(float(jump_px / max(valid_px, 1)), 6),
        "median_step_vx": round(float(surface.median_step_vx), 4),
        "jump_threshold_vx": round(float(surface.jump_threshold_vx), 4),
        "scale_yx": [round(float(surface.scale_yx[0]), 6), round(float(surface.scale_yx[1]), 6)],
        "source_scale_yx": [
            round(float(surface.source_scale_yx[0]), 6),
            round(float(surface.source_scale_yx[1]), 6),
        ],
        "upsampled_to_1vx": bool(surface.upsampled_to_1vx),
        "mask_jumps": bool(mask_jumps),
        "layers": int(layers),
        "step": float(step),
        "direction": direction,
        "zarr_stats": volume.stats(),
    }
    if return_masks:
        return slab, info, surface.active_mask
    return slab, info
