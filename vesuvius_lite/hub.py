"""Zero-PyTorch pre-quantized INT8 ONNX model hub downloader & local cache.

Uses only Python stdlib (urllib.request, hashlib, json) - zero PyTorch and
zero huggingface_hub dependency required.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__

DEFAULT_HF_REPO = "archie-fox/vesuvius-lite-onnx"

ONNX_HUB_PRESETS: dict[str, dict[str, Any]] = {
    "argus-v3": {
        "filename": "argus-v3-int8.onnx",
        "sha256": "2e019f695d6ad08b5b0e0c8106bce5dc675edb91375a3606f93c4f888d0abadb",
        "upstream_repo": "ruiconte/argus-v3",
        "upstream_file": "argus-v3.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "reader-v3": {
        "filename": "reader-v3-int8.onnx",
        "sha256": "9acb11abba8e0e7f022fd9e21dad9fd96f5c1a9389e14f4f1f99ab8166527142",
        "upstream_repo": "domenicor046/reader-v3",
        "upstream_file": "reader-v3.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "reader-v4": {
        "filename": "reader-v4-int8.onnx",
        "sha256": "6115f45dee9c1242efe31b6716b3567b543864bcec5e6b3b68a24bf9dfa303d6",
        "upstream_repo": "domenicor046/reader-v4",
        "upstream_file": "reader-v4.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "scribble-pu": {
        "filename": "scribble-pu-int8.onnx",
        "sha256": "7cd7f62a39df7c96b848db7b7a03bf294a1cfd5bd2966490fe2516db7c13f151",
        "upstream_repo": "domenicor046/scribble-pu",
        "upstream_file": "reader-pu-bhand.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "ink-9um": {
        "filename": "ink-9um-int8.onnx",
        "sha256": "1037348509f05d3479b25668b535817577af106de2a9bb586551f183e8c2edc9",
        "upstream_repo": "scrollprize/ink_9um",
        "upstream_file": "step-075000.pth",
        "license": "MIT",
        "input_depth": 17,
    },
}

_PRESET_ALIASES = {
    "ink_9um": "ink-9um",
    "argus_v3": "argus-v3",
    "reader_v3": "reader-v3",
    "reader_v4": "reader-v4",
    "scribble_pu": "scribble-pu",
}


def canonical_preset_name(name: str) -> str | None:
    key = name.strip().lower()
    key = _PRESET_ALIASES.get(key, key)
    return key if key in ONNX_HUB_PRESETS else None


def default_cache_dir() -> Path:
    env = os.environ.get("VESUVIUS_LITE_CACHE")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "vesuvius-lite" / "onnx"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_atomic(url: str, dest: Path, *, timeout: float = 120.0) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": f"vesuvius-lite/{__version__}"})
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out_f:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
                    total += len(buf)
        shutil.move(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return total


def resolve_onnx_model(
    model_spec: str | Path,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    expected_sha256: str | None = None,
    timeout: float = 120.0,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a preset name or local .onnx path, downloading via urllib if needed."""
    p = Path(model_spec)
    if p.is_file():
        return p, {
            "name": p.stem,
            "source": "local_path",
            "path": str(p),
            "cached": True,
        }

    preset = canonical_preset_name(str(model_spec))
    if preset is None:
        valid = ", ".join(sorted(ONNX_HUB_PRESETS))
        raise FileNotFoundError(
            f"Model {model_spec!r} not found as a local file and is not a known preset ({valid})."
        )

    entry = ONNX_HUB_PRESETS[preset]
    filename = entry["filename"]

    if local_dir is not None:
        local_candidate = Path(local_dir) / filename
        if local_candidate.is_file():
            return local_candidate, {
                "name": preset,
                "source": "local_dir",
                "path": str(local_candidate),
                "cached": True,
                "upstream_repo": entry["upstream_repo"],
                "license": entry["license"],
            }

    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    repo_slug = hf_repo.replace("/", "__")
    cached_path = cdir / repo_slug / filename
    if expected_sha256 is None and base_url is None and hf_repo == DEFAULT_HF_REPO:
        expected_sha256 = entry.get("sha256")

    if cached_path.is_file():
        if expected_sha256 and sha256_file(cached_path) != expected_sha256:
            cached_path.unlink(missing_ok=True)
        else:
            return cached_path, {
                "name": preset,
                "source": "cache",
                "hf_repo": hf_repo,
                "path": str(cached_path),
                "cached": True,
                "upstream_repo": entry["upstream_repo"],
                "license": entry["license"],
            }

    root_url = (base_url or f"https://huggingface.co/{hf_repo}/resolve/main").rstrip("/")
    url = f"{root_url}/{filename}"
    nbytes = _download_atomic(url, cached_path, timeout=timeout)
    if expected_sha256:
        actual = sha256_file(cached_path)
        if actual != expected_sha256:
            cached_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA256 mismatch for {filename}: expected {expected_sha256}, got {actual}"
            )

    return cached_path, {
        "name": preset,
        "source": "download",
        "hf_repo": hf_repo,
        "url": url,
        "bytes_downloaded": nbytes,
        "path": str(cached_path),
        "cached": False,
        "upstream_repo": entry["upstream_repo"],
        "license": entry["license"],
    }
