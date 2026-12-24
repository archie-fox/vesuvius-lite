"""Zero-PyTorch pre-quantized INT8 ONNX model hub downloader & local cache.

Uses only Python stdlib (urllib.request, hashlib, json) - zero PyTorch and
zero huggingface_hub dependency required.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__

DEFAULT_HF_REPO = "archie-fox/vesuvius-lite-onnx"
PRECISION_ENV_VAR = "VESUVIUS_LITE_PRECISION"
VALID_PRECISIONS: tuple[str, ...] = ("auto", "fp32", "int8")

ONNX_HUB_PRESETS: dict[str, dict[str, Any]] = {
    "argus-v3": {
        "filename": "argus-v3-int8.onnx",
        "sha256": "2e019f695d6ad08b5b0e0c8106bce5dc675edb91375a3606f93c4f888d0abadb",
        "fp32_filename": "argus-v3-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "ruiconte/argus-v3",
        "upstream_file": "argus-v3.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "reader-v3": {
        "filename": "reader-v3-int8.onnx",
        "sha256": "9acb11abba8e0e7f022fd9e21dad9fd96f5c1a9389e14f4f1f99ab8166527142",
        "fp32_filename": "reader-v3-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "domenicor046/reader-v3",
        "upstream_file": "reader-v3.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "reader-v4": {
        "filename": "reader-v4-int8.onnx",
        "sha256": "6115f45dee9c1242efe31b6716b3567b543864bcec5e6b3b68a24bf9dfa303d6",
        "fp32_filename": "reader-v4-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "domenicor046/reader-v4",
        "upstream_file": "reader-v4.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "scribble-pu": {
        "filename": "scribble-pu-int8.onnx",
        "sha256": "7cd7f62a39df7c96b848db7b7a03bf294a1cfd5bd2966490fe2516db7c13f151",
        "fp32_filename": "scribble-pu-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "domenicor046/scribble-pu",
        "upstream_file": "reader-pu-bhand.pth",
        "license": "MIT",
        "input_depth": 17,
    },
    "ink-9um": {
        "filename": "ink-9um-int8.onnx",
        "sha256": "1037348509f05d3479b25668b535817577af106de2a9bb586551f183e8c2edc9",
        "fp32_filename": "ink-9um-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "scrollprize/ink_9um",
        "upstream_file": "step-075000.pth",
        "license": "MIT",
        "input_depth": 17,
        "recommended_tile_size": 256,
        "hub_hosted": True,
    },
    "rectina-m4": {
        "filename": "rectina-m4-int8.onnx",
        "sha256": "b08b655eec5628d54b1b6c173fc4b0bc98c202bf3a981449a5e693fe5464784e",
        "fp32_filename": "rectina-m4-fp32.onnx",
        "fp32_sha256": None,
        "fp32_hub_hosted": False,
        "upstream_repo": "evilaliv3/rectina",
        "upstream_file": "m4/ckpt_020000.pth",
        "upstream_commit": "0c38f5db42b8b25838eaf62d256a66b8e10a821c",
        "author": "Giovanni Pellerano",
        "license": "MIT",
        "input_depth": 17,
        "recommended_tile_size": 256,
        "recommended_norm": "robust_mad",
        "hub_hosted": True,
    },
    "rectina-m5": {
        "filename": "rectina-m5-int8.onnx",
        "sha256": "4787dbeb3d5491e6156fc03ac52be0bd6dce79ba5dfeaae8c43193cd1dbf1f63",
        "fp32_filename": "rectina-m5-fp32.onnx",
        "fp32_sha256": "461e03ded672a6e38945a75b2059f2da3498888a49d7f5d0fe9900d696c7895e",
        "fp32_hub_hosted": True,
        "upstream_repo": "evilaliv3/rectina",
        "upstream_file": "m5/ckpt_040000.pth",
        "upstream_commit": "237afe255f8bc31ba10c8e8b2f751cba47ba4b70",
        "upstream_sha256": "77043c4168b304352915e0b286b39d47541639273104b3e1ddcb64848610a3cf",
        "author": "Giovanni Pellerano",
        "license": "MIT",
        "input_depth": 17,
        "recommended_tile_size": 128,
        "recommended_norm": "robust_mad",
        "dynamic_spatial": True,
        "hub_hosted": True,
    },
    "rectina-m6": {
        "filename": "rectina-m6-int8.onnx",
        "sha256": "9e879675719c46a9aa586da9f0db269c300538311746eface3b5203d0d9cd2f6",
        "fp32_filename": "rectina-m6-fp32.onnx",
        "fp32_sha256": "b016c6dac7c41b4ef9c1bd16baa52e1d21b314c3e8c86f60d394731c443ead86",
        "fp32_hub_hosted": True,
        "upstream_repo": "evilaliv3/rectina",
        "upstream_file": "m6/ckpt_020000.pth",
        "upstream_commit": "237afe255f8bc31ba10c8e8b2f751cba47ba4b70",
        "upstream_sha256": "586d06892d9967f86d78ca45d57f648c519e1f26cc1139633032d21ff03839b7",
        "author": "Giovanni Pellerano",
        "license": "MIT",
        "input_depth": 17,
        "recommended_tile_size": 384,
        "recommended_norm": "robust_mad",
        "dynamic_spatial": True,
        "hub_hosted": True,
    },
}

_PRESET_ALIASES = {
    "ink_9um": "ink-9um",
    "argus_v3": "argus-v3",
    "reader_v3": "reader-v3",
    "reader_v4": "reader-v4",
    "scribble_pu": "scribble-pu",
    "rectina_m4": "rectina-m4",
    "rectina_m5": "rectina-m5",
    "rectina_m6": "rectina-m6",
    "m4": "rectina-m4",
    "m5": "rectina-m5",
    "m6": "rectina-m6",
}


def canonical_preset_name(name: str) -> str | None:
    key = name.strip().lower()
    key = _PRESET_ALIASES.get(key, key)
    return key if key in ONNX_HUB_PRESETS else None


def get_preset_spec(name: str) -> tuple[str, dict[str, Any]]:
    """Return `(canonical_name, preset_dict)` or raise `ValueError` for unknown presets."""
    canon = canonical_preset_name(name)
    if canon is None:
        valid = ", ".join(sorted(ONNX_HUB_PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return canon, dict(ONNX_HUB_PRESETS[canon])


def list_presets(*, hub_only: bool = False) -> list[str]:
    """Return sorted canonical preset names (optionally filtered to hub-hosted exports)."""
    return sorted(
        k for k, v in ONNX_HUB_PRESETS.items() if (not hub_only or v.get("hub_hosted", True))
    )


def download_upstream_checkpoint(
    preset_name: str,
    *,
    cache_dir: str | Path | None = None,
    base_url: str | None = None,
    timeout: float = 300.0,
) -> tuple[Path, dict[str, Any]]:
    """Download an upstream public MIT `.pth` checkpoint via stdlib urllib for local ONNX export."""
    canon, entry = get_preset_spec(preset_name)
    repo = str(entry["upstream_repo"])
    rel_file = str(entry["upstream_file"])
    rev = str(entry.get("upstream_commit", "main"))

    cdir = Path(cache_dir) if cache_dir is not None else (default_cache_dir().parent / "checkpoints")
    dest = cdir / repo.replace("/", "__") / rel_file
    if dest.is_file():
        return dest, {
            "preset": canon,
            "source": "cache",
            "upstream_repo": repo,
            "upstream_file": rel_file,
            "path": str(dest),
        }

    root_url = (base_url or f"https://huggingface.co/{repo}/resolve/{rev}").rstrip("/")
    url = f"{root_url}/{rel_file}"
    nbytes = _download_atomic(url, dest, timeout=timeout)
    return dest, {
        "preset": canon,
        "source": "download",
        "upstream_repo": repo,
        "upstream_file": rel_file,
        "url": url,
        "bytes_downloaded": nbytes,
        "path": str(dest),
    }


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


def _read_x86_cpu_flags() -> set[str]:
    """Read x86 CPU ISA feature flags using stdlib only (Linux /proc/cpuinfo or macOS sysctl)."""
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("flags"):
                    _, _, rhs = line.partition(":")
                    flags.update(tok.strip().lower() for tok in rhs.split() if tok.strip())
                    break
        except OSError:
            pass
    elif platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            flags.update(tok.strip().lower() for tok in out.split() if tok.strip())
        except Exception:
            pass
    return flags


def detect_cpu_precision_profile() -> dict[str, Any]:
    """Detect whether the host CPU favors INT8 (ARM64 / x86 VNNI) or FP32 (x86 AVX2 without VNNI)."""
    arch = platform.machine().strip().lower()
    if arch in ("arm64", "aarch64"):
        return {
            "arch": arch,
            "isa_family": "arm64",
            "has_avx2": False,
            "has_vnni": False,
            "has_fast_int8": True,
            "preferred_precision": "int8",
            "reason": "ARM64 NEON dot-product hardware favors DynConv INT8",
        }
    if arch in ("x86_64", "amd64", "x64", "i386", "i686"):
        flags = _read_x86_cpu_flags()
        has_avx2 = "avx2" in flags
        has_vnni = bool(
            flags.intersection({"avx512_vnni", "avx512vnni", "avx_vnni", "avxvnni", "amx_int8"})
        )
        if has_vnni:
            return {
                "arch": arch,
                "isa_family": "x86_vnni",
                "has_avx2": has_avx2,
                "has_vnni": True,
                "has_fast_int8": True,
                "preferred_precision": "int8",
                "reason": "x86 VNNI/AMX hardware favors DynConv INT8",
            }
        return {
            "arch": arch,
            "isa_family": "x86_avx2" if has_avx2 else "x86_no_vnni",
            "has_avx2": has_avx2,
            "has_vnni": False,
            "has_fast_int8": False,
            "preferred_precision": "fp32",
            "reason": "x86 without AVX-512/AVX-VNNI favors FP32 ONNX over INT8 ConvInteger",
        }
    return {
        "arch": arch or "unknown",
        "isa_family": "other",
        "has_avx2": False,
        "has_vnni": False,
        "has_fast_int8": True,
        "preferred_precision": "int8",
        "reason": "Defaulting to compact DynConv INT8",
    }


def resolve_precision(precision: str | None = None) -> tuple[str, dict[str, Any]]:
    """Resolve requested precision from arg -> VESUVIUS_LITE_PRECISION env -> 'auto'."""
    raw = precision
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        env_val = os.environ.get(PRECISION_ENV_VAR)
        raw = env_val if (env_val and env_val.strip()) else "auto"
    req = str(raw).strip().lower()
    if req not in VALID_PRECISIONS:
        valid = ", ".join(VALID_PRECISIONS)
        raise ValueError(f"Unsupported precision {precision!r}. Expected one of: {valid}")
    profile = detect_cpu_precision_profile()
    return req, profile


def _infer_local_file_precision(path: Path) -> str:
    stem = path.stem.lower()
    if "fp32" in stem:
        return "fp32"
    if "int8" in stem or "qdq" in stem or "dynconv" in stem:
        return "int8"
    return "custom"


def _resolve_preset_variant(
    preset: str,
    entry: dict[str, Any],
    *,
    variant: str,
    hf_repo: str,
    cache_dir: str | Path | None,
    local_dir: str | Path | None,
    base_url: str | None,
    expected_sha256: str | None,
    timeout: float,
) -> tuple[Path, dict[str, Any]]:
    """Resolve either the 'int8' or 'fp32' artifact for a canonical preset."""
    if variant == "fp32":
        filename = str(entry.get("fp32_filename") or f"{preset}-fp32.onnx")
        default_sha = entry.get("fp32_sha256")
        hub_hosted = bool(entry.get("fp32_hub_hosted", False))
    else:
        filename = str(entry["filename"])
        default_sha = entry.get("sha256")
        hub_hosted = bool(entry.get("hub_hosted", True))

    preset_extras: dict[str, Any] = {
        "upstream_repo": entry["upstream_repo"],
        "license": entry["license"],
    }
    for k in ("author", "recommended_tile_size", "recommended_norm", "dynamic_spatial"):
        if k in entry:
            preset_extras[k] = entry[k]

    if local_dir is not None:
        local_candidate = Path(local_dir) / filename
        if local_candidate.is_file():
            return local_candidate, {
                "name": preset,
                "source": "local_dir",
                "path": str(local_candidate),
                "cached": True,
                **preset_extras,
            }

    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    repo_slug = hf_repo.replace("/", "__")
    cached_path = cdir / repo_slug / filename
    sha_check = expected_sha256
    if sha_check is None and base_url is None and hf_repo == DEFAULT_HF_REPO:
        sha_check = default_sha

    if cached_path.is_file():
        if sha_check and sha256_file(cached_path) != sha_check:
            cached_path.unlink(missing_ok=True)
        else:
            return cached_path, {
                "name": preset,
                "source": "cache",
                "hf_repo": hf_repo,
                "path": str(cached_path),
                "cached": True,
                **preset_extras,
            }

    if not hub_hosted and base_url is None and hf_repo == DEFAULT_HF_REPO:
        if variant == "fp32":
            raise FileNotFoundError(
                f"FP32 ONNX for preset {preset!r} ({filename}) is not hosted on {DEFAULT_HF_REPO} "
                f"(hub hosts compact INT8 exports). Export locally in 1 command:\n"
                f"  vesuvius-lite export --preset {preset} --fetch-upstream --fp32-only --out-dir ./exports\n"
                f"Then pass `--local-dir ./exports --precision fp32` (or use `--precision int8`)."
            )
        raise FileNotFoundError(
            f"Preset {preset!r} is a local-export preset (upstream weights from "
            f"{entry['upstream_repo']}/{entry['upstream_file']} are not redistributed on {DEFAULT_HF_REPO} "
            f"without upstream sign-off). Export locally with:\n"
            f"  vesuvius-lite export --preset {preset} --checkpoint <path/to/{Path(entry['upstream_file']).name}> "
            f"--out-dir ./exports\n"
            f"Then pass `--local-dir ./exports` or the exported `.onnx` path directly."
        )

    root_url = (base_url or f"https://huggingface.co/{hf_repo}/resolve/main").rstrip("/")
    url = f"{root_url}/{filename}"
    nbytes = _download_atomic(url, cached_path, timeout=timeout)
    if sha_check:
        actual = sha256_file(cached_path)
        if actual != sha_check:
            cached_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA256 mismatch for {filename}: expected {sha_check}, got {actual}"
            )

    return cached_path, {
        "name": preset,
        "source": "download",
        "hf_repo": hf_repo,
        "url": url,
        "bytes_downloaded": nbytes,
        "path": str(cached_path),
        "cached": False,
        **preset_extras,
    }


def resolve_onnx_model(
    model_spec: str | Path,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    expected_sha256: str | None = None,
    precision: str | None = None,
    timeout: float = 120.0,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a preset name or local .onnx path, downloading via urllib if needed.

    precision:
      - 'auto' (default, or VESUVIUS_LITE_PRECISION env): selects 'int8' on ARM64 / x86 VNNI,
        and prefers 'fp32' on x86 AVX2 without VNNI when a local/cached/hosted FP32 ONNX is
        available (falling back cleanly to hub INT8 if FP32 is not staged locally).
      - 'int8': always resolve the DynConv INT8 ONNX model.
      - 'fp32': always resolve the FP32 ONNX model (local_dir, cache, or hosted mirror).
    """
    prec_req, cpu_profile = resolve_precision(precision)

    p = Path(model_spec)
    if p.is_file():
        return p, {
            "name": p.stem,
            "source": "local_path",
            "path": str(p),
            "cached": True,
            "precision_requested": prec_req,
            "precision_resolved": _infer_local_file_precision(p),
            "precision_fallback": False,
        }

    preset = canonical_preset_name(str(model_spec))
    if preset is None:
        valid = ", ".join(sorted(ONNX_HUB_PRESETS))
        raise FileNotFoundError(
            f"Model {model_spec!r} not found as a local file and is not a known preset ({valid})."
        )

    entry = ONNX_HUB_PRESETS[preset]
    target_prec = cpu_profile["preferred_precision"] if prec_req == "auto" else prec_req

    if target_prec == "fp32":
        try:
            path, meta = _resolve_preset_variant(
                preset,
                entry,
                variant="fp32",
                hf_repo=hf_repo,
                cache_dir=cache_dir,
                local_dir=local_dir,
                base_url=base_url,
                expected_sha256=expected_sha256,
                timeout=timeout,
            )
            meta["precision_requested"] = prec_req
            meta["precision_resolved"] = "fp32"
            meta["precision_fallback"] = False
            meta["cpu_isa"] = cpu_profile["isa_family"]
            return path, meta
        except (FileNotFoundError, urllib.error.HTTPError) as exc:
            if prec_req != "auto":
                raise
            if isinstance(exc, urllib.error.HTTPError) and exc.code != 404:
                raise
            # In auto mode on x86 AVX2 without local/hosted FP32, fall back cleanly to hub INT8
            path, meta = _resolve_preset_variant(
                preset,
                entry,
                variant="int8",
                hf_repo=hf_repo,
                cache_dir=cache_dir,
                local_dir=local_dir,
                base_url=base_url,
                expected_sha256=expected_sha256,
                timeout=timeout,
            )
            meta["precision_requested"] = prec_req
            meta["precision_resolved"] = "int8"
            meta["precision_fallback"] = True
            meta["cpu_isa"] = cpu_profile["isa_family"]
            meta["precision_note"] = (
                f"{cpu_profile['reason']}; using hub INT8 because {preset}-fp32.onnx is not staged locally "
                f"(export locally with: vesuvius-lite export --preset {preset} --fetch-upstream "
                f"--fp32-only --out-dir ./exports)"
            )
            return path, meta

    path, meta = _resolve_preset_variant(
        preset,
        entry,
        variant="int8",
        hf_repo=hf_repo,
        cache_dir=cache_dir,
        local_dir=local_dir,
        base_url=base_url,
        expected_sha256=expected_sha256,
        timeout=timeout,
    )
    meta["precision_requested"] = prec_req
    meta["precision_resolved"] = "int8"
    meta["precision_fallback"] = False
    meta["cpu_isa"] = cpu_profile["isa_family"]
    return path, meta
