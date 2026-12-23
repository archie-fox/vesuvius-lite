"""Public 3D/2D Ground-Truth Quality & Vesuvius GP2027 Reserved-Scroll Firewall Auditor.

Zero-PyTorch, strictly read-only on ground-truth labels:
  1. Reserved-Scroll Firewall (`0/13` check): scans datasets, folders, and JSON/CSV
     training manifests against the official Vesuvius 2027 Grand Prize 13-scroll
     top-1/3 z-range exclusion list (https://scrollprize.org/prizes).
  2. Disagreement Triage Report (JSON + Top-K diagnostic strip PNG): separates
     high-confidence model-vs-GT disagreements into:
       - likely_missing_gt_stroke  (high chiral lift + single-layer localization + intact CT)
       - true_model_fp             (symmetric crack/fiber, +/-8vx off-sheet bleed, or air-void edge)
       - likely_noisy_gt           (GT=1 over air void or isolated stray label with near-zero signal)
       - boundary_halo_or_ambiguous / true_model_fn_or_subtle_ink
"""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.stats import rankdata

from . import __version__
from .audit import _colorize, load_array, to_prob_and_u8
from .ensemble import _render_ct_slice_rgb
from .hub import DEFAULT_HF_REPO
from .onnx_runner import ONNXInkRunner, fit_stack_depth, load_stack_array
from .verify import (
    _fit_panel,
    _load_font,
    _run_ensemble_on_slabs,
    _wrap_text,
    extract_depth_offset_slab,
)


@dataclass(frozen=True)
class ReservedScrollSpec:
    """Official Vesuvius 2027 Grand Prize reserved-scroll entry (scrollprize.org/prizes)."""

    scroll_id: str
    volume_id: str
    nominal_voxel_um: float
    alternate_volume_ids: tuple[str, ...] = ()

    @property
    def all_volume_ids(self) -> tuple[str, ...]:
        return (self.volume_id, *self.alternate_volume_ids)

    def reserved_z_start(self, z_extent: int) -> int:
        if z_extent <= 0:
            raise ValueError(f"z_extent must be positive for {self.scroll_id}, got {z_extent}")
        return (2 * int(z_extent)) // 3


# Official 13 Vesuvius 2027 Grand Prize eligible 8-9 um scroll volumes (scrollprize.org/prizes).
# Top 1/3 of each volume's z-range (plus any alternate scan covering the same physical region)
# is reserved for evaluation and forbidden for training/fine-tuning/pseudo-labeling.
_GP2027_CATALOG_ROWS: tuple[tuple[int, str, float, tuple[str, ...]], ...] = (
    (125, "20250821151825", 9.362, ("20261202110721",)),
    (191, "20250821151635", 9.362, ()),
    (211, "20250821151803", 9.362, ()),
    (257, "20250821151750", 9.362, ()),
    (268, "20251110183117", 8.640, ()),
    (358, "20250821151737", 9.362, ()),
    (800, "20250521135224", 8.640, ()),
    (813, "20250821151723", 9.362, ()),
    (826, "20250821151701", 9.362, ()),
    (1203, "20250820131727", 9.362, ("20260319130212",)),
    (1218, "20250521120456", 8.640, ()),
    (1447, "20250521151220", 8.640, ()),
    (1545, "20250821151648", 9.362, ()),
)

GP2027_RESERVED_SCROLLS: dict[str, ReservedScrollSpec] = {
    f"PHerc{num:04d}": ReservedScrollSpec(
        scroll_id=f"PHerc{num:04d}",
        volume_id=vid,
        nominal_voxel_um=um,
        alternate_volume_ids=alts,
    )
    for num, vid, um, alts in _GP2027_CATALOG_ROWS
}

RESERVED_VOLUME_ID_TO_SCROLL: dict[str, str] = {
    vid: sid
    for sid, spec in GP2027_RESERVED_SCROLLS.items()
    for vid in spec.all_volume_ids
}

_SCROLL_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:pherc|scroll)[._\-\s]*0*(\d{3,4})([a-z]?)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)


def normalize_scroll_id(name: str) -> str:
    """Canonicalize scroll names like 'pherc0125', 'PHerc-125', 'PHerc. 125', '125'."""
    raw = str(name).strip()
    cleaned = re.sub(r"[\s._-]+", "", raw).lower()
    if cleaned.startswith("phercparis"):
        return "PHercParis" + cleaned.removeprefix("phercparis")
    if cleaned.startswith("phercman"):
        return "PHercMAN" + cleaned.removeprefix("phercman").upper()
    m_pherc = re.match(r"^(?:pherc|scroll)(\d+)([a-z0-9]*)$", cleaned)
    if m_pherc:
        digits, suffix = m_pherc.group(1), m_pherc.group(2).upper()
        return f"PHerc{int(digits):04d}{suffix}"
    m_bare = re.match(r"^(\d{1,4})([a-z]*)$", cleaned)
    if m_bare:
        digits, suffix = m_bare.group(1), m_bare.group(2).upper()
        return f"PHerc{int(digits):04d}{suffix}"
    return raw


def resolve_reserved_scroll_id(scroll_id: str = "", volume_id: str = "") -> str | None:
    """Resolve a scroll ID or volume ID (primary or alternate scan) to a GP2027 reserved scroll."""
    if scroll_id:
        canonical = normalize_scroll_id(scroll_id)
        if canonical in GP2027_RESERVED_SCROLLS:
            return canonical
        m_base = re.match(r"^(PHerc\d{4})[A-Z]+$", canonical)
        if m_base and m_base.group(1) in GP2027_RESERVED_SCROLLS:
            return m_base.group(1)
    vid_str = str(volume_id or "").strip()
    if vid_str:
        for reserved_vid, sid in RESERVED_VOLUME_ID_TO_SCROLL.items():
            if reserved_vid in vid_str:
                return sid
    return None


def _find_reserved_refs_in_text(text: str) -> list[tuple[str, str]]:
    """Find reserved scroll or volume references inside a path/text string."""
    hits: dict[str, str] = {}
    for m in _SCROLL_TOKEN_RE.finditer(text):
        num = int(m.group(1))
        suffix = m.group(2).upper()
        sid = resolve_reserved_scroll_id(f"PHerc{num:04d}{suffix}")
        if sid is not None and sid not in hits:
            hits[sid] = f"scroll_token:{m.group(0).strip()}"
    for reserved_vid, sid in RESERVED_VOLUME_ID_TO_SCROLL.items():
        if reserved_vid in text and sid not in hits:
            hits[sid] = f"volume_id:{reserved_vid}"
    return list(hits.items())


def _is_int(v: Any) -> bool:
    return isinstance(v, Integral) and not isinstance(v, bool)


def _check_region_record(
    rec: dict[str, Any],
    *,
    source_label: str,
    safety_margin_voxels: int,
) -> list[dict[str, Any]]:
    """Validate a manifest region dict against the GP2027 top-1/3 reserved-scroll rule."""
    sid_raw = str(rec.get("scroll_id") or rec.get("scroll") or "")
    vid_raw = str(rec.get("volume_id") or rec.get("volume") or "")
    extra_text = " ".join(
        str(rec.get(k, ""))
        for k in ("source", "segment", "path", "url", "zarr", "tifxyz", "notes")
        if rec.get(k)
    )

    canonical = resolve_reserved_scroll_id(sid_raw, vid_raw)
    matched_by = "scroll_or_volume_field"
    if canonical is None and extra_text:
        refs = _find_reserved_refs_in_text(extra_text)
        if refs:
            canonical, matched_by = refs[0]

    if canonical is None:
        return []

    spec = GP2027_RESERVED_SCROLLS[canonical]
    z_min = rec.get("z_min")
    z_max = rec.get("z_max")
    z_extent = rec.get("z_extent")

    if _is_int(z_min) and _is_int(z_max) and _is_int(z_extent) and int(z_extent) > 0:
        z0, z1, ze = int(z_min), int(z_max), int(z_extent)
        if z0 < 0 or z1 <= z0 or z1 > ze:
            return [
                {
                    "source": source_label,
                    "scroll_id": canonical,
                    "volume_id": vid_raw or spec.volume_id,
                    "severity": "CRITICAL",
                    "code": "INVALID_Z_BOUNDS",
                    "matched_by": matched_by,
                    "detail": f"Invalid z-bounds z=[{z0}, {z1}) for z_extent={ze} on reserved scroll {canonical}.",
                }
            ]
        res_start = spec.reserved_z_start(ze)
        safe_limit = max(0, res_start - int(safety_margin_voxels))
        if z1 > safe_limit:
            return [
                {
                    "source": source_label,
                    "scroll_id": canonical,
                    "volume_id": vid_raw or spec.volume_id,
                    "severity": "CRITICAL",
                    "code": "RESERVED_TOP_THIRD_OVERLAP",
                    "matched_by": matched_by,
                    "z_min": z0,
                    "z_max": z1,
                    "z_extent": ze,
                    "reserved_z_start": res_start,
                    "safe_z_limit": safe_limit,
                    "detail": (
                        f"Reserved top-1/3 overlap on {canonical}: z_max={z1} exceeds safe limit "
                        f"z <= {safe_limit} (reserved starts at z={res_start} with {safety_margin_voxels}vx margin)."
                    ),
                }
            ]
        return []

    return [
        {
            "source": source_label,
            "scroll_id": canonical,
            "volume_id": vid_raw or spec.volume_id,
            "severity": "CRITICAL",
            "code": "UNBOUNDED_RESERVED_SCROLL",
            "matched_by": matched_by,
            "detail": (
                f"Reserved GP2027 scroll {canonical} referenced without explicit verified z-bounds "
                f"(require z_min, z_max, z_extent with z_max <= floor(2*z_extent/3) - {safety_margin_voxels})."
            ),
        }
    ]


def _scan_json_file(
    path: Path, *, safety_margin_voxels: int
) -> tuple[int, list[dict[str, Any]]]:
    """Audit a JSON manifest or metadata file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    violations: list[dict[str, Any]] = []
    checked = 0

    if isinstance(raw, dict) and isinstance(raw.get("training_regions"), list):
        margin = int(raw.get("safety_margin_voxels", safety_margin_voxels))
        eff_margin = max(margin, int(safety_margin_voxels))
        for idx, item in enumerate(raw["training_regions"]):
            if isinstance(item, dict):
                checked += 1
                violations.extend(
                    _check_region_record(
                        item,
                        source_label=f"{path}#training_regions[{idx}]",
                        safety_margin_voxels=eff_margin,
                    )
                )
        return max(checked, 1), violations

    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            checked += 1
            if isinstance(item, dict):
                violations.extend(
                    _check_region_record(
                        item,
                        source_label=f"{path}#[{idx}]",
                        safety_margin_voxels=safety_margin_voxels,
                    )
                )
            elif isinstance(item, str):
                for sid, match_by in _find_reserved_refs_in_text(item):
                    violations.append(
                        {
                            "source": f"{path}#[{idx}]",
                            "scroll_id": sid,
                            "severity": "CRITICAL",
                            "code": "UNBOUNDED_RESERVED_SCROLL",
                            "matched_by": match_by,
                            "detail": f"Reserved GP2027 scroll {sid} found in {path} entry #{idx}.",
                        }
                    )
        return max(checked, 1), violations

    if isinstance(raw, dict):
        checked = 1
        violations.extend(
            _check_region_record(
                raw, source_label=str(path), safety_margin_voxels=safety_margin_voxels
            )
        )
        # Also catch nested scroll/volume references if top-level had none
        if not violations:
            blob = json.dumps(raw)
            for sid, match_by in _find_reserved_refs_in_text(blob):
                # Ignore official documentation/exclusion metadata fields
                if "reserved_scrolls_checked" in raw and sid in raw.get("reserved_scrolls_checked", []):
                    continue
                violations.append(
                    {
                        "source": str(path),
                        "scroll_id": sid,
                        "severity": "CRITICAL",
                        "code": "UNBOUNDED_RESERVED_SCROLL",
                        "matched_by": match_by,
                        "detail": f"Reserved GP2027 scroll {sid} found in JSON metadata {path}.",
                    }
                )
        return checked, violations

    return 1, violations


def audit_reserved_scroll_firewall(
    targets: Sequence[str | Path],
    *,
    safety_margin_voxels: int = 128,
    max_files: int = 20000,
) -> dict[str, Any]:
    """Audit manifests, files, or dataset directories against the 13 GP2027 reserved scrolls."""
    if not _is_int(safety_margin_voxels) or int(safety_margin_voxels) < 0:
        raise ValueError("safety_margin_voxels must be a nonnegative integer")

    violations: list[dict[str, Any]] = []
    checked_items = 0
    scanned_targets: list[str] = []

    for t in targets:
        p = Path(t)
        if not p.exists():
            raise FileNotFoundError(f"Firewall target not found: {p}")
        scanned_targets.append(str(p))

        if p.is_file():
            suf = p.suffix.lower()
            if suf == ".json":
                n_chk, v = _scan_json_file(p, safety_margin_voxels=int(safety_margin_voxels))
                checked_items += n_chk
                violations.extend(v)
            elif suf in (".csv", ".tsv"):
                delim = "\t" if suf == ".tsv" else ","
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    reader = csv.DictReader(f, delimiter=delim)
                    for idx, row in enumerate(reader):
                        checked_items += 1
                        row_clean: dict[str, Any] = dict(row)
                        for zk in ("z_min", "z_max", "z_extent"):
                            if zk in row_clean and str(row_clean[zk]).strip().lstrip("-").isdigit():
                                row_clean[zk] = int(str(row_clean[zk]).strip())
                        violations.extend(
                            _check_region_record(
                                row_clean,
                                source_label=f"{p}#row{idx + 2}",
                                safety_margin_voxels=int(safety_margin_voxels),
                            )
                        )
            elif suf in (".txt", ".list"):
                for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    checked_items += 1
                    for sid, match_by in _find_reserved_refs_in_text(s):
                        violations.append(
                            {
                                "source": f"{p}#line{idx + 1}",
                                "scroll_id": sid,
                                "severity": "CRITICAL",
                                "code": "UNBOUNDED_RESERVED_SCROLL",
                                "matched_by": match_by,
                                "detail": f"Reserved GP2027 scroll {sid} found in {p} line {idx + 1}.",
                            }
                        )
            else:
                checked_items += 1
                for sid, match_by in _find_reserved_refs_in_text(p.name):
                    violations.append(
                        {
                            "source": str(p),
                            "scroll_id": sid,
                            "severity": "CRITICAL",
                            "code": "UNBOUNDED_RESERVED_SCROLL",
                            "matched_by": match_by,
                            "detail": f"Reserved GP2027 scroll {sid} matched filename {p.name} without z-bounds.",
                        }
                    )
        else:
            # Directory scan: inspect relative paths + JSON/CSV manifests inside
            file_count = 0
            for item in sorted(p.rglob("*")):
                if file_count >= max_files:
                    break
                rel = str(item.relative_to(p))
                if item.is_file():
                    file_count += 1
                    checked_items += 1
                    suf = item.suffix.lower()
                    if suf == ".json" and item.stat().st_size <= 5 * 1024 * 1024:
                        try:
                            n_chk, v = _scan_json_file(
                                item, safety_margin_voxels=int(safety_margin_voxels)
                            )
                            checked_items += max(0, n_chk - 1)
                            violations.extend(v)
                            if v:
                                continue
                        except (json.JSONDecodeError, OSError):
                            pass
                    for sid, match_by in _find_reserved_refs_in_text(rel):
                        violations.append(
                            {
                                "source": str(item),
                                "scroll_id": sid,
                                "severity": "CRITICAL",
                                "code": "UNBOUNDED_RESERVED_SCROLL",
                                "matched_by": match_by,
                                "detail": f"Reserved GP2027 scroll {sid} matched dataset path '{rel}' without z-bounds.",
                            }
                        )

    triggered = sorted({v["scroll_id"] for v in violations})
    total_reserved = len(GP2027_RESERVED_SCROLLS)
    return {
        "passed": len(violations) == 0,
        "firewall_score": f"{len(triggered)}/{total_reserved}",
        "reserved_scrolls_total": total_reserved,
        "reserved_scrolls_triggered": len(triggered),
        "triggered_scroll_ids": triggered,
        "safety_margin_voxels": int(safety_margin_voxels),
        "checked_items": int(checked_items),
        "targets": scanned_targets,
        "violations_count": len(violations),
        "violations": violations,
    }


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact binary ROC-AUC via Mann-Whitney U rank sum (pure numpy/scipy)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(ys)
    pos_rank_sum = float(np.sum(ranks[yt]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _load_gt_and_sup(
    gt_path: str | Path,
    *,
    sup_path: str | Path | None = None,
    gt_key: str | None = None,
    gt_mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load GT ink mask + valid supervision mask without ever modifying the source file."""
    p = Path(gt_path)
    sup_arr: np.ndarray | None = None

    if p.suffix.lower() == ".npz":
        with np.load(p) as d:
            if gt_key is not None:
                gt_raw = d[gt_key]
            elif "ink_2d" in d.files:
                gt_raw = d["ink_2d"]
                if sup_path is None and "sup_2d" in d.files:
                    sup_arr = d["sup_2d"]
            elif "uv_ink_2d" in d.files:
                gt_raw = d["uv_ink_2d"]
                if sup_path is None and "uv_sup_2d" in d.files:
                    sup_arr = d["uv_sup_2d"]
            elif "ink_3d" in d.files:
                gt_raw = d["ink_3d"]
            elif "ink_canonical" in d.files:
                gt_raw = d["ink_canonical"]
            else:
                gt_raw = d[d.files[0]]
    else:
        gt_raw = load_array(p, key=gt_key)

    if sup_path is not None:
        sup_arr = load_array(sup_path)

    if gt_mode not in ("auto", "binary", "ternary"):
        raise ValueError(f"Unsupported gt_mode: {gt_mode!r} (expected 'auto', 'binary', 'ternary')")

    arr = np.asarray(gt_raw)
    uniq = np.unique(arr)
    is_ternary = gt_mode == "ternary" or (
        gt_mode == "auto"
        and np.issubdtype(arr.dtype, np.integer)
        and uniq.size <= 3
        and np.all(np.isin(uniq, [0, 1, 2]))
        and (2 in uniq)
    )

    if is_ternary:
        ink_mask = arr == 2
        valid_mask = arr > 0
        resolved_mode = "ternary_0ignore_1bg_2ink"
    else:
        ink_mask = arr > 0
        valid_mask = np.isfinite(arr) if np.issubdtype(arr.dtype, np.floating) else np.ones_like(ink_mask)
        resolved_mode = "binary"

    if sup_arr is not None:
        s_bool = np.asarray(sup_arr) > 0
        if s_bool.shape != ink_mask.shape:
            raise ValueError(f"Supervision mask shape {s_bool.shape} != GT shape {ink_mask.shape}")
        valid_mask = valid_mask & s_bool

    return ink_mask.astype(bool), valid_mask.astype(bool), resolved_mode


def _compute_normal_fold_deg(normal_arr: np.ndarray, mask_2d: np.ndarray) -> float | None:
    """Compute angular std (degrees) of surface normals inside a 2D mask."""
    n = np.asarray(normal_arr, dtype=np.float32)
    if n.ndim == 3 and n.shape[0] == 3 and n.shape[1:] == mask_2d.shape:
        vecs = np.moveaxis(n, 0, -1)[mask_2d]
    elif n.ndim == 3 and n.shape[2] == 3 and n.shape[:2] == mask_2d.shape:
        vecs = n[mask_2d]
    else:
        return None
    if vecs.shape[0] < 2:
        return 0.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-6)
    mean_v = np.mean(vecs, axis=0)
    mean_v = mean_v / max(float(np.linalg.norm(mean_v)), 1e-6)
    dots = np.clip(vecs @ mean_v, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return float(np.sqrt(np.mean(angles_deg**2)))


def _project_if_3d(arr: np.ndarray, z_idx: int) -> np.ndarray:
    if arr.ndim == 3:
        z_clamped = int(np.clip(z_idx, 0, arr.shape[0] - 1))
        return arr[z_clamped]
    return arr


def run_gt_disagreement_triage(
    *,
    ct_arr: np.ndarray,
    gt_ink: np.ndarray,
    gt_valid: np.ndarray,
    prob: np.ndarray,
    prob_rev: np.ndarray | None = None,
    prob_minus: np.ndarray | None = None,
    prob_plus: np.ndarray | None = None,
    normal_arr: np.ndarray | None = None,
    high_thr: float = 0.65,
    low_thr: float = 0.20,
    min_area: int = 16,
    min_interior_dist: float = 4.0,
    min_chiral_ratio: float = 1.8,
    min_offsheet_ratio: float = 1.35,
    top_k: int = 6,
) -> tuple[dict[str, Any], np.ndarray]:
    """Classify high-confidence model-vs-GT disagreements into Missing GT / Model FP / Noisy GT.

    Supports both 2D (H, W) and 3D (D, H, W) GT/prob arrays. Returns (triage_dict, label_map_2d)
    where label_map_2d encodes categories for visualization:
      0=none, 1=TP, 2=likely_missing_gt_stroke, 3=true_model_fp,
      4=likely_noisy_gt, 5=boundary_halo_or_ambiguous, 6=true_model_fn_or_subtle_ink.
    """
    p = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    gt = np.asarray(gt_ink, dtype=bool)
    valid = np.asarray(gt_valid, dtype=bool)

    # Align 3D GT onto 2D prob if prob is 2D and GT is 3D
    if p.ndim == 2 and gt.ndim == 3:
        gt = np.any(gt, axis=0)
        valid = np.any(valid, axis=0)
    if p.shape != gt.shape or p.shape != valid.shape:
        raise ValueError(f"Shape mismatch: prob={p.shape}, gt={gt.shape}, valid={valid.shape}")

    is_3d = p.ndim == 3
    ct_f = np.asarray(ct_arr, dtype=np.float32)
    ct_2d = ct_f[ct_f.shape[0] // 2] if ct_f.ndim == 3 else ct_f
    if ct_2d.shape != p.shape[-2:]:
        raise ValueError(f"CT spatial shape {ct_2d.shape} does not match prob spatial shape {p.shape[-2:]}")

    # CT air-void threshold & gradient baseline on valid pixels
    valid_2d = np.any(valid, axis=0) if is_3d else valid
    ct_vals = ct_2d[valid_2d] if np.any(valid_2d) else ct_2d.ravel()
    ct_med = float(np.median(ct_vals))
    ct_mad = float(np.median(np.abs(ct_vals - ct_med))) * 1.4826
    ct_std = max(ct_mad, float(np.std(ct_vals)), 1e-4)
    # Air-void floor: dark delamination/crack voxels sit well below median papyrus intensity
    ct_air_floor = min(float(np.percentile(ct_vals, 8.0)), ct_med - 1.75 * ct_std)
    gy_ct, gx_ct = np.gradient(ct_2d)
    ct_grad = np.hypot(gy_ct, gx_ct)
    ct_grad_p90 = float(np.percentile(ct_grad[valid_2d] if np.any(valid_2d) else ct_grad, 90.0))

    # Global agreement metrics
    auc = _roc_auc_binary(gt[valid], p[valid]) if np.any(valid) else None
    mean_p_ink = float(np.mean(p[valid & gt])) if np.any(valid & gt) else 0.0
    mean_p_bg = float(np.mean(p[valid & ~gt])) if np.any(valid & ~gt) else 0.0

    # Distance to GT=1 (for distinguishing thin stroke-edge halo from interior missing strokes)
    if np.any(gt):
        dist_to_gt = ndimage.distance_transform_edt(~gt)
    else:
        dist_to_gt = np.full(gt.shape, 999.0, dtype=np.float32)

    high_prob_mask = (p >= high_thr) & valid
    if np.any(high_prob_mask):
        dist_to_high_p = ndimage.distance_transform_edt(~high_prob_mask)
    else:
        dist_to_high_p = np.full(gt.shape, 999.0, dtype=np.float32)

    fp_cand_mask = valid & (~gt) & (p >= high_thr)
    fn_cand_mask = valid & gt & (p <= low_thr)

    findings: list[dict[str, Any]] = []
    cat_code_map = {
        "likely_missing_gt_stroke": 2,
        "true_model_fp": 3,
        "likely_noisy_gt": 4,
        "boundary_halo_or_ambiguous": 5,
        "true_model_fn_or_subtle_ink": 6,
    }
    label_map_2d = np.zeros(p.shape[-2:], dtype=np.uint8)
    tp_2d = np.any(valid & gt & (p >= 0.5), axis=0) if is_3d else (valid & gt & (p >= 0.5))
    label_map_2d[tp_2d] = 1

    # 1. Triage Model > GT disagreements (prob >= high_thr & GT == 0)
    cc_fp, n_fp = ndimage.label(fp_cand_mask)
    for cid in range(1, n_fp + 1):
        cmask = cc_fp == cid
        area = int(np.sum(cmask))
        if area < min_area:
            continue

        coords = np.argwhere(cmask)
        if is_3d:
            z0, y0, x0 = (int(coords[:, 0].min()), int(coords[:, 1].min()), int(coords[:, 2].min()))
            z1, y1, x1 = (int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1, int(coords[:, 2].max()) + 1)
            cz, cy, cx = (float(coords[:, 0].mean()), float(coords[:, 1].mean()), float(coords[:, 2].mean()))
            bbox = [z0, y0, x0, z1, y1, x1]
            centroid = [round(cz, 1), round(cy, 1), round(cx, 1)]
            mask_2d = np.any(cmask, axis=0)
            ct_local = ct_f[cmask] if ct_f.shape == cmask.shape else ct_2d[mask_2d]
        else:
            y0, x0 = int(coords[:, 0].min()), int(coords[:, 1].min())
            y1, x1 = int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1
            cy, cx = float(coords[:, 0].mean()), float(coords[:, 1].mean())
            bbox = [y0, x0, y1, x1]
            centroid = [round(cy, 1), round(cx, 1)]
            mask_2d = cmask
            ct_local = ct_2d[mask_2d]

        mean_p = float(np.mean(p[cmask]))
        max_p = float(np.max(p[cmask]))
        med_dist = float(np.median(dist_to_gt[cmask]))

        chiral_lift: float | None = None
        mean_rev: float | None = None
        if prob_rev is not None:
            mean_rev = float(np.mean(prob_rev[cmask]))
            chiral_lift = float(mean_p / max(mean_rev, 1e-4))

        offsheet_loc: float | None = None
        bleed_frac: float | None = None
        offsheet_mean: float | None = None
        if prob_minus is not None and prob_plus is not None:
            m_mn = float(np.mean(prob_minus[cmask]))
            m_pl = float(np.mean(prob_plus[cmask]))
            offsheet_mean = max(m_mn, m_pl)
            offsheet_loc = float(mean_p / max(offsheet_mean, 1e-4))
            bleed_frac = float(offsheet_mean / max(mean_p, 1e-4))

        ct_mean_c = float(np.mean(ct_local))
        ct_z = float((ct_mean_c - ct_med) / ct_std)
        air_void_frac = float(np.mean(ct_local <= ct_air_floor))
        grad_ratio = float(np.mean(ct_grad[mask_2d]) / max(ct_grad_p90, 1e-4))
        fold_deg = _compute_normal_fold_deg(normal_arr, mask_2d) if normal_arr is not None else None

        # Classification rules
        is_chiral_fail = chiral_lift is not None and (chiral_lift < 1.50 or (mean_rev is not None and mean_rev > 0.45))
        is_chiral_strong = chiral_lift is not None and chiral_lift >= min_chiral_ratio and (mean_rev is None or mean_rev <= 0.35)
        is_bleed_fail = offsheet_loc is not None and offsheet_loc < 1.25
        is_offsheet_locked = offsheet_loc is not None and offsheet_loc >= min_offsheet_ratio
        is_air_crack = air_void_frac >= 0.35 or (air_void_frac >= 0.20 and grad_ratio >= 1.25)
        is_steep_fold = fold_deg is not None and fold_deg >= 25.0

        reasons: list[str] = []
        if is_chiral_fail or is_bleed_fail or is_air_crack or is_steep_fold:
            category = "true_model_fp"
            if is_chiral_fail:
                reasons.append(f"fails chiral control (lift={chiral_lift:.2f}x, rev={mean_rev:.2f})")
            if is_bleed_fail:
                reasons.append(f"off-sheet bleed (loc={offsheet_loc:.2f}x, bleed={bleed_frac * 100:.0f}%)")
            if is_air_crack:
                reasons.append(f"crack/air-void edge (air_void={air_void_frac * 100:.0f}%)")
            if is_steep_fold:
                reasons.append(f"steep mesh fold (normal_std={fold_deg:.1f} deg)")
        elif med_dist < min_interior_dist:
            category = "boundary_halo_or_ambiguous"
            reasons.append(f"adjacent to labeled GT edge (median_dist={med_dist:.1f}px < {min_interior_dist:.1f}px)")
        elif (is_chiral_strong or chiral_lift is None) and (is_offsheet_locked or offsheet_loc is None):
            if chiral_lift is None and offsheet_loc is None:
                category = "boundary_halo_or_ambiguous"
                reasons.append("interior high-prob region; pass --prob-rev/--models to confirm chiral & off-sheet lock")
            else:
                category = "likely_missing_gt_stroke"
                parts = []
                if chiral_lift is not None:
                    parts.append(f"chiral={chiral_lift:.2f}x")
                if offsheet_loc is not None:
                    parts.append(f"offsheet_loc={offsheet_loc:.2f}x")
                reasons.append(
                    f"interior unlabeled stroke ({med_dist:.1f}px from GT, " + ", ".join(parts) + ", intact CT)"
                )
        else:
            category = "boundary_halo_or_ambiguous"
            reasons.append("borderline chiral or off-sheet localization")

        label_map_2d[mask_2d] = cat_code_map[category]
        severity_boost = 3.0 if category == "likely_missing_gt_stroke" else 2.2 if category == "true_model_fp" else 1.0
        findings.append(
            {
                "kind": "model_gt_disagreement",
                "category": category,
                "area_px": area,
                "bbox": bbox,
                "centroid": centroid,
                "median_dist_to_gt_px": round(med_dist, 2),
                "mean_prob": round(mean_p, 4),
                "max_prob": round(max_p, 4),
                "mean_prob_rev": round(mean_rev, 4) if mean_rev is not None else None,
                "chiral_lift": round(chiral_lift, 3) if chiral_lift is not None else None,
                "offsheet_mean": round(offsheet_mean, 4) if offsheet_mean is not None else None,
                "offsheet_loc_ratio": round(offsheet_loc, 3) if offsheet_loc is not None else None,
                "bleed_fraction": round(bleed_frac, 3) if bleed_frac is not None else None,
                "ct_mean": round(ct_mean_c, 2),
                "ct_zscore": round(ct_z, 2),
                "air_void_frac": round(air_void_frac, 3),
                "normal_fold_std_deg": round(fold_deg, 2) if fold_deg is not None else None,
                "priority_score": round(float(area * mean_p * severity_boost), 2),
                "reason": "; ".join(reasons),
            }
        )

    # 2. Triage GT > Model disagreements (GT == 1 & prob <= low_thr)
    cc_fn, n_fn = ndimage.label(fn_cand_mask)
    for cid in range(1, n_fn + 1):
        cmask = cc_fn == cid
        area = int(np.sum(cmask))
        if area < min_area:
            continue

        coords = np.argwhere(cmask)
        if is_3d:
            z0, y0, x0 = (int(coords[:, 0].min()), int(coords[:, 1].min()), int(coords[:, 2].min()))
            z1, y1, x1 = (int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1, int(coords[:, 2].max()) + 1)
            cz, cy, cx = (float(coords[:, 0].mean()), float(coords[:, 1].mean()), float(coords[:, 2].mean()))
            bbox = [z0, y0, x0, z1, y1, x1]
            centroid = [round(cz, 1), round(cy, 1), round(cx, 1)]
            mask_2d = np.any(cmask, axis=0)
            ct_local = ct_f[cmask] if ct_f.shape == cmask.shape else ct_2d[mask_2d]
        else:
            y0, x0 = int(coords[:, 0].min()), int(coords[:, 1].min())
            y1, x1 = int(coords[:, 0].max()) + 1, int(coords[:, 1].max()) + 1
            cy, cx = float(coords[:, 0].mean()), float(coords[:, 1].mean())
            bbox = [y0, x0, y1, x1]
            centroid = [round(cy, 1), round(cx, 1)]
            mask_2d = cmask
            ct_local = ct_2d[mask_2d]

        mean_p = float(np.mean(p[cmask]))
        max_p = float(np.max(p[cmask]))
        mean_rev = float(np.mean(prob_rev[cmask])) if prob_rev is not None else None
        ct_mean_c = float(np.mean(ct_local))
        ct_z = float((ct_mean_c - ct_med) / ct_std)
        air_void_frac = float(np.mean(ct_local <= ct_air_floor))
        dist_high = float(np.median(dist_to_high_p[cmask]))

        if air_void_frac >= 0.45:
            category = "likely_noisy_gt"
            reason = f"GT=1 over air void/crack (air_void={air_void_frac * 100:.0f}%, mean_prob={mean_p:.2f})"
        elif mean_p_ink >= 0.45 and dist_high >= 6.0 and abs(ct_z) < 0.35 and (mean_rev is None or mean_rev <= 0.15):
            category = "likely_noisy_gt"
            reason = (
                f"isolated GT=1 over background-like CT (ct_z={ct_z:+.2f}, dist_to_ink={dist_high:.1f}px, "
                f"mean_prob={mean_p:.2f})"
            )
        else:
            category = "true_model_fn_or_subtle_ink"
            reason = f"intact CT with weak/subtle ink response (mean_prob={mean_p:.2f}, ct_z={ct_z:+.2f})"

        label_map_2d[mask_2d] = cat_code_map[category]
        severity_boost = 2.4 if category == "likely_noisy_gt" else 0.9
        findings.append(
            {
                "kind": "gt_model_disagreement",
                "category": category,
                "area_px": area,
                "bbox": bbox,
                "centroid": centroid,
                "median_dist_to_gt_px": 0.0,
                "mean_prob": round(mean_p, 4),
                "max_prob": round(max_p, 4),
                "mean_prob_rev": round(mean_rev, 4) if mean_rev is not None else None,
                "chiral_lift": None,
                "offsheet_mean": None,
                "offsheet_loc_ratio": None,
                "bleed_fraction": None,
                "ct_mean": round(ct_mean_c, 2),
                "ct_zscore": round(ct_z, 2),
                "air_void_frac": round(air_void_frac, 3),
                "normal_fold_std_deg": None,
                "priority_score": round(float(area * (1.0 - mean_p) * severity_boost), 2),
                "reason": reason,
            }
        )

    findings.sort(key=lambda f: f["priority_score"], reverse=True)
    for rank_i, f in enumerate(findings, start=1):
        f["rank"] = rank_i

    all_cats = (
        "likely_missing_gt_stroke",
        "true_model_fp",
        "likely_noisy_gt",
        "boundary_halo_or_ambiguous",
        "true_model_fn_or_subtle_ink",
    )
    cat_counts = {c: 0 for c in all_cats}
    cat_pixels = {c: 0 for c in all_cats}
    for f in findings:
        cat_counts[f["category"]] += 1
        cat_pixels[f["category"]] += int(f["area_px"])

    summary = {
        "shape": list(p.shape),
        "is_3d": is_3d,
        "gt_read_only": True,
        "valid_pixels": int(np.sum(valid)),
        "gt_ink_pixels": int(np.sum(valid & gt)),
        "gt_ink_fraction": round(float(np.sum(valid & gt) / max(int(np.sum(valid)), 1)), 5),
        "roc_auc": round(auc, 5) if auc is not None else None,
        "mean_prob_gt_ink": round(mean_p_ink, 4),
        "mean_prob_gt_bg": round(mean_p_bg, 4),
        "thresholds": {
            "high_thr": float(high_thr),
            "low_thr": float(low_thr),
            "min_area": int(min_area),
            "min_interior_dist": float(min_interior_dist),
            "min_chiral_ratio": float(min_chiral_ratio),
            "min_offsheet_ratio": float(min_offsheet_ratio),
        },
        "controls_used": {
            "chiral_rev": prob_rev is not None,
            "offsheet_pm": prob_minus is not None and prob_plus is not None,
            "surface_normal": normal_arr is not None,
        },
        "category_counts": cat_counts,
        "category_pixels": cat_pixels,
        "total_disagreement_regions": len(findings),
        "top_k": findings[: max(1, int(top_k))],
        "all_findings_count": len(findings),
    }
    return summary, label_map_2d


def _render_triage_overlay(
    ct_2d: np.ndarray,
    label_map_2d: np.ndarray,
    top_findings: Sequence[dict[str, Any]],
    max_dim: int = 256,
) -> Image.Image:
    """Render CT background with color-coded triage overlay and numbered Top-K boxes."""
    base = np.asarray(_render_ct_slice_rgb(ct_2d, max_dim=max(ct_2d.shape)), dtype=np.float32)
    h, w = label_map_2d.shape
    if base.shape[:2] != (h, w):
        base = np.asarray(
            Image.fromarray(base.astype(np.uint8), mode="RGB").resize((w, h), Image.BILINEAR),
            dtype=np.float32,
        )

    palette = {
        1: (40.0, 210.0, 110.0, 0.38),   # TP agreement (green)
        2: (0.0, 235.0, 255.0, 0.72),    # likely_missing_gt_stroke (cyan)
        3: (255.0, 62.0, 72.0, 0.72),    # true_model_fp (red)
        4: (238.0, 78.0, 240.0, 0.72),   # likely_noisy_gt (magenta)
        5: (248.0, 188.0, 48.0, 0.55),   # boundary_halo_or_ambiguous (amber)
        6: (100.0, 150.0, 255.0, 0.50),  # true_model_fn_or_subtle_ink (blue)
    }
    out = base.copy()
    for code, (r, g, b, alpha) in palette.items():
        m = label_map_2d == code
        if np.any(m):
            out[m, 0] = (1.0 - alpha) * out[m, 0] + alpha * r
            out[m, 1] = (1.0 - alpha) * out[m, 1] + alpha * g
            out[m, 2] = (1.0 - alpha) * out[m, 2] + alpha * b

    img = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="RGB")
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)

    draw = ImageDraw.Draw(img)
    font = _load_font(11)
    cat_box_colors = {
        "likely_missing_gt_stroke": (0, 240, 255),
        "true_model_fp": (255, 78, 86),
        "likely_noisy_gt": (245, 95, 250),
        "boundary_halo_or_ambiguous": (250, 200, 60),
        "true_model_fn_or_subtle_ink": (120, 175, 255),
    }
    for f in top_findings:
        bb = f["bbox"]
        y0, x0, y1, x1 = (bb[1], bb[2], bb[4], bb[5]) if len(bb) == 6 else bb
        sx0, sy0 = max(0, int(x0 * scale) - 2), max(0, int(y0 * scale) - 2)
        sx1, sy1 = min(img.size[0] - 1, int(x1 * scale) + 2), min(img.size[1] - 1, int(y1 * scale) + 2)
        col = cat_box_colors.get(f["category"], (255, 255, 255))
        draw.rectangle((sx0, sy0, sx1, sy1), outline=col, width=2)
        draw.text((sx0 + 2, max(0, sy0 - 12)), f"#{f['rank']}", fill=col, font=font)
    return img


def _crop_2d(arr: np.ndarray, y0: int, x0: int, y1: int, x1: int, margin: int = 20) -> np.ndarray:
    h, w = arr.shape
    cy0, cx0 = max(0, y0 - margin), max(0, x0 - margin)
    cy1, cx1 = min(h, y1 + margin), min(w, x1 + margin)
    return arr[cy0:cy1, cx0:cx1]


def save_gt_audit_strip_png(
    out_path: str | Path,
    *,
    ct_2d: np.ndarray,
    gt_2d: np.ndarray,
    prob_2d: np.ndarray,
    prob_rev_2d: np.ndarray | None,
    label_map_2d: np.ndarray,
    triage: dict[str, Any],
    firewall: dict[str, Any] | None = None,
    top_k_visual: int = 4,
) -> Path:
    """Render overview + Top-K zoomed visual diagnostic strip (`gt_audit_strip.png`)."""
    panel_sz = (240, 240)
    top_findings = list(triage.get("top_k", []))[: max(0, int(top_k_visual))]

    ov_ct = _fit_panel(_render_ct_slice_rgb(ct_2d, max_dim=240), panel_sz)
    gt_rgb = np.zeros((gt_2d.shape[0], gt_2d.shape[1], 3), dtype=np.uint8)
    gt_rgb[gt_2d] = (55, 225, 125)
    ov_gt = _fit_panel(Image.fromarray(gt_rgb, mode="RGB"), panel_sz)
    ov_prob = _fit_panel(_colorize(prob_2d, max_dim=240), panel_sz)
    ov_tri = _fit_panel(_render_triage_overlay(ct_2d, label_map_2d, top_findings, max_dim=240), panel_sz)

    pad = 14
    hdr_h = 62
    ov_title_h = 24
    crop_sz = (128, 128)
    row_h = crop_sz[1] + 22
    ftr_h = 54
    cw = 4 * panel_sz[0] + 5 * pad
    ch = hdr_h + pad + ov_title_h + panel_sz[1] + pad
    if top_findings:
        ch += 26 + len(top_findings) * (row_h + 10)
    ch += ftr_h

    canvas = Image.new("RGB", (cw, ch), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(16)
    f_title = _load_font(13)
    f_sub = _load_font(11)

    draw.rectangle((0, 0, cw, hdr_h), fill=(21, 26, 35))
    draw.line((0, hdr_h - 1, cw, hdr_h - 1), fill=(48, 56, 72), width=1)
    draw.text((pad, 10), f"VESUVIUS-LITE v{__version__}  |  GT QUALITY & DISAGREEMENT TRIAGE AUDIT", fill=(242, 246, 252), font=f_hdr)

    auc_s = f"{triage['roc_auc']:.4f}" if triage.get("roc_auc") is not None else "n/a"
    cc = triage["category_counts"]
    sub_hdr = (
        f"ROC-AUC={auc_s}  |  Missing-GT={cc['likely_missing_gt_stroke']}  "
        f"Model-FP={cc['true_model_fp']}  Noisy-GT={cc['likely_noisy_gt']}  "
        f"Halo/Amb={cc['boundary_halo_or_ambiguous']}  (GT 100% read-only)"
    )
    draw.text((pad, 36), sub_hdr[:130], fill=(165, 178, 198), font=f_sub)

    # Firewall pill on top right
    if firewall is not None:
        fw_pass = bool(firewall["passed"])
        fw_txt = f"GP2027: {firewall['firewall_score']} {'PASS' if fw_pass else 'FAIL'}"
        fw_bg = (31, 136, 61) if fw_pass else (207, 34, 46)
    else:
        fw_txt = "GP2027: n/a"
        fw_bg = (68, 76, 92)
    fw_x0, fw_y0, fw_x1, fw_y1 = cw - pad - 165, 14, cw - pad, hdr_h - 14
    draw.rounded_rectangle((fw_x0, fw_y0, fw_x1, fw_y1), radius=7, fill=fw_bg)
    fw_bb = draw.textbbox((0, 0), fw_txt, font=f_title)
    fw_tw, fw_th = fw_bb[2] - fw_bb[0], fw_bb[3] - fw_bb[1]
    draw.text(
        (fw_x0 + (165 - fw_tw) // 2, fw_y0 + (fw_y1 - fw_y0 - fw_th) // 2 - 2),
        fw_txt,
        fill=(255, 255, 255),
        font=f_title,
    )

    # Overview row
    ov_y = hdr_h + pad
    ov_items = [
        ("1. Raw CT Surface", ov_ct),
        ("2. Official GT Mask (Read-Only)", ov_gt),
        ("3. Model Probability", ov_prob),
        ("4. Triage Overlay + Top-K Boxes", ov_tri),
    ]
    for i, (t, im) in enumerate(ov_items):
        x0 = pad + i * (panel_sz[0] + pad)
        draw.text((x0 + 2, ov_y + 2), t, fill=(235, 240, 248), font=f_title)
        canvas.paste(im, (x0, ov_y + ov_title_h))
        draw.rectangle((x0 - 1, ov_y + ov_title_h - 1, x0 + panel_sz[0], ov_y + ov_title_h + panel_sz[1]), outline=(55, 64, 80), width=1)

    # Top-K zoom strip rows
    badge_cols = {
        "likely_missing_gt_stroke": (0, 175, 195),
        "true_model_fp": (200, 48, 56),
        "likely_noisy_gt": (182, 56, 188),
        "boundary_halo_or_ambiguous": (180, 130, 20),
        "true_model_fn_or_subtle_ink": (56, 108, 196),
    }
    if top_findings:
        y_cur = ov_y + ov_title_h + panel_sz[1] + pad
        draw.text(
            (pad, y_cur + 2),
            "TOP-K DISAGREEMENT ZOOM STRIP   [ CT Crop | GT Crop | Model Prob | Control/Overlay ]",
            fill=(206, 218, 235),
            font=f_title,
        )
        y_cur += 26
        for f in top_findings:
            bb = f["bbox"]
            y0, x0, y1, x1 = (bb[1], bb[2], bb[4], bb[5]) if len(bb) == 6 else bb
            c_ct = _fit_panel(_render_ct_slice_rgb(_crop_2d(ct_2d, y0, x0, y1, x1), max_dim=128), crop_sz)
            c_gt_arr = _crop_2d(gt_2d, y0, x0, y1, x1)
            c_gt_rgb = np.zeros((c_gt_arr.shape[0], c_gt_arr.shape[1], 3), dtype=np.uint8)
            c_gt_rgb[c_gt_arr] = (55, 225, 125)
            c_gt = _fit_panel(Image.fromarray(c_gt_rgb, mode="RGB"), crop_sz)
            c_pr = _fit_panel(_colorize(_crop_2d(prob_2d, y0, x0, y1, x1), max_dim=128), crop_sz)
            if prob_rev_2d is not None:
                c_ctrl = _fit_panel(_colorize(_crop_2d(prob_rev_2d, y0, x0, y1, x1), max_dim=128), crop_sz)
            else:
                c_ctrl = _fit_panel(
                    _render_triage_overlay(_crop_2d(ct_2d, y0, x0, y1, x1), _crop_2d(label_map_2d, y0, x0, y1, x1), [], max_dim=128),
                    crop_sz,
                )

            draw.rounded_rectangle((pad, y_cur, cw - pad, y_cur + row_h), radius=6, fill=(20, 24, 32), outline=(44, 52, 68))
            for ci, cim in enumerate((c_ct, c_gt, c_pr, c_ctrl)):
                cx0 = pad + 8 + ci * (crop_sz[0] + 8)
                canvas.paste(cim, (cx0, y_cur + 11))

            tx = pad + 8 + 4 * (crop_sz[0] + 8) + 8
            text_max_w = cw - pad - 12 - tx
            bcol = badge_cols.get(f["category"], (90, 96, 110))
            draw.rounded_rectangle((tx, y_cur + 10, min(cw - pad - 10, tx + 245), y_cur + 34), radius=5, fill=bcol)
            draw.text((tx + 8, y_cur + 15), f"#{f['rank']}  {f['category']}", fill=(255, 255, 255), font=f_sub)

            l1 = f"area={f['area_px']} px  center={f['centroid']}  prob={f['mean_prob']:.3f} (max {f['max_prob']:.3f})"
            ch_s = f"{f['chiral_lift']:.2f}x" if f.get("chiral_lift") is not None else "n/a"
            off_s = f"{f['offsheet_loc_ratio']:.2f}x" if f.get("offsheet_loc_ratio") is not None else "n/a"
            l2 = f"chiral={ch_s}  offsheet={off_s}  void={f['air_void_frac'] * 100:.0f}%  ct_z={f['ct_zscore']:+.2f}"
            l3 = f"Triage: {f['reason']}"

            y_txt = y_cur + 42
            for ln in _wrap_text(draw, l1, f_sub, text_max_w, max_lines=1):
                draw.text((tx, y_txt), ln, fill=(228, 236, 248), font=f_sub)
                y_txt += 18
            for ln in _wrap_text(draw, l2, f_sub, text_max_w, max_lines=1):
                draw.text((tx, y_txt), ln, fill=(184, 200, 222), font=f_sub)
                y_txt += 18
            for ln in _wrap_text(draw, l3, f_sub, text_max_w, max_lines=3):
                draw.text((tx, y_txt), ln, fill=(156, 222, 184), font=f_sub)
                y_txt += 16
            y_cur += row_h + 10

    # Legend footer
    fy = ch - ftr_h + 8
    draw.line((pad, fy - 4, cw - pad, fy - 4), fill=(44, 52, 68), width=1)
    draw.text(
        (pad, fy + 4),
        "Legend:  Cyan = Likely Missing GT Stroke   |   Red = True Model FP (Bleed/Crack/Symmetric)   |   Magenta = Likely Noisy GT   |   Green = TP",
        fill=(188, 200, 218),
        font=f_sub,
    )
    draw.text(
        (pad, fy + 24),
        "Policy: Official GT inputs are strictly read-only (never modified). Use triage findings to inspect data quality or build errata reports.",
        fill=(136, 150, 170),
        font=f_sub,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True, compress_level=9)
    return out_p


def run_gt_audit(
    *,
    out_dir: str | Path | None = None,
    firewall_targets: Sequence[str | Path] = (),
    safety_margin_voxels: int = 128,
    ct_path: str | Path | None = None,
    ct_key: str | None = None,
    gt_path: str | Path | None = None,
    gt_key: str | None = None,
    sup_path: str | Path | None = None,
    gt_mode: str = "auto",
    prob_path: str | Path | None = None,
    prob_key: str | None = None,
    prob_rev_path: str | Path | None = None,
    prob_minus_path: str | Path | None = None,
    prob_plus_path: str | Path | None = None,
    normal_path: str | Path | None = None,
    model_specs: Sequence[str | Path] = (),
    depth_offset: int = 8,
    tile_size: int = 256,
    tile_stride: int | None = None,
    antiflood: bool = False,
    antiflood_threshold: float = -2.0,
    high_thr: float = 0.65,
    low_thr: float = 0.20,
    min_area: int = 16,
    min_interior_dist: float = 4.0,
    min_chiral_ratio: float = 1.8,
    min_offsheet_ratio: float = 1.35,
    top_k: int = 6,
    threads: int = 2,
    hf_repo: str = DEFAULT_HF_REPO,
    cache_dir: str | Path | None = None,
    local_dir: str | Path | None = None,
    base_url: str | None = None,
    precision: str | None = None,
) -> dict[str, Any]:
    """Run GP2027 reserved-scroll firewall audit and/or 3D/2D GT disagreement triage."""
    if not firewall_targets and gt_path is None:
        raise ValueError("Provide --firewall/--manifest/--dataset-dir and/or --gt (with --ct and --prob or --models).")

    t0 = time.perf_counter()
    out_root = Path(out_dir) if out_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    firewall_res: dict[str, Any] | None = None
    if firewall_targets:
        firewall_res = audit_reserved_scroll_firewall(
            firewall_targets, safety_margin_voxels=safety_margin_voxels
        )

    triage_res: dict[str, Any] | None = None
    model_records: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}

    if gt_path is not None:
        if ct_path is None:
            raise ValueError("--gt triage requires --ct (2D or 3D CT patch/stack).")
        gt_ink, gt_valid, resolved_gt_mode = _load_gt_and_sup(
            gt_path, sup_path=sup_path, gt_key=gt_key, gt_mode=gt_mode
        )
        ct_p = Path(ct_path)
        if ct_p.is_dir() or ct_p.suffix.lower() in (".tif", ".tiff", ".npz"):
            try:
                ct_arr = load_stack_array(ct_p, key=ct_key)
            except ValueError:
                ct_arr = load_array(ct_p, key=ct_key)
        else:
            ct_arr = load_array(ct_p, key=ct_key)

        prob_rev: np.ndarray | None = None
        prob_minus: np.ndarray | None = None
        prob_plus: np.ndarray | None = None

        if prob_path is not None:
            prob, _ = to_prob_and_u8(load_array(prob_path, key=prob_key))
            if prob_rev_path is not None:
                prob_rev, _ = to_prob_and_u8(load_array(prob_rev_path, key=prob_key))
            if prob_minus_path is not None:
                prob_minus, _ = to_prob_and_u8(load_array(prob_minus_path, key=prob_key))
            if prob_plus_path is not None:
                prob_plus, _ = to_prob_and_u8(load_array(prob_plus_path, key=prob_key))
        elif model_specs:
            if ct_arr.ndim != 3:
                raise ValueError("--models requires a 3D (D, H, W) CT stack for ONNX inference.")
            stride = int(tile_stride) if tile_stride is not None else max(1, int(tile_size) // 2)
            # Peek model input depth
            from .hub import resolve_onnx_model

            first_p, _ = resolve_onnx_model(
                model_specs[0],
                hf_repo=hf_repo,
                cache_dir=cache_dir,
                local_dir=local_dir,
                base_url=base_url,
                precision=precision,
            )
            peek = ONNXInkRunner(first_p, threads=1)
            m_depth = int(peek.expected_input_depth) if peek.expected_input_depth else 17
            del peek

            center_slab = fit_stack_depth(ct_arr, m_depth)
            minus_slab, ex_m = extract_depth_offset_slab(ct_arr, -int(depth_offset), target_depth=m_depth)
            plus_slab, ex_p = extract_depth_offset_slab(ct_arr, +int(depth_offset), target_depth=m_depth)
            offsheet_exact = bool(ex_m and ex_p)
            slabs_req: dict[str, np.ndarray] = {
                "fwd": center_slab,
                "rev": np.ascontiguousarray(center_slab[::-1]),
            }
            if offsheet_exact:
                slabs_req["minus"] = minus_slab
                slabs_req["plus"] = plus_slab
            probs, model_records, _ = _run_ensemble_on_slabs(
                model_specs,
                slabs_req,
                antiflood=antiflood,
                antiflood_threshold=antiflood_threshold,
                threads=threads,
                tile_size=tile_size,
                stride=stride,
                hf_repo=hf_repo,
                cache_dir=cache_dir,
                local_dir=local_dir,
                base_url=base_url,
                precision=precision,
            )
            prob = probs["fwd"]
            prob_rev = probs["rev"]
            if offsheet_exact:
                prob_minus = probs["minus"]
                prob_plus = probs["plus"]
        else:
            raise ValueError("--gt triage requires either --prob or --models.")

        normal_arr = load_array(normal_path) if normal_path is not None else None
        triage_res, label_map_2d = run_gt_disagreement_triage(
            ct_arr=ct_arr,
            gt_ink=gt_ink,
            gt_valid=gt_valid,
            prob=prob,
            prob_rev=prob_rev,
            prob_minus=prob_minus,
            prob_plus=prob_plus,
            normal_arr=normal_arr,
            high_thr=high_thr,
            low_thr=low_thr,
            min_area=min_area,
            min_interior_dist=min_interior_dist,
            min_chiral_ratio=min_chiral_ratio,
            min_offsheet_ratio=min_offsheet_ratio,
            top_k=top_k,
        )
        triage_res["gt_mode_resolved"] = resolved_gt_mode
        triage_res["gt_path"] = str(gt_path)
        triage_res["ct_path"] = str(ct_path)

        z_mid = prob.shape[0] // 2 if prob.ndim == 3 else 0
        ct_2d = _project_if_3d(ct_arr, ct_arr.shape[0] // 2 if ct_arr.ndim == 3 else 0)
        gt_2d = np.any(gt_ink, axis=0) if gt_ink.ndim == 3 else gt_ink
        prob_2d = _project_if_3d(prob, z_mid)
        rev_2d = _project_if_3d(prob_rev, z_mid) if prob_rev is not None else None

        if out_root is not None:
            strip_path = out_root / "gt_audit_strip.png"
            save_gt_audit_strip_png(
                strip_path,
                ct_2d=ct_2d,
                gt_2d=gt_2d,
                prob_2d=prob_2d,
                prob_rev_2d=rev_2d,
                label_map_2d=label_map_2d,
                triage=triage_res,
                firewall=firewall_res,
                top_k_visual=min(4, max(1, int(top_k))),
            )
            outputs["gt_audit_strip"] = str(strip_path)

    passed = True if firewall_res is None else bool(firewall_res["passed"])
    report: dict[str, Any] = {
        "mode": "gt-audit",
        "command": "gt-audit",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "firewall": firewall_res,
        "triage": triage_res,
        "models": model_records,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "outputs": outputs,
    }
    if out_root is not None:
        report_path = out_root / "gt_audit_report.json"
        report["outputs"]["gt_audit_report"] = str(report_path)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
