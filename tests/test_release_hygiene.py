"""Release hygiene tests: version consistency, Colab notebook JSON/AST, README assets, and zero-leak guard."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from PIL import Image

import vesuvius_lite
from vesuvius_lite.audit_pred import AUDIT_PRED_VERSION
from vesuvius_lite.verify import VERIFY_VERSION
from vesuvius_lite.void_check import VOID_CHECK_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_consistency_across_package_and_pyproject() -> None:
    assert vesuvius_lite.__version__ == "0.10.0"
    assert VERIFY_VERSION == vesuvius_lite.__version__
    assert AUDIT_PRED_VERSION == vesuvius_lite.__version__
    assert VOID_CHECK_VERSION == vesuvius_lite.__version__

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.10.0"' in pyproject

    for py_file in (REPO_ROOT / "vesuvius_lite").glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert '"0.4.0"' not in text, f"Stale hardcoded 0.4.0 in {py_file.name}"
        assert '"0.5.0"' not in text, f"Stale hardcoded 0.5.0 in {py_file.name}"
        assert '"0.6.0"' not in text, f"Stale hardcoded 0.6.0 in {py_file.name}"
        assert '"0.7.0"' not in text, f"Stale hardcoded 0.7.0 in {py_file.name}"
        assert '"0.8.0"' not in text, f"Stale hardcoded 0.8.0 in {py_file.name}"
        assert '"0.9.0"' not in text, f"Stale hardcoded 0.9.0 in {py_file.name}"
        assert "vesuvius-lite/0.4.0" not in text, f"Stale User-Agent 0.4.0 in {py_file.name}"


def test_quickstart_notebook_valid_nbformat4_and_ast_clean() -> None:
    nb_path = REPO_ROOT / "notebooks" / "vesuvius_lite_quickstart.ipynb"
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3

    combined = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        assert src.strip(), f"Empty code cell #{idx}"
        # Every code cell must be pure Python (ast.parse-clean, zero IPython bang magics)
        ast.parse(src)
        combined.append(src)

    full_code = "\n".join(combined)
    for required in ("pip", "vesuvius-lite", "verify", "gt-audit", "bench", "audit-pred"):
        assert required in full_code, f"Missing expected workflow token {required!r} in quickstart notebook"

    for forbidden_auth in ("drive.mount", "HF_TOKEN", "GOOGLE_API_KEY", "userdata.get"):
        assert forbidden_auth not in full_code, f"Notebook must stay zero-auth; found {forbidden_auth!r}"


def test_readme_assets_exist_and_are_valid_pngs() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    referenced = re.findall(r"!\[[^\]]*\]\((assets/[^)]+\.png)\)", readme)
    assert len(referenced) >= 4
    # Hero #1 and #2 must be real multi-scroll ink plates (never synthetic audit fixtures!)
    assert referenced[0] == "assets/hero_4scroll_dynconv_real.png"
    assert referenced[1] == "assets/hero_ink9um_static_vs_dynconv_real.png"
    assert "assets/verify_card_pherc0841.png" in referenced
    assert "assets/gt_audit_pherc0814.png" in referenced

    total_bytes = 0
    for rel in referenced:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing README asset: {rel}"
        total_bytes += p.stat().st_size
        with Image.open(p) as im:
            assert im.mode == "RGB"
            assert im.size[0] >= 500 and im.size[1] >= 300
    assert total_bytes < 3 * 1024 * 1024  # Keep repository assets lightweight (< 3 MB total)


def test_zero_private_leak_guard_across_repo() -> None:
    # Construct forbidden tokens via concatenation so zero literal sensitive strings exist anywhere.
    forbidden_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "private_codename",
            re.compile(
                r"(?<![a-z])" + ("lam" + "ina") + r"(?!(?:r|ry|te|ted|ting|tion)(?![a-z]))",
                re.IGNORECASE,
            ),
        ),
        ("bu_private_ids", re.compile(r"\bBU(?:" + "1[4-9][0-9]|2[0-9][0-9]" + r")\b", re.IGNORECASE)),
        ("private_gf_tag", re.compile(r"\bGF\s*" + "v12" + r"\b", re.IGNORECASE)),
        ("private_wave_tags", re.compile(r"\bWave-?(?:" + "28|29|3[0-9]|4[0-9]" + r")\b", re.IGNORECASE)),
        ("private_stageb_ops", re.compile("SG-" + "VMC|vmc_" + "demix|Umb" + "Frame|Cal" + "Logit|Atlas" + "TopoNet", re.IGNORECASE)),
        ("private_flp_ops", re.compile("mineral_" + "crust|FLP\\s*" + "v[1-9]|reader[-_ ]" + "v5|mg" + "255", re.IGNORECASE)),
        ("non_mit_or_coauthor", re.compile("CC-BY-" + "NC|Co-Authored-" + "By:", re.IGNORECASE)),
        ("private_scroll_tok", re.compile("02" + "57")),
        ("private_wrap_tok", re.compile(r"\b" + "w0" + "36" + r"\b", re.IGNORECASE)),
        ("private_pillars_tok", re.compile(r"\bPillars?\s*" + "[4-9]" + r"\b", re.IGNORECASE)),
        ("private_alt_dir", re.compile("alternat" + "ives/", re.IGNORECASE)),
        ("private_hf_repo", re.compile("vesuvius-3d-" + "ink", re.IGNORECASE)),
        ("private_home_path", re.compile(r"/(?:Users|home)/[^/\s]+/")),
        ("hardcoded_pat", re.compile(r"\b(?:ghp_|github_pat_|hf_)[A-Za-z0-9_]{8,}")),
    )

    scan_dirs = [REPO_ROOT / "vesuvius_lite", REPO_ROOT / "tests", REPO_ROOT / "notebooks"]
    scan_files = [REPO_ROOT / "README.md", REPO_ROOT / "pyproject.toml"]
    changelog = REPO_ROOT / "CHANGELOG.md"
    if changelog.is_file():
        scan_files.append(changelog)
    for d in scan_dirs:
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix in (".py", ".ipynb", ".md", ".json", ".toml"):
                    scan_files.append(p)

    hits: list[str] = []
    for p in scan_files:
        text = p.read_text(encoding="utf-8")
        rel = p.relative_to(REPO_ROOT).as_posix()
        for rule_name, pat in forbidden_patterns:
            m = pat.search(text)
            if m is not None:
                hits.append(f"{rel}: matched {rule_name} ({m.group(0)!r})")

    assert not hits, "Private leak guard triggered:\n" + "\n".join(hits)
