"""Keep the docs honest about what the code actually supports.

The README's model table drifted to 6 of 11 recipes before anyone noticed, and
removing a recipe left dangling links behind. Both are mechanical to check, so
they are checked here rather than by eye.

CI also runs this file on Linux, where MLX does not import, so that docs-only
changes are checked without a macOS runner: keep MLX out of its imports.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mlx_forge.recipes import AVAILABLE_RECIPES

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"

#: A row of the "Supported Models" table: | [Name](url) (blurb) | `recipe` | Status |
_TABLE_ROW = re.compile(r"^\| \[.*?\| `([^`]+)` \| (\w+) \|$", re.M)

#: Relative markdown links, excluding external URLs and pure anchors.
_RELATIVE_LINK = re.compile(r"\]\((?!https?:|#)([^)#]+)")

#: Links to a heading, in the same file (empty first group) or another one.
_ANCHOR_LINK = re.compile(r"\]\((?!https?:)([^)#]*)#([^)]+)\)")

#: The `--bits` row of an options table: | `--bits` | `8` | <description> |
_BITS_ROW = re.compile(r"^\| `--bits` \|[^|]*\|(.*)\|$", re.M)

#: `pip install mlx-forge...` by name, whatever the options, quotes or extras.
_PYPI_INSTALL = re.compile(r"pip install (?:-\S+ )*['\"]?mlx-forge\b")


def _markdown_files() -> list[Path]:
    return [README, REPO_ROOT / "AGENTS.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]


def _heading_anchors(path: Path) -> set[str]:
    """The anchors GitHub generates for a file's headings."""
    text = re.sub(r"^```.*?^```", "", path.read_text(), flags=re.M | re.S)
    anchors: set[str] = set()
    for heading in re.findall(r"^#{1,6} (.+)$", text, re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
        slug = base = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        repeat = 0
        while slug in anchors:
            repeat += 1
            slug = f"{base}-{repeat}"
        anchors.add(slug)
    return anchors


class TestReadmeModelTable:
    def _rows(self) -> dict[str, str]:
        return {recipe: status for recipe, status in _TABLE_ROW.findall(README.read_text())}

    def test_every_recipe_is_listed(self):
        assert set(self._rows()) >= set(AVAILABLE_RECIPES), (
            "a recipe exists but the README does not mention it"
        )

    def test_no_recipe_is_listed_that_does_not_exist(self):
        assert set(self._rows()) <= set(AVAILABLE_RECIPES), (
            "the README advertises a recipe the CLI cannot run"
        )

    def test_each_recipe_appears_once(self):
        listed = [r for r, _ in _TABLE_ROW.findall(README.read_text())]
        assert len(listed) == len(set(listed))

    # Row order is deliberately NOT asserted: the README leads with the flagship
    # model, which need not be whatever comes first in AVAILABLE_RECIPES.


@pytest.mark.parametrize("path", _markdown_files(), ids=lambda p: p.name)
def test_relative_links_resolve(path: Path):
    broken = [t for t in _RELATIVE_LINK.findall(path.read_text()) if not (path.parent / t).exists()]
    assert broken == []


@pytest.mark.parametrize("path", _markdown_files(), ids=lambda p: p.name)
def test_heading_links_resolve(path: Path):
    broken = [
        f"{target}#{anchor}"
        for target, anchor in _ANCHOR_LINK.findall(path.read_text())
        if anchor not in _heading_anchors(path.parent / target if target else path)
    ]
    assert broken == []


@pytest.mark.parametrize("path", _markdown_files(), ids=lambda p: p.name)
def test_option_tables_list_every_bit_width(path: Path):
    """A `--bits` row may leave the widths out, but not name only some of them."""
    for description in _BITS_ROW.findall(path.read_text()):
        assert re.findall(r"`(\d+)`", description) in ([], ["4", "5", "6", "8"])


@pytest.mark.parametrize("path", _markdown_files(), ids=lambda p: p.name)
def test_install_commands_use_the_source_tree(path: Path):
    """`mlx-forge` on PyPI is somebody else's project: never install ours by name."""
    assert _PYPI_INSTALL.findall(path.read_text()) == []


def test_recipe_module_paths_are_importable():
    """AVAILABLE_RECIPES values must be real modules, not stale dotted paths."""
    import importlib

    pytest.importorskip("mlx.core", exc_type=ImportError)
    for name, module_path in AVAILABLE_RECIPES.items():
        assert importlib.import_module(module_path), name


class TestPythonVersionsAgree:
    """The classifiers must not advertise a Python the CI matrix never runs."""

    def test_classifiers_match_the_ci_matrix(self):
        import re
        import tomllib

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        advertised = {
            c.rsplit(" :: ", 1)[-1]
            for c in pyproject["project"]["classifiers"]
            if c.startswith("Programming Language :: Python :: 3.")
        }
        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        matrix = set(re.findall(r'"(3\.\d+)"', ci))
        assert advertised == matrix, f"classifiers {advertised} vs CI matrix {matrix}"

    def test_ci_lint_uses_the_locked_ruff(self):
        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        assert "uvx ruff" not in ci, "lint must run the lockfile-pinned ruff (uv run ruff)"


class TestArchitectureTrees:
    """README and AGENTS.md each draw the source tree; both drifted (metadata.py
    and templates/ missing). Every top-level module must appear in both."""

    @pytest.mark.parametrize("doc", ["README.md", "AGENTS.md"])
    def test_every_module_is_drawn(self, doc):
        text = (REPO_ROOT / doc).read_text()
        modules = sorted(
            p.name
            for p in (REPO_ROOT / "src" / "mlx_forge").glob("*.py")
            if p.name != "__init__.py"
        )
        missing = [m for m in modules if m not in text]
        assert missing == [], f"{doc} architecture tree omits {missing}"
        assert "templates/" in text, f"{doc} architecture tree omits templates/"
