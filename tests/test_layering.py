"""The domain-free core must stay domain-free.

Layering decays by single reasonable-looking commits -- one import of
`guntersville.config` to reach a column name, added because it was the
shortest path that afternoon -- and the decay is invisible until someone
tries the framework on a second dataset and finds it asking for a reservoir.

A rule nobody checks is a preference.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from conftest import ROOT

CORE = ROOT / "src" / "rashomon"
EXAMPLE = ROOT / "src" / "guntersville"

#: What the core may never reach for. `framework` holds the examples and the
#: verification scripts, which sit above the library.
FORBIDDEN = ("guntersville", "framework")


def imported_roots(path: Path):
    """(line, top-level module) for every ABSOLUTE import in a file."""
    tree = ast.parse(path.read_text(encoding="utf8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield n.lineno, a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            yield n.lineno, n.module.split(".")[0]


def core_modules():
    return sorted(p for p in CORE.rglob("*.py") if "__pycache__" not in str(p))


def test_the_core_exists():
    assert CORE.is_dir()
    assert len(core_modules()) > 5


@pytest.mark.parametrize("path", core_modules(), ids=lambda p: p.name)
def test_core_module_imports_no_example(path):
    bad = [(line, root) for line, root in imported_roots(path)
           if root in FORBIDDEN]
    assert not bad, (
        f"{path.name} reaches into a layer above it: {bad}. "
        f"Whatever it needed from the example belongs in the DataSource "
        f"protocol or as a parameter, not as an import.")


def test_core_does_not_edit_sys_path():
    """A library that mutates sys.path on import breaks its importer.

    REGRESSION. cli.py and transforms.py both prepended the repository's
    src/ and root, which worked only inside a checkout and would have been
    nonsense in an installed copy.
    """
    offenders = []
    for p in core_modules():
        src = p.read_text(encoding="utf8")
        if "sys.path.insert" in src or "sys.path.append" in src:
            offenders.append(p.name)
    assert not offenders, f"sys.path mutated on import by: {offenders}"


def test_the_example_is_allowed_to_use_the_core():
    """The converse is not a violation; it is the point of an example."""
    users = [p.name for p in EXAMPLE.rglob("*.py")
             if "__pycache__" not in str(p)
             and any(root == "rashomon" for _, root in imported_roots(p))]
    assert users, "no example module imports the core at all"
