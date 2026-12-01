"""Does the framework still know nothing about the example?

    python framework/test_layering.py

The split between `rashomon` (domain-free) and `guntersville` (one reservoir)
is worth exactly as much as it is enforced. Layering decays by single
reasonable-looking commits -- one import of `guntersville.config` to reach a
column name, added because it was the shortest path at the time -- and the
decay is invisible until someone tries the framework on a second dataset and
finds it asking for a reservoir.

So this is checked by a script rather than by intention. It is fast, it
needs no data, and it fails loudly with the offending line.

The rule
--------
    rashomon/      may import: stdlib, third-party, rashomon
                   may NOT import: guntersville, framework, any example

    guntersville/  may import rashomon freely. It is a consumer of the
                   framework, which is the whole point of being an example.

`framework/` itself sits above both: it holds the manifest, registry and
protocols, and it resolves implementations by name at runtime rather than by
import, so it depends on neither package at module level.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "src" / "rashomon"
EXAMPLE = ROOT / "src" / "guntersville"

#: What the domain-free core may never reach for.
FORBIDDEN = ("guntersville", "framework")


def imported_roots(path: Path) -> list[tuple[int, str]]:
    """(line, top-level module) for every import in a file, absolute only."""
    out = []
    tree = ast.parse(path.read_text(encoding="utf8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out.append((n.lineno, a.name.split(".")[0]))
        elif isinstance(n, ast.ImportFrom):
            # level > 0 is a relative import, which stays inside the package
            if n.level == 0 and n.module:
                out.append((n.lineno, n.module.split(".")[0]))
    return out


def main() -> int:
    if not CORE.is_dir():
        print(f"FAIL  {CORE} does not exist")
        return 1

    violations = []
    files = sorted(CORE.rglob("*.py"))
    for p in files:
        if "__pycache__" in str(p):
            continue
        for line, root in imported_roots(p):
            if root in FORBIDDEN:
                violations.append(
                    f"  {p.relative_to(ROOT)}:{line}  imports {root!r}")

    print(f"checked {len(files)} modules in {CORE.relative_to(ROOT)}")
    if violations:
        print(f"\nFAIL -- the core reaches into a layer above it:\n"
              + "\n".join(violations)
              + "\n\n  rashomon/ is the domain-free core. Whatever this needed\n"
                "  from the example belongs either in the DataSource protocol\n"
                "  or as a parameter, not as an import.")
        return 1
    print(f"  no module imports {' or '.join(repr(f) for f in FORBIDDEN)}")

    # The converse is not a violation, but it IS worth reporting: it is the
    # measure of how much of the example is now just a consumer.
    uses = 0
    ex_files = [p for p in sorted(EXAMPLE.rglob("*.py"))
                if "__pycache__" not in str(p)]
    for p in ex_files:
        if any(root == "rashomon" for _, root in imported_roots(p)):
            uses += 1
    print(f"  {uses} of {len(ex_files)} modules in "
          f"{EXAMPLE.relative_to(ROOT)} import the core")

    print("\nPASS -- the core does not know what a reservoir is")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
