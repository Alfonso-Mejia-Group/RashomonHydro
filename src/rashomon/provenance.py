"""What produced a number, recorded alongside it.

An export that carries only a timestamp cannot be tied back to the code that
made it. Six weeks later, with the working tree moved on, there is no way to
answer "which commit produced this figure" -- and a result in a paper that
cannot be traced to a commit is not reproducible in any useful sense.

This module is deliberately tiny and dependency-free, so stamping is never the
reason an export fails.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

#: Libraries whose version can change a number. Not a full environment dump --
#: that is `requirements.txt`'s job -- but the handful that actually move results.
_WATCHED = ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        # NOT `or None`: `git status --porcelain` returns an EMPTY string for a
        # clean tree, which that idiom would turn into None -- indistinguishable
        # from "could not determine". A clean tree is a fact worth recording,
        # and the ambiguity is exactly what the dirty flag exists to avoid.
        return out.stdout.strip()
    except Exception:
        return None


def stamp(seed: int | None = None) -> dict:
    """Provenance for an export: commit, cleanliness, versions, platform.

    ``dirty`` matters as much as the hash. A commit identifies the code only if
    the working tree matched it at the time; a stamp that says ``abc1234`` while
    four files were modified is worse than no stamp, because it looks precise.
    """
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")   # "" = clean, None = unknown
    versions = {}
    for name in _WATCHED:
        try:
            from importlib.metadata import version
            versions[name] = version(name)
        except Exception:
            continue
    return {
        "git_commit": head,
        "git_dirty": None if status is None else bool(status),
        "git_dirty_files": None if not status else len(status.splitlines()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": versions,
        "seed": seed,
    }


def describe(st: dict) -> str:
    """One line for a log or a figure caption."""
    c = (st.get("git_commit") or "unknown")[:8]
    d = " +dirty" if st.get("git_dirty") else ""
    v = st.get("versions", {})
    return (f"{c}{d} · py{st.get('python')} · "
            + " ".join(f"{k.split('-')[0]}{v[k]}" for k in sorted(v)))
