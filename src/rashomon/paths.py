"""Where the project's DATA lives, which is no longer where its CODE lives.

The repository holds code. It does not hold the record the code runs on, and
it was never going to: the Guntersville gage series is someone else's data
with an unresolved redistribution question, the weather store is hundreds of
megabytes, and the thesis archive is several gigabytes. All of it is ignored
by git and always has been.

What changed is that the two now sit in different folders rather than one,
so "the directory above the package" stopped being a usable answer for both.
Hence one environment variable, read in one place:

    RASHOMON_DATA_ROOT      absolute path to the folder holding
                            Thesis/, GuntersvillePrediction/, data/, outputs/

Unset, it falls back to the repository root, so a checkout that keeps code
and data together -- a fresh clone, CI, anyone reproducing the paper -- keeps
working with no configuration at all. That fallback is the point: the
variable buys a layout, it does not impose one.

Each caller passes its own repo root rather than having this module compute
one, because the callers sit at different depths and a module that guesses
depth breaks silently when a file moves.
"""
from __future__ import annotations

import os
from pathlib import Path

#: The variable name, in one place so an error message can quote it.
ENV_VAR = "RASHOMON_DATA_ROOT"


def data_root(repo_root: Path) -> Path:
    """The folder holding the project's data, defaulting to ``repo_root``."""
    raw = os.environ.get(ENV_VAR)
    if not raw or not raw.strip():
        return repo_root
    return Path(raw.strip()).expanduser().resolve()


def portable(p, root: Path | None = None) -> str:
    """A path that says which file, without saying whose machine.

    `describe()` dicts are PUBLISHED. `export.build_payload` copies one into
    bench.json whole, and the page ships it, so an absolute path in one puts
    somebody's home directory into a shared artefact. The adapters already
    knew this -- `guntersville.sources.describe` carries a comment refusing
    to add `data_root` beside `sources` for exactly that reason -- while
    `sources` itself held four copies of the same prefix.

    What a reader needs from the field is WHICH file under the data root the
    record came from; the prefix answers nothing, because the fingerprint is
    what identifies the record and it names no machine. So under the root
    the answer is the relative path, written with forward slashes so one
    record describes itself identically on every platform. Outside the root
    -- a file somebody pointed at directly -- there is no prefix to strip
    and the bare name is what remains.

    Deliberately not an error when the path is outside the root: an adapter
    handed a file elsewhere should still describe itself, and degrading to
    the name is a smaller loss than refusing to publish provenance at all.
    """
    q = Path(p)
    base = Path(root) if root is not None else data_root(Path.cwd())
    try:
        rel = Path(os.path.realpath(q)).relative_to(os.path.realpath(base))
    except (ValueError, OSError):
        return q.name
    return "<data_root>/" + rel.as_posix() if rel.parts else "<data_root>"


def explain(missing: Path) -> str:
    """One sentence naming the variable, for a 'not found' message.

    Worth its own function because the alternative -- a bare path in an
    error -- is the thing this layout makes confusing. A reader who sees
    only "file not found" under a repository that visibly has no data
    directory has no way to learn that the location is configurable.
    """
    where = os.environ.get(ENV_VAR)
    if where:
        return (f"       {ENV_VAR} is set to {where}\n"
                f"       so the data was looked for under that folder.")
    return (f"       {ENV_VAR} is not set, so the data was looked for inside\n"
            f"       the repository ({missing}). If the data lives elsewhere,\n"
            f"       set {ENV_VAR} to the folder that holds it.")
