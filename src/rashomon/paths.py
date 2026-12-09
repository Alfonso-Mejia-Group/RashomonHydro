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
