"""The data root resolves, and says so when it is wrong.

This module decides whether anything in the project can find its inputs, and
it is the one piece of configuration a reader must know about once code and
data live in different folders. A silent wrong answer here looks exactly like
missing data, so the failure mode worth testing is not "does it resolve" but
"does it explain".
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

from rashomon import paths


def test_unset_falls_back_to_the_repository_root(monkeypatch, tmp_path):
    """A checkout that keeps code and data together needs no configuration.

    This is the property that keeps a fresh clone, CI and anyone reproducing
    the paper working. The variable buys a layout; it must not impose one.
    """
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    assert paths.data_root(tmp_path) == tmp_path


def test_blank_is_treated_as_unset(monkeypatch, tmp_path):
    """An empty or whitespace value is a shell accident, not a request.

    `set RASHOMON_DATA_ROOT=` leaves an empty string behind on Windows, and
    resolving that would silently point every path at the current working
    directory -- a wrong answer that still produces a plausible path.
    """
    for blank in ("", "   "):
        monkeypatch.setenv(paths.ENV_VAR, blank)
        assert paths.data_root(tmp_path) == tmp_path


def test_a_set_value_wins_and_is_absolute(monkeypatch, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setenv(paths.ENV_VAR, str(other))
    got = paths.data_root(tmp_path / "repo")
    assert got == other.resolve()
    assert got.is_absolute(), "a relative data root would move with the cwd"


def test_the_explanation_names_the_variable_either_way(monkeypatch, tmp_path):
    """Both branches must name it; that is the entire point of the function.

    A reader who sees only "file not found" under a repository that visibly
    contains no data directory has no way to learn the location is
    configurable. The message is the only place that fact is discoverable.
    """
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    unset = paths.explain(tmp_path)
    assert paths.ENV_VAR in unset
    assert str(tmp_path) in unset, "unset: must show where it actually looked"

    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "wrong"))
    sett = paths.explain(tmp_path)
    assert paths.ENV_VAR in sett
    assert "wrong" in sett, "set: must show the value it used, not the default"


@pytest.fixture
def config_restored():
    """Reload `guntersville.config` under the ORIGINAL environment afterwards.

    Written the hard way on purpose. The first version of the test below used
    monkeypatch.delenv in its own `finally` and reloaded there -- which
    reloads config while the variable is DELETED, not while it holds the
    value the developer actually set. monkeypatch restores the environment at
    teardown, but by then the module object has already cached the wrong
    DATA_ROOT, and every later test in the session sees it.

    That was not hypothetical. It silently skipped the reservoir skill-floor
    test, which reports "reservoir record not present in this checkout" --
    indistinguishable from a correct skip, on a machine that has the data.
    A test that quietly disables another test is worse than one that fails.
    """
    before = os.environ.get(paths.ENV_VAR)
    yield
    if before is None:
        os.environ.pop(paths.ENV_VAR, None)
    else:
        os.environ[paths.ENV_VAR] = before
    from guntersville import config
    importlib.reload(config)


def test_config_hangs_its_data_paths_off_the_root(config_restored):
    """The four coupled directories must all move together.

    They were four independent `PROJECT_ROOT /` expressions. If one is ever
    left behind, the project half-finds its data: some paths resolve under
    the data root and some under the repository, which is harder to diagnose
    than finding nothing at all.
    """
    os.environ[paths.ENV_VAR] = str(Path(__file__).parent / "_nowhere")
    from guntersville import config
    importlib.reload(config)

    root = config.DATA_ROOT
    for name in ("RECON_DIR", "PRED_OUTPUTS", "DATA_DIR", "OUTPUT_DIR"):
        p = getattr(config, name)
        assert root in p.parents or p == root, (
            f"{name} does not hang off DATA_ROOT; it would be left behind "
            f"in the repository when the data moves")
