"""A `describe()` dict is published, so it may not name anybody's machine.

`export.build_payload` copies an adapter's `describe()` into bench.json
whole and the page ships it. `guntersville.sources.describe` already carried
a comment refusing to put `data_root` beside `sources` for exactly that
reason -- while `sources` itself held four absolute paths, and the
appliances adapter published a fifth as `path`. The principle was stated
against the change in front of it and not applied to the code beside it.

Caught by reading a regenerated payload rather than by a test, which is why
there is now a test.
"""
import os
import re
from pathlib import Path

import pytest

from rashomon import paths

ROOT = Path(__file__).resolve().parents[1]

#: A drive letter or a POSIX home. Deliberately broad: the point is that
#: nothing shaped like a machine-specific path reaches a published dict,
#: not that one particular username is absent.
ABSOLUTE = re.compile(r"(^[A-Za-z]:[\\/])|(^/(home|Users)/)|(\\\\)")


# --------------------------------------------------------------------------- #
# the helper
# --------------------------------------------------------------------------- #

def test_a_path_under_the_root_keeps_everything_but_the_prefix(tmp_path):
    root = tmp_path / "store"
    f = root / "data" / "external" / "thing.csv"
    f.parent.mkdir(parents=True)
    f.write_text("x", encoding="utf-8")
    assert paths.portable(f, root) == "<data_root>/data/external/thing.csv"


def test_the_separator_does_not_depend_on_the_machine(tmp_path):
    """One record must describe itself identically on every platform."""
    root = tmp_path / "store"
    f = root / "a" / "b.csv"
    f.parent.mkdir(parents=True)
    f.write_text("x", encoding="utf-8")
    assert "\\" not in paths.portable(f, root)


def test_a_path_outside_the_root_degrades_to_its_name(tmp_path):
    """Not an error: an adapter handed a file elsewhere should still
    describe itself, and the name is a smaller loss than no provenance."""
    other = tmp_path / "somewhere" / "else" / "odd.csv"
    other.parent.mkdir(parents=True)
    other.write_text("x", encoding="utf-8")
    assert paths.portable(other, tmp_path / "store") == "odd.csv"


def test_the_root_itself_is_named_as_the_root(tmp_path):
    assert paths.portable(tmp_path, tmp_path) == "<data_root>"


def test_a_path_that_does_not_exist_is_still_described(tmp_path):
    """Provenance is written about files that were read, but a describe()
    call on a misconfigured adapter must not raise."""
    got = paths.portable(tmp_path / "store" / "missing.csv", tmp_path / "store")
    assert got == "<data_root>/missing.csv"


@pytest.mark.parametrize("p", [
    "C:/Users/someone/data/x.csv",
    "/home/someone/data/x.csv",
])
def test_nothing_it_returns_looks_like_an_absolute_path(p, tmp_path):
    assert not ABSOLUTE.search(paths.portable(p, tmp_path))


# --------------------------------------------------------------------------- #
# the adapters that publish
# --------------------------------------------------------------------------- #

def _strings(o, trail=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _strings(v, f"{trail}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _strings(v, f"{trail}[{i}]")
    elif isinstance(o, str):
        yield trail, o


def test_the_guntersville_adapter_publishes_no_absolute_path():
    from guntersville.sources import TaildeckSource
    d = TaildeckSource().describe()
    bad = [(k, v) for k, v in _strings(d) if ABSOLUTE.search(v)]
    assert not bad, f"absolute paths in a published dict: {bad}"


def test_the_guntersville_adapter_still_says_which_files():
    """Stripping the prefix must not strip the information. The fingerprint
    identifies the record; `sources` says which files under the root it was
    built from, and that is still answerable."""
    from guntersville.sources import TaildeckSource
    d = TaildeckSource().describe()
    assert set(d["sources"]) == {"reservoir", "met", "depth_temps", "target"}
    for k, v in d["sources"].items():
        assert v.endswith(".csv"), (k, v)


def test_the_appliances_adapter_publishes_no_absolute_path():
    import sys
    sys.path.insert(0, str(ROOT / "framework"))
    from examples.appliances.sources import AppliancesSource
    d = AppliancesSource().describe()
    bad = [(k, v) for k, v in _strings(d) if ABSOLUTE.search(v)]
    assert not bad, f"absolute paths in a published dict: {bad}"
    assert d["path"].endswith("energydata_complete.csv")


def test_the_home_directory_of_whoever_runs_this_is_not_in_either_dict():
    """The general rule, stated directly rather than inferred from a regex:
    whatever this machine calls home must not appear."""
    import sys
    sys.path.insert(0, str(ROOT / "framework"))
    from guntersville.sources import TaildeckSource
    from examples.appliances.sources import AppliancesSource
    home = str(Path.home())
    for d in (TaildeckSource().describe(), AppliancesSource().describe()):
        hits = [(k, v) for k, v in _strings(d) if home in v]
        assert not hits, hits
