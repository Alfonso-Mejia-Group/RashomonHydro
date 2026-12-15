"""Documentation claims that a machine can check.

The review's documentation block was thirteen separate wrong sentences, and
they were wrong in two different ways.

Most were prose that outlived its code: a scope note saying the forecast half
was not in the manifest schema when it is, a runner named `run_manifest.py`
that is `cli.py`, "under a minute" for an example measured at 1 h 57 min.
Prose like that cannot be asserted, only reread.

But four of them WERE mechanical, and a machine would have caught every one
the day it broke. Those are here. The dev page's module list is the sharpest:
it had drifted four modules behind `dashboard/src/js/`, and `build.py` globs
the directory, so the built page was always right and only the page a
developer actually looks at was wrong.
"""

import io
import pathlib
import re

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# The dev page and the built page load the same modules
# --------------------------------------------------------------------------- #

def _dev_page_modules():
    html = io.open(ROOT / "dashboard" / "src" / "index.html",
                   encoding="utf8").read()
    return re.findall(r'<script src="js/([^"]+)"></script>', html)


def _modules_on_disk():
    return sorted(p.name for p in (ROOT / "dashboard" / "src" / "js").glob("*.js"))


def test_the_dev_page_loads_every_module_the_built_page_does():
    """`build.py` globs the directory; index.html lists them by hand.

    A module added to the directory reaches the built page automatically and
    the dev page never, so the two diverge silently and only the developer
    sees the broken one.
    """
    listed, disk = _dev_page_modules(), _modules_on_disk()
    assert listed == disk, (
        f"dev page is missing {[m for m in disk if m not in listed]} and "
        f"lists {[m for m in listed if m not in disk]} that do not exist")


def test_the_modules_are_loaded_in_filename_order():
    """`build.py` concatenates in sorted order and the files are numbered to
    make that the dependency order. A hand-written list can get it wrong."""
    listed = _dev_page_modules()
    assert listed == sorted(listed)


# --------------------------------------------------------------------------- #
# The runner is called what the docs call it
# --------------------------------------------------------------------------- #

#: The audit trail is EXEMPT, and that is the point rather than a loophole.
#:
#: `docs/` records what used to be true -- AUDIT item 13 has to be able to
#: write the sentence "the runner was named `run_manifest.py` in four places"
#: in order to say it was wrong. A probe that forbids a string cannot tell
#: USING a wrong name from RECORDING that it was wrong, so it is pointed at
#: the files a reader would act on: code, and the READMEs that instruct.
#:
#: This test failed on its own first full run for exactly that reason.
_HISTORY = ("docs",)


def test_nothing_refers_to_a_runner_that_does_not_exist():
    """`run_manifest.py` was named in four places and has never existed."""
    offenders = []
    for pat in ("*.md", "*.py"):
        for path in list(ROOT.glob(pat)) + list(ROOT.rglob(f"**/{pat}")):
            if "__pycache__" in str(path) or ".git" in path.parts:
                continue
            if path.name == pathlib.Path(__file__).name:
                continue
            rel = path.relative_to(ROOT)
            if rel.parts and rel.parts[0] in _HISTORY:
                continue
            try:
                text = io.open(path, encoding="utf8", errors="replace").read()
            except OSError:                                  # pragma: no cover
                continue
            if "run_manifest.py" in text:
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"run_manifest.py does not exist; named in {offenders}"


# --------------------------------------------------------------------------- #
# Two examples described as different references
# --------------------------------------------------------------------------- #

def test_the_two_examples_reference_baselines_are_the_same_algorithm():
    """The building example's was called `same_hour_last_week` and the
    appliances example's `weekday_hour_profile`, and the pages presented them
    as different modelling choices. They agree on every row.

    This is the probe that makes the rename honest: if someone later gives
    the building example a real lookback, this fails and the docs saying
    "identical algorithm" have to change with it.
    """
    import importlib
    b = importlib.import_module("framework.examples.building.metrics")
    a = importlib.import_module("framework.examples.appliances.metrics")

    # The trend is QUADRATIC on purpose. With a linear trend and a whole
    # number of weeks, a (weekday, hour) cell holds equally spaced points
    # whose mean IS the midpoint -- which is the very row a 168-hour
    # lookback returns, so the two algorithms agree exactly and this probe
    # cannot tell them apart. It was written that way, and a reversion
    # control caught it: breaking the reference into a real lookback failed
    # the probe below and left this one green.
    idx = pd.date_range("2024-01-01", periods=24 * 21, freq="h", tz="UTC")
    rng = pd.Series(range(len(idx)))
    train = pd.DataFrame({
        "timestamp": idx,
        "y": ((rng % 24) * 1.7 + (pd.Series(idx.dayofweek.values) * 3.0)
              + (rng ** 2) * 0.0004),
    })
    score = train.iloc[-48:].reset_index(drop=True)

    bf = b.weekday_hour_mean(train, "y")(score)
    af = a.weekday_hour_profile(train, "y")(score)
    assert bf.shape == af.shape
    assert pd.Series(bf).sub(pd.Series(af)).abs().max() < 1e-12, (
        "the two references no longer agree; the docs claim they are the "
        "same algorithm")


def test_the_building_reference_is_not_a_lookback():
    """The name said "last week". A one-week lookback and a mean over all
    past weeks differ whenever there is a trend, so a trending series
    separates them."""
    import importlib
    b = importlib.import_module("framework.examples.building.metrics")

    idx = pd.date_range("2024-01-01", periods=24 * 28, freq="h", tz="UTC")
    train = pd.DataFrame({"timestamp": idx,
                          "y": [float(i) * float(i) * 0.0004
                                for i in range(len(idx))]})
    score = train.iloc[-24:].reset_index(drop=True)
    got = b.weekday_hour_mean(train, "y")(score)

    # A true one-week lookback would return the value exactly 168 rows back.
    lookback = train["y"].to_numpy()[-24 - 168:-168]
    assert abs(float(pd.Series(got).sub(pd.Series(lookback)).abs().mean())) > 1.0, (
        "this now behaves like a lookback; the name and docs say it is a mean")


# --------------------------------------------------------------------------- #
# A checksum that is computed and then compared
# --------------------------------------------------------------------------- #

def test_the_fetched_dataset_digest_is_compared_and_not_just_printed():
    """"Checked rather than trusted" sat above a sha256 that was printed and
    discarded. A substituted file of the same length passed."""
    src = io.open(ROOT / "framework" / "examples" / "appliances" /
                  "fetch_data.py", encoding="utf8").read()
    assert "EXPECTED_SHA256" in src, "the expected digest is not declared"
    assert re.search(r"digest\s*!=\s*EXPECTED_SHA256", src), (
        "the digest is computed but never compared")


def test_the_declared_digest_is_a_sha256():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_fd", ROOT / "framework" / "examples" / "appliances" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert re.fullmatch(r"[0-9a-f]{64}", mod.EXPECTED_SHA256), (
        f"not a sha256: {mod.EXPECTED_SHA256!r}")


def test_the_digest_matches_the_shipped_dataset_when_it_is_present():
    import hashlib
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_fd2", ROOT / "framework" / "examples" / "appliances" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = mod.DEST / mod.MEMBER
    if not path.exists():
        pytest.skip("the appliances CSV has not been fetched here")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == mod.EXPECTED_SHA256
