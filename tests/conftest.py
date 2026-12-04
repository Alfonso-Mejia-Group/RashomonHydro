"""Shared fixtures and the one import path these tests need.

Why `src` goes on the path here rather than requiring an install: the tests
should run on a fresh clone, before anyone has decided whether to
`pip install -e .`. CI that has to install the package before it can tell
you the package is broken is CI that fails for the wrong reason.

A test that needs data the repository does not ship SKIPS rather than fails.
Neither the reservoir record nor the appliances CSV is committed -- the
first because it is large, the second because it is fetched on demand -- so
neither is present by default, and a red suite on a
clean clone teaches a contributor to ignore red suites.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

EXAMPLES = ROOT / "framework" / "examples"

MANIFESTS = {
    "guntersville": EXAMPLES / "guntersville.yaml",
    "building": EXAMPLES / "building" / "building.yaml",
    "appliances": EXAMPLES / "appliances" / "appliances.yaml",
}

#: Examples whose data is absent from a fresh clone. Keyed by manifest name
#: so a test can ask "is this one runnable here" without knowing why not.
NEEDS_DATA = {"guntersville", "appliances"}


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_data: requires an example's data, which is not "
                   "committed; skipped when absent")


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(params=sorted(MANIFESTS), scope="session")
def manifest_path(request) -> Path:
    """Every example manifest, one test invocation each.

    Parameterised rather than looped inside one test so a failure names the
    example that failed instead of the first one that did.
    """
    return MANIFESTS[request.param]


@pytest.fixture(scope="session")
def loaded(manifest_path):
    from rashomon import manifest as mf
    return mf.load(manifest_path)


def has_data(name: str) -> bool:
    """Whether an example's data is present in this checkout.

    SystemExit is caught explicitly, and that is the whole point of this
    function. Both adapters announce absent data by raising SystemExit --
    deliberately, so the CLI stops with a sentence a reader can act on
    instead of a traceback ending in a CSV filename they have never heard
    of. But SystemExit derives from BaseException, not Exception, exactly
    so that `except Exception` cannot swallow a process exit. So the guard
    written to make these tests SKIP sailed straight through the handler
    written to catch it, and a fresh clone opened with three red tests --
    the precise impression both guards exist to prevent.

    Caught as a pair rather than as BaseException: a KeyboardInterrupt
    during a slow load means stop, not "this example has no data".
    """
    if name not in NEEDS_DATA:
        return True
    from rashomon import manifest as mf, registry as reg
    try:
        man = mf.load(MANIFESTS[name])
        src = reg.resolve_datasource(man.adapter, man.adapter_params)
        src.load()
    except (Exception, SystemExit):
        return False
    return True
