"""M1. A checkout without the reservoir data must SKIP, not fail.

Two guards exist so that someone cloning this repository sees a working
framework rather than a broken one, and both were defeated by the same
language detail. The adapters announce absent data by raising `SystemExit`,
deliberately, so the CLI stops with a sentence a reader can act on instead
of a traceback ending in a CSV filename they have never heard of. But
`SystemExit` derives from `BaseException`, not `Exception`, precisely so
that `except Exception` cannot swallow a process exit.

So `conftest.has_data` -- written to make the data-gated tests skip -- let
the exit sail through, and a fresh clone opened with three red tests. And
`verify_examples.py`, whose `SKIP` branch names `guntersville-taildeck` as
optional, died on the FIRST example and never reached the two that do run.
The message it died printing recommends running them.

`has_data` was fixed in 86bf2b4. This file holds both ends down.

The third part of M1 was a test that could not fail --
`test_apply_embargo_takes_from_the_earlier_side` compared an expression
with itself -- so `test_no_assertion_compares_an_expression_with_itself`
below checks the whole suite for the shape rather than that one line.
"""
import ast
import io
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# The guards
# --------------------------------------------------------------------------- #

def test_has_data_survives_a_system_exit():
    """The specific hole: an adapter that exits must read as 'no data'."""
    from conftest import has_data
    import rashomon.registry as reg

    real = reg.resolve_datasource

    def exits(*a, **k):
        raise SystemExit("the record is not present")

    reg.resolve_datasource = exits
    try:
        assert has_data("guntersville") is False
    finally:
        reg.resolve_datasource = real


def test_has_data_still_lets_an_interrupt_through():
    """Caught as a pair, not as BaseException. A KeyboardInterrupt during a
    slow load means stop, not 'this example has no data'."""
    from conftest import has_data
    import rashomon.registry as reg

    real = reg.resolve_datasource

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    reg.resolve_datasource = interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            has_data("guntersville")
    finally:
        reg.resolve_datasource = real


def test_verify_examples_reaches_every_example_without_data(tmp_path):
    """The end-to-end claim, run as a subprocess against an empty data root.

    Asserting on the summary line rather than the exit code: the point is
    that the two shipping examples were CHECKED, not merely that nothing
    crashed.
    """
    env = {**dict(__import__("os").environ),
           "RASHOMON_DATA_ROOT": str(tmp_path),
           "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, str(ROOT / "framework" /
                                            "verify_examples.py")],
                       capture_output=True, text=True, env=env, timeout=600)
    out = r.stdout
    assert "building.yaml" in out, out[-3000:]
    assert "appliances.yaml" in out, out[-3000:]
    assert "PASS" in out and "skipped" in out, out[-3000:]
    assert r.returncode == 0, out[-3000:]


# --------------------------------------------------------------------------- #
# The shape, not the instance
# --------------------------------------------------------------------------- #

def test_no_assertion_compares_an_expression_with_itself():
    """`assert x == x` passes whatever x is -- unless x is NaN, which is a
    real check written so that it reads, and scans, as a mistake. Both are
    worth refusing: use `math.isnan` / `pd.notna` and say what is meant.
    """
    offenders = []
    for path in sorted((ROOT / "tests").glob("*.py")):
        tree = ast.parse(io.open(path, encoding="utf8").read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            t = node.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1:
                left = ast.unparse(t.left)
                right = ast.unparse(t.comparators[0])
                if left == right:
                    offenders.append(
                        f"{path.name}:{node.lineno}  {left} "
                        f"{type(t.ops[0]).__name__} {right}")
    assert not offenders, "self-comparing assertions:\n  " + "\n  ".join(offenders)
