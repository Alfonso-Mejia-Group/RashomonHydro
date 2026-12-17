"""A threshold needs an interval, and the interval needed the right block.

AUDIT section 5 carried three counts -- candidates inside the acceptance
boundary, outside it, straddling it -- under a note promising they would be
recomputed by the next dashboard export. Two exports later they had not
been, because nothing read an interval against the boundary. A Rashomon set
is DEFINED by a threshold, so a page reporting point estimates against that
threshold reports a decision it has not shown it can make.

Building the comparison turned up why it had been easy to leave: the
interval it reads was itself wrong. `block_bootstrap` kept the lag-1 block
length that `_act` replaced in the other two bootstraps -- its own docstring
named "both bootstraps below" and this was the third -- and script 13 held a
second copy of the same function, so a correction applied to the library
reached neither.
"""
from pathlib import Path

import numpy as np
import pytest

from rashomon import uncertainty as unc

ROOT = Path(__file__).resolve().parents[1]


def ar1(n, a, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = a * out[i - 1] + e[i]
    return out * scale


# --------------------------------------------------------------------------- #
# the classifier
# --------------------------------------------------------------------------- #

def test_an_interval_wholly_under_the_threshold_is_inside():
    assert unc.acceptance_verdict(0.5, 0.9, 1.5) == "inside"


def test_an_interval_wholly_over_the_threshold_is_outside():
    # sqrt(1.5) = 1.2247
    assert unc.acceptance_verdict(1.4, 1.9, 1.5) == "outside"


def test_an_interval_spanning_the_threshold_straddles():
    assert unc.acceptance_verdict(1.0, 1.5, 1.5) == "straddles"


def test_the_criterion_is_read_on_mse_not_on_rmse():
    """An RMSE of 1.22 passes MSE <= 1.5 and fails MSE <= 1.0. Comparing the
    interval against the raw acceptance number instead of its root would get
    both of these wrong."""
    assert unc.acceptance_verdict(1.20, 1.22, 1.5) == "inside"
    assert unc.acceptance_verdict(1.20, 1.22, 1.0) == "outside"


def test_the_boundary_itself_belongs_to_the_set():
    """The criterion is MSE <= acceptance, so an interval ending exactly on
    the boundary is entirely within it."""
    thr = 1.5 ** 0.5
    assert unc.acceptance_verdict(0.9, thr, 1.5) == "inside"


def test_an_interval_starting_on_the_boundary_straddles():
    """Not symmetric with the test above, and deliberately: an interval
    STARTING on the boundary contains a point that satisfies `<=`, so the
    evidence does not place it outside."""
    thr = 1.5 ** 0.5
    assert unc.acceptance_verdict(thr, 2.0, 1.5) == "straddles"


# --------------------------------------------------------------------------- #
# the block length the classifier depends on
# --------------------------------------------------------------------------- #

def test_the_block_comes_from_the_squared_error_not_the_lag_one_rule():
    err = ar1(4000, 0.95, seed=3)
    out = unc.block_bootstrap(err, draws=200)
    act = unc._act(err ** 2)
    expected = int(min(max(round(unc._BLOCK_FACTOR * act), unc._BLOCK_FLOOR_HOURLY),
                       max(len(err) // 8, unc._BLOCK_FLOOR_HOURLY)))
    assert out["block"] == expected

    a1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    tau = -1.0 / np.log(abs(a1))
    lag1_block = int(min(max(3.0 * tau, 10), max(len(err) // 8, 10)))
    assert out["block"] != lag1_block, (
        "the lag-1 rule and the ACT rule agree here, so this test cannot "
        "tell whether the fix is in place -- pick a harder series")


def test_the_autocorrelation_time_is_reported():
    """A reader shown an interval is entitled to the number that set its
    width, and `acf1` alone no longer is that number."""
    out = unc.block_bootstrap(ar1(2000, 0.9, seed=1), draws=200)
    assert out["act"] > 1.0
    assert out["n_eff"] == int(round(out["n"] / out["act"]))


def test_acf1_is_still_reported_even_though_it_no_longer_sets_the_block():
    out = unc.block_bootstrap(ar1(2000, 0.9, seed=1), draws=200)
    assert 0.0 < out["acf1"] < 1.0


def test_a_more_correlated_series_gets_a_longer_block():
    lo = unc.block_bootstrap(ar1(4000, 0.30, seed=2), draws=200)
    hi = unc.block_bootstrap(ar1(4000, 0.96, seed=2), draws=200)
    assert hi["block"] > lo["block"]
    assert hi["n_eff"] < lo["n_eff"]


def test_a_correlated_series_gets_a_wider_interval_than_an_independent_one():
    """The property the whole routine exists for, stated as an assertion."""
    ind = unc.block_bootstrap(ar1(4000, 0.0, seed=5), draws=400)
    dep = unc.block_bootstrap(ar1(4000, 0.95, seed=5), draws=400)
    assert (dep["rmse_hi"] - dep["rmse_lo"]) > (ind["rmse_hi"] - ind["rmse_lo"])


# --------------------------------------------------------------------------- #
# and only one of it
# --------------------------------------------------------------------------- #

def test_there_is_exactly_one_block_bootstrap_in_the_tree():
    """Script 13 used to define its own copy. Two implementations of one
    statistical routine is two places for a correction to be applied to one
    of, which is exactly what happened to the block length."""
    defs = []
    for p in list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "src").rglob("*.py")):
        if "def block_bootstrap" in p.read_text(encoding="utf-8"):
            defs.append(p.relative_to(ROOT).as_posix())
    assert defs == ["src/rashomon/uncertainty.py"], defs


# --------------------------------------------------------------------------- #
# the interval is exported for everything, the trace only for what is drawn
# --------------------------------------------------------------------------- #

def _series():
    import json
    p = ROOT / "dashboard" / "data" / "series.json"
    if not p.exists():
        pytest.skip("series.json not exported")
    return json.loads(p.read_text(encoding="utf8"))


def test_every_candidate_carries_an_interval():
    """The first version of this measured 47 of 416 -- the candidates that
    reached a top 5 somewhere, which is to say the strong ones -- and found
    nothing outside the boundary. Of course it did."""
    import json
    s = _series()
    bench = json.loads((ROOT / "dashboard" / "data" / "bench.json")
                       .read_text(encoding="utf8"))
    n_cands = len(bench["uses"]["simulation"]["candidates"])
    traced = {e["model_id"] for e in s["series"]["simulation"].values()}
    bare = set(s["intervals"]["simulation"])
    assert len(traced | bare) == n_cands
    assert not (traced & bare), "a candidate is in both halves"


def test_the_bare_records_carry_an_interval_and_no_trace():
    s = _series()
    for mid, rec in list(s["intervals"]["simulation"].items())[:40]:
        assert "select_ci" in rec, mid
        assert "select" not in rec and "holdout" not in rec, (
            f"{mid} carries a trace in the interval-only half, which is the "
            f"12 MB page this split exists to avoid")


def test_the_traced_records_still_carry_their_arrays():
    """The split must not have cost the plot anything."""
    s = _series()
    for e in list(s["series"]["simulation"].values())[:10]:
        assert e.get("select"), e["model_id"]
        assert e.get("select_ci"), e["model_id"]


def test_the_published_counts_agree_with_the_verdicts():
    import json
    bench = json.loads((ROOT / "dashboard" / "data" / "bench.json")
                       .read_text(encoding="utf8"))
    half = bench["uses"]["simulation"]
    summary = half.get("acceptance_intervals")
    if not summary:
        pytest.skip("script 20 has not been run")
    from collections import Counter
    got = Counter(c["in_rashomon_set"]["verdict"]
                  for c in half["candidates"] if c.get("in_rashomon_set"))
    for k in ("inside", "outside", "straddles"):
        assert summary[k] == got[k], k


def test_no_candidate_is_placed_on_the_wrong_side_by_its_point_estimate():
    """Not a property of the code -- a property of this record, asserted so
    that it is noticed if a later run breaks it. A point estimate inside the
    boundary whose interval lies wholly outside would mean the ranking and
    the evidence disagree about membership, which is a finding, not a nit."""
    import json
    bench = json.loads((ROOT / "dashboard" / "data" / "bench.json")
                       .read_text(encoding="utf8"))
    half = bench["uses"]["simulation"]
    if not half.get("acceptance_intervals"):
        pytest.skip("script 20 has not been run")
    thr = float(half["acceptance_intervals"]["acceptance_mse"]) ** 0.5
    bad = [c["model_id"] for c in half["candidates"]
           if (v := c.get("in_rashomon_set"))
           and ((v["rmse"] <= thr and v["verdict"] == "outside")
                or (v["rmse"] > thr and v["verdict"] == "inside"))]
    assert not bad, bad
