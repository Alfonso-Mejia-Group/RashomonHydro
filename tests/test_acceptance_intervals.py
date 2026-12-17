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
