"""The building example's trap has to be a trap, and the ranking has to see it.

This example exists to show the one thing a leaderboard cannot: that the most
accurate model is sometimes the wrong one. It does that with `badge_count`, a
door-badge reader that is genuinely informative and then stops meaning what it
meant. Two separate things have to hold for that demonstration to be worth
anything, and until December 2026 neither did (review finding C4).

The sensor has to ADD something. It was `180 * occupied + noise`, a noisy copy
of a column sitting in the same feature set, so the two sets it is meant to
separate were separated by nothing and the measured accuracy gap -- 0.318
against 0.315 -- was noise read as a result.

The break has to fall where the RANKING LOOKS. `drift_robustness` is measured
on the window the ranking reads, which is `select`; the break was at
2023-10-01, inside the held-out window, so every ranked row saw an intact
sensor. Drift came out the same to five decimals for the honest feature set
and the trap, and `ExtraTrees - with_badge` won the bench built to reject it.

Neither defect is visible from reading the example's prose, which asserted
both properties confidently. They are visible from measuring, so these
measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import MANIFESTS
from framework.examples.building.sources import (
    BADGE_BREAK, OCCUPANCY_DAY_SD, BuildingSource)
from rashomon import scoring as sc

TZ = "America/New_York"
HONEST = ["oat", "rh", "ghi", "occupancy_schedule"]
TRAP = HONEST + ["badge_count"]


def _forest():
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=40, random_state=0, n_jobs=-1)


@pytest.fixture(scope="module")
def windows():
    man = yaml.safe_load(MANIFESTS["building"].read_text(encoding="utf8"))
    return {k: pd.Timestamp(v, tz=TZ) for k, v in man["windows"].items()
            if k.endswith("_end")}


@pytest.fixture(scope="module")
def parts(windows):
    f = BuildingSource().load().dropna(subset=["kw"])
    t = f["timestamp"]
    return {
        "train": f[t < windows["train_end"]],
        "select": f[(t >= windows["train_end"]) & (t < windows["select_end"])],
        "holdout": f[(t >= windows["select_end"]) & (t < windows["test_end"])],
    }


def _rmse(train, test, cols):
    m = _forest().fit(train[cols], train["kw"])
    return float(np.sqrt(np.mean((m.predict(test[cols]) - test["kw"]) ** 2)))


def _drift(train, test, cols):
    return sc.drift_robustness(_forest, train, test, cols, "kw",
                               date_col="timestamp")


# --------------------------------------------------------------------------- #
# The break has to be where the ranking looks
# --------------------------------------------------------------------------- #

def test_the_break_falls_inside_the_window_the_ranking_reads(windows):
    """Not the held-out one. `drift_robustness` is measured on `select`, so a
    break anywhere else is a liability no ranked number can report."""
    assert windows["train_end"] < BADGE_BREAK < windows["select_end"]


def test_the_break_is_part_way_through_rather_than_at_an_edge(windows):
    """At a window's start the sensor is simply wrong throughout and the model
    loses on accuracy alone, which needs no framework to notice."""
    span = windows["select_end"] - windows["train_end"]
    into = (BADGE_BREAK - windows["train_end"]) / span
    assert 0.5 < into < 0.95, f"the break sits {into:.0%} into the window"


def test_the_ranked_drift_score_collapses_for_the_trap(parts):
    """THE C4 probe.

    Ranked drift was identical to five decimals for these two feature sets.
    It has to separate them, on the window the ranking reads, or the example
    demonstrates nothing.
    """
    honest = _drift(parts["train"], parts["select"], HONEST)
    trap = _drift(parts["train"], parts["select"], TRAP)
    assert np.isfinite(honest) and np.isfinite(trap)
    assert trap < 0.85 * honest, (
        f"drift on select: trap {trap:.3f} against honest {honest:.3f} -- the "
        f"maintainability axis cannot see the regime change")


# --------------------------------------------------------------------------- #
# The sensor has to be worth having
# --------------------------------------------------------------------------- #

def test_the_badge_adds_information_the_calendar_does_not(parts):
    """Measured where the sensor is intact, so this is about the COLUMN and
    not about the break. A noisy multiple of a column already in the set --
    which is what this was -- scores the same to within noise."""
    pre = parts["select"][parts["select"]["timestamp"] < BADGE_BREAK]
    assert len(pre) > 500
    honest = _rmse(parts["train"], pre, HONEST)
    trap = _rmse(parts["train"], pre, TRAP)
    assert trap < 0.8 * honest, (
        f"before the break the badge buys {honest:.2f} -> {trap:.2f} kW RMSE; "
        f"a redundant column would buy nothing")


def test_the_trap_is_still_the_most_accurate_on_the_ranked_window(parts):
    """The temptation has to survive the break, or there is no trap: a model
    that loses on accuracy too is one any single-number leaderboard rejects."""
    assert (_rmse(parts["train"], parts["select"], TRAP)
            < _rmse(parts["train"], parts["select"], HONEST))


def test_and_is_the_worse_of_the_two_to_operate(parts):
    """The hold-out confirms the warning rather than carrying it."""
    honest = _rmse(parts["train"], parts["holdout"], HONEST)
    trap = _rmse(parts["train"], parts["holdout"], TRAP)
    assert trap > 1.5 * honest, (
        f"hold-out: trap {trap:.2f} against honest {honest:.2f} kW RMSE")


def test_the_schedule_is_a_calendar_and_nothing_else(parts):
    """It must be derivable from the clock alone, or it is a measurement
    wearing a calendar's name and the contrast with the badge is muddled."""
    f = parts["train"]
    key = (f["timestamp"].dt.dayofweek * 24 + f["timestamp"].dt.hour)
    spread = f.groupby(key)["occupancy_schedule"].nunique()
    assert spread.max() == 1, "the schedule varies within a (weekday, hour)"


def test_the_headcount_actually_departs_from_the_schedule(parts):
    """And the badge has to be measuring that departure rather than the
    schedule back again."""
    assert OCCUPANCY_DAY_SD > 0
    f = parts["train"]
    busy = f[f["occupancy_schedule"] > 0.9]
    implied = busy["badge_count"] / 180.0
    assert implied.std() > 0.1, (
        "at full schedule the badge barely varies, so it carries no headcount")
