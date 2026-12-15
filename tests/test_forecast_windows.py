"""Which rows the reservoir forecast bench may fit its reference on, and
which origins each of its windows may score (review finding C3).

The framework's half of C3 is probed in `test_leakage.py`, against the
manifest runner. This is the Guntersville half: the exporter in
`scripts/15_export_forecast_bench.py` and the two scripts that re-derive its
windows, which between them produce every forecast number in the paper.

The script is loaded by path rather than imported, because it is a script;
scripts 16 and 17 load it the same way, which is what makes its constants
the single source of the windows rather than three copies.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from rashomon import forecasting as fx

TZ = "UTC"
HORIZON = 384


@pytest.fixture(scope="module")
def bench15():
    spec = importlib.util.spec_from_file_location(
        "bench15", ROOT / "scripts" / "15_export_forecast_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def lead_frame():
    """A lead-resolved frame shaped like the archive's: one row per
    (analysis_time, lead_hour), carrying the hour it verifies against."""
    origins = pd.date_range("2023-05-01", "2023-08-01", freq="6h", tz=TZ)
    blocks = []
    for o in origins:
        lead = np.arange(3, HORIZON + 1, 3, dtype="float64")
        vt = o + pd.to_timedelta(lead, "h")
        blocks.append(pd.DataFrame({
            "analysis_time": o, "lead_hour": lead, "valid_time": vt,
            # Distinct per hour, so a leaked row is identifiable as itself.
            "TW": 20.0 + vt.dayofyear + vt.hour / 100.0}))
    return pd.concat(blocks, ignore_index=True)


CUT = pd.Timestamp("2023-07-01", tz=TZ)


def test_the_reference_is_fitted_on_nothing_it_will_score(bench15, lead_frame):
    """THE C3 probe for the reservoir bench."""
    kept = bench15.reference_training_rows(lead_frame, CUT)
    assert len(kept), "the fixture must leave something to fit on"
    assert kept["valid_time"].max() < CUT


def test_the_old_rule_reached_a_fortnight_past_the_boundary(bench15, lead_frame):
    """The control, and the measurement of what was wrong.

    Without this the test above passes against a fixture whose rows all
    verify early anyway, and says nothing.
    """
    old = lead_frame[lead_frame["analysis_time"] < CUT]
    assert old["valid_time"].max() >= CUT + pd.Timedelta(hours=HORIZON - 24), (
        "the fixture does not reproduce the shape of the defect")
    # And what it carried in: hours of truth from inside the scored window.
    leaked = old[old["valid_time"] >= CUT]
    assert len(leaked) > 0
    assert set(leaked["valid_time"]) - set(
        bench15.reference_training_rows(lead_frame, CUT)["valid_time"])


def test_the_two_bench_windows_cannot_overlap(bench15):
    """The bench's own constants, put through the shared rule.

    Scripts 16 and 17 read these three timestamps off this module, so an
    overlap here would be an overlap in the verdicts and the lead figure too.
    """
    assert bench15.SELECT_START < bench15.TEST_START < bench15.TEST_END
    # Origins spanning BOTH windows, or the comparison below never runs.
    origins = pd.date_range(bench15.SELECT_START, bench15.TEST_END,
                            freq="6h", tz=TZ)
    win = fx.split_origins(
        origins, HORIZON,
        {"select": (bench15.SELECT_START, bench15.TEST_START),
         "holdout": (bench15.TEST_START, bench15.TEST_END)})
    assert win["select"] and win["holdout"]
    reach = pd.Timedelta(hours=HORIZON)
    assert max(win["select"]) + reach <= min(win["holdout"])


def test_the_hold_out_stops_where_the_gage_does(bench15):
    """The bench's test window ends at the gage step, and the forecast half
    reads that boundary now instead of running a month past it."""
    assert bench15.TEST_END == pd.Timestamp("2024-09-15", tz=TZ)
    late = pd.date_range("2024-08-20", "2024-09-20", freq="6h", tz=TZ)
    got = fx.split_origins(late, HORIZON,
                           {"holdout": (bench15.TEST_START,
                                        bench15.TEST_END)})["holdout"]
    assert got, "an empty result would satisfy the next line saying nothing"
    assert len(got) < len(late), "something has to have been cut"
    assert all(t + pd.Timedelta(hours=HORIZON) < bench15.TEST_END for t in got)
