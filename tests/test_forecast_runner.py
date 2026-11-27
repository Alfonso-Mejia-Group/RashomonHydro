"""The rolling-origin runner.

The sharpest test here is the self-consistency one: a persistence
ARCHITECTURE scored against a persistence REFERENCE must come out at
exactly zero skill. Nothing else in the forecast half is as easy to get
subtly wrong, and nothing else fails as quietly -- a reference that is
slightly staler or slightly stronger than it should be shifts every
candidate's skill in the same direction, so the ranking still looks
plausible and every number in it is wrong.

Two real bugs were caught by that one assertion. The reference's lookup
table was built from pre-origin history only, so it returned a single
constant for every valid time after the first origin; and the backtest
names its issue-time column `origin` while the reference protocol calls it
`analysis_time`, so persistence silently fell through to a one-step-ahead
oracle instead. Both inflated skill. Both scored 0.052 where zero was the
only honest answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import forecasting as fx
from rashomon import scoring as sc

TZ = "UTC"


@pytest.fixture
def record():
    """A smooth hourly series with a daily cycle and a slow trend."""
    idx = pd.date_range("2023-01-01", periods=24 * 90, freq="h", tz=TZ)
    h = np.arange(len(idx))
    val = 20 + 5 * np.sin(2 * np.pi * h / 24) + h * 0.002
    return pd.DataFrame({"date": idx, "y": val, "x": val * 0.5 + 1.0})


# --------------------------------------------------------------------------- #
# Origins
# --------------------------------------------------------------------------- #

def test_origins_respect_warmup_and_horizon(record):
    origins = fx.operational_origins(record.date, 6, warmup_hours=48,
                                     horizon_hours=24)
    assert origins
    assert min(origins) >= record.date.min() + pd.Timedelta(hours=48)
    assert max(origins) <= record.date.max() - pd.Timedelta(hours=24)


def test_origins_are_spaced_at_the_issue_interval(record):
    origins = fx.operational_origins(record.date, 6, 48, 24)
    assert all(t.hour % 6 == 0 for t in origins)


def test_too_short_a_record_yields_no_origins(record):
    assert fx.operational_origins(record.date.head(10), 6, 48, 24) == []


# --------------------------------------------------------------------------- #
# Frame construction
# --------------------------------------------------------------------------- #

def test_frame_has_one_row_per_origin_and_lead(record):
    origins = fx.operational_origins(record.date, 24, 48, 12)[:5]
    f = fx.build_frame(record, "date", "y", origins, horizon_hours=12)
    assert len(f) == 5 * 12
    assert set(["analysis_time", "valid_time", "lead_hour", "y",
                "anchor_obs"]) <= set(f.columns)
    assert f.lead_hour.min() == 1 and f.lead_hour.max() == 12


def test_anchor_is_the_observation_at_the_origin(record):
    origins = fx.operational_origins(record.date, 24, 48, 6)[:3]
    f = fx.build_frame(record, "date", "y", origins, horizon_hours=6)
    at = record.set_index("date")["y"]
    for o in origins:
        got = f[f.analysis_time == o].anchor_obs.unique()
        assert len(got) == 1
        assert got[0] == pytest.approx(float(at.loc[o]))


def test_valid_time_is_origin_plus_lead(record):
    origins = fx.operational_origins(record.date, 24, 48, 6)[:2]
    f = fx.build_frame(record, "date", "y", origins, horizon_hours=6)
    delta = (pd.DatetimeIndex(f.valid_time) -
             pd.DatetimeIndex(f.analysis_time)).total_seconds() / 3600
    assert np.allclose(delta, f.lead_hour.to_numpy())


def test_missing_truth_survives_as_nan_rather_than_vanishing(record):
    """A forecast that silently skips the hours it cannot verify is scored
    on an easier set than the one it would actually face."""
    holed = record.copy()
    origins = fx.operational_origins(holed.date, 24, 48, 24)[:6]
    # Punch the hole where those origins' horizons actually land. Holing a
    # stretch none of them reaches tests nothing, which is how the first
    # version of this passed for the wrong reason.
    reach = (holed.date >= origins[0]) & (
        holed.date <= origins[-1] + pd.Timedelta(hours=24))
    holed.loc[holed.index[reach][5:25], "y"] = np.nan
    f = fx.build_frame(holed, "date", "y", origins, horizon_hours=24)
    assert len(f) == 6 * 24
    assert f.y.isna().any()


def test_exog_is_only_carried_when_asked(record):
    origins = fx.operational_origins(record.date, 24, 48, 6)[:2]
    bare = fx.build_frame(record, "date", "y", origins, 6)
    assert "x" not in bare.columns
    with_x = fx.build_frame(record, "date", "y", origins, 6, exog=("x",),
                            perfect_forcing=True)
    assert "x" in with_x.columns
    assert with_x.attrs["perfect_forcing"] is True


# --------------------------------------------------------------------------- #
# The loop, and the invariant that matters
# --------------------------------------------------------------------------- #

class _Persistence:
    """Hold the issue-time observation flat. The floor."""
    name = "persistence"
    n_models = 0

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target):
        return self

    def predict(self, frame, features):
        return frame["anchor_obs"].to_numpy(dtype="float64")


def test_backtest_returns_one_row_per_origin_and_lead(record):
    origins = fx.operational_origins(record.date, 24, 48, 12)[:4]
    f = fx.build_frame(record, "date", "y", origins, 12)
    res = fx.backtest(_Persistence(), f, [], origins, target="y")
    assert set(["origin", "lead_hour", "valid_time", "predicted",
                "observed"]) <= set(res.columns)
    assert res.origin.nunique() <= 4
    assert "coverage" in res.attrs


def test_persistence_scores_exactly_zero_against_itself(record):
    """THE invariant. A reference even slightly staler or stronger than it
    claims shifts every candidate the same way, so the ranking still looks
    reasonable while every number in it is wrong."""
    origins = fx.operational_origins(record.date, 12, 72, 24)
    assert len(origins) > 20
    f = fx.build_frame(record, "date", "y", origins, horizon_hours=24)

    res = fx.backtest(_Persistence(), f, [], origins, target="y")
    assert not res.empty

    ref_fn = sc.persistence_baseline(record, "y", "date")
    ref = ref_fn(res.rename(columns={"valid_time": "date",
                                     "origin": "analysis_time"}))
    scored = fx.score_run(res, ref, bands=((0, 6), (6, 24)))
    assert scored["level_skill"] == pytest.approx(0.0, abs=1e-9)
    assert scored["rmse"] > 0


def test_a_perfect_forecast_scores_one(record):
    """The other end of the scale, so the metric is pinned at both."""
    origins = fx.operational_origins(record.date, 12, 72, 12)
    f = fx.build_frame(record, "date", "y", origins, horizon_hours=12)

    class Oracle(_Persistence):
        name = "oracle"

        def predict(self, frame, features):
            return frame["y"].to_numpy(dtype="float64")

    res = fx.backtest(Oracle(), f, [], origins, target="y")
    ref_fn = sc.persistence_baseline(record, "y", "date")
    ref = ref_fn(res.rename(columns={"valid_time": "date",
                                     "origin": "analysis_time"}))
    scored = fx.score_run(res, ref)
    assert scored["level_skill"] == pytest.approx(1.0, abs=1e-6)
    assert scored["rmse"] == pytest.approx(0.0, abs=1e-9)


def test_refit_every_reduces_the_number_of_fits(record):
    """Retraining is not free, and the cadence has to actually take effect."""
    origins = fx.operational_origins(record.date, 12, 72, 12)[:12]
    f = fx.build_frame(record, "date", "y", origins, 12)

    class Counting(_Persistence):
        fits = 0

        def fit(self, frame, features, target):
            type(self).fits += 1
            return self

    Counting.fits = 0
    fx.backtest(Counting(), f, [], origins, target="y", refit_every=1)
    every = Counting.fits
    Counting.fits = 0
    fx.backtest(Counting(), f, [], origins, target="y", refit_every=4)
    quarter = Counting.fits
    assert every > quarter >= 1


def test_errors_are_reported_by_lead_band():
    """On a RANDOM WALK, where persistence error genuinely grows with lead.

    The smooth fixture is the wrong shape for this: its 24-hour cycle means
    persistence error peaks at twelve hours and RECOVERS by twenty-four, so
    the last band comes out lower than the first and the assertion fails
    for a reason that says nothing about the code. A walk has no period to
    come back to.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=24 * 120, freq="h", tz=TZ)
    walk = 20 + np.cumsum(rng.normal(0, 0.3, len(idx)))
    rec = pd.DataFrame({"date": idx, "y": walk})

    origins = fx.operational_origins(rec.date, 12, 72, 24)
    f = fx.build_frame(rec, "date", "y", origins, 24)
    res = fx.backtest(_Persistence(), f, [], origins, target="y")
    ref_fn = sc.persistence_baseline(rec, "y", "date")
    ref = ref_fn(res.rename(columns={"valid_time": "date",
                                     "origin": "analysis_time"}))
    scored = fx.score_run(res, ref, bands=((0, 6), (6, 12), (12, 24)))
    assert set(scored["rmse_by_band"]) == {"0-6h", "6-12h", "12-24h"}
    assert (scored["rmse_by_band"]["0-6h"]
            < scored["rmse_by_band"]["6-12h"]
            < scored["rmse_by_band"]["12-24h"])
