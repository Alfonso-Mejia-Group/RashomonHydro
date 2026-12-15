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

import math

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
    assert "rows_verified" in res.attrs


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


# --------------------------------------------------------------------------- #
# What the row-completeness figure is called (AUDIT item 4)
# --------------------------------------------------------------------------- #

def test_row_completeness_is_not_called_coverage(record):
    """Two different questions must not share a word in one payload.

    `measured_coverage` on the simulation half is the fraction of
    observations inside a nominal 95% band. This is the fraction of
    (origin, lead) rows that had a verifying observation at all. A reader
    who sees "coverage 0.84" on a forecast row and thinks the band is badly
    calibrated has been misled by the key, not by the number.
    """
    origins = fx.operational_origins(record.date, 24, 48, 12)[:4]
    f = fx.build_frame(record, "date", "y", origins, 12)
    res = fx.backtest(_Persistence(), f, [], origins, target="y")
    assert "rows_verified" in res.attrs
    assert "coverage" not in res.attrs, (
        "the old spelling must not linger beside the new one")


# --------------------------------------------------------------------------- #
# Auditability on the forecast half (AUDIT item 7)
# --------------------------------------------------------------------------- #

class _Card:
    """A model card, reduced to the one thing the metrics need."""

    def __init__(self, factory):
        self.factory = factory


class _Arch:
    def __init__(self, n_models=1, **declared):
        self.n_models = n_models
        for k, v in declared.items():
            setattr(self, k, v)


def _ridge_card():
    from sklearn.linear_model import Ridge
    return _Card(lambda: Ridge())


def test_a_fitting_architecture_takes_its_auditability_from_the_card():
    """Neither metric needs a fit -- both are judgements about the family."""
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    out = _forecast_auditability(_Arch(n_models=1), _ridge_card(), 1, 8)
    assert out["reproducibility"] == 1.0
    assert 0.0 < out["structural_transparency"] <= 1.0


def test_an_architecture_that_fits_nothing_gets_nothing_from_the_card():
    """The runner crosses every architecture with every learner.

    `Ridge/persistence` and `Huber/persistence` are the same model, because
    persistence ignores the learner. Reading the card would credit a
    zero-parameter rule with Ridge's transparency and give one model two
    scores.
    """
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    out = _forecast_auditability(_Arch(n_models=0), _ridge_card(), 0, 8)
    # `x != x` is the NaN idiom and it worked, but it reads as a mistake and
    # scans as one (review M1). NaN is the whole claim here -- an abstention,
    # not a score -- so it is worth saying in words.
    assert math.isnan(out["reproducibility"]), "NaN, not a guess"
    assert math.isnan(out["structural_transparency"])


def test_crossing_one_rule_with_two_learners_scores_it_identically():
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    from sklearn.linear_model import HuberRegressor, Ridge
    a = _forecast_auditability(_Arch(n_models=0), _Card(lambda: Ridge()), 0, 8)
    b = _forecast_auditability(_Arch(n_models=0),
                               _Card(lambda: HuberRegressor()), 0, 8)
    assert a == b or all(v != v for v in list(a.values()) + list(b.values()))


def test_an_architecture_may_declare_what_it_knows_about_itself():
    """`assigned_per_family` is the sanctioned route, not a workaround."""
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    out = _forecast_auditability(
        _Arch(n_models=0, reproducibility=1.0, structural_transparency=1.0),
        None, 0, 8)
    assert out == {"reproducibility": 1.0, "structural_transparency": 1.0}


def test_a_declaration_beats_the_card():
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    out = _forecast_auditability(_Arch(n_models=1, reproducibility=0.25),
                                 _ridge_card(), 1, 8)
    assert out["reproducibility"] == 0.25, "the architecture knows best"
    assert out["structural_transparency"] > 0, "the undeclared one still falls back"


def test_feature_attribution_is_left_unmeasured_rather_than_invented():
    """A rolling-origin backtest has one fitted model per refit, not one.

    The last is a defensible choice and so is none; filling the axis with a
    number is how an unmeasured quantity becomes a ranked one.
    """
    from rashomon.scoring import forecast_auditability as _forecast_auditability
    out = _forecast_auditability(_Arch(n_models=1), _ridge_card(), 1, 8)
    assert "feature_attribution" not in out


def test_a_card_that_cannot_be_built_does_not_take_the_run_down():
    from rashomon.scoring import forecast_auditability as _forecast_auditability

    def explode():
        raise RuntimeError("no estimator here")

    out = _forecast_auditability(_Arch(n_models=1), _Card(explode), 1, 8)
    assert all(v != v for v in out.values()), "unmeasured, not fatal"


def test_transparency_is_discounted_by_how_many_models_you_operate():
    """Nobody audits 384 fits.

    An exactly-attributable learner replicated across the horizon is not
    transparent in operation, and the count belongs on the auditability axis
    as well as the cost one -- the cost axis cannot reach the question a
    reader is actually asking about whether the thing can be read.
    """
    from rashomon.scoring import forecast_auditability
    one = forecast_auditability(_Arch(n_models=1), _ridge_card(), 1, 8)
    few = forecast_auditability(_Arch(n_models=8), _ridge_card(), 8, 8)
    many = forecast_auditability(_Arch(n_models=384), _ridge_card(), 384, 8)
    assert one["structural_transparency"] > few["structural_transparency"]
    assert few["structural_transparency"] > many["structural_transparency"]
    assert one["reproducibility"] == many["reproducibility"], (
        "replication does not make a deterministic learner less reproducible")


# --------------------------------------------------------------------------- #
# Which origins belong to which window (C3)
# --------------------------------------------------------------------------- #
#
# A rolling-origin backtest is out of sample at every origin, and that was
# taken -- here and in the Guntersville scripts -- as a reason not to split the
# origins at all. It is not one. Being out of sample protects ONE candidate's
# number; it says nothing about picking the best of fifty and then quoting that
# one's score. These pin the rule that replaced it.


def _origins(start="2023-01-01", days=120, every=6):
    idx = pd.date_range(start, periods=days * 24, freq="h", tz=TZ)
    return [t for t in idx if t.hour % every == 0]


def test_an_origin_joins_a_window_only_if_its_whole_horizon_lands_in_it():
    """Membership by issue time alone lets the ranked window reach forward."""
    o = _origins()
    lo = pd.Timestamp("2023-02-01", tz=TZ)
    hi = pd.Timestamp("2023-03-01", tz=TZ)
    got = fx.split_origins(o, 48, {"w": (lo, hi)})["w"]
    assert got
    assert min(got) >= lo
    # Strictly before: the windows are half-open, so an hour landing exactly
    # on `hi` is the next window's first hour, not this one's last.
    assert max(got) + pd.Timedelta(hours=48) < hi


def test_the_two_windows_share_no_verifying_hour():
    """THE point of the rule.

    At a long horizon the last origins of the selection window verify well
    inside the hold-out, so the truth that chose the winner and the truth that
    reports it are partly the same observations. Ranking is then measured, in
    part, on the block it is held out from.
    """
    cut = pd.Timestamp("2023-03-01", tz=TZ)
    win = fx.split_origins(
        _origins(), 72,
        {"select": (pd.Timestamp("2023-01-15", tz=TZ), cut),
         "holdout": (cut, pd.Timestamp("2023-04-15", tz=TZ))})
    assert win["select"] and win["holdout"]
    reach = pd.Timedelta(hours=72)
    assert max(win["select"]) + reach <= cut <= min(win["holdout"])


def test_the_hold_out_gets_an_upper_bound_it_never_had():
    """`t >= TEST_START` alone ran sixteen days past the end of the record's
    usable part, verifying against a gage the project documents as broken."""
    o = _origins()
    end = pd.Timestamp("2023-03-01", tz=TZ)
    unbounded = [t for t in o if t >= pd.Timestamp("2023-02-01", tz=TZ)]
    got = fx.split_origins(o, 96, {"w": (pd.Timestamp("2023-02-01", tz=TZ),
                                         end)})["w"]
    assert len(got) < len(unbounded)
    assert all(t + pd.Timedelta(hours=96) < end for t in got)


def test_a_window_too_narrow_for_one_horizon_comes_back_empty():
    """Empty, not full. A silently unbounded window is how this got missed."""
    o = _origins()
    got = fx.split_origins(o, 24 * 30, {"w": (
        pd.Timestamp("2023-02-01", tz=TZ),
        pd.Timestamp("2023-02-10", tz=TZ))})["w"]
    assert got == []


def test_an_open_bound_is_honoured_on_either_side():
    o = _origins()
    win = fx.split_origins(o, 24, {"from": (pd.Timestamp("2023-03-01", tz=TZ),
                                            None),
                                   "until": (None,
                                             pd.Timestamp("2023-02-01", tz=TZ))})
    assert min(win["from"]) >= pd.Timestamp("2023-03-01", tz=TZ)
    assert max(win["from"]) == max(o)
    assert max(win["until"]) + pd.Timedelta(hours=24) < pd.Timestamp(
        "2023-02-01", tz=TZ)
