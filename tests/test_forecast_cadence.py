"""M4. Forecast mechanics: the origin grid, the refit cadence, the search.

Three defects, each the same shape -- a quantity the caller ASKED for that
the code quietly delivered something else for, while still reporting the
asked-for value.

  * `operational_origins` spaced origins by `t.hour % interval == 0`, a rule
    that restarts at every midnight. It is only an even grid when the
    interval divides 24. A 7 h cadence ran 0, 7, 14, 21, 0 -- a 3 h gap once
    a day -- and every interval above 24 h collapsed to daily, so a 72 h
    cadence was scored at 24 h.

  * `backtest` chose refit origins by POSITION in the origins list. A refit
    due at an origin that then dropped out did not happen at the next origin
    either; it happened at the next multiple. Where the dropouts are
    periodic -- a forecast archive missing one cycle a day -- the refits
    stop entirely: measured, one fit covering all 164 remaining origins
    while the result still reported a four-origin cadence.

  * script 14 took `origins[:cap]`, the EARLIEST cap origins, so the design
    was chosen on the front of the record: 120 of 943 eligible, 29 days of
    one season against 235 days and eight months available.

And one found on the way: `--synthetic`, the mode the script's own docstring
offers for "checking the wiring", crashed for every anchored architecture
because the generated frame had no `anchor_obs` column.
"""
import ast
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from guntersville import forecast as gf                   # noqa: E402
from rashomon import forecasting as fx                    # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Every interval that divides a day. These are the configurations the
#: project has actually run, and none of their origins may move.
DIVIDES_24 = (1, 2, 3, 4, 6, 8, 12, 24)
#: Intervals the old rule got wrong, including three above a day.
DOES_NOT = (5, 7, 9, 10, 11, 13, 18, 30, 36, 48, 72)


def _old_rule(index, step, warmup_hours, horizon_hours):
    """`operational_origins` exactly as it stood before December 2026."""
    idx = pd.DatetimeIndex(pd.Series(index).dropna().sort_values().unique())
    if len(idx) == 0:
        return []
    first = idx[0] + pd.Timedelta(hours=warmup_hours)
    last = idx[-1] - pd.Timedelta(hours=horizon_hours)
    step = max(1, int(step))
    return [t for t in idx
            if first <= t <= last and t.hour % step == 0 and t.minute == 0]


def _gaps(origins):
    return (np.diff(pd.DatetimeIndex(origins)).astype("timedelta64[h]")
            .astype(int))


@pytest.fixture
def hourly():
    """Forty days of hourly stamps, tz-naive."""
    return pd.date_range("2022-01-01", periods=24 * 40, freq="1h")


# --------------------------------------------------------------------------- #
# The origin grid
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("step", DIVIDES_24 + DOES_NOT)
def test_origins_are_evenly_spaced_at_every_issue_interval(hourly, step):
    """The spacing IS the cadence. Nothing else about the number means
    anything if the gaps are not it."""
    origins = fx.operational_origins(hourly, step, warmup_hours=48,
                                     horizon_hours=48)
    assert len(origins) > 1, f"{step} h produced no grid to measure"
    assert set(_gaps(origins)) == {step}


@pytest.mark.parametrize("step", (30, 36, 48, 72))
def test_an_interval_longer_than_a_day_is_not_collapsed_to_daily(hourly, step):
    """`t.hour % 72 == 0` is true only at hour 0, so asking for a three-day
    cadence silently got a one-day one -- at three times the cost, and with
    every origin reported as if it were on the asked-for grid."""
    new = fx.operational_origins(hourly, step, 48, 48)
    old = _old_rule(hourly, step, 48, 48)
    assert set(_gaps(old)) == {24}, "the old rule should collapse to daily"
    assert set(_gaps(new)) == {step}
    assert len(new) < len(old)


@pytest.mark.parametrize("step", DIVIDES_24)
def test_an_interval_that_divides_a_day_keeps_every_origin_it_had(hourly, step):
    """The whole point of counting wall-clock hours rather than elapsed time:
    for every configuration this project has run, nothing moves."""
    assert (fx.operational_origins(hourly, step, 48, 48)
            == _old_rule(hourly, step, 48, 48))


@pytest.mark.parametrize("step", DIVIDES_24)
def test_nothing_moves_across_a_daylight_saving_change_either(step):
    """Spring forward, in the project's own timezone. An elapsed-hours grid
    would drift an hour here against the clock; the old rule did not, and
    neither may the new one."""
    idx = pd.date_range("2022-03-05", "2022-03-20", freq="1h",
                        tz="America/Chicago")
    assert (fx.operational_origins(idx, step, 48, 48)
            == _old_rule(idx, step, 48, 48))


def test_the_grid_does_not_move_when_the_warmup_changes(hourly):
    """Anchored on the record, not on the eligible window. A warm-up that
    re-phased the grid would make two runs of the same data incomparable."""
    short = fx.operational_origins(hourly, 7, 48, 48)
    long_ = fx.operational_origins(hourly, 7, 130, 48)
    assert long_, "the longer warm-up still leaves origins"
    assert set(long_) <= set(short)
    assert set(_gaps(long_)) == {7}


def test_origins_still_respect_warmup_and_horizon(hourly):
    origins = fx.operational_origins(hourly, 7, 48, 72)
    assert min(origins) >= hourly.min() + pd.Timedelta(hours=48)
    assert max(origins) <= hourly.max() - pd.Timedelta(hours=72)


def test_guntersville_does_not_carry_a_second_grid_rule():
    """It carried a copy, and the copy kept the bug after the framework was
    fixed. One rule, one place -- the same argument `backtest` makes."""
    src = (ROOT / "src" / "guntersville" / "forecast.py").read_text(
        encoding="utf8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef)
              and n.name == "operational_origins")
    # Parsed, not grepped: a prose explanation of the old `%` rule lives in
    # the docstring, and a text search finds its own account of the bug.
    kinds = {type(n) for n in ast.walk(fn)}
    assert ast.Mod not in kinds, "the modulo grid rule is back"
    assert not kinds & {ast.ListComp, ast.GeneratorExp, ast.For}, \
        "guntersville reimplements the grid instead of delegating"
    idx = pd.date_range("2022-01-01", periods=24 * 40, freq="1h")
    assert (gf.operational_origins(idx, 7, 48, 48)
            == fx.operational_origins(idx, 7, 48, 48))


# --------------------------------------------------------------------------- #
# The refit cadence
# --------------------------------------------------------------------------- #

class _Tracked:
    """Reports which fit served each scored origin."""

    def __init__(self):
        self.fit_id = -1
        self.served = []

    def fit(self, history, features, target="y"):
        self.fit_id += 1
        self.mean = float(history[target].mean())
        return self

    def predict(self, issued, features):
        self.served.append(self.fit_id)
        return np.full(len(issued), self.mean)

    def needs_columns(self):
        return []


@pytest.fixture
def archive():
    """Sixty days hourly, and the (origins, frame) a 6 h cadence gives."""
    n = 24 * 60
    rec = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n,
                                              freq="1h"),
                        "y": np.sin(np.arange(n) / 12.0)})
    origins = fx.operational_origins(rec.date, 6, 72, 12)
    return origins, fx.build_frame(rec, "date", "y", origins, 12)


def _longest_run(frame, origins, refit_every):
    arch = _Tracked()
    out = fx.backtest(arch, frame, [], origins, target="y",
                      refit_every=refit_every)
    served = pd.Series(arch.served).value_counts()
    return int(served.max()), len(served), len(arch.served), out


@pytest.mark.parametrize("refit_every", (1, 4, 8, 12))
def test_one_fit_serves_exactly_the_asked_for_number_of_origins(
        archive, refit_every):
    origins, frame = archive
    longest, _, _, _ = _longest_run(frame, origins, refit_every)
    assert longest == refit_every


def test_a_periodically_missing_cycle_does_not_cancel_retraining(archive):
    """The case that makes this more than tidiness.

    With a 6 h issue interval and `refit_every=4`, every refit position is a
    00:00 origin. An archive missing the 00:00 cycle -- an entirely ordinary
    NWP outage -- put every refit on an origin that was never forecast, so
    after the first fit no refit ever happened: one model over 164 origins,
    41 days, while the row still said the cadence was four.
    """
    origins, frame = archive
    holed = frame[frame.analysis_time.dt.hour != 0]
    longest, n_fits, n_scored, out = _longest_run(holed, origins, 4)
    assert n_scored > 100, "the hole must leave plenty still scorable"
    assert longest == 4
    assert n_fits == pytest.approx(n_scored / 4, abs=1)
    assert int(out.attrs["n_refits"]) == n_fits


def test_a_ragged_hole_does_not_stretch_the_cadence(archive):
    """A hole whose length is not a multiple of the cadence used to push the
    next refit out to the following multiple -- 11 origins on one fit where
    8 were asked for."""
    origins, frame = archive
    lo, hi = origins[40], origins[44]
    ragged = frame[~((frame.analysis_time >= lo)
                     & (frame.analysis_time <= hi))]
    longest, _, _, _ = _longest_run(ragged, origins, 8)
    assert longest == 8


def test_n_refits_counts_the_fits_that_happened(archive):
    """Reported cost has to be measured cost. `ceil(len(origins)/cadence)` is
    a restatement of the request."""
    origins, frame = archive
    for refit_every in (1, 5, 12):
        arch = _Tracked()
        out = fx.backtest(arch, frame, [], origins, target="y",
                          refit_every=refit_every)
        assert int(out.attrs["n_refits"]) == arch.fit_id + 1
        assert int(out.attrs["n_forecast_origins"]) == len(arch.served)


def test_the_first_scorable_origin_starts_the_cadence(archive):
    """Origins before the history threshold are not forecast, so they cannot
    consume the budget either. Position-counting spent them: the first fit
    served three origins where eight were asked for."""
    origins, frame = archive
    longest, _, _, _ = _longest_run(frame, origins, 8)
    assert longest == 8


def test_refit_every_still_reduces_the_number_of_fits(archive):
    origins, frame = archive
    a1, a4 = _Tracked(), _Tracked()
    fx.backtest(a1, frame, [], origins, target="y", refit_every=1)
    fx.backtest(a4, frame, [], origins, target="y", refit_every=4)
    assert a1.fit_id > a4.fit_id >= 1


# --------------------------------------------------------------------------- #
# The search
# --------------------------------------------------------------------------- #

def _script14():
    spec = importlib.util.spec_from_file_location(
        "_s14", ROOT / "scripts" / "14_forecast_search.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cap_is_spread_over_the_record_not_taken_from_its_front():
    s14 = _script14()
    days = pd.date_range("2022-01-01", periods=940, freq="6h")
    picked = s14.spread(list(days), 120)
    assert len(picked) == 120
    assert picked[0] == days[0]
    # Every month the record covers is represented, which `[:120]` -- one
    # month of a nine-month record -- cannot be.
    assert set(pd.DatetimeIndex(picked).month) == set(days.month)
    # And it reaches the end of the record, give or take one stride.
    stride = len(days) / 120
    assert picked[-1] >= days[int(len(days) - 2 * stride)]


def test_spreading_keeps_the_order_and_drops_no_duplicates():
    s14 = _script14()
    days = list(pd.date_range("2022-01-01", periods=400, freq="6h"))
    picked = s14.spread(days, 50)
    assert picked == sorted(picked)
    assert len(set(picked)) == len(picked)


def test_a_cap_above_the_supply_changes_nothing():
    s14 = _script14()
    days = list(pd.date_range("2022-01-01", periods=30, freq="6h"))
    assert s14.spread(days, 120) == days
    assert s14.spread(days, 0) == days


def test_both_scripts_thin_their_origins_by_the_same_rule():
    """There were two spreads and they disagreed. Script 15 had the fixed
    one, script 14 the broken one, and nothing connected them."""
    s14 = _script14()
    assert s14.spread is fx.thin_evenly
    assert gf.thin_evenly is fx.thin_evenly
    src = (ROOT / "scripts" / "15_export_forecast_bench.py").read_text(
        encoding="utf8")
    assert "_cap = fx.thin_evenly" in src


def test_thinning_keeps_the_bench_scoring_the_origins_it_already_scored():
    """`int(i * step)`, which is what script 15 has always used. The rule was
    moved, not changed: a tidier arithmetic here would silently re-score the
    published bench on a different set of origins."""
    for n, cap in ((545, 120), (940, 120), (4043, 120), (101, 7)):
        days = list(range(n))
        step = n / cap
        assert fx.thin_evenly(days, cap) == [days[int(i * step)]
                                             for i in range(cap)]


def test_the_synthetic_frame_carries_the_anchor_it_declares():
    """Five of the eight default architectures declare `anchor_obs` in
    `needs_columns()`. The frame the script generates to check its own
    wiring did not have the column, so the self-check crashed."""
    s14 = _script14()
    frame = s14.synthetic_frame(horizon=12, issue=6, n_origins=200)
    assert "anchor_obs" in frame.columns
    late = frame[frame.analysis_time > frame.analysis_time.min()
                 + pd.Timedelta(hours=48)]
    assert late.anchor_obs.notna().all()

    from sklearn.linear_model import Ridge
    arch = next(a for a in gf.comparison_set(lambda: Ridge(alpha=1.0),
                                             max_lead=12)
                if "anchor" in a.name)
    assert "anchor_obs" in arch.needs_columns()
    origins = sorted(frame.analysis_time.unique())[60:80]
    res = gf.backtest(arch, frame, ["TA"], origins, refit_every=4)
    assert not res.empty
    assert np.isfinite(res.predicted).all()


def test_the_search_actually_spreads_the_origins_it_scores(tmp_path,
                                                          monkeypatch):
    """`spread` being right is not the fix; `main` CALLING it is.

    This test exists because the reversion control found nothing when
    `origins = spread(eligible, cap)` was put back to `eligible[:cap]`:
    every other test here exercised the helper directly, so the one line
    that decides which origins the search sees was unprobed.

    `forecast_search` is replaced because it is the whole cost of the run;
    `OUT` is replaced because main() writes the real search artifact and a
    test must not overwrite it.
    """
    s14 = _script14()
    seen = {}

    def fake_search(frame, features, factory, origins, **kw):
        seen["origins"] = list(origins)
        return pd.DataFrame({
            "architecture": ["a", "b"], "n_models": [1, 4],
            "train_window_hours": [None, 48.0],
            "train_window_horizons": [None, 4.0],
            "refit_every": [4, 4], "n_refits": [3, 3],
            "n_forecast_origins": [12, 12], "n_scored": [10, 10],
            "rows_verified": [1.0, 1.0],
            "RMSE": [1.0, 0.5], "MAE": [0.8, 0.4], "bias": [0.0, 0.0]})

    monkeypatch.setattr(s14.F, "forecast_search", fake_search)
    monkeypatch.setattr(s14, "OUT", tmp_path / "forecast_search.csv")
    monkeypatch.setattr(sys, "argv", [
        "14", "--synthetic", "--horizon", "12", "--issue", "6",
        "--origins", "12", "--lead-group", "6"])
    assert s14.main() == 0

    picked = pd.DatetimeIndex(seen["origins"])
    assert len(picked) == 12
    # The record the synthetic frame covers runs about eight months. Taken
    # from the front, twelve origins at a 6 h cadence span three days.
    assert (picked[-1] - picked[0]) > pd.Timedelta(days=150)
    assert len(set(picked.month)) >= 6


def test_the_eligibility_set_is_built_once(archive):
    """`[o for o in grid if o in set(frame.analysis_time)]` rebuilds the set
    for every candidate origin -- 943 rebuilds over a 460,800-row column on
    the synthetic run, six minutes before a single model is fitted."""
    src = (ROOT / "scripts" / "14_forecast_search.py").read_text(
        encoding="utf8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ListComp):
            continue
        for test in node.generators[0].ifs:
            for sub in ast.walk(test):
                assert not (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Name)
                            and sub.func.id == "set"), \
                    "set() inside a comprehension condition is rebuilt per item"


def test_forecast_search_reports_the_refits_it_made():
    """`n_refits` is an operational-cost axis the ranking uses. It was a
    formula over the origin count, which does not know what dropped out."""
    from sklearn.linear_model import Ridge
    n = 24 * 50
    rec = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n,
                                              freq="1h"),
                        "y": np.sin(np.arange(n) / 12.0)})
    origins = fx.operational_origins(rec.date, 6, 72, 12)
    frame = fx.build_frame(rec, "date", "y", origins, 12)
    frame["TA"] = frame["y"] + 0.1
    holed = frame[frame.analysis_time.dt.hour != 0]

    arch = gf.SingleModel(lambda: Ridge(alpha=1.0), name="single")
    res = gf.forecast_search(holed, ["TA"], lambda: Ridge(alpha=1.0), origins,
                             target="y", architectures=[arch],
                             train_windows=[None], refit_every=(4,),
                             max_lead=12, lead_group=6)
    assert not res.empty
    row = res.iloc[0]
    formula = int(np.ceil(len(origins) / 4))
    assert int(row.n_forecast_origins) < len(origins), "the hole must bite"
    assert int(row.n_refits) < formula
    assert int(row.n_refits) == pytest.approx(
        row.n_forecast_origins / 4, abs=1)
