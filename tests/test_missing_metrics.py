"""Review finding H1: a metric must not abstain because the answer is bad.

The axis score renormalises over the metrics a candidate actually carries,
which is right -- a gap in the BENCH must not be charged to the candidate.
It makes a missing value an abstention, though, and an abstention
redistributes that candidate's weight onto its remaining metrics. So a metric
that returns NaN when the model FAILED converts the failure into a reward.

`drift_robustness` returned NaN when the first month's skill was <= 0 and
`input_loss_robustness` when the base skill was <= 0 -- in both cases exactly
when the model was worthless. A worthless model with few columns was then
scored on the column count alone, where fewer is better, and could take the
maintainability axis outright.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import scoring as sc
from rashomon import taxonomy as tx


class _Useless:
    """Predicts a constant far from the truth: no skill, by construction."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), -500.0)


class _Good:
    def fit(self, X, y):
        self._m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.asarray(X.iloc[:, 0], dtype="float64") * 2.0 + 1.0


def _record(months=6, n_per=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=months * n_per, freq="h", tz="UTC")
    x = rng.normal(0, 1, len(idx))
    return pd.DataFrame({"date": idx, "x": x, "x2": rng.normal(0, 1, len(idx)),
                         "y": 2.0 * x + 1.0 + rng.normal(0, 0.2, len(idx))})


# --------------------------------------------------------------------------- #
# the metrics
# --------------------------------------------------------------------------- #

def test_drift_scores_zero_for_a_model_with_no_skill_to_retain():
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    v = sc.drift_robustness(_Useless, tr, te, ["x", "x2"], "y")
    assert v == 0.0, f"expected a measured 0.0, got {v!r}"
    assert not np.isnan(v), "NaN here is an abstention, and abstention pays"


def test_drift_is_still_nan_when_it_could_not_be_measured():
    """The structural case the renormalisation exists for, and it must survive."""
    f = _record(months=1, n_per=200)
    tr, te = f.iloc[:100], f.iloc[100:]
    assert np.isnan(sc.drift_robustness(_Good, tr, te, ["x"], "y")), (
        "a single month is a gap in the bench, not a verdict on the model")


def test_drift_still_measures_a_real_decay():
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    v = sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y")
    assert np.isfinite(v) and 0.0 <= v <= 1.0


def test_input_loss_scores_zero_for_a_model_with_no_skill():
    f = _record()
    X, obs = f[["x", "x2"]], f["y"].to_numpy()
    ref = np.full(len(f), float(np.mean(obs)))
    m = _Useless().fit(X, obs)
    v = sc.input_loss_robustness(m, X, obs, ref)
    assert v == 0.0, f"expected a measured 0.0, got {v!r}"


def test_input_loss_is_still_nan_with_only_one_feed_to_lose():
    f = _record()
    X, obs = f[["x"]], f["y"].to_numpy()
    ref = np.full(len(f), float(np.mean(obs)))
    m = _Good().fit(X, obs)
    assert np.isnan(sc.input_loss_robustness(m, X, obs, ref)), (
        "one column means there is no worst one to drop -- not measurable")


# --------------------------------------------------------------------------- #
# what the abstention was worth
# --------------------------------------------------------------------------- #

def _axis(drift, input_loss, surface):
    """Score one candidate's maintainability axis the way the exporter does."""
    df = pd.DataFrame([
        {"model_id": "useless", "level_skill": 0.4,
         "drift_robustness": drift, "input_loss_robustness": input_loss,
         "dependency_surface": surface},
        # A rival that IS measurable and middling, so the min-max basis is
        # not degenerate and the axis score means something.
        {"model_id": "rival", "level_skill": 0.9,
         "drift_robustness": 0.6, "input_loss_robustness": 0.6,
         "dependency_surface": surface + 8},
    ])
    out = tx.score(df, tx.Preferences())
    return float(out.set_index("model_id").loc["useless", "maintainability_score"])


def test_abstaining_on_both_robustness_metrics_used_to_buy_the_whole_axis():
    """The measurement behind H1, as an arithmetic fact about the scorer."""
    abstained = _axis(float("nan"), float("nan"), surface=2)
    measured = _axis(0.0, 0.0, surface=2)
    assert abstained == pytest.approx(1.0), (
        "a candidate measured on nothing but a small column count takes the axis")
    assert measured < 0.4, (
        f"scoring the failures as failures must cost the axis, got {measured}")
    assert measured < abstained - 0.5


def test_a_genuine_gap_still_abstains_rather_than_scoring_zero():
    """Only the model's own failure scores zero. The bench's gap still abstains.

    Not that the two give the SAME axis score -- renormalising over two
    metrics instead of three generally moves it, and claiming otherwise
    would be asserting something false about the scorer. The invariant is
    narrower and is the whole of H1: a NaN is dropped, a 0.0 is averaged in,
    and which of those a metric returns must depend on whether it could
    measure, not on what it found.
    """
    gap = _axis(float("nan"), 0.6, surface=2)
    as_zero = _axis(0.0, 0.6, surface=2)
    assert gap > as_zero, (
        "an unmeasured metric must not be charged as a failure")
    assert gap == pytest.approx((0.6 + 1.0) / 2)
    assert as_zero == pytest.approx((0.0 + 0.6 + 1.0) / 3)


# --------------------------------------------------------------------------- #
# a ratio needs a denominator
# --------------------------------------------------------------------------- #

def _with_monthly_skills(monkeypatch, values):
    """Drive `drift_robustness` with skills we choose, one per month.

    The pathology is arithmetic -- a ratio of two small numbers -- so it is
    pinned arithmetically rather than by coaxing a simulated model into
    landing on 0.001 twice running, which depends on fixture luck rather than
    on the branch under test.
    """
    it = iter(values)
    monkeypatch.setattr(sc, "skill", lambda *a, **k: next(it))


def test_retaining_all_of_nothing_does_not_score_as_stability(monkeypatch):
    """H1 as it shows on the bench the reviewer measured.

    The shipped appliances top row -- `SVR-linear - indoor_only+ma1r`, level
    skill 0.001 -- carried a drift_robustness of exactly 1.000. Both months
    were near zero, so their ratio was near one, and the maintainability axis
    read that as "no decay" and paid for it.
    """
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    _with_monthly_skills(monkeypatch, [0.001, 0.001])
    v = sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y")
    assert v == 0.0, f"retaining all of nothing scored {v!r}"


def test_a_model_with_real_skill_is_still_measured_normally(monkeypatch):
    _with_monthly_skills(monkeypatch, [0.80, 0.40])
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    v = sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y")
    assert v == pytest.approx(0.5), (
        "the guard must not swallow the candidates the metric is FOR")


def test_the_threshold_is_a_stated_parameter_not_a_hidden_constant(monkeypatch):
    assert sc.MIN_INITIAL_SKILL == 0.05
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    _with_monthly_skills(monkeypatch, [0.04, 0.04])
    assert sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y") == 0.0
    _with_monthly_skills(monkeypatch, [0.04, 0.04])
    assert sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y",
                               min_initial_skill=0.01) == pytest.approx(1.0)


def test_lowering_the_floor_cannot_reach_the_division(monkeypatch):
    """A negative floor used to let `scores[0] == 0.0` into the denominator."""
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    _with_monthly_skills(monkeypatch, [0.0, 0.0])
    assert sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y",
                               min_initial_skill=-1.0) == 0.0


# --------------------------------------------------------------------------- #
# one candidate, one baseline
# --------------------------------------------------------------------------- #

def test_drift_scores_against_the_benchs_own_reference():
    """Both axes must answer to the same baseline.

    `drift_robustness` built its own hour-of-year climatology while every
    accuracy metric on the same candidate scored against the reference the
    manifest declares. Measured on the appliances bench, whose record is 136
    days long so an hour-of-year key is nearly empty: the same Ridge
    candidate holds level_skill 0.027 against the declared weekday-hour
    profile and 0.215 against the climatology, and its drift_robustness goes
    from 0.945 to 0.000 when the declared reference is used. The axis was
    paying for stability against a baseline nobody chose.
    """
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    seen = {}

    def spy(part):
        seen["calls"] = seen.get("calls", 0) + 1
        return np.full(len(part), float(tr["y"].mean()))

    sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y", ref_fn=spy)
    assert seen.get("calls", 0) >= 2, (
        "the reference handed in was never called; the metric built its own")


def test_the_two_references_do_not_agree_so_the_choice_matters():
    """A guard on the test above: if they agreed, it would prove nothing."""
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    flat = lambda part: np.full(len(part), float(tr["y"].mean()))
    own = sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y")
    given = sc.drift_robustness(_Good, tr, te, ["x", "x2"], "y", ref_fn=flat)
    assert np.isfinite(own) and np.isfinite(given)
    assert own != given, "the fixture cannot tell the two references apart"


def test_the_metrics_bundle_passes_its_reference_through():
    """`maintainability_metrics` has the reference in hand and withheld it."""
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    seen = {"n": 0}

    def spy(part):
        seen["n"] += 1
        return np.full(len(part), float(tr["y"].mean()))

    m = _Good().fit(tr[["x", "x2"]], tr["y"])
    sc.score_candidate(m, _Good, tr, te, ["x", "x2"], "y",
                       date_col="date", ref_fn=spy)
    # One call for the test window, then one per month inside the drift
    # metric. Without the pass-through it is exactly the first.
    assert seen["n"] > 1, (
        f"drift built its own baseline; reference called {seen['n']} time(s)")


def test_naming_the_fallback_reference_changes_nothing():
    """What script 11's edit claims, pinned.

    `scripts/11_export_dashboard_data.py` now builds
    `climatology_baseline(tr, TARGET)` and hands it to both `score_candidate`
    calls, where before it passed nothing and let the fallback build the same
    object. The reservoir bench must not move by one digit because of that
    edit -- the point of it is that the choice becomes visible, not that the
    numbers change.

    Guarding it matters because the two are only equal while the fallback
    stays a climatology fitted on the training partition. If that default
    ever changes, this fails rather than silently re-pointing a published
    bench at a different baseline.
    """
    f = _record()
    tr, te = f.iloc[:400], f.iloc[400:]
    m = _Good().fit(tr[["x", "x2"]], tr["y"])

    implicit = sc.score_candidate(m, _Good, tr, te, ["x", "x2"], "y",
                                  date_col="date")
    explicit = sc.score_candidate(m, _Good, tr, te, ["x", "x2"], "y",
                                  date_col="date",
                                  ref_fn=sc.climatology_baseline(tr, "y"))

    assert set(implicit) == set(explicit)
    for k in implicit:
        a, b = implicit[k], explicit[k]
        if isinstance(a, float) and isinstance(b, float):
            if np.isnan(a) and np.isnan(b):
                continue
            # runtime_seconds is wall-clock and is expected to differ.
            if k.endswith("_seconds"):
                continue
            assert a == pytest.approx(b), f"{k}: {a} != {b}"
        else:
            assert a == b, f"{k}: {a!r} != {b!r}"
