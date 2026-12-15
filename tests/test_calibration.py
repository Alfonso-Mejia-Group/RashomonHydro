"""Does a model's stated uncertainty match its actual errors?

A predictive interval is a claim with a frequency attached. A 95% band that
contains the observation half the time is not approximately right, it is
wrong by a factor of two, and nothing in a ranking of point accuracy
notices.
"""
from __future__ import annotations

import numpy as np
import pytest

from rashomon import scoring as sc


class FakeGP:
    """A model whose uncertainty we control exactly.

    ``sd`` is the PREDICTIVE standard deviation -- the band that carries the
    95% claim about where an observation falls. The latent band is narrower,
    as a real GP's is: it describes the mean function rather than an
    observation, and on a long record it shrinks toward zero while the
    predictive band settles at the noise level and stays there.
    """

    LATENT_FRACTION = 0.25

    def __init__(self, sd: float, bias: float = 0.0):
        self._sd, self._bias = sd, bias

    def predict(self, X):
        return np.asarray(X, dtype="float64").ravel() + self._bias

    def predict_sd(self, X, include_noise: bool = True):
        n = len(np.asarray(X, dtype="float64").ravel())
        scale = 1.0 if include_noise else self.LATENT_FRACTION
        return np.full(n, self._sd * scale)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 5, 4000)
    y = x + rng.normal(0, 1.0, 4000)      # true observation noise sd = 1
    return x.reshape(-1, 1), y


def test_a_well_calibrated_band_scores_near_one(data):
    X, y = data
    # sd 1.0 matches the true noise, so the 95% band should cover ~95%.
    assert sc.measured_coverage(FakeGP(1.0), X, y) == pytest.approx(0.95, abs=0.02)
    assert sc.interval_calibration(FakeGP(1.0), X, y) > 0.95


def test_an_overconfident_band_is_penalised(data):
    X, y = data
    cov = sc.measured_coverage(FakeGP(0.3), X, y)
    assert cov < 0.6, cov
    assert sc.interval_calibration(FakeGP(0.3), X, y) < 0.6


def test_an_over_wide_band_is_penalised_too(data):
    """Covering everything has told the reader nothing. That is a different
    failure from covering half, not a lesser one.

    This asserted `< 1.0` and passed at 0.947, which is to say it passed
    while the metric was putting every over-wide band in the top 5% of the
    scale. A bound that an unusable band clears is not a bound; the number
    here is the one that distinguishes the two.
    """
    X, y = data
    assert sc.measured_coverage(FakeGP(20.0), X, y) == pytest.approx(1.0, abs=1e-6)
    assert sc.interval_calibration(FakeGP(20.0), X, y) < 0.10


def test_the_metric_separates_bands_that_differ(data):
    """REGRESSION. The first version scored every GPR candidate 0.947
    regardless of its noise setting, because the predictive band it measured
    covered 100% of observations at all of them -- the GP was adding its
    REGULARISATION constant as though it were an observation-noise variance.
    A metric that cannot separate a band covering 26% from one covering 95%
    is not measuring calibration. The model is fixed now, and this guards the
    property the fix was for."""
    X, y = data
    scores = [sc.interval_calibration(FakeGP(s), X, y) for s in (0.3, 0.6, 1.0)]
    assert scores[0] < scores[1] < scores[2], scores
    assert scores[2] - scores[0] > 0.3, "barely separated"


def test_it_measures_the_band_that_makes_the_claim(data):
    """A 95% band is a statement about where the next OBSERVATION falls, and
    only the predictive band makes it.

    The latent band describes the mean function. Scoring its coverage against
    a nominal 95% asks it for something it never claimed, and marks an honest
    model down for being right about a different quantity -- here a correctly
    calibrated model is scored as though it covered 47%.
    """
    X, y = data
    latent = sc.measured_coverage(FakeGP(1.0), X, y, include_noise=False)
    predictive = sc.measured_coverage(FakeGP(1.0), X, y, include_noise=True)
    assert predictive == pytest.approx(0.95, abs=0.02)
    assert latent < 0.6, latent
    # The default must be the predictive one.
    assert sc.measured_coverage(FakeGP(1.0), X, y) == predictive
    assert sc.interval_calibration(FakeGP(1.0), X, y) > 0.95


def test_a_model_without_a_distribution_returns_nan(data):
    class Deterministic:
        def predict(self, X):
            return np.zeros(len(X))
    X, y = data
    assert np.isnan(sc.interval_calibration(Deterministic(), X, y))
    assert np.isnan(sc.measured_coverage(Deterministic(), X, y))


def test_too_few_rows_returns_nan_rather_than_a_number():
    X = np.arange(10, dtype="float64").reshape(-1, 1)
    y = X.ravel()
    assert np.isnan(sc.interval_calibration(FakeGP(1.0), X, y))


def test_it_is_a_registered_builtin():
    from rashomon import registry as reg
    d = reg.resolve_metric("builtin:interval_calibration")
    assert d["kind"] == "model"
    assert d["callable"] is sc.interval_calibration


# --------------------------------------------------------------------------- #
# H4. Coverage at ONE level saturates, so the score did too
# --------------------------------------------------------------------------- #

class Band:
    """A model whose predictive sd is exactly `k` times the honest one."""

    def __init__(self, k):
        self.k = k

    def predict(self, X):
        return np.zeros(len(X))

    def predict_sd(self, X, include_noise=True):
        return np.full(len(X), float(self.k))


@pytest.fixture
def honest():
    """4,000 draws whose true sd is 1, so Band(k) is k times too wide."""
    rng = np.random.default_rng(11)
    return np.zeros((4000, 1)), rng.normal(0.0, 1.0, 4000)


def test_one_nominal_level_cannot_see_past_saturation(honest):
    """The premise. If this ever fails, the fix below is solving nothing."""
    X, y = honest
    for k in (2.0, 5.0, 100.0, 1000.0):
        assert sc.measured_coverage(Band(k), X, y) == pytest.approx(1.0, abs=1e-9)


def test_the_useless_band_no_longer_beats_the_merely_wrong_one(honest):
    """H4's headline, as the review put it.

    A band 1000x too wide covers everything and told the reader nothing. A
    band 20% too narrow is wrong, but it is still making a claim. The first
    scored 0.947 and the second 0.936, so the ranking preferred the one
    that had abandoned the question.
    """
    X, y = honest
    useless = sc.interval_calibration(Band(1000.0), X, y)
    merely_wrong = sc.interval_calibration(Band(0.8), X, y)
    assert useless < merely_wrong, (useless, merely_wrong)
    assert useless < 0.05, "a band 1000x too wide must score near zero"
    assert merely_wrong > 0.75, "a band 20% too narrow is not a catastrophe"


@pytest.mark.parametrize("wide,wider", [(1.5, 2.0), (2.0, 5.0),
                                        (5.0, 10.0), (10.0, 100.0)])
def test_wider_is_strictly_worse_all_the_way_up(honest, wide, wider):
    """Above saturation every one of these scored 0.9474, identically."""
    X, y = honest
    assert sc.interval_calibration(Band(wider), X, y) \
        < sc.interval_calibration(Band(wide), X, y)


@pytest.mark.parametrize("k", [1.25, 1.5, 2.0, 4.0])
def test_a_band_k_times_too_wide_scores_like_one_k_times_too_narrow(honest, k):
    """Being twice as sure as you should be, and half as sure, are the same
    size of dishonesty. The old score made the first almost free."""
    X, y = honest
    assert sc.interval_calibration(Band(k), X, y) == pytest.approx(
        sc.interval_calibration(Band(1.0 / k), X, y), abs=0.08)


def test_an_honest_band_still_scores_near_one(honest):
    X, y = honest
    assert sc.interval_calibration(Band(1.0), X, y) > 0.95


def test_the_reliability_curve_is_what_separates_them(honest):
    """WHY one level could not work, stated as a measurement.

    A band twice too wide is honest-looking at 95% -- it covers everything,
    and so does an honest one, near enough. At a nominal 10% it covers 20%,
    which is double what it claimed and plainly wrong. The curve sees that;
    a single level at 0.95 cannot.
    """
    X, y = honest
    at_95 = sc.interval_calibration(Band(2.0), X, y, levels=[0.95])
    at_10 = sc.interval_calibration(Band(2.0), X, y, levels=[0.10])
    assert at_95 > 0.9, "at 95% alone the over-wide band looks fine"
    assert at_10 < 0.9, "at 10% it does not"


def test_levels_must_be_nominal_coverages():
    X, y = np.zeros((100, 1)), np.random.default_rng(0).normal(0, 1, 100)
    for bad in ([0.0], [1.0], [1.5], [-0.2], []):
        with pytest.raises(ValueError):
            sc.interval_calibration(Band(1.0), X, y, levels=bad)


def test_the_default_levels_are_symmetric():
    """Both failure modes have to be able to reach zero."""
    ls = np.asarray(sc.CALIBRATION_LEVELS, dtype="float64")
    assert float(np.mean(ls)) == pytest.approx(float(np.mean(1.0 - ls)))


# --------------------------------------------------------------------------- #
# H4, second half: measured_coverage took `nominal` and ignored it
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("nominal", [0.5, 0.8, 0.9, 0.99])
def test_measured_coverage_reports_the_band_it_was_asked_for(honest, nominal):
    """It accepted `nominal` and measured 95% whatever it was given.

    Latent while nothing could pass the argument. Builtin metric params now
    reach their plugins, so a manifest asking for an 80% band would have
    been told how often the 95% one covered -- under the name of the
    question it did not ask.
    """
    X, y = honest
    got = sc.measured_coverage(Band(1.0), X, y, nominal=nominal)
    assert got == pytest.approx(nominal, abs=0.02), (nominal, got)


def test_measured_coverage_still_defaults_to_95(honest):
    X, y = honest
    assert sc.measured_coverage(Band(1.0), X, y) == \
        sc.measured_coverage(Band(1.0), X, y, nominal=0.95)


def test_the_parameter_check_accepts_levels_and_refuses_nominal():
    """H3's signature check is what keeps a manifest honest about this."""
    from rashomon import registry as reg
    assert reg.metric_param_errors(
        "interval_calibration", "builtin:interval_calibration",
        {"levels": [0.5, 0.9]}) == []
    bad = reg.metric_param_errors(
        "interval_calibration", "builtin:interval_calibration",
        {"nominal": 0.8})
    assert bad and "nominal" in bad[0]
