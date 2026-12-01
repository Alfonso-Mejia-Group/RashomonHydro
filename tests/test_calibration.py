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
    failure from covering half, not a lesser one."""
    X, y = data
    assert sc.measured_coverage(FakeGP(20.0), X, y) == pytest.approx(1.0, abs=1e-6)
    assert sc.interval_calibration(FakeGP(20.0), X, y) < 1.0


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
