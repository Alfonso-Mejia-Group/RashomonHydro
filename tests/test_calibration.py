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
    """A model whose uncertainty we control exactly."""

    def __init__(self, sd: float, bias: float = 0.0):
        self._sd, self._bias = sd, bias

    def predict(self, X):
        return np.asarray(X, dtype="float64").ravel() + self._bias

    def predict_sd(self, X, include_noise: bool = False):
        n = len(np.asarray(X, dtype="float64").ravel())
        # The "predictive" band is deliberately far wider, as the real GP's
        # is: this is what made a calibration metric computed on it useless.
        return np.full(n, self._sd * (20.0 if include_noise else 1.0))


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
    """REGRESSION. The first version measured the PREDICTIVE band, which on
    the real models covers 100% at every noise setting, so every candidate
    scored 0.947 and nothing was distinguished. A metric that cannot
    separate a band covering 26% from one covering 95% is not measuring
    calibration."""
    X, y = data
    scores = [sc.interval_calibration(FakeGP(s), X, y) for s in (0.3, 0.6, 1.0)]
    assert scores[0] < scores[1] < scores[2], scores
    assert scores[2] - scores[0] > 0.3, "barely separated"


def test_it_measures_the_band_that_is_drawn(data):
    """include_noise defaults False because the simulation panel draws the
    latent band. A calibration figure computed on a band nobody sees tells a
    reader nothing about the picture in front of them."""
    X, y = data
    latent = sc.measured_coverage(FakeGP(1.0), X, y, include_noise=False)
    predictive = sc.measured_coverage(FakeGP(1.0), X, y, include_noise=True)
    assert latent == pytest.approx(0.95, abs=0.02)
    assert predictive == pytest.approx(1.0, abs=1e-6)
    # The default must be the latent one.
    assert sc.measured_coverage(FakeGP(1.0), X, y) == latent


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
