"""The GP's noise is fitted, not borrowed from its regularisation parameter.

`GaussprLinear` is a dot-product GP, so it is Bayesian linear regression with
two scales: a prior amplitude `a` on the latent function and an observation
noise variance. The code carried only their RATIO, as `var`, and pinned the
amplitude at 1. That is fine for the mean -- which depends on the ratio alone
-- and wrong for every variance, because `var` was being tuned as a shrinkage
strength and then added as though it were a noise estimate.

Measured on the real record before the fix: a predictive sd of 2.1 to 65.5 degC
against a mean absolute error near 0.6 and an observed spread of 7.3. A band
between 3x and 115x wider than the errors it describes covers 100% of
observations at every setting, which is why `interval_calibration` scored every
GPR candidate 0.947 and separated nothing.

The fix fits the amplitude. THE PROPERTY THAT MAKES IT SHIPPABLE is that the
mean is invariant to it -- bitwise, not approximately -- so R parity and every
published point metric are untouched and only the uncertainty moves.
"""
from __future__ import annotations

import numpy as np
import pytest

from rashomon.models import GaussprLinear


def make(n: int, p: int, sigma: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, p))
    w = rng.normal(0, 1, p)
    return X, X @ w + rng.normal(0, sigma, n)


# --------------------------------------------------------------------------- #
# The guarantee the fix rests on
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("amplitude", ["ml", "split", 7.5, 0.001, 1.0])
def test_the_amplitude_never_moves_the_mean(amplitude):
    """THE property. For k(x,x') = a <x,x'> with noise a*v, the posterior mean
    is K(K + vI)^-1 y -- a function of the RATIO only. The amplitude cancels.

    So fitting it cannot change a prediction, an RMSE, a skill score or the R
    parity check, and the whole fix lands in the uncertainty. Asserted
    bitwise: 'close enough' would let a real drift through on a later edit.
    """
    X, y = make(1500, 8, 1.0, seed=3)
    Xq, _ = make(500, 8, 1.0, seed=4)
    base = GaussprLinear(var=1.0, amplitude=1.0).fit(X, y).predict(Xq)
    got = GaussprLinear(var=1.0, amplitude=amplitude).fit(X, y).predict(Xq)
    assert np.array_equal(base, got), "the amplitude moved the mean"


def test_the_ratio_still_moves_the_mean():
    """The converse, so the test above cannot pass by the model ignoring its
    parameters entirely."""
    X, y = make(1500, 8, 1.0, seed=3)
    Xq, _ = make(500, 8, 1.0, seed=4)
    a = GaussprLinear(var=0.1).fit(X, y).predict(Xq)
    b = GaussprLinear(var=100.0).fit(X, y).predict(Xq)
    assert not np.allclose(a, b)


# --------------------------------------------------------------------------- #
# Does it actually estimate the noise?
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("sigma", [0.5, 1.0, 3.0])
def test_ml_recovers_a_known_noise_level(sigma):
    """On data generated from the model's own assumptions it should get the
    answer back. Measured at 0.98x across two orders of magnitude."""
    X, y = make(3000, 5, sigma, seed=0)
    m = GaussprLinear(var="ml", amplitude="ml").fit(X, y)
    got = float(np.sqrt(m.amplitude_ * m.var_) * m.y_scaler_.scale_[0])
    assert got == pytest.approx(sigma, rel=0.1), f"fitted {got} for sigma {sigma}"


def test_a_pinned_amplitude_reports_an_sd_unrelated_to_its_errors():
    """REGRESSION, and the defect itself.

    With the amplitude pinned, the predictive sd is about sd(y)*sqrt(var), so
    raising the REGULARISATION widens the band without reference to anything
    the model got wrong. Fitting it ties the band to the errors.
    """
    X, y = make(2000, 5, 1.0, seed=7)
    Xq, yq = make(2000, 5, 1.0, seed=8)
    pinned = GaussprLinear(var=100.0, amplitude=1.0).fit(X, y)
    fitted = GaussprLinear(var=100.0, amplitude="split").fit(X, y)

    err = float(np.std(pinned.predict(Xq) - yq))
    sd_pinned = float(pinned.predict_sd(Xq, include_noise=True).mean())
    sd_fitted = float(fitted.predict_sd(Xq, include_noise=True).mean())

    assert sd_pinned > 5 * err, "fixture no longer shows the defect"
    assert sd_fitted < 2 * err, f"fitted sd {sd_fitted} vs error spread {err}"


def test_the_default_fits_rather_than_pins():
    assert GaussprLinear().amplitude == "split"
    X, y = make(1000, 5, 1.0, seed=9)
    assert GaussprLinear().fit(X, y).amplitude_ != 1.0


# --------------------------------------------------------------------------- #
# What it does NOT fix
# --------------------------------------------------------------------------- #

def test_calibration_cannot_anticipate_a_noisier_future():
    """An honest limit, asserted so nobody reads the fix as more than it is.

    Split calibration removes ESTIMATION optimism -- fitting the band to
    residuals the mean was itself fitted to. It cannot remove the optimism of
    a deployment window that is simply noisier than anything in the record,
    because no block of the training period contains that information. Here
    the test window carries 2.5x the training noise and both estimators land
    on the training value, as they must.

    On the real record the gap is smaller and split does help, because the
    features are autocorrelated and the model misspecified, so a held-out tail
    captures some of what in-sample residuals hide: CRPS 0.3196 -> 0.3155 and
    log score 2.0051 -> 1.5985.
    """
    Xtr, ytr = make(2000, 5, 1.0, seed=1)
    Xte, yte = make(2000, 5, 2.5, seed=2)
    cov = {}
    for amp in ("ml", "split"):
        m = GaussprLinear(var=1.0, amplitude=amp).fit(Xtr, ytr)
        sd = m.predict_sd(Xte, include_noise=True)
        cov[amp] = float(np.mean(np.abs(m.predict(Xte) - yte) <= 1.96 * sd))
    assert cov["split"] < 0.8, "a harder window should still be under-covered"
    assert abs(cov["split"] - cov["ml"]) < 0.1


def test_a_short_record_falls_back_rather_than_inventing_a_split():
    """Better the in-sample estimate, labelled, than a calibration block of
    four rows presented as though it meant something."""
    X, y = make(25, 4, 1.0, seed=6)
    m = GaussprLinear(amplitude="split").fit(X, y)
    assert m.cal_rows_ == 0
    assert np.isfinite(m.amplitude_) and m.amplitude_ > 0


def test_fitting_is_deterministic():
    X, y = make(1200, 6, 1.0, seed=11)
    a = GaussprLinear(var="ml", amplitude="split").fit(X, y)
    b = GaussprLinear(var="ml", amplitude="split").fit(X, y)
    assert (a.var_, a.amplitude_) == (b.var_, b.amplitude_)


def test_an_unknown_setting_is_refused_rather_than_guessed():
    X, y = make(400, 3, 1.0, seed=12)
    with pytest.raises(ValueError):
        GaussprLinear(amplitude="emprical").fit(X, y)
    with pytest.raises(ValueError):
        GaussprLinear(var="auto").fit(X, y)
