"""H5. Interpretability numbers that were partly invented.

Three defects, one disease: a quantity that could not be measured was given
a value anyway.

  * `structural_transparency` substituted a thrift of 0.5 when the effective
    degrees of freedom were unavailable. The substitution was worth more
    than any thrift a real model could earn, so NOT KNOWING OUTRANKED
    KNOWING: every SVR-linear scored 0.80 against an OLS fit's 0.60.
  * the linear GP's effective dof omitted the intercept, crediting it with
    spending one parameter fewer than the OLS it converges to.
  * and it read the DECLARED `var`, which may be the string "ml", instead of
    the fitted `var_`, so a maximum-likelihood GP crashed the card.

This is H1's defect in different clothes: NaN means not measured, and the
axis renormalises over what was; a number means measured, and that was false.
"""
import numpy as np
import pytest

from rashomon import complexity as cx
from rashomon import scoring as sc
from rashomon.models import GaussprLinear, SvmLinear, GaussianGLM


N, P = 400, 4


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (N, P))
    y = X @ np.array([2.0, -1.0, 0.5, 0.0]) + 3.0 + rng.normal(0, 0.5, N)
    return X, y


# --------------------------------------------------------------------------- #
# Not knowing must not outrank knowing
# --------------------------------------------------------------------------- #

def test_an_unmeasurable_dof_abstains_rather_than_scoring_half(fitted):
    X, y = fitted
    svr = SvmLinear().fit(X, y)
    assert np.isnan(cx.effective_dof(svr, X)), "SVR has no hat matrix"
    assert np.isnan(sc.structural_transparency(svr, P, cx.effective_dof(svr, X)))


def test_the_model_we_cannot_measure_no_longer_beats_the_one_we_can(fitted):
    """H5's headline. OLS is the most transparent fit in the pool and its
    complexity is exactly known; the SVR's is not computable at all."""
    X, y = fitted
    ols = GaussianGLM().fit(X, y)
    svr = SvmLinear().fit(X, y)
    known = sc.structural_transparency(ols, P, cx.effective_dof(ols, X))
    unknown = sc.structural_transparency(svr, P, cx.effective_dof(svr, X))
    assert known == pytest.approx(0.60, abs=1e-9), known
    assert np.isnan(unknown), "0.80 beat 0.60 by not being measurable"


def test_a_measured_model_still_scores_what_it_did(fitted):
    """The fix must not move anything that WAS measured."""
    X, y = fitted
    ols = GaussianGLM().fit(X, y)
    assert sc.structural_transparency(ols, P, cx.effective_dof(ols, X)) \
        == pytest.approx(0.60, abs=1e-9)
    assert sc.structural_transparency(ols, P, 1.0) == pytest.approx(
        0.6 * 1.0 + 0.4 * (1.0 - 1.0 / (P + 1)), abs=1e-9)


def test_zero_features_abstains_too(fitted):
    X, y = fitted
    assert np.isnan(sc.structural_transparency(GaussianGLM().fit(X, y), 0, 3.0))


# --------------------------------------------------------------------------- #
# The forecast half asks for the family term BY NAME
# --------------------------------------------------------------------------- #

def test_family_transparency_is_the_share_and_needs_no_fit():
    assert sc.family_transparency(GaussianGLM()) == pytest.approx(1.0)
    assert sc.family_transparency(SvmLinear()) == pytest.approx(1.0)
    from sklearn.ensemble import RandomForestRegressor
    assert sc.family_transparency(RandomForestRegressor()) == pytest.approx(0.15)


def test_the_forecast_half_no_longer_borrows_the_invented_thrift():
    """It called `structural_transparency` with a NaN dof and leaned on the
    fallback, so every forecast candidate carried a constant +0.2 nobody had
    earned -- and the n_models discount is MULTIPLICATIVE, so it did not
    cancel: it reordered candidates whose model counts differ."""
    class _Card:
        factory = staticmethod(GaussianGLM)

    class _Arch:
        pass

    out = sc.forecast_auditability(_Arch(), _Card(), n_models=1, n_features=P)
    assert out["structural_transparency"] == pytest.approx(1.0), (
        "one GLM, every parameter physical -- the family term is 1.0")
    assert np.isfinite(out["reproducibility"])


def test_operating_more_models_still_discounts_transparency():
    class _Card:
        factory = staticmethod(GaussianGLM)

    class _Arch:
        pass

    one = sc.forecast_auditability(_Arch(), _Card(), 1, P)
    few = sc.forecast_auditability(_Arch(), _Card(), 8, P)
    many = sc.forecast_auditability(_Arch(), _Card(), 384, P)
    assert one["structural_transparency"] > few["structural_transparency"]
    assert few["structural_transparency"] > many["structural_transparency"]


# --------------------------------------------------------------------------- #
# The GP's effective degrees of freedom
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("var", [1e-8, 1e-6])
def test_the_gp_counts_the_intercept_it_fits(fitted, var):
    """A linear GP converges to OLS as var -> 0, so its effective dof must
    converge to p + 1. It stopped one short: the fit is on CENTRED y, so the
    mean is fitted and unpenalised, and the centred design's eigenvalues do
    not carry it."""
    X, y = fitted
    g = GaussprLinear(var=var).fit(X, y)
    assert cx.effective_dof(g, X) == pytest.approx(P + 1, abs=1e-4)


def test_every_branch_charges_for_the_intercept(fitted):
    """The GP was the only one that did not, which is what made it a bug
    rather than a convention."""
    X, y = fitted
    assert cx.effective_dof(GaussianGLM().fit(X, y), X) == pytest.approx(P + 1)
    from sklearn.linear_model import Ridge
    assert cx.effective_dof(Ridge().fit(X, y), X) == pytest.approx(P + 1)
    assert cx.effective_dof(GaussprLinear(var=1e-9).fit(X, y), X) == \
        pytest.approx(P + 1, abs=1e-4)


def test_a_wider_prior_still_spends_fewer_parameters(fitted):
    """Shrinkage is a real transparency gain and must survive the +1."""
    X, y = fitted
    tight = cx.effective_dof(GaussprLinear(var=1e-8).fit(X, y), X)
    loose = cx.effective_dof(GaussprLinear(var=100.0).fit(X, y), X)
    assert loose < tight
    assert loose > 1.0, "the intercept is always spent"


def test_a_maximum_likelihood_gp_does_not_crash_the_card(fitted):
    """It read the DECLARED var, which here is the string 'ml'."""
    X, y = fitted
    g = GaussprLinear(var="ml").fit(X, y)
    assert isinstance(g.var, str) and g.var == "ml"
    assert isinstance(g.var_, float)
    e = cx.effective_dof(g, X)
    assert np.isfinite(e) and 1.0 < e <= P + 1, e


def test_the_fitted_variance_is_the_one_that_counts(fitted):
    """A declared var of 1.0 and a FITTED var of 1.0 must agree; the point is
    which attribute is read, not that they usually coincide."""
    X, y = fitted
    g = GaussprLinear(var="ml").fit(X, y)
    pinned = GaussprLinear(var=g.var_).fit(X, y)
    assert cx.effective_dof(g, X) == pytest.approx(
        cx.effective_dof(pinned, X), rel=1e-9)


def test_an_unfitted_gp_says_so_rather_than_guessing(fitted):
    """It must not fall back to the declared `var` and answer anyway."""
    X, _ = fitted
    with pytest.raises(AttributeError):
        cx.effective_dof(GaussprLinear(var="ml"), X)


def test_the_card_still_reports_nan_for_the_svr(fitted):
    """Unchanged, and correct: there is no hat matrix to take a trace of.
    The defect was never this abstention -- it was what was done with it."""
    X, y = fitted
    assert np.isnan(cx.effective_dof(SvmLinear().fit(X, y), X))
