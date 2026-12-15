"""H8. kernlab stops scaling EVERYTHING when one column is constant.

The port read kernlab's rule as "skip the column you cannot scale", which is
the reasonable reading. The library does something else:

    if (any(co <- !sapply(x[, scaled, drop = FALSE], var))) {
        warning(... "constant. Cannot scale data.")
        scale <- rep(FALSE, ncol(x))
    }

`rep(FALSE, ncol(x))` is every column, and y is scaled from inside the same
block, so y stops being scaled too. That is not a detail. A dot-product GP
fitted on uncentred y has NO INTERCEPT, `gausspr`'s fixed `var = 1` noise
starts acting on raw degrees instead of standard deviations, and `ksvm`'s
`epsilon = 0.1` and `C` do the same. The reviewer measured 5 of 8 feature
sets diverging from R on synthetic inputs where the spill columns are all
zero in the training window: the GP's test RMSE off by up to 0.25 degC, the
SVM's by up to 1.0 degC and picking a different C; copying the rule brought
the GP back to within 8e-4 of R on all five.

The rule itself is quoted from the review, which verified it against
kernlab 0.9.33; kernlab is not installed here, so these tests pin the
BEHAVIOUR the rule implies rather than re-deriving it from the library.

Two modes, because reproducing a library's wart and fitting a good model are
different jobs:

  constant_columns="kernlab"  (default)  what R did, so the thesis is
                                         reproducible, with a warning so an
                                         unscaled fit is never silent.
  constant_columns="drop"                remove the constant column, which
                                         is what the reviewer recommends for
                                         both sides, and fit normally.

No feature set on this bench has a constant training column -- the narrowest
is GVDA1_HP at sd 0.18 -- so this changes no published number, and
`test_nothing_changes_when_no_column_is_constant` holds that down.
"""
import warnings

import numpy as np
import pytest

from rashomon.models import GaussprLinear, SvmLinear, constant_columns


def _data(seed=0, n=300, const=True, offset=273.0):
    """A design whose y sits a long way from zero, so a lost intercept shows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4)) * np.array([1.0, 5.0, 0.2, 10.0])
    y = X @ np.array([2.0, -1.0, 4.0, 0.5]) + offset + rng.normal(0, 0.3, n)
    if const:
        X = np.column_stack([X, np.zeros(n)])
    return X, y


def _fit(cls, X, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return cls(**kw).fit(X, y)


# --------------------------------------------------------------------------- #
# The rule
# --------------------------------------------------------------------------- #

def test_one_constant_column_switches_off_every_column(fitted=None):
    X, y = _data()
    g = _fit(GaussprLinear, X, y)
    assert g.scaling_disabled_ is True
    assert g.x_scaler_.center_ == pytest.approx(np.zeros(5))
    assert g.x_scaler_.scale_ == pytest.approx(np.ones(5))


def test_it_switches_off_y_as_well(fitted=None):
    """The sub-finding that costs the GP its intercept. y is scaled from
    inside the same `if`, so it goes with the rest."""
    X, y = _data()
    g = _fit(GaussprLinear, X, y)
    assert g.y_scaler_.disabled_ is True
    assert float(g.y_scaler_.center_[0]) == 0.0
    assert float(g.y_scaler_.scale_[0]) == 1.0


def test_the_gp_loses_its_intercept(fitted=None):
    """The consequence, stated as a number.

    A dot-product kernel on uncentred y has no constant term to carry the
    offset, so the fit is dragged towards the origin. With y near 273 that
    is not a subtle bias.
    """
    X, y = _data()
    kern = _fit(GaussprLinear, X, y).predict(X)
    drop = _fit(GaussprLinear, X, y, constant_columns="drop").predict(X)
    assert abs(kern.mean()) < 0.5 * y.mean(), (
        "expected the unscaled GP to collapse towards zero")
    assert drop.mean() == pytest.approx(y.mean(), rel=0.02)


def test_it_says_so_out_loud(fitted=None):
    """An unscaled fit reported as though it were a scaled one is the part
    that makes this hard to notice, so it warns the way kernlab does."""
    X, y = _data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GaussprLinear().fit(X, y)
    msgs = [str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1, msgs
    assert "constant. Cannot scale data." in msgs[0]
    assert "EVERY column" in msgs[0] and "no intercept" in msgs[0]


def test_a_column_of_nans_counts_as_constant(fitted=None):
    """kernlab's test is `!sapply(x, var)`; a column whose variance is not a
    number is not one it can scale either."""
    X, y = _data(const=False)
    X = np.column_stack([X, np.full(len(X), np.nan)])
    assert constant_columns(X).tolist() == [4]


# --------------------------------------------------------------------------- #
# The other mode
# --------------------------------------------------------------------------- #

def test_dropping_keeps_the_scaling_and_the_intercept(fitted=None):
    X, y = _data()
    g = _fit(GaussprLinear, X, y, constant_columns="drop")
    assert g.scaling_disabled_ is False
    assert g.kept_columns_.tolist() == [0, 1, 2, 3]
    assert g.dropped_columns_.tolist() == [4]
    assert g.predict(X).mean() == pytest.approx(y.mean(), rel=0.02)


def test_dropping_is_the_same_as_never_supplying_the_column(fitted=None):
    """The mode has to be equivalent to doing it by hand upstream, or it is
    doing something of its own."""
    X, y = _data()
    for cls, kw in ((GaussprLinear, {}), (SvmLinear, {})):
        a = _fit(cls, X, y, constant_columns="drop", **kw).predict(X[:30])
        b = _fit(cls, X[:, :4], y, **kw).predict(X[:30, :4])
        assert a == pytest.approx(b, rel=1e-12)


def test_an_unknown_mode_is_refused(fitted=None):
    X, y = _data()
    with pytest.raises(ValueError, match="constant_columns"):
        GaussprLinear(constant_columns="skip").fit(X, y)


def test_a_design_that_is_entirely_constant_cannot_be_fitted(fitted=None):
    with pytest.raises(ValueError, match="nothing to fit"):
        GaussprLinear(constant_columns="drop").fit(np.zeros((20, 3)),
                                                   np.arange(20.0))


# --------------------------------------------------------------------------- #
# Marginalising, with the columns renumbered underneath
# --------------------------------------------------------------------------- #

def test_marginalising_a_dropped_column_changes_nothing(fitted=None):
    """`missing` names columns of the design the CALLER has, which is still
    the full one. A constant input carries no weight, so integrating it out
    is a no-op rather than an error."""
    X, y = _data()
    g = _fit(GaussprLinear, X, y, constant_columns="drop")
    mu0, sd0 = g.predict_with_missing(X[:20], missing=[])
    mu1, sd1 = g.predict_with_missing(X[:20], missing=[4])
    assert mu1 == pytest.approx(mu0, rel=1e-12)
    assert sd1 == pytest.approx(sd0, rel=1e-12)


def test_marginalising_a_real_column_still_widens_it(fitted=None):
    """...and the index it is given is the caller's, not the fitted one."""
    X, y = _data()
    g = _fit(GaussprLinear, X, y, constant_columns="drop")
    _, sd0 = g.predict_with_missing(X[:20], missing=[], include_noise=True)
    _, sd3 = g.predict_with_missing(X[:20], missing=[3], include_noise=True)
    assert sd3.mean() > sd0.mean()
    # column 3 of the caller's design is column 3 of the fitted one here, but
    # a column AFTER the dropped one must also land correctly: rebuild with
    # the constant column first and check the same input is marginalised.
    X2 = np.column_stack([np.zeros(len(X)), X[:, :4]])
    g2 = _fit(GaussprLinear, X2, y, constant_columns="drop")
    _, sd4 = g2.predict_with_missing(X2[:20], missing=[4], include_noise=True)
    assert sd4.mean() == pytest.approx(sd3.mean(), rel=1e-9)


# --------------------------------------------------------------------------- #
# The guard: this must not touch a bench with no constant column
# --------------------------------------------------------------------------- #

def test_nothing_changes_when_no_column_is_constant(fitted=None):
    """No feature set on this bench has one, so the two modes must agree and
    the scaling must be the ordinary centre-and-scale."""
    X, y = _data(const=False)
    for cls in (GaussprLinear, SvmLinear):
        a = cls().fit(X, y)
        b = cls(constant_columns="drop").fit(X, y)
        assert a.scaling_disabled_ is False
        assert a.x_scaler_.center_ == pytest.approx(X.mean(axis=0))
        assert a.x_scaler_.scale_ == pytest.approx(X.std(axis=0, ddof=1))
        assert float(a.y_scaler_.center_[0]) == pytest.approx(y.mean())
        assert a.predict(X[:30]) == pytest.approx(b.predict(X[:30]), rel=1e-12)


def test_the_default_is_the_library_not_the_better_model(fitted=None):
    """A port reproduces what was run. Changing this default silently would
    change what the thesis numbers mean."""
    X, y = _data()
    assert GaussprLinear().constant_columns == "kernlab"
    assert SvmLinear().constant_columns == "kernlab"
    assert _fit(GaussprLinear, X, y).scaling_disabled_ is True
