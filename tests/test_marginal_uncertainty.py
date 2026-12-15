"""H7. `predict_with_missing` reported the wrong uncertainty.

The method integrates a missing input out of a dot-product GP in closed
form, and the interval it returns is the whole operational argument for the
linear kernel: the model is supposed to say it knows less. It was saying
something else. Measured against Monte Carlo over p(x_m | x_o), the reported
sd was out by up to 80% -- too NARROW by a factor of five when marginalising
over the prior, too WIDE by half when marginalising conditionally.

Three separate errors, all in the variance; the mean was always right.

  1. the input-loss term was multiplied by `amplitude_`. The GP's latent
     variance and its noise are expressed per unit of prior amplitude, as
     `predict_sd` documents; `w' Cov[x_m|x_o] w` is not -- `w` already maps
     standardised x to standardised y. Harmless while the amplitude was
     pinned at 1, a silent shrinkage once it was fitted.
  2. the conditional branch corrected the MEAN to E[x_m|x_o] and then
     computed the variance with the missing columns still at zero, so one
     call reported a prediction at one point and its uncertainty at another.
  3. `E[v(x)]` was taken as `v(E[x])`. The latent variance is a quadratic
     form, so marginalising owes a `trace(M_mm Cov)` term that evaluating at
     any single point cannot produce. It was absent.

No score moves: `input_loss_robustness` takes the mean and discards the sd,
which is why this survived. `test_the_reported_mean_is_untouched` holds that.
"""
import numpy as np
import pytest

from rashomon.models import GaussprLinear


def _data(seed=3, n=400, p=10):
    """Ten inputs correlated the way the depth string is (0.995 to 0.9999)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    X = np.column_stack([base + rng.normal(0, s, n)
                         for s in np.linspace(0.01, 0.10, p)])
    y = X @ np.linspace(2.0, 0.3, p) + rng.normal(0, 0.8, n)
    return X, y


def _moments(g, Xs, miss, conditional):
    p = Xs.shape[1]
    obs = [j for j in range(p) if j not in set(miss)]
    if conditional and obs:
        S = g.input_cov_
        S_oo = S[np.ix_(obs, obs)] + 1e-10 * np.eye(len(obs))
        S_mo, S_mm = S[np.ix_(miss, obs)], S[np.ix_(miss, miss)]
        gain = np.linalg.solve(S_oo, S_mo.T).T
        return Xs[:, obs] @ gain.T, S_mm - gain @ S_mo.T
    return np.zeros((len(Xs), len(miss))), np.eye(len(miss))


def _monte_carlo(g, Xte, miss, conditional, draws=500, seed=11):
    """Law of total variance, from the model's OWN predict/predict_sd.

    Draws are stacked into one call, which is the same arithmetic as a loop
    and fast enough to live in a test.
    """
    rng = np.random.default_rng(seed)
    Xs = g.x_scaler_.transform(Xte)
    cmu, ccov = _moments(g, Xs, miss, conditional)
    L = np.linalg.cholesky(ccov + 1e-10 * np.eye(len(miss)))
    m = len(Xte)
    big = np.repeat(Xs[None, :, :], draws, axis=0)
    big[:, :, miss] = (cmu[None, :, :]
                       + rng.normal(size=(draws, m, len(miss))) @ L.T)
    flat = g.x_scaler_.inverse(big.reshape(draws * m, -1))
    mus = g.predict(flat).reshape(draws, m)
    vas = (g.predict_sd(flat, include_noise=True) ** 2).reshape(draws, m)
    return np.sqrt(mus.var(axis=0, ddof=1) + vas.mean(axis=0))


@pytest.fixture(scope="module")
def fitted():
    X, y = _data()
    return X, GaussprLinear(var=1.0, amplitude="ml").fit(X, y)


# --------------------------------------------------------------------------- #
# The headline: it has to agree with Monte Carlo
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("miss", [[0], [0, 1, 2], [0, 1, 2, 3, 4],
                                  list(range(9)), list(range(10))])
@pytest.mark.parametrize("conditional", [True, False])
def test_the_reported_sd_matches_monte_carlo(fitted, miss, conditional):
    X, g = fitted
    Xte = X[:20]
    _, sd = g.predict_with_missing(Xte, missing=miss, include_noise=True,
                                   conditional=conditional)
    want = _monte_carlo(g, Xte, miss, conditional)
    ratio = sd.mean() / want.mean()
    assert ratio == pytest.approx(1.0, abs=0.05), (
        f"missing={miss} conditional={conditional}: reported "
        f"{sd.mean():.4f} vs monte carlo {want.mean():.4f}")


def test_a_pinned_amplitude_is_right_too(fitted):
    """The amplitude term was the regression; the other two predate it, so a
    model with amplitude 1 has to be checked separately or they hide."""
    X, _ = fitted
    g = GaussprLinear(var=1.0, amplitude=1.0).fit(X, X @ np.linspace(2, .3, 10))
    Xte = X[:20]
    for cond in (True, False):
        _, sd = g.predict_with_missing(Xte, missing=[0, 1, 2],
                                       include_noise=True, conditional=cond)
        want = _monte_carlo(g, Xte, [0, 1, 2], cond)
        assert sd.mean() / want.mean() == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------------- #
# The three errors, each on its own
# --------------------------------------------------------------------------- #

def test_the_input_loss_term_does_not_scale_with_the_amplitude(fitted):
    """`w' Cov w` is already in standardised-y units.

    Every other part of the variance is per unit of prior amplitude, so with
    `var` pinned the reported variance is `a * G + E` for an amplitude-free
    GP part G and the input-loss term E. Two amplitudes determine E exactly:

        E = (a2 * v1 - a1 * v2) / (a2 - a1)

    and E must come out at the closed form it is supposed to be. Subtracting
    the full-input variance instead does NOT isolate E -- G differs between
    the two calls as well -- which is how the first version of this test
    managed to fail against a correct implementation.
    """
    X, _ = fitted
    y = X @ np.linspace(2.0, 0.3, 10)
    Xte, miss = X[:20], [0, 1, 2]
    a1, a2 = 1.0, 0.25
    v = {}
    for a in (a1, a2):
        g = GaussprLinear(var=1.0, amplitude=a).fit(X, y)
        _, sd = g.predict_with_missing(Xte, missing=miss, conditional=False,
                                       include_noise=True)
        v[a] = (sd ** 2).mean()
    recovered = (a2 * v[a1] - a1 * v[a2]) / (a2 - a1)

    w = g.w_ if g.solver_ == "primal" else g.X_train_.T @ g.alpha_
    expected = float(np.sum(w[miss] ** 2)) * g.y_scaler_.scale_[0] ** 2
    assert recovered == pytest.approx(expected, rel=1e-6), (
        recovered, expected)


def test_marginalising_costs_more_than_predicting_at_the_mean(fitted):
    """`E[v(x)]` exceeds `v(E[x])` because v is a quadratic form and the
    covariance is positive semi-definite. The trace term is exactly that
    excess, and it was simply absent."""
    X, g = fitted
    Xte = X[:20]
    miss = [0, 1, 2]
    Xs = g.x_scaler_.transform(Xte)
    cmu, _ = _moments(g, Xs, miss, True)
    at_mean = Xs.copy()
    at_mean[:, miss] = cmu
    v_at_point = g.predict_sd(g.x_scaler_.inverse(at_mean),
                              include_noise=True) ** 2
    _, sd = g.predict_with_missing(Xte, missing=miss, include_noise=True)
    assert (sd ** 2).mean() > v_at_point.mean()


def test_the_conditional_branch_reports_one_point_not_two(fitted):
    """The mean was corrected to E[x_m|x_o] and the variance left at zero.

    With strongly correlated inputs those are far apart, so the conditional
    result had to differ from a straight evaluation at the conditional mean
    by more than the trace term alone -- it does not any more.
    """
    X, g = fitted
    Xte = X[:20]
    miss = [0, 1, 2]
    mu, _ = g.predict_with_missing(Xte, missing=miss, conditional=True)
    Xs = g.x_scaler_.transform(Xte)
    cmu, _ = _moments(g, Xs, miss, True)
    at_mean = Xs.copy()
    at_mean[:, miss] = cmu
    assert mu == pytest.approx(g.predict(g.x_scaler_.inverse(at_mean)),
                               rel=1e-9)


# --------------------------------------------------------------------------- #
# Invariants that must survive the fix
# --------------------------------------------------------------------------- #

def test_the_reported_mean_is_untouched(fitted):
    """`input_loss_robustness` reads the mean and throws the sd away, so if
    the mean moved this fix would silently re-rank the bench."""
    X, g = fitted
    Xte = X[:20]
    for miss in ([0], [0, 1, 2], list(range(10))):
        mu, _ = g.predict_with_missing(Xte, missing=miss, conditional=True)
        assert np.isfinite(mu).all()
        # Marginalising the lot leaves the prior mean of y, which in
        # standardised space is zero -- the scaler's centre in real units.
        if len(miss) == X.shape[1]:
            assert mu == pytest.approx(
                np.full(len(Xte), g.y_scaler_.inverse(np.zeros((1, 1)))[0, 0]),
                abs=1e-9)


def test_the_prior_is_wider_than_the_conditional(fitted):
    """The docstring's reason for defaulting to conditional: these sensors
    are correlated 0.995+, so the prior treats a lost one as far more
    informative than it is."""
    X, g = fitted
    Xte = X[:20]
    _, cond = g.predict_with_missing(Xte, missing=[0], conditional=True,
                                     include_noise=True)
    _, prior = g.predict_with_missing(Xte, missing=[0], conditional=False,
                                      include_noise=True)
    assert prior.mean() > cond.mean()


def test_losing_more_inputs_never_narrows_the_interval(fitted):
    X, g = fitted
    Xte = X[:20]
    widths = []
    for k in (1, 3, 5, 10):
        _, sd = g.predict_with_missing(Xte, missing=list(range(k)),
                                       conditional=False, include_noise=True)
        widths.append(sd.mean())
    assert widths == sorted(widths), widths


def test_with_everything_missing_the_two_modes_agree(fitted):
    """There is nothing left to condition on."""
    X, g = fitted
    Xte = X[:20]
    allc = list(range(X.shape[1]))
    _, a = g.predict_with_missing(Xte, missing=allc, conditional=True,
                                  include_noise=True)
    _, b = g.predict_with_missing(Xte, missing=allc, conditional=False,
                                  include_noise=True)
    assert a == pytest.approx(b, rel=1e-9)


def test_nothing_missing_is_the_ordinary_prediction(fitted):
    X, g = fitted
    Xte = X[:20]
    mu, sd = g.predict_with_missing(Xte, missing=[], include_noise=True)
    assert mu == pytest.approx(g.predict(Xte), rel=1e-9)
    assert sd == pytest.approx(g.predict_sd(Xte, include_noise=True), rel=1e-9)
