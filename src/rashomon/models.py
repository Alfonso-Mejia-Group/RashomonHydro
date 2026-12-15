"""Model implementations matching the caret/kernlab/pls methods used in the R.

caret dispatches to kernlab for ``svmLinear`` and ``gaussprLinear``, and both of
those scale internally.  Reproducing that scaling is not optional: kernlab
standardises X *and* y, so an SVR ``epsilon`` of 0.1 is 0.1 standard deviations
of the target (~0.8 degC here), not 0.1 degC.  Fitting sklearn's SVR on raw
values would silently change the model.

Each class exposes the sklearn ``fit``/``predict`` interface so they can be
dropped into the shared trial harness.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR


# --------------------------------------------------------------------------- #
# Scaling shared by the kernlab models
# --------------------------------------------------------------------------- #

#: How a fitted model reacts to a constant column in its training window.
#:
#: ``"kernlab"``  reproduce kernlab: scale NOTHING, not even y.
#: ``"drop"``     remove the constant columns and scale the rest normally.
CONSTANT_COLUMN_MODES = ("kernlab", "drop")


def constant_columns(X) -> np.ndarray:
    """Indices of columns with zero (or undefined) variance.

    kernlab's test is ``!sapply(x, var)``, which is zero variance, and NaN
    counts because a column it cannot take the variance of is one it cannot
    scale either.
    """
    a = np.asarray(X, dtype="float64")
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    sd = a.std(axis=0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1])
    return np.flatnonzero((sd == 0) | ~np.isfinite(sd))


class _Scaler:
    """kernlab's ``scaled=TRUE``: centre and scale by the n-1 standard deviation.

    A CONSTANT COLUMN TURNS THE WHOLE THING OFF, which is kernlab's rule and
    was review finding H8. This used to skip the offending column and scale
    the rest, which is the reasonable reading and not what the library does:

        if (any(co <- !sapply(x[, scaled, drop = FALSE], var))) {
            warning(... "constant. Cannot scale data.")
            scale <- rep(FALSE, ncol(x))
        }

    `rep(FALSE, ncol(x))` is every column, and because y is scaled from
    inside the same block, y stops being scaled too. The consequences are
    not cosmetic: a dot-product GP fitted on uncentred y has no intercept,
    and `gausspr`'s fixed `var = 1` noise and `ksvm`'s `epsilon = 0.1` then
    act on raw degrees rather than standard deviations. The reviewer
    measured 5 of 8 feature sets diverging from R, the GP's test RMSE by up
    to 0.25 degC and the SVM's by up to 1.0 degC.

    `disabled_` records that it happened, so a caller can say so rather than
    reporting an unscaled fit as though it were a scaled one.
    """

    def fit(self, a: np.ndarray, enabled: bool = True) -> "_Scaler":
        a = np.asarray(a, dtype="float64")
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        const = constant_columns(a)
        self.constant_columns_ = const
        self.disabled_ = bool(not enabled or const.size)
        if self.disabled_:
            # kernlab does not centre either: `scale()` is simply not called.
            self.center_ = np.zeros(a.shape[1])
            self.scale_ = np.ones(a.shape[1])
            return self
        self.center_ = a.mean(axis=0)
        sd = a.std(axis=0, ddof=1)
        sd = np.where((sd == 0) | ~np.isfinite(sd), 1.0, sd)
        self.scale_ = sd
        return self

    def transform(self, a: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype="float64") - self.center_) / self.scale_

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return np.asarray(a, dtype="float64") * self.scale_ + self.center_

    def fit_transform(self, a: np.ndarray, enabled: bool = True) -> np.ndarray:
        return self.fit(a, enabled=enabled).transform(a)


def _fit_scalers(model, X, y):
    """Fit a model's x and y scalers together, honouring its constant-column mode.

    Shared because `GaussprLinear` and `SvmLinear` must agree: in kernlab the
    decision is taken once, in one block, and switches off x AND y. Fitting
    the two scalers independently is what let the port scale y while kernlab
    did not.

    Returns the standardised (Xs, ys). Sets `kept_columns_` -- the columns
    actually fitted on, which is all of them unless the mode is "drop".
    """
    mode = getattr(model, "constant_columns", "kernlab")
    if mode not in CONSTANT_COLUMN_MODES:
        raise ValueError(
            f"constant_columns must be one of {CONSTANT_COLUMN_MODES}, "
            f"got {mode!r}")

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64").ravel()
    const = constant_columns(X)

    if mode == "drop" and const.size:
        keep = np.setdiff1d(np.arange(X.shape[1]), const)
        if keep.size == 0:
            raise ValueError(
                "every training column is constant; there is nothing to fit")
        model.kept_columns_ = keep
        model.dropped_columns_ = const
        X = X[:, keep]
        const = constant_columns(X)          # none, by construction
    else:
        model.kept_columns_ = np.arange(X.shape[1])
        model.dropped_columns_ = np.empty(0, dtype=int)

    # kernlab decides once and applies the answer to both.
    enabled = not const.size
    model.scaling_disabled_ = not enabled
    if not enabled:
        warnings.warn(
            "Variable(s) " + ", ".join(str(int(i)) for i in const)
            + " constant. Cannot scale data. Following kernlab, scaling is "
              "switched off for EVERY column and for y, so this fit has no "
              "intercept and its noise and epsilon act on raw units. Pass "
              "constant_columns='drop' to remove the constant column instead.",
            RuntimeWarning, stacklevel=3)

    model.x_scaler_ = _Scaler().fit(X, enabled=enabled)
    model.y_scaler_ = _Scaler().fit(y.reshape(-1, 1), enabled=enabled)
    return (model.x_scaler_.transform(X),
            model.y_scaler_.transform(y.reshape(-1, 1)).ravel())


def _take_kept(model, X):
    """Subset prediction inputs to the columns the model was fitted on."""
    a = np.asarray(X, dtype="float64")
    keep = getattr(model, "kept_columns_", None)
    if keep is None or keep.size == a.shape[1]:
        return a
    return a[:, keep]


# --------------------------------------------------------------------------- #
# kernlab::gausspr with vanilladot
# --------------------------------------------------------------------------- #

def _gp_neg2ll(lam, b2, s_yy, n, v):
    """-2 log marginal likelihood of the dot-product GP, amplitude profiled out.

    For ``k(x, x') = a <x, x'>`` with noise ``a v`` the amplitude ``a`` enters
    the marginal likelihood multiplicatively and maximises in closed form at
    ``a = ys' (K + vI)^-1 ys / n``.  Substituting it leaves a cheap scalar
    function of ``v`` alone::

        -2 log L  =  n log(a_hat)  +  log|K + vI|   (+ constants)

    Both terms come from the eigenvalues ``lam`` of the p x p Gram ``Xs' Xs``
    and ``b2 = (Q' Xs' ys)^2``, so evaluating it costs O(p) however long the
    record is -- Woodbury for the quadratic form, Sylvester for the determinant.
    """
    quad = (s_yy - float((b2 / (lam + v)).sum())) / v      # ys' (K + vI)^-1 ys
    if not np.isfinite(quad) or quad <= 0:
        return np.inf
    logdet = float(np.log(lam + v).sum()) + (n - len(lam)) * np.log(v)
    return n * np.log(quad / n) + logdet


class GaussprLinear(BaseEstimator, RegressorMixin):
    """Gaussian process regression with a dot-product (linear) kernel.

    With ``vanilladot`` the covariance is ``k(x, x') = <x, x'>``, which reduces
    the GP to Bayesian linear regression -- the property the paper leans on for
    interpretability ("a canonical notion of attribution").

    Fit, on standardised X and y::

        K     = Xs Xs^T
        alpha = (K + var I)^-1 ys
        mu(x*) = k(x*, Xs) alpha

    Posterior variance::

        v(x*) = k(x*, x*) - k(x*, Xs) (K + var I)^-1 k(Xs, x*)

    Parameters
    ----------
    var
        Observation-noise variance on the standardised target.  kernlab's
        ``gausspr`` default is 1, and the R scripts never override it.  This
        value was confirmed empirically, not from the docs: ``var=1``
        reproduces the saved R metrics to all printed digits on two independent
        feature sets, while ``var=0.001`` collapses the model to ordinary least
        squares.  The regularisation is doing real work -- at ``var=1`` the test
        RMSE on ``manual_selection`` is 0.6199 against OLS's 0.6508.

        Pass ``"ml"`` to fit it by maximum marginal likelihood instead.  This
        MOVES THE MEAN, so it is a different model, not a better-calibrated
        version of the same one -- the parity path keeps the fixed value.
    amplitude
        Prior variance of the latent function, ``k(x, x') = amplitude <x, x'>``.

        The mean depends only on the RATIO ``var / amplitude``, so this scales
        every variance the model reports and changes no prediction at all.  It
        was pinned at 1 and never fitted, which is why the predictive band was
        unusable: ``var`` was serving as a regularisation strength, and adding
        it as though it were a noise variance returned an sd of roughly
        ``sd(y) * sqrt(var)`` -- at ``var=100``, 65 degC against a mean absolute
        error near 0.6.  A band 100x wider than the errors it describes is not
        conservative, it is uninformative, and it scored every candidate
        identically.

        ``"ml"`` fits it in closed form at ``ys' (K + vI)^-1 ys / n``, the
        maximum-marginal-likelihood amplitude.  ``"split"`` (the default)
        calibrates it on training rows the mean never saw, because the ML value
        is optimistic out of sample.  Scored on the held-out window with proper
        scoring rules, which punish a band for being too wide as well as too
        narrow::

            amplitude      pred sd   coverage     CRPS   log score
            1.0 (was)        3.104     100.0%   0.7730      2.0711
            "ml"             0.284      78.0%   0.3196      2.0051
            "split"          0.324      82.1%   0.3155      1.5985

        Note what COVERAGE alone says: the broken band scores 100%, five points
        from nominal and apparently the best of the three.  A band five times
        wider than the errors covers everything, and a metric that rewards it is
        measuring the wrong thing.  CRPS and the log score both rank it last.

        Because the mean is invariant to the amplitude, this changes no
        prediction, no point metric and no R parity on the mean -- only the
        uncertainty, which was the defect.  It DOES change the standard
        deviation R reports; pass ``amplitude=1.0`` for the original.
    """

    def __init__(self, var: float | str = 1.0, solver: str = "auto",
                 amplitude: float | str = "split", cal_fraction: float = 0.25,
                 cal_gap: int = 36, constant_columns: str = "kernlab"):
        self.var = var
        self.solver = solver
        self.amplitude = amplitude
        self.cal_fraction = cal_fraction
        self.cal_gap = cal_gap
        # "kernlab" reproduces the library, including its rule that one
        # constant column switches off all scaling. "drop" removes the
        # constant columns instead, which is the better model and not what
        # the thesis was fitted with. See `_fit_scalers`.
        self.constant_columns = constant_columns

    def _resolve_hypers(self, Xs, ys):
        """Set ``var_`` and ``amplitude_``, fitting either if asked."""
        n, p = Xs.shape
        want_ml = (isinstance(self.var, str) or isinstance(self.amplitude, str))
        if not want_ml:
            self.var_ = float(self.var)
            self.amplitude_ = float(self.amplitude)
            self.log_marginal_likelihood_ = None
            return

        lam, Q = np.linalg.eigh(Xs.T @ Xs)
        lam = np.clip(lam, 0.0, None)
        b2 = (Q.T @ (Xs.T @ ys)) ** 2
        s_yy = float(ys @ ys)
        if n < p:   # the Sylvester identity below assumes n >= p
            raise ValueError("fitting GP hyperparameters needs n >= p")

        if isinstance(self.var, str):
            if self.var != "ml":
                raise ValueError(f"var must be a float or 'ml', got {self.var!r}")
            from scipy.optimize import minimize_scalar
            # Optimise in log space: v spans orders of magnitude and the
            # likelihood is far better behaved there.  The bracket is wide
            # enough to contain both the OLS limit and total shrinkage.
            r = minimize_scalar(
                lambda t: _gp_neg2ll(lam, b2, s_yy, n, float(np.exp(t))),
                bounds=(np.log(1e-10), np.log(1e10)), method="bounded",
                options={"xatol": 1e-6})
            self.var_ = float(np.exp(r.x))
        else:
            self.var_ = float(self.var)

        quad = (s_yy - float((b2 / (lam + self.var_)).sum())) / self.var_
        if isinstance(self.amplitude, str):
            if self.amplitude == "ml":
                self.amplitude_ = float(max(quad / n, 1e-300))
            elif self.amplitude == "split":
                self.amplitude_ = self._split_amplitude(Xs, ys)
            else:
                raise ValueError(
                    "amplitude must be a float, 'ml' or 'split', got "
                    f"{self.amplitude!r}")
        else:
            self.amplitude_ = float(self.amplitude)
        self.log_marginal_likelihood_ = float(
            -0.5 * (_gp_neg2ll(lam, b2, s_yy, n, self.var_)
                    + n * np.log(2 * np.pi) + n))

    def _split_amplitude(self, Xs, ys) -> float:
        """Calibrate the amplitude on training rows the MEAN never saw.

        The marginal-likelihood amplitude is right about the window it was fitted
        on and optimistic about any other.  Measured here: it predicts a noise sd
        of 0.2755 degC against an actual training residual sd of 0.2701 and 96.2%
        coverage of a nominal 95% band -- correct to three digits in sample --
        and 78.0% on the test window, which is 2.21x harder.  An in-sample
        variance estimate cannot see that, and the direction of the error is the
        dangerous one: an interval that is too narrow asserts confidence it has
        not earned, where one that is too wide merely says little.

        So the mean is fitted on a leading block, the amplitude is matched to the
        squared residuals on a trailing block it did not see, and the mean is
        then refitted on everything.  Only the variance SCALE comes from the held
        out rows, so no accuracy is given up -- and because the amplitude does
        not enter the mean, nothing about the prediction depends on the split.

        ``cal_gap`` drops rows between the two blocks.  Centred moving averages
        put future information on both sides of any cut, so without a gap the
        calibration block is contaminated by the block the mean was fitted on and
        reports the easy number again, one level further down.
        """
        n = len(ys)
        n_fit = int(round(n * (1.0 - self.cal_fraction)))
        gap = int(self.cal_gap)
        if n_fit < Xs.shape[1] + 2 or n - n_fit - gap < 30:
            # Not enough record to split; the in-sample estimate is the only
            # one available, and saying so beats inventing a split.
            self.cal_rows_ = 0
            lam, Q = np.linalg.eigh(Xs.T @ Xs)
            b2 = (Q.T @ (Xs.T @ ys)) ** 2
            quad = (float(ys @ ys)
                    - float((b2 / (np.clip(lam, 0, None) + self.var_)).sum())) / self.var_
            return float(max(quad / n, 1e-300))

        Xa, ya = Xs[:n_fit], ys[:n_fit]
        Xb, yb = Xs[n_fit + gap:], ys[n_fit + gap:]
        A = Xa.T @ Xa
        A[np.diag_indices_from(A)] += self.var_
        L = np.linalg.cholesky(A)
        w = _cho_solve(L, Xa.T @ ya)
        resid = yb - Xb @ w
        # Unit-amplitude predictive variance: latent (Woodbury) plus noise.
        z = _cho_solve_mat(L, Xb.T)
        unit = self.var_ * np.einsum("ij,ji->i", Xb, z) + self.var_
        self.cal_rows_ = int(len(yb))
        return float(max(np.mean(resid ** 2) / max(np.mean(unit), 1e-300), 1e-300))

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").ravel()

        Xs, ys = _fit_scalers(self, X, y)

        n, p = Xs.shape
        self._resolve_hypers(Xs, ys)
        solver = self.solver
        if solver == "auto":
            # The dual costs O(n^3) and O(n^2) memory; the primal costs O(np^2).
            # With n in the tens of thousands and p < 40 the dual is infeasible,
            # and the two are algebraically identical for a dot-product kernel.
            solver = "dual" if n <= max(p, 2000) else "primal"
        self.solver_ = solver

        if solver == "dual":
            K = Xs @ Xs.T
            K[np.diag_indices_from(K)] += self.var_
            self.L_ = np.linalg.cholesky(K)
            self.alpha_ = _cho_solve(self.L_, ys)
            self.X_train_ = Xs
        else:
            # Primal (weight-space) form.  For k(x, x') = <x, x'> the GP is
            # Bayesian linear regression with a unit-variance prior, so by the
            # push-through identity
            #     Xs^T (Xs Xs^T + vI)^-1 = (Xs^T Xs + vI)^-1 Xs^T
            # and by Woodbury
            #     I - Xs^T (Xs Xs^T + vI)^-1 Xs = v (Xs^T Xs + vI)^-1
            # giving identical mean and variance at O(np^2 + p^3).
            A = Xs.T @ Xs
            A[np.diag_indices_from(A)] += self.var_
            self.A_chol_ = np.linalg.cholesky(A)
            self.w_ = _cho_solve(self.A_chol_, Xs.T @ ys)
            self.X_train_ = None

        # Correlation structure of the standardised inputs, so a missing input
        # can be marginalised CONDITIONALLY on the ones still present rather
        # than against its marginal prior.  With collinear inputs the difference
        # is large: treating a sensor correlated 0.99 with its neighbours as
        # independent inflates the interval by roughly an order of magnitude.
        self.input_cov_ = (Xs.T @ Xs) / max(n - 1, 1)
        self.n_train_ = n
        self.n_features_in_ = p
        return self

    def predict(self, X):
        Xs = self.x_scaler_.transform(_take_kept(self, X))
        if self.solver_ == "dual":
            mu_s = (Xs @ self.X_train_.T) @ self.alpha_
        else:
            mu_s = Xs @ self.w_
        return self.y_scaler_.inverse(mu_s.reshape(-1, 1)).ravel()

    def predict_sd(self, X, include_noise: bool = False) -> np.ndarray:
        """Posterior standard deviation, in the ORIGINAL units of y (degC).

        This is the quantity the R script computes as::

            variance_pre  <- predict(model, newdata, type="sdeviation")
            variance_final <- variance_pre - model@scaling$y.scale$`scaled:center`

        kernlab un-scales the deviation with the full affine map
        (``sd * scale + center``); subtracting the centre removes the spurious
        offset, leaving ``sd * scale``.  We return that directly.

        Parameters
        ----------
        include_noise
            ``False`` (default, matching the R) returns the uncertainty of the
            latent mean.  ``True`` adds the observation noise to give a genuine
            predictive interval for a new observation.
        """
        Xs = self.x_scaler_.transform(_take_kept(self, X))
        if self.solver_ == "dual":
            k_star = Xs @ self.X_train_.T              # (m, n)
            v = _cho_solve_mat(self.L_, k_star.T)      # (n, m)
            prior = np.einsum("ij,ij->i", Xs, Xs)      # diag of k(x*, x*)
            var_s = prior - np.einsum("ij,ji->i", k_star, v)
        else:
            # Woodbury equivalent: v * x*^T (Xs^T Xs + vI)^-1 x*
            z = _cho_solve_mat(self.A_chol_, Xs.T)     # (p, m)
            var_s = self.var_ * np.einsum("ij,ji->i", Xs, z)
        if include_noise:
            var_s = var_s + self.var_
        # Both the latent variance and the noise are expressed per unit of prior
        # amplitude, so the amplitude scales them together.  At the default of 1
        # this multiplies by one and nothing moves.
        var_s = np.clip(var_s, 0.0, None) * self.amplitude_
        return np.sqrt(var_s) * self.y_scaler_.scale_[0]

    def predict_interval(self, X, z: float = 1.959963985, include_noise: bool = True):
        """Mean and symmetric interval.

        The R uses ``z = 2``; the default here is the exact 95% normal quantile.
        Pass ``z=2.0, include_noise=False`` to reproduce the original figures.
        """
        mu = self.predict(X)
        sd = self.predict_sd(X, include_noise=include_noise)
        return mu, mu - z * sd, mu + z * sd

    def predict_with_missing(self, X, missing=None, include_noise: bool = False,
                             conditional: bool = True):
        """Predict with some inputs unavailable, marginalising them out exactly.

        Standard GP regression has no general answer for a missing input -- the
        kernel needs a value.  With a **dot-product kernel** it does, because the
        GP is then Bayesian linear regression and the missing dimension can be
        integrated out in closed form.

        On standardised inputs a missing ``x_j`` has prior ``N(0, 1)``, so

            E[mu]   = sum_{k present} w_k x_k          (the missing term drops)
            Var[mu] = Var_present + sum_{j missing} w_j^2

        The prediction degrades toward the conditional mean and the interval
        widens by exactly the amount of signal that was lost.  No imputation, no
        silent substitution -- the model reports that it knows less.

        This is an operational argument for the linear kernel, not only a
        parsimony one: a non-linear kernel has no closed form here and would
        need imputation, which fabricates a value and leaves the interval
        unchanged, i.e. confidently wrong.

        Parameters
        ----------
        missing
            Column names or integer indices unavailable at prediction time.
            Alternatively leave them as NaN in ``X`` and they are detected.
        conditional
            Marginalise over ``p(x_missing | x_observed)`` (default) rather than
            the marginal prior.  This matters whenever inputs are correlated:
            the ten depth-string sensors here are pairwise correlated 0.995 to
            0.9999, so the prior treats a lost sensor as far more informative
            than it is and over-widens the interval by roughly 8x.  The
            conditional form uses what the surviving sensors already imply.

        Returns
        -------
        (mean, sd) in the original units of y.
        """
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        values = X.to_numpy(dtype="float64")

        idx = set()
        if missing is not None:
            cols = list(X.columns)
            for m in missing:
                idx.add(cols.index(m) if isinstance(m, str) else int(m))
        nan_cols = np.flatnonzero(np.isnan(values).all(axis=0))
        idx.update(int(i) for i in nan_cols)
        idx = sorted(idx)

        # `missing` names columns of the ORIGINAL design. Under
        # constant_columns="drop" the model was fitted on a subset, so the
        # indices have to be carried across -- and a request to marginalise
        # a column that was dropped is satisfied by doing nothing, because a
        # constant input carries no weight to integrate out.
        keep = getattr(self, "kept_columns_", None)
        if keep is not None and keep.size != values.shape[1]:
            pos = {int(c): k for k, c in enumerate(keep)}
            idx = sorted({pos[i] for i in idx if i in pos})
            values = values[:, keep]

        # Standardise, then zero the missing columns: zero IS the prior mean of
        # a standardised input, so this is marginalisation, not imputation.
        Xs = self.x_scaler_.transform(np.nan_to_num(values, nan=0.0))
        if idx:
            Xs[:, idx] = 0.0

        w = self.w_ if self.solver_ == "primal" else self.X_train_.T @ self.alpha_

        # THE MOMENTS OF x_missing ARE SETTLED FIRST, and the missing columns
        # are replaced by that distribution's MEAN before anything at all is
        # evaluated. The mean correction used to be applied to `mu_s` alone,
        # after the variance had already been computed with the columns at
        # zero -- so the conditional branch predicted at E[x_m | x_o] and
        # reported the uncertainty of a prediction at the prior mean, two
        # different points, in the same call.
        cond_cov = None
        if idx:
            obs = [j for j in range(Xs.shape[1]) if j not in set(idx)]
            if conditional and obs:
                # Marginalise over p(x_missing | x_observed).  For jointly
                # Gaussian standardised inputs this is closed form:
                #   E[x_m | x_o]   = S_mo S_oo^-1 x_o
                #   Cov[x_m | x_o] = S_mm - S_mo S_oo^-1 S_om
                # The conditional mean shifts the prediction back toward what
                # the surviving inputs imply, and the conditional covariance --
                # not the prior -- sets the added variance.
                S = self.input_cov_
                S_oo = S[np.ix_(obs, obs)]
                S_mo = S[np.ix_(idx, obs)]
                S_mm = S[np.ix_(idx, idx)]
                # Ridge for numerical safety; the inputs here are near-singular.
                S_oo = S_oo + 1e-10 * np.eye(len(obs))
                gain = np.linalg.solve(S_oo, S_mo.T).T          # S_mo S_oo^-1
                Xs[:, idx] = Xs[:, obs] @ gain.T
                cond_cov = S_mm - gain @ S_mo.T
            else:
                # Prior marginalisation: standardised inputs are N(0, I), so
                # the mean is the zero already in place.
                cond_cov = np.eye(len(idx))

        mu_s = Xs @ w

        if self.solver_ == "primal":
            z = _cho_solve_mat(self.A_chol_, Xs.T)
            var_s = self.var_ * np.einsum("ij,ji->i", Xs, z)
        else:
            k_star = Xs @ self.X_train_.T
            v = _cho_solve_mat(self.L_, k_star.T)
            var_s = (np.einsum("ij,ij->i", Xs, Xs)
                     - np.einsum("ij,ji->i", k_star, v))

        # Variance from not knowing x_missing. Kept SEPARATE from the GP's
        # own variance because the two are on different scales -- see the
        # amplitude note below, which is the whole of review finding H7.
        extra = 0.0
        if idx:
            extra = float(w[idx] @ cond_cov @ w[idx])

            # E[v(x)] IS NOT v(E[x]). The latent variance is a quadratic form
            # v(x) = x' M x in both solvers, and for x_m ~ N(mu, Sigma)
            #
            #     E[x' M x] = xbar' M xbar + trace(M_mm Sigma)
            #
            # The first part is what the line above computed, now that the
            # missing columns hold the right mean. The second was missing
            # outright, so the reported uncertainty omitted the curvature of
            # the variance surface over everything x_missing could have been
            # -- the larger the gap being marginalised, the more it left out.
            # It is per unit of prior amplitude, like the rest of this term.
            var_s = var_s + float(np.trace(
                self._latent_quadratic_block(idx) @ cond_cov))

        if include_noise:
            var_s = var_s + self.var_

        # AMPLITUDE SCALES THE GP'S TERMS, NOT THIS ONE. The latent variance
        # and the noise are expressed per unit of prior amplitude, exactly as
        # `predict_sd` documents, so the amplitude multiplies them together.
        #
        # `extra` is not on that scale. It is w' Cov[x_m | x_o] w, with `w`
        # the POSTERIOR MEAN weights, which already map standardised x to
        # standardised y -- a variance in standardised-y units, finished.
        # Adding it before this line multiplied it by an amplitude it was
        # never expressed in. While the amplitude was pinned at 1 that was a
        # multiplication by one and nothing moved; once it was fitted it
        # became a silent shrinkage of the one term that exists to say the
        # model knows less. Measured on a ten-sensor string with a fitted
        # amplitude of 0.107, the term came out at 0.108 of its true value.
        #
        # A metric that rewards degrading gracefully was reading an
        # uncertainty that barely grew when an input was taken away.
        var_s = np.clip(var_s, 0.0, None) * self.amplitude_
        var_s = var_s + extra
        mean = self.y_scaler_.inverse(mu_s.reshape(-1, 1)).ravel()
        sd = np.sqrt(var_s) * self.y_scaler_.scale_[0]
        return mean, sd

    def _latent_quadratic_block(self, idx) -> np.ndarray:
        """The ``idx`` block of M, where the latent variance is ``x' M x``.

        Needed because ``E[x' M x]`` over a random ``x_missing`` carries a
        ``trace(M_mm Cov)`` term that evaluating at a point cannot produce.
        Both solvers give a pure quadratic form, with no linear or constant
        part, which is what makes the identity exact rather than an
        approximation:

            primal   v(x) = var * x' A^-1 x,  A = Xtr'Xtr + var I
            dual     v(x) = x' (I - Xtr' K^-1 Xtr) x,  K = Xtr Xtr' + var I

        Returned per unit of prior amplitude, matching ``predict_sd``.
        """
        idx = list(idx)
        if self.solver_ == "primal":
            e = np.zeros((self.A_chol_.shape[0], len(idx)))
            e[idx, np.arange(len(idx))] = 1.0
            return self.var_ * _cho_solve_mat(self.A_chol_, e)[idx, :]
        Xm = self.X_train_[:, idx]
        return np.eye(len(idx)) - Xm.T @ _cho_solve_mat(self.L_, Xm)

    @property
    def coef_(self) -> np.ndarray:
        """Equivalent linear weights, in standardised-X / standardised-y units.

        Because the kernel is a plain dot product, the GP mean is linear:
        ``mu_s(x) = <x_s, w>``.  These are the attributions the interpretability
        argument rests on.
        """
        return self.X_train_.T @ self.alpha_ if self.solver_ == "dual" else self.w_

    def coef_original_units(self) -> np.ndarray:
        """Linear weights expressed as d(y in degC) / d(x in native units)."""
        return self.coef_ * self.y_scaler_.scale_[0] / self.x_scaler_.scale_


def _cho_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(L.T, np.linalg.solve(L, b))


def _cho_solve_mat(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.linalg.solve(L.T, np.linalg.solve(L, B))


# --------------------------------------------------------------------------- #
# kernlab::ksvm epsilon-SVR with vanilladot
# --------------------------------------------------------------------------- #

class SvmLinear(BaseEstimator, RegressorMixin):
    """Linear epsilon-SVR with kernlab's scaling conventions.

    caret's recipe is ``preProcess="scale"`` followed by ksvm's own
    ``scaled=TRUE``.  Composing them (divide by sd, then centre and scale the
    result) is algebraically identical to standardising once, which is what we
    do.  The important consequence is that ``epsilon`` and ``C`` act on
    standardised y.
    """

    def __init__(self, C: float = 1.0, epsilon: float = 0.1, tol: float = 1e-3,
                 max_iter: int = -1, constant_columns: str = "kernlab"):
        self.C = C
        self.epsilon = epsilon
        self.tol = tol
        self.max_iter = max_iter
        self.constant_columns = constant_columns

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").ravel()
        Xs, ys = _fit_scalers(self, X, y)

        self.model_ = SVR(kernel="linear", C=self.C, epsilon=self.epsilon,
                          tol=self.tol, max_iter=self.max_iter)
        self.model_.fit(Xs, ys)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        Xs = self.x_scaler_.transform(_take_kept(self, X))
        return self.y_scaler_.inverse(self.model_.predict(Xs).reshape(-1, 1)).ravel()

    @property
    def n_support_(self) -> int:
        """Support-vector count -- the R logs this as ``svr_nSV``."""
        return int(self.model_.support_.shape[0])

    @property
    def intercept_scaled_(self) -> float:
        """kernlab reports ``-b``; sklearn reports ``intercept_``."""
        return float(self.model_.intercept_[0])


# --------------------------------------------------------------------------- #
# pls::pcr
# --------------------------------------------------------------------------- #

class PrincipalComponentRegression(BaseEstimator, RegressorMixin):
    """Principal components regression, matching ``pls::pcr`` defaults.

    ``pls::pcr`` centres X and y but does NOT scale them (``scale=FALSE``), so
    components follow the covariance structure in native units.
    """

    def __init__(self, n_components: int = 1):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").ravel()
        k = int(min(self.n_components, X.shape[1], max(1, X.shape[0] - 1)))
        self.pca_ = PCA(n_components=k)           # PCA centres, does not scale
        scores = self.pca_.fit_transform(X)
        self.lm_ = LinearRegression().fit(scores, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.lm_.predict(self.pca_.transform(np.asarray(X, dtype="float64")))


# --------------------------------------------------------------------------- #
# stats::glm, family = gaussian
# --------------------------------------------------------------------------- #

def r_aliased_columns(X: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Indices of columns R's ``lm`` would drop as aliased.

    R fits via ``dqrdc2``, a pivoted QR that walks the columns left to right and
    rejects any whose norm, after projecting out the columns already accepted,
    has fallen below ``tol`` times its original norm.  Rejected columns get an
    ``NA`` coefficient and play no part in the fit.

    This matters rather than being a pedantic detail. Any feature set holding
    an exact linear identity among its columns -- a total alongside its own
    parts, which is how it usually arises -- is EXACTLY rank-deficient. The
    case this was found on defined ``QT = QG + QS``.  sklearn's ``LinearRegression`` uses ``lstsq``, whose
    minimum-norm solution spreads weight across the collinear group and gives
    visibly different metrics (up to 2.8e-2 RMSE here).  Dropping columns the way
    R does reproduces the original results.
    """
    X = np.asarray(X, dtype="float64")
    n, p = X.shape
    original = np.linalg.norm(X, axis=0)
    basis: list[np.ndarray] = []
    aliased: list[int] = []

    for j in range(p):
        v = X[:, j].copy()
        for q in basis:
            v -= (q @ v) * q
        norm = np.linalg.norm(v)
        if original[j] > 0 and norm <= tol * original[j]:
            aliased.append(j)
        else:
            basis.append(v / norm if norm > 0 else v)
    return np.asarray(aliased, dtype=int)


class GaussianGLM(BaseEstimator, RegressorMixin):
    """A Gaussian-family GLM with the identity link is ordinary least squares.

    Rank-deficient designs are handled the way R's ``lm``/``glm`` handle them:
    aliased columns are dropped rather than given minimum-norm weights.  See
    :func:`r_aliased_columns`.
    """

    def __init__(self, drop_aliased: bool = True, tol: float = 1e-7):
        self.drop_aliased = drop_aliased
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").ravel()
        if self.drop_aliased:
            # R includes the intercept as the first column of the QR, so the
            # rank test is applied to the centred design.
            self.aliased_ = r_aliased_columns(
                np.column_stack([np.ones(len(X)), X]), tol=self.tol
            )
            self.aliased_ = self.aliased_[self.aliased_ > 0] - 1
        else:
            self.aliased_ = np.asarray([], dtype=int)
        self.kept_ = np.setdiff1d(np.arange(X.shape[1]), self.aliased_)
        self.lm_ = LinearRegression().fit(X[:, self.kept_], y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype="float64")
        return self.lm_.predict(X[:, self.kept_])

    @property
    def intercept_(self) -> float:
        """The R logs ``finalModel$coefficients[[1]]``, i.e. the intercept."""
        return float(self.lm_.intercept_)

    @property
    def coef_(self) -> np.ndarray:
        return self.lm_.coef_


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

#: caret method name -> (estimator factory, tuning grid)
#: Grids reproduce the ``tuneGrid`` arguments in the R scripts.
MODEL_REGISTRY = {
    "svmLinear": (SvmLinear, {"C": [10.0 ** e for e in range(-6, 0)]}),
    "gaussprLinear": (GaussprLinear, {}),
    "pcr": (PrincipalComponentRegression, {"n_components": None}),  # filled per-dataset
    "glm": (GaussianGLM, {}),
}
