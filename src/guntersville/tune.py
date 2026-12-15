"""caret-equivalent hyperparameter tuning over a rolling forecast origin.

``trainControl(method="timeslice", ...)`` resamples by walking an origin forward
through the training block.  caret then fits every point of the tuning grid on
every resample, averages RMSE across resamples, picks the best value, and refits
once on the whole training block.  This module reproduces that.

The cost is what made the original search slow: with ``initialWindow=360``,
``horizon=48`` and ~2,050 training rows, ``skip=0`` yields ~1,644 resamples, and
that is multiplied by the size of the tuning grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from . import config as cfg
from rashomon.models import SvmLinear
from rashomon.rcompat import create_time_slices


@dataclass
class TuneResult:
    """Outcome of a caret-style grid search."""
    best: dict
    grid: pd.DataFrame
    n_resamples: int
    model: object = field(default=None, repr=False)


def _rmse(pred, obs) -> float:
    d = np.asarray(pred, dtype="float64") - np.asarray(obs, dtype="float64")
    return float(np.sqrt(np.mean(d * d)))


def tune_svm_linear(
    X: pd.DataFrame,
    y: pd.Series,
    c_grid=None,
    initial_window: int = cfg.INITIAL_WINDOW,
    horizon: int = cfg.RECON_BEST_HORIZON,
    fixed_window: bool = True,
    skip: int = 0,
) -> TuneResult:
    """Reproduce ``train(method="svmLinear", tuneGrid=expand.grid(C=...))``.

    Scaling is re-estimated inside each resample, as caret's ``preProcess``
    does, so no information crosses from the held-out window into the fit.
    """
    c_grid = list(c_grid if c_grid is not None else [10.0 ** e for e in range(-6, 0)])
    Xv = np.asarray(X, dtype="float64")
    yv = np.asarray(y, dtype="float64").ravel()
    slices = create_time_slices(len(yv), initial_window, horizon, fixed_window, skip)

    scores = np.zeros((len(c_grid), len(slices)), dtype="float64")
    for j, (tr, te) in enumerate(slices):
        for i, C in enumerate(c_grid):
            model = SvmLinear(C=C).fit(Xv[tr], yv[tr])
            scores[i, j] = _rmse(model.predict(Xv[te]), yv[te])

    mean_rmse = scores.mean(axis=1)
    grid = pd.DataFrame({"C": c_grid, "RMSE": mean_rmse,
                         "RMSE_SD": scores.std(axis=1, ddof=1)})
    best_c = c_grid[int(np.argmin(mean_rmse))]
    final = SvmLinear(C=best_c).fit(Xv, yv)
    return TuneResult(best={"C": best_c}, grid=grid, n_resamples=len(slices), model=final)


def tune_pcr(
    X: pd.DataFrame,
    y: pd.Series,
    max_components: int = None,
    initial_window: int = cfg.INITIAL_WINDOW,
    horizon: int = cfg.RECON_BEST_HORIZON,
    fixed_window: bool = True,
    skip: int = 0,
) -> TuneResult:
    """Reproduce ``train(method="pcr", tuneGrid=expand.grid(ncomp=1:k))``.

    One PCA per resample serves every component count: predictions for ``k``
    components are the cumulative sum of the per-component contributions, which
    is how ``pls`` evaluates a whole ncomp range from a single decomposition.
    """
    Xv = np.asarray(X, dtype="float64")
    yv = np.asarray(y, dtype="float64").ravel()
    k_max = int(min(max_components or Xv.shape[1], Xv.shape[1]))
    slices = create_time_slices(len(yv), initial_window, horizon, fixed_window, skip)

    scores = np.zeros((k_max, len(slices)), dtype="float64")
    for j, (tr, te) in enumerate(slices):
        k = int(min(k_max, len(tr) - 1, Xv.shape[1]))
        pca = PCA(n_components=k)
        scores_tr = pca.fit_transform(Xv[tr])
        scores_te = pca.transform(Xv[te])
        for i in range(k_max):
            kk = min(i + 1, k)
            lm = LinearRegression().fit(scores_tr[:, :kk], yv[tr])
            scores[i, j] = _rmse(lm.predict(scores_te[:, :kk]), yv[te])

    mean_rmse = scores.mean(axis=1)
    grid = pd.DataFrame({"ncomp": np.arange(1, k_max + 1), "RMSE": mean_rmse,
                         "RMSE_SD": scores.std(axis=1, ddof=1)})
    best_k = int(np.argmin(mean_rmse)) + 1

    # `guntersville.models` has not existed since the estimators moved into
    # the framework package; only a stale .pyc was left behind, so this read
    # as a live import. It raised ModuleNotFoundError at the first PCR fit,
    # which is where script 02 died (review M3).
    from rashomon.models import PrincipalComponentRegression
    final = PrincipalComponentRegression(n_components=best_k).fit(Xv, yv)
    return TuneResult(best={"n_components": best_k}, grid=grid,
                      n_resamples=len(slices), model=final)
