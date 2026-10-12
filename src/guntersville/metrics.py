"""Goodness-of-fit metrics matching hydroGOF's definitions.

hydroGOF takes arguments in ``(sim, obs)`` order -- the opposite of most Python
metric APIs -- and the R scripts rely on that order for the signed metrics.  The
signatures here keep ``(sim, obs)`` so a reader comparing against the R does not
have to mentally transpose.

The standard-deviation-based metrics use the n-1 denominator (R's ``sd``), not
numpy's default ddof=0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pair(sim, obs) -> tuple[np.ndarray, np.ndarray]:
    sim = np.asarray(sim, dtype="float64").ravel()
    obs = np.asarray(obs, dtype="float64").ravel()
    if sim.shape != obs.shape:
        raise ValueError(f"length mismatch: sim={sim.shape} obs={obs.shape}")
    ok = np.isfinite(sim) & np.isfinite(obs)
    return sim[ok], obs[ok]


def me(sim, obs) -> float:
    """Mean error (bias).  hydroGOF::me -- mean(sim - obs)."""
    s, o = _pair(sim, obs)
    return float(np.mean(s - o))


def mae(sim, obs) -> float:
    """hydroGOF::mae."""
    s, o = _pair(sim, obs)
    return float(np.mean(np.abs(s - o)))


def mse(sim, obs) -> float:
    """hydroGOF::mse."""
    s, o = _pair(sim, obs)
    return float(np.mean((s - o) ** 2))


def rmse(sim, obs) -> float:
    """hydroGOF::rmse."""
    return float(np.sqrt(mse(sim, obs)))


def nse(sim, obs) -> float:
    """Nash-Sutcliffe efficiency.  hydroGOF::NSE."""
    s, o = _pair(sim, obs)
    denom = np.sum((o - np.mean(o)) ** 2)
    if denom == 0:
        return np.nan
    return float(1.0 - np.sum((s - o) ** 2) / denom)


def mnse(sim, obs, j: int = 1) -> float:
    """Modified Nash-Sutcliffe efficiency.  hydroGOF::mNSE, default j=1."""
    s, o = _pair(sim, obs)
    denom = np.sum(np.abs(o - np.mean(o)) ** j)
    if denom == 0:
        return np.nan
    return float(1.0 - np.sum(np.abs(s - o) ** j) / denom)


def kge(sim, obs) -> float:
    """Kling-Gupta efficiency, hydroGOF's default method="2009", s=(1,1,1).

        KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
        alpha = sd(sim)/sd(obs)      beta = mean(sim)/mean(obs)

    sd uses the n-1 denominator to match R.
    """
    s, o = _pair(sim, obs)
    if len(s) < 2:
        return np.nan
    r = r_pearson(s, o)
    sd_o = np.std(o, ddof=1)
    mean_o = np.mean(o)
    if sd_o == 0 or mean_o == 0:
        return np.nan
    alpha = np.std(s, ddof=1) / sd_o
    beta = np.mean(s) / mean_o
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def r_pearson(sim, obs) -> float:
    """Pearson correlation.  R's cor(sim, obs)."""
    s, o = _pair(sim, obs)
    if len(s) < 2:
        return np.nan
    sd_s, sd_o = np.std(s, ddof=1), np.std(o, ddof=1)
    if sd_s == 0 or sd_o == 0:
        return np.nan
    return float(np.corrcoef(s, o)[0, 1])


# --------------------------------------------------------------------------- #
# Bundles
# --------------------------------------------------------------------------- #

#: The 4 metrics x 3 datasets the R model_eval() emits, in its column order.
MODEL_EVAL_ORDER = [
    "model_train_MSE", "model_test_MSE", "model_full_MSE",
    "model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
    "model_train_MAE", "model_test_MAE", "model_full_MAE",
    "model_train_ME", "model_test_ME", "model_full_ME",
]


def model_eval(
    pred_train, y_train, pred_test, y_test, pred_full, y_full
) -> dict[str, float]:
    """Port of the R ``model_eval`` helper, returning its 12 metrics by name."""
    pairs = {"train": (pred_train, y_train),
             "test": (pred_test, y_test),
             "full": (pred_full, y_full)}
    out: dict[str, float] = {}
    for metric_name, fn in [("MSE", mse), ("RMSE", rmse), ("MAE", mae), ("ME", me)]:
        for split, (p, y) in pairs.items():
            out[f"model_{split}_{metric_name}"] = fn(p, y)
    return {k: out[k] for k in MODEL_EVAL_ORDER}


def summary_metrics(sim, obs) -> dict[str, float]:
    """The metric bundle used by ReconstructionValidation.R."""
    return {
        "KGE": kge(sim, obs),
        "mNSE": mnse(sim, obs),
        "NSE": nse(sim, obs),
        "rPearson": r_pearson(sim, obs),
    }


def compare_to_reference(
    got: pd.DataFrame,
    reference_csv,
    keys: list[str],
    value_cols: list[str],
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> pd.DataFrame:
    """Join a computed metrics table against a saved R output and report deltas.

    Returns one row per (key, metric) with the R value, the Python value, the
    absolute and relative difference, and a pass flag.
    """
    ref = pd.read_csv(reference_csv)
    merged = got.merge(ref, on=keys, suffixes=("_py", "_r"), how="outer",
                       indicator=True)
    rows = []
    for col in value_cols:
        py = pd.to_numeric(merged[f"{col}_py"], errors="coerce")
        r = pd.to_numeric(merged[f"{col}_r"], errors="coerce")
        diff = (py - r).abs()
        rel = diff / r.abs().replace(0, np.nan)
        for i in merged.index:
            rows.append({
                **{k: merged.loc[i, k] for k in keys},
                "metric": col,
                "r": r[i],
                "python": py[i],
                "abs_diff": diff[i],
                "rel_diff": rel[i],
                "pass": bool(np.isclose(py[i], r[i], rtol=rtol, atol=atol,
                                        equal_nan=True)),
                "match": merged.loc[i, "_merge"],
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Uncertainty quality
# --------------------------------------------------------------------------- #
#
# A model that reports intervals is only more useful than one that does not if
# those intervals are trustworthy.  Scoring them is what stops "it produces
# uncertainty" from being an unearned point in a model's favour -- an
# over-confident interval is worse than none, because it invites decisions the
# model cannot support.

def picp(lower, upper, obs) -> float:
    """Prediction Interval Coverage Probability.

    Fraction of observations falling inside the interval.  For a nominal 95%
    interval this should be ~0.95; materially below means over-confidence.
    """
    lo = np.asarray(lower, dtype="float64").ravel()
    hi = np.asarray(upper, dtype="float64").ravel()
    o = np.asarray(obs, dtype="float64").ravel()
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(o)
    if ok.sum() == 0:
        return np.nan
    return float(np.mean((o[ok] >= lo[ok]) & (o[ok] <= hi[ok])))


def mean_interval_width(lower, upper) -> float:
    """Average interval width, in the units of the target.

    Read alongside PICP: coverage is trivially achievable by widening, so the
    pair together describe usefulness where either alone does not.
    """
    lo = np.asarray(lower, dtype="float64").ravel()
    hi = np.asarray(upper, dtype="float64").ravel()
    ok = np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean(hi[ok] - lo[ok])) if ok.any() else np.nan


def interval_score(lower, upper, obs, alpha: float = 0.05) -> float:
    """Winkler interval score -- width plus a penalty for each miss.

    Proper: it cannot be improved by widening or narrowing alone, so it ranks
    interval quality where PICP and width individually cannot.  Lower is better.
    """
    lo = np.asarray(lower, dtype="float64").ravel()
    hi = np.asarray(upper, dtype="float64").ravel()
    o = np.asarray(obs, dtype="float64").ravel()
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(o)
    if ok.sum() == 0:
        return np.nan
    lo, hi, o = lo[ok], hi[ok], o[ok]
    width = hi - lo
    below = (2.0 / alpha) * np.clip(lo - o, 0, None)
    above = (2.0 / alpha) * np.clip(o - hi, 0, None)
    return float(np.mean(width + below + above))


def crps_gaussian(mean, sd, obs) -> float:
    """CRPS for a Gaussian predictive distribution, closed form.

    Scores the whole predictive distribution rather than one interval, and
    reduces to MAE when the distribution collapses to a point -- so a
    deterministic model can be compared against a probabilistic one on the same
    scale.  Lower is better.
    """
    from scipy.stats import norm
    mu = np.asarray(mean, dtype="float64").ravel()
    s = np.asarray(sd, dtype="float64").ravel()
    o = np.asarray(obs, dtype="float64").ravel()
    ok = np.isfinite(mu) & np.isfinite(s) & np.isfinite(o) & (s > 0)
    if ok.sum() == 0:
        return np.nan
    mu, s, o = mu[ok], s[ok], o[ok]
    z = (o - mu) / s
    return float(np.mean(s * (z * (2 * norm.cdf(z) - 1)
                              + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def uncertainty_report(model, X, obs, z: float = 1.959963985,
                       include_noise: bool = True) -> dict:
    """Uncertainty metrics for a model exposing ``predict_sd``.

    Returns NaNs rather than omitting keys for models that produce no
    uncertainty, so deterministic and probabilistic candidates stay directly
    comparable in one table.
    """
    blank = {"PICP": np.nan, "interval_width": np.nan,
             "interval_score": np.nan, "CRPS": np.nan}
    if not hasattr(model, "predict_sd"):
        return blank
    mu = model.predict(X)
    sd = model.predict_sd(X, include_noise=include_noise)
    lo, hi = mu - z * sd, mu + z * sd
    return {
        "PICP": picp(lo, hi, obs),
        "interval_width": mean_interval_width(lo, hi),
        "interval_score": interval_score(lo, hi, obs),
        "CRPS": crps_gaussian(mu, sd, obs),
    }
