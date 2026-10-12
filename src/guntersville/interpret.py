"""Shapley-based interpretability, used as a selection axis.

Every model family in this study -- GP with a dot-product kernel, GLM, linear
SVR, and PCR -- is **linear in the original features**. PCR included: a PCA
projection followed by a linear regression composes to a single linear map. For
a linear model the Shapley value has a closed form,

    phi_j(x) = w_j * (x_j - E[x_j])

so attributions are exact and instant, with no sampling and no background-set
approximation. That is itself a result: a neural network on the same problem
would need KernelSHAP, which is expensive, approximate, and sensitive to the
choice of background distribution. Restricting the model class to one where
attribution is exact is part of what "interpretable" buys.

Three things are measured here, in increasing order of how much they matter for
a high-stakes decision:

1. **Concentration** -- how few features carry the explanation. A model whose
   output is explained by three variables is easier to defend than one needing
   twenty, even at equal accuracy.
2. **Stability** -- whether the attribution ranking holds across the record. An
   explanation that reorders itself case by case is not an explanation a
   regulator can rely on.
3. **Rashomon-set disagreement** -- whether models of *equal accuracy* disagree
   about which variables drive the target. This is the measure that matters
   most, and it is invisible unless the whole set is examined. Where near-optimal
   models disagree, no single model's attribution can be reported as "what
   drives water temperature" without naming the model; where they agree, the
   attribution is a property of the data rather than of the fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import (
    GaussprLinear,
    GaussianGLM,
    PrincipalComponentRegression,
    SvmLinear,
)


def linear_coefficients(model, n_features: int = None) -> np.ndarray:
    """Effective weights in the ORIGINAL feature units, d(y) / d(x_j).

    Each family stores its fit differently -- scaled duals, PCA loadings, a
    support-vector expansion -- so they are reduced to a common representation
    before anything is compared.
    """
    if isinstance(model, GaussprLinear):
        return model.coef_original_units()

    if isinstance(model, GaussianGLM):
        p = n_features if n_features is not None else model.n_features_in_
        w = np.zeros(int(p), dtype="float64")
        w[model.kept_] = model.lm_.coef_
        return w

    if isinstance(model, SvmLinear):
        # sklearn fits on standardised X and y; undo both scalings.
        w_scaled = np.asarray(model.model_.coef_, dtype="float64").ravel()
        return w_scaled * model.y_scaler_.scale_[0] / model.x_scaler_.scale_

    if isinstance(model, PrincipalComponentRegression):
        # PCA is linear: y = beta^T (V^T (x - mu)) = (V beta)^T (x - mu).
        return np.asarray(model.pca_.components_.T @ model.lm_.coef_,
                          dtype="float64").ravel()

    # A scaled pipeline is still linear in the original features: the scaler is
    # an affine map, so w_original = w_scaled / sd.
    steps = getattr(model, "named_steps", None)
    if steps:
        scaler = steps.get("standardscaler")
        final = list(steps.values())[-1]
        w = np.asarray(getattr(final, "coef_", []), dtype="float64").ravel()
        if w.size and scaler is not None and getattr(scaler, "scale_", None) is not None:
            return w / scaler.scale_
        if w.size:
            return w

    # sklearn's linear models expose weights directly and are linear in the
    # original features, so exact Shapley applies to them too.
    coef = getattr(model, "coef_", None)
    if coef is not None:
        w = np.asarray(coef, dtype="float64").ravel()
        if n_features is None or len(w) == n_features:
            return w

    raise TypeError(f"no closed-form linear weights for {type(model).__name__}")


def shapley_values(model, X, background: pd.DataFrame = None) -> pd.DataFrame:
    """Exact Shapley values for a linear model.

    ``phi_j(x) = w_j * (x_j - E[x_j])``, with the expectation taken over
    ``background`` (the training data, by default ``X`` itself).

    The values sum exactly to ``prediction - E[prediction]``, which is the
    Shapley efficiency property and is asserted by the tests.
    """
    X = pd.DataFrame(X)
    base = pd.DataFrame(background if background is not None else X)
    w = linear_coefficients(model, X.shape[1])
    centred = X.to_numpy(dtype="float64") - base.to_numpy(dtype="float64").mean(axis=0)
    return pd.DataFrame(centred * w, columns=X.columns, index=X.index)


def importance(model, X, background: pd.DataFrame = None) -> pd.Series:
    """Mean absolute Shapley value per feature -- global importance."""
    return shapley_values(model, X, background).abs().mean().sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Interpretability metrics
# --------------------------------------------------------------------------- #

def concentration(imp: pd.Series, fraction: float = 0.9) -> int:
    """How many features are needed to reach ``fraction`` of total importance.

    Lower is a simpler explanation. Reported alongside the feature count, since
    a 23-feature model explained by 3 of them is not really a 23-feature
    explanation.
    """
    if imp.empty or imp.sum() <= 0:
        return 0
    share = imp.sort_values(ascending=False).cumsum() / imp.sum()
    return int((share < fraction).sum() + 1)


def stability(model, X, background: pd.DataFrame = None, sample: int = 500,
              seed: int = 0) -> float:
    """Mean Spearman agreement of per-instance attribution rankings.

    1.0 means every case is explained in the same order. For a linear model the
    ranking varies only through ``|x_j - E[x_j]|``, so this is high by
    construction -- which is the point: it quantifies an advantage the linear
    class has over one where attributions can reorder case by case.
    """
    from scipy.stats import spearmanr

    phi = shapley_values(model, X, background).abs()
    if len(phi) < 2 or phi.shape[1] < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(phi), size=min(sample, len(phi)), replace=False)
    ranks = phi.iloc[idx].rank(axis=1).to_numpy()
    median = np.median(ranks, axis=0)
    vals = [spearmanr(r, median).statistic for r in ranks]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def interpretability_report(model, X, background: pd.DataFrame = None) -> dict:
    """The per-model interpretability bundle."""
    imp = importance(model, X, background)
    total = imp.sum()
    return {
        "n_features": int(X.shape[1]),
        "features_for_90pct": concentration(imp, 0.9),
        "features_for_50pct": concentration(imp, 0.5),
        "top_feature": imp.index[0] if len(imp) else "",
        "top_feature_share": float(imp.iloc[0] / total) if total > 0 else np.nan,
        "attribution_stability": stability(model, X, background),
        "shap_exact": True,          # closed form for this model class
    }


# --------------------------------------------------------------------------- #
# Disagreement across the Rashomon set
# --------------------------------------------------------------------------- #

def importance_matrix(models: dict, X_by_model: dict,
                      background_by_model: dict = None) -> pd.DataFrame:
    """Feature importance for every model in a set, aligned on a common index.

    Features absent from a model score 0 -- absence is a statement about
    importance, not missing data.
    """
    background_by_model = background_by_model or {}
    series = {}
    for name, model in models.items():
        X = X_by_model[name]
        series[name] = importance(model, X, background_by_model.get(name))
    return pd.DataFrame(series).fillna(0.0)


def rashomon_disagreement(matrix: pd.DataFrame, top_k: int = 5) -> dict:
    """How much near-equally-accurate models disagree about what matters.

    Two readings:

    ``rank_agreement``
        mean pairwise Spearman correlation of importance rankings. Near 1 means
        the set tells one story.
    ``top_k_jaccard``
        mean pairwise overlap of the top-``k`` feature sets -- the practical
        question, since that is what gets reported.

    Low agreement does not invalidate any model. It means an attribution claim
    must be attributed to a model, and that picking on interpretability grounds
    is a substantive choice rather than a tie-break.
    """
    from scipy.stats import spearmanr
    from itertools import combinations

    if matrix.shape[1] < 2:
        return {"rank_agreement": np.nan, "top_k_jaccard": np.nan, "n_models": matrix.shape[1]}

    rhos, jacc = [], []
    tops = {c: set(matrix[c].nlargest(top_k).index) for c in matrix.columns}
    for a, b in combinations(matrix.columns, 2):
        r = spearmanr(matrix[a], matrix[b]).statistic
        if np.isfinite(r):
            rhos.append(r)
        union = tops[a] | tops[b]
        if union:
            jacc.append(len(tops[a] & tops[b]) / len(union))

    return {
        "rank_agreement": float(np.mean(rhos)) if rhos else np.nan,
        "top_k_jaccard": float(np.mean(jacc)) if jacc else np.nan,
        "n_models": int(matrix.shape[1]),
    }


def consensus_importance(matrix: pd.DataFrame) -> pd.DataFrame:
    """Importance summarised across the set, with its spread.

    A feature whose importance is high in every model is a finding about the
    system. One whose importance swings across models is a finding about the
    models.
    """
    norm = matrix.div(matrix.sum(axis=0).replace(0, np.nan), axis=1)
    out = pd.DataFrame({
        "mean_share": norm.mean(axis=1),
        "min_share": norm.min(axis=1),
        "max_share": norm.max(axis=1),
        "std_share": norm.std(axis=1),
    })
    out["spread"] = out.max_share - out.min_share
    return out.sort_values("mean_share", ascending=False)
