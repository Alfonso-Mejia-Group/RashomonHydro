"""A capability-tagged model repository, shortlisted from the data.

The user should not have to name the model classes. This module holds a
repository of regressors tagged by capability and complexity, measures
meta-features of the supplied data, and shortlists a diverse, feasible subset
for the downstream search to tune.

Lineage: this is what ``caret::maxDissim`` over caret's 238-model tag matrix
does, and it is what the original study used before overriding the result by
hand. The same idea underlies the portfolio construction in auto-sklearn, FLAML
and AutoGluon, and it is Rice's (1976) algorithm-selection problem: map
dataset meta-features to candidate algorithms rather than guessing.

**The Rashomon-specific step.** Semenova, Rudin & Parr argue that a large
Rashomon set makes it likely a simple model is near-optimal -- but you cannot
know the set is large without knowing what accuracy is achievable. So
:func:`flexibility_ceiling` fits one deliberately flexible model to estimate the
ceiling, and the shortlist is then judged against it. If a linear model reaches
the ceiling, the flexible classes have nothing to offer and can be dropped on
evidence rather than on preference. If it does not, the gap is the price of
insisting on simplicity, quantified rather than asserted.

Adding non-linear classes costs something concrete and worth surfacing: the
linear families admit *exact* Shapley attribution in closed form, while trees
and networks need sampling-based approximations. That is a real entry in the
interpretability column, not a technicality.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Capability tags
# --------------------------------------------------------------------------- #
#
# Tags describe what a model IS and what it CAN DO, so the shortlister can both
# filter (does it emit a distribution?) and diversify (are these two models
# structurally alike?).

TAGS = {
    # structure
    "linear", "kernel", "tree", "ensemble", "neural", "latent", "baseline",
    # capability
    "probabilistic", "handles_missing_natively", "exact_attribution",
    "monotone_capable", "online_updatable",
    # behaviour
    "regularised", "sparse", "extrapolates", "scale_sensitive",
}


@dataclass
class ModelCard:
    """One entry in the repository."""
    name: str
    factory: callable = field(repr=False)
    tags: frozenset = frozenset()
    #: Rough ordering of hypothesis-space richness, 1 (simplest) to 5.
    complexity_class: int = 3
    #: Rows needed per feature before the class is worth considering.
    min_rows_per_feature: float = 5.0
    #: Hyperparameter grid for the downstream search.
    grid: dict = field(default_factory=dict)
    note: str = ""

    def feasible(self, n_rows: int, n_features: int) -> tuple:
        """Whether the data can support this class at all."""
        need = self.min_rows_per_feature * max(n_features, 1)
        if n_rows < need:
            return False, (f"needs ~{need:.0f} rows for {n_features} features, "
                           f"has {n_rows}")
        return True, ""


def build_repository(include_flexible: bool = True) -> list:
    """The default repository, spanning the complexity spectrum.

    Deliberately includes classes this study is unlikely to select. A repository
    that contains only simple models cannot demonstrate that a simple model was
    sufficient -- the comparison has to be available for the conclusion to mean
    anything.
    """
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Models tagged scale_sensitive get a scaler.  Without one, a penalty applied
    # to features spanning degC (~30) and cubic metres (~1e9) falls almost
    # entirely on the small-scale terms: ridge under-shrinks, and Lasso's
    # coordinate descent simply does not converge -- 210 s per fit here against
    # under a second when scaled.  Leaving it out does not merely slow the search,
    # it scores those classes on a fit that never finished.
    def scaled(estimator):
        return make_pipeline(StandardScaler(), estimator)

    from .models import (
        GaussianGLM,
        GaussprLinear,
        PrincipalComponentRegression,
        SvmLinear,
    )

    cards = [
        ModelCard(
            "GLM", GaussianGLM,
            frozenset({"linear", "exact_attribution", "extrapolates"}),
            complexity_class=1, min_rows_per_feature=5,
            note="Ordinary least squares. The reference simple model."),
        ModelCard(
            "Ridge", lambda a=1.0: scaled(Ridge(alpha=a)),
            frozenset({"linear", "regularised", "exact_attribution", "extrapolates",
                       "scale_sensitive"}),
            complexity_class=1, min_rows_per_feature=3,
            grid={"alpha": [0.1, 1.0, 10.0, 100.0]},
            note="Shrinkage without a Bayesian interpretation."),
        ModelCard(
            "Lasso", lambda a=0.1: scaled(Lasso(alpha=a, max_iter=5000)),
            frozenset({"linear", "regularised", "sparse", "exact_attribution",
                       "extrapolates", "scale_sensitive"}),
            complexity_class=1, min_rows_per_feature=2,
            grid={"alpha": [0.001, 0.01, 0.1, 1.0]},
            note="Performs its own feature selection -- relevant when inputs are "
                 "many relative to rows."),
        ModelCard(
            "ElasticNet", lambda a=0.1, l1=0.5: scaled(ElasticNet(alpha=a, l1_ratio=l1,
                                                                 max_iter=5000)),
            frozenset({"linear", "regularised", "sparse", "exact_attribution",
                       "scale_sensitive"}),
            complexity_class=1, min_rows_per_feature=2,
            grid={"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]},
            note="Handles correlated predictors better than Lasso alone."),
        ModelCard(
            "Huber", lambda e=1.35: scaled(HuberRegressor(epsilon=e, max_iter=500)),
            frozenset({"linear", "regularised", "exact_attribution",
                       "scale_sensitive"}),
            complexity_class=1, min_rows_per_feature=5,
            grid={"epsilon": [1.1, 1.35, 2.0]},
            note="Robust to outliers -- worth having where sensors drift."),
        ModelCard(
            "PCR", lambda k=2: PrincipalComponentRegression(n_components=k),
            frozenset({"linear", "latent", "regularised", "scale_sensitive"}),
            complexity_class=2, min_rows_per_feature=3,
            grid={"n_components": [1, 2, 4, 8]},
            note="Acts on rotated components, so attribution to raw inputs is "
                 "indirect."),
        ModelCard(
            "GPR-linear", lambda v=1.0: GaussprLinear(var=v),
            frozenset({"linear", "kernel", "probabilistic", "regularised",
                       "exact_attribution", "handles_missing_natively",
                       "extrapolates", "scale_sensitive"}),
            complexity_class=2, min_rows_per_feature=3,
            grid={"var": [0.1, 1.0, 10.0]},
            note="Dot-product kernel reduces the GP to Bayesian linear "
                 "regression: exact attribution, closed-form marginalisation of "
                 "missing inputs, and calibrated-in-principle intervals."),
        ModelCard(
            "SVR-linear", lambda C=0.1: SvmLinear(C=C),
            frozenset({"linear", "kernel", "regularised", "scale_sensitive"}),
            complexity_class=2, min_rows_per_feature=3,
            grid={"C": [0.01, 0.1, 1.0]},
            note="Support vectors must be stored, so the deployment footprint is "
                 "orders of magnitude larger than its accuracy advantage."),
    ]

    if include_flexible:
        cards += [
            ModelCard(
                "RandomForest",
                lambda n=200, d=None: RandomForestRegressor(
                    n_estimators=n, max_depth=d, n_jobs=-1, random_state=0),
                frozenset({"tree", "ensemble"}),
                complexity_class=4, min_rows_per_feature=10,
                grid={"d": [None, 8, 16]},
                note="No extrapolation beyond the training range -- a real "
                     "liability for a trending or seasonal target."),
            ModelCard(
                "ExtraTrees",
                lambda n=200, d=None: ExtraTreesRegressor(
                    n_estimators=n, max_depth=d, n_jobs=-1, random_state=0),
                frozenset({"tree", "ensemble"}),
                complexity_class=4, min_rows_per_feature=10,
                grid={"d": [None, 12]}),
            ModelCard(
                "HistGradientBoosting",
                lambda lr=0.1, d=None: HistGradientBoostingRegressor(
                    learning_rate=lr, max_depth=d, random_state=0),
                frozenset({"tree", "ensemble", "handles_missing_natively"}),
                complexity_class=5, min_rows_per_feature=10,
                grid={"lr": [0.05, 0.1], "d": [None, 6]},
                note="Used here mainly as the flexibility ceiling probe."),
            ModelCard(
                "MLP",
                lambda h=(64, 32): scaled(MLPRegressor(hidden_layer_sizes=h, max_iter=400,
                                                       random_state=0)),
                frozenset({"neural", "scale_sensitive"}),
                complexity_class=5, min_rows_per_feature=20,
                grid={"h": [(32,), (64, 32)]},
                note="Included so its data requirement can be checked against "
                     "what is available, rather than dismissed by assertion."),
        ]
    return cards


# --------------------------------------------------------------------------- #
# Meta-features
# --------------------------------------------------------------------------- #

def meta_features(X: pd.DataFrame, y: pd.Series) -> dict:
    """Properties of the data that bear on which model class is appropriate.

    Kept to quantities that are cheap and that actually change the answer.
    """
    Xv = np.asarray(X, dtype="float64")
    yv = np.asarray(y, dtype="float64").ravel()
    n, p = Xv.shape

    corr = np.corrcoef(Xv, rowvar=False) if p > 1 else np.array([[1.0]])
    off = corr[~np.eye(p, dtype=bool)] if p > 1 else np.array([0.0])
    off = off[np.isfinite(off)]

    # Linear headroom: R^2 of a plain linear fit. High means a linear class is
    # already capturing the structure.
    from sklearn.linear_model import LinearRegression
    lin_r2 = float(LinearRegression().fit(Xv, yv).score(Xv, yv))

    # Target autocorrelation at 1 and 24 steps -- how much memory the series has.
    def acf(series, lag):
        if len(series) <= lag:
            return np.nan
        a, b = series[:-lag], series[lag:]
        if np.std(a) == 0 or np.std(b) == 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "n_rows": int(n),
        "n_features": int(p),
        "rows_per_feature": float(n / max(p, 1)),
        "max_abs_collinearity": float(np.max(np.abs(off))) if off.size else 0.0,
        "mean_abs_collinearity": float(np.mean(np.abs(off))) if off.size else 0.0,
        "linear_r2": lin_r2,
        "target_skew": float(pd.Series(yv).skew()),
        "target_kurtosis": float(pd.Series(yv).kurtosis()),
        "acf_lag1": acf(yv, 1),
        "acf_lag24": acf(yv, 24),
        "missing_fraction": float(np.isnan(Xv).mean()),
    }


def flexibility_ceiling(X_train, y_train, X_test, y_test) -> dict:
    """Estimate achievable accuracy with a deliberately flexible model.

    The point is not to deploy it. It is to answer the question the Rashomon
    argument depends on: how much accuracy is a simple model giving up? Without
    this the claim "a simple model suffices" is an assumption.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression

    from . import metrics as gm
    from .models import GaussprLinear

    flexible = HistGradientBoostingRegressor(random_state=0).fit(X_train, y_train)
    mse_flex = gm.mse(flexible.predict(X_test), y_test)

    # The simple reference must be the BEST the simple class can do, and its
    # regularisation has to be tuned on a TEMPORAL holdout.
    #
    # Tuning it by ordinary cross-validation is wrong here and quietly inverts
    # the conclusion: with lag-1 autocorrelation near 1, random CV folds are
    # near-duplicates of the training rows, so shrinkage appears unnecessary and
    # the reference is left badly under-regularised. On this dataset RidgeCV
    # picks alpha ~ 0.1 and scores RMSE 0.938, while the temporal-holdout choice
    # scores 0.726 -- which is the difference between concluding that flexible
    # models are needed and concluding that they are not.
    n = len(X_train)
    cut = int(n * 0.75)
    Xa, ya = X_train.iloc[:cut], y_train.iloc[:cut]
    Xb, yb = X_train.iloc[cut:], y_train.iloc[cut:]

    best_var, best_val = None, np.inf
    for v in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        val = gm.mse(GaussprLinear(var=v).fit(Xa, ya).predict(Xb), yb)
        if val < best_val:
            best_var, best_val = v, val

    simple = GaussprLinear(var=best_var).fit(X_train, y_train)
    ols = LinearRegression().fit(X_train, y_train)
    mse_simple = gm.mse(simple.predict(X_test), y_test)
    mse_ols = gm.mse(ols.predict(X_test), y_test)

    gap = (mse_simple - mse_flex) / mse_flex if mse_flex > 0 else np.nan

    return {
        "flexible_mse": mse_flex,
        "flexible_rmse": float(np.sqrt(mse_flex)),
        "ols_rmse": float(np.sqrt(mse_ols)),
        "regularised_linear_rmse": float(np.sqrt(mse_simple)),
        "ridge_alpha": float(best_var),
        "linear_mse": mse_simple,
        "linear_rmse": float(np.sqrt(mse_simple)),
        "linear_penalty_fraction": float(gap),
        "simple_suffices": bool(np.isfinite(gap) and gap <= 0.10),
    }


# --------------------------------------------------------------------------- #
# Shortlisting
# --------------------------------------------------------------------------- #

def _jaccard_distance(a: frozenset, b: frozenset) -> float:
    union = a | b
    return 1.0 - (len(a & b) / len(union)) if union else 0.0


def shortlist(
    repository: list,
    meta: dict,
    require_probabilistic: bool = False,
    require_missing_tolerance: bool = False,
    k: int = 6,
    prefer_simple_when_flat: bool = True,
    ceiling: dict = None,
) -> tuple:
    """Choose a diverse, feasible subset of the repository.

    1. **Filter** on hard capability requirements and on whether the data can
       support the class at all.
    2. **Prune** the flexible classes when a linear fit already reaches the
       ceiling -- the Rashomon step, done on evidence.
    3. **Diversify** by maximum dissimilarity over the tag sets, the same
       construction ``caret::maxDissim`` uses, seeded with the simplest feasible
       class so the shortlist always contains a parsimonious reference.

    Returns ``(chosen, rejected)`` where ``rejected`` records a reason for each
    exclusion, so the user can see what was considered and why it went.
    """
    rejected = []
    pool = []
    for card in repository:
        ok, why = card.feasible(meta["n_rows"], meta["n_features"])
        if not ok:
            rejected.append((card.name, f"insufficient data: {why}"))
            continue
        if require_probabilistic and "probabilistic" not in card.tags:
            rejected.append((card.name, "emits no predictive distribution"))
            continue
        if require_missing_tolerance and not (
                {"handles_missing_natively"} & card.tags):
            rejected.append((card.name, "cannot serve a prediction with an input missing"))
            continue
        pool.append(card)

    if prefer_simple_when_flat and ceiling and ceiling.get("simple_suffices"):
        keep, dropped = [], []
        for card in pool:
            if card.complexity_class >= 4:
                dropped.append(card)
            else:
                keep.append(card)
        if keep:
            pen = ceiling.get("linear_penalty_fraction", float("nan"))
            for card in dropped:
                rejected.append((
                    card.name,
                    f"a linear fit is within {pen:.1%} of the flexible ceiling, "
                    f"so added capacity has nothing to buy"))
            pool = keep

    if not pool:
        return [], rejected

    # Maximum dissimilarity, seeded with the simplest class.
    pool_sorted = sorted(pool, key=lambda c: (c.complexity_class, c.name))
    chosen = [pool_sorted[0]]
    remaining = pool_sorted[1:]
    while remaining and len(chosen) < k:
        best, best_d = None, -1.0
        for card in remaining:
            d = min(_jaccard_distance(card.tags, c.tags) for c in chosen)
            if d > best_d:
                best, best_d = card, d
        chosen.append(best)
        remaining.remove(best)

    for card in remaining:
        rejected.append((card.name, "structurally similar to a selected model"))
    return chosen, rejected


def describe_shortlist(chosen: list, rejected: list, meta: dict,
                       ceiling: dict = None) -> str:
    """A readable account of how the shortlist was arrived at."""
    lines = ["MODEL SHORTLIST", "=" * 78, "  data characteristics"]
    for k in ("n_rows", "n_features", "rows_per_feature", "max_abs_collinearity",
              "linear_r2", "acf_lag1", "target_skew"):
        if k in meta and np.isfinite(meta[k]):
            lines.append(f"      {k:24s} {meta[k]:.4g}")

    if ceiling:
        lines += ["", "  flexibility ceiling probe"]
        lines.append(f"      flexible (grad boosting) RMSE   {ceiling['flexible_rmse']:.4f}")
        if "ols_rmse" in ceiling:
            lines.append(f"      unregularised OLS RMSE          {ceiling['ols_rmse']:.4f}")
            lines.append(f"      regularised linear RMSE         "
                         f"{ceiling['regularised_linear_rmse']:.4f}  "
                         f"(noise var {ceiling['ridge_alpha']:.3g}, tuned on a "
                         f"temporal holdout)")
        lines.append(f"      best simple-class RMSE          {ceiling['linear_rmse']:.4f}")
        lines.append(f"      penalty for insisting on linear {ceiling['linear_penalty_fraction']:+.1%}")
        lines.append("      -> " + (
            "a simple class reaches the ceiling; flexible classes dropped"
            if ceiling["simple_suffices"] else
            "flexible classes retain a real advantage and stay in the search"))

    lines += ["", f"  SELECTED ({len(chosen)})"]
    for c in chosen:
        lines.append(f"      {c.name:22s} complexity {c.complexity_class}  "
                     f"[{', '.join(sorted(c.tags))[:64]}]")
    if rejected:
        lines += ["", f"  NOT SELECTED ({len(rejected)})"]
        for name, why in rejected:
            lines.append(f"      {name:22s} {why}")
    return "\n".join(lines)
