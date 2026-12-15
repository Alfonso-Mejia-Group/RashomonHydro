"""Rashomon-set construction and goal-directed selection.

Following Rudin (2019) and Semenova, Rudin & Parr (2022): for a model class
``F`` and tolerance ``eps``, the Rashomon set is the subset performing within
``eps`` of the best achievable loss,

    R(F, eps) = { f in F : L(f) <= L(f_hat) + eps }

and the **Rashomon ratio** is ``|R(F, eps)| / |F|``.  A large ratio says many
models are near-optimal, which is the empirical signal that a *simple* one is
likely to be among them -- the premise this study is built on.

The framework here adds the step the manuscript needs: once the Rashomon set is
known, models inside it are separated on the axes that actually differ
(complexity, interpretability, robustness under sparse data, operational cost),
and a model is chosen against a stated use case rather than by loss alone.

Why the tolerance is not arbitrary here: the study already has a domain
acceptance threshold of 1.5 degC MSE.  Anchoring ``eps`` to it makes the
Rashomon set an operationally meaningful object -- "every model that meets the
requirement" -- rather than a statistical convenience.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Selection axes, and whether smaller is better.
#:
#: Every scored column MUST appear here.  A missing entry silently defaults to
#: smaller-is-better, which inverts any axis where larger is better -- that bug
#: once selected a model retaining 14% of its accuracy under sensor loss over one
#: retaining 94%, because ``missing_robustness`` was absent from this table.
AXES = {
    # --- error ---------------------------------------------------------- #
    "loss": True,
    "select_mse": True,
    "test_rmse": True,
    # --- complexity ----------------------------------------------------- #
    "effective_dof": True,
    "n_features": True,
    "n_inputs_required": True,
    "n_models": True,
    "spec_total": True,           # specification burden (ModelComplexity.xlsx)
    "spec_total_free": True,
    "hyperparameters": True,
    "feature_dependent": True,    # transforms chosen before fitting
    # --- interpretability ------------------------------------------------ #
    "interpretability_rank": True,
    "features_for_90pct": True,
    "features_for_50pct": True,
    "attribution_stability": False,
    # --- robustness ------------------------------------------------------ #
    "robustness": False,              # loss(full record) / loss(3 months)
    "missing_robustness": False,      # loss(all inputs) / loss(worst input lost)
    # --- uncertainty ----------------------------------------------------- #
    "interval_score": True,           # Winkler; proper, lower is better
    "CRPS": True,
    "interval_width": True,
}

#: Axes where the target is a specific value rather than an extreme.
#: Scored by distance from the target, so both over- and under-coverage lose.
TARGETED_AXES = {"PICP": 0.95}


def unknown_axes(columns) -> list:
    """Scored columns with no declared direction -- always check before ranking."""
    return [c for c in columns if c not in AXES and c not in TARGETED_AXES]


@dataclass
class RashomonSet:
    """A Rashomon set plus the frame it was drawn from."""
    members: pd.DataFrame
    all_models: pd.DataFrame
    epsilon: float
    best_loss: float
    threshold: float
    loss_col: str = "loss"

    @property
    def ratio(self) -> float:
        """|R(F, eps)| / |F|."""
        if len(self.all_models) == 0:
            return float("nan")
        return len(self.members) / len(self.all_models)

    @property
    def size(self) -> int:
        return len(self.members)

    def __repr__(self) -> str:
        return (f"RashomonSet(eps={self.epsilon:.4g}, "
                f"threshold={self.threshold:.4g}, "
                f"size={self.size}/{len(self.all_models)}, "
                f"ratio={self.ratio:.3f})")


def rashomon_set(
    results: pd.DataFrame,
    epsilon: float = None,
    loss_col: str = "loss",
    relative: bool = False,
    absolute_threshold: float = None,
) -> RashomonSet:
    """Select the models within ``epsilon`` of the best loss.

    Parameters
    ----------
    epsilon
        Tolerance.  Additive in the units of ``loss_col`` by default; a fraction
        of the best loss when ``relative=True``.
    absolute_threshold
        If given, use this as the cutoff directly, ignoring ``epsilon``.  Use it
        to anchor the set to a domain requirement (here, the 1.5 degC MSE
        acceptance criterion) instead of to the best model.
    """
    valid = results[np.isfinite(results[loss_col])]
    if valid.empty:
        raise ValueError(f"no finite values in {loss_col!r}")

    best = float(valid[loss_col].min())
    if absolute_threshold is not None:
        threshold = float(absolute_threshold)
    elif epsilon is None:
        raise ValueError("give either epsilon or absolute_threshold")
    elif relative:
        threshold = best * (1.0 + epsilon)
    else:
        threshold = best + epsilon

    members = (valid[valid[loss_col] <= threshold]
               .sort_values(loss_col)
               .reset_index(drop=True))
    return RashomonSet(members=members, all_models=valid,
                       epsilon=float("nan") if epsilon is None else epsilon,
                       best_loss=best, threshold=threshold, loss_col=loss_col)


def acceptance_set(
    results: pd.DataFrame,
    acceptance: float = None,
    loss_col: str = "select_mse",
) -> tuple:
    """The Rashomon set anchored to the DOMAIN requirement, plus a report.

    ``rashomon_set`` above anchors the tolerance to the best model in the
    pool: R = { f : L(f) <= L(f_hat) + eps }. That is the statistical object.
    This is the operational one, the form the module docstring argues for --
    "every model that meets the requirement" -- and it is the form a manifest
    actually declares, as ``evaluation.acceptance`` in squared target units.

    Returns ``(marked, report)``. ``marked`` is ``results`` with ``eligible``
    and ``ineligible_reason`` set for anything above the threshold; ``report``
    carries the numbers the run should print and the export should ship.

    Why this is not optional plumbing. The runner ranked every candidate it
    fitted and never built a Rashomon set at all: ``cli.py`` did not import
    this module, and ``acceptance`` reached only the export payload and the
    page's header, where it read as a requirement that had been applied. It
    had not been. On the shipped appliances manifest no candidate came within
    reach of the declared 4,900 Wh^2 -- the best was about 8,300 -- and all
    132 were ranked anyway, under a header announcing the threshold they all
    missed. A number displayed beside a leaderboard it did not filter is
    worse than an absent one, because a reader has no way to tell.

    Three cases, and the third is the one that matters:

    * no acceptance declared -- no gate, and the report says so. A manifest
      that states no requirement gets the full field, which is honest.
    * some candidates meet it -- they are the Rashomon set. The ratio
      |R(F)|/|F| goes in the report; it is the quantity the whole selection
      argument turns on, and until now the general runner never computed it.
    * NONE meets it -- reported as an EMPTY SET, loudly, and nothing is
      marked ineligible. Excluding the entire field would leave the caller
      with nothing to show and would be read as a crash; the useful and
      honest answer is "no model here meets the stated requirement, the
      selection question does not arise, and here is the field anyway".
      ``empty`` in the report is what the caller must act on.

    A candidate whose loss was never measured stays in. A measurement that
    was not taken is not evidence of failure -- the same rule the accuracy
    floor in ``taxonomy.score`` follows, and for the same reason.
    """
    out = results.copy()
    if "eligible" not in out.columns:
        out["eligible"] = True
    if "ineligible_reason" not in out.columns:
        out["ineligible_reason"] = ""

    report = {"acceptance": None if acceptance is None else float(acceptance),
              "loss_col": loss_col, "applied": False, "empty": False,
              "n_members": None, "n_measured": 0, "n_total": int(len(out)),
              "ratio": None, "best_loss": None, "reason": ""}

    if acceptance is None:
        report["reason"] = "the manifest declares no acceptance threshold"
        return out, report
    if loss_col not in out.columns:
        report["reason"] = f"no {loss_col!r} column on the candidates"
        return out, report

    loss = pd.to_numeric(out[loss_col], errors="coerce")
    measured = loss.notna() & np.isfinite(loss)
    report["n_measured"] = int(measured.sum())
    if not report["n_measured"]:
        report["reason"] = f"no candidate has a finite {loss_col}"
        return out, report

    report["best_loss"] = float(loss[measured].min())
    member = measured & (loss <= float(acceptance))
    report["n_members"] = int(member.sum())
    report["ratio"] = report["n_members"] / report["n_measured"]

    if not report["n_members"]:
        report["empty"] = True
        report["reason"] = (
            f"no candidate meets the declared acceptance "
            f"({float(acceptance):g}); the best is {report['best_loss']:.4g}")
        return out, report

    report["applied"] = True
    above = measured & ~member
    out.loc[above & out["eligible"], "ineligible_reason"] = (
        f"does not meet the declared acceptance "
        f"({loss_col} > {float(acceptance):g})")
    out.loc[above, "eligible"] = False
    return out, report


def rashomon_curve(
    results: pd.DataFrame,
    loss_col: str = "loss",
    epsilons=None,
    relative: bool = False,
    complexity_col: str = "effective_dof",
) -> pd.DataFrame:
    """Rashomon ratio as a function of tolerance.

    Also reports the simplest model admitted at each tolerance, which is the
    quantity the selection argument turns on: how much accuracy you must give up
    to buy how much simplicity.
    """
    valid = results[np.isfinite(results[loss_col])]
    best = float(valid[loss_col].min())
    if epsilons is None:
        spread = float(valid[loss_col].max()) - best
        epsilons = np.linspace(0.0, spread if spread > 0 else 1.0, 40)

    rows = []
    for eps in epsilons:
        rs = rashomon_set(valid, eps, loss_col=loss_col, relative=relative)
        row = {"epsilon": eps, "threshold": rs.threshold,
               "n_members": rs.size, "ratio": rs.ratio}
        if complexity_col in rs.members.columns and rs.size:
            # SVR has no hat matrix, so its effective DoF is NaN. At a small
            # tolerance the admitted set can be nothing BUT such models, and
            # `idxmin` on an all-NA column returns NaN, which then raises
            # KeyError on `.loc`. There is simply no simplest model to name
            # there; the row still carries the ratio, which is what the curve
            # is for. Reached the moment the sweep began ranking on select and
            # an SVR became the single best candidate at epsilon 0.
            finite = rs.members[complexity_col][
                np.isfinite(rs.members[complexity_col])]
            if len(finite):
                row["simplest_admitted"] = float(finite.min())
                pick = rs.members.loc[finite.idxmin()]
                row["simplest_model"] = pick.get("model_id", "")
                row["simplest_loss"] = pick[loss_col]
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_front(
    results: pd.DataFrame,
    loss_col: str = "loss",
    complexity_col: str = "effective_dof",
) -> pd.DataFrame:
    """Models not dominated on both loss and complexity.

    A model is dominated if another is at least as good on both axes and
    strictly better on one.  The front is the honest menu of trade-offs.
    """
    valid = results[np.isfinite(results[loss_col])
                    & np.isfinite(results[complexity_col])].copy()
    keep = []
    for i, row in valid.iterrows():
        dominated = (
            (valid[loss_col] <= row[loss_col])
            & (valid[complexity_col] <= row[complexity_col])
            & ((valid[loss_col] < row[loss_col])
               | (valid[complexity_col] < row[complexity_col]))
        ).any()
        if not dominated:
            keep.append(i)
    return valid.loc[keep].sort_values(complexity_col).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Goal-directed selection
# --------------------------------------------------------------------------- #

@dataclass
class Goals:
    """A use case, expressed as constraints plus priorities.

    ``constraints`` are hard: a model failing any is not eligible, whatever its
    loss.  ``weights`` rank the eligible models; keys are columns of the results
    frame and values are relative importances.  Direction (smaller- or
    larger-is-better) comes from :data:`AXES`.
    """
    name: str
    constraints: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    description: str = ""


def _normalise(series: pd.Series, lower_is_better: bool) -> pd.Series:
    """Map to [0, 1] where 1 is best, so axes with different units can combine.

    Values that are undefined for a candidate -- effective degrees of freedom for
    an SVR, which has no hat matrix -- are scored NEUTRAL (0.5) rather than
    propagated as NaN.  A NaN would poison the weighted sum and silently drop
    that candidate from contention, which hides a model rather than ranking it.
    Undefined is not the same as bad, and it is reported separately via
    ``axes_unknown``.
    """
    s = series.astype("float64")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    lo, hi = finite.min(), finite.max()
    if np.isclose(lo, hi):
        out = pd.Series(np.ones(len(s)), index=s.index)
    else:
        scaled = (s - lo) / (hi - lo)
        out = 1.0 - scaled if lower_is_better else scaled
    return out.fillna(0.5)


def apply_goals(
    candidates: pd.DataFrame,
    goals: Goals,
    loss_col: str = "loss",
) -> pd.DataFrame:
    """Score and rank candidates against a use case.

    Returns the eligible candidates with a ``goal_score`` column (1 is best),
    sorted best-first.  Scores are only meaningful relative to the other
    candidates in the same call -- they rank, they do not measure.
    """
    eligible = candidates.copy()
    for column, limit in goals.constraints.items():
        if column not in eligible.columns:
            continue
        if callable(limit):
            eligible = eligible[eligible[column].map(limit)]
        elif AXES.get(column, True):
            eligible = eligible[eligible[column] <= limit]
        else:
            eligible = eligible[eligible[column] >= limit]

    if eligible.empty:
        return eligible.assign(goal_score=pd.Series(dtype="float64"))

    unknown = unknown_axes(goals.weights)
    if unknown:
        raise ValueError(
            f"no direction declared for {unknown}; add them to rashomon.AXES "
            "(or TARGETED_AXES). Ranking on an undeclared axis silently assumes "
            "smaller-is-better and can invert the result.")

    total = sum(goals.weights.values()) or 1.0
    score = pd.Series(np.zeros(len(eligible)), index=eligible.index)
    for column, weight in goals.weights.items():
        if column not in eligible.columns:
            continue
        if column in TARGETED_AXES:
            distance = (eligible[column] - TARGETED_AXES[column]).abs()
            contribution = _normalise(distance, lower_is_better=True)
        else:
            contribution = _normalise(eligible[column], AXES[column])
        score = score + (weight / total) * contribution

    # Record which weighted axes were undefined, so a neutral score is visible
    # rather than implicit.
    weighted = [c for c in goals.weights if c in eligible.columns]
    unknown_per_row = []
    for _, row in eligible[weighted].iterrows():
        unknown_per_row.append(",".join(
            c for c in weighted if not np.isfinite(pd.to_numeric(row[c], errors="coerce"))))

    return (eligible.assign(goal_score=score, axes_unknown=unknown_per_row)
            .sort_values("goal_score", ascending=False)
            .reset_index(drop=True))


#: Use cases this study actually has to serve.
STANDARD_GOALS = {
    "assimilation": Goals(
        name="assimilation",
        description=(
            "Hindcast/gap-fill over a completed record. Run once, offline, with "
            "every sensor available, so accuracy dominates and operational cost "
            "barely matters. Uncertainty is still wanted for downstream use."
        ),
        weights={"loss": 0.7, "effective_dof": 0.2, "interpretability_rank": 0.1},
    ),
    "forecast": Goals(
        name="forecast",
        description=(
            "Runs every cycle to drive Delft3D. Only forecastable inputs, causal "
            "transforms only, and every extra model is a maintenance burden. "
            "Robustness across lead times matters as much as headline accuracy."
        ),
        weights={"loss": 0.4, "robustness": 0.25, "n_models": 0.15,
                 "n_inputs_required": 0.1, "interpretability_rank": 0.1},
    ),
    "interpretable": Goals(
        name="interpretable",
        description=(
            "High-stakes regulatory use: the model must admit direct attribution "
            "and survive review. Accuracy must clear the acceptance threshold, "
            "but past that, simplicity wins. Specification burden counts here as "
            "much as statistical complexity -- a reviewer has to check every "
            "choice that was made before the model was fit."
        ),
        constraints={"interpretability_rank": 0},
        weights={"effective_dof": 0.3, "spec_total": 0.2,
                 "n_inputs_required": 0.2, "loss": 0.3},
    ),
    "data_limited": Goals(
        name="data_limited",
        description=(
            "Short or sparse record -- a newly installed gage, or a site with "
            "months rather than years. Degradation as training data shrinks is "
            "the binding concern."
        ),
        weights={"robustness": 0.45, "loss": 0.25, "effective_dof": 0.2,
                 "n_inputs_required": 0.1},
    ),
}
