"""End-to-end model recommendation.

One entry point. You supply:

* the **output** you want predicted,
* the **inputs** you think might explain it,
* the **criteria** that matter operationally -- accuracy, robustness to missing
  inputs, robustness to a short record, parsimony, interpretability, uncertainty
  quality, maintenance burden -- and how much each one matters,
* whether this is a **forecast** or an **assimilation** model.

The framework then runs the stages and returns a recommendation that explains
itself:

1. **Transformations** -- enumerate candidate feature engineering, including
   whether a transform may look ahead (legitimate for assimilation, not for
   forecasting).
2. **Feature sets** -- derive candidate input subsets, constrained by what is
   actually available for the task.
3. **Model space** -- families x hyperparameters over those feature sets.
4. **Evaluation** -- fit on train, choose on select, score once on test.
5. **Characterisation** -- complexity (statistical and specification),
   interpretability (exact Shapley), robustness to a shrinking record and to
   inputs dropping out, uncertainty calibration.
6. **Rashomon set** -- everything meeting the accuracy requirement.
7. **Selection** -- rank inside that set on the stated criteria.

The point of the ordering is that steps 5-7 are where the decision is actually
made. Step 4 narrows the field; it does not choose. A large Rashomon set means
the choice is genuinely free, and the criteria decide it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from rashomon import complexity as cx
from rashomon import interpret as ip
from rashomon import metrics as gm
from rashomon import sets as rash
from .availability import ASSIMILATION, FORECAST, DataInventory
from rashomon.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)


# --------------------------------------------------------------------------- #
# Specification
# --------------------------------------------------------------------------- #

@dataclass
class Criteria:
    """What matters for this deployment, and how much.

    ``accuracy_threshold`` is the operational acceptance level in the loss's
    units. Supplying it anchors the Rashomon set to a requirement rather than to
    the best model found, which is what makes the set mean something. Without
    it, a relative tolerance is used.

    ``weights`` name columns of the results table; direction comes from
    ``rashomon.AXES``. Anything omitted simply does not influence the ranking.
    """
    task: str = ASSIMILATION
    accuracy_threshold: float | None = None
    relative_tolerance: float = 0.10
    weights: dict = field(default_factory=lambda: {
        "loss": 0.40,
        "robustness": 0.15,
        "missing_robustness": 0.15,
        "effective_dof": 0.10,
        "n_inputs_required": 0.10,
        "interpretability_rank": 0.10,
    })
    constraints: dict = field(default_factory=dict)
    #: Forecast lead to check availability at; 0 for assimilation.
    lead_hours: float = 0.0
    description: str = ""


@dataclass
class SearchSpace:
    """What to enumerate. Defaults are deliberately small; widen as needed."""
    ma_windows: tuple = (24, 72, 168, 336)
    allow_lookahead: bool | None = None      # None -> decided by task
    families: tuple = ("GPR-linear", "GLM", "SVR-linear", "PCR")
    gp_var: tuple = (0.1, 1.0, 10.0)
    svr_c: tuple = (0.01, 0.1, 1.0)
    #: Fractions of the feature count to try as PCR component counts.
    pcr_fractions: tuple = (0.25, 0.5, 0.75, 1.0)
    #: Training-window lengths (months) for the sparsity curve.
    sparsity_months: tuple = (3, 6, 12, 24, None)


@dataclass
class Recommendation:
    """A selection, the set it came from, and why."""
    selected: pd.Series
    runners_up: pd.DataFrame
    rashomon: rash.RashomonSet
    candidates: pd.DataFrame
    criteria: Criteria
    rationale: list

    def explain(self) -> str:
        lines = [
            f"RECOMMENDATION  ({self.criteria.task})",
            "=" * 78,
            f"  model      : {self.selected.model_id}",
            f"  test loss  : {self.selected.loss:.4f}"
            f"  (RMSE {np.sqrt(self.selected.loss):.4f})",
            f"  complexity : edf {self.selected.effective_dof:.1f}"
            f" | {int(self.selected.n_features)} features"
            f" | {int(self.selected.n_inputs_required)} sensors",
            "",
            "WHY",
        ]
        lines += [f"  - {r}" for r in self.rationale]
        if len(self.runners_up):
            lines += ["", "CLOSE ALTERNATIVES"]
            for _, r in self.runners_up.iterrows():
                lines.append(f"  - {r.model_id}: RMSE {np.sqrt(r.loss):.3f}, "
                             f"edf {r.effective_dof:.1f}, score {r.goal_score:.3f}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #

def _model_grid(space: SearchSpace, n_features: int):
    """Families and their hyperparameter grids for a given feature count."""
    grids = {
        "GPR-linear": [("var", v, lambda v=v: GaussprLinear(var=v)) for v in space.gp_var],
        "GLM": [("-", None, GaussianGLM)],
        "SVR-linear": [("C", c, lambda c=c: SvmLinear(C=c)) for c in space.svr_c],
        "PCR": [("ncomp", k, lambda k=k: PrincipalComponentRegression(n_components=k))
                for k in sorted({max(1, int(round(fr * n_features)))
                                 for fr in space.pcr_fractions})],
    }
    return {f: grids[f] for f in space.families if f in grids}


def _missing_input_robustness(model, X, y, n_drop: int = 1) -> float:
    """Loss ratio when inputs drop out at run time. 1.0 = no degradation.

    Each input is dropped in turn and the worst case reported, because an
    operator does not get to choose which sensor fails. Models that can
    marginalise a missing input analytically use that; the rest fall back to
    mean substitution, which is what a deployment would otherwise have to do.
    """
    base = gm.mse(model.predict(X), y)
    if base <= 0 or X.shape[1] < 2:
        return np.nan
    worst = base
    for j in range(X.shape[1]):
        if hasattr(model, "predict_with_missing"):
            pred, _ = model.predict_with_missing(X, missing=[X.columns[j]])
        else:
            Xd = X.copy()
            Xd.iloc[:, j] = X.iloc[:, j].mean()
            pred = model.predict(Xd)
        worst = max(worst, gm.mse(pred, y))
    return float(base / worst)


def evaluate_candidates(
    frame: pd.DataFrame,
    target: str,
    feature_sets: dict,
    train_mask, select_mask, test_mask,
    space: SearchSpace,
    inventory: DataInventory = None,
    criteria: Criteria = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Fit, select, score and characterise every member of the model space."""
    criteria = criteria or Criteria()
    tr, se, te = frame[train_mask], frame[select_mask], frame[test_mask]
    rows = []

    for set_name, cols in feature_sets.items():
        cols = [c for c in cols if c in frame.columns and c != target]
        if not cols:
            continue
        if inventory is not None and not inventory.is_feasible_set(
                cols, criteria.task, criteria.lead_hours):
            continue

        Xtr, ytr = tr[cols], tr[target]
        Xse, yse = se[cols], se[target]
        Xte, yte = te[cols], te[target]

        for family, grid in _model_grid(space, len(cols)).items():
            best = None
            for pname, pval, factory in grid:
                est = factory()
                est.fit(Xtr, ytr)
                s = gm.mse(est.predict(Xse), yse)
                if best is None or s < best[1]:
                    best = (est, s, pname, pval)
            model, select_mse, pname, pval = best

            loss = gm.mse(model.predict(Xte), yte)
            card = cx.describe(model, Xtr, n_inputs_required=cx.distinct_sensors(cols))
            spec = cx.specification_complexity(model, cols)

            # Sparsity curve.
            curve = {}
            for months in space.sparsity_months:
                sub = tr if months is None else tr[
                    tr[date_col] >= tr[date_col].max() - pd.DateOffset(months=months)]
                if len(sub) < 200:
                    curve[months] = np.nan
                    continue
                clone = type(model)(**model.get_params()).fit(sub[cols], sub[target])
                curve[months] = gm.mse(clone.predict(Xte), yte)
            full, short = curve.get(None, np.nan), curve.get(3, np.nan)
            robustness = (full / short if np.isfinite(full) and np.isfinite(short)
                          and short > 0 else np.nan)

            row = {
                "model_id": f"{family}|{set_name}",
                "family": family, "feature_set": set_name,
                "hyperparam": f"{pname}={pval}",
                "select_mse": select_mse, "loss": loss,
                "test_rmse": float(np.sqrt(loss)),
                "robustness": robustness,
                "missing_robustness": _missing_input_robustness(model, Xte, yte),
                **{f"mse_{k if k else 'all'}mo": v for k, v in curve.items()},
                **card.as_dict(),
                **{k: v for k, v in spec.as_dict().items() if k != "convention"},
                **gm.uncertainty_report(model, Xte, yte),
            }
            try:
                row.update(ip.interpretability_report(model, Xte, Xtr))
            except TypeError:
                pass
            rows.append(row)

    return pd.DataFrame(rows)


def recommend(
    frame: pd.DataFrame,
    target: str,
    feature_sets: dict,
    train_mask, select_mask, test_mask,
    criteria: Criteria = None,
    space: SearchSpace = None,
    inventory: DataInventory = None,
    date_col: str = "date",
) -> Recommendation:
    """Run every stage and return a recommendation that explains itself."""
    criteria = criteria or Criteria()
    space = space or SearchSpace()

    candidates = evaluate_candidates(
        frame, target, feature_sets, train_mask, select_mask, test_mask,
        space, inventory=inventory, criteria=criteria, date_col=date_col)
    if candidates.empty:
        raise ValueError(
            "no candidate survived enumeration -- check that the feature sets "
            "are available for this task")

    if criteria.accuracy_threshold is not None:
        rs = rash.rashomon_set(candidates,
                               absolute_threshold=criteria.accuracy_threshold)
        anchor = f"the stated requirement (loss <= {criteria.accuracy_threshold:g})"
        if rs.size == 0:
            rs = rash.rashomon_set(candidates, epsilon=criteria.relative_tolerance,
                                   relative=True)
            anchor = (f"a relative tolerance of {criteria.relative_tolerance:.0%} "
                      "-- NOTHING met the stated requirement")
    else:
        rs = rash.rashomon_set(candidates, epsilon=criteria.relative_tolerance,
                               relative=True)
        anchor = f"a relative tolerance of {criteria.relative_tolerance:.0%}"

    goals = rash.Goals(name=criteria.task, constraints=criteria.constraints,
                       weights=criteria.weights, description=criteria.description)
    ranked = rash.apply_goals(rs.members, goals)
    if ranked.empty:
        raise ValueError("every Rashomon member was excluded by the constraints")

    best = ranked.iloc[0]
    rationale = _build_rationale(best, ranked, rs, candidates, criteria, anchor)
    return Recommendation(selected=best, runners_up=ranked.iloc[1:4],
                          rashomon=rs, candidates=candidates,
                          criteria=criteria, rationale=rationale)


def _build_rationale(best, ranked, rs, candidates, criteria, anchor) -> list:
    """Say why this model, in terms a reviewer can check."""
    out = [
        f"Rashomon set defined by {anchor}: {rs.size} of {len(candidates)} "
        f"candidates qualify (ratio {rs.ratio:.2f}).",
    ]
    if rs.ratio > 0.3:
        out.append(
            f"A large Rashomon set means accuracy does not determine the choice "
            f"-- {rs.size} models are operationally equivalent, so the criteria "
            f"decide.")
    else:
        out.append(
            f"A small Rashomon set means accuracy is binding; there is little "
            f"freedom to trade it for simplicity here.")

    most_accurate = rs.members.iloc[0]
    if most_accurate.model_id != best.model_id:
        d_loss = np.sqrt(best.loss) - np.sqrt(most_accurate.loss)
        d_dof = most_accurate.effective_dof - best.effective_dof
        # SVR has no hat matrix, so edf is NaN and the comparison is undefined.
        gain = (f"{d_dof:+.1f} effective parameters" if np.isfinite(d_dof)
                else "a comparable-or-simpler fit (the more accurate model has "
                     "no defined effective DoF)")
        out.append(
            f"Not the most accurate ({most_accurate.model_id}, RMSE "
            f"{np.sqrt(most_accurate.loss):.3f}); {d_loss:+.3f} RMSE buys "
            f"{gain} and better standing on the stated criteria.")
    else:
        out.append("Also the most accurate candidate in the set.")

    if np.isfinite(best.get("missing_robustness", np.nan)):
        out.append(
            f"Worst-case single-input loss retains "
            f"{100 * best.missing_robustness:.0f}% of full-input accuracy.")
    if np.isfinite(best.get("robustness", np.nan)):
        out.append(
            f"Trained on 3 months instead of the full record it retains "
            f"{100 * best.robustness:.0f}% of its accuracy.")
    if np.isfinite(best.get("PICP", np.nan)):
        out.append(
            f"Uncertainty: {100 * best.PICP:.0f}% coverage from a nominal 95% "
            f"interval -- {'usable' if 0.9 <= best.PICP <= 0.98 else 'needs recalibration'}.")
    if best.get("features_for_90pct") is not None and np.isfinite(
            best.get("features_for_90pct", np.nan)):
        out.append(
            f"Explanation concentrates in {int(best.features_for_90pct)} of "
            f"{int(best.n_features)} features (exact Shapley).")
    out.append(
        f"Operationally: {int(best.n_inputs_required)} physical inputs, "
        f"{int(best.n_models)} model(s) to maintain, "
        f"{int(best.spec_total)} values to specify.")
    return out
