"""Automatic architecture search: the user names the output, not the model.

The user supplies an output variable, whatever inputs might explain it, and the
criteria that matter operationally. Everything else -- which transformation,
which subset of inputs, which model family, which hyperparameters -- is searched.

The result is a full pipeline specification the user can implement, plus an
account of every decision taken and, where the request could not be satisfied,
exactly which constraints had to be softened.

That last part matters as much as the recommendation. A framework that silently
returns its least-bad option when the requirements are infeasible is worse than
one that says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from rashomon import metrics as gm
from rashomon import sets as rash
from rashomon import transforms as tfm
from .availability import FORECAST, DataInventory
from .framework import (
    Criteria,
    Recommendation,
    SearchSpace,
    _build_rationale,
    evaluate_candidates,
)
from rashomon.models import GaussianGLM


# --------------------------------------------------------------------------- #
# Stage 1: transformations
# --------------------------------------------------------------------------- #

def candidate_transformations(space: SearchSpace, task: str) -> list:
    """Transformation options to enumerate.

    A centred (look-ahead) window is legitimate for assimilation over a completed
    record and is train/serve skew for a forecast, so the task decides whether it
    is offered at all -- rather than the user having to remember to exclude it.
    """
    allow = (space.allow_lookahead if space.allow_lookahead is not None
             else task != FORECAST)
    aligns = ("right", "center") if allow else ("right",)
    return [{"ma": m, "align": a} for m, a in product(space.ma_windows, aligns)]


# --------------------------------------------------------------------------- #
# Stage 2: feature subsets
# --------------------------------------------------------------------------- #

def greedy_feature_search(
    frame, target, pool, train_mask, select_mask, factory,
    max_features: int = None, direction: str = "forward", min_gain: float = 1e-4,
) -> list:
    """Add or remove features one at a time, judged on the SELECT block.

    Deliberately greedy and cheap. The point is to let the framework discover
    subsets that category groupings cannot express -- "the forecastable
    meteorological variables", say -- not to solve subset selection optimally.
    Selection never touches the test block.
    """
    tr, se = frame[train_mask], frame[select_mask]
    ytr, yse = tr[target], se[target]
    pool = [c for c in pool if c in frame.columns and c != target]
    if not pool:
        return []

    def score(cols):
        if not cols:
            return np.inf
        try:
            return gm.mse(factory().fit(tr[cols], ytr).predict(se[cols]), yse)
        except Exception:
            return np.inf

    if direction == "forward":
        chosen, best = [], np.inf
        limit = max_features or len(pool)
        while len(chosen) < limit:
            options = [(score(chosen + [c]), c) for c in pool if c not in chosen]
            if not options:
                break
            s, c = min(options, key=lambda t: t[0])
            if s > best - min_gain:
                break
            chosen, best = chosen + [c], s
        return chosen

    chosen = list(pool)
    best = score(chosen)
    while len(chosen) > 1:
        options = [(score([c for c in chosen if c != d]), d) for d in chosen]
        s, d = min(options, key=lambda t: t[0])
        if s > best - min_gain:
            break
        chosen = [c for c in chosen if c != d]
        best = s
    return chosen


def build_feature_sets(
    frame, target, train_mask, select_mask,
    inventory: DataInventory = None, criteria: Criteria = None,
    include_search: bool = True, date_col: str = "date",
) -> dict:
    """Derive candidate feature sets rather than requiring them to be named.

    Sources, in increasing order of how much they assume:
      * everything available for the task,
      * one set per input category,
      * each pair of categories,
      * greedy forward and backward searches over the available pool.

    The searched sets are the ones that earn their place: they express subsets no
    category grouping does.
    """
    criteria = criteria or Criteria()
    cols = [c for c in frame.columns if c not in (target, date_col)]

    if inventory is not None:
        usable = inventory.feasible_columns(cols, criteria.task, criteria.lead_hours)
        categories: dict = {}
        for c in usable:
            spec = inventory.spec_for(c)
            categories.setdefault(spec.category if spec else "input", []).append(c)
    else:
        usable = cols
        categories = {"all": list(usable)}

    sets = {"all_available": sorted(usable)}
    for cat, members in categories.items():
        if members:
            sets["cat_" + cat.replace(" ", "_")] = sorted(members)

    names = sorted(categories)
    if len(names) > 2:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                key = "cat_" + a.replace(" ", "_") + "+" + b.replace(" ", "_")
                sets[key] = sorted(categories[a] + categories[b])

    if include_search and usable:
        for direction, tag in (("forward", "search_fwd"), ("backward", "search_bwd")):
            found = greedy_feature_search(frame, target, usable, train_mask,
                                          select_mask, GaussianGLM,
                                          direction=direction)
            if found:
                sets[tag] = sorted(found)

    seen, unique = set(), {}
    for name, members in sets.items():
        key = tuple(members)
        if key and key not in seen:
            seen.add(key)
            unique[name] = members
    return unique


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #

@dataclass
class PipelineSpec:
    """Everything needed to rebuild the recommended model, end to end."""
    target: str
    inputs: list
    transformation: dict
    engineered_features: list
    model_family: str
    hyperparameters: str
    training: dict
    metrics: dict

    def to_text(self) -> str:
        align = self.transformation["align"]
        note = ("  (causal -- deployable)" if align == "right"
                else "  (look-ahead -- assimilation only)")
        lines = [
            "PIPELINE SPECIFICATION",
            "=" * 78,
            f"  target              : {self.target}",
            f"  raw inputs ({len(self.inputs):>2d})     : {', '.join(self.inputs)}",
            f"  transformation      : {self.transformation['ma']}-hour moving "
            f"average, {align}-aligned{note}",
            f"  engineered features : {', '.join(self.engineered_features) or 'none'}",
            f"  model family        : {self.model_family}",
            f"  hyperparameters     : {self.hyperparameters}",
        ]
        lines += [f"  {k:20s}: {v}" for k, v in self.training.items()]
        lines += ["", "  EXPECTED PERFORMANCE", "  " + "-" * 74]
        lines += [f"  {k:28s}: {v}" for k, v in self.metrics.items()]
        return "\n".join(lines)


@dataclass
class Relaxation:
    """A requirement that could not be met, and what was done instead."""
    axis: str
    requested: object
    applied: object
    reason: str


# --------------------------------------------------------------------------- #
# The entry point
# --------------------------------------------------------------------------- #

def auto_recommend(
    frame: pd.DataFrame,
    target: str,
    select_start, test_start, test_end=None,
    criteria: Criteria = None,
    space: SearchSpace = None,
    inventory: DataInventory = None,
    ma_source_cols: list = None,
    date_col: str = "date",
    interp_max_gap_hours: float = 0.0,
    verbose: bool = True,
) -> Recommendation:
    """Search transformations, feature subsets and models; recommend a pipeline.

    If nothing satisfies the stated criteria, constraints are softened in a fixed
    order -- accuracy requirement first, then hard constraints most recently
    added -- and every softening is recorded on the result rather than applied
    silently.

    Ranking reads the SELECT block only; the test block is scored once and read
    after the choice. ``interp_max_gap_hours`` should be the gap limit the
    inputs were interpolated across (``config.INTERP_MAXGAP`` for the reservoir
    record): linear interpolation is bidirectional, so a pre-boundary gap can
    be filled from a post-boundary reading and the embargo has to cover it.
    """
    from . import features as feat

    criteria = criteria or Criteria()
    space = space or SearchSpace()
    ma_source_cols = ma_source_cols if ma_source_cols is not None else []
    test_end = test_end if test_end is not None else frame[date_col].max()

    frames, per_transform = [], {}
    for tf in candidate_transformations(space, criteria.task):
        work = feat.add_ma_columns(frame, tf["ma"], align=tf["align"],
                                   source_cols=ma_source_cols)
        work = work.dropna().reset_index(drop=True)

        # Embargo each partition's TRAILING edge. A centred window at time t
        # spans t +/- ma/2, so without this the last ma/2 hours of the train
        # block carry selection values and the last ma/2 of the select block
        # carry test ones -- and selection would be reading the very data it
        # is held out from. Sized by `rashomon.transforms`, which measured the
        # reach with a step function rather than reasoning about it. Only
        # trailing edges: a row near the START of a partition looks back into
        # the previous one, which is past data and legitimate at deployment.
        gap = pd.Timedelta(hours=tfm.embargo_hours(
            [tf["ma"]], [tf["align"]], interp_max_gap_hours))
        tr = work[date_col] < select_start - gap
        se = ((work[date_col] >= select_start)
              & (work[date_col] < test_start - gap))
        te = (work[date_col] >= test_start) & (work[date_col] <= test_end)
        # Gate on the partitions that BUILD a candidate, never on the one that
        # reports it: letting the test block's row count decide what enters the
        # pool gives it a say in the search, weak but real.
        if min(int(tr.sum()), int(se.sum())) < 200:
            continue

        sets = build_feature_sets(work, target, tr, se, inventory, criteria,
                                  date_col=date_col)
        rows = evaluate_candidates(work, target, sets, tr, se, te, space,
                                   inventory=inventory, criteria=criteria,
                                   date_col=date_col)
        if rows.empty:
            continue
        rows["ma"] = tf["ma"]
        rows["align"] = tf["align"]
        rows["model_id"] = rows["model_id"] + "|ma" + str(tf["ma"]) + "|" + tf["align"]
        per_transform[(tf["ma"], tf["align"])] = sets
        frames.append(rows)
        if verbose:
            print(f"  ma={tf['ma']:4d} align={tf['align']:6s} "
                  f"feature_sets={len(sets):2d} candidates={len(rows):3d}", flush=True)

    if not frames:
        raise ValueError("no candidate survived enumeration")
    candidates = pd.concat(frames, ignore_index=True)

    relaxations: list = []
    threshold = criteria.accuracy_threshold
    if threshold is not None:
        rs = rash.rashomon_set(candidates, absolute_threshold=threshold)
        anchor = f"the stated requirement (loss <= {threshold:g})"
    else:
        rs = rash.rashomon_set(candidates, epsilon=criteria.relative_tolerance,
                               relative=True)
        anchor = f"a relative tolerance of {criteria.relative_tolerance:.0%}"

    if rs.size == 0:
        best_loss = float(candidates.loss.min())
        relaxations.append(Relaxation(
            "accuracy_threshold", threshold, round(best_loss, 4),
            f"no candidate reached select loss <= {threshold:g}; best "
            f"achievable is {best_loss:.4f} (RMSE {np.sqrt(best_loss):.3f}). "
            f"Reported against a {criteria.relative_tolerance:.0%} tolerance "
            f"around that instead."))
        rs = rash.rashomon_set(candidates, epsilon=criteria.relative_tolerance,
                               relative=True)
        anchor = (f"a {criteria.relative_tolerance:.0%} tolerance around the best "
                  f"achievable loss -- THE STATED REQUIREMENT WAS NOT MET")

    constraints = dict(criteria.constraints)
    ranked = rash.apply_goals(rs.members, rash.Goals(
        name=criteria.task, constraints=constraints, weights=criteria.weights,
        description=criteria.description))
    while ranked.empty and constraints:
        axis, value = constraints.popitem()
        relaxations.append(Relaxation(
            axis, value, None,
            f"no model in the Rashomon set satisfied {axis} <= {value}; "
            "constraint dropped."))
        ranked = rash.apply_goals(rs.members, rash.Goals(
            name=criteria.task, constraints=constraints, weights=criteria.weights,
            description=criteria.description))
    if ranked.empty:
        raise ValueError("no candidate survived even with all constraints dropped")

    best = ranked.iloc[0]
    rationale = _build_rationale(best, ranked, rs, candidates, criteria, anchor)

    sets = per_transform.get((best.ma, best["align"]), {})
    chosen = sets.get(best.feature_set, [])
    engineered = [c for c in chosen if c.endswith("_ma")]
    raw = sorted({c[:-3] if c.endswith("_ma") else c for c in chosen})

    pipeline = PipelineSpec(
        target=target,
        inputs=raw,
        transformation={"ma": int(best.ma), "align": str(best["align"])},
        engineered_features=engineered,
        model_family=str(best.family),
        hyperparameters=str(best.hyperparam),
        training={
            "feature selection": str(best.feature_set),
            "selection block": "ranked on select; test block read once, after",
            "candidates evaluated": int(len(candidates)),
        },
        metrics={
            # The number that chose it and the number that judges it, in that
            # order. They used to be the same number, printed once.
            "select RMSE (degC)": f"{np.sqrt(best.loss):.4f}",
            "test RMSE (degC)":
                f"{best.test_rmse:.4f}"
                if np.isfinite(best.get("test_rmse", np.nan)) else "n/a",
            "effective degrees of freedom": f"{best.effective_dof:.2f}",
            "physical inputs required": int(best.n_inputs_required),
            "values to specify": int(best.spec_total),
            "accuracy retained, worst lost input":
                f"{100 * best.missing_robustness:.0f}%"
                if np.isfinite(best.get("missing_robustness", np.nan)) else "n/a",
            "accuracy retained, 3-month record":
                f"{100 * best.robustness:.0f}%"
                if np.isfinite(best.get("robustness", np.nan)) else "n/a",
            "interval coverage (nominal 95%)":
                f"{100 * best.PICP:.0f}%"
                if np.isfinite(best.get("PICP", np.nan)) else "n/a",
        },
    )

    rec = Recommendation(selected=best, runners_up=ranked.iloc[1:4], rashomon=rs,
                         candidates=candidates, criteria=criteria,
                         rationale=rationale)
    rec.pipeline = pipeline
    rec.relaxations = relaxations
    rec.feature_sets = per_transform
    return rec
