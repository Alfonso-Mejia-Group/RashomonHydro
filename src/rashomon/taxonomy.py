"""Three-category model selection.

The user specifies, in order:

1. ``ModelUse`` -- simulation/assimilation or forecast. These take different
   training and data paths, so it is a structural choice rather than a weight:
   it determines which inputs are even available to the candidate pool.
2. ``OutputType`` -- deterministic or probabilistic. Asking for probabilistic
   restricts the field to models that emit a distribution, and brings the
   distributional accuracy metric into play.
3. Weights across three categories -- accuracy, maintainability,
   interpretability -- and optionally across the metrics within a category,
   which are equally weighted by default.

**Only weights.** There are no hard constraints, so the user cannot
over-specify the problem into infeasibility, and every candidate stays visible
and comparable across both the individual metrics and the aggregate categories.

Three metrics per category, deliberately. A wider selection surface is not one a
user can hold in their head; the taxonomy this draws on names many more subsets
that can be instrumented later if they earn their place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class ModelUse(str, Enum):
    """Simulation and forecasting need different training and data paths."""
    SIMULATION = "simulation"      # hindcast / assimilation over a completed record
    FORECAST = "forecast"


class OutputType(str, Enum):
    DETERMINISTIC = "deterministic"
    PROBABILISTIC = "probabilistic"


# --------------------------------------------------------------------------- #
# Categories and metrics
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Metric:
    """One scored quantity."""
    name: str
    axis: str
    higher_is_better: bool
    description: str
    #: Already a skill score on [0, 1], so it is read in native units rather
    #: than min-max normalised against whatever else happens to be in the pool.
    native_unit_interval: bool = False
    #: Only meaningful when a probabilistic model is requested.
    probabilistic_only: bool = False
    #: Relative importance WITHIN its axis, from the manifest's `weight:`.
    #: 1.0 means "no more than its siblings", which is what the hardcoded
    #: taxonomy below means and what every metric got until review finding
    #: H3 -- `Preferences.metric_weights` existed, worked, and was never
    #: filled from anything.
    weight: float = 1.0


METRICS: tuple = (
    # --- Accuracy ------------------------------------------------------- #
    Metric("level_skill", "accuracy", True,
           "Skill score against a climatology baseline -- overall closeness.",
           native_unit_interval=True),
    Metric("shape_skill", "accuracy", True,
           "Peak timing and magnitude agreement, which scheduling decisions "
           "bind on even at identical RMSE.",
           native_unit_interval=True),
    Metric("tail_skill", "accuracy", True,
           "Skill restricted to the upper decile. Thermal compliance is a tail "
           "event, so this can invert the ranking the overall level produces.",
           native_unit_interval=True),
    Metric("crps_skill", "accuracy", True,
           "CRPS skill -- scores the whole predictive distribution, not a point.",
           native_unit_interval=True, probabilistic_only=True),

    # --- Maintainability ------------------------------------------------ #
    Metric("drift_robustness", "maintainability", True,
           "Skill retained across months since the last fit. Sets how often the "
           "model must be retrained.",
           native_unit_interval=True),
    Metric("input_loss_robustness", "maintainability", True,
           "Skill retained with the worst single input unavailable. Graceful "
           "versus silent failure is the operative distinction.",
           native_unit_interval=True),
    Metric("dependency_surface", "maintainability", False,
           "Count of external feeds that must be kept running."),

    # --- Interpretability ----------------------------------------------- #
    Metric("feature_attribution", "interpretability", True,
           "Concentration of exact Shapley attribution -- how few named inputs "
           "carry the explanation.",
           native_unit_interval=True),
    Metric("structural_transparency", "interpretability", True,
           "Share of parameters carrying physical meaning, discounted by how "
           "many are spent. Separates 'explainable afterwards' from 'built out "
           "of explainable pieces'.",
           native_unit_interval=True),
    Metric("reproducibility", "interpretability", True,
           "Share of reruns identical given pinned inputs and seed.",
           native_unit_interval=True),
)

AXES: tuple = ("accuracy", "maintainability", "interpretability")

METRIC_BY_NAME = {m.name: m for m in METRICS}

#: Set by :func:`configure`. None means the module-level defaults above are
#: in force. Those defaults are ONE reading of the three axes, carried over
#: from the project this grew out of; they are a starting point, not a
#: recommendation. A manifest replaces them wholesale, names included.
ACTIVE_MANIFEST = None


def configure(manifest) -> None:
    """Replace the axes and metrics with a project manifest's.

    The defaults above stay as the fallback, so a caller that never calls this
    gets exactly the behaviour it had before -- which is what makes the
    generalisation safe to land incrementally.

    Rebinding module-level names is not elegant, but AXES and METRICS are read
    as module attributes in a handful of places and threading a config object
    through all of them would be a larger change than the one being made. The
    rule for anything reading these: use ``taxonomy.AXES``, never
    ``from taxonomy import AXES`` -- the latter captures the value at import
    and would silently ignore this call.
    """
    global AXES, METRICS, METRIC_BY_NAME, ACTIVE_MANIFEST

    axes = manifest.axis_names
    if len(axes) != 3:
        raise ValueError(f"exactly three axes required, got {axes}")

    built = []
    for spec in manifest.metrics:
        built.append(Metric(
            name=spec.name,
            axis=spec.axis,
            higher_is_better=spec.higher_is_better,
            description=spec.params.get("description", ""),
            native_unit_interval=spec.native_unit_interval,
            probabilistic_only=bool(
                spec.params.get("requires") == "probabilistic"),
            weight=float(spec.weight),
        ))

    AXES = tuple(axes)
    METRICS = tuple(built)
    METRIC_BY_NAME = {m.name: m for m in METRICS}
    ACTIVE_MANIFEST = manifest


def metrics_for(output_type: OutputType) -> list:
    """Metrics in play for the requested output type."""
    if output_type == OutputType.PROBABILISTIC:
        return list(METRICS)
    return [m for m in METRICS if not m.probabilistic_only]


# --------------------------------------------------------------------------- #
# Preferences
# --------------------------------------------------------------------------- #

@dataclass
class Preferences:
    """What the user specifies. Weights only -- no constraints."""
    model_use: ModelUse = ModelUse.SIMULATION
    output_type: OutputType = OutputType.DETERMINISTIC
    #: Relative importance of the three categories. Equal by default.
    axis_weights: dict = field(default_factory=lambda: {a: 1.0 for a in AXES})
    #: Optional per-metric weights. Unset metrics weigh equally within a category.
    metric_weights: dict = field(default_factory=dict)
    #: Skill against the reference a candidate must EXCEED to be ranked.
    #: 0.0 means "must beat the reference at all", which is the weakest
    #: defensible bar and therefore the default. None disables the gate.
    accuracy_floor: float | None = 0.0
    description: str = ""

    def normalised_axis_weights(self) -> dict:
        total = sum(self.axis_weights.get(a, 0.0) for a in AXES) or 1.0
        return {a: self.axis_weights.get(a, 0.0) / total for a in AXES}

    def normalised_metric_weights(self, axis: str, metrics: list) -> dict:
        names = [m.name for m in metrics if m.axis == axis]
        raw = {n: float(self.metric_weights.get(n, 1.0)) for n in names}
        total = sum(raw.values()) or 1.0
        return {n: v / total for n, v in raw.items()}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _to_unit(series: pd.Series, higher_is_better: bool, native: bool,
             basis: pd.Series = None) -> pd.Series:
    """Put a metric on [0, 1] where 1 is best.

    Skill scores keep their native scale, so 0.8 means the same thing regardless
    of what else is in the pool. Everything else is min-max normalised against
    the candidates, which makes it relative -- the honest reading is "best
    available here", not "good".

    ``basis`` is the subset the min and max are taken from, which is not always
    the subset being scored: candidates excluded by the output type are still
    scored, but against the range of the models actually in contention. Pass
    None to use the series itself.

    Undefined values stay NaN. They used to be filled with 0.5 "neutral",
    on the reasoning that propagating NaN would drop the candidate from the
    ranking -- a real concern, and solved in the wrong place.

    0.5 is not neutral, it is a claim: average. On this project's own bench
    drift_robustness is unavailable for 46% of candidates and
    input_loss_robustness for 39%, with 39% missing both, so two thirds of
    those candidates' maintainability score was a number nobody measured,
    sitting beside candidates whose score was real. A candidate that would
    have scored 0.9 is penalised by it and one that would have scored 0.1
    is rewarded, neither for any reason.

    `score` now renormalises each axis over the metrics a candidate
    actually has, so nothing is dropped and nothing is invented.
    """
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    if native:
        out = s if higher_is_better else 1.0 - s
        return out.clip(0.0, 1.0)

    b = s if basis is None else pd.to_numeric(basis, errors="coerce").astype("float64")
    finite = b[np.isfinite(b)]
    if finite.empty:
        # Nothing to scale against: the metric was not measured for anyone
        # here, so it contributes nothing rather than 0.5 for everyone.
        return pd.Series(np.nan, index=s.index)
    lo, hi = finite.min(), finite.max()
    if np.isclose(lo, hi):
        # Every candidate identical on this metric. It separates nobody, so
        # 1.0 for all is as good as any constant -- but a NaN input is still
        # a missing measurement and must not be handed a score.
        return pd.Series(np.where(np.isfinite(s), 1.0, np.nan), index=s.index)
    scaled = (s - lo) / (hi - lo)
    return scaled if higher_is_better else 1.0 - scaled


def score(candidates: pd.DataFrame, preferences: Preferences) -> pd.DataFrame:
    """Score and rank candidates.

    Adds a ``<metric>_score`` on [0, 1] for each metric, a ``<category>_score``
    for each category, and an ``overall_score``.

    Three things remove a candidate: the output type -- asking for a
    probabilistic model excludes those that emit no distribution -- the
    accuracy floor, which excludes anything that does not beat the reference,
    and the manifest's acceptance threshold, applied by
    ``sets.acceptance_set`` BEFORE this function and arriving on the
    ``eligible`` column. All three are kept in the frame with ``eligible``
    False so their relative standing is still visible; they are simply not
    ranked.
    """
    df = candidates.copy()
    active = metrics_for(preferences.output_type)

    # Seeded from what the caller already decided, not overwritten.
    #
    # `sets.acceptance_set` runs before this and marks the candidates that
    # miss the manifest's stated requirement. Setting these to True here
    # un-marked them, so the Rashomon set was built and then silently
    # discarded one line later -- the gate would have existed, run, and
    # changed nothing.
    if "eligible" not in df.columns:
        df["eligible"] = True
    else:
        df["eligible"] = df["eligible"].fillna(True).astype(bool)
    if "ineligible_reason" not in df.columns:
        df["ineligible_reason"] = ""
    else:
        df["ineligible_reason"] = df["ineligible_reason"].fillna("")
    if preferences.output_type == OutputType.PROBABILISTIC:
        has_dist = df.get("is_probabilistic",
                          pd.Series(True, index=df.index)).astype(bool)
        df.loc[~has_dist, "eligible"] = False
        df.loc[~has_dist, "ineligible_reason"] = "emits no predictive distribution"

    # The accuracy floor. A model that does not beat the reference is not a
    # candidate, whatever else it scores well on. Skill is CLIPPED at zero, so
    # a reported 0.000 does not mean "no better than the reference" -- it means
    # "no better, and possibly very much worse", and the ranking cannot tell
    # those apart.
    #
    # Without this gate the weighted score happily puts such a model first on
    # the strength of the axes it does score. On the published forecast bench
    # the top row was plain Persistence -- a zero-parameter baseline at 0.000
    # skill on both windows -- because it is free to run and perfectly
    # transparent. On the appliances example the top eight rows were all at
    # 0.000. Neither ranking was wrong arithmetic; both were answering a
    # question nobody asked.
    #
    # Judged on the window the RANKING is computed on, which is the selection
    # window: no `holdout_` column appears in the ranked metric set on any
    # bench, so the hold-out is read once afterwards for the confirmation
    # block and never for the score.
    #
    # It was judged on the hold-out first, to rest "eligible" and "tied with
    # the leader" on the same evidence. That let a gate and a score read two
    # different windows, and the appliances example showed what that costs:
    # its top three rows cleared the floor on hold-out skill of 0.010, 0.007
    # and 0.096 while sitting at EXACTLY 0.000 on the selection window the
    # ranking measures -- dead last on the normalised accuracy axis, first
    # overall on the strength of sensor burden and explainability. Twelve of
    # the twenty-four eligible candidates were in that position. That is the
    # pathology the floor was written to stop, surviving the floor.
    #
    # A rolling-origin backtest is out of sample at every origin, so on a
    # forecast half `level_skill` already IS a held-out number and the
    # preference costs nothing there. The fallback remains for a bench that
    # reports only the hold-out column.
    floor = preferences.accuracy_floor
    floor_col = next((c for c in ("level_skill", "holdout_level_skill")
                      if c in df.columns), None)
    if floor is not None and floor_col is not None:
        v = pd.to_numeric(df[floor_col], errors="coerce")
        # A NaN stays eligible. A measurement that was never taken is not
        # evidence of failure, and the axis-coverage report already names the
        # metrics that went unmeasured; excluding on absence would silently
        # punish a candidate for the bench's own gap.
        below = v.notna() & (v <= float(floor))
        df.loc[below & df["eligible"], "ineligible_reason"] = (
            f"no skill over the reference ({floor_col} <= {float(floor):g})")
        df.loc[below, "eligible"] = False

    pool = df[df.eligible] if df.eligible.any() else df
    for m in active:
        if m.name not in df.columns:
            df[f"{m.name}_score"] = np.nan
            continue
        # Score every candidate, but take the min-max range from the pool that
        # is actually in contention. Scoring only `pool` and reindexing back
        # left the excluded rows as NaN, which fillna later flattened to a
        # uniform 0.5 -- defeating the promise made above that their relative
        # standing stays visible.
        df[f"{m.name}_score"] = _to_unit(
            df[m.name], m.higher_is_better, m.native_unit_interval,
            basis=pool[m.name])

    axis_w = preferences.normalised_axis_weights()
    overall = pd.Series(0.0, index=df.index)
    for axis in AXES:
        weights = preferences.normalised_metric_weights(axis, active)
        axis_score = pd.Series(0.0, index=df.index)
        used = 0.0
        # Renormalise over the metrics each candidate actually HAS, rather
        # than filling a missing one with 0.5.
        #
        # This rests on an invariant the METRICS have to keep: a metric
        # returns NaN only when it could not be measured, never when it was
        # measured and the answer was bad. Renormalising is an abstention --
        # it redistributes a candidate's weight onto its remaining metrics --
        # so a metric that abstains on failure converts that failure into a
        # higher score. `drift_robustness` and `input_loss_robustness` both
        # did exactly that, returning NaN whenever the model had no skill to
        # retain, which on the appliances bench left the maintainability axis
        # to be decided by the column count alone (review finding H1). They
        # now return 0.0 for that case. A new metric must do the same.
        #
        # 0.5 is not neutral, it is a claim: "average". On this bench
        # drift_robustness is unavailable for 46% of candidates and
        # input_loss_robustness for 39%, and 39% are missing both -- so
        # two thirds of their maintainability score was a number nobody
        # measured, presented beside candidates whose score was real.
        # A candidate that would have scored 0.9 is penalised by it and one
        # that would have scored 0.1 is rewarded, neither for any reason.
        #
        # Scoring the axis on what is measured keeps every candidate in the
        # ranking -- which is what the 0.5 was for -- without inventing the
        # missing values.
        weight_sum = pd.Series(0.0, index=df.index)
        for name, w in weights.items():
            col = f"{name}_score"
            if col not in df.columns or df[col].isna().all():
                continue
            present = df[col].notna()
            axis_score = axis_score + w * df[col].fillna(0.0) * present
            weight_sum = weight_sum + w * present
            used += w
        axis_score = axis_score.where(weight_sum > 0) / weight_sum.where(weight_sum > 0)
        df[f"{axis}_score"] = axis_score
        df[f"{axis}_metrics_used"] = weight_sum.round(4)

    # The same rule one level up: an axis nothing could measure is dropped
    # and the remaining weights renormalised, not filled with 0.5. This
    # matched the dashboard's behaviour only after the dashboard was fixed;
    # for a while the exporter and the page ranked the same candidates
    # differently under the same declared weights, which is the worst kind
    # of disagreement because neither looks wrong on its own.
    wsum = pd.Series(0.0, index=df.index)
    overall = pd.Series(0.0, index=df.index)
    for axis in AXES:
        col = df.get(f"{axis}_score")
        if col is None:
            continue
        present = col.notna()
        overall = overall + axis_w[axis] * col.fillna(0.0) * present
        wsum = wsum + axis_w[axis] * present
    overall = overall.where(wsum > 0) / wsum.where(wsum > 0)
    df["overall_score"] = overall
    df.loc[~df.eligible, "overall_score"] = np.nan
    # kind="stable" is not cosmetic. Exact ties happen -- four candidates share
    # 0.4883333333333333 in the current simulation pool -- and pandas' default
    # quicksort orders them arbitrarily, so the pick among tied models could
    # change between runs or pandas versions. Stable sorting falls back to the
    # order the candidates were generated in, which is at least reproducible.
    return df.sort_values("overall_score", ascending=False, kind="stable",
                          na_position="last").reset_index(drop=True)


def explain(ranked: pd.DataFrame, preferences: Preferences, top: int = 3) -> str:
    """A readable account of the ranking and what drove it."""
    active = metrics_for(preferences.output_type)
    axis_w = preferences.normalised_axis_weights()
    eligible = ranked[ranked.eligible]
    excluded = ranked[~ranked.eligible]

    lines = [
        "MODEL RECOMMENDATION",
        "=" * 78,
        f"  use        : {preferences.model_use.value}",
        f"  output     : {preferences.output_type.value}",
        "  weights    : " + ", ".join(f"{a} {w:.0%}" for a, w in axis_w.items()),
        "",
        f"  {len(eligible)} of {len(ranked)} candidates ranked.",
    ]
    for reason, n in excluded.ineligible_reason.value_counts().items():
        if reason:
            lines.append(f"    {n:3d} not ranked -- {reason}")

    if eligible.empty:
        lines.append("\n  No candidate can serve the requested output type.")
        return "\n".join(lines)

    lines += ["", f"TOP {min(top, len(eligible))}", "-" * 78]
    for i, (_, r) in enumerate(eligible.head(top).iterrows(), start=1):
        lines.append(f"  {i}. {r.model_id}    overall {r.overall_score:.3f}")
        lines.append("      " + "   ".join(
            f"{a}: {r.get(a + '_score', float('nan')):.2f}" for a in AXES))

    best = eligible.iloc[0]
    lines += ["", "WHAT DROVE THE LEADER", "-" * 78]
    for axis in AXES:
        weights = preferences.normalised_metric_weights(axis, active)
        parts = []
        for name in weights:
            col = f"{name}_score"
            if col in eligible.columns and np.isfinite(best.get(col, np.nan)):
                rank = int((eligible[col] > best[col]).sum()) + 1
                parts.append(f"{name:24s} {best[col]:.2f}  (#{rank} of {len(eligible)})")
        if parts:
            lines.append(f"  {axis} [{axis_w[axis]:.0%}]")
            lines += [f"      {p}" for p in parts]

    if len(eligible) > 1:
        gap = best.overall_score - eligible.iloc[1].overall_score
        lines += ["", f"  Margin over the runner-up: {gap:.3f}."]
        if gap < 0.05:
            lines.append("  Narrow -- these are close to interchangeable, and the "
                         "choice can reasonably rest on grounds outside this scoring.")
    return "\n".join(lines)
