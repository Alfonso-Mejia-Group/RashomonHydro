"""The extension points. Everything a new domain has to supply, and nothing more.

DRAFT -- no existing code imports this yet. It is the proposed contract, written
down so it can be argued with before anything is refactored to meet it.

Design stance
-------------
Three layers, three mechanisms, chosen because they have genuinely different
shapes:

    data        a Python adapter, because CSV quirks are not JSON-expressible
    plugins     Python objects discovered by entry point, because they are code
    everything  a declarative manifest, because it is data
    else

The temptation is to drive all three from one config file. Resist it: a schema
expressive enough to describe "zero-fill the discharge columns, cap the flow
interpolation at 12 hours, and parse these timestamps as local time with DST"
is a programming language with none of the tooling.

What is deliberately NOT an extension point
-------------------------------------------
- The embargo. It is derived from the transformation (ma/2 + interpolation
  reach) and that derivation is a CORRECTNESS property. Exposing it as a
  user-set integer invites someone to set it to zero and silently leak.
- The train/select/test discipline. A framework whose selling point is honest
  model selection does not offer "rank on the test set" as an option.
- The number of axes. See `AxisSet` below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import pandas as pd


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #

@runtime_checkable
class DataSource(Protocol):
    """Supplies one tidy frame and says how its columns group.

    The adapter owns every domain quirk -- units, sentinel values, per-column
    interpolation policy, timezone and DST, sensor naming. The framework sees
    only the result, and so stays free of them.

    `load` returns a frame with:

        timestamp   tz-aware, monotonic, regular step (gaps as missing ROWS or
                    NaN values, either is fine; the framework handles both)
        <target>    the predictand, named by the manifest
        <features>  everything else, one column per measured quantity

    Transformations (moving averages and the like) are the framework's job, not
    the adapter's, because the framework must know their span to size the
    embargo. An adapter that pre-smooths its own inputs has removed the
    framework's ability to protect the split, so don't.
    """

    def load(self) -> pd.DataFrame:
        """The full record, un-split and un-transformed."""
        ...

    def feature_groups(self) -> dict[str, list[str]]:
        """Named subsets the search should try, e.g.::

            {"met_only":    ["TA", "TD", "RW"],
             "temps_only":  ["BFN_04_five", ...],
             "all":         [...]}

        These are the candidate FEATURE SETS, declared a priori. They are part
        of the hypothesis space, so they must be fixed before any data is
        examined -- choosing them after looking is selection, and the framework
        cannot detect it on your behalf.
        """
        ...

    def describe(self) -> dict[str, Any]:
        """Provenance for the export: source paths, retrieval dates, licence.

        Travels into bench.json. A result whose data cannot be identified is
        not reproducible, whatever the code says -- so prefer something that
        identifies the CONTENTS over something that identifies the location.
        A path says where a file was, not what was in it, and an adapter
        that reports four paths and `synthetic: False` has described a
        plausible stand-in exactly as it would describe the real record.
        `guntersville.sources` publishes a SHA-256 per file for this reason
        (review finding M7).
        """
        ...

    # -- optional: only an adapter that forecasts needs this ---------------- #

    def forecast_frame(self) -> pd.DataFrame:
        """The (origin x lead) frame, when the record has a forecast archive.

        OPTIONAL. Implement it only to answer a manifest that declares
        `forecast.inputs.source: adapter`, which is how a project says its
        forecast inputs are real issued forecasts rather than the
        observation record reindexed. Without it the runner says so and
        scores nothing, because substituting observations would measure a
        different and much easier problem than the manifest asked about.

        One row per ``(analysis_time, lead_hour)``:

            analysis_time   issue time, tz-aware
            lead_hour       hours ahead
            valid_time      analysis_time + lead_hour
            <target>        the observation that verifies the row
            <features>      the FORECAST forcing at that lead, carrying the
                            forecast's own error -- not the observation
            anchor_obs      the observation at analysis_time, if any
                            architecture anchors on issue time

        The runner clips to the manifest's `horizon_hours`, so returning the
        archive's full reach is correct.

        This method was read by `cli.run_forecast` and declared nowhere,
        which is why the one manifest asking for it went unanswered for the
        life of the file: there was no contract for an adapter author to
        satisfy. Review finding M7.
        """
        ...


# --------------------------------------------------------------------------- #
# 2. Metrics -- two kinds, and the difference is not cosmetic
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MetricContext:
    """What a metric may consult besides the predictions."""
    #: Reference prediction for the same rows -- the skill-score denominator.
    reference: Any = None
    #: Train partition, for metrics that need the fitting distribution.
    train: pd.DataFrame | None = None
    #: Manifest `params` block for this metric.
    params: dict = field(default_factory=dict)


@runtime_checkable
class PredictionMetric(Protocol):
    """Scored from predictions alone. The easy, fully pluggable kind.

    Anything expressible as f(pred, obs, reference) belongs here: level, shape
    and tail skill, CRPS skill, bias, coverage of a nominal interval.
    """

    name: str
    axis: str
    higher_is_better: bool
    #: True when the value is already on [0, 1] and must NOT be min-max
    #: normalised against the pool. Skill scores are; raw RMSE is not.
    native_unit_interval: bool

    def compute(self, pred, obs, ctx: MetricContext) -> float: ...


@runtime_checkable
class ModelMetric(Protocol):
    """Scored by inspecting the fitted model. The harder kind.

    Feature attribution, effective degrees of freedom, dependency surface,
    drift robustness and input-loss robustness all live here, and all currently
    assume an sklearn-shaped estimator.

    This is the real limit on third-party metrics and the spec should say so
    rather than pretend otherwise. A plugin here must either accept the model
    protocol below, or declare `assigned_per_family = True` and be supplied as
    a constant per model card -- which is what `structural_transparency` and
    `reproducibility` already do, honestly labelled in the export.
    """

    name: str
    axis: str
    higher_is_better: bool
    native_unit_interval: bool
    #: True when the value is a judgement about the model CLASS rather than a
    #: measurement of the fitted object. Exported as such, never silently
    #: mixed with measured quantities.
    assigned_per_family: bool

    def compute(self, model, X: pd.DataFrame, y: pd.Series,
                ctx: MetricContext) -> float: ...


@runtime_checkable
class Estimator(Protocol):
    """The minimum a model must offer to be scored at all."""

    def fit(self, X, y): ...
    def predict(self, X): ...


@runtime_checkable
class ProbabilisticEstimator(Estimator, Protocol):
    """Adds a predictive distribution, enabling the probabilistic metrics.

    `include_noise` is not optional decoration. The LATENT sd describes
    uncertainty in the mean function; the PREDICTIVE sd adds observation noise.
    Against observations only the latter is comparable, and conflating them
    once moved measured coverage from 0.4% to 98% on this project.
    """

    def predict_sd(self, X, include_noise: bool = True): ...


# --------------------------------------------------------------------------- #
# 3. Models
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ModelCard:
    """One entry in the repository. Mirrors the existing dataclass.

    `tags` drive feasibility and the interpretability axis, so a plugin author
    has to mean them. The vocabulary is fixed by the framework (see the
    manifest schema) rather than free-form, because `shortlist` reasons over it
    and an unrecognised tag would silently do nothing.
    """
    name: str
    factory: callable = field(repr=False)
    tags: frozenset = frozenset()
    complexity_class: int = 3
    min_rows_per_feature: float = 5.0
    grid: dict = field(default_factory=dict)
    note: str = ""


@runtime_checkable
class ModelProvider(Protocol):
    """Contributes cards to the repository.

    Implemented by the built-ins and by any third party. Discovered through
    entry points so a user's package need not be vendored:

        [project.entry-points."rashomon.models"]
        my_models = "mypkg.models:MyProvider"
    """

    def cards(self) -> list[ModelCard]: ...


# --------------------------------------------------------------------------- #
# 4. Axes
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AxisSet:
    """Exactly three axes, named and defined by the manifest.

    The count is a framework commitment, not an oversight. The simplex view is
    what makes the trade-off legible -- a candidate's position IS its balance
    between three concerns -- and it exists only for three. Arbitrary N buys
    flexibility and loses the figure that carries the argument.

    What varies is what the three MEAN. "Accuracy, maintainability,
    interpretability" is this project's reading; another domain might use
    "accuracy, latency, auditability". A cost or runtime concern folds into the
    second axis rather than becoming a fourth.

    If a domain genuinely needs four, that is a fork of the framework's claim,
    not a config value, and should be argued for in the open.
    """
    names: tuple[str, str, str]
    default_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    descriptions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.names) != 3 or len(set(self.names)) != 3:
            raise ValueError("exactly three distinct axis names are required; "
                             "see the note on AxisSet for why")
        if abs(sum(self.default_weights) - 1.0) > 1e-9:
            raise ValueError("default weights must sum to 1")
