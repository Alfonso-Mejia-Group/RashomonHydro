"""Run-time data availability, supplied as an input to the framework.

The inventory is **not** defined here. What inputs exist, what they map to, how
stale they are and how far ahead they are forecast are properties of the
deployment, and they are handed to the framework at run time. This module
provides the vocabulary for stating that, and the queries that turn it into a
constraint on the model space.

:func:`bfn_inventory` is one worked instance, not the definition. A different
site, a different plant, or the same site after a new sensor is commissioned
supplies a different inventory and gets a different model space out, with no
change to any code here.

This is the stage that separates a model that scores well from a model that can
be deployed, and it is easy to skip because it never appears in a loss. The
concrete failure it prevents at BFN: every member of the assimilation Rashomon
set depends on the depth-string temperatures, which correlate ~0.99 with the
target and are forecast by nothing. Accuracy, complexity, interpretability and
robustness are all silent about that.

Three properties that are routinely conflated:

``latency``
    how stale the most recent value is at issue time. A gage reporting hourly
    with a 2-hour delay cannot supply the t+0 input of a forecast issued now.
``forecast_horizon``
    how far ahead a forecast of this input exists. Beyond it the model has no
    input, whatever its own skill.
``cadence``
    the native reporting interval, which bounds the resolution of anything
    derived from it.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field, replace
from pathlib import Path
from typing import Iterable

import pandas as pd

#: Tasks a model can be built for. They differ in what inputs exist, not merely
#: in how the model is scored.
ASSIMILATION = "assimilation"
FORECAST = "forecast"


@dataclass(frozen=True)
class InputSpec:
    """Operational availability of one input series."""
    name: str
    category: str = "input"
    source: str = ""
    #: Tasks this input can serve.
    tasks: frozenset = frozenset({ASSIMILATION})
    #: Hours of staleness of the latest observation at issue time.
    latency_hours: float = 1.0
    #: How far ahead a forecast of this input exists. 0 = none.
    forecast_horizon_hours: float = 0.0
    #: Native reporting interval.
    cadence_hours: float = 1.0
    #: Hours of history available for training. None = unknown/unbounded.
    record_hours: float | None = None
    note: str = ""

    def available_at_lead(self, lead_hours: float, task: str) -> bool:
        """Can this input supply a value ``lead_hours`` ahead of issue time?"""
        if task not in self.tasks:
            return False
        if task != FORECAST:
            return True
        return lead_hours <= self.forecast_horizon_hours


#: Suffixes produced by the transformation layer. Engineered columns inherit the
#: availability of whatever they were derived from.
DERIVED_SUFFIXES = ("_ma", "_sin", "_cos", "_lag", "_diff")

#: Derived columns whose source is not recoverable from the name alone.
DERIVED_ALIASES = {"U_east": "US", "V_north": "US"}


class DataInventory:
    """What is available at run time, and what the model is asked to produce.

    Construct from whatever the deployment can tell you -- a list of specs, a
    DataFrame, a YAML file -- and pass it to the model-space builder.
    """

    def __init__(self, inputs: Iterable[InputSpec], targets: Iterable[str] = ()):
        self.inputs: dict[str, InputSpec] = {s.name: s for s in inputs}
        self.targets: tuple[str, ...] = tuple(targets)

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_records(cls, records, targets=()) -> "DataInventory":
        """Build from dicts or a DataFrame with columns matching InputSpec."""
        if isinstance(records, pd.DataFrame):
            records = records.to_dict("records")
        specs = []
        for r in records:
            r = dict(r)
            tasks = r.get("tasks", (ASSIMILATION,))
            if isinstance(tasks, str):
                tasks = [t.strip() for t in tasks.split(",") if t.strip()]
            r["tasks"] = frozenset(tasks)
            specs.append(InputSpec(**{k: v for k, v in r.items()
                                      if k in InputSpec.__dataclass_fields__}))
        return cls(specs, targets)

    @classmethod
    def from_yaml(cls, path: Path) -> "DataInventory":
        import yaml
        doc = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        return cls.from_records(doc.get("inputs", []), doc.get("targets", []))

    def with_inputs(self, *specs: InputSpec) -> "DataInventory":
        """A copy with extra or replaced inputs -- for asking what-if."""
        merged = dict(self.inputs)
        merged.update({s.name: s for s in specs})
        return DataInventory(merged.values(), self.targets)

    def promote(self, names, **changes) -> "DataInventory":
        """A copy with ``names`` altered -- e.g. newly forecast-available.

        Answers questions like "what becomes possible if we add precipitation
        and wind to the extraction?" without editing the inventory in place.
        """
        merged = dict(self.inputs)
        for n in names:
            if n in merged:
                merged[n] = replace(merged[n], **changes)
        return DataInventory(merged.values(), self.targets)

    # -- queries ----------------------------------------------------------- #

    def base_name(self, column: str) -> str:
        """Resolve an engineered column back to the input it derives from."""
        if column in DERIVED_ALIASES:
            return DERIVED_ALIASES[column]
        for suffix in DERIVED_SUFFIXES:
            if column.endswith(suffix):
                return self.base_name(column[: -len(suffix)])
        return column

    def spec_for(self, column: str) -> InputSpec | None:
        return self.inputs.get(self.base_name(column))

    def is_available(self, column: str, task: str, lead_hours: float = 0.0) -> bool:
        spec = self.spec_for(column)
        return bool(spec) and spec.available_at_lead(lead_hours, task)

    def available(self, task: str, lead_hours: float = 0.0) -> list[str]:
        """Raw inputs usable for ``task`` at ``lead_hours``."""
        return [n for n, s in self.inputs.items()
                if s.available_at_lead(lead_hours, task)]

    def feasible_columns(self, columns, task: str, lead_hours: float = 0.0) -> list[str]:
        return [c for c in columns if self.is_available(c, task, lead_hours)]

    def is_feasible_set(self, columns, task: str, lead_hours: float = 0.0,
                        ignore=()) -> bool:
        """True only if EVERY predictor can be supplied.

        A feature set is not partially deployable: one missing input at run time
        means no prediction, so any infeasible column disqualifies the set.
        """
        ignore = set(ignore) | set(self.targets)
        predictors = [c for c in columns if c not in ignore]
        return bool(predictors) and all(
            self.is_available(c, task, lead_hours) for c in predictors)

    def max_forecast_horizon(self, columns, ignore=()) -> float:
        """Longest lead at which every predictor is still available.

        The binding input sets the horizon: a model mixing reservoir and
        meteorological forecasts is limited by whichever runs out first.
        """
        ignore = set(ignore) | set(self.targets)
        horizons = []
        for c in [c for c in columns if c not in ignore]:
            spec = self.spec_for(c)
            if spec is None or FORECAST not in spec.tasks:
                return 0.0
            horizons.append(spec.forecast_horizon_hours)
        return min(horizons) if horizons else 0.0

    def blocking_inputs(self, columns, task: str, lead_hours: float = 0.0,
                        ignore=()) -> list[str]:
        """Which underlying inputs make a set infeasible -- what to go and get."""
        ignore = set(ignore) | set(self.targets)
        return sorted({self.base_name(c) for c in columns
                       if c not in ignore
                       and not self.is_available(c, task, lead_hours)})

    # -- model-space construction ------------------------------------------ #

    def candidate_feature_sets(
        self,
        task: str,
        lead_hours: float = 0.0,
        by_category: bool = True,
        transformed: dict[str, list[str]] | None = None,
    ) -> dict[str, list[str]]:
        """Derive feature sets from what is actually available.

        This is the point of declaring availability rather than filtering after
        the fact. Hard-coding feature sets by category means a set like
        "the forecastable meteorology" is never enumerated, because it is not a
        category -- it is a category intersected with an availability
        constraint. Deriving them makes it appear automatically.

        ``transformed`` maps a raw input to engineered columns derived from it,
        so the generated sets carry their transforms.
        """
        usable = self.available(task, lead_hours)
        transformed = transformed or {}

        def expand(names):
            out = []
            for n in names:
                out.append(n)
                out.extend(transformed.get(n, []))
            return out

        sets: dict[str, list[str]] = {}
        if not usable:
            return sets

        sets["all_available"] = expand(sorted(usable))

        if by_category:
            categories = sorted({self.inputs[n].category for n in usable})
            for cat in categories:
                members = sorted(n for n in usable
                                 if self.inputs[n].category == cat)
                if members:
                    sets[f"available_{cat.replace(' ', '_')}"] = expand(members)
            # Pairwise category unions, where more than two categories exist.
            if len(categories) > 2:
                for i, a in enumerate(categories):
                    for b in categories[i + 1:]:
                        members = sorted(n for n in usable
                                         if self.inputs[n].category in (a, b))
                        key = (f"available_{a.replace(' ', '_')}"
                               f"_{b.replace(' ', '_')}")
                        sets[key] = expand(members)
        return sets

    # -- reporting --------------------------------------------------------- #

    def table(self) -> pd.DataFrame:
        rows = []
        for spec in self.inputs.values():
            d = asdict(spec)
            d["tasks"] = ", ".join(sorted(spec.tasks))
            rows.append(d)
        return pd.DataFrame(rows).sort_values(["category", "name"]).reset_index(drop=True)

    def summarise_by_task(self, lead_hours: float = 0.0) -> pd.DataFrame:
        rows = []
        for task in (ASSIMILATION, FORECAST):
            for cat in sorted({s.category for s in self.inputs.values()}):
                specs = [s for s in self.inputs.values() if s.category == cat]
                usable = [s for s in specs
                          if s.available_at_lead(lead_hours, task)]
                rows.append({"task": task, "category": cat,
                             "available": len(usable), "total": len(specs)})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# One worked instance -- an example, not the definition
# --------------------------------------------------------------------------- #

#: GFS is pulled to 384 h (see scripts/00_retrieve_gfs_forecast.py).
GFS_HORIZON = 384.0
#: TVA's Riverware operations pre-schedule runs shorter than the GFS horizon, so
#: reservoir inputs bound the usable forecast length before meteorology does.
RIVERWARE_HORIZON = 240.0


def bfn_inventory(
    gfs_horizon: float = GFS_HORIZON,
    riverware_horizon: float = RIVERWARE_HORIZON,
) -> DataInventory:
    """The Browns Ferry / Guntersville deployment, as of the current pipeline.

    Supplied here for reproducibility of this study. A different deployment
    hands the framework a different inventory; nothing else changes.
    """
    from . import config as cfg

    specs = [InputSpec("TW", "target", "TVA Delft-FEWS gage",
                       frozenset({ASSIMILATION, FORECAST}),
                       note="Prediction target. Subject to drift; see "
                            "PORTING_NOTES section 10.")]

    for c in cfg.DEPTH_TEMP_COLS:
        specs.append(InputSpec(c, "depth temperature", "BFN plant instrumentation",
                               frozenset({ASSIMILATION}),
                               note="Not forecast by any TVA system."))

    for c, src in (("TA", "GFS t2m"), ("TD", "GFS d2m"), ("RW", "GFS dswrf")):
        specs.append(InputSpec(c, "meteorology", f"BFN EDS / {src}",
                               frozenset({ASSIMILATION, FORECAST}),
                               forecast_horizon_hours=gfs_horizon,
                               cadence_hours=3.0 if c == "RW" else 1.0))

    for c, desc in (("PP", "precipitation"), ("US", "wind speed"),
                    ("UD", "wind direction")):
        specs.append(InputSpec(c, "meteorology", "BFN EDS",
                               frozenset({ASSIMILATION}),
                               note=f"GFS carries {desc}, but it is not in the "
                                    "current extraction. Adding it to "
                                    "scripts/00_retrieve_gfs_forecast.py would make this "
                                    "forecast-available."))

    for c in cfg.RESERVOIR_COLS:
        specs.append(InputSpec(c, "reservoir", "TVA RFC / Riverware",
                               frozenset({ASSIMILATION, FORECAST}),
                               forecast_horizon_hours=riverware_horizon))

    return DataInventory(specs, targets=("TW",))
