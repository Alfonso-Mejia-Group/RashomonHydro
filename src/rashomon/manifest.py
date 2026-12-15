"""Manifest -> validated config object.

PROTOTYPE. Nothing in src/ or scripts/ imports this yet; it is here so the
contract can be run and compared against the hardcoded path before anything is
refactored to meet it.

Validation is deliberately eager and total. A manifest fault must surface at
load, not five hours into a sweep -- which is the failure this project has
already paid for more than once.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("manifest.schema.json")


class ManifestError(ValueError):
    """A manifest that cannot be used, with every reason at once.

    Reporting the first fault only turns a five-minute fix into five rounds of
    edit-and-retry, so every error found is raised together.
    """


# --------------------------------------------------------------------------- #
# Config objects
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Axis:
    name: str
    weight: float
    label: str = ""
    description: str = ""


@dataclass(frozen=True)
class MetricSpec:
    name: str
    axis: str
    plugin: str
    params: dict = field(default_factory=dict)
    weight: float = 1.0
    higher_is_better: bool = True
    native_unit_interval: bool = True


@dataclass(frozen=True)
class Windows:
    train_end: str
    select_end: str
    test_end: str
    test_end_reason: str = ""


@dataclass(frozen=True)
class Exclusion:
    start: str
    end: str | None
    reason: str


@dataclass(frozen=True)
class ForecastSpec:
    """The forecasting task, when a project has one.

    Absent means the project only fills gaps in a completed record, which is
    a different problem and a legitimate one: the bench then has a single
    use and the dashboard hides the toggle rather than offering a control
    that does nothing.
    """
    horizon_hours: int
    architectures: tuple[str, ...]
    issue_interval_hours: int = 6
    warmup_hours: int | None = None
    train_window_hours: int | None = None
    refit_every: int = 1
    lead_band_hours: int = 12
    lead_bands: tuple[tuple[int, int], ...] = ()
    available_at_issue: tuple[str, ...] = ()
    input_source: str = "target_history"
    reference: str = ""

    @property
    def bands(self) -> tuple[tuple[int, int], ...]:
        """The lead bands to report in, explicit ones winning over the width.

        Falls back to uniform bands of `lead_band_hours` so a manifest that
        says nothing still gets a breakdown rather than one number across
        the whole horizon, which would hide where skill decays.
        """
        if self.lead_bands:
            return self.lead_bands
        w = max(1, self.lead_band_hours)
        return tuple((lo, min(lo + w, self.horizon_hours))
                     for lo in range(0, self.horizon_hours, w))

    @property
    def effective_warmup(self) -> int:
        """Four horizons unless stated. An origin with less history behind it
        is scored on a model its operational counterpart would not have."""
        return (self.warmup_hours if self.warmup_hours is not None
                else 4 * self.horizon_hours)

    @property
    def perfect_forcing(self) -> bool:
        """True when future inputs come from the RECORD rather than a forecast.

        That measures an upper bound -- how good this could be if the forcing
        were perfect -- and not the operational system. Callers are expected
        to label results produced this way, which is why it is a property
        with a name rather than a string comparison scattered about.
        """
        return self.input_source == "observations"


@dataclass(frozen=True)
class Manifest:
    """A validated project. Everything downstream reads this, not a dict."""
    name: str
    title: str
    target: str
    units: str
    timezone: str
    valid_range: tuple[float, float] | None
    adapter: str
    adapter_params: dict
    exclusions: tuple[Exclusion, ...]
    axes: tuple[Axis, Axis, Axis]
    metrics: tuple[MetricSpec, ...]
    models: tuple[str, ...]
    windows: Windows
    transformations: dict
    evaluation: dict
    reference: dict
    forecast: ForecastSpec | None = None
    raw: dict = field(repr=False, default_factory=dict)

    # -- convenience, so callers need not know the shape ------------------- #

    @property
    def axis_names(self) -> tuple[str, str, str]:
        return tuple(a.name for a in self.axes)        # type: ignore[return-value]

    @property
    def default_weights(self) -> dict[str, float]:
        return {a.name: a.weight for a in self.axes}

    def metrics_for_axis(self, axis: str) -> list[MetricSpec]:
        return [m for m in self.metrics if m.axis == axis]

    @property
    def uses(self) -> tuple[str, ...]:
        """The model uses this project defines. Always simulation; forecast
        as well when a forecast block is present."""
        return ("simulation", "forecast") if self.forecast else ("simulation",)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def _schema_errors(data: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ["jsonschema is not installed; cannot validate the manifest. "
                "Install it rather than skipping validation."]
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf8"))
    v = jsonschema.Draft202012Validator(schema)
    out = []
    for e in sorted(v.iter_errors(data), key=lambda e: list(e.path)):
        where = "/".join(str(p) for p in e.path) or "(root)"
        out.append(f"{where}: {e.message}")
    return out


def _semantic_errors(data: dict) -> list[str]:
    """Checks JSON Schema cannot express, because they are cross-field."""
    out: list[str] = []

    axes = data.get("axes", {})
    if axes:
        total = sum(a.get("weight", 0) for a in axes.values())
        if abs(total - 1.0) > 1e-6:
            out.append(f"axes: default weights sum to {total:.4f}, not 1")

    declared = set(axes)
    for m in data.get("metrics", []):
        if m.get("axis") not in declared:
            out.append(f"metrics/{m.get('name')}: axis {m.get('axis')!r} is not "
                       f"one of the declared axes {sorted(declared)}")

    seen: set[str] = set()
    for m in data.get("metrics", []):
        n = m.get("name")
        if n in seen:
            out.append(f"metrics/{n}: duplicate metric name")
        seen.add(n)

    # An axis with no metric contributes a weight to nothing, which silently
    # renormalises the other two and is almost never intended.
    for a in declared:
        if not any(m.get("axis") == a for m in data.get("metrics", [])):
            out.append(f"axes/{a}: declared but no metric is assigned to it")

    w = data.get("windows", {})
    order = ["train_end", "select_end", "test_end"]
    vals = [w.get(k) for k in order]
    if all(vals):
        # Compared as DATES, not as strings. Lexicographic order agrees with
        # chronological order only for zero-padded ISO dates of equal width,
        # which is a property of how the three examples happen to be written
        # rather than of anything checked. `2023-9-01` sorts after
        # `2023-10-01`, and the check that exists to catch a reversed window
        # would have waved it through. Review finding H3.
        import pandas as _pd
        try:
            ts = [_pd.Timestamp(v) for v in vals]
        except (ValueError, TypeError):
            out.append(f"windows: not parseable as dates, got "
                       f"{dict(zip(order, vals))}")
        else:
            if not (ts[0] < ts[1] < ts[2]):
                out.append(f"windows: must be strictly increasing, got "
                           f"{dict(zip(order, vals))}")

    fc = data.get("forecast")
    if fc:
        horizon = fc.get("horizon_hours")
        issue = fc.get("issue_interval_hours", 6)
        if horizon and issue and issue > horizon:
            out.append(f"forecast: issue_interval_hours ({issue}) exceeds "
                       f"horizon_hours ({horizon}), so consecutive forecasts "
                       f"never overlap and no lead is ever verified twice")
        warm = fc.get("warmup_hours")
        if warm is not None and horizon and warm < horizon:
            out.append(f"forecast/warmup_hours: {warm} is less than one "
                       f"horizon ({horizon}). An origin needs enough history "
                       f"behind it to be the forecast it claims to be.")
        bands = fc.get("lead_bands") or []
        for lo, hi in bands:
            if hi <= lo:
                out.append(f"forecast/lead_bands: [{lo}, {hi}] is empty or "
                           f"reversed")
        if bands and horizon and max(h for _, h in bands) > horizon:
            out.append(f"forecast/lead_bands: a band reaches past the horizon "
                       f"({horizon}h), so it would be scored on leads that "
                       f"are never issued")
        for (a_lo, a_hi), (b_lo, b_hi) in zip(bands, bands[1:]):
            if b_lo < a_hi:
                out.append(f"forecast/lead_bands: [{a_lo}, {a_hi}] and "
                           f"[{b_lo}, {b_hi}] overlap, so some leads would be "
                           f"counted twice")

        band = fc.get("lead_band_hours", 12)
        if horizon and not bands and band > horizon:
            out.append(f"forecast/lead_band_hours: {band} exceeds the horizon "
                       f"({horizon}), so every lead falls in one band and the "
                       f"report says nothing about where skill decays")
        # A reference that does not resolve is the failure this whole file
        # exists to prevent, and it is cheap to catch here rather than at the
        # point a score is divided by it.
        fref = fc.get("reference", "")
        if fref:
            try:
                from . import registry as _reg
                _reg.resolve_metric(fref)
            except Exception as e:                       # noqa: BLE001
                out.append(f"forecast/reference: {e}")

        inputs = fc.get("inputs") or {}
        src = inputs.get("source", "target_history")
        cols = inputs.get("available_at_issue") or []
        if cols and src == "target_history":
            out.append("forecast/inputs: available_at_issue names columns but "
                       "source is 'target_history', so they would never be "
                       "used. Say where their future values come from.")
        if src != "target_history" and not cols:
            out.append(f"forecast/inputs: source is {src!r} but no column is "
                       f"declared available_at_issue, so there is nothing for "
                       f"it to supply.")
        # Not fatal, and not silent either.
        if src == "observations":
            out.append("forecast/inputs/source: 'observations' substitutes the "
                       "RECORDED future for a forecast of it. That measures an "
                       "upper bound, not the operational system, and every "
                       "number produced this way has to be reported as such. "
                       "Set strict=False if you mean it.")

    ev = data.get("evaluation", {})
    if ev.get("common_rows") is False:
        out.append("evaluation/common_rows: setting this false lets each "
                   "candidate drop only the rows it cannot use, so candidates "
                   "are ranked on different evidence. If you mean it, say so "
                   "in the project description; the loader will not infer it.")
    if data.get("reference", {}).get("gap_policy") == "overall_mean":
        out.append("reference/gap_policy: 'overall_mean' deletes the seasonal "
                   "cycle where coverage is thinnest and inflated MSE_ref "
                   "elevenfold on this record. It exists only to reproduce a "
                   "pre-correction result.")
    return out


def load(path: str | Path, strict: bool = True) -> Manifest:
    """Read, validate and freeze a manifest.

    ``strict=False`` downgrades the two advisory checks -- common_rows and
    gap_policy -- to warnings, because reproducing an older result is a real
    need. Everything else is always fatal.
    """
    import yaml

    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf8"))
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: not a mapping")

    errs = _schema_errors(data)
    sem = _semantic_errors(data)
    advisory = ("evaluation/common_rows", "reference/gap_policy",
                "forecast/inputs/source")
    if not strict:
        kept, warned = [], []
        for e in sem:
            (warned if e.startswith(advisory) else kept).append(e)
        for wmsg in warned:
            print(f"  WARNING {wmsg}")
        sem = kept
    errs += sem

    if errs:
        raise ManifestError(
            f"{path}: {len(errs)} problem(s)\n  - " + "\n  - ".join(errs))

    proj = data["project"]
    tgt = data["target"]
    dat = data["data"]
    vr = tgt.get("valid_range")

    axes = tuple(
        Axis(name=k, weight=v["weight"], label=v.get("label", k),
             description=v.get("description", ""))
        for k, v in data["axes"].items())

    metrics = tuple(
        MetricSpec(
            name=m["name"], axis=m["axis"], plugin=m["plugin"],
            params=m.get("params", {}), weight=m.get("weight", 1.0),
            higher_is_better=m.get("higher_is_better", True),
            native_unit_interval=m.get("native_unit_interval", True))
        for m in data["metrics"])

    excl = tuple(
        Exclusion(start=e["from"], end=e.get("to"), reason=e["reason"])
        for e in dat.get("exclusions", []))

    fcs = None
    if data.get("forecast"):
        f = data["forecast"]
        fi = f.get("inputs") or {}
        fcs = ForecastSpec(
            horizon_hours=int(f["horizon_hours"]),
            architectures=tuple(f["architectures"]),
            issue_interval_hours=int(f.get("issue_interval_hours", 6)),
            warmup_hours=f.get("warmup_hours"),
            train_window_hours=f.get("train_window_hours"),
            refit_every=int(f.get("refit_every", 1)),
            lead_band_hours=int(f.get("lead_band_hours", 12)),
            lead_bands=tuple(tuple(b) for b in f.get("lead_bands", ())),
            available_at_issue=tuple(fi.get("available_at_issue") or ()),
            input_source=fi.get("source", "target_history"),
            reference=f.get("reference", ""))

    w = data["windows"]
    return Manifest(
        name=proj["name"], title=proj.get("title", proj["name"]),
        target=tgt["column"], units=tgt.get("units", ""),
        timezone=tgt["timezone"],
        valid_range=(float(vr[0]), float(vr[1])) if vr else None,
        adapter=dat["adapter"], adapter_params=dat.get("params", {}),
        exclusions=excl,
        axes=axes,                                      # type: ignore[arg-type]
        metrics=metrics, models=tuple(data["models"]),
        windows=Windows(w["train_end"], w["select_end"], w["test_end"],
                        w.get("test_end_reason", "")),
        transformations=data.get("transformations", {}),
        evaluation=data.get("evaluation", {}),
        reference=data.get("reference", {}),
        forecast=fcs,
        raw=data)
