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
    if all(vals) and not (vals[0] < vals[1] < vals[2]):
        out.append(f"windows: must be strictly increasing, got "
                   f"{dict(zip(order, vals))}")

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
    advisory = ("evaluation/common_rows", "reference/gap_policy")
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
        raw=data)
