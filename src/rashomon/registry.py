"""Plugin resolution: a `builtin:` or `module:Object` name -> the thing itself.

The builtin table points at the implementations in this package, so a
manifest and a direct call run the SAME code. That is deliberate: resolving
a name must not quietly select a second implementation that drifts from the
first.

Third-party plugins resolve two ways:

    module:Object                     an import path, no packaging needed
    name declared in an entry point   group "rashomon.metrics" / ".models"
                                      / ".datasources"

The import-path form exists because requiring a user to package and install
something before they can try their own metric is a barrier out of proportion
to the task.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# Builtins
# --------------------------------------------------------------------------- #
#
# Each entry names an EXISTING implementation. The signature column says which
# protocol it satisfies, which is what decides whether a third party can
# realistically supply an alternative:
#
#   prediction   f(pred, obs, ref, **params)       anyone can write one
#   model        f(model, X, y, ref, **params)     needs the fitted object
#   features     f(feature_names, **params)        from the column list alone
#   assigned     constant per model family         a judgement, exported as such
#
# `features` was added because one entry was lying. `distinct_sensors` was
# declared "model", but it never sees a model -- it takes the column list and
# returns how many physical inputs those columns come from. Nothing could
# call it generically, so the CLI did not: it substituted its own column
# count instead, and every manifest that declared builtin:distinct_sensors
# got a number the plugin would not have produced. Review finding H2.
#
# A kind is a calling convention, and a calling convention nothing honours is
# a comment. Giving this one its own kind is what lets the runner find these
# metrics and call them -- including a third party's, which is the whole
# point of the registry.
#
_BUILTIN_METRICS: dict[str, dict[str, Any]] = {
    "skill_vs_reference": {
        "kind": "prediction", "impl": "rashomon.scoring:skill_vs_reference",
        "doc": "1 - stat/stat_ref, clipped at 0. `statistic` is mse or mae; "
               "`subset` selects rows first."},
    "shape_skill": {
        "kind": "prediction", "impl": "rashomon.scoring:shape_skill",
        "doc": "Peak timing and magnitude agreement over rolling windows."},
    "interval_calibration": {
        "kind": "model", "impl": "rashomon.scoring:interval_calibration",
        "doc": "Does the stated uncertainty match the actual errors? 1 at "
               "nominal coverage, falling as the band covers too little or "
               "too much. Probabilistic models only."},
    "crps_skill": {
        # `model`, not `prediction`: it reads the model's DISTRIBUTION, which
        # a point prediction cannot carry. Declared `prediction` since it was
        # written, and never called through the registry, so nothing noticed.
        "kind": "model", "impl": "rashomon.scoring:crps_skill",
        "doc": "CRPS against the reference; probabilistic models only."},
    "drift_robustness": {
        # `refit`, because it is the only metric that needs the FACTORY
        # rather than a fitted model: it fits once at the start of the
        # evaluation period and scores forward from there.
        "kind": "refit", "impl": "rashomon.scoring:drift_robustness",
        "doc": "Last month's skill over the first month's, one fit."},
    "input_loss_robustness": {
        "kind": "model", "impl": "rashomon.scoring:input_loss_robustness",
        "doc": "Worst-case skill with one input withheld; marginalised where "
               "the model admits it, mean-substituted otherwise."},
    "distinct_sensors": {
        "kind": "features", "impl": "rashomon.complexity:distinct_sensors",
        "doc": "Count of physical sensors. Lower is better, and POOL-RELATIVE "
               "-- the only metric normalised against the candidate pool."},
    "attribution_concentration": {
        # `attribution`, because its third argument is a BACKGROUND SAMPLE
        # and not the observations. Called with `y` where it wants training
        # rows, it would have produced a number rather than an error.
        "kind": "attribution", "impl": "rashomon.scoring:feature_attribution",
        "doc": "Share of attribution carried by few inputs; exact for linear."},
    "assigned": {
        "kind": "assigned", "impl": None,
        "doc": "Supplied per model card rather than measured. Exported with "
               "assigned_per_family set, so it is never mistaken for a "
               "measurement."},
    "persistence": {
        "kind": "reference", "impl": "rashomon.scoring:persistence_baseline",
        "doc": "Last value observed before the row; the value at the ORIGIN "
               "where the frame has one. The honest floor for a forecast."},
    "hour_of_year_climatology": {
        "kind": "reference", "impl": "rashomon.scoring:climatology_baseline",
        "doc": "Hour-of-year mean from the training partition, interpolated "
               "across gaps."},
}

_BUILTIN_MODELS: dict[str, dict[str, Any]] = {
    "linear_family": {"names": ["GLM", "Ridge", "Lasso", "ElasticNet",
                                "Huber", "PCR"]},
    "kernel_family": {"names": ["GPR-linear", "SVR-linear"]},
    "tree_family": {"names": ["RandomForest", "ExtraTrees",
                              "HistGradientBoosting"]},
    "neural_family": {"names": ["MLP"]},
}


#: The calling conventions a metric plugin may declare. ONE definition,
#: because there were three: this check, `tests/test_manifests.py` and
#: `framework/verify_examples.py` each carried their own copy of the tuple,
#: so adding `features` broke the two that were not looked at. A list of
#: valid values kept in three places is a list of valid values in none.
METRIC_KINDS = ("prediction", "model", "refit", "attribution", "features",
                "assigned", "reference")

#: Keys inside a metric's `params:` that are FRAMEWORK metadata rather than
#: plugin keyword arguments. `requires` selects the output type the metric
#: applies to and `description` is prose for the page; both are read by
#: `taxonomy.metrics_from_manifest`. Everything else in `params` is passed to
#: the plugin, so these two have to be named somewhere rather than inferred.
RESERVED_PARAM_KEYS = ("requires", "description")


def metric_kwargs(params: dict | None) -> dict:
    """The part of a metric's `params:` that is passed to the plugin."""
    return {k: v for k, v in (params or {}).items()
            if k not in RESERVED_PARAM_KEYS}


def metric_param_errors(name: str, plugin: str, params: dict | None) -> list:
    """Declared params the resolved plugin cannot accept.

    Checked rather than trusted, because every param in every shipped
    manifest was wrong and nothing said so: `shape_skill` was asked for
    `window_hours` against a signature spelling it `window`, and
    `skill_vs_reference` was handed `statistic` and `subset` by a function
    that took neither. The manifests read as configuration and were closer
    to comments. Review finding H3.

    Returns a list of messages, empty when the call would work. A metric
    whose plugin cannot be resolved is somebody else's error and is not
    reported twice here.
    """
    import inspect

    kwargs = metric_kwargs(params)
    if not kwargs:
        return []
    try:
        d = resolve_metric(plugin)
    except PluginError:
        return []
    fn = d.get("callable")
    if fn is None:                      # `assigned` supplies no callable
        return [f"metrics/{name}: {plugin} is supplied per model card and "
                f"takes no parameters, but {sorted(kwargs)} were declared"]
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):     # a builtin with no introspectable sig
        return []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD
           for p in sig.parameters.values()):
        return []
    accepted = {p.name for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY)}
    out = []
    for key in sorted(kwargs):
        if key in accepted:
            continue
        near = [a for a in sorted(accepted)
                if a.startswith(key[:4]) or key.startswith(a[:4])]
        hint = f"; did you mean {near[0]!r}?" if near else (
            f"; it accepts {sorted(accepted)}" if accepted else
            "; it accepts no parameters")
        out.append(f"metrics/{name}: {plugin} has no parameter {key!r}{hint}")
    return out


class PluginError(LookupError):
    """A plugin name that cannot be resolved, with the alternatives listed."""


def _import_path(spec: str) -> Any:
    mod, _, obj = spec.partition(":")
    if not obj:
        raise PluginError(f"{spec!r}: expected 'module:Object'")
    try:
        return getattr(importlib.import_module(mod), obj)
    except ModuleNotFoundError as e:
        raise PluginError(f"{spec!r}: no module {e.name!r}") from None
    except AttributeError:
        raise PluginError(f"{spec!r}: {mod!r} has no {obj!r}") from None


def _entry_point(group: str, name: str) -> Any | None:
    try:
        from importlib.metadata import entry_points
        for ep in entry_points(group=group):
            if ep.name == name:
                return ep.load()
    except Exception:
        pass
    return None


def resolve_metric(plugin: str) -> dict:
    """A metric plugin name -> its descriptor.

    Returns the descriptor rather than the callable so the caller can see the
    KIND before deciding how to invoke it. A model-introspection metric and a
    prediction metric are not interchangeable, and discovering that at call
    time is too late.
    """
    if plugin.startswith("builtin:"):
        key = plugin.split(":", 1)[1]
        if key not in _BUILTIN_METRICS:
            raise PluginError(
                f"{plugin!r}: unknown builtin metric. Available: "
                + ", ".join(sorted(_BUILTIN_METRICS)))
        d = dict(_BUILTIN_METRICS[key])
        d["callable"] = _import_path(d["impl"]) if d["impl"] else None
        return d

    obj = _entry_point("rashomon.metrics", plugin) or _import_path(plugin)
    kind = getattr(obj, "kind", None)
    # "reference" belongs here. The builtin table already contains
    # reference-kind entries (hour_of_year_climatology, persistence), so
    # this list rejected for third parties exactly what it shipped itself --
    # a project could use the built-in climatology but not its own
    # baseline, which is the opposite of the intended asymmetry.
    if kind not in METRIC_KINDS:
        raise PluginError(
            f"{plugin!r}: a metric plugin must declare kind as one of "
            + ", ".join(repr(k) for k in METRIC_KINDS)
            + f"; got {kind!r}. The kind decides how it is called and "
            f"cannot be guessed.")
    return {"kind": kind, "impl": plugin, "callable": obj,
            "doc": (getattr(obj, "__doc__", "") or "").strip().split("\n")[0]}


def resolve_models(spec: str) -> list[str]:
    """A model provider name -> the card names it contributes."""
    if spec.startswith("builtin:"):
        key = spec.split(":", 1)[1]
        if key not in _BUILTIN_MODELS:
            raise PluginError(
                f"{spec!r}: unknown builtin model family. Available: "
                + ", ".join(sorted(_BUILTIN_MODELS)))
        return list(_BUILTIN_MODELS[key]["names"])

    provider = _entry_point("rashomon.models", spec) or _import_path(spec)
    cards = provider().cards() if isinstance(provider, type) else provider.cards()
    return [c.name for c in cards]


def resolve_datasource(spec: str, params: dict | None = None) -> Any:
    """A DataSource name -> an instance."""
    cls = _entry_point("rashomon.datasources", spec) or _import_path(spec)
    return cls(**(params or {}))


def describe_builtins() -> str:
    """What a user can reach without writing any code."""
    lines = ["metrics:"]
    for k, v in sorted(_BUILTIN_METRICS.items()):
        lines.append(f"  builtin:{k:<28} [{v['kind']:<10}] {v['doc'][:58]}")
    lines.append("models:")
    for k, v in sorted(_BUILTIN_MODELS.items()):
        lines.append(f"  builtin:{k:<28} {', '.join(v['names'])}")
    return "\n".join(lines)


def resolve_architecture(spec: str):
    """A forecast architecture plugin name -> the callable that builds one.

    An architecture plugin is a callable taking a MODEL FACTORY and returning
    something with `fit`, `predict` and `n_models`. The factory is passed in
    rather than a fitted model because the architecture decides how many
    models exist: a recursive strategy wraps one, a per-lead-band strategy
    fits several, and that count is the operational-complexity number the
    maintainability axis reads.

    Deliberately NO builtin table. The architectures this project ships are
    coupled to its own configuration and live in the example package, and a
    builtin table in the core naming an example module is exactly the
    layering the split removed. Manifests name them by import path, which is
    the same route any third party would use -- so the shipped ones are not
    privileged over anyone else's.
    """
    obj = _entry_point("rashomon.architectures", spec) or _import_path(spec)
    if not callable(obj):
        raise PluginError(
            f"{spec!r}: a forecast architecture must be callable, taking a "
            f"model factory and returning an architecture; got {type(obj).__name__}")
    return obj
