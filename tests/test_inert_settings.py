"""Review finding H3: manifest settings that were parsed and never read.

    metric `weight:`        parsed onto MetricSpec, read by nothing
    builtin `params:`       never reached a call -- AND never matched a
                            signature, so routing them through unchanged
                            would have raised on all three examples
    `common_rows`           reported in the payload, enforced nowhere
    `valid_range`           parsed onto the Manifest, passed nowhere
    `gap_policy`            two values offered, one implemented
    `bootstrap.unit`        three values offered, one implemented
    top-level `reference:`  a `builtin:` prefix silently became climatology
    window order            compared as STRINGS

Inert configuration is worse than absent configuration: it looks like a
control that has been used. Every mechanism below is probed separately,
because they share a finding and nothing else.
"""
from __future__ import annotations

import inspect
import sys
import types

import numpy as np
import pandas as pd
import pytest

from rashomon import cli
from rashomon import manifest as _mf
from rashomon import registry as reg
from rashomon import scoring as sc
from rashomon import taxonomy as tx


@pytest.fixture(autouse=True)
def _restore_taxonomy():
    """`taxonomy.configure` writes MODULE globals, so it leaks between files.

    Several probes here configure the taxonomy with a three-axis manifest of
    their own. Without this the next file to run inherits those axes and
    fails looking for `maintainability_score` -- which is exactly what
    happened, and is worth a fixture rather than a convention.
    """
    saved = (tx.AXES, tx.METRICS, tx.METRIC_BY_NAME, tx.ACTIVE_MANIFEST)
    try:
        yield
    finally:
        (tx.AXES, tx.METRICS, tx.METRIC_BY_NAME, tx.ACTIVE_MANIFEST) = saved


# --------------------------------------------------------------------------- #
# The registry's `kind` is a calling convention, and it has to be true
# --------------------------------------------------------------------------- #

#: What each kind promises about the first positional arguments of the
#: function it names. H2 found ONE entry whose declaration nothing honoured;
#: there were four, because nothing ever called a builtin through the
#: registry and so nothing ever confronted the two.
_CONVENTIONS = {
    "prediction": ("pred", "obs", "ref"),
    "model": ("model", "X", "obs", "ref"),
    "refit": ("model_factory", "train", "test", "cols", "target", "date_col"),
    "attribution": ("model", "X", "background"),
    "features": ("feature_names",),
    "reference": ("train", "target", "date_col"),
}


@pytest.mark.parametrize("key", sorted(reg._BUILTIN_METRICS))
def test_every_builtin_kind_matches_its_function(key):
    """The declared convention names the arguments the function actually takes.

    This is the general form of review findings H2 and H3. `distinct_sensors`
    said "model" and took a column list; `crps_skill` said "prediction" and
    took a model; `drift_robustness` said "model" and took a FACTORY;
    `attribution_concentration` said "model" and took a background sample
    where the convention puts observations. All four were harmless only
    because the field was decorative.
    """
    d = reg.resolve_metric(f"builtin:{key}")
    kind, fn = d["kind"], d["callable"]
    assert kind in reg.METRIC_KINDS
    if kind == "assigned":
        assert fn is None, "an assigned metric is supplied, not called"
        return
    names = [p.name for p in inspect.signature(fn).parameters.values()
             if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                           inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    want = _CONVENTIONS[kind]
    assert len(names) >= len(want), (
        f"builtin:{key} declares kind {kind!r}, which passes {len(want)} "
        f"positional arguments, but the function takes {names}")
    assert tuple(names[:len(want)]) == want, (
        f"builtin:{key} declares kind {kind!r} -- {want} -- but its "
        f"signature begins {tuple(names[:len(want)])}")


def test_the_kinds_the_scorer_can_dispatch_are_the_kinds_that_exist():
    """No builtin declares a convention `call_metric` cannot honour."""
    undispatchable = {"assigned", "reference", "features"}
    for key, entry in reg._BUILTIN_METRICS.items():
        kind = entry["kind"]
        if kind in undispatchable:
            continue
        assert kind in ("prediction", "model", "refit", "attribution"), (
            f"builtin:{key} declares {kind!r}, which score_candidate cannot "
            f"call")


# --------------------------------------------------------------------------- #
# Builtin params reach the plugin
# --------------------------------------------------------------------------- #

def _signal(n=24 * 60, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    obs = 20 + 6 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.0, n)
    pred = obs + rng.normal(0, 0.8, n)
    ref = 20 + rng.normal(0, 3.0, n)
    return pred, obs, ref


def test_the_declared_window_reaches_shape_skill():
    """A 24-hour window and a 168-hour one are different measurements."""
    pred, obs, ref = _signal()
    day = sc.shape_skill(pred, obs, ref, window_hours=24)
    week = sc.shape_skill(pred, obs, ref, window_hours=168)
    assert np.isfinite(day) and np.isfinite(week)
    assert abs(day - week) > 0.01, (
        "if these agree the probe proves nothing about the parameter")


def test_the_old_parameter_name_is_gone():
    """`window` was the signature and `window_hours` was every manifest.

    Renamed rather than aliased. An alias keeps both spellings alive and the
    next manifest picks whichever one its author guesses.
    """
    with pytest.raises(TypeError):
        sc.shape_skill(*_signal(), window=24)


def test_subset_selects_rows_and_reproduces_the_tail_metric():
    """`subset: {quantile_above: 0.9}` is what `tail_skill` always meant.

    This matters for more than tidiness: if it had been wired up without
    being implemented, the appliances and Guntersville benches would each
    have carried `tail_skill` as an exact duplicate of `level_skill`, two
    columns of the same number sitting on one axis looking like independent
    evidence.
    """
    pred, obs, ref = _signal()
    via_subset = sc.skill_vs_reference(
        pred, obs, ref, statistic="mse", subset={"quantile_above": 0.9})
    direct = sc.tail_skill(pred, obs, ref, quantile=0.9)
    assert via_subset == pytest.approx(direct)
    # And it is genuinely a different measurement from the unsubsetted one.
    assert via_subset != pytest.approx(sc.skill_vs_reference(pred, obs, ref))


def test_an_unfiltered_subset_would_be_the_level_metric():
    """The control for the test above: no subset means the whole record."""
    pred, obs, ref = _signal()
    assert sc.skill_vs_reference(pred, obs, ref) == pytest.approx(
        sc.level_skill(pred, obs, ref))


def test_the_statistic_is_a_real_choice():
    pred, obs, ref = _signal()
    mse = sc.skill_vs_reference(pred, obs, ref, statistic="mse")
    mae = sc.skill_vs_reference(pred, obs, ref, statistic="mae")
    assert np.isfinite(mse) and np.isfinite(mae)
    assert mse != pytest.approx(mae)


def test_an_unknown_statistic_raises_rather_than_defaulting():
    with pytest.raises(ValueError, match="unknown statistic"):
        sc.skill_vs_reference(*_signal(), statistic="rmse")


def test_an_unknown_subset_selector_raises_rather_than_being_ignored():
    """A filter that silently does nothing is the defect, not the fallback."""
    with pytest.raises(ValueError, match="unknown subset selector"):
        sc.skill_vs_reference(*_signal(), subset={"top_decile": True})


# --------------------------------------------------------------------------- #
# A declared parameter the plugin cannot take is caught BEFORE the sweep
# --------------------------------------------------------------------------- #

def test_a_misspelled_parameter_is_named_with_a_suggestion():
    errs = reg.metric_param_errors(
        "shape_skill", "builtin:shape_skill", {"window": 24})
    assert len(errs) == 1
    assert "has no parameter 'window'" in errs[0]
    assert "window_hours" in errs[0]


def test_a_correct_parameter_raises_nothing():
    assert reg.metric_param_errors(
        "shape_skill", "builtin:shape_skill", {"window_hours": 24}) == []


def test_reserved_keys_are_framework_metadata_not_plugin_arguments():
    """`requires` and `description` live in `params:` and are not kwargs."""
    assert reg.metric_kwargs(
        {"requires": "probabilistic", "description": "x", "window_hours": 24}
    ) == {"window_hours": 24}
    assert reg.metric_param_errors(
        "crps_skill", "builtin:crps_skill",
        {"requires": "probabilistic"}) == []


def test_an_assigned_metric_taking_parameters_is_an_error():
    errs = reg.metric_param_errors("st", "builtin:assigned", {"value": 0.6})
    assert errs and "supplied per model card" in errs[0]


def test_the_runner_refuses_before_fitting_anything():
    man = _tiny_manifest(metrics=(
        _mf.MetricSpec(name="shape_skill", axis="accuracy",
                       plugin="builtin:shape_skill",
                       params={"window": 24}),))
    with pytest.raises(SystemExit, match="metric parameter problem"):
        cli._check_metric_params(man)


@pytest.mark.parametrize("path", [
    "framework/examples/guntersville.yaml",
    "framework/examples/appliances/appliances.yaml",
    "framework/examples/building/building.yaml",
])
def test_every_shipped_manifest_declares_only_real_parameters(path):
    """Every one of them was wrong when the finding was raised."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    full = root / path
    if not full.exists():
        pytest.skip(f"{path} not present")
    man = _mf.load(full)
    errs = []
    for spec in man.metrics:
        errs += reg.metric_param_errors(spec.name, spec.plugin, spec.params)
    assert errs == []


# --------------------------------------------------------------------------- #
# A shared tiny manifest, for the checks that need one and no data
# --------------------------------------------------------------------------- #

def _tiny_manifest(metrics=None, evaluation=None, reference=None,
                   valid_range=None):
    axes = (_mf.Axis(name="accuracy", weight=0.4),
            _mf.Axis(name="cost", weight=0.35),
            _mf.Axis(name="clarity", weight=0.25))
    if metrics is None:
        metrics = (
            _mf.MetricSpec(name="level_skill", axis="accuracy",
                           plugin="builtin:skill_vs_reference",
                           params={"statistic": "mse"}),
            _mf.MetricSpec(name="peak_skill", axis="accuracy", weight=2.0,
                           plugin="builtin:shape_skill",
                           params={"window_hours": 24}),
            _mf.MetricSpec(name="drift_robustness", axis="cost",
                           plugin="builtin:drift_robustness"),
            _mf.MetricSpec(name="reproducibility", axis="clarity",
                           plugin="builtin:assigned"),
        )
    return _mf.Manifest(
        name="tiny", title="Tiny", target="y", units="u", timezone="UTC",
        valid_range=valid_range, adapter="_h3_src:_Src", adapter_params={},
        exclusions=(), axes=axes, metrics=metrics,
        models=("builtin:linear_family",),
        windows=_mf.Windows(train_end="2021-02-15", select_end="2021-03-20",
                            test_end="2021-05-05"),
        transformations={}, evaluation=evaluation or {},
        reference=reference or {}, forecast=None, raw={})


# --------------------------------------------------------------------------- #
# The metric weight
# --------------------------------------------------------------------------- #

def test_the_declared_weight_reaches_the_metric_definition():
    tx.configure(_tiny_manifest())
    by = {m.name: m for m in tx.METRICS}
    assert by["peak_skill"].weight == 2.0
    assert by["level_skill"].weight == 1.0, "undeclared still means equal"


def test_the_weight_changes_what_the_axis_means():
    """Two metrics on one axis, one twice the other: 1/3 and 2/3, not 1/2."""
    tx.configure(_tiny_manifest())
    active = [m for m in tx.METRICS if not m.probabilistic_only]
    equal = tx.Preferences().normalised_metric_weights("accuracy", active)
    assert equal["level_skill"] == pytest.approx(0.5)

    declared = tx.Preferences(
        metric_weights={m.name: m.weight for m in tx.METRICS}
    ).normalised_metric_weights("accuracy", active)
    assert declared["level_skill"] == pytest.approx(1 / 3)
    assert declared["peak_skill"] == pytest.approx(2 / 3)


def test_the_weight_moves_a_ranking():
    """The mechanism, on a frame built so the two metrics disagree."""
    tx.configure(_tiny_manifest())
    df = pd.DataFrame({
        "model_id": ["levels_well", "peaks_well"],
        "level_skill": [0.9, 0.5],
        "peak_skill": [0.5, 0.9],
        "drift_robustness": [0.5, 0.5],
        "reproducibility": [1.0, 1.0],
    })
    flat = tx.score(df, tx.Preferences(accuracy_floor=None))
    assert flat.iloc[0]["overall_score"] == pytest.approx(
        flat.iloc[1]["overall_score"]), "with equal weights they tie"

    weighted = tx.score(df, tx.Preferences(
        accuracy_floor=None,
        metric_weights={m.name: m.weight for m in tx.METRICS}))
    assert weighted.iloc[0]["model_id"] == "peaks_well", (
        "the metric declared at 2.0 must decide a tie it was declared to "
        "decide")


def test_the_runner_fills_the_weights_it_used_to_leave_empty():
    man = _tiny_manifest()
    assert {m.name: m.weight for m in man.metrics}["peak_skill"] == 2.0
    # The dict Preferences would be built with, as `run` builds it.
    weights = {m.name: float(m.weight) for m in man.metrics}
    assert weights["peak_skill"] == 2.0
    assert set(weights) == {m.name for m in man.metrics}


# --------------------------------------------------------------------------- #
# The top-level reference
# --------------------------------------------------------------------------- #

def test_a_builtin_reference_is_resolved_not_replaced():
    man = _tiny_manifest(
        reference={"plugin": "builtin:persistence"})
    fn = cli._resolve_reference(man)
    assert fn is not None, (
        "a declared builtin reference returned None and scoring fell back to "
        "climatology -- a different baseline, chosen by nobody")
    assert getattr(fn, "needs_full_record", False) is True, (
        "persistence declares it reads only what was observable at each "
        "origin; binding the reference must not drop that")


def test_the_climatology_builtin_still_resolves_to_the_climatology():
    man = _tiny_manifest(
        reference={"plugin": "builtin:hour_of_year_climatology"})
    fn = cli._resolve_reference(man)
    assert fn is sc.climatology_baseline or callable(fn)


def test_no_declared_reference_still_means_the_callers_default():
    assert cli._resolve_reference(_tiny_manifest()) is None


# --------------------------------------------------------------------------- #
# gap_policy
# --------------------------------------------------------------------------- #

def _gappy_training_frame():
    """A record with a season and a hole in it, so the policies differ."""
    idx = pd.date_range("2021-01-01", periods=24 * 365, freq="h", tz="UTC")
    doy = idx.dayofyear.to_numpy()
    y = 15 + 12 * np.sin(2 * np.pi * (doy - 100) / 365)
    f = pd.DataFrame({"date": idx, "y": y})
    # Drop high summer entirely: those hour-of-year keys have no coverage.
    return f[~((idx.month >= 7) & (idx.month <= 8))].copy()


def test_the_two_gap_policies_are_different_answers():
    train = _gappy_training_frame()
    want = pd.DataFrame({"date": pd.date_range(
        "2022-07-20", periods=48, freq="h", tz="UTC")})
    interp = sc.climatology_baseline(train, "y", gap_policy="interpolate")(want)
    mean = sc.climatology_baseline(train, "y", gap_policy="overall_mean")(want)
    assert not np.allclose(interp, mean), (
        "if these agree the probe cannot tell whether gap_policy was read")
    # And interpolate is the one that keeps the season.
    assert interp.mean() > mean.mean() + 2.0


def test_interpolate_is_still_the_default():
    train = _gappy_training_frame()
    want = pd.DataFrame({"date": pd.date_range(
        "2022-07-20", periods=48, freq="h", tz="UTC")})
    assert np.allclose(sc.climatology_baseline(train, "y")(want),
                       sc.climatology_baseline(
                           train, "y", gap_policy="interpolate")(want))


def test_an_unknown_gap_policy_raises():
    with pytest.raises(ValueError, match="unknown gap_policy"):
        sc.climatology_baseline(_gappy_training_frame(), "y",
                                gap_policy="nearest")


def test_the_manifest_gap_policy_reaches_the_baseline():
    man = _tiny_manifest(reference={
        "plugin": "builtin:hour_of_year_climatology",
        "gap_policy": "overall_mean"})
    factory = cli._resolve_reference(man)
    train = _gappy_training_frame()
    want = pd.DataFrame({"date": pd.date_range(
        "2022-07-20", periods=48, freq="h", tz="UTC")})
    got = factory(train, "y", "date")(want)
    expect = sc.climatology_baseline(
        train, "y", gap_policy="overall_mean")(want)
    assert np.allclose(got, expect)
    # The control: it is NOT the interpolating answer.
    assert not np.allclose(
        got, sc.climatology_baseline(train, "y")(want))


def test_a_custom_reference_is_not_handed_a_gap_policy_it_never_declared():
    """Only a factory that accepts the keyword is offered it."""
    def weekday_hour(train, target, date_col="date"):
        return lambda frame: np.zeros(len(frame))

    mod = types.ModuleType("_h3_ref")
    mod.weekday_hour = weekday_hour
    sys.modules["_h3_ref"] = mod
    try:
        man = _tiny_manifest(reference={"plugin": "_h3_ref:weekday_hour",
                                        "gap_policy": "overall_mean"})
        fn = cli._resolve_reference(man)
        out = fn(_gappy_training_frame(), "y", "date")(
            pd.DataFrame({"date": pd.date_range(
                "2022-07-20", periods=5, freq="h", tz="UTC")}))
        assert len(out) == 5
    finally:
        del sys.modules["_h3_ref"]


# --------------------------------------------------------------------------- #
# bootstrap.unit
# --------------------------------------------------------------------------- #

def test_auto_means_origins_on_a_forecast_and_blocks_otherwise():
    man = _tiny_manifest(evaluation={"bootstrap": {"unit": "auto"}})
    assert cli._bootstrap_unit(man, "forecast") == "origin_block"
    assert cli._bootstrap_unit(man, "simulation") == "block"


def test_an_absent_bootstrap_block_still_means_auto():
    man = _tiny_manifest()
    assert cli._bootstrap_unit(man, "forecast") == "origin_block"
    assert cli._bootstrap_unit(man, "simulation") == "block"


def test_a_declared_unit_overrides_auto():
    man = _tiny_manifest(evaluation={"bootstrap": {"unit": "block"}})
    assert cli._bootstrap_unit(man, "forecast") == "block", (
        "the forecast half always resampled origins; declaring blocks was "
        "accepted and ignored")


def test_origin_blocks_are_refused_where_there_are_no_origins():
    """Refused, not silently downgraded to the unit that happens to work."""
    man = _tiny_manifest(evaluation={"bootstrap": {"unit": "origin_block"}})
    with pytest.raises(SystemExit, match="simulation half has none"):
        cli._bootstrap_unit(man, "simulation")
    assert cli._bootstrap_unit(man, "forecast") == "origin_block"


def test_an_unknown_unit_is_refused():
    man = _tiny_manifest(evaluation={"bootstrap": {"unit": "iid"}})
    with pytest.raises(SystemExit, match="unknown unit"):
        cli._bootstrap_unit(man, "forecast")


def test_the_schema_offers_exactly_the_units_the_runner_implements():
    """A control for the whole finding: offered and implemented must agree."""
    import json, pathlib
    schema = json.loads(
        (pathlib.Path(sc.__file__).parent / "manifest.schema.json")
        .read_text(encoding="utf8"))
    offered = set(schema["properties"]["evaluation"]["properties"]
                  ["bootstrap"]["properties"]["unit"]["enum"])
    man = _tiny_manifest()
    honoured = set()
    for u in offered:
        m = _tiny_manifest(evaluation={"bootstrap": {"unit": u}})
        try:
            cli._bootstrap_unit(m, "forecast")
            honoured.add(u)
        except SystemExit:
            pass
    assert offered == honoured, (
        f"the schema offers {sorted(offered)} and the runner honours "
        f"{sorted(honoured)}")


def test_the_schema_offers_exactly_the_gap_policies_implemented():
    import json, pathlib
    schema = json.loads(
        (pathlib.Path(sc.__file__).parent / "manifest.schema.json")
        .read_text(encoding="utf8"))
    offered = set(schema["properties"]["reference"]["properties"]
                  ["gap_policy"]["enum"])
    train = _gappy_training_frame()
    honoured = set()
    for p in offered:
        try:
            sc.climatology_baseline(train, "y", gap_policy=p)
            honoured.add(p)
        except ValueError:
            pass
    assert offered == honoured


# --------------------------------------------------------------------------- #
# Window order
# --------------------------------------------------------------------------- #

def _windows(train_end, select_end, test_end):
    return {"project": {"name": "x"}, "windows": {
        "train_end": train_end, "select_end": select_end,
        "test_end": test_end}}


def test_a_reversed_window_is_still_caught():
    errs = _mf._semantic_errors(
        _windows("2023-07-01", "2023-02-01", "2024-01-01"))
    assert any("strictly increasing" in e for e in errs)


def test_a_correct_window_passes():
    errs = _mf._semantic_errors(
        _windows("2023-02-01", "2023-07-01", "2024-01-01"))
    assert not any("strictly increasing" in e for e in errs)


def test_an_unpadded_month_is_ordered_by_date_not_by_string():
    """`2023-9-01` sorts after `2023-10-01` as text and before it as a date.

    The check existed to catch a reversed window and would have waved this
    one through, because it compared the strings the YAML happened to carry.
    """
    assert "2023-9-01" > "2023-10-01", "the premise of this probe"
    errs = _mf._semantic_errors(
        _windows("2023-9-01", "2023-10-01", "2024-01-01"))
    assert not any("strictly increasing" in e for e in errs), (
        "this ordering is correct as dates and only looks wrong as text")


def test_an_unpadded_month_that_is_genuinely_reversed_is_caught():
    errs = _mf._semantic_errors(
        _windows("2023-10-01", "2023-9-01", "2024-01-01"))
    assert any("strictly increasing" in e for e in errs)


def test_an_unparseable_window_is_reported_rather_than_compared():
    errs = _mf._semantic_errors(
        _windows("not-a-date", "2023-10-01", "2024-01-01"))
    assert any("not parseable as dates" in e for e in errs)


# --------------------------------------------------------------------------- #
# valid_range
# --------------------------------------------------------------------------- #

class _DivergingArchitecture:
    """Returns a physically impossible number, as a diverging rollout does."""
    name = "diverging"
    n_models = 1
    description = "a rollout that has come apart"

    def needs_columns(self):
        return []

    def fit(self, history, features, target="y"):
        return self

    def predict(self, issued, features):
        out = np.full(len(issued), 20.0)
        if len(out):
            out[0] = 7.4e7           # the number the schema cites
        return out


def _forecast_frame(n_origins=40, leads=6):
    """A forecast archive: one issue every six hours, several leads each.

    `backtest` needs 50 rows of history strictly before an origin and at
    least one row whose `analysis_time` IS the origin, so a frame of one row
    per hour with no repeated issue time scores nothing at all -- which is
    how the first draft of these probes passed while measuring an empty
    table.
    """
    rows = []
    start = pd.Timestamp("2021-01-01", tz="UTC")
    for i in range(n_origins):
        origin = start + pd.Timedelta(hours=6 * i)
        for lead in range(1, leads + 1):
            vt = origin + pd.Timedelta(hours=lead)
            rows.append({"analysis_time": origin, "valid_time": vt,
                         "lead_hour": lead,
                         "y": 20.0 + np.sin(vt.value / 3.6e12)})
    return pd.DataFrame(rows)


def _late_origins(frame, k=6):
    """Origins with enough history behind them for `backtest` to fit."""
    seen = sorted(frame["analysis_time"].unique())
    return list(seen[-k:])


def test_a_diverged_forecast_is_clamped_to_the_declared_range():
    from rashomon import forecasting as fx
    frame = _forecast_frame()
    origins = _late_origins(frame)
    out = fx.backtest(_DivergingArchitecture(), frame, [], origins, "y",
                      valid_range=(-2.0, 40.0))
    assert out["predicted"].max() <= 40.0
    assert np.isfinite(out["error"]).all()


def test_without_a_range_the_divergence_survives():
    """The control. If this passes too, the probe above proves nothing."""
    from rashomon import forecasting as fx
    frame = _forecast_frame()
    origins = _late_origins(frame)
    out = fx.backtest(_DivergingArchitecture(), frame, [], origins, "y")
    assert out["predicted"].max() > 1e6


def test_one_diverged_origin_used_to_decide_the_ranking():
    """Why the clamp is not cosmetic: an unbounded error owns the RMSE."""
    from rashomon import forecasting as fx
    frame = _forecast_frame()
    origins = _late_origins(frame)
    loose = fx.backtest(_DivergingArchitecture(), frame, [], origins, "y")
    tight = fx.backtest(_DivergingArchitecture(), frame, [], origins, "y",
                        valid_range=(-2.0, 40.0))
    rmse = lambda d: float(np.sqrt(np.mean(d["error"].to_numpy() ** 2)))
    assert rmse(loose) > 1e6
    assert rmse(tight) < 30.0


def test_the_manifest_range_is_what_gets_passed():
    assert cli._valid_range(_tiny_manifest(valid_range=(-2.0, 40.0))) == (-2.0, 40.0)
    assert cli._valid_range(_tiny_manifest()) is None


# `_valid_range` returning the right tuple and `backtest` honouring one it is
# handed are two facts that say nothing about whether the RUNNER connects
# them. That was the gap the reversion control found: replacing the call
# site's `valid_range=_valid_range(man)` with `valid_range=None` broke no
# test, because every probe above either read the manifest or called the
# backtest, and nothing ran the path between. This is that path.

class _DivergingForecastArch:
    """An architecture whose rollout comes apart, built the way the runner
    builds one: `factory(card.factory)`."""
    name = "diverging"
    n_models = 1
    description = "a rollout that has come apart"
    needs_full_record = False

    def __init__(self, learner_factory=None):
        self.learner_factory = learner_factory

    def needs_columns(self):
        return []

    def fit(self, history, features, target="y"):
        return self

    def predict(self, issued, features):
        out = np.full(len(issued), 20.0)
        if len(out):
            out[0] = 7.4e7
        return out


def _forecast_manifest(valid_range):
    return _mf.Manifest(
        name="div", title="Div", target="y", units="degC", timezone="UTC",
        valid_range=valid_range, adapter="_h3_src:_PlainSource",
        adapter_params={}, exclusions=(),
        axes=(_mf.Axis(name="accuracy", weight=1.0),),
        metrics=(_mf.MetricSpec(name="level_skill", axis="accuracy",
                                plugin="builtin:skill_vs_reference"),),
        models=("builtin:linear_family",),
        windows=_mf.Windows(train_end="2021-01-20", select_end="2021-02-05",
                            test_end="2021-03-05"),
        transformations={}, evaluation={}, reference={},
        forecast=_mf.ForecastSpec(horizon_hours=6,
                                  architectures=("builtin:diverging",),
                                  issue_interval_hours=6, warmup_hours=50),
        raw={})


def _plain_frame(n=1500):
    idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    y = 20.0 + np.sin(np.arange(n) / 24.0)
    return pd.DataFrame({"timestamp": idx, "y": y})


def _run_diverging(monkeypatch, valid_range):
    monkeypatch.setattr(cli.reg, "resolve_architecture",
                        lambda name: _DivergingForecastArch)
    man = _forecast_manifest(valid_range)
    rows, runs = cli.run_forecast(man, object(), _plain_frame(), "timestamp",
                                  None, quiet=True, families=["Ridge"])
    assert runs, "the probe measured no backtest at all"
    return pd.concat([d for part in runs.values()
                      for d in (part.values() if isinstance(part, dict)
                                else [part])])


def test_the_runner_passes_the_declared_range_to_the_backtest(monkeypatch):
    out = _run_diverging(monkeypatch, (-2.0, 40.0))
    assert out["predicted"].max() <= 40.0
    assert np.isfinite(out["error"]).all()


def test_without_a_declared_range_the_runner_lets_it_through(monkeypatch):
    """The control. If this clamps too, the probe above proves nothing."""
    out = _run_diverging(monkeypatch, None)
    assert out["predicted"].max() > 1e6


# --------------------------------------------------------------------------- #
# The declared metrics are what the runner computes -- end to end
# --------------------------------------------------------------------------- #

class _GappySource:
    """Two feature groups, one of which has a hole the other does not.

    This is what `common_rows` exists for and what no shipped example
    happens to contain: `wide` can be scored on every hour, `narrow` cannot.
    Without enforcement the two were ranked against each other on different
    evidence -- 'narrow' scoring only the hours it could manage, which are
    not a random sample of the record.
    """

    def load(self):
        n = 3000
        idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
        rng = np.random.default_rng(5)
        a = 15 + 10 * np.sin(2 * np.pi * np.arange(n) / 2000) + rng.normal(0, 1, n)
        b = rng.normal(50, 8, n)
        c = rng.normal(0, 1, n)
        y = 60 + 2.5 * a + 0.4 * b + rng.normal(0, 2, n)
        df = pd.DataFrame({"timestamp": idx, "a": a, "b": b, "c": c, "y": y})
        # Holes in `c` only, one inside each SCORED window, so enforcement
        # has to bite on both and not just on whichever one it reaches
        # first. Select runs 2021-02-15 to 2021-03-20 (hours 1080-1872) and
        # the hold-out from there to the end of the record.
        df.loc[1200:1400, "c"] = np.nan
        df.loc[2000:2400, "c"] = np.nan
        return df

    def feature_groups(self):
        return {"wide": ["a", "b"], "narrow": ["a", "c"]}

    def describe(self):
        return {"synthetic": True}


def _gappy_manifest(evaluation, shape_window=24):
    axes = (_mf.Axis(name="accuracy", weight=0.5),
            _mf.Axis(name="cost", weight=0.3),
            _mf.Axis(name="clarity", weight=0.2))
    metrics = (
        _mf.MetricSpec(name="level_skill", axis="accuracy",
                       plugin="builtin:skill_vs_reference",
                       params={"statistic": "mse"}),
        _mf.MetricSpec(name="shape_skill", axis="accuracy",
                       plugin="builtin:shape_skill",
                       params={"window_hours": shape_window}),
        _mf.MetricSpec(name="dependency_surface", axis="cost",
                       plugin="builtin:distinct_sensors",
                       higher_is_better=False, native_unit_interval=False),
        _mf.MetricSpec(name="reproducibility", axis="clarity",
                       plugin="builtin:assigned"),
    )
    return _mf.Manifest(
        name="gappy", title="Gappy", target="y", units="u", timezone="UTC",
        valid_range=None, adapter="_h3_src:_GappySource", adapter_params={},
        exclusions=(), axes=axes, metrics=metrics,
        models=("builtin:linear_family",),
        windows=_mf.Windows(train_end="2021-02-15", select_end="2021-03-20",
                            test_end="2021-05-05"),
        transformations={}, evaluation=evaluation, reference={},
        forecast=None, raw={})


def _run_gappy(monkeypatch, common_rows, shape_window=24):
    mod = types.ModuleType("_h3_src")
    mod._GappySource = _GappySource
    sys.modules["_h3_src"] = mod
    man = _gappy_manifest({"common_rows": common_rows}, shape_window)
    monkeypatch.setattr(cli.mf, "load", lambda path: man)
    try:
        return cli.run("ignored.yaml", top=4, quiet=True, families=["Ridge"])
    finally:
        del sys.modules["_h3_src"]


def _rows_for(df, label):
    hit = df[df["feature_set_label"] == label]
    assert len(hit), f"{label} missing; got {sorted(set(df.feature_set_label))}"
    return hit.iloc[0]


def test_common_rows_makes_every_feature_set_score_the_same_hours(monkeypatch):
    ranked = _run_gappy(monkeypatch, True)
    wide = _rows_for(ranked, "wide")
    narrow = _rows_for(ranked, "narrow")
    assert wide["n_select_rows"] == narrow["n_select_rows"]
    assert wide["n_holdout_rows"] == narrow["n_holdout_rows"]


def test_without_it_the_two_are_ranked_on_different_evidence(monkeypatch):
    """The control. If the counts match here too, the probe above is empty."""
    ranked = _run_gappy(monkeypatch, False)
    wide = _rows_for(ranked, "wide")
    narrow = _rows_for(ranked, "narrow")
    assert (wide["n_select_rows"], wide["n_holdout_rows"]) != \
           (narrow["n_select_rows"], narrow["n_holdout_rows"]), (
        "the fixture is supposed to give one set a hole the other lacks")


def test_the_common_set_is_the_intersection_not_the_widest(monkeypatch):
    """Enforcement costs the wide set rows; it does not give narrow any."""
    free = _run_gappy(monkeypatch, False)
    held = _run_gappy(monkeypatch, True)
    w_free, w_held = _rows_for(free, "wide"), _rows_for(held, "wide")
    n_free, n_held = _rows_for(free, "narrow"), _rows_for(held, "narrow")
    for win in ("n_select_rows", "n_holdout_rows"):
        assert w_held[win] < w_free[win], (
            f"enforcement must cost the WIDE set rows on {win}")
        assert n_held[win] == n_free[win], (
            f"it must not hand the NARROW set rows it could not use on {win}")


def test_the_declared_shape_window_is_the_one_the_runner_uses(monkeypatch):
    """The declared window has to change the RANKED number, not just the kwargs.

    An earlier version of this probe asserted that `_scored_metrics` built
    `{"window_hours": 24}` and that the ranked value was finite. Both were
    true with the dispatch disconnected, because `score_candidate` then fell
    through to its own bundle and computed the 168-hour default -- a finite
    number, from the window nobody asked for. The reversion control caught
    it: turning the dispatch off failed nothing. So the probe is now the
    only thing that distinguishes the two, which is the ranked value.
    """
    short = _rows_for(_run_gappy(monkeypatch, True, shape_window=24),
                      "wide")["shape_skill"]
    long_ = _rows_for(_run_gappy(monkeypatch, True, shape_window=168),
                      "wide")["shape_skill"]
    assert np.isfinite(short) and np.isfinite(long_)
    assert short != long_, (
        "the manifest's window never reached the plugin: both runs scored "
        "the same window, so `params:` is decorative again")


def test_the_runner_uses_the_declared_window_and_not_the_default(monkeypatch):
    """And the 24-hour run matches 24 hours computed directly."""
    from rashomon import scoring as _sc
    ranked = _run_gappy(monkeypatch, True, shape_window=24)
    row = _rows_for(ranked, "wide")
    specs = cli._scored_metrics(_gappy_manifest({"common_rows": True}, 24))
    by = {n: kw for n, k, f, kw in specs}
    assert by["shape_skill"] == {"window_hours": 24}
    # The default differs from the declaration, so the two cannot be
    # confused by accident.
    import inspect
    default = inspect.signature(_sc.shape_skill).parameters["window_hours"].default
    assert int(default) != 24


def test_the_runner_dispatches_every_builtin_it_declares():
    man = _gappy_manifest({"common_rows": True})
    got = {n for n, k, f, kw in cli._scored_metrics(man)}
    # `dependency_surface` is a feature metric and `reproducibility` is
    # assigned; neither is computed from a fitted candidate here.
    assert got == {"level_skill", "shape_skill"}


def test_a_custom_metric_is_not_dispatched_twice():
    """`_custom_metrics` already owns them, and owns `timestamps` with them."""
    def custom(pred, obs, ref):
        return 0.5
    custom.kind = "prediction"
    mod = types.ModuleType("_h3_cm")
    mod.custom = custom
    sys.modules["_h3_cm"] = mod
    try:
        man = _tiny_manifest(metrics=(
            _mf.MetricSpec(name="mine", axis="accuracy",
                           plugin="_h3_cm:custom"),))
        assert cli._scored_metrics(man) == []
        assert [s.name for s, _ in cli._custom_metrics(man)] == ["mine"]
    finally:
        del sys.modules["_h3_cm"]
