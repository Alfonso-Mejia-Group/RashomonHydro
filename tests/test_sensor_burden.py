"""The sensor-burden axis must count sensors.

Review finding H2. `dependency_surface` is declared in all three shipped
manifests as `builtin:distinct_sensors`, and that plugin was never called:
`_custom_metrics` skips everything `builtin:`, and the scoring bundle
supplied its own column count instead. So every moving-average feature set
was charged twice -- `with_badge+ma24r` was billed for ten sensors on a site
that has five -- and the appliances example's "decoys are declined" result
was partly a tax on any two extra columns.

The fix has three parts and each is probed separately here, because any one
of them alone leaves the bug in place:

  1. `transforms.expand` records where each engineered column came from.
  2. `distinct_sensors` folds through that record, and through the naming
     convention when no record exists.
  3. the runner resolves the declared plugin and calls it.
"""
import numpy as np
import pandas as pd
import pytest

from rashomon import complexity as cx
from rashomon import registry as reg
from rashomon import transforms as tfm
from rashomon import cli


def _record(n=400, cols=("oat", "rh", "badge_count")):
    idx = pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"date": idx})
    for c in cols:
        f[c] = rng.normal(size=n)
    f["kw"] = rng.normal(size=n)
    return f


# --------------------------------------------------------------------------- #
# 1. the record expand keeps
# --------------------------------------------------------------------------- #

def test_expand_records_where_each_engineered_column_came_from():
    f = _record()
    out, groups = tfm.expand(
        f, "date", {"all": ["oat", "rh", "badge_count"]},
        {"moving_average_hours": [24], "alignment": ["right"]}, target="kw")
    origins = out.attrs["feature_origins"]
    assert origins["oat_ma24r"] == "oat"
    assert origins["badge_count_ma24r"] == "badge_count"
    # Only the engineered ones. A raw column is nobody's derivative.
    assert "oat" not in origins


def test_a_manifest_with_no_transformations_still_leaves_a_map():
    """An empty map and a missing key are not the same thing downstream."""
    f = _record()
    out, _ = tfm.expand(f, "date", {"all": ["oat"]}, {}, target="kw")
    assert out.attrs.get("feature_origins") == {}


def test_the_tag_has_one_definition():
    """The column suffix and the group label used to be formatted apart."""
    f = _record()
    out, groups = tfm.expand(
        f, "date", {"all": ["oat"]},
        {"moving_average_hours": [24], "alignment": ["right"]}, target="kw")
    tag = tfm.ma_tag(24, "right")
    assert tag == "ma24r"
    assert f"all+{tag}" in groups
    assert f"oat_{tag}" in out.columns


# --------------------------------------------------------------------------- #
# 2. the fold
# --------------------------------------------------------------------------- #

def test_a_moving_average_does_not_add_a_sensor():
    f = _record()
    out, groups = tfm.expand(
        f, "date", {"all": ["oat", "rh", "badge_count"]},
        {"moving_average_hours": [24], "alignment": ["right"]}, target="kw")
    cols = groups["all+ma24r"]
    assert len(cols) == 6, "the smoothed set should carry raw AND smoothed"
    assert cx.distinct_sensors(
        cols, origins=out.attrs["feature_origins"]) == 3


def test_the_naming_rule_alone_folds_it_too():
    """A feature list that arrives without a provenance map still folds.

    Every payload already written is such a list, so this is the path the
    shipped benches are re-measured on.
    """
    cols = ["oat", "rh", "badge_count",
            "oat_ma24r", "rh_ma24r", "badge_count_ma24r"]
    assert cx.distinct_sensors(cols) == 3


def test_the_old_rule_could_not_have_folded_any_of_it():
    """The bug was not that the rule was absent; it was aimed at a name
    nothing has carried since the window went into the tag."""
    def old(names):
        out = set()
        for n in names:
            for suffix in ("_ma", "_sin", "_cos"):
                if n.endswith(suffix):
                    n = n[: -len(suffix)]
            out.add(n)
        return len(out)
    cols = ["oat", "oat_ma24r", "rh", "rh_ma24r"]
    assert old(cols) == 4
    assert cx.distinct_sensors(cols) == 2


def test_a_sensor_genuinely_named_like_a_derived_column_is_not_folded():
    """The map beats the rule, which is the reason the map exists.

    `pump_ma12r` is a real instrument here. The name rule cannot know that
    and folds it into a `pump` the site does not own, which would hand this
    feature set a sensor it never paid for. The record from `expand` does
    know, because `expand` made the other column and not this one.
    """
    cols = ["pump_ma12r", "oat", "oat_ma12r"]
    origins = {"oat_ma12r": "oat"}          # expand made exactly one of them
    assert cx.distinct_sensors(cols, origins=origins) == 2   # pump_ma12r, oat
    # The rule alone gets a different -- and here wrong -- answer. Same
    # count by coincidence, different sources, so compare the sources.
    assert cx.distinct_sensors(["pump_ma12r"], origins={}) == 1
    assert cx.distinct_sensors(["pump_ma12r", "pump"], origins={}) == 2
    assert cx.distinct_sensors(["pump_ma12r", "pump"]) == 1   # rule folds it


def test_an_empty_record_is_not_the_same_as_no_record():
    """A manifest with no transformations has made nothing, so nothing
    folds -- the absence of a map is what licenses guessing from names."""
    cols = ["oat", "oat_ma24r"]
    assert cx.distinct_sensors(cols, origins={}) == 2
    assert cx.distinct_sensors(cols, origins=None) == 1


def test_two_different_sensors_still_count_twice():
    assert cx.distinct_sensors(["oat", "rh"]) == 2
    assert cx.distinct_sensors(["oat_ma24r", "rh_ma24r"]) == 2


def test_the_fold_follows_a_chain():
    origins = {"a_ma24r_ma168r": "a_ma24r", "a_ma24r": "a"}
    assert cx.distinct_sensors(["a", "a_ma24r", "a_ma24r_ma168r"],
                               origins=origins) == 1


def test_a_cyclic_map_terminates():
    """A plugin may hand in anything; the fold must not hang on it."""
    assert cx.distinct_sensors(["x"], origins={"x": "y", "y": "x"}) == 1


def test_the_shared_instrument_alias_still_applies():
    """Wind is two numbers from one anemometer."""
    assert cx.distinct_sensors(["U_east", "V_north"]) == 1
    assert cx.distinct_sensors(["U_east", "V_north", "TA"]) == 2


def test_the_reservoir_naming_is_untouched():
    """The committed reservoir bench was measured with the old rule.

    Its columns carry no engineered suffix at all -- the pipeline smooths in
    place and keeps the name -- so the fix must leave every one of them
    alone. If this fails, bench.json's simulation half has to be rebuilt.
    """
    names = ["BFN_04_eleven", "BFN_04_half", "GVDA1_HP", "GVDA1_QT",
             "WHLA1_LS", "PP", "RW", "TA", "TD", "UD", "US"]
    assert cx.distinct_sensors(names) == len(names)
    for n in names:
        assert tfm.strip_engineered(n) == n


# --------------------------------------------------------------------------- #
# 3. the runner actually calls the declared plugin
# --------------------------------------------------------------------------- #

def test_the_registry_no_longer_calls_it_a_model_metric():
    """It never sees a model. The kind is a calling convention, and this
    one was wrong, which is why nothing could call it."""
    d = reg.resolve_metric("builtin:distinct_sensors")
    assert d["kind"] == "features"
    assert d["callable"] is cx.distinct_sensors


def test_a_third_party_can_supply_its_own():
    """A site's shared-instrument topology is site knowledge."""
    import types, sys
    mod = types.ModuleType("_h2_fake")

    def my_sensors(feature_names):
        return 1
    my_sensors.kind = "features"
    mod.my_sensors = my_sensors
    sys.modules["_h2_fake"] = mod
    try:
        d = reg.resolve_metric("_h2_fake:my_sensors")
        assert d["kind"] == "features"
        assert d["callable"](["a", "b", "c"]) == 1
    finally:
        del sys.modules["_h2_fake"]


def test_an_unknown_kind_is_still_refused():
    import types, sys
    mod = types.ModuleType("_h2_bad")

    def nope(x):
        return 0
    nope.kind = "whatever"
    mod.nope = nope
    sys.modules["_h2_bad"] = mod
    try:
        with pytest.raises(reg.PluginError):
            reg.resolve_metric("_h2_bad:nope")
    finally:
        del sys.modules["_h2_bad"]


class _Man:
    """Just enough manifest for the resolver."""
    def __init__(self, metrics):
        self.metrics = metrics


class _Spec:
    def __init__(self, name, plugin, params=None):
        self.name, self.plugin, self.params = name, plugin, params or {}


def test_the_runner_finds_the_metric_it_used_to_skip():
    man = _Man([_Spec("level_skill", "builtin:skill_vs_reference"),
                _Spec("dependency_surface", "builtin:distinct_sensors")])
    found = cli._feature_metrics(man)
    assert [s.name for s, _ in found] == ["dependency_surface"]


def test_the_runner_calls_it_with_the_provenance_map():
    man = _Man([_Spec("dependency_surface", "builtin:distinct_sensors")])
    featm = cli._feature_metrics(man)
    cols = ["oat", "oat_ma24r", "pump_ma12r"]
    vals = cli._feature_values(featm, cols, {"oat_ma24r": "oat"})
    assert vals == {"dependency_surface": 2.0}


def test_a_plugin_that_does_not_want_the_map_still_runs():
    import types, sys
    mod = types.ModuleType("_h2_two")

    def count(feature_names):
        return len(feature_names)
    count.kind = "features"
    mod.count = count
    sys.modules["_h2_two"] = mod
    try:
        man = _Man([_Spec("raw_columns", "_h2_two:count")])
        vals = cli._feature_values(cli._feature_metrics(man),
                                   ["a", "b"], {"a": "b"})
        assert vals == {"raw_columns": 2.0}
    finally:
        del sys.modules["_h2_two"]


def test_a_plugin_that_raises_abstains_rather_than_killing_the_run():
    import types, sys
    mod = types.ModuleType("_h2_boom")

    def boom(feature_names):
        raise RuntimeError("no")
    boom.kind = "features"
    mod.boom = boom
    sys.modules["_h2_boom"] = mod
    try:
        man = _Man([_Spec("busted", "_h2_boom:boom")])
        vals = cli._feature_values(cli._feature_metrics(man), ["a"], {})
        assert np.isnan(vals["busted"])
    finally:
        del sys.modules["_h2_boom"]


# --------------------------------------------------------------------------- #
# the measured claim
# --------------------------------------------------------------------------- #

def test_the_building_badge_set_is_charged_five_sensors_not_ten():
    """The reviewer's own example, end to end through the real generator."""
    from framework.examples.building import sources as bs
    src = bs.BuildingSource()
    frame = src.load()
    groups = src.feature_groups()
    out, expanded = tfm.expand(
        frame, "timestamp", groups,
        {"moving_average_hours": [24, 168], "alignment": ["right"]},
        target="kw")
    origins = out.attrs["feature_origins"]
    cols = expanded["with_badge+ma24r"]
    assert len(cols) == 10, "ten columns is what the site is NOT billed for"
    assert cx.distinct_sensors(cols, origins=origins) == 5
    assert cx.distinct_sensors(expanded["with_badge"], origins=origins) == 5


def test_smoothing_a_set_no_longer_changes_its_burden():
    """The whole defect in one line: the same sensors, two prices."""
    from framework.examples.building import sources as bs
    src = bs.BuildingSource()
    out, expanded = tfm.expand(
        src.load(), "timestamp", src.feature_groups(),
        {"moving_average_hours": [24, 168], "alignment": ["right"]},
        target="kw")
    origins = out.attrs["feature_origins"]
    for base in ("weather_only", "weather_schedule", "with_badge", "all"):
        raw = cx.distinct_sensors(expanded[base], origins=origins)
        for tag in ("ma24r", "ma168r"):
            smoothed = cx.distinct_sensors(
                expanded[f"{base}+{tag}"], origins=origins)
            assert smoothed == raw, f"{base}+{tag}: {smoothed} != {raw}"


def test_a_genuinely_wider_set_is_still_charged_more():
    """The axis must keep penalising what it is for."""
    from framework.examples.building import sources as bs
    src = bs.BuildingSource()
    out, expanded = tfm.expand(
        src.load(), "timestamp", src.feature_groups(),
        {"moving_average_hours": [24], "alignment": ["right"]}, target="kw")
    origins = out.attrs["feature_origins"]
    ds = lambda g: cx.distinct_sensors(expanded[g], origins=origins)
    assert ds("weather_only") < ds("weather_schedule") < ds("with_badge") < ds("all")


# --------------------------------------------------------------------------- #
# 4. end to end: the number that reaches the payload
# --------------------------------------------------------------------------- #
#
# The unit probes above show the plugin is found and called. They cannot show
# that `run()` puts its answer where the ranking reads it -- and that is the
# half of H2 that actually moved the benches, because the scoring bundle was
# supplying its own column count and winning. So this runs the real ranker,
# on a record small enough to keep it quick, and reads `dependency_surface`
# off the ranked frame.

from rashomon import manifest as _mf                        # noqa: E402


class _TwoSensorSource:
    """Two instruments, one of them irrelevant. Nothing else."""

    def load(self):
        n = 3000
        idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
        rng = np.random.default_rng(11)
        oat = 15 + 10 * np.sin(2 * np.pi * np.arange(n) / 8760) \
            + rng.normal(0, 1.5, n)
        rh = rng.normal(50, 8, n)
        return pd.DataFrame({"timestamp": idx, "oat": oat, "rh": rh,
                             "kw": 60 + 2.5 * oat + rng.normal(0, 2, n)})

    def feature_groups(self):
        return {"weather": ["oat", "rh"]}

    def describe(self):
        return {"synthetic": True}


def _two_sensor_manifest():
    axes = (_mf.Axis(name="accuracy", weight=0.5),
            _mf.Axis(name="burden", weight=0.3),
            _mf.Axis(name="clarity", weight=0.2))
    metrics = (
        _mf.MetricSpec(name="level_skill", axis="accuracy",
                       plugin="builtin:skill_vs_reference",
                       params={"statistic": "mse"}),
        _mf.MetricSpec(name="dependency_surface", axis="burden",
                       plugin="builtin:distinct_sensors",
                       higher_is_better=False, native_unit_interval=False),
        _mf.MetricSpec(name="reproducibility", axis="clarity",
                       plugin="builtin:assigned"),
    )
    return _mf.Manifest(
        name="two_sensor", title="Two sensors", target="kw", units="kW",
        timezone="UTC", valid_range=None,
        adapter="_h2_src:_TwoSensorSource", adapter_params={},
        exclusions=(), axes=axes, metrics=metrics, models=("builtin:linear_family",),
        windows=_mf.Windows(train_end="2021-02-15", select_end="2021-03-20",
                            test_end="2021-05-05"),
        transformations={"moving_average_hours": [24], "alignment": ["right"]},
        evaluation={}, reference={}, forecast=None, raw={})


@pytest.fixture
def _two_sensor_run(monkeypatch, tmp_path):
    import sys, types
    mod = types.ModuleType("_h2_src")
    mod._TwoSensorSource = _TwoSensorSource
    sys.modules["_h2_src"] = mod
    man = _two_sensor_manifest()
    monkeypatch.setattr(cli.mf, "load", lambda path: man)
    try:
        yield cli.run("ignored.yaml", top=4, quiet=True, families=["Ridge"])
    finally:
        del sys.modules["_h2_src"]


def _one(df, label):
    rows = df[df["feature_set_label"] == label]
    assert len(rows) >= 1, f"{label} not ranked; got {sorted(set(df.feature_set_label))}"
    return rows.iloc[0]


def test_the_runner_charges_sensors_not_columns(_two_sensor_run):
    """Two instruments, four columns once smoothed, and the bill is two."""
    smoothed = _one(_two_sensor_run, "weather+ma24r")
    assert smoothed["n_features"] == 4
    assert smoothed["dependency_surface"] == 2


def test_smoothing_does_not_move_the_burden_axis_end_to_end(_two_sensor_run):
    raw = _one(_two_sensor_run, "weather")
    smoothed = _one(_two_sensor_run, "weather+ma24r")
    assert raw["dependency_surface"] == smoothed["dependency_surface"] == 2


def test_the_holdout_column_carries_the_same_count(_two_sensor_run):
    """A feature set does not change between the two windows, and a
    hold-out column that disagreed with its select twin would be read as
    the burden having moved."""
    df = _two_sensor_run
    both = df[["dependency_surface", "holdout_dependency_surface"]].dropna()
    assert len(both) > 0
    assert (both["dependency_surface"]
            == both["holdout_dependency_surface"]).all()


# A manifest need not declare the sensor-count plugin at all. When it does
# not, nothing overwrites the figure the scoring bundle carries, and that
# figure was the column count -- so the fix has to reach `n_inputs` too, not
# only the plugin path. Reverting just that line failed none of the probes
# above, which is how this one came to be written.

def _no_plugin_manifest():
    man = _two_sensor_manifest()
    swapped = tuple(
        _mf.MetricSpec(name="input_loss_robustness", axis="burden",
                       plugin="builtin:input_loss_robustness")
        if m.name == "dependency_surface" else m
        for m in man.metrics)
    return _mf.Manifest(**{**man.__dict__, "metrics": swapped})


@pytest.fixture
def _no_plugin_run(monkeypatch):
    import sys, types
    mod = types.ModuleType("_h2_src")
    mod._TwoSensorSource = _TwoSensorSource
    sys.modules["_h2_src"] = mod
    man = _no_plugin_manifest()
    monkeypatch.setattr(cli.mf, "load", lambda path: man)
    try:
        yield cli.run("ignored.yaml", top=4, quiet=True, families=["Ridge"])
    finally:
        del sys.modules["_h2_src"]


def test_the_count_is_right_even_with_no_plugin_declared(_no_plugin_run):
    """The bundle's own figure has to be the sensor count as well.

    Otherwise a manifest that simply does not name `builtin:distinct_sensors`
    still exports `dependency_surface` -- the dashboard labels it "physical
    inputs" -- as a column count.
    """
    assert not cli._feature_metrics(_no_plugin_manifest()), \
        "this probe is only meaningful when no feature metric is declared"
    smoothed = _one(_no_plugin_run, "weather+ma24r")
    assert smoothed["n_features"] == 4
    assert smoothed["dependency_surface"] == 2
    assert smoothed["holdout_dependency_surface"] == 2
