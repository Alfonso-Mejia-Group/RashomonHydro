"""Every example manifest validates, resolves and describes itself.

Parameterised over all three examples, so a failure names which one broke.
These do not fit a model; the whole file runs in seconds, which is what lets
it sit in front of a push rather than after one.
"""
from __future__ import annotations

import pytest

from conftest import MANIFESTS, NEEDS_DATA, has_data
from rashomon import manifest as mf
from rashomon import registry as reg


def test_manifest_validates(loaded):
    assert loaded.name
    assert loaded.target
    assert loaded.timezone


def test_exactly_three_axes(loaded):
    """Three is structural. The NAMES are the user's, which is the point."""
    assert len(loaded.axes) == 3
    assert len(set(loaded.axis_names)) == 3


def test_axis_weights_sum_to_one(loaded):
    assert sum(loaded.default_weights.values()) == pytest.approx(1.0, abs=1e-6)


def test_every_axis_has_at_least_one_metric(loaded):
    for axis in loaded.axis_names:
        assert loaded.metrics_for_axis(axis), f"{axis} carries no metric"


def test_windows_are_strictly_increasing(loaded):
    w = loaded.windows
    assert w.train_end < w.select_end < w.test_end


def test_every_metric_resolves(loaded):
    for spec in loaded.metrics:
        d = reg.resolve_metric(spec.plugin)
        assert d["kind"] in ("prediction", "model", "assigned", "reference")


def test_every_model_provider_resolves(loaded):
    names = {n for s in loaded.models for n in reg.resolve_models(s)}
    assert names


def test_custom_reference_resolves(loaded):
    spec = (loaded.reference or {}).get("plugin", "")
    if not spec or spec.startswith("builtin:"):
        pytest.skip("uses a builtin reference")
    assert callable(reg._import_path(spec))


def test_adapter_satisfies_the_protocol(loaded):
    src = reg.resolve_datasource(loaded.adapter, loaded.adapter_params)
    for method in ("load", "feature_groups", "describe"):
        assert callable(getattr(src, method, None)), f"no {method}()"


def test_describe_reports_a_licence(loaded):
    """Provenance is not optional. Two of the three examples use data this
    project does not own, and one of those has an unresolved redistribution
    question -- which describe() is required to say out loud."""
    src = reg.resolve_datasource(loaded.adapter, loaded.adapter_params)
    desc = src.describe()
    assert desc.get("licence"), "describe() states no licence"


# --------------------------------------------------------------------------- #
# Data-dependent: skipped on a clean clone rather than failed
# --------------------------------------------------------------------------- #

@pytest.mark.needs_data
@pytest.mark.parametrize("name", sorted(MANIFESTS))
def test_feature_groups_name_real_columns(name):
    if not has_data(name):
        pytest.skip(f"{name}: data not present in this checkout")
    man = mf.load(MANIFESTS[name])
    src = reg.resolve_datasource(man.adapter, man.adapter_params)
    frame = src.load()
    assert man.target in frame.columns
    for group, cols in src.feature_groups().items():
        missing = [c for c in cols if c not in frame.columns]
        assert not missing, f"{group} names absent columns: {missing}"


def test_the_shipping_example_runs_without_any_download():
    """At least one example must work on a bare clone.

    If this ever fails, a new reader's first command fails, and the
    repository reads as broken rather than as gated on data we cannot ship.
    """
    assert has_data("building"), (
        "the synthetic example must need no data; it is the one thing a "
        "fresh clone can run")


# --------------------------------------------------------------------------- #
# Validation actually rejects things
# --------------------------------------------------------------------------- #

def test_a_bad_manifest_is_rejected(tmp_path):
    """Eager and total: a fault must surface at load, not mid-sweep."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("project: {name: x}\n", encoding="utf8")
    with pytest.raises(mf.ManifestError):
        mf.load(bad)


def test_errors_are_reported_together(tmp_path):
    """One fault per run turns a five-minute fix into five rounds."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("project: {name: x}\naxes: {}\nmetrics: []\n", encoding="utf8")
    with pytest.raises(mf.ManifestError) as e:
        mf.load(bad)
    assert str(e.value).count("- ") >= 2, "only one problem reported"


def test_unknown_builtin_names_the_alternatives():
    with pytest.raises(reg.PluginError) as e:
        reg.resolve_metric("builtin:does_not_exist")
    assert "Available" in str(e.value)


def test_a_metric_plugin_must_declare_its_kind():
    """A prediction metric and a model metric are not interchangeable, and
    discovering that at call time is too late."""
    with pytest.raises(reg.PluginError):
        reg.resolve_metric("math:floor")        # importable, no `kind`
