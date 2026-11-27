"""The forecast half of a manifest.

A forecast is a different problem from a simulation on the same data, and
most of what can go wrong is a quiet overstatement of how good the forecast
is: an origin without enough history, a future input assumed to be known
because the column exists, a reference so weak that beating it means
nothing. Each of those is a test here.
"""
from __future__ import annotations

import textwrap

import pytest
import yaml

from conftest import MANIFESTS
from rashomon import manifest as mf
from rashomon import registry as reg


BASE = yaml.safe_load((MANIFESTS["building"]).read_text(encoding="utf8"))


def write(tmp_path, forecast: dict | None):
    """The building manifest, plus (or minus) a forecast block."""
    d = dict(BASE)
    if forecast is None:
        d.pop("forecast", None)
    else:
        d["forecast"] = forecast
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf8")
    return p


GOOD = {
    "horizon_hours": 48,
    "issue_interval_hours": 6,
    "warmup_hours": 192,
    "train_window_hours": 720,
    "refit_every": 4,
    "lead_bands": [[0, 6], [6, 24], [24, 48]],
    "architectures": ["guntersville.forecast:recursive"],
    "reference": "builtin:persistence",
}


# --------------------------------------------------------------------------- #
# Optional, and absent by default
# --------------------------------------------------------------------------- #

def test_forecast_is_optional(tmp_path):
    """A project that only fills gaps declares no forecast block."""
    man = mf.load(write(tmp_path, None))
    assert man.forecast is None
    assert man.uses == ("simulation",)


def test_a_forecast_block_adds_a_use(tmp_path):
    man = mf.load(write(tmp_path, GOOD))
    assert man.forecast is not None
    assert man.uses == ("simulation", "forecast")


def test_the_reservoir_example_declares_one():
    man = mf.load(MANIFESTS["guntersville"])
    f = man.forecast
    assert f is not None
    assert f.horizon_hours == 384
    assert f.issue_interval_hours == 6
    assert f.refit_every == 12
    assert f.bands == ((0, 24), (24, 72), (72, 168), (168, 384))
    assert f.available_at_issue == ("TA", "TD", "RW")
    assert f.input_source == "adapter"
    assert not f.perfect_forcing


# --------------------------------------------------------------------------- #
# Derived values
# --------------------------------------------------------------------------- #

def test_warmup_defaults_to_four_horizons(tmp_path):
    f = dict(GOOD); f.pop("warmup_hours")
    man = mf.load(write(tmp_path, f))
    assert man.forecast.effective_warmup == 4 * 48


def test_uniform_bands_when_none_are_given(tmp_path):
    f = dict(GOOD); f.pop("lead_bands"); f["lead_band_hours"] = 12
    man = mf.load(write(tmp_path, f))
    assert man.forecast.bands == ((0, 12), (12, 24), (24, 36), (36, 48))


def test_explicit_bands_win_over_the_width(tmp_path):
    f = dict(GOOD); f["lead_band_hours"] = 12
    man = mf.load(write(tmp_path, f))
    assert man.forecast.bands == ((0, 6), (6, 24), (24, 48))


# --------------------------------------------------------------------------- #
# What it refuses
# --------------------------------------------------------------------------- #

def _err(tmp_path, forecast) -> str:
    with pytest.raises(mf.ManifestError) as e:
        mf.load(write(tmp_path, forecast))
    return str(e.value)


def test_origins_must_overlap(tmp_path):
    """Issuing less often than the horizon means no lead is verified twice."""
    f = dict(GOOD); f["issue_interval_hours"] = 96
    assert "issue_interval_hours" in _err(tmp_path, f)


def test_warmup_shorter_than_a_horizon_is_refused(tmp_path):
    f = dict(GOOD); f["warmup_hours"] = 12
    assert "warmup_hours" in _err(tmp_path, f)


def test_overlapping_bands_are_refused(tmp_path):
    """A lead counted twice is weighted twice."""
    f = dict(GOOD); f["lead_bands"] = [[0, 24], [12, 48]]
    assert "overlap" in _err(tmp_path, f)


def test_a_band_past_the_horizon_is_refused(tmp_path):
    f = dict(GOOD); f["lead_bands"] = [[0, 24], [24, 999]]
    assert "horizon" in _err(tmp_path, f)


def test_inputs_without_a_source_are_refused(tmp_path):
    """Naming future inputs while sourcing none means they are never used."""
    f = dict(GOOD)
    f["inputs"] = {"available_at_issue": ["oat"], "source": "target_history"}
    assert "available_at_issue" in _err(tmp_path, f)


def test_a_source_with_no_inputs_is_refused(tmp_path):
    f = dict(GOOD); f["inputs"] = {"source": "adapter"}
    assert "nothing for it to supply" in _err(tmp_path, f)


def test_an_unresolvable_reference_is_caught_at_load(tmp_path):
    """REGRESSION. The reservoir manifest was first written naming
    `builtin:persistence` before any such builtin existed -- a dangling
    reference that would have failed at the point a score was divided by it,
    far from the line that caused it."""
    f = dict(GOOD); f["reference"] = "builtin:no_such_baseline"
    assert "forecast/reference" in _err(tmp_path, f)


def test_perfect_forcing_is_flagged_but_allowed(tmp_path):
    """Substituting the recorded future measures an upper bound, not the
    operational system. Fatal by default, permitted with strict=False, and
    never silent."""
    f = dict(GOOD)
    f["inputs"] = {"available_at_issue": ["oat"], "source": "observations"}
    assert "upper bound" in _err(tmp_path, f)
    man = mf.load(write(tmp_path, f), strict=False)
    assert man.forecast.perfect_forcing is True


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #

def test_declared_architectures_resolve():
    man = mf.load(MANIFESTS["guntersville"])
    for spec in man.forecast.architectures:
        assert callable(reg.resolve_architecture(spec))


def test_a_non_callable_architecture_is_refused():
    with pytest.raises(reg.PluginError):
        reg.resolve_architecture("math:pi")
