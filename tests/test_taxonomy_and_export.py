"""Axes are the user's words, and the payload is a contract.

Both halves here guard regressions that reached a rendered page before they
were noticed: an axis vocabulary the dashboard could not speak, and a
payload missing the keys the page joins on.
"""
from __future__ import annotations

import pandas as pd
import pytest

from conftest import MANIFESTS
from rashomon import export as ex
from rashomon import manifest as mf
from rashomon import taxonomy as tx


# --------------------------------------------------------------------------- #
# configure()
# --------------------------------------------------------------------------- #

def test_configure_adopts_a_manifests_own_axis_names():
    """Three slots are structural; the words in them are not."""
    man = mf.load(MANIFESTS["appliances"])
    tx.configure(man)
    try:
        assert tx.AXES == ("accuracy", "sensor_burden", "explainability")
        assert {m.axis for m in tx.METRICS} <= set(tx.AXES)
    finally:
        tx.configure(mf.load(MANIFESTS["guntersville"]))


def test_configure_refuses_anything_but_three_axes():
    man = mf.load(MANIFESTS["building"])
    object.__setattr__(man, "axes", man.axes[:2])
    with pytest.raises(ValueError):
        tx.configure(man)
    tx.configure(mf.load(MANIFESTS["guntersville"]))


@pytest.mark.parametrize("name", sorted(MANIFESTS))
def test_every_example_configures_cleanly(name):
    man = mf.load(MANIFESTS[name])
    tx.configure(man)
    assert len(tx.AXES) == 3
    assert tx.METRICS
    tx.configure(mf.load(MANIFESTS["guntersville"]))


# --------------------------------------------------------------------------- #
# Label parsing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("label,expected", [
    ("weather_schedule", ("weather_schedule", 0, "none")),
    ("weather_schedule+ma24r", ("weather_schedule", 24, "right")),
    ("indoor_decoys+ma168c", ("indoor_decoys", 168, "center")),
    ("final_temp_res_met+ma336c", ("final_temp_res_met", 336, "center")),
])
def test_feature_set_labels_split_back(label, expected):
    assert ex._split_label(label) == expected


# --------------------------------------------------------------------------- #
# The payload contract
# --------------------------------------------------------------------------- #

def _fake_ranked():
    return pd.DataFrame([
        {"model_id": "Ridge - only", "family": "Ridge", "feature_set": "only",
         "feature_set_label": "only", "n_features": 2, "complexity_class": 1,
         "level_skill": 0.5, "holdout_level_skill": 0.4,
         "overall_score": 0.6, "eligible": True},
    ])


def test_payload_carries_every_key_the_page_joins_on():
    man = mf.load(MANIFESTS["building"])
    tx.configure(man)
    try:
        payload = ex.build_payload(man, _fake_ranked(), {"only": ["a", "b"]}, tx)
    finally:
        tx.configure(mf.load(MANIFESTS["guntersville"]))

    for key in ("generated", "target", "project", "axes", "windows",
                "metrics", "provenance", "uses"):
        assert key in payload, f"page reads {key}; payload omits it"
    assert [a["name"] for a in payload["axes"]] == list(man.axis_names)
    assert "simulation" in payload["uses"]

    cand = payload["uses"]["simulation"]["candidates"][0]
    for key in ("model_id", "family", "feature_set", "ma", "align", "inputs",
                "n_features", "hyperparam", "tags", "note", "ceiling_key"):
        assert key in cand, f"candidate record omits {key}"


def test_payload_states_which_window_was_ranked_on():
    """The single most consequential thing a reader could misread."""
    man = mf.load(MANIFESTS["building"])
    tx.configure(man)
    try:
        payload = ex.build_payload(man, _fake_ranked(), {"only": ["a"]}, tx)
    finally:
        tx.configure(mf.load(MANIFESTS["guntersville"]))
    assert payload["windows"]["ranked_on"] == "select"
    assert payload["windows"]["reported_on"] == "test"


def test_candidates_carry_both_ranked_and_reported_metrics():
    """Bare names come from the selection window, holdout_* from the held-out
    one. Conflating them is selection bias; the prefix is the safeguard."""
    man = mf.load(MANIFESTS["building"])
    tx.configure(man)
    try:
        payload = ex.build_payload(man, _fake_ranked(), {"only": ["a"]}, tx)
    finally:
        tx.configure(mf.load(MANIFESTS["guntersville"]))
    cand = payload["uses"]["simulation"]["candidates"][0]
    assert "level_skill" in cand
    assert "holdout_level_skill" in cand


def test_non_finite_values_become_null_not_nan():
    """NaN is not JSON. A page that receives it fails at parse time, before
    any of this project's own error handling can say anything useful."""
    import json
    import numpy as np
    df = _fake_ranked()
    df.loc[0, "level_skill"] = np.nan
    man = mf.load(MANIFESTS["building"])
    tx.configure(man)
    try:
        payload = ex.build_payload(man, df, {"only": ["a"]}, tx)
    finally:
        tx.configure(mf.load(MANIFESTS["guntersville"]))
    text = json.dumps(payload)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["uses"]["simulation"]["candidates"][0][
        "level_skill"] is None


def test_decimation_keeps_windows_under_the_cap():
    n = 50_000
    t = pd.date_range("2023-01-01", periods=n, freq="10min", tz="UTC")
    stride = ex._decimate(n)
    hours, vals = ex.decimated(t, range(n), stride)
    assert len(hours) == len(vals) <= ex.MAX_POINTS
    assert all(isinstance(h, int) for h in hours[:5])


# --------------------------------------------------------------------------- #
# The accuracy floor
# --------------------------------------------------------------------------- #

def _field(**over):
    """Three candidates: a real one, a skilless one, and a borderline one.

    The skilless one is deliberately excellent on every axis but accuracy,
    which is exactly the shape that put a zero-parameter baseline at the top
    of a published forecast bench.
    """
    rows = [
        {"model_id": "works", "holdout_level_skill": 0.42, "level_skill": 0.40,
         "shape_skill": 0.5, "dependency_surface": 6, "reproducibility": 0.5,
         "structural_transparency": 0.5, "is_probabilistic": True},
        {"model_id": "skilless", "holdout_level_skill": 0.0, "level_skill": 0.0,
         "shape_skill": 0.0, "dependency_surface": 0, "reproducibility": 1.0,
         "structural_transparency": 1.0, "is_probabilistic": True},
        {"model_id": "slight", "holdout_level_skill": 0.04, "level_skill": 0.04,
         "shape_skill": 0.1, "dependency_surface": 1, "reproducibility": 1.0,
         "structural_transparency": 1.0, "is_probabilistic": True},
    ]
    for r in rows:
        r.update(over.get(r["model_id"], {}))
    return pd.DataFrame(rows)


def _scored(df, **kw):
    out = tx.score(df, tx.Preferences(**kw))
    return out.set_index("model_id")


def test_a_model_with_no_skill_over_the_reference_is_not_ranked():
    """Skill is clipped at zero, so 0.000 is not "level with the reference".

    It is "no better, and possibly much worse", and a weighted score cannot
    tell those apart -- it just sees a free, transparent model.
    """
    s = _scored(_field())
    assert s.loc["skilless", "eligible"] is False or not s.loc["skilless", "eligible"]
    assert pd.isna(s.loc["skilless", "overall_score"]), "excluded means unranked"
    assert s.loc["works", "eligible"]
    assert s.loc["works", "overall_score"] == s.loc["works", "overall_score"]


def test_the_excluded_candidate_keeps_its_standing_in_the_frame():
    """Not ranked is not deleted. A reader has to be able to see WHY."""
    s = _scored(_field())
    assert "skilless" in s.index
    assert s.loc["skilless", "ineligible_reason"].startswith(
        "no skill over the reference")
    assert "level_skill" in s.loc["skilless", "ineligible_reason"], (
        "the reason must name the window it was judged on")


def test_the_floor_is_judged_on_the_window_the_ranking_uses():
    """The gate and the score must rest on the same evidence.

    This asserted the opposite until the appliances example showed the cost.
    Judged on the hold-out, three candidates reached the top of that table
    on hold-out skill of 0.010, 0.007 and 0.096 while sitting at exactly
    0.000 on the selection window -- last on the normalised accuracy axis,
    first overall on the two axes a weak model sweeps for free. No holdout_
    column appears in the ranked metric set, so the hold-out decides nothing
    about the score and must not decide eligibility either.
    """
    df = _field(works={"holdout_level_skill": 0.9, "level_skill": 0.0})
    s = _scored(df)
    assert not s.loc["works", "eligible"], (
        "0.9 on the hold-out cannot rescue 0.0 where the ranking is measured")

    other = _field(works={"holdout_level_skill": 0.0, "level_skill": 0.9})
    t = _scored(other)
    assert t.loc["works", "eligible"], (
        "a hold-out the ranking never reads must not exclude on its own")


def test_the_forecast_half_is_judged_on_its_only_window():
    """A rolling-origin backtest has no `holdout_` prefix and needs none.

    Every origin is out of sample by construction, so `level_skill` already
    IS the held-out number and the gate must fall back to it rather than
    quietly passing everything.
    """
    df = _field().drop(columns=["holdout_level_skill"])
    s = _scored(df)
    assert not s.loc["skilless", "eligible"]
    assert s.loc["works", "eligible"]
    assert "level_skill" in s.loc["skilless", "ineligible_reason"]


def test_a_manifest_can_demand_a_real_margin():
    s = _scored(_field(), accuracy_floor=0.05)
    assert not s.loc["slight", "eligible"], "0.04 does not clear a 0.05 floor"
    assert s.loc["works", "eligible"]


def test_the_floor_can_be_switched_off():
    s = _scored(_field(), accuracy_floor=None)
    assert s.loc["skilless", "eligible"], "None disables the gate entirely"


def test_an_unmeasured_accuracy_is_not_treated_as_failure():
    """Absence of a measurement is not evidence of no skill.

    Excluding on NaN would punish a candidate for a gap in the bench rather
    than for anything it did, and the axis-coverage report already names the
    metrics that went unmeasured.
    """
    df = _field(works={"holdout_level_skill": float("nan"),
                       "level_skill": float("nan")})
    s = _scored(df)
    assert s.loc["works", "eligible"]


def test_an_earlier_exclusion_keeps_its_own_reason():
    """Two gates, and the first one to fire owns the explanation."""
    df = _field(skilless={"is_probabilistic": False})
    s = _scored(df, output_type=tx.OutputType.PROBABILISTIC)
    assert not s.loc["skilless", "eligible"]
    assert "distribution" in s.loc["skilless", "ineligible_reason"], (
        "the output-type reason must not be overwritten by the floor")


def test_the_floor_narrows_the_pool_the_others_are_scaled_against():
    """Min-max is taken from the candidates actually in contention.

    A skilless model with zero dependency surface would otherwise anchor that
    axis at its best, flattening the real candidates against a yardstick that
    is not competing.
    """
    with_floor = _scored(_field())
    without = _scored(_field(), accuracy_floor=None)
    # `slight` carries a dependency surface of 1 against `works` at 6. With
    # the skilless model (surface 0) in the pool it is scored against a
    # yardstick that is not competing; with the floor on, against the field
    # that is.
    assert (with_floor.loc["slight", "dependency_surface_score"]
            != without.loc["slight", "dependency_surface_score"])

# --------------------------------------------------------------------------
# bench.json has four writers, and script 15 is not the last of them.
#
# It replaced `uses.forecast` and `forecast_windows` wholesale, so every run
# deleted script 16's work: the per-candidate `vs_leader` verdicts, `leader`,
# and `distinguishability_top_n`. On 2026-12-11 that emptied the forecast
# half's distinguishability verdicts in a payload that was one command away
# from being committed -- a page that would have rendered perfectly while
# claiming nothing about which candidates are distinguishable.
#
# The repair is not "preserve everything", which is what script 11 needed.
# Those verdicts are claims about differences between error series, and a run
# of script 15 recomputes the errors. Keeping them would be worse than losing
# them: absence shows, staleness does not. So they are dropped on purpose and
# ANNOUNCED. These tests pin all three behaviours, because the one that
# actually bit was the silence.
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bench15():
    """scripts/15_export_forecast_bench.py, loaded as a module."""
    import importlib.util
    from conftest import ROOT
    path = ROOT / "scripts" / "15_export_forecast_bench.py"
    spec = importlib.util.spec_from_file_location("bench15", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prior():
    """A payload as script 16 and 19 leave it, plus a key nobody here owns."""
    return {
        "uses": {
            "forecast": {
                "candidates": [{"model_id": "old", "vs_leader": {"x": 1}}],
                "problems": {},
                "leader_id": "old",
            },
            "simulation": {"candidates": [{"model_id": "sim"}]},
        },
        "forecast_windows": {
            "interim": True,
            "skipped_pairs": ["stale/pair"],
            "leader": "DampedPersistence",
            "distinguishability_top_n": 20,
            "a_key_from_some_later_script": 7,
        },
        "forecast_provenance": {"git_commit": "old"},
        "generated": "yesterday",
    }


def test_a_rerun_keeps_what_a_later_script_hung_beside_it(bench15):
    """Unowned keys survive, in both places a later writer can reach."""
    out, _ = bench15._merge_forecast(
        _prior(), [{"model_id": "new"}], {"interim": False}, {"git": "new"})
    assert out["forecast_windows"]["a_key_from_some_later_script"] == 7
    assert out["uses"]["forecast"]["leader_id"] == "old"
    assert out["uses"]["simulation"]["candidates"] == [{"model_id": "sim"}]
    assert out["generated"] == "yesterday"


def test_a_rerun_drops_the_verdicts_it_has_invalidated_and_names_them(bench15):
    """The errors moved, so the verdicts about them cannot be carried."""
    out, stale = bench15._merge_forecast(
        _prior(), [{"model_id": "new"}], {"interim": False}, {"git": "new"})
    w = out["forecast_windows"]
    assert "leader" not in w and "distinguishability_top_n" not in w
    assert not any(c.get("vs_leader")
                   for c in out["uses"]["forecast"]["candidates"])
    # Dropping them silently is the bug; naming them is the fix.
    assert set(stale) == {"leader", "distinguishability_top_n", "vs_leader"}


def test_a_rerun_replaces_the_keys_it_owns(bench15):
    """Carrying an owned key forward would be its own silent staleness."""
    out, _ = bench15._merge_forecast(
        _prior(), [{"model_id": "new"}],
        {"interim": False, "skipped_pairs": ["fresh/pair"]}, {"git": "new"})
    w = out["forecast_windows"]
    assert w["interim"] is False
    assert w["skipped_pairs"] == ["fresh/pair"]
    assert out["uses"]["forecast"]["candidates"] == [{"model_id": "new"}]
    assert out["forecast_provenance"] == {"git": "new"}


def test_nothing_is_announced_when_there_was_nothing_to_invalidate(bench15):
    """A first run must not warn about verdicts that never existed."""
    out, stale = bench15._merge_forecast(
        {}, [{"model_id": "new"}], {"interim": False}, {"git": "new"})
    assert stale == []
    assert out["uses"]["forecast"]["candidates"] == [{"model_id": "new"}]
