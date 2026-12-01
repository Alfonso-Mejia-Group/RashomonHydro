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
