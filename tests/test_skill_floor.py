"""A skill score's zero is wherever the reference sits.

If a trivial predictor already beats the reference, every candidate
inherits the same free head start and a reported 0.3 may represent no
predictive ability at all. This is the check that says so.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import scoring as sc

TZ = "UTC"


def _frames(seasonal: bool, n_days: int = 500, seed: int = 0):
    """A record whose climatology is either informative or noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=24 * n_days, freq="h", tz=TZ)
    h = np.arange(len(idx))
    if seasonal:
        y = 15 + 9 * np.sin(2 * np.pi * (h / 24) / 365.25) \
            + 3 * np.sin(2 * np.pi * h / 24) + rng.normal(0, 0.4, len(idx))
    else:
        # No seasonal structure at all, so an hour-of-year climatology is
        # fitting noise and a constant beats it.
        y = 15 + rng.normal(0, 3.0, len(idx))
    f = pd.DataFrame({"date": idx, "y": y})
    n = len(f)
    return f.iloc[: int(n * 0.6)], f.iloc[int(n * 0.75):]


def _floor(seasonal: bool):
    tr, te = _frames(seasonal)
    ref = sc.climatology_baseline(tr, "y", "date")(te)
    return sc.skill_floor(tr, te, "y", ref, "date")


def test_a_strong_reference_gives_a_floor_at_zero():
    """What a reference is supposed to look like."""
    out = _floor(seasonal=True)
    assert out["verdict"] == "ok"
    assert out["floor"] <= 0.05, out


def test_a_weak_reference_is_caught():
    """THE check. Where the climatology is noise, a constant beats it and
    every candidate scores well above zero while knowing nothing."""
    out = _floor(seasonal=False)
    assert out["verdict"] == "weak", out
    assert out["floor"] > 0.05
    assert "constant" in out["by"] or "persistence" in out["by"]


def test_the_floor_names_which_trivial_predictor_reached_it():
    out = _floor(seasonal=False)
    assert out["by"] in out["scores"]
    assert out["scores"][out["by"]] == pytest.approx(out["floor"], abs=1e-9)
    assert len(out["scores"]) >= 2, "more than one trivial predictor is tried"


def test_persistence_is_among_the_trivial_predictors():
    """On a slow-moving quantity persistence is far harder to beat than a
    constant, and a reference that loses to it is not a floor."""
    out = _floor(seasonal=True)
    assert any("persistence" in k for k in out["scores"])


def test_an_empty_window_returns_nothing_rather_than_a_number():
    tr, te = _frames(seasonal=True)
    empty = te.iloc[:0]
    assert sc.skill_floor(tr, empty, "y", np.array([]), "date") == {}


def test_the_real_record_has_a_zero_floor_if_it_is_present():
    """Documents the measured result on the reservoir data, and skips
    where that data is not present."""
    from conftest import has_data, MANIFESTS
    if not has_data("guntersville"):
        pytest.skip("reservoir record not present in this checkout")
    import sys
    from rashomon import manifest as mf, registry as reg
    man = mf.load(MANIFESTS["guntersville"])
    src = reg.resolve_datasource(man.adapter, man.adapter_params)
    f = src.load()
    tz = man.timezone
    tr = f[(f.date < pd.Timestamp(man.windows.train_end, tz=tz))
           & f[man.target].notna()]
    te = f[(f.date >= pd.Timestamp(man.windows.select_end, tz=tz))
           & (f.date < pd.Timestamp(man.windows.test_end, tz=tz))
           & f[man.target].notna()]
    ref = sc.climatology_baseline(tr, man.target, "date")(te)
    out = sc.skill_floor(tr, te, man.target, ref, "date")
    assert out["verdict"] == "ok", out
    assert out["floor"] == pytest.approx(0.0, abs=0.01)
