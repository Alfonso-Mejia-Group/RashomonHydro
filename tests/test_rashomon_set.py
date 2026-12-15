"""The Rashomon set the runner promises and, until review finding C1, never built.

The README's claim is a two-step: keep the candidates that are DEFENSIBLE on
accuracy, then separate those on axes that are not accuracy. Step one went
missing. `cli.py` did not import `sets.py`; the manifest's `acceptance` was
read once by the exporter and printed in the page header, where it read as a
filter that had been applied to the table under it.

These probes pin both halves: that the threshold now removes candidates, and
that a threshold nothing meets is reported as an empty set rather than
silently ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import sets as rs
from rashomon import taxonomy as tx


def _frame(losses):
    return pd.DataFrame({
        "model_id": [f"m{i}" for i in range(len(losses))],
        "select_mse": losses,
        "level_skill": [0.5] * len(losses),
    })


def test_the_threshold_actually_removes_candidates():
    out, rep = rs.acceptance_set(_frame([1.0, 5.0, 9.0, 20.0]), acceptance=10.0)
    assert rep["applied"] is True
    assert rep["n_members"] == 3
    assert rep["ratio"] == pytest.approx(0.75)
    assert list(out["eligible"]) == [True, True, True, False]
    assert "acceptance" in out.loc[3, "ineligible_reason"]


def test_a_threshold_nobody_meets_is_an_empty_set_not_a_silence():
    """C1's headline: 132 candidates ranked under a requirement all of them missed."""
    out, rep = rs.acceptance_set(_frame([8300.0, 9000.0, 12000.0]),
                                 acceptance=4900.0)
    assert rep["empty"] is True
    assert rep["applied"] is False
    assert rep["n_members"] == 0
    assert rep["best_loss"] == pytest.approx(8300.0)
    assert "no candidate meets" in rep["reason"]
    # Nothing is excluded -- an empty table reads as a broken page. The
    # caller is told, and says so above the ranking.
    assert out["eligible"].all()


def test_the_boundary_is_inclusive():
    _, rep = rs.acceptance_set(_frame([10.0, 10.000001]), acceptance=10.0)
    assert rep["n_members"] == 1


def test_no_acceptance_declared_means_no_gate():
    out, rep = rs.acceptance_set(_frame([1.0, 1e9]), acceptance=None)
    assert rep["applied"] is False and rep["empty"] is False
    assert out["eligible"].all()
    assert "no acceptance" in rep["reason"]


def test_a_loss_that_was_never_measured_does_not_exclude():
    """The accuracy floor's rule, and for the same reason."""
    out, rep = rs.acceptance_set(_frame([1.0, np.nan, 99.0]), acceptance=10.0)
    assert rep["n_measured"] == 2
    assert rep["ratio"] == pytest.approx(0.5)
    assert out.loc[1, "eligible"]      # unmeasured, still in
    assert not out.loc[2, "eligible"]


def test_a_bench_with_no_loss_column_at_all_says_so():
    """What every manifest-driven run was, before this finding was fixed.

    No accuracy column on the simulation half was in the acceptance's units:
    they are all skill scores, clipped ratios against the reference. That is
    the mechanical reason the threshold could only ever decorate the export.
    """
    f = _frame([1.0, 2.0]).drop(columns=["select_mse"])
    out, rep = rs.acceptance_set(f, acceptance=10.0)
    assert rep["applied"] is False
    assert "select_mse" in rep["reason"]
    assert out["eligible"].all()


def test_the_ranking_does_not_undo_the_gate():
    """`tx.score` used to open with `df["eligible"] = True`."""
    f = _frame([1.0, 5.0, 900.0])
    f["dependency_surface"] = [9.0, 9.0, 1.0]
    f["structural_transparency"] = [0.1, 0.1, 1.0]
    marked, rep = rs.acceptance_set(f, acceptance=10.0)
    assert not marked.loc[2, "eligible"]

    ranked = tx.score(marked, tx.Preferences())
    assert not ranked.loc[2, "eligible"], (
        "score() overwrote the Rashomon set membership it was handed")
    assert "acceptance" in ranked.loc[2, "ineligible_reason"]
    # And the excluded row is not the one the page would present first.
    assert ranked.sort_values("overall_score", ascending=False).iloc[0].eligible


def test_score_still_works_on_a_frame_that_was_never_gated():
    ranked = tx.score(_frame([1.0, 2.0]), tx.Preferences())
    assert ranked["eligible"].all()
