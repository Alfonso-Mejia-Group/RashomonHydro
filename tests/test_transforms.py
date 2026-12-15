"""Moving averages and the embargo.

Every test here corresponds to a bug that actually happened, not to a
hypothetical. The window-units test in particular guards a failure that was
invisible on this project's own data and silently wrong on everyone else's.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import transforms as tf

TZ = "UTC"
BOUNDARY = pd.Timestamp("2023-07-01", tz=TZ)


def marker_frame(step_minutes: int = 60, days: int = 60) -> pd.DataFrame:
    """A clean series carrying a step function at the boundary."""
    idx = pd.date_range(BOUNDARY - pd.Timedelta(days=days),
                        BOUNDARY + pd.Timedelta(days=days),
                        freq=f"{step_minutes}min", tz=TZ)
    return pd.DataFrame({
        "date": idx,
        "marker": (idx >= BOUNDARY).astype(float),
        "target": np.linspace(0, 1, len(idx)),
    })


def leak_hours(frame: pd.DataFrame, col: str) -> float:
    """How far back from the boundary a non-zero average reaches.

    A pre-boundary row whose average of a 0-before/1-after marker is above
    zero has, demonstrably, read across the boundary. No interpretation.
    """
    pre = frame[frame.date < BOUNDARY]
    hit = pre[pre[col].fillna(0) > 1e-12]
    if hit.empty:
        return 0.0
    return float((BOUNDARY - hit.date.min()).total_seconds() / 3600.0)


# --------------------------------------------------------------------------- #
# Window units
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("step_minutes,ma_hours,expected_leak", [
    (60, 72, 36.0),     # hourly, the reservoir's own case
    (60, 336, 168.0),
    (10, 24, 12.0),     # ten-minute: the case that was six times too narrow
    (30, 48, 24.0),
])
def test_window_is_a_duration_not_a_sample_count(step_minutes, ma_hours,
                                                 expected_leak):
    """A window of N hours must span N hours at any sampling rate.

    REGRESSION. roll_mean_time's `hours` argument is a SAMPLE COUNT, and the
    caller passed the manifest's hours straight into it. On an hourly record
    the two coincide and nothing looks wrong; at ten-minute sampling a
    nominal 24-hour window spanned four hours, while the manifest, the column
    label, the embargo and any write-up all said 24.
    """
    frame = marker_frame(step_minutes=step_minutes, days=40)
    out, added = tf.add_moving_averages(frame, "date", ["marker"],
                                        ma_hours, "center", target="target")
    assert leak_hours(out, added[0]) == pytest.approx(expected_leak, abs=1.0)


def test_step_hours_reads_the_record():
    assert tf.step_hours(marker_frame(60).date) == pytest.approx(1.0)
    assert tf.step_hours(marker_frame(10).date) == pytest.approx(1 / 6)


# --------------------------------------------------------------------------- #
# The embargo
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("ma", [72, 336])
def test_centred_window_leaks_exactly_half_its_span(ma):
    frame = marker_frame()
    out, added = tf.add_moving_averages(frame, "date", ["marker"], ma,
                                        "center", target="target")
    assert leak_hours(out, added[0]) == pytest.approx(ma / 2, abs=1.0)


@pytest.mark.parametrize("ma", [72, 336])
def test_right_aligned_window_is_causal(ma):
    """A causal window reaches backward only, so it needs no embargo."""
    frame = marker_frame()
    out, added = tf.add_moving_averages(frame, "date", ["marker"], ma,
                                        "right", target="target")
    assert leak_hours(out, added[0]) == 0.0
    assert tf.embargo_hours([ma], ["right"], 0) == 0


@pytest.mark.parametrize("ma", [72, 336])
def test_embargo_removes_the_leak_entirely(ma):
    frame = marker_frame()
    out, added = tf.add_moving_averages(frame, "date", ["marker"], ma,
                                        "center", target="target")
    emb = tf.embargo_hours([ma], ["center"], 0)
    kept = tf.apply_embargo(out, "date", BOUNDARY, emb)
    assert leak_hours(kept, added[0]) == 0.0


def test_embargo_is_the_worst_case_over_declared_pairs():
    """Not per candidate: all candidates are scored on the same rows."""
    assert tf.embargo_hours([72, 336], ["right", "center"], 12) == 168 + 12
    assert tf.embargo_hours([72], ["right"], 12) == 12       # gap only
    assert tf.embargo_hours([72], ["center"], 0) == 36


def test_interpolation_gap_applies_whatever_the_alignment():
    """Filling a gap is bidirectional, so a causal window still needs it."""
    assert tf.embargo_hours([24], ["right"], 6) == 6


def test_apply_embargo_takes_from_the_earlier_side():
    frame = marker_frame()
    before_later = int((frame.date >= BOUNDARY).sum())
    before_earlier = int((frame.date < BOUNDARY).sum())
    kept = tf.apply_embargo(frame, "date", BOUNDARY, 24)
    assert kept.date.max() < BOUNDARY - pd.Timedelta(hours=23)
    # It takes the embargo out of the EARLIER side, one row per hour.
    assert len(kept) == before_earlier - 24
    # ...and does not touch the frame it was handed. The counts have to be
    # taken BEFORE the call to mean anything: this line used to compare an
    # expression with itself and could not fail (review M1).
    assert int((frame.date >= BOUNDARY).sum()) == before_later
    assert int((frame.date < BOUNDARY).sum()) == before_earlier


# --------------------------------------------------------------------------- #
# The target
# --------------------------------------------------------------------------- #

def test_target_is_never_averaged():
    """Averaging the predictand and feeding it back is the leak no embargo
    repairs, so it is made impossible rather than remembered."""
    frame = marker_frame()
    _, added = tf.add_moving_averages(frame, "date", ["marker", "target"],
                                      72, "right", target="target")
    assert all("target" not in a for a in added)
    assert added == ["marker_ma72r"]


# --------------------------------------------------------------------------- #
# expand()
# --------------------------------------------------------------------------- #

def test_expand_keeps_the_untransformed_set():
    """'No smoothing' is a real candidate."""
    frame = marker_frame()
    groups = {"only": ["marker"]}
    out, expanded = tf.expand(frame, "date", groups,
                              {"moving_average_hours": [24],
                               "alignment": ["right"]}, target="target")
    assert "only" in expanded
    assert expanded["only"] == ["marker"]
    assert any(k.startswith("only+ma") for k in expanded)


def test_expand_returns_a_frame_holding_the_columns_it_names():
    """REGRESSION. An early version computed the averages on a copy and
    threw the copy away, handing callers column names that did not exist."""
    frame = marker_frame()
    out, expanded = tf.expand(frame, "date", {"only": ["marker"]},
                              {"moving_average_hours": [24, 48],
                               "alignment": ["right", "center"]},
                              target="target")
    for cols in expanded.values():
        for c in cols:
            assert c in out.columns, f"{c} named but absent from the frame"


def test_expand_with_no_transformations_is_a_passthrough():
    frame = marker_frame()
    groups = {"only": ["marker"]}
    out, expanded = tf.expand(frame, "date", groups, {}, target="target")
    assert expanded == groups
    assert out is frame


# --------------------------------------------------------------------------- #
# Two implementations of the same gap
#
# `11_export_dashboard_data.embargo_hours` predates the one in transforms.py and
# is written per (window, alignment) rather than as a worst case over a declared
# set. Both are in use: scripts 11 and 13 call the local one, scripts 03, 08, 09,
# 10 and `autosearch` call the library one, and every candidate in the study is
# scored on rows one of them chose. They agree today. Nothing but this test
# would say when they stopped.
#
# The duplicate is left in place deliberately. Rewriting it would mean
# regenerating the committed dashboard payload to prove the rewrite changed
# nothing, which is a larger and more easily botched operation than pinning the
# agreement.
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def export11():
    """scripts/11_export_dashboard_data.py, loaded as a module."""
    import importlib.util
    from conftest import ROOT
    path = ROOT / "scripts" / "11_export_dashboard_data.py"
    spec = importlib.util.spec_from_file_location("export11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ma", [24, 72, 168, 336])
@pytest.mark.parametrize("align", ["right", "center"])
@pytest.mark.parametrize("gap", [0, 12])
def test_the_dashboard_export_and_the_library_size_the_same_gap(export11, ma, align, gap):
    """Every window and alignment the study enumerates, both gap settings.

    `transforms.embargo_hours` takes the worst case over a LIST, so a
    single-element list is the per-pair question script 11 asks directly.
    """
    import rashomon.transforms as tfm
    from guntersville import config as cfg

    want = tfm.embargo_hours([ma], [align], gap)
    if gap == cfg.INTERP_MAXGAP:
        assert export11.embargo_hours(ma, align) == want, (
            f"ma={ma} {align}: script 11 says "
            f"{export11.embargo_hours(ma, align)}, the library says {want}")
    else:
        # Script 11 hard-codes INTERP_MAXGAP, so only that setting is
        # comparable. Asserting the library's own arithmetic here keeps the
        # parametrisation honest rather than silently skipping half of it.
        assert want == (ma / 2 if align == "center" else 0) + gap
