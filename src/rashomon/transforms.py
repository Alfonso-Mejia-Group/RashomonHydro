"""Moving averages, and the embargo that keeps them from leaking.

These two belong in one file because they are one decision. A moving average
is a window, and a window near a split boundary reaches across it; the
embargo is the width of that reach. Shipping the transform without the
embargo would be shipping a leak, which is why `rashomon.cli` ran without
transformations at all until both could be done together.

What leaks, and what does not
-----------------------------
A RIGHT-aligned average at time t covers (t - ma, t]. It is causal: it
reaches backward only. A training row cannot see the future through it, and
a test row reaching back into the training period is seeing data an operator
would genuinely have. Nothing is embargoed.

A CENTRE-aligned average at time t covers (t - ma/2, t + ma/2). A training
row within ma/2 of the boundary therefore contains observations from the far
side. This is not a theoretical worry -- the reservoir pipeline measured it
with a step-function marker and found exactly ma/2 hours of pre-boundary rows
carrying post-boundary values, 36 h at ma=72 and 168 h at ma=336.
`test_embargo.py` reproduces that measurement against this implementation.

Interpolation adds to it regardless of alignment. Filling gaps is
bidirectional: a hole just before a boundary can be filled from a reading
just after it. So the gap limit is added to every embargo, centred or not.

Why the averages are computed before the split
----------------------------------------------
They are taken over PREDICTORS ONLY, never the target. Smoothing an input
over the whole record and then splitting does not move any information about
the predictand across the boundary, and recomputing per partition would
instead introduce an artefact at every edge. The target is never averaged
here, and `add_moving_averages` refuses to.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

#: Reused rather than rewritten. A second implementation of a rolling mean is
#: a second set of edge cases, and this one is already tested against the R
#: original and handles gaps by DURATION rather than by row count.
from .rcompat import roll_mean_time


def ma_tag(ma, align: str) -> str:
    """The label a moving-average column and its feature set both carry.

    One definition, because there used to be two: the column suffix and the
    group label were formatted separately a few lines apart, and anything
    reading a name back had to guess which it was looking at. The guess is
    what let `distinct_sensors` miss every engineered column in the record
    -- it stripped a bare `_ma`, and nothing has been named that since this
    function started writing the window and the alignment into the tag.
    """
    return f"ma{int(ma)}{align[0]}"


#: The inverse of `ma_tag`, anchored so it can only match at the end of a
#: name. Used ONLY as a fallback: `expand` records where each column actually
#: came from, and that record beats any rule read off a string.
MA_TAG_RE = re.compile(r"_ma\d+[a-z]$")

#: Suffixes older pipelines appended without recording a provenance map.
#: Kept so a feature list from before `expand` existed still folds.
LEGACY_SUFFIXES = ("_ma", "_sin", "_cos")


def strip_engineered(name: str) -> str:
    """`TA_ma24r` -> `TA`; anything this module did not name, unchanged.

    Returns the name itself when nothing is stripped, so a caller can tell
    "folded" from "left alone" without a second rule.
    """
    m = MA_TAG_RE.search(name)
    if m and m.start() > 0:
        return name[:m.start()]
    for suffix in LEGACY_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return name


def step_hours(when: pd.Series) -> float:
    """The record's sampling step, in hours, from the data itself.

    Taken as the median difference rather than assumed to be one hour: the
    appliances example samples every ten minutes, and a window specified in
    hours has to mean the same duration either way.
    """
    d = pd.DatetimeIndex(pd.Series(when).dropna()).to_series().diff().dropna()
    if d.empty:
        return 1.0
    return max(float(d.median().total_seconds()) / 3600.0, 1e-9)


def embargo_hours(ma_windows, aligns, interp_max_gap_hours: float = 0.0) -> float:
    """Hours to drop before a boundary so no row can see across it.

    Taken as the WORST case over every (window, alignment) pair the manifest
    declares, because every candidate is scored on the same rows. Embargoing
    per candidate would hand the narrow-window candidates more evaluation
    data than the wide-window ones, and candidates ranked against each other
    on different evidence are not ranked at all.
    """
    worst = 0.0
    for ma in (ma_windows or [0]):
        for align in (aligns or ["right"]):
            reach = (float(ma) / 2.0) if align == "center" else 0.0
            worst = max(worst, reach)
    return worst + float(interp_max_gap_hours or 0.0)


def add_moving_averages(frame: pd.DataFrame, date_col: str,
                        cols: list[str], ma: float, align: str,
                        target: str | None = None,
                        min_frac: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """Append one `<col>_ma{ma}{align}` per input column.

    Returns the frame and the names of the columns added. The target is
    excluded even if it is named in `cols`: averaging the predictand and
    feeding it back as an input is the leak that no embargo can repair, and
    it is cheap to make impossible here rather than remember everywhere.
    """
    out = frame.copy()
    sh = step_hours(out[date_col])

    # roll_mean_time's `hours` argument is a SAMPLE COUNT, not a duration --
    # it reproduces zoo::rollapply's width, with step_hours converting
    # samples to a span of (width - 1) * step_hours. On the reservoir record
    # the step is exactly one hour, so the distinction is invisible there and
    # the two readings agree by coincidence.
    #
    # They do not agree anywhere else. The appliances record samples every
    # ten minutes, so passing a window of 24 asks for 24 SAMPLES -- four
    # hours -- while the manifest says 24 hours and every label, every
    # embargo and every write-up would say so too. Measured with a
    # step-function marker: a nominal 24-hour centred window leaked 2 h
    # instead of 12. Six times too narrow, and nothing about the output would
    # have looked wrong.
    width = max(1, int(round(float(ma) / sh)))

    added: list[str] = []
    tag = "_" + ma_tag(ma, align)
    for c in cols:
        if c == target or c not in out.columns:
            continue
        name = f"{c}{tag}"
        out[name] = roll_mean_time(
            out[c], out[date_col], width, align=align,
            step_hours=sh, min_frac=min_frac).to_numpy()
        added.append(name)
    return out, added


def apply_embargo(frame: pd.DataFrame, date_col: str,
                  boundary: pd.Timestamp, hours: float) -> pd.DataFrame:
    """Drop rows in the `hours` immediately BEFORE `boundary`.

    The earlier partition gives up its last stretch, not the later one. The
    later partition is what the model is being judged on, and shortening it
    would both weaken the test and hand away the rows nearest the boundary --
    which are the ones a model fitted up to that boundary should handle best.
    """
    if not hours:
        return frame
    cut = boundary - pd.Timedelta(hours=float(hours))
    return frame[frame[date_col] < cut]


def expand(frame: pd.DataFrame, date_col: str,
           groups: dict[str, list[str]], transformations: dict,
           target: str | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Add every declared moving average once, and fan the feature sets out.

    Returns the widened frame and a new group map, one entry per
    (feature set x window x alignment) plus the untransformed original.

    Each (column, window, alignment) is computed ONCE over the whole record
    and shared by every feature set that uses it. Doing it per set instead
    would recompute the same rolling mean up to eight times on the reservoir
    example, where the sets overlap heavily.

    The raw set is kept. "No smoothing" is a real candidate, and a framework
    that only ever offers smoothed inputs has decided something on the user's
    behalf.
    """
    windows = transformations.get("moving_average_hours") or []
    aligns = transformations.get("alignment") or ["right"]
    if not windows:
        frame.attrs = dict(frame.attrs)
        frame.attrs.setdefault("feature_origins", {})
        return frame, dict(groups)

    every = sorted({c for cols in groups.values() for c in cols
                    if c != target and c in frame.columns})

    out = frame
    # (ma, align) -> {source column: new column}
    made: dict[tuple, dict[str, str]] = {}
    for ma in windows:
        for align in aligns:
            out, added = add_moving_averages(
                out, date_col, every, ma, align, target=target)
            made[(ma, align)] = dict(zip(
                [c for c in every if c in frame.columns], added))

    # Where every engineered column came from, recorded rather than inferred.
    # The naming convention is this module's own, so a rule that reads it back
    # off the string would usually work -- but "usually" is how a sensor
    # genuinely named `pump_ma12r` gets folded into a `pump` that does not
    # exist. The map is authoritative; `strip_engineered` is the fallback for
    # feature lists that arrive without one.
    origins: dict[str, str] = {}
    for mapping in made.values():
        for source, new in mapping.items():
            origins[new] = source
    out.attrs = dict(out.attrs)
    out.attrs["feature_origins"] = origins

    expanded: dict[str, list[str]] = {g: list(cols) for g, cols in groups.items()}
    for (ma, align), mapping in made.items():
        tag = ma_tag(ma, align)
        for g, cols in groups.items():
            extra = [mapping[c] for c in cols if c in mapping]
            if not extra:
                continue
            # Smoothed columns ALONGSIDE the raw ones: a moving average says
            # where a quantity is trending, the instantaneous reading says
            # where it is now, and a model may want both.
            expanded[f"{g}+{tag}"] = list(cols) + extra
    return out, expanded
