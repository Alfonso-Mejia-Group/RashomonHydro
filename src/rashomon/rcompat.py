"""Faithful Python equivalents of the R primitives used by the original scripts.

Every function here exists because a naive pandas/numpy equivalent differs from R
in a way that changes results.  Each one documents the specific divergence.

References:
    zoo::na.approx, zoo::rollapply, base::round, lubridate::mdy_hm
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Unit conversions (NISTunits)
# --------------------------------------------------------------------------- #
# The R scripts use NISTunits.  These are the exact factors that package applies;
# they are reproduced here rather than imported so the port has no R dependency.

FT_TO_M = 0.3048
CUFT_PER_S_TO_CUM_PER_S = 0.028316846592
INCH_TO_CM = 2.54
MPH_TO_M_PER_S = 0.44704


def degf_to_degc(x):
    """NISTunits::NISTdegFtOdegC -- (F - 32) / 1.8."""
    return (np.asarray(x, dtype="float64") - 32.0) / 1.8


def ft_to_m(x):
    """NISTunits::NISTftTOmeter."""
    return np.asarray(x, dtype="float64") * FT_TO_M


def cfs_to_cms(x):
    """NISTunits::NISTcubFtPerSecTOcubMeterPerSec."""
    return np.asarray(x, dtype="float64") * CUFT_PER_S_TO_CUM_PER_S


def inch_to_cm(x):
    """NISTunits::NISTinchTOcm."""
    return np.asarray(x, dtype="float64") * INCH_TO_CM


def mph_to_ms(x):
    """NISTunits::NISTmilePerHourTOmeterPerSec."""
    return np.asarray(x, dtype="float64") * MPH_TO_M_PER_S


# --------------------------------------------------------------------------- #
# base::round
# --------------------------------------------------------------------------- #

def r_round(x: float) -> int:
    """R's round(): banker's rounding (half to even), unlike Python's round on
    floats which is also half-to-even -- but unlike numpy.rint on some dtypes.

    Used for the 30/70 split boundary, where an off-by-one changes every metric.
    """
    return int(np.rint(np.asarray(x, dtype="float64")))


# --------------------------------------------------------------------------- #
# lubridate::mdy_hm
# --------------------------------------------------------------------------- #

#: Accepted in order. The 2-digit form is what the record actually carries;
#: the 4-digit form is what DATA.md told people to build, and a file written
#: to the documentation used to parse as nothing at all (review M2).
MDY_FORMATS = ("%m/%d/%y %H:%M", "%m/%d/%Y %H:%M")


def mdy_hm(series: pd.Series, tz: str = "America/Chicago") -> pd.Series:
    """lubridate::mdy_hm(x, tz=...) equivalent.

    Divergences handled:

    * Input is m/d/y H:M with a 2-digit year ("7/31/21 19:00").  ``%y`` maps
      00-68 -> 2000-2068, which matches R's behaviour for this data.  A
      4-digit year is accepted too; see below.
    * Times that do not exist in the tz (the 02:00 hour on the spring-forward
      date) become NaT.  The R scripts rely on exactly this -- they document
      "this only happens once per year, row is omitted" and then drop NA dates.
    * Ambiguous times (the repeated hour on fall-back) resolve to the SECOND
      (standard-time) occurrence, because that is what lubridate does -- see
      below.

    THE REPEATED AUTUMN HOUR WENT THE WRONG WAY (review M5).

    This parser used `ambiguous=True`, which in pandas means "take the DST
    reading", i.e. the FIRST of the two passes through the repeated hour, and
    the docstring here asserted that was lubridate's behaviour. It is not.
    Measured against lubridate 1.9.5 under R 4.6.2:

        mdy_hm("11/6/2022 1:00", tz="America/Chicago")
          lubridate -> 2022-11-06 01:00:00 CST   (epoch 1667718000)
          this code -> 2022-11-06 01:00:00 CDT   (epoch 1667714400)

    lubridate takes the SECOND, standard-time pass. So every row falling in
    the repeated hour was placed an hour early relative to the R this module
    exists to reproduce -- one row per autumn on the record's own test file.
    That is small, but a deliberate divergence inside `rcompat` is worse than
    the same divergence anywhere else in the port, because it is invisible to
    the parity checks built to catch exactly this.

    `ambiguous=False` selects the non-DST reading, which matches.

    What this does NOT fix: both passes through the repeated hour carry the
    same wall-clock label, so both still resolve to one instant and the
    record keeps a duplicate timestamp. lubridate does that too, and so does
    the R the loaders reproduce, so it is left alone here and reported in
    `guntersville.data.merge_sources` instead.

    TWO WAYS TO GET NaT, AND ONLY ONE OF THEM IS MEANT (review M2).

    `errors="coerce"` cannot tell "this hour does not exist in Chicago" from
    "this is not the format I was given". The first is deliberate and happens
    13 times in a 14-year file. The second meant that a CSV built to the
    documented `M/D/YYYY H:MM` -- a 4-digit year, which this parser did not
    accept -- coerced EVERY row to NaT, and the loaders then dropped every
    row as unparseable. 0 of 7,907 rows, no error, no warning.

    So the two are now separated. The format is tried in both widths; what is
    still unparsed afterwards is a format problem, not a DST one, and it is
    reported. All of it failing raises, because a file that parses to nothing
    is never what the caller wanted. Some of it failing warns with a count
    and examples, which keeps DATA.md's "rows whose date will not parse are
    dropped, deliberately" true while making it visible.

    On the four real files this is silent: 331,000 rows, 0 format failures,
    13 + 13 + 13 + 1 nonexistent local times.
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)

    blank = s.isna()
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        blank = blank | (s.astype("string").str.strip() == "")

    naive = pd.to_datetime(s, format=MDY_FORMATS[0], errors="coerce")
    for fmt in MDY_FORMATS[1:]:
        todo = naive.isna() & ~blank
        if not todo.any():
            break
        # Only the rows the first format could not take, so anything that
        # already parsed keeps the year mapping %y gave it.
        naive.loc[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")

    bad = naive.isna() & ~blank
    if bad.any():
        n, total = int(bad.sum()), int((~blank).sum())
        eg = ", ".join(repr(v) for v in s[bad].head(3))
        detail = (f"{n:,} of {total:,} dates match neither "
                  f"{MDY_FORMATS[0]!r} nor {MDY_FORMATS[1]!r}. First: {eg}")
        if n == total:
            raise ValueError(
                f"no date in this column could be parsed. {detail}\n"
                "Every row would be dropped as unparseable, which is how "
                "this used to fail silently. See docs/DATA.md.")
        warnings.warn(f"dropping unparseable dates: {detail}",
                      RuntimeWarning, stacklevel=2)

    # ambiguous=False -> the standard-time (second) pass through the
    # repeated hour, which is lubridate's choice; see the note above.
    return naive.dt.tz_localize(tz, ambiguous=False, nonexistent="NaT")


# --------------------------------------------------------------------------- #
# zoo::na.approx
# --------------------------------------------------------------------------- #

def na_approx(
    values: pd.Series | np.ndarray,
    maxgap: int | None = None,
    rule: int = 1,
) -> pd.Series:
    """zoo::na.approx(x, na.rm=FALSE, rule=..., maxgap=...).

    Two divergences from ``pandas.Series.interpolate`` that matter here:

    1. **Positional, not time-based.**  zoo interpolates over index *position*.
       The source series have missing ROWS (not just missing values), so a
       time-based interpolation would weight differently.  We therefore
       interpolate on position, exactly as R does.

    2. **maxgap is a whole-gap test, not a per-direction limit.**  zoo fills a
       run of NAs only if the ENTIRE run is <= maxgap long; pandas' ``limit=``
       fills the first ``limit`` entries of an over-long run.  We implement
       zoo's all-or-nothing rule.

    Parameters
    ----------
    rule
        1 -> leading/trailing NAs outside the observed range stay NA.
        2 -> they are filled with the nearest observed value (LOCF / NOCB).
    """
    s = pd.Series(np.asarray(values, dtype="float64")).reset_index(drop=True)
    isna = s.isna().to_numpy()
    if not isna.any():
        return s

    # zoo cannot interpolate from fewer than two observations and hands the
    # series back untouched rather than extrapolating a constant from one
    # point. `ffill().bfill()` was happy to: a column with a single reading
    # came back as that reading repeated down its whole length.
    if int((~isna).sum()) < 2:
        return s

    filled = s.interpolate(method="index", limit_area="inside")

    # RULE 2 FIRST, THEN maxgap. This ran the other way round, and the
    # `ffill().bfill()` below -- commented "rule=2 only extends the ends" --
    # fills EVERY remaining NA, including the interior runs that the maxgap
    # test had just deliberately reverted. So maxgap did nothing whenever
    # rule=2 was asked for, and the longest gaps, which are the ones it
    # exists to protect, came back as the last observed value held flat.
    #
    # On this project's own data that is `load_depth_temps`, which NaNs the
    # hand-identified bad-sensor windows and then calls exactly this
    # combination: the manual quality control was undone one line later, and
    # an offline depth sensor was handed to the bench as a frozen constant
    # that looks like a reading.
    #
    # zoo's order is the other one. `.fill_short_gaps` takes the FULLY
    # filled series -- interpolated and rule-extrapolated -- and masks back
    # to NA every run of the ORIGINAL that was longer than maxgap, the
    # leading and trailing runs included.
    if rule == 2:
        filled = filled.ffill().bfill()

    if maxgap is not None:
        # Undo any fill whose originating NA-run exceeded maxgap.
        keep = np.zeros(len(s), dtype=bool)
        for start, stop in _na_runs(isna):
            if (stop - start) <= maxgap:
                keep[start:stop] = True
        revert = isna & ~keep
        filled[revert] = np.nan

    return filled


def _na_runs(isna: np.ndarray):
    """Yield (start, stop) half-open index pairs for each maximal run of True."""
    if not isna.any():
        return
    padded = np.concatenate(([False], isna, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    for start, stop in zip(edges[0::2], edges[1::2]):
        yield int(start), int(stop)


# --------------------------------------------------------------------------- #
# zoo::rollapply
# --------------------------------------------------------------------------- #

def roll_mean_time(
    values,
    when,
    hours: int,
    align: str = "center",
    step_hours: float = 1.0,
    min_frac: float = 0.5,
):
    """Rolling mean over a fixed span of TIME, not a fixed number of rows.

    :func:`roll_mean` reproduces ``zoo::rollapply``, which counts array
    positions. That is correct only on a gap-free record. The merged record here
    has 72 holes, so a 336-row window can span 4,147 hours -- verified -- and
    46.6% of rows have a window straddling at least one hole. The average then
    silently mixes in data from the far side of an outage.

    This version selects by timestamp, so a window always covers the same
    duration however many samples fall inside it, and returns NaN when too few
    do (``min_frac`` of the samples a gap-free window would hold). On a gap-free
    record it reproduces :func:`roll_mean` exactly, which the tests check.

    Implemented with cumulative sums and ``searchsorted``: O(n log n) rather
    than the O(n * width) a per-row mask would cost, which matters at 24,349
    rows x 336 hours x four transformations.
    """
    v = np.asarray(values, dtype="float64")
    t = pd.to_datetime(pd.Series(when)).to_numpy("datetime64[ns]")
    t_h = t.astype("int64") / 3.6e12                    # hours since the epoch
    n = len(v)
    if n == 0:
        return pd.Series([], dtype="float64")

    ok = np.isfinite(v)
    filled = np.where(ok, v, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccnt = np.concatenate([[0], np.cumsum(ok.astype("int64"))])

    # Offsets chosen so that on a gap-free record the window covers exactly the
    # same rows roll_mean would take, including zoo's left-of-centre labelling
    # for an even width.
    span = (hours - 1) * step_hours
    if align == "right":
        lo_t, hi_t = t_h - span, t_h
    elif align == "left":
        lo_t, hi_t = t_h, t_h + span
    else:
        back = ((hours - 1) // 2) * step_hours
        fwd = (hours // 2) * step_hours
        lo_t, hi_t = t_h - back, t_h + fwd

    lo = np.searchsorted(t_h, lo_t - 1e-9, side="left")
    hi = np.searchsorted(t_h, hi_t + 1e-9, side="right")

    count = ccnt[hi] - ccnt[lo]
    total = csum[hi] - csum[lo]

    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(count > 0, total / np.maximum(count, 1), np.nan)

    # A window is only reported if enough of it was actually observed, and the
    # edges of the record are blanked exactly as zoo's fill=NA does.
    need = max(1, int(np.ceil(min_frac * hours)))
    out = np.where(count >= need, out, np.nan)
    if align == "right":
        out[t_h < t_h[0] + span - 1e-9] = np.nan
    elif align == "left":
        out[t_h > t_h[-1] - span + 1e-9] = np.nan
    else:
        back = ((hours - 1) // 2) * step_hours
        fwd = (hours // 2) * step_hours
        out[(t_h < t_h[0] + back - 1e-9) | (t_h > t_h[-1] - fwd + 1e-9)] = np.nan

    return pd.Series(out)


def roll_mean(
    values: pd.Series | np.ndarray,
    width: int,
    align: str = "center",
    na_rm: bool = True,
) -> pd.Series:
    """zoo::rollapply(x, width, mean, align=..., fill=NA, na.rm=na_rm).

    **The even-width alignment trap.**  For an even ``width`` with
    ``align="center"``, zoo labels the window to the LEFT of centre
    (``offset = (width - 1) %/% 2`` leading NAs) while pandas'
    ``rolling(center=True)`` labels it to the RIGHT (``width // 2`` leading
    NaNs).  Every moving-average window used by the feature search is even
    (24..336 step 24), so ignoring this shifts every engineered feature by one
    hour.  We correct it explicitly.

    ``fill=NA`` means partial windows at the edges are NOT computed, so we blank
    them after using ``min_periods=1`` to get zoo's within-window ``na.rm``.
    """
    s = pd.Series(np.asarray(values, dtype="float64")).reset_index(drop=True)
    n = len(s)
    if width > n:
        return pd.Series(np.full(n, np.nan))

    min_periods = 1 if na_rm else width

    if align == "right":
        out = s.rolling(width, min_periods=min_periods).mean()
        lead, trail = width - 1, 0
    elif align == "left":
        out = s.rolling(width, min_periods=min_periods).mean().shift(-(width - 1))
        lead, trail = 0, width - 1
    elif align == "center":
        out = s.rolling(width, center=True, min_periods=min_periods).mean()
        # zoo leading NAs = (width-1)//2; pandas leading NaNs = width//2.
        # They differ by exactly 1 when width is even -> shift left by that.
        shift = (width // 2) - ((width - 1) // 2)
        if shift:
            out = out.shift(-shift)
        lead = (width - 1) // 2
        trail = width - 1 - lead
    else:
        raise ValueError(f"unsupported align={align!r}")

    # zoo's fill=NA: no partial windows at the edges.
    if lead:
        out.iloc[:lead] = np.nan
    if trail:
        out.iloc[n - trail:] = np.nan
    return out


# --------------------------------------------------------------------------- #
# caret::createTimeSlices
# --------------------------------------------------------------------------- #

def create_time_slices(
    n: int,
    initial_window: int,
    horizon: int,
    fixed_window: bool = True,
    skip: int = 0,
):
    """caret::createTimeSlices equivalent, returning 0-based index arrays.

    caret's definition (1-based)::

        stops  <- seq(initialWindow, n - horizon, by = skip + 1)
        starts <- if (fixedWindow) stops - initialWindow + 1 else rep(1, ...)
        train  <- starts[i]:stops[i]
        test   <- (stops[i] + 1):(stops[i] + horizon)

    Note this produces ``n - horizon - initialWindow + 1`` resamples when
    ``skip = 0`` -- on the order of 1600 fits per candidate model for this
    dataset, which is the dominant cost of the original feature search.
    """
    if n - horizon < initial_window:
        return []

    stops = np.arange(initial_window, n - horizon + 1, skip + 1)
    slices = []
    for stop in stops:
        start = stop - initial_window if fixed_window else 0
        train_idx = np.arange(start, stop)          # 1-based start:stop
        test_idx = np.arange(stop, stop + horizon)  # 1-based (stop+1):(stop+horizon)
        slices.append((train_idx, test_idx))
    return slices
