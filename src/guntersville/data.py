"""Load and preprocess the Guntersville source series.

This is a statement-for-statement port of the preprocessing block shared by
GuntersvilleReconstruction.R, GuntersvillePrediction.R and
ReconstructionValidation.R.  Deviations are impossible to avoid in two places
and are flagged with ``PARITY`` comments.

The R comment block justifying pre-split imputation is reproduced in
``preprocess_all``'s docstring so the rationale travels with the code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from rashomon.rcompat import (
    cfs_to_cms,
    degf_to_degc,
    ft_to_m,
    inch_to_cm,
    mdy_hm,
    mph_to_ms,
    na_approx,
)


# --------------------------------------------------------------------------- #
# Individual series
# --------------------------------------------------------------------------- #

def load_tw(path: Path) -> pd.DataFrame:
    """Guntersville Taildeck water temperature -- the target variable.

    R::
        Guntersville_TW_data %>%
          mutate(date = mdy_hm(date, tz="America/Chicago")) %>%
          mutate(TW = NISTdegFtOdegC(TW)) %>% na.omit()
    """
    raw = pd.read_csv(path)
    out = pd.DataFrame({
        "date": mdy_hm(raw["date"]),
        "TW": degf_to_degc(raw["TW"]),
    })
    return out.dropna().reset_index(drop=True)


def load_reservoir(path: Path) -> pd.DataFrame:
    """Reservoir series for Guntersville (GVDA1) and Wheeler (WHLA1).

    Order of operations matters and follows the R exactly:
    unit-convert everything, drop NA dates, then impute.  Total discharge is
    RECOMPUTED as turbine + spill after the zero-fill, overwriting whatever the
    source QT column held.
    """
    raw = pd.read_csv(path)
    df = pd.DataFrame({"date": mdy_hm(raw["date"])})

    for col in cfg.ELEVATION_COLS:
        df[col] = ft_to_m(raw[col])
    for col in ["GVDA1_QG", "WHLA1_QG", "GVDA1_QS", "WHLA1_QS",
                "GVDA1_QT", "WHLA1_QT", "GVDA1_QI", "WHLA1_QI",
                "GVDA1_LS", "WHLA1_LS"]:
        df[col] = cfs_to_cms(raw[col])

    df = df[df["date"].notna()].reset_index(drop=True)

    # Elevations: linear interpolation, extended to the ends (rule = 2).
    for col in cfg.ELEVATION_COLS:
        df[col] = na_approx(df[col], rule=2)

    # "For all non-natural flows, assume zero."
    for col in cfg.DISCHARGE_ZERO_FILL_COLS:
        df[col] = df[col].fillna(0.0)

    # QT = QS + QG, recomputed after the zero-fill.
    df["GVDA1_QT"] = df["GVDA1_QG"] + df["GVDA1_QS"]
    df["WHLA1_QT"] = df["WHLA1_QG"] + df["WHLA1_QS"]

    for col in cfg.FLOW_INTERP_COLS:
        df[col] = na_approx(df[col], rule=2)

    return df[["date"] + cfg.RESERVOIR_COLS]


def load_met(path: Path, pp_max: float = cfg.PP_MAX_MM_RECON) -> pd.DataFrame:
    """BFN meteorological station series.

    ``pp_max`` exists because the two R scripts disagree: the reconstruction
    script uses 101.6 mm, the prediction script a bare 4 mm.  Pass
    ``cfg.PP_MAX_MM_PRED`` to reproduce the prediction script bug-for-bug.

    PP, US and UD are deliberately NOT interpolated -- the R comment gives the
    reason: "not approximated due to discreet nature of precipitation".
    """
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "date": mdy_hm(raw["date"]),
        "TA": degf_to_degc(raw["TA"]),
        "TD": degf_to_degc(raw["TD"]),
        "PP": inch_to_cm(raw["PP"]) * 10.0,     # inch -> cm -> mm
        "RW": raw["RW"].astype("float64"),      # already W/m2
        "US": mph_to_ms(raw["US"]),
        "UD": raw["UD"].astype("float64"),      # already degrees
    })

    df = df[df["date"].notna()].reset_index(drop=True)

    df.loc[df["RW"] > cfg.RW_MAX, "RW"] = np.nan
    df.loc[df["PP"] > pp_max, "PP"] = np.nan

    for col in ["TA", "TD", "RW"]:
        df[col] = na_approx(df[col], maxgap=cfg.INTERP_MAXGAP)

    return df[["date"] + cfg.MET_COLS]


def load_depth_temps(path: Path) -> pd.DataFrame:
    """Depth-resolved water temperatures at BFN stations 4 and 14.

    Includes the hand-written bad-data windows from the R script.  These are
    manually identified sensor excursions; they are data, not logic, so they
    live in ``_DEPTH_TEMP_BAD_WINDOWS`` rather than inline.
    """
    raw = pd.read_csv(path)
    df = pd.DataFrame({"date": mdy_hm(raw["date"])})
    for col in raw.columns:
        if col != "date":
            df[col] = degf_to_degc(raw[col])

    df = df[df["date"].notna()].reset_index(drop=True)
    df = df.drop(columns=cfg.DEPTH_TEMP_DROPPED)

    # Absolute threshold: 94 degF in the source, applied AFTER conversion in R
    # (the column is already degC by then, so 94 is a degC test that never
    # fires).  PARITY: reproduced as written -- see docs/PORTING_NOTES.md.
    df.loc[df["BFN_04_seven"] > 94, "BFN_04_seven"] = np.nan

    for col, start, stop in _DEPTH_TEMP_BAD_WINDOWS:
        mask = (df["date"] > _ts(start)) & (df["date"] < _ts(stop))
        df.loc[mask, col] = np.nan

    for col in cfg.DEPTH_TEMP_INTERP_COLS:
        df[col] = na_approx(df[col], maxgap=cfg.INTERP_MAXGAP, rule=2)

    return df[["date"] + cfg.DEPTH_TEMP_COLS]


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=cfg.TZ)


# (column, window start, window end) -- manual QA/QC from the R script.
_DEPTH_TEMP_BAD_WINDOWS = [
    ("BFN_04_three", "2012-10-13 21:00", "2012-10-14 16:00"),
    ("BFN_04_three", "2011-05-09 12:00", "2011-05-11 16:00"),
    ("BFN_04_three", "2011-04-30 16:00", "2011-05-01 12:00"),
    ("BFN_04_twenty", "2015-06-22 07:00", "2015-06-23 12:00"),
    ("BFN_04_three", "2015-05-21 04:00", "2015-05-22 17:00"),
    ("BFN_04_three", "2015-08-04 10:00", "2015-08-05 12:00"),
    ("BFN_04_five", "2015-08-04 10:00", "2015-08-05 12:00"),
    ("BFN_04_seven", "2015-08-04 10:00", "2015-08-05 12:00"),
    ("BFN_04_eleven", "2015-08-04 10:00", "2015-08-05 12:00"),
    ("BFN_04_thirteen", "2015-08-04 10:00", "2015-08-05 12:00"),
    ("BFN_04_five", "2017-05-30 19:00", "2017-05-31 12:00"),
    ("BFN_04_three", "2018-04-14 10:00", "2018-04-17 13:00"),
    ("BFN_04_seven", "2018-04-17 10:00", "2018-04-23 13:00"),
    ("BFN_04_twenty", "2018-04-14 10:00", "2018-04-17 13:00"),
    ("BFN_04_seven", "2018-10-20 10:00", "2018-10-23 13:00"),
]


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #

@dataclass
class Sources:
    """The four preprocessed source frames, before merging."""
    reservoir: pd.DataFrame
    met: pd.DataFrame
    depth_temps: pd.DataFrame
    tw: pd.DataFrame


def load_sources(
    reservoir_csv: Path = cfg.RESERVOIR_CSV,
    met_csv: Path = cfg.MET_CSV,
    depth_temp_csv: Path = cfg.DEPTH_TEMP_CSV,
    tw_csv: Path = cfg.TW_CSV,
    pp_max: float = cfg.PP_MAX_MM_RECON,
) -> Sources:
    return Sources(
        reservoir=load_reservoir(reservoir_csv),
        met=load_met(met_csv, pp_max=pp_max),
        depth_temps=load_depth_temps(depth_temp_csv),
        tw=load_tw(tw_csv),
    )


def merge_sources(sources: Sources, include_depth_temps: bool = True,
                  target_join: str = "inner") -> pd.DataFrame:
    """Join the sources on date.

    ``target_join="left"`` keeps hours where every PREDICTOR is present but the
    target gage is not, leaving ``TW`` as NaN. That matters operationally: over
    2024-07-29 to 2024-08-26 the reservoir, met and depth-temperature sources
    all report 672 of 672 hours while the Taildeck gage reports 106, so an inner
    join deletes 566 hours the model could have predicted perfectly well. The
    observed target is needed to SCORE a prediction, not to make one, and an
    operational model runs whether or not the gage is reporting.

    ``"inner"`` (the default) reproduces the R, where ``merge`` is inner by
    default and ``na.omit`` follows.

    R::
        final_temp_res_met <- merge(res, met, by="date")
        final_temp_res_met <- merge(., temp, by="date")
        final_temp_res_met <- merge(., TW,   by="date")
        final_temp_res_met <- na.omit(final_temp_res_met)

    ``merge`` in R sorts by the join key, so we sort explicitly.  Column order
    is preserved because several downstream feature sets are defined by
    positional index in the original.

    A REPEATED HOUR MULTIPLIES THROUGH THESE JOINS (review M5).

    `date` is not unique. On the autumn clock change the wall-clock label
    repeats, and the loggers write it twice -- the record's own test file
    carries `11/6/2022 2:00` on two consecutive rows. Both parse to one
    instant, in lubridate and here alike, so the key is duplicated in every
    source at once.

    A join on a duplicated key is a cross product, and there are three of
    them. Two rows per source become 2*2 = 4, then 8, then 16 rows sharing a
    single timestamp, and `na.omit` does not touch them because every one is
    complete. Verified in R 4.6.2 on the record's own shape: 4 rows in,
    18 out, 16 of them at the repeated instant.

    So this is NOT a porting error -- it is what the original analysis did,
    and changing it here would silently move every parity number. It is left
    exactly as it was and reported instead, because sixteen copies of one
    hour sitting in a training frame is the kind of thing that should not
    have to be rediscovered.
    """
    out = sources.reservoir.merge(sources.met, on="date", how="inner")
    if include_depth_temps:
        out = out.merge(sources.depth_temps, on="date", how="inner")
    out = out.merge(sources.tw, on="date",
                    how="left" if target_join == "left" else "inner")
    out = out.sort_values("date").reset_index(drop=True)
    if target_join == "left":
        # Clip to the target's own span. The predictor sources run far longer
        # than the gage record -- met and depth temperatures are 15-minute data
        # covering years before it starts -- and an unclipped left join returned
        # 122,813 rows against 24,349 with a target. Those extra rows can never
        # be trained on, scored or plotted; they only slow the moving averages
        # and inflate the frame. The inner join used to clip implicitly.
        span = sources.tw["date"]
        out = out[(out["date"] >= span.min()) & (out["date"] <= span.max())]
        # Drop rows missing a PREDICTOR; keep rows missing only the target.
        predictors = [c for c in out.columns if c not in ("date", cfg.TARGET)]
        return _warn_repeated_instants(
            out.dropna(subset=predictors).reset_index(drop=True))
    return _warn_repeated_instants(out.dropna().reset_index(drop=True))


def _warn_repeated_instants(out: pd.DataFrame) -> pd.DataFrame:
    """Report rows that share a timestamp, without changing any of them.

    See the fan-out note in :func:`merge_sources`. Deduplicating here would
    break parity with the R, so this only counts and says so. Returns the
    frame unchanged, and is called on the frame the caller actually gets --
    counting before `dropna` would report rows that never arrive.
    """
    extra = out["date"].duplicated()
    if not extra.any():
        return out
    worst = out.loc[out["date"].duplicated(keep=False), "date"].value_counts()
    eg = ", ".join(f"{t:%Y-%m-%d %H:%M%z} x{n}" for t, n in worst.head(3).items())
    warnings.warn(
        f"{int(extra.sum()):,} of {len(out):,} merged rows repeat a timestamp "
        f"already present ({len(worst)} instant(s) affected; worst: {eg}). "
        "This is the autumn clock change fanning out through the joins, and "
        "it matches the R -- see merge_sources. Nothing was dropped.",
        RuntimeWarning, stacklevel=3)
    return out


def preprocess_all(
    include_depth_temps: bool = True,
    pp_max: float = cfg.PP_MAX_MM_RECON,
    tz: str = None,
    si: bool = False,
    wind_vector: bool = False,
    **paths,
) -> pd.DataFrame:
    """Full preprocessing chain, returning the merged modelling frame.

    The original authors' justification for imputing before the train/test
    split, reproduced verbatim from the R:

        While preprocessing/imputation is recommended to be performed after
        test/train split, this preprocessing is standard preprocessing in the
        field of hydrology and would be performed on raw data as it is
        generated.  Interpolation is limited to maximum gaps where both a
        beginning and an end value are present.  Rules for flows are also
        standard in water resources management.  Additionally, the variables
        used can be reasonably predicted due to either reservoir control or
        long-memory process.  For this reason, we don't think this causes data
        leakage during model training.

    Column order of the result is:
        date | 14 reservoir | 6 met | 10 depth temps | TW

    Parameters
    ----------
    tz
        Timezone for the ``date`` column.  The source files are in local time
        (America/Chicago, with DST), so parsing always happens there; this only
        controls the representation afterwards.  Pass ``"UTC"`` for an
        offset-free, monotonic index.  ``None`` (default) keeps local time,
        which is what the R produced -- required for the parity checks.
    si
        Apply the remaining SI conversions (see :mod:`guntersville.units`).
        Chiefly the reservoir-storage rescale the R pipeline omitted.  Default
        ``False`` so parity results are unaffected.
    wind_vector
        Replace the circular ``UD`` with u/v wind components.  Default
        ``False`` for parity.
    """
    sources = load_sources(pp_max=pp_max, **paths)
    merged = merge_sources(sources, include_depth_temps=include_depth_temps)

    if si:
        from .units import to_si
        merged = to_si(merged)
    if wind_vector:
        from .units import wind_components
        merged = wind_components(merged)
    if tz is not None:
        merged["date"] = merged["date"].dt.tz_convert(tz)
    return merged


# --------------------------------------------------------------------------- #
# Extended record (2010-2022 plus the 2022-2024 validation period)
# --------------------------------------------------------------------------- #

def load_extended_sources(
    pp_max: float = cfg.PP_MAX_MM_RECON,
) -> Sources:
    """Concatenate the original and validation-period source files.

    The manuscript trains on 2021-07-31 to 2022-06-09 only.  The validation
    directory holds a further ~18,000 hourly target rows through 2024, which is
    roughly three times as much target data and, crucially, spans complete
    annual cycles.  That turns the seasonal-extrapolation problem documented in
    PORTING_NOTES section 3.3 into an ordinary interpolation problem, and it
    provides a temporally separate holdout so selection and evaluation need no
    longer share a test set.

    Overlapping timestamps resolve to the ORIGINAL file, which is the
    quality-controlled one.
    """
    def _join(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
        out = pd.concat([first, second], ignore_index=True)
        return (out.drop_duplicates(subset="date", keep="first")
                   .sort_values("date")
                   .reset_index(drop=True))

    return Sources(
        reservoir=_join(load_reservoir(cfg.RESERVOIR_CSV),
                        load_reservoir(cfg.VAL_RESERVOIR_CSV)),
        met=_join(load_met(cfg.MET_CSV, pp_max=pp_max),
                  load_met(cfg.VAL_MET_CSV, pp_max=pp_max)),
        depth_temps=_join(load_depth_temps(cfg.DEPTH_TEMP_CSV),
                          load_depth_temps(cfg.VAL_DEPTH_TEMP_CSV)),
        tw=_join(load_tw(cfg.TW_CSV), load_tw(cfg.VAL_TW_CSV)),
    )


def preprocess_extended(
    include_depth_temps: bool = True,
    pp_max: float = cfg.PP_MAX_MM_RECON,
    tz: str = "UTC",
    si: bool = True,
    wind_vector: bool = False,
    target_join: str = "inner",
) -> pd.DataFrame:
    """The full modelling frame over the extended record.

    Defaults differ from :func:`preprocess_all`: UTC and SI, because the
    extended record is used for the new analysis rather than for reproducing the
    original results.
    """
    sources = load_extended_sources(pp_max=pp_max)
    merged = merge_sources(sources, include_depth_temps=include_depth_temps,
                           target_join=target_join)
    if si:
        from .units import to_si
        merged = to_si(merged)
    if wind_vector:
        from .units import wind_components
        merged = wind_components(merged)
    if tz is not None:
        merged["date"] = merged["date"].dt.tz_convert(tz)
    return merged
