"""Load the NCEP weather store into tidy tables.

Layout written by ``scripts/00_retrieve_gfs_forecast.py``::

    data/weather/<model>/<site>/<variable>/<year>/<month>/<YYYYMMDDHH>/data.parquet

Two models are stored at the same point (34.7042 N, 87.1184 W -> GFS cell
34.75 N, 87.00 W):

* ``gfs``  -- forecasts, hourly leads to 120 h (dswrf 3-hourly from f003).
* ``gdas`` -- the assimilated analysis, taken as f000-f005 from each 6-hourly
  cycle so consecutive cycles tile the timeline hourly.  This is the historical
  record: using it instead of the station keeps the training features on the
  same model, grid and point as the forecasts.

Variable names map onto the observation-series names used by the models::

    t2m   -> TA   2 m air temperature        (degC)
    d2m   -> TD   2 m dewpoint temperature   (degC)
    dswrf -> RW   downward shortwave flux    (W/m2, time-averaged -- see below)

Irregularities the loader absorbs:

* The value column is named per-variable: ``value_c`` for the temperatures,
  ``value_wm2`` for radiation.
* Lead resolution is not guaranteed constant across an archive, so nothing here
  assumes a fixed step.
* DSWRF is a time-average whose window RESETS every 6 hours, so raw values are
  not comparable across leads.  See :func:`deaccumulate_flux`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from . import config as cfg

#: archive variable -> (observation-series name, value column, unit)
GFS_VARIABLES = {
    "t2m": ("TA", "value_c", "degC"),
    "d2m": ("TD", "value_c", "degC"),
    "dswrf": ("RW", "value_wm2", "W/m2"),
}

_KEEP = ["analysis_time", "lead_hour", "valid_time"]

#: DSWRF's averaging bucket length, in hours.  NCEP resets the accumulation at
#: every multiple of this.
FLUX_BUCKET_HOURS = 6


def variable_dir(variable: str, model: str = "gfs",
                 root: Path = None, site: str = None) -> Path:
    root = Path(root or cfg.WEATHER_DIR)
    site = site or cfg.SITE_ID
    return root / model / site / variable


def load_variable(variable: str, model: str = "gfs",
                  root: Path = None, site: str = None) -> pd.DataFrame:
    """Read every cycle for one variable into a long frame.

    Uses a single pyarrow dataset scan over the directory tree rather than
    opening each of several thousand files individually.
    """
    obs_name, value_col, _unit = GFS_VARIABLES[variable]
    base = variable_dir(variable, model=model, root=root, site=site)
    if not base.exists():
        raise FileNotFoundError(f"missing weather directory: {base}")

    dataset = ds.dataset(base, format="parquet", partitioning=None,
                         exclude_invalid_files=True)
    df = dataset.to_table(columns=_KEEP + [value_col]).to_pandas()
    return df.rename(columns={value_col: "value"}).assign(variable=obs_name)


def consolidate(model: str = "gfs", root: Path = None, site: str = None,
                tz: str = cfg.TZ) -> pd.DataFrame:
    """One wide frame keyed by (analysis_time, lead_hour, valid_time).

    Times are converted from UTC to ``tz`` so they align with the observation
    series, which are all local.  Columns take the observation-series names
    (TA/TD/RW) so forecast and observed frames are interchangeable downstream.
    """
    frames = []
    for variable in GFS_VARIABLES:
        try:
            frames.append(load_variable(variable, model=model, root=root, site=site))
        except FileNotFoundError:
            continue
    if not frames:
        raise FileNotFoundError(f"no weather variables found for model={model!r}")

    long = pd.concat(frames, ignore_index=True)
    for col in ("analysis_time", "valid_time"):
        long[col] = pd.to_datetime(long[col], utc=True).dt.tz_convert(tz)

    return (long
            .pivot_table(index=_KEEP, columns="variable", values="value",
                         aggfunc="first")
            .reset_index()
            .rename_axis(columns=None)
            .sort_values(["analysis_time", "lead_hour"])
            .reset_index(drop=True))


def build(model: str = "gfs", out_path: Path = None, **kwargs) -> Path:
    """Consolidate and write ``data/interim/<model>_<site>.parquet``."""
    site = kwargs.get("site") or cfg.SITE_ID
    out_path = Path(out_path or (cfg.INTERIM_DIR / f"{model}_{site}.parquet"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    consolidate(model=model, **kwargs).to_parquet(out_path, index=False)
    return out_path


def load(model: str = "gfs", path: Path = None, rebuild: bool = False,
         **kwargs) -> pd.DataFrame:
    """Read the consolidated archive for ``model``, building it if needed.

    The cache is written in whatever timezone it was BUILT with (``cfg.TZ`` by
    default, America/Chicago), so the ``tz`` argument has to be applied on the
    way out as well -- it previously reached :func:`build` only, and a plain
    cache read returned Chicago times whatever the caller asked for.

    That silence was expensive. ``lead_resolved_frame(tz="UTC")`` received local
    times, so a GFS 18Z cycle appeared at hour 12 in winter and hour 13 in
    summer, and the forecast bench's origin filter -- ``hour % 6 == 0``, written
    for UTC cycle hours -- kept the CST cycles and discarded every CDT one.
    1,788 of 3,020 cycles were dropped, the loss falling entirely inside
    daylight saving time, which is why it looked like a contiguous data hole
    from March to November rather than a bug.
    """
    site = kwargs.get("site") or cfg.SITE_ID
    path = Path(path or (cfg.INTERIM_DIR / f"{model}_{site}.parquet"))
    if rebuild or not path.exists():
        build(model=model, out_path=path, **kwargs)
    df = pd.read_parquet(path)

    tz = kwargs.get("tz", cfg.TZ)
    for col in ("analysis_time", "valid_time"):
        if col in df.columns:
            ser = df[col]
            ser = (ser.dt.tz_localize("UTC") if ser.dt.tz is None
                   else ser)
            df[col] = ser.dt.tz_convert(tz)
    return df


# --------------------------------------------------------------------------- #
# Radiation: de-accumulation
# --------------------------------------------------------------------------- #

def deaccumulate_flux(frame: pd.DataFrame, column: str = "RW",
                      bucket: int = FLUX_BUCKET_HOURS) -> pd.DataFrame:
    """Convert NCEP's reset-every-6-hours DSWRF averages into true 3-h means.

    DSWRF in the 0.25 deg products is a mean over the interval from the start of
    the current bucket to the valid time, and the bucket restarts every 6 hours.
    So within one cycle::

        f003 -> mean over (0, 3]      f006 -> mean over (0, 6]
        f009 -> mean over (6, 9]      f012 -> mean over (6, 12]

    The ``f006``-type values therefore span 6 hours, not 3, and mixing them with
    the ``f003``-type values compares different averaging windows.  The second
    half is recovered by differencing::

        mean(3, 6] = 2 * mean(0, 6] - mean(0, 3]

    **The original R pipeline did not do this**, so its ``RW`` series alternates
    3-hour and 6-hour windows with lead time.  Because ``RW`` enters the models
    through a long moving average the practical effect is modest, but it is a
    real inconsistency in a variable the paper treats as a heat-budget input.

    Returns the frame with ``column`` replaced by the interval mean, and adds
    ``<column>_window_hours`` recording the interval each value now covers.
    Rows whose partner lead is missing are left as-is and flagged by the window
    column, so nothing is silently fabricated.
    """
    out = frame.copy()
    lead = out["lead_hour"].to_numpy()

    # Offset within the bucket: 0 means this lead closes a full bucket.
    offset = lead % bucket
    closes_bucket = (offset == 0) & (lead > 0)

    # Look up the value at lead-3 within the same cycle.
    half = bucket // 2
    key = ["analysis_time"] if "analysis_time" in out.columns else []
    prior = out[key + ["lead_hour", column]].copy()
    prior["lead_hour"] = prior["lead_hour"] + half
    prior = prior.rename(columns={column: "_prior"})

    merged = out.merge(prior, on=key + ["lead_hour"], how="left")

    corrected = merged[column].to_numpy(dtype="float64").copy()
    prior_vals = merged["_prior"].to_numpy(dtype="float64")

    ratio = bucket / half                      # 2.0 for a 6 h bucket
    fix = closes_bucket & np.isfinite(prior_vals)
    corrected[fix] = ratio * corrected[fix] - prior_vals[fix]

    window = np.full(len(out), float(half))
    window[closes_bucket & ~np.isfinite(prior_vals)] = float(bucket)

    out[column] = corrected
    out[f"{column}_window_hours"] = window
    return out


# --------------------------------------------------------------------------- #
# Slicing
# --------------------------------------------------------------------------- #

def leadtime_slice(wide: pd.DataFrame, lead_min: int, lead_max: int) -> pd.DataFrame:
    """A temporally-continuous series built from one lead-time band.

    This is the construction the paper's Figure 6 describes: take the same lead
    window from every cycle and stitch the pieces together, so a model trained on
    it sees forecasts carrying the bias characteristic of that lead range.

    Where cycles overlap at a valid time the most recent analysis wins, which is
    what an operational system would have had in hand.  ``groupby(...).last()``
    is deliberately avoided -- it returns the last non-null value per column
    independently, which can silently mix analyses within a row.
    """
    band = wide[(wide.lead_hour >= lead_min) & (wide.lead_hour <= lead_max)]
    band = band.sort_values(["valid_time", "analysis_time"])
    return (band.groupby("valid_time", as_index=False).tail(1)
                .sort_values("valid_time")
                .reset_index(drop=True))


def analysis_series(model: str = "gdas", wide: pd.DataFrame = None,
                    deaccumulate: bool = True, **kwargs) -> pd.DataFrame:
    """The continuous historical record, as a plain ``date``-indexed frame.

    For GDAS this stitches f000-f005 from consecutive cycles into an hourly
    series.  The result carries the same column names as the observed station
    frame (``date``, ``TA``, ``TD``, ``RW``), so it can be substituted for it.
    """
    wide = load(model=model, **kwargs) if wide is None else wide
    if deaccumulate and "RW" in wide.columns:
        wide = deaccumulate_flux(wide)
    series = leadtime_slice(wide, 0, FLUX_BUCKET_HOURS - 1)
    keep = ["valid_time"] + [c for c in ("TA", "TD", "RW") if c in series.columns]
    return (series[keep]
            .rename(columns={"valid_time": "date"})
            .sort_values("date")
            .reset_index(drop=True))


def cycle_coverage(wide: pd.DataFrame) -> pd.DataFrame:
    """Per-cycle diagnostics: lead count, range, and the step sizes present.

    Worth running before modelling -- an archive is not guaranteed to sit on a
    uniform lead grid.
    """
    def describe(g: pd.DataFrame) -> pd.Series:
        leads = np.sort(g.lead_hour.to_numpy())
        steps = np.unique(np.diff(leads)) if len(leads) > 1 else np.array([])
        return pd.Series({
            "n_leads": len(leads),
            "lead_min": leads.min() if len(leads) else np.nan,
            "lead_max": leads.max() if len(leads) else np.nan,
            "steps": ",".join(str(int(s)) for s in steps),
        })

    return (wide.groupby("analysis_time")
                .apply(describe, include_groups=False)
                .reset_index())


def lead_resolved_frame(horizon_hours: int = None, model: str = "gfs",
                        tz: str = "UTC", deaccumulate: bool = True,
                        rebuild: bool = False, require_target: bool = True,
                        **kwargs) -> pd.DataFrame:
    """The frame the forecast architectures consume.

    One row per ``(analysis_time, lead_hour)`` carrying the forecast forcing at
    that lead and the observation that verifies it:

        analysis_time  lead_hour  valid_time  TA  TD  RW  TW

    This is the join that makes the forecast task a forecast task. Every other
    frame in the project is indexed by valid time alone, which cannot express
    "what did we think, at this lead, about this hour" -- and without that there
    is no lead dimension to resolve skill against.

    ``TA``/``TD``/``RW`` come from the GFS archive, so they carry the forecast's
    own error, growing with lead. ``TW`` comes from the gage. Training on this
    frame is therefore training a bias correction against real forecast inputs,
    which is the whole point of extracting the archive rather than reusing
    observations.

    ``require_target`` inner-joins on the observation, which is what scoring
    needs. Set it False to keep rows the gage never covered -- useful for
    issuing forecasts over a period with no verification yet.
    """
    wide = load(model=model, rebuild=rebuild, tz=tz, **kwargs)
    if deaccumulate and "RW" in wide.columns:
        wide = deaccumulate_flux(wide)
    if horizon_hours is not None:
        wide = wide[wide["lead_hour"] <= int(horizon_hours)]

    from . import data as gdata
    obs = gdata.preprocess_extended(tz=tz)[["date", cfg.TARGET]]

    out = wide.merge(obs, left_on="valid_time", right_on="date",
                     how="inner" if require_target else "left")
    out = out.drop(columns=["date"], errors="ignore")

    # The observation at each row's OWN issue time, attached here because it has
    # to be resolved against the whole record. Downstream the frame is sliced to
    # a single origin, whose rows span t0+3h .. t0+384h and so do not contain t0
    # itself -- a lookup made at that point finds nothing.
    #
    # Reading it off the smallest lead present is not a substitute: RW is a
    # deaccumulated flux and undefined at lead 0, so every lead-0 row is dropped
    # by the forcing dropna and the smallest surviving lead is 3. An anchor taken
    # from there is the observation three hours AFTER issue -- not known at issue
    # time, and therefore not a forecast.
    at_time = (obs.dropna(subset=[cfg.TARGET])
               .drop_duplicates("date")
               .set_index("date")[cfg.TARGET])
    out["anchor_obs"] = out["analysis_time"].map(at_time)

    return out.sort_values(["analysis_time", "lead_hour"]).reset_index(drop=True)
