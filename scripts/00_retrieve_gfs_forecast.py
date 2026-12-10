from herbie import FastHerbie

import argparse
import gc
import json
import logging
import multiprocessing as mp
import os
import tempfile
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

# Herbie's FastHerbie.xarray() calls xr.combine_nested() with the current
# coords='different' default and xarray emits a FutureWarning about that default
# changing. Our per-lead steps don't overlap, so the future change is a no-op for
# us; silence the (per-run, noisy) warning to keep the logs readable.
warnings.filterwarnings("ignore", category=FutureWarning, module="herbie")

# Herbie prints status lines containing emoji.  On a Windows console the default
# cp1252 stdout cannot encode them, and the resulting UnicodeEncodeError
# propagates out of the xarray call and fails the attempt -- observed as
#   "xarray failed: UnicodeEncodeError('charmap', '...Created directory...')"
# It only fires when Herbie creates a NEW cache directory, so it costs a wasted
# retry on the first run of every new date.  Force UTF-8 on the streams instead.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Raise the C runtime's open-file ceiling.
#
# Windows defaults to 512 stdio streams per process. One cycle opens 129 GRIB
# subsets, cfgrib holds a handle per message for the life of the Dataset, and
# a retry doubles that -- so the ceiling is reachable within a few cycles if
# anything holds on. Closing the Datasets (see process_group) is the actual
# fix; this is the margin that keeps a single slow release from poisoning a
# whole pass. 8192 is the CRT maximum.
# ctypes.cdll.msvcrt is the WRONG library: it loads the legacy msvcrt.dll,
# whose _setmaxstdio returns -1 and changes nothing, while CPython 3.11 links
# the Universal CRT. The first attempt at this failed silently for exactly that
# reason -- the ceiling stayed at 512 and the pass kept dying. Try the UCRT
# names first and verify the result rather than assuming it.
MAX_OPEN_FILES = None
if sys.platform == "win32":
    import ctypes
    for _crt in ("ucrtbase.dll", "api-ms-win-crt-stdio-l1-1-0.dll", "msvcrt.dll"):
        try:
            _lib = ctypes.CDLL(_crt)
            if _lib._setmaxstdio(8192) > 0:
                MAX_OPEN_FILES = _lib._getmaxstdio()
                break
        except (OSError, AttributeError):
            continue


########### Example #################
# Standard extraction:
# python scripts/00_retrieve_gfs_forecast.py --start "2021-01-01" --end "2025-12-31"
# Plot only (all available data; --start/--end optional):
# python scripts/00_retrieve_gfs_forecast.py --plot-only --vars t2m
# Parallel extraction:
# python scripts/00_retrieve_gfs_forecast.py --start "2021-01-01" --end "2025-12-31" --parallel --days-per-chunk 7 --max-workers 4
# Health check:
# python scripts/00_retrieve_gfs_forecast.py --check-parquet
#####################################


###############################
### Define Global Constants ###
###############################

# Site + model. SITE_ID/LAT/LON default from the environment and can be
# overridden per-run with --site/--lat/--lon (see apply_runtime_config).
SITE_ID = os.getenv("GFS_SITE_ID", "BFN")
LAT = float(os.getenv("GFS_LAT", "34.7042"))
LON = float(os.getenv("GFS_LON", "-87.1184"))

# Which NCEP model to pull. "gfs" gives the forecasts; "gdas" gives the
# assimilated analysis that initialises GFS.  Extracting the historical record
# from GDAS rather than from a station keeps the "observed" side of the study on
# the same model, grid and point as the forecasts, so a like-for-like comparison
# is possible and the feature definitions do not change between training and
# operations.  Set with --model.
MODEL = os.getenv("GFS_MODEL", "gfs")
VALID_MODELS = ("gfs", "gdas")

# Output locations, relative to the repository by default.
#
# These used to default to an absolute path on the author's machine. That is
# a bad default twice over: it works for exactly one person, and committing it
# publishes that person's username and directory layout to everyone who clones
# the repository. Neither is worth the convenience of not typing a flag.
#
# Env vars still override, which is how bulk output gets kept off the system
# drive on a machine where that matters.
# parents[1] because this lives in scripts/. It sat at the repository
# root until it was filed with the other drivers.
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
from rashomon import paths as _paths  # noqa: E402

# The weather store follows the data root, not the code root. The two
# GFS_* variables still win where they are set -- they predate this and
# point at a single directory each, which is finer-grained than a root.
_DATA = _paths.data_root(_REPO)
# BASE_DIR must agree with guntersville.config.WEATHER_DIR: this script writes
# the store that the loader reads. They disagreed until 2026-12-10, so a direct
# run with no --base-dir filled a directory nothing ever read.
BASE_DIR = os.getenv("GFS_BASE_DIR", str(_DATA / "data" / "weather"))
PLOTS_DIR = os.getenv("GFS_PLOTS_DIR", str(_DATA / "data" / "gfs" / "plots"))

# Herbie downloads and subsets GRIB into this cache. It can run to many GB, so
# it defaults outside the repository rather than inside it -- a cache in a
# working tree is a cache that eventually gets committed by accident.
TEMP_DATA_DIR = os.getenv(
    "WEATHER_TEMP_DATA",
    str(Path(tempfile.gettempdir()) / "gfs_weather_cache"))
HERBIE_CACHE_DIR = str(Path(TEMP_DATA_DIR) / "herbie_cache" / MODEL)

# GFS lead structure in pgrb2.0p25: state fields are hourly out to f120, then
# 3-hourly to f384 (16 days).  DSWRF is 3-hourly throughout and has no f000,
# because it is a time-averaged field.
#
# GFS_MAX_LEAD controls how far out we pull.  120 gives the 5-day forecast the
# operational system needs; 384 is the full GFS range, used to ask how long water
# temperature forecast skill survives -- the target has far more thermal inertia
# than air temperature, so skill may persist well past the point where the met
# forcing itself has decayed.
GFS_MAX_LEAD = int(os.getenv("GFS_MAX_LEAD", "384"))
GFS_HOURLY_LIMIT = 120        # NCEP switches to a 3-hourly grid above this


# Lead spacing below f120.  NCEP publishes hourly there and 3-hourly above, but
# every lead is a separate byte-range request, and requests -- not bandwidth --
# are the binding constraint against the mirrors.  A 3-hourly grid throughout
# costs 129 leads per cycle instead of 209.
#
# The modelling side is insensitive to the difference: the meteorological inputs
# enter through 240-hour and 648-hour moving averages, which do not resolve a
# 1-hour versus 3-hour sampling of the forcing.  Set --lead-step 1 to restore
# hourly resolution below f120.
GFS_LEAD_STEP = int(os.getenv("GFS_LEAD_STEP", "3"))


def _gfs_state_leads(max_lead: int = None, step: int = None):
    """Leads for the state fields, on the requested spacing."""
    max_lead = GFS_MAX_LEAD if max_lead is None else int(max_lead)
    step = GFS_LEAD_STEP if step is None else int(step)
    below = list(range(0, min(max_lead, GFS_HOURLY_LIMIT) + 1, step))
    above = list(range(GFS_HOURLY_LIMIT + 3, max_lead + 1, 3))
    return below + above


def _gfs_flux_leads(max_lead: int = None):
    """3-hourly from f003; f000 carries no averaged flux."""
    max_lead = GFS_MAX_LEAD if max_lead is None else int(max_lead)
    return list(range(3, max_lead + 1, 3))


FXX_DEFAULT = _gfs_state_leads()
FXX_SOLAR = _gfs_flux_leads()

# GDAS: cycles every 6h and carries short forecasts f000-f009.  To build a
# CONTINUOUS analysis-quality record we take f000..f005 from each cycle, so
# consecutive cycles tile the timeline hourly with no gaps and no overlap.
# Leads are 0-5 h, so these are analysis-quality, not really forecasts.
FXX_GDAS_STATE = range(0, 6)

# DSWRF is a time-averaged field with no f000, and its averaging window RESETS
# every 6 hours: f003 is the mean over 0-3 h and f006 the mean over 0-6 h (NOT
# 3-6 h).  Taking f003 and f006 from each 6-hourly GDAS cycle therefore tiles the
# timeline exactly once, but the f006 value must be de-accumulated to recover the
# 3-6 h mean:  mean(3-6) = 2*mean(0-6) - mean(0-3).
# We store the RAW GRIB values and record the lead, so the correction is applied
# downstream where it is reviewable (see guntersville.gfs).  The same caveat
# applies to the GFS flux series, whose windows alternate 3 h / 6 h with lead.
FXX_GDAS_FLUX = [3, 6]   # list, not tuple: FastHerbie accepts only int/list/range

# Herbie source priority. These four publish .idx sidecars, so Herbie can
# byte-range subset a single variable from them.
#
# ncar_rda is deliberately EXCLUDED: as of 2026 the data.rda.ucar.edu GFS files
# fail TLS verification here (self-signed cert in chain) AND return HTTP 403 even
# with verification disabled (the archive now requires authentication), so it is
# never a usable fallback and only produces noisy per-lead error tracebacks.
# Dates missing from all four sources (some early-2021 runs only live on RDA) are
# logged as "Dataset not available" and skipped. If RDA access is restored/
# authenticated in future, add "ncar_rda" back to this list.
# Google first as of 2026-09-23. Measured that evening, six sequential
# single-lead downloads of the same cycle from each:
#
#     aws     6/6 succeeded, mean 2.87 s/request
#     google  6/6 succeeded, mean 1.35 s/request
#
# AWS had been ~0.9 s that afternoon, so it has slowed roughly threefold under
# sustained use while Google has not. Both still serve every byte correctly --
# this is rate limiting, not absence.
PRIORITY = ["google", "aws", "nomads", "azure"]

# Concurrent byte-range requests per FastHerbie call.  Herbie's default is 50,
# and with --parallel that multiplies by the worker count: 10 workers x 50
# threads is up to 500 simultaneous requests to one mirror.  AWS throttles that,
# and a throttled download surfaces here as FileNotFoundError when cfgrib tries
# to open a file that was never written -- so the run degrades from partial
# results to total failure while reporting only "Dataset not available".
#
# Observed on the 2026-09-17 run: failure rate climbed 1% (January) -> 60%
# (March) -> 100% (May onward) as it progressed, and cycles that failed
# completely succeeded on retry once the client had been idle.  Keep the product
# of MAX_THREADS and --max-workers modest.
MAX_THREADS = int(os.getenv("GFS_MAX_THREADS", "8"))

# Minimum share of requested leads a cycle must return before it is written.
#
# This is the lesson from the 2026-09-17 run: 803 cycles were written that
# looked healthy and contained 129 of 209 leads.  Nothing flagged it, because a
# partial fetch is not an error -- FastHerbie returns what it got.  A store with
# silent holes is worse than a smaller complete one, because the gap only
# surfaces much later as a modelling artefact.
#
# Below this share the cycle is skipped and left absent, so a later pass with
# --on-exist skip retries it instead of inheriting the hole.
MIN_LEAD_COMPLETENESS = float(os.getenv("GFS_MIN_COMPLETENESS", "0.95"))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("gfs_store")


class _HerbieNoiseFilter(logging.Filter):
    """Drop Herbie's per-lead ERROR tracebacks.

    FastHerbie fans out one Herbie() per (date, fxx) across threads; when a lead
    is missing from every source it logs the swallowed exception (KeyError
    'href', a mirror 404/SSL error, etc.) at ERROR with a full traceback, then
    continues with the leads that succeeded. Those are cosmetic: our own logging
    reports the net per-run outcome ("Dataset not available", row counts). Keep
    Herbie's INFO progress lines; suppress only its ERROR-level noise.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name.startswith("herbie") and record.levelno == logging.ERROR)


for _handler in logging.getLogger().handlers:
    _handler.addFilter(_HerbieNoiseFilter())


########################
### Variable Specs   ###
########################

def k_to_c(vals):
    return (np.asarray(vals) - 273.15).astype("float32")


def id_float(vals):
    return np.asarray(vals, dtype="float32")


# All three variables live in the same GFS pgrb2.0p25 file, and a single
# inventory query can match more than one of them.  Fetching TMP and DPT
# together halves the state-field requests -- they share the 2 m
# heightAboveGround level, so cfgrib returns them as one Dataset.  DSWRF sits on
# the surface level and on a different lead set, so it stays its own fetch.
#
# A GROUP is one network fetch; its OUTPUTS are the series extracted from it.
VAR_GROUPS = [
    dict(
        name="state",
        product="pgrb2.0p25",
        queries=[":(?:TMP|DPT):2 m above ground",
                 ":TMP:2 m above ground"],
        fxx_seq=None,          # filled by refresh_lead_sets()
        outputs=[
            dict(name="t2m", picker="t2m", convert=k_to_c, value_col="value_c"),
            dict(name="d2m", picker="d2m", convert=k_to_c, value_col="value_c"),
        ],
    ),
    dict(
        name="flux",
        product="pgrb2.0p25",
        queries=[":DSWRF:surface", ":DSWRF:"],
        fxx_seq=None,
        outputs=[
            dict(name="dswrf", picker="dswrf", convert=id_float,
                 value_col="value_wm2"),
        ],
    ),
]

#: GDAS uses the same grouping with its own short analysis leads.
VAR_GROUPS_GDAS = [dict(g, outputs=list(g["outputs"])) for g in VAR_GROUPS]


def refresh_lead_sets():
    """Recompute the lead sets and push them onto the groups."""
    global FXX_DEFAULT, FXX_SOLAR
    FXX_DEFAULT = _gfs_state_leads()
    FXX_SOLAR = _gfs_flux_leads()
    for g in VAR_GROUPS:
        g["fxx_seq"] = FXX_SOLAR if g["name"] == "flux" else FXX_DEFAULT
    for g in VAR_GROUPS_GDAS:
        g["fxx_seq"] = FXX_GDAS_FLUX if g["name"] == "flux" else FXX_GDAS_STATE


def all_output_names(groups) -> list:
    return [o["name"] for g in groups for o in g["outputs"]]


# Same variables, same product and same point, pulled from the GDAS analysis so
# the historical record is consistent with the forecasts.  Only the lead sets
# differ -- see FXX_GDAS_STATE / FXX_GDAS_FLUX.
#: Model name -> the fetch groups to use for it.
MODEL_VAR_GROUPS = {
    "gfs": VAR_GROUPS,
    "gdas": VAR_GROUPS_GDAS,
}


def groups_for_model(model: str = None):
    """Fetch groups for ``model`` (defaults to the configured MODEL)."""
    return MODEL_VAR_GROUPS[(model or MODEL).lower()]


########################
### Argparse
########################

def _utc_naive(ts):
    """
    Return a UTC-naive pandas.Timestamp or DatetimeIndex.
    - If input is tz-aware, convert to UTC then drop tz.
    - If input is naive, assume UTC and leave it naive.
    """
    if isinstance(ts, (pd.DatetimeIndex, np.ndarray, list, tuple)):
        idx = pd.DatetimeIndex(ts)
        if idx.tz is not None:
            return idx.tz_convert("UTC").tz_localize(None)
        return idx

    t = pd.Timestamp(ts)
    if t.tz is not None:
        return t.tz_convert("UTC").tz_localize(None)
    return t


def _normalize_var_list(raw_items):
    items = []
    for it in (raw_items or []):
        items.extend([x.strip() for x in it.split(",") if x.strip()])
    return items


def parse_args(valid_vars):
    p = argparse.ArgumentParser(description="GFS extraction for a date range (UTC)")
    p.add_argument(
        "--start",
        required=False,
        help="Start datetime in UTC (e.g. '2021-01-01' or '2021-01-01 00:00')",
    )
    p.add_argument(
        "--end",
        required=False,
        help="End datetime in UTC (e.g. '2022-12-31' or '2022-12-31 00:00')",
    )
    p.add_argument(
        "--freq",
        default="6h",
        help=(
            "Run frequency for analysis times (default: 6h; 00/06/12/18). "
            "Use 12h for 00/12 only."
        ),
    )
    p.add_argument(
        "--vars",
        nargs="+",
        default=None,
        help=(
            f"Variables to download (choices: {', '.join(valid_vars)}). "
            "Space- or comma-separated."
        ),
    )
    p.add_argument(
        "--model",
        default=None,
        choices=list(VALID_MODELS),
        help=(
            f"NCEP model to pull (default: {MODEL}). 'gfs' = forecasts out to "
            "120 h; 'gdas' = the assimilated analysis, taken as f000-f005 from "
            "each 6-hourly cycle to tile the timeline hourly. Output is kept in "
            "separate per-model trees, so the two never collide."
        ),
    )
    p.add_argument(
        "--max-lead",
        dest="max_lead",
        type=int,
        default=None,
        help=(
            f"Maximum GFS forecast lead in hours (default: {GFS_MAX_LEAD}). "
            "State fields are hourly to f120 and 3-hourly above that; DSWRF is "
            "3-hourly throughout. Ignored for --model gdas, which uses its own "
            "short analysis leads."
        ),
    )
    p.add_argument(
        "--site",
        default=None,
        help=f"Site id label used in the output layout (default: {SITE_ID}).",
    )
    p.add_argument(
        "--lat",
        type=float,
        default=None,
        help=f"Latitude of the extraction point (default: {LAT}).",
    )
    p.add_argument(
        "--lon",
        type=float,
        default=None,
        help=f"Longitude of the extraction point (default: {LON}).",
    )
    p.add_argument(
        "--base-dir",
        dest="base_dir",
        default=None,
        help="Root directory for the parquet store (default: $GFS_BASE_DIR or built-in).",
    )
    p.add_argument(
        "--plots-dir",
        dest="plots_dir",
        default=None,
        help="Root directory for plot output (default: $GFS_PLOTS_DIR or built-in).",
    )
    p.add_argument(
        "--on-exist",
        dest="on_exist",
        choices=["overwrite", "skip"],
        default="skip",
        help="When parquet for a site/variable/run already exists: overwrite or skip (default: skip).",
    )
    p.add_argument(
        "--ignore-absent",
        action="store_true",
        help="Re-attempt cycles parked in the known-absent ledger instead of skipping them.",
    )
    p.add_argument(
        "--absent-threshold",
        type=int,
        default=ABSENT_THRESHOLD,
        help=f"Failures before a cycle is parked as absent (default: {ABSENT_THRESHOLD}).",
    )
    p.add_argument(
        "--absent-cooldown-days",
        type=int,
        default=ABSENT_COOLDOWN_DAYS,
        help=f"Days a parked cycle stays skipped before one re-check "
             f"(default: {ABSENT_COOLDOWN_DAYS}).",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Show a basic plot after extraction.",
    )
    p.add_argument(
        "--plot-only",
        action="store_true",
        help=(
            "Only plot existing parquet data; do not extract anything. "
            "--start/--end are optional here: give them to restrict plotted runs to that "
            "analysis-time window, or omit both to plot all available data."
        ),
    )
    p.add_argument(
        "--parallel",
        action="store_true",
        help="Run extraction in parallel over date chunks within this script.",
    )
    p.add_argument(
        "--days-per-chunk",
        type=int,
        default=7,
        help="Days per parallel chunk when --parallel is enabled.",
    )
    p.add_argument(
        "--min-completeness",
        dest="min_completeness",
        type=float,
        default=None,
        help=(
            f"Minimum share of requested leads a cycle must return before it "
            f"is written (default: {MIN_LEAD_COMPLETENESS}). Cycles below it are "
            "left absent so a later pass retries them, rather than writing a "
            "file with silent holes."
        ),
    )
    p.add_argument(
        "--lead-step",
        dest="lead_step",
        type=int,
        default=None,
        help=(
            f"Lead spacing in hours below f120 (default: {GFS_LEAD_STEP}). "
            "NCEP publishes hourly there; 3 costs 129 leads per cycle instead "
            "of 209. The models read the meteorology through 240 h and 648 h "
            "moving averages, which do not resolve the difference."
        ),
    )
    p.add_argument(
        "--threads",
        dest="threads",
        type=int,
        default=None,
        help=(
            f"Concurrent requests per FastHerbie call (default: {MAX_THREADS}). "
            "Multiplied by --max-workers this is the total load on one mirror; "
            "too high and the mirror throttles, which appears here as "
            "FileNotFoundError and silently lost leads."
        ),
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum number of parallel workers when --parallel is enabled.",
    )
    p.add_argument(
        "--plot-last",
        action="store_true",
        help="When --parallel is enabled, run one final plotting pass after all chunks finish.",
    )
    p.add_argument(
        "--check-parquet",
        action="store_true",
        help="Scan parquet files under the store and report which files are readable or corrupt.",
    )
    p.add_argument(
        "--check-parquet-root",
        default=None,
        help="Optional root directory to scan for parquet health checks. Defaults to BASE_DIR.",
    )
    args = p.parse_args()

    # Track whether --vars was passed explicitly so the health check can decide
    # between scanning selected variables vs. the whole store root.
    args.vars_explicit = args.vars is not None

    if args.vars is None:
        args.vars = valid_vars[:]
    else:
        args.vars = _normalize_var_list(args.vars)
        bad = [v for v in args.vars if v not in valid_vars]
        if bad:
            raise SystemExit(
                f"--vars contains unknown entries: {bad}. "
                f"Valid options are: {valid_vars}"
            )

    if args.days_per_chunk < 1:
        raise SystemExit("--days-per-chunk must be >= 1")
    if args.max_workers < 1:
        raise SystemExit("--max-workers must be >= 1")

    return args


def apply_runtime_config(*, site_id=None, lat=None, lon=None, base_dir=None,
                         plots_dir=None, model=None, max_lead=None, threads=None,
                         lead_step=None, min_completeness=None):
    """
    Apply site/point/model/output overrides to the module-level globals that the
    extraction functions read. Called once in the parent process after parsing
    args, and again inside each spawned worker (which re-imports this module and
    therefore starts from the env-var defaults).
    """
    global SITE_ID, LAT, LON, BASE_DIR, PLOTS_DIR, MODEL, HERBIE_CACHE_DIR
    global GFS_MAX_LEAD, FXX_DEFAULT, FXX_SOLAR, MAX_THREADS, GFS_LEAD_STEP
    global MIN_LEAD_COMPLETENESS
    if min_completeness is not None:
        MIN_LEAD_COMPLETENESS = float(min_completeness)
    if threads is not None:
        MAX_THREADS = int(threads)
    if lead_step is not None:
        GFS_LEAD_STEP = int(lead_step)
    if max_lead is not None:
        GFS_MAX_LEAD = int(max_lead)
    refresh_lead_sets()
    if site_id is not None:
        SITE_ID = site_id
    if lat is not None:
        LAT = float(lat)
    if lon is not None:
        LON = float(lon)
    if base_dir is not None:
        BASE_DIR = base_dir
    if plots_dir is not None:
        PLOTS_DIR = plots_dir
    if model is not None:
        model = str(model).lower()
        if model not in VALID_MODELS:
            raise SystemExit(f"--model must be one of {VALID_MODELS}, got {model!r}")
        MODEL = model
        # The cache dir is namespaced by model and was computed at import time,
        # so it has to be rebuilt whenever the model changes.
        HERBIE_CACHE_DIR = str(Path(TEMP_DATA_DIR) / "herbie_cache" / MODEL)


def build_run_context(args, var_specs):
    if args.start is None or args.end is None:
        raise ValueError("--start and --end are required unless using --check-parquet.")

    start_utc = pd.to_datetime(args.start, utc=True)
    end_utc = pd.to_datetime(args.end, utc=True)

    if pd.isna(start_utc) or pd.isna(end_utc):
        raise ValueError("Could not parse --start/--end into datetimes.")
    if end_utc < start_utc:
        raise ValueError("--end must be >= --start.")

    date_index = pd.date_range(
        start=start_utc,
        end=end_utc,
        freq=args.freq,
    )

    # Keep any group that still has a requested output in it.
    selected_specs = [g for g in var_specs
                      if any(o["name"] in args.vars for o in g["outputs"])]

    log.info(
        "Configured date range: %s to %s (freq=%s)",
        start_utc.isoformat(),
        end_utc.isoformat(),
        args.freq,
    )
    log.info("Variables selected: %s", ", ".join(args.vars))
    log.info("Model=%s site=%s lat=%s lon=%s | store=%s", MODEL, SITE_ID, LAT, LON, BASE_DIR)

    return start_utc, end_utc, date_index, selected_specs


########################
### Helper Functions ###
########################

def to_utc_index(x) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True))


def _lon_to_0360(lon: float) -> float:
    return (lon + 360.0) % 360.0


def chunk_date_range(start, end, days_per_chunk):
    start = pd.Timestamp(start, tz="UTC").normalize()
    end = pd.Timestamp(end, tz="UTC").normalize()

    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(
            cur + pd.Timedelta(days=days_per_chunk) - pd.Timedelta(days=1),
            end,
        )
        chunks.append((cur, chunk_end))
        cur = chunk_end + pd.Timedelta(days=1)
    return chunks


def _purge_herbie_cache(cache_dir: str):
    """Delete everything under the Herbie cache dir to bound peak disk usage."""
    root = Path(cache_dir)
    if not root.exists():
        return
    for child in root.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                _safe_unlink(child)
        except Exception as e:
            log.warning("Could not purge cache entry %s: %r", child, e)


def _purge_empty_subsets(cache_dir: str) -> int:
    """Delete 0-byte subset files, returning the count.

    Herbie writes the destination file before it knows the byte-range request
    succeeded, so a refused request leaves a 0-byte file behind -- and on the
    next attempt it finds that file already present and skips the download.
    One throttled request therefore becomes a permanent hole: every retry reads
    the empty file, eccodes reports "No valid message found", and the cycle is
    recorded as unavailable when the data is sitting on the mirror.

    Measured on 2026-09-23: 5,639 of 5,649 cached subsets were 0 bytes, across
    live worker directories, while single-request probes of the same cycles
    returned 500 KB of valid GRIB.
    """
    removed = 0
    try:
        for f in Path(cache_dir).rglob("subset_*"):
            try:
                if f.is_file() and f.stat().st_size == 0:
                    f.unlink()
                    removed += 1
            except OSError:
                pass
    except OSError:
        pass
    return removed


def _safe_xarray(FH: FastHerbie, queries: list[str], retries: int = 2) -> xr.Dataset | None:
    """Try multiple inventory queries; return first non-empty Dataset or None.

    Each query is retried up to `retries` times with exponential backoff to ride
    out transient source/network hiccups.
    """
    last_err = None
    for q in queries:
        for attempt in range(1, retries + 1):
            try:
                # Download concurrently, but DECODE with one thread: eccodes'
                # in-memory definitions parser is not thread-safe, and racing it
                # produces "fatal flex scanner internal error" and truncated
                # messages that surface later as FileNotFoundError.
                ds = FH.xarray(q, max_threads=1)
                if isinstance(ds, xr.Dataset) and len(ds.data_vars) > 0:
                    return ds
                # An empty Dataset still holds open file handles. Dropping it
                # without closing leaks one descriptor per lead, 129 per cycle.
                try:
                    ds.close()
                except Exception:
                    pass
                raise ValueError("Empty Dataset returned.")
            except Exception as e:
                last_err = e
                log.warning(
                    "[product=%s q=%s attempt=%d/%d] xarray failed: %r",
                    getattr(FH, "product", "?"),
                    q,
                    attempt,
                    retries,
                    e,
                )
                if attempt < retries:
                    # Clear the empty files this attempt left behind, or the
                    # retry reads them straight back and fails identically.
                    n = _purge_empty_subsets(HERBIE_CACHE_DIR)
                    if n:
                        log.info("cleared %d empty subset(s) before retry", n)
                    time.sleep(2 ** attempt)
    log.error(
        "All queries failed for product=%s. Last error: %r",
        getattr(FH, "product", "?"),
        last_err,
    )
    return None


def _safe_unlink(p: Path):
    try:
        if p and p.exists():
            p.unlink()
    except PermissionError:
        time.sleep(0.05)
        gc.collect()
        try:
            if p.exists():
                p.unlink()
        except Exception as e:
            log.warning("Could not delete %s: %r", p, e)
    except Exception as e:
        log.warning("Could not delete %s: %r", p, e)


def _pick_var(ds: xr.Dataset, kind: str) -> str:
    """Map a dataset to the actual variable name for 't2m', 'd2m', 'dswrf'."""
    keys = list(ds.data_vars)
    kl = [k.lower() for k in keys]

    if kind == "t2m":
        for want in ("t2m", "2t", "tmp", "tmp_2maboveground", "t"):
            if want in kl:
                return keys[kl.index(want)]
        for k in keys:
            if str(ds[k].attrs.get("long_name", "")).lower().startswith("2 metre temperature"):
                return k

    if kind == "d2m":
        for want in ("d2m", "2d", "dpt", "td2m", "dewpt", "dewpoint"):
            if want in kl:
                return keys[kl.index(want)]
        for k in keys:
            ln = str(ds[k].attrs.get("long_name", "")).lower()
            if "dew" in ln and ("2 m" in ln or "2m" in ln):
                return k

    if kind == "dswrf":
        for want in ("dswrf", "sdswrf", "ssrd"):
            if want in kl:
                return keys[kl.index(want)]
        for k in keys:
            ln = str(ds[k].attrs.get("long_name", "")).lower()
            if ("short" in ln and "wave" in ln) and ("down" in ln or "surface" in ln):
                return k

    raise KeyError(f"Variable for kind='{kind}' not found. Available: {keys}")


#: Half the GFS 0.25 deg grid spacing, plus slack.  A correct nearest-neighbour
#: match is always within this of the requested point.
_POINT_TOLERANCE_DEG = 0.2


def _select_point(da: xr.DataArray, lat: float, lon: float) -> xr.DataArray:
    """Select the grid cell nearest (lat, lon), matching the grid's longitude
    convention.

    The previous implementation tried a raw ``.sel`` first and only normalised
    to 0-360 in an ``except`` branch.  That branch was unreachable:
    ``method="nearest"`` resolves through ``pandas.Index.get_indexer``, which
    clamps an out-of-range value to the closest coordinate and never raises.  On
    the GFS 0-360 grid, longitude -87.1184 silently resolved to 0.0 -- so every
    archived "BFN" series was really 34.7 N, 0 E, in northern Algeria.

    We now convert up front and assert that the returned cell is actually near
    the requested point, so a silent clamp cannot recur.
    """
    lons = np.asarray(da["longitude"].values, dtype="float64")
    target_lon = _lon_to_0360(lon) if float(np.nanmin(lons)) >= 0.0 else float(lon)

    pt = da.sel(latitude=lat, longitude=target_lon, method="nearest")

    got_lat = float(np.asarray(pt["latitude"].values).ravel()[0])
    got_lon = float(np.asarray(pt["longitude"].values).ravel()[0])
    # Compare on the circle, so 359.9 and 0.1 are not treated as far apart.
    dlon = abs((got_lon - target_lon + 180.0) % 360.0 - 180.0)
    dlat = abs(got_lat - lat)
    if dlat > _POINT_TOLERANCE_DEG or dlon > _POINT_TOLERANCE_DEG:
        raise ValueError(
            f"nearest-grid-point selection landed {dlat:.4f} deg lat / "
            f"{dlon:.4f} deg lon from the requested point "
            f"(requested lat={lat}, lon={lon} -> {target_lon}; "
            f"got lat={got_lat}, lon={got_lon}). "
            "Check the longitude convention of the source grid."
        )
    return pt.squeeze(drop=True)


def _valid_time_index(da, run_time_utc=None, fxx=None):
    def _to_utc(x):
        return pd.DatetimeIndex(pd.to_datetime(x, utc=True))

    if "valid_time" in da.coords:
        return _to_utc(np.asarray(da["valid_time"].values).reshape(-1))

    t = da.coords.get("time")
    s = da.coords.get("step")
    if (t is not None) and (s is not None):
        T = np.atleast_1d(np.asarray(t.values))[:, None]
        S = np.atleast_1d(np.asarray(s.values))[None, :]
        return _to_utc((T + S).reshape(-1))

    if t is not None:
        return _to_utc(np.asarray(t.values).reshape(-1))

    if (run_time_utc is not None) and (fxx is not None):
        return _to_utc([pd.to_datetime(run_time_utc, utc=True) + pd.Timedelta(hours=int(fxx))])

    raise ValueError(
        "No valid_time or (time, step) available, and no run_time_utc/fxx provided."
    )


def _make_storage_df(
    run_time_utc,
    vt,
    vals,
    *,
    site_id,
    lat,
    lon,
    model,
    product,
    variable_name,
    value_col,
):
    run_time_utc = pd.to_datetime(run_time_utc, utc=True)
    lead_hr = ((vt - run_time_utc) / pd.Timedelta(hours=1)).round().astype("int16")

    df = pd.DataFrame(
        {
            "model": model,
            "product": product,
            "site_id": site_id,
            "variable": variable_name,
            "lat": np.float32(lat),
            "lon": np.float32(lon),
            "analysis_time": run_time_utc,
            "lead_hour": lead_hr,
            "valid_time": vt,
            value_col: vals,
        }
    )
    df["year"] = df["analysis_time"].dt.year.astype("int16")
    df["month"] = df["analysis_time"].dt.month.astype("int8")
    df["run"] = run_time_utc.strftime("%Y%m%d%H")

    cols = [
        "model",
        "product",
        "site_id",
        "variable",
        "lat",
        "lon",
        "analysis_time",
        "lead_hour",
        "valid_time",
        value_col,
        "year",
        "month",
        "run",
    ]
    return df[cols]


def _write_partitioned(storage_df: pd.DataFrame, base_dir: str):
    """
    Write one explicit parquet file per run. This avoids shared-dataset concurrent writes
    and keeps the folder layout predictable:
      <base_dir>/<model>/<site_id>/<variable>/<year>/<month>/<run>/data.parquet

    The model is part of the path so a GDAS analysis run and a GFS forecast run
    for the same site, variable and cycle cannot overwrite one another.
    """
    if storage_df.empty:
        return

    model = str(storage_df["model"].iloc[0])
    site_id = str(storage_df["site_id"].iloc[0])
    variable = str(storage_df["variable"].iloc[0])
    year = str(int(storage_df["year"].iloc[0]))
    month = str(int(storage_df["month"].iloc[0]))
    run = str(storage_df["run"].iloc[0])

    out_dir = Path(base_dir) / model / site_id / variable / year / month / run
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "data.parquet"
    tmp_file = out_dir / "data.tmp.parquet"

    if tmp_file.exists():
        _safe_unlink(tmp_file)
    if out_file.exists():
        _safe_unlink(out_file)

    log.info("Writing parquet to %s", out_file)
    storage_df.to_parquet(tmp_file, engine="pyarrow", index=False)
    tmp_file.replace(out_file)


def _parquet_exists(base_dir: str, site_id: str, variable: str,
                    run_time_utc: pd.Timestamp, model: str = None) -> bool:
    """
    Checks for parquet files in the model-scoped, 'plain dir' and 'hive-style'
    layouts.  The un-scoped paths are still checked so a store written before the
    model was added to the layout is still recognised.
    """
    run_time_utc = pd.to_datetime(run_time_utc, utc=True)
    model = (model or MODEL).lower()
    y = f"{run_time_utc.year}"
    m = f"{run_time_utc.month}"
    run = run_time_utc.strftime("%Y%m%d%H")

    base = Path(base_dir)

    p0 = base / model / site_id / variable / y / m / run
    p1 = base / site_id / variable / y / m / run
    p2 = base / f"site_id={site_id}" / f"variable={variable}" / f"year={y}" / f"month={m}" / f"run={run}"

    for p in (p0, p1, p2):
        if p.exists() and any(Path(x).suffix == ".parquet" for x in glob(str(p / "*.parquet"))):
            return True
    return False


# ---------------------------------------------------------------------------
# Known-absent ledger
# ---------------------------------------------------------------------------
#
# --on-exist skip only skips cycles that were WRITTEN. A cycle the mirror does
# not hold writes nothing, so it was retried in full on every pass -- ~257
# range requests to re-learn the same answer.
#
# Measured on 2026-09-22: a pass spent its first 50 minutes back at 2021-02-07
# grinding through early-2021 cycles that are genuinely absent upstream
# ("Could not find 73/43 GRIB files"), wrote 0, and never reached new ground.
# Successive passes made no forward progress at all.
#
# So failures are recorded. A cycle that has failed ABSENT_THRESHOLD times is
# parked for ABSENT_COOLDOWN_DAYS and skipped in the meantime; after that it is
# tried once more, because "absent" is a statement about the mirror today, not
# a permanent fact. A successful write clears the record.
#
# The ledger is append-only JSONL so the worker processes can all write to it
# without coordination: one short line per event, opened in append mode. It is
# aggregated on load and compacted by the parent at startup.

ABSENT_LEDGER_NAME = "_absent.jsonl"
ABSENT_THRESHOLD = 3
ABSENT_COOLDOWN_DAYS = 21

#: (cycle, group) -> {"n": failures since the last success, "last": iso8601}
_ABSENT_INDEX: dict = {}
_ABSENT_ENABLED = True
_ABSENT_SKIPS = 0


def _absent_path(base_dir=None) -> Path:
    return Path(base_dir or BASE_DIR) / ABSENT_LEDGER_NAME


def _absent_key(run_time_utc, group_name: str) -> str:
    return f"{pd.to_datetime(run_time_utc, utc=True).strftime('%Y%m%d%H')}|{group_name}"


def load_absent_ledger(base_dir=None) -> dict:
    """Replay the JSONL into a per-key failure count and last-attempt time."""
    global _ABSENT_INDEX
    index: dict = {}
    path = _absent_path(base_dir)
    if not path.exists():
        _ABSENT_INDEX = index
        return index

    try:
        with path.open("r", encoding="utf8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue            # a torn line from a concurrent append
                key = rec.get("k")
                if not key:
                    continue
                if rec.get("r") == "ok":
                    index.pop(key, None)  # recovered -- forget the history
                else:
                    cur = index.setdefault(key, {"n": 0, "last": rec.get("t", "")})
                    cur["n"] += int(rec.get("c", 1))
                    cur["last"] = rec.get("t", cur["last"])
    except OSError as exc:
        log.warning("could not read the absent ledger (%s); treating as empty", exc)
        index = {}

    _ABSENT_INDEX = index
    return index


def absent_should_skip(run_time_utc, group_name: str):
    """(skip?, reason). Parked keys are skipped until their cooldown expires."""
    if not _ABSENT_ENABLED:
        return False, ""
    rec = _ABSENT_INDEX.get(_absent_key(run_time_utc, group_name))
    if not rec or rec["n"] < ABSENT_THRESHOLD:
        return False, ""
    try:
        last = pd.to_datetime(rec["last"], utc=True)
    except Exception:
        return False, ""
    age_days = (pd.Timestamp.utcnow() - last).total_seconds() / 86400.0
    if age_days >= ABSENT_COOLDOWN_DAYS:
        return False, ""                  # cooldown expired: try once more
    return True, (f"{rec['n']} prior failures, last {age_days:.0f}d ago "
                  f"(re-check in {ABSENT_COOLDOWN_DAYS - age_days:.0f}d)")


def absent_record(run_time_utc, group_name: str, reason: str, base_dir=None):
    """Append one event. Never raises -- bookkeeping must not fail a pass."""
    if not _ABSENT_ENABLED:
        return
    key = _absent_key(run_time_utc, group_name)
    rec = {"k": key, "r": reason,
           "t": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        path = _absent_path(base_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except OSError as exc:
        log.debug("absent ledger append failed: %r", exc)
        return
    # Keep the in-process view current so a later group in the same pass sees it.
    if reason == "ok":
        _ABSENT_INDEX.pop(key, None)
    else:
        cur = _ABSENT_INDEX.setdefault(key, {"n": 0, "last": rec["t"]})
        cur["n"] += 1
        cur["last"] = rec["t"]


def configure_absent_ledger(*, enabled=True, threshold=None, cooldown_days=None,
                            base_dir=None, compact=True) -> None:
    """Apply the ledger settings and load it. Parent and workers both call this."""
    global _ABSENT_ENABLED, ABSENT_THRESHOLD, ABSENT_COOLDOWN_DAYS
    _ABSENT_ENABLED = bool(enabled)
    if threshold is not None:
        ABSENT_THRESHOLD = int(threshold)
    if cooldown_days is not None:
        ABSENT_COOLDOWN_DAYS = int(cooldown_days)

    if not _ABSENT_ENABLED:
        log.info("known-absent ledger disabled (--ignore-absent): every cycle "
                 "will be attempted")
        load_absent_ledger(base_dir)     # still loaded, so writes stay coherent
        return

    # Compaction rewrites the file, so only the parent does it -- before any
    # worker is spawned.
    if compact:
        compact_absent_ledger(base_dir)
    index = load_absent_ledger(base_dir)
    parked = sum(1 for r in index.values() if r["n"] >= ABSENT_THRESHOLD)
    if index:
        log.info("known-absent ledger: %d keys tracked, %d parked "
                 "(>= %d failures, re-checked after %d days)",
                 len(index), parked, ABSENT_THRESHOLD, ABSENT_COOLDOWN_DAYS)


def compact_absent_ledger(base_dir=None) -> int:
    """Collapse the log to one line per still-failing key. Parent only."""
    path = _absent_path(base_dir)
    if not path.exists():
        return 0
    index = load_absent_ledger(base_dir)
    try:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as fh:
            for key, rec in sorted(index.items()):
                fh.write(json.dumps({"k": key, "r": "absent",
                                     "c": rec["n"], "t": rec["last"]},
                                    separators=(",", ":")) + "\n")
        tmp.replace(path)
    except OSError as exc:
        log.warning("could not compact the absent ledger: %r", exc)
    return len(index)


def _args_to_worker_config(args):
    return {
        "freq": args.freq,
        "on_exist": args.on_exist,
        "model": MODEL,
        "max_lead": GFS_MAX_LEAD,
        "threads": MAX_THREADS,
        "lead_step": GFS_LEAD_STEP,
        "min_completeness": MIN_LEAD_COMPLETENESS,
        "site_id": SITE_ID,
        "lat": LAT,
        "lon": LON,
        "base_dir": BASE_DIR,
        "plots_dir": PLOTS_DIR,
        "absent_enabled": _ABSENT_ENABLED,
        "absent_threshold": ABSENT_THRESHOLD,
        "absent_cooldown_days": ABSENT_COOLDOWN_DAYS,
    }


class WorkerArgs:
    def __init__(self, on_exist: str):
        self.on_exist = on_exist


def check_parquet_health(args):
    """
    Scan parquet files and record whether each file is readable. A CSV report is written
    under the parquet store root so corrupt files can be located quickly.
    """
    root_dir = Path(args.check_parquet_root or BASE_DIR)

    candidate_roots = []
    # Narrow to the selected variables only when --vars was given explicitly;
    # otherwise scan the whole root (both plain and hive-style layouts).
    if args.vars_explicit and args.vars:
        for variable_name in args.vars:
            candidate_roots.extend([
                root_dir / SITE_ID / variable_name,
                root_dir / f"site_id={SITE_ID}" / f"variable={variable_name}",
            ])
    else:
        candidate_roots.append(root_dir)

    parquet_files = []
    seen = set()
    for root in candidate_roots:
        if root.exists():
            for fp in root.rglob("*.parquet"):
                rp = fp.resolve()
                if rp not in seen:
                    parquet_files.append(fp)
                    seen.add(rp)

    if not parquet_files:
        log.info("No parquet files found under %s", root_dir)
        return

    results = []
    for fp in sorted(parquet_files):
        status = "ok"
        message = ""
        rows = None
        try:
            pf = pq.ParquetFile(fp)
            rows = pf.metadata.num_rows if pf.metadata is not None else None
            pq.read_table(fp)
        except Exception as e:
            status = "corrupt"
            message = repr(e)

        results.append({
            "path": str(fp),
            "status": status,
            "rows": rows,
            "error": message,
        })

        if status == "ok":
            log.info("OK parquet: %s", fp)
        else:
            log.warning("CORRUPT parquet: %s :: %s", fp, message)

    report_df = pd.DataFrame(results)
    timestamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
    report_path = root_dir / f"parquet_health_report_{timestamp}.csv"
    report_df.to_csv(report_path, index=False)

    n_ok = int((report_df["status"] == "ok").sum())
    n_bad = int((report_df["status"] == "corrupt").sum())
    log.info("Parquet health check complete. %d OK, %d corrupt. Report saved to %s", n_ok, n_bad, report_path)


############################
### Extraction Functions ###
############################

def process_group(run_time_aware, run_time_naive, group, wanted=None):
    """Fetch one group once and write every requested output series from it.

    One network fetch per group rather than one per variable: TMP and DPT come
    back in the same Dataset, which halves the state-field request count.
    """
    names = [o["name"] for o in group["outputs"]
             if wanted is None or o["name"] in wanted]
    if not names:
        return
    log.info("ENTER group %s (%s) run=%s", group["name"], ",".join(names),
             run_time_aware)
    timestamp_item = pd.date_range(start=run_time_naive, periods=1, freq="1h", tz=None)

    try:
        fh = FastHerbie(
            timestamp_item,
            model=MODEL,
            fxx=group.get("fxx_seq") or FXX_DEFAULT,
            product=group["product"],
            priority=PRIORITY,
            save_dir=HERBIE_CACHE_DIR,
            max_threads=MAX_THREADS,
        )
    except Exception as e:
        log.warning("FastHerbie init failed for %s (product=%s): %r",
                    run_time_aware, group["product"], e)
        absent_record(run_time_aware, group["name"], "init_failed")
        return

    dsx = _safe_xarray(fh, group["queries"], retries=2)
    if dsx is None:
        log.warning("Dataset not available for group %s @ %s (product=%s)",
                    group["name"], run_time_aware, group["product"])
        absent_record(run_time_aware, group["name"], "unavailable")
        return

    try:
        _emit_group_outputs(dsx, fh, group, names, run_time_aware)
    finally:
        # cfgrib keeps one OS file handle per GRIB message for the life of the
        # Dataset -- 129 leads is 129 handles. Never closing them exhausted the
        # process: "OSError(24, 'Too many open files')" appeared 51 times in one
        # pass, after which every byte-range download wrote a 0-byte file and
        # eccodes reported "No valid message found". That surfaced as "Dataset
        # not available" and the cycle was recorded as absent, which it was not.
        try:
            dsx.close()
        except Exception:
            pass


def _emit_group_outputs(dsx, fh, group, names, run_time_aware):
    """Write every requested output series out of one fetched Dataset."""
    for out in group["outputs"]:
        if out["name"] not in names:
            continue
        try:
            var_name = _pick_var(dsx, out["picker"])
            da_pt = _select_point(dsx[var_name], LAT, LON)
            # Record the grid cell actually used, not the coordinates requested.
            # Writing the request is what hid the longitude bug: the metadata
            # read -87.1184 while the values came from 0.0 E.
            grid_lat = float(np.asarray(da_pt["latitude"].values).ravel()[0])
            grid_lon = float(np.asarray(da_pt["longitude"].values).ravel()[0])
            if grid_lon > 180.0:
                grid_lon -= 360.0
            vt = _valid_time_index(da_pt)
            vals = out["convert"](da_pt.values).reshape(-1)
            if len(vt) != len(vals):
                raise ValueError(
                    f"len(valid_time)={len(vt)} != len(values)={len(vals)}")
        except Exception as e:
            log.warning("Point/time conversion failed for %s @ %s: %r",
                        out["name"], run_time_aware, e)
            continue

        requested = len(group.get("fxx_seq") or FXX_DEFAULT)
        got = len(vt)

        # Completeness is judged against what Herbie could FIND on the mirrors,
        # not against what we asked for.  The two differ for opposite reasons
        # and only one is worth retrying:
        #   * a lead genuinely absent from the archive will never appear, so
        #     holding the cycle back for it would block that date forever;
        #   * a lead that exists but did not arrive is a fetch failure, and the
        #     next pass should try again.
        # ``found`` is how many (date, lead) objects Herbie located.
        found = requested
        try:
            found = int(len(fh.df)) or requested
        except Exception:
            pass
        found = max(min(found, requested), 1)

        share = got / found
        coverage = found / max(requested, 1)
        if share < MIN_LEAD_COMPLETENESS:
            log.warning(
                "INCOMPLETE %s @ %s: retrieved %d of %d available leads "
                "(%.0f%%) < %.0f%% -- not written, will retry on a later pass",
                out["name"], run_time_aware, got, found, 100 * share,
                100 * MIN_LEAD_COMPLETENESS)
            absent_record(run_time_aware, group["name"], "incomplete")
            continue
        if coverage < 0.9:
            log.info(
                "SPARSE %s @ %s: only %d of %d requested leads exist on the "
                "mirrors (%.0f%%); writing what is available",
                out["name"], run_time_aware, found, requested, 100 * coverage)

        try:
            storage_df = _make_storage_df(
                run_time_utc=run_time_aware,
                vt=vt,
                vals=vals.astype("float32"),
                site_id=SITE_ID,
                lat=grid_lat,
                lon=grid_lon,
                model=MODEL,
                product=group["product"],
                variable_name=out["name"],
                value_col=out["value_col"],
            )
            _write_partitioned(storage_df, BASE_DIR)
            log.info("Wrote %d rows (%d of %d available, %d requested) • %s "
                     "• run %s", len(storage_df), got, found, requested,
                     out["name"], run_time_aware)
            # A write clears the key's history: "absent" described the mirror
            # at the time, and the mirror has now produced the data.
            absent_record(run_time_aware, group["name"], "ok")
        except Exception as e:
            log.error("Write failed for %s @ %s: %r",
                      out["name"], run_time_aware, e)


def process_one_run(run_time, selected_groups, args):
    run_time_aware = pd.Timestamp(run_time).tz_convert("UTC")
    run_time_naive = _utc_naive(run_time_aware)

    try:
        for group in selected_groups:
            wanted = set(getattr(args, "vars", None) or all_output_names([group]))
            if args.on_exist != "overwrite":
                wanted = {n for n in wanted
                          if not _parquet_exists(BASE_DIR, SITE_ID, n,
                                                 run_time_aware, MODEL)}
                if not wanted:
                    log.info("Skip • group %s • run %s (all outputs present)",
                             group["name"],
                             run_time_aware.strftime("%Y-%m-%d %H:%M"))
                    continue

                # Parked as known-absent. Checked only when the data is
                # actually missing, so a cycle already on disk is never
                # affected by the ledger.
                parked, why = absent_should_skip(run_time_aware, group["name"])
                if parked:
                    global _ABSENT_SKIPS
                    _ABSENT_SKIPS += 1
                    log.info("Skip • group %s • run %s (known absent: %s)",
                             group["name"],
                             run_time_aware.strftime("%Y-%m-%d %H:%M"), why)
                    continue
            process_group(run_time_aware, run_time_naive, group, wanted=wanted)
    finally:
        # Bound peak disk: drop this run's cached GRIB before moving on.
        _purge_herbie_cache(HERBIE_CACHE_DIR)


def run_extraction(date_index, selected_specs, args):
    for run_time in date_index:
        process_one_run(run_time, selected_specs, args)

    log.info("Done.")


def run_chunk_process(chunk_start, chunk_end, worker_cfg, selected_specs):
    # Spawned workers re-import this module, so re-apply the runtime config and
    # give each worker its own cache dir (namespaced by pid) to avoid cross-process
    # collisions when a whole chunk's cache is purged.
    global HERBIE_CACHE_DIR
    apply_runtime_config(
        site_id=worker_cfg.get("site_id"),
        lat=worker_cfg.get("lat"),
        lon=worker_cfg.get("lon"),
        base_dir=worker_cfg.get("base_dir"),
        plots_dir=worker_cfg.get("plots_dir"),
        model=worker_cfg.get("model"),
        max_lead=worker_cfg.get("max_lead"),
        threads=worker_cfg.get("threads"),
        lead_step=worker_cfg.get("lead_step"),
        min_completeness=worker_cfg.get("min_completeness"),
    )
    HERBIE_CACHE_DIR = str(Path(TEMP_DATA_DIR) / "herbie_cache" / MODEL / f"pid{os.getpid()}")

    # Each worker reads the ledger for itself. compact=False: rewriting the file
    # from several processes at once would lose records, and the parent has
    # already compacted it before spawning anyone.
    configure_absent_ledger(
        enabled=worker_cfg.get("absent_enabled", True),
        threshold=worker_cfg.get("absent_threshold"),
        cooldown_days=worker_cfg.get("absent_cooldown_days"),
        compact=False,
    )

    chunk_start = pd.Timestamp(chunk_start)
    chunk_end = pd.Timestamp(chunk_end)

    if chunk_start.tz is None:
        chunk_start = chunk_start.tz_localize("UTC")
    else:
        chunk_start = chunk_start.tz_convert("UTC")

    if chunk_end.tz is None:
        chunk_end = chunk_end.tz_localize("UTC")
    else:
        chunk_end = chunk_end.tz_convert("UTC")

    chunk_index = pd.date_range(
        start=chunk_start,
        end=chunk_end + pd.Timedelta(hours=23, minutes=59, seconds=59),
        freq=worker_cfg["freq"],
        tz="UTC",
    )

    log.info(
        "Starting chunk %s -> %s with %d runs (pid=%s)",
        chunk_start.strftime("%Y-%m-%d"),
        chunk_end.strftime("%Y-%m-%d"),
        len(chunk_index),
        os.getpid(),
    )

    worker_args = WorkerArgs(on_exist=worker_cfg["on_exist"])

    try:
        for run_time in chunk_index:
            process_one_run(run_time, selected_specs, worker_args)
    finally:
        _purge_herbie_cache(HERBIE_CACHE_DIR)
        shutil.rmtree(HERBIE_CACHE_DIR, ignore_errors=True)

    return {
        "start": chunk_start,
        "end": chunk_end,
        "runs": len(chunk_index),
        "pid": os.getpid(),
        "absent_skips": _ABSENT_SKIPS,
    }


def run_extraction_parallel_processes(args, selected_specs):
    chunks = chunk_date_range(args.start, args.end, args.days_per_chunk)
    log.info("Prepared %d chunks for parallel extraction", len(chunks))

    worker_cfg = _args_to_worker_config(args)
    results = []
    ctx = mp.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=args.max_workers,
        mp_context=ctx,
    ) as ex:
        futures = [
            ex.submit(run_chunk_process, chunk_start, chunk_end, worker_cfg, selected_specs)
            for chunk_start, chunk_end in chunks
        ]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            log.info(
                "Completed chunk %s -> %s (%d runs, pid=%s)",
                res["start"].strftime("%Y-%m-%d"),
                res["end"].strftime("%Y-%m-%d"),
                res["runs"],
                res["pid"],
            )

    skipped = sum(r.get("absent_skips", 0) for r in results)
    log.info("Parallel extraction complete. %d chunks finished.", len(results))
    if skipped:
        # Each skip is a group-fetch of roughly 128 range requests not made.
        log.info("Known-absent ledger skipped %d group-fetches this pass "
                 "(~%d requests avoided). Use --ignore-absent to force a retry.",
                 skipped, skipped * 128)
    # Fold this pass's appends back into one line per key.
    compact_absent_ledger()


######################
### Basic Plotting ###
######################

def plot_results(args):
    # Optional analysis-time window. When --start/--end are given, restrict the
    # plotted forecasts to runs within that window (same semantics as the
    # extraction date range); otherwise plot everything available.
    start_utc = pd.to_datetime(args.start, utc=True) if getattr(args, "start", None) else None
    end_utc = pd.to_datetime(args.end, utc=True) if getattr(args, "end", None) else None
    if start_utc is not None or end_utc is not None:
        log.info(
            "Plotting analysis times in window: %s to %s",
            start_utc.isoformat() if start_utc is not None else "(open)",
            end_utc.isoformat() if end_utc is not None else "(open)",
        )

    def _load_variable_df(variable_name):
        candidate_roots = [
            Path(BASE_DIR) / MODEL / SITE_ID / variable_name,
            Path(BASE_DIR) / SITE_ID / variable_name,
            Path(BASE_DIR) / f"site_id={SITE_ID}" / f"variable={variable_name}",
        ]

        parquet_files = []
        for root in candidate_roots:
            if root.exists():
                parquet_files.extend(root.rglob("*.parquet"))

        if not parquet_files:
            return None

        dfs = []
        for fp in sorted(parquet_files):
            try:
                dfs.append(pd.read_parquet(fp, engine="pyarrow"))
            except Exception as e:
                log.warning("Could not read parquet file %s: %r", fp, e)

        if not dfs:
            return None

        df = pd.concat(dfs, ignore_index=True)

        if "site_id" in df.columns:
            df = df[df["site_id"] == SITE_ID].copy()
        if "variable" in df.columns:
            df = df[df["variable"] == variable_name].copy()

        if (start_utc is not None or end_utc is not None) and "analysis_time" in df.columns:
            at = pd.to_datetime(df["analysis_time"], utc=True)
            if start_utc is not None:
                df = df[at >= start_utc]
            if end_utc is not None:
                df = df[at <= end_utc]

        return df if not df.empty else None

    def _plot_variable_df(df_all, variable_name):
        df_all["valid_time"] = pd.to_datetime(df_all["valid_time"], utc=True)
        df_all["analysis_time"] = pd.to_datetime(df_all["analysis_time"], utc=True)

        fig, ax = plt.subplots(figsize=(10, 5))

        for at, g in df_all.sort_values("valid_time").groupby("analysis_time"):
            ycol = "value_c" if "value_c" in g.columns else ("value_wm2" if "value_wm2" in g.columns else None)
            if ycol is None:
                continue
            ax.plot(g["valid_time"], g[ycol], label=str(at))

        ax.set_xlabel("Valid Time (UTC)")
        ax.set_ylabel("Temperature (°C)" if "value_c" in df_all.columns else "DSWRF (W/m²)")
        ax.set_title(f"{variable_name.upper()} • Forecasts by analysis time")

        fig.autofmt_xdate()
        plt.tight_layout()

        var_plot_dir = os.path.join(PLOTS_DIR, variable_name)
        os.makedirs(var_plot_dir, exist_ok=True)

        timestamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(var_plot_dir, f"{SITE_ID}_{variable_name}_{timestamp}.png")

        plt.savefig(out_path, dpi=150)
        log.info("Plot saved to %s", out_path)

    # Plot every selected variable that has data (args.vars defaults to all).
    target_vars = list(dict.fromkeys(args.vars))
    plotted = 0
    for variable_name in target_vars:
        df_all = _load_variable_df(variable_name)
        if df_all is None or df_all.empty:
            log.info("No data available for plotting %s.", variable_name)
            continue
        _plot_variable_df(df_all, variable_name)
        plotted += 1

    if plotted == 0:
        log.info("No data available for plotting.")
        return

    plt.show()


############
### Main ###
############

def main():
    valid_vars = all_output_names(VAR_GROUPS)
    args = parse_args(valid_vars)

    apply_runtime_config(
        site_id=args.site,
        lat=args.lat,
        lon=args.lon,
        base_dir=args.base_dir,
        plots_dir=args.plots_dir,
        model=args.model,
        max_lead=args.max_lead,
        threads=args.threads,
        lead_step=args.lead_step,
        min_completeness=args.min_completeness,
    )

    configure_absent_ledger(
        enabled=not args.ignore_absent,
        threshold=args.absent_threshold,
        cooldown_days=args.absent_cooldown_days,
    )

    if args.check_parquet:
        check_parquet_health(args)
        return

    # Plot-only just scans the existing store, so --start/--end are optional
    # here; when they are omitted it plots all available parquet data.
    if args.plot_only:
        plot_results(args)
        return

    _, _, date_index, selected_specs = build_run_context(args, groups_for_model())

    if args.parallel:
        run_extraction_parallel_processes(args, selected_specs)
        if args.plot or args.plot_last:
            plot_results(args)
        return

    run_extraction(date_index, selected_specs, args)

    if args.plot:
        plot_results(args)


if __name__ == "__main__":
    main()
