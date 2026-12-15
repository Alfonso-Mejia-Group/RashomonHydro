"""Paths, column groups, and the hyperparameters the R scripts hard-coded."""

from __future__ import annotations

from pathlib import Path

from rashomon import paths as _paths

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The code's root and the data's root are no longer the same folder. The
# repository is published; the record it runs on is not, and never was --
# every path below is gitignored. DATA_ROOT falls back to PROJECT_ROOT, so a
# checkout that keeps the two together needs no configuration.
# See rashomon.paths for the variable and why it is read in one place.
DATA_ROOT = _paths.data_root(PROJECT_ROOT)

RECON_DIR = DATA_ROOT / "Thesis" / "GuntersvilleReconstruction"
RECON_INPUTS = RECON_DIR / "inputs"
RECON_OUTPUTS = RECON_DIR / "outputs"
VALIDATION_INPUTS = RECON_DIR / "Validation" / "inputs"
VALIDATION_OUTPUTS = RECON_DIR / "Validation" / "outputs"
PRED_OUTPUTS = DATA_ROOT / "GuntersvillePrediction" / "outputs"

DATA_DIR = DATA_ROOT / "data"

# Weather store written by scripts/00_retrieve_gfs_forecast.py, laid out as
#   data/weather/<model>/<site>/<variable>/<year>/<month>/<run>/data.parquet
# "gfs" holds the forecasts, "gdas" the assimilated analysis used as the
# historical record.  Keeping both on the same model, grid and point is what
# makes training and operational features consistent.
WEATHER_DIR = DATA_DIR / "weather"
SITE_ID = "BFN"

# The superseded archive, extracted at longitude 0 (northern Algeria) rather
# than -87.1184.  Retained only for reference; never load it.
INVALID_GFS_DIR = DATA_DIR / "_INVALID_gfs_bfn_lon0_algeria"

INTERIM_DIR = DATA_DIR / "interim"
OUTPUT_DIR = DATA_ROOT / "outputs"

TZ = "America/Chicago"

# --------------------------------------------------------------------------- #
# Source files
# --------------------------------------------------------------------------- #

RESERVOIR_CSV = RECON_INPUTS / "Reservoir_2010_2022.csv"
MET_CSV = RECON_INPUTS / "BFN_met_2010_2022.csv"
DEPTH_TEMP_CSV = RECON_INPUTS / "BFN_4_14_2010_2022.csv"
TW_CSV = RECON_INPUTS / "TW.csv"
GRAB_SAMPLES_CSV = RECON_INPUTS / "GUH_historical.csv"

VAL_RESERVOIR_CSV = VALIDATION_INPUTS / "Reservoir_2023_2024.csv"
VAL_MET_CSV = VALIDATION_INPUTS / "BFN_met_2023_2024.csv"
VAL_DEPTH_TEMP_CSV = VALIDATION_INPUTS / "BFN_4_14_2023_2024.csv"
VAL_TW_CSV = VALIDATION_INPUTS / "TW.csv"

# --------------------------------------------------------------------------- #
# Column groups
# --------------------------------------------------------------------------- #

TARGET = "TW"

# Reservoir series, in the source column order the R scripts depend on.
# GVDA1 = Guntersville Dam, WHLA1 = Wheeler Dam.
# HP headwater elev, HT tailwater elev, QG turbine discharge, QS spill discharge,
# QT total discharge, QI reservoir inflow, LS reservoir storage.
RESERVOIR_COLS = [
    "GVDA1_HP", "WHLA1_HP", "GVDA1_HT", "WHLA1_HT",
    "GVDA1_QG", "WHLA1_QG", "GVDA1_QS", "WHLA1_QS",
    "GVDA1_QT", "WHLA1_QT", "GVDA1_QI", "WHLA1_QI",
    "GVDA1_LS", "WHLA1_LS",
]

ELEVATION_COLS = ["GVDA1_HP", "WHLA1_HP", "GVDA1_HT", "WHLA1_HT"]
DISCHARGE_ZERO_FILL_COLS = ["GVDA1_QG", "WHLA1_QG", "GVDA1_QS", "WHLA1_QS"]
FLOW_INTERP_COLS = ["GVDA1_QI", "WHLA1_QI", "GVDA1_LS", "WHLA1_LS"]

# Meteorology from the BFN environmental data station.
# TA air temp, TD dewpoint, PP precipitation, RW incoming shortwave,
# US wind speed, UD wind direction.
MET_COLS = ["TA", "TD", "PP", "RW", "US", "UD"]

# Depth-resolved water temperature strings at BFN stations 4 and 14.
# The R script drops 10 of the 20 available series; these are the 10 it keeps,
# in source column order.
DEPTH_TEMP_COLS = [
    "BFN_04_half", "BFN_04_three", "BFN_04_five", "BFN_04_seven",
    "BFN_04_nine", "BFN_04_eleven", "BFN_04_thirteen", "BFN_04_fifteen",
    "BFN_14_seventeen", "BFN_04_twenty",
]

DEPTH_TEMP_DROPPED = [
    "BFN_14_half", "BFN_14_three", "BFN_14_five", "BFN_14_seven",
    "BFN_14_nine", "BFN_14_eleven", "BFN_14_thirteen", "BFN_04_seventeen",
    "BFN_14_twenty", "BFN_14_fifteen",
]

# BFN_04_fifteen is deliberately absent: the R script keeps the column but never
# runs na.approx on it.  Reproduced for parity.
DEPTH_TEMP_INTERP_COLS = [
    "BFN_04_half", "BFN_04_three", "BFN_04_five", "BFN_04_seven",
    "BFN_04_nine", "BFN_04_eleven", "BFN_04_thirteen",
    "BFN_14_seventeen", "BFN_04_twenty",
]

# Variables that get a moving-average transform.
MA_SOURCE_COLS = ["TA", "TD", "RW", "WHLA1_LS"]
MA_FEATURE_COLS = [f"{c}_ma" for c in MA_SOURCE_COLS]

# "Expert Feature Selection" in the paper: full set minus these.
MANUAL_SELECTION_DROP = [
    "PP", "UD", "WHLA1_LS", "WHLA1_QI", "WHLA1_QS", "WHLA1_QG",
    "WHLA1_HP", "GVDA1_QT", "GVDA1_QG", "GVDA1_HT", "WHLA1_LS_ma",
]

# --------------------------------------------------------------------------- #
# Hyperparameters selected by the original feature search
# --------------------------------------------------------------------------- #

# GuntersvilleReconstruction.R settled on these.
RECON_BEST_MA = 168          # hours
RECON_BEST_HORIZON = 48      # hours
RECON_BEST_FIXED_WINDOW = True

# GuntersvillePrediction.R settled on a different MA.
PRED_BEST_MA = 288
PRED_BEST_HORIZON = 48
PRED_BEST_FIXED_WINDOW = True

INITIAL_WINDOW = 360         # trainControl(initialWindow=360)

# Algorithm 1 search grid.
SEARCH_METHODS = ["backward", "forward"]
SEARCH_FIXED_WINDOW = [True, False]
SEARCH_HORIZONS = [3, 6, 9, 12, 24, 36, 48, 360, 720]

# --------------------------------------------------------------------------- #
# Operational forecast geometry
# --------------------------------------------------------------------------- #
#
# The evaluation horizon must equal the product being evaluated. GFS publishes
# to f384, the extractor pulls to f384, and Delft3D is driven from every lead,
# so scoring to 120 h would report a horizon shorter than the thing that ships.
# These are the defaults for forecast.operational_origins and the per-lead
# architectures; both still take an explicit override.
FORECAST_HORIZON_HOURS = 384        # = GFS_MAX_LEAD in scripts/00_retrieve_gfs_forecast.py
FORECAST_ISSUE_INTERVAL_HOURS = 6   # GFS cycles 00/06/12/18Z

# History required before the first scored origin. One full horizon is the
# minimum that makes sense -- an origin with less history than the forecast it
# issues has not seen a comparable span -- and 4x gives the per-lead models
# enough rows per band to fit.
FORECAST_WARMUP_HOURS = 4 * FORECAST_HORIZON_HOURS


SEARCH_MA = list(range(24, 337, 24))

# Model acceptance threshold quoted in the paper, and THE ONE PLACE IT IS
# WRITTEN DOWN. 1.5 degC^2 on the SELECT window -- an RMSE of 1.22 degC.
#
# It is the study's own criterion rather than a statistical choice, which is
# what makes the Rashomon set here an operationally meaningful object --
# "every model that meets the requirement" -- instead of a band around
# whatever the best candidate happened to score. The R original filters on it
# directly:
#
#     GuntersvilleReconstruction.R:248
#         filter(`MSE-Test`<=1.5, fixedWindow=='FALSE')
#
# See PORTING_NOTES section 9: "The tolerance is anchored to the domain, not
# chosen statistically."
#
# `framework/examples/guntersville.yaml` has to repeat the number, because a
# manifest is YAML and cannot read a Python constant. It said 1.0 from the
# first commit, so the six scripts that read this constant and the manifest
# runner that reads the YAML built DIFFERENT RASHOMON SETS from the same
# record -- 166 of 256 candidates against 160 -- and the dashboard published
# the narrower one (review finding M8).
#
# `tests/test_acceptance_is_one_number.py` now fails if the two drift again.
# Two numbers that must agree and are written in two files will eventually
# disagree; the only question is whether anything notices.
MSE_ACCEPTANCE = 1.5         # degC^2

# --------------------------------------------------------------------------- #
# QA/QC thresholds
# --------------------------------------------------------------------------- #

RW_MAX = 50_000              # W/m2, above this is treated as a sensor fault
# NOTE: the two R scripts disagree here.  GuntersvilleReconstruction.R uses
# NISTinchTOcm(4)*10 = 101.6 mm; GuntersvillePrediction.R uses a bare 4, which
# after the inch->mm conversion nulls essentially all real precipitation.
# 101.6 mm is the defensible value; see docs/PORTING_NOTES.md.
PP_MAX_MM_RECON = 4 * 2.54 * 10          # 101.6 mm
PP_MAX_MM_PRED = 4.0                     # bug-compatible value

INTERP_MAXGAP = 12           # hours, for met and depth-temperature series
