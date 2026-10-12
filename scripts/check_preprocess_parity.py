"""Verify the Python preprocessing reproduces the NA counts recorded in the R.

The R scripts embed their own console output as comments.  Those counts are the
only ground truth available without an R install, and they pin down every
interpolation rule, so they make a tight parity test.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata

pd.set_option("display.width", 200)

# --- Expected values, transcribed from the R comment blocks ----------------- #
# GuntersvilleReconstruction.R lines 116-119 / GuntersvillePrediction.R 109-111
MET_NA_EXPECTED = {"TA": 877, "TD": 2509, "PP": 1654, "RW": 1328, "US": 1668, "UD": 1669}
# GuntersvillePrediction.R lines 117-120 (merged res+met+TW, before na.omit)
MERGED_NA_EXPECTED = {"PP": 95, "US": 21, "UD": 21}


def check(label, got, expected):
    ok = True
    rows = []
    for k, want in expected.items():
        have = int(got.get(k, -1))
        flag = "OK " if have == want else "XX "
        ok &= have == want
        rows.append(f"  {flag}{k:10s} expected {want:6d}   got {have:6d}")
    print(f"{label}: {'PASS' if ok else 'MISMATCH'}")
    print("\n".join(rows))
    return ok


print("=" * 72)
print("Stage 1: met preprocessing (full record, after interpolation)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    met = gdata.load_met(cfg.MET_CSV, pp_max=pp_max)
    na = met.isna().sum()
    print(f"\n-- {name}   rows={len(met)}")
    check("   met NA counts", na, MET_NA_EXPECTED)

print()
print("=" * 72)
print("Stage 2: merged reservoir + met + TW (prediction script variant)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    src = gdata.load_sources(pp_max=pp_max)
    merged = src.reservoir.merge(src.met, on="date", how="inner")
    merged = merged.merge(src.tw, on="date", how="inner").sort_values("date")
    na = merged.isna().sum()
    print(f"\n-- {name}   rows={len(merged)}")
    check("   merged NA counts", na, MERGED_NA_EXPECTED)
    nonzero = {k: int(v) for k, v in na.items() if v > 0}
    print(f"   all non-zero NA columns: {nonzero}")
    print(f"   rows after na.omit: {len(merged.dropna())}")

print()
print("=" * 72)
print("Stage 3: full reconstruction frame")
print("=" * 72)
full = gdata.preprocess_all()
print(f"shape: {full.shape}")
print(f"columns ({len(full.columns)}): {list(full.columns)}")
print(f"date range: {full['date'].min()}  ->  {full['date'].max()}")
