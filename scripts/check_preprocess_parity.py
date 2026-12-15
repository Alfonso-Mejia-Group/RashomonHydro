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
#
# ONE of the two R comment blocks is stale, and this script used to compare
# both variants against it and then exit 0 regardless (review M3).
#
# The two scripts null precipitation at thresholds that differ by 25x. Both
# convert to mm first (`PP = NISTinchTOcm(PP)*10`), and then:
#
#   GuntersvilleReconstruction.R:111   PP > NISTinchTOcm(4)*10   ->  101.6 mm
#   GuntersvillePrediction.R:104       PP > 4                    ->      4 mm
#
# and yet both record `PP = 1654`. They cannot both be right: 4 mm of rain
# in an hour is ordinary and 101.6 mm essentially never happens, so the
# stricter cutoff must null far more. The port reproduces the
# reconstruction figure EXACTLY -- 1654, and 95/21/21 merged -- which is
# the block whose threshold produced it. GuntersvillePrediction.R's block
# was copied from it and never re-run after the threshold changed.
#
# So only the reconstruction numbers are R-verified ground truth. The
# prediction numbers below come from this port and are a regression guard
# against ourselves, labelled as such rather than dressed up as parity.

# GuntersvilleReconstruction.R lines 116-119. R-VERIFIED.
MET_NA_EXPECTED = {"TA": 877, "TD": 2509, "PP": 1654, "RW": 1328, "US": 1668, "UD": 1669}
# Same, but PP at the 4 mm cutoff. NOT R-verified; see above.
MET_NA_EXPECTED_PRED = {**MET_NA_EXPECTED, "PP": 2958}

# GuntersvilleReconstruction.R (merged res+met+TW, before na.omit). R-VERIFIED.
MERGED_NA_EXPECTED = {"PP": 95, "US": 21, "UD": 21}
# Same, at the 4 mm cutoff. NOT R-verified.
MERGED_NA_EXPECTED_PRED = {**MERGED_NA_EXPECTED, "PP": 202}


#: Every MISMATCH this run printed. The script used to report them and then
#: exit 0, so nothing calling it could tell parity from failure (review M3).
FAILURES: list[str] = []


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
    if not ok:
        FAILURES.append(label.strip())
    return ok


print("=" * 72)
print("Stage 1: met preprocessing (full record, after interpolation)")
print("=" * 72)
for name, pp_max, want in [
        ("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON, MET_NA_EXPECTED),
        ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED, MET_NA_EXPECTED_PRED)]:
    met = gdata.load_met(cfg.MET_CSV, pp_max=pp_max)
    na = met.isna().sum()
    print(f"\n-- {name}   rows={len(met)}")
    check(f"   met NA counts [{name.split()[0]}]", na, want)

print()
print("=" * 72)
print("Stage 2: merged reservoir + met + TW (prediction script variant)")
print("=" * 72)
for name, pp_max, want in [
        ("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON, MERGED_NA_EXPECTED),
        ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED, MERGED_NA_EXPECTED_PRED)]:
    src = gdata.load_sources(pp_max=pp_max)
    merged = src.reservoir.merge(src.met, on="date", how="inner")
    merged = merged.merge(src.tw, on="date", how="inner").sort_values("date")
    na = merged.isna().sum()
    print(f"\n-- {name}   rows={len(merged)}")
    check(f"   merged NA counts [{name.split()[0]}]", na, want)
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

print()
print("=" * 72)
if FAILURES:
    print(f"MISMATCH -- {len(FAILURES)} check(s) did not reproduce the R counts:")
    for f in FAILURES:
        print(f"  - {f}")
    print()
    print("  The expected counts above are transcribed from the R scripts'")
    print("  own console output on the REAL Guntersville record. On any")
    print("  other data they will not reproduce, and that is not a defect")
    print("  in the port -- but it is not a pass either, so this exits 1.")
    raise SystemExit(1)
print("PASS -- every NA count matches.")
print("  The reconstruction figures are parity with GuntersvilleReconstruction.R.")
print("  The prediction figures differ from that script's comment block by")
print("  design: see the note on the 4 mm vs 101.6 mm cutoff at the top of")
print("  this file. They are a regression guard, not R parity.")
raise SystemExit(0)
