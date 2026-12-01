"""Consolidate the GFS cycle archive and sanity-check it against observations."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg, gfs
from guntersville import data as gdata

pd.set_option("display.width", 200)

t0 = time.time()
out = gfs.build()
wide = pd.read_parquet(out)
print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
print(f"rows={len(wide):,}  cycles={wide.analysis_time.nunique():,}")
print(f"analysis range: {wide.analysis_time.min()}  ->  {wide.analysis_time.max()}")
print(f"valid range   : {wide.valid_time.min()}  ->  {wide.valid_time.max()}")
print(f"\nmissing per column:\n{wide[['TA','TD','RW']].isna().sum()}")
print(f"\nvalue ranges:\n{wide[['TA','TD','RW']].describe().T[['min','mean','max']]}")

print("\n" + "="*80); print("Lead-grid regularity"); print("="*80)
cov = gfs.cycle_coverage(wide)
print(cov.groupby("steps").agg(cycles=("analysis_time","size"),
                               first=("analysis_time","min"),
                               last=("analysis_time","max")).to_string())
print("\nlead-count distribution:")
print(cov.n_leads.value_counts().sort_index().to_string())

print("\n" + "="*80)
print("Forecast-vs-observed check at lead 0-5h against the BFN station")
print("="*80)
met = gdata.load_met(cfg.MET_CSV)
val_met = gdata.load_met(cfg.VAL_MET_CSV)
obs = pd.concat([met, val_met], ignore_index=True).drop_duplicates("date").sort_values("date")

analysis = gfs.leadtime_slice(wide, 0, 5).rename(columns={"valid_time": "date"})
cmp = analysis.merge(obs[["date","TA","TD","RW"]], on="date", suffixes=("_gfs","_obs"))
print(f"matched hours: {len(cmp):,}")
for v in ["TA","TD","RW"]:
    g, o = cmp[f"{v}_gfs"], cmp[f"{v}_obs"]
    ok = g.notna() & o.notna()
    if ok.sum() < 10:
        print(f"  {v}: too few matches ({ok.sum()})"); continue
    bias = (g[ok]-o[ok]).mean(); rmse = np.sqrt(((g[ok]-o[ok])**2).mean())
    r = np.corrcoef(g[ok], o[ok])[0,1]
    print(f"  {v}: n={ok.sum():6d}  obs_mean={o[ok].mean():8.2f}  gfs_mean={g[ok].mean():8.2f}  "
          f"bias={bias:+8.2f}  rmse={rmse:7.2f}  r={r:.3f}")

print("\nSeasonal dewpoint check (monthly means, degC):")
cmp["month"] = cmp["date"].dt.month
print(cmp.groupby("month")[["TA_gfs","TA_obs","TD_gfs","TD_obs"]].mean()
        .round(2).to_string())
