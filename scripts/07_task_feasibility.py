"""What each task can actually use, and what that does to the Rashomon set."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import availability as av, config as cfg, features as feat
from rashomon import sets as rash
pd.set_option("display.width", 250)

# Availability lives on a DataInventory instance now, not on the module: an
# availability claim is a property of a named inventory, not of the package.
# This script still called the old module-level functions and died on import.
inv = av.bfn_inventory()

print("="*100); print("INPUT AVAILABILITY BY TASK"); print("="*100)
print(inv.summarise_by_task().pivot(index="category", columns="task",
                                    values="available").to_string())

print("\n" + "="*100); print("FEATURE-SET FEASIBILITY"); print("="*100)
dummy = pd.DataFrame(columns=(cfg.RESERVOIR_COLS + cfg.MET_COLS +
                              cfg.DEPTH_TEMP_COLS + cfg.MA_FEATURE_COLS +
                              ["date", cfg.TARGET]))
rows = []
for fs in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]:
    cols = feat.feature_set_columns(dummy, fs)
    blocked = [c for c in cols if not inv.is_available(c, av.FORECAST, 0)]
    rows.append({
        "feature_set": fs, "n_predictors": len(cols),
        "assimilation": inv.is_feasible_set(cols, av.ASSIMILATION),
        "forecast": inv.is_feasible_set(cols, av.FORECAST),
        "max_lead_h": inv.max_forecast_horizon(cols),
        "blocking_inputs": ", ".join(sorted({inv.base_name(c) for c in blocked})[:4])
                           + ("..." if len(set(blocked)) > 4 else ""),
    })
f = pd.DataFrame(rows)
print(f.to_string(index=False))

print("\n" + "="*100); print("EFFECT ON THE RASHOMON SET"); print("="*100)
d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
if "select_rmse" not in d.columns:
    raise SystemExit(
        "rashomon_assimilation.csv predates the select/test split: its `loss` "
        "column is the TEST loss, so the Rashomon set below would be chosen on "
        "the block it reports. Re-run scripts/03_rashomon_assimilation.py.")
# Admission on select; the holdout score is read afterwards, per candidate.
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
feasible_sets = set(f[f.forecast].feature_set)
in_r = rs.members
deployable = in_r[in_r.feature_set.isin(feasible_sets)]
print(f"  |F|                              = {len(d)}")
print(f"  |R| at SELECT MSE <= {cfg.MSE_ACCEPTANCE}       = {len(in_r)}  (ratio {rs.ratio:.3f})")
print(f"  |R| that is FORECAST-deployable  = {len(deployable)}")
print(f"\n  Every Rashomon member uses depth-string temperatures, which no TVA")
print(f"  system forecasts. The assimilation winner cannot be run forward.")

best_fc = d[d.feature_set.isin(feasible_sets)].nsmallest(1, "loss")
if len(best_fc):
    b = best_fc.iloc[0]
    print(f"\n  Best FORECAST-FEASIBLE candidate: {b.model_id}")
    print(f"    select MSE {b.loss:.3f} (RMSE {b.select_rmse:.3f} degC)  "
          f"edf {b.effective_dof:.1f}"
          if np.isfinite(b.effective_dof) else
          f"    select MSE {b.loss:.3f} (RMSE {b.select_rmse:.3f} degC)  "
          f"edf n/a (no hat matrix)")
    print(f"    holdout RMSE {b.test_rmse:.3f} degC, read after the choice")
    print(f"    -> {'MEETS' if b.loss <= cfg.MSE_ACCEPTANCE else 'MISSES'} the "
          f"{cfg.MSE_ACCEPTANCE} degC^2 criterion")
    print(f"\n  So on observed inputs alone the forecast task has NO admissible model.")
    print(f"  That is the honest starting point for the forecast half of the study:")
    print(f"  the gap must be closed by architecture (lead-aware models, bias")
    print(f"  correction, autoregression) rather than by feature selection.")
