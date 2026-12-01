"""Parity check for the untuned models against GuntersvilleReconstruction outputs.

gaussprLinear and glm have no tuning parameters, so caret's timeslice resampling
does not influence the final fit -- the final model is simply fit on the whole
training block.  That makes them checkable without reproducing ~1600 resamples
per candidate, and makes them a clean end-to-end test of the data pipeline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata, features as feat
from rashomon import metrics as gm
from rashomon.models import GaussprLinear, GaussianGLM

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")

print("Feature set shapes (train / test / full) and predictor counts:")
for name, p in sets.items():
    npred = len([c for c in p.train.columns if c not in ("date", cfg.TARGET)])
    print(f"  {name:22s} {len(p.train):6d} {len(p.test):6d} {len(p.full):6d}   {npred:3d} predictors")

ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]

rows = []
for model_name, factory in [("gaussprLinear", GaussprLinear), ("glm", GaussianGLM)]:
    for set_name, p in sets.items():
        r = ref[(ref.model == model_name) & (ref.features == set_name)]
        if r.empty:
            continue
        r = r.iloc[0]
        cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
        est = factory().fit(p.train[cols], p.train[cfg.TARGET])
        got = gm.model_eval(
            est.predict(p.train[cols]), p.train[cfg.TARGET],
            est.predict(p.test[cols]), p.test[cfg.TARGET],
            est.predict(p.full[cols]), p.full[cfg.TARGET],
        )
        for metric in METRICS:
            rv, pv = float(r[metric]), got[metric]
            rows.append({"model": model_name, "features": set_name, "metric": metric,
                         "R": rv, "python": pv, "abs_diff": abs(rv - pv)})

res = pd.DataFrame(rows)
res["ok"] = res.abs_diff < 5e-6

print("\n" + "=" * 110)
print("Parity vs saved R model_metrics.csv   (tolerance 5e-6 absolute)")
print("=" * 110)
summary = (res.groupby(["model", "features"])
             .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
             .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

bad = res[~res.ok]
if len(bad):
    print(f"\n{len(bad)} of {len(res)} individual checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res)} checks within tolerance.")

print(f"\nOverall max absolute difference: {res.abs_diff.max():.3e}")
