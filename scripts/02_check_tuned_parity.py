"""Parity for the TUNED models (svmLinear, pcr) against the saved R outputs.

These need caret's timeslice resampling reproduced, because the resampling picks
the tuning value that the final model is then fit with.  ~1,644 resamples per
feature set per grid point.
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg, data as gdata, features as feat, tune
from rashomon import metrics as gm

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")
ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
hp = pd.read_csv(cfg.RECON_OUTPUTS / "model_hyperparameters.csv")

METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]
rows, tuned = [], []

for name, p in sets.items():
    cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
    Xtr, ytr = p.train[cols], p.train[cfg.TARGET]

    for model_name in ("svmLinear", "pcr"):
        r = ref[(ref.model == model_name) & (ref.features == name)]
        if r.empty:
            continue
        t0 = time.time()
        if model_name == "svmLinear":
            res = tune.tune_svm_linear(Xtr, ytr, horizon=cfg.RECON_BEST_HORIZON,
                                       fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["C"]
        else:
            res = tune.tune_pcr(Xtr, ytr, max_components=len(cols),
                                horizon=cfg.RECON_BEST_HORIZON,
                                fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["n_components"]
        m = res.model
        got = gm.model_eval(m.predict(p.train[cols]), ytr,
                            m.predict(p.test[cols]), p.test[cfg.TARGET],
                            m.predict(p.full[cols]), p.full[cfg.TARGET])
        print(f"{model_name:10s} {name:20s} tuned={chosen!s:8s} "
              f"{res.n_resamples} resamples  {time.time()-t0:5.1f}s", flush=True)

        h = hp[(hp.model == model_name) & (hp.features == name)]
        r_param = np.nan
        if len(h):
            col = "svr_C" if model_name == "svmLinear" else "pcr_nComp"
            r_param = pd.to_numeric(h[col].iloc[0], errors="coerce")
        tuned.append({"model": model_name, "features": name,
                      "R_param": r_param, "python_param": chosen,
                      "param_match": bool(np.isclose(float(r_param), float(chosen)))
                      if pd.notna(r_param) else None})

        rr = r.iloc[0]
        for metric in METRICS:
            rows.append({"model": model_name, "features": name, "metric": metric,
                         "R": float(rr[metric]), "python": got[metric],
                         "abs_diff": abs(float(rr[metric]) - got[metric])})

res_df = pd.DataFrame(rows)
res_df["ok"] = res_df.abs_diff < 5e-6

print("\n" + "=" * 100)
print("Tuned-model parity vs saved R model_metrics.csv (tol 5e-6)")
print("=" * 100)
summary = (res_df.groupby(["model", "features"])
           .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
           .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

print("\nSelected hyperparameters vs R:")
print(pd.DataFrame(tuned).to_string(index=False))

bad = res_df[~res_df.ok]
if len(bad):
    print(f"\n{len(bad)}/{len(res_df)} checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res_df)} checks within tolerance.")
print(f"\nOverall max abs diff: {res_df.abs_diff.max():.3e}")
# The script used to reach its last line and then exit 1, because nothing
# creates OUTPUT_DIR on a checkout that has never run anything (review M3).
cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
res_df.to_csv(cfg.OUTPUT_DIR / "parity_tuned_models.csv", index=False)
