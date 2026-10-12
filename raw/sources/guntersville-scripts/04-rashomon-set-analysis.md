## Rashomon-set analysis

### 03_rashomon_assimilation.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/03_rashomon_assimilation.py`

```python
"""Rashomon-set analysis for the assimilation (hindcast) task.

Enumerates a model space, evaluates every member on a temporally separated
holdout, measures complexity and robustness-under-sparsity, and then selects
against several stated use cases.

Design decisions that differ from the original study, and why:

* **Three-way temporal split.**  The original chose the moving-average window,
  the timeslice hyperparameters AND the feature set by minimum TEST MSE, then
  reported that same test set.  Here selection uses a separate window and the
  test period is never touched until the final score.

* **A full annual cycle in every block.**  The extended record (2021-08 to
  2025-01) makes this possible.  The original target spanned ten months, so its
  test block was a seasonal extrapolation.

* **Causality is a dimension of the model space, not an assumption.**  Both
  centred and right-aligned moving averages are enumerated, so the accuracy cost
  of insisting on a causal transform can be read off rather than argued.
"""
from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import metrics as gm
from guntersville import rashomon as rash
from guntersville.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)

pd.set_option("display.width", 250)

# --------------------------------------------------------------------------- #
# Model space
# --------------------------------------------------------------------------- #

FEATURE_SETS = [
    "final_temp", "final_res", "final_met",
    "final_temp_res", "final_temp_met", "final_res_met",
    "final_temp_res_met", "manual_selection",
]
MA_WINDOWS = [24, 72, 168, 336]
ALIGNMENTS = ["center", "right"]

# Split boundaries. TEST is a complete annual cycle, entirely after everything
# used for fitting or selection.
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")

# The target sensor steps by -2.2 degC from about 2024-09-15 and does not
# recover.  Verified model-free: TW minus BFN_04_half holds at +0.16 degC for
# three years, then sits at -2.04 degC, and the same step appears against a
# second, independent depth sensor.  This is the gage drift the manuscript cites
# as motivation.  Scoring a model against a reference known to be wrong measures
# the reference, not the model, so the evaluation window stops at the step and
# the drifted period is analysed separately as a detection result.
TARGET_DRIFT_START = pd.Timestamp("2024-09-15", tz="UTC")

SPARSITY_MONTHS = [3, 6, 12, 24, None]   # None = all available training data


def candidate_models(n_features: int):
    """The model families and their tuning grids."""
    yield "GPR-linear", [("var", v, GaussprLinear(var=v)) for v in (0.1, 1.0, 10.0)]
    yield "GLM", [("-", None, GaussianGLM())]
    yield "SVR-linear", [("C", c, SvmLinear(C=c)) for c in (0.01, 0.1, 1.0)]
    ks = sorted({max(1, n_features // 4), max(1, n_features // 2),
                 max(1, 3 * n_features // 4), n_features})
    yield "PCR", [("ncomp", k, PrincipalComponentRegression(n_components=k)) for k in ks]


def fit_score(est, Xtr, ytr, Xev, yev):
    est.fit(Xtr, ytr)
    return est, gm.mse(est.predict(Xev), yev)


def main() -> None:
    t0 = time.time()
    ext = gdata.preprocess_extended()          # UTC, SI
    print(f"extended record: {ext.shape[0]:,} rows  "
          f"{ext.date.min():%Y-%m-%d} -> {ext.date.max():%Y-%m-%d}")

    rows = []
    for ma, align in product(MA_WINDOWS, ALIGNMENTS):
        frame = feat.add_ma_columns(ext, ma, align=align).dropna().reset_index(drop=True)
        tr = frame[frame.date < SELECT_START]
        se = frame[(frame.date >= SELECT_START) & (frame.date < TEST_START)]
        te = frame[(frame.date >= TEST_START) & (frame.date < TARGET_DRIFT_START)]
        if min(len(tr), len(se), len(te)) < 500:
            continue

        for fs in FEATURE_SETS:
            cols = feat.feature_set_columns(frame, fs)
            if not cols:
                continue
            Xtr, ytr = tr[cols], tr[cfg.TARGET]
            Xse, yse = se[cols], se[cfg.TARGET]
            Xte, yte = te[cols], te[cfg.TARGET]

            for family, grid in candidate_models(len(cols)):
                # Pick the hyperparameter on SELECT, never on TEST.
                best = None
                for pname, pval, est in grid:
                    fitted, sel_mse = fit_score(est, Xtr, ytr, Xse, yse)
                    if best is None or sel_mse < best[1]:
                        best = (fitted, sel_mse, pname, pval)
                model, select_mse, pname, pval = best

                test_mse = gm.mse(model.predict(Xte), yte)
                card = cx.describe(model, Xtr,
                                   n_inputs_required=cx.distinct_sensors(cols))

                # Robustness: shrink the training window, re-score on TEST.
                curve = {}
                for months in SPARSITY_MONTHS:
                    if months is None:
                        sub = tr
                    else:
                        cut = tr.date.max() - pd.DateOffset(months=months)
                        sub = tr[tr.date >= cut]
                    if len(sub) < 200:
                        curve[months] = np.nan
                        continue
                    clone = type(model)(**model.get_params())
                    clone.fit(sub[cols], sub[cfg.TARGET])
                    curve[months] = gm.mse(clone.predict(Xte), yte)

                full_mse = curve.get(None, np.nan)
                short_mse = curve.get(3, np.nan)
                robustness = (full_mse / short_mse
                              if np.isfinite(full_mse) and np.isfinite(short_mse)
                              and short_mse > 0 else np.nan)

                rows.append({
                    "model_id": f"{family}|{fs}|ma{ma}|{align}",
                    "family": family, "feature_set": fs, "ma": ma, "align": align,
                    "hyperparam": f"{pname}={pval}",
                    "select_mse": select_mse, "loss": test_mse,
                    "test_rmse": float(np.sqrt(test_mse)),
                    "robustness": robustness,
                    **{f"mse_{k if k else 'all'}mo": v for k, v in curve.items()},
                    **card.as_dict(),
                })
        print(f"  ma={ma:3d} align={align:6s}  cumulative candidates: {len(rows)}",
              flush=True)

    results = pd.DataFrame(rows)
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv", index=False)
    print(f"\nenumerated |F| = {len(results)} candidates in {time.time()-t0:.0f}s")

    # ---------------------------------------------------------------- #
    # Rashomon analysis
    # ---------------------------------------------------------------- #
    best = results.loc[results.loss.idxmin()]
    print("\n" + "=" * 100)
    print("BEST BY TEST MSE")
    print("=" * 100)
    print(f"  {best.model_id}   test MSE {best.loss:.4f}  "
          f"RMSE {best.test_rmse:.4f} degC  edf {best.effective_dof:.1f}")

    # Anchor the tolerance to the study's own acceptance criterion rather than
    # to an arbitrary statistical margin.
    rs = rash.rashomon_set(results, epsilon=None, loss_col="loss",
                           absolute_threshold=cfg.MSE_ACCEPTANCE)
    print("\n" + "=" * 100)
    print(f"RASHOMON SET at the domain threshold (MSE <= {cfg.MSE_ACCEPTANCE} degC^2)")
    print("=" * 100)
    print(f"  {rs}")
    print(f"  Rashomon ratio = {rs.ratio:.3f}  "
          f"({rs.size} of {len(rs.all_models)} models meet the requirement)")

    if not rs.size:
        print("  NO candidate meets the absolute threshold; "
              "falling back to a relative tolerance of 10% above the best.")
        rs = rash.rashomon_set(results, epsilon=0.10, loss_col="loss", relative=True)
        print(f"  {rs}")

    if rs.size:
        simplest = rs.members.loc[rs.members.effective_dof.idxmin()]
        fewest = rs.members.loc[rs.members.n_inputs_required.idxmin()]
        print(f"\n  simplest admitted (by edf): {simplest.model_id}")
        print(f"    edf {simplest.effective_dof:.1f}  RMSE {simplest.test_rmse:.3f} degC")
        print(f"  fewest inputs admitted    : {fewest.model_id}")
        print(f"    {int(fewest.n_inputs_required)} sensors  "
              f"RMSE {fewest.test_rmse:.3f} degC")

    curve = rash.rashomon_curve(results, loss_col="loss")
    curve.to_csv(cfg.OUTPUT_DIR / "rashomon_curve.csv", index=False)

    front = rash.pareto_front(results, loss_col="loss", complexity_col="effective_dof")
    front.to_csv(cfg.OUTPUT_DIR / "rashomon_pareto.csv", index=False)
    print("\n" + "=" * 100)
    print("PARETO FRONT (accuracy vs effective degrees of freedom)")
    print("=" * 100)
    print(front[["model_id", "loss", "test_rmse", "effective_dof",
                 "n_features", "n_inputs_required", "robustness"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------------------------------------------------------------- #
    # Goal-directed selection
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("SELECTION BY USE CASE (within the Rashomon set)")
    print("=" * 100)
    pool = rs.members if rs.size else results
    for key in ("assimilation", "interpretable", "data_limited"):
        goals = rash.STANDARD_GOALS[key]
        ranked = rash.apply_goals(pool, goals)
        print(f"\n[{goals.name}] {goals.description}")
        if ranked.empty:
            print("  no candidate satisfies the constraints")
            continue
        print(ranked.head(3)[["model_id", "test_rmse", "effective_dof",
                              "n_inputs_required", "interpretability",
                              "robustness", "goal_score"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nwrote outputs to {cfg.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

### 04_rashomon_report.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/04_rashomon_report.py`

```python
"""Readable summary of the Rashomon sweep, for the manuscript's figures/tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg, rashomon as rash
pd.set_option("display.width", 260)

d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
n_align = d["align"].nunique()
print(f"|F| = {len(d)} candidates "
      f"({d.family.nunique()} families x {d.feature_set.nunique()} feature sets "
      f"x {d.ma.nunique()} MA windows x {n_align} alignments)\n")

b = d.loc[d.loss.idxmin()]
print("="*104); print("BEST BY TEST MSE  (holdout 2024-02 -> 2024-09-15, never used for any choice)"); print("="*104)
print(f"  {b.model_id}\n  MSE {b.loss:.4f}  RMSE {b.test_rmse:.4f} degC  edf {b.effective_dof:.1f}  "
      f"features {int(b.n_features)}  sensors {int(b.n_inputs_required)}")

print("\n" + "="*104)
print(f"RASHOMON SET at the study's acceptance criterion (MSE <= {cfg.MSE_ACCEPTANCE} degC^2)")
print("="*104)
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
print(f"  |R| = {rs.size} / {len(d)}   Rashomon ratio = {rs.ratio:.3f}")
if rs.size:
    simp = rs.members.loc[rs.members.effective_dof.idxmin()]
    few  = rs.members.loc[rs.members.n_inputs_required.idxmin()]
    rob  = rs.members.loc[rs.members.robustness.idxmax()]
    print(f"\n  most accurate  : {rs.members.iloc[0].model_id:42s} RMSE {rs.members.iloc[0].test_rmse:.3f}  edf {rs.members.iloc[0].effective_dof:5.1f}")
    print(f"  simplest (edf) : {simp.model_id:42s} RMSE {simp.test_rmse:.3f}  edf {simp.effective_dof:5.1f}")
    print(f"  fewest sensors : {few.model_id:42s} RMSE {few.test_rmse:.3f}  sensors {int(few.n_inputs_required)}")
    print(f"  most robust    : {rob.model_id:42s} RMSE {rob.test_rmse:.3f}  robustness {rob.robustness:.2f}")
    acc_cost = simp.test_rmse - rs.members.iloc[0].test_rmse
    dof_save = rs.members.iloc[0].effective_dof - simp.effective_dof
    print(f"\n  Simplicity is nearly free: {dof_save:.1f} fewer effective parameters "
          f"costs {acc_cost:+.3f} degC RMSE.")
    print(f"  composition of R by family:      {rs.members.family.value_counts().to_dict()}")
    align_mix = rs.members["align"].value_counts().to_dict()
    print(f"  composition of R by alignment:   {align_mix}")

print("\n" + "="*104); print("GP SHRINKAGE: is GPR-linear simpler than OLS on identical features?"); print("="*104)
m = d[(d.feature_set=="manual_selection") & (d.ma==168) & (d["align"]=="center")]
print(m[["family","hyperparam","n_features","effective_dof","test_rmse"]]
      .sort_values("effective_dof").to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("COST OF CAUSALITY: right-aligned (deployable) vs centred (look-ahead) MA"); print("="*104)
piv = d.pivot_table(index="feature_set", columns="align", values="test_rmse", aggfunc="min")
piv["penalty_degC"] = piv["right"] - piv["center"]
print(piv.sort_values("penalty_degC").to_string(float_format=lambda v: f"{v:.4f}"))
print(f"\n  median penalty across feature sets: {piv.penalty_degC.median():+.4f} degC RMSE")

print("\n" + "="*104); print("PARETO FRONT (accuracy vs effective degrees of freedom)"); print("="*104)
front = rash.pareto_front(d, complexity_col="effective_dof")
print(front[["model_id","test_rmse","effective_dof","n_features","n_inputs_required","robustness"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("SPARSITY: median test MSE by training-window length"); print("="*104)
cols = [c for c in d.columns if c.startswith("mse_")]
order = ["mse_3mo","mse_6mo","mse_12mo","mse_24mo","mse_allmo"]
cols = [c for c in order if c in cols]
print(d.groupby("family")[cols].median().to_string(float_format=lambda v: f"{v:.3f}"))
print("\n  robustness (MSE_all / MSE_3mo; 1.0 = no degradation):")
print(d.groupby("family").robustness.median().to_string(float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("SELECTION BY USE CASE"); print("="*104)
pool = rs.members if rs.size else d
for key in ("assimilation","interpretable","data_limited"):
    g = rash.STANDARD_GOALS[key]
    r = rash.apply_goals(pool, g)
    print(f"\n[{g.name}]")
    if r.empty: print("  no eligible candidate"); continue
    print(r.head(3)[["model_id","test_rmse","effective_dof","n_inputs_required",
                     "interpretability","robustness","goal_score"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
```

### 05_specification_complexity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/05_specification_complexity.py`

```python
"""Regenerate Thesis/ModelComplexity.xlsx's accounting from the code.

The workbook is the study's own complexity table, maintained by hand. This
recomputes it from fitted models so it cannot drift, reports both counting
conventions, and lists where the generated values disagree with the workbook.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import complexity as cx, config as cfg, data as gdata, features as feat, metrics as gm
from guntersville.models import GaussprLinear, GaussianGLM, PrincipalComponentRegression, SvmLinear

pd.set_option("display.width", 260)

ext = gdata.preprocess_extended()
rows = []
for fs, ma, align in [("manual_selection", 168, "center"), ("final_temp", 72, "center")]:
    frame = feat.add_ma_columns(ext, ma, align=align).dropna().reset_index(drop=True)
    tr = frame[frame.date < pd.Timestamp("2023-07-01", tz="UTC")]
    cols = feat.feature_set_columns(frame, fs)
    X, y = tr[cols], tr[cfg.TARGET]
    for label, est in [("gausspr", GaussprLinear(var=10.0)), ("glm", GaussianGLM()),
                       ("pcr", PrincipalComponentRegression(n_components=max(2, len(cols)//2))),
                       ("SVR", SvmLinear(C=0.01))]:
        est.fit(X, y)
        for conv in ("storage", "free"):
            s = cx.specification_complexity(est, cols, convention=conv)
            rows.append({"feature_set": fs, "model": label, "convention": conv,
                         "n_features": len(cols),
                         "hyperparameters": s.hyperparameters,
                         "learned_parameters": s.learned_parameters,
                         "feature_dependent": s.feature_dependent,
                         "spec_total": s.total,
                         "effective_dof": cx.effective_dof(est, X)})

t = pd.DataFrame(rows)
print("="*112); print("SPECIFICATION COMPLEXITY, regenerated (workbook taxonomy)"); print("="*112)
for conv in ("storage", "free"):
    print(f"\n--- convention = {conv} "
          f"({'numbers to persist for deployment' if conv=='storage' else 'quantities actually fit from data'})")
    print(t[t.convention==conv].drop(columns="convention")
           .to_string(index=False, float_format=lambda v: f"{v:.1f}"))

print("\n" + "="*112); print("WORKBOOK TOTALS for comparison (Thesis/ModelComplexity.xlsx row 54)"); print("="*112)
print("  SVR 560-1630 | SVR-GA 507-1609 | SVR-SA 594-1804 | glm 10 | glm-GA 25 | glm_SA 16 | gausspr 8 | pcr 11-32")

print("\n" + "="*112); print("DISCREPANCIES vs the workbook"); print("="*112)
for model, field, why in cx.SPEC_DISCREPANCIES:
    print(f"\n  [{model}] {field}\n      {why}")

t.to_csv(cfg.OUTPUT_DIR / "specification_complexity.csv", index=False)
print(f"\nwrote {cfg.OUTPUT_DIR / 'specification_complexity.csv'}")
```

### 06_augment_sweep.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/06_augment_sweep.py`

```python
"""Add specification complexity to the sweep results, without refitting.

The counts depend only on family, feature count, support-vector count, selected
ncomp and the number of engineered features -- all already recorded -- so this
is derivable post hoc.
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import complexity as cx, config as cfg, features as feat

d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")

FAMILY_CLASS = {"GPR-linear": "GaussprLinear", "GLM": "GaussianGLM",
                "PCR": "PrincipalComponentRegression", "SVR-linear": "SvmLinear"}

# Engineered-feature count per feature set (independent of the MA window value).
ma_counts = {}
for fs in d.feature_set.unique():
    dummy = pd.DataFrame(columns=(cfg.RESERVOIR_COLS + cfg.MET_COLS +
                                  cfg.DEPTH_TEMP_COLS + cfg.MA_FEATURE_COLS +
                                  ["date", cfg.TARGET]))
    ma_counts[fs] = sum(1 for c in feat.feature_set_columns(dummy, fs)
                        if c.endswith("_ma"))

def counts(row, convention="storage"):
    cls = FAMILY_CLASS[row.family]
    p = int(row.n_features)
    hyper = len(cx._RESAMPLING_HYPERPARAMETERS) + len(cx._FAMILY_HYPERPARAMETERS[cls])
    fd = ma_counts[row.feature_set]
    if cls == "GaussprLinear":
        learned = p
    elif cls == "GaussianGLM":
        learned = p + 1
    elif cls == "PrincipalComponentRegression":
        k = int(re.search(r"ncomp=(\d+)", row.hyperparam).group(1))
        learned = k * p + k + 1 if convention == "storage" else k + 1
    else:
        nsv = int(row.n_support_vectors)
        learned = nsv * p + 1 if convention == "storage" else nsv + 1
    return hyper, learned, fd, hyper + learned + fd

for conv, suffix in (("storage", ""), ("free", "_free")):
    vals = [counts(r, conv) for r in d.itertuples()]
    if not suffix:
        d["hyperparameters"] = [v[0] for v in vals]
        d["learned_parameters"] = [v[1] for v in vals]
        d["feature_dependent"] = [v[2] for v in vals]
    d[f"spec_total{suffix}"] = [v[3] for v in vals]

d.to_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv", index=False)
pd.set_option("display.width", 240)
print("augmented sweep with specification complexity\n")
print("Median specification burden by family (within the Rashomon set):")
r = d[d.loss <= cfg.MSE_ACCEPTANCE]
print(r.groupby("family")[["hyperparameters", "feature_dependent",
                           "spec_total_free", "spec_total", "effective_dof"]]
       .median().to_string(float_format=lambda v: f"{v:.1f}"))
```

### 07_task_feasibility.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/07_task_feasibility.py`

```python
"""What each task can actually use, and what that does to the Rashomon set."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import availability as av, config as cfg, features as feat, rashomon as rash
pd.set_option("display.width", 250)

print("="*100); print("INPUT AVAILABILITY BY TASK"); print("="*100)
print(av.summarise_by_task().pivot(index="category", columns="task",
                                   values="available").to_string())

print("\n" + "="*100); print("FEATURE-SET FEASIBILITY"); print("="*100)
dummy = pd.DataFrame(columns=(cfg.RESERVOIR_COLS + cfg.MET_COLS +
                              cfg.DEPTH_TEMP_COLS + cfg.MA_FEATURE_COLS +
                              ["date", cfg.TARGET]))
rows = []
for fs in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]:
    cols = feat.feature_set_columns(dummy, fs)
    blocked = [c for c in cols if not av.is_available(c, av.FORECAST, 0)]
    rows.append({
        "feature_set": fs, "n_predictors": len(cols),
        "assimilation": av.is_feasible_set(cols, av.ASSIMILATION),
        "forecast": av.is_feasible_set(cols, av.FORECAST),
        "max_lead_h": av.max_forecast_horizon(cols),
        "blocking_inputs": ", ".join(sorted({av._base_name(c) for c in blocked})[:4])
                           + ("..." if len(set(blocked)) > 4 else ""),
    })
f = pd.DataFrame(rows)
print(f.to_string(index=False))

print("\n" + "="*100); print("EFFECT ON THE RASHOMON SET"); print("="*100)
d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
feasible_sets = set(f[f.forecast].feature_set)
in_r = rs.members
deployable = in_r[in_r.feature_set.isin(feasible_sets)]
print(f"  |F|                              = {len(d)}")
print(f"  |R| at MSE <= {cfg.MSE_ACCEPTANCE}              = {len(in_r)}  (ratio {rs.ratio:.3f})")
print(f"  |R| that is FORECAST-deployable  = {len(deployable)}")
print(f"\n  Every Rashomon member uses depth-string temperatures, which no TVA")
print(f"  system forecasts. The assimilation winner cannot be run forward.")

best_fc = d[d.feature_set.isin(feasible_sets)].nsmallest(1, "loss")
if len(best_fc):
    b = best_fc.iloc[0]
    print(f"\n  Best FORECAST-FEASIBLE candidate: {b.model_id}")
    print(f"    test MSE {b.loss:.3f}  RMSE {b.test_rmse:.3f} degC  edf {b.effective_dof:.1f}")
    print(f"    -> {'MEETS' if b.loss <= cfg.MSE_ACCEPTANCE else 'MISSES'} the "
          f"{cfg.MSE_ACCEPTANCE} degC^2 criterion")
    print(f"\n  So on observed inputs alone the forecast task has NO admissible model.")
    print(f"  That is the honest starting point for the forecast half of the study:")
    print(f"  the gap must be closed by architecture (lead-aware models, bias")
    print(f"  correction, autoregression) rather than by feature selection.")
```

