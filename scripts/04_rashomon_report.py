"""Readable summary of the Rashomon sweep, for the manuscript's figures/tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg
from rashomon import sets as rash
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
