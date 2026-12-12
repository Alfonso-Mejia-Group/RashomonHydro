"""Readable summary of the Rashomon sweep, for the manuscript's figures/tables.

Reads 03's table, which ranks on SELECT. Every heading below says which block
its number came from, because the two used to be the same column and the
figures drawn from it read as test scores when they were selection scores.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg
from rashomon import sets as rash
pd.set_option("display.width", 260)

d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
# A table written before December 2026 has `loss` holding the TEST MSE, and
# every Rashomon number below would then be a fact about the block it reports.
# Refusing is the only safe reading: the column name alone cannot tell them
# apart, so a stale file would print confidently and wrongly.
missing = [c for c in ("select_rmse", "holdout_mse") if c not in d.columns]
if missing:
    raise SystemExit(
        f"rashomon_assimilation.csv predates the select/test split (no "
        f"{', '.join(missing)}). Its `loss` column is the TEST loss, so the "
        f"Rashomon set and every ranking below would be chosen on the block "
        f"they are reported on. Re-run scripts/03_rashomon_assimilation.py.")
n_align = d["align"].nunique()
print(f"|F| = {len(d)} candidates "
      f"({d.family.nunique()} families x {d.feature_set.nunique()} feature sets "
      f"x {d.ma.nunique()} MA windows x {n_align} alignments)\n")

b = d.loc[d.loss.idxmin()]
# SVR has no hat matrix, so its effective DoF is undefined -- and since the
# ranking moved to select, an SVR is what wins. Printing "nan" where a number
# belongs invites it to be read as zero.
def _edf(v):
    return f"{v:.1f}" if np.isfinite(v) else "n/a"
print("="*104)
print("BEST BY SELECT MSE  (select 2023-07 -> 2024-02; the holdout decides nothing)")
print("="*104)
print(f"  {b.model_id}\n  select MSE {b.loss:.4f}  RMSE {b.select_rmse:.4f} degC"
      f"  edf {_edf(b.effective_dof)}  features {int(b.n_features)}  "
      f"sensors {int(b.n_inputs_required)}")
print(f"  on the holdout (2024-02 -> 2024-09-15, read once, after): "
      f"MSE {b.holdout_mse:.4f}  RMSE {b.test_rmse:.4f} degC")

print("\n" + "="*104)
print(f"RASHOMON SET at the study's acceptance criterion "
      f"(SELECT MSE <= {cfg.MSE_ACCEPTANCE} degC^2)")
print("="*104)
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
print(f"  |R| = {rs.size} / {len(d)}   Rashomon ratio = {rs.ratio:.3f}")
if rs.size:
    simp = rs.members.loc[rs.members.effective_dof.idxmin()]
    few  = rs.members.loc[rs.members.n_inputs_required.idxmin()]
    rob  = rs.members.loc[rs.members.robustness.idxmax()]
    # Membership and all four superlatives are decided on select; the RMSE
    # shown beside each is its holdout score, which chose nothing.
    top = rs.members.iloc[0]
    print(f"\n  (chosen on select; RMSE columns are select -> holdout)")
    print(f"  most accurate  : {top.model_id:42s} {top.select_rmse:.3f} -> {top.test_rmse:.3f}  edf {_edf(top.effective_dof):>5s}")
    print(f"  simplest (edf) : {simp.model_id:42s} {simp.select_rmse:.3f} -> {simp.test_rmse:.3f}  edf {_edf(simp.effective_dof):>5s}")
    print(f"  fewest sensors : {few.model_id:42s} {few.select_rmse:.3f} -> {few.test_rmse:.3f}  sensors {int(few.n_inputs_required)}")
    print(f"  most robust    : {rob.model_id:42s} {rob.select_rmse:.3f} -> {rob.test_rmse:.3f}  robustness {rob.robustness:.2f}")

    # The simplicity trade needs a comparator with a defined complexity, and
    # the most accurate member no longer has one. Taking the most accurate
    # member that DOES is the honest substitute; saying so is the point,
    # because an undefined edf differenced against a number is not zero cost,
    # it is no comparison at all.
    ref = rs.members[np.isfinite(rs.members.effective_dof)]
    if len(ref):
        ref = ref.iloc[0]
        note = "" if ref.model_id == top.model_id else (
            f"\n  (against {ref.model_id}, the most accurate member with a "
            f"defined edf; {top.model_id} has none)")
        print(f"\n  Simplicity is nearly free: "
              f"{ref.effective_dof - simp.effective_dof:.1f} fewer effective "
              f"parameters costs {simp.select_rmse - ref.select_rmse:+.3f} degC "
              f"RMSE on select ({simp.test_rmse - ref.test_rmse:+.3f} on "
              f"holdout).{note}")
    print(f"  composition of R by family:      {rs.members.family.value_counts().to_dict()}")
    align_mix = rs.members["align"].value_counts().to_dict()
    print(f"  composition of R by alignment:   {align_mix}")

print("\n" + "="*104); print("GP SHRINKAGE: is GPR-linear simpler than OLS on identical features?"); print("="*104)
m = d[(d.feature_set=="manual_selection") & (d.ma==168) & (d["align"]=="center")]
print(m[["family","hyperparam","n_features","effective_dof","select_rmse","test_rmse"]]
      .sort_values("effective_dof").to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("COST OF CAUSALITY: right-aligned (deployable) vs centred (look-ahead) MA"); print("="*104)
# On SELECT. The question is what insisting on a causal transform costs in
# achievable accuracy, and "achievable" is decided where selection happens:
# a minimum taken over candidates on the holdout is an argmax on the block
# that is supposed to decide nothing, and would have reported the luckiest
# draw per alignment rather than the better transform.
piv = d.pivot_table(index="feature_set", columns="align", values="select_rmse", aggfunc="min")
piv["penalty_degC"] = piv["right"] - piv["center"]
print(piv.sort_values("penalty_degC").to_string(float_format=lambda v: f"{v:.4f}"))
print(f"\n  median penalty across feature sets: {piv.penalty_degC.median():+.4f} degC RMSE (select)")
hp = d.pivot_table(index="feature_set", columns="align", values="test_rmse", aggfunc="min")
print(f"  the same statistic on the holdout, for comparison only: "
      f"{(hp['right'] - hp['center']).median():+.4f} degC RMSE")

print("\n" + "="*104); print("PARETO FRONT (accuracy vs effective degrees of freedom)"); print("="*104)
front = rash.pareto_front(d, complexity_col="effective_dof")   # loss = select
print(front[["model_id","select_rmse","test_rmse","effective_dof","n_features","n_inputs_required","robustness"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("SPARSITY: median SELECT MSE by training-window length"); print("="*104)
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
    print(r.head(3)[["model_id","select_rmse","test_rmse","effective_dof",
                     "n_inputs_required","interpretability","robustness","goal_score"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
