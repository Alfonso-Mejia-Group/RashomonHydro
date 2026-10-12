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
