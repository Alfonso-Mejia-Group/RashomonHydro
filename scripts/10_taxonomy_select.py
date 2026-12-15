"""Three-axis model selection, end to end.

The user's inputs, in order:
  1. data
  2. model use      -- simulation/assimilation or forecast
  3. output type    -- deterministic or probabilistic
  4. axis weights   -- accuracy / maintainability / interpretability
     (optionally metric weights within an axis; equal by default)

Everything else is searched and scored. No hard constraints -- the user sets weights
only, so the problem cannot be over-specified into infeasibility, and every
candidate remains visible and comparable across metrics and categories.

Three partitions, as 11_export_dashboard_data.py uses. This script ran on two
until December 2026 -- fit on everything before TEST_START, then rank all 400-odd
candidates on the test block -- so the winner was the best of |F| draws from the
block its scores were then read from. The metric columns `taxonomy.score` ranks
on now come from SELECT; the same metrics on the test block are carried beside
them as `holdout_*` and are read after the ranking is settled.
"""
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import availability as av
from rashomon import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from rashomon import scoring as sc
from rashomon import taxonomy as tx
from rashomon import transforms as tfm
from rashomon import taxonomy_plot as txp
from rashomon.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)

pd.set_option("display.width", 250)

SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")   # ranking starts here
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")     # reporting starts here
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")       # target sensor fails here

FAMILIES = {
    "GPR-linear": [("var", v, (lambda v=v: GaussprLinear(var=v))) for v in (1.0, 10.0)],
    "GLM": [("-", None, GaussianGLM)],
    "SVR-linear": [("C", c, (lambda c=c: SvmLinear(C=c))) for c in (0.01, 0.1)],
    "PCR": [("ncomp", k, (lambda k=k: PrincipalComponentRegression(n_components=k)))
            for k in (2, 6)],
}


def enumerate_candidates(raw, target, model_use, inventory, ma_windows=(72, 336)):
    """Search transformations x feature sets x families x hyperparameters."""
    task = (av.FORECAST if model_use == tx.ModelUse.FORECAST else av.ASSIMILATION)
    aligns = ("right",) if model_use == tx.ModelUse.FORECAST else ("right", "center")

    rows = []
    for ma, align in product(ma_windows, aligns):
        frame = feat.add_ma_columns(raw, ma, align=align,
                                    source_cols=cfg.MA_SOURCE_COLS)
        frame = frame.dropna().reset_index(drop=True)

        # Embargo the TRAILING edge of each partition: a centred ma=336 window
        # at time t spans t +/- 168 h, so without a gap the end of the training
        # block is built partly from selection readings. Leading edges are
        # left alone -- looking back into the previous partition is what a
        # deployed model does.
        gap = pd.Timedelta(hours=tfm.embargo_hours([ma], [align],
                                                   cfg.INTERP_MAXGAP))
        tr = frame[frame.date < SELECT_START - gap]
        se = frame[(frame.date >= SELECT_START) & (frame.date < TEST_START - gap)]
        te = frame[(frame.date >= TEST_START) & (frame.date < TEST_END)]
        # Gate on what builds a candidate, never on what reports it.
        if min(len(tr), len(se)) < 500:
            continue
        if len(te) < 500:
            print(f"    NOTE ma={ma} {align}: only {len(te)} test rows", flush=True)

        for fs in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]:
            cols = feat.feature_set_columns(frame, fs)
            if not cols:
                continue
            # Model use sets the data path: a forecast model can only be built
            # from inputs that will exist at issue time, so infeasible sets are
            # not candidates rather than poor ones.
            if not inventory.is_feasible_set(cols, task, 0.0):
                continue
            for family, grid in FAMILIES.items():
                for pname, pval, factory in grid:
                    model = factory().fit(tr[cols], tr[target])
                    edf = cx.effective_dof(model, tr[cols])
                    # Scored twice against the same fit. The SELECT scores keep
                    # the plain metric names, because those are the names
                    # `taxonomy.score` ranks on; the TEST scores go in under
                    # holdout_ and nothing upstream of the ranking reads them.
                    m = sc.score_candidate(
                        model, factory, tr, se, cols, target,
                        effective_dof=edf,
                        n_inputs=cx.distinct_sensors(cols))
                    held = sc.score_candidate(
                        model, factory, tr, te, cols, target,
                        effective_dof=edf,
                        n_inputs=cx.distinct_sensors(cols))
                    m.update({f"holdout_{k}": v for k, v in held.items()
                              if k not in ("is_probabilistic", "inputs_available")})
                    m["model_id"] = f"{family}|{fs}|ma{ma}|{align}"
                    m["family"] = family
                    m["feature_set"] = fs
                    m["ma"] = ma
                    m["align"] = align
                    m["hyperparam"] = f"{pname}={pval}"
                    m["effective_dof"] = edf
                    rows.append(m)
        print(f"  ma={ma:4d} align={align:6s}  candidates so far: {len(rows)}",
              flush=True)
    return pd.DataFrame(rows)


def report_holdout(ranked) -> None:
    """The winner's level skill on the block that ranked nothing.

    Printed after `tx.explain`, never before, and never fed back into the
    ranking. The gap is the optimism of choosing the best of several hundred
    candidates; a two-way split reported it as zero because there was no
    second block for it to show up in.
    """
    if "eligible" not in ranked.columns or "holdout_level_skill" not in ranked.columns:
        return
    # `tx.score` sorts by overall_score and NaNs the ineligible, so the first
    # eligible row is the winner `tx.explain` just named.
    elig = ranked[ranked["eligible"].astype(bool)]
    if elig.empty:
        return
    w = elig.iloc[0]
    sel, held = w.get("level_skill"), w.get("holdout_level_skill")
    if sel is None or held is None or not (np.isfinite(sel) and np.isfinite(held)):
        return
    print(f"  holdout check: {w.model_id}  level_skill {sel:.4f} (select) -> "
          f"{held:.4f} (test), {held - sel:+.4f}")
    scored = elig[np.isfinite(elig["holdout_level_skill"])]
    if len(scored) > 1:
        top = scored.loc[scored["holdout_level_skill"].idxmax()]
        if top.model_id != w.model_id:
            # Skill is higher-is-better, so the cost is the winner's shortfall
            # against the best available -- a positive number.
            print(f"    best available on test was {top.model_id} at "
                  f"{top.holdout_level_skill:.4f}; ranking honestly cost "
                  f"{top.holdout_level_skill - held:+.4f} skill")


def main() -> None:
    raw = gdata.preprocess_extended()
    inventory = av.bfn_inventory()

    for model_use in (tx.ModelUse.SIMULATION, tx.ModelUse.FORECAST):
        print("\n" + "#" * 92)
        print(f"# MODEL USE: {model_use.value}")
        print("#" * 92)
        t0 = time.time()
        candidates = enumerate_candidates(raw, cfg.TARGET, model_use, inventory)
        print(f"  enumerated {len(candidates)} candidates in {time.time() - t0:.0f}s")

        for output_type, weights, label in [
            (tx.OutputType.DETERMINISTIC, {"accuracy": 1, "maintainability": 1,
                                           "interpretability": 1},
             "equal weights"),
            (tx.OutputType.DETERMINISTIC, {"accuracy": 3, "maintainability": 1,
                                           "interpretability": 1},
             "accuracy-led"),
            (tx.OutputType.PROBABILISTIC, {"accuracy": 1, "maintainability": 2,
                                           "interpretability": 2},
             "probabilistic, governance-led"),
        ]:
            prefs = tx.Preferences(model_use=model_use, output_type=output_type,
                                  axis_weights=weights, description=label)
            ranked = tx.score(candidates, prefs)
            print("\n" + "-" * 92)
            print(f"[{label}]")
            print("-" * 92)
            print(tx.explain(ranked, prefs, top=3))
            report_holdout(ranked)

            tag = f"{model_use.value}_{label.split(',')[0].replace(' ', '_')}"
            cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            txp.selection_figure(ranked, prefs,
                                 path=cfg.OUTPUT_DIR / f"selection_{tag}.png",
                                 title=f"{model_use.value} — {label}")
            ranked.to_csv(cfg.OUTPUT_DIR / f"selection_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
