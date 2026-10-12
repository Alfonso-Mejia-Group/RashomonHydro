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
"""
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import availability as av
from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import scoring as sc
from guntersville import taxonomy as tx
from guntersville import taxonomy_plot as txp
from guntersville.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)

pd.set_option("display.width", 250)

SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here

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
        tr = frame[frame.date < TEST_START]
        te = frame[(frame.date >= TEST_START) & (frame.date < TEST_END)]
        if min(len(tr), len(te)) < 500:
            continue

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
                    m = sc.score_candidate(
                        model, factory, tr, te, cols, target,
                        effective_dof=edf,
                        n_inputs=cx.distinct_sensors(cols))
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

            tag = f"{model_use.value}_{label.split(',')[0].replace(' ', '_')}"
            txp.selection_figure(ranked, prefs,
                                 path=cfg.OUTPUT_DIR / f"selection_{tag}.png",
                                 title=f"{model_use.value} — {label}")
            ranked.to_csv(cfg.OUTPUT_DIR / f"selection_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
