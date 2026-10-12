## Model recommendation and selection

### 08_recommend.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/08_recommend.py`

```python
"""End-to-end demonstration: output + inputs + criteria -> recommendation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import availability as av, config as cfg, data as gdata, features as feat
from guntersville.framework import Criteria, SearchSpace, recommend
pd.set_option("display.width", 250)

# ---- what the user supplies ------------------------------------------------ #
TARGET = "TW"
frame = feat.add_ma_columns(gdata.preprocess_extended(), 72, align="right")
frame = frame.dropna().reset_index(drop=True)

inventory = av.bfn_inventory()
FEATURE_SETS = {n: feat.feature_set_columns(frame, n)
                for n in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]}

SEL = pd.Timestamp("2023-07-01", tz="UTC")
TEST = pd.Timestamp("2024-02-01", tz="UTC")
DRIFT = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here
train = frame.date < SEL
select = (frame.date >= SEL) & (frame.date < TEST)
test = (frame.date >= TEST) & (frame.date < DRIFT)

space = SearchSpace(sparsity_months=(3, 12, None))

for label, crit in [
    ("OPERATIONAL FORECAST — robustness and maintainability dominate",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.25, "missing_robustness": 0.25, "robustness": 0.20,
                       "n_inputs_required": 0.15, "effective_dof": 0.15},
              description="Runs every cycle; a lost sensor must not stop it.")),
    ("REGULATORY SUBMISSION — parsimony and attribution dominate",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              constraints={"interpretability_rank": 0},
              weights={"effective_dof": 0.30, "spec_total": 0.20,
                       "features_for_90pct": 0.15, "n_inputs_required": 0.15,
                       "loss": 0.20},
              description="Must survive review; every choice is checkable.")),
    ("NEW SITE — months of record, not years",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"robustness": 0.45, "loss": 0.25, "effective_dof": 0.20,
                       "n_inputs_required": 0.10},
              description="Degradation on a short record is the binding concern.")),
]:
    rec = recommend(frame, TARGET, FEATURE_SETS, train, select, test,
                    criteria=crit, space=space, inventory=inventory)
    print("\n" + "#" * 96); print("# " + label); print("#" * 96)
    print(rec.explain())

    if label.startswith("OPERATIONAL"):
        rec.candidates.to_csv(cfg.OUTPUT_DIR / "framework_candidates.csv", index=False)
        print(f"\n(wrote {len(rec.candidates)} characterised candidates to "
              f"outputs/framework_candidates.csv)")
```

### 09_auto_recommend.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/09_auto_recommend.py`

```python
"""End-to-end demonstration of the recommendation framework.

The user supplies an output variable, candidate inputs and operational criteria.
Everything else is searched: transformation, feature subset, model family,
hyperparameters. The result is a pipeline specification plus a full account of
the decisions and of anything that had to be softened.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from guntersville import availability as av
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import report as rpt
from guntersville.autosearch import auto_recommend
from guntersville.framework import Criteria, SearchSpace

pd.set_option("display.width", 250)

# --------------------------------------------------------------------------- #
# What the user provides
# --------------------------------------------------------------------------- #
TARGET = "TW"
raw = gdata.preprocess_extended()          # UTC, SI
inventory = av.bfn_inventory()

SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here

space = SearchSpace(ma_windows=(72, 336), sparsity_months=(3, None),
                    gp_var=(1.0, 10.0), svr_c=(0.01, 0.1),
                    pcr_fractions=(0.25, 0.5, 1.0))

CASES = [
    ("A. OPERATIONAL FORECAST -- must survive a lost sensor",
     Criteria(task=av.FORECAST, lead_hours=120,
              accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.25, "missing_robustness": 0.25,
                       "robustness": 0.20, "n_inputs_required": 0.15,
                       "effective_dof": 0.15},
              description="Issued every cycle to drive Delft3D.")),
    ("B. ASSIMILATION -- gap-fill a completed record",
     Criteria(task=av.ASSIMILATION,
              accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.45, "effective_dof": 0.20,
                       "missing_robustness": 0.20, "n_inputs_required": 0.15},
              description="Run once, offline, every sensor available.")),
    ("C. DELIBERATELY INFEASIBLE -- 0.1 degC^2 and <=3 sensors",
     Criteria(task=av.ASSIMILATION,
              accuracy_threshold=0.1,
              constraints={"n_inputs_required": 3},
              weights={"loss": 0.5, "effective_dof": 0.25,
                       "n_inputs_required": 0.25},
              description="Tests what happens when the request cannot be met.")),
]


def main() -> None:
    for label, criteria in CASES:
        print("\n" + "#" * 96)
        print("# " + label)
        print("#" * 96)
        try:
            rec = auto_recommend(
                raw, TARGET, SELECT_START, TEST_START, TEST_END,
                criteria=criteria, space=space, inventory=inventory,
                ma_source_cols=cfg.MA_SOURCE_COLS, verbose=True)
        except ValueError as exc:
            print(f"  SEARCH FAILED: {exc}")
            continue

        print()
        print(rec.explain())
        print()
        print(rec.pipeline.to_text())
        print()
        print(rpt.decision_trail(rec))

        tag = label.split(".")[0].strip().lower()
        out = cfg.OUTPUT_DIR / f"tradeoffs_{tag}.png"
        rpt.tradeoff_figure(rec, path=out, title=label)
        rec.candidates.to_csv(cfg.OUTPUT_DIR / f"candidates_{tag}.csv", index=False)
        print(f"\n  figure -> {out.name}")


if __name__ == "__main__":
    main()
```

### 10_taxonomy_select.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/10_taxonomy_select.py`

```python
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
```

