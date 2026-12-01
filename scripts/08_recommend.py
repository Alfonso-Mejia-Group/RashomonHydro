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
