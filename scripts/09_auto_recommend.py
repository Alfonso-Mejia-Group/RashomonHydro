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
from rashomon import report as rpt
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
                ma_source_cols=cfg.MA_SOURCE_COLS,
                # Sizes the embargo at each partition boundary. na_approx
                # interpolates inputs across gaps up to this width and does
                # it bidirectionally, so a pre-boundary gap can be filled
                # from a post-boundary reading.
                interp_max_gap_hours=cfg.INTERP_MAXGAP, verbose=True)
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
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = cfg.OUTPUT_DIR / f"tradeoffs_{tag}.png"
        rpt.tradeoff_figure(rec, path=out, title=label)
        rec.candidates.to_csv(cfg.OUTPUT_DIR / f"candidates_{tag}.csv", index=False)
        print(f"\n  figure -> {out.name}")


if __name__ == "__main__":
    main()
