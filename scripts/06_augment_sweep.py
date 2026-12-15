"""Add specification complexity to the sweep results, without refitting.

The counts depend only on family, feature count, support-vector count, selected
ncomp and the number of engineered features -- all already recorded -- so this
is derivable post hoc.
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg, features as feat
from rashomon import complexity as cx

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

# Nothing creates OUTPUT_DIR on a checkout that has never run, so
# this used to do all its work and then fail on the write (M3).
cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
d.to_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv", index=False)
pd.set_option("display.width", 240)
print("augmented sweep with specification complexity\n")
print("Median specification burden by family (within the Rashomon set):")
# `loss` is 03's SELECT loss, so membership here is decided before the holdout
# is read -- as it must be, or the set is a fact about the block it reports.
r = d[d.loss <= cfg.MSE_ACCEPTANCE]
print(r.groupby("family")[["hyperparameters", "feature_dependent",
                           "spec_total_free", "spec_total", "effective_dof"]]
       .median().to_string(float_format=lambda v: f"{v:.1f}"))
