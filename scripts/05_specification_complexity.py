"""Regenerate Thesis/ModelComplexity.xlsx's accounting from the code.

The workbook is the study's own complexity table, maintained by hand. This
recomputes it from fitted models so it cannot drift, reports both counting
conventions, and lists where the generated values disagree with the workbook.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg, data as gdata, features as feat
from rashomon import complexity as cx, metrics as gm
from rashomon.models import GaussprLinear, GaussianGLM, PrincipalComponentRegression, SvmLinear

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

# Nothing creates OUTPUT_DIR on a checkout that has never run, so
# this used to do all its work and then fail on the write (M3).
cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
t.to_csv(cfg.OUTPUT_DIR / "specification_complexity.csv", index=False)
print(f"\nwrote {cfg.OUTPUT_DIR / 'specification_complexity.csv'}")
