## R-to-Python parity checks

### 02_check_tuned_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/02_check_tuned_parity.py`

```python
"""Parity for the TUNED models (svmLinear, pcr) against the saved R outputs.

These need caret's timeslice resampling reproduced, because the resampling picks
the tuning value that the final model is then fit with.  ~1,644 resamples per
feature set per grid point.
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg, data as gdata, features as feat, metrics as gm, tune

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")
ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
hp = pd.read_csv(cfg.RECON_OUTPUTS / "model_hyperparameters.csv")

METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]
rows, tuned = [], []

for name, p in sets.items():
    cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
    Xtr, ytr = p.train[cols], p.train[cfg.TARGET]

    for model_name in ("svmLinear", "pcr"):
        r = ref[(ref.model == model_name) & (ref.features == name)]
        if r.empty:
            continue
        t0 = time.time()
        if model_name == "svmLinear":
            res = tune.tune_svm_linear(Xtr, ytr, horizon=cfg.RECON_BEST_HORIZON,
                                       fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["C"]
        else:
            res = tune.tune_pcr(Xtr, ytr, max_components=len(cols),
                                horizon=cfg.RECON_BEST_HORIZON,
                                fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["n_components"]
        m = res.model
        got = gm.model_eval(m.predict(p.train[cols]), ytr,
                            m.predict(p.test[cols]), p.test[cfg.TARGET],
                            m.predict(p.full[cols]), p.full[cfg.TARGET])
        print(f"{model_name:10s} {name:20s} tuned={chosen!s:8s} "
              f"{res.n_resamples} resamples  {time.time()-t0:5.1f}s", flush=True)

        h = hp[(hp.model == model_name) & (hp.features == name)]
        r_param = np.nan
        if len(h):
            col = "svr_C" if model_name == "svmLinear" else "pcr_nComp"
            r_param = pd.to_numeric(h[col].iloc[0], errors="coerce")
        tuned.append({"model": model_name, "features": name,
                      "R_param": r_param, "python_param": chosen,
                      "param_match": bool(np.isclose(float(r_param), float(chosen)))
                      if pd.notna(r_param) else None})

        rr = r.iloc[0]
        for metric in METRICS:
            rows.append({"model": model_name, "features": name, "metric": metric,
                         "R": float(rr[metric]), "python": got[metric],
                         "abs_diff": abs(float(rr[metric]) - got[metric])})

res_df = pd.DataFrame(rows)
res_df["ok"] = res_df.abs_diff < 5e-6

print("\n" + "=" * 100)
print("Tuned-model parity vs saved R model_metrics.csv (tol 5e-6)")
print("=" * 100)
summary = (res_df.groupby(["model", "features"])
           .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
           .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

print("\nSelected hyperparameters vs R:")
print(pd.DataFrame(tuned).to_string(index=False))

bad = res_df[~res_df.ok]
if len(bad):
    print(f"\n{len(bad)}/{len(res_df)} checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res_df)} checks within tolerance.")
print(f"\nOverall max abs diff: {res_df.abs_diff.max():.3e}")
res_df.to_csv(cfg.OUTPUT_DIR / "parity_tuned_models.csv", index=False)
```

### check_model_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/check_model_parity.py`

```python
"""Parity check for the untuned models against GuntersvilleReconstruction outputs.

gaussprLinear and glm have no tuning parameters, so caret's timeslice resampling
does not influence the final fit -- the final model is simply fit on the whole
training block.  That makes them checkable without reproducing ~1600 resamples
per candidate, and makes them a clean end-to-end test of the data pipeline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata, features as feat, metrics as gm
from guntersville.models import GaussprLinear, GaussianGLM

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")

print("Feature set shapes (train / test / full) and predictor counts:")
for name, p in sets.items():
    npred = len([c for c in p.train.columns if c not in ("date", cfg.TARGET)])
    print(f"  {name:22s} {len(p.train):6d} {len(p.test):6d} {len(p.full):6d}   {npred:3d} predictors")

ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]

rows = []
for model_name, factory in [("gaussprLinear", GaussprLinear), ("glm", GaussianGLM)]:
    for set_name, p in sets.items():
        r = ref[(ref.model == model_name) & (ref.features == set_name)]
        if r.empty:
            continue
        r = r.iloc[0]
        cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
        est = factory().fit(p.train[cols], p.train[cfg.TARGET])
        got = gm.model_eval(
            est.predict(p.train[cols]), p.train[cfg.TARGET],
            est.predict(p.test[cols]), p.test[cfg.TARGET],
            est.predict(p.full[cols]), p.full[cfg.TARGET],
        )
        for metric in METRICS:
            rv, pv = float(r[metric]), got[metric]
            rows.append({"model": model_name, "features": set_name, "metric": metric,
                         "R": rv, "python": pv, "abs_diff": abs(rv - pv)})

res = pd.DataFrame(rows)
res["ok"] = res.abs_diff < 5e-6

print("\n" + "=" * 110)
print("Parity vs saved R model_metrics.csv   (tolerance 5e-6 absolute)")
print("=" * 110)
summary = (res.groupby(["model", "features"])
             .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
             .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

bad = res[~res.ok]
if len(bad):
    print(f"\n{len(bad)} of {len(res)} individual checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res)} checks within tolerance.")

print(f"\nOverall max absolute difference: {res.abs_diff.max():.3e}")
```

### check_preprocess_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/check_preprocess_parity.py`

```python
"""Verify the Python preprocessing reproduces the NA counts recorded in the R.

The R scripts embed their own console output as comments.  Those counts are the
only ground truth available without an R install, and they pin down every
interpolation rule, so they make a tight parity test.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata

pd.set_option("display.width", 200)

# --- Expected values, transcribed from the R comment blocks ----------------- #
# GuntersvilleReconstruction.R lines 116-119 / GuntersvillePrediction.R 109-111
MET_NA_EXPECTED = {"TA": 877, "TD": 2509, "PP": 1654, "RW": 1328, "US": 1668, "UD": 1669}
# GuntersvillePrediction.R lines 117-120 (merged res+met+TW, before na.omit)
MERGED_NA_EXPECTED = {"PP": 95, "US": 21, "UD": 21}


def check(label, got, expected):
    ok = True
    rows = []
    for k, want in expected.items():
        have = int(got.get(k, -1))
        flag = "OK " if have == want else "XX "
        ok &= have == want
        rows.append(f"  {flag}{k:10s} expected {want:6d}   got {have:6d}")
    print(f"{label}: {'PASS' if ok else 'MISMATCH'}")
    print("\n".join(rows))
    return ok


print("=" * 72)
print("Stage 1: met preprocessing (full record, after interpolation)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    met = gdata.load_met(cfg.MET_CSV, pp_max=pp_max)
    na = met.isna().sum()
    print(f"\n-- {name}   rows={len(met)}")
    check("   met NA counts", na, MET_NA_EXPECTED)

print()
print("=" * 72)
print("Stage 2: merged reservoir + met + TW (prediction script variant)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    src = gdata.load_sources(pp_max=pp_max)
    merged = src.reservoir.merge(src.met, on="date", how="inner")
    merged = merged.merge(src.tw, on="date", how="inner").sort_values("date")
    na = merged.isna().sum()
    print(f"\n-- {name}   rows={len(merged)}")
    check("   merged NA counts", na, MERGED_NA_EXPECTED)
    nonzero = {k: int(v) for k, v in na.items() if v > 0}
    print(f"   all non-zero NA columns: {nonzero}")
    print(f"   rows after na.omit: {len(merged.dropna())}")

print()
print("=" * 72)
print("Stage 3: full reconstruction frame")
print("=" * 72)
full = gdata.preprocess_all()
print(f"shape: {full.shape}")
print(f"columns ({len(full.columns)}): {list(full.columns)}")
print(f"date range: {full['date'].min()}  ->  {full['date'].max()}")
```

### 12_ranking_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/12_ranking_parity.py`

```python
"""Check that the two implementations of Algorithm 2 still agree.

Steps 7 to 9 of the selection algorithm -- normalise, aggregate within a
category, aggregate across categories -- exist twice: as ``taxonomy.score()``
in Python, and as ``scoreAll()`` in ``dashboard/src/js/20-ranking.js``. The
paper publishes one algorithm; the figures come from the Python and the
dashboard from the JavaScript. Nothing but this script stops them drifting.

The JavaScript is executed rather than reimplemented. ``dashboard/tools/rank.js``
loads the shipping modules under Node with a bare ``window`` stand-in, so what
is compared is the code that actually runs in the page -- a reimplementation
would only prove it agrees with itself.

    python scripts/12_ranking_parity.py            # check
    python scripts/12_ranking_parity.py --verbose  # per-case detail

Exit status is 0 when every case agrees and 1 otherwise, so this can gate a
build. Differences that are deliberate rather than accidental are described in
KNOWN_DIFFERENCES and reported, not asserted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guntersville import taxonomy as tx  # noqa: E402

DEFAULT_DATA = ROOT / "dashboard" / "data" / "bench.json"
SHIM = ROOT / "dashboard" / "tools" / "rank.js"

#: Absolute tolerance. This is the same arithmetic in two languages, both in
#: IEEE 754 doubles, so anything past rounding noise is a real divergence.
ATOL = 1e-12

#: Weight vectors to exercise. Equal weights alone would barely test the
#: aggregation; the zeroed and lopsided cases are where it bites.
WEIGHT_CASES = [
    ("equal", {"accuracy": 1, "maintainability": 1, "interpretability": 1}, {}),
    ("accuracy-heavy", {"accuracy": 5, "maintainability": 1, "interpretability": 1}, {}),
    ("maintain-heavy", {"accuracy": 1, "maintainability": 5, "interpretability": 1}, {}),
    ("interp-only", {"accuracy": 0, "maintainability": 0, "interpretability": 1}, {}),
    ("accuracy-zeroed", {"accuracy": 0, "maintainability": 3, "interpretability": 1}, {}),
    ("metric-weighted", {"accuracy": 2, "maintainability": 1, "interpretability": 1},
     {"tail_skill": 4, "level_skill": 0.5, "dependency_surface": 3}),
]

MODES = [(use, out)
         for use in ("simulation", "forecast")
         for out in ("deterministic", "probabilistic")]

KNOWN_DIFFERENCES = """\
Known, unreconciled differences. None fire on the current data. Each is a
behavioural choice rather than a defect on one side, so they are reported
here instead of being quietly aligned:

  1. Degenerate range (hi is approximately lo) for a relative metric.
     Python uses np.isclose (rtol 1e-5); the JavaScript uses an absolute
     abs(hi - lo) < 1e-12. Python calls a wider band degenerate, and then
     returns 1.0 for the whole column.

  2. A relative metric with no finite value anywhere in the basis.
     Python returns 0.5 (neutral); the JavaScript returns 1.0 (best). The
     JavaScript contradicts its own comment here and Python has the more
     defensible reading, but changing it alters what the page shows, so it
     is a decision to take on purpose.

  3. A metric named in the taxonomy but missing from the candidate columns.
     Python drops it and renormalises the remaining weights in that category;
     the JavaScript scores it 0.5 and leaves its weight in place. Different
     axis scores follow."""


def js_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Run the shipping JavaScript. Returns rows in the order it ranked them."""
    job = json.dumps({"data": data, "use": use, "out": out,
                      "axis": axis, "metric": metric})
    proc = subprocess.run([node_exe(), str(SHIM)], input=job,
                          capture_output=True, text=True, encoding="utf8")
    if proc.returncode != 0:
        raise SystemExit("node shim failed (%d): %s"
                         % (proc.returncode, proc.stderr.strip()))
    return json.loads(proc.stdout)["rows"]


def node_exe() -> str:
    return "node"


def py_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["uses"][use]["candidates"])
    df["_i"] = range(len(df))
    prefs = tx.Preferences(model_use=tx.ModelUse(use),
                           output_type=tx.OutputType(out),
                           axis_weights=dict(axis),
                           metric_weights=dict(metric))
    return tx.score(df, prefs)


def compare(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Every way the two can disagree: eligibility, scores, and order."""
    rows = js_rank(data, use, out, axis, metric)
    js = {i: (ov, a, m, it) for i, ov, a, m, it in rows}
    js_order = [i for i, ov, *_ in rows if ov is not None]

    ranked = py_rank(data, use, out, axis, metric)
    faults: list[str] = []

    for _, row in ranked.iterrows():
        i = int(row["_i"])
        j_overall, j_acc, j_mnt, j_int = js[i]
        p_overall = row["overall_score"]

        if pd.isna(p_overall) != (j_overall is None):
            faults.append("cand %d: eligibility differs (python %r, js %r)"
                          % (i, p_overall, j_overall))
        elif not pd.isna(p_overall) and not np.isclose(p_overall, j_overall,
                                                       atol=ATOL, rtol=0):
            faults.append("cand %d overall: python %.17g vs js %.17g"
                          % (i, p_overall, j_overall))

        for ax, j_val in (("accuracy", j_acc),
                          ("maintainability", j_mnt),
                          ("interpretability", j_int)):
            p_val = row.get("%s_score" % ax)
            if pd.isna(p_val) and j_val is None:
                continue
            if (pd.isna(p_val) or j_val is None
                    or not np.isclose(p_val, j_val, atol=ATOL, rtol=0)):
                faults.append("cand %d %s: python %r vs js %r" % (i, ax, p_val, j_val))

    # Order, including how exact ties are broken -- the reason taxonomy.score()
    # sorts with kind="stable" rather than the pandas default.
    py_order = [int(v) for v in ranked.loc[ranked.eligible, "_i"].tolist()]
    if py_order != js_order:
        k = next((k for k, (a, b) in enumerate(zip(py_order, js_order)) if a != b),
                 min(len(py_order), len(js_order)))
        faults.append("ranking diverges at position %d (python cand %s, js cand %s)"
                      % (k,
                         py_order[k] if k < len(py_order) else "-",
                         js_order[k] if k < len(js_order) else "-"))
    return faults


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verbose", action="store_true",
                    help="print each weight case as it is checked")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    args = ap.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise SystemExit("no candidate data at %s -- run "
                         "scripts/11_export_dashboard_data.py first" % path)
    if not SHIM.exists():
        raise SystemExit("no node shim at %s" % SHIM)

    data = json.loads(path.read_text(encoding="utf8"))
    n_cand = sum(len(u["candidates"]) for u in data["uses"].values())

    print("ranking parity: taxonomy.score() vs dashboard/src/js/20-ranking.js")
    print("data: %s  (%d candidates, %d uses, generated %s)\n"
          % (path.name, n_cand, len(data["uses"]), data.get("generated", "?")))

    failures = []
    checked = 0
    for use, out in MODES:
        print("  %s / %s" % (use, out))
        for label, axis, metric in WEIGHT_CASES:
            faults = compare(data, use, out, axis, metric)
            checked += 1
            if faults:
                failures.append((use, out, label, faults))
            if args.verbose:
                print("    %-17s %s" % (label,
                                        "ok" if not faults
                                        else "%d fault(s)" % len(faults)))
        if not args.verbose:
            print("    %d weight cases" % len(WEIGHT_CASES))

    print()
    if failures:
        print("FAIL: %d of %d cases diverge\n" % (len(failures), checked))
        for use, out, label, faults in failures:
            print("  %s / %s / %s -- %d fault(s)" % (use, out, label, len(faults)))
            for f in faults[:6]:
                print("      %s" % f)
            if len(faults) > 6:
                print("      ... and %d more" % (len(faults) - 6))
        print()
        print(KNOWN_DIFFERENCES)
        return 1

    print("PASS: %d cases agree to atol=%g -- every overall score, every axis"
          % (checked, ATOL))
    print("      score, and the whole ranking order including tie-breaks.")
    print()
    print(KNOWN_DIFFERENCES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

