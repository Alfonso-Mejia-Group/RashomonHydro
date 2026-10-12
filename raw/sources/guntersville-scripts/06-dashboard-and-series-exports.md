## Dashboard and series exports

### 11_export_dashboard_data.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/11_export_dashboard_data.py`

```python
"""Fit and score every candidate, and export the dashboard's data.

The expensive half -- fitting models and measuring the ten metrics -- runs here,
once. The interactive half is arithmetic on the result: normalising metrics,
applying the user's weights, re-ranking. That runs in the browser.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from guntersville import availability as av
from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import repository as repo
from guntersville import scoring as sc
from guntersville import taxonomy as tx

# Three partitions, ordered and disjoint, as Algorithm 2 specifies:
#
#   train  ..< 2023-07-01     fit the models
#   select 2023-07-01 ..      rank, shortlist, probe the accuracy ceiling
#   test   2024-02-01 ..      touched once, to report what the winner does
#
# The select partition used to be named and then thrown away -- `tr` ran to
# SELECT_START and `te` began at TEST_START, leaving seven months and ~5,100
# rows unused while all 416 candidates were ranked on the test set. Picking the
# best of 416 by their test score and then reporting that same score is
# selection bias, however honest each individual metric is.
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor drifts here


def embargo_hours(ma: int, align: str) -> int:
    """Gap to leave before a boundary so no row can see across it.

    A right-aligned moving average is causal and reaches back only, so it needs
    nothing. A centred one at time t spans t +/- ma/2, which was measured
    directly: with a step-function marker series, exactly ma/2 rows before a
    boundary carry post-boundary values (36 h at ma=72, 168 h at ma=336).
    Without an embargo the last week of the select partition would contain test
    observations, and selection would be reading the very data it is meant to
    be held out from.

    INTERP_MAXGAP is added on top because na_approx interpolates the inputs
    across gaps of up to that many hours, and linear interpolation is
    bidirectional -- a pre-boundary gap can be filled from a post-boundary
    reading.
    """
    return (ma // 2 if align == "center" else 0) + cfg.INTERP_MAXGAP


MA_WINDOWS = (72, 336)
FEATURE_SETS = list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]

#: Model configurations drawn from the repository, with the hyperparameters the
#: downstream search would tune.
CONFIGS = [
    ("GLM", {}),
    ("Ridge", {"a": 1.0}), ("Ridge", {"a": 100.0}),
    ("Lasso", {"a": 0.01}),
    ("PCR", {"k": 2}), ("PCR", {"k": 6}),
    ("GPR-linear", {"v": 1.0}), ("GPR-linear", {"v": 10.0}), ("GPR-linear", {"v": 100.0}),
    ("SVR-linear", {"C": 0.01}), ("SVR-linear", {"C": 0.1}),
    ("RandomForest", {"d": 12}),
    ("HistGradientBoosting", {"lr": 0.1}),
]


def build_candidates(raw, inventory, model_use):
    task = av.FORECAST if model_use == tx.ModelUse.FORECAST else av.ASSIMILATION
    aligns = ("right",) if model_use == tx.ModelUse.FORECAST else ("right", "center")
    library = {c.name: c for c in repo.build_repository(include_flexible=True)}

    rows, ceilings = [], {}
    for ma, align in product(MA_WINDOWS, aligns):
        frame = feat.add_ma_columns(raw, ma, align=align,
                                    source_cols=cfg.MA_SOURCE_COLS)
        # Drop rows missing a PREDICTOR; keep rows missing only the target. A
        # plain dropna() would delete every hour the Taildeck gage was offline
        # -- 947 hours of the held-out window -- even though every predictor is
        # present for them. Those rows cannot be scored, but they can be
        # predicted, and 13_export_series.py plots them.
        feature_cols = [c for c in frame.columns if c != cfg.TARGET]
        frame = frame.dropna(subset=feature_cols).reset_index(drop=True)

        # Fitting and scoring need an observed target, so both run on the
        # subset that has one. The partitions below are therefore unchanged in
        # meaning: every metric is still computed only where truth exists.
        scored = frame[frame[cfg.TARGET].notna()]

        # Embargo the trailing edge of each partition only. Rows near the START
        # of a partition look backwards into the previous one, which is past
        # data and legitimate at deployment; rows near its END look forward into
        # the next, which is not.
        gap = pd.Timedelta(hours=embargo_hours(ma, align))
        tr = scored[scored.date < SELECT_START - gap]
        se = scored[(scored.date >= SELECT_START) & (scored.date < TEST_START - gap)]
        te = scored[(scored.date >= TEST_START) & (scored.date < TEST_END)]
        if min(len(tr), len(se), len(te)) < 500:
            continue

        for fs in FEATURE_SETS:
            cols = feat.feature_set_columns(frame, fs)
            if not cols or not inventory.is_feasible_set(cols, task, 0.0):
                continue

            key = f"{fs}|ma{ma}|{align}"
            # Ceiling on the SELECT partition. It decides whether the flexible
            # classes get pruned (step 5), so computing it on `te` let the test
            # set choose which models were even considered.
            ceiling = repo.flexibility_ceiling(tr[cols], tr[cfg.TARGET],
                                               se[cols], se[cfg.TARGET])
            meta = repo.meta_features(tr[cols], tr[cfg.TARGET])
            shortlist, rejected = repo.shortlist(
                list(library.values()), meta, k=6, ceiling=ceiling)
            ceilings[key] = {
                "feature_set": fs, "ma": ma, "align": align,
                "meta": {k: (None if not np.isfinite(v) else round(float(v), 5))
                         for k, v in meta.items()},
                "ceiling": {k: (round(float(v), 5) if isinstance(v, (int, float))
                                and np.isfinite(v) else v)
                            for k, v in ceiling.items()},
                "shortlist": [c.name for c in shortlist],
                "rejected": [{"model": n, "reason": r} for n, r in rejected],
            }

            for name, kwargs in CONFIGS:
                card = library[name]
                ok, _ = card.feasible(len(tr), len(cols))
                if not ok:
                    continue
                factory = (lambda c=card, kw=kwargs: c.factory(**kw))
                try:
                    model = factory().fit(tr[cols], tr[cfg.TARGET])
                    edf = cx.effective_dof(model, tr[cols])
                    # Scored twice against the same fit. The SELECT scores carry
                    # the metric names, because those are what the dashboard
                    # ranks on. The TEST scores go in under holdout_* and are
                    # read only after the ranking is settled -- that is the
                    # whole point of keeping them apart.
                    m = sc.score_candidate(model, factory, tr, se, cols,
                                           cfg.TARGET, effective_dof=edf,
                                           n_inputs=cx.distinct_sensors(cols))
                    held = sc.score_candidate(model, factory, tr, te, cols,
                                              cfg.TARGET, effective_dof=edf,
                                              n_inputs=cx.distinct_sensors(cols))
                except Exception as exc:                       # noqa: BLE001
                    print(f"    skip {name}|{key}: {type(exc).__name__}")
                    continue

                m.update({f"holdout_{k}": v for k, v in held.items()
                          if k not in ("is_probabilistic", "inputs_available")})

                hp = ", ".join(f"{k}={v}" for k, v in kwargs.items()) or "defaults"
                m.update({
                    "model_id": f"{name} · {fs} · ma{ma} · {align}",
                    "family": name,
                    "feature_set": fs,
                    "ma": ma,
                    "align": align,
                    "hyperparam": hp,
                    "effective_dof": None if not np.isfinite(edf) else round(float(edf), 3),
                    "n_features": len(cols),
                    "inputs": sorted({c[:-3] if c.endswith("_ma") else c for c in cols}),
                    "engineered": [c for c in cols if c.endswith("_ma")],
                    "complexity_class": card.complexity_class,
                    "tags": sorted(card.tags),
                    "note": card.note,
                    "in_shortlist": name in {c.name for c in shortlist},
                    "ceiling_key": key,
                })
                rows.append(m)
        print(f"    ma={ma:4d} align={align:6s} -> {len(rows)} candidates", flush=True)
    return rows, ceilings


def clean(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else round(float(value), 5)
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def report_selection_bias(rows: list, label: str) -> None:
    """How much of the winner's score was the act of choosing it.

    Rank on select, then read the same model's test score. The drop is the
    optimism that ranking on the test set would have hidden -- and the gap
    between the winner's test score and the best test score available is what
    choosing on select cost, which is the price of an honest number.
    """
    scored = [r for r in rows
              if r.get("level_skill") is not None and np.isfinite(r["level_skill"])
              and r.get("holdout_level_skill") is not None
              and np.isfinite(r["holdout_level_skill"])]
    if not scored:
        print("   selection bias: no candidate scored on both partitions")
        return

    winner = max(scored, key=lambda r: r["level_skill"])
    best_on_test = max(scored, key=lambda r: r["holdout_level_skill"])
    sel, held = winner["level_skill"], winner["holdout_level_skill"]

    print(f"   selection bias ({label}, level_skill, {len(scored)} candidates)")
    print(f"     winner (chosen on select) : {winner['model_id']}")
    print(f"       select {sel:.4f}  ->  holdout {held:.4f}   "
          f"optimism {sel - held:+.4f}")
    print(f"     best possible on holdout  : {best_on_test['model_id']}")
    print(f"       holdout {best_on_test['holdout_level_skill']:.4f}   "
          f"cost of honest selection {best_on_test['holdout_level_skill'] - held:+.4f}")
    if winner["model_id"] == best_on_test["model_id"]:
        print("     -- select chose the model that is also best on holdout")


def main() -> None:
    t0 = time.time()
    # target_join="left" keeps hours where the predictors exist but the gage
    # does not. add_ma_columns now rolls over a fixed DURATION rather than a
    # fixed row count, so a window never averages across one of those holes.
    raw = gdata.preprocess_extended(target_join="left")
    inventory = av.bfn_inventory()

    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": cfg.TARGET,
        "acceptance_mse": cfg.MSE_ACCEPTANCE,
        "windows": {
            "train_end": SELECT_START.strftime("%Y-%m-%d"),
            "select_start": SELECT_START.strftime("%Y-%m-%d"),
            "select_end": TEST_START.strftime("%Y-%m-%d"),
            "test_start": TEST_START.strftime("%Y-%m-%d"),
            "test_end": TEST_END.strftime("%Y-%m-%d"),
            # Ranking happens on select; test is read once, afterwards.
            "ranked_on": "select",
            "reported_on": "test",
        },
        "metrics": [
            {"name": m.name, "axis": m.axis, "higher_is_better": m.higher_is_better,
             "native": m.native_unit_interval, "probabilistic_only": m.probabilistic_only,
             "description": m.description}
            for m in tx.METRICS
        ],
        "uses": {},
    }

    for model_use in (tx.ModelUse.SIMULATION, tx.ModelUse.FORECAST):
        print(f"\n== {model_use.value} ==")
        rows, ceilings = build_candidates(raw, inventory, model_use)
        payload["uses"][model_use.value] = {
            "candidates": [{k: clean(v) for k, v in r.items()} for r in rows],
            "problems": ceilings,
        }
        print(f"   {len(rows)} candidates")
        report_selection_bias(rows, model_use.value)

    # One canonical location, which dashboard/build.py reads. Writing this
    # anywhere else is how the page and the export came apart before: the page
    # carried post-StandardScaler scores while outputs/dashboard_data.json was
    # still holding the pre-fix ones, and nothing flagged it.
    out = Path(__file__).resolve().parents[1] / "dashboard" / "data" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf8")
    print(f"\nwrote {out}  ({out.stat().st_size / 1024:.0f} KB) "
          f"in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")


if __name__ == "__main__":
    main()
```

### 13_export_series.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/13_export_series.py`

```python
"""Export prediction series for every candidate that can win, plus the observed record.

The bench carries scalar metrics; a metric says a model is good but not *how* it
is wrong. Seeing the trace against the observed record is what shows whether the
error is a bias, a lag, a blown peak, or a season the model never learned.

Only candidates that can reach the top few are exported. Which ones those are
depends on the weights, and the weights move, so the set that matters is the
union of the top N over the whole weight simplex -- sampled here on a 10-step
grid, 66 weightings per output type. On the current pool the top-5 union is 55
of 416 simulation candidates and 14 of 26 forecast ones, against 442 total.

Series are subsampled (3-hourly by default). They span seven months, so even
3-hourly is several points per pixel at any plausible plot width, while hourly
would quadruple the payload for detail no one can see. Pass --step 1 for the
full-rate record.

Series are written per PARTITION, using exactly the partitions
11_export_dashboard_data.py used -- same embargo, same boundaries -- so a trace
and the metric computed from it cannot disagree.

    python scripts/13_export_series.py
    python scripts/13_export_series.py --top 8 --step 1     # more, at full rate
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from guntersville import complexity as cx                     # noqa: E402
from guntersville import config as cfg                        # noqa: E402
from guntersville import data as gdata                        # noqa: E402
from guntersville import features as feat                     # noqa: E402
from guntersville import repository as repo                   # noqa: E402
from guntersville import scoring as sc                        # noqa: E402
from guntersville import taxonomy as tx                       # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
OUT = ROOT / "dashboard" / "data" / "series.json"


def load_exporter():
    """Import 11_export_dashboard_data.py, whose name is not a valid identifier.

    Imported rather than reimplemented so the partition boundaries and the
    embargo cannot drift away from the run that produced the metrics.
    """
    path = ROOT / "scripts" / "11_export_dashboard_data.py"
    spec = importlib.util.spec_from_file_location("bench_export", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_export"] = mod
    spec.loader.exec_module(mod)
    return mod


def possible_top(candidates: list, use: str, steps: int, top_n: int) -> set:
    """Every candidate that reaches the top `top_n` somewhere on the simplex."""
    df = pd.DataFrame(candidates)
    df["_i"] = range(len(df))
    grid = [(a, b, steps - a - b)
            for a in range(steps + 1)
            for b in range(steps + 1 - a)]

    winners: set = set()
    for out in ("deterministic", "probabilistic"):
        for w in grid:
            prefs = tx.Preferences(
                model_use=tx.ModelUse(use),
                output_type=tx.OutputType(out),
                axis_weights=dict(zip(tx.AXES, w)),
            )
            ranked = tx.score(df, prefs)
            eligible = ranked[ranked.eligible]
            winners.update(int(v) for v in eligible.head(top_n)["_i"])
    return winners


def block_bootstrap(err: np.ndarray, ref_err: np.ndarray = None,
                    draws: int = 2000, seed: int = 0) -> dict:
    """Uncertainty on RMSE and skill, with the serial correlation kept.

    An ordinary bootstrap resamples rows independently and so assumes they carry
    independent information. These do not: residual lag-1 autocorrelation on the
    held-out window is 0.94 to 0.97, which puts the effective sample size near 60
    to 120 against 4,501 rows. Resampling rows would therefore report an interval
    roughly nine times too narrow, and differences in the third decimal would
    look decisive when they are noise.

    A moving-block bootstrap resamples contiguous runs instead, so whatever
    correlation lives inside a block survives into the resample. The block length
    is taken from each series' own decorrelation time rather than fixed, because
    a 336-hour moving average decorrelates far more slowly than a 72-hour one.

    ``ref_err`` turns this into a PAIRED comparison against a reference model.
    Pairing matters: both models see the same weather, so the shared component
    cancels and the comparison is far sharper than two separate intervals
    suggest.
    """
    err = np.asarray(err, dtype="float64")
    err = err[np.isfinite(err)]
    n = len(err)
    if n < 40:
        return {}

    a1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    if not np.isfinite(a1):
        a1 = 0.0
    tau = -1.0 / np.log(abs(a1)) if 0.0 < abs(a1) < 1.0 else 1.0
    block = int(min(max(3.0 * tau, 10), max(n // 8, 10)))
    n_eff = n * (1 - abs(a1)) / (1 + abs(a1))

    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]

    sq = err ** 2
    boots = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "rmse": round(float(np.sqrt(sq.mean())), 4),
        "rmse_lo": round(float(lo), 4),
        "rmse_hi": round(float(hi), 4),
        "acf1": round(a1, 4),
        "n": int(n),
        "n_eff": int(round(n_eff)),
        "block": block,
    }

    if ref_err is not None:
        ref = np.asarray(ref_err, dtype="float64")
        m = min(len(ref), n)
        d = sq[:m] - ref[:m] ** 2
        bd = d[idx[:, :m] % m].mean(axis=1) if m < n else d[idx].mean(axis=1)
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        out["vs_ref_lo"] = round(float(dlo), 5)
        out["vs_ref_hi"] = round(float(dhi), 5)
    return out


def nullable(series, places: int) -> list:
    """Round to a list, with NaN as None -- NaN is not valid JSON."""
    v = np.asarray(series, dtype="float64")
    return [None if not np.isfinite(x) else round(float(x), places) for x in v]


def epoch_hours(idx: pd.Series) -> list:
    """Timestamps as integer hours since the epoch -- compact, and gap-safe."""
    return (idx.astype("int64") // 3_600_000_000_000).tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", type=int, default=10,
                    help="simplex sampling steps per axis (default: 10)")
    ap.add_argument("--round", type=int, default=2,
                    help="decimal places for temperatures (default: 2)")
    ap.add_argument("--top", type=int, default=5,
                    help="export candidates reaching this rank anywhere (default: 5)")
    ap.add_argument("--step", type=int, default=3,
                    help="keep every Nth sample (default: 3, i.e. 3-hourly)")
    ap.add_argument("--draws", type=int, default=2000,
                    help="block-bootstrap resamples (default: 2000)")
    args = ap.parse_args()

    t0 = time.time()
    exp = load_exporter()
    bench = json.loads(BENCH.read_text(encoding="utf8"))
    raw = gdata.preprocess_extended(target_join="left")
    library = {c.name: c for c in repo.build_repository(include_flexible=True)}

    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": cfg.TARGET,
        "units": "degC",
        "note": ("Traces for every candidate that reaches the top ranks somewhere "
                 "on the weight simplex. Partitions match the bench exactly."),
        "frames": {},
        "series": {},
    }

    # Frames are keyed by the transformation, because the moving average and the
    # embargo change which rows survive -- two candidates with different ma or
    # alignment do not share a time index.
    frames_needed: dict = {}

    for use in ("simulation", "forecast"):
        candidates = bench["uses"][use]["candidates"]
        winners = possible_top(candidates, use, args.grid, args.top)
        print(f"{use}: {len(winners)} of {len(candidates)} candidates reach "
              f"the top {args.top} somewhere on the simplex")
        payload["series"][use] = {}

        for i in sorted(winners):
            c = candidates[i]
            ma, align = int(c["ma"]), c["align"]
            fkey = f"ma{ma}|{align}"

            if fkey not in frames_needed:
                frame = feat.add_ma_columns(raw, ma, align=align,
                                            source_cols=cfg.MA_SOURCE_COLS)
                fcols = [c for c in frame.columns if c != cfg.TARGET]
                frame = frame.dropna(subset=fcols).reset_index(drop=True)
                gap = pd.Timedelta(hours=exp.embargo_hours(ma, align))

                # Training needs an observed target; plotting does not. The
                # select/holdout frames therefore keep every hour whose
                # PREDICTORS are present, so the prediction line runs straight
                # through a gage outage while the observed line breaks.
                scored = frame[frame[cfg.TARGET].notna()]
                frames_needed[fkey] = {
                    "frame": frame,
                    "train": scored[scored.date < exp.SELECT_START - gap],
                    "select": frame[(frame.date >= exp.SELECT_START)
                                    & (frame.date < exp.TEST_START - gap)],
                    "holdout": frame[(frame.date >= exp.TEST_START)
                                     & (frame.date < exp.TEST_END)],
                }
                f = frames_needed[fkey]
                k = args.step
                # The climatology reference for this window. Storing it lets a
                # skill interval be derived from the RMSE interval without a
                # second bootstrap: skill = 1 - mse/mse_ref, and mse_ref is a
                # constant of the window.
                ref_fn = sc.climatology_baseline(f["train"], cfg.TARGET)
                mse_ref = {}
                for part in ("select", "holdout"):
                    resid = np.asarray(f[part][cfg.TARGET], dtype="float64")                         - np.asarray(ref_fn(f[part]), dtype="float64")
                    resid = resid[np.isfinite(resid)]      # scored hours only
                    mse_ref[part] = round(float(np.mean(resid ** 2)), 5)

                payload["frames"][fkey] = {
                    "ma": ma, "align": align, "step_hours": k,
                    "mse_climatology": mse_ref,
                    "select": {
                        "t": epoch_hours(f["select"]["date"])[::k],
                        "obs": nullable(f["select"][cfg.TARGET], args.round)[::k],
                    },
                    "holdout": {
                        "t": epoch_hours(f["holdout"]["date"])[::k],
                        "obs": nullable(f["holdout"][cfg.TARGET], args.round)[::k],
                    },
                }

            f = frames_needed[fkey]
            cols = feat.feature_set_columns(f["frame"], c["feature_set"])
            card = library[c["family"]]

