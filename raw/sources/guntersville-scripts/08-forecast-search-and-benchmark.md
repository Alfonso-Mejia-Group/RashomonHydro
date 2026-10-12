## Forecast search and benchmark

### 14_forecast_search.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/14_forecast_search.py`

```python
"""Search the forecast design space: architecture x training window x cadence.

Three dimensions, searched together because they interact. A 384-model per-lead
design starves each band of data and needs the longest window; a single model
can afford a short one and track the season instead. Tuning the window first
would fix the wrong end of that trade.

The training window is expressed in multiples of the forecast horizon rather
than in days, because that is the scale the question lives on: a window shorter
than a few forecast lengths cannot hold enough complete forecast/verification
pairs to fit a per-lead model, whatever the calendar says.

Requires the lead-resolved GFS frame -- one row per (analysis_time, lead_hour)
with the forecast forcing and the verifying observation. Until the archive is
complete, ``--synthetic`` exercises the same code path on generated data so the
machinery can be checked without it.

    python scripts/14_forecast_search.py --synthetic     # check the wiring
    python scripts/14_forecast_search.py                 # the real thing
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from guntersville import config as cfg                    # noqa: E402
from guntersville import forecast as F                    # noqa: E402
from guntersville import gfs as ggfs                      # noqa: E402

OUT = ROOT / "outputs" / "forecast_search.csv"


def synthetic_frame(horizon: int, issue: int, n_origins: int, seed: int = 0):
    """A frame shaped exactly like the real one, for checking the wiring.

    Forecast forcing error grows with lead, which is the one structural fact
    the architectures are being asked to exploit.
    """
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2022-01-01", periods=n_origins, freq=f"{issue}h", tz="UTC")
    rows = []
    for o in origins:
        lead = np.arange(1, horizon + 1)
        vt = o + pd.to_timedelta(lead, "h")
        season = 15 + 8 * np.sin(2 * np.pi * vt.dayofyear / 365)
        ta = season + rng.normal(0, 2, horizon) + 0.01 * lead
        tw = 0.6 * season + 0.3 * ta + rng.normal(0, 0.3, horizon)
        rows.append(pd.DataFrame({"analysis_time": o, "lead_hour": lead,
                                  "valid_time": vt, "TA": ta, cfg.TARGET: tw}))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true",
                    help="generate a frame instead of reading the GFS archive")
    ap.add_argument("--horizon", type=int, default=cfg.FORECAST_HORIZON_HOURS)
    ap.add_argument("--issue", type=int, default=cfg.FORECAST_ISSUE_INTERVAL_HOURS)
    ap.add_argument("--origins", type=int, default=120,
                    help="cap on scored origins, for cost")
    ap.add_argument("--refit-every", type=int, nargs="+", default=[8, 24])
    ap.add_argument("--lead-group", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    from sklearn.linear_model import Ridge
    factory = lambda: Ridge(alpha=args.alpha)              # noqa: E731

    if args.synthetic:
        frame = synthetic_frame(args.horizon, args.issue, 1200)
        print(f"synthetic frame: {len(frame)} rows, horizon {args.horizon} h")
    else:
        try:
            frame = ggfs.lead_resolved_frame(horizon_hours=args.horizon)
        except AttributeError:
            raise SystemExit(
                "guntersville.gfs has no lead_resolved_frame() yet -- the GFS\n"
                "archive is still extracting. Run with --synthetic to check the\n"
                "wiring, or build that loader once the archive is complete.")
        except FileNotFoundError as exc:
            raise SystemExit(f"GFS archive not readable: {exc}")
        print(f"GFS frame: {len(frame)} rows, "
              f"{frame.analysis_time.nunique()} cycles, "
              f"leads 1..{int(frame.lead_hour.max())}")

    features = [c for c in ("TA", "TD", "RW") if c in frame.columns]
    if not features:
        raise SystemExit("no forecast forcing columns found in the frame")

    origins = [o for o in F.operational_origins(
                   frame["valid_time"], args.issue,
                   cfg.FORECAST_WARMUP_HOURS, args.horizon)
               if o in set(frame.analysis_time)][:args.origins]
    if not origins:
        raise SystemExit("no origin has both a full warm-up behind it and a "
                         "full horizon of truth ahead of it")
    print(f"features {features}   scored origins {len(origins)}\n")

    t0 = time.time()
    res = F.forecast_search(
        frame, features, factory, origins,
        architectures=F.comparison_set(factory, max_lead=args.horizon),
        train_windows=F.train_window_ladder(args.horizon),
        refit_every=tuple(args.refit_every),
        max_lead=args.horizon,
        lead_group=args.lead_group,
        progress=True,
    )
    if res.empty:
        raise SystemExit("no candidate produced a scored forecast")

    print(f"\n{len(res)} candidates in {time.time() - t0:.0f}s\n")
    show = ["architecture", "n_models", "train_window_horizons", "refit_every",
            "n_refits", "RMSE", "MAE", "bias"]
    print(res[show].head(12).to_string(index=False))

    print("\nbest RMSE by architecture and training window "
          "(rows = design, columns = window in forecast horizons):")
    piv = res.pivot_table(index="architecture", columns="train_window_horizons",
                          values="RMSE", aggfunc="min", dropna=False)
    print(piv.round(4).to_string())

    # The comparison the Rashomon argument turns on: what does carrying more
    # models actually buy, once the window is chosen well for each?
    best = res.loc[res.groupby("architecture").RMSE.idxmin()]
    cheapest = best.loc[best.n_models.idxmin()]
    strongest = best.loc[best.RMSE.idxmin()]
    print(f"\ncheapest design : {cheapest.architecture} "
          f"({int(cheapest.n_models)} model(s)) RMSE {cheapest.RMSE:.4f}")
    print(f"best design     : {strongest.architecture} "
          f"({int(strongest.n_models)} model(s)) RMSE {strongest.RMSE:.4f}")
    gain = cheapest.RMSE - strongest.RMSE
    print(f"accuracy bought by the extra "
          f"{int(strongest.n_models) - int(cheapest.n_models)} model(s): "
          f"{gain:.4f} degC RMSE")
    print("  -- compare against the block-bootstrap interval before calling it "
          "real (see PORTING_NOTES section 18.3)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 15_export_forecast_bench.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/15_export_forecast_bench.py`

```python
"""Score the forecast architectures and export them for the dashboard.

This replaces the bench's old "forecast" candidates, which were not forecasts:
they were valid-time models restricted to forecast-feasible inputs, trained and
scored on OBSERVED forcing with no lead dimension at all. Reported skill
therefore assumed the input forecasts were perfect (PORTING_NOTES 18.2). The
candidates written here are backtested over real issue times with real GFS
forcing, so their error includes the forcing's own error growing with lead --
which is the thing the archive was extracted to measure.

**Interim partitions.** The bench splits at 2023-07-01 / 2024-02-01, and the GFS
archive currently runs to 2023-05-31, so both of those windows are empty. Until
extraction reaches them this script uses its own boundaries, declared in the
payload as `interim: true` and surfaced in the dashboard. The forecast and
simulation tasks are therefore NOT on the same partitions yet, and no comparison
between the two halves is valid until they are.

    python scripts/15_export_forecast_bench.py
    python scripts/15_export_forecast_bench.py --origins 80   # cheaper
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from guntersville import config as cfg                    # noqa: E402
from guntersville import forecast as F                    # noqa: E402
from guntersville import gfs as ggfs                      # noqa: E402
from guntersville import metrics as gm                    # noqa: E402
from guntersville.repository import build_repository      # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
SERIES = ROOT / "dashboard" / "data" / "forecast_series.json"

# Interim boundaries. Replace with the bench's own (2023-07-01 / 2024-02-01)
# once the archive reaches them.
#
# These sit in the later contiguous block because the TARGET has a four-month
# hole: the Taildeck gage reports nothing from 2022-07 to 2022-10 and only 30%
# of June and 50% of November, while GFS has 112-124 cycles in every one of
# those months. It is a gage outage, not an extraction gap, so it will not fill
# in. A window spanning it leaves the sliding training window empty -- the first
# attempt put select at 2022-10-01 and every backtest returned zero rows.
SELECT_START = pd.Timestamp("2023-02-01", tz="UTC")
TEST_START = pd.Timestamp("2023-03-20", tz="UTC")

#: Training window and retraining cadence, from the search on 2026-10-02:
#: 1536 h (4 horizons) was best for every architecture, by a wide margin.
TRAIN_WINDOW_HOURS = 1536
REFIT_EVERY = 12


def climatology(train: pd.DataFrame, target: str) -> callable:
    """Hour-of-year mean from the training origins -- the same reference the
    simulation side uses, so the two skill scores mean the same thing."""
    key = train["valid_time"].dt.dayofyear * 24 + train["valid_time"].dt.hour
    table = train.groupby(key)[target].mean()
    overall = float(train[target].mean())

    def predict(frame):
        k = frame["valid_time"].dt.dayofyear * 24 + frame["valid_time"].dt.hour
        return k.map(table).fillna(overall).to_numpy(dtype="float64")
    return predict


def skill(pred, obs, ref) -> float:
    a, b = gm.mse(pred, obs), gm.mse(ref, obs)
    if not np.isfinite(b) or b <= 0:
        return float("nan")
    return float(np.clip(1.0 - a / b, 0.0, 1.0))


def score_backtest(res: pd.DataFrame, ref_fn) -> dict:
    """The taxonomy's metrics, as far as they are defined for a forecast.

    Several do not transfer. `crps_skill` needs a predictive distribution and
    none of these architectures emit one. `feature_attribution` is a Shapley
    statistic over a single fitted model, and a 384-model design has no single
    model to attribute over. Those are left undefined rather than approximated:
    taxonomy._to_unit scores an undefined metric neutral, which is honest, while
    a fabricated value would quietly move the ranking.
    """
    if res.empty:
        return {}
    obs = res["observed"].to_numpy(dtype="float64")
    pred = res["predicted"].to_numpy(dtype="float64")
    ref = ref_fn(res)

    out = {"level_skill": skill(pred, obs, ref)}

    cut = np.nanquantile(obs, 0.9)
    m = obs >= cut
    out["tail_skill"] = skill(pred[m], obs[m], ref[m]) if m.sum() >= 10 else float("nan")

    # Shape, per issued forecast: does the trajectory peak when and where the
    # observed one does? This is the lead-resolved analogue of the simulation
    # side's rolling-window version, and the quantity scheduling binds on.
    def peak_err(col):
        t_err, m_err = [], []
        for _, g in res.groupby("origin"):
            if len(g) < 8:
                continue
            o = g["observed"].to_numpy(); p = g[col].to_numpy()
            t_err.append(abs(int(p.argmax()) - int(o.argmax())) / len(g))
            m_err.append(abs(float(p.max()) - float(o.max())))
        if not t_err:
            return float("nan")
        return float(np.mean(t_err) + np.mean(m_err) / max(obs.std(), 1e-9))

    res = res.copy()
    res["_ref"] = ref
    e_m, e_r = peak_err("predicted"), peak_err("_ref")
    out["shape_skill"] = (float(np.clip(1 - e_m / e_r, 0, 1))
                          if np.isfinite(e_m) and np.isfinite(e_r) and e_r > 0
                          else float("nan"))

    # Drift: skill in the last month of origins against the first.
    month = res["origin"].dt.tz_localize(None).dt.to_period("M")
    sk = []
    for _, g in res.groupby(month):
        if len(g) < 50:
            continue
        sk.append(skill(g["predicted"], g["observed"], ref_fn(g)))
    sk = [s for s in sk if np.isfinite(s)]
    out["drift_robustness"] = (float(np.clip(sk[-1] / sk[0], 0, 1))
                               if len(sk) >= 2 and sk[0] > 0 else float("nan"))

    out["rmse"] = float(np.sqrt(np.mean((pred - obs) ** 2)))
    out["bias"] = float(np.mean(pred - obs))
    return out


class _PersistenceCard:
    """Stand-in repository card for the one architecture that has no learner."""
    name = "Persistence"
    tags = frozenset({"baseline", "exact_attribution", "extrapolates"})
    complexity_class = 0
    note = "The reference every forecast must beat."


_PERSISTENCE_CARD = _PersistenceCard()


def _row(card, arch, features: list) -> dict:
    """One bench candidate: an architecture fitted with a particular learner.

    Both axes carry cost. The architecture decides how many fitted objects an
    operator maintains; the learner decides whether any of them can be read.
    Reporting a single `tags` list that merges the two keeps them comparable on
    the same interpretability and maintainability axes as the simulation half.
    """
    t = card.tags
    anchored = "anchor" in arch.name or "autoregressive" in arch.name
    return {
        "model_id": f"{card.name}/{arch.name}",
        "architecture": arch.name,
        "learner": card.name,
        # `family` drives the colour map, which is keyed on learner names -- so
        # the plot shows learner variety, and the chip text carries the
        # architecture.
        "family": card.name,
        "feature_set": "gfs_forcing",
        "hyperparam": "card defaults",
        "n_models": int(arch.n_models),
        "n_features": len(features),
        "inputs": sorted(features),
        "engineered": ["_anchor", "_lead"] if anchored else [],
        "dependency_surface": len(features),
        "train_window_hours": TRAIN_WINDOW_HOURS,
        "refit_every": REFIT_EVERY,
        "is_probabilistic": "probabilistic" in t,
        "handles_missing_natively": "handles_missing_natively" in t,
        "inputs_available": True,
        "in_shortlist": True,
        "complexity_class": int(card.complexity_class),
        "tags": sorted({"forecast", "anchored" if anchored else "blind"} | set(t)),
        "note": f"{arch.description}. {card.note or ''}".strip(),
        "effective_dof": None,
        "ma": 0, "align": "right",
        # Transparency is the product of both axes: an exactly-attributable
        # learner replicated 384 times is not transparent in operation, and one
        # opaque model is not transparent however few there are.
        "feature_attribution": 1.0 if "exact_attribution" in t else 0.3,
        "structural_transparency": round(
            (1.0 if "exact_attribution" in t else 0.35 if "linear" in t else 0.15)
            * (1.0 if arch.n_models == 1 else 0.5 if arch.n_models <= 16 else 0.25), 3),
        "reproducibility": 1.0,
    }


def _score_into(row: dict, series: dict, idx: int, arch, frame, features,
                windows: dict, ref_fn, args) -> None:
    """Backtest `arch` over each window, writing scores and plot traces."""
    for win, origins in windows.items():
        if not origins:
            continue
        res = F.backtest(arch, frame, features, origins,
                         train_window_hours=TRAIN_WINDOW_HOURS,
                         refit_every=REFIT_EVERY)
        m = score_backtest(res, ref_fn)
        prefix = "" if win == "select" else "holdout_"
        for k, v in m.items():
            row[prefix + k] = (None if v is None or not np.isfinite(v)
                               else round(float(v), 5))
        row[prefix + "coverage"] = round(float(res.attrs.get("coverage", 1.0)), 4)
        if res.empty:
            continue

        # RMSE against lead, which is the forecast-specific view.
        by = (res.assign(l=res.lead_hour)
              .groupby("l").error.apply(lambda e: float(np.sqrt(np.mean(e ** 2)))))
        row[prefix + "rmse_by_lead"] = {int(k): round(v, 4) for k, v in by.items()}

        # MEASURED coverage of the nominal 95% band. Reported rather than
        # assumed: the GP's latent posterior has run as wide as 20 degC against
        # a sub-degree RMSE on this data, so a band labelled "95%" would be
        # misleading. The dashboard prints what the band actually caught.
        if "predicted_sd" in res.columns and res.predicted_sd.notna().any():
            ok = res.predicted_sd.notna() & res.error.notna()
            if ok.any():
                hit = (res.error[ok].abs()
                       <= 1.959963985 * res.predicted_sd[ok]).mean()
                row[prefix + "cover95"] = round(float(hit), 4)

        # Traces: a handful of issued forecasts, predicted and observed against
        # lead. This is what the dashboard draws.
        pick = origins[:: max(1, len(origins) // args.traces)][:args.traces]
        tr = []
        for org in pick:
            g = res[res.origin == org].sort_values("lead_hour")
            if g.empty:
                continue
            item = {
                "origin": org.strftime("%Y-%m-%dT%H:%MZ"),
                "lead": [int(x) for x in g.lead_hour],
                "pred": [round(float(x), 2) for x in g.predicted],
                "obs": [round(float(x), 2) for x in g.observed],
            }
            if "predicted_sd" in g.columns and g.predicted_sd.notna().any():
                item["sd"] = [None if not np.isfinite(x) else round(float(x), 3)
                              for x in g.predicted_sd]
            tr.append(item)
        # Assignment, not setdefault: re-scoring a candidate into an existing
        # export must replace its traces. setdefault silently kept the stale
        # ones and dropped the new -- which looked exactly like the exporter
        # having failed to write `sd` at all.
        series.setdefault(str(idx), {})[win] = tr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--origins", type=int, default=120,
                    help="cap on origins scored per window (cost control)")
    ap.add_argument("--traces", type=int, default=6,
                    help="issued forecasts to export per window, for the plot")
    ap.add_argument("--learners", default="all",
                    help="comma-separated repository card names, or 'all', or "
                         "'linear' for the complexity-class 1-2 cards only")
    ap.add_argument("--budget", type=float, default=240.0,
                    help="seconds a single (learner, architecture) pair may cost "
                         "before it is skipped; each pair's cost is measured, "
                         "not guessed from its tags")
    args = ap.parse_args()

    # The forecast half used to be one bare Ridge applied to every architecture,
    # which meant the whole comparison was conducted inside the single worst
    # family in the repository: on the archive ExtraTrees scores 1.26 degC against
    # Ridge's 2.31. Crossing the repository with the architectures separates
    # "which structure" from "which learner" instead of confounding them.
    cards = {c.name: c for c in build_repository()}
    if args.learners == "all":
        chosen = list(cards.values())
    elif args.learners == "linear":
        chosen = [c for c in cards.values() if c.complexity_class <= 2]
    else:
        want = [w.strip() for w in args.learners.split(",") if w.strip()]
        missing = [w for w in want if w not in cards]
        if missing:
            raise SystemExit(f"unknown learner(s) {missing}; "
                             f"have {sorted(cards)}")
        chosen = [cards[w] for w in want]
    print(f"learners: {[c.name for c in chosen]}", flush=True)

    t0 = time.time()
    frame = ggfs.lead_resolved_frame()
    features = [c for c in ("TA", "TD", "RW") if c in frame.columns]
    print(f"frame {len(frame):,} rows, {frame.analysis_time.nunique():,} cycles, "
          f"features {features}", flush=True)

    # Scorable origins: warm-up behind, a full horizon of truth ahead, on cycle.
    o = pd.DatetimeIndex(sorted(frame.analysis_time.unique()))
    warm = pd.Timedelta(hours=cfg.FORECAST_WARMUP_HOURS)
    hor = pd.Timedelta(hours=cfg.FORECAST_HORIZON_HOURS)
    ok = o[(o >= frame.valid_time.min() + warm)
           & (o <= frame.valid_time.max() - hor)
           & (o.hour % cfg.FORECAST_ISSUE_INTERVAL_HOURS == 0)]

    windows = {
        "select": [t for t in ok if SELECT_START <= t < TEST_START][:args.origins],
        "holdout": [t for t in ok if t >= TEST_START][:args.origins],
    }
    for k, v in windows.items():
        print(f"  {k:<8} {len(v):>4} origins  "
              f"{v[0]:%Y-%m-%d} -> {v[-1]:%Y-%m-%d}" if v else f"  {k}: none", flush=True)

    train_ref = frame[frame.analysis_time < SELECT_START]
    ref_fn = climatology(train_ref, cfg.TARGET)

    candidates, series, skipped = [], {}, []
    idx = -1

    # Cost guard. The pairs differ by three orders of magnitude -- a GPR at one
    # model against an MLP at 384 -- and a tag-based rule gets it wrong in both
    # directions: GPR-linear and SVR-linear are both "kernel", but one fits in
    # 0.1 s and the other in 6.8 s. So measure each learner once on the cheapest
    # architecture and project from that, rather than encoding a guess.
    # Cost guard, measured on BOTH code paths.
    #
    # One probe is not enough. The direct architectures cost a fit; the
    # recursive ones cost a Python loop of ~128 single-row `predict` calls per
    # origin, and the scheduled-sampling variants multiply that by `rounds`
    # unrolls taken over the whole TRAINING window, which is far larger than the
    # window being predicted. Scoring them off the direct probe -- they report
    # n_models = 1, so the n_models term does nothing -- underestimated an
    # ExtraTrees scheduled-sampling pair by well over an order of magnitude, and
    # the sweep sat on it for ten minutes before being killed. A learner whose
    # single `predict` is cheap (Ridge) and one whose `predict` evaluates 200
    # trees differ hugely here and not at all in the direct probe.
    print("calibrating learner cost (direct and recursive)...", flush=True)
    probe = windows["holdout"][:2] or windows["select"][:2]

    def _time(arch):
        t = time.time()
        try:
            F.backtest(arch, frame, features, probe,
                       train_window_hours=TRAIN_WINDOW_HOURS,
                       refit_every=REFIT_EVERY)
            return (time.time() - t) / max(len(probe), 1)
        except Exception as exc:
            print(f"    probe failed ({type(exc).__name__}): {str(exc)[:60]}",
                  flush=True)
            return float("inf")

    unit, unit_ar = {}, {}
    for card in chosen:
        unit[card.name] = _time(F.Anchored(F.SingleModel(card.factory,
                                                         name="single")))
        unit_ar[card.name] = _time(F.Autoregressive(card.factory))
        print(f"  {card.name:<22}{unit[card.name]:>8.2f} s direct "
              f"{unit_ar[card.name]:>9.2f} s recursive", flush=True)

    n_org = sum(len(v) for v in windows.values())

    def projected(card, arch):
        """Seconds this pair should take, from whichever probe matches it."""
        name = arch.name
        if "autoregressive" in name:
            cost = unit_ar[card.name] * n_org
            # Scheduled sampling refits `rounds` times and unrolls over the
            # training window between each, so it is several times the plain
            # recursive cost rather than equal to it.
            rounds = int(getattr(arch, "rounds", 1))
            if rounds > 1:
                cost *= rounds * 2
            return cost
        return unit[card.name] * n_org * max(arch.n_models, 1) ** 0.75

