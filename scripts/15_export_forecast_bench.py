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

**The candidate pool is pinned.** Which (learner, architecture) pairs get
scored is read from `scripts/forecast_pool.json`, not decided at run time. See
the comment on `_measure_pool`. To change the scope of the bench, re-measure
with `--repool` and commit the resulting diff.

    python scripts/15_export_forecast_bench.py
    python scripts/15_export_forecast_bench.py --origins 80   # cheaper
    python scripts/15_export_forecast_bench.py --repool       # re-measure cost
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
from rashomon import complexity as cx                  # noqa: E402
from rashomon import forecasting as fx                 # noqa: E402
from rashomon import metrics as gm                    # noqa: E402
from rashomon.repository import build_repository      # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
SERIES = ROOT / "dashboard" / "data" / "forecast_series.json"
POOL = ROOT / "scripts" / "forecast_pool.json"

# Interim boundaries. Replace with the bench's own (2023-07-01 / 2024-02-01)
# once the archive reaches them.
#
# These sit in the later contiguous block because the TARGET has a four-month
# hole: the Taildeck gage reports nothing from 2022-07 to 2022-10 and only 30%
# of June and 50% of November, while GFS has 112-124 cycles in every one of
# those months. It is a gage outage, not an extraction gap, so it will not fill
# in. A window spanning it leaves the sliding training window empty -- the first
# attempt put select at 2022-10-01 and every backtest returned zero rows.
# The bench's OWN windows, both reachable since the GFS archive passed
# 2024-08-30 (2026-10-16). These are the same partitions the simulation half
# is scored on, so for the first time the two halves are comparable.
#
#   select  2023-07-01 -> 2024-01-15   796 scorable origins
#   test    2024-02-01 -> 2024-08-29   802 scorable origins
#
# Each window stops a full horizon short of its own end, because an origin is
# scored in a window only when all 384 h of it verify inside that window. By
# issue time alone the counts were 860 and 919, the last select origins
# verified a fortnight into the hold-out, and the hold-out had no upper bound
# at all -- it ran to 2024-09-28, verifying to 2024-10-14. The test window
# ends where the bench ends it: the Taildeck gage steps -2.2 degC around
# 2024-09-15 and stops being a usable reference (section 10).
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")

#: Where the hold-out ENDS. It had no upper bound, which the comment above
#: already said it needed: the Taildeck gage steps -2.2 degC around this date
#: and stops being a usable reference. Origins ran to 2024-09-27 and verified
#: sixteen days past that, so the last fortnight of hold-out scores were
#: candidates being measured against a broken instrument. Scripts 10 and 11
#: have carried this boundary since the simulation half was split; the
#: forecast half simply never read it.
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")

#: Training window and retraining cadence, from the search on 2026-12-15:
#: no window cap (train on everything before the origin), refit every 12
#: origins. Both read off `cfg.OUTPUT_DIR/forecast_search.csv`.
#:
#: These replace 1536 h / 12, which came from the search on 2026-10-02. How
#: thin THAT search was, read off the artifact it left: `n_refits = 2` at
#: `refit_every = 12` puts it at no more than 24 origins -- six days at a 6 h
#: cadence -- and `refit_every` took one value in all 70 rows, so 12 was never
#: compared against anything. The window was searched; the cadence was
#: assumed. Script 14 took the EARLIEST origins until the M4 fix, so those six
#: days were also the front of the archive: six days of early spring, with
#: barely any archive behind them for a long window to use.
#:
#: Re-run over 120 cells on 237 origins spread 2021-10-04 to 2024-09-24
#: (9 h 04 m), the window answer INVERTS. 1536 h was not best for every
#: architecture; it was WORST of the five windows tried, for every
#: architecture. At `refit_every` 12, RMSE in degC, 1536 h against no cap:
#:
#:     autoregressive            2.188 -> 1.040
#:     single+anchor             2.106 -> 1.618
#:     lead-as-feature+anchor    2.117 -> 1.618
#:     per-lead-band-24h+anchor  2.336 -> 1.668
#:
#: The cadence answer survives being tested: 12 beats 36 and 108 for seven of
#: the eight architectures, and the exception is `autoregressive-ss0`, the
#: worst member of the set by 5 degC. An assumption that turned out right, now
#: on the record as measured rather than assumed.
#:
#: Dropping the cap costs almost nothing in wall clock -- single+anchor over
#: 240 origins goes 3.9 s to 4.8 s -- because the fit is over a few tens of
#: thousands of rows either way.
TRAIN_WINDOW_HOURS = None
REFIT_EVERY = 12


def climatology(train: pd.DataFrame, target: str) -> callable:
    """Hour-of-year mean from the training origins, interpolated across gaps.

    An hour-of-year key the training window never saw used to fall back to the
    ANNUAL mean. For a variable with a 17 degC seasonal range that is not a
    neutral default -- it is a wrong answer with the seasonal cycle removed.
    The archive starts 2021-07-15 and the gage is out 2022-07 to 2022-10, so
    early-July keys had no coverage at all and resolved to 17.63 degC against
    observations near 28 degC. Damped persistence, which is climatology plus a
    decayed anomaly, inherited that directly (select RMSE 7.4 against 0.9 on the
    hold-out), and every skill score in the bench is measured against this same
    reference, so an inflated reference error flatters every candidate.

    Interpolating over the hour-of-year index instead carries the seasonal cycle
    through a gap, which is what a climatology is for. The annual mean survives
    only as a last resort for keys outside the observed range entirely.
    """
    key = train["valid_time"].dt.dayofyear * 24 + train["valid_time"].dt.hour
    table = train.groupby(key)[target].mean()

    # Reindex onto the full hour-of-year grid and interpolate the holes, wrapping
    # the ends so a gap spanning New Year is filled from both sides.
    full = table.reindex(range(1, 367 * 24))
    filled = (pd.concat([full, full, full])
              .interpolate(method="linear", limit_direction="both")
              .iloc[len(full):2 * len(full)])
    filled.index = full.index
    overall = float(train[target].mean())

    def predict(frame):
        k = frame["valid_time"].dt.dayofyear * 24 + frame["valid_time"].dt.hour
        return k.map(filled).fillna(overall).to_numpy(dtype="float64")
    return predict


def reference_training_rows(frame: pd.DataFrame, before: pd.Timestamp):
    """The rows a LEARNED reference may be fitted on, filtered on VALID time.

    This was `frame.analysis_time < before`, and the difference is the whole
    of review finding C3. A row's `analysis_time` is when the forecast was
    issued; its `valid_time` is the hour it verifies against, up to 384 h --
    sixteen days -- later. Filtering on the first keeps every observation a
    pre-boundary origin verified against, which means the table is fitted on
    the first fortnight of the window it then scores.

    On a thick record that would be a rounding error. On this one it is the
    answer: the archive starts 2021-07-15 and the gage is out 2022-07 to
    2022-10, so an early-July hour-of-year key had exactly ONE contributing
    year, and it was the leaked one. Measured on the real archive, the
    "reference" reproduced the observation to 0.0138 degC RMSE over the first
    384 h of the selection window; filtered on valid_time it is 0.4754.

    Two things read this table, not one. Skill is `1 - MSE/MSE_ref`, so a
    reference with no error on some rows deflates skill there for every
    candidate alike -- bad, but even-handed. `DampedPersistence` is BUILT
    from the same callable, so on those rows one of the bench's two baselines
    was being handed the observation.
    """
    return frame[frame["valid_time"] < before]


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


def _fmt(v) -> str:
    """Format a score for the progress line, tolerating None.

    A None here used to abort the whole sweep via a TypeError in the format
    string -- six hours of work lost to a print. A metric that could not be
    computed is a thing to report, not to crash on.
    """
    return "   n/a" if v is None else f"{v:6.3f}"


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
        # Sensors to keep alive, not columns to carry. `len(features)`
        # charged a moving-average variant double (review finding H2);
        # this half declares `[TA, TD, RW]` and no engineered column, so
        # the two agree on every candidate in the published pool -- which
        # is why this is a consistency fix and not a re-run. It stops
        # being one the moment a forecast feature set carries a smoothed
        # column, and the half that would then disagree is the one the
        # operator reads as money.
        "dependency_surface": cx.distinct_sensors(sorted(features)),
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


#: Columns every scored row must carry, set once in main() to the union across
#: all architectures so the comparison rests on identical evidence.
SCORE_COLUMNS: list = []


def _score_into(row: dict, series: dict, idx: int, arch, frame, features,
                windows: dict, ref_fn, args) -> None:
    """Backtest `arch` over each window, writing scores and plot traces."""
    for win, origins in windows.items():
        if not origins:
            continue
        res = F.backtest(arch, frame, features, origins,
                         train_window_hours=TRAIN_WINDOW_HOURS,
                         refit_every=REFIT_EVERY,
                         score_columns=SCORE_COLUMNS)
        m = score_backtest(res, ref_fn)
        prefix = "" if win == "select" else "holdout_"
        for k, v in m.items():
            row[prefix + k] = (None if v is None or not np.isfinite(v)
                               else round(float(v), 5))
        row[prefix + "rows_verified"] = round(
            float(res.attrs.get("rows_verified", 1.0)), 4)
        if res.empty:
            continue

        # RMSE against lead, which is the forecast-specific view.
        by = (res.assign(l=res.lead_hour)
              .groupby("l").error.apply(lambda e: float(np.sqrt(np.mean(e ** 2)))))
        row[prefix + "rmse_by_lead"] = {int(k): round(v, 4) for k, v in by.items()}

        # A single pooled RMSE weights hour 3 and hour 384 alike, and the error
        # grows roughly fivefold between them -- so the scalar describes no lead
        # in particular. Bands give the shape without requiring the reader to
        # open the per-lead series.
        BANDS = ((0, 24), (24, 72), (72, 168), (168, 384))
        band = {}
        for lo_h, hi_h in BANDS:
            g_ = res[(res.lead_hour > lo_h) & (res.lead_hour <= hi_h)]
            if len(g_):
                band[f"{lo_h}-{hi_h}h"] = round(
                    float(np.sqrt(np.mean(g_.error ** 2))), 4)
        row[prefix + "rmse_by_band"] = band

        # Coverage per lead, because it is not uniform: an origin issued in
        # mid-July verifies into the August gage hole at long lead while its
        # short leads land in July and survive. A single coverage figure hides
        # that the evidence thins with lead.
        full = (res.origin.nunique() or 1)
        cov_lead = (res.groupby("lead_hour").origin.nunique() / full)
        row[prefix + "rows_verified_by_lead"] = {
            int(k): round(float(v), 3) for k, v in cov_lead.items()}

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


POOL_NOTE = (
    "Which (learner, architecture) pairs the forecast bench scores. Pinned "
    "deliberately -- see the comment on `_measure_pool` in "
    "scripts/15_export_forecast_bench.py. Regenerate with `--repool` and "
    "commit the diff; that is the only way the scope of the bench changes. "
    "The two baselines (Persistence, DampedPersistence) are unconditional and "
    "are not listed here."
)


def _measure_pool(pairs, frame, features, windows, args):
    """Time every pair and split it into kept and excluded.

    The pairs differ by three orders of magnitude -- a GPR at one model against
    an MLP at 384 -- and a tag-based rule gets it wrong in both directions:
    GPR-linear and SVR-linear are both "kernel", but one fits in 0.1 s and the
    other in 6.8 s. So measure each learner rather than encoding a guess.

    One probe is not enough. The direct architectures cost a fit; the recursive
    ones cost a Python loop of ~128 single-row `predict` calls per origin, and
    the scheduled-sampling variants multiply that by `rounds` unrolls taken over
    the whole TRAINING window, which is far larger than the window being
    predicted. Scoring them off the direct probe -- they report n_models = 1, so
    the n_models term does nothing -- underestimated an ExtraTrees
    scheduled-sampling pair by well over an order of magnitude, and the sweep sat
    on it for ten minutes before being killed. A learner whose single `predict`
    is cheap (Ridge) and one whose `predict` evaluates 200 trees differ hugely
    here and not at all in the direct probe.

    This runs under `--repool` only. It reads the clock, so it must not be what
    decides the pool on an ordinary run.
    """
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
    for card in {c.name: c for c, _ in pairs}.values():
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

    keep, drop = [], {}
    for card, arch in pairs:
        key = f"{card.name}/{arch.name}"
        est = projected(card, arch)
        if est > args.budget:
            drop[key] = (f"~{est / 60:.0f} min projected "
                         f"({arch.n_models} fitted objects) against a "
                         f"{args.budget / 60:.0f} min budget")
            print(f"  drop {key}: {drop[key]}", flush=True)
        else:
            keep.append(key)
    return keep, drop


def _write_pool(path, keep, drop, args) -> None:
    """Record the measured pool. Deliberately records no machine identity:
    the point of the file is that the pool stops depending on the machine."""
    path.write_text(json.dumps({
        "schema": 1,
        "note": POOL_NOTE,
        "measured": {
            "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            "budget_seconds": args.budget,
            "origins": args.origins,
            "learners": args.learners,
        },
        "include": sorted(keep),
        "exclude": {k: drop[k] for k in sorted(drop)},
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"wrote {len(keep)} scored and {len(drop)} excluded pairs to "
          f"{path.name} -- review the diff and commit it", flush=True)


def _read_pool(path, pairs):
    """Honour the pinned pool, or refuse to run.

    A pin that tolerates drift is not a pin: the failure it exists to prevent is
    a pool that quietly loses members. So a pair the repository offers and the
    file does not mention, or a pair the file names and the repository no longer
    offers, stops the run. `--learners linear` legitimately leaves most of the
    file unused, so only cards actually in play this run can be stale.
    """
    doc = json.loads(path.read_text(encoding="utf8"))
    include, exclude = set(doc.get("include", [])), dict(doc.get("exclude", {}))
    offered = [f"{card.name}/{arch.name}" for card, arch in pairs]

    in_play = {k.split("/", 1)[0] for k in offered}
    unknown = sorted(k for k in offered if k not in include and k not in exclude)
    stale = sorted(k for k in (include | set(exclude))
                   if k.split("/", 1)[0] in in_play and k not in set(offered))
    if unknown or stale:
        raise SystemExit(
            f"{path.name} no longer describes the repository.\n"
            + (f"  offered but not in the pool: {unknown}\n" if unknown else "")
            + (f"  in the pool but no longer offered: {stale}\n" if stale else "")
            + "  re-measure with --repool, then review and commit the diff.")

    keep = [k for k in offered if k in include]
    drop = {k: exclude[k] for k in offered if k in exclude}
    basis = doc.get("measured", {})
    print(f"pool pinned by {path.name}: {len(keep)} pairs scored, "
          f"{len(drop)} excluded (measured "
          f"{basis.get('generated', 'date unknown')} at a "
          f"{float(basis.get('budget_seconds', 0)) / 60:.0f} min budget)",
          flush=True)
    return keep, drop


#: `forecast_windows` keys this script owns outright and replaces each run.
_OWNED_WINDOWS = frozenset({
    "interim", "reason", "select_start", "test_start", "train_window_hours",
    "horizon_hours", "skipped_pairs", "pool",
})

#: Keys script 16 derives FROM the candidate errors this script writes. A run
#: here does not merely overwrite them, it INVALIDATES them. Named rather than
#: inferred from shape, because inferring ownership from shape is how the
#: clobbering in script 11 started.
_INVALIDATED = frozenset({"leader", "distinguishability_top_n"})


def _merge_forecast(bench, candidates, windows, provenance):
    """Fold this run's forecast half into `bench` without flattening the rest.

    bench.json has four writers and this is not the last of them. Replacing
    `uses.forecast` and `forecast_windows` wholesale -- which is what this did
    until 2026-12-12 -- deleted script 16's work on every run: the per-candidate
    `vs_leader` verdicts, `leader`, and `distinguishability_top_n`. Script 11
    learned this the expensive way and was repaired to merge; script 19 was
    written as a separate merging script for the same reason. This one was
    missed, and on 2026-12-11 it silently emptied the forecast half's
    distinguishability verdicts in a payload that was about to be committed.

    Merging alone is NOT the fix, and that is what differs from script 11.
    Those verdicts are claims about differences between error series, and this
    script has just recomputed the errors. Carrying them forward would leave
    stale verdicts wearing fresh numbers -- worse than losing them, because
    absence is visible and staleness is not.

    So three rules, not one. Keys this script owns are replaced. Keys it does
    not own are carried forward untouched. Keys its own rewrite invalidates are
    dropped deliberately and reported to the caller, which announces them. The
    announcement is the part that was missing: the deletion was never the whole
    bug, the silence was.

    Returns ``(bench, stale)`` -- the merged payload, and the names of the
    downstream fields this run has just invalidated.
    """
    prior_w = dict(bench.get("forecast_windows") or {})
    prior_f = dict(bench.get("uses", {}).get("forecast") or {})

    stale = sorted(set(prior_w) & _INVALIDATED)
    if any(c.get("vs_leader") for c in prior_f.get("candidates", []) or []):
        stale.append("vs_leader")

    merged_w = dict(windows)
    for key, value in prior_w.items():
        if key not in _OWNED_WINDOWS and key not in _INVALIDATED:
            merged_w.setdefault(key, value)

    # Same shape for the block itself: `candidates` and `problems` are ours,
    # anything a later script hangs beside them is not.
    merged_f = {k: v for k, v in prior_f.items()
                if k not in ("candidates", "problems")}
    merged_f.update({"candidates": candidates, "problems": {}})

    bench.setdefault("uses", {})["forecast"] = merged_f
    bench["forecast_windows"] = merged_w
    bench["forecast_provenance"] = provenance
    return bench, stale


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
                         "before it is excluded from the pool. Consulted only "
                         "under --repool: an ordinary run obeys the pinned pool "
                         "and ignores this")
    ap.add_argument("--pool", default=None,
                    help=f"pinned candidate pool (default {POOL.name})")
    ap.add_argument("--repool", action="store_true",
                    help="re-measure every pair's cost and rewrite the pool "
                         "file. Changes the scope of the bench, so the diff is "
                         "meant to be reviewed and committed")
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
           # Cycle hours are a property of the MODEL RUN, so test them in UTC
           # regardless of what timezone the frame is carrying. Tested in local
           # time this silently kept winter cycles and dropped summer ones,
           # because an 18Z run is 12:00 CST but 13:00 CDT.
           & (o.tz_convert("UTC").hour % cfg.FORECAST_ISSUE_INTERVAL_HOURS == 0)]

    #: Thin to at most `n`, SPREAD across the window rather than sliced from
    #: its head. Moved into the framework as `fx.thin_evenly` when script 14
    #: turned out to need the same rule and to have the unfixed version of it
    #: (review finding M4). The arithmetic is unchanged, so the bench scores
    #: exactly the origins it scored before.
    _cap = fx.thin_evenly

    # An origin belongs to a window only if its WHOLE horizon verifies inside
    # it. Membership by issue time alone let the last sixteen days of select
    # origins verify into the hold-out, so the truth that chose the winner and
    # the truth that reports it were partly the same observations; and it left
    # the hold-out with no end at all. `split_origins` is the framework's,
    # shared with the manifest runner, so the two cannot drift.
    windows = {k: _cap(v, args.origins) for k, v in fx.split_origins(
        ok, cfg.FORECAST_HORIZON_HOURS,
        {"select": (SELECT_START, TEST_START),
         "holdout": (TEST_START, TEST_END)}).items()}
    for k, v in windows.items():
        print(f"  {k:<8} {len(v):>4} origins  "
              f"{v[0]:%Y-%m-%d} -> {v[-1]:%Y-%m-%d}" if v else f"  {k}: none", flush=True)
    if not windows["select"]:
        raise SystemExit(
            "no selection origin survives the split; there would be nothing "
            "to rank ON, and ranking on the hold-out is what it forbids")

    # Filtered on VALID time, not on analysis time.
    #
    # `analysis_time < SELECT_START` keeps every observation a pre-boundary
    # origin verified against -- 384 h, sixteen days, into the window this
    # table then scores. That matters here more than it would elsewhere: the
    # archive starts 2021-07-15 and the gage is out 2022-07 to 2022-10, so an
    # early-July hour-of-year key had exactly ONE contributing year, and it
    # was the leaked one. The "reference" was the observation, to 0.000 RMSE.
    # Damped persistence is built FROM this table, so it was not only the
    # scale that leaked but a candidate.
    train_ref = reference_training_rows(frame, SELECT_START)
    print(f"  reference  hour-of-year climatology from "
          f"{len(train_ref):,} rows verifying before "
          f"{SELECT_START:%Y-%m-%d}", flush=True)
    ref_fn = climatology(train_ref, cfg.TARGET)

    # Every architecture is scored on the SAME rows. The union of what any of
    # them needs becomes what all of them need, so a candidate cannot gain an
    # easier evaluation set by requiring less. See backtest's note.
    probe_cards = chosen or list(cards.values())
    score_columns = sorted({
        c
        for card in probe_cards[:1]
        for a in F.comparison_set(card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS)
        for c in a.needs_columns()
    } | set(F.Persistence().needs_columns())
      | set(F.DampedPersistence().needs_columns()))
    global SCORE_COLUMNS
    SCORE_COLUMNS = score_columns
    print(f"scored rows require: {score_columns or '(forcing + target only)'}",
          flush=True)

    candidates, series, skipped = [], {}, []
    idx = -1

    # Which pairs the bench scores. PINNED, not discovered.
    #
    # This used to be decided at run time: time each learner on two origins,
    # project every pair's cost, skip whatever projected past --budget. That
    # makes the candidate pool a property of the machine. A regeneration on
    # 2026-12-11 returned 43 candidates where the committed bench had 55 --
    # same code, same data, same arguments, just a busier box -- and the twelve
    # it dropped were the borderline-expensive ones that sit right at the
    # threshold. That is not a cosmetic difference: `taxonomy.py` min-max
    # normalises each axis against "the pool that is actually in contention",
    # so losing twelve candidates silently rescales the normalised score of
    # every candidate that remains. Reruns had only ever looked bit-identical
    # because nobody had rerun under a different load.
    #
    # The measurement still happens -- a tag-based guess gets the cost wrong in
    # both directions -- but it no longer decides anything at run time.
    # `--repool` measures and writes the pool to a tracked file; an ordinary run
    # reads that file and obeys it, clock untouched. The pool is then a declared
    # property of the experiment: it diffs in version control when it changes,
    # and it reproduces on any machine at any load.
    pairs = [(card, arch)
             for card in chosen
             for arch in F.comparison_set(
                 card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS)]
    pool_path = Path(args.pool) if args.pool else POOL
    if args.repool or not pool_path.exists():
        why = "--repool" if args.repool else f"no pool file at {pool_path}"
        print(f"measuring the pool ({why})", flush=True)
        _write_pool(pool_path, *_measure_pool(pairs, frame, features, windows,
                                              args), args=args)
    # Read it back either way, so a freshly written pool goes through the same
    # validation an inherited one does.
    keep, drop = _read_pool(pool_path, pairs)


    # Persistence first, and exactly once: it has no learner, so emitting it
    # inside the learner loop would put twelve identical baselines in the pool
    # and flatter every relative score measured against that pool.
    for label, arch in (("Persistence", F.Persistence()),
                        ("DampedPersistence",
                         F.DampedPersistence(climatology=ref_fn))):
        idx += 1
        prow = _row(_PERSISTENCE_CARD, arch, features)
        prow.update({"model_id": label, "learner": label, "family": label,
                     "hyperparam": "none", "structural_transparency": 1.0,
                     "feature_attribution": 1.0, "inputs": [], "n_features": 0,
                     "dependency_surface": 0, "engineered": ["_anchor"],
                     "complexity_class": 0,
                     "note": arch.description,
                     "tags": ["forecast", "anchored", "baseline"]})
        _score_into(prow, series, idx, arch, frame, features, windows,
                    ref_fn, args)
        series.setdefault(str(idx), {})["model_id"] = label
        candidates.append(prow)
        print(f"  {label + ' (baseline)':<40} select RMSE "
              f"{_fmt(prow.get('rmse'))}   holdout {_fmt(prow.get('holdout_rmse'))}", flush=True)

    kept = set(keep)
    for card, arch in pairs:
        key = f"{card.name}/{arch.name}"
        if key not in kept:
            print(f"  skip {key}: excluded by the pool "
                  f"({drop.get(key, 'no reason recorded')})", flush=True)
            skipped.append(key)
            continue
        idx += 1
        row = _row(card, arch, features)
        _score_into(row, series, idx, arch, frame, features, windows,
                    ref_fn, args)
        series.setdefault(str(idx), {})["model_id"] = row["model_id"]
        candidates.append(row)
        print(f"  {row['model_id']:<40} select RMSE "
              f"{_fmt(row.get('rmse'))}   holdout {_fmt(row.get('holdout_rmse'))}", flush=True)


    bench = json.loads(BENCH.read_text(encoding="utf8"))
    from rashomon import provenance as _pv
    windows = {
        "interim": False,
        "reason": ("the bench's own partitions, both fully populated. August "
                   "2024 carries only 194 gage observations against ~744 for a "
                   "full month, so origins issued from mid-July onward verify "
                   "into that hole -- read `rows_verified`, not the origin count"),
        "select_start": SELECT_START.strftime("%Y-%m-%d"),
        "test_start": TEST_START.strftime("%Y-%m-%d"),
        "test_end": TEST_END.strftime("%Y-%m-%d"),
        "test_end_reason": ("the Taildeck gage steps -2.2 degC around here "
                            "and stops being a usable reference"),
        "origin_rule": ("an origin is scored in a window only if its whole "
                        f"{cfg.FORECAST_HORIZON_HOURS}h horizon verifies "
                        "inside it, so the two windows share no observation"),
        "train_window_hours": TRAIN_WINDOW_HOURS,
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "skipped_pairs": skipped,
        "pool": {"file": pool_path.name,
                 "measured": json.loads(
                     pool_path.read_text(encoding="utf8")).get(
                         "measured", {})},
    }
    bench, stale = _merge_forecast(bench, candidates, windows,
                                   _pv.stamp(seed=0))
    BENCH.write_text(json.dumps(bench, indent=1, ensure_ascii=False), encoding="utf8")

    SERIES.write_text(json.dumps({
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "windows": bench["forecast_windows"],
        "series": series,
    }, separators=(",", ":")), encoding="utf8")

    print(f"\nwrote {len(candidates)} forecast candidates to {BENCH.name}")
    print(f"wrote {SERIES.name} ({SERIES.stat().st_size/1024:.0f} KB) "
          f"in {time.time()-t0:.0f}s")
    if stale:
        print(f"\n!! dropped {', '.join(stale)} from the forecast half.")
        print("   script 16 derives those from the candidate errors this run "
              "just replaced,")
        print("   so they no longer describe this payload and are not carried "
              "forward.")
        print("   the forecast half has NO distinguishability verdicts until "
              "you run:")
        print("     python scripts/16_distinguishability.py")
        print("     python scripts/19_simulation_distinguishability.py")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
