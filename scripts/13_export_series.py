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

from rashomon import complexity as cx                     # noqa: E402
from guntersville import config as cfg                        # noqa: E402
from guntersville import data as gdata                        # noqa: E402
from guntersville import features as feat                     # noqa: E402
from rashomon import repository as repo                   # noqa: E402
from rashomon import scoring as sc                        # noqa: E402
from rashomon import taxonomy as tx                       # noqa: E402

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

    # Simulation only. Forecast traces are lead-resolved and are written by
    # 15_export_forecast_bench.py into forecast_series.json, which is what the
    # lead plot reads; renderSeries is never reached for the forecast use.
    #
    # The forecast block this loop used to emit here was therefore dead data --
    # and worse than dead. It is keyed by position, so when a later sweep
    # changed the skipped set the indices shifted under it: position 13 held
    # Ridge/per-lead-band-1h+anchor while the bench had Ridge/autoregressive.
    # Nothing read it, so nothing broke, which is exactly what made it a trap.
    # It also crashed this script outright, because resolving feature-set
    # columns for "gfs_forcing" has no meaning on the simulation side.
    for use in ("simulation",):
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

            # Rebuild the hyperparameters from the string the bench recorded, so
            # the refit here is the same estimator that was scored there.
            kwargs = {}
            if c["hyperparam"] != "defaults":
                for item in c["hyperparam"].split(","):
                    name, _, value = item.strip().partition("=")
                    # Integer-valued hyperparameters must stay integers. Parsing
                    # everything as float turns RandomForest's d=12 into 12.0,
                    # which sklearn rejects outright: "max_depth must be an int
                    # ... Got 12.0 instead." The bench writes ints without a
                    # decimal point, so the literal carries its own type.
                    value = value.strip()
                    kwargs[name] = float(value) if "." in value or "e" in value.lower()                         else int(value)

            model = card.factory(**kwargs).fit(f["train"][cols],
                                               f["train"][cfg.TARGET])

            entry = {
                "frame": fkey,
                "model_id": c["model_id"],
                "family": c["family"],
                "feature_set": c["feature_set"],
                "hyperparam": c["hyperparam"],
                "n_features": len(cols),
            }
            for part in ("select", "holdout"):
                k = args.step
                pred = np.asarray(model.predict(f[part][cols]), dtype="float64")
                # Bootstrap the FULL-rate residual, not the stored one. The
                # subsampling is a display decision; the interval has to describe
                # the metric the bench actually reports.
                obs_full = np.asarray(f[part][cfg.TARGET], dtype="float64")
                entry[part + "_ci"] = block_bootstrap(pred - obs_full,
                                                      draws=args.draws)
                entry[part] = np.round(pred, args.round).tolist()[::k]
                if hasattr(model, "predict_sd"):
                    # include_noise=True: the PREDICTIVE band, which is the
                    # one a reader looking at a shaded region around a line is
                    # reading -- "the observation should fall in here".
                    #
                    # This drew the LATENT band until the GP's noise was
                    # fitted, because the predictive one was unusable: the True
                    # branch added `self.var`, the GP's REGULARISATION
                    # parameter, as if it were the observation noise variance,
                    # giving a predictive sd near 20 degC on a 0.74 degC RMSE.
                    # Drawing the latent band avoided that, at the cost of
                    # showing a band narrower than the errors and letting it be
                    # read as a 95% predictive interval. Now that the amplitude
                    # is fitted the honest band is also the drawable one, and
                    # it is what scoring.py feeds to CRPS -- picture and score
                    # describing the same quantity, which was always the point.
                    sd = np.asarray(
                        model.predict_sd(f[part][cols], include_noise=True),
                        dtype="float64")
                    entry[part + "_sd"] = np.round(sd, args.round).tolist()[::k]
                    # Measured coverage, so the band is never read as nominal.
                    # Only over hours with an observation: obs_full is NaN where
                    # the gage was down, and `NaN <= x` is False, which would
                    # silently count every outage hour as a miss.
                    seen = np.isfinite(obs_full)
                    if seen.any():
                        inside = (np.abs(pred[seen] - obs_full[seen])
                                  <= 1.959963985 * sd[seen])
                        entry[part + "_cover95"] = round(float(np.mean(inside)), 4)
            payload["series"][use][str(i)] = entry
            print(f"    [{i}] {c['model_id']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
    n = sum(len(v) for v in payload["series"].values())
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {n} traces, "
          f"{len(payload['frames'])} frames) in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
