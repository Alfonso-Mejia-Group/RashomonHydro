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

#: `cfg.OUTPUT_DIR`, like every other script. This was `ROOT / "outputs"` --
#: a directory inside the repository, which `.gitignore` swallows and nothing
#: reads. The search result script 15 quotes its training window and cadence
#: from ("the search on 2026-10-02") lives in `cfg.OUTPUT_DIR`; a re-run wrote
#: its answer somewhere else and left that file untouched.
OUT = cfg.OUTPUT_DIR / "forecast_search.csv"


def synthetic_frame(horizon: int, issue: int, n_origins: int, seed: int = 0):
    """A frame shaped exactly like the real one, for checking the wiring.

    Forecast forcing error grows with lead, which is the one structural fact
    the architectures are being asked to exploit.

    ``anchor_obs`` -- the observation at issue time -- is part of "shaped
    exactly like the real one" and was missing, so this mode did not check the
    wiring it advertises. Five of the eight default architectures are anchored;
    every one of them declares ``anchor_obs`` in ``needs_columns()``, and
    without the column ``Anchored`` fell through to resolving the anchor inside
    the frame it was handed. At predict time that frame is ONE origin's issued
    rows, whose valid times are leads 1..h and never the origin itself, so the
    anchor came back all-NaN, its mean came back NaN, the fillna fallback
    filled nothing and sklearn raised ``Input X contains NaN``. The script's
    own documented self-check has never completed.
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
    out = pd.concat(rows, ignore_index=True)
    # Resolved over the WHOLE frame, once, which is the thing the per-origin
    # fallback cannot do. The earliest origins have no earlier forecast
    # covering their issue hour and so get NaN; `backtest` drops and counts
    # those rows, and the warm-up excludes them anyway.
    at_origin = out.drop_duplicates("valid_time").set_index("valid_time")[cfg.TARGET]
    out["anchor_obs"] = out["analysis_time"].map(at_origin)
    return out


#: At most `--origins` origins, taken evenly across the record. This was
#: `origins[:cap]` -- the EARLIEST cap -- so the design was chosen on the front
#: of the record and then reported as the design: 120 of 943 eligible origins,
#: 29 days in March and April, against 235 days and eight calendar months
#: available. The search trades training-window length against how fast the
#: season moves, and a month of one season cannot show that. The cap itself is
#: real (the sweep pays for every origin in every cell), so this changes which
#: origins are dropped, not how many. Review finding M4.
#:
#: Script 15 already had the fixed rule; `fx.thin_evenly` is now the only copy.
spread = F.thin_evenly


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true",
                    help="generate a frame instead of reading the GFS archive")
    ap.add_argument("--horizon", type=int, default=cfg.FORECAST_HORIZON_HOURS)
    ap.add_argument("--issue", type=int, default=cfg.FORECAST_ISSUE_INTERVAL_HOURS)
    ap.add_argument("--origins", type=int, default=120,
                    help="cap on scored origins, for cost -- spread over the "
                         "whole record, not taken from the front")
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

    # `issued` is hoisted out of the comprehension on purpose. Written
    # inline, `set(frame.analysis_time)` is rebuilt once per candidate
    # origin -- 943 rebuilds over a 460,800-row column on the synthetic run,
    # measured at six minutes of pure overhead before any model is fitted,
    # and worse on the real archive.
    issued = set(frame.analysis_time)
    eligible = [o for o in F.operational_origins(
                    frame["valid_time"], args.issue,
                    cfg.FORECAST_WARMUP_HOURS, args.horizon)
                if o in issued]
    if not eligible:
        raise SystemExit("no origin has both a full warm-up behind it and a "
                         "full horizon of truth ahead of it")
    origins = spread(eligible, args.origins)
    span = f"{origins[0]:%Y-%m-%d} to {origins[-1]:%Y-%m-%d}"
    print(f"features {features}   scored origins {len(origins)} "
          f"of {len(eligible)} eligible, {span}\n")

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
