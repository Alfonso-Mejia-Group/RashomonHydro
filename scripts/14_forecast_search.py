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
