"""Forecast skill against lead time, with the simulation ceiling as reference.

What this figure is for
-----------------------
The two halves of the bench are now scored on the same hold-out window
(2024-02-01 to 2024-09-15, an origin counting only when its whole 384 h
horizon verifies inside it) against the same hour-of-year climatology, so
their skill numbers finally sit on one scale. They are NOT, however, the same task:

    simulation   reconstruct TW from 10 contemporaneous in-situ depth sensors
    forecast     predict TW up to 384 h ahead from GFS forcing plus a single
                 observation at issue time

So the comparison is not "which model is better" -- it is what each information
set is worth. The simulation figure is a horizontal reference, not an asymptote
the forecast could reach: the forecast never has those sensors.

The aggregate forecast skill (0.375) hides the shape that matters. Skill at
lead 3 is a different claim from skill at lead 384, and the decay between them
is where the weather forecast stops carrying information.

Palette: slots 1-3 of the reference categorical theme, validated with the
dataviz skill's checker (all six checks pass on a light surface). The simulation
ceiling is drawn in ink rather than a series hue, because it is a reference line
and not a fourth candidate.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import matplotlib                                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402

spec = importlib.util.spec_from_file_location(
    "bench", ROOT / "scripts" / "15_export_forecast_bench.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

from guntersville import config as cfg                    # noqa: E402
from guntersville import forecast as F                    # noqa: E402
from guntersville import gfs as g                         # noqa: E402
from rashomon import forecasting as fx                 # noqa: E402
from rashomon.repository import build_repository      # noqa: E402

# Reference categorical slots 1-3. Validated, not chosen by eye:
#   node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a" --mode light
#   -> all six checks pass; worst adjacent CVD dE 9.2 (deutan), normal 27.6
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
from rashomon import figure_style as fstyle
INK, INK_2, GRID = fstyle.INK, fstyle.INK_2, fstyle.GRID
OUT = ROOT / "docs" / "figures"


def main() -> int:
    frame = g.lead_resolved_frame()
    features = [c for c in ("TA", "TD", "RW") if c in frame.columns]

    o = pd.DatetimeIndex(sorted(frame.analysis_time.unique()))
    ok = o[(o >= frame.valid_time.min() + pd.Timedelta(hours=cfg.FORECAST_WARMUP_HOURS))
           & (o <= frame.valid_time.max() - pd.Timedelta(hours=cfg.FORECAST_HORIZON_HOURS))
           & (o.tz_convert("UTC").hour % cfg.FORECAST_ISSUE_INTERVAL_HOURS == 0)]
    # The window's own rule, shared with scripts 15 and 16: inside the
    # hold-out AND verifying inside it. `t >= TEST_START` alone ran sixteen
    # days past the 2024-09-15 gage step, so the long-lead end of this curve
    # -- the part the figure is about -- was scored against a drifted gage.
    hold = fx.split_origins(ok, cfg.FORECAST_HORIZON_HOURS,
                            {"holdout": (bm.TEST_START, bm.TEST_END)})["holdout"]
    if len(hold) > 240:
        step = len(hold) / 240
        hold = [hold[int(i * step)] for i in range(240)]

    # Filtered on VALID time; see script 15. Damped persistence is built from
    # this table, so on analysis_time one of the three curves drawn here was
    # reading its own answer out of the reference.
    ref_fn = bm.climatology(frame[frame.valid_time < bm.SELECT_START], cfg.TARGET)
    card = {c.name: c for c in build_repository()}["Huber"]

    series = {
        "Huber / autoregressive": (BLUE, F.Autoregressive(card.factory)),
        "damped persistence":     (ORANGE, F.DampedPersistence(climatology=ref_fn)),
        "persistence":            (AQUA, F.Persistence()),
    }

    print(f"hold-out {len(hold)} origins "
          f"{hold[0]:%Y-%m-%d} -> {hold[-1]:%Y-%m-%d}", flush=True)

    curves = {}
    for name, (_, arch) in series.items():
        r = F.backtest(arch, frame, features, hold,
                       train_window_hours=bm.TRAIN_WINDOW_HOURS,
                       refit_every=bm.REFIT_EVERY)
        r = r[np.isfinite(r.error)].copy()
        r["ref"] = ref_fn(r) - r.observed
        # Skill per lead, each lead scored against the climatology on exactly
        # the rows that lead actually has -- the verifying set differs by lead,
        # so a single reference MSE for the whole horizon would be wrong.
        by = r.groupby("lead_hour").apply(
            lambda d: 1.0 - np.mean(d.error ** 2) / np.mean(d.ref ** 2))
        curves[name] = by
        print(f"  {name:<24} leads {len(by)}  "
              f"skill@3h {by.iloc[0]:+.3f}  skill@384h {by.iloc[-1]:+.3f}",
              flush=True)

    bench = json.loads((ROOT / "dashboard/data/bench.json").read_text(encoding="utf8"))
    sim = max(c["holdout_level_skill"]
              for c in bench["uses"]["simulation"]["candidates"]
              if c.get("holdout_level_skill") is not None)
    print(f"  {'simulation ceiling':<24} {sim:+.3f} "
          f"(10 in-situ sensors, same window)")

    # ---- figure ----------------------------------------------------------- #
    # This style used to live here, inline, and nowhere else -- so the one
    # figure this script makes was styled and the other two producers were
    # not. It now comes from rashomon.figure_style, which also sets the
    # PDF and SVG font types a journal requires.
    fstyle.apply()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    ax.axhline(0.0, color=INK_2, lw=0.9, zorder=2)
    ax.axhline(sim, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=2)
    ax.annotate(f"simulation ceiling  {sim:.2f}\n(10 in-situ sensors)",
                xy=(384, sim), xytext=(-6, 7), textcoords="offset points",
                ha="right", va="bottom", color=INK, fontsize=7.5)

    for name, (colour, _) in series.items():
        c = curves[name]
        ax.plot(c.index, c.values, color=colour, lw=2.0,
                solid_capstyle="round", zorder=4, label=name)
        # Direct labels: four or fewer series, so identity is never colour-alone.
        ax.annotate(name, xy=(c.index[-1], c.values[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    color=colour, fontsize=8, va="center")

    ax.set_xlim(0, 384)
    ax.set_xticks(range(0, 385, 48))
    ax.set_xlabel("forecast lead time (hours)")
    ax.set_ylabel("skill vs hour-of-year climatology")
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", ncol=1)
    ax.set_title("Forecast skill decays with lead; the sensor network does not",
                 loc="left", pad=10)
    fig.subplots_adjust(right=0.78)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = OUT / f"skill_vs_lead.{ext}"
        fig.savefig(p, bbox_inches="tight")
        print(f"wrote {p.relative_to(ROOT)}")

    tab = pd.DataFrame(curves).round(4)
    tab.index.name = "lead_hour"
    tab["simulation_ceiling"] = round(sim, 4)
    tab.to_csv(OUT / "skill_vs_lead.csv")
    print(f"wrote {(OUT / 'skill_vs_lead.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
