"""Mark which SIMULATION candidates are distinguishable from the leader.

    python scripts/19_simulation_distinguishability.py

The forecast half has carried a distinguishability verdict since script 16.
The simulation half has not, so its page showed a single winner at the top of
a 416-row table with nothing to say how close the field behind it was. The
audit called that the finding that mattered most: a ranking without a verdict
presents an order the evidence may not support, and on this record 52% of the
compared field is not separable from the leader at all.

The evidence already existed. `series.json` carries the held-out prediction
trace for every candidate that reaches the top 5 somewhere on the simplex, and
`rashomon.uncertainty.leader_verdicts` turns those into paired verdicts. What
was missing was the step that writes them where the page looks.

WHY A SEPARATE SCRIPT. `bench.json` already has four writers, and the last
time one of them rewrote a block it did not own it silently reverted three
later scripts' work. This one touches exactly one field on one half of one
payload, merges rather than rewrites, and refuses to run if the series and the
bench disagree about what was fitted.

THE PAIRED TEST, not marginal overlap. Two models scored on the same hours
share most of what makes an hour hard; differencing their error series first
cancels it. Asking instead whether their marginal intervals overlap called 78%
of this field tied where the paired test says 52% -- a 26-point overstatement,
and the sort of number that reaches a paper.

THE TRACE IS DECIMATED and that was worth checking rather than asserting.
Script 13 exports every `--step` hour (3 by default), so this runs on about
1,500 paired rows of the 4,501 the full window holds. Thinning the exported
trace further flips almost nothing:

    as exported  1,500 rows   43% tied
    x2 thinner     750 rows   44% tied   1 verdict flipped of 62
    x3 thinner     500 rows   46% tied   2 verdicts flipped of 63

Same leader throughout, and every flip ran distinguishable -> tied. Losing
rows only ever widens an interval, so decimation can make this test call two
models tied that the full record would separate; it cannot invent a
distinction. The conservative direction is the right one for a claim that the
evidence does NOT support an ordering. At acf1 0.96 the full 4,501 rows are
worth about 44 independent observations anyway, so most of what decimation
discards was redundant to begin with.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rashomon import uncertainty as unc            # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
SERIES = ROOT / "dashboard" / "data" / "series.json"
DRAWS = 4000
SEED = 0
WINDOW = "holdout"


def residuals(series: dict, window: str = WINDOW) -> dict:
    """model_id -> (timestamps, errors) on `window`."""
    frames = series.get("frames") or {}
    entries = (series.get("series") or {}).get("simulation") or {}
    out: dict = {}
    for e in entries.values():
        w = (frames.get(e.get("frame")) or {}).get(window) or {}
        t, obs, pred = w.get("t"), w.get("obs"), e.get(window)
        if not t or not pred or len(pred) != len(t) or len(obs) != len(t):
            continue
        o = np.array([np.nan if v is None else v for v in obs], dtype="float64")
        p = np.array([np.nan if v is None else v for v in pred], dtype="float64")
        m = np.isfinite(o) & np.isfinite(p)
        # Fewer than 100 paired hours is not a comparison, it is a coincidence.
        if m.sum() < 100:
            continue
        out[e["model_id"]] = (np.asarray(t, dtype="int64")[m], p[m] - o[m])
    return out


def main() -> int:
    for p in (BENCH, SERIES):
        if not p.exists():
            print(f"missing {p}; run scripts 11 and 13 first")
            return 1

    bench = json.loads(BENCH.read_text(encoding="utf8"))
    series = json.loads(SERIES.read_text(encoding="utf8"))
    cands = (bench.get("uses", {}).get("simulation", {}) or {}).get("candidates", [])
    if not cands:
        print("no simulation candidates in the bench")
        return 1

    resid = residuals(series)
    if len(resid) < 5:
        print(f"only {len(resid)} candidates carry a usable trace; nothing to do")
        return 1

    known = {c["model_id"] for c in cands}
    orphans = set(resid) - known
    if orphans:
        # The two files were produced from different runs. Writing verdicts
        # keyed to candidates this bench does not contain would attach a
        # number to the wrong model, which is worse than attaching none.
        print(f"REFUSING: {len(orphans)} traces name candidates absent from the "
              f"bench, e.g. {sorted(orphans)[:2]}")
        print("series.json and bench.json are from different runs; re-run 13.")
        return 1

    # The leader comes from the SELECT window; the verdicts are measured on
    # the hold-out. Choosing it by hold-out RMSE and then testing every
    # candidate against it on those same hold-out rows is selection and
    # inference on one sample -- the winner of a noisy maximum is biased
    # upward by construction, so the gaps to it are overstated and genuine
    # ties are called apart. Measured on a null of 30 equally good candidates
    # that ran at 36% false "distinguishable" against a nominal 5%; with the
    # leader pre-specified the same test gives 7%. It is also what the README
    # promises: "the test partition is reported from, never selected on".
    sel = residuals(series, "select")
    rmse = {k: float(np.sqrt((v[1] ** 2).mean()))
            for k, v in sel.items() if k in resid}
    if not rmse:
        # Falling back to the hold-out here would quietly restore the very
        # bug this guard exists to prevent, so it refuses instead.
        print("REFUSING: no candidate carries a usable SELECT trace, so the "
              "leader could only be chosen on the window the verdicts are "
              "measured on. Re-run script 13 to export both windows.")
        return 1
    leader = min(rmse, key=rmse.get)
    verdicts = unc.leader_verdicts(resid, leader, draws=DRAWS, seed=SEED)

    # One translation to the page's key names, shared with the manifest
    # runner, so the two producers of this field cannot drift apart.
    shaped = unc.for_page(verdicts, unit="hours")

    written = 0
    for c in cands:
        v = shaped.get(c["model_id"])
        if v is None:
            continue
        c["vs_leader"] = v
        written += 1

    bench.setdefault("uses", {}).setdefault("simulation", {})["leader_id"] = leader
    BENCH.write_text(json.dumps(bench, separators=(",", ":")), encoding="utf8")

    print(f"leader by select RMSE: {leader}  ({rmse[leader]:.4f}); "
          f"verdicts measured on {WINDOW}")
    print(f"  {unc.summarise(verdicts)}")
    graded = [v for v in verdicts.values() if v and "distinguishable" in v]
    if graded:
        n_eff = [v["n_eff"] for v in graded]
        print(f"  effective n across the comparisons: "
              f"{min(n_eff):.0f} to {max(n_eff):.0f} "
              f"from {graded[0]['n_paired']:,} paired hours")
    print(f"  wrote vs_leader for {written} of {len(cands)} candidates "
          f"({len(cands) - written} carry no trace, so no verdict was invented)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
