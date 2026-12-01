"""Is the ranking telling us more than the data supports?

    python framework/audit_selection.py [path/to/bench.json]

Red-team analysis of selection validity. It asks three questions of a bench
payload and answers them from the payload itself, so the numbers cannot go
stale the way numbers written into prose do.

  1. How much of the winner's drop from select to holdout is the WINDOW
     being harder, and how much is the act of having chosen it?
  2. Where does the select-winner actually rank on the held-out window?
  3. How many candidates are statistically indistinguishable from the best?

The third is the one that matters most and is the hardest to see, because
nothing on the page shows it for the simulation half.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# src/ on the path so this runs on a checkout without an install, like the
# verification scripts beside it.
sys.path.insert(0, str(ROOT / "src"))
DEFAULT = ROOT / "dashboard" / "data" / "bench.json"


def _f(rows, key):
    return np.array([r.get(key) if r.get(key) is not None else np.nan
                     for r in rows], dtype="float64")


def selection_bias(rows) -> None:
    """Separate window difficulty from the winner's curse.

    These are routinely conflated, and conflating them overstates selection
    bias several-fold. The winner's score drops for two reasons at once: the
    held-out window is a different and often harder stretch of record for
    EVERY candidate, and the winner was chosen partly for noise that does
    not repeat. Only the second is selection bias, and only the second is
    fixed by selecting more carefully.
    """
    sel, hol = _f(rows, "level_skill"), _f(rows, "holdout_level_skill")
    ok = np.isfinite(sel) & np.isfinite(hol)
    sel, hol = sel[ok], hol[ok]
    ids = [r["model_id"] for r, k in zip(rows, ok) if k]
    if len(sel) < 10:
        print("  too few candidates scored on both partitions")
        return

    drop = sel - hol
    w = int(np.argmax(sel))

    # Candidates clipped at zero skill never "drop", so they drag the median
    # toward zero and make the window look easier than it is. Judge window
    # difficulty on candidates that actually scored.
    scoring = sel > 0
    ref_drop = float(np.median(drop[scoring])) if scoring.sum() >= 10 else float(np.median(drop))

    print(f"  {len(sel)} candidates scored on both partitions "
          f"({int((sel == 0).sum())} clipped at zero skill on select)")
    print(f"  winner on select: {ids[w][:58]}")
    print(f"     select {sel[w]:.4f} -> holdout {hol[w]:.4f}   "
          f"total drop {drop[w]:+.4f}")
    print(f"     of which window difficulty (median over scoring candidates) "
          f"{ref_drop:+.4f}")
    print(f"     of which SELECTION                                        "
          f"{drop[w] - ref_drop:+.4f}")

    rank = int((hol > hol[w]).sum()) + 1
    b = int(np.argmax(hol))
    print(f"     the winner's rank on HOLDOUT: {rank} of {len(sel)}")
    print(f"     best available on holdout: {hol[b]:.4f} "
          f"({hol[b] - hol[w]:+.4f} better than the one selected)")


def distinguishability(series_path: Path) -> None:
    """How many candidates the evidence cannot separate.

    Uses the block-bootstrap intervals the series export already computes.
    They account for autocorrelation, which on an hourly reservoir record is
    the whole story: 4,501 rows at acf1 0.96 carry about 85 independent
    observations, not 4,501, and an interval computed as though they were
    independent would be roughly seven times too narrow.
    """
    if not series_path.exists():
        print(f"  no {series_path.name}; skipping (run the series export)")
        return
    s = json.loads(series_path.read_text(encoding="utf8"))
    ent = (s.get("series") or {}).get("simulation") or {}
    rows = []
    for e in ent.values():
        ci = e.get("holdout_ci") or {}
        if ci.get("rmse") is None or ci.get("rmse_lo") is None:
            continue
        rows.append((e.get("model_id", "?"), ci["rmse"], ci["rmse_lo"],
                     ci["rmse_hi"], ci.get("n"), ci.get("n_eff"), ci.get("acf1")))
    if len(rows) < 5:
        print("  too few candidates carry an interval")
        return
    rows.sort(key=lambda r: r[1])
    best = rows[0]
    overlap = [r for r in rows if r[2] <= best[3]]

    # Overlap is the blunt instrument and is reported only to show the gap.
    # Two models scored on the same hours share most of what makes an hour
    # hard; asking whether their MARGINAL intervals overlap throws that away
    # and calls far too many pairs tied. On this project's own record it
    # says 78% where the paired test says 52% -- a 26-point overstatement,
    # and the sort of number that would have gone into a paper.
    print(f"  {len(rows)} candidates carry a holdout interval")
    if best[4] and best[5]:
        print(f"     effective sample size: n={best[4]:,} -> n_eff={best[5]} "
              f"(acf1={best[6]}), a {best[4] / best[5]:.0f}x reduction")
    print(f"     best RMSE {best[1]:.3f}  CI [{best[2]:.3f}, {best[3]:.3f}]")
    print(f"     marginal-interval overlap: {len(overlap)} of {len(rows)} "
          f"({len(overlap) / len(rows):.0%})  [blunt; see below]")
    _paired(series_path)



def _paired(series_path: Path) -> None:
    """The sharp test: difference each candidate against the leader first."""
    import numpy as np
    from rashomon import uncertainty as unc

    s = json.loads(series_path.read_text(encoding="utf8"))
    frames = s.get("frames") or {}
    ent = (s.get("series") or {}).get("simulation") or {}
    resid = {}
    for e in ent.values():
        w = (frames.get(e.get("frame")) or {}).get("holdout") or {}
        t, obs, pred = w.get("t"), w.get("obs"), e.get("holdout")
        if not t or not pred or len(pred) != len(t):
            continue
        o = np.array([np.nan if v is None else v for v in obs], dtype="float64")
        pr = np.array([np.nan if v is None else v for v in pred], dtype="float64")
        m = np.isfinite(o) & np.isfinite(pr)
        if m.sum() < 100:
            continue
        resid[e["model_id"]] = (np.asarray(t, dtype="int64")[m], pr[m] - o[m])
    if len(resid) < 5:
        return
    rmse = {k: float(np.sqrt((v[1] ** 2).mean())) for k, v in resid.items()}
    leader = min(rmse, key=rmse.get)
    v = unc.leader_verdicts(resid, leader, draws=2000, seed=0)
    print(f"     PAIRED: {unc.summarise(v)}")

def coverage(payload) -> None:
    """Which halves of the bench report uncertainty at all."""
    print("  uncertainty carried on the RANKED candidates:")
    for use, block in (payload.get("uses") or {}).items():
        cands = block.get("candidates") or []
        marked = sum(1 for c in cands if c.get("vs_leader"))
        print(f"     {use:<11} {marked}/{len(cands)} candidates carry a "
              f"distinguishability verdict")
    print("     A ranking without one presents an order the evidence may not")
    print("     support. Where it is absent the page shows a single winner,")
    print("     and a reader has no way to see how close the field is.")


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if not path.exists():
        print(f"no payload at {path}")
        return 1
    payload = json.loads(path.read_text(encoding="utf8"))
    rows = (payload.get("uses", {}).get("simulation", {}) or {}).get("candidates", [])

    print(f"=== selection validity: {path.name} ===\n")
    print("1. Winner's drop, decomposed")
    selection_bias(rows)
    print("\n2. Statistical separability")
    distinguishability(path.parent / "series.json")
    print("\n3. Uncertainty coverage")
    coverage(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
