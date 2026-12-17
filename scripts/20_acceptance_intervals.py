"""Say which candidates the evidence actually places inside the Rashomon set.

    python scripts/20_acceptance_intervals.py

AUDIT section 5 has carried three counts since it was written -- so many
candidates inside the acceptance boundary, so many outside, one straddling
it -- with a note saying they would be recomputed by the next dashboard
export. Two exports later they had not been, because nothing read the
interval against the boundary. The note was corrected to say that, and this
script is what it was corrected into.

WHAT IS AND IS NOT NEW HERE. The intervals already existed: script 13
block-bootstraps every traced candidate's RMSE on both windows and writes
`select_ci` / `holdout_ci` into series.json. What was missing was the one
comparison that turns an interval into a statement about SET MEMBERSHIP,
and somewhere to put the answer. A Rashomon set is defined by a threshold,
so a ranking that reports a point estimate against that threshold is
reporting a decision it has not shown it can make.

THE WINDOW IS SELECT, not the hold-out. Membership of the Rashomon set is
a selection-time question -- it is the set you are choosing from -- and
reading it off the hold-out would decide what to consider using by looking
at the window reserved for reporting. Review findings C5 and C6, in the
form they take for this field.

WHY A SEPARATE SCRIPT, like 19. bench.json has several writers and the one
time a writer rewrote a block it did not own, it silently reverted three
other scripts. This one merges one field onto one half and refuses if the
series and the bench disagree about what was fitted.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rashomon import uncertainty as unc            # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
SERIES = ROOT / "dashboard" / "data" / "series.json"
WINDOW = "select"


def main() -> int:
    for p in (BENCH, SERIES):
        if not p.exists():
            print(f"missing {p}; run scripts 11 and 13 first")
            return 1

    bench = json.loads(BENCH.read_text(encoding="utf8"))
    series = json.loads(SERIES.read_text(encoding="utf8"))

    acceptance = bench.get("acceptance_mse")
    if not acceptance:
        print("the bench declares no acceptance_mse; nothing to compare against")
        return 1

    cands = (bench.get("uses", {}).get("simulation", {}) or {}).get("candidates", [])
    if not cands:
        print("no simulation candidates in the bench")
        return 1

    # Two sources, one meaning. `series` holds the drawable candidates, with
    # the interval sitting beside a trace; `intervals` holds the rest, where
    # the interval is all there is. Script 13 writes both and the distinction
    # is about plotting, not about evidence, so this flattens them.
    entries = (series.get("series") or {}).get("simulation") or {}
    cis = {e["model_id"]: e.get(WINDOW + "_ci")
           for e in entries.values() if e.get(WINDOW + "_ci")}
    for mid, ci in ((series.get("intervals") or {}).get("simulation") or {}).items():
        if ci.get(WINDOW + "_ci"):
            cis.setdefault(mid, ci[WINDOW + "_ci"])
    if not cis:
        print(f"no candidate carries a {WINDOW}_ci; re-run script 13")
        return 1

    known = {c["model_id"] for c in cands}
    orphans = set(cis) - known
    if orphans:
        print(f"REFUSING: {len(orphans)} traces name candidates absent from the "
              f"bench, e.g. {sorted(orphans)[:2]}")
        print("series.json and bench.json are from different runs; re-run 13.")
        return 1

    counts: Counter = Counter()
    written = 0
    for c in cands:
        ci = cis.get(c["model_id"])
        if not ci:
            continue
        v = unc.acceptance_verdict(ci["rmse_lo"], ci["rmse_hi"], acceptance)
        c["in_rashomon_set"] = {
            "verdict": v,
            "window": WINDOW,
            "acceptance_mse": acceptance,
            "rmse": ci["rmse"],
            "ci_lo": ci["rmse_lo"],
            "ci_hi": ci["rmse_hi"],
            # Carried so a reader can see how much evidence the verdict
            # rests on without opening series.json.
            "effective_n": ci.get("n_eff"),
            "n": ci.get("n"),
            "block_rows": ci.get("block"),
        }
        counts[v] += 1
        written += 1

    half = bench.setdefault("uses", {}).setdefault("simulation", {})
    half["acceptance_intervals"] = {
        "window": WINDOW,
        "acceptance_mse": acceptance,
        "compared": written,
        "of_candidates": len(cands),
        "inside": counts["inside"],
        "outside": counts["outside"],
        "straddles": counts["straddles"],
    }
    BENCH.write_text(json.dumps(bench, separators=(",", ":")), encoding="utf8")

    thr = float(acceptance) ** 0.5
    print(f"acceptance MSE {acceptance} -> RMSE {thr:.4f}, on the {WINDOW} window")
    print(f"{written} of {len(cands)} candidates carry an interval "
          f"({len(cands) - written} could not be fitted or exported)\n")
    for k in ("inside", "outside", "straddles"):
        print(f"  {k:<10} {counts[k]:>4}")
    decided = counts["inside"] + counts["outside"]
    if written:
        print(f"\nset membership is decided for {decided} of {written} "
              f"({decided / written:.1%})")
    print(f"\nwrote in_rashomon_set for {written} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
