"""Check that the two implementations of Algorithm 2 still agree.

Steps 7 to 9 of the selection algorithm -- normalise, aggregate within a
category, aggregate across categories -- exist twice: as ``taxonomy.score()``
in Python, and as ``scoreAll()`` in ``dashboard/src/js/20-ranking.js``. The
paper publishes one algorithm; the figures come from the Python and the
dashboard from the JavaScript. Nothing but this script stops them drifting.

The JavaScript is executed rather than reimplemented. ``dashboard/tools/rank.js``
loads the shipping modules under Node with a bare ``window`` stand-in, so what
is compared is the code that actually runs in the page -- a reimplementation
would only prove it agrees with itself.

    python scripts/12_ranking_parity.py            # check
    python scripts/12_ranking_parity.py --verbose  # per-case detail

Exit status is 0 when every case agrees and 1 otherwise, so this can gate a
build. Differences that are deliberate rather than accidental are described in
KNOWN_DIFFERENCES and reported, not asserted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rashomon import taxonomy as tx  # noqa: E402

DEFAULT_DATA = ROOT / "dashboard" / "data" / "bench.json"
SHIM = ROOT / "dashboard" / "tools" / "rank.js"

#: Absolute tolerance. This is the same arithmetic in two languages, both in
#: IEEE 754 doubles, so anything past rounding noise is a real divergence.
ATOL = 1e-12

#: Weight vectors to exercise. Equal weights alone would barely test the
#: aggregation; the zeroed and lopsided cases are where it bites.
WEIGHT_CASES = [
    ("equal", {"accuracy": 1, "maintainability": 1, "interpretability": 1}, {}),
    ("accuracy-heavy", {"accuracy": 5, "maintainability": 1, "interpretability": 1}, {}),
    ("maintain-heavy", {"accuracy": 1, "maintainability": 5, "interpretability": 1}, {}),
    ("interp-only", {"accuracy": 0, "maintainability": 0, "interpretability": 1}, {}),
    ("accuracy-zeroed", {"accuracy": 0, "maintainability": 3, "interpretability": 1}, {}),
    ("metric-weighted", {"accuracy": 2, "maintainability": 1, "interpretability": 1},
     {"tail_skill": 4, "level_skill": 0.5, "dependency_surface": 3}),
]

MODES = [(use, out)
         for use in ("simulation", "forecast")
         for out in ("deterministic", "probabilistic")]

KNOWN_DIFFERENCES = """\
Known, unreconciled differences. None fire on the current data. Each is a
behavioural choice rather than a defect on one side, so they are reported
here instead of being quietly aligned:

  1. Degenerate range (hi is approximately lo) for a relative metric.
     Python uses np.isclose (rtol 1e-5); the JavaScript uses an absolute
     abs(hi - lo) < 1e-12. Python calls a wider band degenerate, and then
     returns 1.0 for the whole column.

  2. A relative metric with no finite value anywhere in the basis.
     Python returns NaN, dropping the metric and renormalising the rest of
     its category; the JavaScript returns 1.0 (best) for the whole column.
     The JavaScript contradicts its own comment here and Python has the more
     defensible reading, but changing it alters what the page shows, so it
     is a decision to take on purpose.

RECONCILED, and listed here only so the list does not look shorter than its
history:

  3. A metric named in the taxonomy but missing from the candidate columns.
     Both sides now drop it and renormalise the remaining weights in that
     category. They did not always: the JavaScript scored it 0.5 and left
     its weight in place.

This block went stale in both of its surviving entries at once, because the
0.5-for-unmeasured defect was fixed on BOTH sides and nothing sent anyone
back to the prose describing it. Item 2 still named Python's old 0.5; item 3
described a divergence that no longer exists. A list of known differences
that is not re-read is worse than no list, because it is believed."""


def js_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Run the shipping JavaScript. Returns rows in the order it ranked them."""
    job = json.dumps({"data": data, "use": use, "out": out,
                      "axis": axis, "metric": metric})
    proc = subprocess.run([node_exe(), str(SHIM)], input=job,
                          capture_output=True, text=True, encoding="utf8")
    if proc.returncode != 0:
        raise SystemExit("node shim failed (%d): %s"
                         % (proc.returncode, proc.stderr.strip()))
    return json.loads(proc.stdout)["rows"]


def node_exe() -> str:
    return "node"


def py_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["uses"][use]["candidates"])
    df["_i"] = range(len(df))
    prefs = tx.Preferences(model_use=tx.ModelUse(use),
                           output_type=tx.OutputType(out),
                           axis_weights=dict(axis),
                           metric_weights=dict(metric))
    return tx.score(df, prefs)


def compare(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Every way the two can disagree: eligibility, scores, and order."""
    rows = js_rank(data, use, out, axis, metric)
    js = {i: (ov, a, m, it) for i, ov, a, m, it in rows}
    js_order = [i for i, ov, *_ in rows if ov is not None]

    ranked = py_rank(data, use, out, axis, metric)
    faults: list[str] = []

    for _, row in ranked.iterrows():
        i = int(row["_i"])
        j_overall, j_acc, j_mnt, j_int = js[i]
        p_overall = row["overall_score"]

        if pd.isna(p_overall) != (j_overall is None):
            faults.append("cand %d: eligibility differs (python %r, js %r)"
                          % (i, p_overall, j_overall))
        elif not pd.isna(p_overall) and not np.isclose(p_overall, j_overall,
                                                       atol=ATOL, rtol=0):
            faults.append("cand %d overall: python %.17g vs js %.17g"
                          % (i, p_overall, j_overall))

        for ax, j_val in (("accuracy", j_acc),
                          ("maintainability", j_mnt),
                          ("interpretability", j_int)):
            p_val = row.get("%s_score" % ax)
            if pd.isna(p_val) and j_val is None:
                continue
            if (pd.isna(p_val) or j_val is None
                    or not np.isclose(p_val, j_val, atol=ATOL, rtol=0)):
                faults.append("cand %d %s: python %r vs js %r" % (i, ax, p_val, j_val))

    # Order, including how exact ties are broken -- the reason taxonomy.score()
    # sorts with kind="stable" rather than the pandas default.
    py_order = [int(v) for v in ranked.loc[ranked.eligible, "_i"].tolist()]
    if py_order != js_order:
        k = next((k for k, (a, b) in enumerate(zip(py_order, js_order)) if a != b),
                 min(len(py_order), len(js_order)))
        faults.append("ranking diverges at position %d (python cand %s, js cand %s)"
                      % (k,
                         py_order[k] if k < len(py_order) else "-",
                         js_order[k] if k < len(js_order) else "-"))
    return faults


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verbose", action="store_true",
                    help="print each weight case as it is checked")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    args = ap.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise SystemExit("no candidate data at %s -- run "
                         "scripts/11_export_dashboard_data.py first" % path)
    if not SHIM.exists():
        raise SystemExit("no node shim at %s" % SHIM)

    data = json.loads(path.read_text(encoding="utf8"))
    n_cand = sum(len(u["candidates"]) for u in data["uses"].values())

    print("ranking parity: taxonomy.score() vs dashboard/src/js/20-ranking.js")
    print("data: %s  (%d candidates, %d uses, generated %s)\n"
          % (path.name, n_cand, len(data["uses"]), data.get("generated", "?")))

    failures = []
    checked = 0
    for use, out in MODES:
        print("  %s / %s" % (use, out))
        for label, axis, metric in WEIGHT_CASES:
            faults = compare(data, use, out, axis, metric)
            checked += 1
            if faults:
                failures.append((use, out, label, faults))
            if args.verbose:
                print("    %-17s %s" % (label,
                                        "ok" if not faults
                                        else "%d fault(s)" % len(faults)))
        if not args.verbose:
            print("    %d weight cases" % len(WEIGHT_CASES))

    print()
    if failures:
        print("FAIL: %d of %d cases diverge\n" % (len(failures), checked))
        for use, out, label, faults in failures:
            print("  %s / %s / %s -- %d fault(s)" % (use, out, label, len(faults)))
            for f in faults[:6]:
                print("      %s" % f)
            if len(faults) > 6:
                print("      ... and %d more" % (len(faults) - 6))
        print()
        print(KNOWN_DIFFERENCES)
        return 1

    print("PASS: %d cases agree to atol=%g -- every overall score, every axis"
          % (checked, ATOL))
    print("      score, and the whole ranking order including tie-breaks.")
    print()
    print(KNOWN_DIFFERENCES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
