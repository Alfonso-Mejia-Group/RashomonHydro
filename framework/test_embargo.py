"""Does the embargo actually stop the leak? Measured, not argued.

    python framework/test_embargo.py

The method is the one the reservoir pipeline used to size the embargo in the
first place, reproduced here against the generic implementation: put a
STEP-FUNCTION marker through the transform -- zero before the boundary, one
after -- and count how many pre-boundary rows come out non-zero. A
pre-boundary row whose moving average is above zero has, demonstrably, seen
across the boundary. There is no interpretation involved.

This file exists because "the embargo is applied" is the kind of claim that
is easy to write, easy to believe, and expensive to be wrong about: a leak
inflates every accuracy number in the project at once, and leaves no trace
in any result that would look odd.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
# src/ as well as the root: the package lives under src/ and this
# script is repository tooling, meant to run in a checkout whether or
# not anyone has installed anything.
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from rashomon import transforms as tf    # noqa: E402

TZ = "UTC"
BOUNDARY = pd.Timestamp("2023-07-01", tz=TZ)


def marker_frame(step_minutes: int = 60, days: int = 60) -> pd.DataFrame:
    """A clean series carrying a step function at the boundary."""
    idx = pd.date_range(BOUNDARY - pd.Timedelta(days=days),
                        BOUNDARY + pd.Timedelta(days=days),
                        freq=f"{step_minutes}min", tz=TZ)
    return pd.DataFrame({
        "date": idx,
        "marker": (idx >= BOUNDARY).astype(float),
        "target": np.linspace(0, 1, len(idx)),
    })


def contaminated_hours(frame: pd.DataFrame, col: str) -> float:
    """Span of pre-boundary rows whose transformed value is non-zero."""
    pre = frame[frame.date < BOUNDARY]
    hit = pre[pre[col].fillna(0) > 1e-12]
    if hit.empty:
        return 0.0
    return float((BOUNDARY - hit.date.min()).total_seconds() / 3600.0)


def main() -> int:
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok = ok and cond
        print(f"  {'PASS' if cond else 'FAIL'}  {label}" +
              (f"   {detail}" if detail else ""))

    print("Step-function marker through the moving average")
    print("  a pre-boundary row with a non-zero average has seen across it\n")

    frame = marker_frame()
    for ma in (72, 336):
        # -- centred: reaches forward, and must be embargoed ---------------- #
        out, added = tf.add_moving_averages(frame, "date", ["marker"], ma,
                                            "center", target="target")
        span = contaminated_hours(out, added[0])
        expected = ma / 2
        check(f"centre ma={ma}: leak reaches back {span:.0f} h",
              abs(span - expected) <= 1.0, f"expected ~{expected:.0f} h")

        emb = tf.embargo_hours([ma], ["center"], 0)
        check(f"centre ma={ma}: embargo_hours reports {emb:.0f} h",
              abs(emb - expected) <= 1e-9, f"expected {expected:.0f} h")

        kept = tf.apply_embargo(out, "date", BOUNDARY, emb)
        after = contaminated_hours(kept, added[0])
        check(f"centre ma={ma}: nothing leaks after the embargo",
              after == 0.0, f"{after:.0f} h remain")

        # -- right-aligned: causal, nothing to embargo ---------------------- #
        out_r, added_r = tf.add_moving_averages(frame, "date", ["marker"], ma,
                                                "right", target="target")
        span_r = contaminated_hours(out_r, added_r[0])
        check(f"right  ma={ma}: causal, no leak at all",
              span_r == 0.0, f"{span_r:.0f} h")

    print("\nInterpolation gap is added whatever the alignment")
    e = tf.embargo_hours([72], ["right"], 12)
    check("right ma=72, gap 12 -> 12 h", abs(e - 12) < 1e-9, f"got {e}")
    e = tf.embargo_hours([72, 336], ["right", "center"], 12)
    check("worst case over all pairs -> 168 + 12 = 180 h",
          abs(e - 180) < 1e-9, f"got {e}")

    print("\nWindows are a DURATION, so a 10-minute record behaves the same")
    f10 = marker_frame(step_minutes=10, days=30)
    out, added = tf.add_moving_averages(f10, "date", ["marker"], 24, "center",
                                        target="target")
    span = contaminated_hours(out, added[0])
    check("10-min data, ma=24 h centred -> ~12 h leak",
          abs(span - 12) <= 1.0, f"got {span:.1f} h")

    print("\nThe target is never averaged")
    out, added = tf.add_moving_averages(frame, "date", ["marker", "target"],
                                        72, "right", target="target")
    check("target excluded even when named",
          not any("target" in a for a in added), f"added {added}")

    print()
    print("PASS -- the embargo is sized by measurement and removes the leak"
          if ok else "FAIL -- see above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
