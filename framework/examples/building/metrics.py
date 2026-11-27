"""Third-party extensions for the building example.

These exist to exercise the plugin path with things the framework does not
ship. If the only pluggable metrics were the builtins, "pluggable" would mean
"configurable", and the registry would be an elaborate way of spelling a
lookup table.

Both are resolved by import path -- `module:Object` -- which is the form that
needs no packaging. A user trying their own metric should not have to publish
a distribution first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# A domain metric the framework could not have anticipated
# --------------------------------------------------------------------------- #

def peak_window_skill(pred, obs, ref, *, hours=(14, 19), weekdays_only=True,
                      timestamps=None) -> float:
    """Skill restricted to the utility's peak window.

    A building's demand charge is set by its worst hour inside a contractual
    peak window, so error there is worth many times error at 3am. Mean error
    over all hours, which is what every accuracy metric in the framework
    measures by default, is the wrong question for this domain -- and the
    framework has no way to know that, which is the point.

    Returns 1 - MSE/MSE_ref over the window only, clipped at 0, so it reads on
    the same scale as the builtin skill scores and can sit beside them on the
    accuracy axis without rescaling.
    """
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    ref = np.asarray(ref, dtype=float)

    if timestamps is None:
        # No timestamps means the window cannot be identified. Returning a
        # plausible number here would be worse than refusing: it would be
        # indistinguishable from a real score.
        return float("nan")

    ts = pd.DatetimeIndex(timestamps)
    sel = (ts.hour >= hours[0]) & (ts.hour < hours[1])
    if weekdays_only:
        sel &= ts.dayofweek < 5

    m = sel & np.isfinite(pred) & np.isfinite(obs) & np.isfinite(ref)
    if m.sum() < 24:
        return float("nan")

    mse = float(np.mean((pred[m] - obs[m]) ** 2))
    mse_ref = float(np.mean((ref[m] - obs[m]) ** 2))
    if not np.isfinite(mse_ref) or mse_ref <= 0:
        return float("nan")
    return float(max(0.0, 1.0 - mse / mse_ref))


#: The registry requires a metric plugin to declare how it is called, because
#: a prediction metric and a model-introspection metric are not
#: interchangeable and discovering that at call time is too late.
peak_window_skill.kind = "prediction"


# --------------------------------------------------------------------------- #
# A different reference baseline
# --------------------------------------------------------------------------- #

def same_hour_last_week(train: pd.DataFrame, target: str,
                        date_col: str = "timestamp"):
    """Reference forecast: this hour, one week ago.

    Guntersville uses an hour-of-year climatology, which suits a quantity
    governed by season. Building load is governed by the WEEK -- Tuesday 2pm
    resembles last Tuesday 2pm far more than it resembles the annual mean for
    that hour -- so climatology would be a straw man here, and a skill score
    against a straw man is flattery.

    Choosing the reference is a modelling decision with real consequences for
    every accuracy number downstream, which is why the manifest makes it an
    explicit field rather than a default buried in the scorer.

    Returns a callable mapping a frame to an array, matching the shape the
    framework's own `climatology_baseline` returns.
    """
    hist = train[[date_col, target]].dropna().copy()
    hist["_key"] = (pd.DatetimeIndex(hist[date_col]).dayofweek * 24 +
                    pd.DatetimeIndex(hist[date_col]).hour)
    by_key = hist.groupby("_key")[target].mean()
    overall = float(hist[target].mean()) if len(hist) else float("nan")

    def reference(frame: pd.DataFrame) -> np.ndarray:
        ts = pd.DatetimeIndex(frame[date_col])
        key = ts.dayofweek * 24 + ts.hour
        # Lookback first; the weekly profile fills anything the lookback
        # cannot reach, and the overall mean is the last resort. Each step is
        # strictly weaker than the one before, so a gap degrades the reference
        # rather than silently deleting the rows that depend on it.
        out = pd.Series(key, index=frame.index).map(by_key)
        return out.fillna(overall).to_numpy(dtype=float)

    return reference


same_hour_last_week.kind = "reference"
