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

def weekday_hour_mean(train: pd.DataFrame, target: str,
                      date_col: str = "timestamp"):
    """Reference forecast: the training mean for this (weekday, hour) cell.

    Guntersville uses an hour-of-year climatology, which suits a quantity
    governed by season. Building load is governed by the WEEK -- Tuesday 2pm
    resembles other Tuesday 2pms far more than it resembles the annual mean
    for that hour -- so climatology would be a straw man here, and a skill
    score against a straw man is flattery.

    THIS WAS CALLED `same_hour_last_week`, AND IT NEVER WAS.

    There is no lookback in the code below and there never has been: it keys
    on `dayofweek * 24 + hour` and averages EVERY training row in that cell.
    "Last week" and "the mean of all past weeks" are different baselines --
    the first tracks a trend and carries one week's noise, the second is
    smoother and lags a trend -- so the name named a reference the example
    does not use, in the one place the manifest makes explicit precisely
    because the choice matters.

    It is, line for line, the same algorithm as the appliances example's
    `weekday_hour_profile`. Two examples were presented as making different
    reference choices while making the same one. The name now says which.

    Choosing the reference is a modelling decision with real consequences for
    every accuracy number downstream, which is why the manifest makes it an
    explicit field rather than a default buried in the scorer -- and why a
    misleading name here is a defect rather than a cosmetic one.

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
        # The weekly profile, then the overall mean for any cell the
        # training window never saw. Degrading the reference is right;
        # dropping the rows would quietly shrink the evaluation set.
        #
        # This comment described a THREE-step fallback beginning with a
        # lookback. There are two steps and no lookback.
        out = pd.Series(key, index=frame.index).map(by_key)
        return out.fillna(overall).to_numpy(dtype=float)

    return reference


weekday_hour_mean.kind = "reference"
