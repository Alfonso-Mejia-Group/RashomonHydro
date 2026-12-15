"""Reference baseline for the appliances example.

Hour-of-year climatology is the framework's default and would be absurd here:
the record is four and a half months long, so there is no annual cycle to
average over and most hours of the year are never observed at all.

What a house's appliance use actually resembles is the same hour of the same
weekday -- people run dishwashers on schedules. The baseline below is the
TRAINING MEAN of that (weekday, hour) cell, not the single observation one
week earlier: averaging the cell keeps the schedule and drops one week's
noise. That is the baseline a model has to beat to be worth anything, and
choosing it honestly is the difference between a skill score and a
compliment.

The building example uses the identical algorithm, under the matching name
`weekday_hour_mean`. It was called `same_hour_last_week` there, which
described the lookback neither example performs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weekday_hour_profile(train: pd.DataFrame, target: str,
                         date_col: str = "timestamp"):
    """Mean target by (weekday, hour), learned on the training partition.

    Deliberately NOT by (weekday, hour, minute): at ten-minute resolution
    that is six times as many cells for the same data, and a reference fitted
    that finely starts chasing the noise it is supposed to be a floor for.
    """
    hist = train[[date_col, target]].dropna()
    if hist.empty:
        raise ValueError("no training rows with an observed target")
    ts = pd.DatetimeIndex(hist[date_col])
    key = ts.dayofweek * 24 + ts.hour
    by_key = hist.groupby(key)[target].mean()
    overall = float(hist[target].mean())

    def reference(frame: pd.DataFrame) -> np.ndarray:
        t = pd.DatetimeIndex(frame[date_col])
        k = pd.Series(t.dayofweek * 24 + t.hour, index=frame.index)
        # Falls back to the overall mean for any cell the training window
        # never saw. Degrading the reference is right; dropping the rows
        # would quietly shrink the evaluation set.
        return k.map(by_key).fillna(overall).to_numpy(dtype=float)

    return reference


weekday_hour_profile.kind = "reference"
