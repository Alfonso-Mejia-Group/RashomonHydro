"""Moving-average feature construction and the train/test partitioning.

Two behaviours from the R are preserved deliberately because they change results:

1. ``align`` defaults to ``"center"``, matching the original.  A centred 168-hour
   window consumes ~84 hours of FUTURE data at every timestamp.  That is
   defensible for a hindcast/reconstruction smoother but is leakage for a
   forecast model, and the original forecast code used ``align="right"`` --
   a train/serve mismatch.  Pass ``align="right"`` for causal features.

2. The ``full`` frame computes its moving averages over the WHOLE series, while
   ``train`` and ``test`` compute theirs within their own block.  So
   ``full != concat(train, test)`` near the split boundary.  The original
   reports metrics on all three, so this asymmetry is reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config as cfg
from rashomon.rcompat import r_round, roll_mean, roll_mean_time


@dataclass
class Partition:
    """The train / test / full triple the R code passes around as a list."""
    train: pd.DataFrame
    test: pd.DataFrame
    full: pd.DataFrame

    @property
    def y_train(self) -> pd.Series:
        return self.train[cfg.TARGET]

    @property
    def y_test(self) -> pd.Series:
        return self.test[cfg.TARGET]

    @property
    def y_full(self) -> pd.Series:
        return self.full[cfg.TARGET]

    def select(self, columns: list[str]) -> "Partition":
        """Subset all three frames to the same columns."""
        return Partition(
            train=self.train[columns].copy(),
            test=self.test[columns].copy(),
            full=self.full[columns].copy(),
        )

    def drop(self, columns: list[str]) -> "Partition":
        present = [c for c in columns if c in self.train.columns]
        return Partition(
            train=self.train.drop(columns=present),
            test=self.test.drop(columns=present),
            full=self.full.drop(columns=present),
        )


def train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The original 30/70 chronological split.

    R::
        no_row_train <- round(0.3 * no_row)
        train <- df[1:no_row_train, ]
        test  <- df[no_row_train:no_row, ]

    Two properties worth naming because they are easy to mistake for bugs in a
    port, and one that IS a bug:

    * The FIRST 30% is training and the LAST 70% is testing -- the comment in
      the R says "70/30 split for test/train", meaning 70% test.
    * ``test`` starts at ``no_row_train``, not ``no_row_train + 1``, so the last
      training row is also the first test row.  One row of overlap, reproduced
      here for parity.
    """
    n = len(df)
    n_train = r_round(0.3 * n)
    train = df.iloc[:n_train].copy()
    test = df.iloc[n_train - 1:].copy()      # 1-row overlap, as in R
    return train.reset_index(drop=True), test.reset_index(drop=True)


def add_ma_features(
    df: pd.DataFrame,
    ma: int,
    align: str = "center",
    source_cols: list[str] | None = None,
) -> Partition:
    """Port of ``Add_ma_features``.

    Splits first, then computes moving averages independently within ``train``
    and ``test`` (so no window straddles the split), and separately over the
    whole series for ``full``.  Rows left NA by the window edges are dropped.
    """
    source_cols = source_cols if source_cols is not None else cfg.MA_SOURCE_COLS
    train, test = train_test_split(df)
    full = df.copy()

    frames = []
    for frame in (train, test, full):
        out = frame.copy()
        for col in source_cols:
            if col in out.columns:
                out[f"{col}_ma"] = roll_mean(out[col], ma, align=align).to_numpy()
        frames.append(out.dropna().reset_index(drop=True))

    return Partition(train=frames[0], test=frames[1], full=frames[2])


#: Category membership for each named feature set, as the R positional slices
#: of ``final_temp_res_met`` define them.
FEATURE_SET_CATEGORIES = {
    "final_temp": ("depth",),
    "final_res": ("reservoir",),
    "final_met": ("met",),
    "final_temp_res": ("reservoir", "depth"),
    "final_temp_met": ("met", "depth"),
    "final_res_met": ("reservoir", "met"),
    "final_temp_res_met": ("reservoir", "met", "depth"),
}


def build_feature_sets(
    merged: pd.DataFrame,
    ma: int,
    align: str = "center",
) -> dict[str, Partition]:
    """The feature sets of Table 1, each built the way the R builds them.

    **Each subset is split and moving-averaged independently.**  That matters:
    ``Add_ma_features`` only adds a ``*_ma`` column when its source column is
    present, and only then does ``na.omit`` trim the window edges.  So
    ``final_temp`` -- which contains none of TA/TD/RW/WHLA1_LS -- keeps every
    row, while the sets carrying meteorology lose ``ma`` rows per block.  The
    feature sets therefore have different row counts, and building them all from
    one pre-trimmed frame silently changes the metrics.

    ``manual_selection`` is the exception: the R derives it by dropping columns
    from the already-built ``final_temp_res_met``, so it inherits that set's
    rows.

    ``MLR_best`` is added separately by the feature search, since it depends on
    the stepwise result.
    """
    groups = {
        "reservoir": cfg.RESERVOIR_COLS,
        "met": cfg.MET_COLS,
        "depth": cfg.DEPTH_TEMP_COLS,
    }

    sets: dict[str, Partition] = {}
    for name, categories in FEATURE_SET_CATEGORIES.items():
        cols = ["date"]
        for category in categories:
            cols += [c for c in groups[category] if c in merged.columns]
        cols.append(cfg.TARGET)
        sets[name] = add_ma_features(merged[cols], ma, align=align)

    sets["manual_selection"] = sets["final_temp_res_met"].drop(cfg.MANUAL_SELECTION_DROP)
    return sets


def add_ma_columns(
    df: pd.DataFrame,
    ma: int,
    align: str = "center",
    source_cols: list[str] | None = None,
    basis: str = "time",
    min_frac: float = 0.5,
) -> pd.DataFrame:
    """Add moving-average columns to a contiguous frame, without splitting.

    Used by the Rashomon sweep, which splits by DATE rather than by the original
    30/70 row rule.  The averages are taken over predictors only -- never the
    target -- so computing them on the whole record before splitting is not
    target leakage.  With ``align="right"`` the transform is fully causal;
    with ``align="center"`` it looks ahead in the PREDICTORS, which is legitimate
    for assimilation over a completed record but is exactly the train/serve skew
    that makes it unsuitable for forecasting.

    ``basis="time"`` (the default) averages over a fixed DURATION, so a window
    never reaches across a gap in the record. ``basis="rows"`` restores the
    zoo/caret behaviour of counting array positions, which is what the R-parity
    path (:func:`add_ma_features`) uses and which is only correct on a gap-free
    series. ``min_frac`` is the share of a full window that must actually be
    observed before a value is reported.
    """
    source_cols = source_cols if source_cols is not None else cfg.MA_SOURCE_COLS
    out = df.copy()
    use_time = basis == "time" and "date" in out.columns
    for col in source_cols:
        if col not in out.columns:
            continue
        if use_time:
            out[f"{col}_ma"] = roll_mean_time(
                out[col], out["date"], ma, align=align, min_frac=min_frac
            ).to_numpy()
        else:
            out[f"{col}_ma"] = roll_mean(out[col], ma, align=align).to_numpy()
    return out


def feature_set_columns(frame: pd.DataFrame, name: str) -> list[str]:
    """Predictor columns for a named feature set present in ``frame``."""
    groups = {
        "reservoir": cfg.RESERVOIR_COLS,
        "met": cfg.MET_COLS,
        "depth": cfg.DEPTH_TEMP_COLS,
    }
    if name == "manual_selection":
        categories = ("reservoir", "met", "depth")
        drop = set(cfg.MANUAL_SELECTION_DROP)
    else:
        categories = FEATURE_SET_CATEGORIES[name]
        drop = set()

    cols = []
    for category in categories:
        cols += [c for c in groups[category] if c in frame.columns and c not in drop]
    # Moving-average columns follow whichever source category is present.
    for col in cfg.MA_FEATURE_COLS:
        if col not in frame.columns or col in drop:
            continue
        source = col[: -len("_ma")]
        for category in categories:
            if source in groups[category]:
                cols.append(col)
                break
    return cols
