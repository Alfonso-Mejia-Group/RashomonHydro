"""A second worked example: hourly electricity demand for one building.

Why a second example exists
---------------------------
The framework CLAIMS to be general. A manifest schema, three protocols and a
plugin registry are claims, not evidence, and a reader has no reason to accept
them from a repository that only ever runs on one reservoir. This example is
the evidence: a different domain, different units, different axis NAMES,
different reference baseline, and a metric that is not a builtin -- driven by
the same runner, the same scoring code and the same ranking as Guntersville.

Why it is synthetic, and what that costs
----------------------------------------
Deliberately, for three reasons:

  it ships        A worked example a reader cannot run is a screenshot. Real
                  building metering is rarely redistributable, and this
                  project has an unresolved question of exactly that kind
                  hanging over its own primary data. An example that cannot
                  be published is not an example.
  it is fast      Two years of hourly data generate in under a second, so the
                  whole demonstration runs while someone is still reading the
                  README.
  the answer is   This is the part a real dataset cannot offer. The generating
  known           process is written below in full, so there IS a correct
                  answer about which inputs matter, and the framework can be
                  checked against it rather than merely admired.

What it costs is equally plain, and stating it is cheaper than being caught
by it: synthetic data shows the machinery runs and the selection logic
behaves, and it does NOT show that the approach survives contact with a
messy real record. Guntersville is what shows that. The two examples are
making different arguments and neither covers for the other. A third
example on a real, public, non-reservoir dataset would strengthen the paper
further, and is the obvious next thing to add.

The trap this example is built around
-------------------------------------
Anyone can show a framework picking the most accurate model. The point of
goal-directed selection is that the most accurate model is sometimes the
wrong one, so this example contains a case where that is true, by
construction.

`badge_count` is a door-badge reader. For the first eighteen months it tracks
occupancy closely, which is most of the non-weather signal in the load, so a
model given it is genuinely more accurate on any split drawn from that
period. Then the building moves to phone-based entry and the badge count
collapses to a fraction of its former level while the actual occupancy is
unchanged.

A model leaning on `badge_count` is therefore accurate and a liability to
operate: it depends on a sensor whose meaning changed once and can change
again, and it degrades without any alarm firing.

What the run actually produces, averaged over families, rather than what
would be convenient to claim:

    feature set         level_skill  peak_skill   drift  sensors  overall
    with_badge                0.318       0.592   0.379        5    0.440
    weather_schedule          0.315       0.581   0.512        4    0.493
    weather_only              0.127       0.153   0.900        3    0.498

`with_badge` edges `weather_schedule` on both accuracy metrics and loses a
third of its drift score. The accuracy margin is SMALL -- 0.318 against
0.315 -- and overstating it would be easy and wrong; the honest reading is
that the two are even on error while one of them is markedly worse to run.

The more striking row is the last. `weather_only` is far the worst on
accuracy and wins overall, because three sensors and a drift score of 0.9
outweigh an accuracy gap under these weights. Whether that is the RIGHT
answer depends entirely on what the building operator is optimising, which
is the argument the whole framework exists to make: the weights are an input,
not a detail, and a single-number leaderboard hides the question.

The two `aux_*` channels are pure noise wearing plausible names. They exist
so that `dependency_surface` has something real to penalise: a feature set
can be larger without being better, and the framework should notice.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

#: Fixed. The example is a demonstration and a test, and both are worthless if
#: the numbers move between runs.
SEED = 20240115

START = "2022-01-01"
END = "2023-12-31 23:00"
TZ = "America/New_York"

#: When the badge system is replaced. PART-WAY THROUGH the held-out window,
#: which is the only placement that produces the situation this example is
#: built to show.
#:
#: Before the test window, and a fit would learn the new regime -- nothing to
#: see. At the test window's start, and the sensor is simply wrong for the
#: whole evaluation, so it loses on ACCURACY and the example degenerates into
#: "a broken sensor makes predictions worse", which needs no framework to
#: notice. Part-way through, the model is accurate until it abruptly is not:
#: error over the window stays respectable while `drift_robustness` -- last
#: month's skill against the first month's -- collapses. That is a model you
#: would pick on accuracy and regret operating, which is the entire argument
#: for scoring maintainability separately.
BADGE_BREAK = pd.Timestamp("2023-10-01", tz=TZ)


class BuildingSource:
    """Hourly demand for a mid-size commercial building, generated.

    Satisfies the DataSource protocol: `load`, `feature_groups`, `describe`.
    Nothing here imports the framework -- an adapter is supposed to be
    writable by someone who has read the protocol and nothing else, and this
    one is the check on that claim.
    """

    def __init__(self, seed: int = SEED, start: str = START, end: str = END):
        self.seed = int(seed)
        self.start = start
        self.end = end

    # -- the generating process ------------------------------------------- #
    #
    # Written out rather than tuned until the plots looked nice. Every
    # coefficient below is a stated assumption, which is what makes the
    # "correct answer" checkable.

    def load(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        idx = pd.date_range(self.start, self.end, freq="h", tz=TZ)
        n = len(idx)

        doy = idx.dayofyear.to_numpy()
        hour = idx.hour.to_numpy()
        dow = idx.dayofweek.to_numpy()

        # Weather. A seasonal swing with a diurnal cycle on top, plus
        # correlated noise so it is not trivially smooth.
        seasonal = 12.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        diurnal = 4.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
        walk = np.cumsum(rng.normal(0, 0.35, n))
        walk -= np.linspace(0, walk[-1], n)          # no net drift
        oat = 14.0 + seasonal + diurnal + walk

        rh = np.clip(68 - 1.4 * (oat - 14) + rng.normal(0, 7, n), 15, 100)
        solar_shape = np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0, None)
        ghi = 900 * solar_shape * (0.55 + 0.45 * np.clip(
            np.sin(2 * np.pi * (doy - 80) / 365.25) + 0.6, 0, 1.6) / 1.6)
        ghi = np.clip(ghi * rng.uniform(0.35, 1.0, n), 0, None)

        # Occupancy. Weekdays only, ramping in and out.
        base_occ = np.clip((hour - 6.5) / 2.0, 0, 1) * np.clip((19.5 - hour) / 2.0, 0, 1)
        occupied = np.where(dow < 5, base_occ, 0.04)
        occupied = np.clip(occupied + rng.normal(0, 0.03, n), 0, 1.1)

        # Load, in kW. Piecewise-linear in temperature either side of a
        # deadband, with a cooling penalty that scales with occupancy because
        # ventilation load follows people.
        cooling = np.clip(oat - 18.0, 0, None) * 3.1 * (1.0 + 0.55 * occupied)
        heating = np.clip(13.0 - oat, 0, None) * 2.4
        people = 42.0 * occupied
        kw = 58.0 + cooling + heating + people + rng.normal(0, 2.6, n)

        # The badge reader. Tracks occupancy, then the entry system changes
        # and the scale collapses while occupancy itself does not.
        badge = occupied * 180.0 + rng.normal(0, 9, n)
        post = idx >= BADGE_BREAK
        badge[post] = occupied[post] * 38.0 + rng.normal(0, 5, post.sum())
        badge = np.clip(badge, 0, None)

        frame = pd.DataFrame({
            "timestamp": idx,
            "kw": kw,
            "oat": oat,
            "rh": rh,
            "ghi": ghi,
            "occupied": occupied,
            "badge_count": badge,
            # Plausible names, no signal. Present so that a bigger feature set
            # has a cost the framework can see.
            "aux_vibration": rng.normal(0, 1, n),
            "aux_lot_humidity": np.clip(rng.normal(55, 12, n), 0, 100),
        })

        # A short outage, because every real record has one and an adapter
        # that never emits a gap is not exercising the framework's handling.
        gap = (frame.timestamp >= pd.Timestamp("2022-11-04", tz=TZ)) & \
              (frame.timestamp < pd.Timestamp("2022-11-07", tz=TZ))
        frame.loc[gap, "kw"] = np.nan
        return frame

    # -- the hypothesis space ---------------------------------------------- #

    def feature_groups(self) -> dict[str, list[str]]:
        """Declared a priori, before any of this data was looked at.

        The four sets are chosen to separate on DIFFERENT axes rather than to
        be four shades of the same idea:

          weather_only      the cheapest thing that could work
          weather_schedule  adds the one non-weather driver that is real
          with_badge        adds the sensor that is more accurate and worse
          all               adds two channels that are pure cost
        """
        return {
            "weather_only": ["oat", "rh", "ghi"],
            "weather_schedule": ["oat", "rh", "ghi", "occupied"],
            "with_badge": ["oat", "rh", "ghi", "occupied", "badge_count"],
            "all": ["oat", "rh", "ghi", "occupied", "badge_count",
                    "aux_vibration", "aux_lot_humidity"],
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": "synthetic commercial building",
            "synthetic": True,
            "seed": self.seed,
            "generator": f"{__name__}:BuildingSource",
            "licence": "CC0 -- generated, no third-party rights",
            "span": f"{self.start} to {self.end} ({TZ})",
            "ground_truth": {
                "drivers": ["oat (piecewise, deadband 13-18C)",
                            "occupied (42 kW at full)",
                            "cooling scales with occupancy"],
                "decoys": ["aux_vibration", "aux_lot_humidity"],
                "regime_change": {
                    "column": "badge_count",
                    "at": str(BADGE_BREAK.date()),
                    "what": "entry system replaced; scale drops ~4.7x while "
                            "occupancy is unchanged",
                },
            },
        }
