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

The building publishes an occupancy SCHEDULE -- a calendar, free, the same
every week -- and the load follows the headcount that actually turns up,
which departs from the schedule day by day. Only `badge_count`, a door-badge
reader, measures that departure, so a model given it is genuinely more
accurate: 9.16 -> 7.64 kW RMSE on the ranked window for the same learner.

Then the building moves to phone-based entry, the badge count collapses to a
fifth of its former level while the headcount is unchanged, and a model
leaning on it degrades with no alarm firing. It is accurate and a liability
to operate, which is the pair this example exists to put in front of a
reader.

What the run actually produces -- `python -m rashomon.cli
framework/examples/building/building.yaml`, 132 candidates, means over the
eleven families and three transformation variants of each feature set:

                     RANKED ON (select window)                  REPORTED
    feature set     level  peak  drift  columns  overall |  level  drift
    weather_only    0.066 0.105  0.291      5.0    0.423 |  0.125  0.969
    weather_sched   0.478 0.382  0.846      6.7    0.511 |  0.380  0.721
    with_badge      0.440 0.328  0.144      8.3    0.431 |  0.100  1.000
    all             0.425 0.326  0.145     11.7    0.398 |  0.101  1.000

Read the drift column twice. On the window the ranking reads it is 0.846 for
the honest feature set and 0.144 for the badge: the maintainability axis
sees the regime change, prices it, and hands `weather_schedule` the
feature-set comparison on the strength of it. On the held-out window the
same number is 1.000 for the badge sets -- the sensor is uniformly broken
there, so nothing decays further and the metric reports perfect stability.
A drift score measured where the break already happened says there is no
problem. That is why the break has to sit inside the ranked window, and why
it sat in the held-out one until an outside review measured what that cost
(finding C4; see BADGE_BREAK).

The accuracy columns pay the warning off. `with_badge` is close behind on
the ranked window and collapses on the held-out one, 0.440 -> 0.100, while
`weather_schedule` keeps most of what it had, 0.478 -> 0.380.

One candidate escapes the family verdict and it is worth stating rather than
rounding away. `ExtraTrees - with_badge` tops the bench outright at 0.680,
ahead of `RandomForest - weather_schedule` at 0.665: that learner extracts
enough from the badge in the five and a half intact months to carry the
accuracy axis (0.897 against 0.817) past its operating-cost penalty (0.564
against 0.614). On the held-out window its accuracy skill falls 0.923 ->
0.606 while the runner-up's holds at 0.930. At the declared weights the
framework calls that risk worth taking by 0.015 and the held-out window says
it was not; the two swap at accuracy 0.285 / operating_cost 0.465.

That is the honest shape of the result and it is left as it fell. The
demonstration is not that a three-axis ranking always picks the robust
model -- it is that the liability is MEASURED, priced on an axis of its own,
and visible at the moment of the choice rather than six months later. What
the operator does with a 0.015 margin between a fragile model and a robust
one is the operator's call, and the weights that decide it are an input, not
a detail. A single-number leaderboard does not have that conversation; it
reports 0.923 and stops.

The two `aux_*` channels are pure noise wearing plausible names.

They exist so that `dependency_surface` has something real to penalise: a
feature set can be larger without being better, and the framework should
notice. It does: `all` is the badge set plus two dead columns and ranks
last of the four on overall score, 0.398 against 0.431.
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

#: When the badge system is replaced. PART-WAY THROUGH THE SELECTION WINDOW
#: (2023-01-01 to 2023-07-01), which is the only placement that produces the
#: situation this example is built to show.
#:
#: Three placements were tried and two of them do not work.
#:
#: At the START of a window, the sensor is simply wrong throughout it, the
#: model loses on ACCURACY, and the example degenerates into "a broken sensor
#: makes predictions worse" -- which needs no framework to notice.
#:
#: Part-way through the HELD-OUT window, which is where this sat until
#: December 2026, and the trap is invisible to the thing it is meant to
#: catch. `drift_robustness` is measured on the window the ranking reads, and
#: the ranking reads SELECT. With the break at 2023-10-01 the badge was
#: intact across every ranked row, drift came out around 0.80 for the badge
#: set and the honest one alike, and `ExtraTrees - with_badge` won the bench
#: outright -- the trap model winning the example built to reject it. An
#: outside review measured exactly that (finding C4). A demonstration whose
#: moral depends on a number nobody ranks on is a story, not a measurement.
#:
#: Part-way through the SELECTION window, and the model is accurate until it
#: abruptly is not: pooled error over the ranked window stays respectable --
#: with_badge is still the most accurate feature set there -- while
#: `drift_robustness`, last month's skill over the first month's, halves.
#: That is a model you would pick on accuracy and regret operating, and it is
#: visible at the moment of the choice, which is the entire argument for
#: scoring maintainability separately. The held-out window then confirms the
#: warning rather than carrying it: with_badge's error roughly doubles there.
BADGE_BREAK = pd.Timestamp("2023-06-15", tz=TZ)

#: How much actual occupancy departs from the published schedule, day to day.
#:
#: This is what makes `badge_count` worth having, and it did not exist until
#: December 2026. The badge count was `180 * occupied + noise` -- a noisy copy
#: of a column sitting in the same feature set -- so it carried no information
#: at all, and the example's central claim, that the badge model is "genuinely
#: more accurate", was false. Measured, the accuracy gap it produced was 0.318
#: against 0.315: noise, read as a result.
#:
#: Now the building has a published schedule and a real headcount, and they
#: are not the same thing. Meetings, holidays, weather and travel move the
#: day's occupancy around the schedule; the automation system does not see
#: that and the door badge does. So the badge genuinely adds signal, the
#: temptation to use it is real, and the trap is a trap rather than a story
#: about a column that never mattered.
OCCUPANCY_DAY_SD = 0.20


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

        # Occupancy, in two parts, because they are two different things and
        # the example turns on the difference.
        #
        # The SCHEDULE is what the building automation system publishes:
        # weekdays only, ramping in and out, the same every week. It is a
        # calendar, and it is free.
        ramp = np.clip((hour - 6.5) / 2.0, 0, 1) * np.clip((19.5 - hour) / 2.0, 0, 1)
        schedule = np.where(dow < 5, ramp, 0.04)

        # The HEADCOUNT is what actually happens: the schedule scaled by a
        # factor that holds for a whole day and changes between days --
        # meetings, holidays, weather, travel. Nothing in the schedule
        # predicts it, and the load responds to it rather than to the
        # calendar. Only the door badge measures it.
        day = pd.Series(idx.normalize()).factorize()[0]
        day_factor = np.clip(
            1.0 + rng.normal(0, OCCUPANCY_DAY_SD, int(day.max()) + 1),
            0.25, 1.75)[day]
        actual = np.clip(schedule * day_factor + rng.normal(0, 0.03, n), 0, 1.8)

        # Load, in kW. Piecewise-linear in temperature either side of a
        # deadband, with a cooling penalty that scales with occupancy because
        # ventilation load follows people -- the people who are there, not the
        # ones the calendar expected.
        cooling = np.clip(oat - 18.0, 0, None) * 3.1 * (1.0 + 0.55 * actual)
        heating = np.clip(13.0 - oat, 0, None) * 2.4
        people = 42.0 * actual
        kw = 58.0 + cooling + heating + people + rng.normal(0, 2.6, n)

        # The badge reader. Counts the people who are actually there, then the
        # entry system changes and the scale collapses while the headcount
        # itself does not.
        badge = actual * 180.0 + rng.normal(0, 9, n)
        post = idx >= BADGE_BREAK
        badge[post] = actual[post] * 38.0 + rng.normal(0, 5, post.sum())
        badge = np.clip(badge, 0, None)

        frame = pd.DataFrame({
            "timestamp": idx,
            "kw": kw,
            "oat": oat,
            "rh": rh,
            "ghi": ghi,
            # The calendar, not a measurement. Named for what it is: calling
            # a schedule `occupied` is how a redundant sensor hid next to it
            # for a year.
            "occupancy_schedule": schedule,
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
          weather_schedule  adds the calendar, which is free and never breaks
          with_badge        adds the sensor that is more accurate and worse
          all               adds two channels that are pure cost

        `weather_schedule` and `with_badge` differ by one column and that
        column is the whole experiment, so it has to carry information the
        other set does not have. It did not: `badge_count` was a noisy
        multiple of the schedule column beside it, and the two sets were
        separated by nothing. Now the schedule is the calendar and the badge
        is the headcount, and the gap between them is a day-to-day departure
        no calendar contains.
        """
        return {
            "weather_only": ["oat", "rh", "ghi"],
            "weather_schedule": ["oat", "rh", "ghi", "occupancy_schedule"],
            "with_badge": ["oat", "rh", "ghi", "occupancy_schedule",
                           "badge_count"],
            "all": ["oat", "rh", "ghi", "occupancy_schedule", "badge_count",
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
                            "actual headcount (42 kW at full)",
                            "cooling scales with headcount"],
                "latent": {
                    "column": "actual headcount",
                    "observed_by": ["badge_count"],
                    "approximated_by": ["occupancy_schedule"],
                    "what": f"the schedule scaled by a per-day factor, sd "
                            f"{OCCUPANCY_DAY_SD}; the calendar cannot see it "
                            f"and the badge can, which is why the badge is "
                            f"worth having and why losing it hurts",
                },
                "decoys": ["aux_vibration", "aux_lot_humidity"],
                "regime_change": {
                    "column": "badge_count",
                    "at": str(BADGE_BREAK.date()),
                    "in_window": "selection",
                    "what": "entry system replaced; scale drops ~4.7x while "
                            "the headcount is unchanged",
                },
            },
        }
