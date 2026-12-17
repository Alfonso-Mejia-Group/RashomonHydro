"""Adapter for UCI Appliances Energy Prediction -- the REAL second example.

Appliance electricity use in a low-energy house near Mons, Belgium, at
ten-minute resolution over four and a half months, with nine rooms of
temperature and humidity sensors and weather from a nearby airport station.

    Candanedo, L. (2017). Appliances Energy Prediction [Dataset].
    UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G
    CC BY 4.0.

Run `fetch_data.py` first; the data is not committed.

Why this dataset and not another
--------------------------------
Because it ships two decoys on purpose. The dataset page states that two
random variables were included "for testing the regression models and to
filter out non predictive attributes", and they arrive in the file as `rv1`
and `rv2`.

That matters for this framework specifically. The synthetic example next door
had to INVENT decoy channels so that `dependency_surface` -- the metric that
penalises depending on more sensors than you need -- had something real to
penalise. Here they come with the data, documented by its authors, in a
citable source. The same demonstration stops being something the framework's
author constructed to make a point.

Two things the documentation does not say, found by looking
-----------------------------------------------------------
`rv1` and `rv2` are IDENTICAL. Every row has rv1 == rv2 exactly, so the file
carries one random variable duplicated, not two independent ones. Both
correlate with the target at -0.011. This does not weaken their use as
decoys; it does mean anyone claiming "two independent random variables" is
repeating the documentation rather than checking it.

The record is also almost completely clean: 19,735 rows at an unbroken
ten-minute step and not one missing value anywhere. That is rare, and it is
worth being explicit that this example therefore does NOT exercise the
framework's gap handling, the embargo, or its treatment of rows that can be
predicted but not scored. Guntersville is what exercises those. This example
is here for the decoys and for being real; it is not a second test of
everything.

SPRING FORWARD: the one place the record is not clean (review M5)
-----------------------------------------------------------------
The ten-minute step is unbroken *in the file's naive labels* -- all 19,734
steps are exactly ten minutes, straight through 2016-03-27. But Belgium put
its clocks forward that morning, so 02:00-02:59 never happened, and the file
carries six labels inside it: 02:00, 02:10, 02:20, 02:30, 02:40, 02:50.
Their indoor-sensor columns hold real readings, so something was recording;
their weather columns are a clean linear ramp between the 02:00 and 03:00
airport observations, so the authors' regularisation ran straight over the
gap. Whatever produced them, under the zone this house actually keeps those
labels are not times.

This loader used `nonexistent="shift_forward"`, which maps every one of them
to the first instant that does exist -- 03:00 CEST. A real 03:00 row was
already there, so the frame came out with SEVEN rows sharing one instant,
19,735 rows across 19,729 distinct timestamps, and a step that is no longer
uniform. Nothing warned, and the paragraph above advertised the opposite.

`nonexistent="NaT"` drops them instead. Six rows of 19,735 (0.03%) go, the
remaining timestamps are one-to-one with rows, and the loader now says so
out loud. This also matches what the Guntersville side has always done with
the same hour, and what the R original documents about it: "since this only
happens once per year, row is omitted".

Is the zone itself right? Yes, and it was worth checking, because a file
whose labels run straight through a transition is exactly what a logger that
ignores DST produces -- in which case the labels would be a fixed UTC+1 and
localising them to Brussels would shift half the record by an hour. It is
not that. Fitting a 24-hour harmonic to outdoor temperature (amplitude
3.2 degC) over the fourteen days either side of the transition puts the
daily peak at 15.18 h UTC before and 14.86 h UTC after under Europe/Brussels
-- a drift of -0.31 h, ordinary for two weeks of changing season -- against
+0.69 h under a fixed UTC+1. The sun does not move an hour in a day. The
clock-ignoring hypothesis is what the six rows suggest and what the physics
rejects, so the zone stays and only the six labels go.

The problem is genuinely hard
-----------------------------
No input correlates with appliance use above 0.2 -- `lights` is the
strongest at 0.197, and the indoor sensors sit below 0.12. Appliance demand
is driven by what people decide to do, and a house's thermometers do not
know that. Expect modest skill. A worked example where everything scores 0.9
teaches nothing about choosing between models.
"""
from __future__ import annotations

import warnings
from pathlib import Path

from rashomon import paths as _paths
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV = (_paths.data_root(ROOT) / "data" / "external"
               / "appliances" / "energydata_complete.csv")

#: Local time at the site. The file carries naive timestamps; the paper
#: places the house near Mons, Belgium. Stated here rather than assumed
#: downstream, because an hour-of-day reference silently means something
#: different under the wrong zone.
TZ = "Europe/Brussels"

INDOOR_T = [f"T{i}" for i in range(1, 10)]
INDOOR_RH = [f"RH_{i}" for i in range(1, 10)]
WEATHER = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility",
           "Tdewpoint"]
DECOYS = ["rv1", "rv2"]


class AppliancesSource:
    """Satisfies the DataSource protocol in src/rashomon/protocols.py."""

    def __init__(self, csv: str | None = None):
        self.csv = Path(csv) if csv else DEFAULT_CSV
        self._frame: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        if self._frame is not None:
            return self._frame
        if not self.csv.exists():
            raise SystemExit(
                f"{self.csv} not found.\n"
                f"       Run:  python framework/examples/appliances/"
                f"fetch_data.py\n"
                f"       The dataset is 11.4 MB and is deliberately not "
                f"committed.\n\n"
                f"{_paths.explain(ROOT)}")

        d = pd.read_csv(self.csv, parse_dates=["date"])
        d = d.rename(columns={"date": "timestamp"})
        # Localised, not converted: the timestamps are already local readings.
        # `nonexistent="NaT"` drops the six labels that do not exist in this
        # zone rather than stacking them on a real row -- see SPRING FORWARD
        # in the module docstring.
        #
        # The two settings are counted apart before either is dropped. Both
        # produce NaT, they mean opposite things -- an hour that never
        # happened against one that happened twice -- and `rcompat.mdy_hm`
        # has already paid once for letting a single NaT stand for two
        # causes (review M2). On THIS record `ambiguous` never fires: it
        # ends in May, months before the autumn change. If a longer file
        # ever arrives, the message will say which hour it lost.
        # `ambiguous=False` resolves the repeated hour instead of NaTing
        # it, so what is still NaT there is nonexistent and nothing else.
        naive = d["timestamp"]
        gone = naive.dt.tz_localize(TZ, nonexistent="NaT",
                                    ambiguous="NaT").isna()
        never = naive.dt.tz_localize(TZ, nonexistent="NaT",
                                     ambiguous=False).isna()
        twice = gone & ~never
        d["timestamp"] = naive.dt.tz_localize(TZ, nonexistent="NaT",
                                              ambiguous="NaT")
        d = d[d["timestamp"].notna()].sort_values("timestamp")
        for n, why in ((int(never.sum()), "does not exist in"),
                       (int(twice.sum()), "happens twice in")):
            if n:
                warnings.warn(
                    f"appliances: dropped {n} row(s) whose local time {why} "
                    f"{TZ}. The record is otherwise an unbroken ten-minute "
                    f"step.", RuntimeWarning, stacklevel=2)
        dup = int(d["timestamp"].duplicated().sum())
        if dup:                                  # cannot happen; see M5
            raise ValueError(
                f"appliances: {dup} duplicate timestamp(s) after localising. "
                "Every row must own its instant.")
        self._frame = d.reset_index(drop=True)
        return self._frame

    def feature_groups(self) -> dict[str, list[str]]:
        """Declared a priori, and built to separate on DIFFERENT axes.

        `indoor_decoys` exists to be the wrong answer. It is `indoor_weather`
        plus the dataset's own two random columns: identical accuracy, two
        more sensors to own. If the framework cannot tell those apart, the
        maintainability axis is decoration.
        """
        return {
            "weather_only": list(WEATHER),
            "indoor_only": INDOOR_T + INDOOR_RH,
            "indoor_weather": INDOOR_T + INDOOR_RH + WEATHER,
            "indoor_decoys": INDOOR_T + INDOOR_RH + WEATHER + DECOYS,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": "UCI Appliances Energy Prediction",
            "synthetic": False,
            "licence": "CC BY 4.0",
            "attribution": (
                "Candanedo, L. (2017). Appliances Energy Prediction "
                "[Dataset]. UCI Machine Learning Repository. "
                "https://doi.org/10.24432/C5VC8G"),
            "paper": ("Candanedo, Feldheim, Deramaix, 'Data driven prediction "
                      "models of energy use of appliances in a low-energy "
                      "house', Energy and Buildings 140, 2017"),
            "weather_permission": ("Reliable Prognosis (rp5.ru), per the "
                                   "dataset page"),
            "path": _paths.portable(self.csv, _paths.data_root(ROOT)),
            "timezone": TZ,
            "resolution": "10 minutes",
            "known_quirks": [
                "rv1 and rv2 are identical in every row, not two independent "
                "random variables as the documentation implies",
                "no missing values and no gaps, so this example does not "
                "exercise gap handling or the embargo",
                "the file's naive labels run straight through the 2016-03-27 "
                "spring-forward, carrying six local times that do not exist "
                "in Europe/Brussels; the loader drops them, so the frame has "
                "19,729 rows rather than the file's 19,735",
            ],
        }
