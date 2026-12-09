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

The record is also completely clean: 19,735 rows at an unbroken ten-minute
step and not one missing value anywhere. That is rare, and it is worth being
explicit that this example therefore does NOT exercise the framework's gap
handling, the embargo, or its treatment of rows that can be predicted but
not scored. Guntersville is what exercises those. This example is here for
the decoys and for being real; it is not a second test of everything.

The problem is genuinely hard
-----------------------------
No input correlates with appliance use above 0.2 -- `lights` is the
strongest at 0.197, and the indoor sensors sit below 0.12. Appliance demand
is driven by what people decide to do, and a house's thermometers do not
know that. Expect modest skill. A worked example where everything scores 0.9
teaches nothing about choosing between models.
"""
from __future__ import annotations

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
        # `nonexistent` and `ambiguous` are spelled out because the record
        # spans the March DST transition, and letting pandas raise there
        # would turn a documented quirk into an unexplained crash.
        d["timestamp"] = (d["timestamp"].dt.tz_localize(
            TZ, nonexistent="shift_forward", ambiguous="NaT"))
        d = d[d["timestamp"].notna()].sort_values("timestamp")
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
            "path": str(self.csv),
            "timezone": TZ,
            "resolution": "10 minutes",
            "known_quirks": [
                "rv1 and rv2 are identical in every row, not two independent "
                "random variables as the documentation implies",
                "no missing values and no gaps, so this example does not "
                "exercise gap handling or the embargo",
            ],
        }
