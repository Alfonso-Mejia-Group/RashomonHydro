"""Unit registry and SI normalisation.

The study reports in SI throughout.  Every variable's source unit, stored unit
and SI target is declared here in one place, so the manuscript's unit table can
be generated from the code rather than maintained by hand.

Two corrections relative to the original R pipeline are applied by
:func:`to_si`, both documented in ``docs/PORTING_NOTES.md``:

* **Reservoir storage was never in SI.**  The source is in cfs-days (cubic feet
  per second-day, a volume: 1 cfs-d = 86400 ft^3).  The R multiplied it by the
  cfs -> m3/s factor, which yields ``(m3/s)*day`` -- dimensionally a volume only
  if you multiply by a day, and labelled "m3/s" in the variable table.  The SI
  volume is a further factor of 86400.  A linear model is invariant to the
  rescaling, so no accuracy claim changes, but reported units and any
  coefficient interpretation do.

* **Wind direction is circular.**  Degrees used as a linear predictor put 359 and
  1 at opposite ends of the range though they are one degree apart.  7.7% of
  observations lie within 10 degrees of north.  :func:`wind_components` converts
  (speed, direction) to the u/v vector components, which is both the SI-natural
  and the physically meaningful representation.

Temperatures are reported in degrees Celsius, an SI derived unit; Kelvin is
available via :func:`to_kelvin` for anything that needs absolute temperature
(e.g. a Stefan-Boltzmann longwave term).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

SEC_PER_DAY = 86_400
CFS_TO_CMS = 0.028316846592
CFS_DAY_TO_M3 = CFS_TO_CMS * SEC_PER_DAY     # 2446.576 m3 per cfs-day
KELVIN_OFFSET = 273.15


@dataclass(frozen=True)
class UnitSpec:
    """How one variable travels from its source unit to SI."""
    name: str
    category: str
    source_unit: str
    si_unit: str
    description: str
    #: Multiplier applied to the value AS THE R PIPELINE LEAVES IT, to reach SI.
    #: 1.0 means the R already produced the SI value.
    si_factor: float = 1.0
    note: str = ""


UNITS: dict[str, UnitSpec] = {}


def _reg(spec: UnitSpec) -> None:
    UNITS[spec.name] = spec


for _dam, _label in (("GVDA1", "Guntersville Dam"), ("WHLA1", "Wheeler Dam")):
    _reg(UnitSpec(f"{_dam}_HP", "reservoir", "ft", "m",
                  f"{_label} headwater elevation"))
    _reg(UnitSpec(f"{_dam}_HT", "reservoir", "ft", "m",
                  f"{_label} tailwater elevation"))
    _reg(UnitSpec(f"{_dam}_QG", "reservoir", "ft3/s", "m3/s",
                  f"{_label} turbine discharge"))
    _reg(UnitSpec(f"{_dam}_QS", "reservoir", "ft3/s", "m3/s",
                  f"{_label} spill discharge"))
    _reg(UnitSpec(f"{_dam}_QT", "reservoir", "ft3/s", "m3/s",
                  f"{_label} total discharge (QG + QS)"))
    _reg(UnitSpec(f"{_dam}_QI", "reservoir", "ft3/s", "m3/s",
                  f"{_label} reservoir inflow"))
    _reg(UnitSpec(f"{_dam}_LS", "reservoir", "cfs-day", "m3",
                  f"{_label} reservoir storage",
                  si_factor=float(SEC_PER_DAY),
                  note="Source is a VOLUME in cfs-days. The R applied only the "
                       "cfs->m3/s factor, leaving (m3/s)*day; SI needs x86400."))

_reg(UnitSpec("TA", "meteorology", "degF", "degC", "2 m air temperature"))
_reg(UnitSpec("TD", "meteorology", "degF", "degC", "2 m dewpoint temperature"))
_reg(UnitSpec("PP", "meteorology", "in", "mm", "precipitation depth"))
_reg(UnitSpec("RW", "meteorology", "W/m2", "W/m2",
              "incoming shortwave radiation"))
_reg(UnitSpec("US", "meteorology", "mph", "m/s", "10 m wind speed"))
_reg(UnitSpec("UD", "meteorology", "deg", "deg", "10 m wind direction",
              note="Circular. Prefer the u/v components from wind_components()."))

_reg(UnitSpec("TW", "target", "degF", "degC",
              "Guntersville Taildeck water temperature"))

for _col in cfg.DEPTH_TEMP_COLS:
    _reg(UnitSpec(_col, "water temperature", "degF", "degC",
                  f"BFN depth-string water temperature ({_col})"))


# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #

def to_si(frame: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Apply any remaining conversions so every column is in its SI unit.

    In practice this only rescales the storage columns; everything else is
    already SI once the R-equivalent preprocessing has run.
    """
    out = frame.copy() if copy else frame
    for name, spec in UNITS.items():
        if spec.si_factor != 1.0 and name in out.columns:
            out[name] = out[name] * spec.si_factor
    return out


def to_kelvin(frame: pd.DataFrame, columns=None, suffix: str = "_K") -> pd.DataFrame:
    """Add absolute-temperature columns, for terms that need them."""
    out = frame.copy()
    columns = columns or [c for c, s in UNITS.items()
                          if s.si_unit == "degC" and c in out.columns]
    for col in columns:
        out[f"{col}{suffix}"] = out[col] + KELVIN_OFFSET
    return out


def wind_components(
    frame: pd.DataFrame,
    speed: str = "US",
    direction: str = "UD",
    drop: bool = False,
) -> pd.DataFrame:
    """Replace (speed, direction) with the u/v vector components, in m/s.

    Meteorological convention: ``direction`` is the bearing the wind blows FROM,
    measured clockwise from north.  The vector the wind blows TOWARDS is::

        u = -speed * sin(direction)      # eastward component
        v = -speed * cos(direction)      # northward component

    This removes the 360/0 discontinuity that makes ``UD`` unusable as a linear
    predictor, and it carries the speed information in both components so the
    pair is jointly meaningful.
    """
    out = frame.copy()
    if speed not in out.columns or direction not in out.columns:
        return out
    theta = np.deg2rad(out[direction].to_numpy(dtype="float64"))
    spd = out[speed].to_numpy(dtype="float64")
    out["U_east"] = -spd * np.sin(theta)
    out["V_north"] = -spd * np.cos(theta)
    if drop:
        out = out.drop(columns=[direction])
    return out


def direction_harmonics(frame: pd.DataFrame, direction: str = "UD",
                        drop: bool = False) -> pd.DataFrame:
    """Direction as sin/cos alone, for when speed should stay a separate term."""
    out = frame.copy()
    if direction not in out.columns:
        return out
    theta = np.deg2rad(out[direction].to_numpy(dtype="float64"))
    out[f"{direction}_sin"] = np.sin(theta)
    out[f"{direction}_cos"] = np.cos(theta)
    if drop:
        out = out.drop(columns=[direction])
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def unit_table(columns=None) -> pd.DataFrame:
    """The manuscript's variable/unit table, generated from the registry."""
    names = list(columns) if columns is not None else list(UNITS)
    rows = []
    for name in names:
        spec = UNITS.get(name)
        if spec is None:
            rows.append({"Variable": name, "Category": "derived",
                         "Source unit": "-", "SI unit": "-",
                         "Description": "", "Note": ""})
            continue
        rows.append({
            "Variable": spec.name,
            "Category": spec.category,
            "Source unit": spec.source_unit,
            "SI unit": spec.si_unit,
            "Description": spec.description,
            "Note": spec.note,
        })
    return pd.DataFrame(rows)
