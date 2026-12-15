# The reservoir example's data

The Guntersville / Browns Ferry record is **public data**, and it is **not
committed here** — it is large, and a git repository is a poor distribution
channel for somebody else's record.

This page is the contract: exactly what four files the adapter expects, in
what units, so the record can be assembled from the source or substituted
with an equivalent one from another reservoir. There is no fetch script yet;
see [Fetching](#fetching) at the end.

The other two worked examples need none of this. `building` is synthetic and
runs on a bare clone; `appliances` fetches itself.

```
python -m rashomon.cli framework/examples/building/building.yaml
```

## Where the files go

Paths come from `src/guntersville/config.py`. Print them with:

```powershell
python -c "import sys;sys.path.insert(0,'src');from guntersville import config as c;print(c.RESERVOIR_CSV);print(c.MET_CSV);print(c.DEPTH_TEMP_CSV);print(c.TW_CSV)"
```

## The shared timestamp column

Every file has a `date` column in **`America/Chicago`** — local time with
DST, not UTC, because the record is local and the daily cycle is the signal.

The files carry a **2-digit** year, `M/D/YY H:MM`, as in `7/31/21 19:00`.
A 4-digit year, `M/D/YYYY H:MM`, is accepted too, so either will load.

> This page used to document the 4-digit form alone, while the parser
> accepted only the 2-digit form (`rashomon.rcompat.mdy_hm`). A file built
> to this page therefore parsed to nothing: every row was coerced to `NaT`
> and then dropped as unparseable — 0 of 7,907 rows, with no error and no
> warning. Both widths are now accepted, and a date matching neither is
> reported rather than discarded in silence (review M2).

Rows whose date will not parse are still dropped by each loader, but no
longer quietly: a column in which *nothing* parses raises, and one where
only some rows fail warns with a count and examples.

A row can also be dropped for a reason that is **not** a format problem.
The 02:00 hour on the spring-forward date does not exist in
`America/Chicago`, so it becomes `NaT` deliberately — 13 rows in each of
the three long files and 1 in `TW.csv`. That stays silent by design, and
the R scripts rely on it.

## 1. Target — `TW.csv`

| column | source unit | stored as |
|---|---|---|
| `date` | local time | tz-aware |
| `TW` | **°F** | °C |

Taildeck water temperature: the predictand. Rows with no `TW` are dropped
here, and the gage's own drift after 2024-09-15 is handled by the manifest's
exclusions, not by this file.

## 2. Reservoir — `Reservoir_2010_2022.csv`

Guntersville (`GVDA1`) and Wheeler (`WHLA1`), 14 columns plus `date`.

| group | columns | source unit | stored as |
|---|---|---|---|
| elevations | `GVDA1_HP`, `WHLA1_HP`, `GVDA1_HT`, `WHLA1_HT` | **ft** | m |
| flows | `*_QG` turbine, `*_QS` spill, `*_QT` total, `*_QI` inflow, `*_LS` | **cfs** | m³/s |

Three transformations happen on load and are not optional, because the
original R did them in this order and the port reproduces it:

1. elevations are linearly interpolated and **extended to both ends**;
2. non-natural flows are **zero-filled** — "for all non-natural flows, assume
   zero";
3. `QT` is **recomputed as `QG + QS` after the zero-fill**, overwriting
   whatever the source column held.

That third one matters beyond parity: it makes `QT` an exact linear
combination of two other columns, so any feature set containing all three is
exactly rank-deficient. See `rashomon.models` for why the solver handles that
the way it does.

## 3. Meteorology — `BFN_met_2010_2022.csv`

| column | source unit | stored as |
|---|---|---|
| `TA` air temperature | **°F** | °C |
| `TD` dew point | **°F** | °C |
| `PP` precipitation | **inch** | mm |
| `RW` solar radiation | W/m² | unchanged |
| `US` wind speed | **mph** | m/s |
| `UD` wind direction | degrees | unchanged |

`PP`, `US` and `UD` are **never interpolated**. The R comment gives the
reason and it is a good one: "not approximated due to discreet nature of
precipitation". An interpolated rain gauge invents rain.

`PP` is also clipped, and the two original R scripts disagree on the limit —
101.6 mm in the reconstruction, 4 mm in the prediction. The default follows
the reconstruction; `cfg.PP_MAX_MM_PRED` reproduces the other bug-for-bug.

## 4. Depth temperatures — `BFN_4_14_2010_2022.csv`

Depth-resolved water temperature at BFN stations 4 and 14, **°F → °C**:
`BFN_04_half`, `_three`, `_five`, `_seven`, `_nine`, `_eleven`, `_thirteen`,
`_fifteen`, `BFN_14_seventeen`, `BFN_04_twenty`.

Hand-identified sensor excursions are excluded by date window. Those windows
are **data, not logic**, and live in `_DEPTH_TEMP_BAD_WINDOWS` rather than
inline in the loader, so they can be audited as a list rather than read out
of control flow.

## Bringing a different reservoir

Nothing above is a framework requirement — it is one adapter's contract. A
different site writes its own `DataSource` (`load`, `feature_groups`,
`describe`) and its own manifest; see
[`framework/examples/`](../framework/examples/) for two that do, one of which
imports nothing from the framework at all.

What the framework does require is in `src/rashomon/protocols.py`: a
timestamp column, a target column, and feature groups declared *a priori* —
before the data is looked at, because choosing them afterwards is selection
the framework cannot detect on your behalf.

## Fetching

**There is no fetch script for this record yet.** That is a gap, not a
policy: the appliances example has one
(`framework/examples/appliances/fetch_data.py`) and this could follow the
same shape — download, verify a checksum, write to a known path, refuse to
guess when the upstream file changes.

What it needs is the retrieval endpoint, which is not recorded anywhere in
this repository. Until it is, the four files are assembled by hand and this
page is what they must contain.
