"""M5. What the two clock changes did to the record.

Three separate defects, all around daylight saving, all silent.

1. THE REPEATED AUTUMN HOUR WENT THE WRONG WAY.
   `rcompat.mdy_hm` is the port of `lubridate::mdy_hm` and exists so the
   parity scripts mean something. It passed `ambiguous=True` -- pandas for
   "take the DST reading", the FIRST pass through the repeated hour -- and
   its docstring asserted that was lubridate's choice. Measured against
   lubridate 1.9.5 under R 4.6.2, it is the second:

       mdy_hm("11/6/2022 1:00", tz="America/Chicago")
         lubridate -> 2022-11-06 01:00:00 CST, epoch 1667718000
         this code -> 2022-11-06 01:00:00 CDT, epoch 1667714400

   One hour, one row per autumn, inside the one module whose whole job is
   to not diverge. The R-verified epochs below are the fixture.

2. A REPEATED HOUR MULTIPLIES THROUGH THE JOINS, AND NOTHING SAID SO.
   Both passes carry the same wall-clock label, so both resolve to one
   instant -- in lubridate too. The loggers write the label twice (the
   record's own test file carries `11/6/2022 2:00` on two rows), so the key
   is duplicated in every source at once, and `merge_sources` performs three
   inner joins on it. 2 -> 4 -> 8 -> 16 rows at a single timestamp, none of
   which `na.omit` removes. Verified in R: 4 rows in, 18 out, 16 at the
   repeated instant. That is what the original analysis did, so it is kept
   and reported rather than quietly fixed.

3. THE SPRING-FORWARD HOUR WAS STACKED, NOT DROPPED.
   The appliances file's naive labels run straight through 2016-03-27,
   including six -- 02:00 to 02:50 -- that do not exist in Europe/Brussels.
   `nonexistent="shift_forward"` mapped all six onto 03:00, where a real row
   already sat: seven rows on one instant, 19,735 rows across 19,729
   timestamps, and a ten-minute step the module docstring still called
   unbroken.

   The zone is right, which was worth checking, because labels running
   through a transition is what a DST-ignoring logger produces. Fitting a
   24-hour harmonic to outdoor temperature over the fourteen days either
   side puts the daily peak at 15.18 h UTC before and 14.86 h after under
   Europe/Brussels, against +0.69 h of movement under a fixed UTC+1. The
   sun does not move an hour in a day.
"""
from __future__ import annotations

import ast
import datetime as dt
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rashomon import rcompat as rc

ROOT = Path(__file__).resolve().parents[1]
APPL = ROOT / "framework" / "examples" / "appliances" / "sources.py"

#: Straight out of R. `Rscript -e 'library(lubridate);
#: as.numeric(mdy_hm(x, tz="America/Chicago"))'`, lubridate 1.9.5 / R 4.6.2.
#: The autumn pair is the whole point: 0:00 is unambiguous and stays CDT,
#: 1:00 is ambiguous and goes to CST.
R_EPOCHS = {
    "11/6/2022 0:00": (1667710800, -5),
    "11/6/2022 1:00": (1667718000, -6),
    "11/6/2022 2:00": (1667721600, -6),
    "3/13/2022 1:00": (1647154800, -6),
    "3/13/2022 3:00": (1647158400, -5),
}


# --------------------------------------------------------------------------- #
# 1. the repeated autumn hour
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text", sorted(R_EPOCHS))
def test_every_parsed_instant_is_the_one_r_produced(text):
    epoch, offset = R_EPOCHS[text]
    got = rc.mdy_hm(pd.Series([text])).iloc[0]
    assert got.timestamp() == epoch, f"{text}: {got} is not R's instant"
    assert got.utcoffset() == pd.Timedelta(hours=offset)


def test_the_repeated_hour_is_standard_time_not_daylight():
    """The actual regression. `ambiguous=True` put this an hour early."""
    got = rc.mdy_hm(pd.Series(["11/6/22 1:00"])).iloc[0]
    assert got.utcoffset() == pd.Timedelta(hours=-6)


def test_the_repeated_hour_is_not_an_hour_early():
    """Stated as the error rather than the fix, so a revert cannot pass by
    agreeing with itself."""
    got = rc.mdy_hm(pd.Series(["11/6/22 1:00"])).iloc[0]
    wrong = (pd.Timestamp("2022-11-06 01:00")
             .tz_localize("America/Chicago", ambiguous=True))
    assert got != wrong
    assert got - wrong == pd.Timedelta(hours=1)


def test_the_hours_outside_the_repeat_do_not_move():
    """A blanket shift would also pass the test above. This pins the rest."""
    txt = ["11/5/22 12:00", "11/6/22 0:00", "11/6/22 12:00", "11/7/22 12:00"]
    got = rc.mdy_hm(pd.Series(txt))
    assert [t.utcoffset() for t in got] == [
        pd.Timedelta(hours=-5), pd.Timedelta(hours=-5),
        pd.Timedelta(hours=-6), pd.Timedelta(hours=-6)]


def test_the_spring_forward_hour_is_still_dropped():
    """Unchanged by M5, and the R depends on it."""
    got = rc.mdy_hm(pd.Series(["3/13/22 1:00", "3/13/22 2:00",
                               "3/13/22 2:30", "3/13/22 3:00"]))
    assert got.notna().tolist() == [True, False, False, True]


def test_both_passes_of_the_repeated_hour_still_collide():
    """Fixing the direction does not make the label unambiguous, and
    lubridate collides too. Reported, not deduplicated."""
    got = rc.mdy_hm(pd.Series(["11/6/22 1:00", "11/6/22 1:00"]))
    assert got.iloc[0] == got.iloc[1]


def test_the_parser_does_not_reach_for_the_dst_reading():
    """`ambiguous=True` is the defect, spelled as a literal."""
    src = (ROOT / "src" / "rashomon" / "rcompat.py").read_text(encoding="utf8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "mdy_hm")
    kw = [k for c in ast.walk(fn) if isinstance(c, ast.Call)
          for k in c.keywords if k.arg == "ambiguous"]
    assert kw, "mdy_hm no longer says what it does with the repeated hour"
    assert all(isinstance(k.value, ast.Constant) and k.value.value is False
               for k in kw), "ambiguous must be False (standard time), as R"


# --------------------------------------------------------------------------- #
# 2. the fan-out through the joins
# --------------------------------------------------------------------------- #

def _sources(labels):
    """Four source frames sharing one date column, as the loaders produce."""
    from guntersville.data import Sources
    date = rc.mdy_hm(pd.Series(labels))
    mk = lambda v: pd.DataFrame({"date": date, v: np.arange(len(date), dtype=float)})
    return Sources(reservoir=mk("a"), met=mk("b"),
                   depth_temps=mk("c"), tw=mk("d"))


REPEATED = ["11/6/22 1:00", "11/6/22 2:00", "11/6/22 2:00", "11/6/22 3:00"]
CLEAN = ["11/5/22 1:00", "11/5/22 2:00", "11/5/22 3:00", "11/5/22 4:00"]


def test_a_repeated_instant_is_reported():
    from guntersville.data import merge_sources
    with pytest.warns(RuntimeWarning, match="repeat a timestamp"):
        merge_sources(_sources(REPEATED), include_depth_temps=True)


def test_the_report_does_not_change_a_single_row():
    """R gives 18 rows, 16 of them at the repeated instant. Reporting must
    not turn that into 3."""
    from guntersville.data import merge_sources
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = merge_sources(_sources(REPEATED), include_depth_temps=True)
    assert len(out) == 18
    counts = out["date"].value_counts()
    assert counts.max() == 16
    assert sorted(counts.tolist()) == [1, 1, 16]


def test_a_record_without_a_repeat_merges_silently():
    """No false alarm on the 364 other days."""
    from guntersville.data import merge_sources
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = merge_sources(_sources(CLEAN), include_depth_temps=True)
    assert len(out) == 4


def test_the_warning_names_the_instant_and_the_count():
    from guntersville.data import merge_sources
    with pytest.warns(RuntimeWarning) as rec:
        merge_sources(_sources(REPEATED), include_depth_temps=True)
    msg = str(rec[0].message)
    assert "2022-11-06 02:00" in msg
    assert "x16" in msg
    assert "Nothing was dropped" in msg


# --------------------------------------------------------------------------- #
# 3. the appliances spring-forward
# --------------------------------------------------------------------------- #

def test_no_loader_stacks_rows_on_an_hour_that_does_not_exist():
    """`shift_forward` maps every impossible label onto one real instant.
    Matched on the AST so this file's own prose cannot satisfy it."""
    for py in sorted((ROOT / "framework").rglob("*.py")) + \
              sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf8"))
        bad = [n for n in ast.walk(tree) if isinstance(n, ast.Constant)
               and n.value == "shift_forward"]
        assert not bad, f"{py.relative_to(ROOT)} stacks a nonexistent hour"


def _appliances_module():
    """The module, with no claim that its data is present."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_appl_m5", APPL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _appliances():
    mod = _appliances_module()
    if not mod.DEFAULT_CSV.exists():
        pytest.skip("appliances CSV not fetched in this checkout")
    return mod


@pytest.mark.needs_data
def test_the_appliances_frame_owns_its_instants():
    mod = _appliances()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = mod.AppliancesSource().load()
    assert d["timestamp"].is_unique, "two rows share one instant"
    assert d["timestamp"].is_monotonic_increasing


@pytest.mark.needs_data
def test_exactly_the_impossible_labels_are_the_ones_lost():
    """Six, and only six, and all of them inside the vanished hour."""
    mod = _appliances()
    raw = pd.read_csv(mod.DEFAULT_CSV, usecols=["date"],
                      parse_dates=["date"])["date"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept = mod.AppliancesSource().load()["timestamp"]
    assert len(raw) - len(kept) == 6
    lost = raw[raw.dt.tz_localize(mod.TZ, nonexistent="NaT",
                                 ambiguous="NaT").isna()]
    assert lost.dt.strftime("%Y-%m-%d %H:%M").tolist() == [
        f"2016-03-27 02:{m:02d}" for m in (0, 10, 20, 30, 40, 50)]


@pytest.mark.needs_data
def test_the_loader_says_out_loud_what_it_dropped():
    mod = _appliances()
    with pytest.warns(RuntimeWarning, match="does not exist"):
        mod.AppliancesSource().load()


@pytest.mark.needs_data
def test_the_step_is_perfectly_uniform_once_the_impossible_hour_is_gone():
    """The clincher for dropping rather than shifting.

    01:50 CET is 00:50 UTC and 03:00 CEST is 01:00 UTC -- ten minutes apart.
    So once the six labels go, EVERY one of the 19,728 remaining steps is
    exactly ten minutes, across the transition included. The record really
    is a continuous ten-minute logger on local wall time, and those six rows
    were filler that occupied no elapsed time at all.

    `shift_forward` produced zero-length steps instead: seven rows stacked
    on one instant, in a record that is otherwise flawless.
    """
    mod = _appliances()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = mod.AppliancesSource().load()["timestamp"]
    steps = t.diff().dropna().value_counts()
    assert dict(steps) == {pd.Timedelta(minutes=10): len(t) - 1}, \
        f"the record is no longer an unbroken ten-minute step: {dict(steps)}"


@pytest.mark.needs_data
def test_the_transition_itself_is_ten_minutes_wide():
    """Named separately because it is the one step the old code destroyed."""
    mod = _appliances()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = mod.AppliancesSource().load()["timestamp"]
    before = t[t == pd.Timestamp("2016-03-27 01:50", tz=mod.TZ)]
    after = t[t == pd.Timestamp("2016-03-27 03:00", tz=mod.TZ)]
    assert len(before) == 1 and len(after) == 1
    assert after.iloc[0] - before.iloc[0] == pd.Timedelta(minutes=10)


@pytest.mark.needs_data
def test_the_declared_zone_still_matches_the_sun():
    """The reason the zone was kept. A 24 h harmonic fitted to outdoor
    temperature either side of the change: under the declared zone the solar
    peak stays put, under a DST-ignoring fixed offset it jumps most of an
    hour. If this ever flips, the zone is the thing to revisit."""
    mod = _appliances()
    raw = pd.read_csv(mod.DEFAULT_CSV, usecols=["date", "T_out"],
                      parse_dates=["date"])

    def peak_hour(t_utc, y):
        h = t_utc.dt.hour + t_utc.dt.minute / 60
        w = 2 * np.pi * h / 24
        X = np.column_stack([np.ones(len(h)), np.cos(w), np.sin(w)])
        b = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]
        return (np.arctan2(b[2], b[1]) % (2 * np.pi)) * 24 / (2 * np.pi)

    def jump(localise):
        out = []
        for lo, hi in (("2016-03-13", "2016-03-27"),
                       ("2016-03-28", "2016-04-11")):
            m = (raw["date"] >= lo) & (raw["date"] < hi)
            out.append(peak_hour(localise(raw.loc[m, "date"]),
                                 raw.loc[m, "T_out"]))
        return (out[1] - out[0] + 12) % 24 - 12

    declared = jump(lambda s: s.dt.tz_localize(
        mod.TZ, nonexistent="NaT", ambiguous="NaT").dt.tz_convert("UTC"))
    ignoring = jump(lambda s: s.dt.tz_localize(
        dt.timezone(dt.timedelta(hours=1))).dt.tz_convert("UTC"))
    assert abs(declared) < 0.5, f"declared zone moves the sun by {declared:+.2f} h"
    assert abs(ignoring) > abs(declared), "the fixed offset is no worse"


def _record_spanning_both_transitions(tmp_path):
    """A file the shipped record cannot be: one that reaches BOTH 2016
    changes. Needed because `ambiguous` is inert on the real record, which
    ends in May, so nothing there can tell the two causes apart."""
    labels = ["2016-03-27 01:50",                       # fine
              "2016-03-27 02:10", "2016-03-27 02:20",   # never happened
              "2016-10-30 02:30",                       # happened twice
              "2016-11-01 00:00"]                       # fine
    csv = tmp_path / "both.csv"
    pd.DataFrame({"date": labels,
                  "Appliances": range(len(labels))}).to_csv(csv, index=False)
    return csv


def test_the_two_reasons_for_a_dropped_row_are_counted_apart(tmp_path):
    """An hour that never happened and one that happened twice both come
    back as NaT and mean opposite things. `rcompat.mdy_hm` already paid once
    for letting a single NaT stand for two causes (M2); this loader must not
    repeat it.

    Driven through the loader, not recomputed beside it -- a test that
    redoes the classification itself would pass however the loader behaves.
    """
    mod = _appliances_module()
    csv = _record_spanning_both_transitions(tmp_path)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = mod.AppliancesSource(csv=str(csv)).load()
    said = [str(w.message) for w in rec
            if issubclass(w.category, RuntimeWarning)]
    never = [m for m in said if "does not exist in" in m]
    twice = [m for m in said if "happens twice in" in m]
    assert len(never) == 1 and "dropped 2 row(s)" in never[0], said
    assert len(twice) == 1 and "dropped 1 row(s)" in twice[0], said
    assert len(out) == 2, "only the two ordinary rows survive"


def test_a_record_reaching_neither_transition_says_nothing(tmp_path):
    """No false alarm, and the guard above is not just always-warning."""
    mod = _appliances_module()
    csv = tmp_path / "quiet.csv"
    pd.DataFrame({"date": ["2016-06-01 00:00", "2016-06-01 00:10"],
                  "Appliances": [1, 2]}).to_csv(csv, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = mod.AppliancesSource(csv=str(csv)).load()
    assert len(out) == 2


@pytest.mark.needs_data
def test_the_loader_distinguishes_the_two_in_what_it_says(tmp_path):
    """End to end: the warning must say "does not exist", not "happens
    twice", for the record's actual quirk.

    Reads the REAL record, so it needs the real record. It called
    `_appliances_module()`, which loads the module without checking the CSV
    is there, and carried no `needs_data` marker -- so on a fresh clone the
    adapter raised SystemExit and this failed where its neighbours skipped.

    That is review finding M1 exactly, in a test M1 did not reach: M1 fixed
    `has_data()` catching Exception rather than SystemExit, and this test
    never consulted `has_data()` at all. Found by running the suite against
    an empty data root to check the README's claim that such tests skip --
    which, because of this one, was still false after M1.
    """
    mod = _appliances()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mod.AppliancesSource().load()
    said = [str(w.message) for w in rec
            if issubclass(w.category, RuntimeWarning)]
    assert any("does not exist in" in m for m in said), said
    assert not any("happens twice" in m for m in said), said


@pytest.mark.needs_data
def test_the_quirk_is_declared_not_just_commented():
    mod = _appliances()
    quirks = " ".join(mod.AppliancesSource().describe()["known_quirks"])
    assert "spring-forward" in quirks
    assert "19,729" in quirks
