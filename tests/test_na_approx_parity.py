"""H6. `na_approx(rule=2, maxgap=...)` filled the gaps maxgap exists to keep.

zoo builds the FULLY filled series -- interpolated and rule-extrapolated --
and then masks back to NA every run of the original longer than `maxgap`.
This did it the other way round: it applied the maxgap mask and then ran
`ffill().bfill()`, under a comment saying rule=2 "only extends the ends".
It does not; it fills every remaining NA, so it refilled the long interior
runs the mask had just protected, with the last observed value held flat.

On this project's own data that is `load_depth_temps`, which NaNs the
hand-identified bad-sensor windows and then calls exactly this combination.
Measured on the real record: every depth column came back with ZERO NaN and
flat runs up to 600 rows -- a three-week outage delivered as a constant
temperature that no downstream coverage check could tell from a reading.

Expectations below are verbatim from R, zoo 1.8.15. `test_the_baked_table_
still_matches_real_zoo` regenerates them wherever Rscript is installed, so
the table cannot drift from the library it claims to copy.
"""
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from rashomon.rcompat import na_approx

N = None   # reads as NA in the tables below

SERIES = {
    "short_interior":  [1, 2, N, N, 5, 6],
    "long_interior":   [1, 2, N, N, N, N, N, 8, 9],
    "leading":         [N, N, N, 4, 5, 6],
    "trailing":        [1, 2, 3, N, N, N],
    "both_ends":       [N, N, 3, 4, N, N],
    "mixed_runs":      [N, 2, N, 4, N, N, N, N, 9, N, N, 12, N],
    "sensor_offline":  [10, 10.5, 11] + [N] * 20 + [11, 10.5, 10],
    "one_observation": [N, N, 7, N, N],
}
MAXGAP = {"none": None, "g2": 2, "g12": 12}

#: zoo 1.8.15, na.approx(x, na.rm = FALSE, rule = ..., maxgap = ...)
ZOO = {
    ("both_ends", 1, 'g12'): [N, N, 3, 4, N, N],
    ("both_ends", 1, 'g2'): [N, N, 3, 4, N, N],
    ("both_ends", 1, 'none'): [N, N, 3, 4, N, N],
    ("both_ends", 2, 'g12'): [3, 3, 3, 4, 4, 4],
    ("both_ends", 2, 'g2'): [3, 3, 3, 4, 4, 4],
    ("both_ends", 2, 'none'): [3, 3, 3, 4, 4, 4],
    ("leading", 1, 'g12'): [N, N, N, 4, 5, 6],
    ("leading", 1, 'g2'): [N, N, N, 4, 5, 6],
    ("leading", 1, 'none'): [N, N, N, 4, 5, 6],
    ("leading", 2, 'g12'): [4, 4, 4, 4, 5, 6],
    ("leading", 2, 'g2'): [N, N, N, 4, 5, 6],
    ("leading", 2, 'none'): [4, 4, 4, 4, 5, 6],
    ("long_interior", 1, 'g12'): [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ("long_interior", 1, 'g2'): [1, 2, N, N, N, N, N, 8, 9],
    ("long_interior", 1, 'none'): [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ("long_interior", 2, 'g12'): [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ("long_interior", 2, 'g2'): [1, 2, N, N, N, N, N, 8, 9],
    ("long_interior", 2, 'none'): [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ("mixed_runs", 1, 'g12'): [N, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, N],
    ("mixed_runs", 1, 'g2'): [N, 2, 3, 4, N, N, N, N, 9, 10, 11, 12, N],
    ("mixed_runs", 1, 'none'): [N, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, N],
    ("mixed_runs", 2, 'g12'): [2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12],
    ("mixed_runs", 2, 'g2'): [2, 2, 3, 4, N, N, N, N, 9, 10, 11, 12, 12],
    ("mixed_runs", 2, 'none'): [2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12],
    ("one_observation", 1, 'g12'): [N, N, 7, N, N],
    ("one_observation", 1, 'g2'): [N, N, 7, N, N],
    ("one_observation", 1, 'none'): [N, N, 7, N, N],
    ("one_observation", 2, 'g12'): [N, N, 7, N, N],
    ("one_observation", 2, 'g2'): [N, N, 7, N, N],
    ("one_observation", 2, 'none'): [N, N, 7, N, N],
    ("sensor_offline", 1, 'g12'): [10, 10.5, 11, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, 11, 10.5, 10],
    ("sensor_offline", 1, 'g2'): [10, 10.5, 11, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, 11, 10.5, 10],
    ("sensor_offline", 1, 'none'): [10, 10.5, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 10.5, 10],
    ("sensor_offline", 2, 'g12'): [10, 10.5, 11, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, 11, 10.5, 10],
    ("sensor_offline", 2, 'g2'): [10, 10.5, 11, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, 11, 10.5, 10],
    ("sensor_offline", 2, 'none'): [10, 10.5, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 10.5, 10],
    ("short_interior", 1, 'g12'): [1, 2, 3, 4, 5, 6],
    ("short_interior", 1, 'g2'): [1, 2, 3, 4, 5, 6],
    ("short_interior", 1, 'none'): [1, 2, 3, 4, 5, 6],
    ("short_interior", 2, 'g12'): [1, 2, 3, 4, 5, 6],
    ("short_interior", 2, 'g2'): [1, 2, 3, 4, 5, 6],
    ("short_interior", 2, 'none'): [1, 2, 3, 4, 5, 6],
    ("trailing", 1, 'g12'): [1, 2, 3, N, N, N],
    ("trailing", 1, 'g2'): [1, 2, 3, N, N, N],
    ("trailing", 1, 'none'): [1, 2, 3, N, N, N],
    ("trailing", 2, 'g12'): [1, 2, 3, 3, 3, 3],
    ("trailing", 2, 'g2'): [1, 2, 3, N, N, N],
    ("trailing", 2, 'none'): [1, 2, 3, 3, 3, 3],
}


def _as_array(vals):
    return np.array([np.nan if v is None else float(v) for v in vals],
                    dtype="float64")


def _same(got, want):
    if len(got) != len(want):
        return False
    return all((math.isnan(a) and b is None)
               or (b is not None and not math.isnan(a) and abs(a - b) < 1e-9)
               for a, b in zip(got, want))


@pytest.mark.parametrize("key", sorted(ZOO))
def test_matches_zoo(key):
    sname, rule, gname = key
    got = na_approx(_as_array(SERIES[sname]), maxgap=MAXGAP[gname],
                    rule=rule).to_numpy()
    assert _same(got, ZOO[key]), (
        f"{sname} rule={rule} maxgap={gname}\n"
        f"  zoo : {ZOO[key]}\n  ours: {list(got)}")


# --------------------------------------------------------------------------- #
# The defect itself, named
# --------------------------------------------------------------------------- #

def test_a_long_outage_stays_missing_instead_of_freezing():
    """The finding, in one assertion. A 20-row gap, a maxgap of 12."""
    got = na_approx(_as_array(SERIES["sensor_offline"]), maxgap=12, rule=2)
    assert got.isna().sum() == 20, "the whole outage must remain NA"
    assert not (got.to_numpy()[3:23] == 11.0).any(), (
        "the sensor came back as a frozen constant that looks like a reading")


def test_a_gap_within_maxgap_is_still_filled():
    """The control: the fix must not stop maxgap doing its job."""
    got = na_approx(_as_array([1, 2, N, N, 5, 6]), maxgap=12, rule=2)
    assert got.isna().sum() == 0
    assert got.to_numpy()[2] == pytest.approx(3.0)
    assert got.to_numpy()[3] == pytest.approx(4.0)


def test_maxgap_applies_to_the_ends_too_under_rule_2():
    """zoo masks the leading and trailing runs by the same test. rule=2
    extrapolates them; maxgap then takes the over-long ones back."""
    assert na_approx(_as_array([N, N, N, 4, 5, 6]), maxgap=2,
                     rule=2).isna().sum() == 3
    assert na_approx(_as_array([N, N, 3, 4, 5, 6]), maxgap=2,
                     rule=2).isna().sum() == 0


def test_rule_1_was_never_affected():
    """It has no ffill, so the ordering bug could not reach it -- which is
    why the met series, interpolated at rule=1, are unchanged by the fix."""
    for gname in MAXGAP:
        for sname in SERIES:
            got = na_approx(_as_array(SERIES[sname]), maxgap=MAXGAP[gname],
                            rule=1).to_numpy()
            assert _same(got, ZOO[(sname, 1, gname)])


def test_one_observation_is_not_extrapolated_into_a_constant():
    """zoo cannot interpolate from fewer than two points and hands the series
    back untouched. `ffill().bfill()` was happy to fill the lot."""
    got = na_approx(_as_array([N, N, 7, N, N]), maxgap=None, rule=2)
    assert got.isna().sum() == 4
    assert got.to_numpy()[2] == pytest.approx(7.0)


def test_an_empty_series_is_returned_as_it_came():
    got = na_approx(_as_array([N, N, N]), maxgap=None, rule=2)
    assert got.isna().all()


def test_maxgap_zero_fills_nothing():
    got = na_approx(_as_array([1, N, 3]), maxgap=0, rule=2)
    assert got.isna().sum() == 1


def test_a_run_exactly_maxgap_long_is_filled():
    """The boundary is inclusive, as zoo's `lengths > maxgap` makes it."""
    assert na_approx(_as_array([1, N, N, 4]), maxgap=2, rule=1).isna().sum() == 0
    assert na_approx(_as_array([1, N, N, 4]), maxgap=1, rule=1).isna().sum() == 2


# --------------------------------------------------------------------------- #
# Keep the table honest
# --------------------------------------------------------------------------- #

_R = shutil.which("Rscript") or next(
    (p for p in (
        r"C:/Program Files/R/R-4.6.2/bin/Rscript.exe",
        r"C:/Program Files/R/R-4.5.3/bin/Rscript.exe",
    ) if os.path.exists(p)), None)


@pytest.mark.skipif(_R is None, reason="R not installed")
def test_the_baked_table_still_matches_real_zoo(tmp_path):
    """A transcribed oracle is only as good as the day it was transcribed."""
    script = tmp_path / "o.R"
    lines = ["suppressMessages(library(zoo))", "res <- character(0)"]
    for (sname, rule, gname) in sorted(ZOO):
        vec = ", ".join("NA" if v is None else repr(float(v))
                        for v in SERIES[sname])
        g = {"none": "Inf", "g2": "2", "g12": "12"}[gname]
        lines.append(
            f'o <- as.numeric(na.approx(c({vec}), na.rm=FALSE, rule={rule}, '
            f'maxgap={g}))')
        lines.append(
            f'res <- c(res, paste0("{sname}|{rule}|{gname}|", '
            f'paste(ifelse(is.na(o), "NA", format(o, digits=15)), '
            f'collapse=",")))')
    lines.append('cat(res, sep="\\n")')
    script.write_text("\n".join(lines), encoding="utf-8")
    out = subprocess.run([_R, str(script)], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[:800]
    seen = 0
    for line in out.stdout.strip().splitlines():
        sname, rule, gname, vals = line.split("|")
        want = ZOO[(sname, int(rule), gname)]
        got = [None if v.strip() == "NA" else float(v)
               for v in vals.split(",")]
        assert len(got) == len(want), line
        for a, b in zip(got, want):
            assert (a is None) == (b is None), line
            if a is not None:
                assert abs(a - b) < 1e-9, line
        seen += 1
    assert seen == len(ZOO)
