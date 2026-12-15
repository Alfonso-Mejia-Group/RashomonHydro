"""M2. The documented date format did not load.

`docs/DATA.md` gave the format as `M/D/YYYY H:MM`. `rcompat.mdy_hm` parsed
`%m/%d/%y %H:%M` -- a 2-digit year -- with `errors="coerce"`. So a CSV built
to the documentation coerced EVERY row to `NaT`, the loaders dropped every
unparseable row as designed, and the result was 0 of 7,907 rows with no
error and no warning. The code was right about the record, which does carry
a 2-digit year; the page was wrong, and the silence made it expensive.

The underlying problem is that `errors="coerce"` flattens two different
things into one `NaT`:

  format mismatch     the string is not a date in the shape expected.
                      Always a mistake. Now reported.
  nonexistent local   a real timestamp that does not exist in the zone --
                      the 02:00 hour on the spring-forward date. Deliberate,
                      documented, and relied on by the R scripts. Still
                      silent.

Separating them is what makes the first reportable without breaking the
second. On the four real files: 338,278 rows, 0 format failures, and 13 +
13 + 13 + 1 nonexistent local times, so none of this fires on the record.
"""
import warnings

import pandas as pd
import pytest

from rashomon import rcompat as rc


def test_the_record_s_own_two_digit_year_still_parses():
    got = rc.mdy_hm(pd.Series(["7/31/21 19:00"])).iloc[0]
    assert (got.year, got.month, got.day, got.hour) == (2021, 7, 31, 19)
    assert str(got.tz) == "America/Chicago"


def test_the_documented_four_digit_year_parses_too():
    """The finding itself: this used to be NaT, and then nothing at all."""
    got = rc.mdy_hm(pd.Series(["7/31/2021 19:00"])).iloc[0]
    assert pd.notna(got)
    assert got == rc.mdy_hm(pd.Series(["7/31/21 19:00"])).iloc[0]


def test_a_file_in_either_width_loads_the_same_instant():
    a = rc.mdy_hm(pd.Series(["1/2/22 3:04", "11/30/09 18:00"]))
    b = rc.mdy_hm(pd.Series(["1/2/2022 3:04", "11/30/2009 18:00"]))
    assert list(a) == list(b)


def test_the_two_widths_can_be_mixed_in_one_column():
    got = rc.mdy_hm(pd.Series(["7/31/21 19:00", "8/1/2021 5:00"]))
    assert got.notna().all()
    assert (got.iloc[1] - got.iloc[0]) == pd.Timedelta(hours=10)


def test_the_two_digit_pivot_is_unchanged():
    """`%y` maps 00-68 to 2000-2068, and 69 to 1969. This is R's pivot and
    the reason the record's 2-digit years land where they do."""
    got = rc.mdy_hm(pd.Series(["1/1/68 0:00", "1/1/69 0:00"]))
    assert got.dt.year.tolist() == [2068, 1969]


def test_the_order_of_the_two_formats_cannot_matter():
    """They are mutually exclusive, so the fall-through is order-free.

    Worth pinning rather than assuming: if `%Y` ever accepted a 2-digit
    year, trying it first would silently move the pivot and every date in
    the record with it.
    """
    for value, wanted in (("1/1/68 0:00", "%m/%d/%y %H:%M"),
                          ("1/1/2068 0:00", "%m/%d/%Y %H:%M")):
        parsed = {f: pd.to_datetime(pd.Series([value]), format=f,
                                    errors="coerce").iloc[0]
                  for f in rc.MDY_FORMATS}
        ok = [f for f, v in parsed.items() if pd.notna(v)]
        assert ok == [wanted], (value, ok)


# --------------------------------------------------------------------------- #
# The silence
# --------------------------------------------------------------------------- #

def test_a_column_that_parses_to_nothing_raises():
    """The exact failure M2 describes, in the form it took: every row NaT,
    every row dropped, no complaint."""
    with pytest.raises(ValueError, match="no date in this column"):
        rc.mdy_hm(pd.Series(["2021-07-31 19:00", "2021-08-01 05:00"]))


def test_the_error_says_what_it_saw():
    with pytest.raises(ValueError) as e:
        rc.mdy_hm(pd.Series(["2021-07-31 19:00"]))
    msg = str(e.value)
    assert "2021-07-31 19:00" in msg      # the offending value
    assert "%m/%d/%y %H:%M" in msg        # and what was expected
    assert "DATA.md" in msg


def test_some_rows_failing_warns_rather_than_raising():
    """DATA.md's "rows whose date will not parse are dropped" stays true --
    it just stops being invisible."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = rc.mdy_hm(pd.Series(["7/31/21 19:00", "not a date"]))
    assert got.notna().sum() == 1
    msgs = [str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1 and "1 of 2" in msgs[0] and "not a date" in msgs[0]


# --------------------------------------------------------------------------- #
# What must stay silent
# --------------------------------------------------------------------------- #

def test_the_spring_forward_hour_is_still_a_quiet_nat():
    """02:00 does not exist in Chicago on that date. The R scripts document
    "this only happens once per year, row is omitted" and rely on it, so
    this must not raise and must not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # any warning fails the test
        got = rc.mdy_hm(pd.Series(["3/13/22 1:00", "3/13/22 2:00",
                                   "3/13/22 3:00"]))
    assert got.notna().tolist() == [True, False, True]


def test_the_ambiguous_hour_takes_the_second_occurrence():
    """lubridate's behaviour on fall-back -- M5.

    This test used to assert the FIRST (CDT, -5) pass and call that
    lubridate's behaviour. It is the second. Checked against lubridate 1.9.5
    under R 4.6.2:

        mdy_hm("11/6/2022 1:00", tz="America/Chicago")
        -> "2022-11-06 01:00:00 CST", epoch 1667718000
    """
    got = rc.mdy_hm(pd.Series(["11/6/22 1:00"])).iloc[0]
    assert got.utcoffset() == pd.Timedelta(hours=-6)          # CST
    assert got.timestamp() == 1667718000                      # R's epoch


def test_the_hour_before_the_change_is_untouched():
    """Only the repeated hour moves; 00:00 is unambiguous and stays CDT."""
    got = rc.mdy_hm(pd.Series(["11/6/22 0:00"])).iloc[0]
    assert got.utcoffset() == pd.Timedelta(hours=-5)
    assert got.timestamp() == 1667710800                      # R's epoch


def test_both_passes_of_the_repeated_hour_still_collide():
    """Fixing the direction does not make the label unambiguous.

    Both passes carry the same wall clock, so they resolve to one instant.
    lubridate does this too, so `rcompat` keeps it and the loader reports
    it -- see guntersville.data.merge_sources.
    """
    got = rc.mdy_hm(pd.Series(["11/6/22 1:00", "11/6/22 1:00"]))
    assert got.iloc[0] == got.iloc[1]
    assert got.duplicated().sum() == 1


def test_blanks_are_not_a_format_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = rc.mdy_hm(pd.Series(["7/31/21 19:00", "", "   ", None]))
    assert got.notna().tolist() == [True, False, False, False]


def test_an_entirely_blank_column_does_not_raise():
    """Nothing parsed, but nothing was offered either."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = rc.mdy_hm(pd.Series(["", None]))
    assert got.isna().all()


# --------------------------------------------------------------------------- #
# The page and the parser, held together
# --------------------------------------------------------------------------- #

def test_every_date_format_data_md_advertises_actually_parses():
    """The defect was a disagreement between a document and the code, so the
    guard is on the disagreement, not on either side of it.

    Any `M/D/...` sample DATA.md shows must load.
    """
    import pathlib, re
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "DATA.md")
    text = doc.read_text(encoding="utf8")
    samples = re.findall(r"`(\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2})`", text)
    assert samples, "DATA.md should show at least one worked date"
    for s in samples:
        assert pd.notna(rc.mdy_hm(pd.Series([s])).iloc[0]), s


def test_data_md_no_longer_advertises_only_the_width_that_failed():
    import pathlib
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "DATA.md")
    text = doc.read_text(encoding="utf8")
    assert "M/D/YY H:MM" in text, "the width the record actually carries"
