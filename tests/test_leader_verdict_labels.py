"""A leader comparison that separates can separate in EITHER direction.

Both producers of `vs_leader` used to caption anything the interval
separated as "worse than leader", and the page returned no badge at all for
it, commented "clearly behind; the RMSE says so".

That was true while the leader was crowned on the same block it was then
measured on: nothing can beat the model that was picked for being best on
exactly these rows. Findings C5 and C6 moved selection onto the select
window and the verdicts onto the hold-out, and the first run afterwards put
three candidates 0.2 degC AHEAD of the leader with an interval nowhere near
zero -- all three captioned "worse than leader", and none of them badged.

`delta_vs_leader` is CANDIDATE minus LEADER in both halves, so the sign was
there the whole time; nothing read it.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from rashomon import uncertainty as unc

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# the label itself
# --------------------------------------------------------------------------- #

def test_a_separated_candidate_that_scored_lower_is_ahead():
    """The case that was captioned backwards."""
    v = {"delta_vs_leader": -0.199, "distinguishable": True}
    assert unc.verdict_label(v) == "better than leader"


def test_a_separated_candidate_that_scored_higher_is_behind():
    v = {"delta_vs_leader": 0.338, "distinguishable": True}
    assert unc.verdict_label(v) == "worse than leader"


def test_an_interval_that_straddles_zero_is_a_tie():
    v = {"delta_vs_leader": 0.019, "distinguishable": False}
    assert unc.verdict_label(v) == "INDISTINGUISHABLE"


def test_the_leader_is_named_as_the_leader():
    assert unc.verdict_label({"is_leader": True}) == "leader"


@pytest.mark.parametrize("v", [None, {}, {"delta_vs_leader": -1.0}])
def test_a_comparison_that_never_ran_says_so(v):
    """`None` is what the bootstrap returns below its shared-origin floor, and
    a candidate outside the compared top N carries no verdict at all. Neither
    may be rendered as a result."""
    assert unc.verdict_label(v) == "not compared"


def test_the_sign_is_the_only_thing_that_separates_the_two_verdicts():
    """Guards against a fix that hard-codes one direction again."""
    lo = unc.verdict_label({"delta_vs_leader": -1e-9, "distinguishable": True})
    hi = unc.verdict_label({"delta_vs_leader": +1e-9, "distinguishable": True})
    assert lo == "better than leader"
    assert hi == "worse than leader"


# --------------------------------------------------------------------------- #
# end to end, through the bootstrap that produces the field
# --------------------------------------------------------------------------- #

def _residuals(n_origins=120, leads=24, scale_leader=1.0, scale_cand=1.0,
               seed=0):
    """A paired set over shared (origin, valid_time) keys."""
    rng = np.random.default_rng(seed)
    origins, times, el, ec = [], [], [], []
    for i in range(n_origins):
        o = np.datetime64("2024-01-01T00") + np.timedelta64(12 * i, "h")
        for j in range(leads):
            origins.append(o)
            times.append(o + np.timedelta64(j + 1, "h"))
            e = rng.normal(0, 1.0)
            el.append(e * scale_leader)
            ec.append(e * scale_cand)
    return (np.array(origins), np.array(times),
            np.array(el, dtype="float64"), np.array(ec, dtype="float64"))


def test_a_genuinely_better_candidate_comes_back_ahead():
    """The end the old caption could not express."""
    o, t, el, ec = _residuals(scale_leader=1.4, scale_cand=1.0)
    v = unc.leader_verdicts_by_origin(
        {"lead": (o, t, el), "cand": (o, t, ec)}, "lead", draws=400, seed=1)
    got = unc.for_page(v, unit="origins")["cand"]
    assert got["delta_vs_leader"] < 0, "candidate scored lower than the leader"
    assert got["distinguishable"] is True
    assert unc.verdict_label(got) == "better than leader"


def test_a_genuinely_worse_candidate_still_comes_back_behind():
    o, t, el, ec = _residuals(scale_leader=1.0, scale_cand=1.4)
    v = unc.leader_verdicts_by_origin(
        {"lead": (o, t, el), "cand": (o, t, ec)}, "lead", draws=400, seed=1)
    got = unc.for_page(v, unit="origins")["cand"]
    assert got["delta_vs_leader"] > 0
    assert got["distinguishable"] is True
    assert unc.verdict_label(got) == "worse than leader"


def test_two_copies_of_one_model_are_a_tie_not_a_direction():
    o, t, el, ec = _residuals(scale_leader=1.0, scale_cand=1.0)
    v = unc.leader_verdicts_by_origin(
        {"lead": (o, t, el), "cand": (o, t, ec)}, "lead", draws=400, seed=1)
    got = unc.for_page(v, unit="origins")["cand"]
    assert got["delta_vs_leader"] == pytest.approx(0.0, abs=1e-12)
    assert got["distinguishable"] is False
    assert unc.verdict_label(got) == "INDISTINGUISHABLE"


# --------------------------------------------------------------------------- #
# the page, which had the same assumption written as a comment
# --------------------------------------------------------------------------- #

def _js(name):
    return (ROOT / "dashboard" / "src" / "js" / name).read_text(encoding="utf-8")


def test_the_page_consults_the_sign_before_it_decides_on_a_badge():
    """`10-util.js` must branch on `delta_vs_leader`, not on
    `distinguishable` alone."""
    src = _js("10-util.js")
    i = src.index("leaderVerdict")
    body = src[i:i + 2000]
    assert "delta_vs_leader" in body, (
        "the page decides a verdict without reading which way it points")


def test_the_page_no_longer_asserts_that_separated_means_behind():
    assert "clearly behind; the RMSE says so" not in _js("10-util.js"), (
        "the RMSE column is ordered on SELECT and the verdict is measured on "
        "the HOLD-OUT, so the RMSE does not say so")


def test_the_lead_plot_prints_the_verdict_it_was_given():
    """It used to hard-code "tied with leader" for whatever came back, so a
    second kind of verdict could not reach the legend."""
    src = _js("57-leadplot.js")
    assert 'vt.textContent = verdict.text;' in src
    assert re.search(r'vt\.textContent\s*=\s*"tied with leader"', src) is None


def test_the_ahead_badge_has_somewhere_to_get_its_colour():
    css = (ROOT / "dashboard" / "src" / "css" / "bench.css").read_text(
        encoding="utf-8")
    assert ".tag-ahead" in css
