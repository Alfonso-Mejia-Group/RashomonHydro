"""Intervals that keep the autocorrelation, and the paired leader test.

The property that matters is not that a bootstrap runs. It is that the
interval is WIDER than one computed as though the rows were independent,
because on this kind of record they are not, and an interval that forgets
that is confidently wrong rather than merely imprecise.
"""
from __future__ import annotations

import numpy as np
import pytest

from rashomon import uncertainty as unc


def ar1(n: int, rho: float, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Autocorrelated noise, like a residual series from an hourly record."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, scale, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + np.sqrt(1 - rho ** 2) * e[i]
    return out


# --------------------------------------------------------------------------- #
# The interval
# --------------------------------------------------------------------------- #

def test_block_bootstrap_reports_the_effective_sample_size():
    err = ar1(4000, 0.96, seed=1)
    out = unc.block_bootstrap(err, draws=400)
    assert out["n"] == 4000
    assert out["n_eff"] < 400, "autocorrelation must shrink the effective n"
    assert out["acf1"] > 0.9
    assert out["block"] > 10, "block length should follow the decorrelation time"


def test_a_more_correlated_series_gets_a_smaller_effective_n():
    low = unc.block_bootstrap(ar1(4000, 0.30, seed=2), draws=300)
    high = unc.block_bootstrap(ar1(4000, 0.96, seed=2), draws=300)
    assert high["n_eff"] < low["n_eff"] / 5


def test_the_block_interval_is_wider_than_an_iid_one():
    """THE property. An iid bootstrap on correlated rows is too narrow, and
    too narrow is the failure that makes noise look like a result."""
    err = ar1(4000, 0.96, seed=3)
    block = unc.block_bootstrap(err, draws=600)
    block_w = block["rmse_hi"] - block["rmse_lo"]

    rng = np.random.default_rng(0)
    sq = err ** 2
    iid = np.sqrt(sq[rng.integers(0, len(sq), size=(600, len(sq)))].mean(axis=1))
    iid_w = float(np.percentile(iid, 97.5) - np.percentile(iid, 2.5))

    assert block_w > 2 * iid_w, (
        f"block interval {block_w:.4f} is not meaningfully wider than the "
        f"iid one {iid_w:.4f}; the correlation is being ignored")


def test_too_short_a_series_returns_nothing_rather_than_a_number():
    assert unc.block_bootstrap(ar1(20, 0.5), draws=50) == {}


# --------------------------------------------------------------------------- #
# The paired leader test
# --------------------------------------------------------------------------- #

def _resid(n=3000, rho=0.95, seed=0, scale=1.0, shift=0.0):
    t = np.arange(n, dtype="int64")
    return t, ar1(n, rho, seed=seed, scale=scale) + shift


def test_a_model_is_not_distinguishable_from_itself():
    t, e = _resid()
    v = unc.leader_verdicts({"lead": (t, e), "same": (t, e.copy())},
                            "lead", draws=400)
    assert v["lead"] == {"is_leader": True}
    assert v["same"]["distinguishable"] is False
    assert v["same"]["delta_vs_leader"] == pytest.approx(0.0, abs=1e-9)


def test_a_clearly_worse_model_is_distinguishable():
    t, e = _resid(scale=1.0)
    _, bad = _resid(scale=3.0, seed=7)
    v = unc.leader_verdicts({"lead": (t, e), "bad": (t, bad)},
                            "lead", draws=400)
    assert v["bad"]["distinguishable"] is True
    assert v["bad"]["delta_vs_leader"] > 0, "worse model must have larger MSE"


def test_a_marginally_different_model_is_called_tied():
    """The case the whole exercise exists for: a visible gap in the point
    estimates that the evidence cannot support.

    The two series need INDEPENDENT noise. Scaling one copy of the other by
    1.02 makes the squared difference e^2 * (1.02^2 - 1), which is positive
    on every single row -- a perfectly systematic gap with no sign variation
    at all, and detectable at any sample size. That is not a marginal case,
    it is a certainty wearing a small number, and the first version of this
    test mistook one for the other.
    """
    t, e = _resid(seed=0)
    _, nearly = _resid(seed=99, scale=1.02)
    rmse_gap = float(np.sqrt((nearly ** 2).mean()) - np.sqrt((e ** 2).mean()))
    assert abs(rmse_gap) < 0.05, "fixture should differ only slightly"
    v = unc.leader_verdicts({"lead": (t, e), "nearly": (t, nearly)},
                            "lead", draws=600)
    assert v["nearly"]["distinguishable"] is False, (
        f"a {rmse_gap:+.4f} RMSE gap on autocorrelated data was called real")


def test_pairing_is_on_timestamps_not_position():
    """REGRESSION. Feature sets survive different dropna calls, so two
    candidates' error series are not the same rows -- 8,680 against 8,513 on
    this project's own bench. Pairing by position would difference unrelated
    hours and report a confident interval around nothing."""
    n = 3000
    t_full = np.arange(n, dtype="int64")
    e = ar1(n, 0.95, seed=0)

    # Same model, but its series is missing a block in the middle.
    keep = np.ones(n, dtype=bool)
    keep[1000:1200] = False
    t_short, e_short = t_full[keep], e[keep]

    v = unc.leader_verdicts({"lead": (t_full, e), "gappy": (t_short, e_short)},
                            "lead", draws=400)
    assert v["gappy"]["n_paired"] == int(keep.sum())
    # Identical errors on every paired row, so the difference is exactly zero.
    assert v["gappy"]["delta_vs_leader"] == pytest.approx(0.0, abs=1e-9)
    assert v["gappy"]["distinguishable"] is False


def test_too_little_overlap_yields_no_verdict():
    """Better to say nothing than to compare two models on twelve hours."""
    t, e = _resid(n=3000)
    v = unc.leader_verdicts({"lead": (t, e), "tiny": (t[:12], e[:12])},
                            "lead", draws=200)
    assert v["tiny"] is None


def test_summarise_counts_the_ties():
    t, e = _resid(seed=0)
    _, bad = _resid(scale=4.0, seed=9)
    v = unc.leader_verdicts({"lead": (t, e), "same": (t, e.copy()),
                             "bad": (t, bad)}, "lead", draws=300)
    text = unc.summarise(v)
    assert "1 of 2" in text and "NOT distinguishable" in text


def test_a_verdict_reports_how_much_evidence_it_rests_on():
    """A reader shown "tied" is entitled to know what the verdict cost.

    85 effective observations and 4,501 raw ones are different claims, and a
    chip reading "tied with leader" with no n behind it invites the stronger
    reading. The page prints these, so they have to be there.
    """
    t, e = _resid(seed=0)
    _, other = _resid(seed=21, scale=1.3)
    v = unc.leader_verdicts({"lead": (t, e), "other": (t, other)},
                            "lead", draws=400)
    got = v["other"]
    for key in ("delta_vs_leader", "lo", "hi", "distinguishable",
                "n_paired", "block", "n_eff"):
        assert key in got, f"verdict omits {key}"
    assert got["block"] > 1, "a block of 1 would be an iid bootstrap"
    assert got["n_eff"] == pytest.approx(got["n_paired"] / got["block"], rel=0.02)
    assert got["n_eff"] < got["n_paired"], "autocorrelation must cost something"


def test_the_page_shape_uses_the_keys_the_page_reads():
    """REGRESSION. `leader_verdicts` returns lo/hi/n_eff; the dashboard reads
    ci_lo/ci_hi/effective_n. Both spellings were live at once -- the forecast
    script translated, the manifest runner wrote the raw dict -- so an example
    bench carried verdicts whose tooltip read "95% CI [undefined, undefined]".

    The chip still rendered, which is why it lasted: the verdict was right and
    only its explanation was missing, so nothing looked broken without
    hovering.
    """
    t, e = _resid(seed=0)
    _, other = _resid(seed=31, scale=1.4)
    raw = unc.leader_verdicts({"lead": (t, e), "other": (t, other),
                               "tiny": (t[:5], e[:5])}, "lead", draws=300)
    page = unc.for_page(raw, unit="hours")

    assert page["lead"] == {"is_leader": True}
    assert page["tiny"] is None, "no trace, no verdict -- not an empty dict"
    got = page["other"]
    for key in ("ci_lo", "ci_hi", "effective_n", "unit", "distinguishable",
                "delta_vs_leader", "n_paired", "block_rows"):
        assert key in got, f"page shape omits {key}"
    assert got["unit"] == "hours"
    # The values must survive the rename, not merely the keys.
    assert got["ci_lo"] == raw["other"]["lo"]
    assert got["ci_hi"] == raw["other"]["hi"]
    assert got["effective_n"] == raw["other"]["n_eff"]
    # And no raw spelling may leak through, or the two drift apart again.
    assert not {"lo", "hi", "n_eff"} & set(got)


# --------------------------------------------------------------------------- #
# The forecast half: the unit resampled is the ORIGIN, not the row
# --------------------------------------------------------------------------- #

def _runs(lead_err: np.ndarray, cand_err: np.ndarray, by_row: bool = False):
    """Two models' backtest rows as (origins, valid_times, errors).

    Arrays come in shaped (n_origins, n_leads). `by_row` relabels every lead
    as its own origin, which is the counterfactual the grouping exists to
    rule out.
    """
    n_o, n_l = lead_err.shape
    origin = np.repeat(np.arange(n_o), n_l)
    # Overlapping valid times across origins, as a rolling horizon really
    # produces -- the key is (origin, valid_time), so they do not collide.
    time = np.tile(np.arange(n_l), n_o) + origin * 6
    if by_row:
        origin = np.arange(n_o * n_l)
        time = origin
    return {"lead": (origin, time, lead_err.ravel()),
            "cand": (origin, time, cand_err.ravel())}


def _tied_pair(seed: int = 5, n_o: int = 120, n_l: int = 24):
    """Two forecasts of equal skill, each wrong in its own correlated way."""
    rng = np.random.default_rng(seed)
    lead = rng.normal(0, 1, (n_o, n_l))
    # A per-ORIGIN component plus per-lead noise, scaled to unit variance so
    # the two models are genuinely equal rather than merely close.
    shared = rng.normal(0, 0.3, (n_o, 1))
    cand = shared + rng.normal(0, np.sqrt(1 - 0.09), (n_o, n_l))
    return lead, cand


def test_an_origin_is_resampled_whole_not_lead_by_lead():
    """The property this function exists for.

    One forecast that goes wrong goes wrong across its horizon: here 15% of
    issues are badly off at every lead. That is fifteen mistakes in a hundred
    issues, not three hundred and sixty in two thousand eight hundred, and
    the interval has to count them the way they happened.
    """
    rng = np.random.default_rng(3)
    lead = rng.normal(0, 1, (120, 24))
    cand = lead.copy()
    cand[rng.random(120) < 0.15] *= 3.0          # whole issues, all leads

    grouped = unc.leader_verdicts_by_origin(
        _runs(lead, cand), "lead", draws=600)["cand"]
    rowwise = unc.leader_verdicts_by_origin(
        _runs(lead, cand, by_row=True), "lead", draws=600)["cand"]

    wide = grouped["hi"] - grouped["lo"]
    narrow = rowwise["hi"] - rowwise["lo"]
    assert wide > narrow, (
        f"resampling whole origins must widen the interval: "
        f"{wide:.4f} against {narrow:.4f}")
    # The margin used to be 2x and is now about 1.2x, because the block
    # length now comes from the integrated autocorrelation rather than the
    # lag-1 correlation. Run row-wise, the ACT SEES the runs of twenty-four
    # rows that share an issue and lengthens the block to cover them, so the
    # naive framing is no longer badly under-dispersed -- it is merely worse.
    # The old 2x margin measured how broken the row-wise case was, not how
    # right the grouped one is. What still separates them cleanly is the
    # evidence each claims to hold.
    assert grouped["n_eff"] < rowwise["n_eff"] / 2, (
        f"whole origins must claim less independent evidence: "
        f"{grouped['n_eff']} against {rowwise['n_eff']}")
    assert grouped["n_paired"] == 120, "the unit counted is the origin"
    assert grouped["n_rows"] == 2880, "every lead still carries its evidence"


def test_two_forecasts_of_equal_skill_are_tied():
    lead, cand = _tied_pair()
    v = unc.leader_verdicts_by_origin(_runs(lead, cand), "lead", draws=600)["cand"]
    assert v["distinguishable"] is False
    assert v["lo"] < 0 < v["hi"]


def test_a_clearly_worse_forecast_is_distinguishable():
    rng = np.random.default_rng(5)
    lead = rng.normal(0, 1, (120, 24))
    v = unc.leader_verdicts_by_origin(
        _runs(lead, lead + 1.5), "lead", draws=600)["cand"]
    assert v["distinguishable"] is True
    assert v["lo"] > 0, "the candidate is worse, so the difference is positive"


def test_it_pairs_before_it_resamples():
    """Rows the leader never scored cannot enter the comparison.

    The generic backtest lets each architecture drop the rows it personally
    cannot use, so a candidate may hold (origin, lead) cells the leader does
    not. Scoring those would compare one model's hours against another's.
    """
    lead, cand = _tied_pair(seed=7)
    runs = _runs(lead, cand)
    o, t, e = runs["cand"]
    padded = dict(runs)
    # Twenty origins the leader never issued, and flawless ones at that.
    padded["cand"] = (np.r_[o, 900 + np.arange(20)],
                      np.r_[t, 9000 + np.arange(20)],
                      np.r_[e, np.zeros(20)])

    plain = unc.leader_verdicts_by_origin(runs, "lead", draws=400)["cand"]
    extra = unc.leader_verdicts_by_origin(padded, "lead", draws=400)["cand"]
    assert extra == plain, "unpaired rows must not move the verdict at all"


def test_too_few_shared_origins_yields_no_verdict():
    lead, cand = _tied_pair(n_o=30)
    out = unc.leader_verdicts_by_origin(_runs(lead, cand), "lead", draws=200)
    assert out["cand"] is None, "30 origins is not a comparison"


def test_the_leader_marks_itself_and_an_absent_one_yields_nothing():
    lead, cand = _tied_pair()
    runs = _runs(lead, cand)
    out = unc.leader_verdicts_by_origin(runs, "lead", draws=200)
    assert out["lead"] == {"is_leader": True}
    assert unc.leader_verdicts_by_origin(runs, "nobody") == {}


def test_the_forecast_verdict_reaches_the_page_as_origins():
    """One translation for both halves, carrying the unit it was measured in.

    "effective n ~ 85" is a different claim from 85 forecasts than from 85
    hours, so the page is told which rather than left to assume.
    """
    lead, cand = _tied_pair(seed=11)
    raw = unc.leader_verdicts_by_origin(_runs(lead, cand), "lead", draws=400)
    page = unc.for_page(raw, unit="origins")["cand"]
    assert page["unit"] == "origins"
    assert page["ci_lo"] == raw["cand"]["lo"]
    assert page["ci_hi"] == raw["cand"]["hi"]
    assert page["effective_n"] == raw["cand"]["n_eff"]
    assert page["n_paired"] == raw["cand"]["n_paired"]
    assert not {"lo", "hi", "n_eff"} & set(page), "no raw spelling may leak"

# --------------------------------------------------------------------------
# Null calibration.
#
# Every test above asks whether the verdict is right when the models really
# differ. None asked the opposite question, and that is where this failed: with
# candidates that are genuinely equal, a 95% interval should call about 5% of
# them "distinguishable", and these called 10-48%.
#
# Two causes, both fixed. The block length came from the LAG-1 correlation
# alone, which assumes AR(1) decay; a difference of two error series has a
# slower tail, so the block came out shorter than the correlation it had to
# span and the forecast half resampled at a block of 2.5 against an ACT of
# 5.1. And the callers chose the leader on the same hold-out the verdicts were
# measured on, which biases every gap to it upward.
#
# These tests are deliberately loose. The point is not to pin a rate to the
# decimal on 40 replicates -- that number has its own sampling error -- but to
# catch the order-of-magnitude regression that was actually there.
# --------------------------------------------------------------------------

def _equal_candidates(K, n, rho, seed, share=0.6):
    """K candidates drawn from one law, so every pair is a true null."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    shared = ar1(n, rho, seed=int(rng.integers(1 << 30)))
    return {f"m{i}": (t, np.sqrt(share) * shared
                      + np.sqrt(1 - share) * ar1(
                          n, rho, seed=int(rng.integers(1 << 30))))
            for i in range(K)}


def _false_positive_rate(bench_fn, verdict_fn, reps, leader):
    calls = hits = 0
    for r in range(reps):
        bench = bench_fn(r)
        lead = leader(bench)
        for mid, v in verdict_fn(bench, lead, draws=800, seed=r).items():
            if not v or v.get("is_leader"):
                continue
            calls += 1
            hits += bool(v["distinguishable"])
    return hits / max(calls, 1)


@pytest.mark.parametrize("K", [5, 10])
def test_equal_models_are_rarely_called_apart(K):
    """The nominal rate is 5%, and this does NOT reach it.

    Measured: about 10% on 4,000 paired hours, against 10-13% before the block
    length was fixed and 42-48% on the forecast half. The threshold is set to
    catch that order of regression, not to certify 5% -- the residual
    over-confidence is a small-sample property of the block bootstrap and it
    shrinks as the record grows (on a forecast null it runs at 12.5% over 240
    origins, 2.5% over 480). Asserting 0.05 here would fail honestly today and
    teach whoever hits it to raise the number, which is worse than saying
    plainly what the method delivers.
    """
    rate = _false_positive_rate(
        lambda r: _equal_candidates(K, 4000, 0.96, 100 + r),
        unc.leader_verdicts, reps=25, leader=lambda b: "m0")
    assert rate <= 0.20, f"false 'distinguishable' rate {rate:.1%}, want ~5%"


def test_the_block_spans_the_correlation_it_is_meant_to_keep():
    """A block shorter than the ACT resamples the dependence away.

    This is the defect itself, not a proxy for it: the forecast half ran at a
    block of 2.5 against an ACT of 5.1 and produced intervals barely half the
    width they needed.
    """
    bench = _equal_candidates(2, 2000, 0.95, 7)
    v = unc.leader_verdicts(bench, "m0", draws=800, seed=0)["m1"]
    d = bench["m1"][1] ** 2 - bench["m0"][1] ** 2
    assert v["block"] >= unc._act(d), (
        f"block {v['block']} is shorter than the correlation time "
        f"{unc._act(d):.1f} it has to span")


def test_an_uncorrelated_series_is_not_charged_for_correlation():
    """The floor is a floor, not a tax: white noise must not report a long
    correlation time and throw away the evidence it really has."""
    d = np.random.default_rng(0).normal(size=4000)
    assert unc._act(d) < 2.0


def test_a_strongly_correlated_series_reports_a_long_correlation_time():
    assert unc._act(ar1(4000, 0.9, seed=1)) > 5.0


def test_picking_the_leader_on_the_test_data_inflates_the_rate():
    """Why the callers choose the leader on SELECT.

    Nothing here is wrong with the interval; the bias is in choosing the
    comparator as the winner of the same noisy sample. This pins the effect so
    that a caller which drifts back to hold-out selection has somewhere to
    fail.
    """
    bench_fn = lambda r: _equal_candidates(10, 2000, 0.95, 300 + r)
    pre = _false_positive_rate(bench_fn, unc.leader_verdicts, 12,
                               leader=lambda b: "m0")
    post = _false_positive_rate(
        bench_fn, unc.leader_verdicts, 12,
        leader=lambda b: min(b, key=lambda m: float(np.mean(b[m][1] ** 2))))
    assert post > pre * 1.5, (
        f"expected selection on the test window to inflate the rate; "
        f"pre-specified {pre:.1%}, argmax {post:.1%}")
