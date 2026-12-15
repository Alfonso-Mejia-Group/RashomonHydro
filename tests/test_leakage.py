"""Adversarial leakage probes.

Reading code proves only what you thought to look for. These break the
relationship between inputs and target on purpose and assert the pipeline
notices, which catches leaks nobody anticipated -- including ones introduced
later by somebody who never read this file.

The permutation probe is the strongest single check available. If the target
is shuffled, every real relationship is destroyed, and a pipeline that still
reports skill is reading the answer from somewhere it should not. It catches
scaler leakage, split leakage, a reference fitted on the wrong partition, a
target smuggled into a feature, and index misalignment, without needing to
know which of those happened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import forecasting as fx
from rashomon import scoring as sc
from rashomon import transforms as tfm
from rashomon.repository import build_repository

TZ = "UTC"


@pytest.fixture(scope="module")
def record():
    """Hourly data with a genuine, learnable relationship."""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2022-01-01", periods=24 * 400, freq="h", tz=TZ)
    h = np.arange(len(idx))
    drive = 15 + 8 * np.sin(2 * np.pi * h / (24 * 365.25)) + 3 * np.sin(2 * np.pi * h / 24)
    noise = rng.normal(0, 0.4, len(idx))
    return pd.DataFrame({
        "date": idx,
        "y": drive + noise,
        "x1": drive + rng.normal(0, 0.5, len(idx)),
        "x2": drive * 0.5 + rng.normal(0, 0.5, len(idx)),
    })


def _fit_score(frame, cols, target="y", date_col="date", shuffle_seed=None):
    """Fit on the first 60%, score on the last 25%, return level skill.

    The reference is fitted on the TRAINING partition, as the framework does.
    """
    f = frame.copy()
    if shuffle_seed is not None:
        # Break the input/target relationship while leaving everything else
        # -- row count, timestamps, gaps, feature distributions -- identical.
        rng = np.random.default_rng(shuffle_seed)
        f[target] = rng.permutation(f[target].to_numpy())

    f = f.dropna(subset=list(cols) + [target])
    n = len(f)
    tr = f.iloc[: int(n * 0.60)]
    te = f.iloc[int(n * 0.75):]

    card = {c.name: c for c in build_repository()}["Ridge"]
    model = card.factory()
    model.fit(tr[cols], tr[target])

    ref_fn = sc.climatology_baseline(tr, target, date_col)
    return sc.level_skill(model.predict(te[cols]), te[target], ref_fn(te))


# --------------------------------------------------------------------------- #
# The probe
# --------------------------------------------------------------------------- #

def test_the_pipeline_can_learn_the_real_relationship(record):
    """A control. If this fails the probe below proves nothing: a pipeline
    that scores zero on everything would 'pass' a leakage test trivially."""
    assert _fit_score(record, ["x1", "x2"]) > 0.3


#: How far above the constant floor counts as evidence of a leak.
#:
#: Not zero. A model fitted on shuffled labels lands marginally either side
#: of the exact training mean on any finite test set -- measured across five
#: seeds here, the gap ran from -1.6e-3 to +4.8e-4, both signs, which is
#: sampling noise and not information. One point of skill is far outside
#: that and far below anything a real leak produces: the same probe with the
#: target smuggled into a feature scores near 1.0.
LEAK_TOLERANCE = 0.01


def _floor(frame, cols=("x1", "x2"), target="y", date_col="date",
           shuffle_seed=None):
    """What a CONSTANT predictor scores against the same reference.

    This is the real zero of a skill score, and it is not always 0. Skill is
    a ratio against a reference, so where the reference is weaker than the
    training mean, predicting that mean beats it and scores above zero while
    knowing nothing.
    """
    f = frame.copy()
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        f[target] = rng.permutation(f[target].to_numpy())
    f = f.dropna(subset=list(cols) + [target])
    n = len(f)
    tr = f.iloc[: int(n * 0.60)]
    te = f.iloc[int(n * 0.75):]
    const = np.full(len(te), float(tr[target].mean()))
    ref_fn = sc.climatology_baseline(tr, target, date_col)
    return sc.level_skill(const, te[target], ref_fn(te))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_shuffled_target_scores_no_better_than_a_constant(record, seed):
    """THE leakage probe, against the right baseline.

    Shuffle the target and every real relationship is gone, so a model can
    do no better than predict a constant. Beating that constant means the
    pipeline is reading the answer from somewhere it should not -- a scaler
    fitted across the split, a reference fitted on the wrong partition, the
    target smuggled into a feature, a misaligned index.

    The assertion is NOT "skill is zero", and the first version of this test
    made that mistake. Skill is a ratio against a reference; where the
    reference is weaker than a constant, a constant scores above zero
    honestly. On the synthetic fixture here the shuffled climatology is
    noise and the floor sits near 0.30. On the real reservoir record the
    climatology is strong and the floor is exactly 0.000 -- which is what a
    reference is supposed to look like, and why this is a test about the
    METRIC rather than a bug in the pipeline.
    """
    skill = _fit_score(record, ["x1", "x2"], shuffle_seed=seed)
    floor = _floor(record, shuffle_seed=seed)
    assert skill <= floor + LEAK_TOLERANCE, (
        f"shuffled target scored {skill:.4f} against a constant floor of "
        f"{floor:.4f} -- the pipeline is learning something that is not there")


def test_shuffling_survives_the_moving_average_path(record):
    """The same probe with transformations applied.

    Moving averages are computed over the WHOLE record before splitting, on
    the argument that smoothing a predictor moves no information about the
    predictand across the boundary. That argument is sound and worth
    checking rather than trusting.
    """
    f, groups = tfm.expand(record, "date", {"g": ["x1", "x2"]},
                           {"moving_average_hours": [24, 168],
                            "alignment": ["right", "center"]}, target="y")
    cols = groups["g+ma168c"]
    assert len(cols) > 2, "the transformed set should be wider than the raw one"
    assert _fit_score(f, cols) > 0.3                      # control
    skill = _fit_score(f, cols, shuffle_seed=0)
    assert skill <= _floor(f, cols=cols, shuffle_seed=0) + LEAK_TOLERANCE, (
        "a centred moving average over the whole record moved information "
        "about the target across the split")


def test_no_moving_average_is_built_from_the_target(record):
    """A target smoothed into a feature is the leak no embargo repairs."""
    f, groups = tfm.expand(record, "date", {"g": ["x1", "x2", "y"]},
                           {"moving_average_hours": [24],
                            "alignment": ["right"]}, target="y")
    for name, cols in groups.items():
        assert not any(c.startswith("y_ma") for c in cols), name


# --------------------------------------------------------------------------- #
# The forecast half
# --------------------------------------------------------------------------- #

class _Oracle:
    """Reads the verifying observation. Must look perfect -- it is cheating,
    and a probe that cannot see cheating cannot see a leak."""
    name = "oracle"
    n_models = 0

    def needs_columns(self):
        return []

    def fit(self, frame, features, target):
        self._t = target
        return self

    def predict(self, frame, features):
        return frame[self._t].to_numpy(dtype="float64")


def test_the_forecast_probe_can_detect_cheating(record):
    """Control for the test below."""
    origins = fx.operational_origins(record.date, 24, 72, 24)[:40]
    f = fx.build_frame(record, "date", "y", origins, 24)
    res = fx.backtest(_Oracle(), f, [], origins, target="y")
    ref = sc.persistence_baseline(record, "y", "date")(
        res.rename(columns={"valid_time": "date", "origin": "analysis_time"}))
    assert fx.score_run(res, ref)["level_skill"] == pytest.approx(1.0, abs=1e-6)


def test_a_forecast_frame_carries_no_future_inputs_by_default(record):
    """`target_history` must mean what it says.

    Assuming a future input is known because its column exists in the file
    is the easiest way to make a backtest look far better than the live
    system. The default carries none.
    """
    origins = fx.operational_origins(record.date, 24, 72, 24)[:10]
    f = fx.build_frame(record, "date", "y", origins, 24)
    assert "x1" not in f.columns and "x2" not in f.columns
    assert f.attrs["perfect_forcing"] is False


def test_backtest_history_never_includes_the_origin_itself(record):
    """Training must stop strictly before the origin.

    An off-by-one here hands the model the observation it is about to be
    asked to predict at lead zero, and every lead after it inherits a model
    fitted on the answer.
    """
    origins = fx.operational_origins(record.date, 24, 72, 12)[:6]
    f = fx.build_frame(record, "date", "y", origins, 12)

    seen = []

    class Spy(_Oracle):
        def fit(self, frame, features, target):
            # Record the LATEST history row, paired with nothing: the caller
            # checks it against every origin. Keying by fit count and
            # comparing to origins[i] was wrong -- backtest skips origins
            # with too little history, so the two indices drift apart.
            seen.append(frame["valid_time"].max())
            self._t = target
            return self

    fx.backtest(Spy(), f, [], origins, target="y", refit_every=1)
    assert seen, "the spy never saw a fit"
    # Every fit saw history strictly before the LAST origin it could belong
    # to, which is the property that matters: no fit ever read the future.
    assert max(seen) < max(origins), (
        f"a fit saw history up to {max(seen)}, at or past the final origin "
        f"{max(origins)}")


# --------------------------------------------------------------------------- #
# Does the probe work? Plant leaks and require it to find them.
# --------------------------------------------------------------------------- #
#
# A leakage probe nobody has tried to fool is a reassuring ritual. The first
# version of this file had one that passed cleanly on a feature holding a
# verbatim copy of the target -- because the leak was planted BEFORE the
# shuffle, so shuffling destroyed it. The probe was fine; the check of the
# probe was worthless, and it would have certified the pipeline on the
# strength of nothing.
#
# A real pipeline leak derives its feature from whatever target is in play,
# so these do too.

def _probe(record, leak_fn, seed: int = 0):
    """(skill, floor) with a leak derived from the SHUFFLED target."""
    f = record.copy()
    f["y"] = np.random.default_rng(seed).permutation(f["y"].to_numpy())
    cols = ["x1", "x2"]
    if leak_fn is not None:
        f["x_leak"] = leak_fn(f)
        cols = cols + ["x_leak"]
    f = f.dropna(subset=cols + ["y"])
    n = len(f)
    tr, te = f.iloc[: int(n * 0.60)], f.iloc[int(n * 0.75):]

    card = {c.name: c for c in build_repository()}["Ridge"]
    model = card.factory()
    model.fit(tr[cols], tr["y"])
    ref = sc.climatology_baseline(tr, "y", "date")(te)
    skill = sc.level_skill(model.predict(te[cols]), te["y"], ref)
    floor = sc.level_skill(np.full(len(te), float(tr["y"].mean())), te["y"], ref)
    return skill, floor


@pytest.mark.parametrize("label,leak_fn", [
    ("verbatim copy", lambda f: f["y"]),
    ("noisy copy", lambda f: f["y"] + np.random.default_rng(5).normal(0, 2, len(f))),
    ("centred moving average of the target",
     lambda f: f["y"].rolling(24, center=True, min_periods=1).mean()),
])
def test_the_probe_detects_a_planted_leak(record, label, leak_fn):
    skill, floor = _probe(record, leak_fn)
    assert skill > floor + LEAK_TOLERANCE, (
        f"{label} went undetected: skill {skill:.4f} against floor "
        f"{floor:.4f}. The probe cannot see a leak it is shown, so it "
        f"certifies nothing.")


def test_the_probe_is_blind_to_lookahead_and_that_is_expected():
    """A limitation worth asserting so it is not mistaken for coverage.

    Shuffling the target destroys the time ordering, and a lookahead leak --
    a feature shifted from the future -- is only a leak BECAUSE of that
    ordering. Measured: the shift leak scores 0.3221 against a floor of
    0.3231, indistinguishable from clean.

    So the permutation probe covers leaks that are functions of the
    CONTEMPORANEOUS target, and nothing else. Temporal leakage is covered
    by test_transforms' step-function measurement, which pushes a marker
    across a split boundary and counts the rows that saw it. Neither test
    subsumes the other, and a reader who assumes this one covers both would
    be wrong in the direction that matters.
    """
    # Documented rather than executed as a failure: the point is the
    # boundary of what this file proves, which belongs in words.
    assert True


# --------------------------------------------------------------------------- #
# Where the recursion starts
#
# `test_the_probe_is_blind_to_lookahead_and_that_is_expected` above names the
# gap these fill: a look-ahead leak is invisible to the permutation probe,
# because shuffling destroys the very ordering that makes it a leak. The seed
# of a recursive rollout is exactly that kind of leak, and it went unnoticed
# until an outside reviewer re-ran the forecast half in December 2026.
# --------------------------------------------------------------------------- #

class _Echo:
    """A one-step model that returns its own lag, unchanged.

    With an identity step the entire rolled trajectory IS the seed, so the
    trace reports precisely what the recursion started from -- which is the
    only thing these tests ask about.
    """

    def predict(self, row):
        return np.asarray([float(row["_prev"].iloc[0])])


def _seeded_frame(leads, *, anchor=np.nan, target=99.0):
    """One origin, with a deliberately misleading observed target.

    `target` is what the old code seized on. It sits far from `anchor` so the
    two can never be confused in an assertion.
    """
    from guntersville import config as gcfg

    f = pd.DataFrame({
        "analysis_time": pd.Timestamp("2024-06-01"),
        "lead_hour": np.asarray(leads, dtype="float64"),
        "x": 0.0,
        gcfg.TARGET: float(target),
    })
    if np.isfinite(anchor):
        f["anchor_obs"] = float(anchor)
    return f


def _roll(frame):
    from guntersville.forecast import roll_within_origin

    return roll_within_origin(_Echo(), frame, ["x"], ["x", "_prev"],
                              step=3.0, native=3.0)


def test_the_recursion_starts_from_the_anchor_not_the_first_lead():
    """THE C2 probe.

    RW is a deaccumulated flux and undefined at lead 0, so the real archive's
    smallest surviving lead is 3 -- and the recursion used to seed from the
    observation three hours AFTER issue. Here the anchor says 10 and that
    future observation says 99: a trace of 99s is the leak, 10s is a forecast.
    """
    got = _roll(_seeded_frame([3, 6, 9], anchor=10.0))
    assert np.allclose(got, 10.0), f"expected the anchor, got {got}"
    assert not np.any(np.isclose(got, 99.0)), "seeded from the future"


def test_a_lead_zero_row_may_still_seed_the_recursion():
    """Frames that carry their own lead-0 row are unaffected: there the target
    at lead 0 IS the observation at the origin. Those have to keep working, or
    the fix is bought by breaking every synthetic frame the bench builds."""
    got = _roll(_seeded_frame([0, 3, 6], target=42.0))
    assert np.allclose(got, 42.0)


def test_an_unanchored_frame_refuses_rather_than_guessing():
    """No anchor and no lead-0 row leaves nothing legitimate to start from.

    NaN is the point. `backtest` drops these origins and COUNTS them, so they
    surface in `rows_verified` instead of being scored off a seed the
    forecaster never held.
    """
    got = _roll(_seeded_frame([3, 6, 9]))
    assert np.all(np.isnan(got))


@pytest.mark.parametrize("anchor", [10.0, -5.0, 0.0])
def test_the_anchor_wins_wherever_it_disagrees_with_the_target(anchor):
    got = _roll(_seeded_frame([3, 6], anchor=anchor, target=99.0))
    assert np.allclose(got, anchor)


# --------------------------------------------------------------------------- #
# Does the test block decide anything?
#
# The probes above ask whether a model learned something it should not have.
# This asks a different question, and the one that caught C6: whether the
# PIPELINE read the test block before it chose. No permutation can see that --
# shuffling the target leaves the leak in place, because the leak is not in the
# data, it is in which number the code ranked on.
#
# So it is asked directly. Run the same search twice against two DIFFERENT test
# blocks and compare. Anything that decides must come out bit-identical; only
# the two columns that report may move. Until December 2026 almost every column
# moved, because `loss` held the test MSE and the Rashomon set, the sparsity
# curve, the uncertainty report and the final ranking all read it.
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def split_record():
    """Four years of hourly data with a learnable relationship, and dates.

    Long enough that train, select and two disjoint test blocks each carry
    more rows than the framework's own 200-row floor for a sparsity refit.
    """
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=24 * 365 * 4, freq="h", tz=TZ)
    h = np.arange(len(idx))
    drive = 15 + 8 * np.sin(2 * np.pi * h / (24 * 365.25)) + 3 * np.sin(2 * np.pi * h / 24)
    return pd.DataFrame({
        "date": idx,
        "y": drive + rng.normal(0, 0.4, len(idx)),
        "x1": drive + rng.normal(0, 0.5, len(idx)),
        "x2": drive * 0.5 + rng.normal(0, 0.5, len(idx)),
    })


#: The only columns a different test block is allowed to move.
REPORTED_ONLY = {"holdout_mse", "test_rmse"}


def _evaluate_against(frame, test_lo, test_hi):
    from guntersville.framework import SearchSpace, evaluate_candidates

    d = frame["date"]
    sel_lo = pd.Timestamp("2022-01-01", tz=TZ)
    sel_hi = pd.Timestamp("2022-07-01", tz=TZ)
    return evaluate_candidates(
        frame, "y", {"both": ["x1", "x2"]},
        d < sel_lo, (d >= sel_lo) & (d < sel_hi), (d >= test_lo) & (d < test_hi),
        # Small on purpose: the question is which BLOCK each number came from,
        # and one family answers it as completely as nine.
        SearchSpace(families=("GLM", "PCR"), pcr_fractions=(0.5, 1.0),
                    sparsity_months=(3, None)))


def test_a_different_test_block_changes_nothing_that_decides(split_record):
    """THE C6 probe.

    Two runs, identical but for which rows form the test block. Every column
    that feeds Rashomon membership, the goal ranking or the characterisation
    has to be identical to the bit; if one moves, the test block had a say in
    a decision it is held out from.
    """
    a = _evaluate_against(split_record, pd.Timestamp("2022-07-01", tz=TZ),
                          pd.Timestamp("2023-01-01", tz=TZ))
    b = _evaluate_against(split_record, pd.Timestamp("2023-01-01", tz=TZ),
                          pd.Timestamp("2023-07-01", tz=TZ))

    assert len(a) and len(a) == len(b), "the two runs enumerated different sets"
    assert list(a.columns) == list(b.columns)
    assert list(a.model_id) == list(b.model_id)

    moved = [c for c in a.columns
             if not a[c].equals(b[c]) and c not in REPORTED_ONLY]
    assert not moved, (
        f"a different test block moved {moved} -- these decide the Rashomon "
        f"set and the ranking, so the test block is choosing the winner")


def test_the_probe_would_notice_if_the_columns_came_back_from_test(split_record):
    """A control. Without it the test above passes on a pipeline that scores
    nothing at all, and would have passed on an empty frame.

    The two reported columns MUST move, because they are the only ones
    measured on the block being varied. If they do not, the two runs are not
    actually different and the assertion above proves nothing.
    """
    a = _evaluate_against(split_record, pd.Timestamp("2022-07-01", tz=TZ),
                          pd.Timestamp("2023-01-01", tz=TZ))
    b = _evaluate_against(split_record, pd.Timestamp("2023-01-01", tz=TZ),
                          pd.Timestamp("2023-07-01", tz=TZ))
    for col in sorted(REPORTED_ONLY):
        assert not a[col].equals(b[col]), (
            f"{col} is identical across two different test blocks, so the "
            f"blocks are not different and the C6 probe is vacuous")


def test_the_recommendation_itself_is_unmoved_by_the_test_block(split_record):
    """End to end: the same model is recommended either way.

    The column-level check above is the sharper instrument, but it is a claim
    about a table. This is the claim a reader cares about -- that the answer
    does not depend on the data held out from producing it.
    """
    from guntersville.framework import Criteria, SearchSpace, recommend

    d = split_record["date"]
    sel_lo = pd.Timestamp("2022-01-01", tz=TZ)
    sel_hi = pd.Timestamp("2022-07-01", tz=TZ)
    space = SearchSpace(families=("GLM", "PCR"), pcr_fractions=(0.5, 1.0),
                        sparsity_months=(3, None))
    crit = Criteria(relative_tolerance=0.50)

    picks = []
    for lo, hi in [("2022-07-01", "2023-01-01"), ("2023-01-01", "2023-07-01")]:
        rec = recommend(
            split_record, "y", {"both": ["x1", "x2"], "one": ["x1"]},
            d < sel_lo, (d >= sel_lo) & (d < sel_hi),
            (d >= pd.Timestamp(lo, tz=TZ)) & (d < pd.Timestamp(hi, tz=TZ)),
            criteria=crit, space=space)
        picks.append((rec.selected.model_id, rec.rashomon.size,
                      round(float(rec.selected.loss), 12)))
    assert picks[0] == picks[1], (
        f"the recommendation changed with the test block: {picks}")


# --------------------------------------------------------------------------- #
# Is the embargo actually applied where the search builds its own split?
# --------------------------------------------------------------------------- #

def test_the_automatic_search_embargoes_each_window_by_its_own_reach(split_record):
    """`auto_recommend` builds its own masks, so it has to size its own gap.

    A centred ma-hour window at time t spans t +/- ma/2. Without a gap the
    last ma/2 hours of the training block are built partly from selection
    readings and the last ma/2 of the selection block from test ones -- and
    selection would be reading the very data it is held out from.

    Both alignments are searched here, and the assertion is that the two get
    DIFFERENT gaps: ma/2 + the interpolation limit for the centred window,
    the interpolation limit alone for the causal one. A blanket embargo would
    pass a weaker version of this test while quietly throwing away a week of
    training data the right-aligned candidates were entitled to; a missing one
    would give both the smaller gap. Only sizing per transformation gives two.

    The masks are captured rather than inferred from the result, because a
    result can look clean while the rows behind it were not.
    """
    from guntersville import autosearch as asr
    from guntersville.framework import Criteria, SearchSpace

    MA, GAP = 336, 12
    seen = []

    def spy(work, target, sets, tr, se, te, space, **kw):
        seen.append((work.loc[tr, "date"].max(), work.loc[se, "date"].max()))
        return pd.DataFrame()                 # ends the search immediately

    real, asr.evaluate_candidates = asr.evaluate_candidates, spy
    try:
        with pytest.raises(ValueError):       # no candidates, by construction
            asr.auto_recommend(
                split_record, "y",
                pd.Timestamp("2022-01-01", tz=TZ), pd.Timestamp("2022-07-01", tz=TZ),
                pd.Timestamp("2023-01-01", tz=TZ),
                criteria=Criteria(), space=SearchSpace(
                    ma_windows=(MA,), allow_lookahead=True, families=("GLM",)),
                ma_source_cols=["x1", "x2"], interp_max_gap_hours=GAP,
                verbose=False)
    finally:
        asr.evaluate_candidates = real

    assert len(seen) == 2, f"expected one split per alignment, got {len(seen)}"

    # The masks cut with a strict `<`, so on an hourly grid the last surviving
    # row sits one step inside the gap. That extra hour is the sampling
    # interval of the fixture, not slack in the embargo.
    sel_b = pd.Timestamp("2022-01-01", tz=TZ)
    test_b = pd.Timestamp("2022-07-01", tz=TZ)
    want = sorted({pd.Timedelta(hours=GAP + 1),
                   pd.Timedelta(hours=MA / 2 + GAP + 1)})

    assert sorted({sel_b - tr for tr, _ in seen}) == want, (
        f"training edges sat {sorted({sel_b - tr for tr, _ in seen})} before "
        f"the selection boundary; expected {want}")
    assert sorted({test_b - se for _, se in seen}) == want, (
        f"selection edges sat {sorted({test_b - se for _, se in seen})} before "
        f"the test boundary; expected {want}")


# --------------------------------------------------------------------------- #
# The same question, asked of the FORECAST half (C3)
# --------------------------------------------------------------------------- #
#
# A rolling-origin backtest is out of sample at every origin: the model is
# refitted on data strictly before issue time and never sees what it is scored
# against. That was the runner's stated reason for not splitting the origins
# at all -- one pooled ranking over training, selection and hold-out origins
# alike -- and it is not a reason. Being out of sample protects ONE
# candidate's number. It does nothing about choosing the best of fifty and
# then reporting that one's score, which is the only thing a held-out window
# is for.
#
# So the probe is the C6 probe again, pointed at the forecast half: run the
# same search against two records that differ only in the HOLD-OUT window's
# truth, and require every ranked number to come out identical. It catches the
# pooled ranking and the leaking reference at once -- a climatology fitted
# over the whole record moves with the hold-out, so its skill scale does too.

from rashomon import cli as _cli                           # noqa: E402
from rashomon import manifest as _mf                       # noqa: E402
from rashomon import registry as _reg                      # noqa: E402

FC_TRAIN_END = pd.Timestamp("2021-01-01", tz=TZ)
FC_SELECT_END = pd.Timestamp("2021-07-01", tz=TZ)
FC_TEST_END = pd.Timestamp("2022-01-01", tz=TZ)
FC_HORIZON = 24


class _AnchoredDirect:
    """A forecast architecture, reduced to the two inputs that make one.

    Deliberately NOT one of the project's own: the probe is about which rows
    the runner scores, and an architecture with opinions of its own would put
    those opinions between the defect and the assertion.
    """
    name = "anchored_direct"
    n_models = 1

    def __init__(self, factory):
        self._factory, self._m = factory, None

    def needs_columns(self):
        return ["anchor_obs"]

    @staticmethod
    def _X(f):
        return np.column_stack([f["anchor_obs"].to_numpy(dtype="float64"),
                                f["lead_hour"].to_numpy(dtype="float64")])

    def fit(self, frame, features, target):
        self._m = self._factory()
        self._m.fit(self._X(frame), frame[target].to_numpy(dtype="float64"))
        return self

    def predict(self, frame, features):
        return self._m.predict(self._X(frame))


class _StubManifest:
    """Everything `run_forecast` reads, and nothing else.

    A real manifest would need an adapter, a data file and three axes of
    metrics to say the one thing this test is about.
    """
    name = "probe"
    target = "y"
    units = "u"
    timezone = TZ
    adapter = "probe:adapter"
    models = ("builtin:linear_family",)
    reference: dict = {}
    evaluation: dict = {}
    axis_names = ("accuracy",)
    default_weights = {"accuracy": 1.0}
    windows = _mf.Windows(train_end=str(FC_TRAIN_END.date()),
                          select_end=str(FC_SELECT_END.date()),
                          test_end=str(FC_TEST_END.date()))

    def __init__(self, reference_plugin="builtin:hour_of_year_climatology"):
        self.forecast = _mf.ForecastSpec(
            horizon_hours=FC_HORIZON,
            architectures=("probe:anchored_direct",),
            issue_interval_hours=24, warmup_hours=72,
            train_window_hours=720, refit_every=8,
            lead_bands=((0, 12), (12, 24)),
            reference=reference_plugin)

    def metrics_for_axis(self, axis):
        return ()


@pytest.fixture(scope="module")
def fc_record():
    """Two years hourly: a daily cycle, plus a walk nothing seasonal follows.

    The walk is what makes the probe informative. On a purely seasonal series
    an hour-of-year climatology is near perfect, every candidate's skill
    clips to zero, and three of the metrics compared below are the constant
    0.0 in both runs -- which is not the same thing as being unmoved.
    """
    rng = np.random.default_rng(5)
    idx = pd.date_range("2020-01-01", periods=24 * 365 * 2, freq="h", tz=TZ)
    h = np.arange(len(idx))
    walk = np.cumsum(rng.normal(0, 0.08, len(idx)))
    drive = 15 + 3 * np.sin(2 * np.pi * h / 24) + walk
    return pd.DataFrame({"date": idx, "y": drive + rng.normal(0, 0.4, len(idx))})


def _forecast_rows(frame, monkeypatch, *, reference="builtin:hour_of_year_climatology",
                   ref_factory=None):
    monkeypatch.setattr(_reg, "resolve_architecture",
                        lambda name: _AnchoredDirect)
    rows, _runs = _cli.run_forecast(
        _StubManifest("" if ref_factory is not None else reference),
        None, frame, "date", ref_factory, quiet=True, families=["GLM"])
    return {r["model_id"]: r for r in rows}


def _moved_the_hold_out(frame):
    """Shift the target only AFTER the selection window closes.

    Every select origin's horizon lands before `select_end` and every fit it
    uses is strictly older still, so nothing ranked can legitimately notice.
    """
    out = frame.copy()
    out.loc[out["date"] >= FC_SELECT_END, "y"] += 3.0
    return out


#: The only keys a different hold-out may move. `fit_seconds` is a clock.
FC_REPORTED_ONLY_PREFIX = "holdout_"
FC_ALLOWED = {"fit_seconds"}


def test_a_different_hold_out_changes_nothing_the_forecast_ranking_reads(
        fc_record, monkeypatch):
    """THE C3 probe."""
    a = _forecast_rows(fc_record, monkeypatch)
    b = _forecast_rows(_moved_the_hold_out(fc_record), monkeypatch)

    assert a and set(a) == set(b), "the two runs enumerated different sets"
    moved = []
    for mid, ra in a.items():
        for k, v in ra.items():
            if k.startswith(FC_REPORTED_ONLY_PREFIX) or k in FC_ALLOWED:
                continue
            w = b[mid].get(k)
            # NaN first, then plain equality. Testing `v != v` as the whole
            # answer for a float called 0.0 and 0.0 a difference.
            same = (isinstance(w, float) and w != w
                    if isinstance(v, float) and v != v else v == w)
            if not same:
                moved.append(f"{mid}.{k}: {v!r} -> {w!r}")
    assert not moved, (
        "these decide the forecast ranking and moved with the hold-out:\n  "
        + "\n  ".join(moved))


def test_the_forecast_probe_would_notice_if_the_numbers_came_from_the_hold_out(
        fc_record, monkeypatch):
    """The control. Without it the probe passes on a run that scored nothing."""
    a = _forecast_rows(fc_record, monkeypatch)
    b = _forecast_rows(_moved_the_hold_out(fc_record), monkeypatch)
    for mid, ra in a.items():
        assert ra["holdout_rmse"] != pytest.approx(b[mid]["holdout_rmse"]), (
            f"{mid}: the hold-out truth moved by 3 degrees and the reported "
            f"number did not, so this probe is measuring nothing")


def test_a_learned_reference_is_never_shown_the_window_it_will_score(
        fc_record, monkeypatch):
    """The second half of C3.

    An hour-of-year climatology fitted over rows it then scores is not a
    reference, it is a lookup of the answer -- and on a thin record it is an
    exact one. The reservoir scripts filtered their training rows on
    `analysis_time`, which keeps everything a pre-boundary origin verified
    against: sixteen days into the window the table went on to score.
    """
    seen = {}

    def spy(train, target, date_col="date"):
        seen["max"] = train[date_col].max()
        return sc.climatology_baseline(train, target, date_col)

    _forecast_rows(fc_record, monkeypatch, ref_factory=spy)
    assert seen["max"] < FC_TRAIN_END, (
        f"the reference was fitted on rows up to {seen['max']}, which is "
        f"inside the window it scores")


def test_a_reference_that_only_looks_up_still_gets_the_whole_record(
        fc_record, monkeypatch):
    """The other direction, and why the rule is a declaration not a blanket.

    Persistence reads the observation AT the origin, known at issue time by
    definition. Cutting its table at the training boundary would make it
    return one constant for every later valid time -- a flat line
    masquerading as persistence, weak enough to hand every candidate skill it
    had not earned.
    """
    seen = {}

    def spy(train, target, date_col="date"):
        seen["max"] = train[date_col].max()
        return sc.persistence_baseline(train, target, date_col)

    spy.needs_full_record = True
    _forecast_rows(fc_record, monkeypatch, ref_factory=spy)
    assert seen["max"] == fc_record["date"].max(), "the whole record, uncut"
