"""Whether the ORIGINAL R run met kernlab's constant-column rule.

H8 established what kernlab does: when any training column has zero
variance it stops scaling every column AND `y`. The review left one
question open and flagged it as not a code defect --

    if the original R run emitted "constant. Cannot scale data.", the
    thesis's own published figures came from the unscaled model

-- on the grounds that only the original R logs could settle it. The logs
are not in this repository. The question is still answerable, because it
decomposes into three things that are:

  1. does a spill column reach the predictors the kernlab models were
     given?  `GuntersvillePrediction.R:483` and `:490` fit `svmLinear` and
     `gaussprLinear` on `TW ~ .`, every column but the target and the date,
     so the full set carries both spill columns. Expert selection
     (`MANUAL_SELECTION_DROP`) drops `WHLA1_QS` and KEEPS `GVDA1_QS`.

  2. what training slices did they see?  `:480` is
     `trainControl(method="timeslice", initialWindow=360,
     fixedWindow=hyper_params_best_window)`, and the port records what that
     search settled on: `PRED_BEST_FIXED_WINDOW = True`. A ROLLING 360-row
     window, not an expanding one -- which matters, because an expanding
     window from row 0 picks up a non-zero spill almost immediately and
     never goes constant again, while a rolling one re-enters the condition
     every dry spell.

  3. is spill actually constant over such a slice?  Measured below.

The answer this reaches is yes, and for the full predictor set it is not
marginal. These assertions are deliberately loose: the point is the
phenomenon, which no plausible data refresh removes, not a decimal.
"""
import numpy as np
import pandas as pd
import pytest

from guntersville import config as cfg

pytestmark = pytest.mark.skipif(
    not __import__("tests.conftest", fromlist=["has_data"]).has_data("guntersville"),
    reason="reservoir data not present in this checkout")


@pytest.fixture(scope="module")
def frame():
    from guntersville import data as gdata
    return gdata.preprocess_extended(target_join="left")


def constant_window_fraction(v, w):
    """Fraction of rolling w-row windows with zero variance."""
    sd = pd.Series(np.asarray(v, dtype="float64")).rolling(w).std(ddof=1).dropna()
    return float((sd == 0).mean())


def longest_zero_run(v):
    best = cur = 0
    for x in (np.asarray(v, dtype="float64") == 0):
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


# --------------------------------------------------------------------------- #
# 1. the predictors
# --------------------------------------------------------------------------- #

def test_the_full_predictor_set_carries_both_spill_columns(frame):
    """`TW ~ .` is every column but the target and the date."""
    for col in ("GVDA1_QS", "WHLA1_QS"):
        assert col in frame.columns


def test_expert_selection_drops_one_spill_column_and_keeps_the_other():
    """So the two feature sets are exposed to the rule to different degrees,
    and neither is immune."""
    assert "WHLA1_QS" in cfg.MANUAL_SELECTION_DROP
    assert "GVDA1_QS" not in cfg.MANUAL_SELECTION_DROP


# --------------------------------------------------------------------------- #
# 2. the slices
# --------------------------------------------------------------------------- #

def test_the_prediction_search_settled_on_a_rolling_window():
    """An expanding window would make this question nearly moot; a rolling
    one re-enters the constant condition every dry spell."""
    assert cfg.PRED_BEST_FIXED_WINDOW is True
    assert cfg.INITIAL_WINDOW == 360


# --------------------------------------------------------------------------- #
# 3. the data
# --------------------------------------------------------------------------- #

def test_spill_is_constant_across_many_training_windows(frame):
    w = cfg.INITIAL_WINDOW
    whl = constant_window_fraction(frame["WHLA1_QS"], w)
    gvd = constant_window_fraction(frame["GVDA1_QS"], w)
    # WHLA1_QS is in the FULL predictor set and is flat most of the record.
    assert whl > 0.5, whl
    # GVDA1_QS survives expert selection and still goes flat for whole weeks.
    assert gvd > 0.01, gvd


def test_the_flat_spells_are_far_longer_than_one_training_window(frame):
    """A run shorter than the window could never fill one. These are not."""
    w = cfg.INITIAL_WINDOW
    for col in ("GVDA1_QS", "WHLA1_QS"):
        assert longest_zero_run(frame[col]) > w, col


def test_the_conclusion_this_supports(frame):
    """Stated as an assertion so it cannot quietly stop being true.

    Every link holds: a spill column is in the predictors, the window is
    rolling and 360 rows, and that column is constant over a large share of
    such windows. So kernlab's rule fired during the original run, and the
    affected resamples were fitted with no scaling on X or y.
    """
    w = cfg.INITIAL_WINDOW
    reaches_predictors = "WHLA1_QS" in frame.columns
    rolling = cfg.PRED_BEST_FIXED_WINDOW is True
    goes_constant = constant_window_fraction(frame["WHLA1_QS"], w) > 0.5
    assert reaches_predictors and rolling and goes_constant
