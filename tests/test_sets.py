"""The Rashomon set machinery, where a NaN complexity used to stop the sweep.

`effective_dof` is undefined for SVR -- there is no hat matrix to take a trace
of -- so the column is legitimately NaN for a whole family. `rashomon_curve`
asks for the simplest model admitted at each tolerance, and at a tolerance
small enough to admit only SVRs there is no answer to give. It used to ask
`idxmin` anyway, get NaN back, and raise `KeyError: nan`.

That stayed hidden for as long as the sweep ranked on the TEST block, where
the single best candidate happened to be a Gaussian process. The first run
after selection moved to the select block put an SVR at epsilon zero and the
script died at the curve, two stages past the number anyone was looking at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rashomon import sets as rash


def _frame(dofs, losses):
    return pd.DataFrame({
        "model_id": [f"m{i}" for i in range(len(losses))],
        "loss": losses,
        "effective_dof": dofs,
    })


def test_the_curve_survives_a_tolerance_that_admits_only_nan_complexity():
    """THE regression. The best model has no defined complexity.

    At epsilon 0 the admitted set is that model alone, so there is no simplest
    model to name. The curve must still report the ratio -- which is what it
    exists for -- rather than raise.
    """
    curve = rash.rashomon_curve(_frame([np.nan, 2.0, 5.0], [0.10, 0.50, 0.90]),
                                epsilons=[0.0, 0.5, 1.0])
    assert len(curve) == 3
    assert list(curve.n_members) == [1, 2, 3]
    assert pd.isna(curve.loc[0, "simplest_model"]) or curve.loc[0, "simplest_model"] == ""
    # Once a model with a defined complexity is admitted, it is named.
    assert curve.loc[1, "simplest_model"] == "m1"
    assert curve.loc[2, "simplest_model"] == "m1"


def test_the_curve_still_names_the_simplest_model_when_one_exists():
    """A control. The test above would pass on a curve that named nothing."""
    curve = rash.rashomon_curve(_frame([7.0, 2.0, 5.0], [0.10, 0.50, 0.90]),
                                epsilons=[0.0, 0.5, 1.0])
    assert curve.loc[0, "simplest_model"] == "m0"
    assert curve.loc[2, "simplest_model"] == "m1"
    assert curve.loc[2, "simplest_admitted"] == pytest.approx(2.0)


def test_every_complexity_undefined_leaves_the_ratio_intact():
    """A whole sweep of SVRs is a legitimate sweep, not an error."""
    curve = rash.rashomon_curve(_frame([np.nan] * 3, [0.1, 0.5, 0.9]),
                                epsilons=[0.0, 1.0])
    assert list(curve.ratio) == [pytest.approx(1 / 3), pytest.approx(1.0)]
    assert "simplest_model" not in curve.columns or curve.simplest_model.isna().all()
