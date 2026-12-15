"""An architecture that ignores its learner is one candidate, not eleven.

The runner crosses every architecture with every learner. Some architectures
have no learner: persistence holds the issue-time observation flat and has
nothing to fit, and the framework's own building example ships one. Crossed
with the eleven cards of `linear_family + kernel_family + tree_family` it
produced ELEVEN ROWS FOR ONE MODEL -- all eleven scoring an identical
44.879 RMSE on the building example, separated only by the name and the
complexity class of a card none of them read (review finding M6).

WHAT THAT COSTS, measured on the probe in this file rather than argued:

  * Eleven rows in a pool of twenty-two, so every count of how many
    candidates were considered is wrong by ten.
  * Eleven members of any Rashomon set the floor clears, for one model.
    The size of that set is the quantity the whole method turns on.
  * Eleven complexity classes between 1 and 5 for a rule with no
    parameters, because the class came off whichever card it was paired
    with -- the same flat line filed as a linear model and as gradient
    boosting.
  * Eleven identical backtests.

`15_export_forecast_bench.py` already emits its two baselines "first, and
exactly once", for this reason and in those words. The framework's own
runner did not, which is why the shipped example carried the duplicates.

THE TRIGGER IS MEASURED, NOT DECLARED. `n_models == 0` is an architecture's
promise that it fits nothing; whether it called the factory it was handed is
what the run observed. An architecture that fits something of its own
making -- no card involved -- produces the same duplicates while honestly
declaring `n_models = 1`, and the declaration would not catch it. The
measurement does, and where the two disagree the run says so.
"""

import numpy as np
import pandas as pd
import pytest

from rashomon import cli
from rashomon import manifest as _mf

FITS = {"n": 0}


# --------------------------------------------------------------------------- #
# Architectures, written the way the runner builds one: `factory(card.factory)`
# --------------------------------------------------------------------------- #

class _Free:
    """No learner, and honest about it. The building example's shape."""

    name = "free"
    n_models = 0
    description = "the issue-time observation, held flat"
    reproducibility = 1.0
    structural_transparency = 1.0

    def __init__(self, factory=None):
        self._factory = factory          # stored, never called

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target):
        FITS["n"] += 1
        return self

    def predict(self, frame, features):
        return frame["anchor_obs"].to_numpy(dtype="float64")


class _Graded(_Free):
    """Learner-free, but with a complexity class of its own to declare."""

    name = "graded"
    complexity_class = 3


class _Liar(_Free):
    """Learner-free, yet declares that an operator maintains a model.

    Declares no auditability constants either, so if the runner reads the
    card it was crossed with, the axis fills with the CARD's family -- which
    is the failure the measurement exists to prevent.
    """

    name = "liar"
    n_models = 1
    reproducibility = None
    structural_transparency = None


class _Uses:
    """The control: genuinely fits the card it is handed, every refit."""

    name = "uses"
    n_models = 1
    description = "fits the card"

    def __init__(self, factory=None):
        self._factory, self._model = factory, None

    def needs_columns(self):
        return ["anchor_obs"]

    @staticmethod
    def _design(frame):
        return np.c_[frame["lead_hour"].to_numpy(dtype="float64"),
                     frame["anchor_obs"].to_numpy(dtype="float64")]

    def fit(self, frame, features, target):
        FITS["n"] += 1
        self._model = self._factory()
        self._model.fit(self._design(frame),
                        frame[target].to_numpy(dtype="float64"))
        return self

    def predict(self, frame, features):
        return np.asarray(self._model.predict(self._design(frame)),
                          dtype="float64").ravel()


class _Modest(_Uses):
    """Fits the card every refit, but declares that it fits nothing."""

    name = "modest"
    n_models = 0


_ARCHS = {"free": _Free, "graded": _Graded, "liar": _Liar,
          "uses": _Uses, "modest": _Modest}

LINEAR = ("builtin:linear_family",)
TREES = ("builtin:tree_family",)
ALL_THREE = ("builtin:linear_family", "builtin:kernel_family",
             "builtin:tree_family")


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #

def _manifest(archs, models=LINEAR):
    return _mf.Manifest(
        name="m6", title="M6", target="y", units="kW", timezone="UTC",
        valid_range=None, adapter="_m6:_Src", adapter_params={}, exclusions=(),
        axes=(_mf.Axis(name="accuracy", weight=1.0),),
        metrics=(_mf.MetricSpec(name="level_skill", axis="accuracy",
                                plugin="builtin:skill_vs_reference"),),
        models=models,
        windows=_mf.Windows(train_end="2021-01-20", select_end="2021-02-05",
                            test_end="2021-03-05"),
        transformations={}, evaluation={}, reference={},
        forecast=_mf.ForecastSpec(horizon_hours=6,
                                  architectures=tuple(archs),
                                  issue_interval_hours=6, warmup_hours=50),
        raw={})


def _frame(n=900):
    idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": idx,
                         "y": 20.0 + np.sin(np.arange(n) / 24.0)})


def _run(monkeypatch, archs, models=LINEAR, **kw):
    monkeypatch.setattr(cli.reg, "resolve_architecture",
                        lambda name: _ARCHS[name.rsplit(":", 1)[-1]])
    FITS["n"] = 0
    rows, runs = cli.run_forecast(_manifest(archs, models), object(),
                                  _frame(), "timestamp", None,
                                  quiet=kw.pop("quiet", True), **kw)
    assert rows, "the probe scored nothing at all"
    return pd.DataFrame(rows), runs


def _n_cards(models=LINEAR):
    from rashomon import registry as reg, repository as repo
    cards = {c.name for c in repo.build_repository(include_flexible=True)}
    wanted = {n for sp in models for n in reg.resolve_models(sp)}
    return len(cards & wanted)


# --------------------------------------------------------------------------- #
# One model, one row
# --------------------------------------------------------------------------- #

def test_the_card_pool_is_big_enough_for_the_question_to_mean_anything():
    """If this is 1, every probe below passes for the wrong reason."""
    assert _n_cards(LINEAR) >= 5
    assert _n_cards(ALL_THREE) >= 10


def test_an_architecture_with_no_learner_is_one_candidate(monkeypatch):
    d, runs = _run(monkeypatch, ("builtin:free",), ALL_THREE)
    assert len(d) == 1, (
        f"one rule, {len(d)} rows: {sorted(d['model_id'])}")
    assert list(runs) == ["free"]


def test_the_control_still_gets_one_candidate_per_learner(monkeypatch):
    """Without this the probe above passes if the runner stops crossing."""
    d, _ = _run(monkeypatch, ("builtin:uses",), LINEAR)
    assert len(d) == _n_cards(LINEAR) > 1
    assert d["rmse"].nunique() > 1, "the control's learners must differ"


def test_the_duplicates_were_identical_in_the_first_place(monkeypatch):
    """The premise, measured here rather than taken on trust.

    Collapsing rows that genuinely differed would be data loss. These do
    not differ: the architecture never asks for the card, so nothing the
    card decides can reach the prediction.
    """
    from rashomon import repository as repo
    cards = sorted(c for c in {c.name for c in
                               repo.build_repository(include_flexible=True)}
                   if c in {"Ridge", "Lasso", "ElasticNet"})
    seen = []
    for c in cards:
        d, _ = _run(monkeypatch, ("builtin:free",), LINEAR, families=[c])
        seen.append(float(d.loc[0, "rmse"]))
    assert len(set(seen)) == 1, f"not actually identical: {dict(zip(cards, seen))}"


def test_collapsing_does_not_move_the_number(monkeypatch):
    """One row out of eleven cards must be the row one card produced."""
    one, _ = _run(monkeypatch, ("builtin:free",), LINEAR, families=["Ridge"])
    many, _ = _run(monkeypatch, ("builtin:free",), ALL_THREE)
    assert len(one) == len(many) == 1
    for col in ("rmse", "holdout_rmse", "rows_verified"):
        assert float(one.loc[0, col]) == float(many.loc[0, col]), col


def test_the_backtests_are_run_once_rather_than_eleven_times(monkeypatch):
    """The compute, not just the row count."""
    _run(monkeypatch, ("builtin:free",), ALL_THREE)
    free = FITS["n"]
    _run(monkeypatch, ("builtin:free",), LINEAR, families=["Ridge"])
    assert FITS["n"] == free, (
        f"eleven cards cost {free} fits, one card costs {FITS['n']}")


# --------------------------------------------------------------------------- #
# What the single row is called, and what it claims
# --------------------------------------------------------------------------- #

def test_the_row_is_named_for_the_architecture_not_a_card(monkeypatch):
    d, _ = _run(monkeypatch, ("builtin:free",), ALL_THREE)
    r = d.loc[0]
    assert r["model_id"] == "free"
    assert r["architecture"] == "free"
    assert r["learner"] == "none"
    assert r["family"] == "free"


def test_the_control_is_still_named_for_its_card(monkeypatch):
    d, _ = _run(monkeypatch, ("builtin:uses",), LINEAR, families=["Ridge"])
    r = d.loc[0]
    assert r["model_id"] == "Ridge/uses"
    assert r["learner"] == "Ridge"
    assert r["family"] == "Ridge"


def test_the_complexity_class_does_not_depend_on_the_card_pool(monkeypatch):
    """The sharpest form of the defect.

    Sorted first in `linear_family` is ElasticNet, complexity class 1; in
    `tree_family` it is ExtraTrees, class 4. A rule that fits nothing filed
    as a linear model in one run and as a forest in the next is the card
    speaking for a model that never read it.
    """
    lin, _ = _run(monkeypatch, ("builtin:free",), LINEAR)
    tree, _ = _run(monkeypatch, ("builtin:free",), TREES)
    assert int(lin.loc[0, "complexity_class"]) == 0
    assert int(tree.loc[0, "complexity_class"]) == 0


def test_the_card_pool_really_would_have_disagreed(monkeypatch):
    """The control for the probe above: the two pools do differ."""
    lin, _ = _run(monkeypatch, ("builtin:uses",), LINEAR)
    tree, _ = _run(monkeypatch, ("builtin:uses",), TREES)
    assert int(lin["complexity_class"].min()) != int(tree["complexity_class"].min())


def test_an_architecture_may_declare_its_own_complexity_class(monkeypatch):
    d, _ = _run(monkeypatch, ("builtin:graded",), ALL_THREE)
    assert int(d.loc[0, "complexity_class"]) == 3


def test_a_declared_class_is_what_the_helper_returns():
    assert cli._arch_complexity(_Graded()) == 3
    assert cli._arch_complexity(_Free()) == 0
    assert cli._arch_complexity(object()) == 0


# --------------------------------------------------------------------------- #
# The auditability axis must not borrow the card either
# --------------------------------------------------------------------------- #

def test_a_learner_free_row_gets_no_auditability_from_a_card(monkeypatch):
    """`_Liar` declares `n_models = 1`, so the function's own guard lets the
    card through. The measurement is what stops it."""
    d, _ = _run(monkeypatch, ("builtin:liar",), LINEAR)
    assert len(d) == 1
    for col in ("structural_transparency", "reproducibility"):
        assert not np.isfinite(d.loc[0, col]), (
            f"{col} came from a card the architecture never read")


def test_an_architecture_that_declares_its_own_keeps_them(monkeypatch):
    d, _ = _run(monkeypatch, ("builtin:free",), LINEAR)
    assert float(d.loc[0, "structural_transparency"]) == 1.0
    assert float(d.loc[0, "reproducibility"]) == 1.0


def test_the_control_still_scores_the_axis_from_its_card(monkeypatch):
    d, _ = _run(monkeypatch, ("builtin:uses",), LINEAR, families=["Ridge"])
    assert np.isfinite(d.loc[0, "structural_transparency"])
    assert np.isfinite(d.loc[0, "reproducibility"])


# --------------------------------------------------------------------------- #
# Declaration against measurement
# --------------------------------------------------------------------------- #

def test_declaring_a_model_while_fitting_none_is_reported(monkeypatch, capsys):
    _run(monkeypatch, ("builtin:liar",), LINEAR)
    out = capsys.readouterr().out
    assert "liar declares n_models=1" in out
    assert "never called the learner" in out


def test_declaring_no_model_while_fitting_one_is_reported(monkeypatch, capsys):
    _run(monkeypatch, ("builtin:modest",), LINEAR, families=["Ridge"])
    out = capsys.readouterr().out
    assert "modest declares n_models=0" in out
    assert "called its learner factory" in out


def test_an_architecture_that_agrees_with_itself_says_nothing(monkeypatch, capsys):
    """The control. If the notice fires for everyone it names nothing."""
    _run(monkeypatch, ("builtin:free",), LINEAR)
    assert "declares n_models" not in capsys.readouterr().out
    _run(monkeypatch, ("builtin:uses",), LINEAR, families=["Ridge"])
    assert "declares n_models" not in capsys.readouterr().out


def test_the_contradiction_is_said_once_not_once_per_card(monkeypatch, capsys):
    _run(monkeypatch, ("builtin:modest",), LINEAR)
    out = capsys.readouterr().out
    assert out.count("modest declares n_models=0") == 1, (
        "one architecture, one notice")


def test_the_collapse_is_said_out_loud(monkeypatch, capsys):
    _run(monkeypatch, ("builtin:free",), ALL_THREE, quiet=False)
    out = capsys.readouterr().out
    assert "no learner" in out and "not run" in out


# --------------------------------------------------------------------------- #
# The wrapper itself
# --------------------------------------------------------------------------- #

def test_the_wrapper_counts_calls():
    def make():
        return "model"
    w = cli._WatchedFactory(make)
    assert w.calls == 0
    assert w() == "model"
    assert w() == "model"
    assert w.calls == 2


def test_the_wrapper_passes_arguments_through():
    w = cli._WatchedFactory(lambda a, b=2: (a, b))
    assert w(1) == (1, 2)
    assert w(1, b=5) == (1, 5)


def test_the_wrapper_delegates_everything_else():
    """Wrapping must not narrow what an architecture can read off a factory."""
    class _F:
        tag = "kernel"

        def __call__(self):
            return "model"

    w = cli._WatchedFactory(_F())
    assert w.tag == "kernel"
    with pytest.raises(AttributeError):
        _ = w.not_a_real_attribute


def test_both_kinds_of_architecture_in_one_run(monkeypatch):
    """End to end: the pool is the control's cards plus one, not plus eleven."""
    d, _ = _run(monkeypatch, ("builtin:uses", "builtin:free"), LINEAR)
    assert len(d) == _n_cards(LINEAR) + 1
    assert (d["architecture"] == "free").sum() == 1
    assert (d["architecture"] == "uses").sum() == _n_cards(LINEAR)
