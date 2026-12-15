"""The adapter forecast contract: the branch no adapter had ever answered.

`framework/examples/guntersville.yaml` has declared
`forecast.inputs.source: adapter` since it was written. That tells
`cli.run_forecast` to call `forecast_frame()` on the datasource. No adapter
had one -- and the method was not in the `DataSource` protocol either, so
there was no contract for an adapter author to satisfy and no reason for
anyone to notice. The runner printed a line and returned nothing, and the
forecast half of the shipped reservoir manifest scored zero candidates for
the life of the file. Review finding M7.

Nothing failed, which is the part worth keeping in mind. The manifest
parsed, the schema validated it, `verify_examples.py` passed, and the
forecast block ran no candidates. A check that passes tells you only about
what it checks.

Three more things were wrong on the way to making it run, and each is
probed here rather than described:

  * `describe()` returned the literal `synthetic: False` -- a claim about
    the CONTENTS of four configured paths that the adapter never looks at.
    A plausible stand-in written to those filenames loads identically and
    would have been published as the TVA gage record.
  * `adapter_params: {root: data/}` was passed by the manifest, stored, and
    ignored. The comment beside it said a root that could not be honoured
    would be reported rather than quietly dropped. Nothing reported it.
  * `cli.run_forecast` never passed `score_columns` to `backtest`, so each
    architecture was scored on the rows it personally could use. Scripts 15
    and 16 pass it; the runner every manifest goes through did not.
"""

import io

import numpy as np
import pandas as pd
import pytest

from rashomon import cli, protocols
from rashomon import manifest as _mf

from conftest import MANIFESTS, has_data


# --------------------------------------------------------------------------- #
# A stub adapter, so the branch can be driven without the reservoir archive
# --------------------------------------------------------------------------- #

LEADS = [0, 6, 12, 18, 24]


def _fframe(n_origins=160, leads=LEADS, start="2021-01-01"):
    """One row per (analysis_time, lead_hour), the shape the runner needs."""
    origins = pd.date_range(start, periods=n_origins, freq="6h", tz="UTC")
    rows = []
    for i, o in enumerate(origins):
        for lead in leads:
            vt = o + pd.Timedelta(hours=int(lead))
            rows.append({
                "analysis_time": o,
                "lead_hour": float(lead),
                "valid_time": vt,
                "y": 20.0 + np.sin(i / 7.0) + 0.01 * lead,
                "TA": 10.0 + np.sin(i / 5.0),
                "anchor_obs": 20.0 + np.sin(i / 7.0),
            })
    return pd.DataFrame(rows)


class _Source:
    def __init__(self, frame=None):
        self._f = _fframe() if frame is None else frame

    def load(self):
        return self._f

    def feature_groups(self):
        return {"all": ["TA"]}

    def describe(self):
        return {"name": "stub", "synthetic": True}

    def forecast_frame(self):
        return self._f


class _NoForecast(_Source):
    forecast_frame = None


# -- architectures ---------------------------------------------------------- #

class _Anchored:
    """Needs the issue-time observation."""

    name = "anchored"
    n_models = 1

    def __init__(self, factory=None):
        self._f, self._m = factory, None

    def needs_columns(self):
        return ["anchor_obs"]

    def fit(self, frame, features, target):
        self._m = self._f()
        self._m.fit(self._X(frame), frame[target].to_numpy(dtype="float64"))
        return self

    @staticmethod
    def _X(frame):
        return np.c_[frame["lead_hour"].to_numpy(dtype="float64"),
                     frame["anchor_obs"].to_numpy(dtype="float64")]

    def predict(self, frame, features):
        return np.asarray(self._m.predict(self._X(frame)),
                          dtype="float64").ravel()


class _Blind(_Anchored):
    """Needs nothing but the forcing. Would otherwise be scored on more rows."""

    name = "blind"

    def needs_columns(self):
        return []

    @staticmethod
    def _X(frame):
        return np.c_[frame["lead_hour"].to_numpy(dtype="float64"),
                     frame["TA"].to_numpy(dtype="float64")]


_ARCHS = {"anchored": _Anchored, "blind": _Blind}


def _manifest(archs=("builtin:anchored",), horizon=24,
              available=("TA",), source="adapter"):
    return _mf.Manifest(
        name="m7", title="M7", target="y", units="degC", timezone="UTC",
        valid_range=None, adapter="_m7:_Source", adapter_params={},
        exclusions=(),
        axes=(_mf.Axis(name="accuracy", weight=1.0),),
        metrics=(_mf.MetricSpec(name="level_skill", axis="accuracy",
                                plugin="builtin:skill_vs_reference"),),
        models=("builtin:linear_family",),
        windows=_mf.Windows(train_end="2021-01-10", select_end="2021-01-25",
                            test_end="2021-02-10"),
        transformations={}, evaluation={}, reference={},
        forecast=_mf.ForecastSpec(horizon_hours=horizon,
                                  architectures=tuple(archs),
                                  issue_interval_hours=6, warmup_hours=24,
                                  available_at_issue=tuple(available),
                                  input_source=source),
        raw={})


def _run(monkeypatch, capsys, src=None, **kw):
    monkeypatch.setattr(cli.reg, "resolve_architecture",
                        lambda n: _ARCHS[n.rsplit(":", 1)[-1]])
    src = _Source() if src is None else src
    man = _manifest(**kw)
    rows, runs = cli.run_forecast(man, src, src.load(), "valid_time", None,
                                  quiet=True, families=["Ridge"])
    return pd.DataFrame(rows), runs, capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The contract exists now
# --------------------------------------------------------------------------- #

def test_the_protocol_declares_the_method_the_runner_calls():
    """It was read by cli.run_forecast and declared nowhere."""
    assert hasattr(protocols.DataSource, "forecast_frame")
    doc = protocols.DataSource.forecast_frame.__doc__ or ""
    assert "analysis_time" in doc and "lead_hour" in doc, (
        "an optional method needs its frame described, or nobody can write one")


def test_the_reservoir_adapter_answers_it():
    """No data needed: this is about the class, not the record."""
    from guntersville.sources import TaildeckSource
    assert callable(getattr(TaildeckSource, "forecast_frame", None))


def test_the_reservoir_manifest_still_asks_for_the_adapter_branch():
    import yaml
    data = yaml.safe_load(io.open(MANIFESTS["guntersville"], encoding="utf8"))
    assert data["forecast"]["inputs"]["source"] == "adapter"


def test_the_manifest_no_longer_passes_a_root_nobody_honours():
    import yaml
    data = yaml.safe_load(io.open(MANIFESTS["guntersville"], encoding="utf8"))
    params = data["data"].get("params") or {}
    assert "root" not in params, "it pointed nowhere and was silently ignored"
    assert params.get("synthetic") is False, (
        "the record is declared, since the adapter cannot measure it")


# --------------------------------------------------------------------------- #
# The runner checks what it is handed
# --------------------------------------------------------------------------- #

def test_an_adapter_without_the_method_is_told_so(monkeypatch, capsys):
    d, _, out = _run(monkeypatch, capsys, src=_NoForecast())
    assert d.empty
    assert "has no forecast_frame()" in out


def test_a_frame_missing_a_required_column_is_refused(monkeypatch, capsys):
    bad = _fframe().drop(columns=["lead_hour"])
    d, _, out = _run(monkeypatch, capsys, src=_Source(bad))
    assert d.empty
    assert "lead_hour" in out


def test_a_promised_input_that_is_absent_is_refused(monkeypatch, capsys):
    """`available_at_issue` naming a column the frame lacks is a model
    trained on fewer inputs than the manifest claims."""
    d, _, out = _run(monkeypatch, capsys, available=("TA", "NOT_THERE"))
    assert d.empty
    assert "NOT_THERE" in out


def test_a_good_frame_still_scores(monkeypatch, capsys):
    """The control. If every probe above returns empty for its own reason,
    this is what says the branch works at all."""
    d, runs, _ = _run(monkeypatch, capsys)
    assert len(d) == 1
    assert np.isfinite(d.loc[0, "rmse"])
    assert runs


# --------------------------------------------------------------------------- #
# The manifest's horizon governs, not the archive's reach
# --------------------------------------------------------------------------- #

def test_leads_beyond_the_manifest_horizon_are_dropped(monkeypatch, capsys):
    d, runs, _ = _run(monkeypatch, capsys, horizon=12)
    res = next(iter(runs.values()))
    assert res["lead_hour"].max() <= 12


def test_the_clip_is_reported(monkeypatch, capsys):
    _, _, out = _run(monkeypatch, capsys, horizon=12)
    assert "beyond the manifest" in out and "24h" in out


def test_without_a_clip_every_lead_survives(monkeypatch, capsys):
    """The control for the two probes above."""
    d, runs, out = _run(monkeypatch, capsys, horizon=24)
    res = next(iter(runs.values()))
    assert res["lead_hour"].max() == 24
    assert "beyond the manifest" not in out


# --------------------------------------------------------------------------- #
# Every architecture is scored on the same rows
# --------------------------------------------------------------------------- #

def _holed():
    """A frame where the anchor is missing at a third of the origins."""
    f = _fframe()
    o = sorted(f["analysis_time"].unique())
    drop = set(o[::3])
    f.loc[f["analysis_time"].isin(drop), "anchor_obs"] = np.nan
    return f


def test_the_two_architectures_disagree_about_what_they_need():
    """The premise. If both needed the same thing the probe below is empty."""
    assert _Anchored().needs_columns() == ["anchor_obs"]
    assert _Blind().needs_columns() == []


def test_a_blind_architecture_does_not_get_an_easier_row_set(monkeypatch, capsys):
    src = _Source(_holed())
    d, runs, _ = _run(monkeypatch, capsys, src=src,
                      archs=("builtin:anchored", "builtin:blind"))
    assert len(d) == 2, sorted(d["model_id"])
    counts = {mid: len(res) for mid, res in runs.items()}
    assert len(set(counts.values())) == 1, (
        f"scored on different evidence: {counts}")


def test_the_common_row_set_is_the_stricter_one(monkeypatch, capsys):
    """Not merely equal -- equal to what the DEMANDING architecture gets."""
    src = _Source(_holed())
    both, runs_both, _ = _run(monkeypatch, capsys, src=src,
                              archs=("builtin:anchored", "builtin:blind"))
    alone, runs_alone, _ = _run(monkeypatch, capsys, src=_Source(_holed()),
                                archs=("builtin:anchored",))
    n_both = {len(r) for r in runs_both.values()}
    n_alone = {len(r) for r in runs_alone.values()}
    assert n_both == n_alone, (
        f"the union moved the anchored architecture's rows: "
        f"{n_alone} alone, {n_both} together")


def test_the_hole_really_would_have_separated_them(monkeypatch, capsys):
    """The control: a frame with no hole gives both the same rows anyway,
    so the probes above must be read against a frame that has one."""
    f = _holed()
    assert f["anchor_obs"].isna().any()
    assert not _fframe()["anchor_obs"].isna().any()


# --------------------------------------------------------------------------- #
# describe(): a declaration, with evidence beside it
# --------------------------------------------------------------------------- #

def test_synthetic_is_not_decided_by_the_adapter():
    from guntersville.sources import TaildeckSource
    assert TaildeckSource().describe()["synthetic"] is None


def test_synthetic_is_whatever_was_declared():
    from guntersville.sources import TaildeckSource
    assert TaildeckSource(synthetic=True).describe()["synthetic"] is True
    assert TaildeckSource(synthetic=False).describe()["synthetic"] is False


def test_describe_carries_a_fingerprint_of_what_it_read():
    from guntersville.sources import TaildeckSource
    fp = TaildeckSource().describe()["fingerprint"]
    assert set(fp) == {"reservoir", "met", "depth_temps", "target"}
    for name, entry in fp.items():
        assert "present" in entry, name


@pytest.mark.skipif(not has_data("guntersville"), reason="needs the record")
def test_the_fingerprint_identifies_the_contents_not_the_path():
    from guntersville.sources import TaildeckSource
    fp = TaildeckSource().describe()["fingerprint"]
    for name, entry in fp.items():
        assert entry["present"], name
        assert len(entry["sha256"]) == 64, name
        assert int(entry["bytes"]) > 0, name


def test_describe_still_says_where_it_looked():
    from guntersville.sources import TaildeckSource
    d = TaildeckSource().describe()
    assert set(d["sources"]) == {"reservoir", "met", "depth_temps", "target"}


def test_describe_does_not_add_a_second_copy_of_the_machine_path():
    """This dict is published whole into bench.json. `sources` already
    carries absolute paths, which is pre-existing; a `data_root` beside it
    would be the same home directory again for no extra provenance."""
    from guntersville.sources import TaildeckSource
    assert "data_root" not in TaildeckSource().describe()


# --------------------------------------------------------------------------- #
# A root it cannot honour
# --------------------------------------------------------------------------- #

def test_an_unhonourable_root_is_fatal():
    from guntersville.sources import TaildeckSource
    with pytest.raises(SystemExit) as e:
        TaildeckSource(root="somewhere/else")
    msg = str(e.value)
    assert "RASHOMON_DATA_ROOT" in msg
    assert "cannot honour" in msg


def test_the_root_that_is_already_in_force_is_accepted():
    """The control: rejecting every root would be its own kind of wrong."""
    from guntersville import config as cfg
    from guntersville.sources import TaildeckSource
    assert TaildeckSource(root=str(cfg.DATA_ROOT)).root == str(cfg.DATA_ROOT)


def test_no_root_at_all_is_the_ordinary_case():
    from guntersville.sources import TaildeckSource
    assert TaildeckSource().root is None
