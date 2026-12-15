"""The acceptance threshold is one number, written in two files.

`guntersville.config.MSE_ACCEPTANCE` is 1.5 degC^2 -- the study's own
criterion, the one the R original filters on
(`GuntersvilleReconstruction.R:248`). Six scripts read it: 03, 04, 06, 07,
08, 09, and 11 as a fallback.

`framework/examples/guntersville.yaml` said `acceptance: 1.0` from the first
commit. A manifest is YAML and cannot read a Python constant, so the number
had to be repeated -- and a number repeated in two files eventually
disagrees. This one disagreed for the life of the repository.

NOTHING WAS WRONG WHERE IT WAS READ, which is why it survived. Every script
reading `cfg` built a correct Rashomon set at 1.5. The manifest runner read
the YAML and built a correct Rashomon set at 1.0. Both were internally
consistent, both were published, and they described the same record: 166 of
256 candidates against 160, a ratio of 0.648 against 0.625. The dashboard
carried the narrower one. Review finding M8.

These probes do not check that the threshold is 1.5. They check that there
is only ONE of it. If the study's criterion ever changes, both places move
together or the suite says so.
"""

import io
import re

import pytest
import yaml

from guntersville import config as cfg

from conftest import MANIFESTS

ROOT = MANIFESTS["guntersville"].parents[2]


def _manifest():
    return yaml.safe_load(io.open(MANIFESTS["guntersville"], encoding="utf8"))


# --------------------------------------------------------------------------- #
# The two declarations
# --------------------------------------------------------------------------- #

def test_the_manifest_and_the_constant_state_the_same_threshold():
    declared = _manifest()["evaluation"]["acceptance"]
    assert float(declared) == float(cfg.MSE_ACCEPTANCE), (
        f"manifest says {declared}, guntersville.config says "
        f"{cfg.MSE_ACCEPTANCE}. Two acceptance thresholds are two different "
        f"Rashomon sets from one record.")


def test_the_threshold_is_a_positive_number_in_squared_units():
    """A sanity floor. An acceptance of 0 admits nothing and an acceptance
    stated in degC rather than degC^2 is a different requirement."""
    assert 0.0 < float(cfg.MSE_ACCEPTANCE) < 1e4


SCRIPTS_APPLYING_IT = ("03_rashomon_assimilation", "04_rashomon_report",
                       "06_augment_sweep", "07_task_feasibility",
                       "08_recommend", "09_auto_recommend")


def test_every_script_that_applies_it_reads_the_constant():
    for name in SCRIPTS_APPLYING_IT:
        src = io.open(ROOT / "scripts" / f"{name}.py", encoding="utf8").read()
        assert "cfg.MSE_ACCEPTANCE" in src, (
            f"{name} stopped reading the constant")


def test_no_script_re_types_the_acceptance_value():
    """A re-typed copy is a third Rashomon set waiting to happen.

    A literal that DIFFERS is not a copy and is left alone: script 09's case
    C asks for `accuracy_threshold=0.1` under the heading "DELIBERATELY
    INFEASIBLE", which is a different requirement being demonstrated on
    purpose, not the acceptance criterion written out again. Flagging it
    would be the probe failing to distinguish a second opinion from a
    duplicate -- which is the distinction this whole finding is about.
    """
    want = float(cfg.MSE_ACCEPTANCE)
    offenders = []
    for name in SCRIPTS_APPLYING_IT:
        src = io.open(ROOT / "scripts" / f"{name}.py", encoding="utf8").read()
        for m in re.finditer(
                r"(?:absolute_threshold|accuracy_threshold)\s*=\s*([0-9.]+)", src):
            if float(m.group(1)) == want:
                offenders.append(f"{name}: {m.group(0)}")
    assert not offenders, (
        "the acceptance value written out instead of read from config: "
        + "; ".join(offenders))


def test_the_exporter_falls_back_to_the_same_constant():
    """Script 11 prefers the manifest and falls back to `cfg`. With the two
    agreeing the fallback is harmless; with them disagreeing it decided which
    Rashomon set the dashboard published."""
    src = io.open(ROOT / "scripts" / "11_export_dashboard_data.py",
                  encoding="utf8").read()
    assert "cfg.MSE_ACCEPTANCE" in src


# --------------------------------------------------------------------------- #
# What the docs say about it
# --------------------------------------------------------------------------- #

_AUDIT_THRESHOLD = re.compile(
    r"acceptance criterion is MSE ≤ ([0-9.]+)")


def test_the_audit_quotes_the_threshold_it_is_measured_at():
    """The AUDIT said 1.0 because it read the manifest. Prose drifts the same
    way code does, and this is the sentence that drifted."""
    text = io.open(ROOT / "docs" / "AUDIT.md", encoding="utf8").read()
    found = _AUDIT_THRESHOLD.findall(text)
    assert found, "the AUDIT no longer states the acceptance criterion"
    for v in found:
        assert float(v) == float(cfg.MSE_ACCEPTANCE), (
            f"AUDIT states MSE <= {v}, config says {cfg.MSE_ACCEPTANCE}")


def test_the_manifest_comment_does_not_contradict_the_value():
    """A comment naming a different number is the same defect in prose."""
    text = io.open(MANIFESTS["guntersville"], encoding="utf8").read()
    block = text.split("acceptance:")[0].rsplit("evaluation:", 1)[-1]
    stale = [v for v in re.findall(r"\b([0-9]+\.[0-9])\s*degC\^2", block)
             if float(v) != float(cfg.MSE_ACCEPTANCE)]
    assert not stale, f"the comment quotes {stale}, the value is {cfg.MSE_ACCEPTANCE}"


# --------------------------------------------------------------------------- #
# It still does something
# --------------------------------------------------------------------------- #

def test_the_threshold_separates_the_field_rather_than_waving_it_through():
    """An acceptance that admits everything is not a requirement.

    Measured on the committed assimilation sweep when it is present; skipped
    rather than guessed when it is not.
    """
    import pandas as pd
    path = cfg.OUTPUT_DIR / "rashomon_assimilation.csv"
    if not path.exists():
        pytest.skip("the assimilation sweep has not been run here")
    d = pd.read_csv(path)
    if "loss" not in d.columns or d.empty:
        pytest.skip("no loss column to apply the criterion to")
    n = int((d["loss"] <= float(cfg.MSE_ACCEPTANCE)).sum())
    assert 0 < n < len(d), (
        f"{n} of {len(d)} candidates admitted: the criterion decides nothing")
