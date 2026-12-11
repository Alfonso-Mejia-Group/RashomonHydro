"""The same inputs must give the same numbers.

A figure in a paper that cannot be reproduced from a commit is not
reproducible in any useful sense, and non-determinism is the quiet way that
happens: nothing fails, the numbers simply differ a little each time and
nobody can say which run the paper used.

Measured on two full runs of an example, the ONLY fields that differed were
runtime_seconds and holdout_runtime_seconds -- wall-clock timings, which
cannot be deterministic and are not scored. Every quantity that enters a
ranking was bit-identical.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import MANIFESTS
from rashomon import manifest as mf
from rashomon import taxonomy as tx
from rashomon import uncertainty as unc


@pytest.fixture(scope="module")
def bench():
    """The real bench if it is here, a synthetic stand-in otherwise."""
    from conftest import ROOT
    p = ROOT / "dashboard" / "data" / "bench.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf8"))
        return pd.DataFrame(d["uses"]["simulation"]["candidates"])
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame({
        "model_id": [f"m{i}" for i in range(n)],
        "family": ["Ridge"] * n,
        "feature_set": ["g"] * n,
        "level_skill": rng.uniform(0, 1, n),
        "shape_skill": rng.uniform(0, 1, n),
        "tail_skill": rng.uniform(0, 1, n),
        "drift_robustness": rng.uniform(0, 1, n),
        "input_loss_robustness": rng.uniform(0, 1, n),
        "dependency_surface": rng.integers(3, 30, n),
        "feature_attribution": rng.uniform(0, 1, n),
        "structural_transparency": rng.uniform(0, 1, n),
        "reproducibility": rng.uniform(0, 1, n),
        "is_probabilistic": False,
    })


def test_scoring_is_deterministic(bench):
    man = mf.load(MANIFESTS["guntersville"])
    tx.configure(man)
    prefs = tx.Preferences(axis_weights=dict(man.default_weights))
    a = tx.score(bench, prefs)
    b = tx.score(bench, prefs)
    for col in ("overall_score", "accuracy_score", "maintainability_score",
                "interpretability_score"):
        if col in a.columns:
            pd.testing.assert_series_equal(a[col], b[col])


def test_the_bootstrap_is_deterministic_for_a_seed():
    rng = np.random.default_rng(5)
    err = rng.normal(0, 1, 2000)
    a = unc.block_bootstrap(err, draws=300, seed=7)
    b = unc.block_bootstrap(err, draws=300, seed=7)
    assert a == b


def test_a_different_seed_moves_the_interval_but_not_the_estimate():
    """The point estimate is a fact about the data; the interval is an
    estimate about an estimate, and only the latter may move."""
    rng = np.random.default_rng(5)
    err = rng.normal(0, 1, 2000)
    a = unc.block_bootstrap(err, draws=300, seed=1)
    b = unc.block_bootstrap(err, draws=300, seed=2)
    assert a["rmse"] == b["rmse"]
    assert a["n"] == b["n"] and a["n_eff"] == b["n_eff"]
    assert (a["rmse_lo"], a["rmse_hi"]) != (b["rmse_lo"], b["rmse_hi"])


def test_leader_verdicts_are_deterministic():
    rng = np.random.default_rng(3)
    t = np.arange(2000, dtype="int64")
    resid = {f"m{i}": (t, rng.normal(0, 1 + 0.1 * i, 2000)) for i in range(4)}
    a = unc.leader_verdicts(resid, "m0", draws=300, seed=0)
    b = unc.leader_verdicts(resid, "m0", draws=300, seed=0)
    assert a == b


def test_provenance_records_whether_the_tree_was_clean():
    """A commit identifies the code only if the working tree matched it.

    A stamp reading abc1234 beside four modified files looks precise and is
    not, which is why the dirty flag matters as much as the hash.
    """
    from rashomon import provenance as pv
    st = pv.stamp(seed=0)
    for key in ("git_commit", "git_dirty", "python", "platform", "versions",
                "seed"):
        assert key in st, f"provenance omits {key}"
    assert isinstance(st["git_dirty"], bool)
    assert st["seed"] == 0


def test_runtime_is_recorded_but_never_scored():
    """REGRESSION guard. Two identical runs differ only in wall-clock
    timings; if one ever became a scored metric, the ranking would stop
    being reproducible and nothing would announce it."""
    man = mf.load(MANIFESTS["guntersville"])
    tx.configure(man)
    names = {m.name for m in tx.METRICS}
    assert "runtime_seconds" not in names
    assert "holdout_runtime_seconds" not in names


# --------------------------------------------------------------------------
# The forecast bench's candidate pool.
#
# The pool used to be decided at run time by a wall-clock probe: time each
# learner on two origins, project every (learner, architecture) pair, skip
# whatever projected past a seconds budget. The scored metrics were perfectly
# reproducible, so the determinism above held -- but the SET of candidates was
# a property of the machine. A regeneration on 2026-12-11 returned 43
# candidates where the committed bench had 55, same code and same data, just a
# busier box. Because `taxonomy.py` min-max normalises each axis against the
# pool actually in contention, losing twelve candidates rescales the normalised
# score of every candidate that remains, so this was the ranking moving, not
# merely the pool. The pool is now pinned in `scripts/forecast_pool.json` and
# only `--repool` changes it.
#
# These two tests are the pin's teeth. They are what fails when a learner or an
# architecture is added and the pool is not re-measured, which is the drift
# that nothing used to announce.
# --------------------------------------------------------------------------

def _pool_and_offered():
    """The pinned pool, and the pairs the repository actually offers."""
    from conftest import ROOT
    from guntersville import config as cfg
    from guntersville import forecast as F
    from rashomon.repository import build_repository

    doc = json.loads((ROOT / "scripts" / "forecast_pool.json")
                     .read_text(encoding="utf8"))
    offered = [f"{card.name}/{arch.name}"
               for card in build_repository()
               for arch in F.comparison_set(
                   card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS)]
    return doc, offered


def test_the_pinned_pool_accounts_for_every_pair_the_repository_offers():
    """Every offered pair is either scored or excluded, explicitly.

    A pair the pool does not mention would be dropped in silence, which is the
    whole failure mode. A pool entry the repository no longer offers is a
    stale pin that would quietly shrink the bench by one.
    """
    doc, offered = _pool_and_offered()
    pinned = set(doc["include"]) | set(doc["exclude"])

    unknown = sorted(set(offered) - pinned)
    stale = sorted(pinned - set(offered))
    assert not unknown, (
        f"{len(unknown)} pair(s) the repository offers are not in "
        f"scripts/forecast_pool.json: {unknown[:5]}. Re-measure with "
        f"`python scripts/15_export_forecast_bench.py --repool` and commit it.")
    assert not stale, (
        f"{len(stale)} pool entr(ies) name pairs the repository no longer "
        f"offers: {stale[:5]}. Re-measure with --repool and commit it.")
    assert not (set(doc["include"]) & set(doc["exclude"])), \
        "a pair cannot be both scored and excluded"
    assert len(offered) == len(set(offered)), "pair keys must be unique"


def test_the_pinned_pool_is_the_pool_the_committed_bench_was_scored_on():
    """The payload on disk must match the pin that governs it.

    If these drift apart, the dashboard is showing one pool while the next
    regeneration would produce another -- and because the axis scores are
    normalised against the pool, the two are not comparable.
    """
    from conftest import ROOT
    bench = ROOT / "dashboard" / "data" / "bench.json"
    if not bench.exists():
        pytest.skip("no bench payload here")
    d = json.loads(bench.read_text(encoding="utf8"))
    forecast = d.get("uses", {}).get("forecast")
    if not forecast:
        pytest.skip("bench carries no forecast half")

    doc, _ = _pool_and_offered()
    # The two baselines are unconditional and deliberately not in the pool.
    baselines = {"Persistence", "DampedPersistence"}
    scored = [c["model_id"] for c in forecast["candidates"]
              if c["model_id"] not in baselines]

    # Compared as sets: the pool file is sorted for a clean diff, while the
    # bench keeps repository order, and `_read_pool` restores that order.
    assert sorted(scored) == sorted(doc["include"]), (
        "the committed bench and the pinned pool disagree; "
        f"bench-only {sorted(set(scored) - set(doc['include']))[:5]}, "
        f"pool-only {sorted(set(doc['include']) - set(scored))[:5]}")
    assert (sorted(d["forecast_windows"]["skipped_pairs"])
            == sorted(doc["exclude"])), \
        "the bench's skipped_pairs and the pool's exclusions disagree"
