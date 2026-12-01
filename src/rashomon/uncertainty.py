"""How much of a ranking the evidence actually supports.

A leaderboard of point estimates says a model is better than another. On an
hourly environmental record that claim is usually not in the data: residuals
carry lag-1 autocorrelation around 0.96, so four and a half thousand rows
hold roughly eighty independent observations, and differences in the third
decimal are noise wearing a decimal point.

This computes intervals that keep the correlation, and -- more usefully --
the PAIRED comparison of each candidate against the leader, which is what
decides whether a gap is real.

Why paired, and why it matters
------------------------------
Two models scored on the same hours see the same weather. Most of what makes
a row hard is shared, and comparing two marginal intervals throws that away:
overlapping intervals are a weak test that calls far too many pairs tied.
Differencing the two error series first cancels the shared component, and the
interval on the difference is much tighter than either interval alone.

Measured on this project's own record: comparing marginal intervals called
78% of candidates indistinguishable from the leader. The paired test is the
sharper instrument, and the honest number is whatever it reports.
"""
from __future__ import annotations

import numpy as np


def block_bootstrap(err, ref_err=None, draws: int = 2000,
                    seed: int = 0) -> dict:
    """Uncertainty on RMSE, with the serial correlation kept.

    An ordinary bootstrap resamples rows independently and so assumes they
    carry independent information. These do not. A moving-block bootstrap
    resamples contiguous runs instead, so whatever correlation lives inside
    a block survives into the resample.

    The block length comes from each series' own decorrelation time rather
    than a fixed constant, because a 336-hour moving average decorrelates
    far more slowly than a 72-hour one and one block length cannot be right
    for both.

    `ref_err` makes it a PAIRED comparison: the same resampled indices are
    applied to both series, so the shared difficulty of each hour cancels.
    """
    err = np.asarray(err, dtype="float64")
    err = err[np.isfinite(err)]
    n = len(err)
    if n < 40:
        return {}

    a1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    if not np.isfinite(a1):
        a1 = 0.0
    tau = -1.0 / np.log(abs(a1)) if 0.0 < abs(a1) < 1.0 else 1.0
    block = int(min(max(3.0 * tau, 10), max(n // 8, 10)))
    n_eff = n * (1 - abs(a1)) / (1 + abs(a1))

    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]

    sq = err ** 2
    boots = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "rmse": round(float(np.sqrt(sq.mean())), 4),
        "rmse_lo": round(float(lo), 4),
        "rmse_hi": round(float(hi), 4),
        "acf1": round(a1, 4),
        "n": int(n),
        "n_eff": int(round(n_eff)),
        "block": block,
    }

    if ref_err is not None:
        ref = np.asarray(ref_err, dtype="float64")
        m = min(len(ref), n)
        d = sq[:m] - ref[:m] ** 2
        bd = d[idx[:, :m] % m].mean(axis=1) if m < n else d[idx].mean(axis=1)
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        out["vs_ref_lo"] = round(float(dlo), 5)
        out["vs_ref_hi"] = round(float(dhi), 5)
    return out


def leader_verdicts(residuals: dict, leader_id: str, draws: int = 2000,
                    seed: int = 0) -> dict:
    """Which candidates the evidence cannot separate from the leader.

    `residuals` maps a model_id to (timestamps, errors). Pairing is done on
    COMMON TIMESTAMPS rather than by position, because candidates built on
    different feature sets survive different `dropna` calls and their error
    series are not the same rows -- 8,680 against 8,513 on this project's
    own bench. Pairing those by index would difference unrelated hours and
    report a confident interval around nothing.

    A candidate is `distinguishable` when the 95% interval on the mean
    squared-error difference excludes zero. Where it includes zero, the two
    models are tied on this evidence, whatever their point estimates say.
    """
    if leader_id not in residuals:
        return {}
    lead_t, lead_e = residuals[leader_id]
    lead = dict(zip(lead_t, lead_e))

    out: dict = {}
    for mid, (ts, errs) in residuals.items():
        if mid == leader_id:
            out[mid] = {"is_leader": True}
            continue
        pairs = [(lead[t], e) for t, e in zip(ts, errs)
                 if t in lead and np.isfinite(e) and np.isfinite(lead[t])]
        if len(pairs) < 40:
            out[mid] = None
            continue
        a = np.array([p[0] for p in pairs], dtype="float64")   # leader
        b = np.array([p[1] for p in pairs], dtype="float64")   # candidate

        # Block structure taken from the DIFFERENCE series, which is what is
        # being resampled. Its correlation is usually far lower than either
        # series' own -- the shared weather is exactly what cancels.
        d = b ** 2 - a ** 2
        n = len(d)
        # A zero-variance difference -- two identical models -- makes
        # corrcoef divide by zero and warn. The answer is 0 correlation,
        # which the guard below already supplies; the point is not to shout
        # about an edge case that is handled.
        with np.errstate(invalid="ignore", divide="ignore"):
            a1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if n > 2 else 0.0
        if not np.isfinite(a1):
            a1 = 0.0
        tau = -1.0 / np.log(abs(a1)) if 0.0 < abs(a1) < 1.0 else 1.0
        block = int(min(max(3.0 * tau, 10), max(n // 8, 10)))

        rng = np.random.default_rng(seed)
        nb = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(draws, nb))
        idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
        bd = d[idx].mean(axis=1)
        lo, hi = (float(x) for x in np.percentile(bd, [2.5, 97.5]))

        out[mid] = {
            "delta_vs_leader": round(float(d.mean()), 5),
            "lo": round(lo, 5),
            "hi": round(hi, 5),
            # The interval EXCLUDES zero. Written as `(lo > 0) == (hi > 0)`
            # this is wrong wherever an end touches zero: an interval of
            # [0, 0] -- two identical models -- scores False == False and
            # comes back "distinguishable", and so does [-1, 0], which
            # reaches zero and therefore cannot exclude it.
            "distinguishable": bool(lo > 0 or hi < 0),
            "n_paired": int(n),
            # The block length and the number of blocks the interval was
            # actually built from. A reader shown "tied" is entitled to know
            # how much evidence that verdict rests on: 4,501 paired hours at
            # this correlation are worth about 85 independent ones, and a
            # verdict from 85 is a different claim from a verdict from 4,501.
            "block": int(block),
            "n_eff": round(n / block, 1),
        }
    return out


def for_page(verdicts: dict, unit: str = "hours") -> dict:
    """Rename a verdict to the keys the dashboard reads.

    The page wants `ci_lo`/`ci_hi`/`effective_n`; `leader_verdicts` returns
    `lo`/`hi`/`n_eff`. Both spellings were in the tree at once -- the forecast
    script translated, the manifest runner did not -- so an example bench
    carried verdicts whose tooltip read "95% CI [undefined, undefined],
    effective n ~ undefined". The chip still appeared, which is why it
    survived: the failure was in the explanation, not the verdict, and a
    reader who did not hover saw nothing wrong.

    One translation, used by both producers, so the two cannot drift again.

    `unit` names what was resampled. The forecast half resamples whole
    ORIGINS and the simulation half pairs HOURS; "effective n ~ 85" is a very
    different claim between them, so the page is told which it is rather than
    assuming.
    """
    out: dict = {}
    for mid, v in verdicts.items():
        if not v:
            out[mid] = None
        elif v.get("is_leader"):
            out[mid] = {"is_leader": True}
        else:
            out[mid] = {
                "delta_vs_leader": v["delta_vs_leader"],
                "ci_lo": v["lo"], "ci_hi": v["hi"],
                "distinguishable": v["distinguishable"],
                "n_paired": v["n_paired"], "block_rows": v["block"],
                "effective_n": v["n_eff"], "unit": unit,
            }
    return out


def summarise(verdicts: dict) -> str:
    """One line for a console, because a count nobody prints is a count
    nobody acts on."""
    graded = [v for v in verdicts.values()
              if v and "distinguishable" in v]
    if not graded:
        return "no candidate could be compared with the leader"
    tied = sum(1 for v in graded if not v["distinguishable"])
    return (f"{tied} of {len(graded)} candidates are NOT distinguishable "
            f"from the leader ({tied / len(graded):.0%})")
