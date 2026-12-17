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


def _act(d) -> float:
    """Integrated autocorrelation time, by Geyer's initial positive sequence.

    The variance of a mean over a dependent series is its variance over n
    times this, so the ACT is exactly the span a block has to cover. Both
    bootstraps below used to take it from the LAG-1 correlation alone,
    `-1/log|a1|`, which is the right answer only if the series decays like an
    AR(1). A difference of two error series does not: the shared signal
    cancels and leaves a mixture whose tail is slower than its first lag
    suggests. Lag-1 then returns a block SHORTER than the correlation it is
    meant to span, and resampling destroys the dependence the block bootstrap
    exists to preserve.

    Measured on a null where every candidate is equally good -- so a 95%
    interval should call 5% of them distinguishable -- the forecast half ran
    at a block of 2.5 against an ACT of 5.1, giving intervals 0.55x the width
    they needed and calling 27% of genuine ties "distinguishable". Geyer's
    estimator sums the autocovariance in adjacent pairs and stops at the first
    non-positive pair, which is the standard way to truncate a noisy tail
    without choosing a cutoff by hand.
    """
    d = np.asarray(d, dtype="float64")
    n = len(d)
    if n < 8:
        return 1.0
    d = d - d.mean()
    var = float(d @ d) / n
    if not np.isfinite(var) or var <= 0:
        return 1.0
    maxlag = min(n // 4, 1000)
    total, k = 0.0, 1
    while k + 1 <= maxlag:
        pair = (float(d[:-k] @ d[k:])
                + float(d[:-(k + 1)] @ d[k + 1:])) / (n * var)
        if not np.isfinite(pair) or pair <= 0:
            break
        total += pair
        k += 2
    return max(1.0 + 2.0 * total, 1.0)


#: Blocks span this many correlation times. Swept against the null above:
#: below 2 the interval is clearly too narrow, and past 3 it stops improving
#: while spending evidence, so 3 is where the curve flattens rather than a
#: round number someone liked.
_BLOCK_FACTOR = 3.0

#: The two halves keep DIFFERENT floors, and that is measured rather than
#: assumed. The review proposed giving the forecast half the hourly half's
#: floor of 10. Swept against the null, the floor turns out to be inert: at
#: factor 3 the forecast rate is 10.0% for every floor from 1 to 5 and 10.6%
#: at 10. The lag-1 block estimate was the whole defect, not the missing
#: floor, so the floor is left where it was.
#:
#: It is not harmless either. A floor of 10 applied to ROW-level resampling
#: spans ten consecutive leads of the same issue, which quietly repairs the
#: naive row-wise framing that `leader_verdicts_by_origin` exists to be
#: contrasted with -- the interval stops widening when whole origins are
#: resampled, and the function's defining property goes with it.
_BLOCK_FLOOR_HOURLY = 10
_BLOCK_FLOOR_ORIGIN = 1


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

    THE BLOCK LENGTH WAS WRONG HERE LONGER THAN ANYWHERE ELSE. `_act`'s
    docstring says "both bootstraps below used to take it from the LAG-1
    correlation alone" and names the two it fixed; this was the third, and
    it kept `-1/log|a1|` while they moved on. On the reservoir traces the
    ACT-based block is a median 1.53x the lag-1 one and up to 2.66x, so
    every `select_ci` and `holdout_ci` this has written to `series.json`
    was narrower than the correlation in the series supports.

    The series whose correlation matters is the SQUARED error, because the
    mean of that is what the RMSE is the root of. The signed residual is
    not the thing being averaged, and on this record it decorrelates faster
    than its own square.

    `acf1` is still reported, because it describes the record and a reader
    who has been looking at it should not find it silently gone, but it no
    longer sets the block or the effective n. `n_eff` is now `n / act`,
    which is what an integrated autocorrelation time means, rather than the
    AR(1) expression that only agrees with it for an AR(1).
    """
    err = np.asarray(err, dtype="float64")
    err = err[np.isfinite(err)]
    n = len(err)
    if n < 40:
        return {}

    sq = err ** 2
    act = _act(sq)
    block = int(min(max(round(_BLOCK_FACTOR * act), _BLOCK_FLOOR_HOURLY),
                    max(n // 8, _BLOCK_FLOOR_HOURLY)))

    a1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    if not np.isfinite(a1):
        a1 = 0.0
    n_eff = n / max(act, 1.0)

    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]

    boots = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "rmse": round(float(np.sqrt(sq.mean())), 4),
        "rmse_lo": round(float(lo), 4),
        "rmse_hi": round(float(hi), 4),
        "acf1": round(a1, 4),
        "act": round(float(act), 2),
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


def acceptance_verdict(rmse_lo: float, rmse_hi: float,
                       acceptance_mse: float) -> str:
    """Where a candidate's RMSE interval sits against the Rashomon boundary.

    The acceptance criterion is stated on MSE and the bootstrap reports
    RMSE, so the comparison happens on one scale or the other and this
    takes the root rather than squaring an interval end -- squaring is the
    same answer here, both being positive, but the root is the direction
    the criterion reads in and costs nothing.

    `inside` means the whole interval satisfies the criterion, `outside`
    that none of it does, `straddles` that the evidence does not decide.
    The boundary itself belongs to `inside`, because the criterion is
    MSE <= acceptance: an interval ending exactly on it is entirely within
    the set. The other end is not symmetric for the same reason -- an
    interval STARTING exactly on the boundary contains a point that
    satisfies the criterion, so it straddles rather than sitting outside.
    The asymmetry is in the `<=`, not in the arithmetic.
    """
    thr = float(acceptance_mse) ** 0.5
    if rmse_hi <= thr:
        return "inside"
    if rmse_lo > thr:
        return "outside"
    return "straddles"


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
        block = int(min(max(round(_BLOCK_FACTOR * _act(d)),
                            _BLOCK_FLOOR_HOURLY),
                        max(n // 8, _BLOCK_FLOOR_HOURLY)))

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


def leader_verdicts_by_origin(residuals: dict, leader_id: str,
                              draws: int = 2000, seed: int = 0) -> dict:
    """Which FORECAST candidates the evidence cannot separate from the leader.

    `residuals` maps a model_id to (origins, valid_times, errors): one entry
    per scored (origin, lead) row, exactly as a rolling-origin backtest
    produces them.

    THE RESAMPLING UNIT IS THE ORIGIN, and that is the whole difference from
    `leader_verdicts`. Every lead in one issued forecast comes from a single
    fitted model reading a single state of the world, and when that issue is
    wrong it is usually wrong across the horizon. Resampling its rows
    independently would count one mistake as sixty-one and report an interval
    far tighter than the record earns. So whole origins are drawn, with all
    their leads attached, and the effective n is counted in origins.

    Rows are still PAIRED on (origin, valid_time) before anything is
    resampled. The generic backtest lets each architecture drop the rows it
    personally cannot use, so two candidates do not necessarily hold the same
    (origin, lead) grid; differencing them as issued would compare one model's
    hours against another's.

    The statistic is the difference in POOLED RMSE rather than the simulation
    half's mean squared-error difference, because that is the number the
    forecast table beside it reports. The VERDICT barely cares: RMSE is
    monotone in MSE, so every draw lands on the same side of zero under both
    and the two intervals exclude zero together, save for a knife edge where
    the 2.5% quantile is interpolated between neighbouring draws of opposite
    sign. Checked over 300 synthetic benches straddling the boundary rather
    than argued: no disagreement. Only the printed units change.
    """
    if leader_id not in residuals:
        return {}

    def keyed(entry) -> dict:
        origins, times, errs = entry
        return {(o, t): e for o, t, e in zip(origins, times, errs)
                if np.isfinite(e)}

    lead = keyed(residuals[leader_id])

    out: dict = {}
    for mid, entry in residuals.items():
        if mid == leader_id:
            out[mid] = {"is_leader": True}
            continue

        by_origin: dict = {}
        for k, e in keyed(entry).items():
            ref = lead.get(k)
            if ref is not None:
                by_origin.setdefault(k[0], []).append((ref, e))
        keys = sorted(by_origin)
        n = len(keys)
        # Forty shared origins, the same floor the hourly half puts on its
        # paired rows and for the same reason: below it a percentile interval
        # describes the resampler rather than the record.
        if n < 40:
            out[mid] = None
            continue

        ss_a = np.array([sum(p[0] ** 2 for p in by_origin[k]) for k in keys])
        ss_b = np.array([sum(p[1] ** 2 for p in by_origin[k]) for k in keys])
        cnt = np.array([len(by_origin[k]) for k in keys], dtype="float64")

        # Block length from the per-origin DIFFERENCE series, which is what
        # gets resampled. The length now comes from the ACT rather than from
        # the lag-1 correlation: this ran at a block of 2.5 against an ACT of
        # 5.1 and called 27% of genuine ties apart. The floor stays at 1 --
        # see _BLOCK_FLOOR_ORIGIN, where the sweep that says so is recorded.
        d_per = (ss_b - ss_a) / cnt
        block = int(min(max(round(_BLOCK_FACTOR * _act(d_per)),
                            _BLOCK_FLOOR_ORIGIN),
                        max(n // 4, _BLOCK_FLOOR_ORIGIN)))

        rng = np.random.default_rng(seed)
        nb = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(draws, nb))
        idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]

        # Pooled, not the mean of per-origin RMSEs: an origin that lost half
        # its leads to a missing forcing carries half the weight, which is
        # how much evidence it actually brought.
        rows = cnt[idx].sum(axis=1)
        delta = (np.sqrt(ss_b[idx].sum(axis=1) / rows)
                 - np.sqrt(ss_a[idx].sum(axis=1) / rows))
        lo, hi = (float(x) for x in np.percentile(delta, [2.5, 97.5]))

        # The OBSERVED difference, not the mean of the draws. The draws are
        # there to describe how far this number could have fallen, and a
        # point estimate taken from them reports the resampling instead.
        obs = float(np.sqrt(ss_b.sum() / cnt.sum())
                    - np.sqrt(ss_a.sum() / cnt.sum()))

        out[mid] = {
            "delta_vs_leader": round(obs, 5),
            "lo": round(lo, 5),
            "hi": round(hi, 5),
            "distinguishable": bool(lo > 0 or hi < 0),
            # `n_paired` counts ORIGINS here and HOURS on the simulation
            # half; `unit`, set by `for_page`, is what says which.
            "n_paired": int(n),
            "n_rows": int(cnt.sum()),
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


def verdict_label(v: dict) -> str:
    """How one leader comparison reads, in a phrase, with the sign honoured.

    `delta_vs_leader` is CANDIDATE minus LEADER -- squared error in the
    hourly half, RMSE in the forecast half -- so a NEGATIVE delta is a
    candidate that scored lower than the leader, which is better.

    Both producers used to caption anything the interval separated as
    "worse than leader", in either direction. That held for exactly as long
    as the leader was crowned on the block it was then measured on, where
    nothing could come out ahead of it. Findings C5 and C6 moved selection
    onto the select window and the verdicts onto the hold-out, and the first
    run after that returned three candidates beating the leader by 0.2 degC
    with an interval nowhere near zero -- every one of them captioned
    "worse than leader". The label was not re-read when the thing it
    described changed shape.
    """
    if not v:
        return "not compared"
    if v.get("is_leader"):
        return "leader"
    if "distinguishable" not in v:
        return "not compared"
    if not v["distinguishable"]:
        return "INDISTINGUISHABLE"
    return ("better than leader" if v["delta_vs_leader"] < 0
            else "worse than leader")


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
