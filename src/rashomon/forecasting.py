"""Rolling-origin forecast evaluation, driven by a manifest.

A forecast is scored the way it would be used: at each origin the model sees
only data strictly before that time, issues a trajectory for the whole
horizon, and is verified against what actually happened. Nothing here knows
what a reservoir is; architectures arrive through the registry.

The frame
---------
Evaluation needs one row per (origin, lead):

    analysis_time   when the forecast was issued
    valid_time      when it verifies -- analysis_time + lead
    lead_hour       the lead, in hours
    <target>        the observation at valid_time, or NaN where there is none
    anchor_obs      the observation at analysis_time
    <exog>          inputs, at valid_time

Two ways to get one. A project with a real forecast archive -- numerical
weather prediction, a published schedule -- supplies it from its adapter,
and that is the only arrangement that measures the operational system. A
project without one has `build_frame` construct it from observations, and
then what the inputs mean depends entirely on `inputs.source`:

    target_history   only the target's own past is used. Honest, and thin:
                     an anchor and a lead, which is persistence plus a
                     learned lead correction.
    observations     the RECORDED future is substituted for a forecast of
                     it. This is an upper bound and not a forecast. The
                     manifest loader refuses it unless told explicitly, and
                     results from it carry `perfect_forcing` so nothing
                     downstream can quote them as operational.

Why this file does not reimplement the backtest loop
----------------------------------------------------
Because one already exists and is already generic over architecture,
origins, training window and refit cadence. A second implementation of a
rolling-origin backtest is a second set of boundary conditions to get
wrong, and the two would diverge silently on exactly the edge cases that
matter. This supplies the frame, the origins and the scoring; the loop is
imported from wherever the manifest's architectures live.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Origins
# --------------------------------------------------------------------------- #

def operational_origins(index, issue_interval_hours: int, warmup_hours: int,
                        horizon_hours: int) -> list[pd.Timestamp]:
    """Forecast issue times, spaced at the cadence the model would run at.

    Only origins with `warmup_hours` of history behind them AND a full
    horizon of truth ahead are returned, so every scored forecast is
    complete. A horizon that shortens near the end of the record would mix
    long-lead and short-lead error into one average and flatter whichever
    candidates happened to be scored on fewer long leads.
    """
    idx = pd.DatetimeIndex(pd.Series(index).dropna().sort_values().unique())
    if len(idx) == 0:
        return []
    first = idx[0] + pd.Timedelta(hours=warmup_hours)
    last = idx[-1] - pd.Timedelta(hours=horizon_hours)
    step = max(1, int(issue_interval_hours))
    return [t for t in idx
            if first <= t <= last and t.hour % step == 0 and t.minute == 0]


# --------------------------------------------------------------------------- #
# Frame construction
# --------------------------------------------------------------------------- #

def build_frame(obs: pd.DataFrame, date_col: str, target: str,
                origins: list[pd.Timestamp], horizon_hours: int,
                exog: tuple[str, ...] = (), perfect_forcing: bool = False,
                lead_step_hours: float = 1.0) -> pd.DataFrame:
    """A (origin x lead) frame from a plain observation record.

    `exog` columns are carried at VALID time, which is only legitimate when
    the caller has established that their future values are genuinely known
    at issue time -- or has accepted, explicitly, that it is measuring an
    upper bound. `perfect_forcing` does not change the arithmetic; it is
    recorded on the result so the distinction survives into the output.
    """
    if not origins:
        return pd.DataFrame()

    series = (obs[[date_col, target] + [c for c in exog if c in obs.columns]]
              .dropna(subset=[date_col])
              .drop_duplicates(subset=[date_col])
              .set_index(date_col)
              .sort_index())

    step = max(float(lead_step_hours), 1e-9)
    leads = np.arange(step, horizon_hours + step / 2, step)

    blocks = []
    for origin in origins:
        valid = pd.DatetimeIndex([origin + pd.Timedelta(hours=float(h))
                                  for h in leads])
        block = pd.DataFrame({
            "analysis_time": origin,
            "valid_time": valid,
            "lead_hour": leads.astype("float64"),
        })
        # reindex rather than merge: a lead whose valid time is missing from
        # the record must survive as NaN and be counted, not vanish. A
        # forecast that silently skips the hours it cannot verify is scored
        # on an easier set than the one it would face.
        joined = series.reindex(valid)
        block[target] = joined[target].to_numpy()
        for c in exog:
            if c in joined.columns:
                block[c] = joined[c].to_numpy()
        anchor = series[target].reindex([origin]).to_numpy()
        block["anchor_obs"] = anchor[0] if len(anchor) else np.nan
        blocks.append(block)

    frame = pd.concat(blocks, ignore_index=True)
    frame.attrs["perfect_forcing"] = bool(perfect_forcing)
    return frame


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def _skill(pred, obs, ref) -> float:
    """1 - MSE/MSE_ref, clipped at 0, on the finite rows of all three."""
    pred = np.asarray(pred, dtype="float64")
    obs = np.asarray(obs, dtype="float64")
    ref = np.asarray(ref, dtype="float64")
    m = np.isfinite(pred) & np.isfinite(obs) & np.isfinite(ref)
    if m.sum() < 10:
        return float("nan")
    mse = float(np.mean((pred[m] - obs[m]) ** 2))
    mse_ref = float(np.mean((ref[m] - obs[m]) ** 2))
    if not np.isfinite(mse_ref) or mse_ref <= 0:
        return float("nan")
    return float(max(0.0, 1.0 - mse / mse_ref))


def score_run(res: pd.DataFrame, ref: np.ndarray,
              bands: tuple[tuple[int, int], ...] = ()) -> dict:
    """Metrics for one architecture-learner pair, from its backtest rows.

    `res` carries one row per (origin, lead) with `observed`, `predicted`,
    `origin` and `lead_hour`.

    Errors are reported BY LEAD BAND as well as overall, because a single
    RMSE across a whole horizon hides the one thing a reader needs: where
    the forecast stops being worth issuing.
    """
    if res is None or res.empty:
        return {}
    obs = res["observed"].to_numpy(dtype="float64")
    pred = res["predicted"].to_numpy(dtype="float64")
    ref = np.asarray(ref, dtype="float64")
    out: dict = {}

    out["level_skill"] = _skill(pred, obs, ref)

    finite = np.isfinite(obs)
    if finite.sum() >= 10:
        cut = float(np.nanquantile(obs[finite], 0.9))
        m = finite & (obs >= cut)
        out["tail_skill"] = (_skill(pred[m], obs[m], ref[m])
                             if m.sum() >= 10 else float("nan"))

    # Shape, per issued trajectory: does it peak when and where truth does?
    # The lead-resolved analogue of the simulation side's rolling window,
    # and the quantity a scheduling decision actually binds on.
    def peak_err(values: np.ndarray) -> float:
        t_err, m_err = [], []
        tmp = res.assign(_v=values)
        for _, g in tmp.groupby("origin"):
            o = g["observed"].to_numpy(dtype="float64")
            v = g["_v"].to_numpy(dtype="float64")
            ok = np.isfinite(o) & np.isfinite(v)
            if ok.sum() < 8:
                continue
            o, v = o[ok], v[ok]
            t_err.append(abs(int(v.argmax()) - int(o.argmax())) / len(o))
            m_err.append(abs(float(v.max()) - float(o.max())))
        if not t_err:
            return float("nan")
        spread = float(np.nanstd(obs)) or 1e-9
        return float(np.mean(t_err) + np.mean(m_err) / spread)

    e_m, e_r = peak_err(pred), peak_err(ref)
    out["shape_skill"] = (float(np.clip(1 - e_m / e_r, 0, 1))
                          if np.isfinite(e_m) and np.isfinite(e_r) and e_r > 0
                          else float("nan"))

    # Drift: skill in the last month of origins against the first. A model
    # that only works near its training data shows up here and nowhere else.
    month = pd.DatetimeIndex(res["origin"]).tz_localize(None).to_period("M")
    sk = []
    for _, g in res.assign(_m=month, _r=ref).groupby("_m"):
        if len(g) < 50:
            continue
        s = _skill(g["predicted"], g["observed"], g["_r"])
        if np.isfinite(s):
            sk.append(s)
    out["drift_robustness"] = (float(np.clip(sk[-1] / sk[0], 0, 1))
                               if len(sk) >= 2 and sk[0] > 0 else float("nan"))

    ok = np.isfinite(pred) & np.isfinite(obs)
    out["rmse"] = (float(np.sqrt(np.mean((pred[ok] - obs[ok]) ** 2)))
                   if ok.any() else float("nan"))
    out["bias"] = float(np.mean(pred[ok] - obs[ok])) if ok.any() else float("nan")
    out["n_scored"] = int(ok.sum())
    out["n_origins"] = int(res["origin"].nunique())

    lead = res["lead_hour"].to_numpy(dtype="float64")
    by_band = {}
    for lo, hi in (bands or ()):
        m = ok & (lead > lo) & (lead <= hi)
        if m.sum() >= 10:
            by_band[f"{lo}-{hi}h"] = round(
                float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2))), 4)
    out["rmse_by_band"] = by_band

    by_lead = {}
    for h in sorted(set(lead[ok].astype(int))):
        m = ok & (lead.astype(int) == h)
        if m.sum() >= 5:
            by_lead[str(h)] = round(
                float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2))), 4)
    out["rmse_by_lead"] = by_lead
    return out


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #

def backtest(architecture, frame: pd.DataFrame, features: list,
             origins: list, target: str, corrector=None,
             train_window_hours: float | None = None, refit_every: int = 1,
             score_columns: list | None = None) -> pd.DataFrame:
    """Score a forecast architecture the way it would be used.

    At each origin the model sees only data strictly before that time, issues
    a forecast for every available lead, and is scored against the truth at
    each valid time. One row per (origin, lead).

    `refit_every` refits on every Nth origin and reuses the fit in between,
    which is what an operational system does -- retraining is not free, and a
    candidate that only looks good when refitted at every origin has a cost
    that belongs on the maintainability axis rather than hidden in its
    accuracy.

    `score_columns` makes the scored rows IDENTICAL across architectures, and
    callers comparing architectures should pass the union of every
    architecture's `needs_columns()`.

    Without it each architecture drops only what it personally cannot use, so
    an anchored model loses every origin with no observation at issue time
    while a recursive one keeps them. Measured on the reservoir bench that
    was a 36/26 split at coverage 0.839 against 0.915 -- the recursive family
    scored on 9% more rows, and those rows turned out to be EASIER: restricting
    it to the common set moved its RMSE from 1.555 to 1.594 while every
    anchored model was unchanged. The gap it enjoyed was partly the evaluation
    set rather than the model. Candidates ranked on different evidence are not
    ranked at all.

    Rows missing a predictor at issue time are COUNTED, not imputed: filling
    the forcing would invent the signal the model is being asked to use. The
    count rides on the result as `rows_verified`, because a design scored on
    90% of its leads is not comparable to one scored on all of them.
    """
    results = []
    model = None
    skipped = 0
    for i, origin in enumerate(origins):
        history = frame[frame["valid_time"] < origin]
        if train_window_hours is not None:
            cut = origin - pd.Timedelta(hours=float(train_window_hours))
            history = history[history["valid_time"] >= cut]

        needed = list(features) + [target] + [
            c for c in (score_columns if score_columns is not None
                        else getattr(architecture, "needs_columns", lambda: [])())
            if c in frame.columns]
        history = history.dropna(subset=[c for c in needed if c in history])
        if len(history) < 50:
            continue

        issued = (frame[frame["analysis_time"] == origin]
                  if "analysis_time" in frame else None)
        if issued is None or issued.empty:
            continue
        n_issued = len(issued)
        issued = issued.dropna(subset=[c for c in needed if c in issued])
        skipped += n_issued - len(issued)
        if issued.empty:
            continue

        if model is None or (i % max(1, int(refit_every)) == 0):
            model = architecture
            model.fit(history, features, target=target)

        pred = model.predict(issued, features)

        if corrector is not None:
            recent = history.tail(corrector.window_hours)
            if len(recent):
                err = model.predict(recent, features) - recent[target].to_numpy()
                corrector.fit(err)
                pred = corrector.apply(pred, issued["lead_hour"].to_numpy())

        truth = issued[target].to_numpy(dtype="float64")

        # A bias correction shifts the mean without touching the posterior, so
        # the sd is only carried through when no corrector ran: a band centred
        # on a corrected mean but scaled by the uncorrected posterior is not
        # that model's interval.
        sd = None
        if corrector is None:
            try:
                sd = model.predict_sd(issued, features)
            except Exception:                            # noqa: BLE001
                sd = None

        block = pd.DataFrame({
            "origin": origin,
            "lead_hour": issued["lead_hour"].to_numpy(),
            "valid_time": issued["valid_time"].to_numpy(),
            "predicted": np.asarray(pred, dtype="float64"),
            "observed": truth,
            "error": np.asarray(pred, dtype="float64") - truth,
        })
        if sd is not None:
            block["predicted_sd"] = np.asarray(sd, dtype="float64")
        results.append(block)

    out = (pd.concat(results, ignore_index=True) if results
           else pd.DataFrame(columns=["origin", "lead_hour", "valid_time",
                                      "predicted", "observed", "error"]))
    out.attrs["skipped_rows"] = skipped
    total = len(out) + skipped
    # NOT `coverage`. That word already means the fraction of observations
    # inside a nominal interval on the simulation half (`measured_coverage`),
    # and a payload carrying both under names that differ by a prefix invites
    # exactly the reading it should prevent: a forecast row at "coverage 0.84"
    # looks like a badly calibrated band when it means a sixth of the horizon
    # had no verifying observation. Different question, different word.
    out.attrs["rows_verified"] = (len(out) / total) if total else 0.0
    return out
