"""Write numbers.tex: every measured value the manuscript quotes, as a macro.

    python docs/manuscript/make_numbers.py

The manuscript quotes no result as a literal. Each one is a macro defined
here from the exported bench payloads, so a regenerated bench changes the
paper by re-running this script rather than by hunting for stale decimals.

Sources, all produced by the repository's own exporters:

    dashboard/data/bench.json          reservoir, simulation and forecast
    dashboard/data/series.json         reservoir partition sizes, reference MSE
    dashboard/data/building.json       synthetic building example
    dashboard/data/appliances.json     UCI appliances example
    docs/figures/skill_vs_lead.csv     forecast skill by lead time

The first two and the last are in the repository. The building and
appliances payloads are not tracked; write them first by running
`rashomon` on each manifest in framework/examples. A source that is
absent is reported and its macros are written as \\textbf{??} so the gap is
visible in the compiled PDF rather than silently stale.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rashomon import taxonomy as tx  # noqa: E402

DATA = ROOT / "dashboard" / "data"
MISSING = r"\textbf{??}"
macros: dict[str, str] = {}
sources: list[str] = []


def put(name: str, value) -> None:
    assert name.isalpha(), name
    assert name not in macros, name
    macros[name] = str(value)


def f(x, nd=2) -> str:
    return MISSING if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def n(x) -> str:
    return f"{int(x):,}".replace(",", "{,}")


def pct(x) -> str:
    return f"{100 * x:.0f}"


def load(name: str):
    p = DATA / name
    if not p.exists():
        print(f"  absent: {p}")
        return None
    sources.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    return json.loads(p.read_text(encoding="utf8"))


def rank(payload, use, out, weights):
    df = pd.DataFrame(payload["uses"][use]["candidates"])
    prefs = tx.Preferences(model_use=tx.ModelUse(use),
                           output_type=tx.OutputType(out),
                           axis_weights=dict(weights))
    r = tx.score(df, prefs)
    return r[r.eligible].reset_index(drop=True), r


def verdicts(cands):
    v = [c["vs_leader"] for c in cands
         if isinstance(c.get("vs_leader"), dict)
         and "distinguishable" in c["vs_leader"]]
    tied = [x for x in v if not x["distinguishable"]]
    better = [x for x in v if x["distinguishable"] and x["delta_vs_leader"] < 0]
    worse = [x for x in v if x["distinguishable"] and x["delta_vs_leader"] > 0]
    return v, tied, better, worse


# --------------------------------------------------------------------------- #
# Reservoir, simulation
# --------------------------------------------------------------------------- #
bench = load("bench.json")
if bench:
    sim = bench["uses"]["simulation"]
    c = pd.DataFrame(sim["candidates"])
    put("RsvN", n(len(c)))
    put("RsvFamilies", c.family.nunique())
    put("RsvFeatureSets", c.feature_set.nunique())
    put("RsvTransforms", c.groupby(["ma", "align"]).ngroups)
    put("RsvProbN", int(c.is_probabilistic.sum()))
    put("RsvAcceptMSE", f(bench["acceptance_mse"], 1))
    put("RsvAcceptRMSE", f(np.sqrt(bench["acceptance_mse"]), 2))

    probs = sim["problems"]
    put("RsvProblems", len(probs))
    put("RsvSimpleSuffices",
        int(sum(p["ceiling"]["simple_suffices"] for p in probs.values())))

    eq = {"accuracy": 1, "maintainability": 1, "interpretability": 1}
    acc = {"accuracy": 5, "maintainability": 1, "interpretability": 1}
    det, _ = rank(bench, "simulation", "deterministic", eq)
    put("RsvEligible", n(len(det)))
    put("RsvFloored", n(len(c) - len(det)))
    top = det.iloc[0]
    put("RsvEqTop", top.model_id.replace("_", r"\_").replace("·", r"$\cdot$"))
    put("RsvEqTopFeatures", int(top.n_features))
    put("RsvEqTopScore", f(top.overall_score, 3))
    put("RsvEqTopSelect", f(top.level_skill, 3))
    put("RsvEqTopHoldout", f(top.holdout_level_skill, 3))
    put("RsvEqTopFamilyShare",
        int((det.head(10).family == top.family).sum()))
    put("RsvEqTopTenSpread", f(det.overall_score.iloc[0]
                               - det.overall_score.iloc[9], 3))
    da, _ = rank(bench, "simulation", "deterministic", acc)
    ta = da.iloc[0]
    put("RsvAccTop", ta.model_id.replace("_", r"\_").replace("·", r"$\cdot$"))
    put("RsvAccTopFeatures", int(ta.n_features))
    put("RsvAccTopSensors", int(ta.dependency_surface))
    put("RsvEqTopSensors", int(top.dependency_surface))
    put("RsvAccTopSelect", f(ta.level_skill, 3))
    put("RsvAccTopHoldout", f(ta.holdout_level_skill, 3))
    pr, _ = rank(bench, "simulation", "probabilistic", eq)
    put("RsvProbEligible", len(pr))
    put("RsvAccGain", f(ta.level_skill - top.level_skill, 2))

    # the accuracy leader, chosen on the selection window
    lead = c.loc[c.level_skill.idxmax()]
    put("RsvLeader", lead.model_id.replace("_", r"\_").replace("·", r"$\cdot$"))
    put("RsvLeaderSelect", f(lead.level_skill, 3))
    put("RsvLeaderHoldout", f(lead.holdout_level_skill, 3))
    put("RsvLeaderHoldoutRank",
        int((c.holdout_level_skill > lead.holdout_level_skill).sum()) + 1)
    best_h = c.loc[c.holdout_level_skill.idxmax()]
    put("RsvBestHoldout", f(best_h.holdout_level_skill, 3))
    put("RsvBestHoldoutModel", best_h.model_id.replace("_", r"\_").replace("·", r"$\cdot$"))
    put("RsvBestHoldoutSelect", f(best_h.level_skill, 3))
    scored = c[(c.level_skill > 0) & (c.holdout_level_skill > 0)]
    drop = scored.level_skill - scored.holdout_level_skill
    put("RsvLeaderDrop", f(lead.level_skill - lead.holdout_level_skill, 3))
    put("RsvMedianDrop", f(drop.median(), 3))
    put("RsvLeaderExcessDrop",
        f(lead.level_skill - lead.holdout_level_skill - drop.median(), 3))
    put("RsvScoredBoth", n(len(scored)))
    put("RsvDropFactor", f((lead.level_skill - lead.holdout_level_skill)
                           / (lead.level_skill - lead.holdout_level_skill
                              - drop.median()), 1))

    v, tied, better, worse = verdicts(sim["candidates"])
    put("RsvCompared", len(v))
    put("RsvTied", len(tied))
    put("RsvTiedPct", pct(len(tied) / len(v)))
    put("RsvBetter", len(better))
    put("RsvWorse", len(worse))
    put("RsvNeffLo", f(min(x["effective_n"] for x in v), 0))
    put("RsvNeffHi", f(max(x["effective_n"] for x in v), 0))
    put("RsvPaired", n(max(x["n_paired"] for x in v)))

    p = c[c.is_probabilistic]
    put("RsvCoverSelectMedian", pct(p.measured_coverage.median()))
    put("RsvCoverHoldoutMedian", pct(p.holdout_measured_coverage.median()))
    put("RsvCoverHoldoutLo", pct(p.holdout_measured_coverage.min()))
    put("RsvCoverHoldoutHi", pct(p.holdout_measured_coverage.max()))

    w = bench["windows"]
    put("RsvTrainEnd", w["train_end"])
    put("RsvSelectEnd", w["select_end"])
    put("RsvTestEnd", w["test_end"])
    put("RsvCommit", bench["provenance"]["git_commit"][:7])

    meta = next(iter(probs.values()))["meta"]
    put("RsvTrainRows", n(meta["n_rows"]))
    put("RsvAcfOne", f(meta["acf_lag1"], 4))

    # ----------------------------------------------------------------------- #
    # Reservoir, forecast
    # ----------------------------------------------------------------------- #
    fc = bench["uses"]["forecast"]["candidates"]
    fd = pd.DataFrame(fc)
    put("FcN", len(fd))
    put("FcArchitectures", fd.architecture.nunique() - 2)  # two are baselines
    put("FcLearners", fd.learner.nunique() - 2)   # two are baselines
    put("FcHorizon", bench["forecast_windows"]["horizon_hours"])
    fdet, _ = rank(bench, "forecast", "deterministic", eq)
    put("FcEligible", len(fdet))
    put("FcEqTop", fdet.iloc[0].model_id)
    fpr, _ = rank(bench, "forecast", "probabilistic", eq)
    put("FcProbTop", fpr.iloc[0].model_id)
    put("FcProbEligible", len(fpr))

    def row(mid):
        return fd[fd.model_id == mid].iloc[0]

    L = row(bench["forecast_windows"]["leader"])
    put("FcLeader", L.model_id)
    put("FcLeaderSelectRMSE", f(L.rmse, 2))
    put("FcLeaderHoldoutRMSE", f(L.holdout_rmse, 2))
    G = row("GLM/autoregressive")
    put("FcGlmSelectRMSE", f(G.rmse, 2))
    put("FcGlmHoldoutRMSE", f(G.holdout_rmse, 2))
    D = row("DampedPersistence")
    put("FcDampedSelectRMSE", f(D.rmse, 2))
    put("FcDampedHoldoutRMSE", f(D.holdout_rmse, 2))
    P = row("Persistence")
    put("FcPersSelectRMSE", f(P.rmse, 2))
    put("FcPersHoldoutRMSE", f(P.holdout_rmse, 2))
    put("FcHoldoutVerified", pct(L.holdout_rows_verified))
    put("FcSelectVerified", pct(L.rows_verified))

    v, tied, better, worse = verdicts(fc)
    put("FcCompared", len(v))
    put("FcTied", len(tied))
    put("FcBetter", len(better))
    put("FcWorse", len(worse))
    put("FcOrigins", max(x["n_paired"] for x in v))
    put("FcNeffLo", f(min(x["effective_n"] for x in v), 0))
    put("FcNeffHi", f(max(x["effective_n"] for x in v), 0))
    dv, gv = D.vs_leader, G.vs_leader
    put("FcDampedDelta", f(dv["delta_vs_leader"], 2))
    put("FcDampedLo", f(dv["ci_lo"], 2))
    put("FcDampedHi", f(dv["ci_hi"], 2))
    put("FcGlmDelta", f(gv["delta_vs_leader"], 2))
    put("FcGlmLo", f(gv["ci_lo"], 2))
    put("FcGlmHi", f(gv["ci_hi"], 2))

series = load("series.json")
if series:
    fr = series["frames"]["ma72|right"]
    put("RsvRefMSESelect", f(fr["mse_climatology"]["select"], 2))
    put("RsvRefMSEHoldout", f(fr["mse_climatology"]["holdout"], 2))
    one = next(iter(series["series"]["simulation"].values()))
    # candidates of the ranked pool that meet the requirement on selection:
    # MSE = (1 - skill) * MSE_ref, with the reference MSE of each frame
    ref = {k: v["mse_climatology"]["select"] for k, v in series["frames"].items()}
    cc = pd.DataFrame(bench["uses"]["simulation"]["candidates"])
    mse = (1 - cc.level_skill) * [ref[f"ma{m}|{a}"]
                                  for m, a in zip(cc.ma, cc["align"])]
    put("RsvPoolMembers", int(((cc.level_skill > 0) & (mse <= bench["acceptance_mse"])).sum()))
    # The Rashomon set of the ranked pool: its size, what decides membership,
    # and the most accurate and the simplest member.
    tau = bench["acceptance_mse"]
    cc["sel_mse"] = mse
    cc["hold_mse"] = (1 - cc.holdout_level_skill) * [
        series["frames"][f"ma{m}|{a}"]["mse_climatology"]["holdout"]
        for m, a in zip(cc.ma, cc["align"])]
    cc["member"] = (cc.level_skill > 0) & (cc.sel_mse <= tau)
    M = cc[cc.member]
    put("RsvPoolRatio", f(len(M) / len(cc), 2))
    put("RsvPoolPct", f(100 * len(M) / len(cc), 0))
    depth = cc.feature_set.str.contains("temp") | (cc.feature_set == "manual_selection")
    put("RsvDepthN", int(depth.sum()))
    put("RsvDepthMembers", int((cc.member & depth).sum()))
    put("RsvNoDepthN", int((~depth).sum()))
    put("RsvNoDepthMembers", int((cc.member & ~depth).sum()))
    put("RsvPoolHoldoutMeet", int((M.hold_mse <= tau).sum()))
    best = M.sort_values("sel_mse").iloc[0]
    simp = M.dropna(subset=["effective_dof"]).sort_values(
        ["effective_dof", "sel_mse"]).iloc[0]
    assert best.family == "SVR-linear" and simp.family == "PCR", (
        "the manuscript names these two families; the text needs revising")
    put("RsvPoolDofKnown", int(M.effective_dof.notna().sum()))
    put("RsvPoolBestSelectRMSE", f(np.sqrt(best.sel_mse), 2))
    put("RsvPoolBestHoldoutRMSE", f(np.sqrt(best.hold_mse), 2))
    put("RsvPoolSimplestDof", f(simp.effective_dof, 0))
    put("RsvPoolSimplestFeatures", int(simp.n_features))
    put("RsvPoolSimplestSelectRMSE", f(np.sqrt(simp.sel_mse), 2))
    put("RsvPoolSimplestHoldoutRMSE", f(np.sqrt(simp.hold_mse), 2))
    put("RsvPoolSimplestGap", f(abs(np.sqrt(simp.hold_mse) - np.sqrt(best.hold_mse)), 2))
    put("RsvSelectRows", n(one["select_ci"]["n"]))
    put("RsvHoldoutRows", n(one["holdout_ci"]["n"]))

    # Membership read as an INTERVAL rather than as a point estimate.
    #
    # `member` above is `sel_mse <= tau`, which answers "where does the
    # estimate sit" and not "what does the evidence establish". A Rashomon
    # set is defined by a threshold, so the second question is the one the
    # object is about: a candidate whose interval crosses the boundary has
    # not been shown to be inside it or outside it.
    #
    # `in_rashomon_set` is written per candidate by
    # scripts/20_acceptance_intervals.py from the bootstrapped select
    # interval; `acceptance_intervals` is its summary. Both are on the
    # SELECT window, because membership is a selection-time question.
    iv = [c["in_rashomon_set"] for c in bench["uses"]["simulation"]["candidates"]
          if c.get("in_rashomon_set")]
    ai = bench["uses"]["simulation"].get("acceptance_intervals")
    if iv and ai:
        thr = np.sqrt(ai["acceptance_mse"])
        put("RsvIntervalN", int(ai["compared"]))
        put("RsvIntervalInside", int(ai["inside"]))
        put("RsvIntervalOutside", int(ai["outside"]))
        put("RsvIntervalStraddles", int(ai["straddles"]))
        decided = int(ai["inside"]) + int(ai["outside"])
        put("RsvIntervalDecided", decided)
        put("RsvIntervalDecidedPct", f(100 * decided / ai["compared"], 1))

        # The point estimate against the same boundary, on the same
        # candidates, so the two columns of the paper's table are
        # commensurable. `member` above additionally gates on skill; this
        # does not, or the rows would not be comparable.
        pt_in = [v for v in iv if v["rmse"] <= thr]
        put("RsvPointInside", len(pt_in))
        cross = {(("in" if v["rmse"] <= thr else "out"), v["verdict"]): 0
                 for v in iv}
        for v in iv:
            cross[(("in" if v["rmse"] <= thr else "out"), v["verdict"])] += 1
        put("RsvPointInIntervalIn", cross.get(("in", "inside"), 0))
        put("RsvPointInIntervalOut", cross.get(("in", "outside"), 0))
        put("RsvPointInStraddles", cross.get(("in", "straddles"), 0))
        put("RsvPointOutIntervalIn", cross.get(("out", "inside"), 0))
        put("RsvPointOutIntervalOut", cross.get(("out", "outside"), 0))
        put("RsvPointOutStraddles", cross.get(("out", "straddles"), 0))

        # The straddler nearest the boundary from the inside: the candidate
        # the point estimate is most confident about among those the
        # interval cannot place.
        st = sorted((v for v in iv if v["verdict"] == "straddles"),
                    key=lambda v: v["rmse"])
        if st:
            put("RsvStraddleNearestRMSE", f(st[0]["rmse"], 3))
            put("RsvStraddleNearestLo", f(st[0]["ci_lo"], 3))
            put("RsvStraddleNearestHi", f(st[0]["ci_hi"], 3))
            put("RsvStraddleNearestMarginPct",
                f(100 * (thr - st[0]["rmse"]) / thr, 0))
        # Interval width at the median, for the methods section.
        put("RsvIntervalMedianWidth",
            f(float(np.median([v["ci_hi"] - v["ci_lo"] for v in iv])), 3))
        put("RsvIntervalMedianBlock",
            int(np.median([v["block_rows"] for v in iv])))

# --------------------------------------------------------------------------- #
# The kernlab constant-column exposure (H8).
#
# Measured from the reservoir modelling frame, not from a payload, so unlike
# every other figure here it needs the reservoir record, which is public but
# not committed. The result is cached
# beside this script and committed, so these macros still resolve in a checkout
# without the data; where the record IS present the cache is rewritten, and any
# drift then shows up as a diff rather than as quietly stale prose.
#
# The frame is the one the models train on -- the target-joined frame, not the
# raw reservoir record. Training windows are drawn from the former, so the
# latter would overstate how often a fit met kernlab's rule.
# --------------------------------------------------------------------------- #
H8_CACHE = HERE / "h8_windows.json"
H8_WINDOW = 360


def h8_measure():
    """Exposure stats from the reservoir record, or None when it is absent."""
    try:
        from guntersville import data as gdata
        fr = gdata.preprocess_extended(target_join="left")
    except Exception as exc:
        print(f"  absent: reservoir record ({type(exc).__name__}); using cache")
        return None
    out = {"window_rows": H8_WINDOW, "frame_rows": int(len(fr)), "columns": {}}
    for col in ("WHLA1_QS", "GVDA1_QS"):
        if col not in fr.columns:
            print(f"  absent: {col} in the modelling frame; using cache")
            return None
        v = np.asarray(fr[col], dtype="float64")
        sd = pd.Series(v).rolling(H8_WINDOW).std(ddof=1).dropna()
        best = cur = 0
        for flat in (v == 0):
            cur = cur + 1 if flat else 0
            best = max(best, cur)
        out["columns"][col] = {"constant_fraction": float((sd == 0).mean()),
                               "longest_flat_rows": int(best)}
    return out


h8 = h8_measure()
if h8 is not None:
    H8_CACHE.write_text(json.dumps(h8, indent=2, sort_keys=True) + "\n",
                        encoding="utf8")
    sources.append("reservoir record, via guntersville.data.preprocess_extended")
elif H8_CACHE.exists():
    h8 = json.loads(H8_CACHE.read_text(encoding="utf8"))
    sources.append(str(H8_CACHE.relative_to(ROOT)).replace("\\", "/")
                   + "  (cached; the record is not in this checkout)")
else:
    print(f"  absent: {H8_CACHE} AND the reservoir record")

if h8:
    put("RsvHEightWindow", h8["window_rows"])
    put("RsvHEightFrameRows", n(h8["frame_rows"]))
    # WHLA1_QS is in the FULL predictor set; GVDA1_QS survives expert selection.
    for col, which in (("WHLA1_QS", "Full"), ("GVDA1_QS", "Expert")):
        d = h8["columns"][col]
        put(f"RsvHEight{which}Pct", f(100 * d["constant_fraction"], 1))
        put(f"RsvHEight{which}Rows", n(d["longest_flat_rows"]))
        put(f"RsvHEight{which}Days", int(round(d["longest_flat_rows"] / 24)))

svl = ROOT / "docs" / "figures" / "skill_vs_lead.csv"
if svl.exists():
    sources.append("docs/figures/skill_vs_lead.csv")
    s = pd.read_csv(svl).set_index("lead_hour")
    col = s.columns[0]
    ceil = float(s["simulation_ceiling"].iloc[0])
    put("LeadCeiling", f(ceil, 3))
    for lead, name in ((24, "LeadSkillDayOne"), (120, "LeadSkillDayFive"),
                       (384, "LeadSkillDaySixteen")):
        put(name, f(float(s.loc[lead, col]), 2))
    put("LeadPersDayFive", f(float(s.loc[120, "persistence"]), 2))
    above = s.index[s[col] >= ceil]
    put("LeadAboveCeilingUntil", int(above.max()))

# --------------------------------------------------------------------------- #
# Building (synthetic)
# --------------------------------------------------------------------------- #
bld = load("building.json")
if bld:
    c = pd.DataFrame(bld["uses"]["simulation"]["candidates"])
    a = bld["acceptance"]
    put("BldN", len(c))
    put("BldAccept", f(a["acceptance"], 0))
    put("BldMembers", a["n_members"])
    put("BldRatio", f(a["ratio"], 2))
    e = c[c.eligible].sort_values("overall_score", ascending=False)
    trap = e[e.feature_set.isin(["with_badge", "all"])].iloc[0]
    hon = e[~e.feature_set.isin(["with_badge", "all"])].iloc[0]
    assert e.iloc[0].model_id in (trap.model_id, hon.model_id)
    put("BldTopIsBadge", "1" if e.iloc[0].model_id == trap.model_id else "0")
    put("BldBadgeMembers", int(e.feature_set.isin(["with_badge", "all"]).sum()))
    put("BldTrap", trap.model_id.replace("_", r"\_"))
    put("BldHonest", hon.model_id.replace("_", r"\_"))
    put("BldTrapScore", f(trap.overall_score, 3))
    put("BldHonestScore", f(hon.overall_score, 3))
    put("BldMargin", f(abs(trap.overall_score - hon.overall_score), 3))
    put("BldTrapSelect", f(trap.level_skill, 2))
    put("BldTrapHoldout", f(trap.holdout_level_skill, 2))
    put("BldHonestSelect", f(hon.level_skill, 2))
    put("BldHonestHoldout", f(hon.holdout_level_skill, 2))
    put("BldTrapDrift", f(trap.drift_robustness, 2))
    put("BldHonestDrift", f(hon.drift_robustness, 2))
    put("BldTrapSelectRMSE", f(np.sqrt(trap.select_mse), 1))
    put("BldTrapHoldoutRMSE", f(np.sqrt(trap.holdout_mse), 1))
    put("BldHonestSelectRMSE", f(np.sqrt(hon.select_mse), 1))
    put("BldHonestHoldoutRMSE", f(np.sqrt(hon.holdout_mse), 1))
    w = {x["name"]: x["weight"] for x in bld["axes"]}
    put("BldWAcc", f(w["accuracy"], 2))
    put("BldWCost", f(w["operating_cost"], 2))
    put("BldWAudit", f(w["auditability"], 2))
    # Smallest transfer of weight between accuracy and operating cost, in
    # either direction, at which the first-ranked candidate changes between
    # one that uses the badge counter and one that does not.
    BADGE = ("with_badge", "all")

    def first_is_badge(wa, wo):
        sc = (wa * e.accuracy_score + wo * e.operating_cost_score
              + w["auditability"] * e.auditability_score)
        return e.loc[sc.idxmax(), "feature_set"] in BADGE

    now = first_is_badge(w["accuracy"], w["operating_cost"])
    assert now == (e.iloc[0].feature_set in BADGE), "axis scores disagree with overall_score"
    # toward operating cost removes a badge leader; toward accuracy installs one
    sign = 1 if now else -1
    flip = None
    for step in np.arange(0.001, 0.3501, 0.001):
        wa, wo = w["accuracy"] - sign * step, w["operating_cost"] + sign * step
        if first_is_badge(wa, wo) != now:
            flip = (step, wa, wo)
            break
    put("BldFlipShift", f(flip[0], 3) if flip else MISSING)
    put("BldFlipAcc", f(flip[1], 3) if flip else MISSING)
    put("BldFlipCost", f(flip[2], 3) if flip else MISSING)
    put("BldFlipDir", "from accuracy to operating cost" if now
        else "from operating cost to accuracy")
    put("BldEqualTopIsBadge", "1" if first_is_badge(1 / 3, 1 / 3) else "0")
    cands = bld["uses"]["simulation"]["candidates"]
    leader = [x for x in cands if isinstance(x.get("vs_leader"), dict)
              and x["vs_leader"].get("is_leader")]
    put("BldLeaderIsBadge", "1" if leader and leader[0]["feature_set"] in BADGE else "0")
    free = [x["vs_leader"] for x in cands
            if x["feature_set"] not in BADGE and isinstance(x.get("vs_leader"), dict)
            and "distinguishable" in x["vs_leader"] and x.get("eligible")]
    put("BldFreeCompared", len(free))
    put("BldFreeBetter", sum(1 for x in free
                             if x["distinguishable"] and x["delta_vs_leader"] < 0))
    v, tied, better, worse = verdicts(bld["uses"]["simulation"]["candidates"])
    put("BldCompared", len(v))
    put("BldTied", len(tied))
    fcb = pd.DataFrame(bld["uses"]["forecast"]["candidates"])
    put("BldFcN", len(fcb))
    put("BldFcEligible", int(fcb.eligible.sum()))

# --------------------------------------------------------------------------- #
# Appliances (UCI)
# --------------------------------------------------------------------------- #
app = load("appliances.json")
if app:
    c = pd.DataFrame(app["uses"]["simulation"]["candidates"])
    a = app["acceptance"]
    put("AppN", len(c))
    put("AppAccept", n(a["acceptance"]))
    put("AppMembers", a["n_members"])
    put("AppBestMSE", n(round(a["best_loss"])))
    put("AppBeatRef", int((c.level_skill > 0).sum()))
    put("AppMaxSelect", f(c.level_skill.max(), 3))
    put("AppMaxHoldout", f(c.holdout_level_skill.max(), 3))
    v, tied, better, worse = verdicts(app["uses"]["simulation"]["candidates"])
    put("AppCompared", len(v))
    put("AppTied", len(tied))
    put("AppTiedPct", pct(len(tied) / len(v)))
    dec = c[c.feature_set == "indoor_decoys"].level_skill.max()
    put("AppDecoyMaxSelect", f(dec, 3))
    put("AppIndoorMaxSelect",
        f(c[c.feature_set == "indoor_only"].level_skill.max(), 3))

# --------------------------------------------------------------------------- #
lines = ["% GENERATED by docs/manuscript/make_numbers.py -- do not edit.",
         "% Sources:"]
lines += [f"%   {s}" for s in sources]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
print(f"wrote {len(macros)} macros to {HERE / 'numbers.tex'}")
