"""Mark which forecast candidates are distinguishable from the leader.

Paired moving-block bootstrap over ORIGINS (see PORTING_NOTES 32). Computed for
the top N by hold-out RMSE; below that the gap is large enough that the question
does not arise, and claiming a verdict for a comparison never run would be
worse than leaving it blank.

THE TEST ITSELF NOW LIVES IN THE FRAMEWORK. This script's job is to rebuild
the Guntersville candidates, which only it knows how to do; the statistics
are `rashomon.uncertainty.leader_verdicts_by_origin`, the same function the
manifest runner uses, and the key names come from the same `for_page`. Two
implementations of one test is how two halves of a payload come to disagree
about what "tied" means, and this file was the second implementation.

The move is not numerically free and that is expected rather than hidden. The
framework pairs rows on (origin, valid_time) before resampling, where this
script pooled whatever rows each model had at a shared origin, and it takes
the block length from the per-origin difference series rather than from the
leader's own RMSE path. Both are the more careful choice. The verdicts are
re-exported under them rather than reconciled against the old numbers.
"""
import importlib.util, json, sys, warnings
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", "scripts/15_export_forecast_bench.py")
bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)
from guntersville import gfs as g, forecast as F, config as cfg
from rashomon.repository import build_repository
from rashomon import forecasting as fx
from rashomon import uncertainty as unc

TOP_N = 20
DRAWS = 4000
SEED = 0

BENCH = Path("dashboard/data/bench.json")
b = json.loads(BENCH.read_text(encoding="utf8"))
cands = b["uses"]["forecast"]["candidates"]

frame = g.lead_resolved_frame()
features = [c for c in ("TA", "TD", "RW") if c in frame.columns]
o = pd.DatetimeIndex(sorted(frame.analysis_time.unique()))
ok = o[(o >= frame.valid_time.min() + pd.Timedelta(hours=cfg.FORECAST_WARMUP_HOURS))
       & (o <= frame.valid_time.max() - pd.Timedelta(hours=cfg.FORECAST_HORIZON_HOURS))
       & (o.tz_convert("UTC").hour % cfg.FORECAST_ISSUE_INTERVAL_HOURS == 0)]
cap = lambda x, n: x if len(x) <= n else [x[int(i * len(x) / n)] for i in range(n)]
# The same hold-out origins script 15 scores, by the same rule: inside the
# window AND verifying inside it. `t >= TEST_START` alone ran to 2024-09-27,
# sixteen days past the gage step that ends the record's usable part, so the
# verdicts were partly a bootstrap over a broken instrument.
hold = cap(fx.split_origins(ok, cfg.FORECAST_HORIZON_HOURS,
                            {"holdout": (bm.TEST_START, bm.TEST_END)})["holdout"], 240)
# Filtered on VALID time. On analysis_time the table keeps every observation a
# pre-boundary origin verified against -- sixteen days into the window it then
# scores -- and damped persistence is built from this table, so the leak
# reached a candidate and not only the scale. See script 15.
ref_fn = bm.climatology(frame[frame.valid_time < bm.SELECT_START], cfg.TARGET)

cards = {c.name: c for c in build_repository()}


def build(cand):
    """Reconstruct the architecture for a candidate row."""
    arch_name, learner = cand["architecture"], cand["learner"]
    if arch_name == "persistence":
        return F.Persistence()
    if arch_name == "damped-persistence":
        return F.DampedPersistence(climatology=ref_fn)
    card = cards.get(learner)
    if card is None:
        return None
    for a in F.comparison_set(card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS):
        if a.name == arch_name:
            return a
    return None


# BOTH the shortlist and the leader come from the SELECT window, and the
# verdicts are then measured on the hold-out. Ranking by `holdout_rmse` and
# testing on the same hold-out is selection and inference on one sample: the
# winner of a noisy maximum is biased upward by construction, so every gap to
# it is overstated and real ties get called apart. On a null of 30 equally
# good candidates that ran at 36% false "distinguishable" against a nominal
# 5%; pre-specifying the leader brings it to 7%. Screening the top N on the
# hold-out is the same peek one step earlier, so it moves too.
ranked = sorted([c for c in cands if c.get("rmse") is not None],
                key=lambda c: c["rmse"])[:TOP_N]
print(f"re-scoring {len(ranked)} candidates on {len(hold)} hold-out origins\n", flush=True)

errs = {}
for c in ranked:
    arch = build(c)
    if arch is None:
        print(f"  {c['model_id']:<44} could not rebuild, skipped", flush=True)
        continue
    # Same common row set the sweep used, or the comparison reintroduces the
    # very unevenness it is meant to measure.
    r = F.backtest(arch, frame, features, hold,
                   train_window_hours=bm.TRAIN_WINDOW_HOURS,
                   refit_every=bm.REFIT_EVERY,
                   score_columns=["anchor_obs"])
    r = r[np.isfinite(r.error)]
    errs[c["model_id"]] = (r["origin"].to_numpy(),
                           r["valid_time"].to_numpy(),
                           r["error"].to_numpy(dtype="float64"))
    print(f"  {c['model_id']:<44} RMSE {np.sqrt(np.mean(r.error**2)):.4f}"
          f"  origins {r['origin'].nunique()}", flush=True)

leader = ranked[0]["model_id"]
verdicts = unc.leader_verdicts_by_origin(errs, leader, draws=DRAWS, seed=SEED)
# One translation to the page's key names, shared with the manifest runner
# and with script 19, so the three producers of this field cannot drift.
out = unc.for_page(verdicts, unit="origins")

for c in cands:
    c["vs_leader"] = out.get(c["model_id"])
b["forecast_windows"]["leader"] = leader
b["forecast_windows"]["distinguishability_top_n"] = TOP_N
BENCH.write_text(json.dumps(b, indent=1, ensure_ascii=False), encoding="utf8")

print(f"\nleader: {leader}\n")
print(f"{'candidate':<44}{'delta':>8}{'95% CI':>20}  verdict")
for c in ranked[1:]:
    v = out.get(c["model_id"])
    if not v or "distinguishable" not in v:
        continue
    print(f"{c['model_id']:<44}{v['delta_vs_leader']:>8.3f}"
          f"  [{v['ci_lo']:>6.3f},{v['ci_hi']:>7.3f}]  "
          f"{unc.verdict_label(v)}")
nd = sum(1 for v in out.values() if v and v.get("distinguishable") is False)
print(f"\n{nd} of {len(errs)-1} compared candidates are indistinguishable from the leader")
# Counted and said out loud, because it is the one outcome a table ordered by
# SELECT rmse cannot show. The leader is chosen on select and the verdict is
# measured on the hold-out, so a candidate beating the leader here is not a
# contradiction -- it is the finding.
nb = sum(1 for v in out.values()
         if v and v.get("distinguishable") and v.get("delta_vs_leader", 0) < 0)
if nb:
    print(f"{nb} of them BEAT the leader on the hold-out by more than the "
          f"interval, which a ranking on select rmse does not show")
