---
title: Ranking parity check
description: '12_ranking_parity.py: gates agreement between Python taxonomy.score()
  and the dashboard JS ranking of Algorithm 2'
aliases:
- 12_ranking_parity.py
created: '2026-10-06'
updated: '2026-10-06'
---

`scripts/12_ranking_parity.py` guards that the two implementations of the paper's selection algorithm (Algorithm 2, steps 7 to 9: normalise, aggregate within a category, aggregate across categories) still agree. [[sources/03-r-to-python-parity-checks]]

## Why it exists

The step lives twice: `taxonomy.score()` in Python produces the paper's figures, and `scoreAll()` in `dashboard/src/js/20-ranking.js` drives the dashboard. The paper publishes one algorithm; nothing else stops the two drifting.

## Mechanism

- The JavaScript is **executed, not reimplemented**: `dashboard/tools/rank.js` loads the shipping modules under Node with a bare `window` stand-in, so the comparison is against the code the page really runs (a reimplementation would only agree with itself).
- Input is `dashboard/data/bench.json` (produced by `11_export_dashboard_data.py`).
- Every use x output mode (simulation/forecast x deterministic/probabilistic) is run under six weight vectors. Equal weights barely exercise aggregation, so zeroed, lopsided and per-metric-weighted cases are included.
- Compared: eligibility, overall score, each axis score (accuracy, maintainability, interpretability) at `atol=1e-12` (same IEEE-754 arithmetic, so anything larger is a real divergence), and the full ranking order including tie-breaks. That last check is why `taxonomy.score()` sorts with `kind="stable"`.
- Exit 0 on agreement, 1 otherwise, so it can gate a build.

## Known, unreconciled differences

Reported, not asserted; none fire on current data. Each is a behavioural choice to make deliberately:

1. Degenerate range for a relative metric: Python uses `np.isclose` (rtol 1e-5), JS an absolute 1e-12, so Python calls a wider band degenerate and gives the whole column 1.0.
2. Relative metric with no finite value anywhere: Python returns 0.5 (neutral), JS 1.0 (best). Python is more defensible, but changing JS alters what the page shows.
3. Metric in the taxonomy but absent from candidate columns: Python drops it and renormalises the category weights; JS scores it 0.5 and keeps its weight.

See also [[syntheses/r-to-python-parity]] for the R-port checks.
