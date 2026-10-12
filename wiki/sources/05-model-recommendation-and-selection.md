---
title: Model recommendation and selection scripts (08-10)
source_file: raw/sources/guntersville-scripts/05-model-recommendation-and-selection.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 3214ee56114867e5
- e921b4eac6f188f5
---

# Model recommendation and selection scripts (08-10)

Three demonstration drivers of the goal-directed selection framework, summarised in [[concepts/model-recommendation-framework]]; feasibility filtering is in [[concepts/task-feasibility]].

- `08_recommend.py` — `framework.recommend` under three personas (operational, regulatory, new site); writes `outputs/framework_candidates.csv`.
- `09_auto_recommend.py` — `autosearch.auto_recommend` for forecast (120 h lead), assimilation, and a deliberately infeasible case; writes `tradeoffs_<case>.png`, `candidates_<case>.csv` and a decision trail.
- `10_taxonomy_select.py` — enumerates MA window x alignment x feature set x {GPR-linear, GLM, SVR-linear, PCR} x hyperparameters, then ranks with `taxonomy.score` for simulation and forecast use; writes `selection_<use>_<label>.png/.csv`.

Key quote: "No hard constraints -- the user sets weights only, so the problem cannot be over-specified into infeasibility" (`10_taxonomy_select.py` docstring).
