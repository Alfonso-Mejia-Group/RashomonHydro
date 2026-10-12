---
title: Rashomon-set analysis scripts (03-07)
source_file: raw/sources/guntersville-scripts/04-rashomon-set-analysis.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 3be6c94d936b1633
- 9fe67afb04671ab0
- bb62a17bc9be1618
- e921b4eac6f188f5
---

# Rashomon-set analysis (scripts 03-07)

Driver scripts for the hindcast Rashomon analysis: `03_rashomon_assimilation.py` (enumerate, split, score, robustness, select), `04_rashomon_report.py` (manuscript tables: best, |R|, simplest/fewest-sensor/most-robust members, GP shrinkage, cost of causality, Pareto front, sparsity medians), `05_specification_complexity.py` (regenerate the ModelComplexity.xlsx accounting), `06_augment_sweep.py` (add spec complexity to the sweep CSV without refitting), `07_task_feasibility.py` (input availability by task and its effect on R). Code only; no numeric results recorded.

Derived pages: [[concepts/rashomon-set]], [[entities/rashomon-assimilation-sweep]], [[concepts/specification-complexity]], [[concepts/task-feasibility]].

## Key quotes

- "Causality is a dimension of the model space, not an assumption."
- "Scoring a model against a reference known to be wrong measures the reference, not the model."
- "Every Rashomon member uses depth-string temperatures, which no TVA system forecasts."
