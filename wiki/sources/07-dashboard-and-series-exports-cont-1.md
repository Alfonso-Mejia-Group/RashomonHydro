---
title: Dashboard and series exports (cont. 1)
source_file: raw/sources/guntersville-scripts/07-dashboard-and-series-exports-cont-1.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 80d3336be7ed5f6c
---

# Dashboard and series exports (cont. 1)

Tail of `scripts/13_export_series.py` (per-candidate refit, bootstrap CI, GP sd band, measured coverage, JSON write) plus the detached PowerShell launchers `scripts/run_export.ps1` and `scripts/run_series.ps1`. Continues [[sources/06-dashboard-and-series-exports]].

Distilled into [[entities/dashboard-data-export]] (refit fidelity invariants, detached launchers).

## Key quotes
- "The subsampling is a display decision; the interval has to describe the metric the bench actually reports."
- "A detached process with its own console survives."
