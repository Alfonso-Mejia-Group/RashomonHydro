---
title: Forecast search and benchmark (scripts 14, 15)
source_file: raw/sources/guntersville-scripts/08-forecast-search-and-benchmark.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 846c205d11ee3b5b
- e921b4eac6f188f5
---

# Forecast search and benchmark (scripts 14, 15)

Covers `scripts/14_forecast_search.py` (joint architecture x training-window x refit-cadence search on the lead-resolved GFS frame, with a `--synthetic` wiring check) and the first part of `scripts/15_export_forecast_bench.py` (learner x architecture backtest scoring, cost guard, export to the dashboard bench). The part ends mid-way through script 15's `main()`, after the cost-projection helper.

Key quotes:
- "This replaces the bench's old 'forecast' candidates, which were not forecasts"
- "1536 h (4 horizons) was best for every architecture, by a wide margin."
- "It is a gage outage, not an extraction gap, so it will not fill in."

Derived pages: [[entities/forecast-backtest-bench]], [[concepts/task-feasibility]].
