---
title: Forecast search and benchmark (cont. 1)
source_file: raw/sources/guntersville-scripts/09-forecast-search-and-benchmark-cont-1.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 511043f805733ec0
---

# Forecast search and benchmark (cont. 1)

Tail of `scripts/15_export_forecast_bench.py` plus the two detached launchers `scripts/run_fcsearch.ps1` and `scripts/run_fcbench.ps1`. Distilled into [[entities/forecast-backtest-bench]].

## Key points
- Persistence and DampedPersistence baselines are scored once, outside the learner loop.
- Bench output records `forecast_windows` with `interim: true` and a reason: GFS ends 2023-05-31 and the gage is out 2022-07 to 2022-10.
- Launchers exist because harness-backgrounded python dies.

## Key quote
> emitting it inside the learner loop would put twelve identical baselines in the pool and flatter every relative score
