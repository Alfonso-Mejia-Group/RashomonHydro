---
title: Dashboard and series exports (scripts 11, 13)
source_file: raw/sources/guntersville-scripts/06-dashboard-and-series-exports.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 02337f319065a20b
- 22eaa18daebd7d48
- 5475c434b849cc59
- afa98922fbc6d451
---

# Dashboard and series exports (scripts 11, 13)

Source code for `scripts/11_export_dashboard_data.py` (candidate bench -> `dashboard/data/bench.json`) and `scripts/13_export_series.py` (prediction traces -> `dashboard/data/series.json`). The source text is truncated mid-way through script 13's per-candidate loop (model fit and trace writing not shown).

Derived pages: [[entities/dashboard-data-export]], [[concepts/select-test-partitioning]], [[concepts/moving-block-bootstrap]].

Key quotes:
- "Picking the best of 416 by their test score and then reporting that same score is selection bias, however honest each individual metric is."
- "Resampling rows would therefore report an interval roughly nine times too narrow"
- "Imported rather than reimplemented so the partition boundaries and the embargo cannot drift away from the run that produced the metrics."
