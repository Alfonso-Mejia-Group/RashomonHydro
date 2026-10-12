---
title: R-to-Python parity checks (scripts)
source_file: raw/sources/guntersville-scripts/03-r-to-python-parity-checks.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 0e0130501bc1b778
- 51f058aa8591425e
- 9f40924dea6b5527
---

Four parity scripts from `scripts/`: preprocessing NA-count parity, untuned-model parity, tuned-model (caret timeslice) parity against saved R outputs, and Python-vs-dashboard-JavaScript ranking parity.

Key quotes:

- "The R scripts embed their own console output as comments. Those counts are the only ground truth available without an R install" (`check_preprocess_parity.py`)
- "a reimplementation would only prove it agrees with itself" (`12_ranking_parity.py`)

Derived: [[syntheses/r-to-python-parity]], [[entities/ranking-parity-check]], [[entities/scripts-driver-layer]].
