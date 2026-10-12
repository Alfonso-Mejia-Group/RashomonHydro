---
title: GFS forecast extraction pipeline scripts
source_file: raw/sources/guntersville-scripts/01-gfs-forecast-extraction-pipeline.md
created: '2026-10-06'
updated: '2026-10-06'
reviewed: '2026-10-06'
reviewed_bodies:
- 99b2caad02108f3a
- 9b7f75d05fea5a0b
- d5b7e4acd933442c
---

# GFS forecast extraction pipeline (scripts part 01)

Six scripts: `01_build_gfs.py`, `run_gfs_pass.ps1`, `supervise_gfs.ps1`, `register_task_elevated.ps1`, `extraction_status.py`, `seed_absent_ledger.py`.

Distilled into [[entities/gfs-extraction-pipeline]], [[concepts/silent-extraction-stall]], [[concepts/known-absent-ledger]].

## Key quotes

- "a cycle is either complete or absent -- never silently partial" (run_gfs_pass.ps1)
- "Partial refusal, not absence." (on 0-byte subsets at 18 connections)
- "Liveness must therefore be judged on OUTPUT, not existence."
- "SetThreadExecutionState ... does NOT prevent Modern Standby"
