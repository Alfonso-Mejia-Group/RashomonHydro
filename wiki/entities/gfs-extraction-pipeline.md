---
title: GFS extraction pipeline
description: 'Resumable GFS/GDAS point extraction for BFN 2021-2024: pass wrapper,
  supervisor, absent ledger, build check'
aliases:
- GFS archive
- run_gfs_pass
- supervise_gfs
created: '2026-10-06'
updated: '2026-10-06'
---

# GFS extraction pipeline

Resumable point extraction of GFS 0.25 deg forecasts (and GDAS analyses) for the BFN site, 2021-01-01 to 2024-12-31 18Z, into `data/weather/{gfs,gdas}/<cycle>/*.parquet`. Built from the ops scripts in [[entities/scripts-driver-layer]]. [[sources/01-gfs-forecast-extraction-pipeline]]

## Scope

- 4 cycles/day x 1,461 days = 5,844 cycles; 3 output series per cycle (`t2m`, `d2m` from fetch group `state`; `dswrf` from group `flux`) = 17,532 files expected.
- Leads 0-384 h at 3-hourly step (128 leads per group). Full horizon is a deliberate decision, not to be trimmed for speed.

## Components

| Script | Role |
|---|---|
| `run_gfs_pass.ps1` | One pass of `RetrieveGFSForecastData.py` with `--on-exist skip`; PID lock, stall takeover, per-pass log + one-line summary in `logs/gfs_passes.log` |
| `supervise_gfs.ps1` | Detached loop: pass, 5-min gap, repeat. Singleton lock; holds a Modern-Standby power request for its whole lifetime. Launched from the Startup folder; survives lock, not sign-out/reboot |
| `register_task_elevated.ps1` | Registers S4U task `GuntersvilleGFSPull` (3-hourly). Superseded: the task never runs (see [[concepts/silent-extraction-stall]]) |
| `extraction_status.py` | Files written vs 17,532 per model, newest cycle, last-write age |
| `seed_absent_ledger.py` | Replays pass logs into the [[concepts/known-absent-ledger]] |
| `01_build_gfs.py` | Consolidates the cycle archive into one wide parquet (`gfs.build()`) and sanity-checks it |

## Design invariants

- **Repetition is the retry.** Each pass writes only what is missing; the idle gap between passes is the backoff.
- **Complete or absent, never partial.** `--min-completeness 0.95` refuses to write a cycle below 95% of leads; INCOMPLETE cycles retry next pass.
- **Low concurrency.** 2 workers x 4 threads = 8 connections. 500 (10 x Herbie's default 50) was throttled to 100% failure; 18 passed a 12-lead test but in production 5,639 of 5,649 cached subsets came back 0 bytes while single probes of the same cycles returned ~500 KB valid GRIB. The mirror's failure mode is *partial refusal*, not absence.
- Redirect the extractor's output through `cmd.exe`, not PowerShell 5.1: PS wraps native stderr lines as NativeCommandError and, under `ErrorActionPreference=Stop`, aborts on the first log line.
- Kill a stalled pass with `taskkill /T` - multiprocessing children outlive a bare `Stop-Process` and keep competing for mirror connections.

## Build-time sanity check

`01_build_gfs.py` reports rows, cycles, analysis/valid ranges, per-column missingness and value ranges for TA/TD/RW, lead-grid regularity per cycle (`gfs.cycle_coverage`), then compares lead 0-5 h (`gfs.leadtime_slice`) against the BFN station met obs (training + validation CSVs) with bias / RMSE / r per variable and a monthly TA/TD table to catch seasonal dewpoint errors.
