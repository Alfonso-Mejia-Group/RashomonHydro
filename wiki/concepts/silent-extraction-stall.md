---
title: Silent extraction stall
description: 'S4U task never runs, modern standby, stale PID lock: judge liveness
  on output, not PID'
created: '2026-10-06'
updated: '2026-10-06'
---

# Silent extraction stall

Failure modes in which an unattended long-running extraction stops producing output while every liveness signal says it is fine. Observed on the [[entities/gfs-extraction-pipeline]]. [[sources/01-gfs-forecast-extraction-pipeline]]

## The three stalls

| Stall | Symptom | Fix |
|---|---|---|
| S4U scheduled task never runs | `schtasks /Run` says "SUCCESS: Attempted", state stays Ready, LastTaskResult 267011 (SCHED_S_TASK_HAS_NOT_RUN); scheduler silently declines to mint a logon token for the domain account | Abandon the task; run a detached supervisor loop (no elevation, no stored password) |
| Modern standby | Machine offers only S0 Low Power Idle (`powercfg /a`: S1-S3 unavailable). `SetThreadExecutionState(ES_SYSTEM_REQUIRED)` does NOT block it. 2026-09-19: 3.5 h alive at ~11% CPU writing nothing; 2026-09-27: suspended 16:45-06:53, ~200 cycles lost, log jumps across the gap | `PowerCreateRequest` + `PowerSetRequest(PowerRequestSystemRequired)`, held for the supervisor's whole lifetime (gaps between per-pass assertions were enough to sleep). System-only, so the display still blanks and locks |
| Live-PID / stale lock | 2026-09-18: a killed pass left an age-0 lock; age-based lock blocked successors 8.6 h | Lock stores the PID; dead PID clears it immediately |

## Invariant
**Judge liveness on output, not existence.** A live PID is not progress: when a new pass finds the lock held by a live PID but the newest pass log idle >= 30 min (well above the ~4 min slowest cycle), it declares the holder stalled, kills its process tree, and takes over the lock. [[sources/01-gfs-forecast-extraction-pipeline]]

That check only catches a process that is running but not writing (the 2026-09-19 case). It cannot catch modern standby that suspends the whole machine (2026-09-27): the supervisor and its watchdog are suspended too, so the log simply jumps from one timestamp to the next and the watchdog never fires. The only defence there is prevention - the lifetime power request.

Windows idle-sleep is driven by user-input idle and power requests, NOT by CPU load: a pass mid-fetch still sleeps on the timer (here 240 min on AC, 3 min on battery). Per-pass `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` in `run_gfs_pass.ps1` is process-scoped and released at pass end, but is ineffective against S0 Low Power Idle.

Also: interactive-logon tasks die from console control events (STATUS_CONTROL_C_EXIT 0xC000013A), the original reason S4U was tried.

