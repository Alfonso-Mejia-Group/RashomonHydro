---
title: Known-absent ledger
description: Per (cycle, group) failure ledger that parks mirror-missing GFS cycles;
  descriptor-leak poisoning pitfall
created: '2026-10-06'
updated: '2026-10-06'
---

# Known-absent ledger

`data/weather/_absent.jsonl`: per `(cycle, fetch group)` failure counts that let the [[entities/gfs-extraction-pipeline]] stop re-requesting cycles the mirrors do not have (early 2021 is largely RDA-only). [[sources/01-gfs-forecast-extraction-pipeline]]

## Semantics
- Keyed by fetch group (`state`, `flux`), not output series, because a group is the unit of a fetch. INCOMPLETE log lines name the series, mapped back via `t2m,d2m -> state`, `dswrf -> flux`.
- Default: park after 3 failures for 21 days. Production passes use `--absent-threshold 1 --absent-cooldown-days 3`: with real failures no longer transient, waiting for three costs three ~10 h passes spent on exactly the missing cycles; the short cooldown bounds the cost of a network blip parking a good cycle.
- `seed_absent_ledger.py` replays `logs/gfs_pass_*.log` ("Dataset not available for group ..." / "INCOMPLETE <var> @ ...") into the ledger. One failure counts per key **per log file**, since one log is one pass - counting line hits would treat a pass's own retries as independent evidence.
- Records are append-only JSONL `{"k": "<cycle>|<group>", "r": "absent", "c": <count>, "t": <last failure>}`; `t` falls back to `1970-01-01T00:00:00Z` when no failure timestamp was recovered. The seeder appends to an existing ledger rather than replacing it, and writes every failing key, not just those over threshold: the threshold is applied when a pass reads the ledger, so it can be changed later without re-seeding. `--dry-run` writes nothing and prints the logs scanned, keys with any failure, the parked count per group, a failures-per-key histogram and a sample of parked keys; each parked key saves ~128 requests per pass. [[sources/02-gfs-forecast-extraction-pipeline-cont-1]]

## Pitfall: poisoned evidence

Logs before 2026-09-23 13:45 are untrustworthy: a file-descriptor leak (OSError 24) made every download a 0-byte file, which eccodes reported as "No valid message found", logged as unavailable. A 10-cycle probe found 9 of 10 parked cycles actually on the mirrors. Seeding from those logs would park recoverable cycles for 21 days, so the seeder refuses unless `--i-know-the-logs-are-clean` is passed. General rule: a failure ledger is only as good as the failure classification feeding it.
