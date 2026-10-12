"""Seed the known-absent ledger from the extraction logs already on disk.

The ledger parks a cycle after three failed attempts. Starting from empty that
would take three more full passes -- roughly fifteen hours at the observed rate
-- before it saved anything, while every one of those passes re-ground the same
missing early-2021 cycles.

The evidence is already in `logs/gfs_pass_*.log`: every attempt logged either
"Dataset not available for group ..." or "INCOMPLETE <var> @ ...". This replays
those logs into the ledger so the parking takes effect on the next pass.

One failure is counted per (cycle, group) per LOG FILE, because one log file is
one pass -- counting raw line hits would treat a single pass's retries as
independent evidence.

    python scripts/seed_absent_ledger.py --dry-run     # report, write nothing
    python scripts/seed_absent_ledger.py               # write the ledger
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LEDGER = ROOT / "data" / "weather" / "_absent.jsonl"

#: Which fetch group each output series belongs to. INCOMPLETE lines name the
#: output, not the group, but the ledger is keyed by group because that is the
#: granularity of a fetch.
GROUP_OF = {"t2m": "state", "d2m": "state", "dswrf": "flux"}

UNAVAILABLE = re.compile(
    r"Dataset not available for group (?P<group>\w+) @ "
    r"(?P<cycle>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
)
INCOMPLETE = re.compile(
    r"INCOMPLETE (?P<var>\w+) @ "
    r"(?P<cycle>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
)
#: The timestamp at the head of the log line, used as the attempt time.
STAMP = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}) (?P<tm>\d{2}:\d{2}:\d{2})")


def cycle_key(cycle: str) -> str:
    return cycle[:4] + cycle[5:7] + cycle[8:10] + cycle[11:13]


def scan(log_dir: Path) -> tuple[dict, dict, list]:
    """(key -> failed pass count, key -> last attempt time, logs scanned)."""
    counts: dict[str, int] = defaultdict(int)
    last: dict[str, str] = {}

    logs = sorted(log_dir.glob("gfs_pass_*.log"))
    for log in logs:
        seen_this_pass: set[str] = set()
        try:
            text = log.read_text(encoding="utf8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            m = UNAVAILABLE.search(line) or INCOMPLETE.search(line)
            if not m:
                continue
            d = m.groupdict()
            group = d.get("group") or GROUP_OF.get(d.get("var", ""), "")
            if not group:
                continue
            key = f"{cycle_key(d['cycle'])}|{group}"
            ts = STAMP.match(line)
            if ts:
                last[key] = f"{ts.group('ts')}T{ts.group('tm')}Z"
            seen_this_pass.add(key)
        for key in seen_this_pass:
            counts[key] += 1

    return dict(counts), last, logs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written and stop")
    ap.add_argument("--threshold", type=int, default=3,
                    help="failures at which a cycle is parked (default: 3)")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--i-know-the-logs-are-clean", action="store_true",
                    help="confirm the pass logs post-date the descriptor-leak fix")
    args = ap.parse_args()

    if not args.i_know_the_logs_are_clean:
        raise SystemExit(chr(10).join([
            "Refusing to seed.",
            "",
            "Pass logs written before 2026-09-23 13:45 record 'Dataset not",
            "available' for cycles that were fine. A file-descriptor leak",
            "(OSError 24, Too many open files) made every download write a",
            "0-byte file, which eccodes reported as No valid message found.",
            "A 10-cycle probe found 9 of 10 parked cycles present on the",
            "mirrors. Seeding from those logs re-poisons the ledger and parks",
            "recoverable cycles for 21 days.",
            "",
            "Seed only from logs written after the fix, and pass",
            "--i-know-the-logs-are-clean to confirm.",
        ]))

    counts, last, logs = scan(Path(args.log_dir))
    if not logs:
        raise SystemExit("no gfs_pass_*.log files in %s" % args.log_dir)
    if not counts:
        print("scanned %d logs; no failures recorded -- nothing to seed" % len(logs))
        return 0

    parked = {k: n for k, n in counts.items() if n >= args.threshold}
    by_group: dict[str, int] = defaultdict(int)
    for k in parked:
        by_group[k.split("|")[1]] += 1

    print("scanned %d log files" % len(logs))
    print("  keys with at least one failure : %d" % len(counts))
    print("  keys at or over the threshold  : %d  (%s)"
          % (len(parked), ", ".join("%s %d" % (g, n) for g, n in sorted(by_group.items()))))
    hist: dict[int, int] = defaultdict(int)
    for n in counts.values():
        hist[n] += 1
    print("  failures per key: "
          + ", ".join("%dx:%d" % (n, c) for n, c in sorted(hist.items())))
    if parked:
        sample = sorted(parked)[:4]
        print("  e.g. " + ", ".join(sample))
    print("  requests avoided per pass, once parked: ~%d" % (len(parked) * 128))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    path = Path(args.ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf8") if path.exists() else ""
    with path.open("a", encoding="utf8") as fh:
        for key, n in sorted(counts.items()):
            fh.write(json.dumps({"k": key, "r": "absent", "c": n,
                                 "t": last.get(key, "1970-01-01T00:00:00Z")},
                                separators=(",", ":")) + "\n")
    print("\nwrote %d records to %s%s"
          % (len(counts), path, " (appended)" if existing else ""))
    print("the next pass will skip the %d parked keys" % len(parked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
