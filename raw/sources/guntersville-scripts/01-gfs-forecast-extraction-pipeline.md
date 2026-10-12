## GFS forecast extraction pipeline

### 01_build_gfs.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/01_build_gfs.py`

```python
"""Consolidate the GFS cycle archive and sanity-check it against observations."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg, gfs
from guntersville import data as gdata

pd.set_option("display.width", 200)

t0 = time.time()
out = gfs.build()
wide = pd.read_parquet(out)
print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
print(f"rows={len(wide):,}  cycles={wide.analysis_time.nunique():,}")
print(f"analysis range: {wide.analysis_time.min()}  ->  {wide.analysis_time.max()}")
print(f"valid range   : {wide.valid_time.min()}  ->  {wide.valid_time.max()}")
print(f"\nmissing per column:\n{wide[['TA','TD','RW']].isna().sum()}")
print(f"\nvalue ranges:\n{wide[['TA','TD','RW']].describe().T[['min','mean','max']]}")

print("\n" + "="*80); print("Lead-grid regularity"); print("="*80)
cov = gfs.cycle_coverage(wide)
print(cov.groupby("steps").agg(cycles=("analysis_time","size"),
                               first=("analysis_time","min"),
                               last=("analysis_time","max")).to_string())
print("\nlead-count distribution:")
print(cov.n_leads.value_counts().sort_index().to_string())

print("\n" + "="*80)
print("Forecast-vs-observed check at lead 0-5h against the BFN station")
print("="*80)
met = gdata.load_met(cfg.MET_CSV)
val_met = gdata.load_met(cfg.VAL_MET_CSV)
obs = pd.concat([met, val_met], ignore_index=True).drop_duplicates("date").sort_values("date")

analysis = gfs.leadtime_slice(wide, 0, 5).rename(columns={"valid_time": "date"})
cmp = analysis.merge(obs[["date","TA","TD","RW"]], on="date", suffixes=("_gfs","_obs"))
print(f"matched hours: {len(cmp):,}")
for v in ["TA","TD","RW"]:
    g, o = cmp[f"{v}_gfs"], cmp[f"{v}_obs"]
    ok = g.notna() & o.notna()
    if ok.sum() < 10:
        print(f"  {v}: too few matches ({ok.sum()})"); continue
    bias = (g[ok]-o[ok]).mean(); rmse = np.sqrt(((g[ok]-o[ok])**2).mean())
    r = np.corrcoef(g[ok], o[ok])[0,1]
    print(f"  {v}: n={ok.sum():6d}  obs_mean={o[ok].mean():8.2f}  gfs_mean={g[ok].mean():8.2f}  "
          f"bias={bias:+8.2f}  rmse={rmse:7.2f}  r={r:.3f}")

print("\nSeasonal dewpoint check (monthly means, degC):")
cmp["month"] = cmp["date"].dt.month
print(cmp.groupby("month")[["TA_gfs","TA_obs","TD_gfs","TD_obs"]].mean()
        .round(2).to_string())
```

### run_gfs_pass.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_gfs_pass.ps1`

```powershell
# One GFS extraction pass.
#
# Designed to be run repeatedly rather than once. Each pass uses
# --on-exist skip, so it writes only what is still missing; cycles the mirror
# refused last time are retried on the next pass, and the idle gap between
# passes is itself the backoff. Combined with the >=95% completeness guard,
# a cycle is either complete or absent -- never silently partial.
#
# Concurrency is deliberately low, and was lowered again on 2026-09-23.
#
# The 2026-09-17 run used up to 500 concurrent connections (10 workers x
# Herbie's default 50 threads) and was throttled to a 100% failure rate. The
# 3 x 6 = 18 that replaced it looked safe in a 12-lead test but not in
# production: with 128 leads per group sustained across three processes, 5,639
# of 5,649 cached subsets came back 0 bytes while single-request probes of the
# same cycles returned 500 KB of valid GRIB. Partial refusal, not absence.
#
# 2 workers x 4 threads = 8. Slower per cycle, but a cycle that completes beats
# three that fail -- and every failure used to cost a 21-day ledger entry.

$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
$Lock    = Join-Path $LogDir "gfs_pass.lock"

# A pass that has written nothing for this long is treated as dead, however
# alive its PID looks. Comfortably longer than the slowest observed cycle
# (~4 min) so a merely slow pass is never killed.
$StallMinutes = 30

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Don't stack passes on top of each other if one overruns its interval.
#
# The lock records the PID, and a lock whose process is gone is cleared
# immediately. An age-based lock is not enough: on 2026-09-18 a pass was killed
# mid-fetch, left an age-0 lock behind, and every scheduled run for the next
# 8.6 hours skipped because the lock had not yet aged past the threshold. A
# crashed pass must not be able to block its successors.
if (Test-Path $Lock) {
    $holder = (Get-Content $Lock -ErrorAction SilentlyContinue | Select-Object -First 1)
    $alive  = $false
    if ($holder -match '^\d+$') {
        $alive = [bool](Get-Process -Id ([int]$holder) -ErrorAction SilentlyContinue)
    }
    if ($alive) {
        # A live PID is not proof of progress. On 2026-09-19 a pass entered
        # modern standby at 02:22 and spent the next 3.5 hours alive, burning
        # ~11% CPU, writing nothing -- while this lock held off every scheduled
        # successor. Liveness must therefore be judged on OUTPUT, not existence.
        $newest = Get-ChildItem (Join-Path $LogDir "gfs_pass_*.log") -ErrorAction SilentlyContinue |
                  Sort-Object LastWriteTime -Descending | Select-Object -First 1
        $idleMin = if ($newest) {
            [int]((Get-Date) - $newest.LastWriteTime).TotalMinutes
        } else { 0 }

        if ($idleMin -lt $StallMinutes) {
            Write-Output ("[{0}] pass already running (PID {1}, log {2} min old); skipping" -f (Get-Date -Format s), $holder, $idleMin)
            exit 0
        }

        $msg = "[{0}] STALLED: PID {1} alive but no log output for {2} min (>= {3}); killing tree and taking over" -f `
               (Get-Date -Format s), $holder, $idleMin, $StallMinutes
        Write-Output $msg
        Add-Content -Path (Join-Path $LogDir "gfs_passes.log") -Value $msg
        # /T so the worker processes go with the parent; multiprocessing
        # children outlive a bare Stop-Process on the parent and would keep
        # competing for the same mirror connections.
        & cmd.exe /c "taskkill /T /F /PID $holder > nul 2>&1"
        Start-Sleep -Seconds 5
    }
    Write-Output ("[{0}] clearing lock from dead PID {1}" -f (Get-Date -Format s), $holder)
    Remove-Item $Lock -Force -ErrorAction SilentlyContinue
}

Set-Content -Path $Lock -Value $PID -Encoding utf8

# Keep the machine awake for the duration of this pass.
#
# Windows idle-sleep is driven by user-input idle and power requests, NOT by CPU
# load: a pass can be mid-fetch and the machine will still sleep on its timer
# (here 240 min on AC, 3 min on battery). ES_SYSTEM_REQUIRED asserts a request
# that holds sleep off; it is scoped to this process, so it lapses the moment
# the pass ends and the machine's normal power behaviour resumes. Nothing about
# the user's power scheme is changed.
$AwakeSig = @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
try {
    $Awake = @(Add-Type -MemberDefinition $AwakeSig -Name PowerReq -Namespace Win32 -PassThru)[0]
    # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
    [void]$Awake::SetThreadExecutionState([uint32]"0x80000001")
} catch {
    Write-Output ("[{0}] could not assert keep-awake: {1}" -f (Get-Date -Format s), $_.Exception.Message)
}

$stamp   = Get-Date -Format "yyyyMMdd_HHmm"
$log     = Join-Path $LogDir "gfs_pass_$stamp.log"
$summary = Join-Path $LogDir "gfs_passes.log"

try {
    Set-Location $Project
    Add-Content -Path $summary -Value ("[{0}] pass starting -> {1}" -f (Get-Date -Format s), (Split-Path $log -Leaf))

    # Redirect through cmd rather than PowerShell. In 5.1, redirecting a native
    # command's stderr inside PowerShell wraps every line in a NativeCommandError,
    # which with $ErrorActionPreference='Stop' aborts the script on the first log
    # line the extractor writes -- the pass then exits instantly with an empty log.
    $args = @(
        "--model gfs",
        "--max-lead 384",
        "--lead-step 3",
        "--threads 4",
        "--max-workers 2",
        "--min-completeness 0.95",
        # Park on the FIRST failure, but re-check after 3 days rather than 21.
        #
        # The default threshold of 3 assumes failures may be transient. With the
        # descriptor leak fixed they are not: a cycle that fails now is one the
        # mirrors genuinely lack (early 2021 is largely RDA-only). Waiting for
        # three failures costs three full passes at ~10 h each before the skip
        # takes effect, and those passes spend nearly all their time on exactly
        # the cycles being counted.
        #
        # The short cooldown is what makes this safe: if a network blip does
        # park a good cycle, it is retried in 3 days instead of 21.
        "--absent-threshold 1",
        "--absent-cooldown-days 3",
        "--start `"2021-01-01`"",
        "--end `"2024-12-31 18:00`"",
        "--base-dir `"$Project\data\weather`"",
        "--parallel",
        "--days-per-chunk 7",
        "--on-exist skip"
    ) -join " "

    $cmd = "`"$Python`" RetrieveGFSForecastData.py $args > `"$log`" 2>&1"
    & cmd.exe /c $cmd
    $code = $LASTEXITCODE

    $wrote      = @(Select-String -Path $log -Pattern "Wrote "        -SimpleMatch -ErrorAction SilentlyContinue).Count
    $incomplete = @(Select-String -Path $log -Pattern "INCOMPLETE"    -SimpleMatch -ErrorAction SilentlyContinue).Count
    $missing    = @(Select-String -Path $log -Pattern "not available" -SimpleMatch -ErrorAction SilentlyContinue).Count
    $files      = @(Get-ChildItem (Join-Path $Project "data\weather\gfs") -Recurse -Filter "*.parquet" -ErrorAction SilentlyContinue).Count

    $line = "[{0}] pass done (exit {1}): {2} written, {3} incomplete (retry next pass), {4} unavailable | store now {5}/17532 files" -f `
            (Get-Date -Format s), $code, $wrote, $incomplete, $missing, $files
    Add-Content -Path $summary -Value $line
    Write-Output $line
}
finally {
    Remove-Item $Lock -Force -ErrorAction SilentlyContinue
    # Release the keep-awake assertion: ES_CONTINUOUS alone.
    try { [void]$Awake::SetThreadExecutionState([uint32]"0x80000000") } catch {}
}
```

### supervise_gfs.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/supervise_gfs.ps1`

```powershell
# Detached supervisor for the GFS extraction.
#
# Why this exists rather than a scheduled task: the S4U task registered on
# 2026-09-18 never ran. `schtasks /Run` reports "SUCCESS: Attempted", the state
# never leaves Ready, and LastTaskResult stays 267011 (SCHED_S_TASK_HAS_NOT_RUN)
# -- the scheduler is declining to mint a logon token for the domain account and
# saying nothing about it. Every byte collected so far came from a wrapper run
# by hand, not from the task.
#
# This loop needs no elevation, no stored password and no S4U. It survives
# locking the workstation (which was the actual requirement); it does not
# survive sign-out or reboot, so it is relaunched by hand after either.
#
# The keep-awake assertion is held for the WHOLE supervisor lifetime, not per
# pass. Held per pass, the gaps between passes are enough for modern standby to
# take the machine -- which is what throttled the 2026-09-19 run to ~11% CPU
# and zero output for three and a half hours.

$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Pass    = Join-Path $Project "scripts\run_gfs_pass.ps1"
$LogDir  = Join-Path $Project "logs"
$Summary = Join-Path $LogDir "gfs_passes.log"
$GapMin  = 5

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Singleton guard. This script is launched from the Startup folder at every
# logon, so a second copy can easily start while one is already looping. The
# pass-level lock would stop the duplicate doing real work, but it would still
# spin a pass every 5 minutes forever.
$SupLock = Join-Path $LogDir "gfs_supervisor.lock"
if (Test-Path $SupLock) {
    $prev = (Get-Content $SupLock -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($prev -match '^\d+$' -and (Get-Process -Id ([int]$prev) -ErrorAction SilentlyContinue)) {
        Add-Content -Path $Summary -Value ("[{0}] supervisor already running (PID {1}); this one exiting" -f (Get-Date -Format s), $prev)
        exit 0
    }
}
Set-Content -Path $SupLock -Value $PID -Encoding utf8

# Hold off sleep for the supervisor's lifetime.
#
# SetThreadExecutionState -- what this used to call -- does NOT prevent Modern
# Standby, and this machine only offers "Standby (S0 Low Power Idle)":
# powercfg /a lists S1, S2 and S3 as unavailable. The assertion was therefore
# decorative, and on 2026-09-27 the machine entered standby at 16:45 and stayed
# there until 06:53, suspending the extraction for 14 hours and costing roughly
# 200 cycles. The log jumps straight from one timestamp to the other; the
# process was suspended, not hung, which is why the watchdog never fired.
#
# The Power Request API is the supported mechanism on Modern Standby. The
# request is owned by this process and released when it exits, so the machine's
# own power policy is untouched.
$PowerSig = @'
[StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
public struct REASON_CONTEXT {
    public uint Version;
    public uint Flags;
    [MarshalAs(UnmanagedType.LPWStr)] public string SimpleReasonString;
}
[DllImport("kernel32.dll", SetLastError = true)]
public static extern IntPtr PowerCreateRequest(ref REASON_CONTEXT Context);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool PowerSetRequest(IntPtr PowerRequest, int RequestType);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool PowerClearRequest(IntPtr PowerRequest, int RequestType);
'@

$PowerRequest = [IntPtr]::Zero
try {
    # No -UsingNamespace: Add-Type already emits "using
    # System.Runtime.InteropServices;" and the duplicate is a warning, which it
    # treats as an error ("The using directive ... appeared previously").
    $Pw = @(Add-Type -MemberDefinition $PowerSig -Name PowerReq -Namespace Win32 -PassThru)[0]
    $ctx = New-Object Win32.PowerReq+REASON_CONTEXT
    $ctx.Version = 0                       # POWER_REQUEST_CONTEXT_VERSION
    $ctx.Flags = 0x1                       # ..._CONTEXT_SIMPLE_STRING
    $ctx.SimpleReasonString = "Guntersville GFS extraction"
    $PowerRequest = $Pw::PowerCreateRequest([ref]$ctx)
    if ($PowerRequest -ne [IntPtr]::Zero -and $PowerRequest -ne -1) {
        # 0 = PowerRequestDisplayRequired, 1 = PowerRequestSystemRequired.
        # System only: the screen should still blank and lock normally.
        $ok = $Pw::PowerSetRequest($PowerRequest, 1)
        Add-Content -Path $Summary -Value ("[{0}] supervisor up (PID {1}); power request {2}" -f `
            (Get-Date -Format s), $PID, $(if ($ok) { "GRANTED" } else { "REFUSED" }))
    } else {
        Add-Content -Path $Summary -Value ("[{0}] supervisor up (PID {1}); PowerCreateRequest failed" -f (Get-Date -Format s), $PID)
    }
} catch {
    Add-Content -Path $Summary -Value ("[{0}] supervisor up (PID {1}); power request FAILED: {2}" -f (Get-Date -Format s), $PID, $_.Exception.Message)
}


try {
    while ($true) {
        try {
            & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $Pass
        } catch {
            Add-Content -Path $Summary -Value ("[{0}] supervisor caught: {1}" -f (Get-Date -Format s), $_.Exception.Message)
        }
        Start-Sleep -Seconds ($GapMin * 60)
    }
}
finally {
    try { if ($PowerRequest -ne [IntPtr]::Zero) { [void]$Pw::PowerClearRequest($PowerRequest, 1) } } catch {}
    Remove-Item $SupLock -Force -ErrorAction SilentlyContinue
    Add-Content -Path $Summary -Value ("[{0}] supervisor exiting (PID {1})" -f (Get-Date -Format s), $PID)
}
```

### register_task_elevated.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/register_task_elevated.ps1`

```powershell
# Register the GFS extraction task with S4U logon. RUN FROM AN ELEVATED PROMPT.
#
# Why elevation is needed: S4U ("run whether or not the user is logged on",
# without storing a password) can only be registered by an administrator.
#
# Why it matters: a task registered with the default interactive logon runs
# attached to a console, and a console control event kills it --
# STATUS_CONTROL_C_EXIT / 0xC000013A. That is what has been killing these passes
# mid-fetch. S4U detaches the task from any console, so it survives.

$ErrorActionPreference = "Stop"

$Project  = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Script   = Join-Path $Project "scripts\run_gfs_pass.ps1"
$TaskName = "GuntersvilleGFSPull"

if (-not (Test-Path $Script)) { throw "Cannot find $Script" }

$isAdmin = ([Security.Principal.WindowsPrincipal] `
    [Security.Principal.WindowsIdentity]::GetCurrent()
  ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    throw "Not elevated. Open PowerShell as Administrator and run this again."
}

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $Script + '"') `
    -WorkingDirectory $Project

# First run in 2 minutes, then every 3 hours indefinitely. Each pass writes only
# what is missing, so repetition is how the archive fills in.
$trigger = New-ScheduledTaskTrigger `
    -Once -At (Get-Date).AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Hours 3)

$principal = New-ScheduledTaskPrincipal `
    -UserId ("{0}\{1}" -f $env:USERDOMAIN, $env:USERNAME) `
    -LogonType S4U `
    -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -WakeToRun `
    -ExecutionTimeLimit (New-TimeSpan -Hours 12) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 20)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "Guntersville: resumable GFS 0.25 deg point extraction for BFN. Each pass writes only what is missing." `
    -Force | Out-Null

$t    = Get-ScheduledTask -TaskName $TaskName
$info = Get-ScheduledTaskInfo -TaskName $TaskName

Write-Host ""
Write-Host "Registered." -ForegroundColor Green
Write-Host ("  logon type : {0}   (S4U = detached from any console)" -f $t.Principal.LogonType)
Write-Host ("  user       : {0}" -f $t.Principal.UserId)
Write-Host ("  state      : {0}" -f $t.State)
Write-Host ("  first run  : {0}" -f $info.NextRunTime)
Write-Host ""
Write-Host "Starting a pass now..."
Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 20
Write-Host ("  state after start: {0}" -f (Get-ScheduledTask -TaskName $TaskName).State)
Write-Host ""
Write-Host "Progress:  Get-Content '$Project\logs\gfs_passes.log' -Tail 10"
```

### extraction_status.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/extraction_status.py`

```python
"""Progress report for the running GFS/GDAS extractions."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guntersville import config as cfg

# 4 cycles/day from 2021-01-01 to 2024-12-31, times 3 variables.
EXPECTED_CYCLES = 5844
EXPECTED_FILES = EXPECTED_CYCLES * 3

print(f"{'model':6s} {'files':>8s} {'of':>8s} {'pct':>7s}   {'newest cycle':>16s}")
print("-" * 58)
for model in ("gdas", "gfs"):
    root = cfg.WEATHER_DIR / model
    if not root.exists():
        print(f"{model:6s} {'not started':>8s}")
        continue
    files = list(root.rglob("*.parquet"))
    newest = max((p.stat().st_mtime for p in files), default=0)
    # cycle dir name is the parent of data.parquet
    cycles = sorted({p.parent.name for p in files})
    pct = 100 * len(files) / EXPECTED_FILES
    age = f"{(time.time()-newest)/60:.0f} min ago" if newest else "-"
    print(f"{model:6s} {len(files):8d} {EXPECTED_FILES:8d} {pct:6.1f}%   "
          f"{(cycles[-1] if cycles else '-'):>16s}  (last write {age})")

for name in ("logs_gdas_extract.log", "logs_gfs_extract.log"):
    p = cfg.PROJECT_ROOT / name
    if p.exists():
        wrote = sum(1 for line in p.open(encoding="utf8", errors="replace") if "Wrote" in line)
        fails = sum(1 for line in p.open(encoding="utf8", errors="replace")
                    if "not available" in line or "Traceback" in line)
        print(f"\n{name}: {wrote} writes, {fails} unavailable/errors, "
              f"{p.stat().st_size/1e6:.1f} MB")
```

### seed_absent_ledger.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/seed_absent_ledger.py`

```python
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

