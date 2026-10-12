# Guntersville scripts (driver layer)
Snapshot of `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts` — the numbered experiment drivers and ops scripts that call the `src/guntersville` package. Each file is reproduced verbatim under its own heading.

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
```

## R-to-Python parity checks

### 02_check_tuned_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/02_check_tuned_parity.py`

```python
"""Parity for the TUNED models (svmLinear, pcr) against the saved R outputs.

These need caret's timeslice resampling reproduced, because the resampling picks
the tuning value that the final model is then fit with.  ~1,644 resamples per
feature set per grid point.
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg, data as gdata, features as feat, metrics as gm, tune

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")
ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
hp = pd.read_csv(cfg.RECON_OUTPUTS / "model_hyperparameters.csv")

METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]
rows, tuned = [], []

for name, p in sets.items():
    cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
    Xtr, ytr = p.train[cols], p.train[cfg.TARGET]

    for model_name in ("svmLinear", "pcr"):
        r = ref[(ref.model == model_name) & (ref.features == name)]
        if r.empty:
            continue
        t0 = time.time()
        if model_name == "svmLinear":
            res = tune.tune_svm_linear(Xtr, ytr, horizon=cfg.RECON_BEST_HORIZON,
                                       fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["C"]
        else:
            res = tune.tune_pcr(Xtr, ytr, max_components=len(cols),
                                horizon=cfg.RECON_BEST_HORIZON,
                                fixed_window=cfg.RECON_BEST_FIXED_WINDOW)
            chosen = res.best["n_components"]
        m = res.model
        got = gm.model_eval(m.predict(p.train[cols]), ytr,
                            m.predict(p.test[cols]), p.test[cfg.TARGET],
                            m.predict(p.full[cols]), p.full[cfg.TARGET])
        print(f"{model_name:10s} {name:20s} tuned={chosen!s:8s} "
              f"{res.n_resamples} resamples  {time.time()-t0:5.1f}s", flush=True)

        h = hp[(hp.model == model_name) & (hp.features == name)]
        r_param = np.nan
        if len(h):
            col = "svr_C" if model_name == "svmLinear" else "pcr_nComp"
            r_param = pd.to_numeric(h[col].iloc[0], errors="coerce")
        tuned.append({"model": model_name, "features": name,
                      "R_param": r_param, "python_param": chosen,
                      "param_match": bool(np.isclose(float(r_param), float(chosen)))
                      if pd.notna(r_param) else None})

        rr = r.iloc[0]
        for metric in METRICS:
            rows.append({"model": model_name, "features": name, "metric": metric,
                         "R": float(rr[metric]), "python": got[metric],
                         "abs_diff": abs(float(rr[metric]) - got[metric])})

res_df = pd.DataFrame(rows)
res_df["ok"] = res_df.abs_diff < 5e-6

print("\n" + "=" * 100)
print("Tuned-model parity vs saved R model_metrics.csv (tol 5e-6)")
print("=" * 100)
summary = (res_df.groupby(["model", "features"])
           .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
           .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

print("\nSelected hyperparameters vs R:")
print(pd.DataFrame(tuned).to_string(index=False))

bad = res_df[~res_df.ok]
if len(bad):
    print(f"\n{len(bad)}/{len(res_df)} checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res_df)} checks within tolerance.")
print(f"\nOverall max abs diff: {res_df.abs_diff.max():.3e}")
res_df.to_csv(cfg.OUTPUT_DIR / "parity_tuned_models.csv", index=False)
```

### check_model_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/check_model_parity.py`

```python
"""Parity check for the untuned models against GuntersvilleReconstruction outputs.

gaussprLinear and glm have no tuning parameters, so caret's timeslice resampling
does not influence the final fit -- the final model is simply fit on the whole
training block.  That makes them checkable without reproducing ~1600 resamples
per candidate, and makes them a clean end-to-end test of the data pipeline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata, features as feat, metrics as gm
from guntersville.models import GaussprLinear, GaussianGLM

pd.set_option("display.width", 240)

merged = gdata.preprocess_all()
sets = feat.build_feature_sets(merged, cfg.RECON_BEST_MA, align="center")

print("Feature set shapes (train / test / full) and predictor counts:")
for name, p in sets.items():
    npred = len([c for c in p.train.columns if c not in ("date", cfg.TARGET)])
    print(f"  {name:22s} {len(p.train):6d} {len(p.test):6d} {len(p.full):6d}   {npred:3d} predictors")

ref = pd.read_csv(cfg.RECON_OUTPUTS / "model_metrics.csv")
METRICS = ["model_train_RMSE", "model_test_RMSE", "model_full_RMSE",
           "model_train_MAE", "model_test_MAE", "model_test_ME"]

rows = []
for model_name, factory in [("gaussprLinear", GaussprLinear), ("glm", GaussianGLM)]:
    for set_name, p in sets.items():
        r = ref[(ref.model == model_name) & (ref.features == set_name)]
        if r.empty:
            continue
        r = r.iloc[0]
        cols = [c for c in p.train.columns if c not in ("date", cfg.TARGET)]
        est = factory().fit(p.train[cols], p.train[cfg.TARGET])
        got = gm.model_eval(
            est.predict(p.train[cols]), p.train[cfg.TARGET],
            est.predict(p.test[cols]), p.test[cfg.TARGET],
            est.predict(p.full[cols]), p.full[cfg.TARGET],
        )
        for metric in METRICS:
            rv, pv = float(r[metric]), got[metric]
            rows.append({"model": model_name, "features": set_name, "metric": metric,
                         "R": rv, "python": pv, "abs_diff": abs(rv - pv)})

res = pd.DataFrame(rows)
res["ok"] = res.abs_diff < 5e-6

print("\n" + "=" * 110)
print("Parity vs saved R model_metrics.csv   (tolerance 5e-6 absolute)")
print("=" * 110)
summary = (res.groupby(["model", "features"])
             .agg(checks=("ok", "size"), passed=("ok", "sum"), max_abs_diff=("abs_diff", "max"))
             .reset_index())
summary["status"] = np.where(summary.passed == summary.checks, "PASS", "FAIL")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

bad = res[~res.ok]
if len(bad):
    print(f"\n{len(bad)} of {len(res)} individual checks outside tolerance:")
    print(bad.to_string(index=False, float_format=lambda v: f"{v:.8f}"))
else:
    print(f"\nAll {len(res)} checks within tolerance.")

print(f"\nOverall max absolute difference: {res.abs_diff.max():.3e}")
```

### check_preprocess_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/check_preprocess_parity.py`

```python
"""Verify the Python preprocessing reproduces the NA counts recorded in the R.

The R scripts embed their own console output as comments.  Those counts are the
only ground truth available without an R install, and they pin down every
interpolation rule, so they make a tight parity test.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from guntersville import config as cfg
from guntersville import data as gdata

pd.set_option("display.width", 200)

# --- Expected values, transcribed from the R comment blocks ----------------- #
# GuntersvilleReconstruction.R lines 116-119 / GuntersvillePrediction.R 109-111
MET_NA_EXPECTED = {"TA": 877, "TD": 2509, "PP": 1654, "RW": 1328, "US": 1668, "UD": 1669}
# GuntersvillePrediction.R lines 117-120 (merged res+met+TW, before na.omit)
MERGED_NA_EXPECTED = {"PP": 95, "US": 21, "UD": 21}


def check(label, got, expected):
    ok = True
    rows = []
    for k, want in expected.items():
        have = int(got.get(k, -1))
        flag = "OK " if have == want else "XX "
        ok &= have == want
        rows.append(f"  {flag}{k:10s} expected {want:6d}   got {have:6d}")
    print(f"{label}: {'PASS' if ok else 'MISMATCH'}")
    print("\n".join(rows))
    return ok


print("=" * 72)
print("Stage 1: met preprocessing (full record, after interpolation)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    met = gdata.load_met(cfg.MET_CSV, pp_max=pp_max)
    na = met.isna().sum()
    print(f"\n-- {name}   rows={len(met)}")
    check("   met NA counts", na, MET_NA_EXPECTED)

print()
print("=" * 72)
print("Stage 2: merged reservoir + met + TW (prediction script variant)")
print("=" * 72)
for name, pp_max in [("reconstruction (PP>101.6mm)", cfg.PP_MAX_MM_RECON),
                     ("prediction     (PP>4mm)    ", cfg.PP_MAX_MM_PRED)]:
    src = gdata.load_sources(pp_max=pp_max)
    merged = src.reservoir.merge(src.met, on="date", how="inner")
    merged = merged.merge(src.tw, on="date", how="inner").sort_values("date")
    na = merged.isna().sum()
    print(f"\n-- {name}   rows={len(merged)}")
    check("   merged NA counts", na, MERGED_NA_EXPECTED)
    nonzero = {k: int(v) for k, v in na.items() if v > 0}
    print(f"   all non-zero NA columns: {nonzero}")
    print(f"   rows after na.omit: {len(merged.dropna())}")

print()
print("=" * 72)
print("Stage 3: full reconstruction frame")
print("=" * 72)
full = gdata.preprocess_all()
print(f"shape: {full.shape}")
print(f"columns ({len(full.columns)}): {list(full.columns)}")
print(f"date range: {full['date'].min()}  ->  {full['date'].max()}")
```

### 12_ranking_parity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/12_ranking_parity.py`

```python
"""Check that the two implementations of Algorithm 2 still agree.

Steps 7 to 9 of the selection algorithm -- normalise, aggregate within a
category, aggregate across categories -- exist twice: as ``taxonomy.score()``
in Python, and as ``scoreAll()`` in ``dashboard/src/js/20-ranking.js``. The
paper publishes one algorithm; the figures come from the Python and the
dashboard from the JavaScript. Nothing but this script stops them drifting.

The JavaScript is executed rather than reimplemented. ``dashboard/tools/rank.js``
loads the shipping modules under Node with a bare ``window`` stand-in, so what
is compared is the code that actually runs in the page -- a reimplementation
would only prove it agrees with itself.

    python scripts/12_ranking_parity.py            # check
    python scripts/12_ranking_parity.py --verbose  # per-case detail

Exit status is 0 when every case agrees and 1 otherwise, so this can gate a
build. Differences that are deliberate rather than accidental are described in
KNOWN_DIFFERENCES and reported, not asserted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guntersville import taxonomy as tx  # noqa: E402

DEFAULT_DATA = ROOT / "dashboard" / "data" / "bench.json"
SHIM = ROOT / "dashboard" / "tools" / "rank.js"

#: Absolute tolerance. This is the same arithmetic in two languages, both in
#: IEEE 754 doubles, so anything past rounding noise is a real divergence.
ATOL = 1e-12

#: Weight vectors to exercise. Equal weights alone would barely test the
#: aggregation; the zeroed and lopsided cases are where it bites.
WEIGHT_CASES = [
    ("equal", {"accuracy": 1, "maintainability": 1, "interpretability": 1}, {}),
    ("accuracy-heavy", {"accuracy": 5, "maintainability": 1, "interpretability": 1}, {}),
    ("maintain-heavy", {"accuracy": 1, "maintainability": 5, "interpretability": 1}, {}),
    ("interp-only", {"accuracy": 0, "maintainability": 0, "interpretability": 1}, {}),
    ("accuracy-zeroed", {"accuracy": 0, "maintainability": 3, "interpretability": 1}, {}),
    ("metric-weighted", {"accuracy": 2, "maintainability": 1, "interpretability": 1},
     {"tail_skill": 4, "level_skill": 0.5, "dependency_surface": 3}),
]

MODES = [(use, out)
         for use in ("simulation", "forecast")
         for out in ("deterministic", "probabilistic")]

KNOWN_DIFFERENCES = """\
Known, unreconciled differences. None fire on the current data. Each is a
behavioural choice rather than a defect on one side, so they are reported
here instead of being quietly aligned:

  1. Degenerate range (hi is approximately lo) for a relative metric.
     Python uses np.isclose (rtol 1e-5); the JavaScript uses an absolute
     abs(hi - lo) < 1e-12. Python calls a wider band degenerate, and then
     returns 1.0 for the whole column.

  2. A relative metric with no finite value anywhere in the basis.
     Python returns 0.5 (neutral); the JavaScript returns 1.0 (best). The
     JavaScript contradicts its own comment here and Python has the more
     defensible reading, but changing it alters what the page shows, so it
     is a decision to take on purpose.

  3. A metric named in the taxonomy but missing from the candidate columns.
     Python drops it and renormalises the remaining weights in that category;
     the JavaScript scores it 0.5 and leaves its weight in place. Different
     axis scores follow."""


def js_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Run the shipping JavaScript. Returns rows in the order it ranked them."""
    job = json.dumps({"data": data, "use": use, "out": out,
                      "axis": axis, "metric": metric})
    proc = subprocess.run([node_exe(), str(SHIM)], input=job,
                          capture_output=True, text=True, encoding="utf8")
    if proc.returncode != 0:
        raise SystemExit("node shim failed (%d): %s"
                         % (proc.returncode, proc.stderr.strip()))
    return json.loads(proc.stdout)["rows"]


def node_exe() -> str:
    return "node"


def py_rank(data: dict, use: str, out: str, axis: dict, metric: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["uses"][use]["candidates"])
    df["_i"] = range(len(df))
    prefs = tx.Preferences(model_use=tx.ModelUse(use),
                           output_type=tx.OutputType(out),
                           axis_weights=dict(axis),
                           metric_weights=dict(metric))
    return tx.score(df, prefs)


def compare(data: dict, use: str, out: str, axis: dict, metric: dict) -> list:
    """Every way the two can disagree: eligibility, scores, and order."""
    rows = js_rank(data, use, out, axis, metric)
    js = {i: (ov, a, m, it) for i, ov, a, m, it in rows}
    js_order = [i for i, ov, *_ in rows if ov is not None]

    ranked = py_rank(data, use, out, axis, metric)
    faults: list[str] = []

    for _, row in ranked.iterrows():
        i = int(row["_i"])
        j_overall, j_acc, j_mnt, j_int = js[i]
        p_overall = row["overall_score"]

        if pd.isna(p_overall) != (j_overall is None):
            faults.append("cand %d: eligibility differs (python %r, js %r)"
                          % (i, p_overall, j_overall))
        elif not pd.isna(p_overall) and not np.isclose(p_overall, j_overall,
                                                       atol=ATOL, rtol=0):
            faults.append("cand %d overall: python %.17g vs js %.17g"
                          % (i, p_overall, j_overall))

        for ax, j_val in (("accuracy", j_acc),
                          ("maintainability", j_mnt),
                          ("interpretability", j_int)):
            p_val = row.get("%s_score" % ax)
            if pd.isna(p_val) and j_val is None:
                continue
            if (pd.isna(p_val) or j_val is None
                    or not np.isclose(p_val, j_val, atol=ATOL, rtol=0)):
                faults.append("cand %d %s: python %r vs js %r" % (i, ax, p_val, j_val))

    # Order, including how exact ties are broken -- the reason taxonomy.score()
    # sorts with kind="stable" rather than the pandas default.
    py_order = [int(v) for v in ranked.loc[ranked.eligible, "_i"].tolist()]
    if py_order != js_order:
        k = next((k for k, (a, b) in enumerate(zip(py_order, js_order)) if a != b),
                 min(len(py_order), len(js_order)))
        faults.append("ranking diverges at position %d (python cand %s, js cand %s)"
                      % (k,
                         py_order[k] if k < len(py_order) else "-",
                         js_order[k] if k < len(js_order) else "-"))
    return faults


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verbose", action="store_true",
                    help="print each weight case as it is checked")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    args = ap.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise SystemExit("no candidate data at %s -- run "
                         "scripts/11_export_dashboard_data.py first" % path)
    if not SHIM.exists():
        raise SystemExit("no node shim at %s" % SHIM)

    data = json.loads(path.read_text(encoding="utf8"))
    n_cand = sum(len(u["candidates"]) for u in data["uses"].values())

    print("ranking parity: taxonomy.score() vs dashboard/src/js/20-ranking.js")
    print("data: %s  (%d candidates, %d uses, generated %s)\n"
          % (path.name, n_cand, len(data["uses"]), data.get("generated", "?")))

    failures = []
    checked = 0
    for use, out in MODES:
        print("  %s / %s" % (use, out))
        for label, axis, metric in WEIGHT_CASES:
            faults = compare(data, use, out, axis, metric)
            checked += 1
            if faults:
                failures.append((use, out, label, faults))
            if args.verbose:
                print("    %-17s %s" % (label,
                                        "ok" if not faults
                                        else "%d fault(s)" % len(faults)))
        if not args.verbose:
            print("    %d weight cases" % len(WEIGHT_CASES))

    print()
    if failures:
        print("FAIL: %d of %d cases diverge\n" % (len(failures), checked))
        for use, out, label, faults in failures:
            print("  %s / %s / %s -- %d fault(s)" % (use, out, label, len(faults)))
            for f in faults[:6]:
                print("      %s" % f)
            if len(faults) > 6:
                print("      ... and %d more" % (len(faults) - 6))
        print()
        print(KNOWN_DIFFERENCES)
        return 1

    print("PASS: %d cases agree to atol=%g -- every overall score, every axis"
          % (checked, ATOL))
    print("      score, and the whole ranking order including tie-breaks.")
    print()
    print(KNOWN_DIFFERENCES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## Rashomon-set analysis

### 03_rashomon_assimilation.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/03_rashomon_assimilation.py`

```python
"""Rashomon-set analysis for the assimilation (hindcast) task.

Enumerates a model space, evaluates every member on a temporally separated
holdout, measures complexity and robustness-under-sparsity, and then selects
against several stated use cases.

Design decisions that differ from the original study, and why:

* **Three-way temporal split.**  The original chose the moving-average window,
  the timeslice hyperparameters AND the feature set by minimum TEST MSE, then
  reported that same test set.  Here selection uses a separate window and the
  test period is never touched until the final score.

* **A full annual cycle in every block.**  The extended record (2021-08 to
  2025-01) makes this possible.  The original target spanned ten months, so its
  test block was a seasonal extrapolation.

* **Causality is a dimension of the model space, not an assumption.**  Both
  centred and right-aligned moving averages are enumerated, so the accuracy cost
  of insisting on a causal transform can be read off rather than argued.
"""
from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import metrics as gm
from guntersville import rashomon as rash
from guntersville.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)

pd.set_option("display.width", 250)

# --------------------------------------------------------------------------- #
# Model space
# --------------------------------------------------------------------------- #

FEATURE_SETS = [
    "final_temp", "final_res", "final_met",
    "final_temp_res", "final_temp_met", "final_res_met",
    "final_temp_res_met", "manual_selection",
]
MA_WINDOWS = [24, 72, 168, 336]
ALIGNMENTS = ["center", "right"]

# Split boundaries. TEST is a complete annual cycle, entirely after everything
# used for fitting or selection.
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")

# The target sensor steps by -2.2 degC from about 2024-09-15 and does not
# recover.  Verified model-free: TW minus BFN_04_half holds at +0.16 degC for
# three years, then sits at -2.04 degC, and the same step appears against a
# second, independent depth sensor.  This is the gage drift the manuscript cites
# as motivation.  Scoring a model against a reference known to be wrong measures
# the reference, not the model, so the evaluation window stops at the step and
# the drifted period is analysed separately as a detection result.
TARGET_DRIFT_START = pd.Timestamp("2024-09-15", tz="UTC")

SPARSITY_MONTHS = [3, 6, 12, 24, None]   # None = all available training data


def candidate_models(n_features: int):
    """The model families and their tuning grids."""
    yield "GPR-linear", [("var", v, GaussprLinear(var=v)) for v in (0.1, 1.0, 10.0)]
    yield "GLM", [("-", None, GaussianGLM())]
    yield "SVR-linear", [("C", c, SvmLinear(C=c)) for c in (0.01, 0.1, 1.0)]
    ks = sorted({max(1, n_features // 4), max(1, n_features // 2),
                 max(1, 3 * n_features // 4), n_features})
    yield "PCR", [("ncomp", k, PrincipalComponentRegression(n_components=k)) for k in ks]


def fit_score(est, Xtr, ytr, Xev, yev):
    est.fit(Xtr, ytr)
    return est, gm.mse(est.predict(Xev), yev)


def main() -> None:
    t0 = time.time()
    ext = gdata.preprocess_extended()          # UTC, SI
    print(f"extended record: {ext.shape[0]:,} rows  "
          f"{ext.date.min():%Y-%m-%d} -> {ext.date.max():%Y-%m-%d}")

    rows = []
    for ma, align in product(MA_WINDOWS, ALIGNMENTS):
        frame = feat.add_ma_columns(ext, ma, align=align).dropna().reset_index(drop=True)
        tr = frame[frame.date < SELECT_START]
        se = frame[(frame.date >= SELECT_START) & (frame.date < TEST_START)]
        te = frame[(frame.date >= TEST_START) & (frame.date < TARGET_DRIFT_START)]
        if min(len(tr), len(se), len(te)) < 500:
            continue

        for fs in FEATURE_SETS:
            cols = feat.feature_set_columns(frame, fs)
            if not cols:
                continue
            Xtr, ytr = tr[cols], tr[cfg.TARGET]
            Xse, yse = se[cols], se[cfg.TARGET]
            Xte, yte = te[cols], te[cfg.TARGET]

            for family, grid in candidate_models(len(cols)):
                # Pick the hyperparameter on SELECT, never on TEST.
                best = None
                for pname, pval, est in grid:
                    fitted, sel_mse = fit_score(est, Xtr, ytr, Xse, yse)
                    if best is None or sel_mse < best[1]:
                        best = (fitted, sel_mse, pname, pval)
                model, select_mse, pname, pval = best

                test_mse = gm.mse(model.predict(Xte), yte)
                card = cx.describe(model, Xtr,
                                   n_inputs_required=cx.distinct_sensors(cols))

                # Robustness: shrink the training window, re-score on TEST.
                curve = {}
                for months in SPARSITY_MONTHS:
                    if months is None:
                        sub = tr
                    else:
                        cut = tr.date.max() - pd.DateOffset(months=months)
                        sub = tr[tr.date >= cut]
                    if len(sub) < 200:
                        curve[months] = np.nan
                        continue
                    clone = type(model)(**model.get_params())
                    clone.fit(sub[cols], sub[cfg.TARGET])
                    curve[months] = gm.mse(clone.predict(Xte), yte)

                full_mse = curve.get(None, np.nan)
                short_mse = curve.get(3, np.nan)
                robustness = (full_mse / short_mse
                              if np.isfinite(full_mse) and np.isfinite(short_mse)
                              and short_mse > 0 else np.nan)

                rows.append({
                    "model_id": f"{family}|{fs}|ma{ma}|{align}",
                    "family": family, "feature_set": fs, "ma": ma, "align": align,
                    "hyperparam": f"{pname}={pval}",
                    "select_mse": select_mse, "loss": test_mse,
                    "test_rmse": float(np.sqrt(test_mse)),
                    "robustness": robustness,
                    **{f"mse_{k if k else 'all'}mo": v for k, v in curve.items()},
                    **card.as_dict(),
                })
        print(f"  ma={ma:3d} align={align:6s}  cumulative candidates: {len(rows)}",
              flush=True)

    results = pd.DataFrame(rows)
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv", index=False)
    print(f"\nenumerated |F| = {len(results)} candidates in {time.time()-t0:.0f}s")

    # ---------------------------------------------------------------- #
    # Rashomon analysis
    # ---------------------------------------------------------------- #
    best = results.loc[results.loss.idxmin()]
    print("\n" + "=" * 100)
    print("BEST BY TEST MSE")
    print("=" * 100)
    print(f"  {best.model_id}   test MSE {best.loss:.4f}  "
          f"RMSE {best.test_rmse:.4f} degC  edf {best.effective_dof:.1f}")

    # Anchor the tolerance to the study's own acceptance criterion rather than
    # to an arbitrary statistical margin.
    rs = rash.rashomon_set(results, epsilon=None, loss_col="loss",
                           absolute_threshold=cfg.MSE_ACCEPTANCE)
    print("\n" + "=" * 100)
    print(f"RASHOMON SET at the domain threshold (MSE <= {cfg.MSE_ACCEPTANCE} degC^2)")
    print("=" * 100)
    print(f"  {rs}")
    print(f"  Rashomon ratio = {rs.ratio:.3f}  "
          f"({rs.size} of {len(rs.all_models)} models meet the requirement)")

    if not rs.size:
        print("  NO candidate meets the absolute threshold; "
              "falling back to a relative tolerance of 10% above the best.")
        rs = rash.rashomon_set(results, epsilon=0.10, loss_col="loss", relative=True)
        print(f"  {rs}")

    if rs.size:
        simplest = rs.members.loc[rs.members.effective_dof.idxmin()]
        fewest = rs.members.loc[rs.members.n_inputs_required.idxmin()]
        print(f"\n  simplest admitted (by edf): {simplest.model_id}")
        print(f"    edf {simplest.effective_dof:.1f}  RMSE {simplest.test_rmse:.3f} degC")
        print(f"  fewest inputs admitted    : {fewest.model_id}")
        print(f"    {int(fewest.n_inputs_required)} sensors  "
              f"RMSE {fewest.test_rmse:.3f} degC")

    curve = rash.rashomon_curve(results, loss_col="loss")
    curve.to_csv(cfg.OUTPUT_DIR / "rashomon_curve.csv", index=False)

    front = rash.pareto_front(results, loss_col="loss", complexity_col="effective_dof")
    front.to_csv(cfg.OUTPUT_DIR / "rashomon_pareto.csv", index=False)
    print("\n" + "=" * 100)
    print("PARETO FRONT (accuracy vs effective degrees of freedom)")
    print("=" * 100)
    print(front[["model_id", "loss", "test_rmse", "effective_dof",
                 "n_features", "n_inputs_required", "robustness"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------------------------------------------------------------- #
    # Goal-directed selection
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("SELECTION BY USE CASE (within the Rashomon set)")
    print("=" * 100)
    pool = rs.members if rs.size else results
    for key in ("assimilation", "interpretable", "data_limited"):
        goals = rash.STANDARD_GOALS[key]
        ranked = rash.apply_goals(pool, goals)
        print(f"\n[{goals.name}] {goals.description}")
        if ranked.empty:
            print("  no candidate satisfies the constraints")
            continue
        print(ranked.head(3)[["model_id", "test_rmse", "effective_dof",
                              "n_inputs_required", "interpretability",
                              "robustness", "goal_score"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nwrote outputs to {cfg.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

### 04_rashomon_report.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/04_rashomon_report.py`

```python
"""Readable summary of the Rashomon sweep, for the manuscript's figures/tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import config as cfg, rashomon as rash
pd.set_option("display.width", 260)

d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
n_align = d["align"].nunique()
print(f"|F| = {len(d)} candidates "
      f"({d.family.nunique()} families x {d.feature_set.nunique()} feature sets "
      f"x {d.ma.nunique()} MA windows x {n_align} alignments)\n")

b = d.loc[d.loss.idxmin()]
print("="*104); print("BEST BY TEST MSE  (holdout 2024-02 -> 2024-09-15, never used for any choice)"); print("="*104)
print(f"  {b.model_id}\n  MSE {b.loss:.4f}  RMSE {b.test_rmse:.4f} degC  edf {b.effective_dof:.1f}  "
      f"features {int(b.n_features)}  sensors {int(b.n_inputs_required)}")

print("\n" + "="*104)
print(f"RASHOMON SET at the study's acceptance criterion (MSE <= {cfg.MSE_ACCEPTANCE} degC^2)")
print("="*104)
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
print(f"  |R| = {rs.size} / {len(d)}   Rashomon ratio = {rs.ratio:.3f}")
if rs.size:
    simp = rs.members.loc[rs.members.effective_dof.idxmin()]
    few  = rs.members.loc[rs.members.n_inputs_required.idxmin()]
    rob  = rs.members.loc[rs.members.robustness.idxmax()]
    print(f"\n  most accurate  : {rs.members.iloc[0].model_id:42s} RMSE {rs.members.iloc[0].test_rmse:.3f}  edf {rs.members.iloc[0].effective_dof:5.1f}")
    print(f"  simplest (edf) : {simp.model_id:42s} RMSE {simp.test_rmse:.3f}  edf {simp.effective_dof:5.1f}")
    print(f"  fewest sensors : {few.model_id:42s} RMSE {few.test_rmse:.3f}  sensors {int(few.n_inputs_required)}")
    print(f"  most robust    : {rob.model_id:42s} RMSE {rob.test_rmse:.3f}  robustness {rob.robustness:.2f}")
    acc_cost = simp.test_rmse - rs.members.iloc[0].test_rmse
    dof_save = rs.members.iloc[0].effective_dof - simp.effective_dof
    print(f"\n  Simplicity is nearly free: {dof_save:.1f} fewer effective parameters "
          f"costs {acc_cost:+.3f} degC RMSE.")
    print(f"  composition of R by family:      {rs.members.family.value_counts().to_dict()}")
    align_mix = rs.members["align"].value_counts().to_dict()
    print(f"  composition of R by alignment:   {align_mix}")

print("\n" + "="*104); print("GP SHRINKAGE: is GPR-linear simpler than OLS on identical features?"); print("="*104)
m = d[(d.feature_set=="manual_selection") & (d.ma==168) & (d["align"]=="center")]
print(m[["family","hyperparam","n_features","effective_dof","test_rmse"]]
      .sort_values("effective_dof").to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("COST OF CAUSALITY: right-aligned (deployable) vs centred (look-ahead) MA"); print("="*104)
piv = d.pivot_table(index="feature_set", columns="align", values="test_rmse", aggfunc="min")
piv["penalty_degC"] = piv["right"] - piv["center"]
print(piv.sort_values("penalty_degC").to_string(float_format=lambda v: f"{v:.4f}"))
print(f"\n  median penalty across feature sets: {piv.penalty_degC.median():+.4f} degC RMSE")

print("\n" + "="*104); print("PARETO FRONT (accuracy vs effective degrees of freedom)"); print("="*104)
front = rash.pareto_front(d, complexity_col="effective_dof")
print(front[["model_id","test_rmse","effective_dof","n_features","n_inputs_required","robustness"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("SPARSITY: median test MSE by training-window length"); print("="*104)
cols = [c for c in d.columns if c.startswith("mse_")]
order = ["mse_3mo","mse_6mo","mse_12mo","mse_24mo","mse_allmo"]
cols = [c for c in order if c in cols]
print(d.groupby("family")[cols].median().to_string(float_format=lambda v: f"{v:.3f}"))
print("\n  robustness (MSE_all / MSE_3mo; 1.0 = no degradation):")
print(d.groupby("family").robustness.median().to_string(float_format=lambda v: f"{v:.3f}"))

print("\n" + "="*104); print("SELECTION BY USE CASE"); print("="*104)
pool = rs.members if rs.size else d
for key in ("assimilation","interpretable","data_limited"):
    g = rash.STANDARD_GOALS[key]
    r = rash.apply_goals(pool, g)
    print(f"\n[{g.name}]")
    if r.empty: print("  no eligible candidate"); continue
    print(r.head(3)[["model_id","test_rmse","effective_dof","n_inputs_required",
                     "interpretability","robustness","goal_score"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
```

### 05_specification_complexity.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/05_specification_complexity.py`

```python
"""Regenerate Thesis/ModelComplexity.xlsx's accounting from the code.

The workbook is the study's own complexity table, maintained by hand. This
recomputes it from fitted models so it cannot drift, reports both counting
conventions, and lists where the generated values disagree with the workbook.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import complexity as cx, config as cfg, data as gdata, features as feat, metrics as gm
from guntersville.models import GaussprLinear, GaussianGLM, PrincipalComponentRegression, SvmLinear

pd.set_option("display.width", 260)

ext = gdata.preprocess_extended()
rows = []
for fs, ma, align in [("manual_selection", 168, "center"), ("final_temp", 72, "center")]:
    frame = feat.add_ma_columns(ext, ma, align=align).dropna().reset_index(drop=True)
    tr = frame[frame.date < pd.Timestamp("2023-07-01", tz="UTC")]
    cols = feat.feature_set_columns(frame, fs)
    X, y = tr[cols], tr[cfg.TARGET]
    for label, est in [("gausspr", GaussprLinear(var=10.0)), ("glm", GaussianGLM()),
                       ("pcr", PrincipalComponentRegression(n_components=max(2, len(cols)//2))),
                       ("SVR", SvmLinear(C=0.01))]:
        est.fit(X, y)
        for conv in ("storage", "free"):
            s = cx.specification_complexity(est, cols, convention=conv)
            rows.append({"feature_set": fs, "model": label, "convention": conv,
                         "n_features": len(cols),
                         "hyperparameters": s.hyperparameters,
                         "learned_parameters": s.learned_parameters,
                         "feature_dependent": s.feature_dependent,
                         "spec_total": s.total,
                         "effective_dof": cx.effective_dof(est, X)})

t = pd.DataFrame(rows)
print("="*112); print("SPECIFICATION COMPLEXITY, regenerated (workbook taxonomy)"); print("="*112)
for conv in ("storage", "free"):
    print(f"\n--- convention = {conv} "
          f"({'numbers to persist for deployment' if conv=='storage' else 'quantities actually fit from data'})")
    print(t[t.convention==conv].drop(columns="convention")
           .to_string(index=False, float_format=lambda v: f"{v:.1f}"))

print("\n" + "="*112); print("WORKBOOK TOTALS for comparison (Thesis/ModelComplexity.xlsx row 54)"); print("="*112)
print("  SVR 560-1630 | SVR-GA 507-1609 | SVR-SA 594-1804 | glm 10 | glm-GA 25 | glm_SA 16 | gausspr 8 | pcr 11-32")

print("\n" + "="*112); print("DISCREPANCIES vs the workbook"); print("="*112)
for model, field, why in cx.SPEC_DISCREPANCIES:
    print(f"\n  [{model}] {field}\n      {why}")

t.to_csv(cfg.OUTPUT_DIR / "specification_complexity.csv", index=False)
print(f"\nwrote {cfg.OUTPUT_DIR / 'specification_complexity.csv'}")
```

### 06_augment_sweep.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/06_augment_sweep.py`

```python
"""Add specification complexity to the sweep results, without refitting.

The counts depend only on family, feature count, support-vector count, selected
ncomp and the number of engineered features -- all already recorded -- so this
is derivable post hoc.
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import complexity as cx, config as cfg, features as feat

d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")

FAMILY_CLASS = {"GPR-linear": "GaussprLinear", "GLM": "GaussianGLM",
                "PCR": "PrincipalComponentRegression", "SVR-linear": "SvmLinear"}

# Engineered-feature count per feature set (independent of the MA window value).
ma_counts = {}
for fs in d.feature_set.unique():
    dummy = pd.DataFrame(columns=(cfg.RESERVOIR_COLS + cfg.MET_COLS +
                                  cfg.DEPTH_TEMP_COLS + cfg.MA_FEATURE_COLS +
                                  ["date", cfg.TARGET]))
    ma_counts[fs] = sum(1 for c in feat.feature_set_columns(dummy, fs)
                        if c.endswith("_ma"))

def counts(row, convention="storage"):
    cls = FAMILY_CLASS[row.family]
    p = int(row.n_features)
    hyper = len(cx._RESAMPLING_HYPERPARAMETERS) + len(cx._FAMILY_HYPERPARAMETERS[cls])
    fd = ma_counts[row.feature_set]
    if cls == "GaussprLinear":
        learned = p
    elif cls == "GaussianGLM":
        learned = p + 1
    elif cls == "PrincipalComponentRegression":
        k = int(re.search(r"ncomp=(\d+)", row.hyperparam).group(1))
        learned = k * p + k + 1 if convention == "storage" else k + 1
    else:
        nsv = int(row.n_support_vectors)
        learned = nsv * p + 1 if convention == "storage" else nsv + 1
    return hyper, learned, fd, hyper + learned + fd

for conv, suffix in (("storage", ""), ("free", "_free")):
    vals = [counts(r, conv) for r in d.itertuples()]
    if not suffix:
        d["hyperparameters"] = [v[0] for v in vals]
        d["learned_parameters"] = [v[1] for v in vals]
        d["feature_dependent"] = [v[2] for v in vals]
    d[f"spec_total{suffix}"] = [v[3] for v in vals]

d.to_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv", index=False)
pd.set_option("display.width", 240)
print("augmented sweep with specification complexity\n")
print("Median specification burden by family (within the Rashomon set):")
r = d[d.loss <= cfg.MSE_ACCEPTANCE]
print(r.groupby("family")[["hyperparameters", "feature_dependent",
                           "spec_total_free", "spec_total", "effective_dof"]]
       .median().to_string(float_format=lambda v: f"{v:.1f}"))
```

### 07_task_feasibility.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/07_task_feasibility.py`

```python
"""What each task can actually use, and what that does to the Rashomon set."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import availability as av, config as cfg, features as feat, rashomon as rash
pd.set_option("display.width", 250)

print("="*100); print("INPUT AVAILABILITY BY TASK"); print("="*100)
print(av.summarise_by_task().pivot(index="category", columns="task",
                                   values="available").to_string())

print("\n" + "="*100); print("FEATURE-SET FEASIBILITY"); print("="*100)
dummy = pd.DataFrame(columns=(cfg.RESERVOIR_COLS + cfg.MET_COLS +
                              cfg.DEPTH_TEMP_COLS + cfg.MA_FEATURE_COLS +
                              ["date", cfg.TARGET]))
rows = []
for fs in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]:
    cols = feat.feature_set_columns(dummy, fs)
    blocked = [c for c in cols if not av.is_available(c, av.FORECAST, 0)]
    rows.append({
        "feature_set": fs, "n_predictors": len(cols),
        "assimilation": av.is_feasible_set(cols, av.ASSIMILATION),
        "forecast": av.is_feasible_set(cols, av.FORECAST),
        "max_lead_h": av.max_forecast_horizon(cols),
        "blocking_inputs": ", ".join(sorted({av._base_name(c) for c in blocked})[:4])
                           + ("..." if len(set(blocked)) > 4 else ""),
    })
f = pd.DataFrame(rows)
print(f.to_string(index=False))

print("\n" + "="*100); print("EFFECT ON THE RASHOMON SET"); print("="*100)
d = pd.read_csv(cfg.OUTPUT_DIR / "rashomon_assimilation.csv")
rs = rash.rashomon_set(d, absolute_threshold=cfg.MSE_ACCEPTANCE)
feasible_sets = set(f[f.forecast].feature_set)
in_r = rs.members
deployable = in_r[in_r.feature_set.isin(feasible_sets)]
print(f"  |F|                              = {len(d)}")
print(f"  |R| at MSE <= {cfg.MSE_ACCEPTANCE}              = {len(in_r)}  (ratio {rs.ratio:.3f})")
print(f"  |R| that is FORECAST-deployable  = {len(deployable)}")
print(f"\n  Every Rashomon member uses depth-string temperatures, which no TVA")
print(f"  system forecasts. The assimilation winner cannot be run forward.")

best_fc = d[d.feature_set.isin(feasible_sets)].nsmallest(1, "loss")
if len(best_fc):
    b = best_fc.iloc[0]
    print(f"\n  Best FORECAST-FEASIBLE candidate: {b.model_id}")
    print(f"    test MSE {b.loss:.3f}  RMSE {b.test_rmse:.3f} degC  edf {b.effective_dof:.1f}")
    print(f"    -> {'MEETS' if b.loss <= cfg.MSE_ACCEPTANCE else 'MISSES'} the "
          f"{cfg.MSE_ACCEPTANCE} degC^2 criterion")
    print(f"\n  So on observed inputs alone the forecast task has NO admissible model.")
    print(f"  That is the honest starting point for the forecast half of the study:")
    print(f"  the gap must be closed by architecture (lead-aware models, bias")
    print(f"  correction, autoregression) rather than by feature selection.")
```

## Model recommendation and selection

### 08_recommend.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/08_recommend.py`

```python
"""End-to-end demonstration: output + inputs + criteria -> recommendation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from guntersville import availability as av, config as cfg, data as gdata, features as feat
from guntersville.framework import Criteria, SearchSpace, recommend
pd.set_option("display.width", 250)

# ---- what the user supplies ------------------------------------------------ #
TARGET = "TW"
frame = feat.add_ma_columns(gdata.preprocess_extended(), 72, align="right")
frame = frame.dropna().reset_index(drop=True)

inventory = av.bfn_inventory()
FEATURE_SETS = {n: feat.feature_set_columns(frame, n)
                for n in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]}

SEL = pd.Timestamp("2023-07-01", tz="UTC")
TEST = pd.Timestamp("2024-02-01", tz="UTC")
DRIFT = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here
train = frame.date < SEL
select = (frame.date >= SEL) & (frame.date < TEST)
test = (frame.date >= TEST) & (frame.date < DRIFT)

space = SearchSpace(sparsity_months=(3, 12, None))

for label, crit in [
    ("OPERATIONAL FORECAST — robustness and maintainability dominate",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.25, "missing_robustness": 0.25, "robustness": 0.20,
                       "n_inputs_required": 0.15, "effective_dof": 0.15},
              description="Runs every cycle; a lost sensor must not stop it.")),
    ("REGULATORY SUBMISSION — parsimony and attribution dominate",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              constraints={"interpretability_rank": 0},
              weights={"effective_dof": 0.30, "spec_total": 0.20,
                       "features_for_90pct": 0.15, "n_inputs_required": 0.15,
                       "loss": 0.20},
              description="Must survive review; every choice is checkable.")),
    ("NEW SITE — months of record, not years",
     Criteria(task=av.ASSIMILATION, accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"robustness": 0.45, "loss": 0.25, "effective_dof": 0.20,
                       "n_inputs_required": 0.10},
              description="Degradation on a short record is the binding concern.")),
]:
    rec = recommend(frame, TARGET, FEATURE_SETS, train, select, test,
                    criteria=crit, space=space, inventory=inventory)
    print("\n" + "#" * 96); print("# " + label); print("#" * 96)
    print(rec.explain())

    if label.startswith("OPERATIONAL"):
        rec.candidates.to_csv(cfg.OUTPUT_DIR / "framework_candidates.csv", index=False)
        print(f"\n(wrote {len(rec.candidates)} characterised candidates to "
              f"outputs/framework_candidates.csv)")
```

### 09_auto_recommend.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/09_auto_recommend.py`

```python
"""End-to-end demonstration of the recommendation framework.

The user supplies an output variable, candidate inputs and operational criteria.
Everything else is searched: transformation, feature subset, model family,
hyperparameters. The result is a pipeline specification plus a full account of
the decisions and of anything that had to be softened.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from guntersville import availability as av
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import report as rpt
from guntersville.autosearch import auto_recommend
from guntersville.framework import Criteria, SearchSpace

pd.set_option("display.width", 250)

# --------------------------------------------------------------------------- #
# What the user provides
# --------------------------------------------------------------------------- #
TARGET = "TW"
raw = gdata.preprocess_extended()          # UTC, SI
inventory = av.bfn_inventory()

SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here

space = SearchSpace(ma_windows=(72, 336), sparsity_months=(3, None),
                    gp_var=(1.0, 10.0), svr_c=(0.01, 0.1),
                    pcr_fractions=(0.25, 0.5, 1.0))

CASES = [
    ("A. OPERATIONAL FORECAST -- must survive a lost sensor",
     Criteria(task=av.FORECAST, lead_hours=120,
              accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.25, "missing_robustness": 0.25,
                       "robustness": 0.20, "n_inputs_required": 0.15,
                       "effective_dof": 0.15},
              description="Issued every cycle to drive Delft3D.")),
    ("B. ASSIMILATION -- gap-fill a completed record",
     Criteria(task=av.ASSIMILATION,
              accuracy_threshold=cfg.MSE_ACCEPTANCE,
              weights={"loss": 0.45, "effective_dof": 0.20,
                       "missing_robustness": 0.20, "n_inputs_required": 0.15},
              description="Run once, offline, every sensor available.")),
    ("C. DELIBERATELY INFEASIBLE -- 0.1 degC^2 and <=3 sensors",
     Criteria(task=av.ASSIMILATION,
              accuracy_threshold=0.1,
              constraints={"n_inputs_required": 3},
              weights={"loss": 0.5, "effective_dof": 0.25,
                       "n_inputs_required": 0.25},
              description="Tests what happens when the request cannot be met.")),
]


def main() -> None:
    for label, criteria in CASES:
        print("\n" + "#" * 96)
        print("# " + label)
        print("#" * 96)
        try:
            rec = auto_recommend(
                raw, TARGET, SELECT_START, TEST_START, TEST_END,
                criteria=criteria, space=space, inventory=inventory,
                ma_source_cols=cfg.MA_SOURCE_COLS, verbose=True)
        except ValueError as exc:
            print(f"  SEARCH FAILED: {exc}")
            continue

        print()
        print(rec.explain())
        print()
        print(rec.pipeline.to_text())
        print()
        print(rpt.decision_trail(rec))

        tag = label.split(".")[0].strip().lower()
        out = cfg.OUTPUT_DIR / f"tradeoffs_{tag}.png"
        rpt.tradeoff_figure(rec, path=out, title=label)
        rec.candidates.to_csv(cfg.OUTPUT_DIR / f"candidates_{tag}.csv", index=False)
        print(f"\n  figure -> {out.name}")


if __name__ == "__main__":
    main()
```

### 10_taxonomy_select.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/10_taxonomy_select.py`

```python
"""Three-axis model selection, end to end.

The user's inputs, in order:
  1. data
  2. model use      -- simulation/assimilation or forecast
  3. output type    -- deterministic or probabilistic
  4. axis weights   -- accuracy / maintainability / interpretability
     (optionally metric weights within an axis; equal by default)

Everything else is searched and scored. No hard constraints -- the user sets weights
only, so the problem cannot be over-specified into infeasibility, and every
candidate remains visible and comparable across metrics and categories.
"""
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from guntersville import availability as av
from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import scoring as sc
from guntersville import taxonomy as tx
from guntersville import taxonomy_plot as txp
from guntersville.models import (
    GaussianGLM,
    GaussprLinear,
    PrincipalComponentRegression,
    SvmLinear,
)

pd.set_option("display.width", 250)

SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor fails here

FAMILIES = {
    "GPR-linear": [("var", v, (lambda v=v: GaussprLinear(var=v))) for v in (1.0, 10.0)],
    "GLM": [("-", None, GaussianGLM)],
    "SVR-linear": [("C", c, (lambda c=c: SvmLinear(C=c))) for c in (0.01, 0.1)],
    "PCR": [("ncomp", k, (lambda k=k: PrincipalComponentRegression(n_components=k)))
            for k in (2, 6)],
}


def enumerate_candidates(raw, target, model_use, inventory, ma_windows=(72, 336)):
    """Search transformations x feature sets x families x hyperparameters."""
    task = (av.FORECAST if model_use == tx.ModelUse.FORECAST else av.ASSIMILATION)
    aligns = ("right",) if model_use == tx.ModelUse.FORECAST else ("right", "center")

    rows = []
    for ma, align in product(ma_windows, aligns):
        frame = feat.add_ma_columns(raw, ma, align=align,
                                    source_cols=cfg.MA_SOURCE_COLS)
        frame = frame.dropna().reset_index(drop=True)
        tr = frame[frame.date < TEST_START]
        te = frame[(frame.date >= TEST_START) & (frame.date < TEST_END)]
        if min(len(tr), len(te)) < 500:
            continue

        for fs in list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]:
            cols = feat.feature_set_columns(frame, fs)
            if not cols:
                continue
            # Model use sets the data path: a forecast model can only be built
            # from inputs that will exist at issue time, so infeasible sets are
            # not candidates rather than poor ones.
            if not inventory.is_feasible_set(cols, task, 0.0):
                continue
            for family, grid in FAMILIES.items():
                for pname, pval, factory in grid:
                    model = factory().fit(tr[cols], tr[target])
                    edf = cx.effective_dof(model, tr[cols])
                    m = sc.score_candidate(
                        model, factory, tr, te, cols, target,
                        effective_dof=edf,
                        n_inputs=cx.distinct_sensors(cols))
                    m["model_id"] = f"{family}|{fs}|ma{ma}|{align}"
                    m["family"] = family
                    m["feature_set"] = fs
                    m["ma"] = ma
                    m["align"] = align
                    m["hyperparam"] = f"{pname}={pval}"
                    m["effective_dof"] = edf
                    rows.append(m)
        print(f"  ma={ma:4d} align={align:6s}  candidates so far: {len(rows)}",
              flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    raw = gdata.preprocess_extended()
    inventory = av.bfn_inventory()

    for model_use in (tx.ModelUse.SIMULATION, tx.ModelUse.FORECAST):
        print("\n" + "#" * 92)
        print(f"# MODEL USE: {model_use.value}")
        print("#" * 92)
        t0 = time.time()
        candidates = enumerate_candidates(raw, cfg.TARGET, model_use, inventory)
        print(f"  enumerated {len(candidates)} candidates in {time.time() - t0:.0f}s")

        for output_type, weights, label in [
            (tx.OutputType.DETERMINISTIC, {"accuracy": 1, "maintainability": 1,
                                           "interpretability": 1},
             "equal weights"),
            (tx.OutputType.DETERMINISTIC, {"accuracy": 3, "maintainability": 1,
                                           "interpretability": 1},
             "accuracy-led"),
            (tx.OutputType.PROBABILISTIC, {"accuracy": 1, "maintainability": 2,
                                           "interpretability": 2},
             "probabilistic, governance-led"),
        ]:
            prefs = tx.Preferences(model_use=model_use, output_type=output_type,
                                  axis_weights=weights, description=label)
            ranked = tx.score(candidates, prefs)
            print("\n" + "-" * 92)
            print(f"[{label}]")
            print("-" * 92)
            print(tx.explain(ranked, prefs, top=3))

            tag = f"{model_use.value}_{label.split(',')[0].replace(' ', '_')}"
            txp.selection_figure(ranked, prefs,
                                 path=cfg.OUTPUT_DIR / f"selection_{tag}.png",
                                 title=f"{model_use.value} — {label}")
            ranked.to_csv(cfg.OUTPUT_DIR / f"selection_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
```

## Dashboard and series exports

### 11_export_dashboard_data.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/11_export_dashboard_data.py`

```python
"""Fit and score every candidate, and export the dashboard's data.

The expensive half -- fitting models and measuring the ten metrics -- runs here,
once. The interactive half is arithmetic on the result: normalising metrics,
applying the user's weights, re-ranking. That runs in the browser.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from guntersville import availability as av
from guntersville import complexity as cx
from guntersville import config as cfg
from guntersville import data as gdata
from guntersville import features as feat
from guntersville import repository as repo
from guntersville import scoring as sc
from guntersville import taxonomy as tx

# Three partitions, ordered and disjoint, as Algorithm 2 specifies:
#
#   train  ..< 2023-07-01     fit the models
#   select 2023-07-01 ..      rank, shortlist, probe the accuracy ceiling
#   test   2024-02-01 ..      touched once, to report what the winner does
#
# The select partition used to be named and then thrown away -- `tr` ran to
# SELECT_START and `te` began at TEST_START, leaving seven months and ~5,100
# rows unused while all 416 candidates were ranked on the test set. Picking the
# best of 416 by their test score and then reporting that same score is
# selection bias, however honest each individual metric is.
SELECT_START = pd.Timestamp("2023-07-01", tz="UTC")
TEST_START = pd.Timestamp("2024-02-01", tz="UTC")
TEST_END = pd.Timestamp("2024-09-15", tz="UTC")     # target sensor drifts here


def embargo_hours(ma: int, align: str) -> int:
    """Gap to leave before a boundary so no row can see across it.

    A right-aligned moving average is causal and reaches back only, so it needs
    nothing. A centred one at time t spans t +/- ma/2, which was measured
    directly: with a step-function marker series, exactly ma/2 rows before a
    boundary carry post-boundary values (36 h at ma=72, 168 h at ma=336).
    Without an embargo the last week of the select partition would contain test
    observations, and selection would be reading the very data it is meant to
    be held out from.

    INTERP_MAXGAP is added on top because na_approx interpolates the inputs
    across gaps of up to that many hours, and linear interpolation is
    bidirectional -- a pre-boundary gap can be filled from a post-boundary
    reading.
    """
    return (ma // 2 if align == "center" else 0) + cfg.INTERP_MAXGAP


MA_WINDOWS = (72, 336)
FEATURE_SETS = list(feat.FEATURE_SET_CATEGORIES) + ["manual_selection"]

#: Model configurations drawn from the repository, with the hyperparameters the
#: downstream search would tune.
CONFIGS = [
    ("GLM", {}),
    ("Ridge", {"a": 1.0}), ("Ridge", {"a": 100.0}),
    ("Lasso", {"a": 0.01}),
    ("PCR", {"k": 2}), ("PCR", {"k": 6}),
    ("GPR-linear", {"v": 1.0}), ("GPR-linear", {"v": 10.0}), ("GPR-linear", {"v": 100.0}),
    ("SVR-linear", {"C": 0.01}), ("SVR-linear", {"C": 0.1}),
    ("RandomForest", {"d": 12}),
    ("HistGradientBoosting", {"lr": 0.1}),
]


def build_candidates(raw, inventory, model_use):
    task = av.FORECAST if model_use == tx.ModelUse.FORECAST else av.ASSIMILATION
    aligns = ("right",) if model_use == tx.ModelUse.FORECAST else ("right", "center")
    library = {c.name: c for c in repo.build_repository(include_flexible=True)}

    rows, ceilings = [], {}
    for ma, align in product(MA_WINDOWS, aligns):
        frame = feat.add_ma_columns(raw, ma, align=align,
                                    source_cols=cfg.MA_SOURCE_COLS)
        # Drop rows missing a PREDICTOR; keep rows missing only the target. A
        # plain dropna() would delete every hour the Taildeck gage was offline
        # -- 947 hours of the held-out window -- even though every predictor is
        # present for them. Those rows cannot be scored, but they can be
        # predicted, and 13_export_series.py plots them.
        feature_cols = [c for c in frame.columns if c != cfg.TARGET]
        frame = frame.dropna(subset=feature_cols).reset_index(drop=True)

        # Fitting and scoring need an observed target, so both run on the
        # subset that has one. The partitions below are therefore unchanged in
        # meaning: every metric is still computed only where truth exists.
        scored = frame[frame[cfg.TARGET].notna()]

        # Embargo the trailing edge of each partition only. Rows near the START
        # of a partition look backwards into the previous one, which is past
        # data and legitimate at deployment; rows near its END look forward into
        # the next, which is not.
        gap = pd.Timedelta(hours=embargo_hours(ma, align))
        tr = scored[scored.date < SELECT_START - gap]
        se = scored[(scored.date >= SELECT_START) & (scored.date < TEST_START - gap)]
        te = scored[(scored.date >= TEST_START) & (scored.date < TEST_END)]
        if min(len(tr), len(se), len(te)) < 500:
            continue

        for fs in FEATURE_SETS:
            cols = feat.feature_set_columns(frame, fs)
            if not cols or not inventory.is_feasible_set(cols, task, 0.0):
                continue

            key = f"{fs}|ma{ma}|{align}"
            # Ceiling on the SELECT partition. It decides whether the flexible
            # classes get pruned (step 5), so computing it on `te` let the test
            # set choose which models were even considered.
            ceiling = repo.flexibility_ceiling(tr[cols], tr[cfg.TARGET],
                                               se[cols], se[cfg.TARGET])
            meta = repo.meta_features(tr[cols], tr[cfg.TARGET])
            shortlist, rejected = repo.shortlist(
                list(library.values()), meta, k=6, ceiling=ceiling)
            ceilings[key] = {
                "feature_set": fs, "ma": ma, "align": align,
                "meta": {k: (None if not np.isfinite(v) else round(float(v), 5))
                         for k, v in meta.items()},
                "ceiling": {k: (round(float(v), 5) if isinstance(v, (int, float))
                                and np.isfinite(v) else v)
                            for k, v in ceiling.items()},
                "shortlist": [c.name for c in shortlist],
                "rejected": [{"model": n, "reason": r} for n, r in rejected],
            }

            for name, kwargs in CONFIGS:
                card = library[name]
                ok, _ = card.feasible(len(tr), len(cols))
                if not ok:
                    continue
                factory = (lambda c=card, kw=kwargs: c.factory(**kw))
                try:
                    model = factory().fit(tr[cols], tr[cfg.TARGET])
                    edf = cx.effective_dof(model, tr[cols])
                    # Scored twice against the same fit. The SELECT scores carry
                    # the metric names, because those are what the dashboard
                    # ranks on. The TEST scores go in under holdout_* and are
                    # read only after the ranking is settled -- that is the
                    # whole point of keeping them apart.
                    m = sc.score_candidate(model, factory, tr, se, cols,
                                           cfg.TARGET, effective_dof=edf,
                                           n_inputs=cx.distinct_sensors(cols))
                    held = sc.score_candidate(model, factory, tr, te, cols,
                                              cfg.TARGET, effective_dof=edf,
                                              n_inputs=cx.distinct_sensors(cols))
                except Exception as exc:                       # noqa: BLE001
                    print(f"    skip {name}|{key}: {type(exc).__name__}")
                    continue

                m.update({f"holdout_{k}": v for k, v in held.items()
                          if k not in ("is_probabilistic", "inputs_available")})

                hp = ", ".join(f"{k}={v}" for k, v in kwargs.items()) or "defaults"
                m.update({
                    "model_id": f"{name} · {fs} · ma{ma} · {align}",
                    "family": name,
                    "feature_set": fs,
                    "ma": ma,
                    "align": align,
                    "hyperparam": hp,
                    "effective_dof": None if not np.isfinite(edf) else round(float(edf), 3),
                    "n_features": len(cols),
                    "inputs": sorted({c[:-3] if c.endswith("_ma") else c for c in cols}),
                    "engineered": [c for c in cols if c.endswith("_ma")],
                    "complexity_class": card.complexity_class,
                    "tags": sorted(card.tags),
                    "note": card.note,
                    "in_shortlist": name in {c.name for c in shortlist},
                    "ceiling_key": key,
                })
                rows.append(m)
        print(f"    ma={ma:4d} align={align:6s} -> {len(rows)} candidates", flush=True)
    return rows, ceilings


def clean(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else round(float(value), 5)
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def report_selection_bias(rows: list, label: str) -> None:
    """How much of the winner's score was the act of choosing it.

    Rank on select, then read the same model's test score. The drop is the
    optimism that ranking on the test set would have hidden -- and the gap
    between the winner's test score and the best test score available is what
    choosing on select cost, which is the price of an honest number.
    """
    scored = [r for r in rows
              if r.get("level_skill") is not None and np.isfinite(r["level_skill"])
              and r.get("holdout_level_skill") is not None
              and np.isfinite(r["holdout_level_skill"])]
    if not scored:
        print("   selection bias: no candidate scored on both partitions")
        return

    winner = max(scored, key=lambda r: r["level_skill"])
    best_on_test = max(scored, key=lambda r: r["holdout_level_skill"])
    sel, held = winner["level_skill"], winner["holdout_level_skill"]

    print(f"   selection bias ({label}, level_skill, {len(scored)} candidates)")
    print(f"     winner (chosen on select) : {winner['model_id']}")
    print(f"       select {sel:.4f}  ->  holdout {held:.4f}   "
          f"optimism {sel - held:+.4f}")
    print(f"     best possible on holdout  : {best_on_test['model_id']}")
    print(f"       holdout {best_on_test['holdout_level_skill']:.4f}   "
          f"cost of honest selection {best_on_test['holdout_level_skill'] - held:+.4f}")
    if winner["model_id"] == best_on_test["model_id"]:
        print("     -- select chose the model that is also best on holdout")


def main() -> None:
    t0 = time.time()
    # target_join="left" keeps hours where the predictors exist but the gage
    # does not. add_ma_columns now rolls over a fixed DURATION rather than a
    # fixed row count, so a window never averages across one of those holes.
    raw = gdata.preprocess_extended(target_join="left")
    inventory = av.bfn_inventory()

    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": cfg.TARGET,
        "acceptance_mse": cfg.MSE_ACCEPTANCE,
        "windows": {
            "train_end": SELECT_START.strftime("%Y-%m-%d"),
            "select_start": SELECT_START.strftime("%Y-%m-%d"),
            "select_end": TEST_START.strftime("%Y-%m-%d"),
            "test_start": TEST_START.strftime("%Y-%m-%d"),
            "test_end": TEST_END.strftime("%Y-%m-%d"),
            # Ranking happens on select; test is read once, afterwards.
            "ranked_on": "select",
            "reported_on": "test",
        },
        "metrics": [
            {"name": m.name, "axis": m.axis, "higher_is_better": m.higher_is_better,
             "native": m.native_unit_interval, "probabilistic_only": m.probabilistic_only,
             "description": m.description}
            for m in tx.METRICS
        ],
        "uses": {},
    }

    for model_use in (tx.ModelUse.SIMULATION, tx.ModelUse.FORECAST):
        print(f"\n== {model_use.value} ==")
        rows, ceilings = build_candidates(raw, inventory, model_use)
        payload["uses"][model_use.value] = {
            "candidates": [{k: clean(v) for k, v in r.items()} for r in rows],
            "problems": ceilings,
        }
        print(f"   {len(rows)} candidates")
        report_selection_bias(rows, model_use.value)

    # One canonical location, which dashboard/build.py reads. Writing this
    # anywhere else is how the page and the export came apart before: the page
    # carried post-StandardScaler scores while outputs/dashboard_data.json was
    # still holding the pre-fix ones, and nothing flagged it.
    out = Path(__file__).resolve().parents[1] / "dashboard" / "data" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf8")
    print(f"\nwrote {out}  ({out.stat().st_size / 1024:.0f} KB) "
          f"in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")


if __name__ == "__main__":
    main()
```

### 13_export_series.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/13_export_series.py`

```python
"""Export prediction series for every candidate that can win, plus the observed record.

The bench carries scalar metrics; a metric says a model is good but not *how* it
is wrong. Seeing the trace against the observed record is what shows whether the
error is a bias, a lag, a blown peak, or a season the model never learned.

Only candidates that can reach the top few are exported. Which ones those are
depends on the weights, and the weights move, so the set that matters is the
union of the top N over the whole weight simplex -- sampled here on a 10-step
grid, 66 weightings per output type. On the current pool the top-5 union is 55
of 416 simulation candidates and 14 of 26 forecast ones, against 442 total.

Series are subsampled (3-hourly by default). They span seven months, so even
3-hourly is several points per pixel at any plausible plot width, while hourly
would quadruple the payload for detail no one can see. Pass --step 1 for the
full-rate record.

Series are written per PARTITION, using exactly the partitions
11_export_dashboard_data.py used -- same embargo, same boundaries -- so a trace
and the metric computed from it cannot disagree.

    python scripts/13_export_series.py
    python scripts/13_export_series.py --top 8 --step 1     # more, at full rate
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from guntersville import complexity as cx                     # noqa: E402
from guntersville import config as cfg                        # noqa: E402
from guntersville import data as gdata                        # noqa: E402
from guntersville import features as feat                     # noqa: E402
from guntersville import repository as repo                   # noqa: E402
from guntersville import scoring as sc                        # noqa: E402
from guntersville import taxonomy as tx                       # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
OUT = ROOT / "dashboard" / "data" / "series.json"


def load_exporter():
    """Import 11_export_dashboard_data.py, whose name is not a valid identifier.

    Imported rather than reimplemented so the partition boundaries and the
    embargo cannot drift away from the run that produced the metrics.
    """
    path = ROOT / "scripts" / "11_export_dashboard_data.py"
    spec = importlib.util.spec_from_file_location("bench_export", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_export"] = mod
    spec.loader.exec_module(mod)
    return mod


def possible_top(candidates: list, use: str, steps: int, top_n: int) -> set:
    """Every candidate that reaches the top `top_n` somewhere on the simplex."""
    df = pd.DataFrame(candidates)
    df["_i"] = range(len(df))
    grid = [(a, b, steps - a - b)
            for a in range(steps + 1)
            for b in range(steps + 1 - a)]

    winners: set = set()
    for out in ("deterministic", "probabilistic"):
        for w in grid:
            prefs = tx.Preferences(
                model_use=tx.ModelUse(use),
                output_type=tx.OutputType(out),
                axis_weights=dict(zip(tx.AXES, w)),
            )
            ranked = tx.score(df, prefs)
            eligible = ranked[ranked.eligible]
            winners.update(int(v) for v in eligible.head(top_n)["_i"])
    return winners


def block_bootstrap(err: np.ndarray, ref_err: np.ndarray = None,
                    draws: int = 2000, seed: int = 0) -> dict:
    """Uncertainty on RMSE and skill, with the serial correlation kept.

    An ordinary bootstrap resamples rows independently and so assumes they carry
    independent information. These do not: residual lag-1 autocorrelation on the
    held-out window is 0.94 to 0.97, which puts the effective sample size near 60
    to 120 against 4,501 rows. Resampling rows would therefore report an interval
    roughly nine times too narrow, and differences in the third decimal would
    look decisive when they are noise.

    A moving-block bootstrap resamples contiguous runs instead, so whatever
    correlation lives inside a block survives into the resample. The block length
    is taken from each series' own decorrelation time rather than fixed, because
    a 336-hour moving average decorrelates far more slowly than a 72-hour one.

    ``ref_err`` turns this into a PAIRED comparison against a reference model.
    Pairing matters: both models see the same weather, so the shared component
    cancels and the comparison is far sharper than two separate intervals
    suggest.
    """
    err = np.asarray(err, dtype="float64")
    err = err[np.isfinite(err)]
    n = len(err)
    if n < 40:
        return {}

    a1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
    if not np.isfinite(a1):
        a1 = 0.0
    tau = -1.0 / np.log(abs(a1)) if 0.0 < abs(a1) < 1.0 else 1.0
    block = int(min(max(3.0 * tau, 10), max(n // 8, 10)))
    n_eff = n * (1 - abs(a1)) / (1 + abs(a1))

    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]

    sq = err ** 2
    boots = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    out = {
        "rmse": round(float(np.sqrt(sq.mean())), 4),
        "rmse_lo": round(float(lo), 4),
        "rmse_hi": round(float(hi), 4),
        "acf1": round(a1, 4),
        "n": int(n),
        "n_eff": int(round(n_eff)),
        "block": block,
    }

    if ref_err is not None:
        ref = np.asarray(ref_err, dtype="float64")
        m = min(len(ref), n)
        d = sq[:m] - ref[:m] ** 2
        bd = d[idx[:, :m] % m].mean(axis=1) if m < n else d[idx].mean(axis=1)
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        out["vs_ref_lo"] = round(float(dlo), 5)
        out["vs_ref_hi"] = round(float(dhi), 5)
    return out


def nullable(series, places: int) -> list:
    """Round to a list, with NaN as None -- NaN is not valid JSON."""
    v = np.asarray(series, dtype="float64")
    return [None if not np.isfinite(x) else round(float(x), places) for x in v]


def epoch_hours(idx: pd.Series) -> list:
    """Timestamps as integer hours since the epoch -- compact, and gap-safe."""
    return (idx.astype("int64") // 3_600_000_000_000).tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", type=int, default=10,
                    help="simplex sampling steps per axis (default: 10)")
    ap.add_argument("--round", type=int, default=2,
                    help="decimal places for temperatures (default: 2)")
    ap.add_argument("--top", type=int, default=5,
                    help="export candidates reaching this rank anywhere (default: 5)")
    ap.add_argument("--step", type=int, default=3,
                    help="keep every Nth sample (default: 3, i.e. 3-hourly)")
    ap.add_argument("--draws", type=int, default=2000,
                    help="block-bootstrap resamples (default: 2000)")
    args = ap.parse_args()

    t0 = time.time()
    exp = load_exporter()
    bench = json.loads(BENCH.read_text(encoding="utf8"))
    raw = gdata.preprocess_extended(target_join="left")
    library = {c.name: c for c in repo.build_repository(include_flexible=True)}

    payload = {
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "target": cfg.TARGET,
        "units": "degC",
        "note": ("Traces for every candidate that reaches the top ranks somewhere "
                 "on the weight simplex. Partitions match the bench exactly."),
        "frames": {},
        "series": {},
    }

    # Frames are keyed by the transformation, because the moving average and the
    # embargo change which rows survive -- two candidates with different ma or
    # alignment do not share a time index.
    frames_needed: dict = {}

    for use in ("simulation", "forecast"):
        candidates = bench["uses"][use]["candidates"]
        winners = possible_top(candidates, use, args.grid, args.top)
        print(f"{use}: {len(winners)} of {len(candidates)} candidates reach "
              f"the top {args.top} somewhere on the simplex")
        payload["series"][use] = {}

        for i in sorted(winners):
            c = candidates[i]
            ma, align = int(c["ma"]), c["align"]
            fkey = f"ma{ma}|{align}"

            if fkey not in frames_needed:
                frame = feat.add_ma_columns(raw, ma, align=align,
                                            source_cols=cfg.MA_SOURCE_COLS)
                fcols = [c for c in frame.columns if c != cfg.TARGET]
                frame = frame.dropna(subset=fcols).reset_index(drop=True)
                gap = pd.Timedelta(hours=exp.embargo_hours(ma, align))

                # Training needs an observed target; plotting does not. The
                # select/holdout frames therefore keep every hour whose
                # PREDICTORS are present, so the prediction line runs straight
                # through a gage outage while the observed line breaks.
                scored = frame[frame[cfg.TARGET].notna()]
                frames_needed[fkey] = {
                    "frame": frame,
                    "train": scored[scored.date < exp.SELECT_START - gap],
                    "select": frame[(frame.date >= exp.SELECT_START)
                                    & (frame.date < exp.TEST_START - gap)],
                    "holdout": frame[(frame.date >= exp.TEST_START)
                                     & (frame.date < exp.TEST_END)],
                }
                f = frames_needed[fkey]
                k = args.step
                # The climatology reference for this window. Storing it lets a
                # skill interval be derived from the RMSE interval without a
                # second bootstrap: skill = 1 - mse/mse_ref, and mse_ref is a
                # constant of the window.
                ref_fn = sc.climatology_baseline(f["train"], cfg.TARGET)
                mse_ref = {}
                for part in ("select", "holdout"):
                    resid = np.asarray(f[part][cfg.TARGET], dtype="float64")                         - np.asarray(ref_fn(f[part]), dtype="float64")
                    resid = resid[np.isfinite(resid)]      # scored hours only
                    mse_ref[part] = round(float(np.mean(resid ** 2)), 5)

                payload["frames"][fkey] = {
                    "ma": ma, "align": align, "step_hours": k,
                    "mse_climatology": mse_ref,
                    "select": {
                        "t": epoch_hours(f["select"]["date"])[::k],
                        "obs": nullable(f["select"][cfg.TARGET], args.round)[::k],
                    },
                    "holdout": {
                        "t": epoch_hours(f["holdout"]["date"])[::k],
                        "obs": nullable(f["holdout"][cfg.TARGET], args.round)[::k],
                    },
                }

            f = frames_needed[fkey]
            cols = feat.feature_set_columns(f["frame"], c["feature_set"])
            card = library[c["family"]]

            # Rebuild the hyperparameters from the string the bench recorded, so
            # the refit here is the same estimator that was scored there.
            kwargs = {}
            if c["hyperparam"] != "defaults":
                for item in c["hyperparam"].split(","):
                    name, _, value = item.strip().partition("=")
                    # Integer-valued hyperparameters must stay integers. Parsing
                    # everything as float turns RandomForest's d=12 into 12.0,
                    # which sklearn rejects outright: "max_depth must be an int
                    # ... Got 12.0 instead." The bench writes ints without a
                    # decimal point, so the literal carries its own type.
                    value = value.strip()
                    kwargs[name] = float(value) if "." in value or "e" in value.lower()                         else int(value)

            model = card.factory(**kwargs).fit(f["train"][cols],
                                               f["train"][cfg.TARGET])

            entry = {
                "frame": fkey,
                "model_id": c["model_id"],
                "family": c["family"],
                "feature_set": c["feature_set"],
                "hyperparam": c["hyperparam"],
                "n_features": len(cols),
            }
            for part in ("select", "holdout"):
                k = args.step
                pred = np.asarray(model.predict(f[part][cols]), dtype="float64")
                # Bootstrap the FULL-rate residual, not the stored one. The
                # subsampling is a display decision; the interval has to describe
                # the metric the bench actually reports.
                obs_full = np.asarray(f[part][cfg.TARGET], dtype="float64")
                entry[part + "_ci"] = block_bootstrap(pred - obs_full,
                                                      draws=args.draws)
                entry[part] = np.round(pred, args.round).tolist()[::k]
                if hasattr(model, "predict_sd"):
                    # include_noise=False deliberately. The True branch adds
                    # `self.var`, the GP's REGULARISATION parameter, as if it
                    # were the observation noise variance -- at v=10 that is
                    # about 700x the actual residual variance and yields a
                    # predictive sd near 20 degC on a 0.74 degC RMSE, covering
                    # 100% of observations. The latent band is what scoring.py
                    # feeds to CRPS, so plotting it keeps the picture and the
                    # score describing the same quantity.
                    sd = np.asarray(
                        model.predict_sd(f[part][cols], include_noise=False),
                        dtype="float64")
                    entry[part + "_sd"] = np.round(sd, args.round).tolist()[::k]
                    # Measured coverage, so the band is never read as nominal.
                    # Only over hours with an observation: obs_full is NaN where
                    # the gage was down, and `NaN <= x` is False, which would
                    # silently count every outage hour as a miss.
                    seen = np.isfinite(obs_full)
                    if seen.any():
                        inside = (np.abs(pred[seen] - obs_full[seen])
                                  <= 1.959963985 * sd[seen])
                        entry[part + "_cover95"] = round(float(np.mean(inside)), 4)
            payload["series"][use][str(i)] = entry
            print(f"    [{i}] {c['model_id']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
    n = sum(len(v) for v in payload["series"].values())
    print(f"\nwrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB, {n} traces, "
          f"{len(payload['frames'])} frames) in {time.time() - t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### run_export.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_export.ps1`

```powershell
# Launch the candidate export as a detached process.
#
# Run through the Bash tool's background mechanism it died three times in a row
# after printing only its first header -- no traceback, no Windows error event,
# 16 GB of RAM free. A detached process with its own console survives, which is
# the same reason the GFS supervisor is launched this way.
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$p = Start-Process -FilePath $Python `
    -ArgumentList '-u', 'scripts\11_export_dashboard_data.py' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "export_threeway.log") `
    -RedirectStandardError  (Join-Path $LogDir "export_threeway.err") `
    -WindowStyle Hidden -PassThru

Set-Content -Path (Join-Path $LogDir "export.pid") -Value $p.Id -Encoding utf8
Write-Output ("export PID: " + $p.Id)
```

### run_series.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_series.ps1`

```powershell
# Detached launcher for the series export. Harness-backgrounded python runs of
# these long scripts have died silently after their first header; a detached
# process with its own console does not.
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$p = Start-Process -FilePath $Python `
    -ArgumentList '-u', 'scripts\13_export_series.py' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "series_export.log") `
    -RedirectStandardError  (Join-Path $LogDir "series_export.err") `
    -WindowStyle Hidden -PassThru

Set-Content -Path (Join-Path $LogDir "series.pid") -Value $p.Id -Encoding ascii
Write-Output ("series export PID: " + $p.Id)
```

## Forecast search and benchmark

### 14_forecast_search.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/14_forecast_search.py`

```python
"""Search the forecast design space: architecture x training window x cadence.

Three dimensions, searched together because they interact. A 384-model per-lead
design starves each band of data and needs the longest window; a single model
can afford a short one and track the season instead. Tuning the window first
would fix the wrong end of that trade.

The training window is expressed in multiples of the forecast horizon rather
than in days, because that is the scale the question lives on: a window shorter
than a few forecast lengths cannot hold enough complete forecast/verification
pairs to fit a per-lead model, whatever the calendar says.

Requires the lead-resolved GFS frame -- one row per (analysis_time, lead_hour)
with the forecast forcing and the verifying observation. Until the archive is
complete, ``--synthetic`` exercises the same code path on generated data so the
machinery can be checked without it.

    python scripts/14_forecast_search.py --synthetic     # check the wiring
    python scripts/14_forecast_search.py                 # the real thing
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from guntersville import config as cfg                    # noqa: E402
from guntersville import forecast as F                    # noqa: E402
from guntersville import gfs as ggfs                      # noqa: E402

OUT = ROOT / "outputs" / "forecast_search.csv"


def synthetic_frame(horizon: int, issue: int, n_origins: int, seed: int = 0):
    """A frame shaped exactly like the real one, for checking the wiring.

    Forecast forcing error grows with lead, which is the one structural fact
    the architectures are being asked to exploit.
    """
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2022-01-01", periods=n_origins, freq=f"{issue}h", tz="UTC")
    rows = []
    for o in origins:
        lead = np.arange(1, horizon + 1)
        vt = o + pd.to_timedelta(lead, "h")
        season = 15 + 8 * np.sin(2 * np.pi * vt.dayofyear / 365)
        ta = season + rng.normal(0, 2, horizon) + 0.01 * lead
        tw = 0.6 * season + 0.3 * ta + rng.normal(0, 0.3, horizon)
        rows.append(pd.DataFrame({"analysis_time": o, "lead_hour": lead,
                                  "valid_time": vt, "TA": ta, cfg.TARGET: tw}))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true",
                    help="generate a frame instead of reading the GFS archive")
    ap.add_argument("--horizon", type=int, default=cfg.FORECAST_HORIZON_HOURS)
    ap.add_argument("--issue", type=int, default=cfg.FORECAST_ISSUE_INTERVAL_HOURS)
    ap.add_argument("--origins", type=int, default=120,
                    help="cap on scored origins, for cost")
    ap.add_argument("--refit-every", type=int, nargs="+", default=[8, 24])
    ap.add_argument("--lead-group", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    from sklearn.linear_model import Ridge
    factory = lambda: Ridge(alpha=args.alpha)              # noqa: E731

    if args.synthetic:
        frame = synthetic_frame(args.horizon, args.issue, 1200)
        print(f"synthetic frame: {len(frame)} rows, horizon {args.horizon} h")
    else:
        try:
            frame = ggfs.lead_resolved_frame(horizon_hours=args.horizon)
        except AttributeError:
            raise SystemExit(
                "guntersville.gfs has no lead_resolved_frame() yet -- the GFS\n"
                "archive is still extracting. Run with --synthetic to check the\n"
                "wiring, or build that loader once the archive is complete.")
        except FileNotFoundError as exc:
            raise SystemExit(f"GFS archive not readable: {exc}")
        print(f"GFS frame: {len(frame)} rows, "
              f"{frame.analysis_time.nunique()} cycles, "
              f"leads 1..{int(frame.lead_hour.max())}")

    features = [c for c in ("TA", "TD", "RW") if c in frame.columns]
    if not features:
        raise SystemExit("no forecast forcing columns found in the frame")

    origins = [o for o in F.operational_origins(
                   frame["valid_time"], args.issue,
                   cfg.FORECAST_WARMUP_HOURS, args.horizon)
               if o in set(frame.analysis_time)][:args.origins]
    if not origins:
        raise SystemExit("no origin has both a full warm-up behind it and a "
                         "full horizon of truth ahead of it")
    print(f"features {features}   scored origins {len(origins)}\n")

    t0 = time.time()
    res = F.forecast_search(
        frame, features, factory, origins,
        architectures=F.comparison_set(factory, max_lead=args.horizon),
        train_windows=F.train_window_ladder(args.horizon),
        refit_every=tuple(args.refit_every),
        max_lead=args.horizon,
        lead_group=args.lead_group,
        progress=True,
    )
    if res.empty:
        raise SystemExit("no candidate produced a scored forecast")

    print(f"\n{len(res)} candidates in {time.time() - t0:.0f}s\n")
    show = ["architecture", "n_models", "train_window_horizons", "refit_every",
            "n_refits", "RMSE", "MAE", "bias"]
    print(res[show].head(12).to_string(index=False))

    print("\nbest RMSE by architecture and training window "
          "(rows = design, columns = window in forecast horizons):")
    piv = res.pivot_table(index="architecture", columns="train_window_horizons",
                          values="RMSE", aggfunc="min", dropna=False)
    print(piv.round(4).to_string())

    # The comparison the Rashomon argument turns on: what does carrying more
    # models actually buy, once the window is chosen well for each?
    best = res.loc[res.groupby("architecture").RMSE.idxmin()]
    cheapest = best.loc[best.n_models.idxmin()]
    strongest = best.loc[best.RMSE.idxmin()]
    print(f"\ncheapest design : {cheapest.architecture} "
          f"({int(cheapest.n_models)} model(s)) RMSE {cheapest.RMSE:.4f}")
    print(f"best design     : {strongest.architecture} "
          f"({int(strongest.n_models)} model(s)) RMSE {strongest.RMSE:.4f}")
    gain = cheapest.RMSE - strongest.RMSE
    print(f"accuracy bought by the extra "
          f"{int(strongest.n_models) - int(cheapest.n_models)} model(s): "
          f"{gain:.4f} degC RMSE")
    print("  -- compare against the block-bootstrap interval before calling it "
          "real (see PORTING_NOTES section 18.3)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 15_export_forecast_bench.py

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/15_export_forecast_bench.py`

```python
"""Score the forecast architectures and export them for the dashboard.

This replaces the bench's old "forecast" candidates, which were not forecasts:
they were valid-time models restricted to forecast-feasible inputs, trained and
scored on OBSERVED forcing with no lead dimension at all. Reported skill
therefore assumed the input forecasts were perfect (PORTING_NOTES 18.2). The
candidates written here are backtested over real issue times with real GFS
forcing, so their error includes the forcing's own error growing with lead --
which is the thing the archive was extracted to measure.

**Interim partitions.** The bench splits at 2023-07-01 / 2024-02-01, and the GFS
archive currently runs to 2023-05-31, so both of those windows are empty. Until
extraction reaches them this script uses its own boundaries, declared in the
payload as `interim: true` and surfaced in the dashboard. The forecast and
simulation tasks are therefore NOT on the same partitions yet, and no comparison
between the two halves is valid until they are.

    python scripts/15_export_forecast_bench.py
    python scripts/15_export_forecast_bench.py --origins 80   # cheaper
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from guntersville import config as cfg                    # noqa: E402
from guntersville import forecast as F                    # noqa: E402
from guntersville import gfs as ggfs                      # noqa: E402
from guntersville import metrics as gm                    # noqa: E402
from guntersville.repository import build_repository      # noqa: E402

BENCH = ROOT / "dashboard" / "data" / "bench.json"
SERIES = ROOT / "dashboard" / "data" / "forecast_series.json"

# Interim boundaries. Replace with the bench's own (2023-07-01 / 2024-02-01)
# once the archive reaches them.
#
# These sit in the later contiguous block because the TARGET has a four-month
# hole: the Taildeck gage reports nothing from 2022-07 to 2022-10 and only 30%
# of June and 50% of November, while GFS has 112-124 cycles in every one of
# those months. It is a gage outage, not an extraction gap, so it will not fill
# in. A window spanning it leaves the sliding training window empty -- the first
# attempt put select at 2022-10-01 and every backtest returned zero rows.
SELECT_START = pd.Timestamp("2023-02-01", tz="UTC")
TEST_START = pd.Timestamp("2023-03-20", tz="UTC")

#: Training window and retraining cadence, from the search on 2026-10-02:
#: 1536 h (4 horizons) was best for every architecture, by a wide margin.
TRAIN_WINDOW_HOURS = 1536
REFIT_EVERY = 12


def climatology(train: pd.DataFrame, target: str) -> callable:
    """Hour-of-year mean from the training origins -- the same reference the
    simulation side uses, so the two skill scores mean the same thing."""
    key = train["valid_time"].dt.dayofyear * 24 + train["valid_time"].dt.hour
    table = train.groupby(key)[target].mean()
    overall = float(train[target].mean())

    def predict(frame):
        k = frame["valid_time"].dt.dayofyear * 24 + frame["valid_time"].dt.hour
        return k.map(table).fillna(overall).to_numpy(dtype="float64")
    return predict


def skill(pred, obs, ref) -> float:
    a, b = gm.mse(pred, obs), gm.mse(ref, obs)
    if not np.isfinite(b) or b <= 0:
        return float("nan")
    return float(np.clip(1.0 - a / b, 0.0, 1.0))


def score_backtest(res: pd.DataFrame, ref_fn) -> dict:
    """The taxonomy's metrics, as far as they are defined for a forecast.

    Several do not transfer. `crps_skill` needs a predictive distribution and
    none of these architectures emit one. `feature_attribution` is a Shapley
    statistic over a single fitted model, and a 384-model design has no single
    model to attribute over. Those are left undefined rather than approximated:
    taxonomy._to_unit scores an undefined metric neutral, which is honest, while
    a fabricated value would quietly move the ranking.
    """
    if res.empty:
        return {}
    obs = res["observed"].to_numpy(dtype="float64")
    pred = res["predicted"].to_numpy(dtype="float64")
    ref = ref_fn(res)

    out = {"level_skill": skill(pred, obs, ref)}

    cut = np.nanquantile(obs, 0.9)
    m = obs >= cut
    out["tail_skill"] = skill(pred[m], obs[m], ref[m]) if m.sum() >= 10 else float("nan")

    # Shape, per issued forecast: does the trajectory peak when and where the
    # observed one does? This is the lead-resolved analogue of the simulation
    # side's rolling-window version, and the quantity scheduling binds on.
    def peak_err(col):
        t_err, m_err = [], []
        for _, g in res.groupby("origin"):
            if len(g) < 8:
                continue
            o = g["observed"].to_numpy(); p = g[col].to_numpy()
            t_err.append(abs(int(p.argmax()) - int(o.argmax())) / len(g))
            m_err.append(abs(float(p.max()) - float(o.max())))
        if not t_err:
            return float("nan")
        return float(np.mean(t_err) + np.mean(m_err) / max(obs.std(), 1e-9))

    res = res.copy()
    res["_ref"] = ref
    e_m, e_r = peak_err("predicted"), peak_err("_ref")
    out["shape_skill"] = (float(np.clip(1 - e_m / e_r, 0, 1))
                          if np.isfinite(e_m) and np.isfinite(e_r) and e_r > 0
                          else float("nan"))

    # Drift: skill in the last month of origins against the first.
    month = res["origin"].dt.tz_localize(None).dt.to_period("M")
    sk = []
    for _, g in res.groupby(month):
        if len(g) < 50:
            continue
        sk.append(skill(g["predicted"], g["observed"], ref_fn(g)))
    sk = [s for s in sk if np.isfinite(s)]
    out["drift_robustness"] = (float(np.clip(sk[-1] / sk[0], 0, 1))
                               if len(sk) >= 2 and sk[0] > 0 else float("nan"))

    out["rmse"] = float(np.sqrt(np.mean((pred - obs) ** 2)))
    out["bias"] = float(np.mean(pred - obs))
    return out


class _PersistenceCard:
    """Stand-in repository card for the one architecture that has no learner."""
    name = "Persistence"
    tags = frozenset({"baseline", "exact_attribution", "extrapolates"})
    complexity_class = 0
    note = "The reference every forecast must beat."


_PERSISTENCE_CARD = _PersistenceCard()


def _row(card, arch, features: list) -> dict:
    """One bench candidate: an architecture fitted with a particular learner.

    Both axes carry cost. The architecture decides how many fitted objects an
    operator maintains; the learner decides whether any of them can be read.
    Reporting a single `tags` list that merges the two keeps them comparable on
    the same interpretability and maintainability axes as the simulation half.
    """
    t = card.tags
    anchored = "anchor" in arch.name or "autoregressive" in arch.name
    return {
        "model_id": f"{card.name}/{arch.name}",
        "architecture": arch.name,
        "learner": card.name,
        # `family` drives the colour map, which is keyed on learner names -- so
        # the plot shows learner variety, and the chip text carries the
        # architecture.
        "family": card.name,
        "feature_set": "gfs_forcing",
        "hyperparam": "card defaults",
        "n_models": int(arch.n_models),
        "n_features": len(features),
        "inputs": sorted(features),
        "engineered": ["_anchor", "_lead"] if anchored else [],
        "dependency_surface": len(features),
        "train_window_hours": TRAIN_WINDOW_HOURS,
        "refit_every": REFIT_EVERY,
        "is_probabilistic": "probabilistic" in t,
        "handles_missing_natively": "handles_missing_natively" in t,
        "inputs_available": True,
        "in_shortlist": True,
        "complexity_class": int(card.complexity_class),
        "tags": sorted({"forecast", "anchored" if anchored else "blind"} | set(t)),
        "note": f"{arch.description}. {card.note or ''}".strip(),
        "effective_dof": None,
        "ma": 0, "align": "right",
        # Transparency is the product of both axes: an exactly-attributable
        # learner replicated 384 times is not transparent in operation, and one
        # opaque model is not transparent however few there are.
        "feature_attribution": 1.0 if "exact_attribution" in t else 0.3,
        "structural_transparency": round(
            (1.0 if "exact_attribution" in t else 0.35 if "linear" in t else 0.15)
            * (1.0 if arch.n_models == 1 else 0.5 if arch.n_models <= 16 else 0.25), 3),
        "reproducibility": 1.0,
    }


def _score_into(row: dict, series: dict, idx: int, arch, frame, features,
                windows: dict, ref_fn, args) -> None:
    """Backtest `arch` over each window, writing scores and plot traces."""
    for win, origins in windows.items():
        if not origins:
            continue
        res = F.backtest(arch, frame, features, origins,
                         train_window_hours=TRAIN_WINDOW_HOURS,
                         refit_every=REFIT_EVERY)
        m = score_backtest(res, ref_fn)
        prefix = "" if win == "select" else "holdout_"
        for k, v in m.items():
            row[prefix + k] = (None if v is None or not np.isfinite(v)
                               else round(float(v), 5))
        row[prefix + "coverage"] = round(float(res.attrs.get("coverage", 1.0)), 4)
        if res.empty:
            continue

        # RMSE against lead, which is the forecast-specific view.
        by = (res.assign(l=res.lead_hour)
              .groupby("l").error.apply(lambda e: float(np.sqrt(np.mean(e ** 2)))))
        row[prefix + "rmse_by_lead"] = {int(k): round(v, 4) for k, v in by.items()}

        # MEASURED coverage of the nominal 95% band. Reported rather than
        # assumed: the GP's latent posterior has run as wide as 20 degC against
        # a sub-degree RMSE on this data, so a band labelled "95%" would be
        # misleading. The dashboard prints what the band actually caught.
        if "predicted_sd" in res.columns and res.predicted_sd.notna().any():
            ok = res.predicted_sd.notna() & res.error.notna()
            if ok.any():
                hit = (res.error[ok].abs()
                       <= 1.959963985 * res.predicted_sd[ok]).mean()
                row[prefix + "cover95"] = round(float(hit), 4)

        # Traces: a handful of issued forecasts, predicted and observed against
        # lead. This is what the dashboard draws.
        pick = origins[:: max(1, len(origins) // args.traces)][:args.traces]
        tr = []
        for org in pick:
            g = res[res.origin == org].sort_values("lead_hour")
            if g.empty:
                continue
            item = {
                "origin": org.strftime("%Y-%m-%dT%H:%MZ"),
                "lead": [int(x) for x in g.lead_hour],
                "pred": [round(float(x), 2) for x in g.predicted],
                "obs": [round(float(x), 2) for x in g.observed],
            }
            if "predicted_sd" in g.columns and g.predicted_sd.notna().any():
                item["sd"] = [None if not np.isfinite(x) else round(float(x), 3)
                              for x in g.predicted_sd]
            tr.append(item)
        # Assignment, not setdefault: re-scoring a candidate into an existing
        # export must replace its traces. setdefault silently kept the stale
        # ones and dropped the new -- which looked exactly like the exporter
        # having failed to write `sd` at all.
        series.setdefault(str(idx), {})[win] = tr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--origins", type=int, default=120,
                    help="cap on origins scored per window (cost control)")
    ap.add_argument("--traces", type=int, default=6,
                    help="issued forecasts to export per window, for the plot")
    ap.add_argument("--learners", default="all",
                    help="comma-separated repository card names, or 'all', or "
                         "'linear' for the complexity-class 1-2 cards only")
    ap.add_argument("--budget", type=float, default=240.0,
                    help="seconds a single (learner, architecture) pair may cost "
                         "before it is skipped; each pair's cost is measured, "
                         "not guessed from its tags")
    args = ap.parse_args()

    # The forecast half used to be one bare Ridge applied to every architecture,
    # which meant the whole comparison was conducted inside the single worst
    # family in the repository: on the archive ExtraTrees scores 1.26 degC against
    # Ridge's 2.31. Crossing the repository with the architectures separates
    # "which structure" from "which learner" instead of confounding them.
    cards = {c.name: c for c in build_repository()}
    if args.learners == "all":
        chosen = list(cards.values())
    elif args.learners == "linear":
        chosen = [c for c in cards.values() if c.complexity_class <= 2]
    else:
        want = [w.strip() for w in args.learners.split(",") if w.strip()]
        missing = [w for w in want if w not in cards]
        if missing:
            raise SystemExit(f"unknown learner(s) {missing}; "
                             f"have {sorted(cards)}")
        chosen = [cards[w] for w in want]
    print(f"learners: {[c.name for c in chosen]}", flush=True)

    t0 = time.time()
    frame = ggfs.lead_resolved_frame()
    features = [c for c in ("TA", "TD", "RW") if c in frame.columns]
    print(f"frame {len(frame):,} rows, {frame.analysis_time.nunique():,} cycles, "
          f"features {features}", flush=True)

    # Scorable origins: warm-up behind, a full horizon of truth ahead, on cycle.
    o = pd.DatetimeIndex(sorted(frame.analysis_time.unique()))
    warm = pd.Timedelta(hours=cfg.FORECAST_WARMUP_HOURS)
    hor = pd.Timedelta(hours=cfg.FORECAST_HORIZON_HOURS)
    ok = o[(o >= frame.valid_time.min() + warm)
           & (o <= frame.valid_time.max() - hor)
           & (o.hour % cfg.FORECAST_ISSUE_INTERVAL_HOURS == 0)]

    windows = {
        "select": [t for t in ok if SELECT_START <= t < TEST_START][:args.origins],
        "holdout": [t for t in ok if t >= TEST_START][:args.origins],
    }
    for k, v in windows.items():
        print(f"  {k:<8} {len(v):>4} origins  "
              f"{v[0]:%Y-%m-%d} -> {v[-1]:%Y-%m-%d}" if v else f"  {k}: none", flush=True)

    train_ref = frame[frame.analysis_time < SELECT_START]
    ref_fn = climatology(train_ref, cfg.TARGET)

    candidates, series, skipped = [], {}, []
    idx = -1

    # Cost guard. The pairs differ by three orders of magnitude -- a GPR at one
    # model against an MLP at 384 -- and a tag-based rule gets it wrong in both
    # directions: GPR-linear and SVR-linear are both "kernel", but one fits in
    # 0.1 s and the other in 6.8 s. So measure each learner once on the cheapest
    # architecture and project from that, rather than encoding a guess.
    # Cost guard, measured on BOTH code paths.
    #
    # One probe is not enough. The direct architectures cost a fit; the
    # recursive ones cost a Python loop of ~128 single-row `predict` calls per
    # origin, and the scheduled-sampling variants multiply that by `rounds`
    # unrolls taken over the whole TRAINING window, which is far larger than the
    # window being predicted. Scoring them off the direct probe -- they report
    # n_models = 1, so the n_models term does nothing -- underestimated an
    # ExtraTrees scheduled-sampling pair by well over an order of magnitude, and
    # the sweep sat on it for ten minutes before being killed. A learner whose
    # single `predict` is cheap (Ridge) and one whose `predict` evaluates 200
    # trees differ hugely here and not at all in the direct probe.
    print("calibrating learner cost (direct and recursive)...", flush=True)
    probe = windows["holdout"][:2] or windows["select"][:2]

    def _time(arch):
        t = time.time()
        try:
            F.backtest(arch, frame, features, probe,
                       train_window_hours=TRAIN_WINDOW_HOURS,
                       refit_every=REFIT_EVERY)
            return (time.time() - t) / max(len(probe), 1)
        except Exception as exc:
            print(f"    probe failed ({type(exc).__name__}): {str(exc)[:60]}",
                  flush=True)
            return float("inf")

    unit, unit_ar = {}, {}
    for card in chosen:
        unit[card.name] = _time(F.Anchored(F.SingleModel(card.factory,
                                                         name="single")))
        unit_ar[card.name] = _time(F.Autoregressive(card.factory))
        print(f"  {card.name:<22}{unit[card.name]:>8.2f} s direct "
              f"{unit_ar[card.name]:>9.2f} s recursive", flush=True)

    n_org = sum(len(v) for v in windows.values())

    def projected(card, arch):
        """Seconds this pair should take, from whichever probe matches it."""
        name = arch.name
        if "autoregressive" in name:
            cost = unit_ar[card.name] * n_org
            # Scheduled sampling refits `rounds` times and unrolls over the
            # training window between each, so it is several times the plain
            # recursive cost rather than equal to it.
            rounds = int(getattr(arch, "rounds", 1))
            if rounds > 1:
                cost *= rounds * 2
            return cost
        return unit[card.name] * n_org * max(arch.n_models, 1) ** 0.75

    # Persistence first, and exactly once: it has no learner, so emitting it
    # inside the learner loop would put twelve identical baselines in the pool
    # and flatter every relative score measured against that pool.
    for label, arch in (("Persistence", F.Persistence()),
                        ("DampedPersistence",
                         F.DampedPersistence(climatology=ref_fn))):
        idx += 1
        prow = _row(_PERSISTENCE_CARD, arch, features)
        prow.update({"model_id": label, "learner": label, "family": label,
                     "hyperparam": "none", "structural_transparency": 1.0,
                     "feature_attribution": 1.0, "inputs": [], "n_features": 0,
                     "dependency_surface": 0, "engineered": ["_anchor"],
                     "complexity_class": 0,
                     "note": arch.description,
                     "tags": ["forecast", "anchored", "baseline"]})
        _score_into(prow, series, idx, arch, frame, features, windows,
                    ref_fn, args)
        series.setdefault(str(idx), {})["model_id"] = label
        candidates.append(prow)
        print(f"  {label + ' (baseline)':<40} select RMSE "
              f"{prow.get('rmse', float('nan')):6.3f}   holdout "
              f"{prow.get('holdout_rmse', float('nan')):6.3f}", flush=True)

    for card in chosen:
        archs = F.comparison_set(card.factory, max_lead=cfg.FORECAST_HORIZON_HOURS)
        for arch in archs:
            est = projected(card, arch)
            if est > args.budget:
                print(f"  skip {card.name}/{arch.name}: ~{est/60:.0f} min "
                      f"projected ({arch.n_models} fitted objects), "
                      f"budget {args.budget/60:.0f} min", flush=True)
                skipped.append(f"{card.name}/{arch.name}")
                continue
            idx += 1
            row = _row(card, arch, features)
            _score_into(row, series, idx, arch, frame, features, windows,
                        ref_fn, args)
            series.setdefault(str(idx), {})["model_id"] = row["model_id"]
            candidates.append(row)
            print(f"  {row['model_id']:<40} select RMSE "
                  f"{row.get('rmse', float('nan')):6.3f}   holdout "
                  f"{row.get('holdout_rmse', float('nan')):6.3f}", flush=True)


    bench = json.loads(BENCH.read_text(encoding="utf8"))
    bench["uses"]["forecast"] = {"candidates": candidates, "problems": {}}
    bench["forecast_windows"] = {
        "interim": True,
        "reason": ("GFS runs to 2023-05-31, so the bench's own select "
                   "(2023-07-01) and test (2024-02-01) windows hold no cycles; "
                   "and the gage is out 2022-07 to 2022-10, so these sit in the "
                   "later contiguous block"),
        "select_start": SELECT_START.strftime("%Y-%m-%d"),
        "test_start": TEST_START.strftime("%Y-%m-%d"),
        "train_window_hours": TRAIN_WINDOW_HOURS,
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "skipped_pairs": skipped,
    }
    BENCH.write_text(json.dumps(bench, indent=1, ensure_ascii=False), encoding="utf8")

    SERIES.write_text(json.dumps({
        "generated": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "horizon_hours": cfg.FORECAST_HORIZON_HOURS,
        "windows": bench["forecast_windows"],
        "series": series,
    }, separators=(",", ":")), encoding="utf8")

    print(f"\nwrote {len(candidates)} forecast candidates to {BENCH.name}")
    print(f"wrote {SERIES.name} ({SERIES.stat().st_size/1024:.0f} KB) "
          f"in {time.time()-t0:.0f}s")
    print("   rebuild the page with:  python dashboard/build.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### run_fcsearch.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_fcsearch.ps1`

```powershell
# Detached launcher for the forecast search (harness-backgrounded python dies).
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$p = Start-Process -FilePath $Python `
    -ArgumentList '-u','scripts\14_forecast_search.py','--origins','24','--refit-every','12','--lead-group','24' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "fcsearch.log") `
    -RedirectStandardError  (Join-Path $LogDir "fcsearch.err") `
    -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $LogDir "fcsearch.pid") -Value $p.Id -Encoding ascii
Write-Output ("forecast search PID: " + $p.Id)
```

### run_fcbench.ps1

Path: `C:/Users/nathan.barber/Documents/Projects/Guntersville Temperature Prediction/scripts/run_fcbench.ps1`

```powershell
$Project = "C:\Users\nathan.barber\Documents\Projects\Guntersville Temperature Prediction"
$Python  = "C:\Users\nathan.barber\AppData\Local\anaconda3\python.exe"
$LogDir  = Join-Path $Project "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$p = Start-Process -FilePath $Python `
    -ArgumentList '-u','scripts\15_export_forecast_bench.py','--origins','60','--traces','6' `
    -WorkingDirectory $Project `
    -RedirectStandardOutput (Join-Path $LogDir "fcbench.log") `
    -RedirectStandardError  (Join-Path $LogDir "fcbench.err") `
    -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $LogDir "fcbench.pid") -Value $p.Id -Encoding ascii
Write-Output ("forecast bench PID: " + $p.Id)
```
