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

$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)

# The store and the logs follow the DATA root, not the code root. They are
# the same folder unless RASHOMON_DATA_ROOT says otherwise.
. (Join-Path $PSScriptRoot "_data_root.ps1")
$DataRoot = Get-DataRoot -RepoRoot $Project
# Python to run with. $env:PYTHON overrides; otherwise whatever `python`
# resolves to on PATH. This was an absolute path on one machine, which
# works for exactly one person and publishes their username to everyone
# who clones the repository.
$Python  = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
$LogDir  = Join-Path $DataRoot "logs"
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
        "--base-dir `"$DataRoot\data\weather`"",
        "--parallel",
        "--days-per-chunk 7",
        "--on-exist skip"
    ) -join " "

    # Absolute, and under its CURRENT name. Commit a7fae84 moved this out
    # of the repository root and renamed it; the launcher was not updated,
    # so every pass from 2026-11-27 died instantly on "No such file or
    # directory" while still logging "pass done" and an exit code. Quoted
    # and absolute because the pass runs with no guaranteed cwd.
    $Retrieve = Join-Path $Project "scripts\00_retrieve_gfs_forecast.py"
    if (-not (Test-Path -LiteralPath $Retrieve)) {
        throw "GFS extraction script not found at $Retrieve"
    }
    $cmd = "`"$Python`" `"$Retrieve`" $args > `"$log`" 2>&1"
    & cmd.exe /c $cmd
    $code = $LASTEXITCODE

    $wrote      = @(Select-String -Path $log -Pattern "Wrote "        -SimpleMatch -ErrorAction SilentlyContinue).Count
    $incomplete = @(Select-String -Path $log -Pattern "INCOMPLETE"    -SimpleMatch -ErrorAction SilentlyContinue).Count
    $missing    = @(Select-String -Path $log -Pattern "not available" -SimpleMatch -ErrorAction SilentlyContinue).Count
    $files      = @(Get-ChildItem (Join-Path $DataRoot "data\weather\gfs") -Recurse -Filter "*.parquet" -ErrorAction SilentlyContinue).Count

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
