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

$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)

# Logs follow the DATA root so the pass history stays in one place when
# code and data live in separate folders.
. (Join-Path $PSScriptRoot "_data_root.ps1")
$DataRoot = Get-DataRoot -RepoRoot $Project
$Pass    = Join-Path $Project "scripts\run_gfs_pass.ps1"
$LogDir  = Join-Path $DataRoot "logs"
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
