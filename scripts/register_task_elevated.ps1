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
