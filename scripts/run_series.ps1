# Detached launcher for the series export. Harness-backgrounded python runs of
# these long scripts have died silently after their first header; a detached
# process with its own console does not.
$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)
# Python to run with. $env:PYTHON overrides; otherwise whatever `python`
# resolves to on PATH. This was an absolute path on one machine, which
# works for exactly one person and publishes their username to everyone
# who clones the repository.
$Python  = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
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
