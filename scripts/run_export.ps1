# Launch the candidate export as a detached process.
#
# Run through the Bash tool's background mechanism it died three times in a row
# after printing only its first header -- no traceback, no Windows error event,
# 16 GB of RAM free. A detached process with its own console survives, which is
# the same reason the GFS supervisor is launched this way.
$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)
# Python to run with. $env:PYTHON overrides; otherwise whatever `python`
# resolves to on PATH. This was an absolute path on one machine, which
# works for exactly one person and publishes their username to everyone
# who clones the repository.
$Python  = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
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
