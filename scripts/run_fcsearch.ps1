# Detached launcher for the forecast search (harness-backgrounded python dies).
$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)
# Python to run with. $env:PYTHON overrides; otherwise whatever `python`
# resolves to on PATH. This was an absolute path on one machine, which
# works for exactly one person and publishes their username to everyone
# who clones the repository.
$Python  = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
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
