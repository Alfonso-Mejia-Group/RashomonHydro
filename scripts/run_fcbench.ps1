$Project = Split-Path $PSScriptRoot -Parent  # repo root (this script lives in scripts\)
# Python to run with. $env:PYTHON overrides; otherwise whatever `python`
# resolves to on PATH. This was an absolute path on one machine, which
# works for exactly one person and publishes their username to everyone
# who clones the repository.
$Python  = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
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
