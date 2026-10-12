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
