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
