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
