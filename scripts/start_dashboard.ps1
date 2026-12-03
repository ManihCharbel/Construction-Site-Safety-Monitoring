# Start the hub and officer dashboard on this Windows computer so a Pi on the same Wi-Fi can send alerts.
#   powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1
$project = Split-Path $PSScriptRoot -Parent
Set-Location $project
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "First run: creating the Python environment..." -ForegroundColor Cyan
    py -3.11 -m venv .venv
    if (-not $?) { python -m venv .venv }
    & .\.venv\Scripts\python.exe -m pip install -q -e .
}
$ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
       Where-Object { $_.InterfaceAlias -match "Wi-?Fi|Wireless|WLAN" -and $_.IPAddress -notlike "169.254*" } |
       Select-Object -First 1).IPAddress
if (-not $ip) { $ip = "127.0.0.1" }
$env:SITE_SAFETY_DATA = Join-Path $project "data\hub"
$env:SITE_SAFETY_PUBLIC_URL = "http://${ip}:8000"
Write-Host ""
Write-Host "Dashboard:       http://${ip}:8000/site" -ForegroundColor Green
Write-Host "On the Pi, run:  ./scripts/pi_demo.sh $ip <video.mp4>" -ForegroundColor Yellow
Write-Host "Stop with Ctrl+C"
Write-Host ""
& .\.venv\Scripts\python.exe -m uvicorn site_server.app:app --host 0.0.0.0 --port 8000
