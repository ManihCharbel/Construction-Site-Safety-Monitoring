# Start the hub and officer dashboard on this Windows computer, with "Test a video" when the models
# are present. A Pi on the same Wi-Fi can send alerts to it at the same time.
#   powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1
$project = Split-Path $PSScriptRoot -Parent
Set-Location $project
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "First run: creating the Python environment..." -ForegroundColor Cyan
    py -3.11 -m venv .venv
    if (-not $?) { python -m venv .venv }
}
& $python -c "import onnxruntime, ncnn, imageio_ffmpeg, site_server" 2>$null
if (-not $?) {
    Write-Host "Installing the Python packages (first run only)..." -ForegroundColor Cyan
    & $python -m pip install -q -e ".[demo]"
}
$ip = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
       Where-Object { $_.InterfaceAlias -match "Wi-?Fi|Wireless|WLAN" -and $_.IPAddress -notlike "169.254*" } |
       Select-Object -First 1).IPAddress
if (-not $ip) { $ip = "127.0.0.1" }
$env:SITE_SAFETY_PUBLIC_URL = "http://${ip}:8000"
$models = (Test-Path "weights\detector\export\yoloe26n_v2_800_ncnn_model\model.ncnn.param") -and (Test-Path "weights\ppe\chd.onnx")

Write-Host ""
Write-Host "Dashboard:       http://${ip}:8000/site" -ForegroundColor Green
Write-Host "On the Pi, run:  ./scripts/pi_demo_native.sh $ip <video.mp4>" -ForegroundColor Yellow
if (-not $models) {
    Write-Host "Test a video is off: models missing. Get them with: $python -m scripts.fetch_release --only node" -ForegroundColor DarkYellow
}
Write-Host "Stop with Ctrl+C"
Write-Host ""
if ($models) {
    & $python -m demo --host 0.0.0.0 --hub-data data\hub --no-browser
} else {
    $env:SITE_SAFETY_DATA = Join-Path $project "data\hub"
    & $python -m uvicorn site_server.app:app --host 0.0.0.0 --port 8000
}
