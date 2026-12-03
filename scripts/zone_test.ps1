# Test restricted zones on a video: draw a zone on its first picture, then run the model with it.
# Alerts go to the dashboard running on this computer (start_dashboard.ps1).
#   powershell -ExecutionPolicy Bypass -File scripts\zone_test.ps1 C:\path\to\video.mp4 [zone-name]
param(
    [Parameter(Mandatory = $true)][string]$Video,
    [string]$ZoneName = "no-go-area"
)
$project = Split-Path $PSScriptRoot -Parent
Set-Location $project
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Video)) { Write-Host "Video not found: $Video" -ForegroundColor Red; exit 1 }
try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:8000/health | Out-Null }
catch { Write-Host "Start the dashboard first: scripts\start_dashboard.ps1" -ForegroundColor Red; exit 1 }
$env:FFMPEG_BINARY = (& $python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
New-Item -ItemType Directory -Force "configs\cameras", "data\zone-runs" | Out-Null
$zones = "configs\cameras\zonetest-$stamp.yaml"

Write-Host ""
Write-Host "STEP 1 - A window opens with the first picture of the video." -ForegroundColor Yellow
Write-Host "  Click the corners of the no-go area ON THE GROUND (at least 3 points)."
Write-Host "  'Undo point' removes the last click. Press 'Use selected points' when done."
& $python -m scripts.draw_zones $Video $zones --name $ZoneName --image-space --config configs\image_zones.yaml
if (-not $?) { Write-Host "No zone saved." -ForegroundColor Red; exit 1 }
Write-Host "Zone saved in $zones" -ForegroundColor Green

Write-Host ""
Write-Host "STEP 2 - Running the model with the zone. Watch the dashboard: http://localhost:8000/site" -ForegroundColor Yellow
Write-Host "  An alert 'In restricted zone' appears when a worker's feet stay inside the area (4 of 5 checks)."
& $python -m edge_camera.node --video $Video --config configs\image_zones.yaml `
    --camera-geometry $zones --camera-id zonetest --output data\zone-runs --new-run `
    --queue-dir data\zone-runs\queue --start-at (Get-Date).ToString("o") --hub-url http://127.0.0.1:8000
