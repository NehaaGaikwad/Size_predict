# Starts the VisionFit backend and frontend, each in its own window.
# Usage:  powershell -ExecutionPolicy Bypass -File .\start.ps1
# Stop:   press Ctrl+C in each window, or close it.
param([switch]$NoBrowser)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) { throw "Python environment missing. Follow 'Installation' in LOCAL_SETUP.md." }
if (-not (Test-Path (Join-Path $root "frontend\node_modules"))) { throw "Frontend packages missing. Run 'npm ci' in the frontend folder." }

foreach ($port in 8000, 5173) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Is VisionFit already running?"
    }
}

Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", "& '.\.venv\Scripts\python.exe' server.py"
Start-Process powershell -WorkingDirectory (Join-Path $root "frontend") -ArgumentList "-NoExit", "-Command", "npm.cmd run dev -- --port 5173 --strictPort"

Write-Host "Waiting for the backend and frontend (loading the model takes 1-3 minutes)..."
$deadline = (Get-Date).AddSeconds(600)
while ($true) {
    try {
        $status = Invoke-RestMethod "http://127.0.0.1:8000/" -TimeoutSec 2
        Invoke-WebRequest "http://localhost:5173/" -UseBasicParsing -TimeoutSec 2 | Out-Null
        break
    } catch {
        if ((Get-Date) -gt $deadline) { throw "Timed out. Check the two new windows for errors." }
        Start-Sleep -Seconds 1
    }
}

if (-not $status.model_loaded) {
    Write-Warning "No trained model is loaded: photos are checked, but NO measurements or sizes will be produced. See LOCAL_SETUP.md."
}
Write-Host "Website: http://localhost:5173   API docs: http://127.0.0.1:8000/docs"
if (-not $NoBrowser) { Start-Process "http://localhost:5173" }
