Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  WorldForge Studio 2.0 Launch" -ForegroundColor Cyan
Write-Host "  MuJoCo 3.17 Physics + Baseten meta-models/muse-spark-open-1026" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$root = $PSScriptRoot
$python = "$root\.venv\Scripts\python.exe"
$frontendDir = "$root\frontend"

if (-not (Test-Path $python)) {
    Write-Host "ERROR: Virtual environment Python not found at $python" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "$frontendDir\node_modules")) {
    Write-Host "ERROR: frontend\node_modules not found. Run 'cd frontend; npm install' first." -ForegroundColor Red
    exit 1
}

$backend = $null
$frontend = $null

try {
    Write-Host "[1/2] Launching FastAPI backend on http://localhost:8000 ..." -ForegroundColor Green
    $backend = Start-Process -FilePath $python `
        -ArgumentList "-m", "uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "src", "--reload-dir", "configs" `
        -WorkingDirectory $root -PassThru

    Start-Sleep -Seconds 2
    if ($backend.HasExited) {
        Write-Host "ERROR: FastAPI backend exited prematurely (exit code $($backend.ExitCode))." -ForegroundColor Red
        exit 1
    }

    Write-Host "[2/2] Launching Vite React frontend on http://localhost:5173 ..." -ForegroundColor Green
    $frontend = Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev" `
        -WorkingDirectory $frontendDir -PassThru

    Start-Sleep -Seconds 2
    if ($frontend.HasExited) {
        Write-Host "ERROR: Vite frontend exited prematurely (exit code $($frontend.ExitCode))." -ForegroundColor Red
        exit 1
    }

    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  WorldForge Studio is LIVE!" -ForegroundColor Yellow
    Write-Host "  Frontend:    http://localhost:5173" -ForegroundColor Green
    Write-Host "  Backend API: http://localhost:8000/docs" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "Press Ctrl+C or close the terminal to stop."

    while (-not $backend.HasExited -and -not $frontend.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    Write-Host "`nStopping WorldForge Studio processes..." -ForegroundColor Yellow
    if ($frontend -and -not $frontend.HasExited) {
        & taskkill /PID $frontend.Id /T /F 2>$null | Out-Null
    }
    if ($backend -and -not $backend.HasExited) {
        & taskkill /PID $backend.Id /T /F 2>$null | Out-Null
    }
}
