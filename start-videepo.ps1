<#
.SYNOPSIS
    Launch the Videepo backend (FastAPI on 127.0.0.1:8788) and frontend (Vite on 127.0.0.1:5178).
#>
param(
    [int]$BackendPort = 8788,
    [int]$FrontendPort = 5178
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Portable local cache & temp directories inside data/ (overridable via standard env vars)
$VideepoTemp = Join-Path $Root "data\tmp"
$CacheRoot = Join-Path $Root "data\cache"
New-Item -ItemType Directory -Force -Path `
    (Join-Path $CacheRoot "huggingface"), `
    (Join-Path $CacheRoot "torch"), `
    (Join-Path $CacheRoot "pip"), `
    (Join-Path $CacheRoot "npm"), `
    $VideepoTemp | Out-Null

if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $CacheRoot "huggingface" }
if (-not $env:TORCH_HOME) { $env:TORCH_HOME = Join-Path $CacheRoot "torch" }
if (-not $env:PIP_CACHE_DIR) { $env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip" }
if (-not $env:NPM_CONFIG_CACHE) { $env:NPM_CONFIG_CACHE = Join-Path $CacheRoot "npm" }
$env:TEMP = $VideepoTemp
$env:TMP = $VideepoTemp
$env:VIDEEPO_PORT = "$BackendPort"
$env:VIDEEPO_FRONTEND_ORIGIN = "http://127.0.0.1:$FrontendPort"

$BackendPython = Join-Path $Root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $BackendPython)) {
    Write-Error "Backend venv not found at $BackendPython. Run: python -m venv backend\.venv && backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt"
    exit 1
}

Write-Host "Checking Videepo Vision container (vLLM NVFP4 on 127.0.0.1:11434) ..." -ForegroundColor Blue
$vllmState = docker inspect -f "{{.State.Running}}" videepo-vision-vllm 2>$null
if ($vllmState -eq "true") {
    Write-Host "  videepo-vision-vllm is running (wakes/parks automatically per analysis batch)." -ForegroundColor DarkCyan
} elseif ($vllmState -eq "false") {
    Write-Host "  videepo-vision-vllm is parked (0 MB VRAM; auto-wakes on next analysis run)." -ForegroundColor DarkGray
} else {
    Write-Host "  videepo-vision-vllm not created yet (optional). Run scripts\manage-vllm-vision.ps1 -Action up" -ForegroundColor Yellow
}

Write-Host "Starting Videepo Backend on http://127.0.0.1:$BackendPort ..." -ForegroundColor Cyan
$be = Start-Process -FilePath $BackendPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort" `
    -WorkingDirectory (Join-Path $Root "backend") `
    -PassThru

Write-Host "Starting Videepo Frontend on http://127.0.0.1:$FrontendPort ..." -ForegroundColor Magenta
$fe = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--port", "$FrontendPort" `
    -WorkingDirectory (Join-Path $Root "frontend") `
    -PassThru

Write-Host ""
Write-Host "Videepo Studio is launching!" -ForegroundColor Green
Write-Host "  UI:      http://127.0.0.1:$FrontendPort"
Write-Host "  API:     http://127.0.0.1:$BackendPort/docs"
Write-Host "  ComfyUI: http://127.0.0.1:8189"
Write-Host "Press Ctrl+C to stop both services."

try {
    Wait-Process -Id $be.Id, $fe.Id
} finally {
    if (-not $be.HasExited) { Stop-Process -Id $be.Id -Force -ErrorAction SilentlyContinue }
    if (-not $fe.HasExited) { Stop-Process -Id $fe.Id -Force -ErrorAction SilentlyContinue }
}
