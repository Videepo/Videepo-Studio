<#
.SYNOPSIS
    Launch the Videepo Studio backend (FastAPI) and frontend (Vite) using portable `.env` settings.
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Load optional .env without clobbering explicit environment variables
$DotEnv = Join-Path $Root ".env"
if (Test-Path $DotEnv) {
    foreach ($rawLine in Get-Content -LiteralPath $DotEnv) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
        $idx = $line.IndexOf("=")
        $k = $line.Substring(0, $idx).Trim()
        $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        if ($k -and -not [Environment]::GetEnvironmentVariable($k)) {
            [Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

$DataRoot = if ($env:VIDEEPO_DATA_ROOT) { $env:VIDEEPO_DATA_ROOT } else { Join-Path $Root "data" }
$CacheRoot = if ($env:VIDEEPO_CACHE_ROOT) { $env:VIDEEPO_CACHE_ROOT } else { Join-Path $DataRoot "cache" }
$VideepoTemp = Join-Path $DataRoot "tmp"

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

$BackendPython = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $BackendPython)) {
    Write-Error "Backend venv not found at $BackendPython. Run: .\scripts\setup-videepo.ps1"
    exit 1
}

$HostBind = if ($env:VIDEEPO_HOST) { $env:VIDEEPO_HOST } else { "127.0.0.1" }
$PortBind = if ($env:VIDEEPO_PORT) { $env:VIDEEPO_PORT } else { "8788" }
$ComfyUrl = if ($env:VIDEEPO_COMFY_URL) { $env:VIDEEPO_COMFY_URL } else { "http://127.0.0.1:8189" }
$VisionUrl = if ($env:VIDEEPO_VISION_URL) { $env:VIDEEPO_VISION_URL } else { "http://127.0.0.1:11434" }

# Quick non-blocking Vision endpoint status probe (supports both Ollama and vLLM)
Write-Host "Checking Vision VLM endpoint ($VisionUrl) ..." -ForegroundColor Blue
try {
    $m = Invoke-RestMethod -Uri "$($VisionUrl.TrimEnd('/'))/v1/models" -TimeoutSec 2
    $ids = ($m.data | ForEach-Object { $_.id }) -join ", "
    Write-Host "  Vision VLM online: $ids" -ForegroundColor DarkCyan
} catch {
    $vllmState = docker inspect -f "{{.State.Running}}" ($env:VIDEEPO_VLLM_VISION_CONTAINER ?? "videepo-vision-vllm") 2>$null
    if ($vllmState -eq "false") {
        Write-Host "  Managed vLLM container is parked (0 MB VRAM; wakes automatically on analysis)." -ForegroundColor DarkGray
    } else {
        Write-Host "  Vision VLM offline (optional; run 'backend\.venv\Scripts\python.exe -m app.doctor' for tier setup)." -ForegroundColor Yellow
    }
}

Write-Host "Starting Videepo Backend on http://${HostBind}:${PortBind} ..." -ForegroundColor Cyan
$be = Start-Process -FilePath $BackendPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", $HostBind, "--port", $PortBind `
    -WorkingDirectory (Join-Path $Root "backend") `
    -PassThru

Write-Host "Starting Videepo Frontend on http://127.0.0.1:5178 ..." -ForegroundColor Magenta
$fe = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory (Join-Path $Root "frontend") `
    -PassThru

Write-Host ""
Write-Host "Videepo Studio is launching!" -ForegroundColor Green
Write-Host "  UI:      http://127.0.0.1:5178"
Write-Host "  API:     http://${HostBind}:${PortBind}/docs"
Write-Host "  ComfyUI: $ComfyUrl"
Write-Host "Press Ctrl+C to stop both services."

try {
    Wait-Process -Id $be.Id, $fe.Id
} finally {
    if (-not $be.HasExited) { Stop-Process -Id $be.Id -Force -ErrorAction SilentlyContinue }
    if (-not $fe.HasExited) { Stop-Process -Id $fe.Id -Force -ErrorAction SilentlyContinue }
}
