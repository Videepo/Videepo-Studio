param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8190
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RepoRoot "backend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"
$TokenFile = Join-Path $RepoRoot "data\secrets\gpu_agent.token"

if (-not (Test-Path $PythonExe)) {
    throw "Backend virtual environment not found at $PythonExe"
}

if (-not $env:VIDEEPO_GPU_AGENT_TOKEN -and (Test-Path $TokenFile)) {
    $env:VIDEEPO_GPU_AGENT_TOKEN = (Get-Content -LiteralPath $TokenFile -Raw).Trim()
}

if (-not $env:VIDEEPO_GPU_AGENT_TOKEN) {
    throw "VIDEEPO_GPU_AGENT_TOKEN is not set and $TokenFile was not found."
}

Push-Location $BackendDir
try {
    Write-Host "Starting Videepo Windows GPU Agent on ${BindHost}:${Port} (token loaded, length=$($env:VIDEEPO_GPU_AGENT_TOKEN.Length))..." -ForegroundColor Cyan
    & $PythonExe -m uvicorn gpu_agent:app --host $BindHost --port $Port
} finally {
    Pop-Location
}
