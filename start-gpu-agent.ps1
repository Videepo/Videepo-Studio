param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8190
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RepoRoot "backend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"
$TokenFile = Join-Path $RepoRoot "data\secrets\gpu_agent.token"

# Load optional .env without clobbering explicit environment variables
$DotEnv = Join-Path $RepoRoot ".env"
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

if (-not (Test-Path $PythonExe)) {
    throw "Backend virtual environment not found at $PythonExe"
}

if (-not $env:VIDEEPO_GPU_AGENT_TOKEN -and (Test-Path $TokenFile)) {
    $env:VIDEEPO_GPU_AGENT_TOKEN = (Get-Content -LiteralPath $TokenFile -Raw).Trim()
}

if (-not $env:VIDEEPO_GPU_AGENT_TOKEN) {
    throw "VIDEEPO_GPU_AGENT_TOKEN is not set and $TokenFile was not found."
}

if (-not $env:VIDEEPO_BLENDER_BIN -and -not $env:VIDEEPO_TOOLS_DIR) {
    $LocalTools = Join-Path $RepoRoot "data\tools"
    if (Test-Path $LocalTools) { $env:VIDEEPO_TOOLS_DIR = $LocalTools }
}

Push-Location $BackendDir
try {
    Write-Host "Starting Videepo Windows GPU Agent on ${BindHost}:${Port} (token loaded, length=$($env:VIDEEPO_GPU_AGENT_TOKEN.Length))..." -ForegroundColor Cyan
    & $PythonExe -m uvicorn gpu_agent:app --host $BindHost --port $Port
} finally {
    Pop-Location
}
