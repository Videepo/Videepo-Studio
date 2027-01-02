param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "restart", "sleep", "wake", "status", "logs")]
    [string]$Action = "status",
    [int]$Tail = 60
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ComposeFile = Join-Path $PSScriptRoot "docker-compose.vision-vllm.yaml"
$BaseUrl = if ($env:VIDEEPO_VISION_URL) { $env:VIDEEPO_VISION_URL.TrimEnd("/") } else { "http://127.0.0.1:11434" }

# Load optional repo .env so VIDEEPO_VLLM_MODEL_DIR & VIDEEPO_VLLM_COMPILE_CACHE apply automatically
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

switch ($Action) {
    "start" {
        $CompileCache = if ($env:VIDEEPO_VLLM_COMPILE_CACHE) { $env:VIDEEPO_VLLM_COMPILE_CACHE } else { Join-Path $RepoRoot "data\cache\vllm-compile" }
        New-Item -ItemType Directory -Force -Path $CompileCache | Out-Null
        docker compose -f $ComposeFile up -d
        Write-Host "Started videepo-vision-vllm on $BaseUrl (model: qwen3-vl-32b-nvfp4)." -ForegroundColor Green
    }
    "stop" {
        docker compose -f $ComposeFile down
        Write-Host "Stopped videepo-vision-vllm." -ForegroundColor Yellow
    }
    "restart" {
        docker compose -f $ComposeFile down
        docker compose -f $ComposeFile up -d
        Write-Host "Restarted videepo-vision-vllm." -ForegroundColor Green
    }
    "sleep" {
        try {
            Invoke-RestMethod -Method Post -Uri "$BaseUrl/sleep?level=1" -TimeoutSec 10 | Out-Null
            Write-Host "vLLM entered Sleep Level 1 (GPU VRAM released)." -ForegroundColor Cyan
        } catch {
            docker stop videepo-vision-vllm | Out-Null
            Write-Host "Parked videepo-vision-vllm container (0 MB GPU VRAM)." -ForegroundColor Cyan
        }
    }
    "wake" {
        try {
            Invoke-RestMethod -Method Post -Uri "$BaseUrl/wake_up" -TimeoutSec 30 | Out-Null
            Write-Host "vLLM woke up on GPU." -ForegroundColor Green
        } catch {
            docker start videepo-vision-vllm | Out-Null
            Write-Host "Started parked videepo-vision-vllm container." -ForegroundColor Green
        }
    }
    "logs" {
        docker logs --tail $Tail videepo-vision-vllm
    }
    "status" {
        docker ps -a --filter "name=videepo-vision-vllm" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
        try {
            $models = Invoke-RestMethod -Uri "$BaseUrl/v1/models" -TimeoutSec 3
            $sleep = Invoke-RestMethod -Uri "$BaseUrl/is_sleeping" -TimeoutSec 3
            Write-Host ("Models: " + (($models.data | ForEach-Object { $_.id }) -join ", ")) -ForegroundColor Green
            Write-Host ("Sleeping: " + $sleep.is_sleeping) -ForegroundColor Cyan
        } catch {
            Write-Host "vLLM API not ready yet at $BaseUrl" -ForegroundColor Yellow
        }
    }
}
