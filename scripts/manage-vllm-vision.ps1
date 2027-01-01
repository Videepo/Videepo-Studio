param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "restart", "sleep", "wake", "status", "logs")]
    [string]$Action = "status",
    [int]$Tail = 60
)

$ErrorActionPreference = "Stop"
$ComposeFile = Join-Path $PSScriptRoot "docker-compose.vision-vllm.yaml"
$BaseUrl = "http://127.0.0.1:11434"

switch ($Action) {
    "start" {
        $vllmCache = if ($env:VIDEEPO_VLLM_CACHE_DIR) { $env:VIDEEPO_VLLM_CACHE_DIR } else { Join-Path (Split-Path -Parent $PSScriptRoot) "data\cache\vllm" }
        New-Item -ItemType Directory -Force -Path (Join-Path $vllmCache "huggingface"), (Join-Path $vllmCache "vllm-compile") | Out-Null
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
