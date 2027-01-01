param(
    [string]$ImageTag = "videepo-3d-worker:latest",
    [switch]$DownloadVdaWeights = $true,
    [switch]$SkipSelfTest = $false
)

$ErrorActionPreference = "Stop"
$WorkerDir = Join-Path $PSScriptRoot "worker-3d"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $RepoRoot "data\models"

Write-Host "=== Building $ImageTag from $WorkerDir ===" -ForegroundColor Cyan
docker build -t $ImageTag $WorkerDir

if ($DownloadVdaWeights) {
    New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
    $VdaPath = Join-Path $ModelsDir "video_depth_anything_vits.pth"
    if (-not (Test-Path $VdaPath) -or ((Get-Item $VdaPath).Length -lt 1048576)) {
        Write-Host "=== Downloading Video-Depth-Anything-Small (Apache-2.0) to $VdaPath ===" -ForegroundColor Cyan
        $py = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
        if (-not (Test-Path $py)) { $py = "python" }
        & $py -c "from pathlib import Path; import shutil; from huggingface_hub import hf_hub_download; src = Path(hf_hub_download('depth-anything/Video-Depth-Anything-Small', 'video_depth_anything_vits.pth')); dst = Path(r'$VdaPath'); tmp = dst.with_suffix('.pth.tmp'); shutil.copy2(src, tmp); tmp.replace(dst); print('Saved:', dst, dst.stat().st_size, 'bytes')"
    } else {
        Write-Host "VDA-Small checkpoint already cached at $VdaPath" -ForegroundColor Green
    }
}

if (-not $SkipSelfTest) {
    Write-Host "=== Running GPU Self-Test ($ImageTag health) ===" -ForegroundColor Cyan
    docker run --rm --gpus all $ImageTag health
}

Write-Host "Done. Videepo will automatically detect $ImageTag and enable vda_depth / vda_canny_depth." -ForegroundColor Green
