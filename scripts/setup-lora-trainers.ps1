param(
    [string]$TrainersRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) "data\trainers"),
    [switch]$InstallAiToolkit = $true,
    [switch]$InstallMusubi = $false,
    [string]$CudaIndex = "cu130"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $TrainersRoot | Out-Null

function Install-PyTorchCuda($PyExe) {
    & $PyExe -m pip install --upgrade pip
    & $PyExe -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$CudaIndex"
}

if ($InstallAiToolkit) {
    $dir = Join-Path $TrainersRoot "ai-toolkit"
    Write-Host "=== Setting up ostris/ai-toolkit at $dir ===" -ForegroundColor Cyan
    if (-not (Test-Path (Join-Path $dir ".git"))) {
        git clone --depth 1 https://github.com/ostris/ai-toolkit.git $dir
    }
    $venv = Join-Path $dir ".venv"
    if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
        python -m venv $venv
    }
    $py = Join-Path $venv "Scripts\python.exe"
    Install-PyTorchCuda $py
    $reqs = Get-Content (Join-Path $dir "requirements_base.txt") | Where-Object { $_ -and ($_ -notmatch '^\s*#') }
    $tmpReq = Join-Path $dir "requirements_videepo.txt"
    ($reqs -replace '^matplotlib==3\.10\.1$', 'matplotlib>=3.10' `
           -replace '^albumentations==1\.4\.15$', 'albumentations>=1.4' `
           -replace '^albucore==0\.0\.16$', 'albucore>=0.0.16' `
           -replace '^huggingface_hub==1\.23\.0$', 'huggingface_hub>=0.27' `
           -replace '^transformers==5\.5\.3$', 'transformers>=5.5' `
           -replace '^timm==1\.0\.22$', 'timm>=1.0.22' `
           -replace '^peft==0\.18\.1$', 'peft>=0.15' `
           -replace '^torchao==0\.10\.0$', 'torchao>=0.10') | Set-Content $tmpReq
    & $py -m pip install -r $tmpReq scipy
    & $py -c "import torch; print('ai-toolkit ready | torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
}

if ($InstallMusubi) {
    $dir = Join-Path $TrainersRoot "musubi-tuner"
    Write-Host "=== Setting up kohya-ss/musubi-tuner at $dir ===" -ForegroundColor Cyan
    if (-not (Test-Path (Join-Path $dir ".git"))) {
        git clone --depth 1 https://github.com/kohya-ss/musubi-tuner.git $dir
    }
    $venv = Join-Path $dir ".venv"
    if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
        python -m venv $venv
    }
    $py = Join-Path $venv "Scripts\python.exe"
    Install-PyTorchCuda $py
    & $py -m pip install -e $dir
    & $py -c "import torch; print('musubi-tuner ready | torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
}

Write-Host "Done. Restart Videepo or refresh /api/v1/system/health to detect installed trainers." -ForegroundColor Green
