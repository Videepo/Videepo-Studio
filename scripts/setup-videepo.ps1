<#
.SYNOPSIS
    Videepo Studio Turnkey Tier-Aware Setup & Bootstrapper (Windows).
.DESCRIPTION
    Creates the Python virtual environment, installs backend & frontend dependencies,
    auto-detects your GPU VRAM tier (Tier S / A / B / C), generates portable `.env`
    and tier-tuned ComfyUI / Vision / Custom-Node helper scripts under `data/generated/`,
    and optionally downloads SHA-256 verified portable Blender 4.3.2 LTS or tier models.
.EXAMPLE
    .\scripts\setup-videepo.ps1
    .\scripts\setup-videepo.ps1 -WithBlender
    .\scripts\setup-videepo.ps1 -Mode gpu-agent -WithBlender
    .\scripts\setup-videepo.ps1 -Tier tier_b -ComfyRoot D:\ComfyUI -DownloadModels -RequiredOnly
#>
[CmdletBinding()]
param(
    [ValidateSet("single", "gpu-agent")]
    [string]$Mode = "single",
    [string]$ComfyRoot = "",
    [ValidateSet("auto", "tier_s", "tier_a", "tier_b", "tier_c")]
    [string]$Tier = "auto",
    [string]$ComfyUrl = "",
    [string]$VisionUrl = "",
    [switch]$WithBlender,
    [switch]$DownloadModels,
    [switch]$RequiredOnly,
    [switch]$Yes,
    [switch]$SkipFrontend,
    [switch]$SkipPip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"
$VenvDir = Join-Path $BackendDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Videepo Studio — Turnkey Tier-Aware Setup ($Mode mode)" -ForegroundColor Cyan
Write-Host "  Repo Root: $RepoRoot" -ForegroundColor DarkGray
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python 3.10+
$SysPy = Get-Command python -ErrorAction SilentlyContinue
if (-not $SysPy) { $SysPy = Get-Command py -ErrorAction SilentlyContinue }
if (-not $SysPy) {
    throw "Python 3.10+ is required on PATH. Install Python 3.12 from https://www.python.org/downloads/ and re-run."
}
$PyVerRaw = & $SysPy.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "Detected Python $PyVerRaw, but Videepo Studio requires Python 3.10 or newer (3.12 recommended)."
}
Write-Host "[1/5] Python $PyVerRaw detected ($($SysPy.Source))." -ForegroundColor Green

# 2. Create backend venv & install requirements
if (-not (Test-Path $VenvPython)) {
    Write-Host "[2/5] Creating backend virtual environment at $VenvDir ..." -ForegroundColor Yellow
    & $SysPy.Source -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python virtual environment." }
} else {
    Write-Host "[2/5] Using existing backend virtual environment ($VenvDir)." -ForegroundColor Green
}

if (-not $SkipPip) {
    Write-Host "      Installing/updating backend Python dependencies..." -ForegroundColor DarkGray
    & $VenvPython -m pip install --upgrade pip --quiet
    & $VenvPython -m pip install -r (Join-Path $BackendDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for backend/requirements.txt." }
} else {
    Write-Host "      Skipping pip install (-SkipPip)." -ForegroundColor DarkGray
}

# 3. Frontend dependencies (single-host mode)
if ($Mode -eq "single" -and -not $SkipFrontend) {
    $NpmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $NpmCmd) { $NpmCmd = Get-Command npm -ErrorAction SilentlyContinue }
    if (-not $NpmCmd) {
        Write-Warning "[3/5] Node.js / npm not found on PATH — install Node 22+ to run the frontend UI."
    } else {
        Write-Host "[3/5] Installing frontend Node dependencies..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            if (Test-Path (Join-Path $FrontendDir "package-lock.json")) {
                & $NpmCmd.Source ci
            } else {
                & $NpmCmd.Source install
            }
            if ($LASTEXITCODE -ne 0) { throw "npm dependency installation failed." }
        } finally {
            Pop-Location
        }
    }
} elseif ($Mode -eq "gpu-agent") {
    Write-Host "[3/5] GPU-Agent mode: skipping frontend npm install." -ForegroundColor DarkGray
    $SecretsDir = Join-Path $RepoRoot "data\secrets"
    $TokenFile = Join-Path $SecretsDir "gpu_agent.token"
    if (-not (Test-Path $TokenFile)) {
        New-Item -ItemType Directory -Force -Path $SecretsDir | Out-Null
        $Bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($Bytes)
        $HexToken = -join ($Bytes | ForEach-Object { $_.ToString("x2") })
        [System.IO.File]::WriteAllText($TokenFile, $HexToken, [System.Text.Encoding]::UTF8)
        Write-Host "      Generated local GPU Agent auth token at data\secrets\gpu_agent.token (value kept hidden)." -ForegroundColor Green
    } else {
        Write-Host "      Preserving existing GPU Agent token at data\secrets\gpu_agent.token." -ForegroundColor Green
    }
} else {
    Write-Host "[3/5] Skipping frontend install (-SkipFrontend)." -ForegroundColor DarkGray
}

# 4. Run Tier-Aware Doctor + Artifact Generator (+ opt-in Blender / Models)
Write-Host "[4/5] Running Videepo Tier-Aware GPU Doctor & Setup Generator..." -ForegroundColor Cyan
$DocArgs = @("-m", "app.doctor", "--setup", "--tier", $Tier)
if ($ComfyRoot) { $DocArgs += @("--comfy-root", $ComfyRoot) }
if ($ComfyUrl) { $DocArgs += @("--comfy-url", $ComfyUrl) }
if ($VisionUrl) { $DocArgs += @("--vision-url", $VisionUrl) }
if ($WithBlender) { $DocArgs += "--install-blender" }
if ($DownloadModels) { $DocArgs += "--download-models" }
if ($RequiredOnly) { $DocArgs += "--required-only" }
if ($Yes) { $DocArgs += "--yes" }

Push-Location $BackendDir
try {
    & $VenvPython @DocArgs
    $DocExit = $LASTEXITCODE
} finally {
    Pop-Location
}

# 5. Summary
Write-Host ""
Write-Host "[5/5] Setup Complete!" -ForegroundColor Green
Write-Host "      Generated tier scripts : $(Join-Path $RepoRoot 'data\generated')" -ForegroundColor White
Write-Host "      Portable config        : $(Join-Path $RepoRoot '.env')" -ForegroundColor White
if ($Mode -eq "gpu-agent") {
    Write-Host "      Start GPU Agent        : .\start-gpu-agent.ps1" -ForegroundColor Cyan
} else {
    Write-Host "      Start Videepo Studio   : .\start-videepo.ps1" -ForegroundColor Cyan
}
Write-Host "      Re-check readiness     : cd backend; .\.venv\Scripts\python.exe -m app.doctor" -ForegroundColor DarkGray
if ($DocExit -ne 0) {
    Write-Host "      Note: Doctor reported one or more pending items above (follow 'Recommended Next Steps')." -ForegroundColor Yellow
}
exit 0
