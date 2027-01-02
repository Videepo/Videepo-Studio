<#
.SYNOPSIS
    Convert raw screen-capture MP4 recordings (recorded using Blender Studio CC-BY 4.0 footage)
    into metadata-stripped, GitHub-friendly (<6 MB) 2-pass palette GIFs and faststart MP4s.

.DESCRIPTION
    Strips all EXIF/XMP/container metadata (-map_metadata -1 -fflags +bitexact) so zero workstation
    or user metadata is ever embedded in public media files.

.EXAMPLE
    .\scripts\prepare-blender-demo-gifs.ps1 -InputMp4 .\raw_nle_wipe.mp4 -OutputName showcase-nle-wipe -Width 880 -Fps 15
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$InputMp4,
    [Parameter(Mandatory = $true)]
    [string]$OutputName,
    [int]$Width = 880,
    [int]$Fps = 15,
    [double]$StartSec = 0,
    [double]$DurationSec = 10
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DocsMedia = Join-Path $RepoRoot "docs\media"
$SiteMedia = Join-Path $RepoRoot "site\public\media"
New-Item -ItemType Directory -Force -Path $DocsMedia, $SiteMedia | Out-Null

$PalettePng = Join-Path $env:TEMP "vdp_palette_$OutputName.png"
$OutGif = Join-Path $DocsMedia "$OutputName.gif"
$OutMp4 = Join-Path $SiteMedia "$OutputName.mp4"

$vfFilter = "fps=$Fps,scale=${Width}:-1:flags=lanczos"

try {
    Write-Host "1/3 Generating optimal 256-color palette..." -ForegroundColor Cyan
    & ffmpeg -y -ss $StartSec -t $DurationSec -i $InputMp4 `
        -vf "$vfFilter,palettegen=stats_mode=diff" `
        -map_metadata -1 $PalettePng

    Write-Host "2/3 Encoding metadata-stripped GIF -> $OutGif ..." -ForegroundColor Cyan
    & ffmpeg -y -ss $StartSec -t $DurationSec -i $InputMp4 -i $PalettePng `
        -lavfi "$vfFilter [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" `
        -map_metadata -1 -fflags +bitexact $OutGif

    Write-Host "3/3 Encoding metadata-stripped Web MP4 -> $OutMp4 ..." -ForegroundColor Cyan
    & ffmpeg -y -ss $StartSec -t $DurationSec -i $InputMp4 `
        -vf "scale='min(1280,iw)':-2:flags=lanczos" `
        -c:v libx264 -preset slow -crf 21 -pix_fmt yuv420p `
        -c:a aac -b:a 128k -movflags +faststart `
        -map_metadata -1 -fflags +bitexact $OutMp4
} finally {
    Remove-Item -Force $PalettePng -ErrorAction SilentlyContinue
}

$gifMb = [math]::Round((Get-Item $OutGif).Length / 1MB, 2)
$mp4Mb = [math]::Round((Get-Item $OutMp4).Length / 1MB, 2)
Write-Host "Done! GIF: $gifMb MB ($OutGif) | Web MP4: $mp4Mb MB ($OutMp4)" -ForegroundColor Green
if ($gifMb -gt 9.5) {
    Write-Warning "GIF exceeds GitHub's 10 MB inline preview cap—reduce -DurationSec or -Width 760."
}
