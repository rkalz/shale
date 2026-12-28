$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

if (-not (Test-Path "build")) {
    New-Item -ItemType Directory -Force -Path "build" | Out-Null
}

$mkLines = Get-Content "scripts\sources.mk"
$srcs = @($mkLines | ForEach-Object { if ($_ -match '^(SHALE_CORE_C|SHALE_CLI_C) \+= (.+)$') { $Matches[2].Trim() -replace '/', '\' } })
$flags = @(
    "-O3",
    "-march=ivybridge",
    "-mavx",
    "-mf16c",
    "-msse4.2",
    "-Wall",
    "-Wextra",
    "-Isrc"
) + $srcs + @(
    "-o", "build\shale.exe",
    "-lwinmm",
    "-lm"
)

& ".\toolchain\w64devkit\bin\gcc.exe" @flags
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "[BUILD] Built build\shale.exe cleanly."
