$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

if (-not (Test-Path "build")) {
    New-Item -ItemType Directory -Force -Path "build" | Out-Null
}

$flags = @(
    "-O3",
    "-march=ivybridge",
    "-mavx",
    "-mf16c",
    "-msse4.2",
    "-Wall",
    "-Wextra",
    "-Isrc",
    "src\silicon_format.c",
    "src\bpe.c",
    "src\cpu_scalar.c",
    "src\cpu_avx1.c",
    "src\backend.c",
    "src\gpu_engine.c",
    "src\speculative.c",
    "src\train.c",
    "src\eval.c",
    "src\main.c",
    "-o", "build\shale.exe",
    "-lwinmm",
    "-lm"
)

& ".\toolchain\w64devkit\bin\gcc.exe" @flags
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "[BUILD] Built build\shale.exe cleanly."
