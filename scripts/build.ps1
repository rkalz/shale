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
    "src\core\silicon_format.c",
    "src\core\bpe.c",
    "src\compat\gguf.c",
    "src\backends\cpu\cpu_scalar.c",
    "src\backends\cpu\cpu_avx1.c",
    "src\backends\backend.c",
    "src\backends\opencl\gpu_engine.c",
    "src\runtime\speculative.c",
    "src\runtime\rag.c",
    "src\eval\eval.c",
    "src\bench\bench.c",
    "src\train\train.c",
    "src\cli\main.c",
    "-o", "build\shale.exe",
    "-lwinmm",
    "-lm"
)

& ".\toolchain\w64devkit\bin\gcc.exe" @flags
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "[BUILD] Built build\shale.exe cleanly."
