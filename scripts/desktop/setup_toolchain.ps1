$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$tc   = Join-Path $root "toolchain"
New-Item -ItemType Directory -Force -Path $tc | Out-Null

function Fetch-And-ExtractZip {
    param([string]$Url, [string]$OutDir, [string]$TestPath)
    if (Test-Path $TestPath) {
        Write-Host "[OK] Already present: $TestPath"
        return
    }
    $tmp = Join-Path $tc ([System.IO.Path]::GetFileName(($Url -split '\?')[0]))
    if (-not (Test-Path $tmp)) {
        Write-Host "[FETCH] $Url"
        curl.exe -L --fail --retry 3 -o $tmp $Url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $Url" }
    }
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    Write-Host "[EXTRACT] $tmp -> $OutDir"
    tar.exe -xf $tmp -C $OutDir
    if ($LASTEXITCODE -ne 0) {
        Expand-Archive -Path $tmp -DestinationPath $OutDir -Force
    }
    Remove-Item -Force $tmp -ErrorAction SilentlyContinue
}

# 1. Microsoft DirectX-Headers v1.621.0
Fetch-And-ExtractZip `
    -Url "https://github.com/microsoft/DirectX-Headers/archive/refs/tags/v1.621.0.zip" `
    -OutDir $tc `
    -TestPath (Join-Path $tc "DirectX-Headers-1.621.0\include\directx\d3d12.h")

# 2. Microsoft DirectX Shader Compiler (Windows) v1.10.2611
Fetch-And-ExtractZip `
    -Url "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip" `
    -OutDir (Join-Path $tc "dxc-win") `
    -TestPath (Join-Path $tc "dxc-win\bin\x64\dxc.exe")

# 3. mstorsjo/llvm-mingw (UCRT x86_64) 20261215
Fetch-And-ExtractZip `
    -Url "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/llvm-mingw-20261215-ucrt-x86_64.zip" `
    -OutDir $tc `
    -TestPath (Join-Path $tc "llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe")

# 4. Khronos glslang 16.7.0 (Windows)
Fetch-And-ExtractZip `
    -Url "https://github.com/KhronosGroup/glslang/releases/download/16.7.0/glslang-16.7.0-windows-x86_64-release.zip" `
    -OutDir (Join-Path $tc "glslang-win") `
    -TestPath (Join-Path $tc "glslang-win\bin\glslang.exe")

# 5. Khronos Vulkan-Headers vulkan-sdk-1.4.363.0 (matches Windows Vulkan loader 1.4.363)
Fetch-And-ExtractZip `
    -Url "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.363.0.zip" `
    -OutDir $tc `
    -TestPath (Join-Path $tc "Vulkan-Headers-vulkan-sdk-1.4.363.0\include\vulkan\vulkan_core.h")

Write-Host "[DONE] Windows toolchain ready in $tc"
& (Join-Path $tc "llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe") --version | Select-Object -First 1
& (Join-Path $tc "dxc-win\bin\x64\dxc.exe") --version
& (Join-Path $tc "glslang-win\bin\glslang.exe") --version | Select-Object -First 2
