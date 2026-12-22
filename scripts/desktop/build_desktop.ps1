$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root

$tc      = Join-Path $root "toolchain"
$clang   = Join-Path $tc "llvm-mingw-20261215-ucrt-x86_64\bin\clang.exe"
$clangxx = Join-Path $tc "llvm-mingw-20261215-ucrt-x86_64\bin\clang++.exe"
$dxc     = Join-Path $tc "dxc-win\bin\x64\dxc.exe"
$glslang = Join-Path $tc "glslang-win\bin\glslang.exe"
$dxinc   = Join-Path $tc "DirectX-Headers-1.621.0\include"
$vkinc   = Join-Path $tc "Vulkan-Headers-vulkan-sdk-1.4.363.0\include"

if (-not (Test-Path $clangxx) -or -not (Test-Path $dxc) -or -not (Test-Path $glslang)) {
    & (Join-Path $PSScriptRoot "setup_toolchain.ps1")
}

$dxilDir = Join-Path $root "build\dxil"
$spvDir  = Join-Path $root "build\spv"
$objDir  = Join-Path $root "build\win\obj"
$outDir  = Join-Path $root "build\win"
$outExe  = Join-Path $outDir "shale.exe"
New-Item -ItemType Directory -Force -Path $dxilDir, $spvDir, $objDir, $outDir | Out-Null

# 1. Compile SM 6.6 DXIL shaders (Wave32 for RX 7900 XTX, wave-agnostic for Intel UHD 770)
$inferEntries = @(
    "embed_lookup_rdna3", "rmsnorm_rdna3", "gemv_fp32_rdna3", "gemv_q4_0_rdna3", "gemv_t158_rdna3",
    "gemv_glu_q4_0_rdna3", "gemv_glu_t158_rdna3",
    "gemm_fp32_rdna3", "gemm_q4_0_rdna3", "gemm_t158_rdna3", "ffn_act_rdna3", "vec_add_rdna3",
    "rope_qk_kv_rdna3", "kv_pack_rdna3", "gqa_attn_rdna3", "softcap_rdna3", "argmax_rdna3"
)
$trainEntries = @(
    "sgemm_128_rdna3", "zero_buf_rdna3", "vec_add_tr_rdna3", "ste_t158_quant_rdna3",
    "embed_fwd_rdna3", "embed_bwd_rdna3", "rmsnorm_fwd_tr_rdna3", "rmsnorm_bwd_dx_rdna3", "rmsnorm_bwd_dw_rdna3",
    "rope_tr_rdna3", "attn_fwd_tr_rdna3", "attn_bwd_dq_rdna3", "attn_bwd_dkv_rdna3",
    "relu2_glu_fwd_rdna3", "relu2_glu_bwd_rdna3", "cross_entropy_rdna3", "adamw_step_rdna3", "grad_norm_sq_rdna3"
)

Write-Host "[1/4] Compiling SM 6.6 DXIL shaders (DXC -WX)..."
foreach ($e in $inferEntries) {
    & $dxc -T cs_6_6 -E $e -O3 -enable-16bit-types -WX -DSIL_WAVE32 kernels\rdna3_infer.hlsl -Fo "$dxilDir\${e}_w32.dxil" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $dxc -T cs_6_6 -E $e -O3 -enable-16bit-types -WX kernels\rdna3_infer.hlsl -Fo "$dxilDir\${e}_wave.dxil" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
foreach ($e in $trainEntries) {
    & $dxc -T cs_6_6 -E $e -O3 -enable-16bit-types -WX -DSIL_WAVE32 kernels\rdna3_train.hlsl -Fo "$dxilDir\${e}_w32.dxil" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $dxc -T cs_6_6 -E $e -O3 -enable-16bit-types -WX kernels\rdna3_train.hlsl -Fo "$dxilDir\${e}_wave.dxil" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "  Compiled $(($inferEntries.Count + $trainEntries.Count) * 2) DXIL objects -> build\dxil\"

# 2. Compile RDNA 3 Vulkan WMMA SPIR-V shader
Write-Host "[2/4] Compiling RDNA 3 WMMA SPIR-V shader (glslang)..."
& $glslang -V --target-env vulkan1.3 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma.spv"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Compile C/C++ objects (-O3 -march=raptorlake -Werror)
$cflags = @(
    "-O3", "-march=raptorlake", "-mavx2", "-mfma", "-mf16c", "-mavxvnni",
    "-Wall", "-Wextra", "-Werror", "-Isrc",
    "-DSIL_HAVE_X86_AVX2=1", "-DSIL_HAVE_D3D12_PC=1", "-DSIL_HAVE_VULKAN_WMMA=1", "-DSIL_NO_OPENCL"
)
$cxxflags = @(
    "-O3", "-std=c++17", "-march=raptorlake", "-mavx2", "-mfma", "-mf16c", "-mavxvnni",
    "-Wall", "-Wextra", "-Werror", "-Isrc", "-I$dxinc", "-I$vkinc",
    "-DSIL_HAVE_X86_AVX2=1", "-DSIL_HAVE_D3D12_PC=1", "-DSIL_HAVE_VULKAN_WMMA=1", "-DSIL_NO_OPENCL"
)

$cSrcs = @(
    "src/core/silicon_format.c", "src/core/bpe.c", "src/compat/gguf.c",
    "src/backends/cpu/cpu_scalar.c", "src/backends/cpu/cpu_avx1.c", "src/backends/cpu/cpu_avx2.c",
    "src/backends/backend.c", "src/backends/opencl/gpu_engine.c",
    "src/runtime/speculative.c", "src/runtime/rag.c", "src/eval/eval.c", "src/bench/bench.c",
    "src/train/train.c", "src/cli/main.c"
)
$cxxSrcs = @(
    "src/backends/d3d12_pc/d3d12_pc_guids.cpp",
    "src/backends/d3d12_pc/d3d12_pc_engine.cpp",
    "src/backends/d3d12_pc/d3d12_pc_train.cpp",
    "src/backends/vulkan_wmma/vk_wmma_engine.cpp"
)

Write-Host "[3/4] Compiling C/C++ objects (-O3 -march=raptorlake -Werror)..."
$objs = @()
foreach ($s in $cSrcs) {
    $o = Join-Path $objDir (($s -replace '/', '_') + ".o")
    & $clang @cflags -c $s -o $o
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $objs += $o
}
foreach ($s in $cxxSrcs) {
    $o = Join-Path $objDir (($s -replace '/', '_') + ".o")
    & $clangxx @cxxflags -c $s -o $o
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $objs += $o
}

# 4. Link (zero hard PE imports on d3d12.dll, dxcore.dll, vulkan-1.dll, libc++.dll, libunwind.dll)
Write-Host "[4/4] Linking $outExe..."
& $clangxx -static @objs -o $outExe -lwinmm -lm -lole32 -luuid
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[DONE] Built $outExe cleanly (0 warnings)."
