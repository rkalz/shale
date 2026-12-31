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
    "embed_lookup_rdna3", "rmsnorm_rdna3", "attnres_rdna3", "gemv_fp32_rdna3", "gemv_fp16_rdna3", "gemv_q4_0_rdna3", "gemv_t158_rdna3",
    "gemv_glu_q4_0_rdna3", "gemv_glu_t158_rdna3",
    "gemm_fp32_rdna3", "gemm_fp16_rdna3", "gemm_q4_0_rdna3", "gemm_t158_rdna3", "ffn_act_rdna3", "vec_add_rdna3",
    "rope_qk_kv_rdna3", "kv_pack_rdna3", "gqa_attn_rdna3", "gqa_attn_sieve_rdna3", "moe_route_rdna3", "softcap_rdna3", "argmax_rdna3", "score_tok_lp_ent_rdna3",
    "embed_lookup_batch_rdna3", "rope_qk_kv_batch_rdna3", "gqa_attn_batch_rdna3", "moe_route_batch_rdna3",
    "gemm_t158_moe_rdna3", "gemm_fp32_moe_rdna3", "moe_accum_batch_rdna3", "argmax_batch_rdna3"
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

# 2. Compile RDNA 3 Vulkan WMMA + Training SPIR-V shaders
Write-Host "[2/4] Compiling RDNA 3 WMMA & training SPIR-V shaders (glslang)..."
& $glslang -V --target-env vulkan1.3 -DWMMA_MODE=0 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma_nn.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_MODE=1 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma_nt.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_MODE=2 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma_tn.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_TILE64 -DWMMA_MODE=0 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma64_nn.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_TILE64 -DWMMA_MODE=1 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma64_nt.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_TILE64 -DWMMA_MODE=2 kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma64_tn.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_MODE=2 -DWMMA_SPLITK kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma_tn_sk.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $glslang -V --target-env vulkan1.3 -DWMMA_TILE64 -DWMMA_MODE=2 -DWMMA_SPLITK kernels\rdna3_wmma.comp -o "$spvDir\rdna3_wmma64_tn_sk.spv" | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$vkOps = @(
    @("OP_CAST_F16","tr_cast_f16"), @("OP_STE_F16","tr_ste_f16"),
    @("OP_ZERO","tr_zero"), @("OP_ADD","tr_add"), @("OP_AXPBY","tr_axpby"),
    @("OP_EMBED_FWD","tr_embed_fwd"), @("OP_EMBED_BWD","tr_embed_bwd"),
    @("OP_RMS_FWD","tr_rms_fwd"), @("OP_RMS_BWD_DX","tr_rms_bwd_dx"), @("OP_RMS_BWD_DW","tr_rms_bwd_dw"),
    @("OP_ROPE","tr_rope"), @("OP_ATTN_PRE_D","tr_attn_pre_d"),
    @("OP_ATTN_FWD","tr_attn_fwd"), @("OP_ATTN_BWD_DQ","tr_attn_bwd_dq"), @("OP_ATTN_BWD_DKV","tr_attn_bwd_dkv"),
    @("OP_GLU_FWD","tr_glu_fwd"), @("OP_GLU_BWD","tr_glu_bwd"),
    @("OP_CE","tr_ce"), @("OP_ADAMW","tr_adamw"), @("OP_GNORM","tr_gnorm"), @("OP_REDUCE_SUM","tr_reduce_sum"), @("OP_ADD_RMS_FWD","tr_add_rms_fwd"),
    @("OP_SPLITK_ACCUM","tr_splitk_accum"), @("OP_ATTNRES_FWD","tr_attnres_fwd"),
    @("OP_ATTNRES_BWD_DX","tr_attnres_bwd_dx"), @("OP_ATTNRES_BWD_DW","tr_attnres_bwd_dw"),
    @("OP_MUON_PREP","tr_muon_prep"), @("OP_MUON_SCALE","tr_muon_scale"), @("OP_NORMUON_APPLY","tr_normuon_apply"),
    @("OP_SCALE_ROWS_F16","tr_scale_rows_f16"), @("OP_RHO_MASK","tr_rho_mask"),
    @("OP_MOE_GATE_FWD","tr_moe_gate_fwd"), @("OP_MOE_ASSIGN_SLOTS","tr_moe_assign_slots"), @("OP_MOE_GATHER_F16","tr_moe_gather_f16"),
    @("OP_MOE_SCATTER_ADD","tr_moe_scatter_add"), @("OP_MOE_BWD_PREP","tr_moe_bwd_prep"),
    @("OP_MOE_BWD_SCATTER","tr_moe_bwd_scatter"), @("OP_MOE_GATE_BWD_DW","tr_moe_gate_bwd_dw"),
    @("OP_MUON_AOL_ROWS","tr_muon_aol_rows"), @("OP_MUON_AOL_APPLY","tr_muon_aol_apply"),
    @("OP_MUON_AOL_X","tr_muon_aol_x"), @("OP_MOE_GATE_GRAD_CENTER","tr_moe_gate_grad_center")
)
foreach ($p in $vkOps) {
    & $glslang -V --target-env vulkan1.3 "-D$($p[0])" kernels\rdna3_vk_train_ops.comp -o "$spvDir\$($p[1]).spv" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$vkEmbOps = @(
    @("OP_EMB_ROPE_BIDIR","emb_rope_bidir"),
    @("OP_EMB_QKNORM_FWD","emb_qknorm_fwd"), @("OP_EMB_QKNORM_BWD","emb_qknorm_bwd"),
    @("OP_EMB_ATTN_FWD","emb_attn_fwd"), @("OP_EMB_ATTN_BWD_DQ","emb_attn_bwd_dq"), @("OP_EMB_ATTN_BWD_DKV","emb_attn_bwd_dkv"),
    @("OP_EMB_SWIGLU_FWD","emb_swiglu_fwd"), @("OP_EMB_SWIGLU_BWD","emb_swiglu_bwd"),
    @("OP_EMB_POOL_FWD","emb_pool_fwd"), @("OP_EMB_POOL_BWD","emb_pool_bwd")
)
foreach ($p in $vkEmbOps) {
    & $glslang -V --target-env vulkan1.3 "-D$($p[0])" kernels\rdna3_vk_embed.comp -o "$spvDir\$($p[1]).spv" | Out-Null
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$faModes = @(@(0,"fwd"), @(1,"dq"), @(2,"dkv"))
$faHds   = @(32, 64, 128)
foreach ($fm in $faModes) {
    foreach ($fh in $faHds) {
        & $glslang -V --target-env vulkan1.3 "-DFA_MODE=$($fm[0])" "-DFA_HD=$fh" kernels\rdna3_vk_flashattn_wmma.comp -o "$spvDir\tr_fa_wmma_$($fm[1])_$fh.spv" | Out-Null
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
Write-Host "  Compiled $(8 + $vkOps.Count + $vkEmbOps.Count + 9) SPIR-V shader objects -> build\spv\"

# 3. Compile C/C++ objects (-O3 -march=<raptorlake|haswell> -Werror)
$march = if ($env:SHALE_MARCH) { $env:SHALE_MARCH } else { "raptorlake" }
$isaFlags = @("-march=$march", "-mavx2", "-mfma", "-mf16c")
if ($march -eq "raptorlake") { $isaFlags += "-mavxvnni" }
$cflags = @("-O3") + $isaFlags + @(
    "-Wall", "-Wextra", "-Werror", "-Isrc",
    "-DSIL_HAVE_X86_AVX2=1", "-DSIL_HAVE_D3D12_PC=1", "-DSIL_HAVE_VULKAN_WMMA=1", "-DSIL_HAVE_SERVER=1", "-DSIL_NO_OPENCL"
)
$cxxflags = @("-O3", "-std=c++17") + $isaFlags + @(
    "-Wall", "-Wextra", "-Werror", "-Isrc", "-I$dxinc", "-I$vkinc",
    "-DSIL_HAVE_X86_AVX2=1", "-DSIL_HAVE_D3D12_PC=1", "-DSIL_HAVE_VULKAN_WMMA=1", "-DSIL_NO_OPENCL"
)

$mkLines = Get-Content (Join-Path $root "scripts\sources.mk")
$coreC   = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_CORE_C \+= (.+)$') { $Matches[1].Trim() } })
$avx2C   = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_AVX2_C \+= (.+)$') { $Matches[1].Trim() } })
$cliC    = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_CLI_C \+= (.+)$') { $Matches[1].Trim() } })
$srvC    = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_SERVER_C \+= (.+)$') { $Matches[1].Trim() } })
$monCxx  = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_MONITOR_CXX \+= (.+)$') { $Matches[1].Trim() } })
$d3d12PcCxx = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_D3D12_PC_CXX \+= (.+)$') { $Matches[1].Trim() } })
$vkEngineCxx = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_VK_ENGINE_CXX \+= (.+)$') { $Matches[1].Trim() } })
$vkTrainCxx = @($mkLines | ForEach-Object { if ($_ -match '^SHALE_VK_TRAIN_CXX \+= (.+)$') { $Matches[1].Trim() } })
$cSrcs   = $coreC + $avx2C + $srvC + $cliC
$cxxSrcs = $d3d12PcCxx + $vkEngineCxx + $vkTrainCxx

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
& $clangxx -static @objs -o $outExe -lwinmm -lm -lole32 -luuid -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[DONE] Built $outExe cleanly (0 warnings)."

# 5. Build desktop utilization & training monitor (zero hard PE imports on dxgi/pdh/atiadlxx/psapi)
$monExe = Join-Path $outDir "shale_monitor.exe"
$monObjs = @()
Write-Host "[5/5] Building $monExe..."
foreach ($s in $monCxx) {
    $o = Join-Path $objDir (($s -replace '/', '_') + ".o")
    & $clangxx -O3 -std=c++17 "-march=$march" -Wall -Wextra -Werror -Isrc/ui/desktop -c $s -o $o
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $monObjs += $o
}
& $clangxx -static @monObjs -o $monExe -lws2_32
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[DONE] Built $monExe cleanly (0 warnings)."
