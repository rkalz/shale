$ErrorActionPreference = "Stop"

$RootDir  = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BuildDir = Join-Path $RootDir "build\xbox"
$ObjDir   = Join-Path $BuildDir "obj"
$StageDir = Join-Path $BuildDir "stage"
$FxcDir   = Join-Path $BuildDir "fxc"

function Find-WinKitTool {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $kitsBin = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path $kitsBin) {
        $found = Get-ChildItem -Path $kitsBin -Filter $Name -Recurse -ErrorAction SilentlyContinue |
                 Where-Object { $_.FullName -match "\\x64\\" } |
                 Sort-Object FullName -Descending |
                 Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    throw "Required Windows SDK tool '$Name' not found."
}

function Find-LlvmTool {
    param([string]$Name, [string]$Fallback)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $llvmBin = Join-Path "C:\Program Files\LLVM\bin" $Name
    if (Test-Path $llvmBin) { return $llvmBin }
    if ($Fallback) {
        $fb = Get-Command $Fallback -ErrorAction SilentlyContinue
        if ($fb) { return $fb.Source }
    }
    throw "Required LLVM/MSVC tool '$Name' not found."
}

$ClangCl     = Find-LlvmTool "clang-cl.exe" $null
$LldLink     = Find-LlvmTool "lld-link.exe" "link.exe"
$LlvmReadobj = Find-LlvmTool "llvm-readobj.exe" "dumpbin.exe"
$Fxc         = Find-WinKitTool "fxc.exe"
$MakeAppx    = Find-WinKitTool "MakeAppx.exe"

Write-Host "[CI-XBOX] Tools:"
Write-Host "  clang-cl : $ClangCl"
Write-Host "  linker   : $LldLink"
Write-Host "  inspect  : $LlvmReadobj"
Write-Host "  fxc      : $Fxc"
Write-Host "  makeappx : $MakeAppx"

if (Test-Path $ObjDir)   { Remove-Item -Recurse -Force $ObjDir }
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
if (Test-Path $FxcDir)   { Remove-Item -Recurse -Force $FxcDir }
New-Item -ItemType Directory -Force -Path $ObjDir, (Join-Path $StageDir "Assets"), (Join-Path $StageDir "kernels"), $FxcDir | Out-Null

Write-Host "[1/5] Generating UWP tile assets..."
python (Join-Path $RootDir "scripts\xbox_uwp\gen_assets.py")
if ($LASTEXITCODE -ne 0) { throw "gen_assets.py failed" }

Write-Host "[2/5] Validating all 64 GCN 1.1 HLSL cs_5_1 shaders with fxc.exe..."
$InferEntries = @(
    "embed_lookup", "rmsnorm_gcn", "gemv_fp32_gcn", "gemv_q4_0_gcn", "gemv_q4_0_w64_gcn", "gemv_q4_0_glu_gcn", "gemv_q4_0_glu_w64_gcn",
    "gemv_t158_gcn", "gemv_t158_2r_gcn", "gemv_t158_direct_gcn", "gemv_t158_glu_gcn",
    "gemm_fp32_gcn", "gemm_q4_0_gcn", "gemm_q4_0_glu_gcn", "gemm_t158_gcn", "gemm_t158_glu_gcn",
    "rope_kv_write_gcn", "rope_kv_write_i8_gcn", "gqa_attn_gcn", "gqa_attn_splitk_gcn", "gqa_attn_reduce_gcn", "ffn_act_gcn", "softcap_logits_gcn", "argmax_gcn"
)
$TrainEntries = @(
    "sgemm_nn_gcn", "sgemm_nt_gcn", "sgemm_tn_gcn",
    "sgemm_nn_128_gcn", "sgemm_nt_128_gcn", "sgemm_tn_128_gcn",
    "sgemm_nn_128x64_gcn", "sgemm_nt_128x64_gcn", "sgemm_tn_128x64_gcn",
    "quantize_ste_t158_gcn",
    "embed_fwd_gcn", "embed_bwd_gcn", "rmsnorm_fwd_gcn", "rmsnorm_bwd_dx_gcn", "rmsnorm_bwd_dw_gcn",
    "rope_fwd_bwd_gcn", "attn_fwd_gcn", "attn_bwd_dq_gcn", "attn_bwd_dkv_gcn",
    "attn_fwd_64_gcn", "attn_bwd_dq_64_gcn", "attn_bwd_dkv_64_gcn",
    "attn_fwd_tile64_gcn", "attn_bwd_dq_tile64_gcn", "attn_bwd_dkv_tile64_gcn",
    "relu2_glu_fwd_gcn", "relu2_glu_bwd_gcn", "vec_add_gcn", "zero_buf_gcn",
    "cross_entropy_fwd_bwd_gcn", "adamw_step_gcn",
    "muon_nesterov_prep_gcn", "muon_frob_partial_gcn", "muon_frob_inv_gcn",
    "muon_scale_buf_gcn", "muon_axpby_gcn", "muon_apply_gcn"
)

$InferHlsl = Join-Path $RootDir "kernels\gcn1_infer.hlsl"
foreach ($e in $InferEntries) {
    $cso = Join-Path $FxcDir "$e.cso"
    & $Fxc /nologo /WX /T cs_5_1 /O3 /E $e /Fo $cso $InferHlsl
    if ($LASTEXITCODE -ne 0) { throw "HLSL compile failed for $InferHlsl : $e" }
}
$TrainHlsl = Join-Path $RootDir "kernels\gcn1_train.hlsl"
foreach ($e in $TrainEntries) {
    $cso = Join-Path $FxcDir "$e.cso"
    & $Fxc /nologo /WX /T cs_5_1 /O3 /E $e /Fo $cso $TrainHlsl
    if ($LASTEXITCODE -ne 0) { throw "HLSL compile failed for $TrainHlsl : $e" }
}
Write-Host "  Validated $($InferEntries.Count + $TrainEntries.Count) cs_5_1 shaders."

$CommonFlags = @(
    "--target=x86_64-pc-windows-msvc",
    "-march=btver2", "-mtune=btver2", "-mavx", "-mf16c", "-msse4.2", "-mssse3", "-mbmi", "-mpopcnt", "-mlzcnt",
    "/O2", "/MT", "/W3",
    "/I$RootDir\src",
    "-DSIL_XBOX_UWP",
    "-DSIL_NO_OPENCL",
    "-DSIL_HAVE_JAGUAR=1",
    "-DSIL_HAVE_D3D12=1",
    "-DWINAPI_FAMILY=WINAPI_FAMILY_APP",
    "-D_CRT_SECURE_NO_WARNINGS"
)

$CSrcs = @(
    "src\core\silicon_format.c",
    "src\core\bpe.c",
    "src\compat\gguf.c",
    "src\backends\cpu\cpu_scalar.c",
    "src\backends\cpu\cpu_avx1.c",
    "src\backends\cpu\cpu_jaguar.c",
    "src\backends\backend.c",
    "src\backends\opencl\gpu_engine.c",
    "src\runtime\speculative.c",
    "src\runtime\rag.c",
    "src\eval\eval.c",
    "src\bench\bench.c",
    "src\train\train.c",
    "src\ui\xbox_uwp\xbox_log.c",
    "src\ui\xbox_uwp\xbox_runner.c",
    "src\ui\xbox_uwp\xbox_ui.c",
    "src\ui\xbox_uwp\xbox_server.c"
)

$CppSrcs = @(
    "src\backends\d3d12\d3d12_engine.cpp",
    "src\backends\d3d12\d3d12_train.cpp",
    "src\ui\xbox_uwp\xbox_main.cpp"
)

Write-Host "[3/5] Cross-compiling C & C++ sources for AMD Jaguar + GCN 1.1 D3D12..."
$Objs = @()
foreach ($rel in $CSrcs) {
    $src = Join-Path $RootDir $rel
    $obj = Join-Path $ObjDir (([System.IO.Path]::GetFileNameWithoutExtension($src)) + ".obj")
    & $ClangCl @CommonFlags /c "/Fo$obj" -- $src
    if ($LASTEXITCODE -ne 0) { throw "clang-cl failed on $rel" }
    $Objs += $obj
}
foreach ($rel in $CppSrcs) {
    $src = Join-Path $RootDir $rel
    $obj = Join-Path $ObjDir (([System.IO.Path]::GetFileNameWithoutExtension($src)) + ".obj")
    & $ClangCl @CommonFlags /EHsc /std:c++17 /c "/Fo$obj" -- $src
    if ($LASTEXITCODE -ne 0) { throw "clang-cl failed on $rel" }
    $Objs += $obj
}

$ExeOut = Join-Path $BuildDir "shale_xbox.exe"
Write-Host "[4/5] Linking AppContainer UWP executable..."
& $LldLink `
    "/OUT:$ExeOut" `
    /SUBSYSTEM:WINDOWS,6.02 `
    /OSVERSION:6.02 `
    /ENTRY:wWinMainCRTStartup `
    /APPCONTAINER `
    /NODEFAULTLIB:libucrt.lib `
    @Objs `
    WindowsApp.lib d3d11.lib dxgi.lib ws2_32.lib `
    libcmt.lib libvcruntime.lib ucrt.lib
if ($LASTEXITCODE -ne 0) { throw "Link failed" }

Write-Host "[AUDIT] Checking PE COFF imports..."
if ($LlvmReadobj -match "llvm-readobj") {
    $ImpLines = & $LlvmReadobj --coff-imports $ExeOut | Select-String "Name:" | ForEach-Object { $_.Line }
} else {
    $ImpLines = & $LlvmReadobj /NOLOGO /IMPORTS $ExeOut | Select-String "\.dll" | ForEach-Object { $_.Line }
}
$ImpLines | ForEach-Object { Write-Host $_ }
$Forbidden = "KERNEL32\.dll|USER32\.dll|GDI32\.dll|WINMM\.dll|POWRPROF\.dll|VCRUNTIME140|MSVCP140|d3d12\.dll|D3DCOMPILER_47\.dll|api-ms-win-core-console|api-ms-win-core-namedpipe"
$Hits = $ImpLines | Where-Object { $_ -match $Forbidden }
if ($Hits) {
    throw "Forbidden desktop or non-AppMode DLL import detected: $($Hits -join ', ')"
}

Write-Host "[5/5] Staging and packing unsigned MSIX via MakeAppx.exe..."
Copy-Item $ExeOut (Join-Path $StageDir "shale_xbox.exe")
Copy-Item (Join-Path $RootDir "src\ui\xbox_uwp\AppxManifest.xml") (Join-Path $StageDir "AppxManifest.xml")
Copy-Item (Join-Path $RootDir "src\ui\xbox_uwp\Assets\*.png") (Join-Path $StageDir "Assets\")
Copy-Item $InferHlsl (Join-Path $StageDir "kernels\")
Copy-Item $TrainHlsl (Join-Path $StageDir "kernels\")

Add-Type -TypeDefinition @"
public static class ShaleHash {
    public static string Fnv1a64Hex(byte[] data) {
        unchecked {
            ulong h = 14695981039346656037UL;
            for (int i = 0; i < data.Length; i++) {
                h ^= data[i];
                h *= 1099511628211UL;
            }
            return h.ToString("x16");
        }
    }
}
"@
$CsoStageDir = Join-Path $StageDir "kernels\cso"
New-Item -ItemType Directory -Force -Path $CsoStageDir | Out-Null
$InferHash = [ShaleHash]::Fnv1a64Hex([System.IO.File]::ReadAllBytes($InferHlsl))
$TrainHash = [ShaleHash]::Fnv1a64Hex([System.IO.File]::ReadAllBytes($TrainHlsl))
foreach ($e in $InferEntries) {
    Copy-Item (Join-Path $FxcDir "$e.cso") (Join-Path $CsoStageDir "${e}_${InferHash}.cso")
}
foreach ($e in $TrainEntries) {
    Copy-Item (Join-Path $FxcDir "$e.cso") (Join-Path $CsoStageDir "${e}_${TrainHash}.cso")
}
Write-Host "  Staged $($InferEntries.Count + $TrainEntries.Count) pre-compiled .cso shaders (infer=$InferHash train=$TrainHash)."

$MsixOut = Join-Path $BuildDir "shale_xbox_unsigned.msix"
& $MakeAppx pack /d $StageDir /p $MsixOut /o
if ($LASTEXITCODE -ne 0) { throw "MakeAppx pack failed" }
$MsixInfo = Get-Item $MsixOut
if ($MsixInfo.Length -le 0) { throw "Generated MSIX is empty" }
Write-Host "[DONE] Built & verified CI MSIX: $MsixOut ($($MsixInfo.Length) bytes)"
