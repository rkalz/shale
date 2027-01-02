param(
    [switch]$Execute,
    [switch]$SkipSieveBench,
    [switch]$SkipPostTrain,
    [int]$MonitorPort = 8138,
    [string]$RunTag = "w18"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

$DataDir = "F:\shale-data"
$ShaleExe = Join-Path $RepoRoot "build\win\shale.exe"
$MonitorExe = Join-Path $RepoRoot "build\win\shale_monitor.exe"
$OpenIdx = Join-Path $DataDir "rag_open_v7.silrag"
$NextIdx = Join-Path $DataDir "rag_open_v7_next.silrag"
$EmbV2 = Join-Path $DataDir "embedder\shale_emb_v2_6l384.silemb"
$GateV2 = Join-Path $DataDir "embedder\shale_emb_v2_6l384.silgate"
$GateTsv = Join-Path $DataDir "embedder\rag_gate_train_v1.tsv"
$Bpe = Join-Path $DataDir "v7\shale_32k_v7.silbpe"
$HybridV2 = Join-Path $DataDir "rag_open_v7_hybrid_v2.silrag"
$PtLog = Join-Path $DataDir "logs\v7_moe15b_${RunTag}_posttrain.log"

$DryRun = -not $Execute
Write-Host "[CUTOVER] Mode: $(if ($DryRun) { 'DRY-RUN (pass -Execute to run)' } else { 'EXECUTE' }) | Repo: $RepoRoot"

if ($Execute) {
    $active = Get-CimInstance Win32_Process -Filter "Name='shale.exe'" | Where-Object { $_.CommandLine -match "--train" }
    if ($active) {
        throw "Refusing cutover while shale.exe --train is still running (PID $($active.ProcessId -join ','))."
    }
}

function Invoke-Step {
    param([string]$Label, [scriptblock]$Action, [string]$CmdPreview)
    Write-Host "`n[STEP] $Label" -ForegroundColor Cyan
    Write-Host "  $CmdPreview"
    if (-not $DryRun) {
        & $Action
        if ($LASTEXITCODE -ne 0) { throw "Step '$Label' failed with exit code $LASTEXITCODE" }
    }
}

# 1. Stop shale_monitor.exe so build\win\shale_monitor.exe can be overwritten
Invoke-Step "Stop shale_monitor.exe" {
    Get-Process -Name "shale_monitor" -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 1
} "Get-Process shale_monitor -ErrorAction SilentlyContinue | Stop-Process -Force"

# 2. Rebuild desktop shale.exe + shale_monitor.exe (activates #5-#10 + Matryoshka fix + phrase stopwords)
Invoke-Step "Build desktop binaries" {
    powershell -ExecutionPolicy Bypass -File scripts\desktop\build_desktop.ps1
} "powershell -ExecutionPolicy Bypass -File scripts\desktop\build_desktop.ps1"

# 2b. Ensure pure-C .silgate router exists beside .silemb
Invoke-Step "Ensure shale_emb_v2_6l384.silgate router" {
    if (-not (Test-Path $GateV2)) {
        if (-not (Test-Path $GateTsv)) {
            wsl python3 scripts/desktop/build_rag_gate_data.py
            if ($LASTEXITCODE -ne 0) { throw "build_rag_gate_data.py failed" }
        }
        & $ShaleExe --train-rag-gate $GateTsv $EmbV2 $Bpe $GateV2 --hidden 32 --epochs 60 --lr 0.004 --wd 0.002 --threads 12
    } else {
        Write-Host "  Found $GateV2"
    }
} "Verify $GateV2 (or train via shale.exe --train-rag-gate $GateTsv $EmbV2 $Bpe $GateV2)"

# 3. Promote staged BM25 index (or rebuild) + GPU-encode Hybrid v2 with Wiktionary + #9 + #10
Invoke-Step "Promote rag_open_v7_next.silrag & GPU-encode rag_open_v7_hybrid_v2.silrag" {
    if (Test-Path $NextIdx) {
        Move-Item -Force -Path $NextIdx -Destination $OpenIdx
        Write-Host "  Promoted $NextIdx -> $OpenIdx"
    } else {
        wsl python3 scripts/desktop/build_rag_packs.py --index-only --build-silrag --shale-bin build/win/shale.exe
        if ($LASTEXITCODE -ne 0) { throw "build_rag_packs.py failed" }
    }
    & $ShaleExe --build-rag-v2 $OpenIdx $EmbV2 $Bpe $HybridV2 --dim 256 --gpu
} "Promote $NextIdx -> $OpenIdx; shale.exe --build-rag-v2 $OpenIdx $EmbV2 $Bpe $HybridV2 --dim 256 --gpu"

# 4. Restart shale_monitor.exe daemon on port 8138
Invoke-Step "Restart shale_monitor.exe" {
    Start-Process -FilePath $MonitorExe -ArgumentList "--port $MonitorPort --log $PtLog" -WorkingDirectory $RepoRoot -WindowStyle Hidden
} "Start-Process $MonitorExe --port $MonitorPort --log $PtLog"

# 5. Live SIEVE 4K-16K GPU benchmark
if (-not $SkipSieveBench) {
    Invoke-Step "Run SIEVE 4K-16K GPU benchmark" {
        wsl python3 scripts/eval/bench_sieve_gpu.py --allow-gpu
    } "wsl python3 scripts/eval/bench_sieve_gpu.py --allow-gpu"
}

# 6. Launch Wave 18 cooldown + WSM + post-training pipeline
if (-not $SkipPostTrain) {
    $BaseFp32Wsl = "/mnt/f/shale-data/models/shale_moe15b_v7_${RunTag}_8k_fp32.sil"
    Invoke-Step "Launch Wave 18 post-training pipeline" {
        wsl python3 scripts/desktop/run_posttrain_pipeline.py --run-tag $RunTag --base-fp32 $BaseFp32Wsl --stages cooldown,wsm,posttrain --fs-opsd --allow-gpu
    } "wsl python3 scripts/desktop/run_posttrain_pipeline.py --run-tag $RunTag --base-fp32 $BaseFp32Wsl --stages cooldown,wsm,posttrain --fs-opsd --allow-gpu"
}

Write-Host "`n[CUTOVER] DONE ($(if ($DryRun) { 'dry-run' } else { 'live' }))." -ForegroundColor Green
