param(
    [string]$PrunePrefix = "",
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$modelsDir = Join-Path $root "models"
$archiveDir = Join-Path $modelsDir "archive"
$zipPath = Join-Path $archiveDir "historical_t158_models.zip"

if (-not (Test-Path $modelsDir)) {
    Write-Host "[PRUNE] No models directory found at $modelsDir"
    exit 0
}

function Get-ModelsBytes {
    $items = Get-ChildItem -Path $modelsDir -File -ErrorAction SilentlyContinue
    if (-not $items) { return 0L }
    return ($items | Measure-Object -Property Length -Sum).Sum
}

$keep = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
@(
    "tokenizer.silbpe",
    "shale_13m_15k.silckpt",
    "shale_13m_15k_best_fp32.sil",
    "shale_13m_15k_best_t158.sil",
    "shale_13m_15k_q4.sil",
    "shale_13m_sft_t158.sil",
    "shale_2m_8k_muon_best_t158.sil",
    "shale_2m_8k_muon_best_fp32.sil"
) | ForEach-Object { [void]$keep.Add($_) }

$beforeBytes = Get-ModelsBytes
Write-Host ("[PRUNE] Before: {0:N2} MB across {1} top-level files in models\" -f ($beforeBytes / 1MB), (Get-ChildItem -Path $modelsDir -File).Count)

$allFiles = Get-ChildItem -Path $modelsDir -File | Where-Object {
    $name = $_.Name
    if ($name -match '\.csv$' -or $name -match '\.zip$') { return $false }
    if ($keep.Contains($name)) { return $false }
    if ($PrunePrefix -eq "" -and $name -like "shale_25m*") { return $false }
    if ($PrunePrefix -ne "" -and $name -like "$PrunePrefix*") { return $true }
    if ($PrunePrefix -ne "") { return $false }
    return ($name -match '\.sil(ckpt)?(\.tmp)?$')
}

$toArchive = @()
$toDelete = @()

foreach ($f in $allFiles) {
    $n = $f.Name
    # Preserve historical T158 weights compressed in zip (prefer *_best_t158.sil or non-cal *_t158.sil if no best exists)
    if ($n -like "*_t158.sil" -and $n -notlike "*_cal*") {
        $bestSibling = $n -replace '_t158\.sil$', '_best_t158.sil'
        if ($n -like "*_best_t158.sil" -or -not (Test-Path (Join-Path $modelsDir $bestSibling))) {
            $toArchive += $f
            continue
        }
    }
    $toDelete += $f
}

if ($toArchive.Count -gt 0) {
    Write-Host ("[PRUNE] Archiving {0} historical T158 model(s) -> models\archive\historical_t158_models.zip" -f $toArchive.Count)
    foreach ($f in $toArchive) {
        Write-Host ("  [ZIP] {0} ({1:N2} MB)" -f $f.Name, ($f.Length / 1MB))
    }
    if (-not $WhatIf) {
        if (-not (Test-Path $archiveDir)) { New-Item -ItemType Directory -Force -Path $archiveDir | Out-Null }
        $paths = $toArchive | ForEach-Object { $_.FullName }
        Compress-Archive -Path $paths -DestinationPath $zipPath -CompressionLevel Optimal -Update
        if (-not (Test-Path $zipPath)) {
            throw "Failed to create archive $zipPath"
        }
        foreach ($f in $toArchive) {
            Remove-Item -LiteralPath $f.FullName -Force
        }
    }
} else {
    Write-Host "[PRUNE] No new historical T158 models to archive."
}

if ($toDelete.Count -gt 0) {
    Write-Host ("[PRUNE] Removing {0} redundant checkpoint / intermediate file(s):" -f $toDelete.Count)
    foreach ($f in $toDelete) {
        Write-Host ("  [DEL] {0} ({1:N2} MB)" -f $f.Name, ($f.Length / 1MB))
        if (-not $WhatIf) {
            Remove-Item -LiteralPath $f.FullName -Force
        }
    }
} else {
    Write-Host "[PRUNE] No redundant files to delete."
}

$afterBytes = Get-ModelsBytes
$zipBytes = if (Test-Path $zipPath) { (Get-Item $zipPath).Length } else { 0L }
$freedBytes = $beforeBytes - ($afterBytes + $zipBytes)
Write-Host ("[PRUNE] After : {0:N2} MB active + {1:N2} MB compressed archive | Net Freed: {2:N2} MB" -f ($afterBytes / 1MB), ($zipBytes / 1MB), ($freedBytes / 1MB))
