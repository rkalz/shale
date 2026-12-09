param(
    [string]$PrunePrefix = "",
    [double]$MaxGB = 10.0,
    [switch]$Force,
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$dataDir = Join-Path $root "data"
$modelsDir = Join-Path $root "models"
$archiveDir = Join-Path $modelsDir "archive"
$zipPath = Join-Path $archiveDir "historical_t158_models.zip"

if (-not (Test-Path $modelsDir)) {
    Write-Host "[PRUNE] No models directory found at $modelsDir"
    exit 0
}

function Get-DirTotalBytes {
    param([string]$DirPath)
    if (-not (Test-Path $DirPath)) { return 0L }
    $items = Get-ChildItem -Path $DirPath -Recurse -File -ErrorAction SilentlyContinue
    if (-not $items) { return 0L }
    return ($items | Measure-Object -Property Length -Sum).Sum
}

function Get-ModelsTotalBytes {
    return Get-DirTotalBytes $modelsDir
}

function Get-ModelsTopBytes {
    $items = Get-ChildItem -Path $modelsDir -File -ErrorAction SilentlyContinue
    if (-not $items) { return 0L }
    return ($items | Measure-Object -Property Length -Sum).Sum
}

$keep = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
@(
    "tokenizer.silbpe",
    "tokenizer_organic.silbpe",
    "smollm2_135m.silbpe",
    "smollm2_360m.silbpe",
    "baguettotron_321m.silbpe",
    "minicpm5_1b.silbpe",
    "tinyllama_1b.silbpe",
    "smollm2_135m_q4.sil",
    "smollm2_360m_q4.sil",
    "baguettotron_321m_q4.sil",
    "minicpm5_1b_q4.sil",
    "tinyllama_1b_q4.sil",
    "shale_2m_8k_muon_best_t158.sil",
    "shale_13m_15k_best_t158.sil",
    "shale_13m_sft5k_t158.sil",
    "shale_13m_organic_3k.silckpt",
    "shale_13m_organic_3k_best_t158.sil",
    "shale_13m_organic_sft_best_t158.sil",
    "shale_13m_organic_sft_t158.sil",
    "shale_25m_organic_2k.silckpt",
    "shale_25m_organic_2k_best_t158.sil"
) | ForEach-Object { [void]$keep.Add($_) }

$totalBeforeBytes = Get-ModelsTotalBytes
$dataBeforeBytes = Get-DirTotalBytes $dataDir
$combinedBeforeBytes = $totalBeforeBytes + $dataBeforeBytes
$capBytes = [int64]($MaxGB * 1024 * 1024 * 1024)
Write-Host ("[PRUNE] Usage : {0:N2} MB models\ + {1:N2} MB data\ = {2:N2} MB combined (cap {3:N2} MB / {4:N2} GB)" -f ($totalBeforeBytes / 1MB), ($dataBeforeBytes / 1MB), ($combinedBeforeBytes / 1MB), ($capBytes / 1MB), $MaxGB)

if (-not $Force -and $PrunePrefix -eq "" -and $combinedBeforeBytes -lt $capBytes) {
    Write-Host "[PRUNE] Under cap -- nothing pruned (pass -Force to prune now)."
    exit 0
}

$beforeTopBytes = Get-ModelsTopBytes
$allFiles = Get-ChildItem -Path $modelsDir -File | Where-Object {
    $name = $_.Name
    if ($name -match '\.csv$' -or $name -match '\.zip$') { return $false }
    if ($PrunePrefix -ne "") {
        if ($keep.Contains($name)) { return $false }
        return ($name -like "$PrunePrefix*")
    }
    if ($keep.Contains($name)) { return $false }
    return ($name -match '\.sil(ckpt)?(\.tmp)?$')
}

$toArchive = @()
$toDelete = @()

foreach ($f in $allFiles) {
    $n = $f.Name
    # Preserve historical non-cal T158 weights compressed in zip (prefer *_best_t158.sil or non-cal *_t158.sil if no best exists)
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
    Write-Host ("[PRUNE] Removing {0} unused/redundant checkpoint or intermediate file(s):" -f $toDelete.Count)
    foreach ($f in $toDelete) {
        Write-Host ("  [DEL] {0} ({1:N2} MB)" -f $f.Name, ($f.Length / 1MB))
        if (-not $WhatIf) {
            Remove-Item -LiteralPath $f.FullName -Force
        }
    }
} else {
    Write-Host "[PRUNE] No redundant files to delete."
}

$totalAfterBytes = Get-ModelsTotalBytes
$zipBytes = if (Test-Path $zipPath) { (Get-Item $zipPath).Length } else { 0L }
$freedBytes = $totalBeforeBytes - $totalAfterBytes
Write-Host ("[PRUNE] After : {0:N2} MB total ({1:N2} MB active + {2:N2} MB archive) | Net Freed: {3:N2} MB" -f ($totalAfterBytes / 1MB), ((Get-ModelsTopBytes) / 1MB), ($zipBytes / 1MB), ($freedBytes / 1MB))
