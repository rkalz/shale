param(
    [double]$MaxGB = 10.0,
    [switch]$CompressTrain,
    [switch]$Force,
    [switch]$WhatIf
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$dataDir = Join-Path $root "data"
$modelsDir = Join-Path $root "models"
$rawDir = Join-Path $dataDir "raw"
$archiveDir = Join-Path $dataDir "archive"

if (-not (Test-Path $dataDir)) {
    Write-Host "[DATA-PRUNE] No data directory found at $dataDir"
    exit 0
}

function Get-DirTotalBytes {
    param([string]$DirPath)
    if (-not (Test-Path $DirPath)) { return 0L }
    $items = Get-ChildItem -Path $DirPath -Recurse -File -ErrorAction SilentlyContinue
    if (-not $items) { return 0L }
    return ($items | Measure-Object -Property Length -Sum).Sum
}

function Get-DataTotalBytes {
    return Get-DirTotalBytes $dataDir
}

$beforeBytes = Get-DataTotalBytes
$combinedBytes = $beforeBytes + (Get-DirTotalBytes $modelsDir)
$capBytes = [int64]($MaxGB * 1024 * 1024 * 1024)
Write-Host ("[DATA-PRUNE] Usage : {0:N2} MB data\ + {1:N2} MB models\ = {2:N2} MB combined (cap {3:N2} MB / {4:N2} GB)" -f ($beforeBytes / 1MB), ((Get-DirTotalBytes $modelsDir) / 1MB), ($combinedBytes / 1MB), ($capBytes / 1MB), $MaxGB)

if (-not $Force -and -not $CompressTrain -and $combinedBytes -lt $capBytes) {
    Write-Host "[DATA-PRUNE] Under cap -- nothing pruned (pass -Force or -CompressTrain to clean/compress now)."
    exit 0
}

$requiredBuilt = @(
    (Join-Path $dataDir "organic_train.txt"),
    (Join-Path $dataDir "organic_valid.txt"),
    (Join-Path $dataDir "wikitext103_valid.txt"),
    (Join-Path $dataDir "organic_sft.txt")
)
$allBuiltPresent = $true
foreach ($p in $requiredBuilt) {
    if (-not (Test-Path $p)) { $allBuiltPresent = $false; break }
}

if (Test-Path $rawDir) {
    if ($allBuiltPresent) {
        $rawBytes = (Get-ChildItem -Path $rawDir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
        Write-Host ("[DATA-PRUNE] Removing raw source cache {0} ({1:N2} MB)" -f $rawDir, ($rawBytes / 1MB))
        if (-not $WhatIf) {
            Remove-Item -LiteralPath $rawDir -Recurse -Force
        }
    } else {
        Write-Host "[DATA-PRUNE] Skipping data\raw removal because built organic splits are not all present yet."
    }
}

$synthFiles = @("tinystories_train_60m.txt", "shale_sft.txt", "shale_sft_5k.txt")
$synthPaths = @()
foreach ($name in $synthFiles) {
    $fp = Join-Path $dataDir $name
    if (Test-Path $fp) { $synthPaths += $fp }
}
if ($synthPaths.Count -gt 0) {
    $synthZip = Join-Path $archiveDir "retired_synthetic_data.zip"
    Write-Host ("[DATA-PRUNE] Compressing {0} retired synthetic dataset(s) -> {1}" -f $synthPaths.Count, $synthZip)
    foreach ($fp in $synthPaths) {
        Write-Host ("  [ZIP] {0} ({1:N2} MB)" -f (Split-Path -Leaf $fp), ((Get-Item $fp).Length / 1MB))
    }
    if (-not $WhatIf) {
        if (-not (Test-Path $archiveDir)) { New-Item -ItemType Directory -Force -Path $archiveDir | Out-Null }
        Compress-Archive -Path $synthPaths -DestinationPath $synthZip -CompressionLevel Optimal -Update
        if (-not (Test-Path $synthZip)) { throw "Failed to create $synthZip" }
        foreach ($fp in $synthPaths) { Remove-Item -LiteralPath $fp -Force }
    }
}

if ($CompressTrain) {
    $trainFiles = @("organic_train.txt", "organic_sft.txt")
    $trainPaths = @()
    foreach ($name in $trainFiles) {
        $fp = Join-Path $dataDir $name
        if (Test-Path $fp) { $trainPaths += $fp }
    }
    if ($trainPaths.Count -gt 0) {
        $trainZip = Join-Path $archiveDir "organic_train_data.zip"
        Write-Host ("[DATA-PRUNE] Compressing {0} finished organic training dataset(s) -> {1}" -f $trainPaths.Count, $trainZip)
        foreach ($fp in $trainPaths) {
            Write-Host ("  [ZIP] {0} ({1:N2} MB)" -f (Split-Path -Leaf $fp), ((Get-Item $fp).Length / 1MB))
        }
        if (-not $WhatIf) {
            if (-not (Test-Path $archiveDir)) { New-Item -ItemType Directory -Force -Path $archiveDir | Out-Null }
            Compress-Archive -Path $trainPaths -DestinationPath $trainZip -CompressionLevel Optimal -Update
            if (-not (Test-Path $trainZip)) { throw "Failed to create $trainZip" }
            foreach ($fp in $trainPaths) { Remove-Item -LiteralPath $fp -Force }
        }
    }
}

$afterBytes = Get-DataTotalBytes
$freedBytes = $beforeBytes - $afterBytes
Write-Host ("[DATA-PRUNE] After : {0:N2} MB across data\ | Net Freed: {1:N2} MB" -f ($afterBytes / 1MB), ($freedBytes / 1MB))
