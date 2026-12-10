param(
    [switch]$DownloadOnly,
    [switch]$BuildOnly,
    [switch]$KeepRaw,
    [switch]$Force,
    [switch]$V2,
    [switch]$V3,
    [switch]$V4
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$rawDir = Join-Path $root "data\raw\organic"
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

$userAgent = "Shale-Organic-Corpus/1.0 (https://github.com/rkalz/shale)"

function Fetch-File {
    param(
        [string]$Url,
        [string]$DestPath,
        [int64]$MinBytes
    )
    if (-not $Force -and (Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ge $MinBytes)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
        return
    }
    $tmp = "$DestPath.tmp"
    Write-Host "[FETCH] Downloading $(Split-Path -Leaf $DestPath) ..."
    & curl.exe -fL --retry 3 -C - -sS -A $userAgent -o $tmp $Url
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tmp)) {
        throw "Failed to download $Url"
    }
    $len = (Get-Item $tmp).Length
    if ($len -lt $MinBytes) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
        throw "Downloaded file $DestPath is too small ($len bytes < $MinBytes), possible LFS pointer or HTML error."
    }
    Move-Item -Force $tmp $DestPath
    Write-Host ("[FETCH] Saved : {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ($len / 1MB))
}

function Fetch-FileWithFallback {
    param(
        [string[]]$Urls,
        [string]$DestPath,
        [int64]$MinBytes
    )
    if (-not $Force -and (Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ge $MinBytes)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
        return
    }
    foreach ($u in $Urls) {
        try {
            Fetch-File $u $DestPath $MinBytes
            return
        } catch {
            Write-Host "[FETCH] Fallback after failing $u : $_"
        }
    }
    throw "All fallback URLs failed for $DestPath"
}

function Fetch-WikiText103Split {
    param(
        [string]$Split,
        [string]$DestPath,
        [int]$DefaultTotal
    )
    if (-not $Force -and (Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ge 500KB)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
        return
    }
    Write-Host "[FETCH] Downloading official WikiText-103 (wikitext-103-raw-v1) $Split split..."
    $sb = [System.Text.StringBuilder]::new()
    $offset = 0
    $total = $DefaultTotal
    while ($offset -lt $total) {
        $url = "https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-103-raw-v1&split=$Split&offset=$offset&length=100"
        $jsonStr = $null
        for ($try = 0; $try -lt 4; $try++) {
            $jsonStr = & curl.exe -fL -sS -A $userAgent $url
            if ($LASTEXITCODE -eq 0 -and $jsonStr) { break }
            Start-Sleep -Seconds 2
        }
        if (-not $jsonStr) { throw "Failed to fetch WikiText-103 $Split page at offset=$offset" }
        $obj = $jsonStr | ConvertFrom-Json
        if ($obj.num_rows_total) { $total = [int]$obj.num_rows_total }
        foreach ($r in $obj.rows) {
            [void]$sb.AppendLine($r.row.text)
        }
        $offset += $obj.rows.Count
        if ($obj.rows.Count -eq 0) { break }
    }
    $tmpWt = "$DestPath.tmp"
    [System.IO.File]::WriteAllText($tmpWt, $sb.ToString(), [System.Text.UTF8Encoding]::new($false))
    if ((Get-Item $tmpWt).Length -lt 500KB) {
        throw "WikiText-103 $Split output unexpectedly small."
    }
    Move-Item -Force $tmpWt $DestPath
    Write-Host ("[FETCH] Saved : {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
}

function Fetch-FineWebEduSample {
    param(
        [string]$DestPath,
        [int64]$TargetBytes
    )
    $minKeep = [int64]($TargetBytes * 0.85)
    if (-not $Force -and (Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ge $minKeep)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
        return
    }
    Write-Host "[FETCH] Downloading HuggingFaceFW/fineweb-edu (sample-10BT) educational prose sample..."
    $tmpFw = "$DestPath.tmp"
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    $sw = [System.IO.StreamWriter]::new($tmpFw, $false, $utf8)
    $writtenBytes = [int64]0
    $docCount = 0
    $sources = @(
        @{ Name = "fineweb-edu"; UrlBase = "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb-edu&config=sample-10BT&split=train" },
        @{ Name = "wikipedia-en"; UrlBase = "https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.en&split=train" }
    )
    try {
        foreach ($src in $sources) {
            if ($writtenBytes -ge $TargetBytes) { break }
            $offset = 0
            $failStreak = 0
            Write-Host "[FETCH] Streaming $($src.Name) rows via datasets-server..."
            while ($writtenBytes -lt $TargetBytes -and $failStreak -lt 3) {
                $url = "$($src.UrlBase)&offset=$offset&length=100"
                $jsonStr = $null
                for ($try = 0; $try -lt 4; $try++) {
                    $jsonStr = & curl.exe -fL -sS -A $userAgent $url
                    if ($LASTEXITCODE -eq 0 -and $jsonStr) { break }
                    Start-Sleep -Seconds (2 * ($try + 1))
                }
                if (-not $jsonStr) {
                    $failStreak++
                    Write-Host "[FETCH] $($src.Name) request failed at offset=$offset (streak=$failStreak)"
                    Start-Sleep -Seconds 3
                    continue
                }
                $obj = $null
                try { $obj = $jsonStr | ConvertFrom-Json } catch { $failStreak++; continue }
                if (-not $obj -or -not $obj.rows -or $obj.rows.Count -eq 0) { break }
                $failStreak = 0
                foreach ($r in $obj.rows) {
                    $txt = [string]$r.row.text
                    if ($txt -and $txt.Length -ge 300) {
                        $sw.WriteLine($txt)
                        $sw.WriteLine("")
                        $writtenBytes += $utf8.GetByteCount($txt) + 2
                        $docCount++
                        if ($writtenBytes -ge $TargetBytes) { break }
                    }
                }
                $offset += $obj.rows.Count
                if (($docCount % 2000) -lt 100) {
                    Write-Host ("[FETCH] {0}: {1} docs ({2:N2} MB)" -f $src.Name, $docCount, ($writtenBytes / 1MB))
                }
            }
            if ($writtenBytes -lt $TargetBytes) {
                Write-Host ("[FETCH] Switching/continuing with fallback after {0} ({1:N2} MB so far)..." -f $src.Name, ($writtenBytes / 1MB))
            }
        }
    } finally {
        $sw.Dispose()
    }
    if ($writtenBytes -lt $minKeep) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmpFw
        throw "FineWeb-Edu/Wiki sample unexpectedly small ($writtenBytes bytes < $minKeep)."
    }
    Move-Item -Force $tmpFw $DestPath
    Write-Host ("[FETCH] Saved : {0} ({1:N2} MB, {2} docs)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB), $docCount)
}

function Fetch-FineWebEduV4 {
    param(
        [string]$AllPath,
        [string]$HighPath,
        [int64]$TargetAllBytes,
        [int64]$TargetHighBytes
    )
    $minAll  = [int64]($TargetAllBytes * 0.85)
    $minHigh = [int64]($TargetHighBytes * 0.75)
    if (-not $Force -and (Test-Path $AllPath) -and (Test-Path $HighPath) -and
        ((Get-Item $AllPath).Length -ge $minAll) -and ((Get-Item $HighPath).Length -ge $minHigh)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB) & {2} ({3:N2} MB)" -f (Split-Path -Leaf $AllPath), ((Get-Item $AllPath).Length / 1MB), (Split-Path -Leaf $HighPath), ((Get-Item $HighPath).Length / 1MB))
        return
    }
    Write-Host "[FETCH] Streaming HuggingFaceFW/fineweb-edu (sample-10BT) for v4 + high-score cooldown..."
    $tmpAll  = "$AllPath.tmp"
    $tmpHigh = "$HighPath.tmp"
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    $swAll  = [System.IO.StreamWriter]::new($tmpAll,  $false, $utf8)
    $swHigh = [System.IO.StreamWriter]::new($tmpHigh, $false, $utf8)
    $allBytes  = [int64]0
    $highBytes = [int64]0
    $docCount  = 0
    $highCount = 0
    $sources = @(
        @{ Name = "fineweb-edu"; UrlBase = "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb-edu&config=sample-10BT&split=train" },
        @{ Name = "wikipedia-en"; UrlBase = "https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.en&split=train" }
    )
    try {
        foreach ($src in $sources) {
            if ($allBytes -ge $TargetAllBytes -and $highBytes -ge $TargetHighBytes) { break }
            $offset = 0
            $failStreak = 0
            Write-Host "[FETCH] Streaming $($src.Name) rows via datasets-server..."
            while (($allBytes -lt $TargetAllBytes -or $highBytes -lt $TargetHighBytes) -and $failStreak -lt 5 -and $offset -lt 60000) {
                $url = "$($src.UrlBase)&offset=$offset&length=100"
                $jsonStr = $null
                for ($try = 0; $try -lt 4; $try++) {
                    $jsonStr = & curl.exe -fL -sS -A $userAgent $url
                    if ($LASTEXITCODE -eq 0 -and $jsonStr) { break }
                    Start-Sleep -Seconds (2 * ($try + 1))
                }
                if (-not $jsonStr) {
                    $failStreak++
                    Write-Host "[FETCH] $($src.Name) failed at offset=$offset (streak=$failStreak)"
                    Start-Sleep -Seconds 3
                    continue
                }
                $obj = $null
                try { $obj = $jsonStr | ConvertFrom-Json } catch { $failStreak++; continue }
                if (-not $obj -or -not $obj.rows -or $obj.rows.Count -eq 0) { break }
                $failStreak = 0
                foreach ($r in $obj.rows) {
                    $txt = [string]$r.row.text
                    if (-not $txt -or $txt.Length -lt 300) { continue }
                    $norm = $txt.Replace("`r`n", "`n").Replace("`n`n", "`n").Trim()
                    $bLen = $utf8.GetByteCount($norm) + 2
                    $isHigh = $false
                    if ($src.Name -eq "wikipedia-en") {
                        $isHigh = ($norm.Length -ge 800)
                    } else {
                        $sc = 0.0
                        $isc = 0
                        if ($null -ne $r.row.score) { $sc = [double]$r.row.score }
                        if ($null -ne $r.row.int_score) { $isc = [int]$r.row.int_score }
                        $thresh = if ($offset -gt 25000 -and $highBytes -lt $minHigh) { 3.0 } else { 3.45 }
                        if ($sc -ge $thresh -or $isc -ge 4) { $isHigh = $true }
                    }
                    if ($isHigh -and $highBytes -lt $TargetHighBytes) {
                        $swHigh.WriteLine($norm)
                        $swHigh.WriteLine("")
                        $highBytes += $bLen
                        $highCount++
                    }
                    if ($allBytes -lt $TargetAllBytes) {
                        $swAll.WriteLine($norm)
                        $swAll.WriteLine("")
                        $allBytes += $bLen
                        $docCount++
                    }
                    if ($allBytes -ge $TargetAllBytes -and $highBytes -ge $TargetHighBytes) { break }
                }
                $offset += $obj.rows.Count
                if (($offset % 3000) -eq 0) {
                    Write-Host ("[FETCH] {0}: offset={1} all={2:N2} MB high={3:N2} MB" -f $src.Name, $offset, ($allBytes / 1MB), ($highBytes / 1MB))
                }
            }
        }
    } finally {
        $swAll.Dispose()
        $swHigh.Dispose()
    }
    if ($allBytes -lt $minAll -or $highBytes -lt $minHigh) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmpAll, $tmpHigh
        throw "FineWeb-Edu v4 fetch too small (all=$allBytes high=$highBytes)."
    }
    Move-Item -Force $tmpAll  $AllPath
    Move-Item -Force $tmpHigh $HighPath
    Write-Host ("[FETCH] Saved : {0} ({1:N2} MB, {2} docs) & {3} ({4:N2} MB, {5} high docs)" -f (Split-Path -Leaf $AllPath), ((Get-Item $AllPath).Length / 1MB), $docCount, (Split-Path -Leaf $HighPath), ((Get-Item $HighPath).Length / 1MB), $highCount)
}

function Fetch-HfQaJsonl {
    param(
        [string]$Dataset,
        [string]$Config,
        [string]$Split,
        [string]$DestPath,
        [int]$TargetRows,
        [string]$Mode
    )
    if (-not $Force -and (Test-Path $DestPath) -and ((Get-Item $DestPath).Length -ge 200KB)) {
        Write-Host ("[FETCH] Cached: {0} ({1:N2} MB)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB))
        return
    }
    Write-Host "[FETCH] Streaming $Dataset ($Config/$Split, up to $TargetRows rows)..."
    $tmp = "$DestPath.tmp"
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    $sw = [System.IO.StreamWriter]::new($tmp, $false, $utf8)
    $offset = 0
    $saved = 0
    $failStreak = 0
    try {
        while ($offset -lt $TargetRows -and $failStreak -lt 4) {
            $len = [Math]::Min(100, $TargetRows - $offset)
            $url = "https://datasets-server.huggingface.co/rows?dataset=$Dataset&config=$Config&split=$Split&offset=$offset&length=$len"
            $jsonStr = $null
            for ($try = 0; $try -lt 4; $try++) {
                $jsonStr = & curl.exe -fL -sS -A $userAgent $url
                if ($LASTEXITCODE -eq 0 -and $jsonStr) { break }
                Start-Sleep -Seconds (2 * ($try + 1))
            }
            if (-not $jsonStr) { $failStreak++; Start-Sleep -Seconds 3; continue }
            $obj = $null
            try { $obj = $jsonStr | ConvertFrom-Json } catch { $failStreak++; continue }
            if (-not $obj -or -not $obj.rows -or $obj.rows.Count -eq 0) { break }
            $failStreak = 0
            foreach ($r in $obj.rows) {
                if ($Mode -eq "squad") {
                    $ctx = [string]$r.row.context
                    $q   = [string]$r.row.question
                    $ans = ""
                    if ($r.row.answers -and $r.row.answers.text -and $r.row.answers.text.Count -gt 0) {
                        $ans = [string]$r.row.answers.text[0]
                    }
                    if ($ctx -and $q -and $ans) {
                        $rec = [pscustomobject]@{ context = $ctx; question = $q; answer = $ans } | ConvertTo-Json -Compress
                        $sw.WriteLine($rec)
                        $saved++
                    }
                } else {
                    $sup = [string]$r.row.support
                    $q   = [string]$r.row.question
                    $ans = [string]$r.row.correct_answer
                    if ($sup -and $q -and $ans) {
                        $rec = [pscustomobject]@{ support = $sup; question = $q; answer = $ans } | ConvertTo-Json -Compress
                        $sw.WriteLine($rec)
                        $saved++
                    }
                }
            }
            $offset += $obj.rows.Count
        }
    } finally {
        $sw.Dispose()
    }
    if ($saved -lt 500 -or (Get-Item $tmp).Length -lt 100KB) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
        throw "Failed to fetch enough rows from $Dataset ($saved rows)."
    }
    Move-Item -Force $tmp $DestPath
    Write-Host ("[FETCH] Saved : {0} ({1:N2} MB, {2} rows)" -f (Split-Path -Leaf $DestPath), ((Get-Item $DestPath).Length / 1MB), $saved)
}

$wikiRaw      = Join-Path $rawDir "simple_wiki.txt"
$gutRaw       = Join-Path $rawDir "gutenberg.txt"
$bncRaw       = Join-Path $rawDir "babylm_bnc_spoken.txt"
$childesRaw   = Join-Path $rawDir "babylm_childes.txt"
$subsRaw      = Join-Path $rawDir "babylm_open_subtitles.txt"
$switchRaw    = Join-Path $rawDir "babylm_switchboard.txt"
$wt103Raw     = Join-Path $rawDir "wikitext103_valid_raw.txt"
$wt103TestRaw = Join-Path $rawDir "wikitext103_test_raw.txt"
$dollyRaw       = Join-Path $rawDir "dolly15k.jsonl"
$oasst2Raw      = Join-Path $rawDir "oasst2_ready.trees.jsonl.gz"
$finewebRaw     = Join-Path $rawDir "fineweb_edu_sample.txt"
$finewebV4Raw   = Join-Path $rawDir "fineweb_edu_v4.txt"
$finewebHighRaw = Join-Path $rawDir "fineweb_edu_high_v4.txt"
$squadRaw       = Join-Path $rawDir "squad_train.jsonl"
$sciqRaw        = Join-Path $rawDir "sciq_train.jsonl"

if (-not $BuildOnly) {
    # 1. Pretraining organic corpora (BabyLM 2026 human-written datasets)
    Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/simple_wiki.train.txt" $wikiRaw 50MB
    Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/gutenberg.train.txt"   $gutRaw  100MB
    if ($V2 -or $V3 -or $V4) {
        Fetch-FileWithFallback @("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/bnc_spoken.train.txt", "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/bnc_spoken.train.txt") $bncRaw 1MB
        Fetch-FileWithFallback @("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/childes.train.txt", "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/childes.train.txt") $childesRaw 5MB
        Fetch-FileWithFallback @("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/open_subtitles.train.txt", "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/open_subtitles.train.txt") $subsRaw 5MB
        Fetch-FileWithFallback @("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/switchboard.train.txt", "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/switchboard.train.txt") $switchRaw 50KB
        if ($V2) {
            Fetch-WikiText103Split "test" $wt103TestRaw 4358
        }
        if ($V3) {
            Fetch-FineWebEduSample $finewebRaw 50MB
        }
        if ($V4) {
            Fetch-FineWebEduV4 $finewebV4Raw $finewebHighRaw 90MB 20MB
            Fetch-HfQaJsonl "rajpurkar%2Fsquad" "plain_text" "train" $squadRaw 6000 "squad"
            Fetch-HfQaJsonl "allenai%2Fsciq" "default" "train" $sciqRaw 5000 "sciq"
        }
    } else {
        Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/bnc_spoken.train.txt" $bncRaw 1MB
        Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/childes.train.txt" $childesRaw 5MB
        Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/open_subtitles.train.txt" $subsRaw 5MB
        Fetch-File "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/switchboard.train.txt" $switchRaw 50KB
        Fetch-WikiText103Split "validation" $wt103Raw 3760
    }

    # 3. 100% Human-Authored SFT datasets (Databricks Dolly 15k + OpenAssistant OASST2)
    Fetch-File "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl" $dollyRaw 5MB
    Fetch-File "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.trees.jsonl.gz" $oasst2Raw 5MB

    if ($DownloadOnly) {
        exit 0
    }
}

$reqList = if ($V4) {
    @($finewebV4Raw, $finewebHighRaw, $squadRaw, $sciqRaw, $wikiRaw, $gutRaw, $bncRaw, $childesRaw, $subsRaw, $switchRaw, $dollyRaw, $oasst2Raw)
} elseif ($V3) {
    @($finewebRaw, $wikiRaw, $gutRaw, $bncRaw, $childesRaw, $subsRaw, $switchRaw, $dollyRaw, $oasst2Raw)
} elseif ($V2) {
    @($wikiRaw, $gutRaw, $bncRaw, $childesRaw, $subsRaw, $switchRaw, $wt103TestRaw, $dollyRaw, $oasst2Raw)
} else {
    @($wikiRaw, $gutRaw, $bncRaw, $childesRaw, $subsRaw, $switchRaw, $wt103Raw, $dollyRaw, $oasst2Raw)
}
foreach ($req in $reqList) {
    if (-not (Test-Path $req)) {
        throw "Missing required raw file: $req. Run with -DownloadOnly first."
    }
}

$code = @'
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Web.Script.Serialization;

public static class OrganicSuiteBuilder {
    private static readonly UTF8Encoding Utf8NoBom = new UTF8Encoding(false);

    private static string NormalizePunct(string s) {
        if (string.IsNullOrEmpty(s)) return "";
        StringBuilder sb = new StringBuilder(s.Length);
        bool prevSpace = false;
        for (int i = 0; i < s.Length; i++) {
            char c = s[i];
            if (c == '\u2018' || c == '\u2019') c = '\'';
            else if (c == '\u201C' || c == '\u201D') c = '"';
            else if (c == '\u2013' || c == '\u2014') c = '-';
            else if (c == '\u00A0') c = ' ';
            else if (c == '\r') continue;

            if (c == '\t' || c == ' ') {
                if (!prevSpace) sb.Append(' ');
                prevSpace = true;
            } else {
                sb.Append(c);
                prevSpace = false;
            }
        }
        return sb.ToString();
    }

    private static string SanitizeSingleBlock(string s) {
        if (string.IsNullOrEmpty(s)) return "";
        string n = NormalizePunct(s).Trim();
        while (n.Contains("\n\n")) n = n.Replace("\n\n", "\n");
        n = n.Replace("Assistant:", "Assistant -").Replace("User:", "User -");
        return n.Trim();
    }

    private static void SplitTrainValidText(string path, out string trainPart, out string validPart) {
        string raw = File.ReadAllText(path, Encoding.UTF8);
        raw = raw.Replace("\r\n", "\n").Replace("\r", "\n");
        int splitIdx = (int)(raw.Length * 0.93);
        int nn = raw.IndexOf("\n\n", splitIdx, StringComparison.Ordinal);
        if (nn >= 0 && nn - splitIdx < 8192) {
            splitIdx = nn + 2;
        } else {
            int n1 = raw.IndexOf('\n', splitIdx);
            if (n1 >= 0) splitIdx = n1 + 1;
        }
        trainPart = raw.Substring(0, splitIdx);
        validPart = raw.Substring(splitIdx);
    }

    private static List<string> ChunkText(string text, int targetBytes) {
        List<string> chunks = new List<string>();
        StringBuilder cur = new StringBuilder();
        using (StringReader sr = new StringReader(text)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                string clean = NormalizePunct(line).Trim();
                if (clean.Length == 0) {
                    if (cur.Length > 0 && cur.Length >= targetBytes) {
                        chunks.Add(cur.ToString().Trim());
                        cur.Length = 0;
                    } else if (cur.Length > 0 && !cur.ToString().EndsWith("\n\n")) {
                        cur.Append("\n\n");
                    }
                    continue;
                }
                if (cur.Length > 0 && cur.Length + 1 + clean.Length > targetBytes + 1024 && cur.Length >= targetBytes / 2) {
                    chunks.Add(cur.ToString().Trim());
                    cur.Length = 0;
                }
                if (cur.Length > 0 && !cur.ToString().EndsWith("\n")) cur.Append('\n');
                cur.Append(clean);
                if (cur.Length >= targetBytes) {
                    chunks.Add(cur.ToString().Trim());
                    cur.Length = 0;
                }
            }
        }
        if (cur.Length >= 256) chunks.Add(cur.ToString().Trim());
        return chunks;
    }

    private static void Shuffle<T>(List<T> list, Random rng) {
        for (int i = list.Count - 1; i > 0; i--) {
            int j = rng.Next(i + 1);
            T tmp = list[i];
            list[i] = list[j];
            list[j] = tmp;
        }
    }

    private static List<string> TakeUpToBytes(List<string> items, long maxBytes, out long totalBytes) {
        List<string> sel = new List<string>();
        totalBytes = 0;
        for (int i = 0; i < items.Count; i++) {
            int b = Utf8NoBom.GetByteCount(items[i]);
            if (totalBytes > 0 && totalBytes + b > maxBytes) break;
            sel.Add(items[i]);
            totalBytes += b;
        }
        return sel;
    }

    private static string GetStr(Dictionary<string, object> d, string key) {
        object v;
        return (d != null && d.TryGetValue(key, out v) && v != null) ? v.ToString() : "";
    }

    private static bool GetBool(Dictionary<string, object> d, string key) {
        object v;
        if (d != null && d.TryGetValue(key, out v) && v is bool) return (bool)v;
        return false;
    }

    private static int GetInt(Dictionary<string, object> d, string key, int defVal) {
        object v;
        if (d != null && d.TryGetValue(key, out v) && v != null) {
            int r;
            if (int.TryParse(v.ToString(), out r)) return r;
        }
        return defVal;
    }

    private static bool HasCleanSftLength(string p, string r) {
        if (p.Length < 4 || p.Length > 200 || r.Length < 15 || r.Length > 280) return false;
        if (p.Contains("http://") || p.Contains("https://") || p.Contains("```")) return false;
        if (r.Contains("http://") || r.Contains("https://") || r.Contains("```")) return false;
        return true;
    }

    private static Dictionary<string, object> PickBestReply(Dictionary<string, object> node, string wantRole) {
        object repObj;
        if (!node.TryGetValue("replies", out repObj) || repObj == null) return null;
        IList arr = repObj as IList;
        if (arr == null || arr.Count == 0) return null;

        Dictionary<string, object> best = null;
        int bestRank = int.MaxValue;
        for (int i = 0; i < arr.Count; i++) {
            Dictionary<string, object> ch = arr[i] as Dictionary<string, object>;
            if (ch == null) continue;
            if (GetBool(ch, "deleted") || GetBool(ch, "synthetic")) continue;
            string role = GetStr(ch, "role");
            string lang = GetStr(ch, "lang");
            if (!string.Equals(role, wantRole, StringComparison.OrdinalIgnoreCase)) continue;
            if (!string.IsNullOrEmpty(lang) && !string.Equals(lang, "en", StringComparison.OrdinalIgnoreCase)) continue;
            int rank = GetInt(ch, "rank", 99);
            if (best == null || rank < bestRank) {
                best = ch;
                bestRank = rank;
            }
        }
        return best;
    }

    public static void BuildAll(
        string wikiPath, string gutPath, string[] babylmPaths,
        string wt103RawPath, string dollyPath, string oasst2GzPath,
        string trainOut, string validOut, string wt103Out, string sftOut)
    {
        string wt, wv, gt, gv;
        SplitTrainValidText(wikiPath, out wt, out wv);
        SplitTrainValidText(gutPath,  out gt, out gv);

        List<string> wikiTrainChunks = ChunkText(wt, 3500);
        List<string> wikiValidChunks = ChunkText(wv, 3500);
        List<string> gutTrainChunks  = ChunkText(gt, 3500);
        List<string> gutValidChunks  = ChunkText(gv, 3500);

        List<string> babyTrainChunks = new List<string>();
        List<string> babyValidChunks = new List<string>();
        foreach (string bp in babylmPaths) {
            string bt, bv;
            SplitTrainValidText(bp, out bt, out bv);
            babyTrainChunks.AddRange(ChunkText(bt, 3500));
            babyValidChunks.AddRange(ChunkText(bv, 3500));
        }

        Shuffle(wikiTrainChunks, new Random(202604));
        Shuffle(gutTrainChunks,  new Random(202605));
        Shuffle(babyTrainChunks, new Random(202606));
        Shuffle(wikiValidChunks, new Random(202607));
        Shuffle(gutValidChunks,  new Random(202608));
        Shuffle(babyValidChunks, new Random(202609));

        long bWikiTr, bGutTr, bBabyTr;
        long bWikiVa, bGutVa, bBabyVa;
        List<string> selWikiTr = TakeUpToBytes(wikiTrainChunks, 24L * 1024L * 1024L, out bWikiTr);
        List<string> selGutTr  = TakeUpToBytes(gutTrainChunks,  24L * 1024L * 1024L, out bGutTr);
        List<string> selBabyTr = TakeUpToBytes(babyTrainChunks, 12L * 1024L * 1024L, out bBabyTr);

        List<string> selWikiVa = TakeUpToBytes(wikiValidChunks, 1600L * 1024L, out bWikiVa);
        List<string> selGutVa  = TakeUpToBytes(gutValidChunks,  1600L * 1024L, out bGutVa);
        List<string> selBabyVa = TakeUpToBytes(babyValidChunks,  800L * 1024L, out bBabyVa);

        List<string> allTrain = new List<string>(selWikiTr.Count + selGutTr.Count + selBabyTr.Count);
        allTrain.AddRange(selWikiTr);
        allTrain.AddRange(selGutTr);
        allTrain.AddRange(selBabyTr);
        Shuffle(allTrain, new Random(202610));

        List<string> allValid = new List<string>(selWikiVa.Count + selGutVa.Count + selBabyVa.Count);
        allValid.AddRange(selWikiVa);
        allValid.AddRange(selGutVa);
        allValid.AddRange(selBabyVa);
        Shuffle(allValid, new Random(202611));

        using (StreamWriter sw = new StreamWriter(trainOut, false, Utf8NoBom)) {
            for (int i = 0; i < allTrain.Count; i++) {
                if (i > 0) sw.Write("\n<|endoftext|>\n");
                sw.Write(allTrain[i]);
            }
            sw.Write('\n');
        }
        using (StreamWriter sw = new StreamWriter(validOut, false, Utf8NoBom)) {
            for (int i = 0; i < allValid.Count; i++) {
                if (i > 0) sw.Write("\n\n");
                sw.Write(allValid[i]);
            }
            sw.Write('\n');
        }

        // Clean official WikiText-103 validation split (no EOS marker)
        string wtRawText = File.ReadAllText(wt103RawPath, Encoding.UTF8).Replace("\r\n", "\n").Replace("\r", "\n");
        StringBuilder wtClean = new StringBuilder(wtRawText.Length);
        int blankRun = 0;
        using (StringReader sr = new StringReader(wtRawText)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                string t = NormalizePunct(line).Trim();
                if (t.Length == 0) {
                    blankRun++;
                    if (blankRun <= 1 && wtClean.Length > 0) wtClean.Append('\n');
                } else {
                    blankRun = 0;
                    wtClean.Append(t).Append('\n');
                }
            }
        }
        File.WriteAllText(wt103Out, wtClean.ToString(), Utf8NoBom);

        // Build 100% human-authored SFT (Databricks Dolly 15k + OpenAssistant OASST2)
        JavaScriptSerializer js = new JavaScriptSerializer();
        js.MaxJsonLength = int.MaxValue;
        List<string> sftBlocks = new List<string>();
        int dollyCount = 0, oasstCount = 0;

        foreach (string line in File.ReadLines(dollyPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string instr = SanitizeSingleBlock(GetStr(row, "instruction"));
            string ctx   = SanitizeSingleBlock(GetStr(row, "context"));
            string resp  = SanitizeSingleBlock(GetStr(row, "response"));
            if (ctx.Length > 200) continue;
            string prompt = (ctx.Length > 0) ? ("Context: " + ctx + "\n" + instr) : instr;
            if (!HasCleanSftLength(prompt, resp)) continue;
            sftBlocks.Add("User: " + prompt + "\nAssistant: " + resp);
            dollyCount++;
        }

        using (FileStream fs = File.OpenRead(oasst2GzPath))
        using (GZipStream gz = new GZipStream(fs, CompressionMode.Decompress))
        using (StreamReader sr = new StreamReader(gz, Encoding.UTF8)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (string.IsNullOrWhiteSpace(line)) continue;
                Dictionary<string, object> tree = js.DeserializeObject(line) as Dictionary<string, object>;
                if (tree == null || !tree.ContainsKey("prompt")) continue;
                Dictionary<string, object> u1 = tree["prompt"] as Dictionary<string, object>;
                if (u1 == null || GetBool(u1, "deleted") || GetBool(u1, "synthetic")) continue;
                string lang1 = GetStr(u1, "lang");
                if (!string.IsNullOrEmpty(lang1) && !string.Equals(lang1, "en", StringComparison.OrdinalIgnoreCase)) continue;

                Dictionary<string, object> a1 = PickBestReply(u1, "assistant");
                if (a1 == null) continue;

                string su1 = SanitizeSingleBlock(GetStr(u1, "text"));
                string sa1 = SanitizeSingleBlock(GetStr(a1, "text"));
                if (!HasCleanSftLength(su1, sa1)) continue;

                sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1);
                oasstCount++;

                Dictionary<string, object> u2 = PickBestReply(a1, "prompter");
                if (u2 != null) {
                    Dictionary<string, object> a2 = PickBestReply(u2, "assistant");
                    if (a2 != null) {
                        string su2 = SanitizeSingleBlock(GetStr(u2, "text"));
                        string sa2 = SanitizeSingleBlock(GetStr(a2, "text"));
                        if (HasCleanSftLength(su2, sa2) && (su1.Length + sa1.Length + su2.Length + sa2.Length) <= 520) {
                            sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1 + "\nUser: " + su2 + "\nAssistant: " + sa2);
                            oasstCount++;
                        }
                    }
                }
            }
        }

        Shuffle(sftBlocks, new Random(202608));
        using (StreamWriter sw = new StreamWriter(sftOut, false, Utf8NoBom)) {
            for (int i = 0; i < sftBlocks.Count; i++) {
                sw.Write(sftBlocks[i]);
                sw.Write("\n\n");
            }
        }

        Console.WriteLine(string.Format(
            "[CORPUS] organic_train.txt -> {0:F2} MB (SimpleWiki {1:F2} MB + Gutenberg {2:F2} MB + BabyLM {3:F2} MB | {4} chunks)",
            new FileInfo(trainOut).Length / (1024.0 * 1024.0),
            bWikiTr / (1024.0 * 1024.0), bGutTr / (1024.0 * 1024.0), bBabyTr / (1024.0 * 1024.0), allTrain.Count));
        Console.WriteLine(string.Format(
            "[CORPUS] organic_valid.txt -> {0:F2} MB (SimpleWiki {1:F2} MB + Gutenberg {2:F2} MB + BabyLM {3:F2} MB | {4} chunks, zero-leakage tail)",
            new FileInfo(validOut).Length / (1024.0 * 1024.0),
            bWikiVa / (1024.0 * 1024.0), bGutVa / (1024.0 * 1024.0), bBabyVa / (1024.0 * 1024.0), allValid.Count));
        Console.WriteLine(string.Format(
            "[CORPUS] wikitext103_valid.txt -> {0:F2} MB (official Salesforce/wikitext valid split)",
            new FileInfo(wt103Out).Length / (1024.0 * 1024.0)));
        Console.WriteLine(string.Format(
            "[CORPUS] organic_sft.txt -> {0:F2} MB ({1} total human pairs: {2} Dolly 15k + {3} OASST2)",
            new FileInfo(sftOut).Length / (1024.0 * 1024.0), sftBlocks.Count, dollyCount, oasstCount));
    }

    private static bool ContainsCI(string text, string needle) {
        return !string.IsNullOrEmpty(text) && text.IndexOf(needle, StringComparison.OrdinalIgnoreCase) >= 0;
    }

    private static bool IsBoilerplateGeoStub(string s) {
        if (string.IsNullOrEmpty(s)) return false;
        string[] pats = new string[] {
            "is a commune", "commune in the", "communes of the",
            "arrondissement", "département", "departement",
            "canton of", "is a municipality in", "is a village in",
            "is a parish in", "unincorporated community",
            "census-designated place", "cdp in ", "postal code",
            "insee", "is an asteroid", "rural municipality",
            "gmina", "voivodeship", "powiat"
        };
        for (int i = 0; i < pats.Length; i++) {
            if (ContainsCI(s, pats[i])) return true;
        }
        return false;
    }

    private static bool IsRefusalOrAiMeta(string s) {
        string[] pats = new string[] {
            "as an ai", "as a language model", "ai language model",
            "large language model", "i am an ai", "i'm an ai",
            "i cannot fulfill", "i'm sorry, but i", "my knowledge cutoff",
            "openai", "chatgpt"
        };
        for (int i = 0; i < pats.Length; i++) {
            if (ContainsCI(s, pats[i])) return true;
        }
        return false;
    }

    private static List<string> ChunkTextClean(string text, int targetBytes, bool filterStubs) {
        int unused;
        return ChunkTextCleanEx(text, targetBytes, filterStubs, false, out unused);
    }

    private static List<string> ChunkTextCleanEx(string text, int targetBytes, bool filterStubs, bool strictGeoFilter, out int strippedGeo) {
        strippedGeo = 0;
        List<string> raw = new List<string>();
        StringBuilder cur = new StringBuilder();
        using (StringReader sr = new StringReader(text)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                string clean = NormalizePunct(line).Trim();
                if (filterStubs && clean.StartsWith("=") && clean.EndsWith("=")) continue;
                if (clean.Length == 0) {
                    if (cur.Length > 0 && cur.Length >= targetBytes) {
                        raw.Add(cur.ToString().Trim());
                        cur.Length = 0;
                    } else if (cur.Length > 0 && !cur.ToString().EndsWith("\n\n")) {
                        cur.Append("\n\n");
                    }
                    continue;
                }
                if (cur.Length > 0 && cur.Length + 1 + clean.Length > targetBytes + 1024 && cur.Length >= targetBytes / 2) {
                    raw.Add(cur.ToString().Trim());
                    cur.Length = 0;
                }
                if (cur.Length > 0 && !cur.ToString().EndsWith("\n")) cur.Append('\n');
                cur.Append(clean);
                if (cur.Length >= targetBytes) {
                    raw.Add(cur.ToString().Trim());
                    cur.Length = 0;
                }
            }
        }
        if (cur.Length >= 400) raw.Add(cur.ToString().Trim());

        if (!filterStubs) return raw;
        List<string> kept = new List<string>(raw.Count);
        foreach (string c in raw) {
            if (c.Length < 400) continue;
            if (strictGeoFilter) {
                if (IsBoilerplateGeoStub(c)) {
                    strippedGeo++;
                    continue;
                }
            } else {
                if (c.Contains("is a commune in") || c.Contains("is a municipality in") ||
                    c.Contains("is a village in") || c.Contains("is a parish in") ||
                    c.Contains("is an asteroid")) continue;
            }
            kept.Add(c);
        }
        return kept;
    }

    private static bool HasCleanSftLengthV2(string p, string r) {
        if (p.Length < 4 || p.Length > 240 || r.Length < 15 || r.Length > 460) return false;
        if (p.Contains("http://") || p.Contains("https://") || p.Contains("```")) return false;
        if (r.Contains("http://") || r.Contains("https://") || r.Contains("```")) return false;
        return true;
    }

    private static bool HasCleanSftLengthV3(string p, string r) {
        if (p.Length < 6 || p.Length > 320 || r.Length < 40 || r.Length > 650) return false;
        if (p.Contains("http://") || p.Contains("https://") || p.Contains("```")) return false;
        if (r.Contains("http://") || r.Contains("https://") || r.Contains("```")) return false;
        if (IsRefusalOrAiMeta(r)) return false;
        return true;
    }

    public static void BuildV2(
        string wikiPath, string gutPath, string[] babylmPaths,
        string wt103TestRawPath, string dollyPath, string oasst2GzPath,
        string trainV2Out, string wt103TestOut, string sftV2Out)
    {
        string wt, wv, gt, gv;
        SplitTrainValidText(wikiPath, out wt, out wv);
        SplitTrainValidText(gutPath,  out gt, out gv);

        List<string> wikiChunks = ChunkTextClean(wt, 3500, true);
        List<string> gutChunks  = ChunkTextClean(gt, 3500, true);
        List<string> babyChunks = new List<string>();
        foreach (string bp in babylmPaths) {
            string bt, bv;
            SplitTrainValidText(bp, out bt, out bv);
            babyChunks.AddRange(ChunkTextClean(bt, 3500, false));
        }

        Shuffle(wikiChunks, new Random(202620));
        Shuffle(gutChunks,  new Random(202621));
        Shuffle(babyChunks, new Random(202622));

        long bWiki = 0, bGut = 0, bBaby = 0;
        List<string> selBaby = TakeUpToBytes(babyChunks, 24L * 1024L * 1024L, out bBaby);
        long rem = (108L * 1024L * 1024L) - bBaby;
        long wikiCap = Math.Min(40L * 1024L * 1024L, rem / 2L);
        List<string> selWiki = TakeUpToBytes(wikiChunks, wikiCap, out bWiki);
        long gutCap = (108L * 1024L * 1024L) - bBaby - bWiki;
        List<string> selGut  = TakeUpToBytes(gutChunks,  gutCap,  out bGut);

        List<string> allTrain = new List<string>(selWiki.Count + selGut.Count + selBaby.Count);
        allTrain.AddRange(selWiki);
        allTrain.AddRange(selGut);
        allTrain.AddRange(selBaby);
        Shuffle(allTrain, new Random(202623));

        using (StreamWriter sw = new StreamWriter(trainV2Out, false, Utf8NoBom)) {
            for (int i = 0; i < allTrain.Count; i++) {
                if (i > 0) sw.Write("\n<|endoftext|>\n");
                sw.Write(allTrain[i]);
            }
            sw.Write('\n');
        }

        string wtRawText = File.ReadAllText(wt103TestRawPath, Encoding.UTF8).Replace("\r\n", "\n").Replace("\r", "\n");
        StringBuilder wtClean = new StringBuilder(wtRawText.Length);
        int blankRun = 0;
        using (StringReader sr = new StringReader(wtRawText)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                string t = NormalizePunct(line).Trim();
                if (t.Length == 0) {
                    blankRun++;
                    if (blankRun <= 1 && wtClean.Length > 0) wtClean.Append('\n');
                } else {
                    blankRun = 0;
                    wtClean.Append(t).Append('\n');
                }
            }
        }
        File.WriteAllText(wt103TestOut, wtClean.ToString(), Utf8NoBom);

        JavaScriptSerializer js = new JavaScriptSerializer();
        js.MaxJsonLength = int.MaxValue;
        List<string> sftBlocks = new List<string>();
        int dollyCount = 0, oasstCount = 0, replayCount = 0;

        foreach (string line in File.ReadLines(dollyPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string instr = SanitizeSingleBlock(GetStr(row, "instruction"));
            string ctx   = SanitizeSingleBlock(GetStr(row, "context"));
            string resp  = SanitizeSingleBlock(GetStr(row, "response"));
            if (ctx.Length > 240) continue;
            string prompt = (ctx.Length > 0) ? ("Context: " + ctx + "\n" + instr) : instr;
            if (!HasCleanSftLengthV2(prompt, resp)) continue;
            sftBlocks.Add("User: " + prompt + "\nAssistant: " + resp);
            dollyCount++;
        }

        using (FileStream fs = File.OpenRead(oasst2GzPath))
        using (GZipStream gz = new GZipStream(fs, CompressionMode.Decompress))
        using (StreamReader sr = new StreamReader(gz, Encoding.UTF8)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (string.IsNullOrWhiteSpace(line)) continue;
                Dictionary<string, object> tree = js.DeserializeObject(line) as Dictionary<string, object>;
                if (tree == null || !tree.ContainsKey("prompt")) continue;
                Dictionary<string, object> u1 = tree["prompt"] as Dictionary<string, object>;
                if (u1 == null || GetBool(u1, "deleted") || GetBool(u1, "synthetic")) continue;
                string lang1 = GetStr(u1, "lang");
                if (!string.IsNullOrEmpty(lang1) && !string.Equals(lang1, "en", StringComparison.OrdinalIgnoreCase)) continue;

                Dictionary<string, object> a1 = PickBestReply(u1, "assistant");
                if (a1 == null) continue;
                string su1 = SanitizeSingleBlock(GetStr(u1, "text"));
                string sa1 = SanitizeSingleBlock(GetStr(a1, "text"));
                if (!HasCleanSftLengthV2(su1, sa1)) continue;
                sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1);
                oasstCount++;

                Dictionary<string, object> u2 = PickBestReply(a1, "prompter");
                if (u2 != null) {
                    Dictionary<string, object> a2 = PickBestReply(u2, "assistant");
                    if (a2 != null) {
                        string su2 = SanitizeSingleBlock(GetStr(u2, "text"));
                        string sa2 = SanitizeSingleBlock(GetStr(a2, "text"));
                        if (HasCleanSftLengthV2(su2, sa2) && (su1.Length + sa1.Length + su2.Length + sa2.Length) <= 720) {
                            sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1 + "\nUser: " + su2 + "\nAssistant: " + sa2);
                            oasstCount++;
                        }
                    }
                }
            }
        }

        int targetReplay = Math.Max(500, sftBlocks.Count / 4);
        for (int ci = 0; ci < allTrain.Count && replayCount < targetReplay; ci++) {
            string blk = SanitizeSingleBlock(allTrain[ci]);
            int dot1 = blk.IndexOf(". ");
            if (dot1 < 40 || dot1 > 160) continue;
            string s1 = blk.Substring(0, dot1 + 1).Trim();
            string rest = blk.Substring(dot1 + 2).Trim();
            if (rest.Length < 100) continue;
            int cut = Math.Min(360, rest.Length);
            int dot2 = rest.LastIndexOf('.', cut - 1);
            if (dot2 < 80) continue;
            string cont = rest.Substring(0, dot2 + 1).Trim();
            sftBlocks.Add("User: Continue this passage:\n" + s1 + "\nAssistant: " + cont);
            replayCount++;
        }

        Shuffle(sftBlocks, new Random(202624));
        using (StreamWriter sw = new StreamWriter(sftV2Out, false, Utf8NoBom)) {
            for (int i = 0; i < sftBlocks.Count; i++) {
                sw.Write(sftBlocks[i]);
                sw.Write("\n\n");
            }
        }

        Console.WriteLine(string.Format(
            "[CORPUS-V2] organic_train_v2.txt -> {0:F2} MB (SimpleWiki {1:F2} MB + Gutenberg {2:F2} MB + BabyLM {3:F2} MB | {4} clean chunks)",
            new FileInfo(trainV2Out).Length / (1024.0 * 1024.0),
            bWiki / (1024.0 * 1024.0), bGut / (1024.0 * 1024.0), bBaby / (1024.0 * 1024.0), allTrain.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V2] wikitext103_test.txt -> {0:F2} MB (official Salesforce/wikitext test split)",
            new FileInfo(wt103TestOut).Length / (1024.0 * 1024.0)));
        Console.WriteLine(string.Format(
            "[CORPUS-V2] organic_sft_v2.txt -> {0:F2} MB ({1} pairs: {2} Dolly + {3} OASST2 + {4} organic replay)",
            new FileInfo(sftV2Out).Length / (1024.0 * 1024.0), sftBlocks.Count, dollyCount, oasstCount, replayCount));
    }

    public static void BuildV3(
        string finewebPath, string wikiPath, string gutPath, string[] babylmPaths,
        string dollyPath, string oasst2GzPath,
        string trainV3Out, string sftV3Out)
    {
        string fwRaw = File.ReadAllText(finewebPath, Encoding.UTF8).Replace("\r\n", "\n").Replace("\r", "\n");
        string wt, wv, gt, gv;
        SplitTrainValidText(wikiPath, out wt, out wv);
        SplitTrainValidText(gutPath,  out gt, out gv);

        int fwStripped = 0, wikiGeoStripped = 0, gutStripped = 0;
        List<string> fwChunks   = ChunkTextCleanEx(fwRaw, 3500, true, false, out fwStripped);
        List<string> wikiChunks = ChunkTextCleanEx(wt,    3500, true, true,  out wikiGeoStripped);
        List<string> gutChunks  = ChunkTextCleanEx(gt,    3500, true, false, out gutStripped);
        List<string> babyChunks = new List<string>();
        foreach (string bp in babylmPaths) {
            string bt, bv;
            SplitTrainValidText(bp, out bt, out bv);
            babyChunks.AddRange(ChunkTextClean(bt, 3500, false));
        }

        Shuffle(fwChunks,   new Random(202630));
        Shuffle(wikiChunks, new Random(202631));
        Shuffle(gutChunks,  new Random(202632));
        Shuffle(babyChunks, new Random(202633));

        long mb = 1024L * 1024L;
        long totalTarget = 110L * mb;
        long bFw = 0, bWiki = 0, bGut = 0, bBaby = 0;
        List<string> selWiki = TakeUpToBytes(wikiChunks, 20L * mb, out bWiki);
        List<string> selGut  = TakeUpToBytes(gutChunks,  24L * mb, out bGut);
        List<string> selBaby = TakeUpToBytes(babyChunks, 22L * mb, out bBaby);
        long fwCap = Math.Max(44L * mb, totalTarget - bWiki - bGut - bBaby);
        List<string> selFw   = TakeUpToBytes(fwChunks,   fwCap,    out bFw);

        List<string> allTrain = new List<string>(selFw.Count + selWiki.Count + selGut.Count + selBaby.Count);
        allTrain.AddRange(selFw);
        allTrain.AddRange(selWiki);
        allTrain.AddRange(selGut);
        allTrain.AddRange(selBaby);
        Shuffle(allTrain, new Random(202634));

        using (StreamWriter sw = new StreamWriter(trainV3Out, false, Utf8NoBom)) {
            for (int i = 0; i < allTrain.Count; i++) {
                if (i > 0) sw.Write("\n<|endoftext|>\n");
                sw.Write(allTrain[i]);
            }
            sw.Write('\n');
        }

        JavaScriptSerializer js = new JavaScriptSerializer();
        js.MaxJsonLength = int.MaxValue;
        List<string> sftBlocks = new List<string>();
        int dollyCount = 0, dollyGeoSkip = 0, oasstCount = 0, replayCount = 0;

        foreach (string line in File.ReadLines(dollyPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string instr = SanitizeSingleBlock(GetStr(row, "instruction"));
            string ctx   = SanitizeSingleBlock(GetStr(row, "context"));
            string resp  = SanitizeSingleBlock(GetStr(row, "response"));
            if (ctx.Length > 320) continue;
            if (IsBoilerplateGeoStub(ctx) || IsBoilerplateGeoStub(resp)) {
                dollyGeoSkip++;
                continue;
            }
            string prompt = (ctx.Length > 0) ? ("Context: " + ctx + "\n" + instr) : instr;
            if (!HasCleanSftLengthV3(prompt, resp)) continue;
            sftBlocks.Add("User: " + prompt + "\nAssistant: " + resp);
            dollyCount++;
        }

        using (FileStream fs = File.OpenRead(oasst2GzPath))
        using (GZipStream gz = new GZipStream(fs, CompressionMode.Decompress))
        using (StreamReader sr = new StreamReader(gz, Encoding.UTF8)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (string.IsNullOrWhiteSpace(line)) continue;
                Dictionary<string, object> tree = js.DeserializeObject(line) as Dictionary<string, object>;
                if (tree == null || !tree.ContainsKey("prompt")) continue;
                Dictionary<string, object> u1 = tree["prompt"] as Dictionary<string, object>;
                if (u1 == null || GetBool(u1, "deleted") || GetBool(u1, "synthetic")) continue;
                string lang1 = GetStr(u1, "lang");
                if (!string.IsNullOrEmpty(lang1) && !string.Equals(lang1, "en", StringComparison.OrdinalIgnoreCase)) continue;

                Dictionary<string, object> a1 = PickBestReply(u1, "assistant");
                if (a1 == null) continue;
                string su1 = SanitizeSingleBlock(GetStr(u1, "text"));
                string sa1 = SanitizeSingleBlock(GetStr(a1, "text"));
                if (!HasCleanSftLengthV3(su1, sa1)) continue;
                sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1);
                oasstCount++;

                Dictionary<string, object> u2 = PickBestReply(a1, "prompter");
                if (u2 != null) {
                    Dictionary<string, object> a2 = PickBestReply(u2, "assistant");
                    if (a2 != null) {
                        string su2 = SanitizeSingleBlock(GetStr(u2, "text"));
                        string sa2 = SanitizeSingleBlock(GetStr(a2, "text"));
                        if (HasCleanSftLengthV3(su2, sa2) && (su1.Length + sa1.Length + su2.Length + sa2.Length) <= 960) {
                            sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1 + "\nUser: " + su2 + "\nAssistant: " + sa2);
                            oasstCount++;
                        }
                    }
                }
            }
        }

        int targetReplay = Math.Max(600, (dollyCount + oasstCount) / 3);
        for (int ci = 0; ci < allTrain.Count && replayCount < targetReplay; ci++) {
            string blk = SanitizeSingleBlock(allTrain[ci]);
            int dot1 = blk.IndexOf(". ");
            if (dot1 < 40 || dot1 > 180) continue;
            string s1 = blk.Substring(0, dot1 + 1).Trim();
            string rest = blk.Substring(dot1 + 2).Trim();
            if (rest.Length < 120) continue;
            int cut = Math.Min(420, rest.Length);
            int dot2 = rest.LastIndexOf('.', cut - 1);
            if (dot2 < 100) continue;
            string cont = rest.Substring(0, dot2 + 1).Trim();
            sftBlocks.Add("User: Continue this passage:\n" + s1 + "\nAssistant: " + cont);
            replayCount++;
        }

        Shuffle(sftBlocks, new Random(202635));
        using (StreamWriter sw = new StreamWriter(sftV3Out, false, Utf8NoBom)) {
            for (int i = 0; i < sftBlocks.Count; i++) {
                sw.Write(sftBlocks[i]);
                sw.Write("\n\n");
            }
        }

        Console.WriteLine(string.Format(
            "[CORPUS-V3] Stripped {0} SimpleWiki geo/stub chunks (also skipped {1} Dolly geo-stub pairs)",
            wikiGeoStripped, dollyGeoSkip));
        Console.WriteLine(string.Format(
            "[CORPUS-V3] organic_train_v3.txt -> {0:F2} MB (FineWeb-Edu/Wiki {1:F2} MB + SimpleWiki-Pure {2:F2} MB + Gutenberg {3:F2} MB + BabyLM {4:F2} MB | {5} chunks)",
            new FileInfo(trainV3Out).Length / (1024.0 * 1024.0),
            bFw / (1024.0 * 1024.0), bWiki / (1024.0 * 1024.0), bGut / (1024.0 * 1024.0), bBaby / (1024.0 * 1024.0), allTrain.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V3] organic_sft_v3.txt -> {0:F2} MB ({1} pairs: {2} Dolly + {3} OASST2 + {4} clean organic replay)",
            new FileInfo(sftV3Out).Length / (1024.0 * 1024.0), sftBlocks.Count, dollyCount, oasstCount, replayCount));
    }

    private static bool TryGetIntExact(Dictionary<string, object> d, string key, out int val) {
        val = 0;
        object v;
        if (d != null && d.TryGetValue(key, out v) && v != null) {
            return int.TryParse(v.ToString(), out val);
        }
        return false;
    }

    private static string SanitizeOrpoText(string s) {
        string n = SanitizeSingleBlock(s);
        if (string.IsNullOrEmpty(n)) return "";
        n = n.Replace("Chosen:", "Chosen -").Replace("Rejected:", "Rejected -");
        return n.Trim();
    }

    private static bool HasCleanSftLengthV4(string p, string r) {
        if (p.Length < 8 || p.Length > 1450 || r.Length < 1 || r.Length > 650) return false;
        if (p.Contains("http://") || p.Contains("https://") || p.Contains("```")) return false;
        if (r.Contains("http://") || r.Contains("https://") || r.Contains("```")) return false;
        if (IsRefusalOrAiMeta(r)) return false;
        return true;
    }

    private static void CollectOasst2OrpoPairs(Dictionary<string, object> prompter, List<string> outPairs) {
        if (prompter == null || GetBool(prompter, "deleted") || GetBool(prompter, "synthetic")) return;
        string pLang = GetStr(prompter, "lang");
        if (!string.IsNullOrEmpty(pLang) && !string.Equals(pLang, "en", StringComparison.OrdinalIgnoreCase)) return;

        string pText = SanitizeOrpoText(GetStr(prompter, "text"));
        object repObj;
        if (!prompter.TryGetValue("replies", out repObj) || repObj == null) return;
        IList arr = repObj as IList;
        if (arr == null || arr.Count == 0) return;

        List<KeyValuePair<int, string>> cands = new List<KeyValuePair<int, string>>();
        for (int i = 0; i < arr.Count; i++) {
            Dictionary<string, object> ch = arr[i] as Dictionary<string, object>;
            if (ch == null || GetBool(ch, "deleted") || GetBool(ch, "synthetic")) continue;
            if (!string.Equals(GetStr(ch, "role"), "assistant", StringComparison.OrdinalIgnoreCase)) continue;
            string rLang = GetStr(ch, "lang");
            if (!string.IsNullOrEmpty(rLang) && !string.Equals(rLang, "en", StringComparison.OrdinalIgnoreCase)) continue;

            int rk;
            if (TryGetIntExact(ch, "rank", out rk)) {
                string rText = SanitizeOrpoText(GetStr(ch, "text"));
                if (pText.Length >= 6 && pText.Length <= 400 &&
                    rText.Length >= 20 && rText.Length <= 550 &&
                    !pText.Contains("http://") && !pText.Contains("https://") && !pText.Contains("```") &&
                    !rText.Contains("http://") && !rText.Contains("https://") && !rText.Contains("```") &&
                    !IsRefusalOrAiMeta(rText)) {
                    cands.Add(new KeyValuePair<int, string>(rk, rText));
                }
            }

            object subRepObj;
            if (ch.TryGetValue("replies", out subRepObj) && subRepObj is IList) {
                IList subArr = (IList)subRepObj;
                for (int j = 0; j < subArr.Count; j++) {
                    Dictionary<string, object> uNext = subArr[j] as Dictionary<string, object>;
                    if (uNext != null && string.Equals(GetStr(uNext, "role"), "prompter", StringComparison.OrdinalIgnoreCase)) {
                        CollectOasst2OrpoPairs(uNext, outPairs);
                    }
                }
            }
        }

        if (cands.Count >= 2) {
            int bestIdx = 0, worstIdx = 0;
            for (int i = 1; i < cands.Count; i++) {
                if (cands[i].Key < cands[bestIdx].Key) bestIdx = i;
                if (cands[i].Key > cands[worstIdx].Key) worstIdx = i;
            }
            if (cands[bestIdx].Key < cands[worstIdx].Key &&
                !string.Equals(cands[bestIdx].Value, cands[worstIdx].Value, StringComparison.Ordinal)) {
                outPairs.Add("User: " + pText + "\nChosen: " + cands[bestIdx].Value + "\nRejected: " + cands[worstIdx].Value);
            }
        }
    }

    public static void BuildV4(
        string fwAllPath, string fwHighPath, string squadPath, string sciqPath,
        string wikiPath, string gutPath, string[] babylmPaths,
        string dollyPath, string oasst2GzPath,
        string trainV4Out, string cooldownV4Out, string sftV4Out, string orpoV4Out, string ragV4Out)
    {
        string fwRaw   = File.ReadAllText(fwAllPath,  Encoding.UTF8).Replace("\r\n", "\n").Replace("\r", "\n");
        string fwHiRaw = File.ReadAllText(fwHighPath, Encoding.UTF8).Replace("\r\n", "\n").Replace("\r", "\n");
        string wt, wv, gt, gv;
        SplitTrainValidText(wikiPath, out wt, out wv);
        SplitTrainValidText(gutPath,  out gt, out gv);

        int unused = 0, wikiGeoStripped = 0;
        List<string> fwChunks     = ChunkTextCleanEx(fwRaw,   3500, true, false, out unused);
        List<string> fwHighChunks = ChunkTextCleanEx(fwHiRaw, 3500, true, false, out unused);
        List<string> wikiChunks   = ChunkTextCleanEx(wt,      3500, true, true,  out wikiGeoStripped);
        List<string> gutChunks    = ChunkTextCleanEx(gt,      3500, true, false, out unused);
        List<string> babyChunks   = new List<string>();
        foreach (string bp in babylmPaths) {
            string bt, bv;
            SplitTrainValidText(bp, out bt, out bv);
            babyChunks.AddRange(ChunkTextClean(bt, 3500, false));
        }

        JavaScriptSerializer js = new JavaScriptSerializer();
        js.MaxJsonLength = int.MaxValue;

        List<string> qaContexts = new List<string>();
        HashSet<string> seenCtx = new HashSet<string>(StringComparer.Ordinal);
        List<string> squadSft = new List<string>();
        List<string> sciqSft  = new List<string>();
        List<string> ragCandidates = new List<string>();
        HashSet<string> seenRag = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string line in File.ReadLines(squadPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string ctx = SanitizeSingleBlock(GetStr(row, "context"));
            string q   = SanitizeSingleBlock(GetStr(row, "question"));
            string a   = SanitizeSingleBlock(GetStr(row, "answer"));
            if (ctx.Length >= 120 && ctx.Length <= 1200 && q.Length >= 12 && q.Length <= 200 && a.Length >= 1 && a.Length <= 160 &&
                !IsBoilerplateGeoStub(ctx) && !IsRefusalOrAiMeta(ctx)) {
                squadSft.Add("User: Context: " + ctx + "\nQuestion: " + q + "\nAssistant: " + a);
                if (seenCtx.Add(ctx) && ctx.Length >= 200) qaContexts.Add(ctx);
            }
        }
        foreach (string line in File.ReadLines(sciqPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string sup = SanitizeSingleBlock(GetStr(row, "support"));
            string q   = SanitizeSingleBlock(GetStr(row, "question"));
            string a   = SanitizeSingleBlock(GetStr(row, "answer"));
            if (sup.Length >= 80 && sup.Length <= 1200 && q.Length >= 10 && q.Length <= 240 && a.Length >= 1 && a.Length <= 160 &&
                !IsBoilerplateGeoStub(sup) && !IsRefusalOrAiMeta(sup)) {
                sciqSft.Add("User: Context: " + sup + "\nQuestion: " + q + "\nAssistant: " + a);
                if (seenCtx.Add(sup) && sup.Length >= 200) qaContexts.Add(sup);
                if (sup.Length >= 200 && sup.Length <= 550 && seenRag.Add(sup)) ragCandidates.Add(sup);
            }
        }

        // Group QA contexts into ~3500B chunks for pretraining + cooldown
        List<string> qaChunks = new List<string>();
        StringBuilder qsb = new StringBuilder();
        foreach (string c in qaContexts) {
            if (qsb.Length > 0 && qsb.Length + c.Length + 2 > 3500) {
                qaChunks.Add(qsb.ToString().Trim());
                qsb.Length = 0;
            }
            if (qsb.Length > 0) qsb.Append("\n\n");
            qsb.Append(c);
        }
        if (qsb.Length >= 400) qaChunks.Add(qsb.ToString().Trim());

        Shuffle(fwChunks,     new Random(202640));
        Shuffle(fwHighChunks, new Random(202641));
        Shuffle(wikiChunks,   new Random(202642));
        Shuffle(gutChunks,    new Random(202643));
        Shuffle(babyChunks,   new Random(202644));
        Shuffle(qaChunks,     new Random(202645));

        // 1. organic_train_v4.txt (~128 MB: ~75 MB FW + ~28 MB Wiki + ~10 MB Gut + ~10 MB BabyLM + ~5 MB QA ctx)
        long mb = 1024L * 1024L;
        long bFw = 0, bWiki = 0, bGut = 0, bBaby = 0, bQa = 0;
        List<string> selWiki = TakeUpToBytes(wikiChunks, 28L * mb, out bWiki);
        List<string> selGut  = TakeUpToBytes(gutChunks,  10L * mb, out bGut);
        List<string> selBaby = TakeUpToBytes(babyChunks, 10L * mb, out bBaby);
        List<string> selQa   = TakeUpToBytes(qaChunks,    5L * mb, out bQa);
        long fwTarget = Math.Max(75L * mb, (128L * mb) - bWiki - bGut - bBaby - bQa);
        List<string> selFw   = TakeUpToBytes(fwChunks,   fwTarget, out bFw);

        List<string> allTrain = new List<string>(selFw.Count + selWiki.Count + selGut.Count + selBaby.Count + selQa.Count);
        allTrain.AddRange(selFw);
        allTrain.AddRange(selWiki);
        allTrain.AddRange(selGut);
        allTrain.AddRange(selBaby);
        allTrain.AddRange(selQa);
        Shuffle(allTrain, new Random(202646));

        using (StreamWriter sw = new StreamWriter(trainV4Out, false, Utf8NoBom)) {
            for (int i = 0; i < allTrain.Count; i++) {
                if (i > 0) sw.Write("\n<|endoftext|>\n");
                sw.Write(allTrain[i]);
            }
            sw.Write('\n');
        }

        // 2. organic_cooldown_v4.txt (~27 MB: ~15 MB High-Score FW + ~8 MB Longest SimpleWiki + ~4 MB QA ctx)
        List<string> longWiki = new List<string>();
        foreach (string wc in wikiChunks) {
            if (wc.Length >= 1500) longWiki.Add(wc);
        }
        Shuffle(longWiki, new Random(202647));
        long bCdFw = 0, bCdWiki = 0, bCdQa = 0;
        List<string> cdWiki = TakeUpToBytes(longWiki,      8L * mb, out bCdWiki);
        List<string> cdQa   = TakeUpToBytes(qaChunks,      4L * mb, out bCdQa);
        long cdFwCap = Math.Max(15L * mb, (27L * mb) - bCdWiki - bCdQa);
        List<string> cdFw   = TakeUpToBytes(fwHighChunks, cdFwCap, out bCdFw);

        List<string> allCooldown = new List<string>(cdFw.Count + cdWiki.Count + cdQa.Count);
        allCooldown.AddRange(cdFw);
        allCooldown.AddRange(cdWiki);
        allCooldown.AddRange(cdQa);
        Shuffle(allCooldown, new Random(202648));

        using (StreamWriter sw = new StreamWriter(cooldownV4Out, false, Utf8NoBom)) {
            for (int i = 0; i < allCooldown.Count; i++) {
                if (i > 0) sw.Write("\n<|endoftext|>\n");
                sw.Write(allCooldown[i]);
            }
            sw.Write('\n');
        }

        // 3. organic_sft_v4.txt (SQuAD + SciQ + Dolly + OASST2 + factual replay)
        Shuffle(squadSft, new Random(202649));
        Shuffle(sciqSft,  new Random(202650));
        List<string> sftBlocks = new List<string>();
        int nSquad = Math.Min(4500, squadSft.Count);
        int nSciq  = Math.Min(3500, sciqSft.Count);
        for (int i = 0; i < nSquad; i++) sftBlocks.Add(squadSft[i]);
        for (int i = 0; i < nSciq;  i++) sftBlocks.Add(sciqSft[i]);

        int dollyCount = 0, oasstSftCount = 0, replayCount = 0;
        foreach (string line in File.ReadLines(dollyPath, Encoding.UTF8)) {
            if (string.IsNullOrWhiteSpace(line)) continue;
            Dictionary<string, object> row = js.DeserializeObject(line) as Dictionary<string, object>;
            if (row == null) continue;
            string instr = SanitizeSingleBlock(GetStr(row, "instruction"));
            string ctx   = SanitizeSingleBlock(GetStr(row, "context"));
            string resp  = SanitizeSingleBlock(GetStr(row, "response"));
            if (ctx.Length > 1200) continue;
            if (IsBoilerplateGeoStub(ctx) || IsBoilerplateGeoStub(resp)) continue;
            string prompt = (ctx.Length > 0) ? ("Context: " + ctx + "\nQuestion: " + instr) : instr;
            if (!HasCleanSftLengthV4(prompt, resp)) continue;
            sftBlocks.Add("User: " + prompt + "\nAssistant: " + resp);
            dollyCount++;
        }

        // 4. organic_orpo_v4.txt + OASST2 SFT pairs in one pass over oasst2
        List<string> orpoPairs = new List<string>();
        using (FileStream fs = File.OpenRead(oasst2GzPath))
        using (GZipStream gz = new GZipStream(fs, CompressionMode.Decompress))
        using (StreamReader sr = new StreamReader(gz, Encoding.UTF8)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (string.IsNullOrWhiteSpace(line)) continue;
                Dictionary<string, object> tree = js.DeserializeObject(line) as Dictionary<string, object>;
                if (tree == null || !tree.ContainsKey("prompt")) continue;
                Dictionary<string, object> u1 = tree["prompt"] as Dictionary<string, object>;
                if (u1 == null || GetBool(u1, "deleted") || GetBool(u1, "synthetic")) continue;
                string lang1 = GetStr(u1, "lang");
                if (!string.IsNullOrEmpty(lang1) && !string.Equals(lang1, "en", StringComparison.OrdinalIgnoreCase)) continue;

                CollectOasst2OrpoPairs(u1, orpoPairs);

                Dictionary<string, object> a1 = PickBestReply(u1, "assistant");
                if (a1 == null) continue;
                string su1 = SanitizeSingleBlock(GetStr(u1, "text"));
                string sa1 = SanitizeSingleBlock(GetStr(a1, "text"));
                if (su1.Length <= 400 && sa1.Length >= 25 && HasCleanSftLengthV4(su1, sa1)) {
                    sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1);
                    oasstSftCount++;
                }

                Dictionary<string, object> u2 = PickBestReply(a1, "prompter");
                if (u2 != null) {
                    Dictionary<string, object> a2 = PickBestReply(u2, "assistant");
                    if (a2 != null) {
                        string su2 = SanitizeSingleBlock(GetStr(u2, "text"));
                        string sa2 = SanitizeSingleBlock(GetStr(a2, "text"));
                        if (su2.Length <= 400 && sa2.Length >= 25 && HasCleanSftLengthV4(su2, sa2) &&
                            (su1.Length + sa1.Length + su2.Length + sa2.Length) <= 1024) {
                            sftBlocks.Add("User: " + su1 + "\nAssistant: " + sa1 + "\nUser: " + su2 + "\nAssistant: " + sa2);
                            oasstSftCount++;
                        }
                    }
                }
            }
        }

        // Factual organic replay from FineWeb-Edu + SimpleWiki-Pure
        List<string> replayPool = new List<string>(selFw.Count + selWiki.Count);
        replayPool.AddRange(selFw);
        replayPool.AddRange(selWiki);
        Shuffle(replayPool, new Random(202651));
        for (int ci = 0; ci < replayPool.Count && replayCount < 3000; ci++) {
            string blk = SanitizeSingleBlock(replayPool[ci]);
            int dot1 = blk.IndexOf(". ");
            if (dot1 < 40 || dot1 > 180) continue;
            string s1 = blk.Substring(0, dot1 + 1).Trim();
            string rest = blk.Substring(dot1 + 2).Trim();
            if (rest.Length < 120) continue;
            int cut = Math.Min(420, rest.Length);
            int dot2 = rest.LastIndexOf('.', cut - 1);
            if (dot2 < 100) continue;
            string cont = rest.Substring(0, dot2 + 1).Trim();
            sftBlocks.Add("User: Continue this passage:\n" + s1 + "\nAssistant: " + cont);
            replayCount++;
        }

        Shuffle(sftBlocks, new Random(202652));
        using (StreamWriter sw = new StreamWriter(sftV4Out, false, Utf8NoBom)) {
            for (int i = 0; i < sftBlocks.Count; i++) {
                sw.Write(sftBlocks[i]);
                sw.Write("\n\n");
            }
        }

        Shuffle(orpoPairs, new Random(202653));
        using (StreamWriter sw = new StreamWriter(orpoV4Out, false, Utf8NoBom)) {
            for (int i = 0; i < orpoPairs.Count; i++) {
                sw.Write(orpoPairs[i]);
                sw.Write("\n\n");
            }
        }

        // 5. organic_rag_v4.txt (~2.5 MB clean factual paragraphs 200-550 chars)
        foreach (string srcBlk in cdWiki) {
            foreach (string para in srcBlk.Split('\n')) {
                string p = para.Trim();
                if (p.Length >= 200 && p.Length <= 550 && !IsBoilerplateGeoStub(p) && !p.Contains("=") && seenRag.Add(p)) {
                    ragCandidates.Add(p);
                }
            }
        }
        foreach (string srcBlk in cdFw) {
            foreach (string para in srcBlk.Split('\n')) {
                string p = para.Trim();
                if (p.Length >= 200 && p.Length <= 550 && !IsRefusalOrAiMeta(p) && !p.Contains("http") && seenRag.Add(p)) {
                    ragCandidates.Add(p);
                }
            }
        }
        Shuffle(ragCandidates, new Random(202654));
        long bRag = 0;
        List<string> selRag = TakeUpToBytes(ragCandidates, (long)(2.5 * mb), out bRag);
        using (StreamWriter sw = new StreamWriter(ragV4Out, false, Utf8NoBom)) {
            for (int i = 0; i < selRag.Count; i++) {
                sw.Write(selRag[i]);
                sw.Write("\n\n");
            }
        }

        Console.WriteLine(string.Format(
            "[CORPUS-V4] Stripped {0} SimpleWiki geo-stubs; collected {1} QA contexts",
            wikiGeoStripped, qaContexts.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V4] organic_train_v4.txt    -> {0:F2} MB (FW {1:F2} + Wiki {2:F2} + Gut {3:F2} + BabyLM {4:F2} + QA {5:F2} MB | {6} chunks)",
            new FileInfo(trainV4Out).Length / (double)mb,
            bFw / (double)mb, bWiki / (double)mb, bGut / (double)mb, bBaby / (double)mb, bQa / (double)mb, allTrain.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V4] organic_cooldown_v4.txt -> {0:F2} MB (Hi-FW {1:F2} + LongWiki {2:F2} + QA {3:F2} MB | {4} chunks)",
            new FileInfo(cooldownV4Out).Length / (double)mb,
            bCdFw / (double)mb, bCdWiki / (double)mb, bCdQa / (double)mb, allCooldown.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V4] organic_sft_v4.txt      -> {0:F2} MB ({1} pairs: {2} SQuAD + {3} SciQ + {4} Dolly + {5} OASST2 + {6} replay)",
            new FileInfo(sftV4Out).Length / (double)mb, sftBlocks.Count, nSquad, nSciq, dollyCount, oasstSftCount, replayCount));
        Console.WriteLine(string.Format(
            "[CORPUS-V4] organic_orpo_v4.txt     -> {0:F2} MB ({1} human-ranked chosen/rejected pairs)",
            new FileInfo(orpoV4Out).Length / (double)mb, orpoPairs.Count));
        Console.WriteLine(string.Format(
            "[CORPUS-V4] organic_rag_v4.txt      -> {0:F2} MB ({1} clean factual passages)",
            new FileInfo(ragV4Out).Length / (double)mb, selRag.Count));
    }
}
'@

Add-Type -TypeDefinition $code -Language CSharp -ReferencedAssemblies @("System.Web.Extensions")

$trainOut     = Join-Path $root "data\organic_train.txt"
$validOut     = Join-Path $root "data\organic_valid.txt"
$wt103Out     = Join-Path $root "data\wikitext103_valid.txt"
$sftOut       = Join-Path $root "data\organic_sft.txt"
$trainV2Out   = Join-Path $root "data\organic_train_v2.txt"
$wt103TestOut = Join-Path $root "data\wikitext103_test.txt"
$sftV2Out     = Join-Path $root "data\organic_sft_v2.txt"
$trainV3Out    = Join-Path $root "data\organic_train_v3.txt"
$sftV3Out      = Join-Path $root "data\organic_sft_v3.txt"
$trainV4Out    = Join-Path $root "data\organic_train_v4.txt"
$cooldownV4Out = Join-Path $root "data\organic_cooldown_v4.txt"
$sftV4Out      = Join-Path $root "data\organic_sft_v4.txt"
$orpoV4Out     = Join-Path $root "data\organic_orpo_v4.txt"
$ragV4Out      = Join-Path $root "data\organic_rag_v4.txt"
$babyArr       = @($bncRaw, $childesRaw, $subsRaw, $switchRaw)

if ($V4) {
    Write-Host "[BUILD-V4] Building Organic v4 pretrain + factual cooldown + RC SFT v4 + OASST2 ORPO + BM25 RAG pack..."
    [OrganicSuiteBuilder]::BuildV4($finewebV4Raw, $finewebHighRaw, $squadRaw, $sciqRaw, $wikiRaw, $gutRaw, $babyArr, $dollyRaw, $oasst2Raw, $trainV4Out, $cooldownV4Out, $sftV4Out, $orpoV4Out, $ragV4Out)
    if (-not $KeepRaw -and (Test-Path $trainV4Out) -and (Test-Path $cooldownV4Out) -and (Test-Path $sftV4Out) -and (Test-Path $orpoV4Out) -and (Test-Path $ragV4Out)) {
        Write-Host "[CLEAN] Removing raw organic download cache $rawDir (pass -KeepRaw to preserve)..."
        Remove-Item -LiteralPath $rawDir -Recurse -Force
    }
} elseif ($V3) {
    Write-Host "[BUILD-V3] Building purified ~110 MB organic_train_v3 (FineWeb-Edu + Geo-Purified SimpleWiki + Gutenberg + BabyLM) & SFT v3..."
    [OrganicSuiteBuilder]::BuildV3($finewebRaw, $wikiRaw, $gutRaw, $babyArr, $dollyRaw, $oasst2Raw, $trainV3Out, $sftV3Out)
    if (-not $KeepRaw -and (Test-Path $trainV3Out) -and (Test-Path $sftV3Out)) {
        Write-Host "[CLEAN] Removing raw organic download cache $rawDir (pass -KeepRaw to preserve)..."
        Remove-Item -LiteralPath $rawDir -Recurse -Force
    }
} elseif ($V2) {
    Write-Host "[BUILD-V2] Processing stub-filtered ~100 MB organic_train_v2 + WikiText-103 test + replay-mixed SFT v2..."
    [OrganicSuiteBuilder]::BuildV2($wikiRaw, $gutRaw, $babyArr, $wt103TestRaw, $dollyRaw, $oasst2Raw, $trainV2Out, $wt103TestOut, $sftV2Out)
    if (-not $KeepRaw -and (Test-Path $trainV2Out) -and (Test-Path $wt103TestOut) -and (Test-Path $sftV2Out)) {
        Write-Host "[CLEAN] Removing raw organic download cache $rawDir (pass -KeepRaw to preserve)..."
        Remove-Item -LiteralPath $rawDir -Recurse -Force
    }
} else {
    Write-Host "[BUILD] Processing 100% organic datasets (strict 93%/7% zero-leakage splits + Dolly/OASST2 SFT)..."
    [OrganicSuiteBuilder]::BuildAll($wikiRaw, $gutRaw, $babyArr, $wt103Raw, $dollyRaw, $oasst2Raw, $trainOut, $validOut, $wt103Out, $sftOut)
    if (-not $KeepRaw -and (Test-Path $trainOut) -and (Test-Path $validOut) -and (Test-Path $wt103Out) -and (Test-Path $sftOut)) {
        Write-Host "[CLEAN] Removing raw organic download cache $rawDir (pass -KeepRaw to preserve)..."
        Remove-Item -LiteralPath $rawDir -Recurse -Force
    }
}
