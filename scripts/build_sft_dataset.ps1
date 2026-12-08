$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$curatedPath = Join-Path $root "data\shale_sft.txt"
$storiesPath = Join-Path $root "data\tinystories_train_60m.txt"
$outPath     = Join-Path $root "data\shale_sft_5k.txt"

if (-not (Test-Path $curatedPath)) { throw "Missing $curatedPath" }
if (-not (Test-Path $storiesPath)) { throw "Missing $storiesPath" }

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Normalize-Text([string]$s) {
    if ([string]::IsNullOrWhiteSpace($s)) { return "" }
    $s = $s.Replace([char]0x201c, [char]'"').Replace([char]0x201d, [char]'"')
    $s = $s.Replace([char]0x2018, [char]"'").Replace([char]0x2019, [char]"'")
    $s = $s.Replace([string][char]0x2014, " - ").Replace([string][char]0x2013, "-")
    $s = $s.Replace([string][char]0x2026, "...")
    $s = $s -replace "\r\n?", "`n"
    $s = $s -replace "\s+", " "
    return $s.Trim()
}

function Take-Sentences([string[]]$sents, [int]$startIdx, [int]$maxCount, [int]$maxChars) {
    $sb = New-Object System.Text.StringBuilder
    $taken = 0
    for ($i = $startIdx; $i -lt $sents.Length -and $taken -lt $maxCount; $i++) {
        $cand = $sents[$i].Trim()
        if ($cand.Length -lt 4) { continue }
        $addLen = $cand.Length + $(if ($sb.Length -gt 0) { 1 } else { 0 })
        if ($sb.Length + $addLen -gt $maxChars) {
            if ($sb.Length -eq 0) { return "" }
            break
        }
        if ($sb.Length -gt 0) { [void]$sb.Append(" ") }
        [void]$sb.Append($cand)
        $taken++
    }
    return $sb.ToString()
}

function Extract-Subject([string]$s1) {
    $m = [regex]::Match($s1, '\bnamed\s+([A-Z][a-z]{2,12})\b')
    if ($m.Success) { return $m.Groups[1].Value }
    $m2 = [regex]::Match($s1, '\bcalled\s+([A-Z][a-z]{2,12})\b')
    if ($m2.Success) { return $m2.Groups[1].Value }
    $m3 = [regex]::Match($s1, '\b(?:a|an)\s+(?:(?:little|big|friendly|happy|brave|small|tiny|young|curious|sweet)\s+)?(boy|girl|dog|cat|bird|bear|rabbit|duck|frog|fox|mouse|lion|tiger|otter|puppy|kitten|squirrel|monkey|elephant|princess|prince|robot|dragon)\b', 'IgnoreCase')
    if ($m3.Success) { return ("a " + $m3.Groups[1].Value.ToLowerInvariant()) }
    return ""
}

$curatedRaw = [System.IO.File]::ReadAllText($curatedPath, $utf8NoBom) -replace "\r\n?", "`n"
$curatedBlocks = @()
foreach ($b in ($curatedRaw -split "`n`n+")) {
    $t = $b.Trim()
    if ($t -match "Assistant:") { $curatedBlocks += $t }
}

$allBlocks = New-Object System.Collections.Generic.List[string]
$curatedRepeat = 4
for ($r = 0; $r -lt $curatedRepeat; $r++) {
    foreach ($b in $curatedBlocks) { [void]$allBlocks.Add($b) }
}
$curatedTotal = $allBlocks.Count

# Stream up to 14 MB from TinyStories
$maxBytes = 14 * 1024 * 1024
$fs = [System.IO.File]::OpenRead($storiesPath)
try {
    $readBytes = [Math]::Min($maxBytes, [int]$fs.Length)
    $buf = New-Object byte[] $readBytes
    $got = $fs.Read($buf, 0, $readBytes)
    $rawChunk = [System.Text.Encoding]::UTF8.GetString($buf, 0, $got)
} finally {
    $fs.Dispose()
}

$storiesRaw = $rawChunk -split "<\|endoftext\|>"
$targetGen   = 1600
$targetCont  = 1500
$targetEnd   = 800
$targetMulti = 800

$cntGen = 0; $cntCont = 0; $cntEnd = 0; $cntMulti = 0
$seenBodies = New-Object 'System.Collections.Generic.HashSet[string]'
$rng = New-Object System.Random(42)

$genPrompts = @(
    "Write a short story about {0}.",
    "Tell me a story about {0}.",
    "Can you tell a short story about {0}?"
)
$followPrompts = @(
    "What happened next?",
    "And then what happened?",
    "Keep going!"
)

foreach ($rawStory in $storiesRaw) {
    if ($cntGen -ge $targetGen -and $cntCont -ge $targetCont -and $cntEnd -ge $targetEnd -and $cntMulti -ge $targetMulti) {
        break
    }
    $clean = Normalize-Text $rawStory
    if ($clean.Length -lt 120) { continue }
    $sents = [regex]::Split($clean, '(?<=[.!?])\s+(?=[A-Z"])')
    if ($sents.Length -lt 4) { continue }

    $sig = $sents[0].Trim()
    if ($sig.Length -lt 20 -or -not $seenBodies.Add($sig)) { continue }

    $subj = Extract-Subject $sents[0]

    # 1. Story generation
    if ($cntGen -lt $targetGen -and $subj -ne "") {
        $ans = Take-Sentences $sents 0 3 250
        if ($ans.Length -ge 60) {
            $pt = $genPrompts[$cntGen % $genPrompts.Length] -f $subj
            $blk = "User: $pt`nAssistant: $ans"
            if ($blk.Length -le 340) {
                [void]$allBlocks.Add($blk)
                $cntGen++
                continue
            }
        }
    }

    # 2. Story continuation
    if ($cntCont -lt $targetCont) {
        $s0 = $sents[0].Trim()
        if ($s0.Length -ge 20 -and $s0.Length -le 115) {
            $ans = Take-Sentences $sents 1 2 200
            if ($ans.Length -ge 50) {
                $blk = "User: Continue this story: $s0`nAssistant: $ans"
                if ($blk.Length -le 340) {
                    [void]$allBlocks.Add($blk)
                    $cntCont++
                    continue
                }
            }
        }
    }

    # 3. Story ending
    if ($cntEnd -lt $targetEnd) {
        $pref = Take-Sentences $sents 0 2 145
        $tailStart = [Math]::Max(2, $sents.Length - 2)
        $ans = Take-Sentences $sents $tailStart 2 165
        if ($pref.Length -ge 40 -and $ans.Length -ge 35) {
            $blk = "User: Write an ending for this story: $pref`nAssistant: $ans"
            if ($blk.Length -le 340) {
                [void]$allBlocks.Add($blk)
                $cntEnd++
                continue
            }
        }
    }

    # 4. Multi-turn 2-turn chat (alternating Pattern A and Pattern B)
    if ($cntMulti -lt $targetMulti) {
        if (($cntMulti % 2 -eq 0) -or ($subj -eq "")) {
            $t1a = Take-Sentences $sents 0 2 130
            $t2a = Take-Sentences $sents 2 2 150
            $fp  = $followPrompts[$cntMulti % $followPrompts.Length]
            if ($t1a.Length -ge 40 -and $t2a.Length -ge 40) {
                $blk = "User: Tell me a short story.`nAssistant: $t1a`nUser: $fp`nAssistant: $t2a"
                if ($blk.Length -le 340) {
                    [void]$allBlocks.Add($blk)
                    $cntMulti++
                    continue
                }
            }
        } else {
            $t2a = Take-Sentences $sents 0 2 175
            if ($t2a.Length -ge 50) {
                $blk = "User: Hi Shale!`nAssistant: Hello! What story would you like to hear?`nUser: Tell me a story about $subj.`nAssistant: $t2a"
                if ($blk.Length -le 340) {
                    [void]$allBlocks.Add($blk)
                    $cntMulti++
                    continue
                }
            }
        }
    }
}

# Fisher-Yates deterministic shuffle
$n = $allBlocks.Count
for ($i = $n - 1; $i -gt 0; $i--) {
    $j = $rng.Next($i + 1)
    $tmp = $allBlocks[$i]
    $allBlocks[$i] = $allBlocks[$j]
    $allBlocks[$j] = $tmp
}

$joined = ($allBlocks -join "`n`n") + "`n"
[System.IO.File]::WriteAllText($outPath, $joined, $utf8NoBom)

$maxLen = 0
$sumLen = 0L
foreach ($b in $allBlocks) {
    if ($b.Length -gt $maxLen) { $maxLen = $b.Length }
    $sumLen += $b.Length
}
$avgLen = [Math]::Round($sumLen / [Math]::Max(1, $n), 1)
Write-Host ("[SFT-BUILD] Wrote {0} blocks to {1}" -f $n, $outPath)
Write-Host ("  curated_4x={0} ({1} base) | story_gen={2} | story_cont={3} | story_end={4} | multi_turn={5}" -f $curatedTotal, $curatedBlocks.Count, $cntGen, $cntCont, $cntEnd, $cntMulti)
Write-Host ("  char_len: avg={0} max={1}" -f $avgLen, $maxLen)
