param(
    [int]$Port = 8080,
    [string]$BindAddress = "0.0.0.0",
    [string]$Root = "",
    [string]$HostHint = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
}

function Get-DefaultHostHint {
    try {
        foreach ($nic in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
            if ($nic.OperationalStatus -ne [System.Net.NetworkInformation.OperationalStatus]::Up) { continue }
            if ($nic.NetworkInterfaceType -eq [System.Net.NetworkInformation.NetworkInterfaceType]::Loopback) { continue }
            $props = $nic.GetIPProperties()
            foreach ($ua in $props.UnicastAddresses) {
                if ($ua.Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork) {
                    $ip = $ua.Address.ToString()
                    if (-not $ip.StartsWith("127.") -and -not $ip.StartsWith("169.254.")) {
                        return $ip
                    }
                }
            }
        }
    } catch {}
    return "127.0.0.1"
}

if ([string]::IsNullOrWhiteSpace($HostHint)) {
    $HostHint = Get-DefaultHostHint
}

$rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
$modelsFull = [System.IO.Path]::GetFullPath((Join-Path $rootFull "models")).TrimEnd('\')
$dataFull = [System.IO.Path]::GetFullPath((Join-Path $rootFull "data")).TrimEnd('\')
$modelsPrefix = $modelsFull + '\'
$dataPrefix = $dataFull + '\'

function HtmlEsc([string]$s) {
    if ($null -eq $s) { return "" }
    return [System.Security.SecurityElement]::Escape($s)
}

function FormatBytes([long]$b) {
    if ($b -ge 1073741824) { return ("{0:N2} GB" -f ($b / 1GB)) }
    if ($b -ge 1048576) { return ("{0:N2} MB" -f ($b / 1MB)) }
    if ($b -ge 1024) { return ("{0:N1} KB" -f ($b / 1KB)) }
    return ("{0} B" -f $b)
}

function Get-EffectiveAuthority([hashtable]$Headers, [int]$ListenPort, [string]$FallbackHost) {
    if ($Headers -and $Headers.ContainsKey("host")) {
        $h = $Headers["host"].Trim()
        if ($h -match '^[A-Za-z0-9\.\-:\[\]]+$') {
            return $h
        }
    }
    return "${FallbackHost}:$ListenPort"
}

function SendResponseHeaders(
    [System.IO.Stream]$Stream,
    [int]$StatusCode,
    [string]$StatusText,
    [string]$ContentType,
    [long]$ContentLength,
    [hashtable]$ExtraHeaders
) {
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append("HTTP/1.1 $StatusCode $StatusText`r`n")
    [void]$sb.Append("Server: ShaleHTTP/1.0`r`n")
    [void]$sb.Append("Connection: close`r`n")
    [void]$sb.Append("Accept-Ranges: bytes`r`n")
    [void]$sb.Append("Content-Type: $ContentType`r`n")
    [void]$sb.Append("Content-Length: $ContentLength`r`n")
    if ($ExtraHeaders) {
        foreach ($k in $ExtraHeaders.Keys) {
            [void]$sb.Append("${k}: $($ExtraHeaders[$k])`r`n")
        }
    }
    [void]$sb.Append("`r`n")
    $hdrBytes = [System.Text.Encoding]::ASCII.GetBytes($sb.ToString())
    $Stream.Write($hdrBytes, 0, $hdrBytes.Length)
}

function SendTextResponse(
    [System.IO.Stream]$Stream,
    [int]$StatusCode,
    [string]$StatusText,
    [string]$ContentType,
    [string]$Body,
    [bool]$SendBody,
    [hashtable]$ExtraHeaders = $null
) {
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Body)
    SendResponseHeaders $Stream $StatusCode $StatusText $ContentType $bytes.Length $ExtraHeaders
    if ($SendBody -and $bytes.Length -gt 0) {
        $Stream.Write($bytes, 0, $bytes.Length)
    }
}

function SendError([System.IO.Stream]$Stream, [int]$Code, [string]$Text, [bool]$SendBody) {
    $body = "<!doctype html><html><body><h1>$Code $(HtmlEsc $Text)</h1></body></html>`n"
    SendTextResponse $Stream $Code $Text "text/html; charset=utf-8" $body $SendBody
}

function BuildUrlPath([string[]]$Segments) {
    if (-not $Segments -or $Segments.Count -eq 0) { return "/" }
    $encoded = @()
    foreach ($seg in $Segments) {
        $encoded += [Uri]::EscapeDataString($seg)
    }
    return "/" + ($encoded -join "/")
}

function RenderRootIndex([string]$Authority) {
    $base = "http://$Authority"
    return @"
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Shale LAN File Server</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    code, pre { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; }
    pre { padding: 0.75rem 1rem; overflow-x: auto; }
    ul { line-height: 1.8; }
  </style>
</head>
<body>
  <h1>Shale LAN Artifact Server</h1>
  <p>Read-only access to <code>models/</code> and <code>data/</code> from this host.</p>
  <ul>
    <li><a href="/models/">/models/</a> &mdash; Checkpoints (<code>.silckpt</code>), trained/quantized weights (<code>.sil</code>), tokenizers (<code>.silbpe</code>), and token caches (<code>.siltok</code>)</li>
    <li><a href="/data/">/data/</a> &mdash; Corpora, SFT datasets, and test splits</li>
    <li><a href="/manifest.txt">/manifest.txt</a> &mdash; Flat list of all downloadable URLs</li>
  </ul>
  <h2>Quick Download Examples</h2>
  <pre>curl -fL -C - -O $base/models/shale_13m_organic_3k_best_t158.sil
curl -fL -C - -O $base/models/tokenizer_organic.silbpe
curl -fL -C - -O $base/data/organic_train_v2.txt
curl -fsSL $base/manifest.txt</pre>
</body>
</html>
"@
}

function RenderDirectory([string]$DirFull, [string]$UrlPath, [string[]]$Segments) {
    $disp = HtmlEsc $UrlPath
    $rows = New-Object System.Text.StringBuilder
    if ($Segments.Count -le 1) {
        [void]$rows.Append("<tr><td><a href=`"/`">../</a></td><td>dir</td><td>-</td><td>-</td></tr>`n")
    } else {
        $parentUrl = (BuildUrlPath $Segments[0..($Segments.Count - 2)]) + "/"
        [void]$rows.Append("<tr><td><a href=`"$parentUrl`">../</a></td><td>dir</td><td>-</td><td>-</td></tr>`n")
    }

    $dirs = Get-ChildItem -LiteralPath $DirFull -Directory -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($d in $dirs) {
        $href = [Uri]::EscapeDataString($d.Name) + "/"
        $nameHtml = HtmlEsc ($d.Name + "/")
        $mtime = $d.LastWriteTimeUtc.ToString("yyyy-MM-dd HH:mm:ss 'UTC'")
        [void]$rows.Append("<tr><td><a href=`"$href`">$nameHtml</a></td><td>dir</td><td>-</td><td>$mtime</td></tr>`n")
    }

    $files = Get-ChildItem -LiteralPath $DirFull -File -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $href = [Uri]::EscapeDataString($f.Name)
        $nameHtml = HtmlEsc $f.Name
        $sz = FormatBytes $f.Length
        $mtime = $f.LastWriteTimeUtc.ToString("yyyy-MM-dd HH:mm:ss 'UTC'")
        [void]$rows.Append("<tr><td><a href=`"$href`">$nameHtml</a></td><td>file</td><td>$sz</td><td>$mtime</td></tr>`n")
    }

    return @"
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Index of $disp</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 1000px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
    th, td { text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid #e5e7eb; font-family: ui-monospace, monospace; font-size: 0.92rem; }
    th { background: #f9fafb; font-family: system-ui, sans-serif; }
  </style>
</head>
<body>
  <h1>Index of $disp</h1>
  <table>
    <thead><tr><th>Name</th><th>Type</th><th>Size</th><th>Modified</th></tr></thead>
    <tbody>
$($rows.ToString())    </tbody>
  </table>
</body>
</html>
"@
}

function BuildManifest([string]$Authority) {
    $base = "http://$Authority"
    $urls = New-Object System.Collections.Generic.List[string]
    foreach ($pair in @(
        @{ Prefix = "models"; Dir = $modelsFull },
        @{ Prefix = "data";   Dir = $dataFull }
    )) {
        if (-not (Test-Path -LiteralPath $pair.Dir)) { continue }
        $baseLen = $pair.Dir.Length
        $items = Get-ChildItem -LiteralPath $pair.Dir -File -Recurse -ErrorAction SilentlyContinue
        foreach ($item in $items) {
            $rel = $item.FullName.Substring($baseLen).TrimStart('\')
            $parts = @($pair.Prefix) + ($rel -split '\\')
            $enc = @()
            foreach ($p in $parts) { $enc += [Uri]::EscapeDataString($p) }
            $urls.Add($base + "/" + ($enc -join "/"))
        }
    }
    $sorted = $urls | Sort-Object
    return (($sorted -join "`n") + "`n")
}

function GetContentType([string]$FilePath) {
    $ext = [System.IO.Path]::GetExtension($FilePath).ToLowerInvariant()
    switch ($ext) {
        ".txt"  { return "text/plain; charset=utf-8" }
        ".md"   { return "text/plain; charset=utf-8" }
        ".csv"  { return "text/csv; charset=utf-8" }
        ".json" { return "application/json; charset=utf-8" }
        ".html" { return "text/html; charset=utf-8" }
        default { return "application/octet-stream" }
    }
}

$bindIp = [System.Net.IPAddress]::Parse($BindAddress)
$listener = New-Object System.Net.Sockets.TcpListener($bindIp, $Port)
$listener.Start()

Write-Host "[SHALE-HTTP] Serving models/ and data/ from $rootFull"
Write-Host "[SHALE-HTTP] Bind:  http://${BindAddress}:$Port/"
Write-Host "[SHALE-HTTP] Local: http://127.0.0.1:$Port/"
Write-Host "[SHALE-HTTP] LAN:   http://${HostHint}:$Port/"
Write-Host "[SHALE-HTTP] Manifest: http://${HostHint}:$Port/manifest.txt"
[Console]::Out.Flush()

$buf = New-Object byte[] 262144
$hdrScratch = New-Object byte[] 4096

try {
    while ($true) {
        $client = $listener.AcceptTcpClient()
        try {
            $client.ReceiveTimeout = 10000
            $client.SendTimeout = 60000
            $stream = $client.GetStream()

            $rawList = New-Object System.Collections.Generic.List[byte]
            $hdrEnd = -1
            while ($rawList.Count -lt 16384) {
                $n = $stream.Read($hdrScratch, 0, $hdrScratch.Length)
                if ($n -le 0) { break }
                for ($i = 0; $i -lt $n; $i++) {
                    $rawList.Add($hdrScratch[$i])
                }
                $cnt = $rawList.Count
                if ($cnt -ge 4) {
                    for ($j = [Math]::Max(0, $cnt - $n - 3); $j -le $cnt - 4; $j++) {
                        if ($rawList[$j] -eq 13 -and $rawList[$j + 1] -eq 10 -and $rawList[$j + 2] -eq 13 -and $rawList[$j + 3] -eq 10) {
                            $hdrEnd = $j + 4
                            break
                        }
                    }
                    if ($hdrEnd -ge 0) { break }
                }
            }

            if ($rawList.Count -eq 0) { continue }
            $hdrStr = [System.Text.Encoding]::ASCII.GetString($rawList.ToArray())
            $lines = $hdrStr -split "`r`n"
            if ($lines.Count -lt 1) { continue }

            $reqParts = $lines[0].Split(' ')
            if ($reqParts.Count -lt 2) {
                SendError $stream 400 "Bad Request" $true
                continue
            }
            $method = $reqParts[0].ToUpperInvariant()
            $target = $reqParts[1]
            $sendBody = ($method -ne "HEAD")
            if ($method -ne "GET" -and $method -ne "HEAD") {
                SendError $stream 405 "Method Not Allowed" $true
                continue
            }

            $headers = @{}
            for ($li = 1; $li -lt $lines.Count; $li++) {
                $line = $lines[$li]
                if ([string]::IsNullOrEmpty($line)) { break }
                $colon = $line.IndexOf(':')
                if ($colon -gt 0) {
                    $hk = $line.Substring(0, $colon).Trim().ToLowerInvariant()
                    $hv = $line.Substring($colon + 1).Trim()
                    $headers[$hk] = $hv
                }
            }

            $authority = Get-EffectiveAuthority $headers $Port $HostHint
            $qIdx = $target.IndexOf('?')
            $rawPath = if ($qIdx -ge 0) { $target.Substring(0, $qIdx) } else { $target }
            $decodedPath = [Uri]::UnescapeDataString($rawPath)

            if ($decodedPath -eq "/" -or $decodedPath -eq "") {
                $html = RenderRootIndex $authority
                SendTextResponse $stream 200 "OK" "text/html; charset=utf-8" $html $sendBody
                continue
            }

            if ($decodedPath -eq "/manifest.txt") {
                $manifest = BuildManifest $authority
                SendTextResponse $stream 200 "OK" "text/plain; charset=utf-8" $manifest $sendBody
                continue
            }

            $rawSegs = $decodedPath.Split('/') | Where-Object { $_ -ne "" }
            $segments = @($rawSegs)
            $unsafe = $false
            foreach ($seg in $segments) {
                if ($seg -eq "." -or $seg -eq ".." -or $seg.Contains('\') -or $seg.Contains(':')) {
                    $unsafe = $true
                    break
                }
            }
            if ($unsafe -or $segments.Count -eq 0) {
                SendError $stream 403 "Forbidden" $sendBody
                continue
            }

            $top = $segments[0].ToLowerInvariant()
            if ($top -ne "models" -and $top -ne "data") {
                SendError $stream 403 "Forbidden" $sendBody
                continue
            }

            $candidate = $rootFull
            foreach ($seg in $segments) {
                $candidate = Join-Path $candidate $seg
            }
            $fullPath = [System.IO.Path]::GetFullPath($candidate).TrimEnd('\')

            $inModels = $fullPath.Equals($modelsFull, [System.StringComparison]::OrdinalIgnoreCase) -or $fullPath.StartsWith($modelsPrefix, [System.StringComparison]::OrdinalIgnoreCase)
            $inData = $fullPath.Equals($dataFull, [System.StringComparison]::OrdinalIgnoreCase) -or $fullPath.StartsWith($dataPrefix, [System.StringComparison]::OrdinalIgnoreCase)
            if (-not ($inModels -or $inData)) {
                SendError $stream 403 "Forbidden" $sendBody
                continue
            }

            if (Test-Path -LiteralPath $fullPath -PathType Container) {
                if (-not $decodedPath.EndsWith("/")) {
                    $redir = (BuildUrlPath $segments) + "/"
                    SendTextResponse $stream 301 "Moved Permanently" "text/html; charset=utf-8" "" $false @{ "Location" = $redir }
                    continue
                }
                $dirHtml = RenderDirectory $fullPath $decodedPath $segments
                SendTextResponse $stream 200 "OK" "text/html; charset=utf-8" $dirHtml $sendBody
                continue
            }

            if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
                SendError $stream 404 "Not Found" $sendBody
                continue
            }

            $fs = [System.IO.File]::Open($fullPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
            try {
                $totalLen = $fs.Length
                $ctype = GetContentType $fullPath
                $startByte = [long]0
                $endByte = if ($totalLen -gt 0) { $totalLen - 1 } else { [long]-1 }
                $isPartial = $false
                $badRange = $false

                if ($headers.ContainsKey("range")) {
                    $rangeVal = $headers["range"]
                    if ($totalLen -le 0) {
                        $badRange = $true
                    } elseif ($rangeVal -match '^bytes=(\d*)-(\d*)$') {
                        $rStartStr = $Matches[1]
                        $rEndStr = $Matches[2]
                        if ($rStartStr -eq "" -and $rEndStr -eq "") {
                            $badRange = $true
                        } elseif ($rStartStr -eq "") {
                            $suffix = [long]$rEndStr
                            if ($suffix -le 0) {
                                $badRange = $true
                            } else {
                                $startByte = [Math]::Max([long]0, $totalLen - $suffix)
                                $endByte = $totalLen - 1
                                $isPartial = $true
                            }
                        } else {
                            $startByte = [long]$rStartStr
                            $endByte = if ($rEndStr -eq "") { $totalLen - 1 } else { [Math]::Min([long]$rEndStr, $totalLen - 1) }
                            if ($startByte -lt 0 -or $startByte -ge $totalLen -or $endByte -lt $startByte) {
                                $badRange = $true
                            } else {
                                $isPartial = $true
                            }
                        }
                    } else {
                        $badRange = $true
                    }
                }

                if ($badRange) {
                    SendTextResponse $stream 416 "Range Not Satisfiable" "text/plain; charset=utf-8" "Range Not Satisfiable`n" $sendBody @{ "Content-Range" = "bytes */$totalLen" }
                    continue
                }

                if ($isPartial) {
                    $sendLen = $endByte - $startByte + 1
                    $extra = @{ "Content-Range" = "bytes $startByte-$endByte/$totalLen" }
                    SendResponseHeaders $stream 206 "Partial Content" $ctype $sendLen $extra
                } else {
                    $sendLen = $totalLen
                    SendResponseHeaders $stream 200 "OK" $ctype $sendLen $null
                }

                if ($sendBody -and $sendLen -gt 0) {
                    [void]$fs.Seek($startByte, [System.IO.SeekOrigin]::Begin)
                    $rem = $sendLen
                    while ($rem -gt 0) {
                        $toRead = [int][Math]::Min($buf.Length, $rem)
                        $read = $fs.Read($buf, 0, $toRead)
                        if ($read -le 0) { break }
                        $stream.Write($buf, 0, $read)
                        $rem -= $read
                    }
                }
            } finally {
                $fs.Dispose()
            }
        } catch {
            # Ignore client disconnect / socket reset errors and keep serving
        } finally {
            try { $client.Close() } catch {}
        }
    }
} finally {
    try { $listener.Stop() } catch {}
}
