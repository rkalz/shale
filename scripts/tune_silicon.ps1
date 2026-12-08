param(
    [switch]$Status,
    [switch]$Apply,
    [switch]$Restore
)

$stateFile = Join-Path $PSScriptRoot "tune_state.json"

function Get-ActivePlanGuid {
    $out = powercfg /getactivescheme
    if ($out -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
        return $Matches[1]
    }
    return $null
}

if ($Status -or (-not $Apply -and -not $Restore)) {
    Write-Host "=== SiliconLM Power & PCIe Status ==="
    powercfg /getactivescheme
    Write-Host "`nAvailable Schemes:"
    powercfg /list
    if (Test-Path $stateFile) {
        Write-Host "`nSaved restore state ($stateFile):"
        Get-Content $stateFile
    }
    exit 0
}

if ($Apply) {
    $origGuid = Get-ActivePlanGuid
    if (-not $origGuid) { Write-Error "Could not detect active power scheme GUID."; exit 1 }
    if (-not (Test-Path $stateFile)) {
        @{ original_guid = $origGuid; applied_at = (Get-Date).ToString("o") } | ConvertTo-Json | Set-Content $stateFile
    }
    # Duplicate Balanced or High Performance (8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c) cleanly
    $hpGuid = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
    $list = (powercfg /list) -join "`n"
    if ($list -match $hpGuid) {
        powercfg /setactive $hpGuid
        $targetGuid = $hpGuid
    } else {
        $dupOut = powercfg /duplicatescheme $origGuid
        if ($dupOut -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
            $targetGuid = $Matches[1]
            powercfg /changename $targetGuid "SiliconLM Max Performance" "Temporary high-performance profile for SiliconLM"
            powercfg /setactive $targetGuid
            $state = Get-Content $stateFile | ConvertFrom-Json
            $state | Add-Member -NotePropertyName "created_guid" -NotePropertyValue $targetGuid -Force
            $state | ConvertTo-Json | Set-Content $stateFile
        } else {
            $targetGuid = $origGuid
        }
    }

    # CPU min/max 100%, active cooling, PCIe ASPM OFF (0), Intel Graphics Max Performance (2)
    powercfg /setacvalueindex $targetGuid SUB_PROCESSOR PROCTHROTTLEMIN 100
    powercfg /setacvalueindex $targetGuid SUB_PROCESSOR PROCTHROTTLEMAX 100
    powercfg /setacvalueindex $targetGuid SUB_PROCESSOR SYSCOOLPOL 1
    powercfg /setacvalueindex $targetGuid 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 0
    powercfg /setacvalueindex $targetGuid 44f3beca-a7c0-460e-9df2-bb8b99e0cba6 3619c3f2-afb2-4afc-b0e9-e7fef372de36 2 2>$null
    powercfg /setactive $targetGuid
    Write-Host "Applied SiliconLM Max Performance tuning (original GUID $origGuid saved to tune_state.json)."
    powercfg /getactivescheme
}

if ($Restore) {
    if (-not (Test-Path $stateFile)) {
        Write-Host "No tune_state.json found; nothing to restore."
        exit 0
    }
    $state = Get-Content $stateFile | ConvertFrom-Json
    if ($state.original_guid) {
        powercfg /setactive $state.original_guid
        Write-Host "Restored original power scheme: $($state.original_guid)"
    }
    if ($state.created_guid) {
        powercfg /delete $state.created_guid 2>$null
    }
    Remove-Item $stateFile -Force
    powercfg /getactivescheme
}
