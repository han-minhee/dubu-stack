<#
.SYNOPSIS
    Inspect or configure the Windows WDDM GPU shared-memory commit limit (`dxgmms2`).

.DESCRIPTION
    Windows Display Driver Model (WDDM 2.x/3.x) caps GPU-mappable shared system memory at
    roughly 50-67% of physical RAM unless overridden in the `dxgmms2` kernel memory manager.
    This script inspects DXGI / Vulkan / OS RAM limits and optionally configures or resets
    `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager`:
      - SystemPartitionCommitLimitPercentage
      - SystemPartitionCommitLimitPercentageMax

    Note: Modifying HKLM registry keys requires an elevated (Administrator) PowerShell
    session and a Windows reboot for `dxgmms2.sys` to apply the new GPU heap ceiling.
    For zero-reboot operation, `dubu` automatically spills excess weights above the live
    WDDM GPU heap cap into Host RAM (`DUBU_HOST_SPILL_AFTER_GB` / automatic pre-load budget).

.EXAMPLE
    .\scripts\windows\configure-wddm-memory.ps1 -Status

.EXAMPLE
    .\scripts\windows\configure-wddm-memory.ps1 -Percent 85 -Apply

.EXAMPLE
    .\scripts\windows\configure-wddm-memory.ps1 -Reset
#>
[CmdletBinding()]
param(
    [switch]$Status,
    [ValidateRange(50, 95)]
    [int]$Percent = 0,
    [switch]$Apply,
    [switch]$Reset
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RegPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager'

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-RecommendedPercent {
    param([UInt64]$TotalBytes)
    $gib = 1024MB
    if ($TotalBytes -ge 128 * $gib) { return 88 }
    if ($TotalBytes -ge 64 * $gib) { return 86 }
    if ($TotalBytes -ge 32 * $gib) { return 85 }
    return 80
}

function Show-WddmStatus {
    $cs = Get-CimInstance Win32_ComputerSystem
    $os = Get-CimInstance Win32_OperatingSystem
    $totalBytes = [UInt64]$cs.TotalPhysicalMemory
    $freeBytes = [UInt64]$os.FreePhysicalMemory * 1024
    $recPct = Get-RecommendedPercent -TotalBytes $totalBytes

    Write-Host "=== Windows WDDM Shared GPU Memory Status ==="
    Write-Host ("Physical RAM         : {0:N2} GiB total, {1:N2} GiB free" -f ($totalBytes / 1GB), ($freeBytes / 1GB))
    Write-Host ("Is Administrator     : {0}" -f (Test-IsAdmin))
    Write-Host ("Recommended WDDM pct : {0}% ({1:N2} GiB target GPU shared commit limit)" -f $recPct, (($totalBytes * $recPct / 100.0) / 1GB))

    if (Test-Path $RegPath) {
        $props = Get-ItemProperty -Path $RegPath -ErrorAction SilentlyContinue
        $curPct = if ($null -ne $props.PSObject.Properties['SystemPartitionCommitLimitPercentage']) {
            "$($props.SystemPartitionCommitLimitPercentage)%"
        } else {
            "<unset (WDDM default ~50-67%)>"
        }
        $curMax = if ($null -ne $props.PSObject.Properties['SystemPartitionCommitLimitPercentageMax']) {
            "$($props.SystemPartitionCommitLimitPercentageMax)%"
        } else {
            "<unset>"
        }
        Write-Host ("Registry LimitPct    : {0}" -f $curPct)
        Write-Host ("Registry LimitMaxPct : {0}" -f $curMax)
    } else {
        Write-Host ("Registry Key         : {0} (not present; WDDM default active)" -f $RegPath)
    }
    Write-Host "Note: Without a registry reboot, dubu automatically spills excess weights above the WDDM heap into Host RAM."
}

if ($Reset) {
    if (-not (Test-IsAdmin)) {
        throw "Administrator privileges are required to reset $RegPath. Re-run PowerShell as Administrator."
    }
    if (Test-Path $RegPath) {
        foreach ($name in @('SystemPartitionCommitLimitPercentage', 'SystemPartitionCommitLimitPercentageMax')) {
            if ($null -ne (Get-ItemProperty -Path $RegPath -Name $name -ErrorAction SilentlyContinue)) {
                Remove-ItemProperty -Path $RegPath -Name $name
                Write-Host "Removed $RegPath\$name"
            }
        }
    }
    Write-Host "WDDM kernel override cleared. Reboot Windows to restore driver default GPU heap sizing."
    exit 0
}

if ($Apply) {
    if (-not (Test-IsAdmin)) {
        throw "Administrator privileges are required to modify $RegPath. Re-run PowerShell as Administrator."
    }
    $targetPct = if ($Percent -gt 0) {
        $Percent
    } else {
        $cs = Get-CimInstance Win32_ComputerSystem
        Get-RecommendedPercent -TotalBytes ([UInt64]$cs.TotalPhysicalMemory)
    }
    if (-not (Test-Path $RegPath)) {
        New-Item -Path $RegPath -Force | Out-Null
    }
    New-ItemProperty -Path $RegPath -Name 'SystemPartitionCommitLimitPercentage' -Value $targetPct -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $RegPath -Name 'SystemPartitionCommitLimitPercentageMax' -Value $targetPct -PropertyType DWord -Force | Out-Null
    Write-Host ("Set SystemPartitionCommitLimitPercentage and SystemPartitionCommitLimitPercentageMax to {0}% at {1}" -f $targetPct, $RegPath)
    Write-Host "Reboot Windows for dxgmms2.sys to apply the enlarged GPU shared memory commit limit."
    exit 0
}

Show-WddmStatus
