[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Apply
)

$ErrorActionPreference = "Stop"

if (-not $Apply) {
    $DryRun = $true
}

$ToolRoot = Split-Path -Parent $PSScriptRoot
$ProfileDir = Join-Path $ToolRoot "data\edge-profile"

# Strictly allowlisted regenerable browser cache targets only.
# NEVER touches Cookies, Network, Local Storage, Session Storage, Sessions*, Login Data*, Preferences, or Local State.
$AllowlistedCacheTargets = @(
    "component_crx_cache",
    "ProvenanceData",
    "Default\Cache",
    "Default\Code Cache",
    "BrowserMetrics",
    "Crashpad"
)

$ProtectedKeywords = @("Cookies", "Network", "Local Storage", "Session Storage", "Sessions", "Login Data", "Preferences", "Local State")

function Get-DirBytes([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return 0L }
    $sum = 0L
    Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | ForEach-Object { $sum += $_.Length }
    return $sum
}

$modeLabel = if ($DryRun) { "DRY-RUN" } else { "APPLY" }
Write-Output "=== Colab Waifu2x Studio Safe Cache Cleaner [$modeLabel] ==="
Write-Output "Profile root: $ProfileDir"

if (-not (Test-Path -LiteralPath $ProfileDir -PathType Container)) {
    Write-Output "Profile directory does not exist; nothing to clean."
    exit 0
}

$totalBytes = 0L
$freedBytes = 0L
$skippedLocked = 0

foreach ($rel in $AllowlistedCacheTargets) {
    foreach ($kw in $ProtectedKeywords) {
        if ($rel -like "*$kw*") {
            throw "Safety guard tripped: refusing to touch protected path '$rel'"
        }
    }
    $target = Join-Path $ProfileDir $rel
    if (-not (Test-Path -LiteralPath $target)) {
        continue
    }
    $bytes = Get-DirBytes $target
    $mb = [math]::Round($bytes / 1MB, 2)
    $totalBytes += $bytes
    if ($DryRun) {
        Write-Output ("[DRY-RUN] WOULD CLEAN {0} ({1} MB)" -f $rel, $mb)
    } else {
        try {
            Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop
            $freedBytes += $bytes
            Write-Output ("[CLEANED] {0} ({1} MB)" -f $rel, $mb)
        } catch {
            $skippedLocked += 1
            Write-Output ("[SKIPPED-LOCKED] {0} ({1} MB) - close Colab Waifu2x Studio window first: {2}" -f $rel, $mb, $_.Exception.Message)
        }
    }
}

Write-Output ("Total allowlisted cache detected: {0} MB" -f ([math]::Round($totalBytes / 1MB, 2)))
if (-not $DryRun) {
    Write-Output ("Freed: {0} MB (locked skipped: {1})" -f ([math]::Round($freedBytes / 1MB, 2), $skippedLocked))
}
