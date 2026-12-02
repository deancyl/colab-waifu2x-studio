<#
.SYNOPSIS
    Gracefully stop any running colab-bridge MCP server processes.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$ToolRoot = $PSScriptRoot

Push-Location $ToolRoot
try {
    $procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.CommandLine -and
            $_.CommandLine -match 'colab-bridge' -and
            $_.CommandLine -match 'mcp_server\.py'
        }

    if (-not $procs) {
        Write-Host "[*] No running colab-bridge MCP server process found." -ForegroundColor Gray
        exit 0
    }

    foreach ($p in $procs) {
        Write-Host "[*] Stopping colab-bridge PID $($p.ProcessId)..." -ForegroundColor Yellow
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[OK] Stopped colab-bridge process(es)." -ForegroundColor Green
} finally {
    Pop-Location
}
