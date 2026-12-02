<#
.SYNOPSIS
    Launch colab-bridge CLI or MCP server using the isolated Python 3.12 virtual environment.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PassThruArgs
)

$ErrorActionPreference = "Stop"
$ToolRoot = $PSScriptRoot
$VenvPy = Join-Path $ToolRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found at $VenvPy. Please run .\install.ps1 first."
    exit 1
}

Push-Location $ToolRoot
try {
    if (-not $PassThruArgs -or $PassThruArgs.Count -eq 0) {
        & $VenvPy "src\main.py" "doctor"
    } else {
        & $VenvPy "src\main.py" @PassThruArgs
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
