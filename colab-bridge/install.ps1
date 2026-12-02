<#
.SYNOPSIS
    One-click installer for the Antigravity Multi-Account Google Colab plugin.
.DESCRIPTION
    Creates an isolated Python 3.12+ virtual environment under tools/colab-bridge/.venv,
    installs requirements, initializes config/config.json, syncs plugin metadata & skill
    into ~/.gemini/config/plugins/colab/, writes mcp_config.json with absolute paths, and
    runs the doctor check.
#>
[CmdletBinding()]
param(
    [string]$TargetDir = (Join-Path $env:USERPROFILE ".gemini\config\plugins\colab")
)

$ErrorActionPreference = "Stop"
$SourceDir = (Resolve-Path $PSScriptRoot).Path

function Find-Python312 {
    $candidates = @(
        (Join-Path $env:APPDATA "uv\python\cpython-3.12.13-windows-x86_64-none\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe")
    )
    $uvDir = Join-Path $env:APPDATA "uv\python"
    if (Test-Path $uvDir) {
        $uvFound = Get-ChildItem -Path $uvDir -Filter "python.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "3\.1[2-9]" } |
            Select-Object -First 1 -ExpandProperty FullName
        if ($uvFound) {
            $candidates = @($uvFound) + $candidates
        }
    }

    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) {
            return $c
        }
    }

    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        $probe = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $probe -and (Test-Path $probe.Trim())) {
            return $probe.Trim()
        }
    }

    foreach ($cmdName in @("python", "python3")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd) {
            $verOk = & $cmd.Source -c "import sys; print(int(sys.version_info >= (3, 12)))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOk -and $verOk.Trim() -eq "1") {
                return $cmd.Source
            }
        }
    }

    throw "Python 3.12+ is required for google-colab-cli, but no Python >= 3.12 interpreter was found."
}

Push-Location $SourceDir
try {
    $VenvDir = Join-Path $SourceDir ".venv"
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"

    if (-not (Test-Path $VenvPy)) {
        $Py312 = Find-Python312
        Write-Host "[*] Creating Python 3.12+ virtual environment using: $Py312" -ForegroundColor Cyan
        & $Py312 -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "[*] Installing isolated Python dependencies..." -ForegroundColor Yellow
    & $VenvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install -r (Join-Path $SourceDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $LocalConfig = Join-Path $SourceDir "config\config.json"
    $ExampleConfig = Join-Path $SourceDir "config\config.example.json"
    if (-not (Test-Path $LocalConfig) -and (Test-Path $ExampleConfig)) {
        Copy-Item -Path $ExampleConfig -Destination $LocalConfig -Force
        Write-Host "[+] Initialized config/config.json from template." -ForegroundColor Green
    }

    Write-Host "[*] Syncing plugin bundle to $TargetDir ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
    foreach ($item in @("plugin.json", "README.md", "assets", "skills")) {
        $srcItem = Join-Path $SourceDir $item
        $dstItem = Join-Path $TargetDir $item
        if (Test-Path $srcItem) {
            if (Test-Path $srcItem -PathType Container) {
                New-Item -ItemType Directory -Path $dstItem -Force | Out-Null
                Copy-Item -Path (Join-Path $srcItem "*") -Destination $dstItem -Recurse -Force
            } else {
                Copy-Item -Path $srcItem -Destination $dstItem -Force
            }
        }
    }

    $McpServerPy = Join-Path $SourceDir "src\mcp_server.py"
    $McpConfigObj = [ordered]@{
        mcpServers = [ordered]@{
            "colab-bridge" = [ordered]@{
                command = $VenvPy
                args    = @($McpServerPy)
                env     = [ordered]@{
                    COLAB_BRIDGE_HOME  = $SourceDir
                    PYTHONUNBUFFERED   = "1"
                    PYTHONIOENCODING   = "utf-8"
                }
            }
        }
    }
    $McpJson = $McpConfigObj | ConvertTo-Json -Depth 5
    [System.IO.File]::WriteAllText(
        (Join-Path $TargetDir "mcp_config.json"),
        $McpJson + "`n",
        (New-Object System.Text.UTF8Encoding($false))
    )
    Write-Host "[+] Wrote plugin mcp_config.json pointing to isolated .venv." -ForegroundColor Green

    Write-Host "[*] Running doctor health check..." -ForegroundColor Yellow
    & $VenvPy (Join-Path $SourceDir "src\main.py") "doctor"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "`n[OK] Antigravity plugin 'colab' installed at: $TargetDir" -ForegroundColor Green
Write-Host "Next: Start a new turn in Antigravity and ask to log into your Google Colab account(s)." -ForegroundColor Cyan
