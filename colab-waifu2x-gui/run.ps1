# ==========================================
# colab-waifu2x-gui 控制台调试运行器
# ==========================================
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"

Push-Location $ScriptDir
try {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "[!] 检测到专属虚拟环境尚未就绪，正在初始化 (.venv)..." -ForegroundColor Yellow
        $pyCmd = $null
        if (Get-Command py -ErrorAction SilentlyContinue) {
            $pyCmd = "py -3"
        } elseif (Get-Command python -ErrorAction SilentlyContinue) {
            $pyCmd = "python"
        }
        if (-not $pyCmd) {
            Write-Error "[-] 未找到系统 Python 3。"
            exit 1
        }
        Invoke-Expression "$pyCmd -m venv `"$ScriptDir\.venv`""
        if (-not (Test-Path $VenvPython)) {
            Write-Error "[-] 虚拟环境创建失败。"
            exit 1
        }
        $ReqFile = Join-Path $ScriptDir "requirements.txt"
        if (Test-Path $ReqFile) {
            & $VenvPython -m pip install -r $ReqFile
        }
    }

    $CfgFile = Join-Path $ScriptDir "config\config.json"
    $CfgExample = Join-Path $ScriptDir "config\config.example.json"
    if (-not (Test-Path $CfgFile) -and (Test-Path $CfgExample)) {
        Copy-Item -Path $CfgExample -Destination $CfgFile -Force
    }

    $MainScript = Join-Path $ScriptDir "src\main.py"
    Write-Host "[*] 正在启动 Colab Waifu2x Studio (按 Ctrl+C 终止)..." -ForegroundColor Cyan
    & $VenvPython $MainScript @args
} finally {
    Pop-Location
}
