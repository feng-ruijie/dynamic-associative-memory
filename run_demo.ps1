param([string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
$pythonExe = 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw '请将 run_demo.ps1 中的 pythonExe 改为 Python 3.11+ 的绝对路径。'
}
$env:PYTHONUTF8 = '1'
Push-Location $PSScriptRoot
try {
    if ($OutputDirectory) {
        & $pythonExe -m associative_memory demo --output $OutputDirectory
    } else {
        & $pythonExe -m associative_memory demo
    }
    if ($LASTEXITCODE -ne 0) { throw "本地实验失败，退出码 $LASTEXITCODE" }
} finally { Pop-Location }
