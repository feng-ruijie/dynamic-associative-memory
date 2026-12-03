param([switch]$PullModel, [string]$HttpsProxy = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$localRoot = Join-Path $projectRoot '.local'
$runtime = Join-Path $localRoot 'ollama-v0.40.16\ollama.exe'
$logRoot = Join-Path $localRoot 'logs'
if (-not (Test-Path -LiteralPath $runtime)) { throw "运行工具不存在：$runtime" }
New-Item -ItemType Directory -Path $logRoot,(Join-Path $localRoot 'models') -Force | Out-Null
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_MODELS = Join-Path $localRoot 'models'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_CONTEXT_LENGTH = '4096'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_KEEP_ALIVE = '5m'
if ($HttpsProxy) { $env:HTTPS_PROXY = $HttpsProxy }
$running = $false
try {
    $version = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 -NoProxy
    $running = $true
} catch { }
if (-not $running) {
    $process = Start-Process -FilePath $runtime -ArgumentList 'serve' -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logRoot 'ollama.stdout.log') -RedirectStandardError (Join-Path $logRoot 'ollama.stderr.log')
    $process.Id | Set-Content -LiteralPath (Join-Path $localRoot 'ollama.pid') -Encoding ascii
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $version = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 -NoProxy
            $running = $true
            break
        } catch { if ($process.HasExited) { break } }
    }
}
if (-not $running) { throw "本地服务启动失败，请查看 $logRoot\ollama.stderr.log" }
Write-Output "本地服务已就绪：127.0.0.1:11434；版本 $($version.version)"
if ($PullModel) {
    & $runtime pull 'qwen3.5:4b'
    if ($LASTEXITCODE -ne 0) { throw '模型下载失败' }
}
