param([string]$OutputDirectory = '',
      [ValidateSet('legacy','compact')][string]$Profile = 'compact',
      [ValidateRange(1,2500)][int]$Budget = 2000)
$ErrorActionPreference='Stop'
$pythonExe='C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe'
$env:PYTHONUTF8='1'
Push-Location $PSScriptRoot
try {
    & '.\scripts\start_local_model.ps1'
    $demoArgs = @('-m','associative_memory.full_demo','--formation','retain','--profile',$Profile,'--budget',$Budget)
    if ($OutputDirectory) { $demoArgs += @('--output',$OutputDirectory) }
    & $pythonExe @demoArgs
    if($LASTEXITCODE -ne 0) {throw '完整demo未完成，请检查日志与模型配置'}
} finally {Pop-Location}
