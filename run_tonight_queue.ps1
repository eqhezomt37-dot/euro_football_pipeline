# 严禁同时运行第二个 5Dollar 进程（包括另一份夜间队列）。所有步骤均支持断点续传。
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

$beijingOffset = [TimeSpan]::FromHours(8)
$date = [DateTimeOffset]::UtcNow.ToOffset($beijingOffset).ToString('yyyyMMdd')
$logDir = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop | Out-Null
$logFile = Join-Path $logDir "tonight_queue_$date.log"

function Write-QueueLog {
    param([string]$Message)

    $now = [DateTimeOffset]::UtcNow.ToOffset($beijingOffset).ToString('yyyy-MM-dd HH:mm:ss')
    $line = "[$now 北京时间] $Message"
    Write-Host $line
    Add-Content -LiteralPath $logFile -Value $line -Encoding UTF8 -ErrorAction Stop
}

function Invoke-QueueStep {
    param([string]$Step, [string[]]$Command)

    Write-QueueLog "$Step 开始 | python -B $($Command -join ' ')"
    try {
        # Windows PATH 常同时存在 Anaconda 与 WindowsApps 占位程序，取首个真实 python.exe 避免数组拼接。
        $pyCandidates = @(Get-Command python -CommandType Application -ErrorAction Stop | Where-Object { $_.Source -notmatch 'WindowsApps\\python\.exe$' })
        if ($pyCandidates.Count -eq 0) {
            $pyCandidates = @(Get-Command python -CommandType Application -ErrorAction Stop)
        }
        $python = [string]$pyCandidates[0].Source
        & $python -B @Command 2>&1 | ForEach-Object { Write-QueueLog "[$Step] $_" }
        $code = $LASTEXITCODE
    } catch {
        Write-QueueLog "$Step 启动或执行异常 | $_"
        $code = 1
    }
    Write-QueueLog "$Step 结束 | 退出码 $code"
    return $code
}

Write-QueueLog '夜间队列开始。'
$failed = @()
$seasons = '26/27,25/26,24/25,23/24,22/23'

$code = Invoke-QueueStep -Step 'Step 1' -Command @(
    'code/ingest/sync_odds_history_5dollar.py', '--scope', 'big5', '--seasons', '23/24,22/23', '--workers', '4'
)
if ($code -eq 0) {
    $code = Invoke-QueueStep -Step 'Harvest' -Command @('model/experiments/run_overnight_v31_harvest.py', '--workers', '4')
    if ($code -ne 0) { $failed += 'Harvest' }
} else {
    $failed += 'Step 1'
    Write-QueueLog '警报：Step 1 失败，跳过 Harvest，避免用残缺盘口建表。继续后续独立采集。'
}

$code = Invoke-QueueStep -Step 'Step 2' -Command @(
    'code/ingest/sync_ultra_5dollar.py', '--stage', 'events', '--scope', 'leagues', '--leagues', '葡超',
    '--seasons', $seasons, '--workers', '3'
)
if ($code -ne 0) { $failed += 'Step 2' }
$code = Invoke-QueueStep -Step 'Step 3' -Command @(
    'code/ingest/sync_ultra_5dollar.py', '--stage', 'events', '--scope', 'cups', '--seasons', $seasons, '--workers', '3'
)
if ($code -ne 0) { $failed += 'Step 3' }
$code = Invoke-QueueStep -Step 'Step 4' -Command @(
    'code/ingest/sync_ultra_5dollar.py', '--stage', 'all', '--scope', 'intl', '--seasons', $seasons, '--workers', '3'
)
if ($code -ne 0) { $failed += 'Step 4' }

foreach ($scope in @('non_big5', 'cups', 'intl')) {
    $step = "Step 5 $scope"
    $code = Invoke-QueueStep -Step $step -Command @(
        'code/ingest/sync_odds_history_5dollar.py', '--scope', $scope, '--seasons', $seasons, '--markets', 'fast', '--workers', '4'
    )
    if ($code -ne 0) { $failed += $step }
}

if ($failed.Count -gt 0) {
    Write-QueueLog "夜间队列结束 | 失败步骤 $($failed -join '、')"
    exit 1
}
Write-QueueLog '夜间队列全部完成。'
exit 0
