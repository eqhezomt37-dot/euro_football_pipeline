# 每周从深圳 ECS 轻量拉取 6 张云端独有实盘表（odds/lineup 快照与 v2 台账）并幂等合入本地主库。
# 兼容 Windows PowerShell 5.1；默认拉取近 14 天增量（跨周重叠容错），支持 -Install/-Uninstall/-Status/-DryRun。
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun,
    [int]$Days = 14,
    [string]$DayOfWeek = 'Monday',
    [string]$Time = '09:00',
    [string]$EcsHost = '39.108.73.127',
    [string]$SshKey = "$env:USERPROFILE\.ssh\aliyun_ecs_ed25519"
)

$ErrorActionPreference = 'Stop'
$TaskName = 'EuroFootballSyncCloudDeltaWeekly'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ScriptPath = $MyInvocation.MyCommand.Path
$LogDir = Join-Path $ProjectRoot 'data\runtime\logs'
$LogFile = Join-Path $LogDir 'cloud_delta_sync.log'
$LocalDelta = Join-Path $ProjectRoot 'data\runtime\cloud_delta_latest.sqlite3.gz'
$RemoteDelta = '/tmp/euro_football_cloud_delta.sqlite3.gz'

if ($Status) {
    Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue | Format-List TaskName, State, TaskPath
    Get-ScheduledTaskInfo -TaskName $TaskName -ErrorAction SilentlyContinue | Format-List LastRunTime, LastTaskResult, NextRunTime
    exit 0
}

if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "已卸载计划任务：$TaskName"
    exit 0
}

if ($Install) {
    $PsExe = (Get-Command powershell.exe).Source
    $Args = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ScriptPath`" -Days $Days"
    $Action = New-ScheduledTaskAction -Execute $PsExe -Argument $Args -WorkingDirectory $ProjectRoot
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DayOfWeek -At ([DateTime]::ParseExact($Time, 'HH:mm', $null))
    # 开启 StartWhenAvailable：周一 09:00 若关机/休眠，开机后自动补跑一次。
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
        -Description '每周自动从深圳 ECS 拉取 6 张云端实盘增量表并幂等合入本地 SQLite' -Force | Out-Null
    Write-Output "已注册每周 $DayOfWeek $Time（开机补跑）计划任务：$TaskName"
    exit 0
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    throw '未找到 python，请先安装 Python 3.10+ 并加入 PATH。'
}
if (-not (Test-Path -LiteralPath $SshKey)) {
    throw "未找到 ECS SSH 私钥：$SshKey"
}

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Output $line
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

Set-Location -LiteralPath $ProjectRoot
$Env:PYTHONDONTWRITEBYTECODE = '1'
Write-Log "开始拉取云端近 $Days 天实盘增量（ECS=$EcsHost，DryRun=$DryRun）..."

try {
    # 1. 云端以 football 用户只读导出 6 张实盘表增量压缩包（仅几百 KB）。
    $remoteCmd = "cd /opt/euro_football_pipeline && sudo -u football env PYTHONDONTWRITEBYTECODE=1 /opt/euro_football_pipeline/venv/bin/python3 -B code/app/sync_cloud_delta.py export --days $Days --out $RemoteDelta"
    $exportOut = & ssh -i $SshKey -o BatchMode=yes -o ConnectTimeout=15 "root@$EcsHost" $remoteCmd 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "ECS 导出增量失败：$($exportOut -join ' ')"
    }
    foreach ($l in $exportOut) { Write-Log "  [ECS] $l" }

    # 2. 下载到本地 data/runtime/ 并清理远端 /tmp 临时包。
    $scpOut = & scp -i $SshKey -o BatchMode=yes -o ConnectTimeout=15 "root@${EcsHost}:$RemoteDelta" $LocalDelta 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "SCP 下载增量包失败：$($scpOut -join ' ')"
    }
    & ssh -i $SshKey -o BatchMode=yes -o ConnectTimeout=15 "root@$EcsHost" "rm -f $RemoteDelta" 2>&1 | Out-Null

    # 3. 幂等合入本地主库（遇并发锁时简单重试）。
    $mergeArgs = @('-B', 'code/app/sync_cloud_delta.py', 'merge', '--in', $LocalDelta)
    if ($DryRun) { $mergeArgs += '--dry-run' }
    $mergeOut = & $Python.Source @mergeArgs 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "本地合并增量失败：$($mergeOut -join ' ')"
    }
    foreach ($l in $mergeOut) { Write-Log "  [LOCAL] $l" }
    Write-Log '云端实盘增量同步完成。'
} catch {
    Write-Log "ERROR: $($_.Exception.Message)"
    exit 1
}
