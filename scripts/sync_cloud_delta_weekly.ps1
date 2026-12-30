# 定时从深圳 ECS 拉取 6 张实盘增量表、近 N 天完赛 fixtures 与 studio_feed 临场快照并幂等合入本地。
# 兼容 Windows PowerShell 5.1；内置开机网络缓冲、3 次 SSH/SCP 重试与失败邮件告警。
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun,
    [int]$Days = 14,
    [string[]]$DaysOfWeek = @('Monday', 'Thursday'),
    [string]$Time = '09:00',
    [int]$StartupDelaySec = 15,
    [string]$EcsHost = '39.108.73.127',
    [string]$SshKey = "$env:USERPROFILE\.ssh\aliyun_ecs_ed25519"
)

$ErrorActionPreference = 'Stop'
$TaskName = 'EuroFootballSyncCloudDeltaWeekly'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ScriptPath = $MyInvocation.MyCommand.Path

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
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DaysOfWeek -At ([DateTime]::ParseExact($Time, 'HH:mm', $null))
    # 开启 StartWhenAvailable：关机/休眠错过时开机补跑；避免重复实例并发。
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
        -Description '每周两次自动从深圳 ECS 拉取实盘增量表、完赛赛程与临场快照并幂等合入本地' -Force | Out-Null
    Write-Output "已注册每周 $($DaysOfWeek -join ',') $Time（开机补跑）计划任务：$TaskName"
    exit 0
}

Set-Location -LiteralPath $ProjectRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$args0 = @("-B", "scripts/sync_ecs.py", "pull", "--ecs-host", $EcsHost, "--ssh-key", $SshKey)
$args0 += @("--days", "$Days", "--startup-delay", "$StartupDelaySec")
if ($DryRun) { $args0 += "--dry-run" }
$Python = (Get-Command python -ErrorAction Stop).Source
$ErrorActionPreference = "Continue"
& $Python @args0
exit $LASTEXITCODE
