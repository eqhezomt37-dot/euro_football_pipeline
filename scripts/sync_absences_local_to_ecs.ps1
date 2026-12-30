# 本机低频抓取五大联赛 Transfermarkt 伤停快照，再将成功批次事务推送至深圳 ECS。
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun,
    [string]$Leagues = '英超,西甲,德甲,意甲,法甲',
    [string]$EcsHost = '39.108.73.127',
    [string]$SshKey = "$env:USERPROFILE\.ssh\aliyun_ecs_ed25519"
)

$ErrorActionPreference = 'Stop'
$TaskName = 'EuroFootballSyncAbsencesTwiceWeekly'
$ProjectRoot = Split-Path -Parent $PSScriptRoot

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
    $TaskArgs = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Leagues `"$Leagues`" -EcsHost `"$EcsHost`" -SshKey `"$SshKey`""
    $Action = New-ScheduledTaskAction -Execute $PsExe -Argument $TaskArgs -WorkingDirectory $ProjectRoot
    # 周二、周五 09:15 与换帅扫描（09:00）错峰 15 分钟，错过开机自动补跑。
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Tuesday,Friday -At '09:15'
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
        -Description '每周二、周五抓取五大联赛 TM 伤停快照并事务推送至深圳 ECS' -Force | Out-Null
    Write-Output "已注册计划任务：$TaskName，每周二、周五 09:15（错过自动补跑）"
    exit 0
}

Set-Location -LiteralPath $ProjectRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$args0 = @("-B", "scripts/sync_ecs.py", "push-absences", "--ecs-host", $EcsHost, "--ssh-key", $SshKey)
$args0 += @("--leagues", $Leagues)
if ($DryRun) { $args0 += "--dry-run" }
$Python = (Get-Command python -ErrorAction Stop).Source
$ErrorActionPreference = "Continue"
& $Python @args0
exit $LASTEXITCODE
