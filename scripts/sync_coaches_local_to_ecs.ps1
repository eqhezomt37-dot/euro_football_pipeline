# 本机低频核对五大联赛换帅，再将变动俱乐部的完整任期增量推回深圳 ECS。
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun,
    [string]$EcsHost = '39.108.73.127',
    [string]$SshKey = "$env:USERPROFILE\.ssh\aliyun_ecs_ed25519"
)

$ErrorActionPreference = 'Stop'
$TaskName = 'EuroFootballSyncCoachesTwiceWeekly'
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
    $TaskArgs = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`" -EcsHost `"$EcsHost`" -SshKey `"$SshKey`""
    $Action = New-ScheduledTaskAction -Execute $PsExe -Argument $TaskArgs -WorkingDirectory $ProjectRoot
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Tuesday,Friday -At '09:00'
    # 周二、周五 09:00 错过时由 Windows 补跑；同一任务仍在运行时不再启动一个实例。
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
        -Description '每周二、周五核对五大联赛换帅并同步新增任期至深圳 ECS' -Force | Out-Null
    Write-Output "已注册计划任务：$TaskName，每周二、周五 09:00（错过自动补跑）"
    exit 0
}

Set-Location -LiteralPath $ProjectRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$args0 = @("-B", "scripts/sync_ecs.py", "push-coaches", "--ecs-host", $EcsHost, "--ssh-key", $SshKey)
if ($DryRun) { $args0 += "--dry-run" }
$Python = (Get-Command python -ErrorAction Stop).Source
$ErrorActionPreference = "Continue"
& $Python @args0
exit $LASTEXITCODE
