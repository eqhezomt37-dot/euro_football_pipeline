param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun,
    [string]$Time = '12:30',
    [switch]$WithMonitor,
    [string]$MonitorDay = 'Monday',
    [string]$MonitorTime = '10:00'
)

$ErrorActionPreference = 'Stop'
$TaskName = 'EuroFootballPredictDaily'
$MonitorTaskName = 'EuroFootballMonitorV2Weekly'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Python = (Get-Command python).Source
$UpdateArguments = '-B code/app/run_pipeline.py'
$Arguments = '-B -m model.pipelines.predict_daily --record'
$MonitorArguments = '-B -m model.pipelines.monitor_v2'

if ($Status) {
    Get-ScheduledTask -TaskName $TaskName, $MonitorTaskName -ErrorAction SilentlyContinue | Format-List TaskName, State, TaskPath
    exit 0
}
if ($Uninstall) {
    if ($DryRun) {
        Write-Output "Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"
        Write-Output "Unregister-ScheduledTask -TaskName '$MonitorTaskName' -Confirm:`$false"
        exit 0
    }
    Unregister-ScheduledTask -TaskName $TaskName, $MonitorTaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "已卸载计划任务：$TaskName、$MonitorTaskName"
    exit 0
}
if (-not $Install) { throw '请指定 -Install、-Uninstall 或 -Status。' }

$Trigger = New-ScheduledTaskTrigger -Daily -At ([DateTime]::ParseExact($Time, 'HH:mm', $null))
$UpdateAction = New-ScheduledTaskAction -Execute $Python -Argument $UpdateArguments -WorkingDirectory $ProjectRoot
$Action = New-ScheduledTaskAction -Execute $Python -Argument $Arguments -WorkingDirectory $ProjectRoot
if ($DryRun) {
    Write-Output "Register-ScheduledTask -TaskName '$TaskName' -Daily -At '$Time'"
    Write-Output "工作目录：$ProjectRoot"
    Write-Output "更新与 V2 结算：`"$Python`" $UpdateArguments"
    Write-Output "每日预测：`"$Python`" $Arguments"
    if ($WithMonitor) {
        Write-Output "Register-ScheduledTask -TaskName '$MonitorTaskName' -Weekly -DaysOfWeek '$MonitorDay' -At '$MonitorTime'"
        Write-Output "命令：`"$Python`" $MonitorArguments"
    }
    exit 0
}
Register-ScheduledTask -TaskName $TaskName -Action @($UpdateAction, $Action) -Trigger $Trigger -Description '每日更新赛果、自动结算 V2 决策并执行赛前预测' -Force | Out-Null
Write-Output "已注册每日 $Time 执行任务：$TaskName（数据更新与 --settle-v2 后运行预测）"
if ($WithMonitor) {
    $MonitorTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $MonitorDay -At ([DateTime]::ParseExact($MonitorTime, 'HH:mm', $null))
    $MonitorAction = New-ScheduledTaskAction -Execute $Python -Argument $MonitorArguments -WorkingDirectory $ProjectRoot
    Register-ScheduledTask -TaskName $MonitorTaskName -Action $MonitorAction -Trigger $MonitorTrigger -Description '每周汇总 V2 日常预测与影子对照监控' -Force | Out-Null
    Write-Output "已注册每周 $MonitorDay $MonitorTime 执行任务：$MonitorTaskName"
}
