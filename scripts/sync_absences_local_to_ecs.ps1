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
$RuntimeDir = Join-Path $ProjectRoot 'data\runtime'
$LogDir = Join-Path $RuntimeDir 'logs'
$LogFile = Join-Path $LogDir 'absences_delta_sync.log'
$LocalDelta = Join-Path $RuntimeDir 'absences_delta_latest.json'
$PendingDelta = Join-Path $RuntimeDir 'absences_delta_pending.json'
$RemoteDelta = '/tmp/euro_football_absences_delta.json'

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

function Write-Log {
    param([string]$Message)
    $Line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $Line
    Add-Content -LiteralPath $LogFile -Value $Line -Encoding UTF8
}

function Invoke-Logged {
    param([string]$Program, [string[]]$Arguments)
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments 2>&1 | ForEach-Object { Write-Log ([string]$_) }
    return $LASTEXITCODE
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location -LiteralPath $ProjectRoot
$Env:PYTHONDONTWRITEBYTECODE = '1'
$Lock = $null

try {
    $Lock = [IO.File]::Open((Join-Path $LogDir 'absences_delta_sync.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    $ScanCode = 0
    if ($DryRun -or -not (Test-Path -LiteralPath $PendingDelta)) {
        $Python = (Get-Command python -ErrorAction Stop).Source
        if (Test-Path -LiteralPath $LocalDelta) { Remove-Item -LiteralPath $LocalDelta }
        $ScanArgs = @('-B', '-u', 'code/ingest/sync_absences_tm.py', '--leagues', $Leagues, '--export-json', $LocalDelta)
        if ($DryRun) { $ScanArgs += '--export-only' }
        $ScanCode = Invoke-Logged $Python $ScanArgs
        if (-not (Test-Path -LiteralPath $LocalDelta)) { throw '本地伤停同步未生成导出 JSON。' }
        $Delta = Get-Content -LiteralPath $LocalDelta -Encoding UTF8 -Raw | ConvertFrom-Json
        if ($DryRun -or @($Delta.runs).Count -eq 0) {
            Write-Log "无需推送 ECS（DryRun=$DryRun，扫描退出码=$ScanCode，批次数=$(@($Delta.runs).Count)）。"
            exit $ScanCode
        }
        # 即使中途遇 WAF 停止，已成功落库的批次仍同步至 ECS；推送失败时保留供下次重试。
        Copy-Item -LiteralPath $LocalDelta -Destination $PendingDelta
    } else {
        Write-Log '重试上次尚未确认的伤停快照增量。'
    }

    if (-not (Test-Path -LiteralPath $SshKey)) { throw "未找到 ECS SSH 私钥：$SshKey" }
    $Ssh = (Get-Command ssh -ErrorAction Stop).Source
    $Scp = (Get-Command scp -ErrorAction Stop).Source
    $SshOptions = @('-i', $SshKey, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15')
    $Target = "root@$EcsHost"
    $Stage = "/tmp/euro_football_absences_delta_$([Guid]::NewGuid().ToString('N')).json"
    if ((Invoke-Logged $Scp ($SshOptions + @($PendingDelta, "${Target}:$Stage"))) -ne 0) {
        $null = Invoke-Logged $Ssh ($SshOptions + @($Target, "rm -f -- $Stage"))
        throw 'SCP 上传伤停快照失败。'
    }
    $RemoteCmd = "trap 'rm -f -- $RemoteDelta $Stage' EXIT; chmod 0644 $Stage && mv -T -- $Stage $RemoteDelta && cd /opt/euro_football_pipeline && sudo -u football env PYTHONDONTWRITEBYTECODE=1 /opt/euro_football_pipeline/venv/bin/python3 -B code/ingest/sync_absences_tm.py --import-json $RemoteDelta"
    if ((Invoke-Logged $Ssh ($SshOptions + @($Target, $RemoteCmd))) -ne 0) {
        throw 'ECS 导入伤停快照失败。'
    }
    Remove-Item -LiteralPath $PendingDelta
    Write-Log 'ECS 伤停快照同步完成。'
    exit $ScanCode
} catch {
    Write-Log "ERROR: $($_.Exception.Message)"
    exit 1
} finally {
    if ($Lock) { $Lock.Dispose() }
}
