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
$RuntimeDir = Join-Path $ProjectRoot 'data\runtime'
$LogDir = Join-Path $RuntimeDir 'logs'
$LogFile = Join-Path $LogDir 'coach_delta_sync.log'
$LocalDelta = Join-Path $RuntimeDir 'coach_delta_latest.json'
$PendingDelta = Join-Path $RuntimeDir 'coach_delta_pending.json'
$RemoteDelta = '/tmp/euro_football_coach_delta.json'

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

function Write-Log {
    param([string]$Message)
    $Line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $Line
    Add-Content -LiteralPath $LogFile -Value $Line -Encoding UTF8
}

function Invoke-Logged {
    param([string]$Program, [string[]]$Arguments)
    # Windows PowerShell 5.1 会把原生命令的 stderr 包成错误记录，成败用退出码判断。
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments 2>&1 | ForEach-Object { Write-Log ([string]$_) }
    return $LASTEXITCODE
}

function Invoke-LoggedWithRetry {
    param(
        [string]$Label,
        [string]$Program,
        [string[]]$Arguments,
        [int[]]$BackoffSec = @(15, 30, 60)
    )
    $maxAttempts = $BackoffSec.Count + 1
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        $code = Invoke-Logged $Program $Arguments
        if ($code -eq 0) { return 0 }
        Write-Log "  [RETRY $attempt/$maxAttempts] $Label 失败（退出码=$code）"
        if ($attempt -lt $maxAttempts) {
            Start-Sleep -Seconds $BackoffSec[$attempt - 1]
        }
    }
    return 1
}

function Send-SyncAlertEmail {
    param([string]$TaskLabel, [string]$ErrorText)
    try {
        $py = Get-Command python -ErrorAction SilentlyContinue
        if (-not $py) { return }
        $tail = if (Test-Path -LiteralPath $LogFile) {
            (Get-Content -LiteralPath $LogFile -Tail 15 -Encoding UTF8) -join "`n"
        } else { '' }
        $env:SYNC_ALERT_SUBJECT = "[本地同步告警] $TaskLabel 失败"
        $env:SYNC_ALERT_BODY = "任务：$TaskLabel`n主机：$env:COMPUTERNAME`n时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`n错误：$ErrorText`n`n最近日志：`n$tail"
        $pyCode = "import os, sys; sys.path.insert(0, 'code'); from app.cloud_scheduler import load_env, send_alert_email; load_env(); ok = send_alert_email(os.environ['SYNC_ALERT_SUBJECT'], os.environ['SYNC_ALERT_BODY']); print('SENT' if ok else 'SKIPPED')"
        $res = & $py.Source -B -c $pyCode 2>&1
        Write-Log "  [ALERT] 告警邮件结果：$($res -join ' ')"
    } catch {
        Write-Log "  [ALERT] 发送告警邮件异常：$($_.Exception.Message)"
    } finally {
        Remove-Item Env:SYNC_ALERT_SUBJECT -ErrorAction SilentlyContinue
        Remove-Item Env:SYNC_ALERT_BODY -ErrorAction SilentlyContinue
    }
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location -LiteralPath $ProjectRoot
$Env:PYTHONDONTWRITEBYTECODE = '1'
$Lock = $null

try {
    # 串行处理计划任务和手动执行，避免覆盖增量文件。
    $Lock = [IO.File]::Open((Join-Path $LogDir 'coach_delta_sync.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    $ScanCode = 0
    if ($DryRun -or -not (Test-Path -LiteralPath $PendingDelta)) {
        $Python = (Get-Command python -ErrorAction Stop).Source
        if (Test-Path -LiteralPath $LocalDelta) { Remove-Item -LiteralPath $LocalDelta }
        $ScanArgs = @('-B', 'code/ingest/sync_coaches_tm.py', '--sync-league-changes', '--changed-out', $LocalDelta)
        if ($DryRun) { $ScanArgs += '--dry-run' }
        $ScanCode = Invoke-Logged $Python $ScanArgs
        if (-not (Test-Path -LiteralPath $LocalDelta)) { throw '本地换帅扫描未生成增量 JSON。' }
        $Delta = Get-Content -LiteralPath $LocalDelta -Encoding UTF8 -Raw | ConvertFrom-Json
        if ($DryRun -or @($Delta.clubs.PSObject.Properties).Count -eq 0) {
            Write-Log "无需推送 ECS（DryRun=$DryRun，扫描退出码=$ScanCode）。"
            exit $ScanCode
        }
        # 即使扫描中途安全停止，已落库的俱乐部仍需推送。推送失败时保留增量供下次重试。
        Copy-Item -LiteralPath $LocalDelta -Destination $PendingDelta
    } else {
        Write-Log '重试上次尚未确认的换帅增量。'
    }

    if (-not (Test-Path -LiteralPath $SshKey)) { throw "未找到 ECS SSH 私钥：$SshKey" }
    $Ssh = (Get-Command ssh -ErrorAction Stop).Source
    $Scp = (Get-Command scp -ErrorAction Stop).Source
    $SshOptions = @('-i', $SshKey, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15')
    $Target = "root@$EcsHost"
    # 先上传到唯一暂存名，原子移到约定路径后再以 football 用户导入并清理。
    $Stage = "/tmp/euro_football_coach_delta_$([Guid]::NewGuid().ToString('N')).json"
    if ((Invoke-LoggedWithRetry -Label 'SCP 上传换帅增量' -Program $Scp -Arguments ($SshOptions + @($PendingDelta, "${Target}:$Stage"))) -ne 0) {
        $null = Invoke-Logged $Ssh ($SshOptions + @($Target, "rm -f -- $Stage"))
        throw 'SCP 上传换帅增量失败。'
    }
    $RemoteCmd = "trap 'rm -f -- $RemoteDelta $Stage' EXIT; chmod 0644 $Stage && mv -T -- $Stage $RemoteDelta && cd /opt/euro_football_pipeline && sudo -u football env PYTHONDONTWRITEBYTECODE=1 /opt/euro_football_pipeline/venv/bin/python3 -B code/ingest/sync_coaches_tm.py --import-json $RemoteDelta"
    if ((Invoke-LoggedWithRetry -Label 'ECS 导入换帅增量' -Program $Ssh -Arguments ($SshOptions + @($Target, $RemoteCmd))) -ne 0) {
        throw 'ECS 导入换帅增量失败。'
    }
    Remove-Item -LiteralPath $PendingDelta
    Write-Log 'ECS 换帅增量同步完成。'
    exit $ScanCode
} catch {
    $errMsg = $_.Exception.Message
    Write-Log "ERROR: $errMsg"
    Send-SyncAlertEmail -TaskLabel $TaskName -ErrorText $errMsg
    exit 1
} finally {
    if ($Lock) { $Lock.Dispose() }
}
