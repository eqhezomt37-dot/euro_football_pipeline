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
$RuntimeDir = Join-Path $ProjectRoot 'data\runtime'
$LogDir = Join-Path $RuntimeDir 'logs'
$LogFile = Join-Path $LogDir 'cloud_delta_sync.log'
$LocalDelta = Join-Path $RuntimeDir 'cloud_delta_latest.sqlite3.gz'
$LocalFixturesDelta = Join-Path $RuntimeDir 'cloud_fixtures_latest.sqlite3.gz'
$LocalFeedArchive = Join-Path $RuntimeDir 'cloud_studio_feed_latest.tar.gz'
$RemoteDelta = '/tmp/euro_football_cloud_delta.sqlite3.gz'
$RemoteFixturesDelta = '/tmp/euro_football_fixtures_delta.sqlite3.gz'
$RemoteFeedArchive = '/tmp/euro_football_studio_feed_delta.tar.gz'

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

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    throw '未找到 python，请先安装 Python 3.10+ 并加入 PATH。'
}

function Write-Log {
    param([string]$Message)
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Output $line
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

function Send-SyncAlertEmail {
    param([string]$TaskLabel, [string]$ErrorText)
    try {
        $tail = if (Test-Path -LiteralPath $LogFile) {
            (Get-Content -LiteralPath $LogFile -Tail 15 -Encoding UTF8) -join "`n"
        } else { '' }
        $subject = "[本地同步告警] $TaskLabel 失败"
        $body = "任务：$TaskLabel`n主机：$env:COMPUTERNAME`n时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`n错误：$ErrorText`n`n最近日志：`n$tail"
        $env:SYNC_ALERT_SUBJECT = $subject
        $env:SYNC_ALERT_BODY = $body
        $pyCode = "import os, sys; sys.path.insert(0, 'code'); from app.cloud_scheduler import load_env, send_alert_email; load_env(); ok = send_alert_email(os.environ['SYNC_ALERT_SUBJECT'], os.environ['SYNC_ALERT_BODY']); print('SENT' if ok else 'SKIPPED')"
        $res = & $Python.Source -B -c $pyCode 2>&1
        Write-Log "  [ALERT] 告警邮件结果：$($res -join ' ')"
    } catch {
        Write-Log "  [ALERT] 发送告警邮件异常：$($_.Exception.Message)"
    } finally {
        Remove-Item Env:SYNC_ALERT_SUBJECT -ErrorAction SilentlyContinue
        Remove-Item Env:SYNC_ALERT_BODY -ErrorAction SilentlyContinue
    }
}

function Invoke-WithRetry {
    param(
        [string]$Label,
        [scriptblock]$Action,
        [int[]]$BackoffSec = @(15, 30, 60)
    )
    $maxAttempts = $BackoffSec.Count + 1
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        $out = & $Action 2>&1
        if ($LASTEXITCODE -eq 0) {
            return ,$out
        }
        $msg = ($out | ForEach-Object { [string]$_ }) -join ' '
        Write-Log "  [RETRY $attempt/$maxAttempts] $Label 失败：$msg"
        if ($attempt -lt $maxAttempts) {
            $wait = $BackoffSec[$attempt - 1]
            Write-Log "  等待 ${wait}s 后重试..."
            Start-Sleep -Seconds $wait
        } else {
            throw "$Label 连续 $maxAttempts 次失败：$msg"
        }
    }
}

Set-Location -LiteralPath $ProjectRoot
$Env:PYTHONDONTWRITEBYTECODE = '1'
$Lock = $null

try {
    $Lock = [IO.File]::Open((Join-Path $LogDir 'cloud_delta_sync.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    if (-not (Test-Path -LiteralPath $SshKey)) {
        throw "未找到 ECS SSH 私钥：$SshKey"
    }

    Write-Log "开始拉取云端近 $Days 天实盘增量（ECS=$EcsHost，DryRun=$DryRun）..."

    # 开机/休眠唤醒首秒网络或虚拟网卡可能尚未就绪，先做轻量探测并缓冲。
    $SshOpts = @('-i', $SshKey, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15')
    $Target = "root@$EcsHost"
    $null = Invoke-WithRetry -Label 'ECS SSH 连通探测' -BackoffSec @($StartupDelaySec, 30, 60) -Action {
        & ssh @SshOpts $Target "echo ok"
    }

    # 1. 云端以 football 用户只读导出 6 张实盘表增量压缩包（兼容 ECS 现役脚本）。
    $remoteCmd = "cd /opt/euro_football_pipeline && sudo -u football env PYTHONDONTWRITEBYTECODE=1 /opt/euro_football_pipeline/venv/bin/python3 -B code/app/sync_cloud_delta.py export --days $Days --out $RemoteDelta"
    $exportOut = Invoke-WithRetry -Label 'ECS 导出 6 张实盘增量' -Action {
        & ssh @SshOpts $Target $remoteCmd
    }
    foreach ($l in $exportOut) { Write-Log "  [ECS] $l" }

    $null = Invoke-WithRetry -Label 'SCP 下载实盘增量包' -Action {
        & scp @SshOpts "${Target}:$RemoteDelta" $LocalDelta
    }
    & ssh @SshOpts $Target "rm -f $RemoteDelta" 2>&1 | Out-Null

    $mergeArgs = @('-B', 'code/app/sync_cloud_delta.py', 'merge', '--in', $LocalDelta)
    if ($DryRun) { $mergeArgs += '--dry-run' }
    $mergeOut = & $Python.Source @mergeArgs 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "本地合并 6 张实盘增量失败：$($mergeOut -join ' ')"
    }
    foreach ($l in $mergeOut) { Write-Log "  [LOCAL] $l" }

    # 2. 只读导出 ECS 近 N 天 fixtures 完赛增量并幂等合入本地主库（向下兼容 ECS 现役代码）。
    $fixPy = @'
import gzip, shutil, sqlite3, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

days = int(sys.argv[1])
out_path = Path(sys.argv[2])
since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
src = sqlite3.connect('file:/opt/euro_football_pipeline/data/europe_football.sqlite3?mode=ro', uri=True)
src.execute('PRAGMA query_only=ON')
schema = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone()[0]
cols = [r[1] for r in src.execute('PRAGMA table_info(fixtures)')]
rows = src.execute('SELECT * FROM fixtures WHERE kickoff_utc >= ?', (since,)).fetchall()
tmp_dir = Path(tempfile.mkdtemp())
try:
    tmp_db = tmp_dir / 'f.sqlite3'
    dst = sqlite3.connect(tmp_db)
    dst.execute(schema)
    if rows:
        dst.executemany(f"INSERT INTO fixtures VALUES ({','.join('?' for _ in cols)})", rows)
    dst.commit()
    dst.close()
    with tmp_db.open('rb') as fin, gzip.open(out_path, 'wb') as fout:
        shutil.copyfileobj(fin, fout)
finally:
    src.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
print(f'fixtures_exported={len(rows)}')
'@
    $fixOut = Invoke-WithRetry -Label 'ECS 导出近 N 天 fixtures' -Action {
        $fixPy | & ssh @SshOpts $Target "sudo -u football /opt/euro_football_pipeline/venv/bin/python3 -B - $Days $RemoteFixturesDelta"
    }
    foreach ($l in $fixOut) { Write-Log "  [ECS-FIXTURES] $l" }

    $null = Invoke-WithRetry -Label 'SCP 下载 fixtures 增量包' -Action {
        & scp @SshOpts "${Target}:$RemoteFixturesDelta" $LocalFixturesDelta
    }
    & ssh @SshOpts $Target "rm -f $RemoteFixturesDelta" 2>&1 | Out-Null

    $fixMergeArgs = @('-B', 'code/app/sync_cloud_delta.py', 'merge', '--in', $LocalFixturesDelta)
    if ($DryRun) { $fixMergeArgs += '--dry-run' }
    $fixMergeOut = & $Python.Source @fixMergeArgs 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "本地合并 fixtures 增量失败：$($fixMergeOut -join ' ')"
    }
    foreach ($l in $fixMergeOut) { Write-Log "  [LOCAL-FIXTURES] $l" }

    # 3. 同步近 N 天 studio_feed 临场/早盘快照与 latest_picks.json，保证本机随时可复盘魔搭看板。
    $feedCmd = "cd /opt/euro_football_pipeline/output/studio_feed && find . -maxdepth 2 -type f \( -name 'latest_picks.json' -o -mtime -$Days -name '*.csv' \) -print0 | tar --null -T - -czf $RemoteFeedArchive"
    $null = Invoke-WithRetry -Label 'ECS 打包近 N 天 studio_feed 快照' -Action {
        & ssh @SshOpts $Target $feedCmd
    }
    $null = Invoke-WithRetry -Label 'SCP 下载 studio_feed 快照包' -Action {
        & scp @SshOpts "${Target}:$RemoteFeedArchive" $LocalFeedArchive
    }
    & ssh @SshOpts $Target "rm -f $RemoteFeedArchive" 2>&1 | Out-Null
    if (-not $DryRun) {
        $feedDir = Join-Path $ProjectRoot 'output\studio_feed'
        New-Item -ItemType Directory -Force -Path $feedDir | Out-Null
        $tarOut = & tar -xzf $LocalFeedArchive -C $feedDir 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "解压 studio_feed 快照失败：$($tarOut -join ' ')"
        }
        Write-Log '  [LOCAL-FEED] 已更新 output/studio_feed 临场快照与 latest_picks.json。'
    } else {
        Write-Log '  [LOCAL-FEED] DryRun 模式跳过解压。'
    }

    Write-Log '云端实盘、赛程与临场快照增量同步全部完成。'
} catch {
    $errMsg = $_.Exception.Message
    Write-Log "ERROR: $errMsg"
    Send-SyncAlertEmail -TaskLabel $TaskName -ErrorText $errMsg
    exit 1
} finally {
    if ($Lock) { $Lock.Dispose() }
}
