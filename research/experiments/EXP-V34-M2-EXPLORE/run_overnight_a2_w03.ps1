$ErrorActionPreference = "Stop"
Set-Location "D:\euro_football_pipeline"

$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$log = "research\experiments\EXP-V34-M2-EXPLORE\overnight_a2_w03.log"

function Log-Line([string]$msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

Log-Line "=== [1/4] 启动 A2_w03 标准月度 36 窗 L3 (seed=42, workers=6, inner-threads=1) ==="
python -B -u research/experiments/EXP-V34-M2-EXPLORE/run_m2_explore.py --mode run --level L3 --arms A2_w03 --workers 6 --inner-threads 1 --seed 42 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) {
    Log-Line "[错误] seed=42 训练异常退出，exit=$LASTEXITCODE"
    exit $LASTEXITCODE
}

Log-Line "=== [2/4] 生成 A2_w03 单 seed L3 终审报告 ==="
python -B -u research/experiments/EXP-V34-M2-EXPLORE/eval_l3_w03_report.py 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) {
    Log-Line "[错误] 单 seed 报告生成异常，exit=$LASTEXITCODE"
    exit $LASTEXITCODE
}

Log-Line "=== [3/4] 自动判定是否达标继续追跑第二颗 seed=2024 ==="
$summaryPath = "research\experiments\EXP-V34-M2-EXPLORE\summary_l3_w03.json"
$s = Get-Content -Path $summaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
$passSeasons = [int]$s.'A2_w03_s42_vs_J1_s008_seed42_early_stop_pass'
$uBase = [double]$s.J1_s008_seed42_prod_dev.unbeaten_rate
$uCand = [double]$s.A2_w03_s42_prod_dev.unbeaten_rate
$unitBase = [double]$s.J1_s008_seed42_prod_dev.pure_unit
$unitCand = [double]$s.A2_w03_s42_prod_dev.pure_unit

Log-Line ("单 seed 摘要: 早停通过={0}/3 季 | 不败率 {1:N2}% vs 基准 {2:N2}% | 纯 unit {3:+0.0;-0.0} vs 基准 {4:+0.0;-0.0}" -f $passSeasons, $uCand, $uBase, $unitCand, $unitBase)

if ($passSeasons -ge 2 -and ($uCand -ge ($uBase - 0.15) -or $unitCand -ge $unitBase)) {
    Log-Line "=== [4/4] 单 seed 达标！自动续跑第二颗 seed=2024（预计 ~25 分钟）==="
    python -B -u research/experiments/EXP-V34-M2-EXPLORE/run_m2_explore.py --mode run --level L3 --arms A2_w03 --workers 6 --inner-threads 1 --seed 2024 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        Log-Line "[错误] seed=2024 训练异常退出，exit=$LASTEXITCODE"
        exit $LASTEXITCODE
    }
    Log-Line "=== 重新生成双 seed (42+2024) 终审报告 ==="
    python -B -u research/experiments/EXP-V34-M2-EXPLORE/eval_l3_w03_report.py 2>&1 | Tee-Object -FilePath $log -Append
    Log-Line "=== 全部完成！请查看 research\experiments\EXP-V34-M2-EXPLORE\report_l3_w03.md ==="
} else {
    Log-Line "=== 单 seed 未达晋级门控，自动止损不再跑 seed=2024。请查看 research\experiments\EXP-V34-M2-EXPLORE\report_l3_w03.md ==="
}
