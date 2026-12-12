# 本机自动刷新启动器，兼容 PowerShell 5.1 与 7。
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $ProjectRoot

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    throw "未找到 python，请先安装 Python 3.10+ 并加入 PATH。"
}

$Env:OMP_NUM_THREADS = "1"
$Env:OPENBLAS_NUM_THREADS = "1"
$Env:MKL_NUM_THREADS = "1"
$Env:NUMEXPR_NUM_THREADS = "1"
$Mode = if ($DryRun) { "--dry-run" } else { "--daemon" }
& $Python.Source -B "code/app/local_auto_refresh.py" $Mode
exit $LASTEXITCODE
