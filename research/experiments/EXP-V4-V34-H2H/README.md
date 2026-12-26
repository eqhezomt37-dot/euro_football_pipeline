# EXP-V4-V34-H2H：V3.4 优势逆向解剖与 V4 公平竞争力评价（0-fit）

本目录保存独立研究专项 `V34-H2H-ADVANTAGE-DECOMPOSITION` 的全套零重训可复现脚本，完整终审报告见 [20261226_v34_h2h_advantage_decomposition.md](../../../docs/nextgen/evidence/research/20261226_v34_h2h_advantage_decomposition.md)。

## 脚本清单

- `s0_build_unified_cache.py`：H00.1 输入资产 SHA-256 盘点、V3.4 Early / Live J1 全候选 6 视角 × 6 族 OOF 重建与现役选单逐键零差验证（714 / 1,382 单），生成 `artifacts/m3_v34_h2h/cache/` 统一缓存。
- `s1_p0_core_h2h.py`：H01.2 多视角分解、H03 质量—数量—风险前沿与切片、H04 严格因果 H2H 五类拆解及 6 项硬锚点校验（输出至 `artifacts/m3_v34_h2h/p0/`）。
- `s2_p1_mechanisms.py`：H05 跨市场可靠性与牌盘集中度、H06 水位分桶与 `g0.76` 逐波因果雪崩分解、H07 30 窗因果温度缩放四臂适配、H08 双模型分歧互补、H12 逐季稳定性与 `q0..q40` 高原检验（输出至 `artifacts/m3_v34_h2h/p1/`）。
- `s4_gap_closure_and_verify.py`：H02.2 公平同尺度因果 2×2 因子交叉与 7 日块 Bootstrap CI、H04 C 类五关精确拦截拆解、H05 高 EV 跨市场极差与 H11 五维完整计分卡终表。
- `s3_plot_charts.py`：基于真实机器产物生成 D3 全部 10 张 300 DPI 中文科研图表（输出至 `artifacts/m3_v34_h2h/charts/01..10_*.png`）。

## 运行约定

- 零新增模型拟合（0 fits），零触碰 `2026-27` 暴露季，零 `sys.path.insert`，全 ID 列显式 `np.int64`，全脚本固定单线程环境变量与 Windows `BelowNormal` 优先级。
- 运行命令（在独立 worktree 根目录执行）：

```powershell
$env:PYTHONPATH='D:\euro_football_pipeline_v34_h2h;D:\euro_football_pipeline_v34_h2h\code'
python -B -u research/experiments/EXP-V4-V34-H2H/s0_build_unified_cache.py
python -B -u research/experiments/EXP-V4-V34-H2H/s1_p0_core_h2h.py
python -B -u research/experiments/EXP-V4-V34-H2H/s2_p1_mechanisms.py
python -B -u research/experiments/EXP-V4-V34-H2H/s4_gap_closure_and_verify.py
python -B -u research/experiments/EXP-V4-V34-H2H/s3_plot_charts.py
```
