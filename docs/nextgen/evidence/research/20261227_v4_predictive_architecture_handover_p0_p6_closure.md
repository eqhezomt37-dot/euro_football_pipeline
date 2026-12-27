# V4-PREDICTIVE-ARCHITECTURE 接手独立验收、科学结论纠偏、零重训深度诊断与 P6 预算审查（P0–P6 收口报告）

> **角色与隔离边界**：独立预测科学研究（Agent B），工作于隔离研究工作树 `D:\euro_football_pipeline_v34_h2h`（分支 `research/v34-h2h-advantage-decomposition`）。主仓库 `D:\euro_football_pipeline`（`refactor/v4-clean-architecture @ a29be80`）全程只读未改动；现役 `main`、`active.json`、Champion Base、ECS、生产 ModelScope 与 `2026-27` 暴露季零接触、零参与。
> **本轮拟合计数与放行态**：本轮全程执行 **`0` 次新增模型训练**（`training_fits = 0`）。Live 后续新训练（含 `D_noclip` / `A_antisym_raw` 微消融）、Early 42 fits、31 窗完整验证、Shadow 与 Champion 晋级全部维持 **`HOLD`**，待 Owner 审阅拍板与 Agent A 修复门禁闭环后再议。

---

## 一、P0 独立接手验收与物理资产盘点

独立复核脚本 [p0_p4_handover_and_input_audit.py](../../../research/experiments/EXP-V4-PRED-ARCH/p0_p4_handover_and_input_audit.py) 与机器回执 [p0_handover_audit.json](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/p0_handover_audit.json) 逐项核验了前任 Agent B 交付的 36 fits 账本、60 份 OOF 与全套数学校验：

| 验收项 | 独立复核实测结果 | 判定 |
| --- | --- | --- |
| 拟合账本与 OOF 完备性 | `live_fit_ledger.json` 合计 `36 / 36` 新 fits；`60 / 60` 份 OOF `.parquet`（6 窗 × 10 臂）全部存在，实际文件 SHA-256 与 receipt、ledger 100% 逐字节一致 | **PASS** |
| 共同键、大整数与 `2026-27` 隔离 | 10 臂均精确为 `37,376` 行 / `1,045` 场，键集合完全一致且无重复；`match_id` 为 `int64`（范围 `1,860,289 .. 4,294,921,339`，实证含 `> 2^31` 大整数）；`2026-27` 暴露季 `0` 行 | **PASS** |
| 合法五态、EV 与 Live `A` 零误差复用 | 全 10 臂 `max_illegal_mass == 0.0`、`max_sum_err <= 2.22e-16`、`prob_unb` 与 `ev_unit` 精确一致；Live `A` 与 `big5_live_B04_B_5state_init_score.parquet` `seed_42` 6 窗全局最大绝对差 **`0.0`** | **PASS** |
| 签名可复核性 | 数据 SHA 与特征列 SHA `60 / 60` 一致；代码签名 `50 / 60` 一致，10 处差异全部位于首窗 `2023-24_2023-09`（首窗 OOF 落盘后前任修复 `p3_models_and_runner.py` UTF-8 BOM 所致，首窗 OOF 字节哈希仍 100% 匹配） | **PASS（带说明）** |
| `L` 收敛与真实数据解析梯度 | 6/6 窗 `L-BFGS-B` 收敛（`nit = 304..510`，`grad_inf_norm = 2.08e-6..1.31e-5`，285 参数）；200 行真实样本有限差分独立核验最大梯度误差 **`2.35e-10`**（`< 1e-6`） | **PASS** |
| `D / DC` 翻转不变量与单测 | 6/6 窗 `max_anti_sum == 0.0`、`max_sym_diff == 0.0`、`k0_nonnegative_lower_bound_rows == 0`；无缓存实跑 `tests_p3_invariants.py` **`8 passed`**。同时如实记录：树预测对立面概率镜像差最大 `0.0774–0.1436`（均值 `0.0072–0.0117`，`|EV pair sum|` 均值 `0.0247–0.0413`） | **PASS（带记录）** |
| 物理模型资产盘点（影响 P6 预算） | 本机 `D:\euro_football_pipeline\artifacts\m4_pred_arch\p3_runs` 含 `60` 份 `.parquet`（仅 OOF）与 `117` 份 `.json` 回执/扰动文件，**保存的模型权重 / Booster / 线性 `W_,b_` / 预处理器文件数为 `0`** | **关键事实** |

### 前任图表与评估代码发现的 3 处缺陷（本轮已全数修复）

- **缺陷 1（旧 Chart 10 全池求和重叠线）**：`p4_eval_and_p10_plots.py:474-478` 直接对全池 37,376 行累计 `d.water`，导致 10 条臂的累计实水完全相同（均为 **`-1,578.9615`**）并叠成一条线。已在新版 `charts_live_v2/10_cum_water_and_drawdown_fixed.png` 中改为严格基于选单路径（Bare Top-25% 与权威 `select_v4_online`）逐日累计。
- **缺陷 2（旧 Chart 12 残留过期文案）**：`p4_eval_and_p10_plots.py:485` 硬编码 `"候选观察：N 概率能力"`，与主文结论矛盾。已在新版 `charts_live_v2/12_capability_vs_complexity_and_roadmap.png` 中彻底清除并替换为实测能力—复杂度—路线图看板。
- **缺陷 3（扰动口径跨维度混比）**：`p4_eval_and_p10_plots.py:372-375` 将仅对 `card` 子集（`8,240 / 37,376 = 22.05%` 行）施加扰动的 `S_blend50` 全池 `prob_mad` 直接与全局 5-seed 参考 `A` 比较，且扰动仅覆盖 5/6 窗（缺首窗 `2023-24_2023-09`）。新版 `charts_live_v2/11_perturb_missing_robustness_v2.png` 已显式分栏标注受扰范围与 5/6 窗覆盖边界。

---

## 二、P1 科学结论分级纠偏（五类证据边界）

前任主报告 [20261227_v4_predictive_architecture_p3_live_screening_and_early_audit.md](20261227_v4_predictive_architecture_p3_live_screening_and_early_audit.md) 在 6 窗单种子筛选后对部分机制给出了过宽的“证伪”或“突破”表述。按**当前配方退役 / 机理证伪 / 条件支持 / 证据不足 / 待独立复验**五级标尺正式纠偏如下：

| 机制 / 臂 | 前任偏宽表述 | 纠偏后正式科学定位 | 核心依据 |
| --- | --- | --- | --- |
| **`N`（组合预处理）** | “淘汰单用 `N`” | **当前配方退役（非预处理机理证伪）** | `N` 同时捆绑 `clip(-5, 5)`、稳健缩放与缺失指示；P4 审计证实 `clip ±5` 在 Bare Top-25% 截断率高达 `27.48%`（且末两窗飙至 `38%–40%`），是当前截断阈值伤尾部，不能据此证伪一切特征标准化。 |
| **`D`（反对称+尺度）** | “有效修复尖端排序、角球最高，待剥离 `N`” | **条件支持 + 待独立复验** | 相对共同对照 `N`，`D` 在 Bare Top-25% 收益与尖端 IC 改善清晰，但因仍套在 `N` 的 `clip ±5` 之下，且 `live_form_chg_dir` 在 6 窗内出现对称角色漂移，须剥离 `clip ±5` 并静态锁定对称角色后独立检验（`D_noclip` 与 `A_antisym_raw`）。 |
| **`C`（折内因果 C1）** | “全池概率与 IC 退化，淘汰” | **当前配方退役（6 窗证据不足以证伪中心化机理）** | `C` 全池 5 态 LL（`0.91872` vs `A 0.91777`）与全池 IC 退化，但 Bare Top-25%（`65.27% / +0.1249w / MaxDD 5.65w`）与 Top-5% IC（`+0.0793`）均高于 `A`；退役当前 `N+C` 配方，但记录尾部相反信号，不宣称全面证伪中心化机理。 |
| **`DC`（`D×C` 交互）** | “清晰证伪 `D×C` 叠加” | **当前配方退役（仅限当前 `N` 框架下的负交互证据）** | 交互项 Bare Top-25% 每手实水 `-0.1528w`（95% CI `[-0.3050, +0.0103]`，Holm `p=0.588` 跨零），方向明确偏负，足够退役当前 `N+D+C` 叠加配方，但统计上属方向性负证据而非严格显著的普适机理证伪。 |
| **`S`（`S_replace` / `S_blend50`）** | “`S_blend50` 全面领跑、回撤腰斩” | **`S_replace` 当前配方退役；`S_blend50` 条件支持（待 31 窗与多种子验证）** | `S_replace` 5 态 LL 恶化至 `0.92043`、ECE `0.01839`；`S_blend50` 在 Bare Top-25%（`67.56% / +0.1600w / MaxDD 3.32w`）与 `card` IC（`0.0946`）表现强，但 6 窗配对实水差 `Holm p=0.690` 未过显著门槛，且包含“牌域分治 + 额外容量”混杂增量，须由 31 窗验证。 |
| **`L` / `A+L_eq` / `A80+L20`** | “实现严格统计显著的概率质量突破” | **条件支持（需扣除零参数先验收缩基线后重新审视）** | `A+L_eq` 确在 5 态 LL（`-0.00254`, Holm `p=0.008`）显著优于 `A`，但本轮零参数先验收缩对照 `0.70*A + 0.30*prior` 达 `0.91516`（与 `A+L_eq 0.91523` `p=0.774` 无统计差异）且尾部实水更高；`L` 的真实非先验增量主要在全池中段（正交斜率 `0.547`），但在 Top-25% 尖端衰减至 `0.064`（Pearson `0.006`）。 |

---

## 三、P3 Live 零重训固定组合、先验收缩对照与误差互补深诊（0 新 fits）

复现脚本 [p3_zero_retrain_combo_and_error_diag.py](../../../research/experiments/EXP-V4-PRED-ARCH/p3_zero_retrain_combo_and_error_diag.py) 与精简回执 [p3_live_zero_retrain_combo_summary.json](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/p3_live_zero_retrain_combo_summary.json)（104 KB；全量 634 波明细外移至本地非入库 `p3_online_policy_waves.json`，SHA `0c5d9a32abb92d09...`）在不做任何重训与权搜索前提下，完成 6 组预冻结组合、零参数先验收缩对照、误差互补分解与权威 `select_v4_online`（直接只读加载 `D:\euro_football_pipeline\products\policy.py`，SHA `c73016da36ffda7c...`）回放。

> **非连续六窗评估边界（强声明）**：以下 `select_v4_online` 仅在 6 个非连续代表窗内按 `kickoff_utc` 逐波因果积累成熟历史，不代表连续 31 窗 expanding 历史或自然单量，不得外推为上线放行依据；`V3.4_J1_ref` 为 `J1-proxy, not strict T-20`，仅作灰线参照。

### 3.1 六组预冻结组合、先验收缩对照组与外部参考全景对照（`37,376` 行）

| 组合 / 对照 | 5 态 LL ↓ | 5 态 RPS ↓ | 不败 ECE ↓ | 全池 IC ↑ | `goal / corner / card` IC | Bare Top-25%（`n=262`）不败 / Unit / 实水 / MaxDD / 连黑 | Gate76 Top-25%（`n=262`）不败 / 实水 / MaxDD | `select_v4_online`（`mature_only, g0.60, q25, Cap5`）单量 / 不败 / Unit / 实水 / MaxDD / 牌占比 |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`A`（单树基准）** | 0.91777 | 0.23605 | 0.01336 | 0.05664 | 0.0365 / 0.0694 / 0.0753 | 64.12% / +63.0u / +30.64w / 6.04w / 4 | 63.74% / +39.57w / 4.68w | 334 / 56.89% / +38.5u / +1.18w / 15.51w / 34.4% |
| **`A+L_eq`（50/50）** | **0.91523** | **0.23542** | **0.00596** | 0.05958 | **0.0403** / **0.0747** / 0.0726 | 62.98% / +54.5u / +18.74w / 6.91w / 4 | 57.63% / +5.95w / 9.12w | 333 / 57.66% / +37.5u / -3.82w / 16.99w / 36.6% |
| **`A80+L20`（80/20）** | 0.91631 | 0.23568 | 0.00946 | 0.05861 | 0.0384 / 0.0722 / 0.0760 | 62.98% / +53.5u / +20.93w / 6.47w / 5 | 62.21% / +30.43w / 5.68w | 333 / 57.66% / +36.5u / -1.18w / 17.87w / 34.2% |
| **`S_blend50`** | 0.91790 | 0.23589 | 0.01377 | 0.06138 | 0.0365 / 0.0694 / **0.0946** | **67.56%** / **+73.5u** / **+41.91w** / **3.32w** / 4 | 62.98% / +32.28w / **3.99w** | 323 / 59.75% / +47.0u / +12.13w / 10.16w / 48.3% |
| **`S_blend50_L20_all`** | 0.91625 | 0.23551 | 0.00899 | 0.06301 | 0.0384 / 0.0722 / 0.0940 | 65.65% / +65.0u / +32.60w / 4.05w / 4 | 63.36% / +33.42w / 4.30w | **328 / 60.06% / +52.5u / +14.51w / 8.62w / 46.0%** |
| **`Dom_A80L20_S50`** | 0.91681 | 0.23559 | 0.01085 | **0.06333** | 0.0384 / 0.0722 / **0.0946** | 66.79% / +68.0u / +36.99w / **3.32w** / **3** | **63.74%** / +34.99w / 6.50w | 324 / 59.57% / +44.0u / +9.67w / 15.21w / 59.3% |
| *`prior_alpha=0.15`（0 参对照）* | 0.91626 | 0.23566 | 0.00919 | 0.05779 | — | 62.60% / +52.0u / +18.22w / 8.65w / 5 | — | — |
| *`prior_alpha=0.30`（0 参对照）* | **0.91516** | **0.23538** | 0.00603 | 0.05884 | — | 64.50% / +61.0u / +23.67w / 6.93w / 5 | — | — |
| *`DUAL_eq_ref`（5-seed 参照）* | 0.91731 | 0.23571 | 0.01154 | 0.05485 | — | — | — | 339 / 59.59% / +47.0u / +6.72w / 9.83w / 32.4% |
| *`V3.4_J1_ref`（J1-proxy 参照）* | *N/A* | *N/A* | *N/A* | *0.06927* | — | *65.00% / +52.0u / +19.04w / 7.41w（n=260）* | — | — |

> 说明：`Dom_A80L20_S50` 经源码校验确认其 `card` 概率向量与 `S_blend50` 逐行严格一致（`Dom_A80L20_S50_card_max_abs_diff == 0.0`），`S_blend50` 由 `0.5*A + 0.5*S_replace` 回算最大差亦为 `0.0`。全表 6 组组合均满足 `max_illegal_mass == 0.0`、`max_sum_err <= 2.22e-16`。

### 3.2 三项颠覆性机理发现

1. **先验收缩对照揭穿 `A+L_eq` 概率改善主因**：
   - 将基准 `A` 向合法理论先验做零参数线性收缩 `(1 - α)A + α·prior`：在 `α = 0.30` 时，5 态 LL 降至 **`0.91516`**、RPS 降至 **`0.23538`**、ECE 降至 **`0.00603`**，与 `A+L_eq`（`0.91523 / 0.23542 / 0.00596`）配对检验完全无统计差异（Δ LL = `-0.000074`, 95% CI `[-0.00079, +0.00034]`, `p = 0.774`），且 Bare Top-25% 反而高于 `A+L_eq`（`+0.0903w` vs `+0.0715w`）；在 `α = 0.30` 对 `A80+L20` 上，纯先验收缩甚至显著击败 `A80+L20`（Δ LL = `-0.00116`, `p = 0.001`）。
   - **科研含义**：`A+L_eq` 的全局 LogLoss 改善**大部分可被零参数先验收缩替代**，反映的是单树 `A` 轻度过自信而非 `L` 带来了强尾部 alpha。后续 31 窗任何宣称概率改善的候选都必须将零参数先验收缩列为强制基线对照。
2. **误差互补与尖端衰减解释了“全池有效、尾部稀释”的二律背反**：
   - 概率残差相关性 `L vs A` 为 `0.9957`（受共享二值/五态标签方差主导），单样本交叉熵贡献相关性为 `0.9254`（`S vs A` 牌域 `0.9551`）。
   - 正交增量投影（回归 `unit - EV_A` 对 `EV_L - EV_A`）：全池斜率 **`+0.547`**（Spearman `+0.188`，`goal +0.591`、`corner +0.628`、`card +0.916`），说明 `L` 在全池中段确有非先验线性纠正信号；但进入 **Top-25% 尖端后斜率坍塌至 `+0.064`**（Pearson `+0.006`, `unb` 残差相关性 `-0.008`）。
   - 选单重合四象限进一步印证：Bare Top-25% 下 `A vs L` Jaccard 仅 **`0.101`**，48 笔共同单达 `70.83% / +0.1717w`，但 `L` 独选 214 单实水为负 **`-0.0289w`**（`A` 独选 214 单 `+0.1047w`）；反观 `A vs S_blend50`（Jaccard `0.456`），`S_blend50` 独选 98 单高达 **`71.43% / +0.2051w / MaxDD 1.97w / 连黑仅 2`**，远胜 `A` 独选 98 单（`62.24% / +0.0901w`，单场互胜 `37 : 28`）。
3. **分域混合的“跨市场 EV 尺度不对称”效应**：
   - 在 Bare Top-25% 与 Gate76 Top-25% 上，`Dom_A80L20_S50` 表现极佳（全池 IC `0.06333` 全场第一、Bare Top-25% `66.79% / +36.99w / MaxDD 3.32w / 连黑 3`、LL 相对 `A` 与 `S_blend50` 均过 `Holm p = 0.008`）。
   - 但在权威 `select_v4_online`（`mature_only, g0.60, q25, Cap5`）下，`Dom_A80L20_S50` 仅把 `L20` 施加在 `goal+corner` 而未施加在 `card`，导致 `goal+corner` 的 EV 整体向 0 收缩、`card` 未收缩，形成**跨市场 EV 尺度失衡**，迫使在线选择器把牌盘出单占比推高至 **`59.3%`**，实水回落至 `+9.67w`、回撤升至 `15.21w`。
   - 相比之下，全市场一致施加 `20% L` 的 **`S_blend50_L20_all`** 保持了跨市场 EV 标尺对称（牌占比 `46.0%`），在 `select_v4_online` 下拿下 **`328` 单 / `60.06%` 不败 / `+52.5u / +14.51w` / 全场最低回撤 `8.62w`**（全面压制 `A` 的 `+1.18w / 15.51w` 与 5-seed `DUAL_eq_ref` 的 `+6.72w / 9.83w`），同时 5 态 LL（`0.91625`）对 `A` 与 `S_blend50` 均通过 `Holm p = 0.008` 显著。
   - 同时对照 `fixed_gate`（无 `q25` 分位门槛）：`A / A+L_eq / A80+L20 / S_blend50 / S_blend50_L20_all / DUAL_eq_ref` 实水全负（`-3.55w .. -29.44w`），仅 `Dom_A80L20_S50` 微正（`+5.34w`，但 MaxDD `24.05w`、连黑 11），再次确认因果 `q25` 门槛不可或缺。

### 3.3 新版 12 张 300 DPI 实证图与可复现数据清单

全部 12 张 300 DPI 图已落盘于本地 `D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_live_v2\`，配套 6 份 CSV 源数据已入库于 `research/experiments/EXP-V4-PRED-ARCH/receipts/live_chart_data_v2/`（`combo_metrics.csv`、`paired_bootstrap.csv`、`policy_diagnostics.csv`、`prior_blend_bootstrap.csv`、`prior_shrinkage.csv`、`tail_deciles.csv`）：

- `01_prob_quality_vs_tail_ranking_pareto.png`（概率质量 vs 尾部排序 Pareto）
- `02_nonloss_volume_risk_pareto.png`（不败率—单量—回撤风险前沿）
- `03_paired_delta_forest_combos.png`（8 组预注册组合配对差森林图与 95% CI）
- `04_market_capability_heatmap.png`（`goal / corner / card` 分市场概率与 IC 热力图）
- `05_seasonal_stability_3seasons.png`（3 Dev 赛季稳定性对照）
- `06_error_corr_and_orthogonal_complementarity.png`（误差相关性与正交增量斜率全池 vs 尖端对比）
- `07_top25_overlap_and_complementarity_sources.png`（Bare/Gate76 Top-25% 选单重合与四象限收益拆解）
- `08_reliability_and_prior_shrinkage.png`（可靠性曲线与零参数先验收缩对照）
- `09_tail_decile_monotonicity.png`（十分位尾部单调性曲线）
- `10_cum_water_and_drawdown_fixed.png`（**已修 bug**：Bare Top-25% 与 `select_v4_online` 真实选单累计实水与回撤）
- `11_perturb_missing_robustness_v2.png`（**已修口径**：显式标注受扰子集与 5/6 窗覆盖的扰动与缺失敏感性）
- `12_capability_vs_complexity_and_roadmap.png`（**已清过期文案**：能力—复杂度—架构路线图看板）

---

## 四、P4 输入预处理与反对称审计（0 拟合）及最小微消融设计（HOLD）

审计脚本 [p0_p4_handover_and_input_audit.py](../../../research/experiments/EXP-V4-PRED-ARCH/p0_p4_handover_and_input_audit.py) 与回执 [p4_input_clip_audit.json](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/p4_input_clip_audit.json)、[p4_input_col_stats.csv](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/p4_input_col_stats.csv) 揭示了三个此前未量化的根因：

1. **`clip(-5, 5)` 在高 EV 尾部不成比例地截断信号，且跨窗剧烈漂移**：
   - 至少 1 列被截断的行比例单调攀升：全池 **`16.84%`**（`6,295 / 37,376` 行，均值 `0.230` 列/行）→ `A` EV Top-25% **`19.00%`** → Top-5% **`23.27%`** → **Bare Top-25% 选单达 `27.48%`（`72 / 262` 单，均值 `0.443` 列/行）**。
   - 按市场：`card 22.08% > goal 17.81% > corner 12.10%`；按窗口：`2024-25_2025-02/03` 仅 `1.55% / 4.03%`，而 `2025-26_2025-10/11` 飙升至 **`40.11% / 38.01%`**。
   - 截断最重的前 4 列：`live_form_chg_dir`（`8.66%`）、`continuity_w_dir`（`2.92%`）、`fifa_starters_dir`（`2.08%`）、`fifa_callups_dir`（`2.01%`）。在被截断子集上，`N` 与 `A` 的 Bare Top-25% 均明显弱于未截断子集（`+0.0736w / +0.0641w` vs `+0.1472w / +0.1398w`）。
2. **`D` 分解数学无损，但检出一处隐蔽的动态对称角色漂移**：
   - `56` 输入列（54 特征 + 2 `isna` 指示）→ `64` 输出列，反算重构最大绝对误差 **`8.88e-16`**，绝对尺度与对称信息 100% 无损保留，`k0_lower_bound_rows == 0`。
   - **隐蔽风险**：`live_form_chg_dir` 在前 4 窗被动态判为 `pure_sym`，在后 2 窗翻转为 `pure_anti`（导致输出列角色分布由 `3/45/8` 变为 `2/46/8`）。若直接进入 31 窗或生产推理，会造成跨窗列语义漂移，**上线或重训前必须改为静态声明特征对称角色**。
3. **P4 最小 6 窗剥离微消融设计（当前 `HOLD`，待 Owner 审批）**：
   - 严禁把“去 `clip ±5`”与“纯反对称是否优于原始 `A`”混在同一个实验里，建议拆成两项最小对照（仅 6 冻结代表窗、`seed=42`、静态锁定对称角色、保存模型与预处理器）：
     - **`D_noclip`（6 fits）**：保持 `N` 的缩放与缺失指示，仅移除 `clip(-5, 5)`，与既有 `D`（6 窗）直接配对，干净回答“去截断能否释放 `D` 的尾部上限”。
     - **`A_antisym_raw`（6 fits）**：直接在原始 `A`（无 `N` 缩放/无 `clip ±5`）上做静态角色反对称+绝对尺度分解，与既有 `A` 直接配对，干净回答“反对称表达相对树基准 `A` 是否有独立增量”。
     - 可选对照 `N_noclip`（+6 fits）：仅当需要完全拆解 `N` 缩放本身贡献时追加。
   - 核心最小预算仅 **`12 fits`**（含 `N_noclip` 共 `18 fits`），未在 6 窗打赢 `A` 绝不带入 31 窗。

---

## 五、P2 Early 联合审计摘要与 P5 Early 42 Fits `HOLD` 门禁

完整对账见专项交接报告 [20261227_early_asof_agent_a_reconciliation_handoff.md](20261227_early_asof_agent_a_reconciliation_handoff.md) 与机器回执 [early_agent_a_reconciliation.json](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_agent_a_reconciliation.json)：

- **已彻底查明 Agent A `84b817f` 与前任 Agent B 审计相差 ~100 倍的确定性根因**：(1) `early1900_builder.py:905-914` 触发器误用全局任意联赛完赛场（拉入 `5,406` 场 / `192,234` 行，而目标赛本队自己场次为 `0`）；(2) 赛程 3 列在 `early1900_builder.py:1034-1035` 违反权威 `v3_common.py:22` 对 `team_total` 误加对手权重，解释了 **98.41%–98.69%** 的赛程行改动；(3) `ev11_*` 2 列存在三处公式漂移（`team_total` 硬减 `2.4` 而非 `line`、`hcap` 客队漏乘 `-1` 致 `max_abs_delta = 24.0`、固定 `0.45` 半场比替代队史半场比）。
- **128 新增撤盘键（22 场）边界**：128/128 合法 ALL20、64/64 成对完整、128/128 `legal_mask > 0`，但仅 **4/128 行** 有可结算 `unit/y_unb`（124 行缺失），且 5 列历史特征（`margin_mean / margin_sharpe / margin_r3 / is_max100 / r3_unit_min`）直接继承模板未重算。
- **`PROD-EVIDENCE-AUDIT` 状态**：主仓尚未交付 Early 6 列 `UNKNOWN_ANNOUNCEMENT_UTC` 实证报告。
- **P5 裁决**：**Early 42 fits 继续严格 `HOLD`**，直到 Agent A 修复上述 3 类确定性公式/触发 bug 并完成 Early 6 列证据审计与独立门禁复验。

---

## 六、P6 完整 31 窗去重预算审查与候选收敛建议（HOLD）

结合 P0 物理资产盘点（本机 `p3_runs` 仅存 OOF、**0 份保存权重**）与 P3 零重训诊断，对前任 P7 预算做精确去重重算与收拢：

### 6.1 两种 31 窗执行口径的精确去重拟合预算

| 执行方案 | 基准 `A`（`B04_B`） | `L`（确定性 L-BFGS） | `S`（`card` 局部专家） | 零参数先验收缩对照 | 总新增 fits | 资产与评估完备性 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **方案 1A：OOF 拼接复用 + 单种子首验（`seed=42`）** | 0（复用全 31 窗 `seed_42`） | `25`（补齐余 25 窗） | `25`（补齐余 25 窗） | `0` | **`50 fits`** | 缺 6 窗权重，无法做全 31 窗冷加载 A/A 与全 31 窗盘口扰动 |
| **方案 1B：全 31 窗落盘权重 + 单种子首验（`seed=42`）【推荐一阶段】** | 0（复用全 31 窗 `seed_42`） | `31`（全保存 `W_,b_` + 预处理器） | `31`（全保存 Booster） | `0` | **`62 fits`** | 完整 31 窗 OOF + 冷加载 0.0 验签 + 全 31 窗 48 路扰动 + `select_v4_online` 连续 expanding 盲验 |
| **方案 2A：OOF 拼接复用 + `S` 三种子（`[42, 2024, 7]`）** | 0（复用全 31 窗 3 种子） | `25` | `87`（`25 + 31×2`） | `0` | **`112 fits`** | 同 1A，缺首 6 窗 `seed=42` 权重 |
| **方案 2B：全 31 窗落盘权重 + `S` 三种子（`[42, 2024, 7]`）【终审口径】** | 0（复用全 31 窗 3 种子） | `31` | `93`（`31×3`） | `0` | **`124 fits`** | 全 31 窗权重齐备、与 3-seed `A` 种子数严格公平 |

### 6.2 关键设计问答与推荐门控路线

- **为什么 `S` 终审需 3 种子、而 `L` 只需 1 次拟合？** `S` 为 GBDT（含行/列采样与叶分裂随机性），多种子平均能显著压缩尾部排序方差并确保与 3-seed `A` 公平对照；`L` 为严格凸 L2 正则多分类损失下的 `L-BFGS-B` 确定性优化，单窗唯一解，多种子无额外信息。
- **为什么推荐先单种子首验（62 fits）再决定是否补 2 种子（+62 fits）？** 6 窗筛选虽显示 `S_blend50` 与 `S_blend50_L20_all` 方向强，但 `select_v4_online` 尚未在连续 31 窗 expanding 历史上验证；先用 `62 fits`（并强制落盘权重与加入零参数 `prior_alpha` 对照）完成连续 31 窗真实考卷，过线后再补 `S` 的其余 2 粒种子（`+62 fits`），可把无效算力风险压半。
- **是否带入 `D_noclip` 进 31 窗？** **暂不带入**。须先走完 P4 的 `12 fits` 6 窗微消融，仅当 `D_noclip` 或 `A_antisym_raw` 在 6 窗明确击败 `A` 时才考虑纳入 31 窗。
- **Live 31 窗收敛后冻结候选组合（零搜权、全合法五态）**：
  1. 基准锚点：`A`（`B04_B`）、`DUAL_eq_ref`（5-seed LGBM+XGB）、`A_prior_shrink`（零参数 `α ∈ {0.15, 0.30}` 强制概率对照）；
  2. 核心候选：`S_blend50`（纯牌域专家半融合）、`S_blend50_L20_all`（跨市场等尺度 `L20` 融合，当前 6 窗 `select_v4_online` 最强最稳）、`Dom_A80L20_S50`（分域路由对照，重点监测连续 31 窗下牌占比是否继续偏高）。
- **放行清单（均等待 Owner 批准）**：(1) 批准 P4 6 窗 `12 fits`（`D_noclip` + `A_antisym_raw`）微消融；(2) 批准 P6 一阶段 Live 31 窗单种子落盘权重验证（`62 fits`）；(3) Early 42 fits 继续 `HOLD`，待 Agent A 修复 `early1900_builder.py` 与交付 6 列实证审计后再复核放行。
