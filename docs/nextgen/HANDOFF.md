# 下一代工程交接：M3 Batch 3 目标对齐、市场专业化与纯 Unit 产品研究收官

这是当前进度的唯一入口。上半场工程收敛、M2 五线历史复刻、Research Base v1 冻结、M3 首轮 12 格能力地图、Batch 1 夜间 58 项单变量实验、Batch 2 历史记忆专项（30 项）及 **Batch 3 目标对齐/异构多种子/市场专业化/权重与纯 Unit 产品研究（32 项 Kaggle 4 核并行 + A01–A05/C2–C4 零重训全量审计）** 已全部完成；当前处于 M3 科学研究阶段（非发布切流）。
现役 V3.4、`main`、`active.json` 和生产部署保持冻结；线上实际运行状态查[根交接](../../HANDOFF.md)。

M3-D0 本机回执在 `artifacts/m3_d0_clean/`，包括 D01–D08 全局质量矩阵、独立 RB v1 清洗包、隔离账本和既有 OOF 候选池对照。复跑入口为 `python -B -u -m scripts.audit_m3_d0`。盘口规则与 Live 历史代理限制见 [M3-D0 研究发现](FINDINGS.md#m3-d0-原始质量与-rb-v1-候选清洗)。

## 当前多线收官进展（2026-12-27 23:20）

- **V4 Agent B Stage-5B 底层假设验证与最小充分架构收敛（`research/v34-h2h-advantage-decomposition`，详见[Stage-5B 科学验收报告](evidence/research/20261227_v4_stage5b_min_mech_verification.md)，实耗 `6 / 6 fits`，累计 `105 / 116 fits`，余 `11 fits` 严格冻结，0 张 PNG 入库，`tests_s5b_min_mech.py 3 passed`）**：
  - **任务 A — Z1 决策效用零训练验证（`0 fits`，裁决 `NEGATIVE`）**：固定原 `select_v4_online` 选场与时序、不补位且 `observed` / `model_derived` 严格分账；Early `obs`（`1,249` 场）`Z1-B` 不败 `-3.80pp (p=0.001)` / 实水 `-43.24w`，`Z1-C` 实水 **`-59.59w (p=0.001)`**；T-20 `obs`（`1,075` 场）`Z1-B` 不败 `-2.33pp` / 赢盘 `-3.44pp (p=0.014)` / 实水 `+2.05w (p=0.962)`，`Z1-C` 不败 `-0.18pp` / 实水 `-29.46w`（T-20 `all` 实水暴跌 `-123.24w` 至 `-20.87w`）；未触发逐波回放，维持 `EV_unit` 为基础排序标尺。
  - **任务 B — `S5A-CAPACITY-1` 浅树容量包验证（`6/6 fits VERIFIED`，冷载差 `0.0`，综合门禁裁决 `NEGATIVE`）**：Live 严格 `T-20` 6 窗 `B04_B` 54F `seed=42` 仅改 `depth 6→3 / leaves 31→7 / lambda 5→25`；独立全池分布诊断（`LL/RPS/ECE/IC`）改善、**L1** 同盘方向 `+0.33pp`（统计未决）、Top 5% 不败率持平（`64.15%`），但 **L2** 同场 Top1 不败 `-1.44pp` / 实水 `-42.17w (7d p=0.033)`，**L3 唯一主终点 Top 10%** 不败率 **`-7.62pp`**（7d 区间跨零 `[-21.72, +4.82]pp`）、单手实水 **`-0.1650w`**（28d `p<0.0005, 0/2000`）、过度自信 `+0.059→+0.140`，全部业务/风控护栏未过；仅反证该特定联合容量包。
  - **科学勘误与 `E-dir` 零训练预检（`0 fits`，`HOLD` 待 Owner 独立授权）**：已按验收反馈补齐 8 条科学结论边界并完成 Batch 2/3/4/JEPA/V3.4 历史审查（Batch 4 先验残差遗漏 `UNIT`，Early V2 6 窗 `new37F_B04_B` 锚点已 6/6 `VERIFIED` 零拟合可复用，L1 `obs` 基线 `53.79% / 5,453` 对，回执 [`edir_zero_fit_precheck.json`](../../research/experiments/EXP-V4-PRED-ARCH/receipts/stage5b_min_mech/edir_zero_fit_precheck.json)）；待批准最多 `6 fits` 方案已就绪，严格不自动启动。
- **V4 Agent B Stage-5A 底层科学架构深度审视与独立专家会审（`research/v34-h2h-advantage-decomposition`，详见[Stage-5A 终局审视报告](evidence/research/20261227_v4_stage5a_scientific_architecture_review.md)，`0` 新增训练，累计 `99 / 116 fits`，余 `17 fits` 全冻结，E2 `HOLD`，0 张 PNG 入库）**：
  - **三方独立交叉会审闭环**：组织 Dot 两轮独立专家会审（第一轮 4 组 11 个物理隔离 `GPT-6.2 Astra Ultra` 子代理 E1–E10 + 第二轮 3 轨交叉质疑 `S5A-R2-CROSS`）、Codex 本地 0-fit 实证 C1–C6（`s5a_zero_fit_evidence.py`，对角重放误差 `0.0`）及外部独立科学审计交叉印证；全部轻数据持久化于 `receipts/stage5a_arch_review/`（含 `stage5a_evidence_index.json`）。
  - **总裁决与核心纠偏**：保留 V4 数据合同、合法五态输出与唯一权威选择器，**不推倒重来**；确认三大实证根因——① 旧 Early 两代赢盘率几乎相同（`58.40% vs 58.45%`），不败差主源于走盘率（`7.14% vs 3.20%`）；② 深树容量（`depth=6/leaves=31/400r` vs V3.4 `depth=3/leaves=7/lambda=25`）叠加单边高相关样本塌缩（`ICC=0.21–0.24`，有效样本 `~5.9万`）致 T-20 Top 1% 严重过度自信（`+0.399` vs `-0.057`）；③ 严格 T-20 账面收益 `66.35%` 来自推算报价，观测报价子集回撤达 `31.13w`。
  - **反例证伪与撤销清单**：C6 证实全池低分歧最差系辛普森悖论（牌盘内部低分歧反胜高分歧）、Early 镜像 `-39.11w` 中 `92.1%` 来自当前排序分换单；正式撤销 RA 2 次漂移旧断言（查出跨市场共享冷却 Bug）、R4 均匀熵即梯度倒挂、DUAL 纯异构显著（Holm `p=0.224`）及 `L3c` 6–12 fits 误算（实为 18 fits）。
  - **下一步建议（全部 `HOLD`）**：优先 0-fit 执行 **Z1（观测价主账受约束同场替换）**；训练候选最多 2 项共 `12 fits`（留 `5 fits` 缓冲）——**优先 1 `S5A-CAPACITY-1`（6 fits，Live 6 窗浅树强正则）**、**优先 2 `E-dir`（6 fits，Early 37F 直接 Unit 残差）**；淘汰重复训练牌盘单域头（复用既有 P6 `S_card_expert`）。
- **V4 Agent B Stage-4 Champion Advantage Attribution 现役优势归因与预测架构再审视（`research/v34-h2h-advantage-decomposition`，详见[Stage-4 终局科研报告](evidence/research/20261227_v4_stage4_champion_advantage_attribution.md)，`0` 新增预测模型拟合，累计 `99 / 116 fits`，余 `17 fits` 全冻结，E2 `HOLD`）**：
  - **R1 高分区错位坐实**：V4 并非整体预测能力不足，而是主要输在极高分尖端（Top 1%–5%，T20 `DUAL_eq` Top 1% 53 单 `49.06% / -8.43w`，高分输单集中在 `home` 让球 `49.11%` 与半球盘 `half 44.68%`）；放宽至 Top 10%–20% 时同钟 `DUAL_eq` 已追平并反超 `V34_FULL`（J1 Top 20% `+99.20w` vs `+82.51w`）。
  - **R2 六视角源码+零训练归因破案**：`L6d/L6c/L7d` 高度冗余（预测相关 `0.962–0.980`、残差相关 `0.981–0.991`、错误 Jaccard `0.756–0.797`）；全局 `L1c` 在双轨 LOVO 中净负贡献（**删 `L1c` 反增实水 Early `+13.69w` / J1 `+8.11w`**）；真正优势源自市场分域（C 类独有好单 Top-5% 命中 `93%–100%` vs `L1c 38%–62%`，J1 删 `L3c` 暴跌 `-29.70w`）与非树家族异构互补（`fam_linkern` J1 Top-1382 `+116.71w`，领先树族 `+42.12w`）。
  - **R4 隐含权重与 R5.1 镜像投影**：Dev 训练表每场 `10–40` 行（`max:min = 4.0×`），进球盘占训练损失 `45.0%`、派生盘占 `52.8%`，黄金牌盘仅占 `19.9%`（严重梯度倒挂）；零参数镜像投影在 6/6 组全池 LL/RPS 严格显著改善（`p=0.001`）且 Top-5% 实水大涨，但权威在线选单分化（T20 `DUAL_eq +3.78w p=0.81`，Early `DUAL_eq -39.11w p=0.013`），列为 `CONDITIONAL` 合同选项。
  - **外部 8 篇权威文献与持久化数据交付**：完成 SPO+ / P-Norm Push / Sports Calibration / Unified Diversity / Selective Calibration / Dixon-Coles / Sample Uniqueness / Multicalibration 核验映射；遵循「数据持久化，图表临时化，结论可追溯」规范（已纳入[模型评估与实验规范 §6.3](../模型评估与实验规范.md#63-科研可视化与证据管理规范)），17 份 CSV + 3 份 JSON（含 [`chart_data_index.json`](../../research/experiments/EXP-V4-PRED-ARCH/receipts/stage4_champion_attrib/chart_data_index.json)，已补齐 `r2_corr` 样本量与 `r4_fixture` 场数）全部入库且可独立重绘 S4_01–S4_10，本地临时 PNG 不入库，`tests_s4_champion_attribution.py`（`6 passed`）通过；提交剩余 `17 fits` 分配建议（优先 0-fit 选择性质量门 + 6–12 fits `L3c` 分市场合法五态单因素对照），暂不执行。
- **V4 Agent B Early Contract V2 独立验收（E0）与 24-fit 科学评估（E1）（`research/v34-h2h-advantage-decomposition`，详见[Early V2 E0/E1 报告](evidence/research/20261227_v4_early_contract_v2_e0_e1_report.md)，实耗 `24 fits`，累计 `99 / 116 fits`，余 `17 fits`，E2 `HOLD`）**：
  - **E0 独立门禁 `PASS`（0 fits）**：针对 Agent A `a4c2e2e` 签发的新表 `big5_early_dev_43f_v2.parquet`（`250,024 × 144`，SHA `4c13f4ca...`，`2026-27 == 0`）完成 5 份新旧 Parquet 原字节验签、5 列权威零漂移、FIFA 414 行恢复且 `0` 成熟时间违例、128 键零入池、31 窗合同一致及逐列版本差异量化（区分版本变化与特征消融，旧 Early OOF 不可复用为新结果）；非偷看锁定 6 个代表窗（37,540 行 / 1,049 场，其中 5 窗含 330 场 FIFA 活跃赛）。
  - **E1 24-fit 配对评估（24/24 `VERIFIED`，`max_warm_cold=0.0` / `max_cold_oof=0.0` / `max_illegal=0.0`）**：6 项预注册 `new43F − new37F` 配对检验（LL/RPS × 7 日块 Bootstrap `B=2000` + Holm）全部不显著（`p_holm = 1.0`）；且 `new37F_DUAL` 在全池（LL `0.91747` / RPS `0.23529` / all_IC `0.05989`）、FIFA 活跃子集（all_IC `0.06069` vs `0.04627`）及 2025-26 季（all_IC `0.03557` vs `0.02446`）均不劣于甚至略胜 `new43F_DUAL`。
  - **裁决与边界**：**E2 维持 `HOLD`（保留剩余 `17 fits`）**；**`new37F + DUAL`（`B04_B + B04_C_xgb`）列为优先研究候选，`new43F` 保留为有效对照、不永久淘汰，六列特征计算能力继续保留，Early 生产合同不变**（六窗、单种子、整体消融与非因果批选诊断不足以证明六列永久无效或支持改生产数据依赖）；3 张 300 DPI 图表与 24 份冷载模型落盘于 `artifacts/m4_pred_arch/`。
- **V4 Agent B Stage-3 Live 零训练收敛、V3.4 统一归因与 Early 合同验收及最小训练计划（`research/v34-h2h-advantage-decomposition`，详见[Stage-3 收口总报告](evidence/research/20261227_v4_pred_arch_stage3_live_convergence_and_early_plan.md)，`0` 新增预测模型训练，剩余预算 `41 / 116 fits`）**：
  - **3.1 DUAL 融合优势归因**：全量 29 臂 / 49 路权威因果回放坐实 `DUAL_eq` 领先主源自 **LGBM(理论先验) + XGB(历史频数先验) 异构互补**而非堆种子数——严格等容量 `M=4` 下 `DUAL_2p2` 比 `LGBM_4s` 显著多赚 **`+48.65w`（`p=0.028`）**、MaxDD 降 **`-12.63w`**；完整 `DUAL_eq` 显著优于 `XGB_5s`（`+60.72w, p=0.004`）。
  - **3.2 冻结 `DUAL_eq` 轻度先验收缩（0%–15%）**：5%/10%/15% 虽显著降 LL/ECE，但推高 `goal` 占比并致在线实水在 5%/10% 显著下滑 **`-19.88w` (`p=0.005`) / `-20.46w` (`p=0.049`)**、最差季从 `+25.92w` 暴跌至 `+5.94 ~ +10.23w` → **`RETIRE` 静态收缩，保持 `0%` 原版 `DUAL_eq`**。
  - **3.3 质量—数量—风险前沿**：明确区分自然因果、事后等量（Top-1382 `+112.69w / 61.58%`）与 V3.4 J1 不可比锚点（`1,382` 单 `+153.15w / 64.54%`）；证实减量提纯时提高 `q`（`cap5_q55` `1,404` 单 `+104.30w`）远优于压低 `Cap`（`cap3_q25` `1,335` 单 `+67.03w`），解耦水门 `cap5_q25_g76_locked`（`1,659` 单 `+117.68w / MaxDD 16.51w`）在风险回报比上表现突出。
  - **3.4 V3.4 剩余优势统一归因与 RA 口径闭环**：合并 Dot 双轨只读审计（`V4-AGENTB-S3-AUDIT-20261227`），完成五维统一归因，并已完成 `ra_regime_adaptation_audit.py` 的 0-fit 口径修复复算（补齐双 `0.60` 水门、统一 `RA2_A` 最终概率与 `MaxDD_W/U` 双报，`11 passed`），修正后 `RA2_A` 达三季全正 `+59.60w`，`RA2_D` 由原 `+1.06w` 转为 `-8.47w`（CI `[-43.04, +26.43]`），全仓结论零矛盾。
  - **Early 数据合同验收与研究路线（`HOLD` 待 Agent A 最终数据合同）**：裁决 `P1-Early-01`（`tgt_*` 四列）必须取消未来终盘分流并版本化新表，要求补齐 FIFA/教练时间护栏与全 128 键隔离；认可 **E0→E1→条件 E2** 路线，待 Agent A 最终合同落地完成独立验收与零训练资产复用检查后再按实际需要申请拟合预算（`41 fits` 为上限，非必耗额度）。
- **V4-PREDICTIVE-ARCHITECTURE Stage-2 四轨联合收官与 Regime Adaptation（RA0–RA6）专项（独立研究分支 `research/v34-h2h-advantage-decomposition`，详见[Stage-2 统一科研驾驶舱报告](evidence/research/20261227_v4_pred_arch_stage2_p4_p6_s31w_and_stat_audit.md)与[Regime Adaptation RA0–RA6 专项报告](evidence/research/20261227_v4_regime_adaptation_ra0_ra6_report.md)）**：
  - **统一预算与物理资产账本（总上限 `116 fits`，本轮保守占用 `75 fits`，余 `41 fits`）**：P4 实耗 `13 fits`（`12/12` 模型完整落盘冷载 `0.0` + `1` 目录未建失败）；P6 `S_card_expert` Batch 1 失败批次保守扣 `31 fits`（实际执行区间 `1–31`，`0` 落盘）+ Batch 2 授权重跑 `31 fits`（`31/31` 模型 `VERIFIED`，内存/冷载/OOF 全 `0.0`，原 P3 6 窗复核差 `0.0`）；`L` 条件预算 `31 fits` 经门禁未通过直接省下（`HOLD_OR_SKIP_L_31W`）；RA 专项 `0` 预测模型 fits（`10,586` 轻量校准更新单列）。Early `42 fits` 继续 **`HOLD`** 待 Agent A 修复与 `PROD-EVIDENCE-AUDIT` 后单独补授。
  - **四轨核心科学结论与最小充分架构**：
    - **核心主力 `KEEP`**：**5 种子异构合法五态双模 `DUAL_eq`（`B04_B` LGBM + `B04_C_xgb` XGB，36M 长记忆，`EV_unit` 排序）+ 权威 `select_v4_online`（`mature_only, g≥0.60, q25, Cap5`）**——31 窗 `1,849` 单 / `60.30%` / `+326.5u` / **`+102.37w`**（`+0.0554 w/p`，MaxDD `21.77w`，三季全强正 `+40.32 / +36.14 / +25.92w`），远超所有单种子新架构（领先 `~49w`）。
    - **轨道 1（`L` 门禁 & L7 跨市场标尺，0 fits）**：统一评估器 35 项 × 2,000 次下 **M1=`False`、M2=`False` → `HOLD_OR_SKIP_L_31W`**；零参数 `S_blend50_prior30`（`LL 0.91502`, 在线 `62.24% / +23.12w / MaxDD 8.41w`）全面击败 `S_blend50_L20_all`（`LL 0.91625`, `60.06% / +14.51w`）。L7 证实非对称分域路由 `Dom_A80L20_S50` 靠纯相对尺度漂移（`card/goal P90 = 1.506`）制造 `+19.04pp` 牌占比膨胀。
    - **轨道 2（P4 `13 fits` / `12` 模型）**：前置矩阵审计证实前 4 窗相对旧 `D` 混杂 clip 与 `live_form_chg_dir` 动态角色漂移（仅末 2 窗纯 clip）；`D_noclip` vs `A_antisym_raw` 预测近持平（`ΔLL=-0.000103, ΔIC=-0.000096`）、不保输出镜像对称（最大概率差 `0.13–0.14`）且在线实水劣于 `A` → 归档 `CONDITIONAL`，31 窗与生产 **`RETIRE / HOLD`**。
    - **轨道 3（P6 `S` 完整 31 窗，31/31 模型落盘）**：证实 `S_card_expert` 在 31 窗具真实牌排序增益（`card_IC 0.07396 → 0.07813 / prior30 0.08045`，匹配单量 Top-1839 `+15.66 ~ +20.30w`，`S_blend50_prior30` 达 3/3 季全正 `+53.41w`），但裸 `S_blend50` 恶化全池 LL（`+0.00046, p=0.001`）并拉高牌占比至 `50.6%`，策略每手实水差 CI 跨零（`p=0.70–0.80`）且仅比零模型成本 `A_prior30`（`+52.21w`）高 `+1.20w`；显式区分局部冷载通过与全组合端到端冷载阻塞（A 缺历史权重）；`S` 额外 2 种子继续 **`HOLD`**。
    - **轨道 4（Regime Adaptation RA0–RA6，0 预测模型 fits，12 张 300 DPI 图）**：清算 10 项能力×6 类漂移来源；因果前缀规则在 Dev 检出 2 起盘口偏移事件（card `2024-04`、corner `2024-09`，1 月延迟）；`RA2_C` 伤不败率（`55.29%`）、`RA2_D` 虽均衡三季（`2025-26: +16.77w`）但全池 LL 未降且 7 日块实水差 `+1.06w`（95% CI `[-13.89, +15.20]`）跨零 → **`RA2_C/D: HOLD`**、**`RA2_E` 只读监控 `CONDITIONAL`**；盘点 M0.06 10 项字段（3 项 P0 生产缺口：五大全候选波次、逐键成熟结算时间、发布读回闭环）同步 Agent A。
  - **两项横向工程门禁收口（同步 Agent A）**：(1) 新建共享统一统计评估器 [`eval_stats_unified.py`](../../research/experiments/EXP-V4-PRED-ARCH/eval_stats_unified.py)（窗内配对循环 7 日块截断至 `D` + 每次重算真实 Spearman + 诊断不强调区间，`7 passed`）并完成全仓影响面审计（[`stat_evaluator_audit.json`](../../research/experiments/EXP-V4-PRED-ARCH/receipts/stat_evaluator_audit.json)：历史 M3 31 窗与 V3.4 未受波及，P3/P4/P6-L/RA 已统一 0-fit 复算且裁决不变）；(2) 沉淀 6 态原子生命周期（`PRECHECKED → FIT_STARTED → MODEL_SAVED → OOF_SAVED → EVALUATED → VERIFIED`）、全目录可写探针、首窗金丝雀与故障注入防重训测试（`tests_p6_lifecycle.py 2 passed`、`tests_p4_p6_invariants.py 7 passed`、`tests_ra_invariants.py 6 passed`）。
- **V4-PREDICTIVE-ARCHITECTURE 接手独立验收与 P0–P6 零重训收口（独立研究分支 `research/v34-h2h-advantage-decomposition`，详见[P0–P6 接手收口报告](evidence/research/20261227_v4_predictive_architecture_handover_p0_p6_closure.md)、[Early 五列对账交接报告](evidence/research/20261227_early_asof_agent_a_reconciliation_handoff.md)与原[P3 Live 筛选主报告](evidence/research/20261227_v4_predictive_architecture_p3_live_screening_and_early_audit.md)）**：
  - **P0 验收 & 旧图表缺陷修复（0 新 fits）**：60/60 Live OOF 逐字节验签通过、36/36 fits 账本精确、`match_id` `int64`、0 行 `2026-27`、`L` 200 行真实样本解析梯度误差 `2.35e-10`、`tests_p3_invariants.py` `8 passed`；确认本机 `p3_runs` **保存权重数为 0**（仅存 OOF）；修复旧 Chart 10 全池求和重叠线、旧 Chart 12 过期文案与 `S_blend50` 扰动范围混比，重绘 12 张 300 DPI 新图（`charts_live_v2/`）。
  - **P1 科学结论纠偏 & P3 零重训深度诊断**：严格区分“当前配方退役”与“机理证伪”；零参数先验收缩 `0.70*A + 0.30*prior`（5 态 LL `0.91516`）与 `A+L_eq`（`0.91523`, `p=0.774`）无统计差异且尾部实水更高，证实 `A+L_eq` 全局概率改善主由先验平滑驱动；`L` 正交增量全池斜率 `+0.547` 但在 Top-25% 坍塌至 `+0.064`。权威 `select_v4_online`（非连续 6 窗 `mature_only, g0.60, q25, Cap5`）揭示跨市场 EV 尺度不对称：`S_blend50_L20_all` 达 `+52.5u / +14.51w / 最低 MaxDD 8.62w`（牌占比 `46.0%`，LL `Holm p=0.008`），优于 `A`（`+1.18w / 15.51w`）、`DUAL_eq_ref`（`+6.72w / 9.83w`）与牌占比偏高的 `Dom_A80L20_S50`（`+9.67w / 15.21w`，Bare Top-25% 为 `66.79% / +36.99w / MaxDD 3.32w`）。
  - **P4 输入审计 & P6 去重预算（全部 `HOLD` 待 Owner 批准）**：`clip(-5, 5)` 截断率由全池 `16.84%` 飙至 Bare Top-25% `27.48%`（末两窗 `38%–40%`），且检出 `live_form_chg_dir` 动态对称角色漂移；建议先以 6 窗 `12 fits`（`D_noclip` + `A_antisym_raw`，静态锁定角色）独立消融；Live 31 窗推荐一阶段单种子落盘权重验证（`L 31 + S 31 = 62 fits`，强制含零参数先验对照），过线后再补 `S` 余下 2 种子（`+62 fits`）。
  - **P2 Early 联合审计 & P5 Early 42 fits（继续 `HOLD`）**：已彻底查明 Agent A `84b817f` 五列改动放大 ~100 倍源自 `_repair_asof` 全局任意联赛触发器（`5,406` 场 vs 本队自身 `0` 场）、`team_total` 误加对手权重（占 `98.41%–98.69%` 赛程改动）与 `ev11_*` 三处公式漂移（硬减 `2.4`、`hcap` 客侧漏 `-1`、固定 `0.45` 半场比）；128 新增撤盘键仅 `4/128` 行可结算且 5 列历史特征未重算；Early 6 列 `PROD-EVIDENCE-AUDIT` 尚未交付。Early 42 fits、所有新训练、31 窗验证、Shadow、Champion 晋级继续 **`HOLD`**。
- **M3-S-STRATEGY-CONVERGENCE & M4-CANDIDATE-READINESS 策略终局收敛、Track R 科学闭环与候选资产就绪（已收官，详见[策略收敛与候选就绪主报告](evidence/research/20261226_m3_strategy_convergence_and_m4_candidate_readiness.md)）**：
  - **Track A & Track R（0-fit 科学闭环）**：A1 证实 Early 57 场早开球在 31 窗 OOF 及 V3.4/P11/P19 评价中出现 `0` 场（排除前后差值 `0.00`）；A2 六列元数据维持 `UNKNOWN_ANNOUNCEMENT_UTC`；A3 完整 V3.4 `T-20` 重推理标 `BLOCKED`（缺逐窗历史权重）；A5 证实 `DUAL_eq` 概率融合与标量 EV 线性等价（误差 `≤1.67e-16`，非法质量 `0.0000`）。R1 锁定 `50:50` 等权 `DUAL_eq`；R2 证实 `EV_unit` 在纯 Unit 与实水双维均显著碾压 `EV_water`；R4 证实因果温度校准降 LogLoss 但降产品实水。
  - **Track S & S-CAP（CAP4 纠偏 + 历史机制消融 + 机会密度容量）**：纠偏上轮 Live 全天事后排序（Hindsight Oracle）为严格 `T-20` 逐波因果回放（Live `g0.60 P19` 因果 `+328.0u / +103.87w` vs Oracle `+364.5u / +135.48w`，`g0.76 P19` 因果 `+221.0u / +59.40w` vs Oracle `+316.0u / +144.44w`，Live 维持 **`CONDITIONAL`**）；淘汰 `Zpen`（双轨负收益 `RETIRE`）、Early 停推算角（`RETIRE`）与 Live 机械波次预留（`RETIRE`）；保留固定 `Cap3/Cap5 + q25` 为正式基线，`C3_sched` 赛程密度动态容量列为 **`CONDITIONAL`**。
  - **Track B & Track F3/F4（Dot `4d0a242..41370d1` 已合入 + Live 10 fits 冷加载 0.0 A/A）**：补齐 WW/JC/ZC M0.06 旁路归档（默认 OFF）与独立版本化候选加载合同（`load_candidate_lane`）；按批准预算完成 **Live 10 fits**（严格 `< 2026-07-01`，`model_asset_id: ed9d32191043b758`，3 套配方共享同一权重包，冷加载 A/A 误差 `0.000e+00`、非法质量 `0.0`）；**Early 10 fits 因 A2 六列维持 `UNKNOWN_ANNOUNCEMENT_UTC` 暂 `HOLD`**。隔离真实私库继续 **`BLOCKED`**，实机 ECS / Shadow / Champion / M4 继续 **`HOLD`**（全局进度 `91% → 93%`，M4 `65% → 78%`）。
- **M3-FINAL-VALIDATION 31 窗严格 `T-20` 终局验证与生产调用链就绪（已收官，详见[终局验证主报告](evidence/research/20261226_m3_final_validation.md)）**：
  - **Track A（310-fit 31 窗严格 `T-20` + Early 19:00 因果核验与五级 H2H）**：Colab T4 GPU 完成 `B04_C_xgb`（`155 fits`）并自动停机，本机 12 核完成 `B04_B`（`155 fits`）并通过官方 `--resume` 全 31 窗验签（`0.0000` 非法质量）。双轨 31 窗下等权双模 `DUAL_eq`（`B04_B + B04_C_xgb`）全面超越单模：Early `DUAL_eq + g0.70 + P19` 达 `+353.0u / +139.96w`（vs V3.4 `+187.0u`，95% CI `[+98.49, +278.00]` 严格 `>0`，获 **`PASS_FOR_CANDIDATE_FREEZE`**）；Live 严格 `T-20` `DUAL_eq + g0.60 + P19` 达 `+363.5u / +134.48w`、`g0.76 + P19` 达 `+316.0u / +144.44w`（同场改选双正、牌盘占比降至 `36%–42%`，但实水略低于 J1 代理 V3.4 且 CI 跨零，判 **`CONDITIONAL`**）。Early A2 确认 8 列滚动/赛程 `0` 跨 `19:00→kickoff` 赛果泄露并披露 57 场夏令时早开球与 6 列元数据 `UNKNOWN_ANNOUNCEMENT_UTC`。
  - **Track B（Dot `dot/m3-final-prod-wiring-20261226 @ 95cc97c` 已合入 `refactor/v4-clean-architecture`）**：落地 Big5 M0.06 五阶段旁路热路径（默认关闭，含 B7 五时间戳观测）、`verification/v4_inference_bundle.py` 九项冻结资产与三类生命周期合同、隔离 Shadow/回滚/五线回归与资源基准（热段 `+13.10ms`、RSS `+1.05 MiB`）；专项 9 套测试 `184 passed`。隔离真实私库、真实 Champion 打包、Shadow 启动与 M4 发布继续 **`HOLD`**（全局进度 `86% → 91%`）。
- **M3-FINAL-CONVERGENCE 终局机制收敛、产品归因与生产防阻塞闭环（已收官，详见[终局收敛主报告](evidence/research/20261226_m3_final_convergence.md)）**：
  - **Track A（54-fit 严格 `T-20` 6 窗机制复验）**：`A0_B04_B`（纯理论先验残差，0.0 非法质量）在核心水门（`g0.60 +77.5u/+43.33w`）、抗扰动（`±0.005` 仅 `0.0717pp / Jaccard 91.50%`）及因果策略（`g0.60 P19 +84.0u/+42.00w`，`g0.76 P19 +66.5u/+36.94w`）全面领先 `A1_B04_B_G2` 与 `A2_P5_w025`；淘汰 `G2` 与 `P5` 增量复杂度。
  - **Track B（全历史 H2H 差距归因 + Early A5 + 严格 `T-20` B4 复盘）**：坐实 Live 共同池 `-63.5u` 源自 `Cap 5` 截断与 `0.60` 低水门稀释（同场直接改选 B 类 V4 赢 `+32.5u/+31.51w`）；Early 完整池等量 `714` 单 V4 双模 `R3/R4`（`+0.249 u/单`）已超越 V3.4 `R0`（`+0.232 u/单`）；严格 `T-20` 下 `P11 (Cap3+q25)` 与 `P19 (Cap5+q25)` 均证实 `q25` 稳定提纯增实水。
  - **Track C（Dot 生产防阻塞包合入 + 跨平台修复）**：合入 `dot/prod-resilience-hardening-20261226`（`f13ec5d`：C1 `prepared` 续接、C2 `12s/3次` 限时读回、C3 五线隔离、C4 M0.06 旁路 spool 补录、C5 WW/JC `partial` / Live 零分告警 / SQL 假空修复、C8 19 项隔离故障注入），并修复 Windows `m06_candidate_archiver` `FileExistsError` 跨平台边界（`2436b52`）；专项测试 `204 passed`。31 窗严格 `T-20` 终局验证预算（`310 fits`）待用户审批，Champion / HPO / M4 继续 **`HOLD`**。
- **PRE_CHAMPION 工程包 + 26/27 因果合同（已合入 `refactor/v4-clean-architecture`）**：
  - 合入 Dot 三轨 `PRE_CHAMPION`（`c5fcc96`：CI 串行门禁、两阶段全载荷指纹+远端读回+CAS 发布幂等、`verification/m06_candidate_archiver.py` 五阶段归档与 `drift_monitor.py` `UNKNOWN`/诊断 HHI——注：M0.06 已实现并接入监控但尚未接入现役发布热路径）及 Track E1（`0691f2a`：「冻结学习参数、不冻结现实状态」合同澄清 + 8 条自动化正反例测试）。
- **M3-T2 跨季 6 代表窗严格 `T-20` 重训 POC（6/6 窗收官，详见[M3-T2 六窗报告](evidence/research/20261226_m3_t2_strict_t20_6win_poc.md)）**：
  - 180 次真实拟合（0 重复键、0 非法质量）；严格 `T-20` 重训（Q3）下 **`P2 (B04_B 理论先验残差)` 全面反超称王**（共同池 `g0.60 +79.0u/+44.67w`、`g0.76 +48.0u/+24.48w`，显著优于 `Q2 J1→T20` 的 `+60.5u/+38.0u` 及 `P3/P1/P0-A/P0-B`），且抗扰动优势完整保留（`±0.005` 仅 `0.149pp`、`Top25 重合 97.8%`）。
- **MIC 补充专项、全历史 H2H 与 14 日反事实 + F14 恢复（已收官，详见[MIC 补充与 14D 报告](evidence/research/20261226_m3_mic_supplement_and_h2h_14d.md)）**：
  - N1–N3 坐实牌盘集中度主源于模型评分阶段（Live `75.5%`），V4 无需配额即可自然降集中；E-P19 2×2 拆解证实 `q25` 主效应（`+53.60u`）与 `Cap×q25` 正交互（`+29.98u`）为主驱动；全历史 Dev `M3-H2H` 中 V4 `R4` 尚未在共同 fixture 上稳定超越 V3.4，维持 **`HOLD`**。
  - Track C-F14 仅用 `< 2026-07-01` 的 12,362 场完赛恢复独立冻结资产 `f14_dev_frozen_20260701.joblib`（`SHA256: 96b47a4902fd`），零重训复用 10 份 Live 权重在 14 日 20 张正式 Live 单上实现单合约拒单 `13` 单（避开 `10` 黑、含 12-20 全部 3 张 Live 小牌 3/3 自然拒单）；完整 40 候选池改选仍标 `BLOCKED`。
- **PROD-RESILIENCE 生产健壮性独立审计（20.8 天补证终版收官，详见[生产健壮性审计报告](evidence/engineering/20261226_prod_resilience_audit.md)）**：
  - 基于深圳 ECS 20.8 天精修脱敏实测包，确认无 P0 业务错误、不支持停机；梳理 9 项必继承 V3.4 能力、6 项共有 P1 断链与 PRE_CHAMPION 4 项上线前防阻塞整改，并将 F14 特征学习参数纳入 V4 推理资产冻结清单。HPO / Champion 晋级 / M4 正式发布继续 **`HOLD`**。
- **M3-MIC 机制收敛（10/10 轨）、M4-PRE-L 发布准备审计与 PROD-RCA-M 现役异常根因**均已归档（见 [evidence/README.md](evidence/README.md)），等待用户拍板下一阶段最小消融与生产工程整改优先级。

0. **科研审计 — M3-T 时点因果性、盘口真实性与抗扰动专项审计已收官（详见[M3-T 专项审计主报告](evidence/research/20261226_m3_t_timing_causality_and_robustness_audit.md)，本机回执 `artifacts/m3_t_audit/`）**：
   - **独立裁决**：历史机制研究 **`GO`**｜严格时点候选复验 **`CONDITIONAL_GO`**｜Champion 晋级与 M4 发布维持 **`HOLD`**。
   - **核心硬事实**：Early 原生 19:00 零泄露（100% 覆盖、正确沿用 51,936 行 `≥48h` 有效 tick），但候选分母由收盘左连且 14 列直接继承 `kickoff` 状态；Live `closing_proxy` 100.00% 精确匹配 `fixture_odds.bet365_json.closing`（33.7% 晚于 `T-20`，非真 `T-20`）；Live `J1 → T-20` 仅 `3.56%` 变盘、全场结算态改变仅 `1.002%`，固定选单下纯 Unit 高度免疫（T3-A 差值 `0.0`，T3-B 全场 `-0.5u ~ +1.0u`），真正大波动来自派生盘覆盖率与 `0.76` 水门跨界（`g0.60` 仅 0.002% 跨界 vs `g0.76` 1.41%）。
   - **关键纠偏与下一步**：纠偏 `C08` vs `B04` 跨目标 `prob_mad` 维度不可直比（`B04_B` 在排序/决策层确为全场最稳）及 `eval_m3_batch4.py` 跨代融合实为标量 EV 融合（概率层直融会带回 `5.51%–6.50%` 非法质量）；因 Batch 3/4 未保存模型权重，下一步优先做 **L0 + T3-C 最小代表窗严格时点 POC**（仅跑直接合法五态 / `B04_B` / `B04_C` 3 臂）。
1. **科研主线 — M3 Batch 4（34/34 臂全部收官，六层评估已完成，详见[Batch 4 34 臂主报告](evidence/research/20261226_m3_batch4_34arm_evaluation.md)）**：
   - 全部 34 臂（Early 17 + Live 17，含 34 份水位扰动回执）已 100% 收齐并通过统一六层科学评估（`artifacts/m3_batch4_v1/eval_full_34arms/batch4_eval_summary.{json,md}`），所有云端算力已释放、本地临时缓存已清理。
   - **核心胜出机制**：五态先验残差族（`B04_B_5state_init_score`、`B04_C_hist_freq_prior_resid_{lgbm,xgb}`）在零新增复杂度下实现 `0.0000` 非法质量、全池 LogLoss 再降 `-0.0062 ~ -0.0080`、扰动 `prob_mad` 减半，Live 单臂达 **`+258.5u / +111.51 实水`**（日回撤 `8.0u`）；零重训异构诊断组合在 Live `≥0.76`（`+247.5u, p=0.010`）与 Early `≥0.60`（`+257.5u, p=0.027`）显著领先 Batch 3 基线。淘汰 `B02_C / B02_D` 高复杂度拆模与 `UNB` 单特征分支。
   - **当前状态**：暂未自动启动下一轮实验，待用户审阅 Batch 4 正式报告后，启动 **机制组合与反向消融 → Optuna/PSO → 完整验证与新 Champion** 深度收敛阶段。
2. **M3 特征表示学习研究 — JEPA / LeJEPA（Phase J0–J2 已收官，31 窗 J3 判 `HOLD`，详见[收敛实证报告](evidence/research/20261225_jepa_lejepa_poc_j0_to_j2.md)）**：
   - 正式归位为 `M3 — Feature Representation Research`，严守统一 V4 Research Pipeline，不另建独立 J3 Pipeline。
   - **J1.1–J2 实证结论**：K2（Epps–Pulley SIGReg）成功修复纯 EMA 维度塌缩，跨三季双 Seed 测试有效秩稳定由 `1.16–1.35` 提升至 Early `7.66–7.93` / Live `7.28–8.15`（**H3 `CONDITIONAL_GO`**）；但 24 项主损失族经 Holm 校正后 0 项显著胜出，仅 `Early UNIT`（尤其 0.5/0.5 OOF 零重训融合）存在弱描述性互补信号，Live 与 5STATE 无增量（**H1/H2/H4/H5 `MORE_EVIDENCE`、H6 `HOLD`、31 窗 J3 `HOLD`**）。停止 K0 压缩与 K3 扩展；R05（结构记忆与预测记忆分离）登记为低优先级后续候选假设。
3. **独立支线 — Decision Model API POC（Phase 0–2 阶段性收官，暂不启动 Phase 3，详见[Phase 2 独立验证报告](evidence/research/20261225_decision_api_poc_phase2.md)）**：
   - 在冻结的 **83 例零重叠独立压力集**（P01 26 / P02 22 / P03 28 / P04 7；高风险 60.2%、事前决策 49.4%）上，`gemini-decision-2`（`B2`）判别力统计显著优于 `gemini-3.5-flash-lite`（`+16.9pp`，95% CI `[+6.0%, +27.7%]`；事前决策子集达 `70.7% / 73.2%`），并接近本地参考 `B3_Codex`。
   - 零 API 调用移除误带入的 `escalate_sys2 < 0.5` 硬门槛后，严格复用 Phase 1.1 冻结的 `Max-Prob 0.80`（`B5_080_fixed`）将自动覆盖从 `B0` 的 `14.5%` 提至 **`27.7%`（`23/83`）**，放行可接受率 **`23/23 (100.0%)`**、高代价错误 **`0/23`（Wilson 上限 `14.3%`）**；Phase 2C 检索增量标为 **`HOLD / UNMEASURED`**。不接入 CI 硬门禁，全员回归主线。
4. **科研知识检索入口 — V4 Research Wiki（W0–W3 已以 `CONDITIONAL_GO` 收官，不再追加工程建设）**：
   - W2 20 题只读 MCP 实测 20/20 调用与源定位成功、19/20 答案完全无误、2/2 证据不足零幻觉拒答（检出 Q13 一处跨 Batch 时效混用，印证须回 GitHub 原文核验）；W1 凭据已唯一收敛至 `~/.research-wiki/` 严 ACL 目录，轻量单文件 `SKILL.md` 已固化。
   - **战略转向**：JEPA 封存、Decision AI Phase 2 与 Research Wiki 均已阶段收官，全员 100% 回归 **Batch 4 34 臂收官 → 机制组合与反向消融 → Optuna/PSO → 完整验证与新 Champion** 深度收敛主线。

## M3-C0 Final Convergence 与永久无损性能优化进度（2026-12-25 15:15）

- **已完成（本地 `refactor/v4-clean-architecture`，详见[最终收敛总账](evidence/engineering/20261225_m3_c0_final_convergence_ledger.md)）**：
  - **Wave 1 整块退役与全仓绿灯**：退役 A0 死代码与 B1–B2 无 V4 依赖模块及纯 V3.4 测试（恢复 3 个仍由 `cloud_scheduler.py` subprocess 调用的采集脚本避免悬空）；恢复 79 条历史 v1 协议测试与 10 条假绿负例；`sys_path` 棘轮从 **278 收紧至 204**（0 违规）。
  - **Wave 2 薄桥切断、C3 只读特征解耦与科研资产清理**：切断 V4 核心层至 `predict_addons`、`predict_daily`、`auto_adapt`、`deployment`、`sync_ultra_5dollar`、旧 `paths` 与 `eval_benchmark` 的薄桥并由架构门禁永久锁死；完成 C3 只读特征薄桥解耦（`03c4649`，`BIG5_LEAGUES` / water κ / 11v11 纯算子迁入 `dataprep/odds.py` 与 `dataprep/events.py`，旧 `model/features/` 保持同名 `re-export`）；在逐件内容核验后安全退役 35 个非科研临时/重复测试文件（保留 15 个科研价值文件与 4 个仍被台账/文档引用文件）。
  - **跨会话永久无损性能优化（Wave 1–2）**：`pytest.ini` 默认 `-p no:cacheprovider -n auto --dist worksteal`（全仓测试 `590.6s → 81.61s`，2,496 passed）；`unified_feature_builder` **3.22×**、`analyze_m3_batch4_zero_retrain` **13.72×**、`early1900_builder` **1.63×**、Batch 4 原子磁盘缓存冷→热 **1.46×**；`aee5a14` 合入 Parquet 按需列裁剪（OS 峰值内存 `1,876.0 → 928.0 MiB`，**-50.5%**）与 48 组扰动批推（CPU 单线程 LGBM `66.92s → 60.92s` / Py 峰值内存 `-48.2%`）；`daa0b64..965da49` 合入逐窗可验证断点（删除整臂产物后 `--resume` **4.04s** 精确复原）、LGBM 11/13 臂同折跨 seed `Dataset` 复用、D04/LOCO 去重排序及 `five_state_geometry` 唯一键查表回填（250,024 行真实数据 **3.73×**），全部 OOF SHA-256 逐字节一致且 52 项扰动指标严格 `0.000e+00` 差。
- **M3-D0 与 Batch 4 科学状态**：`M3-D0` 清洗包与合同测试已闭环；Batch 4 双 Kaggle 账号并行稳跑中（主账号 GPU 8 臂 XGB `caliyritwagner/euro-football-v4-m3-batch-4-gpu-xgb-v2`，副账号 CPU 26 臂 LGBM `xiao1129695/euro-football-v4-m3-batch-4-cpu-lgbm`）；`M3-C0` 核心收敛、C3 解耦与 Wave 2 性能优化已全部验收，剩余 M4 生产切流后物理退役队列已登记于总账。

## Batch 4 / M3-C0 / M3-D0 夜间断点（2026-12-25 01:07，历史记录）

- **已完成**：科学原则 `S01–S08` 升级；Batch 4-A 零重训全量审计（发现 P0 方向 `causal_hist_freq_5state` 满池概率优于 5 态树，根因是五态树含 10.7%–12.2% 非法格点概率）；`C00–C02` 真实 ticks 审计（47,232 轨迹，双边变水 99.98% 反向成对，历史 J1 异步率 98.0%）；`B06` 本机预热审计；一阶段 39 组 PNG/JSON 科研图；`M3-C0` 全仓只读审计、`research/` 7 类保护清单与架构门禁/棘轮落盘；`M3-D0` 全量 SQLite 审计与独立干净包清洗闭环（隔离 Early 20 行 / Live 36 行负半场总盘，保留 1,812 行 `SUSPECT` 账本，194 条无缓存业务合同测试全绿，冻结 RB v1 原文件 SHA256 零改动）。
- **暂停的链路**：Batch 4 干净独立包真实数据冒烟（因 `kaggle_m3_six_cell_map.load_config` 强校验 `research_base_v1` 冻结指纹，未擅自改写加载器，已停机等待确认）；Kaggle CPU+GPU 双轨重训尚未提交。
- **待人工拍板**：1) 是否允许在 `configs/architecture_ratchet.json` 登记 `scripts/kaggle_m3_batch4_runner.py` 与 `scripts/eval_m3_batch4.py`（当前架构棘轮门禁因这两条未登记而红灯）；2) `M3-D0` 标记为 `SUSPECT` 的 1,812 行（含 Live `1133516847` 的 `0.08` 港水半场总盘，因 `asian_half` 与 `goalline_half` 源时间相差 24m32s）是否继续保留或追加时间窗规则；3) `kaggle_m3_batch4_runner.py` 读取独立干净包 `artifacts/m3_d0_clean/rb_v1_clean/` 的配置加载口径（新增显式 `--clean-manifest` 或允许读取独立清洗候选 YAML）。

## 阶段一览

| 阶段 | 当前状态 | 接手动作 |
| --- | --- | --- |
| M0 数据与生产对账 | 主体完成；M0.06、M0.08 保留已知例外 | 例外只限制对应结论，见下文 |
| M1 公共合同 | 时钟、数据、独立配方、结算与评估受合同保护；38 条 [Decision 不变量测试](../../tests/test_decision_invariants.py)覆盖关键反例 | 改实现先跑相应合同 |
| M2 双基座 | 五线 Champion Base 锁死；Big5 Early / Live 各 36 窗、合计 72 窗 P2 真重训，最大绝对差 `0.000e+00` | 对账读本机回执，不把历史 J1 当真 T−20 |
| ARCH-2 架构 | Wave 0–3 全部收官 | 停止主动扩大重构，只为具体研究需求改工程 |
| M3 研究 | 首轮 12 格、Batch 1（58 项）、Batch 2（30 项历史记忆）与 Batch 3（32 项多种子/异构/分市场/权重 + A01–A05/C2–C4 审计）全部归档 | 围绕 Pareto 候选池 `R1–R5`（核心为 5 种子 `LGBM/XGB 5STATE` 异构融合 + `0.60–0.65` 水门 + 因果分位/Cap 3–5）推进 Batch 4 特征工程（连续盘口/五态先验、本机 4 族 `17/18–21/22` 预热消融）及真 T−20 队列验证；不全面拆市场、不补采更早盘口 |
| M4 发布 | 旧 M3.11 冻结卡 HOLD，发布暂停 | 不切流；不把单测当作影子期验收 |

## M2 回执：哪里看数字

- P1 逐键重放：`artifacts/m2_p1_parity/`。P2 冻结底表重训：`artifacts/m2_p2_parity/`。
- Big5 全窗结果以 `artifacts/m2_p2_parity/big5_p2_full_36w.json` 为准；P3 源头分账见 `artifacts/m2_p3_parity/`。
- [五线历史验收回执](evidence/baseline/20261222_m2_champion_base_p1_p2_p3_verification.md)保留当时的单窗范围，不用旧报告替代后续全窗机器回执。
- [基线锁定测试](../../tests/test_v4_m2_baseline_lock.py)是入口；本机必须备齐真实资产并设置 `NEXTGEN_REQUIRE_M2_RECEIPTS=1`。
- 全窗复刻须区分 Dev 窗和暴露季评估窗；暴露季对账不等于允许用该季数据拟合或选择配方。

## 两个仍缺证的地方

- **M0.06**：生产历史缺全候选、资格或排序归档。[生产 A/A](../../verification/production_aa_verifier.py)缺层就阻断，不能从选中的单反推。
- **M0.08**：历史成熟时间含地板代理。`historical_parity` 保留原账，`causal_fixed` 必须另有可得时间与成熟证据。
- 真 T−20 的报价/特征时点、标签成熟、市场与来源覆盖分开核对。通过其中一项不等于完成其余两项。

## M3：Batch 1、Batch 2 与 Batch 3 均已完成

1. [冻结配置](../../configs/research_base_v1.yaml)仍是四组有序特征、模型参数、双 seed、数据指纹与成熟规则的唯一真源；首轮 12 格产物在 `artifacts/m3_six_cell_v1/`，报告见 [20261222_m3_six_cell_capability_map.md](evidence/research/20261222_m3_six_cell_capability_map.md)。
2. 第一批夜间 58 项单变量实验（58/58 DONE）报告见 [20261223_m3_night_batch_experiments.md](evidence/research/20261223_m3_night_batch_experiments.md)，产物在 `artifacts/m3_night_batch_v1/`。
3. Batch 2 三线并行（30/30 完成 + 零重训纯 Unit 地图 + Evidence 整理）主报告见 [20261224_m3_batch2_history_and_zero_retrain.md](evidence/research/20261224_m3_batch2_history_and_zero_retrain.md)。
4. **Batch 3 目标对齐、市场专业化与纯 Unit 产品研究收官**（详见主报告 [20261224_m3_batch3_target_market_product.md](evidence/research/20261224_m3_batch3_target_market_product.md)，核心规律已沉淀至 [FINDINGS](FINDINGS.md)）：
   - **Kaggle 32 项全量完赛**：`caliyritwagner/euro-football-v4-m3-batch-3-p0`（32/32 `DONE`，SHA256 零误差），产物落盘于 `artifacts/m3_batch3_v1/kaggle_run/`；统一评估与融合落盘于 `artifacts/m3_batch3_eval/`。
   - **本地零重训全量审计**：A01–A02 水位与去水门拆解落盘于 `artifacts/m3_batch3_audit/`，A03–A05 上轮补齐落盘于 `artifacts/m3_batch3_prev_evidence/`，C2–C4 纯 Unit 独立产品策略落盘于 `artifacts/m3_batch3_product/`。
   - **收拢 Pareto 候选池 `R0–R5`**：主力锁定统一大池 5 种子 `LGBM/XGB 5STATE` 及其等权融合（`ENS_LGBM_XGB_5STATE_EV`），配 `0.60–0.65` 水门与因果分位/Cap 3–5；放弃全面 `split_mcat` 与默认市场均衡权重，暂缓无效 B2×B3 组合重训。
5. Live 仍固定为 `closing_J1_proxy_not_true_T20` 历史对照，成熟时间仍显式记账 `m008_floor_proxy_150m`；不自动晋升 Champion，不修改 Research Base v1。

`2026-27` 永久只读压测：不进 Kaggle 开发包，不参与训练、校准、选参或晋级。
WW、JC、ZC 按各自独立基座开展，不混入 Big5 的比较分母。

## 最小检查

- 项目配置：`python -B -m football_cli doctor`。返回 `CONFIG_OK_ONLY` 只说明配置能读取，不是资产验收。
- 机器生成文档：`python -B code/app/sync_docs.py --root . --check`。检查源文件与视图是否一致，不重写正文。

## 分工与追溯

- 协作红线看 [AGENTS](AGENTS.md)，找模块看 [ARCHITECTURE](ARCHITECTURE.md)，判断旧结论可否复用看 [FINDINGS](FINDINGS.md)。
- 只读归档：[总计划](archive/20261221_master_plan_v4.md)、[原实施合同](archive/20261221_execution_plan_m0_m4.md)、[决策原文](archive/20261221_decisions_d01_d171.md)。
- 归档保留原字节；跟随原文中的相对链接，请用[迁移前固定版本](https://github.com/eqhezomt37-dot/euro_football_pipeline/tree/fc0a7d32fd95bea615aa7b5e692bca7f8f2dd8db/docs/nextgen)。
- [证据索引](evidence/README.md)与[证据路径迁移表](evidence/MIGRATION_INDEX.md)连接原始收据，不在此重抄。
