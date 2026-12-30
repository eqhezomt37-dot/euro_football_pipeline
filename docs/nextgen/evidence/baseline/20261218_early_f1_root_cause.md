# M0.3 R0 Early 585 vs 714 根因排查

- 排查时间：2026-12-18。
- 范围：只读检查 V4 replay/contracts/plan、冻结 active、主仓 36 窗 Early RawOOF 与底表、V3.4 总榜及 V35 重置审计；未改仓库文件、未写 SQLite、未复制大文件。临时脚本均位于本目录，以 `python -B -u` 执行，线程环境变量均为 `1`。

## 一句话根因

**这 129 单来自 Early champion 评分配方错配：V4 的 `champion` 臂把 OOF 元数据中的等权 `F0_eq6` 原样作为基线，而冻结 714 锚点是生产早盘 `F1_tree75`；同一 36 窗 OOF、同一选择与结算口径下，仅把六模型族权重从等权改为树族 75% / 线性与核族 25%，就精确复现 714 / 65.55% / +166.0u / DD 9。**

## 口径追踪

| 项目 | V4 R0 实际传入 / 行为 | 锚点对应口径 | 判定 |
|---|---|---|---|
| 轨道、OOF | `CLEAN_EARLY_1900`，36 窗；snapshot `CLEAN_EARLY_1900_noleak_v1`，protocol `72c45cf7be7dfd4100a3` | 同一 Early 36 窗 OOF | 一致 |
| `pool` | `all_20`（含 `Real_Asian` 与 `Derived_Star`） | `all_20` | 一致 |
| 水门 `min_hk` | `0.76`；`shift_min_hk=0.72` 未参与正式池筛选 | `hk >= 0.76` | 一致；不是 0.72 |
| 轮次 | `min_season_round=5`，R5+ | R5+ | 一致 |
| 门槛 | Early `regular=1.85` 覆盖全局 `thresholds.regular=1.82`；其余档位 `reference=1.60 / high_confidence=2.00 / super_signal=2.20`；Early market regular floors 为 `None` | `@1.85` | 一致 |
| 同场与观察市场 | `max_picks_per_match=1`；formal 选单排除 active 的 6 个 watchlist 市场；早盘无 live 市场补漏 floor | 同场单选，watchlist 6 | 一致 |
| 推算角球 | Early `early_drop_derived_corner=true`；候选进入正式同场竞争前剔除推算角球；其他 `Derived_Star` 仍可入池 | `+停推算角` | 一致 |
| 赛季窗口 | 选择时不按季删样本；锚点只统计 Dev `2023-24 / 2024-25 / 2025-26`，`2026-27` 单列参考 | 同一 Dev 区间 | 一致 |
| zpen | Early `gamma=0.30`，`score = raw - 0.30 × peer_conflict_penalty` | `zpen=0.30` | 一致 |
| **模型族权重** | `Arm(id="champion", views=None, families=None)`；`_arm_metadata()` 不改 OOF metadata 中各族权重，故六族均 `1.0`，即 `F0_eq6` | 早盘生产 `F1_tree75`：`lgb_reg/xgb_reg/lgb_cls=0.25`，`lin_reg/cls_bt/krr_nys=1/12` | **不一致；唯一命中根因** |

`select_official_picks` 与 `split_daily_tiers` 的合同键相同只证明两个入口在同一份输入、同一组参数下实现一致，不证明这份输入就是冻结锚点的生产评分配方。R0 的原生重放误差 `0.0` 同样只验证等权分数重算与 OOF 原生等权分数一致。

## 逐项选单复现

以下“一因素变化”均固定 V4 失败基准的 F0 等权评分，其他条件保持 `all_20 / R5+ / hk>=0.76 / regular=1.85 / zpen=.30 / 6-market watchlist / 停推算角`，仅更改所列参数。指标为 Dev 三季，DD 为按销售日汇总的纯 unit 最大回撤。

| 条件 | Dev 单数 | 不败率 | 纯 unit | 日级回撤 | 相对 V4 585 |
|---|---:|---:|---:|---:|---:|
| V4 当前基准：F0 等权、停推算角 | 585 | 63.25% | +115.0u | 8.0 | — |
| `early_drop_derived_corner=false` | 655 | 62.29% | +118.0u | 8.0 | +70；仍差锚点 59 单 |
| `regular=1.82` | 631 | 63.23% | +122.0u | 10.0 | +46；仍差 83 单 |
| `regular=1.80` | 661 | 63.39% | +130.0u | 9.0 | +76；仍差 53 单 |
| `min_hk=0.72` | 818 | 63.45% | +163.0u | 12.0 | +233；数量越过锚点且口径不符 |
| `min_hk=0.80` | 442 | 63.12% | +87.0u | 6.5 | -143 |
| `min_season_round=1` | 652 | 62.58% | +115.5u | 8.0 | +67；仍差 62 单 |
| `pool=Real_Asian` | 404 | 65.84% | +100.0u | 7.0 | -181 |
| `pool=All`（别名覆盖全量） | 585 | 63.25% | +115.0u | 8.0 | 0 |
| `zpen=0` | 626 | 62.94% | +118.5u | 8.0 | +41 |
| `zpen=0.15` | 602 | 63.12% | +116.5u | 8.0 | +17 |
| 仅允许 6 个 watchlist 市场进入，仍停推算角 | 640 | 62.03% | +109.0u | 9.0 | +55；仍差 74 单且违反 formal 口径 |
| 同时允许 watchlist 并取消推算角过滤 | 705 | 61.99% | +121.5u | 8.0 | +120；仍差 9 单且违反两项口径 |
| **仅改为锚点的 F1_tree75 权重，其余采用 V4 当前设置** | **714** | **65.55%** | **+166.0u** | **9.0** | **+129 净单，精确命中** |

### F0 → F1 的逐键拆解

| 比较项 | 单数 / 指标 | 解释 |
|---|---:|---|
| F0 等权 Dev 选单 | 585；63.25%；+115.0u；DD 8 | R0 实际结果 |
| 两套选单共同合同键 | 516 | 相同场次与盘口方向 |
| F1 新增、F0 未选 | 198；69.70% 不败；+58.5u；该子集 DD 4.5 | 主要是牌类 169 单，其次角类 23、球类 6 |
| F0 选中、F1 移除 | 69；57.97% 不败；+7.5u；该子集 DD 5.0 | 牌类 62、角类 4、球类 3 |
| 净变化 | `198 - 69 = +129` | `585 + 129 = 714` |
| F1 最终 Dev 结果 | **714；65.55%；+166.0u；DD 9** | 精确符合 architecture_screen 锚点 |

F1 的逐键 SHA-256 为 `82cc061c62169e18b4e2c054464cad0e6d698f4901241569a2e3bebd76dc3462`；前 16 位与主仓 `research/audits/V35_RESEARCH_RESET/20261215_reset/aa_receipts.json` 中冻结的 714 单合同键摘要 `82cc061c62169e18` 一致。

## 数据与历史证据

- 当前主仓 Early 底表 `model/artifacts/datasets/big5_v32_early1900_dataset.parquet`：45,378,063 字节，SHA-256 `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af`。
- 该 SHA、字节数与 `research/audits/V35_RESEARCH_RESET/20261215_reset/freeze_manifest.json` 和 `archive_index.jsonl` 的冻结值相同；因此可以排除这次差异由底表在冻结审计之后被覆盖引起。OOF 36 窗窗口 valid/cal 哈希也逐窗与 metadata 锁定值相符。
- `docs/archive/模型实验冠军总榜.md` 将早盘生产包明确写作 `F1_tree75 + zpen=0.30 @1.85 + 停推算角`，其 714 锚点与历史重置审计的合同键摘要一致。
- `v4/contracts.py` 的 `Arm` 仅能声明 `views` 与 `families` 子集，不能声明六族的非等权 weights；`champion` 用 `families=null` 时自然保留 metadata 六族全 1.0。故计划锚点值并非错记，而是 replay 缺少表达生产 Early F1 权重所需的基线合同字段。

## 根因分类与最小修复建议

- **分类：V4 回放基线契约不完整（代码/计划接口 Bug），不是 714 锚点错误，也没有证据指向底表重建。** 同一输入下重算 F1 精确恢复锚点；参数表中水门、轮次、池、阈值、角球过滤、watchlist 与 zpen 均已吻合。
- 最小方案：扩展 V4 基线臂合同，使轨道可明确声明冻结模型族权重；Early `champion` 锁定上述 F1_tree75 六族权重，`live_j1` 仍按其等权 OOF 配方；把权重写入计划身份/摘要，再用 36 窗复验两轨分数与锚点。保留 714 锚点，不用把错误的 585 重新定义成目标。
- 额外修复前不应把 V4 当前 585 臂结果解释为 Early 生产冠军 A/A 通过；它是等权 F0 的诊断结果。所有检查在本任务中只读完成，以上方案未实施。

## 核查文件

- V4：`v4/replay.py`、`v4/contracts.py`、`v4/plans/architecture_screen.json`、`model/registry/deployments/active.json`。
- 当前口径：`scripts/eval_benchmark.py`、`model/core/selector.py`、`model/core/raw_oof_store.py`、`model/pipelines/predict_daily.py`、`model/pipelines/paths.py`。
- 锚点依据：`docs/archive/模型实验冠军总榜.md`、`HANDOFF.md`、`research/audits/V35_RESEARCH_RESET/20261215_reset/MASTER_REPORT.md`、`aa_receipts.json`、`freeze_manifest.json`、`archive_index.jsonl`、`research/experiments/EXP-V34-NORTHSTAR-VERIFY/run_v34_northstar.py`。
