# V4 M0.03 历史研究精读与缺陷映射审计

- 审计日期：2026-12-19。
- 任务合同：`v4/EXECUTION_PLAN.md` M0.03；评级口径：`v4/DECISIONS.md` D07；缺陷测试化：D27 / K01。
- 范围：只读核查主仓与 V4 工作树实验报告、`research/ledger.csv`、V4 计划/决策、HANDOFF、研究全景及 ADR；本报告为本次唯一写入。
- 方法：实读 75 条账本的 `summary_path` 指向内容，并遍历两树所有 `report.md` / `summary.md`（每树 79 份）；静态读取测试源码与函数名，未执行测试、训练或数据库操作。

## 执行摘要

- `research/ledger.csv` 有 75 条记录，原有 `evidence_grade` 为 E0/E1/E2/E3 的分类并非 D07 的 A/B/C/D/E；本审计不把两套标签互换。75 条报告路径均可读，但不少是短摘要、历史引用或指向共享目录，不能等价视为可复现原始报告。
- 主仓 `research/experiments/` 有 100 个物理目录，V4 工作树有 98 个；目录名、账本 `experiment_id`、`summary_path` 与 `artifacts_path` 联合核对后，主仓 30 个、V4 工作树 29 个目录未被账本 ID 或路径引用。另有 2 个目录仅在主仓：`EXP-V31-derived-nb-fix`、`EXP-V33-FAST-LAB`；后者虽有同名 ledger ID，但 ledger 未引用该目录自身资产。
- 两树各有 79 份顶层或递归可见 `report.md` / `summary.md`；20 份原始字节哈希不同，逐行换行归一后正文相同，差异为换行编码。实验内容没有发现正文分叉。
- D07 复评表明：有少数资产闭环报告可评 A；不少重点研究是多臂扫描/多变量归因，评 B；数据或样本边界不足评 C；确定存在未来穿越的受影响旧结论评 E。ledger 的 `INCUMBENT` / `SHADOW_ELIGIBLE` / `ADR_CLOSED` 是状态，不替代证据评级。
- 13 类回归映射：8 项 COVERED、4 项 PARTIAL、1 项 MISSING。SYNC01 的来源文档特别说明“修订被跳过”尚待验证，不应作为已证实线上损失陈述；仍缺少新版本同键修订的专门回归。
- 当前工作树在本审计写报告前已有 `v4/HANDOFF.md` 修改及 `docs/数据表结构与样本全览.cache.json` 未跟踪项；本审计未改动二者。无 SQLite 写入、无提交或推送。

## 一、D07 评级定义与复评原则

| 评级 | 本审计采用的判据 |
|---|---|
| A | 协议、数据快照/样本边界、变量对照、资产身份清晰；报告引用的关键复现资产实际可读。 |
| B | 报告可解释结果，但多变量/多臂择优、产品或时钟混合，或部分复现资产缺失；结论只在限定 scope 成立。 |
| C | 样本覆盖、数据身份、目标/标签、报价来源或关键对照不足，不能支持报告外推结论。 |
| D | 关键原报告或复现材料缺失，现存摘要不足以复算；这不等于研究假设错误。 |
| E | 原报告证明样本或结算存在明确错误/未来信息穿越；仅对受影响的旧结果标 E，合法子集可另评级。 |

### 重点实验逐项复评

| 实验（ledger 状态） | D07 | 实读证据与评级原因 |
|---|---:|---|
| `EXP-V35-RESEARCH-RESET`（INCUMBENT） | A | `MASTER_REPORT.md` 锁定隔离分支及基提交，报告 5 线逐键 A/A、Bug 修复和重放边界；主仓归档可读 `freeze_manifest.json`、`aa_receipts.json`、`defects_and_fixes.md`、`test_receipts.json`、Early/Live/ZC 回放收据及运行脚本。V4 工作树副本未带这些附属资产，A 评级依赖主仓归档路径，不代表它们已迁入 V4。
| `EXP-V34-NORTHSTAR-VERIFY`（INCUMBENT） | B | 报告有双轨 36 窗 RawOOF、1e-12 A/A、Dev 三季与开放季分离；同时扫描多个底座、阈值、zpen、观察名单及 VIP 组合，winner 有同池选择偏差，原始收据未随报告定位到本工作树。
| `EXP-V34-J1-SIGMA-BRACKET`（INCUMBENT） | B | 报告给出 sigma 频谱、固定 Top-K 和 2-seed 比较；sigma 是主要变量，但同一 Dev 选峰且含混合臂，报告未附运行脚本/RawOOF 身份清单，评级不升 A。
| `EXP-V34-V32-CANONICAL-AUDIT`（INCUMBENT） | B | 报告记载 312,772 行/7,724 场、关键缓存 SHA、36 窗 A/A 和 59/59 测试；同时报告一个待补缓存断链，且 V4 工作树仅见报告、没有复建脚本及对照产物，故结论有边界但不能在此树独立重演。
| `EXP-V34-AWAY-CORNER-FLOOR`（INCUMBENT） | B | 36 窗双 seed `live_j1` 基线、Dev/26-27 分隔及新增单账清晰；报告从档位扫描中选出 1.55，属同样本策略择优，因果适用限于客队角球空场补漏。
| `EXP-V34-ADDON-DENOISE`（INCUMBENT） | B | 报告按纯模型、策略插件和 LOO 分层，36 窗因果清楚；去恒零/重复列与 WW 早盘去重等不同改动并行，属多变量组合证据。
| `EXP-V34-OPPORTUNITY-GATE`（ADR_CLOSED） | B | 具 19:00/T-20、150 分钟成熟、观察/执行报价身份与逐键生产对账；比较固定/滚动漏斗、空场新增及替换等多个策略，旧结论 scope 受限。
| `EXP-V34-M2-L3`（ADR_CLOSED） | B | 5,041 场/200,066 行公共交集、36 窗和同 seed 条件明确；A2/A3、模型融合、策略适配及多预算档位被联合比较，必须保留“裸分变好但产品适配失败”的分层结论。
| `EXP-ZC-V34-55F-SWAP`（ADR_CLOSED） | E（原全样本）/B（修正子集） | 原报告将 3,893 场替换用于结论；Research Reset 实读后确认其中 2,612 场（67.1%）在 ZC 截售时尚无合法 19:00 信息。严格合法 1,281 场重算后任 9/任 14 结论转弱/恶化。不得继续引用原全样本的涨点结果；合法子集可作为受限 B 级证据。
| `EXP-V34-EARLY-VOLUME`（RETIRED） | B | 报告明确 `CLEAN_EARLY_1900` 36 窗、真 714 单基线、停推算角及不调 26/27；十个臂同时扫描阈值、zpen 与市场放宽，同一 Dev 选点，属于筛选结果。
| `EXP-V35-VIEW-SLIM`（SHADOW_ELIGIBLE） | B | 36 窗逐窗重算、双轨 A/A 误差为 0、26/27 只读；12 组合视角消融与嵌套适配证明 4 视角候选值得进入重训考场，但不构成新协议晋级，报告未携 RawOOF/运行脚本至 V4 树。
| `EXP-V35-P1-L1C`（RETIRED） | B | 双轨 A/A、嵌套前向与全族置换负控有明确边界；早盘和临场不同 shrinkage 臂与安慰剂联合分析，属于限定候选集结论。
| `EXP-V35-W12-POLICY-AUDIT`（RESEARCH_ONLY） | B | 报告明确原 `EXP-V34-CROSS-MARKET-L1` 未提交历史 W1/W2 脚本/系数，本轮按严格同刻重新定义而非比特级复现；新实验可解释但不能充作原实验复现。
| `EXP-V35-M1M2-POLICY-AUDIT`（ADR_CLOSED） | B | 32 窗、5041 场公共交集、seed、等预算 9/15 档嵌套前向均写明；多训练配方与策略档位的联合比较，支持限定的否决结论。
| `EXP-V35-CATBOOST-AUDIT`（ADR_CLOSED） | B | 同 36 窗 RawOOF、同底表/`all_20 + R5+ + min_hk=0.76`、严格 Top-1300 可比；“最优 HPO 臂”仍是族内择优且只覆盖 3 个 Dev 季，不能推成 CatBoost 全域定理。
| `EXP-V35-ZERO-RETRAIN-PROBES`（RESEARCH_ONLY） | B | 报告列出脚本及 JSON 摘要，并拆六视角、总角 Gate-0、库内字段 L1；这些是多个独立问题的合并报告，不能把其中单个 L1 无显著性扩大解释。
| `EXP-V35-RESEARCH-RESET` / BUG-01~13 修复证据 | A（主仓归档） | 13 项缺陷逐项关联源码、修复与 T01/T04/T06/T07/T08/T09/T10；主仓保存隔离运行资产。该报告自身是缺陷审计，不是历史模型效果报告。
| `EXP-P5-04_dist_challenger`（ADR_CLOSED） | C | 报告给出 33 窗、85,872 条 Dev 候选及 26/27 只读范围，但明确当时数据集缺真实赛后进球/角/牌计数，挑战者训练目标是盘口弱先验；不能据此否决完整监督分布模型。
| `EXP-T2-H0F2-LINEFIX`（RESEARCH_ONLY） | C | 报告明确同一 RawOOF/sidecar 上附件指标与公共重放函数不一致，未通过 100% 基线复现门；结果可保留为诊断，不能作为基线等价晋级依据。
| `EXP-P6-03_water_skew_ablation`（RESEARCH_ONLY） | C | 单项删除方向清楚，但原 summary 明示缺 `run_meta.json`、无数据指纹且只有 4 个 season-frozen 窗；样本身份和复现链不足。
| `EXP-ZC-v1`（RETIRED） | E（涉及未来滚存结论） | V2 报告审计 833 期中 614 期相邻上期开奖日晚于本期截售，含滚存 125 期；未来滚存剔除后“冲刺”收益从 +75.5% 翻为 -56.1%。V1 中受未来滚存污染的回测结论明确无效。
| `EXP-ZC-v2`（RETIRED） | C | V2 把截售、派奖和资金账户拆开并指出严格相邻已开奖且含滚存仅 6 期；定义清楚，但可用样本很小，不足以支撑滚存策略稳定性。
| `EXP-P5-02`、`EXP-P5-03`、`EXP-P6-02`、`EXP-P6-04`、`EXP-P7-01/02/03/04/05` | B/C | 报告有不同程度的窗口/季别、赔率/单量/策略限定；其中 P5-02 同时比较 Early/Live 与 cadence/decay，P5-03 混合族/特征域消融，P6-02 同改衰减及 17 列，P6-04 叠加裁列/decay/历史线对齐且月度与 season-frozen 基线不同；P7-05 自己警示单队 Derived_Star 盘口偏差 0.25–0.50 档，该子结论标 E，其真报价及单队进球子结果仍须分开。
| `2026-11-29_*` 六项 legacy 研究及无原始资产的历史摘要 | D | 六份 summary 均标 `legacy_unbound`、空数据指纹，未给足可确认的数据快照/运行身份；cadence 与 challenger 的 summary 又标 `invalidated`，但状态标签本身不足以证明假设为错。

**评级结论：**本轮重点研究中没有因 `INCUMBENT` / `SHADOW_ELIGIBLE` 身份自动加分。可复现性最高的是主仓归档完整的 Research Reset；V4 工作树只读副本缺该归档的收据附件。所有被测“赢家”都绑定其原报告版本、特征与策略身份；M3 应先重用或重建有完整资产的同一 Question，而不能从 ledger 的 `supported` / `E3` 直接晋级。

## 二、未入账实验物理目录

判定规则：先以 75 个 `experiment_id` 比目录名，再将 `summary_path` / `artifacts_path` 的实验目录引用视作账本关联；仅出现在目录树但没有上述任何入口的目录列为未入账。主仓 30 个、V4 树 29 个；下表统一列主仓目录，`EXP-V31-derived-nb-fix` 仅主仓存在，其他目录两树共有。

| 未入账目录 | 物理内容摘要 | 建议处置 |
|---|---|---|
| `EXP-ADDON-ABLATION-TIME-TM` | 方案 C 消融报告、运行脚本、`addon_ablation_oof.parquet`。 | 补 ledger ID/资产路径，限定为特征消融并记录快照。 |
| `EXP-JC-calibration` | 双平赔率标定 summary。 | 关联既有 JC Question，补唯一比赛账本和来源清单。 |
| `EXP-JC-v31` | 仅 `outputs/` 子目录。 | 盘点输出文件身份与父报告；无主报告前标 UNKNOWN。 |
| `EXP-JC-v32-FULL-ECO` | 报告、加载/训练脚本、OOF、输入及输出目录。 | 作为独立 JC 研究登记，注明 M1–M4 范围及 22/23 冷启动。 |
| `EXP-M1-6MINES-SCREEN` | 六方向快筛报告和脚本。 | 登记为 L1 快筛，不能与正式晋级证据混用。 |
| `EXP-STAKE-EXPLORE` | 仅 `outputs/`。 | 先找上游脚本/摘要并登记单位/分母；不可据目录推结论。 |
| `EXP-V31-DIAGNOSTICS` | 仅 `outputs/`。 | 映射至 Wave/问题 ID，登记产物身份。 |
| `EXP-V31-HARVEST` | 收菜状态、日志、总战报。 | 登记为运行批次/数据采集收据，不作为独立模型实验。 |
| `EXP-V31-PIPELINE` | 仅 `outputs/`。 | 关联管线验证 Question，先核对有无源代码及输入 SHA。 |
| `EXP-V31-WAVE1` | 仅 `outputs/`。 | 关联 Wave 1 原计划，登记输出清单后归并。 |
| `EXP-V31-WAVE1B` | 仅 `outputs/`。 | 关联 Wave 1B，保留独立样本与结论边界。 |
| `EXP-V31-ZERO-RETRAIN` | 仅 `outputs/`。 | 登记为零训练诊断并指出所用冻结 OOF 身份。 |
| `EXP-V31-derived-nb-fix` | 仅主仓有 `datasets/`、`outputs/`。 | V4 树不存在；主仓产物先核内容/引用，登记后按 D05 保护，不迁移或清理。 |
| `EXP-V32-LUPI-PROBE` | 仅 `outputs/`。 | 关联 LUPI Question，补探针层级和正式验证限制。 |
| `EXP-V32-P04-CLEAN-VERIFY` | P0-4 报告、脚本、feature diff 与 parquet。 | 登记为时点泄漏修复对拍，保留 36 窗/资产版本引用。 |
| `EXP-V32-W2-SCREEN` | Early/Live raw replay 与 season-frozen Early 目录。 | 登记 L2 快筛及配对基线，不将屏幕结果当正式验证。 |
| `EXP-V33-AUDIT` | 排雷报告、脚本、影响计数 CSV。 | 关联正确性 Question，报告与修复证据分开挂账。 |
| `EXP-V33-CAT-DECAY` | 衰减 CSV 和 slices 子目录。 | 补源报告/窗口及数据指纹；目前只能列资产未知。 |
| `EXP-V33-DIAG` | 诊断报告及 JSON 摘要。 | 登记为诊断批次，拆开诊断和正式效果结论。 |
| `EXP-V33-F2-F5-L3-PK` | L3 指标 CSV、V32/V33 对照资产。 | 登记报告入口及 OOF 身份，写明产品/时钟范围。 |
| `EXP-V33-M2-CLEAN` | 六联赛 clean pool 报告、脚本、测试、双 seed OOF 和运行目录。 | 登记为独立 L3 候选；确认原始报告和样本签名后纳入 M3 查重。 |
| `EXP-V33-M2-FULL20` | 六联赛 20 玩法报告、脚本/测试、数据和 OOF。 | 单 seed 摸底应标快筛；登记 22/23 冷启动与 26/27 只读口径。 |
| `EXP-V33-MEMBER-BOARD` | 标定报告、meta、CSV 与运行脚本。 | 归到产品展示/分层校准 Question，和纯预测实验分开。 |
| `EXP-V33-ODDS-SHIFT` | 多份 36 窗报告、脚本、RawOOF 与缓存目录。 | 登记主报告及所有子运行；保护原始 OOF 并明确 seed/时钟身份。 |
| `EXP-V33-RETRAIN-CADENCE-FINAL` | cadence 报告、评估表及脚本。 | 合并到历史 cadence Question，标明使用完整月窗或子窗。 |
| `EXP-V33-SECONDARY-CORNER` | 次级联赛报告、脚本、数据/OOF/评估 CSV。 | 登记为次级联赛角球假设；与五大产品结论隔离。 |
| `EXP-V34-DRIFT` | 多个报告、脚本、parquet、单元测试。 | 拆成独立方向/反转/二阶段问题，并绑定 26/27 暴露边界。 |
| `EXP-V34-E1-CARD-ATTRIB` | 牌盘归因报告、脚本、OOF。 | 登记 M/F/M+F 三层归因，声明 3 玩法和 30 窗 scope。 |
| `EXP-V34-E2-CONTRACT` | 四臂报告、脚本、预测 parquet。 | 登记预先锁定对照 A vs D；将其他臂作为机制拆解。 |
| `EXP-V34-HEALTH-AUDIT` | 健康体检报告、脚本、S1 JSON。 | 登记为覆盖/健康审计而非单一预测实验。 |
| `EXP-V40-CARD-COUNT` | V4.0 牌数报告、完整模拟报告与脚本。 | 登记为分布模型挑战者；保留主报告与全流程模拟的不同协议。 |

未入账目录共同处置边界：只登记报告/路径/哈希/依赖关系，不改目录、不删资产；只有 `outputs/` 的目录先标 `UNKNOWN`，等资产负责人补齐来源再归并。

## 三、13 类已知缺陷到永久回归测试映射（D27 / K01）

状态按“是否有直接覆盖所列失效边界的可执行测试函数”判断；PARTIAL 表示有相邻合同测试但未注入完整故障条件。函数名按当前 `tests/` 源码精确摘录，未运行。

| # | 缺陷类别 | 当前测试函数及文件 | 状态 | 精确缺口 |
|---:|---|---|---|---|
| 1 | Early 误用晚盘/未来赔率 | `tests/test_early1900_builder_and_train_guards.py::test_early1900_builder_blocks_closing_corner_asian_leakage`；`tests/test_v32_new_features.py::test_extract_opening_multi_ignores_closing_and_inplay`；`tests/test_multi_odds_and_titan_early.py::test_titan_corner_uses_open_early_and_close_live_only` | PARTIAL | 覆盖 opening/closing 与 closing-corner-asian 已知污染；仍需在五线 Early 完整构建器上对“缺早盘报价→注入未来报价”做逐市场不变性测试。 |
| 2 | ZC 未来滚存穿越 | `tests/test_v4_invariants.py::test_k01_1_future_rollover_cannot_change_current_issue_input` | COVERED | 检查未来开奖滚存变更不影响当前期，且已开奖滚存仍可用于后续期，边界正反例俱全。 |
| 3 | 全场/附加赛结算混用；全场应按 90 分钟常规时间 | `tests/test_v4_invariants.py::test_k01_2_settlement_uses_regulation_time_fields_only`；`tests/test_v4_policy.py::test_ww_selection_and_90_minute_settlement`；`tests/test_v4_policy.py::test_jc_tickets_and_90_minute_settlement`；`tests/test_v4_policy.py::test_common_market_settlement_delegates_90_minute_contract` | PARTIAL | common market 仅用含附加赛/点球差异的比分字段做恒等性检查；WW/JC 使用已截断比分值，ZC 只测官方结果命中，尚未逐线注入 ET/点球结果证明被忽略。 |
| 4 | 连黑按分数返回顺序而非时间排序 | `tests/test_v35_research_reset_contracts.py::test_t06_chronological_streak_matches_eval_benchmark_contract`；`tests/test_p1a_daily_eval_live.py::test_risk_uses_kickoff_order_and_aggregates_simultaneous_results`；`tests/test_v32_astra_core_fixes.py::test_mc_permutation_drops_nan_and_losing_streak_ignores_walks` | COVERED | 明确与 benchmark 的 chronological streak 合同对齐，并有同开球时间聚合及走盘处理边界。 |
| 5 | 走盘、纯 unit、实水、连亏日被混为同一口径 | `tests/test_v4_invariants.py::test_k01_3_unit_water_pnl_roi_and_losing_days_are_separate`；`tests/test_v32_clean_house_fixes.py::test_w05_settlement_scales_pnl_by_stake_units`；`tests/test_v32_astra_core_fixes.py::test_mc_permutation_drops_nan_and_losing_streak_ignores_walks` | COVERED | 合成面板直接区分纯 unit 日级净额与实水亏损日，并单测走盘/单位仓位。 |
| 6 | ROI 与 unit 分母混用 | `tests/test_v4_invariants.py::test_k01_3_unit_water_pnl_roi_and_losing_days_are_separate`；`tests/test_p1a_daily_eval_live.py::test_roi_bootstrap_uses_summed_pnl_and_stake_per_resampled_week` | COVERED | 单测按总实水 PnL/总 stake 得 ROI，并按整周总 PnL/总 stake 重抽；未覆盖 ledger 历史混合列的反序列化，但指标分母不变量已有覆盖。 |
| 7 | Windows uint32 大 ID 溢出 | `tests/test_v4_invariants.py::test_k01_4_uint32_boundary_ids_survive_merge_and_isin`；`tests/test_v2_core.py::test_fixture_ids_keep_int64_and_fingerprint_hashes_values_and_order` | COVERED | 明确取 `2**31+12345` 与 `2**32-1`，要求 `int64` 且 merge/isin 不丢匹配。 |
| 8 | 缺失决策时点静默退回 `kickoff-3h` | `tests/test_v31_audit_fixes_core.py::test_strict_quote_rejects_future_and_stale_times_and_uses_alt_time`；`tests/test_p2b_common_live.py::test_odds_gate_rejects_missing_or_future_quote_time`；`tests/test_multi_odds_and_titan_early.py::test_08_bjt_live_decision_does_not_infer_early_track` | PARTIAL | 现有测试拒绝缺失/未来报价时间、禁止错误轨道推断；未直接断言 Early `decision_at=None` 时必须拒绝且不得构造 `kickoff-3h`。`DECISIONS.md` 静态审计明确该 fallback 仍待动态验证。 |
| 9 | 开放赛季 26/27 泄露进调参 | `tests/test_v4_policy.py::test_open_season_is_rejected`；`tests/test_v4_manifest.py::test_exposed_2627_tuning_season_cannot_be_promoted`；`tests/test_v35_research_reset_contracts.py::test_t08_tampering_ref_2627_labels_never_changes_dev_decision_hash` | COVERED | 策略/manifest 晋级门禁拒绝开放季，且变更参考季标签不得改变 Dev 决策哈希。 |
| 10 | Early 推算角进入正式候选 | `tests/test_v4_policy.py::test_early_matches_selector_and_split_contract`；`tests/test_v35_research_reset_contracts.py::test_t01_early_drop_derived_corner_before_match_competition`；`tests/test_v31_audit_fixes_core.py::test_derived_quote_is_never_official_by_default_and_peer_nan_stays_unknown` | COVERED | 精确覆盖推算角资格排除及其不得先占同场正式单位置。 |
| 11 | Live 客角补漏挤掉主单 | `tests/test_v4_policy.py::test_live_corner_floor_only_fills_empty_match` | COVERED | 合成同场主单与客角补漏并存，断言主单保留、补漏只填空场。 |
| 12 | SYNC01 同键修订被跳过 | `tests/test_sync_cloud_delta.py::test_merge_is_idempotent_and_does_not_replace_settlement`；`tests/test_property_ops_invariants.py::test_stale_export_never_overrides_db_revised_scores_property`；`tests/test_v2_core.py::test_incremental_plan_covers_append_revision_and_out_of_order_insert` | PARTIAL | 当前 merge 测试证明旧 settlement 不被覆盖、幂等与旧导出不覆盖新赛果；没有同键较新 revision 到达时被接受、旧 revision 不回滚、失败重试不断档的端到端同步回归。MASTER_PLAN 将此列待验证建议，非已证实生产损失。 |
| 13 | WW/JC 缺来源数据时静默归零/空产物 | `tests/test_v35_s0_and_heads_isolation.py::test_fault_injection_missing_jc_or_ww_bundle_zero_blast_radius`；`tests/test_v35_s0_and_heads_isolation.py::test_local_auto_refresh_independent_ww_and_jc_retries` | MISSING | 这些函数测试的是模型包缺失的隔离与独立重试，不是 WW/JC 上游数据源缺失时禁止返回 0/空票。`tests/test_sync_sporttery_zc.py::test_best_effort_returns_zero_on_network_error` 只覆盖 ZC 网络降级，不能充作 WW/JC 回归。 |

## 四、账本与目录审计建议

- 75 行 ledger 都有可读指针，但重复实验别名、共享父目录与“summary 指向其他 experiment 目录”的记录，使物理目录对账不可靠；补充规范目录映射列或在 `artifacts_path` 中逐条写清父目录与 run_id。
- `INCUMBENT`、`SHADOW_ELIGIBLE` 和 `ADR_CLOSED` 行仍应同时保存研究结论 scope、评测层（裸预测/冻结策略/公平适配）、运行资产身份；这些状态不应被自动解释成 D07=A。
- P0/关键复验首选 QD01、TGT/COV/WIN、OD02/03/09 与 K01；历史 26/27 用途按决策文件定位为开放季压测/参考，不能回流调参。未来赔率、ZC 截售、缺失时点三类因果边界需用同一合法 Decision Context 做注入式回归。
- 对 30/29 个未入账目录建立登记/归并关系即可；清理、迁移、覆盖缓存不属于本次授权。
- 本次仅写入本报告；状态核对还显示 `v4/HANDOFF.md` 修改、数据目录 cache 未跟踪项，以及并行任务产物 `v4/evidence/20261219_m06_production_aa.md` 与 `v4/evidence/20261219_m0_physical_assets_and_h06.md`。这些其他路径均未由本任务修改。
