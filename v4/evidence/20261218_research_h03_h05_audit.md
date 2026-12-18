# M0.2-C 历史研究收口与缺陷审计报告（H03–H05 / K01 / H08 初稿）

审计范围：只读检查 `research/ledger.csv`、生成账本、模型全景、根 `HANDOFF.md`、ADR-001–ADR-008、`v4/DECISIONS.md`、`v4/MASTER_PLAN.md` 与 `tests/` 文件名/测试内容。未改仓库文件、未写 SQLite、未运行训练或测试。评级所用原始实验摘要路径均可定位（75/75）；本轮未逐一打开 75 份原始实验报告或复算实验，因此表内 A–E 是基于账本登记与指定决策文档的审慎初评，不等同于独立复现验收。`evidence_grade` 的 E0–E3 是账本自有等级，不直接映射为 D07 的 A–E。

## 1. 总账规模与问题归并

- CSV 共 **76 行**（含表头），**75 条实验记录**；`docs/generated/research_ledger.md` 同样列出逐条登记，不能替代原报告或复现回执。
- 逐记录按最贴近的研究问题给一个主 Q 编号（计数合计 75；同一运行可能跨多个问题，表内主归并为便于统计）。此为审计索引，不是用户确认的最终 Question 主数据；MASTER_PLAN §15 明确说 Q001–Q024 暂定，且要求核原报告。

| 主 Q 编号 | 记录数 |
|---|---:|
| Q001 | 5 |
| Q002 | 4 |
| Q003 | 2 |
| Q004 | 3 |
| Q005 | 1 |
| Q006 | 1 |
| Q007 | 1 |
| Q008 | 3 |
| Q009 | 2 |
| Q010 | 2 |
| Q011 | 1 |
| Q012 | 5 |
| Q013 | 1 |
| Q015 | 1 |
| Q016 | 4 |
| Q017 | 3 |
| Q018 | 1 |
| Q019 | 2 |
| Q020 | 5 |
| Q022 | 2 |
| Q023 | 24 |
| Q024 | 2 |

**未覆盖的新研究问题：** 未发现必须新增 Q025 的证据。75 条可以暂归至 Q001–Q024；但实验范围、变量、证据均需逐份原报告核对，尤其工程/审计记录与扩展产品线的主 Q 暂归可能需要拆分。此处“未发现”只表示账本与指定文档范围内无明显无法容纳的主题。

D07 初评分布：B=49；C=18；D=6；E=2。A=0 并非宣称没有好结果，而是本轮未独立检查每条运行身份、原始数据与可复现资产，不给 A 级。

## 2. 逐条实验证据评级与 D30 处置（75 条）

scope 使用账本 `lane` 映射：`big5_early`→Early，`big5_live`→Live，`big5_dual_or_multi`→Early/Live，WW/JC/ZC lane 映射对应产品；engineering 或审计范围映射为五线。评级理由仅描述登记可支持的判断；K建议不覆盖 ADR 限制。

| exp_id | Q编号 | scope | 历史状态（登记） | D07 | 评级理由 | D30 建议 |
|---|---|---|---|---|---|---|
| `2026-11-29_audit_features` | Q001 | Early | inconclusive; run=; data=PARTIAL; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `2026-11-29_cadence_decay` | Q007 | Early | invalidated; run=; data=INVALID; production=RETIRED | **E** | 账本明确标记 invalidated；对应历史证据因协议/数据/证据问题失效，不作为效果比较证据。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `2026-11-29_challenger_pk` | Q004 | Early | invalidated; run=; data=INVALID; production=RETIRED | **E** | 账本明确标记 invalidated；对应历史证据因协议/数据/证据问题失效，不作为效果比较证据。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `2026-11-29_components` | Q001 | Early | inconclusive; run=; data=PARTIAL; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `2026-11-29_market_ablation_4groups` | Q001 | Early | inconclusive; run=; data=PARTIAL; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `2026-11-29_season_scope` | Q006 | Early | inconclusive; run=; data=PARTIAL; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `ENGINE-001_lossless_speed` | Q022 | Early/Live/WW/JC/ZC | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01/K06：若是已证实缺陷则转永久回归；纯工程实现按身份等价迁移，重复项归档。 |
| `EXP-P5-01_strategies` | Q012 | Early/Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P5-02_early_vs_live_cadence` | Q008 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P5-03_ablations` | Q001 | Early | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P5-04_dist_challenger` | Q004 | Early/Live | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P6-01_deep_features` | Q001 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P6-02_v25_monthly_pk` | Q023 | Early | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P6-03_water_skew_ablation` | Q002 | Early/Live | inconclusive; run=completed; data=PARTIAL; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P6-04_v26_combo_verify` | Q023 | Early/Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P7-01` | Q023 | Early/Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P7-02` | Q023 | Early | rejected; run=completed; data=PARTIAL; production=RETIRED | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P7-03` | Q023 | Early/Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-P7-04` | Q023 | Early/Live | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-P7-05` | Q023 | Early/Live | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V30-upgrade-verify` | Q023 | Early/Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V30-live-ab` | Q023 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V30-early-dewater` | Q002 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-JC-v1` | Q019 | WW | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-ZC-v1` | Q020 | ZC | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-ZC-v2` | Q020 | ZC | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V31-WAVE2-BASELINE` | Q023 | Early | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V31-WAVE3-CARDS` | Q023 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V31-WAVE4-PK` | Q023 | Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V32-W1-BASELINE` | Q023 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-RETRAIN-CADENCE` | Q008 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-FAST-LAB` | Q023 | Live | supported; run=completed; data=VALID; production=RETIRED | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-L2-COMBO` | Q023 | Live | supported; run=completed; data=VALID; production=RETIRED | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-L3-PK` | Q023 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-L3-EARLY-D991` | Q023 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-W4-STRATEGY` | Q012 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V32-W05-CALENDAR` | Q023 | Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V33-OVERNIGHT` | Q023 | Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V33-STRATEGY-LAB` | Q012 | Early/Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V33-FAST-LAB` | Q023 | Live | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V33-PROB-HEAD` | Q010 | Early/Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V33-C0-C1` | Q022 | Early/Live/WW/JC/ZC | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01/K06：若是已证实缺陷则转永久回归；纯工程实现按身份等价迁移，重复项归档。 |
| `EXP-WW-V33-WIN-DD` | Q018 | WW | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-JC-V33-M2-FULLFEAT` | Q016 | JC | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-ZC-V33-RJ9` | Q020 | ZC | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-JC-V33-TTG` | Q019 | WW | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V33-WATER-GATE` | Q002 | Early/Live | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `EXP-ZC-V33-SFC14-BUDGET` | Q020 | ZC | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **D** | 来源/数据身份登记为旧绑定缺失或无效；不能由登记结果还原同协议运行，按不可复现证据处理。 | K06：归档/合并失效旧实现或证据，保留来源；不可据此晋级。 |
| `EXP-V33-CLEAN-REBASE` | Q023 | Early | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-T2-ZPEN-DRIFT-ABLATION` | Q011 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-T2-H0F2-LINEFIX` | Q010 | Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-T3-ADDONS-AUDIT` | Q024 | ZC | descriptive_only; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-T3-ENSEMBLE-WEIGHTS` | Q009 | Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-T3-HPARAM-FAMILIES` | Q005 | Live | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-T3-V34-FUSION` | Q009 | Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-T3-SKEW-ROBUSTNESS` | Q002 | Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-T3-J1-CLOSING-SIGMA` | Q017 | Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V34-NORTHSTAR-VERIFY` | Q017 | Live | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K03：现役/候选能力先等价迁移并建立 V4 基线；影子候选仍须另行验收。 |
| `EXP-V34-J1-SIGMA-BRACKET` | Q017 | Live | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K03：现役/候选能力先等价迁移并建立 V4 基线；影子候选仍须另行验收。 |
| `EXP-V34-V32-CANONICAL-AUDIT` | Q023 | Live | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01：已登记缺陷/数据因果风险转永久回归；相关效果假设另按 Q 编号重验。 |
| `EXP-V34-CROSS-MARKET-L1` | Q015 | WW | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V34-OPPORTUNITY-GATE` | Q012 | Live | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01：已登记缺陷/数据因果风险转永久回归；相关效果假设另按 Q 编号重验。 |
| `EXP-V34-AWAY-CORNER-FLOOR` | Q013 | Live | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K03：现役/候选能力先等价迁移并建立 V4 基线；影子候选仍须另行验收。 |
| `EXP-V34-M2-EXPLORE` | Q016 | Early/Live | supported; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V34-M2-L3` | Q016 | Early | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-ZC-V34-55F-SWAP` | Q020 | ZC | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01：已登记缺陷/数据因果风险转永久回归；相关效果假设另按 Q 编号重验。 |
| `EXP-V34-EARLY-VOLUME` | Q012 | Early | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V35-CATBOOST-AUDIT` | Q004 | Early/Live/WW/JC/ZC | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01/K06：若是已证实缺陷则转永久回归；纯工程实现按身份等价迁移，重复项归档。 |
| `EXP-V35-ZERO-RETRAIN-PROBES` | Q008 | Live | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V35-P1-L1C` | Q003 | Live | rejected; run=completed; data=VALID; production=RETIRED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V35-VIEW-SLIM` | Q003 | Live | supported; run=completed; data=VALID; production=SHADOW_ELIGIBLE | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K03：现役/候选能力先等价迁移并建立 V4 基线；影子候选仍须另行验收。 |
| `EXP-V34-ADDON-DENOISE` | Q024 | JC | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K03：现役/候选能力先等价迁移并建立 V4 基线；影子候选仍须另行验收。 |
| `EXP-V35-W12-POLICY-AUDIT` | Q023 | Early | inconclusive; run=completed; data=VALID; production=RESEARCH_ONLY | **C** | 账本登记为描述性、快筛或结论未定；当前材料不足以确认完整协议和独立复现，故仅作候选/反证。 | K05：作为有价值历史假设，按新协议重验。 |
| `EXP-V35-M1M2-POLICY-AUDIT` | Q016 | Live | rejected; run=completed; data=VALID; production=ADR_CLOSED | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K04：历史参数/否决仅作先验，按新数据与协议条件重验；ADR 关闭项先满足重启条件。 |
| `EXP-V35-RESEARCH-RESET` | Q023 | Early/Live/WW/JC/ZC | supported; run=completed; data=VALID; production=INCUMBENT | **B** | 账本标为 verified_clean、VALID、completed 且有结论；因本审计未逐份重放原始报告，评级保守为 B（登记级支持）。 | K01：已登记缺陷/数据因果风险转永久回归；相关效果假设另按 Q 编号重验。 |

评级解释：B 代表账本内有完整性/有效性登记和明确裁决，但本轮未逐项复核原始报告；C 代表描述/快筛/不确定或非晋级证据；D 代表登记为 legacy_unbound 或数据 INVALID；E 代表明确 invalidated 的历史证据。否定性结论仍可作为反证或研究假设，不因 E/D 自动否决其假设本身（D07、D131）。

## 3. K01 已证实缺陷到 D27 回归测试映射

| 历史缺陷/不变量 | 证据来源状态 | 当前测试覆盖（只按文件/测试内容核查） | 结论 |
|---|---|---|---|
| 因果泄露：早盘误用晚盘/未来报价；历史序列未来行或未成熟样本改变既有结果 | 已修复/多项旧实验重验；根 HANDOFF §3、全景与 V4 D38/CLK04–05、D95 | `test_early1900_builder_and_train_guards.py`、`test_v32_new_features.py`、`test_v33_prob_head.py`、`test_v40_card_count.py`、`test_context_align.py`、`test_v4_contracts.py` | 有覆盖；需注意是否每个产品/时钟都有边界不变量，历史报告级复现不等同于这些单测。 |
| 未来滚存穿越导致 ZC 结论反转（614/833 期日期重叠、125 期带滚存） | ADR-005 §4 / 全景已记已证实；EXP-ZC-V2、ZC-V34-55F-SWAP | `test_v35_research_reset_contracts.py`（结算/历史评估契约）及 `test_settlement.py`（结算基础）；未见按“相邻期截售时上期开奖尚未开奖”命名的专门测试 | **MISSING 专项回归**：需要固定期序/停售时点/滚存可用时间，确认注入未来滚存不改变本期选号与结论。 |
| 结算口径：比分只按 90 分钟；走盘与整盘结果、ZC派奖奖金与基础奖拆账 | ADR-005 §4、根 HANDOFF 与 D07 业务硬规则 | `test_settlement.py`、`test_v35_research_reset_contracts.py`、`test_web_studio_v2.py`（展示结算字段） | 基础结算覆盖；需补“加时比分不改变90分钟结算”和历史派奖覆盖是否写进核心结算测试的确认，当前文件名层面为 **MISSING 专项证据**。 |
| 连黑/连亏排序错误：未按 kickoff 时间排序；将走盘跳过口径混为主连黑；把实水连亏日误作纯 unit 连亏日 | 根 HANDOFF §2、全景 §96；RESEARCH-RESET 登记修复 6 vs 8 | `test_v35_research_reset_contracts.py::test_t06_chronological_streak_matches_eval_benchmark_contract`、`test_eval_benchmark.py`、`test_strategy_replay.py` | 覆盖；标准连黑按 chronologic 排序与 push 口径区分。 |
| ROI/收益混用：港水 ROI 与纯 unit、不同下注分母/注数或 `r5_unit` 单位混算 | 根 HANDOFF 评估北极星与全景；RESEARCH-RESET 修正 r5_unit 单位 | `test_v35_research_reset_contracts.py`（风控收据必填及指标契约）、`test_eval_benchmark.py`、`test_strategy_replay.py` | 部分覆盖；未见能强制区分纯 unit PnL / 实水 PnL / HK ROI 分母的明确专项测试名称，故标 **MISSING 专项不变量**。 |
| Windows 大 ID 溢出：`match_id`/`fixture_id` 经默认 int32 变负导致 merge/isin 漏匹配 | 根 HANDOFF §3 / 根规则强制 int64；V35 测试样例出现 >2^31 数值 | `test_v35_core_refactor_suite.py`、`test_v35_research_reset_contracts.py`、`test_audit_data.py` | 有大 ID 样例和整数身份覆盖；未确认单测直接断言 uint32 上界值在 Windows/Pandas 转换与 join 后稳定，建议补明确 `2^31`/`2^32−1` 边界；现标 **MISSING 边界专项**。 |
| 时点回退：缺少决策时点静默退到 kickoff-3h / 以未来或 closing 报价补早盘 | D38/CLK04–05、D95；早盘19:00真切片门禁 | `test_early1900_builder_and_train_guards.py`、`test_p1b_guards_timegate.py`、`test_schedule_boundaries_and_timing.py`、`test_v4_contracts.py` | 有覆盖；本轮只读未逐项证明 coverage 全面包含“缺时点 fail-closed”每条路径。 |
| 评估分母/未来参考集污染：开放季或 holdout 影响拟合、策略/阈值选择 | MASTER_PLAN HP05/HP07、D131；V35 RESET | `test_v4_adapt.py`、`test_v35_research_reset_contracts.py`、`test_v4_contracts.py` | 有覆盖；V4 HANDOFF 记载恶意参考季与季列表拒绝的验证。 |

测试审查边界：以上确认的是现有测试文件中可见的回归意图，不代表本轮运行通过；按只读要求没有运行测试。历史某一实验错误若只在归档中纠正、没有上述不变量断言，需在 H03–H05 收口时补测，不以修复提交或文档叙述替代 D27 自动回归。

## 4. M3 重验优先级队列（H08 初稿）与 ADR 红线

“M3”按 V4 里程碑 M3（D166/167）理解：新协议研究；下列是提案队列，不是训练授权。先完成 M0–M2 依赖、数据/结算/时点正确性与新基线，MASTER_PLAN §9、D132/D167 的顺序优先。

### P0：正确性、数据与基线必验

- Q023 / Q007 / Q008：真实 19:00 重建、扩展线上与历史重建逐键 A/A、赛后脏 tick 注入、三时钟及决策时点永久测试；需依赖干净补库和 26/27 隔离。ADR-001/006 的 2026–27 已看轮次不得调参；ADR-008 只授权离线 V4。
- Q020/Q021：ZC 截止时点、真实派奖/基础奖金拆账、上期开奖与本期截售时序回归；重验预算/命中率前先通过无未来滚存数据合同。历史 14 场滚存冲刺与避空开结论受 ADR-005 永久否决，重开须用户显式解除。
- Q022/Q023：实验运行身份、双账本、ROI/纯 unit/连黑分母、Int64 ID、数据快照、时钟和窗口收据；若有已证实错误，先补 D27 K01 测试后再迁移。
- 新基线：五产品逐线等价迁移及 90 分钟结算、North-Star 分产品指标。ADR-001 北极星顺序“准确性→稳定性→收益护栏”；ADR-008 禁止平行生产配置/双裁决，未经授权不切生产。

### P1：有现役价值或明确依赖的核心重验

- Q003/Q006/Q007/Q008/Q009/Q017：4 视角瘦身、历史窗口/衰减、真实重训周期、融合及真实 T-20 对 J1。先共同新协议基线；保留 V3.4 现役对照，`26/27` 只作描述性压力参考。ADR-006/007 的五大与 M2 权重隔离、现役头边界持续生效。
- Q018/Q019/Q020/Q024：WW/JC/ZC 及本地 TM 等依赖的等价迁移与缺数/降级；WW CatBoost 组件仅其现役扩展线合法，JC 独立纯线性头，ZC 独立轻插件。ADR-007 明确禁止把 WW_ens 概率喂给 JC；ADR-005 的荷乙永久排除仍有效。
- Q011/Q012/Q013/Q014：zpen、策略补漏、水位护栏按产品门禁复核；不得用单一 ROI 排名替代命中/稳定性。ADR-003 隔离信号与执行，ADR-004 不把旧阈值跨配方继承。

### P2：潜在增益，先低自由度代表性筛选

- Q001/Q002/Q004/Q005/Q010/Q015/Q016：特征消融、水位特征、模型族/超参、校准、跨市场及 M2 局部外推，按 D136 代表性筛选→局部替换→完整融合→必要交互；快筛不可单独永久否决。
- Q015 跨市场候选中，历史“球让→球队角球”在后续置换未显著（p=0.194），大小球→反向大小牌仅 Dev 显著且 26/27 反转；只保留研究假设，不升主特征。
- ADR 限制/永久禁令：M1+M2 联合训练补五大（EXP-V34-M2-L3）、五大 CatBoost/HPO、神经网络/硬共享底座、WW→JC 概率输入、M2 主任/TTG/HAFU、荷乙、跨庄择优 X1、A1/A2 扩量与同品类代数投影等按根 HANDOFF §3 与 ADR-005/006/007 维持关闭；D131 允许旧研究在新条件下重验，但任何解除 ADR/永久业务禁令必须用户显式确认。

## 审计结论与限制

- 主账本可按 Q001–Q024 完成 75 条暂定归并；没有足够证据新增问题编号。
- 账本 E0–E3 与 D07 A–E 是不同字段体系；大量历史结果仍需读取原报告并核对复现资产，B/C/D/E 初评不能当作 V4 晋级结论。
- K01 已证实缺陷的测试覆盖有基础，但 ZC 未来滚存、纯 unit/实水 ROI 分母及 Windows 2^31–2^32 ID 边界仍需专门不变量断言或确认现有测试已覆盖。
- M3 队列受 D131、D132、D166–D170 与 ADR-001/005/006/007/008 约束；方案只提供排期，不代表训练、生产或解禁授权。

