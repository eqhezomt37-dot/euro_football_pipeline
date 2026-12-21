# V4 接手：历史清算完成，先收敛公共合同

这是 V4 **当前状态的唯一入口**（2026-12-21，Phase 2）。先读[根规则](../AGENTS.md)、[V4 规则](AGENTS.md)；路线见[总计划](MASTER_PLAN.md)，验收见[执行手册](EXECUTION_PLAN.md)，约束见[决策](DECISIONS.md)，实现边界见[架构](ARCHITECTURE.md)。[研究结论](FINDINGS.md)回答“还能用哪条发现”，[证据索引](evidence/README.md)回答“原始收据在哪里”。原文中的 PASS、锁定或淘汰均须按适用范围解释。

**唯一当前下一步：M1 可信研究合同与公共基础设施收敛 → M2 Champion Base P1 逐线账本复刻。** M0 历史清算与资产盘点的**文档归类**已完成，不代表缺失数据已补齐，更不代表真实验收完成。现役 V3.4、`main`、`active.json` 及生产部署冻结；旧 M3.11 冻结卡 **HOLD**，M4 暂停。不新建 `m3_13+` runner，不在本轮训练、合入或切流。

## 还有哪些问题挡住哪种结论

| 旧节点 | 当前限制 | 解除条件 |
| --- | --- | --- |
| M0.06 生产 A/A | Early 47 条结算复算一致，但无完整同波次候选；Live 缺同源候选、决策及结算；WW 2 单、JC 1 票、ZC 26183 仅是局部档案，不能补齐 26182。 | 按独立销售日、波次和来源保存全候选、资格、排序、最终选择、成熟结算及版本；逐键重放不得反推输入。[生产回放记录](evidence/20261219_m06_production_aa.md) |
| M0.08 时点与历史源 | 历史覆盖矩阵不是逐行可用证明；仅有开球后 150 分钟下限不等于实证成熟。 | 区分真实到达/修订时刻、代理与历史外部例外；同键核对合法报价、特征和成熟标签，缺证保留未知。[联键矩阵](evidence/20261220_dev_join_matrix.md) / [时点审计](evidence/20261220_feature_asof_audit.md) |
| M1 公共合同 | 冻结窗回放、公式手算和缓存校验各有收据，但不能代替五线全候选与真实产品尺度的对账。 | 以一套 [eval_protocol](eval_protocol.py) / [executor](executor.py) / [manifest](manifest.py) / [replay](replay.py) 核对同键分母、结算单位、时间边界、资产身份与复用条件；五线独立准入。[公式字典](evidence/20261220_m101_formula_dict.md) / [旧 36 窗集成](evidence/20261220_m2_pre_m3_closure.md) |
| 旧 M2.06 / M2.10 | 六个全场原生盘的精简统一表不是完整 ALL_20；局部算子、合成用例或配置通过，不是全链路退出。 | 对照冻结名单，按原生/派生、半全场、方向和报价身份做差集；分别复核策略、结算、五线全链收据。[池子核查](evidence/20261220_p0_reconciliation_and_step1_t20.md) |

## Champion Base：五线本机资产与验收缺口

P1 从冻结分数/OOF 和**真实策略输入**复刻候选、单/票/期、结算账；P2 从冻结训练底表按独立配方重建预测并回接 P1；P3 从源档案按决策时点完整回放。以下是主会话本机盘点，不是此次云端加载验证：[现役指针](../model/registry/deployments/active.json)对应 6 个锁包及 `prob_head_path` 已报齐，全量文件身份和逐键数值仍由本机验收。历史复刻与因果修正分成两套账，而不是两个工程。

| 产品（独立配方） | P1：冻结预测 → 账本 | P2：底表 → 预测 | P3：源档 → 决策 |
| --- | --- | --- | --- |
| Big5 Early | 有 36 窗 / 72 parquet RawOOF、S-tier sidecar；先复算历史筛选，已选单不补完整生产候选。 | 有冻结训练表，待按旧配方重建并比原分与 P1。 | 分开记录 18:55 触发/19:00 计划、历史代理与可证时点；缺真实波次不算生产 A/A。 |
| Big5 Live | 同样有独立 36 窗 / 72 parquet、S-tier sidecar；先在原 J1 对照复刻，不拿真 T-20 替换。 | 有冻结训练表，待逐窗核 frozen score、现役 zpen/资格顺序及客角补漏。 | 另记真 T-20 的同线、同源、可用时间；历史 closing 代理与因果纠正不可混账。 |
| WW | 有 `EXP-V34-ADDON-DENOISE/denoise_oof.parquet`；补齐当期胜/真双平候选、合法价与所选票键。 | `model/artifacts/datasets/` 缺冻结训练底表；由 [predict_addons.py](../model/pipelines/predict_addons.py) 导出独立 55F 七档输入。 | 补开奖、售前来源快照与版本，按销售日复刻。 |
| JC 2×1 | 同一 denoise OOF 不等于选单输入；缺 Rule B 的 HAD/HHAD 售前赔率与组票上下文，补齐后按整票实赔及日回撤核对。 | 同目录缺冻结训练底表；按 [JC 独立头](../model/heads/jc.py) 导出冻结 55F 七档输入。 | 补同一截点在售场次、取消规则与官方结算，不能拿赛后价回填。 |
| ZC 任9/任14 | 有 `EXP-ZC-V33/m1_v2_lin_l2_120_oof.parquet`；按期补齐截售、场序、冻结预算、复式注数及官方浮动奖金。 | 同目录缺冻结训练底表；按 [zc_features](../model/pipelines/predict_addons.py) 导出独立 5F 输入。 | 还原各期截售时点与公布顺序，未来滚存隔离；缺奖不记零。 |

- **Big5 Live 历史锚点**：[V3.4 原报告](../research/experiments/EXP-V34-AWAY-CORNER-FLOOR/report.md)三季 Dev 450 + 583 + 349 = **1,382 单、不败率 64.54%、纯 +287.5u、实水 +153.15u、实水 DD 10.01u**（纯 DD 8.0u；26/27 不在分母）。总数相同不够，还要同键、同选单和同结算。Early 独立锚点见[冻结契约](contracts.py)；不用 Live 数值验收 Early。
- **收据要求**：本机先核输入来源/指针/哈希、销售日、候选和入选键、筛前/筛后分数及结算，逐窗列出不可比、缺失和漂移。冻结分数复算成功不是独立生产波次 A/A；不能用 OOF、代理价或不同期号补造生产记录。
- **边界**：Big5 Early / Live 独立；新研究用 ALL_20，不含 BTTS。Derived_Star 理论派生价可与真报价按约定合算实水，保留价格来源及分来源小计；不是成交回单。2026-27 永久为已暴露只读压测，禁止训练、校准、选参和晋级。历史基线不被该新研究口径反向改写。

## 后续位置，不是本轮开工指令

同一公共工程承载两个配置基座。M2 先做 Champion Base 的 P1 → P2 → P3，再登记版本化 Research Base；建议起点为 LightGBM + Logistic、因果审计后合法 Full、36M/1M、无衰减、等权，**待 M2 确认**。M3 才按 L0–L9 职责做单变量及少量有假设的交互；有限 Pareto 池可保留“局部有效，产品暂不采用”的候选，单次胜利不换研究标尺。M4 需另行独立终审、影子、授权及回滚。

本页替代[历史交接快照（cc5912c）](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/cc5912c940e5406b1a4618bcdf1bb5b9bf140da2/v4/HANDOFF.md)中的旧排程与状态。旧记录完整保留在该提交、[证据索引](evidence/README.md)和[实验台账](../research/ledger.csv)；线上现状仍以[现役交接](../HANDOFF.md)为准。
