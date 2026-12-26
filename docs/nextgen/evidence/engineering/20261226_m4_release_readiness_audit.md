# M4-PRE-L：V4 产品发布准备专项只读审计

- **审计日期**：2026-12-26
- **V4 基线**：`origin/refactor/v4-clean-architecture @ cec20cbafd594dcd32da29692b87088653e1b355`
- **生产对照**：`origin/main @ 6f711fa814115bd7f16d881609ac20e26499c61e`
- **执行来源**：Dot `GPT-6.2 Astra Ultra` 双轨只读源码审计（[dot_agent_l_report.md](../../../../artifacts/m3_mic/agent_l/dot_agent_l_report.md)）+ 本机 Agent M ECS 实时部署交叉核验
- **状态与总裁决**：**AUDIT_ONLY（零代码/生产修改）**；**M4 正式发布维持 `HOLD`**。科研 Champion 确定后不能原地替换模型直接上线，当前核心缺口是「严格同源同点输入、M0.06 五阶段全链路归档、发布内容指纹与幂等、以及逐线 Shadow 与 7 要素回滚实演」。

---

## 1. 工程基线与双分支差异核验（L2）

- **双分支一致文件**：`model/registry/deployments/active.json`、`code/app/cloud_scheduler.py`、`code/app/local_auto_refresh.py`、`model/registry/deployment.py`、`web_studio/app.py`。
- **双分支差异文件**：`model/pipelines/predict_daily.py`、`model/pipelines/predict_addons.py`、`model/features/early1900_builder.py`、`code/app/publish_to_modelscope.py`；V4 新增 `code/app/release/lane_pointers.py`（不在 `main`）。
- **现役部署实证（经 Agent M 直连深圳 ECS 只读核验）**：ECS 上的 `active.json`（SHA-256 `9fa28881...`）与 Big5 Early/Live、WW/JC/ZC 模型包均与 `main (6f711fa)` 一致；`shadow=null`；唯一旧 `rollback_target` 仅指向 V3.0 Early，不能充当五线独立回滚凭据。
- **CI 阻断（P1）**：当前 HEAD 的 GitHub CI 运行（run `51900309682`）因锁依赖缺 `pytest-xdist` 无法识别 `pytest.ini` 默认 `-n/--dist` 参数，返回 `exit 4` 未收集任何测试且跳过了文档检查。修法仅在 CI 补齐锁定 `xdist` 或覆盖 `addopts` 串行执行相同测试集，不降门禁。

---

## 2. M4 Release Readiness Matrix（L2–L8）

状态定义：`READY`（当前实证充分）、`PARTIAL`（部分实现或缺端到端实证）、`BLOCKED`（缺上线必需能力/证据）、`UNVERIFIED`（静态无法判真实运行）、`NOT_APPLICABLE`（该线不适用）。工时为净开发人日粗估，共用工作不重复相加。

| Domain | Item | Status | Code & Evidence (`file:line`) | Gap Summary | Priority | Bucket | Min Effort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | V3.4 锁包与部署身份 | READY (ECS 已核) / PARTIAL (回滚凭据) | `model/registry/deployments/active.json:55-100`; `model/registry/deployment.py:198-220`; Agent M `ecs_hashes.txt` | ECS 现役 5 线包与 `active.json` 已由 Agent M 核实与 `main` 一致；但旧 `rollback_target` 不覆盖五线独立回滚 | P0 | PRE_CHAMPION | 0.5d |
| L2 | M0–M4 合同与历史 Golden | PARTIAL | `docs/nextgen/ARCHITECTURE.md`; `HANDOFF.md:46-64`; `tests/test_v4_m2_baseline_lock.py:38-56` | 需备齐真实 P1/P2/P3 全窗收据与 `NEXTGEN_REQUIRE_M2_RECEIPTS=1`；历史代理与严格因果双账须分开 | P0 | PRE_CHAMPION | 0.5d |
| L2 | GitHub CI 架构门禁 | BLOCKED | `pytest.ini`; `.github/workflows/v4_architecture_gate.yml` | 锁依赖缺 `xdist` 致 `exit 4` 未收集测试且跳过文档检查 | P1 | PRE_CHAMPION | 0.5d |
| L3 | 数据源、频率与身份映射 | PARTIAL | `code/ingest/sync_presnap.py:321-404`; `sync_teams.py:254-289`; `sync_pitch_fixtures_and_officials.py:49-79` | 需实证源×联赛×市场×波次的 `last_success`/缺采/赛程修订与 `int64` 命名空间；球队/裁判别名未决不强配 | P0 | PRE_CHAMPION | 1d |
| L3 | 特征、滚动状态与 Schema | BLOCKED | `configs/research_base_v1.yaml:28-70`; `predict_daily.py:1435-1504`; `early1900_builder.py:704-747`; `multi_season_state.py:151-217` | 生产仍走 `v2` 特征路径，需逐键对账 Early 43 / Live 54 列顺序、dtype、缺失掩码与历史 state hash，消解 Early 14 列 kickoff 继承 | P0 | PRE_CHAMPION | 2–4d |
| L3 | 原生/派生、标签成熟与结算 | BLOCKED | `dataprep/clock.py:175-235`; `products/settlement.py:15-95`; `history_buffer.py:34-71` | 严格同点合法派生与来源分账；标签成熟须以真实可用时间而非仅 150m 地板核验 | P0 | PRE_CHAMPION | 同上合并 |
| L4 | Early 19:00 销售日与触发 | PARTIAL | `cloud_scheduler.py:67-108,277-321`; `local_auto_refresh.py:381-434`; `tests/test_schedule_boundaries_and_timing.py` | BJT 12:00 切日、18:55 触发/19:00 锚定已有；须将锚点/可用时间/执行时间分账，严守最后有效 Tick 沿用（不武断 24/48h 截断） | P0 | PRE_CHAMPION | 1–2d |
| L4 | Live 严格 `T-20` 与串行调度 | BLOCKED | `dataprep/clock.py:107-145,207-223`; `cloud_scheduler.py:616-649`; `local_auto_refresh.py:668-677,834-878` | 旧生产以采集后 `now` 当 as-of；须改为冻结赛程逐场 `T-20` 锚定、晚到不扩截点、已发不重发，并实测 2C2G 峰值 RSS 与错窗率 | P0 | PRE_CHAMPION | 1–3d |
| L5 | 冷加载、多种子与 LGBM/XGB | PARTIAL | `prediction/model_adapters.py:203-289`; `release/m4_01_release_bundle.py:62-99,145-165` | 历史 Batch 3/4 未保存模型权重；Champion 确定后须签真实 Booster、列序、seed roster/权重与逐模型 SHA，冷载负例 fail-closed | P0 | POST_CHAMPION | 1–3d |
| L5 | 合法五态、残差、校准与融合 | BLOCKED | `scripts/kaggle_m3_batch4_runner.py:351-373,547-619`; `eval_m3_batch4.py:374-408`; `products/settlement.py:81-121` | 仅在 Champion 冻结后封装最终胜出机制（`legal_mask` 零非法概率、先验/校准/融合合同），不提前生产化全部科研臂 | P0 | POST_CHAMPION | 1–3d |
| L6 | 资格、水门、Zpen、阈值与 Cap | PARTIAL | `products/policy.py:123-285`; `model/core/selector.py:332-365`; `tests/test_v4_policy.py` | 现役有资格→扣分→稳定排序→阈值、不强填满；新候选须冻结每线因果策略（含历史滚动分位与 `cap=1` 负例） | P0 | POST_CHAMPION | 1–2d |
| L6 | 五态/纯 Unit/实水与副线结算 | PARTIAL | `products/settlement.py:15-95,345-414`; `products/policy.py:799-895` | 90 分钟五态与纯 U/实水已核一致；须保持 WW/JC 整票、ZC 官方浮动奖独立分账，缺奖金标 `UNKNOWN` | P0 | PRE_CHAMPION | 1–2d |
| L6 | 延期、取消、修订与展示分账 | PARTIAL | `code/app/feed_state.py:115-139`; `predictions.py:302-345` | 展示历史剔除 `cancelled/reversed/attenuated`，不可作无偏科研分母；原决策、取消依据与结算修订须独立留存不覆盖旧单 | P0 | PRE_CHAMPION | 0.5–1d |
| L6 | 消费者兼容与发布内容指纹 | BLOCKED | `web_studio/app.py:40-105`; `code/app/publish_to_modelscope.py:1860-1980` | **可达阻断链**：Big5 指纹仅看销售日/条数/状态，同日同数换单可沿用旧 `release_id`；且先推本地指针再上传，上传失败未回退指针 | P0 | PRE_CHAMPION | 1–2d |
| L7 | M0.06 五阶段生产 A/A 归档 | BLOCKED | `verification/production_aa_verifier.py:22-176`; `predict_daily.py:1845-1957` | **可达阻断链**：缺独立全候选清单（含拒因/全序/合法空窗/真实发布读回/同 run 结算），Agent M 亦实证该缺口阻塞替代机会分析 | P0 | PRE_CHAMPION | 3–5d |
| L8 | 新鲜逐线 Shadow 与人工批准 | BLOCKED | `release/shadow_diff.py:150-274`; `release/m4_03_shadow_gate.py:177-346` | 有合同与合成负例，缺真实锁包同源记录与逐线审批；`shadow_diff` 的 `MATCH` 不等价于全向量 `0.0`；26/27 严禁作科研晋级 | P0 | POST_CHAMPION | 1–2d + 观察期 |
| L8 | 7 要素真实回滚演练 | PARTIAL | `release/release_guard.py:122-225`; `m4_01_release_bundle.py:170-221`; `lane_pointers.py:147-172` | 仅有合成原子指针测试，尚未完成 ECS→ModelScope→历史结算的隔离端到端回滚实演 | P0 | POST_CHAMPION | 1–2d + 成熟期 |

---

## 3. L7 14 项生产监控覆盖现状

`release/m4_02_monitor_rules.py` 与对应单测已实现状态机与去重规则，但所核 28 个生产入口文件中 `evaluate_three_ledgers` / `advance_monitor` / `check_shadow_gate` 尚未接入实际遥测。

| # | 监控项 | Status | 关键代码与缺口摘要 | Bucket |
| --- | --- | --- | --- | --- |
| 1 | 数据新鲜度 | PARTIAL | `check_freshness.py:235-344` 有过期检查；需逐线 `cutoff`/source age 分账，停盘/缺采标 `UNKNOWN` | PRE_CHAMPION |
| 2 | 数据缺失率 | PARTIAL | `monitor_v2.py:182-214` 无 shadow CSV 时缺率初始 0；缺视图必须标 `UNKNOWN` 并分列应到/实到 | PRE_CHAMPION |
| 3 | 特征异常 | PARTIAL | `local_auto_refresh.py:170-215` 仅有 XI/裁判告警；缺全列契约、顺序、缺失掩码与有限值检查 | PRE_CHAMPION |
| 4 | 盘口异常 | PARTIAL | `check_freshness.py:177-235` 需补盘口方向/来源/线/星标/合法域同键校验，禁理论价冒充真报价 | PRE_CHAMPION |
| 5 | 推理失败 | PARTIAL | `local_auto_refresh.py:127-164,892-921` 需五线区分异常、合法轮空、超时、未运行并绑定 `run_id` | PRE_CHAMPION |
| 6 | 模型加载失败 | PARTIAL | `check_freshness.py:268-294` 需实机验证候选冷载失败/验签错时严格隔离且旧线照常运行 | PRE_CHAMPION |
| 7 | 非法概率质量 | BLOCKED | 现役仅记录标量分；V4 概率头须记录 mask 前后行和与非法质量（UNIT 标量头标 `NOT_APPLICABLE`） | PRE_CHAMPION |
| 8 | 市场评分漂移 | PARTIAL | `drift_monitor.py:67-119` 已有 MAD/CUSUM，但 `publish_to_modelscope.py` 默认未传入 `drift_alerts` | PRE_CHAMPION |
| 9 | 市场选单集中度 | UNVERIFIED | 需在候选/合格/选中三分母上计算分市场份额与 HHI（Agent M 实证 V3.4 Live 牌盘占比升至 76.9%） | PRE_CHAMPION |
| 10 | 选单数量异常 | PARTIAL | 已有 `count`/补漏计数；缺按机会数校正的异常检测与合法零单 vs 漏输入区分 | PRE_CHAMPION |
| 11 | 结算异常 | PARTIAL | `monitor_v2.py:70-84` 的 `>150m` 未结告警需补 WW/JC 票款、ZC 官方奖修订与重复结算检查 | PRE_CHAMPION |
| 12 | 产品收益漂移 | PARTIAL | 现有按 role 汇总非五线独立账；须分线独立核算且严禁以展示分母估算收益 | POST_CHAMPION |
| 13 | 任务延迟 | PARTIAL | 已有阶段耗时；需补排队/远端读回 P50/P95/max 与超截止漏波告警 | PRE_CHAMPION |
| 14 | 2C2G 资源消耗 | UNVERIFIED | `resource_scheduler.py` 仅为预算估算；需在 ECS 实测 cgroup 峰值 RSS、CPU、Swap、OOM 与锁等待 | PRE_CHAMPION |

---

## 4. 关键路径与最小工作量估算

合并共用工作估算：**`PRE_CHAMPION` 约 10–20 净人日**（科研完成前可提前推进），**`POST_CHAMPION` 约 5–10 净人日 + 观察期**（Champion 冻结后执行）。

1. **P0-1（PRE_CHAMPION，1–2d）**：恢复 GitHub CI（补 `xdist` 或覆盖 `addopts` 串行执行）并核实 M2 全窗收据。
2. **P0-2（PRE_CHAMPION，4–9d）**：严格对齐 Early 19:00 与 Live `T-20` 同源输入合同、有序特征 Schema 与实际可用时间（与 M3-T2 复用同一套权威实现）。
3. **P0-3（PRE_CHAMPION，4–7d）**：补齐 **M0.06** 五阶段同快照逐键归档（全候选含拒因 → 资格 → 排序 → 发布读回 → 90 分钟成熟结算）并共用采集器接入 14 项监控遥测。
4. **P0-4（PRE_CHAMPION，1–2d）**：修复 `publish_to_modelscope.py` 全内容摘要签名、远端读回与幂等键，避免先推本地指针后上传失败。
5. **P0-5（POST_CHAMPION，3–6d）**：仅封装最终胜出的模型/先验/校准/策略法定包，完成冷加载负例与逐键 Golden 核对。
6. **P0-6（POST_CHAMPION，2–4d + 观察期）**：执行新鲜逐线 Shadow 与 7 要素隔离回滚实演，提交人工逐线审批。

可推迟（P2）：统一 HPO 平台、自动切流、多进程/分布式部署、物理删除 V3.4 旧资产、未胜出科研臂的生产化。

---

## 5. 最小充分 Shadow 候选方案（待用户批准）与 7 要素回滚

### 5.1 Shadow 候选方案（参数均待用户审批）

- **严格隔离**：V3.4 与 V4 消费同源不可变快照与计划决策时钟；V4 仅写隔离 sink，无生产库/正式看板写权限，且超时优先让路正式 `flock` 任务。
- **观察时长与最低样本（候选建议）**：代码硬底 14 天，建议目标 **28 天**（`max_shadow_age` 事前锁定）；Big5 Early / Live 各 `≥100` 独立合规比赛且 `≥20` 自然成熟选单；WW / JC 各 `≥20` 成熟票且 `≥10` 活跃日；ZC 任 9 / 任 14 各 `≥3` 个已结官方期。
- **零容忍硬门禁**：未来输入、错线、漏机会、候选对外写、重复发布、非法概率质量、无法解释的结算差均为 `0` 容忍；工程等价段须额外验证全字段 `0.0` 一致（不能仅凭 `shadow_diff` 的 `MATCH`）。
- **2026-27 暴露季隔离**：2026-27 可用于观察机械正确性、耗时与隔离稳定性，**严禁**用于训练、校准、选参或科研晋级裁决。

### 5.2 7 要素回滚实演通过条件

| 要素 | 当前状态 | 隔离实演通过条件 |
| --- | --- | --- |
| 1. 模型回滚 | PARTIAL | 逐线上一可用包与依赖存在且 SHA 校验通过，冷启与旧 Golden 逐键一致，其余 4 线不受影响 |
| 2. 配置回滚 | PARTIAL | 完整恢复阈值、水门、特征、先验、校准、策略及摘要，而非仅切模型 ID |
| 3. 调度回滚 | UNVERIFIED | 恢复旧命令与时钟，在途排队波次仅消费一次，单写者不冲突 |
| 4. 数据兼容 | UNVERIFIED | 旧包可无缝读取新采集快照（`int64`/dtype/NaN 一致），无不可逆源库结构写入 |
| 5. 输出兼容 | PARTIAL | 回切后远端读回实际 SHA、空缓存 UI 正常、五线 JSON 与旧票可查 |
| 6. 重复发布防护 | PARTIAL | 注入同数换单、上传成功但回执丢失及超时，幂等键保证远端仅发布一次 |
| 7. 结算一致性 | UNVERIFIED | 保留售前原包/原价/原策略身份，回滚前后已发单与延迟修订不重不漏、不重算旧票 |

---

## 6. M4 正式验收清单（当前全部未打勾）

1. M3 严格时点与独立有效证据满足逐线科学晋级并冻结 Champion 配方与权重（26/27 零参与）。
2. 生产对照 SHA、M2 全窗收据与 GitHub CI 门禁全部通过。
3. 基于独立全候选清单的 M0.06 五阶段生产 A/A 核对通过。
4. 真实锁包冷加载、缺件/错序/非法概率 fail-closed、2C2G 实际容量与 14 项监控遥测验收通过。
5. 经用户批准门槛的新鲜逐线 Shadow 观察完成且零硬门禁违规。
6. 7 要素隔离回滚演练实测通过。
7. 独立质量审阅与用户逐线授权单线切换，保留 V3.4 资产备退。

---

## 7. 直白回答：Champion 定了以后，V4 距离上线还缺什么？

当科研 Champion 确定后，V4 距离真正上线还缺五件具体工程闭环：

1. **严格时点同源输入与 M0.06 五阶段全链路留证**：补齐 Early 19:00 / Live `T-20` 同源输入合同与独立全候选清单，不能沿用历史 J1/150m 或倒推候选。
2. **胜出配方的真实冷加载封装**：把最终选定的模型、先验、校准与策略签成可验签的锁定包，逐键核对分数与 90 分钟结算。
3. **发布内容指纹与幂等保护**：修复 `publish_to_modelscope.py` 先推指针后上传及同数换单指纹不更新的问题，并在 2C2G `flock` 串行约束下实测不挤占正式服务。
4. **新鲜逐线 Shadow 验收**：按事前批准的样本与风险门槛同源并行观察，不看结果后放宽。
5. **7 要素端到端回滚实演与人工逐线授权**：确认任意单线出问题可零损退回 V3.4 且不污染历史结算。
