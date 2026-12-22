# V4 接手：M2 五线基座已锁死、架构已收口，待正式确认 Research Base 启动 M3

**ARCH-2 全仓库架构收敛（Wave 0–3）本机验收全绿（`f008752` 及后续同步）：** 已完成去 `v4/` 外壳、`dataprep/` 更名、`artifacts/` 收口、纯逻辑单源化、12 个历史 runner 与 2 份纯旧测试退役（按固定提交 `815324e7` 可复现；保留 15 个 M3 算法/oracle 和 3 个发布模块，目录 DAG 与核心禁导 `legacy/` 不变）、6 项 P1 修复与 [决策不变量](../../tests/test_decision_invariants.py)（38 例）。本机无缓存验收全绿：`football_cli doctor`（`CONFIG_OK_ONLY`）、`sync_docs --check` 一致、62 份活跃套件 **1,329 passed / 49 subtests passed / 0 failed**、`NEXTGEN_REQUIRE_M2_RECEIPTS=1` 基线锁死 **2/2 passed**、Big5 全 36 窗 P1 账本零漂移、Big5 P2 首/中/末 6 窗抽样重训 `0.000e+00`。

本批锁定六处业务/数据门禁：非特征验收只报 `LABEL_KEY_PASS`、同 tick 多盘拒绝猜主盘、逐行成熟来源、严格 Live 独立 T−20 快照、JC 逐腿报价身份、ZC 官方期季/压测分账。两项局部热点提速仅针对 `unified_feature_builder.py` 的单算子等价加速（400 桶覆盖统计单次 `groupby.size` 合成 24,000 行实测 `408.55×`、同场 12 盘口队史投影合成 217 组实测 `22.48×`，数值误差 `0`），**不代表全训练链路提速倍率**。历史 XGB 单臂、旧表 43/54→17/30 删族、旧全盘双种子 CSV 和 1X2/XM 辅助列的冻结产物比较只在原提交复现，不把它们变成新基座的固定配方。

这是 V4 **当前状态的唯一入口**（2026-12-22）。先读[根规则](../../AGENTS.md)、[V4 规则](AGENTS.md)；路线见[总计划](MASTER_PLAN.md)，验收见[执行手册](EXECUTION_PLAN.md)，约束见[决策](DECISIONS.md)，已归位目录与依赖红线见[架构](ARCHITECTURE.md)。[研究结论](FINDINGS.md)回答“还能用哪条发现”，[证据索引](evidence/README.md)回答“原始收据在哪里”；旧证据不改正文，按[证据路径迁移索引](evidence/MIGRATION_INDEX.md)定位。离线配置自检：`python -B -m football_cli doctor`。

**唯一当前下一步：用户正式确认下方 Research Base v1 提案 → 上传脱敏 Kaggle Parquet 包并启动 M3 `3×2` 六格敏感性实验。** 现役 V3.4、`main`、`active.json` 及生产部署保持冻结；旧 M3.11 冻结卡 **HOLD**，M4 暂停；`2026-27` 永久作为已暴露只读压测，严禁训练、校准、选参或晋级。

## 本轮已完成并锁死的里程碑

1. **M1 公共合同与 4 项审计 P1 修复**：时钟隔离、样本配方、同 tick 赔率来源冲突拒收、统一特征表 fail-closed 及 AST 静态红线均已落盘并单测锁死。
2. **M2 Champion Base 五线 P1/P2/P3 真数据复刻全线 `0` 误差**（详见[M2 验收回执](evidence/20261222_m2_champion_base_p1_p2_p3_verification.md)与回归测试 `tests/test_v4_m2_baseline_lock.py`）：
   - **Big5 Early**：P1 36 窗 `714` 单 / `65.55%` / 纯 `+166.00u` / 实水 `+91.531u`（`anchor_diff={}`）；P2 **全 36 窗（Dev 31 + 2026-27 5）真实重训**全 36 列 `0.000e+00`（`artifacts/m2_p2_parity/big5_p2_full_36w.json`）。
   - **Big5 Live (J1)**：P1 36 窗 `1,382` 单 / `64.54%` / 纯 `+287.50u` / 实水 `+153.15u` / DD `10.01u`（`anchor_diff={}`）；P2 **全 36 窗（Dev 31 + 2026-27 5）真实重训**全 36 列 `0.000e+00`（`artifacts/m2_p2_parity/big5_p2_full_36w.json`）。
   - **WW (`55F` `ens`)**：P1 `263` 单 / `71.48%` / `+18.46u`（V4 双报：命中日 `78.49%`、主稳健指标**净盈利日占比 `63.95%`**）；P2 全量 Dev `31` 窗 `0.000e+00`。
   - **JC 2×1 (`55F` `lin_avg`)**：P1 `85` 票 / `52.94%` / `+23,862.0` 元 / ROI `+28.07%` / 日回撤 `4,023.0` 元；P2 全量 Dev `31` 窗 `0.000e+00`。
   - **ZC 任9/14 (`5F` + `M1 V2_lin120`)**：P1 四季/三季纯 OOF 与 `EXP-ZC-V33` 精确一致（`rj9` 186/105、`sfc14` 101/41）；P2 全量 `36` 窗 `0.000e+00`。
   - **P3 分账与诚实例外**：`match_id` 最大值 `4294921339`（全链 `int64` 无溢出）；`M0.08` 历史 `150min` 代理与 `causal_fixed` 严格分账；`M0.06` 历史生产未归档全候选维持 `OPEN_KNOWN_EXCEPTION`（[生产 A/A 核验](../../verification/production_aa_verifier.py) 拒绝从已选单倒推，留待 M4 补证）。
3. **架构收口（0 循环依赖 + 物理目录归位 + 无损提速）**：
   - 清零 2 对循环依赖与 8 条核心→历史遗留边，按 1–2 层蓝图完成物理目录归位（[contracts](../../infrastructure/contracts.py)、[eval_protocol](../../infrastructure/eval_protocol.py)、[executor](../../infrastructure/executor.py)、[manifest](../../infrastructure/manifest.py)、[replay](../../infrastructure/replay.py)、[clock](../../dataprep/clock.py)、[policy](../../products/policy.py)、`bases/`、`legacy/`），AST 静态测试永久锁死 0 环与目录级单向 DAG。
   - [eval_protocol](../../infrastructure/eval_protocol.py) 的 `paired_block_bootstrap` 升级为日聚合向量化实现（`≤1e-12` 数值等价 + 10×+ 提速）。
   - 此前 Wave B 子包迁移后已重跑全量无缓存单测与 Big5 双轨真实数据 P1 复刻，确认行为 `0` 漂移。
4. **脱敏 Kaggle 研究 Parquet 资产包已就绪**：
   - 本地历史资产待主会话映射至新工作目录 `artifacts/kaggle_research_pack/`（本次不移动或复验实物）（`big5_early_dev.parquet` `31.3 MB`、`big5_live_dev.parquet` `28.93 MB`、`manifest.json` 含 SHA-256）。
   - 已严格剔除 `2026-27`（各 `27,452` 行）与 `BTTS`（各 `9,088` 行），精确保留 `ALL_20`（20 个市场）、显式 `int64` 主键与 `is_star` 报价来源标记，零本地路径与密钥。

## 待拍板：Research Base v1 正式确认提案（确认后即入 M3）

配置文件草案见 [research_base_v0_draft.yaml](../../configs/research_base_v0_draft.yaml)，待确认 4 项即可升级为冻结 `research_base_v1` 并启动 M3：

1. **主参考基座**：Big5 Early / Live 独立，市场池 `ALL_20`（不含 `BTTS`，`Derived_Star` 带来源可拆账），目标 `TGT_UNB`，历史 `36M`、逐月重训、无时间衰减、等权，合法因果 Full 特征。
2. **M3 首批 Kaggle `3×2` 六格敏感性矩阵**：模型 `{LightGBM（主参考）, Logistic（异质参考）, XGBoost（挑战者）}` × 特征 `{Full, Slim}`，统一在 `artifacts/kaggle_research_pack/` 上跑 36 窗严格因果 OOF。
3. **副线独立节奏**：WW（55F 七档，双报命中日+净盈利日主指标）、JC 2×1（55F 七档 Rule B 整票实赔）、ZC（5F 独立头）在 Big5 首批基座稳定后再按各自独立基座开展 M3，绝不混用 16F 壳。
4. **压测红线**：`2026-27` 全程不进入 Kaggle 包，仅在 M3 候选冻结后于本机做只读压测。

## 尚存阻断项（仅限制对应结论，不阻塞 M3）

- **M0.06 生产全候选 A/A**：历史线上无全候选/资格/排序归档，留待 M4 影子阶段按独立销售日/波次实采补证。
- **旧 `m3_protocol.py` 严格读取器**：因 `m3_preregistration.yaml` 已解冻为 `unfrozen_pending_m2_dual_base`，旧 `legacy/m3_protocol.py` 及其历史单测会按预期拒收解冻配置；核心 V4 已完全解耦不再依赖它。

本页替代[历史交接快照（cc5912c）](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/cc5912c940e5406b1a4618bcdf1bb5b9bf140da2/v4/HANDOFF.md)。线上现状仍以[现役交接](../../HANDOFF.md)为准。
