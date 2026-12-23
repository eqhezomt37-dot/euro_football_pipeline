# V4 M0/M1/M2 进 M3 前三轨真数据收口实证

- 日期：2026-12-20；分支：`refactor/v4-clean-architecture`。
- 边界：全程未触碰 `main`、`active.json`、`26/27` 调参及云端 Dot 6 轨新建文件；主库 `D:\euro_football_pipeline\data\europe_football.sqlite3` 严格 `mode=ro` 只读；线程环境变量均设为 `1`，无缓存运行。
- 本轮验证：V4 全套无缓存回归 **367 passed, 42 subtests passed**（含看板 4 passed、文档契约 10 passed）；`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`；全仓无 `__pycache__` / `.pytest_cache` 残留。

## 1. 轨 A：M2.05 Polars 36 窗冻结输入等价（PASS）与 M2.08（BLOCKED）

- **M2.05 72 窗全量对账（Early 36 窗 + Live proxy 36 窗）**：
  - 冻结输入：`big5_v32_early1900_dataset.parquet`（SHA `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af`）与 `big5_v32_dataset.parquet`（SHA `c38af59adbc4981ec8240e30e33cdd0683d8fe05fdc92fc374db66841162e84a`，明确标为终盘/T-20 代理）。
  - 覆盖 2023-08 至 2026-07 全部 36 个 Dev 自然月（严格排除 `26/27`），每轨 217,140 行（含 5 个自然空月均按 0 行一致验收）。
  - **结果**：72/72 窗行数、主键集合与顺序、`Int64` / UTC 类型、四分之一盘口刻度、Null/NaN 位置与数值全部一致，**最大绝对误差 `0.0`**。
  - **性能与内存基准**：Early 读入+规范化 Polars `0.159s` vs Pandas `2.184s`（约 13.7 倍），DataFrame 内存 `376.7 MB` vs `676.5 MB`（省 44%）；Live proxy Polars `0.169s` vs Pandas `1.481s`（约 8.8 倍），DataFrame 内存 `329.1 MB` vs `554.3 MB`（省 41%）。
- **M2.08 模型字节级复现（诚实保持 `BLOCKED`）**：`v4/engine.py` 当前仅含通用 `Family.fit -> Predictor` 回调，尚无生产模型族适配器与序列化落盘接口，且旧报告未记录具体模型族与序列化器；现有 `tests/test_v4_engine.py` 已覆盖同 seed 数值确定性，文件字节级复现待真实生产适配器接入后闭环，不伪造根因。

## 2. 轨 B：M2.06/M2.07 显式成熟来源、多窗样本配方与 M0.08 特征边界

- **代码改动**：`v4/feature_registry.py`、`v4/sample_recipe.py` 及对应单测（46 passed）。
  - `LabelReadySource` 显式区分 `explicit_end_ts`、`floor_150min_proxy`、`unknown`（`unknown` 禁止进训练折；`floor_150min_proxy` 必须严格等于 `kickoff + 150min`；显式完赛时间不得早于 150min 下限）。
  - `FeatureRegistry.audit` 新增 `FeatureValueStatus`（`valid` / `missing_value` / `missing_provenance` / `missing_available_at`），严格隔离配置允许的真实空值与缺来源证据。
- **6 个代表月窗真实配方对账（2023-09、2024-01、2024-09、2025-01、2025-09、2026-01，排除 `26/27`）**：
  - 冻结 Early 切片共 285,320 行、130,570 条完整报价与结算候选，自然键重复 0。
  - 6/6 窗全部通过自然键唯一、train/valid/cal 三折 `fixture_id` 隔离、`label_available_at < train_cutoff_utc` 严格门禁、显式 `floor_150min_proxy` 标记及有限正时间衰减权重检查。
- **M0.08 现役特征真源核实**：`model/core/feature_sets.py` 的 `V3_3_EARLY_CLEAN` / `V3_3_LIVE_CLEAN` 实际展开为 **43 / 54 个唯一列**（非旧文档所述 42 / 53），其中：
  - Early 43 列：`OBSERVED_QUOTE_TS` 8 列、`PROXY_150MIN_NO_UPSTREAM_TS` 29 列（含 7 列裁判特征另有任命时点 `UNKNOWN`）、`UNKNOWN` 6 列（FIFA 4 列 + 换帅/延续 2 列）。
  - Live 54 列：`PROXY_150MIN_NO_UPSTREAM_TS` 30 列、`KNOWN_ARCHIVE_PROXY` 10 列（ESPN 归档首发）、`UNKNOWN` 14 列（临盘终盘代理报价 8 列 + FIFA 4 列 + 换帅/延续 2 列）。
  - 剩余待闭环：废除旧早盘局部 `_repair_asof()` 改为 V4 统一先截断再计算；M2.07 补齐 JC 整票目标与 ZC 期级目标（隔离未来滚存）。

## 3. 轨 C：M1 冻结 36 窗真数据集成与 M2.02 赔率展开 103 场扩样

- **M1 冻结 36 窗（Early 206,634 候选 / Live J1 230,484 候选）**：
  - 标准 15 列桥接与冻结 Dev 锚点逐项一致：Early `714 / 65.55% / +166.0u / DD 9`（实水 `+91.531u` / ROI `+12.82%`）；Live J1 `1,382 / 64.54% / +287.5u / DD 8`（实水 `+153.145u` / ROI `+11.08%`），原生 RawOOF 重放误差 `0.0`。
  - Top-K 同场最多一单、`observed` 与 `model_derived` 双账分母隔离、销售日区块 bootstrap（2,000 次）全部核对通过。
  - **公平适配与 `26/27` 篡改隔离**：Nested Forward（1 季 warmup）与 3 折季级 LOO 跑通；将 `26/27` 全季分数与标签置为相反极值重放，Early 与 Live J1 的 Dev 选择、指标与逐键 C/N/R 均为 **0 变化**。
  - 诚实边界：本地冻结 OOF 候选池不等同 ECS 在线全候选档案，**M0.06 继续保持 `BLOCKED`**。
- **M2.02 赔率展开分层扩样（PASS）**：
  - 只读抽样五大联赛 × 四季（22/23–25/26）共 **103 场、10 个来源市场、1,030 组比赛-市场对、16,517 条 tick**（含 30 个 `> 2^31` 大 `fixture_id`）。
  - 展开行数 `16,517 / 16,517` 完全守恒、无静默丢行、`Int64` 无溢出、UTC 转换 `16,517/16,517` 一致、14,868 条四分之一盘精度无损、同刻异价（`1x2` 56 行、`goalline` 2 行）与开球后/滚球标记准确。

## 4. 续补双轨：M2.06 先截断特征核心与 M2.07 JC/ZC 目标配方

- **M2.06 先截断再计算核心（`v4/features_asof.py` + `tests/test_v4_features_asof.py`）**：
  - 落实 `kickoff_utc + 150min <= decision_at` 强制先截断门禁（Polars `Int64` + UTC），输出 `label_ready_source = "floor_150min_proxy"`；换帅/FIFA 六列按 `recorded_at <= decision_at - 1 day` 保守截断并显式标注 `KNOWN_ARCHIVE_PROXY`（留待 M3.03 消融）；未来注入测试 0 变化（3 passed）。
  - 120 场英超（2023-24 / 2024-25，排除 `26/27`）只读实测检出 70 场在旧底表开球时点前存在 `kickoff + 150min > cutoff_1900_utc` 的完赛记录被新路径排除；`ev11_h1_ratio_edge`、`ev11_late_push_edge`、`sos_edge_all`、`sandwich_euro_dir` 的完整源字段合同待后续补齐。
- **M2.07 JC 整票与 ZC 期级目标配方（`v4/sample_recipe.py` + `tests/test_v4_sample_recipe.py`）**：
  - 新增 `prepare_jc_fold`（双腿 `max` 成熟、实赔净收益 `odds1 * odds2 - 1.0`、跨折同场隔离、大 `Int64` 校验）与 `prepare_zc_fold`（14 场期级 `max` 成熟、截售前 3h、强制隔离未来滚存字段），11/11 测试全过。
  - 真数据验证：12-12 真实 JC 票与 `settle_jc_ticket` 一致（`lost / -1.0u`）；ZC 26183 期 14 场与归档一致（任 14 命中 `11/14`）；本机主库无 `zc_issues` 表已如实注明。
- **联合无缓存回归**：本轮新增 + M3 六轨 + 看板 + 文档契约共 **276 passed in 5.56s**，`v4 doctor` 为 `CONFIG_OK_ONLY`，无缓存残留。
