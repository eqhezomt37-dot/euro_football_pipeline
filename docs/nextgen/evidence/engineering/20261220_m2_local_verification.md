# Dot M2 四轨本机真数据验收

- 代码合入：`origin/dot/v4-cloud-m2-prep-20261220` 已合入 `refactor/v4-clean-architecture`，当前 HEAD `22c9ce9`。全套回归 **244 passed、42 subtests passed**；`python -B -u -m v4 doctor` 返回 `CONFIG_OK_ONLY`。
- 结论只代表本报告列出的本机切片和隔离验证。生产 SQLite 以只读方式访问；SYNC01 写入验证全部发生在临时副本。

## 轨道 1 · M2.03 SYNC01：`PARTIAL`

- 从只读主库取得真实 `v2_settlements` 行结构和决策键 `2026-12-02:prod:dec:5Dollar-3655596721:3655596721_home_card_ft:over`，在临时 SQLite 副本中导入。主库没有可作为权威改值依据的历史修订台账；验收包中的 `unit` 从真实值 `-1.0` 改为合成 `1.0`，所以这是“真实记录结构 + 合成修订值”的隔离行为验证，不是生产真实修订验收。
- 注入水位更新失败后，结算数据、修订历史和 cursor 一并回滚；解除故障后重试成功，值和水位 cursor `0→1` 同事务提交，修订历史 1 行。重复修订包未回写；旧 legacy 包对已修订键报告 `0 / 1` 新增/跳过，保留新值。
- 因缺少生产权威修订事件，不能把结果提升为真实修订链路 `PASS`。

## 轨道 2 · M2.04 三时钟：`PARTIAL`

- 真实档案切片来自 `output/v4/m0-06-ecs-return/snapshots/early_2026-12-12.csv`、`live_2026-12-12.csv` 与 `zc_issue_26183.json`。Early 决策档案时间比 19:00 UTC 截点晚 **1,893.426 秒**；Live 决策比 T−20 晚 **86.966 秒**，该行报价时间比 T−20 晚 **38.520 秒**。这些记录不能证明按计划时钟生成决策。
- ZC 第 26183 期计划截点为 11:00 UTC，档案 `updated_at_bjt` 换算为 10:56:27 UTC，早 **213 秒**；更新时间不等于可用时间或执行时间。
- 主库 `fixture_revisions` 为 0 行，档案缺赛程版本来源 ID、来源采集时间和实际可用时间。`schedule_asof` 对无版本样本按预期拒绝。因此无法用真实版本链验证改期/延迟输入不会移动冻结决策。

## 轨道 3 · M2.05 Polars：单窗对账 `PASS`，扩窗准入 `PARTIAL`

- 对冻结 Parquet 的 2022–23 英超 `asian_handicap` 单窗分别核对 Early 与 Live 数据集，每轨 **760 行 / 380 场**。Live 文件的决策时刻由开球时间减 20 分钟构造，是 T−20 代理，不是档案实测时钟。
- 两轨逐键行数均 760；fixture ID 和 quarter-line 为 `Int64`，时间为 UTC；精确盘口键、左侧稳定顺序、空值位置一致；`xg_edge_all` 各有 20 个 null/NaN、740 个非空值，聚合和最大数值误差均为 **0.0**。运行耗时分别 **1.072 秒**（Early）和 **0.881 秒**（Live proxy）。
- 单窗等价性成立；真实 Live T−20 可用时间仍缺证，故不据此宣称具备扩 36 窗条件。

## 轨道 4 · M2.06/07 特征注册与样本配方：`PARTIAL`

- 冻结 Early 切片 **760 行 / 380 场**；五状态映射为 FW 298、HW 59、P 46、HL 59、FL 298。`label_available_at` 为 760/760 非空，且全部恰等于开球后 **150 分钟**；没有 `label_ready_source` 字段，故该值是代理成熟时刻，不构成实际成熟来源证明。
- `ppda_edge` 有 **20 行空值**；字段缺失可按配置允许空值，但 registry 对没有来源 evidence 的空值仍拒绝通过。两类状态不可混同。当前切片没有可用于验证每项特征实际成熟时间的逐行来源记录。
- 可用材料未包含训练/验证上下文和完整权重配方，不能实测同场隔离与样本权重。JC 整票目标及 ZC 期级目标尚未接入此骨架。

## 执行记录

- 真数据与隔离脚本使用 `python -B -u`，并设 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`。单测命令及准确数量见本节开头和 HANDOFF。
- 全库原始覆盖矩阵见[全库覆盖总表](../data/20261220_full_db_coverage_matrix.md)。赛事桶是探索性归类；终盘、tick 和辅助源存在性不代表盘口完整、成熟或 M3 准入。
