# Dot 5 轨本机真数据验收

- 日期：2026-12-20；分支：`refactor/v4-clean-architecture`；Dot 5 提交快进至 `c0d9300`，未推送。
- 结论按真实输入证据分级；`PASS` 只说明本条列出的本机验收动作通过，不代表节点升级或生产准入。
- 只读边界：冻结 Parquet 只读；生产 SQLite 只读连接；SYNC01 写入仅针对 `TemporaryDirectory` 内合成副本；没有运行训练或改 M2 生产代码。

## ① M0.08 / 轨道 D：`PARTIAL`

- 依据：[四季联键矩阵](../data/20261220_dev_join_matrix.md)、[特征血缘静态审计](../data/20261220_feature_lineage_static.md)、[特征时点审计](../data/20261220_feature_asof_audit.md)。早盘 Parquet 实测 schema 143 列；静态台账列出 90 项显式数值候选与 9 项上下文字段，顺序清单指纹 `012ba5582f1d0324f6acf872dbac4b7ad1c5fe84116e758bc7f044ad3381c3d6`。这只是静态盘点的有序清单，原试点实际被选中的 99 列身份仍是 `UNKNOWN`，不能声称已恢复旧试点原清单。
- `2022-23` 英超 `asian_handicap` 真实底表：760 行 / 380 场；跨轨精确同线结构交集 576 行 / 288 场；早盘 `observed` 且报价不晚于决策截点 760 行；99 项诊断列全部非空 740 行。该结构交集不等于准入。
- `_target_history` 实测：760 行的 `label_available_at` 均等于开球后 150 分钟代理；目标历史按同一 `kickoff + 150min <= cutoff_1900_utc` 规则计算。出现目标线变更的侧边行 184 行 / 92 场；用该代理条件回查历史候选使用为 3,802 次，但没有任何一次具有独立的实际成熟来源证明。因源成熟时间字段未落盘，不能断言真实晚到标签已经被纳入或没有被纳入。
- 其余边界见矩阵：逐特征 `available_at` 缺失，`compute_ready_at()` 仅保留合成最终时间而不保留成熟来源；临盘是 closing proxy。结论不升级 M0.08 `VERIFIED`。

## ② M1.06 / 轨道 A：`BLOCKED`

- 检查了合入后的 `model/policy/auto_adapt.py` 与 `tests/test_v4_adapt_five_lines.py`。已合入的合成回归覆盖五线同预算机会、Dev / `2026-27` 压测隔离、嵌套前向和冻结 LOO 拆账；这仅是代码级回归。
- 本机 ECS 回流档案复核见 [M0.06 生产 A/A](20261219_m06_production_aa.md)：Early 6 波次 3,400 行、Live 6 波次 2,960 行 `_scores.csv`，均缺完整资格/过滤状态、原始评分阶段及稳定确认顺序；无任何波次可形成同波次全候选输入。Early 47/47 结算重算、188 个检查项差异为 0，不能补足策略输入；Live 没有本地主库生产决策键。
- 因而没有真实冻结五线全候选可做公平适配 / 同机会同预算 / LOO 只读冒烟；不拿合成用例冒充真数据验收，也没有调门槛或重训。

## ③ M1.07 / 轨道 B：`PARTIAL`

- 源运行命令：`python -B -u -m v4 screen --track early --asset-root "D:\euro_football_pipeline" --run-id m107-reuse-src-20261220`。Early 36 窗完成，`fit_count=0`，仅为 `SCREEN_ONLY_NOT_PROMOTABLE`。回执目录 `output/v4/m107-reuse-src-20261220/`；终态 manifest SHA-256 `0a27746e084c62341601d1a7851feaffa010f8172a432a433adaf5aa68e33433`，summary SHA-256 `1b234c2910beeda6f45ad4313bc8de64f235edd4f538a350903ecd320d03f0e3`，report SHA-256 `48c79ee0050f7258c7521bfd5a980a47c28f6ad124ac51d8c534762a3e87234b`。
- 复用命令使用新 ID `m107-reuse-check-20261220` 与 `--reuse-from m107-reuse-src-20261220`，被 fail-closed 拒绝：工作树代码身份为 dirty，原因 `reuse requires a clean and known code SHA`。不移走保留证据来绕过门禁。拒绝收据在 `output/v4/m107-reuse-check-20261220/`。
- 复用正向路径未通过；没有独立运行过期时间情境。合入回归里的 manifest 用例已覆盖篡改/缺失 artifact、策略版本陈旧和非 `COMPLETED` 收据拒绝。该项不能记 `PASS`。

### M1.07 追加：清洁复用命令实测

- 2026-12-20 在 `57c8436` 上按四个线程变量均为 `1` 执行：
  - `python -B -u -m v4 screen --track early --asset-root D:\euro_football_pipeline --run-id m107-reuse-clean-src-20261220`
  - `python -B -u -m v4 screen --track early --asset-root D:\euro_football_pipeline --run-id m107-reuse-clean-dst-20261220 --reuse-from m107-reuse-clean-src-20261220`
- Source 目录 `output/v4/m107-reuse-clean-src-20261220/`：Early 36/36 窗，终态 `COMPLETED`，屏幕结果仍标记 `SCREEN_ONLY_NOT_PROMOTABLE`。`manifest.terminal.json` 文件 SHA-256 `c99cff9c7612cb0a1e2310e75b2a6ea5e80b33dd25fdc23b45811faa4a1ae8a4`；`summary.json` `bdf040ef4405576ee7ec47ba500c469f12899da194a3e1210fc3a8091b9c6e51`；`report.md` `48c79ee0050f7258c7521bfd5a980a47c28f6ad124ac51d8c534762a3e87234b`。终态 manifest 的语义 SHA-256 为 `ce796335ddfbfaff4b2803da01e42aeb8ceff96156711401c6697a1825c1f1c1`。
- Destination 目录 `output/v4/m107-reuse-clean-dst-20261220/`：终态 `BLOCKED`，原因为 `ValueError: reuse requires a clean and known code SHA`。`manifest.terminal.json` 文件 SHA-256 `cb80370e57cdac554098d55bfc4c67a239673b42ee2de3550dce5fd1b725748a`；`summary.json` `8d6d147ad6b074c58b7c6270a5500d492b0bef71ae2990a39a2b4b1612b4a5ee`；`report.md` `3d5afb359d1febeeaedcdf5e2ef8b8260a17505bb22b85395c7acdbf37c58eea`。拒绝 manifest 语义 SHA-256 为 `16978cc22d5d16dbb58a90a302e76a53fb57e01bc436f6bad114d8ef5c39b5c3`。
- 源、目的 `versions.code_sha` 均为 `57c84365341ac87955118128cfcaa23982a6d514+DIRTY`。`v4/__main__.py::_code_identity()` 通过 `git status --porcelain` 判断 dirty；运行前/后工作树唯一状态项是用户要求保留的未跟踪 `docs/数据表结构与样本全览.cache.json`。因此本次门禁将该文件视为 dirty 输入。文件未读取内容、未修改、未纳入提交；没有绕过门禁。
- 本轮正向复用结论仍为 `BLOCKED`。欲正向验收需用户自行清理或迁出该工作树 dirty 项后重新执行；当前授权明确禁止触碰此文件，本轮不作处理。

## ④ M1.01 / M1.04 / 轨道 C：`PARTIAL`

- [公式字典](20261220_m101_formula_dict.md)所列旧桥平注 ROI 与 `v4/eval_protocol.py` 的委派关系、Top-K 固定 `head(K)`、配对逐行差均值 bootstrap 口径一致；Top-K 短配不会自动拒绝。真价分账要求显式 `price_origin == "observed"`，未知来源不能默认归真价。
- 真数据对照限已有档案：Early 47/47 结算复算一致，188 项差异为 0；WW 2/2 picks 和结算一致；JC 1/1 双腿票一致；ZC 26183 的 14/14 场概率与正式档案一致，逐键差异 0。详见 [M0.06 报告](20261219_m06_production_aa.md)。
- 全候选快照缺字段且 Early/Live 键映射不完整，故无法在同一成熟机会、完整资格池与同一真实价格集上重算完整桥表、Top-K 自然覆盖、短配拒绝或配对分母。没有将上述子集一致扩张为五线 A/A 或评价协议完整真数据通过。

## ⑤ M2 / 轨道 E：`PASS`（隔离复现范围）

- SYNC01 在临时 SQLite 副本运行现有 `merge_delta`：同 `decision_id` 新 settlement 修订被跳过，旧值保留；触发第二条 insert 失败后，事务回滚、无部分写入；去掉触发器后复用同一离线包重试成功，新增两条。输出为 2 新增 / 1 已存在跳过。该实验确认现状与静态审计一致，不证明生产库曾发生修订损失，也没有实现 M2 修复。
- Pandas / Polars 对冻结早盘窗口逐键比较：`2022-23` 英超亚洲让球 760 行、13 列，`match_id` 均显式 Int64；键、数值、文本/时间值和逐列 Null 数一致，最大绝对数值误差 `0.0`，耗时约 `1.161s`。Pandas object/string 与 Polars String 表示不同但内容相等；时间均为 UTC。此单窗对账不代表全表迁移或性能验收。

## 命令及范围

- 全套回归（已于 Dot 合入后运行）：设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` 后执行 `python -B -u -m pytest -p no:cacheprovider tests/test_v4_*.py -q`：**132 passed，42 subtests passed**；`python -B -u -m v4 doctor`：`CONFIG_OK_ONLY`。
- 真数据 source screen 与 reuse 尝试命令见上文；本地 Polars 对账和 SYNC01 临时库复现由一次性脚本执行，脚本已删除。没有触碰 `active.json`、主库或冻结底表；未提交、未推送。
- 注意：PowerShell 启动时有用户 profile 的无关空路径告警；不影响命令结果。
