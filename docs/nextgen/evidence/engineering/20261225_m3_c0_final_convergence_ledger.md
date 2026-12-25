# M3-C0 Final Convergence 与跨会话永久无损性能优化 · 15 项最终验收总账

- **分支**：`refactor/v4-clean-architecture`
- **收敛区间**：`2ecf155`（全仓 2,524/2,524 绿灯基线）→ `0e0f6b5`（含本收官提交）
- **生成日期**：2026-12-25
- **验收状态**：`M3-C0 CORE_CONVERGENCE_AND_PERF_VERIFIED`（剩余 M4 生产切流后物理退役队列与 C3 只读特征子项见第 15 项）；`M3-D0 DATA_COMPLETE`；`Batch 4 SCIENCE_IN_PROGRESS`（Kaggle GPU v3 独立运行中，待收菜）。

---

## 1. 实际退役文件及统一口径代码量账本（零重复计算）

统一统计口径：基于 `git ls-tree -r` 全仓跟踪 `.py` 文件逐行统计。**物理行（Phys）**为 `splitlines()` 总行数；**有效代码行（Eff）**为去除空行与 `#` 整行注释后的行数。

| 统计维度 | 基线 (`2ecf155`) | 合流后 (`0e0f6b5`) | 净变化 |
| --- | ---: | ---: | ---: |
| 全仓跟踪 Python 文件数 | 513 | 463 | **-50** |
| 全仓 Python 物理行数 | 164,922 | 157,436 | **-7,486** |
| 全仓 Python 有效代码行数 | 143,282 | 136,886 | **-6,396** |
| Git 全量 Diff（含配置/测试） | — | `89 files changed` | 毛删 **-9,480** / 新增 **+1,958** / 净减 **-7,522** |

按目录/职责分类变化（仅列出有变动目录，其余目录为 0）：

| 目录 | 职责类别 | 文件数变化 | 物理行变化 | 有效行变化 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| `code/` | 生产兼容 / V3.4 采集与运维 | `45 → 38` (-7) | `19,372 → 15,644` (-3,728) | `17,276 → 13,975` (-3,301) | 退役 7 个零 V4 依赖且无 subprocess 引用的 V3.4 采集/导出/审计脚本 |
| `model/` | 生产兼容 / V3.4 模型与特征 | `54 → 52` (-2) | `24,782 → 23,914` (-868) | `22,098 → 21,312` (-786) | 退役 A0 死封装 2 文件 + `predict_addons.py` 纯函数迁出至 V4 权威层 |
| `research/` | 历史科研代码 | `161 → 126` (-35) | `53,646 → 51,464` (-2,182) | `46,499 → 44,670` (-1,829) | 逐件内容核验后安全退役 35 个非科研临时脚本/重复单元测试 |
| `tests/` | 自动化测试 | `166 → 160` (-6) | `38,716 → 36,757` (-1,959) | `32,781 → 31,148` (-1,633) | 随退役模块移除 6 个纯 V3.4 测试，新增合同/缓存/门禁测试 |
| `products/` | V4 活跃工程核心 | `3 → 3` (0) | `813 → 1,424` (+611) | `699 → 1,274` (+575) | 接收从 `predict_addons.py` 迁入的 WW/JC/ZC 权威选票与结算纯函数 |
| `dataprep/` | V4 活跃工程核心 | `14 → 14` (0) | `3,384 → 3,506` (+122) | `2,962 → 3,079` (+117) | `unified_feature_builder.py` 向量化与内容+时间键 `raw_json` 缓存 |
| `infrastructure/` | V4 活跃工程核心 | `8 → 8` (0) | `2,144 → 2,225` (+81) | `1,820 → 1,889` (+69) | 接收冻结两轨路径权威解析与 `eval_protocol` 无损向量化 |
| `prediction/` | V4 活跃工程核心 | `4 → 4` (0) | `1,050 → 1,101` (+51) | `852 → 897` (+45) | 接收 `zc_calibrate` / `lambdas_to_7probs` 冻结概率变换 |
| `scripts/` | V4 科研执行入口 | `27 → 27` (0) | `13,079 → 13,468` (+389) | `11,472 → 11,820` (+348) | Batch 4 原子内容寻址磁盘缓存、5-seed DMatrix 复用与零重训向量化 |
| `bases/` | V4 活跃工程核心 | `5 → 5` (0) | `1,245 → 1,242` (-3) | `1,095 → 1,094` (-1) | 切断对 `predict_addons` 依赖 |

**实际退役的 50 个独立可逆文件清单**：
- **Commit `cad1da8`（A0 死代码，3 文件）**：`model/core/explainability.py`、`model/core/walkforward_icir.py`、`tests/test_v2_explainability.py`。
- **Commit `3366122` + `331c77f`（B1–B2 零依赖模块，净删 12 文件；其中 `331c77f` 恢复了 3 个仍由 `cloud_scheduler.py:569–571` subprocess 调用的采集脚本及对应测试）**：`code/app/audit_data.py`、`code/app/run_pipeline.py`、`code/export/export_context_features.py`、`code/ingest/sync_betarchives.py`、`code/ingest/sync_eloratings.py`、`code/ingest/sync_secondary.py`、`code/ingest/sync_titan_corner.py`、`tests/test_audit_data.py`、`tests/test_betarchives_odds.py`、`tests/test_export_context_features.py`、`tests/test_pipeline.py`、`tests/test_titan_corner.py`。
- **Commit `78dbca5`（R-B1–B3 逐件内容验明，35 文件）**：20 个嵌入式离线冒烟 `test_*.py` + 12 个无引用纯打印临时诊断脚本 + 3 个无引用阈值打印脚本（详见 `git show --stat 78dbca5`）。

---

## 2. 最终真实目录树（跟踪文件与 Python 行数）

| 顶层目录 | 跟踪文件数 | Python 物理行 | 定位 |
| --- | ---: | ---: | --- |
| `bases/` | 5 | 1,242 | V4 双基座复刻与 Research Base 入口 |
| `dataprep/` | 14 | 3,506 | V4 时钟、赔率展开、ALL20、时点特征与清洗接入 |
| `infrastructure/` | 8 | 2,225 | V4 合同、manifest、执行器、回放与公共评价协议 |
| `prediction/` | 4 | 1,101 | V4 成熟样本配方、模型引擎与适配器 |
| `products/` | 3 | 1,424 | V4 五线策略选单与权威五态/ZC 结算 |
| `release/` | 6 | 1,164 | V4 发布门禁与影子对比（未切流） |
| `verification/` | 2 | 410 | V4 生产 A/A 五级核验 |
| `scripts/` | 31 | 13,468 | CLI、Kaggle Runner、评价与运维入口 |
| `configs/` | 10 | 0 | 冻结配置、研究配方与架构债务棘轮 |
| `code/` | 39 | 15,644 | 现役 V3.4 采集、调度与发布（M4 切流前保留） |
| `model/` | 79 | 23,914 | 现役 V3.4 模型、joblib 类路径与特征（M4 切流前保留） |
| `web_studio/` | 5 | 900 | 展示端与 feed 消费 |
| `legacy/` | 16 | 4,553 | 历史 v1 协议 oracle 与对照（由 79 条测试锁定） |
| `research/` | 1,002 | 51,464 | 七类科研资产保护区（知识/证据/复现完整保留） |
| `tests/` | 161 | 36,757 | 全仓业务合同、历史回归与架构门禁测试 |
| `docs/` | 80 | 0 | 规范、架构地图、交接、科学发现与证据 |

---

## 3. 公共能力权威实现路径与调用方

| 公共能力 | 唯一权威实现 | 主要调用方 |
| --- | --- | --- |
| 冻结数据与切窗 | `bases/research_base.py` + `configs/research_base_v1.yaml` | `scripts/kaggle_m3_*_runner.py`、`scripts/eval_m3_*.py` |
| OOF 收据与字节验签 | `infrastructure/manifest.py:verify_oof_receipt_bytes_and_scope` | `scripts/eval_m3_batch3.py`、`scripts/eval_m3_batch4.py` |
| 评价指标与日块 Bootstrap | `infrastructure/eval_protocol.py` (`risk_metrics`, `paired_block_bootstrap`, `paired_common_fixture_day_bootstrap`) | `infrastructure/replay.py`、`scripts/eval_m3_*.py`、`scripts/analyze_m3_*.py` |
| 五态合法几何与结算 | `products/settlement.py` (`five_state_geometry`, `evaluate_zc_hits`, 盘口结算) | `products/policy.py`、`scripts/kaggle_m3_batch4_runner.py`、`scripts/analyze_m3_batch4_zero_retrain.py` |
| 五线选单与组票策略 | `products/policy.py` (`select_ww_win_dd_v2`, `build_jc_parlays_rule_b`, `solve_rj9_*`, `solve_sfc14_rect1`, `in_zc_golden_window`) | `bases/addons_parity.py`、`bases/zc_parity.py`、`scripts/audit_production_parity.py`、`model/pipelines/predict_addons.py`（兼容导出） |
| 历史数据清洗与异常隔离 | `dataprep/odds_expand.py` + `scripts/audit_m3_d0.py` | `dataprep/` 链路与 `tests/test_m3_d0_*.py` |

---

## 4. A–F 剩余代码量及具体依赖

- **Cat A（死代码）**：核心已清零（已删 3 文件）；剩余 6 个原候选因真实被 `train.py` / `cloud_scheduler.py` / `test_p2b_ops_guards.py` / 归档文档链接引用而按依赖留守。
- **Cat B（零 V4 依赖 V3.4 模块）**：已退役 12 个无悬空调用文件；其余 `code/app/cloud_scheduler.py`、`publish_to_modelscope.py`、`local_auto_refresh.py` 及 3 个被 `cloud_scheduler.py:569–571` subprocess 调用的采集脚本归入 M4 现役生产链保护。
- **Cat C（薄桥解耦）**：V4 核心 7 层对 `predict_daily`、`predict_addons`、`auto_adapt`、`deployment`、`sync_ultra_5dollar` 的入边已全部归零（`git grep` 验证 `NONE`）；旧 18 个 C1 文件（13,182 物理行 / 11,829 有效行）因仍承载现役 ECS/魔搭调度与发布留待 M4 切流后物理退役；`legacy/`（16 文件 / 4,553 物理行）保留支撑已恢复的 79 条 v1 历史协议测试；C3 共享算子/只读特征闭包（34 文件 / 14,388 物理行）保留待 M4 与独立等价对账。
- **Cat D（joblib 类路径硬锁死，13 文件 / 4,033 物理行）**：经本机 `active.json` 指向的冻结 joblib 包字节级 `STACK_GLOBAL` 扫描实证，**新增保护 `model/core/canonical_center.py`（`CanonicalPrefixCenterer`）**，连同 `v2_engine.py`（`_WeightedRidge`）、`settlement_probability_head.py`、`serving.py` 等 13 文件完整保留至 M4 切流。
- **Cat E（V4 核心业务与受保护科研资产）**：`bases/`、`dataprep/`、`infrastructure/`、`prediction/`、`products/`、`release/`、`verification/` 及 `research/` 受保护科研资产完整保留。
- **Cat F（未确认）**：5 个文件默认保护，未触碰。

---

## 5. 剩余 C 类薄桥及本轮解除结果

| Commit | 薄桥解除内容 | 验证结果 |
| --- | --- | --- |
| `eaf35b7` | 切断 `products/policy.py`、`bases/{addons,zc}_parity.py`、`scripts/audit_production_parity.py` 至 `predict_addons` / `deployment` / `auto_adapt` 的 11 个符号依赖 | 216 passed + 17 subtests，M2 严格回执与资产哈希通过，抽检概率最大差 `0.0` |
| `1d6271c` | 切断 `infrastructure/replay.py -> predict_daily.py`、`infrastructure/{assets,replay}.py -> model/pipelines/paths.py`、`scripts/eval_m3_six_cell_map.py -> eval_benchmark.py` | 95 passed + 3 subtests，Early / Live J1 冻结窗逐键一致，最大差 `0.0` |
| `ad34d6b` | 切断 `dataprep/backfill_fixtures.py -> code/ingest/sync_ultra_5dollar.py` | 77 passed，10 个赛季窗口完全一致 |
| 本提交 | `tests/test_architecture_fitness.py` 硬编码禁止上述 6 条已解除 V4 薄桥回流 + 反例测试 | `test_architecture_fitness.py` 全绿 |
| 待后续（Commit 4） | `dataprep/features/unified_feature_builder.py` 对旧 `water_lines`/`v2_loaders` 及 `audit_history_memory_assets.py` 只读薄桥 | 保持现状零漂移，待后续独立逐列对账后迁移 |

---

## 6–9. M2 五产品黄金回执、零漂移证据、全仓测试与串/并行一致性

- **M2 五产品黄金回执**：本机 6 份机器回执完整存在，`NEXTGEN_REQUIRE_M2_RECEIPTS=1` 下 `test_v4_m2_baseline_lock.py`、`test_v4_champion_{big5,addons,zc}_parity.py` 与 `football_cli assets --track both --verify-hashes` 全部通过。
- **冻结 OOF / 选单 / 结算零漂移**：
  - Wave B-2 12 份冻结 6-cell OOF（2,344,440 行）：`max_abs_diff == 0.0`。
  - Wave 1 `perf-compute`：Batch 4 5-seed XGB / 冷热缓存 OOF 与扰动文件 **SHA-256 逐字节一致**；`unified_feature_builder`、`early1900_builder`、`analyze_m3_batch4_zero_retrain` 全部 **`max_abs_diff == 0.0`**。
  - Wave 2 `eaf35b7` / `1d6271c`：WW/JC/ZC 抽检概率、票面、结算与 Big5 双轨冻结窗逐键 **`0.0` 漂移**。
- **串行 vs 并行一致性**：修改及核心评价集 69 条用例（3 subtests）在 `-n 0` 串行（11.70s）与 `-n auto --dist worksteal` 并行（15.20s）下均 **69/69 全绿**；主工作区定向 91 条串行（`-n 0`）全绿。
- **全仓最终测试实测结果**：`NEXTGEN_REQUIRE_M2_RECEIPTS=1 python -B -u -m pytest tests -q`（启用新默认 `pytest.ini`：`-p no:cacheprovider -n auto --dist worksteal`）实测 **2,460 passed, 49 subtests passed, 0 failed, 0 skipped，耗时 62.36s（1 分 02 秒）**（较优化前串行基线 `590.574s` 提速 **9.47×**，零缓存残留）。

---

## 10–11. 冷/热缓存真实性能 Benchmark 与资源消耗

全部数据来自 Windows 16 核本机真实执行（非估算值）：

| 目标（真实本地数据） | 优化前 | 优化后 | 实测加速比 | 内存 / CPU 实测 | 等价性 |
| --- | ---: | ---: | ---: | --- | --- |
| 全仓 `pytest -q` | 590.574s（串行） | **148.229s**（`-n auto`, 6w） | **3.98×**（测试时间 4.13×） | Peak RSS **2,969 MB**，CPU 均值 93.9% / 峰 100% | 0 回归 |
| `tests/test_v4_sync01.py` | 143.414s | **8.614s**（`-n 0`） | **16.6×**（测试时间 36.5×） | 保留真实 subprocess 退出码/流合同 | 全绿 |
| `tests/test_sync_cloud_delta.py` | 34.995s | **7.122s**（`-n 0`） | **4.9×** | 保留真实 subprocess 合同 | 全绿 |
| `eval_protocol.paired_block_bootstrap` | 9.44ms | **4.65ms** | **2.0×–2.8×** | 含 `1e-13` 精度护栏 | 精确一致 |
| `eval_protocol.risk_metrics` | 5.933ms/call | **2.822ms/call** | **2.1×–2.3×** | 零拷贝 lexsort + bincount | 精确一致 |
| `unified_feature_builder`（36,112 行） | 120.797s | **37.554s** | **3.22×** | tracemalloc `91.1 → 50.6 MB`（**-44.5%**），RSS 240 MB | `0.0` |
| `analyze_m3_batch4_zero_retrain`（182,652 行） | 5.008s | **0.365s** | **13.72×** | RSS 356 MB | `0.0` |
| `early1900_builder`（2,000 场） | 2.488s | **1.528s** | **1.63×** | RSS 452 MB | `0.0` |
| Batch 4 Smoke 原子磁盘缓存（冷→热） | 138.798s（冷） | **95.282s**（热） | **1.46×**（省 43.5s/窗） | tracemalloc `1,431 → 828 MB`（**-42.2%**），RSS 1,897 MB | SHA 一致 |
| Batch 4 Smoke 5-seed XGB（冷缓存） | 617.913s | **558.661s** | **1.11×**（拟合占 91.4%） | RSS `1,903 → 1,948 MB` | SHA 一致 |
| 全链路 Profiling（Parquet 列裁剪 A/B） | 29.152s | **28.290s** | **1.03×** | 训练峰值 RSS `1,866 → 1,182 MiB`（**-36.7%**） | SHA 一致 |
| Batch 4 Parquet 列裁剪（真单窗 `B02_C_lgbm`，`aee5a14`） | 65.23s | **61.23s** | **1.07×** | OS 峰值 RSS `1,876.0 → 928.1 MiB`（**-50.5%**） | OOF SHA 逐字节一致 |
| Batch 4 48 组扰动批推（真单窗 CPU LGBM，`aee5a14`） | 66.92s | **60.92s** | **1.10×**（省 6.0s/窗） | tracemalloc 峰值 `1,487.0 → 769.6 MiB`（**-48.2%**） | 52 项指标 `0.000e+00` |
| Batch 4 逐窗断点 `--resume` 与 Dataset 复用（`daa0b64`） | 61.23s（重算） | **4.04s**（逐窗复原） | **15.1×**（断点恢复） | OS 峰值 RSS `928.0 MiB`，Py 峰值 `769.6 MiB` | OOF SHA 逐字节一致 / 52 项 `0.000e+00` |
| `products/settlement.py:five_state_geometry`（250,024 行真数据，`965da49`） | 0.1815s | **0.0487s** | **3.73×**（单算子） | 按首次唯一键计算后原位 scatter | `np.array_equal == True` |

*11 项候选加速方向剖析结论（Codex #1 实测）*：拟合本身占训练周期 **91.4%**；Parquet 列裁剪（省 36.7% RSS）与折级去重（Batch 2 已省 184/930 折）及 LightGBM Dataset 跨种子复用（单次省 0.56s、`0.0` 差，需隔离分箱参数）为后续高 ROI 方向；CPU `QuantileDMatrix` 实测反而慢 2.7%，Numba JIT 与本机 GPU 混排当前 ROI 偏低均暂缓。

---

## 12–14. 科研资产保护、架构棘轮收紧与生产未受影响证据

- **科研资产保护**：54 个 R-B1–B3 候选中，经逐件内容核验，**完整保留 15 个有真实科研价值文件（1,744 物理行）+ 4 个仍在归档文档/台账中被引用的文件**，仅安全退役 35 个纯临时打印/重复冒烟测试（2,182 物理行）。
- **架构棘轮实际收紧**：
  - `sys_path` 债务身份：**`278 → 240 → 230 → 229 → 204`**（净减少 **74 条**具体身份，`actual == registered == 204`）。
  - `scripts_train=5/5`、`scripts_eval=5/5`、`core_exceptions=1/1`，A/B 门禁违规 **0**，循环依赖 **0**，禁止反向依赖 **0**，并新增 6 条已解除 V4 薄桥硬禁令。
  - CI（`.github/workflows/v4_architecture_gate.yml`）覆盖 Ubuntu Python 3.11 门禁与 `sync_docs`；GitHub 远端分支保护 / Required Checks 当前无法由本机脚本强制配置，如实登记限制。
- **`main` / ECS / 冻结资产未受影响**：`main` 分支保持 `6f711fa` 未触碰；`git diff 2ecf155..HEAD -- model/registry/deployments/active.json configs/research_base_v1.yaml` 均为空；ECS 部署与原始 SQLite/Parquet 零修改。

---

## 15. 尚未解决的 BLOCKED 与后续待审批事项

1. **M4 生产切流后物理退役队列（待 M4 切流验收批准）**：C1 的 18 个旧文件（13,182 行）、Cat D 的 13 个 joblib 类路径保护文件（含 `canonical_center.py`，4,033 行）以及被 `cloud_scheduler.py` subprocess 调用的 3 个采集脚本，须在 M4 生产切流、回滚验证完成后才可物理删除。
2. **Wave 2 Commit 4（C3 只读特征薄桥解耦）**：已于 `03c4649` 完成合入验收（`BIG5_LEAGUES` 切权威源，water κ/去水/等效线迁入 `dataprep/odds.py`，11v11 纯算子迁入 `dataprep/events.py`，`model/features/` 保持同名 `re-export`）；`audit_history_memory_assets.py` 因独立 CLI 直调约束保留只读边，不新增 `sys.path` 债务。
3. **Batch 4 科学输入阻断项**：当前输入下 Early B03 / Live B04 分别有 38 / 68 行缺同场同期配套总盘；旧 Batch 3 五态 OOF 含负数总盘触发几何门禁，需结合云端 Kaggle GPU v2 收菜与干净包口径统一推进。
4. **全仓最终验收实测记录**：架构严格门禁 `0` 违规（`sys_path=204/204`，同步修复 `FINDINGS.md:65` 云端未跟踪路径断链）、`sync_docs --check` 一致、`football_cli doctor` 正常、全仓 `NEXTGEN_REQUIRE_M2_RECEIPTS=1 pytest` **2,496 passed / 49 subtests passed / 0 failed / 0 skipped（81.61s）**。
