# Early 19:00 五列差异对账与 Agent A 交接专项报告（`84b817f` 独立复核）

> **角色与只读边界**：Agent B 在隔离研究工作树 `D:\euro_football_pipeline_v34_h2h` 完成对主仓库 `D:\euro_football_pipeline`（`refactor/v4-clean-architecture @ a29be80`，聚焦修复提交 `84b817f`）及本机主库（SQLite `mode=ro`）的只读联合复核。全程 **`0` 次模型训练**、`0` 处主仓写入、`2026-27` 暴露季零参与、`match_id` 全链路 `int64`。
> **机器回执**：[early_agent_a_reconciliation.json](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_agent_a_reconciliation.json)、[early_5col_root_cause_breakdown.csv](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_5col_root_cause_breakdown.csv)、[early_128_added_keys_audit.csv](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_128_added_keys_audit.csv)，复现脚本 [audit_early_agent_a_reconciliation.py](../../../research/experiments/EXP-V4-PRED-ARCH/audit_early_agent_a_reconciliation.py)。

---

## 一、核心对账结论（为什么 `84b817f` 改动行数比前任 Agent B 审计大 ~100 倍）

在 2022-23 至 2025-26 的 `250,032` 条可比覆盖行（重建总行 `285,448` vs 旧表 `285,320`，`opening_covered=True` 共 `250,160` 行）上，独立复现了 Agent A 提交 `84b817f` 的五列精确改动规模，并逐条定位到具体源码行号：

| 特征列 | Agent A `84b817f` 改动行数（最大绝对差） | 严格口径重算 vs 旧表改动行数（最大绝对差） | 前任 Agent B 干净包差异行数（场次） | 差异放大 ~100 倍的确定性代码根因 |
| --- | ---: | ---: | ---: | --- |
| **`rest_days_dir`** | `94,592`（`21.0`） | `3,790`（`14.0`，140 场） | `1,020`（42 场） | 全局任意联赛触发器 + **`team_total` 误加对手权重（占 93,090 / 94,592 = 98.41%）** |
| **`games_7d_dir`** | `68,062`（`3.0`） | `2,162`（`2.0`，78 场） | `30`（1 场） | 全局任意联赛触发器 + **`team_total` 误加对手权重（占 67,172 / 68,062 = 98.69%）** |
| **`games_14d_dir`** | `87,808`（`6.0`） | `3,076`（`3.0`，111 场） | `144`（5 场） | 全局任意联赛触发器 + **`team_total` 误加对手权重（占 86,468 / 87,808 = 98.47%）** |
| **`ev11_rate_edge`** | `146,528`（`24.0`） | 缺原始逐场中间率，无法仅靠旧表反事实 | `0`（仅测盘口平移） | 全局任意联赛触发器 + **3 处公式漂移（`team_total` 硬减 `2.4`、`hcap` 客队漏 `-1`、固定 `0.45` 半场比）** |
| **`ev11_r5_edge`** | `147,740`（`24.0`） | 同上 | `0`（仅测盘口平移） | 同上，另加同季 r5 无跨季回退与权威 `ev_h_r5` 窗口口径漂移 |

> **一句话定性**：Agent A 的 `84b817f` 并非“发现了 10 万行此前未察觉的真实早盘泄露”，而是因 `_repair_asof` 触发面过宽，把 `5,406` 场本无本队新赛果的比赛拖入重算分支，再叠加 `team_total` / `hcap` / `half` 三类确定性公式 bug，制造了 6.8 万–14.8 万行的语义漂移。**当前 `84b817f` 产物不可直接作为 Early 42 fits 训练基座。**

---

## 二、五列分市场根因逐项取证

### 2.1 根因 1：触发器误用全局任意联赛完赛场（`early1900_builder.py:905-914`）

| 触发范围定义 | 命中场次 | 命中行数 | 说明 |
| --- | ---: | ---: | --- |
| 当前代码：`(cutoff_1900_utc, kickoff_utc]` 内全球任意联赛任意完赛场 | **`5,406`** | **`192,234`** | 导致近 77% 比赛被强行拖入 `_repair_asof` |
| 同联赛完赛场 | `2,488` | `89,468` | 仍非目标赛两队自身赛程/事件 |
| **目标赛主客两队自身（原始或规范名）在该区间的完赛场** | **`0`** | **`0`** | **在 `19:00 → kickoff` 区间内本队自身几乎无新完赛场** |

### 2.2 根因 2：赛程 3 列对 `team_total` 误加对手权重（`early1900_builder.py:1034-1035` vs `v3_common.py:22`）

- 权威投影公式 `v3_common.py:22` 规定 `team_total` 仅投影目标球队自身（对手权重为 `0`）；但 `early1900_builder.py:1034-1035` 给对手赋予了 `±side_sign` 权重。
- 分市场拆分（[early_5col_root_cause_breakdown.csv](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_5col_root_cause_breakdown.csv)）清晰证实：
  - `rest_days_dir`：`team_total` 改动 **`93,090` 行**（5,405 场，最大差 `21.0`），而 `hcap` 仅 `646` 行、`total` 仅 `856` 行；
  - `games_7d_dir`：`team_total` 改动 **`67,172` 行**（4,460 场，最大差 `3.0`），而 `hcap` 仅 `444` 行、`total` 仅 `446` 行；
  - `games_14d_dir`：`team_total` 改动 **`86,468` 行**（5,150 场，最大差 `6.0`），而 `hcap` 仅 `668` 行、`total` 仅 `672` 行。
- 在隔离掉该权重 bug、按严格定义（本队 `finished` 且 `kickoff + 150m <= cutoff_1900_utc`，特征参考点保持目标赛 `kickoff_utc`）重算后，对照 `big5_v32_early1900_dataset.parquet` 的真实差异骤降至 `3,790 / 2,162 / 3,076` 行（`140 / 78 / 111` 场，其中含 2 个未匹配队史的队名覆盖 `114` 场与取消场次清理；前任 Agent B 对照干净包 `big5_early_dev_clean.parquet` 差异为 `1,020 / 30 / 144` 行）。

### 2.3 根因 3：`ev11_rate_edge` / `ev11_r5_edge` 的三处确定性公式漂移

| 漂移点 | 源码位置 | 受影响改动行数（`ev11_rate_edge` / `ev11_r5_edge`） | 典型偏差表现 |
| --- | --- | ---: | --- |
| `team_total` 误减固定常数 `2.4` 而非当前盘口 `line` | `early1900_builder.py:955, 1022` | `93,096` / `93,090` | 覆盖全部 5,405 场被触发单队总盘，最大差 `7.66 / 6.60` |
| `hcap` 客队侧漏乘 `-1` 方向翻转 | `early1900_builder.py:948, 1021, 1024` | `23,053` / `22,551`（客侧） | 直接制造 **`max_abs_delta = 24.0`** 极端反号 |
| 半场盘用硬编码 `0.45` 替代权威队史 `home_h1_ratio / away_h1_ratio` | `early1900_builder.py` vs `build_big5_v2.py` | `76,241` / `76,528`（半场行） | 半场与 `build_big5_v2.py` 系统性失配，最大差 `13.90` |
| 历史窗口差异（同季 r5 无跨季回退） | `_repair_asof` vs `ev_h_all / ev_h_r5` | 全触发集叠加 | 与权威 15 场/先验平滑口径不一致 |

---

## 三、128 条 Early 独有新增键（22 场）与 `tgt_*` 变线分支核查

### 3.1 128 条撤盘物化新增键质量审计（[early_128_added_keys_audit.csv](../../../research/experiments/EXP-V4-PRED-ARCH/receipts/early_128_added_keys_audit.csv)）

- **结构与合法性通过**：`128 / 128` 均为 ALL20 合法市场、`64 / 64` 组双边成对完整（`0` 孤立单边）、`128 / 128` 行 `legal_mask > 0`。
- **必须提前暴露的两项数据边界**：
  1. **结算标签严重缺失**：128 行中仅 **`4` 行** 存在可结算 `unit` 与非空 `y_unb`，其余 **`124` 行缺失**（不可静默填 0，须在训练与评估时显式按缺失结算门禁隔离或查补实际比分）。
  2. **模板特征污染边界**：经源码追踪 `_expand_opening_candidates`（第 `669–684` 行及后续赋值），`line_adv` 已重新定价/重算、`open_bm_spread` 已归零，但 **`margin_mean`、`margin_sharpe`、`margin_r3`、`is_max100`、`r3_unit_min` 五列历史特征直接复制自同场模板市场而未按目标盘口重算**（存在跨市场/跨盘口特征污染风险）。

### 3.2 `tgt_*` 变线分支（`early1900_builder.py:1002-1004`）

- 核对 `250,024` 覆盖键：早盘→终盘同线跳过 `218,898` 行，变线重算 `31,126` 行。
- 经源码路径复核，候选池与特征构造阶段**不存在对未来终盘盘口或未来赛果标签的反向依赖**（`future_closing_line_dependency = false`，`future_label_dependency = false`）；但仍建议统一改写为不依赖“是否相对终盘变线”的纯 19:00 独立计算逻辑，以彻底消除代码审阅歧义。

---

## 四、`PROD-EVIDENCE-AUDIT` 状态与 Early 42 Fits 放行硬门禁

- **Early 6 列 `UNKNOWN_ANNOUNCEMENT_UTC` 审计进展**：在主仓全量检索 `PROD-EVIDENCE-AUDIT` 匹配文件为 **`0` 份**，尚未收到 Agent A 交付的 6 列实证可得时间证据。
- **P5 明确裁决**：**Early 42 fits 继续严格 `HOLD`**，不启动任何 Early 训练。
- **给 Agent A 的最小闭环修复清单（全部通过 Agent B 独立验收入口后方可放行）**：
  1. 修复 `_repair_asof` 触发范围：只针对目标赛两队自身在 `(cutoff_1900_utc, kickoff_utc]` 存在状态变化的记录，或直接从权威构建入口统一按严格 `cutoff_1900_utc - 150m` + `status='finished'` 全量重建。
  2. 修复赛程 3 列 `team_total` 权重：严格对齐 `v3_common.py:22`，对 `team_total` 将对手权重清零，并核查 2 个队名映射缺失（114 场）。
  3. 修复 `ev11_*` 三处公式漂移：复用 `build_big5_v2.py` 同一套 `line` 减法、`hcap` 客侧 `-1` 翻转、队史 `home_h1_ratio / away_h1_ratio` 与历史先验窗口，不得在修补函数中手写第二套简化公式。
  4. 明确 128 新增撤盘键的结算标签缺失处理与 5 列模板复制历史特征重算策略，并同步交付 Early 6 列 `PROD-EVIDENCE-AUDIT` 实证报告。
