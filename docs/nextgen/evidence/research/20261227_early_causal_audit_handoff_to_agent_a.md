# Early 19:00 因果审计交接（Agent B → Owner / Agent A）

> 只读取证；主库通过 `mode=ro` URI 访问。分析限于 2022-23 至 2025-26，2026-27 明确排除。数值均来自脚本执行收据。

## 一页核心裁决

| 对象 | 源码位置 | 受影响行数 / 占比 | 实值差异 | 裁决 | 是否阻断 Early 42 fits |
|---|---|---:|---:|---|---|
| `ev11_rate_edge` | build_big5_v2.py:501-552, build_big5_v2.py:1304-1406, build_big5_v2.py:1526-1527, early1900_builder.py:580-583, early1900_builder.py:853-936 | 0 场 / 0 行（0.000000%） | max=0.0，changed mean=0.0 | **UNKNOWN** | 是（赛程列需重建；EV11 见边界） |
| `ev11_r5_edge` | build_big5_v2.py:397-410, build_big5_v2.py:1307-1314, build_big5_v2.py:1381-1406, early1900_builder.py:980-1007 | 0 场 / 0 行（0.000000%） | max=0.0，changed mean=0.0 | **UNKNOWN** | 是（赛程列需重建；EV11 见边界） |
| `rest_days_dir` | build_big5_v2.py:620-633, build_big5_v2.py:1044-1056, build_big5_v2.py:1543-1545, v3_common.py:152-157 | 42 场 / 1020 行（0.407961%） | max=14.0，changed mean=8.46187295751634 | **REBUILD** | 是（赛程列需重建；EV11 见边界） |
| `games_7d_dir` | build_big5_v2.py:620-633, build_big5_v2.py:1044-1056, v3_common.py:152-157 | 1 场 / 30 行（0.011999%） | max=1.0，changed mean=1.0 | **REBUILD** | 是（赛程列需重建；EV11 见边界） |
| `games_14d_dir` | build_big5_v2.py:620-633, build_big5_v2.py:1044-1056, v3_common.py:152-157 | 5 场 / 144 行（0.057594%） | max=1.0，changed mean=1.0 | **REBUILD** | 是（赛程列需重建；EV11 见边界） |
| 19:00 候选池 | `early1900_builder.py:165-212, 394-541` | 撤盘 128 keys（0.051167%）；终盘新增 23976 keys | 撤盘结算可用 4 行 | **REBUILD** | 是（基座候选池门禁） |
| `tgt_*` 变线分支 | `early1900_builder.py:1002-1004` | 同线跳过 218898；变线重算 31126 | matched covered keys=250024；终盘 `big5_v32_dataset.parquet` 对照早盘 clean 覆盖行 | **KEEP**（真实终盘线对照） | 否（当前样本） |

## 5 列逐项证据

| 列 | 实际源 / 事件时间 | 信息可得与原始截止 | 晚于 19:00 命中 | 行级重放差异 | 36M 训练 / Dev 三季评估 | 裁决依据 |
|---|---|---|---:|---|---|---|
| `ev11_rate_edge` | fixtures + fixture_events.events_json / web_odds_5d.events_json / source_raw.payload; match_links.duplicate_api_ids resolves aliases；事件：event elapsed/minute in event payload | No independent result-publication UTC is available; `kickoff_utc + 150min` is a proxy, not an empirical publication timestamp；原截止：target kickoff_utc - 150min in v2 history state; 19:00 frame subsequently line-shifted | 0 场（`kickoff+150min` 代理） | line-only residual 0 / 0.000000%，max 0.0 | 训练 0 场、0 / 210710 行；评估 0 场、0 / 37192 行 | **UNKNOWN**；line-only shift is exact; a strict event-level 19:00 replay is not identifiable from persisted aggregate features because per-team half ratios and event availability timestamps are incomplete |
| `ev11_r5_edge` | same EV11 match events, last-five per-team/category signal；事件：event elapsed/minute in event payload | No independent result-publication UTC; `kickoff_utc + 150min` proxy；原截止：v2 HistoryEventBuffer as-of at target kickoff - 150min | 0 场（`kickoff+150min` 代理） | line-only residual 0 / 0.000000%，max 0.0 | 训练 0 场、0 / 210710 行；评估 0 场、0 / 37192 行 | **UNKNOWN**；last-five event sequence and half-period history are not persisted in either parquet; strict event-level replay remains UNKNOWN |
| `rest_days_dir` | fixtures.kickoff_utc/home_team/away_team across all fixture league IDs；事件：previous fixture kickoff_utc | proxy previous kickoff + 150min; no independent result-publication UTC；原截止：target kickoff - 150min; all statuses enter all_schedule | 0 场（`kickoff+150min` 代理） | 1020 / 0.407961%，max 14.0 | 训练 42 场、1020 / 210710 行；评估 0 / 37192 行 | **REBUILD**；严格 finished/as-of 重算见收据 |
| `games_7d_dir` | fixtures.kickoff_utc/home_team/away_team across all fixture league IDs；事件：previous fixture kickoff_utc | proxy previous kickoff + 150min; no independent result-publication UTC；原截止：target kickoff - 150min; 7.5-day count | 0 场（`kickoff+150min` 代理） | 30 / 0.011999%，max 1.0 | 训练 1 场、30 / 210710 行；评估 0 / 37192 行 | **REBUILD**；严格 finished/as-of 重算见收据 |
| `games_14d_dir` | fixtures.kickoff_utc/home_team/away_team across all fixture league IDs；事件：previous fixture kickoff_utc | proxy previous kickoff + 150min; no independent result-publication UTC；原截止：target kickoff - 150min; 14.5-day count | 0 场（`kickoff+150min` 代理） | 144 / 0.057594%，max 1.0 | 训练 5 场、144 / 210710 行；评估 0 / 37192 行 | **REBUILD**；严格 finished/as-of 重算见收据 |

## 候选池生存者偏差

- 19:00 独立池覆盖 7009 场、250160 行；P3 ALL20 中撤盘 128 行 / 22 场，占独立池 0.051167%；终盘新增 23976 行。
- clean Early 为 `opening_covered=True` 的行 250024 / 276188；未覆盖拆分：12:00–19:00 cutoff 缺失 2224，存在 cutoff 但无匹配报价 23940。
- 撤盘市场分季与直接 / 派生来源见下表；训练 union 撤盘键 122，评估 union 撤盘键 68。

| 季节 | 市场 | 来源 | 撤盘行 |
|---|---|---|---:|
| 2022-23 | `asian_handicap_half` | direct | 14 |
| 2022-23 | `away_goal_h1` | derived | 6 |
| 2022-23 | `goal_line_half` | direct | 14 |
| 2022-23 | `home_goal_h1` | derived | 8 |
| 2023-24 | `asian_handicap_half` | direct | 2 |
| 2023-24 | `goal_line_half` | direct | 2 |
| 2023-24 | `home_goal_h1` | derived | 2 |
| 2024-25 | `asian_handicap_half` | direct | 22 |
| 2024-25 | `away_goal_h1` | derived | 12 |
| 2024-25 | `corner_line_half` | direct | 2 |
| 2024-25 | `goal_line_half` | direct | 22 |
| 2024-25 | `home_goal_h1` | derived | 16 |
| 2025-26 | `asian_handicap_half` | direct | 2 |
| 2025-26 | `away_goal_h1` | derived | 2 |
| 2025-26 | `goal_line_half` | direct | 2 |

| 季节 | 市场 | 终盘池 | 终盘新增行 |
|---|---|---|---:|
| 2022-23 | `away_card_ft` | Derived_Star | 46 |
| 2022-23 | `card_asian` | Real_Asian | 70 |
| 2022-23 | `card_line` | Real_Asian | 46 |
| 2022-23 | `corner_asian` | Real_Asian | 2 |
| 2022-23 | `corner_asian_half` | Real_Asian | 2 |
| 2022-23 | `home_card_ft` | Derived_Star | 46 |
| 2023-24 | `away_card_ft` | Derived_Star | 34 |
| 2023-24 | `away_corner_ft` | Derived_Star | 2 |
| 2023-24 | `away_corner_h1` | Derived_Star | 2 |
| 2023-24 | `card_asian` | Real_Asian | 34 |
| 2023-24 | `card_line` | Real_Asian | 34 |
| 2023-24 | `corner_asian` | Real_Asian | 2 |
| 2023-24 | `corner_asian_half` | Real_Asian | 2 |
| 2023-24 | `home_card_ft` | Derived_Star | 34 |
| 2023-24 | `home_corner_ft` | Derived_Star | 2 |
| 2023-24 | `home_corner_h1` | Derived_Star | 2 |
| 2024-25 | `asian_handicap_half` | Real_Asian | 40 |
| 2024-25 | `away_card_ft` | Derived_Star | 30 |
| 2024-25 | `away_corner_ft` | Derived_Star | 950 |
| 2024-25 | `away_corner_h1` | Derived_Star | 950 |
| 2024-25 | `away_goal_h1` | Derived_Star | 14 |
| 2024-25 | `card_asian` | Real_Asian | 30 |
| 2024-25 | `card_line` | Real_Asian | 28 |
| 2024-25 | `corner_asian` | Real_Asian | 952 |
| 2024-25 | `corner_asian_half` | Real_Asian | 950 |
| 2024-25 | `goal_line_half` | Real_Asian | 78 |
| 2024-25 | `home_card_ft` | Derived_Star | 30 |
| 2024-25 | `home_corner_ft` | Derived_Star | 950 |
| 2024-25 | `home_corner_h1` | Derived_Star | 948 |
| 2024-25 | `home_goal_h1` | Derived_Star | 14 |
| 2025-26 | `asian_handicap_half` | Real_Asian | 4 |
| 2025-26 | `away_card_ft` | Derived_Star | 22 |
| 2025-26 | `away_corner_ft` | Derived_Star | 2922 |
| 2025-26 | `away_corner_h1` | Derived_Star | 2922 |
| 2025-26 | `away_goal_h1` | Derived_Star | 4 |
| 2025-26 | `card_asian` | Real_Asian | 22 |
| 2025-26 | `card_line` | Real_Asian | 22 |
| 2025-26 | `corner_asian` | Real_Asian | 2922 |
| 2025-26 | `corner_asian_half` | Real_Asian | 2922 |
| 2025-26 | `corner_line` | Real_Asian | 6 |
| 2025-26 | `corner_line_half` | Real_Asian | 10 |
| 2025-26 | `goal_line_half` | Real_Asian | 4 |
| 2025-26 | `home_card_ft` | Derived_Star | 22 |
| 2025-26 | `home_corner_ft` | Derived_Star | 2922 |
| 2025-26 | `home_corner_h1` | Derived_Star | 2922 |
| 2025-26 | `home_goal_h1` | Derived_Star | 4 |

| ALL20 派生市场 | 有报价场次覆盖率 | 两边报价场次 | 合法五态掩码率 |
|---|---:|---:|---:|
| `corner_asian_half` | 72.3086% | 5071 | 1.0 |
| `home_goal_ft` | 99.9430% | 7009 | 1.0 |
| `home_goal_h1` | 99.1587% | 6954 | 1.0 |
| `home_corner_ft` | 72.3086% | 5071 | 1.0 |
| `home_corner_h1` | 72.2943% | 5070 | 1.0 |
| `home_card_ft` | 88.2504% | 6189 | 1.0 |
| `away_goal_ft` | 99.9430% | 7009 | 1.0 |
| `away_goal_h1` | 99.1587% | 6954 | 1.0 |
| `away_corner_ft` | 72.3086% | 5071 | 1.0 |
| `away_corner_h1` | 72.2943% | 5070 | 1.0 |
| `away_card_ft` | 88.2504% | 6189 | 1.0 |

- source 表计数：fixture_odds_history 70130 行，Bet365 complete 70130 行，fixture_odds 7013 行，Titan corner 0 行。撤盘结算只有 4 行可从已取回比分字段结算；其余缺失不按 0 处理。

## 给 Agent A 的最小修复建议

- 若修复，Agent A 修改 `early1900_builder.py` / 权威构建合同并重建干净 Early 基座：赛程三列改为严格 `cutoff_1900_utc - 150min` 且只计 `finished`；EV11 需用严格 as-of 可用事件重算全场、最近五场和半场比率。
- 候选池应从全量 finished fixture 独立构建 19:00 报价，覆盖率、撤盘、新增、`Derived_Star` 来源及五态合法掩码进入硬门禁。
- Agent B 负责独立验收入口。所有严格时间、候选池集合差、派生合法率门禁通过且仍在原 42 fits 预算内，才放行 Early 自动训练。

## 可复现命令

```powershell
$env:PYTHONPATH='D:\euro_football_pipeline_v34_h2h;D:\euro_football_pipeline_v34_h2h\code'
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -u research/experiments/EXP-V4-PRED-ARCH/audit_early_5cols_and_survivorship.py
```

机器收据：`research/experiments/EXP-V4-PRED-ARCH/receipts/early_causal_audit_report.json`（2026-12-27T01:03:47.059636+08:00）。
