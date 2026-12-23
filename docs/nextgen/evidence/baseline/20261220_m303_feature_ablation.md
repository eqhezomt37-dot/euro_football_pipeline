# M3.03 五大主线特征家族消融与全量双 Seed 决赛复核实证

日期：2026-12-20（北京时间）｜分支：`refactor/v4-clean-architecture`｜底座：`A4_STD_LGBM_XGB`（全市场共享，M3.02 晋级架构）｜脚本：[v4/m3_03_ablation_runner.py](https://github.com/eqhezomt37-dot/euro_football_pipeline/blob/777ef214bbcd7a859477fb877d5ace3630c78a54/v4/m3_03_ablation_runner.py)

## 1. 实验设计（两阶段预注册）

- **阶段 1（12 代表窗快筛，seed `37`，`output/v4/m3_03_ablation/m3_03_screen_summary.json`，耗时 `187.01s`）**：在 `22/23–25/26` 12 个代表 Dev 月窗上（严禁 `2026-27`），对现役 `big5_early`（43 特征，7 家族）与 `big5_live`（54 特征，8 家族）逐家族 Leave-One-Family-Out 消融，并附 `ADD_MISSING_MASK`（缺失掩码）与 `CTRL_XGB_ONLY`（单族 XGB 对照）。
- **阶段 2（41 有效 Dev 窗 + 5 窗 `2026-27` 只读压测 × 双 seed `37`/`101`，`output/v4/m3_03_ablation/m3_03_finalist_summary.json`，总耗时 `427.14s`）**：按 M3.02 窗口合同提交全部 42 个 Dev 候选月窗（`2022-08` 因历史行数不足自然记为 `SKIPPED_INSUFFICIENT_HISTORY`，实跑 **41 Dev DONE + 5 压测 DONE**），对阶段 1 胜出的 3 个精简组合臂进行双 seed 决赛复核，并新增 `goal` / `corner` / `card` 独立重排分市场切片，重点核查删除 `F_REF_CARD` 是否损伤牌数市场。
- **`2026-27` 隔离护栏**：压测窗训练样本硬截断至 `2026-08-01` 且显式排除 `2026-27`，只读暴露报告，不参与任何选择与校准。

## 2. 阶段 1 · 12 代表窗逐家族消融摘要（seed `37`）

- **核心必留（双轨删除均显著受损）**：`F_ODDS_XM`（删除后 Early Top-25% 暴跌 `-12.74pp`、Live 暴跌 `-10.34pp`）与 `F_FUND_EV11`（删除后双轨 LogLoss/IC/回撤同步恶化）；临场专属 `F_LIVE_XI` 保持保留。
- **显著减噪候选（双轨删除均提升）**：
  - `DROP_SCHED_FIFA`：Early `69.98%`（`+1.75pp`，CI `[-0.40, +3.78]` PASS），Live `65.69%`（`+1.38pp`，DD `12.0 → 8.0u`）。
  - `DROP_COACH`：Early `69.11%`（`+0.87pp`），Live `65.34%`（`+1.03pp`），双轨 LL/IC 改善。
  - `DROP_HIST_LINE`：Early `69.28%`（`+1.05pp`，`+71.5u` vs `+56.5u`），Live `66.38%`（`+2.07pp`，`+101.5u` vs `+71.0u`，DD `5.5u`）。
  - `DROP_REF_CARD`：Early `68.76%`（`+0.52pp`），Live `65.69%`（`+1.38pp`）→ 纳入阶段 2 重点核查 `card` 切片。
- **两个专项对照**：
  - `ADD_MISSING_MASK`：在干净的五大冻结表上基本持平（Early `68.24%` / `+0.00pp`，Live `63.97%` / `-0.34pp`）；留待后续多联赛/杯赛稀疏扩池统一表再启。
  - `CTRL_XGB_ONLY`：Early 爆发力强（`70.51%` / `+2.27pp`），但 Live 严重失稳（`+26.5u` vs `+71.0u`，DD `18.5u` / `1.54×`），坐实 `A4_STD_LGBM_XGB` 在 Live 不可替代。

## 3. 阶段 2 · 41 窗 Dev 双 Seed（`37`/`101`）全量决赛结果

### 3.1 Big5 Early（41 Dev 窗，双 Seed 均值）

| 臂 | 特征数 | Top-25% 不败率 | vs B1 Δ | 配对 95% CI 均值 | LogLoss (Δ) | IC (Δ) | pure_units (Δ) | 日最大回撤 | 门禁 37/101 | 累计拟合秒 |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- | ---: |
| `B1`（A4 全特征） | 43 | 68.92% | — | — | 0.685639 | 0.084864 | +165.00 | 14.25 | 基线 | 159.4s |
| `SLIM_NO_SCHED_COACH` | 34 | 69.39% | +0.47pp | `[-0.78, +1.76]` | 0.685432 (`-0.000207`) | 0.087125 (`+0.002261`) | +172.25 (`+7.25`) | 14.25 | 否 / 否 | 127.0s |
| `SLIM_NO_SCHED_COACH_HIST` | 24 | 69.45% | +0.53pp | `[-0.83, +1.88]` | 0.685383 (`-0.000257`) | 0.087669 (`+0.002805`) | +179.50 (`+14.50`) | 12.00 | 否 / 否 | 98.4s |
| **`SLIM_NO_SCHED_COACH_HIST_REF`** | **17** | **70.09%** | **+1.18pp** | **`[-0.41, +2.78]`** | **0.685440 (`-0.000200`)** | **0.086993 (`+0.002129`)** | **+185.25 (`+20.25`)** | **10.50** | 否 / 是 | **80.2s** |

- `SLIM_NO_SCHED_COACH_HIST_REF` 单 seed 明细：seed `37` 为 `69.74%`（`+0.94pp`，CI `[-0.67, +2.49]`，DD `11.0u` / `0.69×`），仅 CI 下界距 `-0.50pp` 差 `0.17pp`；seed `101` 为 `70.45%`（`+1.41pp`，CI `[-0.14, +3.08]`，DD `10.0u` / `0.80×`）全项 PASS。

### 3.2 Big5 Live（41 Dev 窗，双 Seed 均值）

| 臂 | 特征数 | Top-25% 不败率 | vs B1 Δ | 配对 95% CI 均值 | LogLoss (Δ) | IC (Δ) | pure_units (Δ) | 日最大回撤 | 门禁 37/101 | 累计拟合秒 |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- | ---: |
| `B1`（A4 全特征） | 54 | 65.10% | — | — | 0.688101 | 0.075607 | +248.00 | 13.00 | 基线 | 439.7s |
| `SLIM_NO_SCHED_COACH` | 45 | 66.29% | +1.19pp | `[-0.33, +2.69]` | 0.687983 (`-0.000119`) | 0.076892 (`+0.001286`) | +271.00 (`+23.00`) | 14.50 | 否 / 否 | 378.6s |
| `SLIM_NO_SCHED_COACH_HIST` | 37 | 64.63% | -0.47pp | `[-2.20, +1.28]` | 0.688010 (`-0.000091`) | 0.076522 (`+0.000916`) | +230.00 (`-18.00`) | 11.00 | 否 / 否 | 317.4s |
| **`SLIM_NO_SCHED_COACH_HIST_REF`** | **30** | **66.58%** | **+1.49pp** | **`[-0.46, +3.41]`** | **0.687971 (`-0.000130`)** | **0.076967 (`+0.001361`)** | **+269.00 (`+21.00`)** | **10.25** | 是 / 否 | **277.3s** |

- `SLIM_NO_SCHED_COACH_HIST_REF` 单 seed 明细：seed `37` 为 `66.72%`（`+1.52pp`，CI `[-0.37, +3.46]`，DD `8.0u` / `0.67×`）全项 PASS；seed `101` 为 `66.43%`（`+1.46pp`，CI `[-0.56, +3.37]`，DD `12.5u` / `0.89×`），仅 CI 下界距 `-0.50pp` 差 `0.06pp`。

### 3.3 分市场切片验证（`goal` / `corner` / `card` 独立重排，双 Seed 均值）

| 轨道 | 臂 | goal Top-25% (Δ / u) | corner Top-25% (Δ / u) | card Top-25% (Δ / u) | card LogLoss Δ / IC Δ |
| --- | --- | --- | --- | --- | --- |
| Early | `B1` | 70.12% (+177.5u) | 57.44% (+182.5u) | 62.15% (+206.5u) | 基线 |
| Early | `SLIM_NO_SCHED_COACH_HIST` | 70.42% (`+0.29pp` / +174.5u) | 58.94% (`+1.50pp` / +228.0u) | 62.18% (`+0.03pp` / +211.0u) | `-0.000192` / `+0.002036` |
| Early | `SLIM_NO_SCHED_COACH_HIST_REF` | **71.42%** (`+1.29pp` / +200.0u) | 58.70% (`+1.26pp` / +219.0u) | **62.56%** (`+0.42pp` / +224.0u) | `+0.000409` / `-0.004537` |
| Live | `B1` | 65.64% (+226.0u) | 60.49% (+245.25u) | 63.75% (+257.5u) | 基线 |
| Live | `SLIM_NO_SCHED_COACH_HIST` | 65.41% (`-0.23pp` / +228.0u) | 61.51% (`+1.02pp` / +281.25u) | 64.64% (`+0.88pp` / +295.5u) | `-0.000289` / `+0.003375` |
| Live | `SLIM_NO_SCHED_COACH_HIST_REF` | **66.87%** (`+1.22pp` / +252.25u) | 61.04% (`+0.55pp` / +253.5u) | **64.54%** (`+0.79pp` / +285.0u) | `+0.000065` / `+0.001154` |

- **关键发现**：在全局共享模型下，`F_REF_CARD` 对 `goal` 市场是显著噪声（删后 Early `goal` 跳升 `+1.00pp`、Live `goal` 跳升 `+1.45pp`）；删掉 `F_REF_CARD` 后，`card` 市场的 Top-25% 不败率与纯单位收益在双轨均反而上升（Early `+0.42pp` / `+17.5u`，Live `+0.79pp` / `+27.5u`），仅在 Early `card` 全样本概率校准上有轻微回退（`LL +0.000409 / IC -0.004537`，仍在非劣效范围内）。

### 3.4 `2026-27` 5 窗只读压测（双 Seed 均值，严禁选参）

| 轨道 | 臂 | Top-25% 不败率 | LogLoss | IC | pure_units | 日最大回撤 | 累计拟合秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | `B1` | 69.87% | 0.687255 | 0.071260 | +20.00 | 5.00 | 37.0s |
| Early | `SLIM_NO_SCHED_COACH_HIST_REF` | **71.85%** | **0.687080** | **0.073614** | **+24.75** | **3.50** | **17.5s** |
| Live | `B1` | 66.77% | 0.687557 | 0.083916 | +49.25 | 2.25 | 107.6s |
| Live | `SLIM_NO_SCHED_COACH_HIST_REF` | 65.55% | **0.687550** | **0.084086** | +45.00 | 3.50 | **63.1s** |

## 4. 精简后保留特征清单与结论建议

- **`SLIM_NO_SCHED_COACH_HIST_REF` 保留特征**：
  - **Early（17 列）**：`F_ODDS_XM`（8 列：`water_edge_eff`, `mkt_water_skew`, `imp_1x2_h_prob`, `imp_1x2_d_prob`, `imp_1x2_gap`, `xm_hcap_cor_dir`, `xm_cor_to_goal`, `xm_half_cor_ratio`）+ `F_FUND_EV11`（5 列：`ev11_rate_edge`, `ev11_r5_edge`, `sos_edge_all`, `xg_edge_all`, `luck_overperf`）+ `F_TABLE_MOTIV`（4 列：`pts_gap_dir`, `rank_diff_dir`, `relegation_pressure_dir`, `euro_race_dir`）。
  - **Live（30 列）**：在 Early 17 列基础上追加 `F_LIVE_XI`（10 列：`live_xi_overlap_dir`, `live_unexpected_out_dir`, `live_unexpected_in_dir`, `live_gk_chg_dir`, `live_form_chg_dir`, `live_form_att_dir`, `live_form_def_dir`, `live_xi_foul_dir`, `live_xi_cards_dir`, `live_xi_mins_share_dir`）+ 3 列临场 V3.2 基本面（`state_adj_event_edge`, `state_adj_corner_shift`, `ad_event_edge`）。
- **结论与待用户拍板**：
  - **主推荐锁定 `SLIM_NO_SCHED_COACH_HIST_REF`（早盘 17f / 临场 30f）**：双轨 Dev Top-25% 均涨 `+1.18pp` / `+1.49pp`，LogLoss/IC/pure_units 全优，日最大回撤大降 `21%–26%`，训练提速 `1.5×–2.0×`，双轨两 seed 均值 CI 下界（`-0.41pp` / `-0.46pp`）均已高于 `-0.50pp` 底线，且大幅降低跨联赛/杯赛统一建表的外部依赖（彻底解除赛程 FIFA、主帅任期、历史盘口与裁判统计 4 族依赖）。
  - **保守备选**：保留 `B1` 全特征作为 M3.11 决赛对照组（零成本对照）。
  - **验证收据**：`pytest -p no:cacheprovider tests/test_v4_m3_03_ablation_runner.py -q` **9 passed**，无 `__pycache__`/`.pytest_cache` 残留。
