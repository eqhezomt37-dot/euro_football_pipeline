# 全局量化口径、防泄漏、性能与文档审计汇总报告（2026-12-02）

> 审计方式：5 路 Codex (`gpt-6-luna --effort high`, `--sandbox read-only`) 并行全库深扫 + 主代理交叉复核。本报告只记录经代码行号核实的有效发现，未改动生产代码与模型。

## 一、底盘确认（无 P0 级未来赛果泄漏）

- **时间因果与防泄漏底盘扎实**：裁判多周期画像（`context_align.py`）、积分榜/排名/xG/PPDA（`multi_season_state.py`）与球队滚动状态均严格按 `(kickoff_utc, fixture_id)` 推进，并在 `150` 分钟完赛冲刷缓冲后才入队，同刻比赛互不可见。
- **训练引擎无外层验证集泄漏**：`v2_engine.py` 的训练集标准化与 `fit_ref_scales` 均严格限定在训练窗口内部完成，未读取验证集统计量。
- **历史 `19:00` 采集无多余请求**：`code/ingest/sync_odds_history_5dollar.py` 已基于分页元数据与时间单调性早停，耗时完全受限于 5Dollar API `40 req/min` 硬限频。

---

## 二、核心逻辑与口径漏洞分级清单（按影响从高到低）

### P0（直接扭曲历史收益、胜率或回测可信度，必先修）

1. **[P0-1] 单队角球/牌数派生盘压低 `0.25 ~ 0.50` 档（生产构表与推理未接入修复）**
   - 位置：[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L1470-L1489)、[v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L86-L115)
   - 机理：未像进球那样通过分布联立反解真实期望均值，直接把右偏总盘等效中位线拆半当均值再套负二项 `team_line_and_hk`，形成二次中位数压缩。实测导致旧 `V3.0` 全市场盲买单队大牌在 Dev 3 季自带 `+1.95%` ROI（`2026-27` 高达 `+6.89%`）；现役 `V3.0` 在 `2026-27` 真实 `19:00` 的 `208` 注中，高达 `70%`（`145` 注）是单队大牌/大角。
   - 状态：已在 `water_lines.py` 实现 `solve_nb_means` 并在 `EXP-V31-derived-nb-fix` 实测验证，修复后 Dev 3 季盲买大/小牌回归对称抽水（`-5.76% / -3.12%`），待全量重训拍板后接入生产。

2. **[P0-2] `19:00` / `opening` 早盘回测残留 4 个收盘盘口特征（隐蔽收盘泄漏）**
   - 位置：[run_v30_early_dewater.py](file:///d:/euro_football_pipeline/model/experiments/run_v30_early_dewater.py#L344-L369)、[run_v30_early_dewater.py](file:///d:/euro_football_pipeline/model/experiments/run_v30_early_dewater.py#L700-L715)、[run_v31_derived_nb_fix.py](file:///d:/euro_football_pipeline/model/experiments/run_v31_derived_nb_fix.py#L52)
   - 机理：`_opening_frame` 替换 `19:00` / `opening` 盘口时，更新了 `line / eff_line / hk_odds / line_adv / tgt_margin_mean / tgt_vs_hist_gap / ev11_rate_edge / water_edge_eff / imp_1x2_*`，但**漏改了 4 个同样依赖当场盘口线的特征**：`tgt_unit_mean`、`tgt_margin_sharpe`、`ev11_r5_edge`、`sos_edge_all`（以及跨市场等效线 `xm_hcap_cor_dir / xm_cor_to_goal / xm_half_cor_ratio`）。在 `19:00` 到临开球发生变盘的 `~18.3%` 比赛里，早盘评估仍间接吃到了收盘盘口信息。
   - 建议：在 `_opening_frame` 及后续真实 `19:00` 构表链路中，按 `19:00` 盘口完整重算上述全部盘口依赖特征，彻底根除收盘信息残留。

---

### P1（明显特征口径偏差、训练-推理漂移或统计失真）

3. **[P1-1] 单队盘（`team_total`）将双队合计与主客差特征混入**
   - 位置：[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L1262-L1267)、[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L1366-L1399)、[v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L918-L939)
   - 机理：`team_total` 的 `h_sign = a_sign = dir_sign`，导致主/客单队盘的 `xg_edge_all`、`luck_overperf`、休息/赛程、FIFA、教练连续性仍按主客双队合并；`pts_gap_dir / rank_diff_dir / ref_home_bias_dir` 等主客差值直接乘以大小方向，对客队单队盘语义错位。
   - 建议：若 `V3.1` 仍保留单队盘，按目标球队（主队或客队）单独投影；若 `V3.1` 精简为纯真盘池，该问题随单队盘退出自动消除。

4. **[P1-2] 离线与在线两处状态推进漂移（`continuity_w_dir` & `sandwich_euro_dir`）**
   - 位置：[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L813-L819) vs [v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L661-L665)；[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L876-L884) vs [v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L708-L715)
   - 机理：离线在特征产出时立即写 `team_last_coach_end_prev`（未等 `150` 分钟缓冲），线上不写；离线查未来杯赛用 `bisect_left` 未排除 `d == k_dt`，线上用 `bisect_right` 严格要求 `d > k_dt`。
   - 建议：两端统一为 `150` 分钟已缓冲状态更新，并统一使用 `bisect_right` 严格未来边界。

5. **[P1-3] `V3_0_EARLY_CLEAN` 存在 2 个 `pair_diff` 恒零死特征**
   - 位置：[feature_sets.py](file:///d:/euro_football_pipeline/model/core/feature_sets.py#L194-L199)、[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L1373)、[build_big5_v2.py](file:///d:/euro_football_pipeline/model/features/build_big5_v2.py#L1405)、[v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L1041)
   - 机理：`has_ev11_mask` 与 `is_bookmaker_crown` 在同一 `pair_id` 双边取值相同，经 `make_pair_diff` 差分后恒为 `0`（且 `is_bookmaker_crown` 线上恒写 `0.0`）。
   - 建议：在 `V3.1` 特征集中直接剔除这 2 个死特征。

6. **[P1-4] 半场主让角* 的池归属与混训同场重复加权**
   - 位置：[water_lines.py](file:///d:/euro_football_pipeline/model/features/water_lines.py#L412)、[pools.py](file:///d:/euro_football_pipeline/model/core/pools.py#L47)、[v2_engine.py](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L618)
   - 机理：`corner_asian_half` 由全场让角 `×0.50` 的取整残差反推理论港水，却归在 `Real_Asian` 标签下；且 `all_20` 混训时同场真盘与合成盘按行等权拼接，未按比赛归一化权重。
   - 建议：统计纯真盘时严格限定 `is_star == 0`（9 个直出盘，排除观察池 `corner_asian` 为 8 个正式直出盘）；混训时通过独立纯真盘对照组（`v31_real_only`）核验混训是否真的带来净增益。

7. **[P1-5] 统计口径、求解器收敛校验与影子轨过滤**
   - 位置：[run_v30_live_ab.py](file:///d:/euro_football_pipeline/model/experiments/run_v30_live_ab.py#L152-L160)、[water_lines.py](file:///d:/euro_football_pipeline/model/features/water_lines.py#L328-L337)、[predict_daily.py](file:///d:/euro_football_pipeline/model/pipelines/predict_daily.py#L845-L852)
   - 机理：`_metrics` 把半仓 `stake` 乘进了纯 `unit_sum / unit_max_dd`，违反规范第 4 节；`solve_nb_means` 仅判 `res.success` 可能放行大残差解或静默退回旧拆半口径；`predict_daily.py` 影子轨（当前 `shadow=null`）未复用生产过滤门禁。
   - 建议：纯 `unit` 与 `unit_max_dd` 仅用原始 `unit`；`solve_nb_means` 严格校验 `max(abs(fun)) < 1e-3` 与有限值，失败返回 `None` 不回退旧公式；影子轨复用生产候选过滤。

8. **[P1-6] 理论退档港水估算 `estimate_shifted_hk` 不可当真实报价**
   - 位置：[water_lines.py](file:///d:/euro_football_pipeline/model/features/water_lines.py#L438)、[pools.py](file:///d:/euro_football_pipeline/model/core/pools.py#L132)
   - 机理：按 `p + 0.25/kappa` 线性近似退档水位，未考虑离散走盘概率变化。当前生产执行口径为原盘直打（`orig_main`），未直接受影响，但若未来重测退档策略须以真实替代盘口或分布重算为准。

---

### P2 / P3（边界隐患与中长期改进）

- **[P2-1] `effective_cards` 两黄变红匹配**：[settlement.py](file:///d:/euro_football_pipeline/code/core/settlement.py#L158) 依赖同队同分钟黄/红配对，若同一分钟发生独立黄牌和直红可能误扣 1 张；另历史 `fixtures.home_yellows` 与 `raw_json.cards` 在 13 场老比赛存在 1 张牌差异，离线重算须统一以 `fixtures.home_yellows/reds` 为准。
- **[P2-2] 负二项 `r` 参数、相关性与高均值截断网格**：[water_lines.py](file:///d:/euro_football_pipeline/model/features/water_lines.py#L43) 固定 `r` 且假设主客独立，高均值（`mu > 14`）时固定 `k_max` 截断尾部会引入偏移，后续可改为按 `mu` 动态扩展网格并做分联赛敏感度校验。
- **[P2-3] 同刻比赛回撤排序与 `antisym.py` 缺失值填零**：[run_v30_live_ab.py](file:///d:/euro_football_pipeline/model/experiments/run_v30_live_ab.py#L145) 同刻比赛按 `match_id` 顺序算逐笔回撤会轻微抖动（建议按开球时点汇总后算回撤）；[antisym.py](file:///d:/euro_football_pipeline/model/core/antisym.py#L18) 对单边缺失填 0、不完整对偶原样返回。
- **[P2-4] 离线 `all_20` 报表与线上观察池口径**：离线汇报正式单时应始终默认按线上 `excl_corner_hcap` 剔除观察玩法，并单列观察池。
- **[P2-5] 裁判姓名采集时间审计 & BTTS `tgt_unit_mean` 分支一致**：[context_align.py](file:///d:/euro_football_pipeline/model/features/context_align.py#L344) 裁判指派名未按早盘采集时点过滤；BTTS 在离线/在线的 `tgt_unit_mean` 回退条件不同（V3.0 未用 BTTS，不影响当前生产）。
- **[P3]** 合法 `.25` 步长以外盘口的银行家舍入差异（`round()` vs `ROUND_HALF_UP`）；`evaluation.py` S3 测试函数用二元公式选单（未进生产）。

---

## 三、全链路性能瓶颈与提速方案（按收益/改动比排序）

| 优先级 | 分类 | 提速点 | 位置 | 瓶颈根因 | 预估收益与改法 |
| --- | --- | --- | --- | --- | --- |
| 1 | **E0** | 训练矩阵按需构建与及时释放 | [v2_engine.py](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L613)、[L669](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L669)、[L856](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L856) | 多视角 `X_tr / X_s` 长期驻留缓存，且 `fit_ref_scales` 又为 80% head 构造第二套校准矩阵，单进程峰值冲到 `9 ~ 10 GiB` | 削减数 GiB 峰值；若压至 `4 ~ 5 GiB` 可安全开 `workers=3 ~ 4`，35 窗训练整体提速约 **`1.5 ~ 2×`** |
| 2 | **E0** | 日推状态检查点与 SQL 窄查询 | [v2_prematch.py](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L430)、[L530](file:///d:/euro_football_pipeline/model/features/v2_prematch.py#L530)、[predict_daily.py](file:///d:/euro_football_pipeline/model/pipelines/predict_daily.py#L209) | 每天推 ~10 场却全库重算全历史裁判/跨季状态、全表扫赛程与阵容快照、全量读 3 份 CSV | 日推阶段预计提速 **`5 ~ 30×`**（从几十秒压到秒级） |
| 3 | **E0** | 统一 `orjson` 解析 + `HistoryEventBuffer` 有序堆弹出 | [run_v30_early_dewater.py](file:///d:/euro_football_pipeline/model/experiments/run_v30_early_dewater.py#L131)、[history_buffer.py](file:///d:/euro_football_pipeline/model/features/history_buffer.py#L38) | 标准库 `json.loads` 与每场全量扫描 pending 队列、反复解析时间戳 | 构表局部提速 `1.2 ~ 3×` |
| 4 | **E1** | `Derived_Star` 重放增量统计 + 差分矩阵源头 `float32` | [run_v31_derived_nb_fix.py](file:///d:/euro_football_pipeline/model/experiments/run_v31_derived_nb_fix.py#L409)、[antisym.py](file:///d:/euro_football_pipeline/model/core/antisym.py#L13) | 重复构建历史 list 与 float64 临时差分矩阵 | 局部提速 `2 ~ 5×`，减少双精度峰值内存 |
| 5 | **E2** | 评估校准重训开销（`fit_ref_scales`）与模型族计时 | [v2_engine.py](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L335)、[L856](file:///d:/euro_football_pipeline/model/core/v2_engine.py#L856) | `fit_ref_scales` 对 80% head 再训一遍增加 `50% ~ 80%` 训练量；当前缺少分模型族计时 | 先加轻量耗时打点定位 5 个模型族真实占比，再决定是否做 E2 算法替代 |

---

## 四、受影响历史实验与文档修订清单

### 1. `research/ledger.csv` 逐条定性
- **第 2 ~ 20 行（`2026-11-29_*`、`ENGINE-001`、`EXP-P5-01` ~ `EXP-P7-04`）**：**不受本次角/牌派生盘偏置影响**（纯真盘或工程研究；旧 `legacy_unbound` 保持原失效/未定论状态）。
- **第 21 行 `EXP-P7-05_derived_star_eval`**：**直接受影响（待 `V3.1` 重测）**——6 个单队角/牌盘口及合并池结论失效，撤回单队牌/角纳入建议；`Real_Executable` 与单队进球分项保留。
- **第 22 行 `EXP-V30-upgrade-verify`**：**部分受影响（待 `V3.1` 重测）**——`all_20` 胜出与混池阈值受角/牌派生盘污染；独立 `real_9` 真盘对照组有效。
- **第 23 行 `EXP-V30-live-ab`**：**部分受影响（待 `V3.1` 重测）**——早临均在 `all_20` 混训，排序与协同幅度待干净模型复测。
- **第 24 行 `EXP-V30-early-dewater`**：**部分受影响（待 `V3.1` 重测）**——真实 `19:00` 采集与覆盖统计完全有效；但 `all_20` 模型表现受角/牌偏置影响，且 `_opening_frame` 存在 P0-2 盘口特征漏重算问题，保留/领先结论待修复后复测。

### 2. 受影响文档与已发现的文档-代码脱节
- **需立刻标红警示（不销毁历史数字）**：
  - `research/ledger.csv`（第 21–24 行）
  - `docs/数据已知事实与例外台账.md`（第 49–54 行旁新增单队角/牌偏置与 `19:00` 特征重算边界记录）
  - `HANDOFF.md`（第 5、19–22、29–31、50–56 行）
  - `docs/进度说明.md`（第 28、30–32 行）
  - 4 份实验 `summary.md` 顶部加“待 `V3.1` 重测”醒目警示
- **顺手查出的历史文档-代码打架（待本轮/升级时统一纠偏）**：
  - `docs/模型版本演进志.md:10` 仍写“日常部署仍为 V1”（实际 `active.json` 为 `V3.0`）。
  - `docs/archive/研究发现与模型全景.md:15,133-142` 仍写 `V2.4 / V2.5` 生产、单队派生盘“待研究”。
  - `docs/V3演进蓝图与产品策略指导.md:18-19,78` 仍写旧 `V2.5` 阈值 `1.7` 与早盘 `08:00`（现行为 `1.6 / 1.8 / 2.0 / 2.2` 与 `19:00`）。
  - `docs/archive/decisions/ADR-004_V3扩池评估与双口径迭代规范.md:23-24,36` 仍写 `V2.5` 现役且把已实现的队级半场占比写成“待改项”。
  - `docs/数据口径与运行手册.md:14` 漏记新增的 `fixture_odds_history` 赛前 ticks 表。
