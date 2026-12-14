# 三条扩展线反哺体检与漏洞审计

喵~ 本审计只读加载 3 个 `active.json` 指向的生产 joblib、推理源码和现有 OOF。没有训练模型、没有连接或写入生产数据库；报告和 CSV 只落在本目录。每个输入在运行前后做 SHA-256 对照，包哈希另与 `active.json` 核验。

## 结论

- 三个生产包的 active 哈希均应匹配（见 `outputs/package_registry.csv`）；模型特征数、标准化参数和线性校准权重已完整导出。
- ww / JC 对原始 NaN 使用训练中位数 `med`，不是 0；早盘 4 个盘口变化列会 `fillna(0)`，但这些列训练中位数也是 0，包内 0 值偏移最大仅 0.053σ，未发现极端假信号证据.
- zc 推理先把不可算的 5 个校准特征用 0 构造，再直接标准化；实际包中最大偏移为 0.328σ（Elo 残差），没有达到背景中描述的极端量级。ClubElo 缺失时回退 national Elo；两者都缺时 Elo 残差归 0。
- 现有实水 OOF 对 ww / JC 支持产品级方案消融，但没有保存逐场赔率、票腿与门槛前候选，无法严格复算 p/赔率/edge 每条门槛的单项 LOO；这些阈值的去留标为待补证，不凭总账推因果。传足已有固定门槛与 Top50 重选的逐期预算账，可进行真实门槛 LOO 对照。

## 真模型包与特征缩放

| 产品线 | 包 | 模型 | 训练样本 | 特征数 | active 哈希 |
|---|---|---|---:|---:|---|
| ww_win_dd | `ww_win_dd_ens.joblib` | `ww_win_dd_v2_ens_l2_120` | 7673 | 59 | 匹配 |
| jc_big5_2x1 | `jc_big5_lin_avg.joblib` | `jc_big5_lin_avg_06_12_20` | 7673 | 59 | 匹配 |
| zc_leadgen | `zc_leadgen_base.joblib` | `zc_leadgen_5feat_temp_v1` | 8843 | 5 | 匹配 |

缺失为 0 时的未截断偏移 `z=(0-mu)/sd`、中位数填充偏移以及部署前置 0 处理特征见 `outputs/feature_scaling.csv`。ww/JC 通用标准化随后将值截断到 ±5σ，传足校准截断到 ±3.5σ。

### ww_win_dd

特征：line, hk_odds, opp_hk_odds, water_edge_eff, mkt_water_skew, open_bm_spread, open_line_shift_abs, imp_1x2_h_prob, imp_1x2_d_prob, imp_1x2_gap, season_win_bayes, ha_win_bayes, ewm_unit_mean, r3_unit_mean, r5_unit_mean, trend_unit, margin_mean, margin_sharpe, sos_edge_all, xg_edge_all, xg_edge_r5, luck_overperf, ppda_edge, field_tilt_edge, box_touches_edge, ev11_rate_edge, ev11_r5_edge, pts_gap_dir, rank_diff_dir, relegation_pressure_dir, euro_race_dir, rest_days_dir, games_7d_dir, games_14d_dir, sandwich_euro_dir, fifa_callups_dir, new_coach_w5_dir, continuity_w_dir, tm_injury_lag1d_dir, tm_fresh_injury_lag1d_dir, tm_susp_lag1d_dir, gl_line, gl_hk_odds, luck_overperf_goal, xga_edge_all, xg_xga_matchup, sos_edge_loo, line_move_24h, hk_move_24h, line_move_6h, hk_move_6h, elo_mean, elo_diff_dir, elo_win_prob_gap, pin_vs_b365_prob_diff, pin_vs_b365_line_diff, ad_attack_diff, ad_defense_allow_edge, state_adj_event_edge。

| θ 特征权重排名 | 合并绝对权重占比 |
|---|---:|
| `ppda_edge` | 4.1% |
| `continuity_w_dir` | 3.5% |
| `season_win_bayes` | 3.3% |

### jc_big5_2x1

特征：line, hk_odds, opp_hk_odds, water_edge_eff, mkt_water_skew, open_bm_spread, open_line_shift_abs, imp_1x2_h_prob, imp_1x2_d_prob, imp_1x2_gap, season_win_bayes, ha_win_bayes, ewm_unit_mean, r3_unit_mean, r5_unit_mean, trend_unit, margin_mean, margin_sharpe, sos_edge_all, xg_edge_all, xg_edge_r5, luck_overperf, ppda_edge, field_tilt_edge, box_touches_edge, ev11_rate_edge, ev11_r5_edge, pts_gap_dir, rank_diff_dir, relegation_pressure_dir, euro_race_dir, rest_days_dir, games_7d_dir, games_14d_dir, sandwich_euro_dir, fifa_callups_dir, new_coach_w5_dir, continuity_w_dir, tm_injury_lag1d_dir, tm_fresh_injury_lag1d_dir, tm_susp_lag1d_dir, gl_line, gl_hk_odds, luck_overperf_goal, xga_edge_all, xg_xga_matchup, sos_edge_loo, line_move_24h, hk_move_24h, line_move_6h, hk_move_6h, elo_mean, elo_diff_dir, elo_win_prob_gap, pin_vs_b365_prob_diff, pin_vs_b365_line_diff, ad_attack_diff, ad_defense_allow_edge, state_adj_event_edge。

| θ 特征权重排名 | 合并绝对权重占比 |
|---|---:|
| `ppda_edge` | 4.3% |
| `continuity_w_dir` | 3.5% |
| `season_win_bayes` | 3.3% |

### zc_leadgen

特征：2.65-total_line, p_home-elo_home_prob, opening_home_drift, current_draw-opening_draw, ww_home-ahgl_home。

| θ 特征权重排名 | 合并绝对权重占比 |
|---|---:|
| `current_draw-opening_draw` | 28.6% |
| `ww_home-ahgl_home` | 28.4% |
| `opening_home_drift` | 20.9% |

## 线上门禁与真实故障链

| 产品线 | 当前代码边界 | 可达数据问题与结论 |
|---|---|---|
| ww 胜/双平 | `predict_addons.py:2005–2076, 641–776`；R5+；胜单还需 AH 绝对值 ≥1 且避开 V3.3 官方主推；双平还需 AH ≤1.25 与大小球/欧赔反解。 | 1X2 主先验是独立门禁，缺 Bet365 1X2 即被 `valid_mask` 剔除；单缺 Pinnacle/Crown 不直接剔除，交由 prior builder 使用可用市场。双平需要 AH、总球线以及市场参数，缺价时无候选。缺 Elo/近期赛程对可选 59 列执行中位数补值；`team_played_min` 非数值会硬报错。 |
| JC 2串1 | `predict_addons.py:515–638, 2171–2223`；R5+、逐腿赔率 ≥1.25、组合总赔 2.00–2.70、p_hit ≥0.35、EV ≥−0.08、不同比赛且每场最多出现一次。 | 主市场和 Bet365 1X2 门禁同 ww；竞彩在售批次限定北京时间 18:55–19:00、五大联赛、销售中、并按联赛/比赛日/主客队双向唯一匹配。精确名与简称优先，严格双向唯一前缀兜底；歧义禁止降级，未匹配明确告警。 |
| zc 任9/14 | `predict_addons.py:780–825, 2325–2552`；黄金季 9/15–5/10；截售前 185–180 分钟定稿；任9/14 均用冻结分数门槛。 | 主库队名、联赛、北京时间比赛日唯一绑定；ClubElo 缺失会回退 national Elo；外盘 1X2、AH、大小球分别记录首末有效价，单盘缺失可由另一完整概率源补足。所有外盘失效时按队名/日期查当期竞彩 HAD，再回退期次参考赔率；两类也缺失则基础概率 NaN，实际无法出单。 |

早盘 18:55–19:00 窗口与传足截售窗口均按代码实现；竞彩漏匹配不是静默成功，且传足赔率补抓限定 `5Dollar` 与匹配球队。未发现证据足够的绕过主库只读门禁或把晚盘混入早盘路径。

## 现有 OOF 证据

### ww / JC 七档概率 OOF

| 产品线 | 赛季 | 样本 | LogLoss |
|---|---|---:|---:|
| ww_win_dd | 23/24 | 1751 | 1.69622 |
| ww_win_dd | 24/25 | 1748 | 1.70260 |
| ww_win_dd | 25/26 | 1748 | 1.70550 |
| ww_win_dd | 26/27 Ref | 607 | 1.73009 |
| ww_win_dd | Dev | 5247 | 1.70144 |
| jc_big5_2x1 | 23/24 | 1751 | 1.69549 |
| jc_big5_2x1 | 24/25 | 1748 | 1.70262 |
| jc_big5_2x1 | 25/26 | 1748 | 1.70608 |
| jc_big5_2x1 | 26/27 Ref | 607 | 1.72967 |
| jc_big5_2x1 | Dev | 5247 | 1.70140 |

该概率 OOF 来自 `EXP-ADDON-ABLATION-TIME-TM/addon_ablation_oof.parquet`，Dev 为 23/24–25/26，26/27 单列为开放参考季。历史产品真实选单实水消融摘要（含票数、胜率、实水净收益、ROI 和回撤）来自同目录正式 `report.md`，逐行导出在 `outputs/ww_jc_product_loo.csv`。

#### 主任 2串1 OOF 方案消融

| 方案 | 赛季 | 单数 | 胜率 | 实水净收益 | 实水 ROI | 现金回撤 |
|---|---|---:|---:|---:|---:|---:|
| B0_full59 | Dev | 91 | 47.3% | +12.73 | +13.99% | 7.89 |
| B0_full59 | 23/24 | 13 | 38.5% | -0.59 | -4.54% | 4.00 |
| B0_full59 | 24/25 | 39 | 51.3% | +9.06 | +23.23% | 2.00 |
| B0_full59 | 25/26 | 39 | 46.2% | +4.27 | +10.94% | 7.89 |
| B0_full59 | 26/27 | 9 | 55.6% | +3.72 | +41.30% | 2.00 |
| A1_no_move4 | Dev | 93 | 47.3% | +13.80 | +14.84% | 7.89 |
| A1_no_move4 | 23/24 | 12 | 41.7% | +0.32 | +2.64% | 4.00 |
| A1_no_move4 | 24/25 | 40 | 50.0% | +8.39 | +20.97% | 3.69 |
| A1_no_move4 | 25/26 | 41 | 46.3% | +5.10 | +12.44% | 7.89 |
| A1_no_move4 | 26/27 | 9 | 44.4% | +1.15 | +12.79% | 2.00 |
| A2_no_tm3 | Dev | 74 | 50.0% | +15.12 | +20.43% | 4.55 |
| A2_no_tm3 | 23/24 | 8 | 50.0% | +1.50 | +18.71% | 3.00 |
| A2_no_tm3 | 24/25 | 30 | 50.0% | +5.69 | +18.98% | 3.50 |
| A2_no_tm3 | 25/26 | 36 | 50.0% | +7.93 | +22.03% | 4.55 |
| A2_no_tm3 | 26/27 | 9 | 44.4% | +1.28 | +14.21% | 2.00 |
| A3_planC_no7 | Dev | 75 | 46.7% | +9.85 | +13.14% | 6.90 |
| A3_planC_no7 | 23/24 | 7 | 42.9% | +0.43 | +6.10% | 3.00 |
| A3_planC_no7 | 24/25 | 31 | 48.4% | +4.71 | +15.18% | 3.50 |
| A3_planC_no7 | 25/26 | 37 | 45.9% | +4.72 | +12.76% | 6.90 |
| A3_planC_no7 | 26/27 | 11 | 45.5% | +1.90 | +17.28% | 2.52 |

#### ww 合并 OOF 方案消融

| 方案 | 赛季 | 单数 | 胜率 | 实水净收益 | 实水 ROI | 现金回撤 |
|---|---|---:|---:|---:|---:|---:|
| B0_full59 | Dev | 258 | 70.2% | +12.70 | +4.92% | 8.08 |
| B0_full59 | 23/24 | 82 | 73.2% | +6.65 | +8.11% | 2.98 |
| B0_full59 | 24/25 | 86 | 65.1% | -1.47 | -1.70% | 8.08 |
| B0_full59 | 25/26 | 90 | 72.2% | +7.52 | +8.35% | 5.09 |
| B0_full59 | 26/27 | 24 | 83.3% | +5.10 | +21.25% | 1.00 |
| A1_no_move4 | Dev | 262 | 69.1% | +7.95 | +3.04% | 9.95 |
| A1_no_move4 | 23/24 | 77 | 70.1% | +1.91 | +2.48% | 4.72 |
| A1_no_move4 | 24/25 | 91 | 65.9% | -0.34 | -0.38% | 9.95 |
| A1_no_move4 | 25/26 | 94 | 71.3% | +6.39 | +6.79% | 6.05 |
| A1_no_move4 | 26/27 | 25 | 84.0% | +5.60 | +22.40% | 1.00 |
| A2_no_tm3 | Dev | 271 | 69.0% | +8.85 | +3.27% | 11.90 |
| A2_no_tm3 | 23/24 | 81 | 70.4% | +3.04 | +3.75% | 4.70 |
| A2_no_tm3 | 24/25 | 90 | 63.3% | -4.63 | -5.15% | 11.91 |
| A2_no_tm3 | 25/26 | 100 | 73.0% | +10.45 | +10.45% | 4.07 |
| A2_no_tm3 | 26/27 | 26 | 80.8% | +4.60 | +17.69% | 1.00 |
| A3_planC_no7 | Dev | 263 | 68.4% | +5.20 | +1.98% | 10.59 |
| A3_planC_no7 | 23/24 | 80 | 68.8% | +0.53 | +0.66% | 3.98 |
| A3_planC_no7 | 24/25 | 90 | 64.4% | -3.09 | -3.43% | 10.59 |
| A3_planC_no7 | 25/26 | 93 | 72.0% | +7.77 | +8.35% | 3.88 |
| A3_planC_no7 | 26/27 | 25 | 80.0% | +4.10 | +16.40% | 1.00 |

**解释边界：** `A1_no_move4 / A2_no_tm3 / A3_planC_no7` 是特征组消融，不是 ww 的 p/赔率/edge 过滤器或 JC Rule-B 单门槛 LOO。当前落盘的扩展 OOF 只有模型概率，不含当时 JC HAD/HHAD 赔率与逐候选过滤标记，因此这类规则 LOO 标为 `[UNKNOWN - 待人工确认]`；不宣称门槛赚钱或拖累。正式账显示 B0 Dev 主任 91 注、实水 +12.73u（+13.99%），A3 为 75 注、+9.85u（+13.14%）；ww 合并 B0 258 注、+12.70u（+4.92%），A3 263 注、+5.20u（+1.98%）。26/27 小样本仅作开放参考。

### zc Top50 门槛 LOO

固定基线与按阈值重选的逐期台账对照；任9 预算 1296 元，任14 预算 6144 元。下表指标按票/期命中率计算，任选奖金及 ROI 不在该 OOF 台账中，不虚构收益。

| 玩法 | 赛季 | 口径 | 覆盖期 | 出票期 | 命中期 | 命中率 | 支出元 | 平均阈值 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 任 9 | 23/24 | fixed_base | 119 | 73 | 39 | 53.4% | 89298 | 0.3968 |
| 任 9 | 23/24 | reselected_top50 | 119 | 71 | 38 | 53.5% | 86976 | 0.3968 |
| 任 9 | 24/25 | fixed_base | 127 | 42 | 27 | 64.3% | 51120 | 0.4434 |
| 任 9 | 24/25 | reselected_top50 | 127 | 43 | 26 | 60.5% | 52308 | 0.4434 |
| 任 9 | 25/26 | fixed_base | 131 | 48 | 26 | 54.2% | 58992 | 0.4035 |
| 任 9 | 25/26 | reselected_top50 | 131 | 46 | 25 | 54.3% | 56616 | 0.4035 |
| 任 9 | 26/27 Ref | fixed_base | 46 | 26 | 16 | 61.5% | 31338 | 0.3902 |
| 任 9 | 26/27 Ref | reselected_top50 | 46 | 26 | 16 | 61.5% | 31338 | 0.3902 |
| 任 9 | Dev 23/24–25/26 | fixed_base | 377 | 163 | 92 | 56.4% | 199410 | 0.4148 |
| 任 9 | Dev 23/24–25/26 | reselected_top50 | 377 | 160 | 89 | 55.6% | 195900 | 0.4148 |
| 任 14 | 23/24 | fixed_base | 61 | 39 | 15 | 38.5% | 225990 | 0.0558 |
| 任 14 | 23/24 | reselected_top50 | 61 | 39 | 15 | 38.5% | 225990 | 0.0558 |
| 任 14 | 24/25 | fixed_base | 75 | 27 | 9 | 33.3% | 157464 | 0.0695 |
| 任 14 | 24/25 | reselected_top50 | 75 | 27 | 9 | 33.3% | 157464 | 0.0695 |
| 任 14 | 25/26 | fixed_base | 78 | 21 | 10 | 47.6% | 122472 | 0.0602 |
| 任 14 | 25/26 | reselected_top50 | 78 | 21 | 10 | 47.6% | 122472 | 0.0602 |
| 任 14 | 26/27 Ref | fixed_base | 22 | 13 | 6 | 46.2% | 75816 | 0.0548 |
| 任 14 | 26/27 Ref | reselected_top50 | 22 | 14 | 7 | 50.0% | 81648 | 0.0548 |
| 任 14 | Dev 23/24–25/26 | fixed_base | 214 | 87 | 34 | 39.1% | 505926 | 0.0622 |
| 任 14 | Dev 23/24–25/26 | reselected_top50 | 214 | 87 | 34 | 39.1% | 505926 | 0.0622 |

Dev 按 23/24–25/26 汇总、26/27 单列开放参考。固定预算账中，Top50 重选门槛任9 1296 元在 Dev 由 92/163（56.44%）变为 89/160（55.63%），出票少 3 期且命中少 3 期；任14 6144 元两组均出票 87 期、命中均 34 期（39.08%）。26/27 Ref 任9 两组均 16/26；任14 从 6/13 到 7/14。Dev 数据不支持任9 Top50 的命中改善，任14 Dev 无变化；开放参考季只作描述。奖金/ROI 不在 OOF 台账中。逐季门槛及计数见 `outputs/zc_gate_loo.csv`。红旗只写入展示标签，不参与概率或组票；当前数据没有红旗过滤对照组，故不建议据标签直接拒票。

## 反哺优先级

| 优先级 | 建议 | 实证/代码锚点 | 预期收益与成本 |
|---|---|---|---|
| P0 | 本轮未发现达到 80% 置信度的线上严重故障链；暂不列 P0 生产修复。 | 包哈希一致、早盘/临盘门禁有效；详见线上边界审计。 | 不按背景假设误报；本轮零生产改动。 |
| P1 | 任9 Top50 门槛做影子而不继续收紧；任14 保持现阈值并积累前向验证。 | Dev 任9 1296 元 92/163（56.44%）→89/160（55.63%）；任14 6144 元两口径都是 34/87（39.08%）。 | 任9 重选少 3 个命中，任14 无变化；低改动，命中率仍不能替代奖金/ROI。 |
| P2 | zc 记录 5 个校准特征的缺失率，后续按季消融真实缺失与 0 回退。 | `predict_addons.py:807–825`；当前包 0 值偏移最大 0.328σ，尚无单特征 OOF 消融。 | 预期收益待测；轻量诊断，不建议仅凭此偏移改校准口径。 |
| P2 | ww 双平 haircut、胜单阈值和 JC Rule-B 各条件做逐条件 LOO，保留原始报价/候选过滤原因/结算键。 | `predict_addons.py:641–776`、`515–638`；当前 OOF parquet 无这些列，标记 `[UNKNOWN - 待人工确认]`。 | 可以分辨真门槛与虚门槛，预期收益暂不可量化；需补建轻量诊断明细，零重训。 |
| P2 | 红旗继续只展示不拦截，直到同季匹配对照与逐票反事实证明净收益。 | `predict_addons.py:828–857` 明确只算热门场标签；ZC 生产审计报告指出匹配样本仅 7 场。 | 防止小样本标签削弱命中；改动成本低，收益目前未知。 |

## 复现与边界

运行：`PYTHONDONTWRITEBYTECODE=1 python -B -u research/experiments/EXP-T3-ADDONS-AUDIT/audit_addons.py`。脚本不调用生产推理、训练入口或数据库，只读读取包、parquet、现存审计 CSV/报告；写入 `outputs/*.csv` 与本报告。

OOF 中 2022/23 为预热，2023–2026 的传足表是既有逐季因果门槛实验；26/27 为未完开放参考季。规则收益仅引用已审计真实产品账，不外推。未访问主库因此本次不核验数据库记录本身，也不修改 `model/`、`code/`、`scripts/`、`docs/`、`tests/`。
