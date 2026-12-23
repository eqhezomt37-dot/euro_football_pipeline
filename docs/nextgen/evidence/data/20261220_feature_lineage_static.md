# M0.08：早盘特征血缘与标签成熟静态审计

- 源码基线：`21d226899d3f2adc40bd099f98d785467f1eb5c2`；范围：`big5_v32_dataset.parquet` → `early1900_builder` → `big5_v32_early1900_dataset.parquet`，以及独立早盘 S 级辅助表。**静态审计，不是数据/生产验收**。未打开真实 SQLite、Parquet 或 RawOOF；未改代码、门禁或交接入口。
- [22/23 英超让球试点](20261219_dev_join_coverage.md#测量)报告了 99 列非空计数和 6 个缺失列名，没有交付选列程序、99 个有序列名或列集合指纹。固定提交内搜索 `558/576`、`740/760` 和「99 个特征列」仅命中该报告，覆盖 JSON 也无列清单。因此**该次试点的有序 99 列身份为 `UNKNOWN`**，只有报告点名的六列能直接对上。本回执逐项追踪 **90 项源码显式数值候选 + 9 项上下文字段**；这是便于本机对照的静态盘点，不声称复原了试点的 99 列。
- 早盘生产配方 V3.4 在 [ModelSpec](../../../../model/configs/__init__.py#L264-L273) 使用 `V3_3_EARLY_CLEAN`，由 [注册表](../../../../model/core/feature_sets.py#L206-L247) 解析到 `V3_1_EARLY_CLEAN`，其通用集合 43 列，各玩法视角另有过滤。试点 99 列既不是这 43 列，也不等于模型最终消费向量。特别是 `xg_edge_r5`、`ppda_edge`、`field_tilt_edge`、`box_touches_edge` 不在该通用集合；`xg_edge_all` 和 `luck_overperf` 在通用集合，但玩法过滤另计。不能把缺 99 项中的某列直接认作模型不可评分；也不能用缺失填补代替可用时间证明。

## 读法与上游原始字段

- B = [`build_big5_v2_dataset`](../../../../model/features/build_big5_v2.py#L1456-L1595) 逐合同输出。E1 = [`_opening_frame`](../../../../model/features/early1900_builder.py#L532-L639)；E2 = [`_target_history`](../../../../model/features/early1900_builder.py#L691-L734)；E3 = [`_repair_asof`](../../../../model/features/early1900_builder.py#L839-L923)，只在有盘且命中联赛滞后完赛判定的场次重放指定列，不是全列重建；E4 = [最终清理与落盘](../../../../model/features/early1900_builder.py#L984-L1044)。“继承”指该列未在早盘重投影/回放中显式覆盖，值来自输入底表。
- 任一表行的 `UNKNOWN` 指**交付底表/辅助表未保留相应值的独立 `available_at` 或证明**，不表示源表一定没有时间字段，也不表示发现违规信息已进入线上。市场方向（让盘主/客、大小、单侧、半/全场）取合同上下文，下面的依赖只列变化最大的源字段。
- [B → E 的月度调用链](../../../../scripts/retrain_monthly.py#L39-L59)先建零 κ 终盘代理基座，再重定价到 19:00，另建 `s_tier_early`。E1 不是在原始输入上全面按 19:00 截断。S 级辅助表不回写主底表；基座已有三列 S 级投影时可原样续算，见 [基座写入](../../../../model/features/build_big5_v2.py#L1688-L1712) 与 [辅助表读写](../../../../model/features/v32_new_features.py#L1093-L1154)。

| 组 | 原始依赖、入口及时间证据边界 |
| --- | --- |
| A 赛果 | [脊柱](../../../../model/features/match_spine.py#L212-L275) `fixtures.fixture_id/league_id/kickoff_utc/status/season/home_team/away_team/home_goals/away_goals/home_corners/away_corners/home_yellows/away_yellows/home_reds/away_reds`，可选三个成熟字段；[实绩加载](../../../../model/features/early1900_builder.py#L253-L304) 再读 `fixtures.raw_json.goals/corners` 内全/半场字段与 `fixture_events.events_json` 算有效牌。原始事实与构表出的标签发布时间不能互代。 |
| H 历史盘口与结算 | [B 历史队列](../../../../model/features/build_big5_v2.py#L795-L871) 将过水位的历史 `market_key/side_tag/line/outcome/actual/home-away` 入队，原报价来自 `fixture_odds.bet365_json` 的 closing；角让可经 `titan_corner_odds` 对应阶段字段补位。按 [队列取法](../../../../model/features/build_big5_v2.py#L1269-L1373) 用季、队、市场及方向对齐，历史比赛 ID 和逐源可用时间未随数值落盘。 |
| Q 当前/交叉报价 | [E 报价源及 lookup](../../../../model/features/early1900_builder.py#L165-L212) 选 Bet365 `fixture_odds_history.ticks_json[].recorded_at/line/home/away/over/under/draw`（BTTS 用 yes/no；有效盘必须双侧，1X2 三方）。[lookup](../../../../model/features/early1900_builder.py#L406-L529) 做等效线、币制和派生；B 前置 [多庄等](../../../../model/features/build_big5_v2.py#L434-L499) 含 `fixture_odds_multi.odds_json.<market>.opening.line` 及 Titan 阶段字段。E4 `quote_time` 是对应行归档报价 `recorded_at`，部分 `odds_collected_at` 是同值别名，`snapshot_id` 置空；其他市场/1X2 的 tick 时间未随特征列输出。派生 `source_quote_ids` 是输入线索，不是生产实际到达凭据；直接盘不写这些 ID。 |
| E 历史事件 | [B](../../../../model/features/build_big5_v2.py#L501-L555) 读 `fixture_events.events_json` → `web_odds_5d.events_json` → `source_raw.payload.data.events`（5Dollar），可经 `match_links.duplicate_api_ids`；E3 有 [自身读取链](../../../../model/features/early1900_builder.py#L307-L354)。[解析器](../../../../model/features/v2_loaders.py#L163-L270) 用 `minute/team/type/player_id|player_name|player/card_subtype|subtype`、全场比分/角/有效牌提取 11v11、半全场及晚段角球历史；事件分钟不是来源发布时间。 |
| P Pitch 历史 | [状态模块](../../../../model/features/multi_season_state.py#L69-L143) 按 `context_raw.match_id/kind/payload` 优先、`pitch_raw.pitch_id/kind/payload` 补位；`stats` 的 `periods[All].groups/items` 优先 `expected_goals_non_penalty`、再 `expected_goals` 或 `xg`；`advanced.teams[].defending.ppda`。地域/禁区量见 [B 解析](../../../../model/features/build_big5_v2.py#L152-L162)和 [源读取](../../../../model/features/build_big5_v2.py#L560-L602)。赛后统计与每个样本的可得版本无落盘绑定。 |
| S 赛历/赛季状态 | [B 赛程读取](../../../../model/features/build_big5_v2.py#L620-L633) 是 `fixtures.league_id/kickoff_utc/home_team/away_team`，没有赛程版本/公布时间；[队级时间计算](../../../../model/features/build_big5_v2.py#L1044-L1056) 以基座 `effective_as_of` 减 150 分钟限制历史 kickoff，未来杯赛标记另读；积分榜使用 [跨季状态](../../../../model/features/multi_season_state.py#L151-L390) 和已成熟赛果。 |
| F 国脚窗口 | [B CSV 读入](../../../../model/features/build_big5_v2.py#L683-L699) 的 `球队、赛季、窗口结束日期、FIFA窗口征召人数、FIFA窗口主力出场人数、FIFA窗口跨洲出场人数、FIFA窗口国脚累计分钟`；以结束日期做筛选，未保留该汇总发布时间。 |
| R 裁判 | [`compute_match_referee_features`](../../../../model/features/context_align.py#L328-L537) 按 PitchAPI/ESPN 和显式裁判字段定位姓名；历史 `fixtures` 黄红牌 + 5Dollar 事件，Pitch `stats.periods[All]` 的 foul item 双方数；历史入队查可选成熟值，但当前指定身份的发布时点、逐来源实绩证据未落盘。 |
| X 教练/伤停/人员 | [B](../../../../model/features/build_big5_v2.py#L604-L681) 用 `tm_clubs.tm_club_id/club_name/leagues`、`tm_coach_tenures.coach_id/start_date/end_date`、`tm_player_absences_history.tm_player_id/absence_type/from_date/until_date`、`tm_player_roster.season/market_value_eur`、`player_links` 和历史 ESPN 首发；日期或赛季只证明筛选范围，非快照发布日期。 |
| L 当场 XI | [加载](../../../../model/features/v2_loaders.py#L295-L322) 读 `source_raw.payload` ESPN / `context_raw.payload` summary，[解析](../../../../model/features/v2_loaders.py#L568-L630) 用 `rosters[].roster[].starter/athlete.id/position.abbreviation/stats` 及双方 `formation`；[共享计算](../../../../model/features/v3_common.py#L52-L127) 与历史首发/阵型比较再投影。这里的基础表分支不是签收了赛前 `lineup_snapshots`；最终名单不准当作早盘输入。 |

## 源码逐列

### 90 项可枚举候选

| 字段 | 源码生成 | 源组与直接依赖 | 早盘处理 | 逐值 available_at |
| --- | --- | --- | --- | --- |
| `season_unb_bayes` | [B:1496](../../../../model/features/build_big5_v2.py#L1496) | H：季内同市场方向历史全赢/半赢/走盘次数和样本数，先验 0.55×6。 | 继承 | `UNKNOWN` |
| `season_win_bayes` | [B:1497](../../../../model/features/build_big5_v2.py#L1497) | H：季内同市场方向历史全赢/半赢次数和样本数，先验 0.48×6。 | 继承 | `UNKNOWN` |
| `ewm_unit_mean` | [B:1498](../../../../model/features/build_big5_v2.py#L1498) | H：结算状态映射纯单位，4 场半衰期 EWMA。 | 继承 | `UNKNOWN` |
| `r3_unit_mean` | [B:1499](../../../../model/features/build_big5_v2.py#L1499) | H：最近 3 个适用历史结算的纯单位均值。 | 继承 | `UNKNOWN` |
| `r5_unit_mean` | [B:1500](../../../../model/features/build_big5_v2.py#L1500) | H：最近 5 个适用历史结算的纯单位均值。 | 继承 | `UNKNOWN` |
| `trend_unit` | [B:1501](../../../../model/features/build_big5_v2.py#L1501) | H：最近 3 场纯单位均值减 EWMA。 | 继承 | `UNKNOWN` |
| `ha_win_bayes` | [B:1502](../../../../model/features/build_big5_v2.py#L1502) | H：按主客身份或市场方向过滤历史后的赢盘率，先验 0.48×4。 | 继承 | `UNKNOWN` |
| `ha_unb_bayes` | [B:1503](../../../../model/features/build_big5_v2.py#L1503) | H：同一主客分组的不败率，先验 0.55×4。 | 继承 | `UNKNOWN` |
| `cond_unit_prior` | [B:1504](../../../../model/features/build_big5_v2.py#L1504) | H/X：上一季同机制盘口纯单位与主客连续性权重，按方向合成。 | 继承 | `UNKNOWN` |
| `margin_mean` | [B:1505](../../../../model/features/build_big5_v2.py#L1505) | H：历史实际球/角/牌相对各自历史盘口的均值。 | 继承 | `UNKNOWN` |
| `margin_sharpe` | [B:1506](../../../../model/features/build_big5_v2.py#L1506) | H：各自历史线下 margin 均值除以标准差加 0.5。 | 继承 | `UNKNOWN` |
| `margin_r3` | [B:1507](../../../../model/features/build_big5_v2.py#L1507) | H：各自历史线下最近 3 个 margin 的均值。 | 继承 | `UNKNOWN` |
| `tgt_margin_mean` | [B:1508](../../../../model/features/build_big5_v2.py#L1508) | H/A/Q：同方向历史实绩用目标盘口重投影的 margin 均值。 | E1 移线；E2 对 changed 重算 | `UNKNOWN` |
| `tgt_margin_sharpe` | [B:1509](../../../../model/features/build_big5_v2.py#L1509) | H/A/Q：目标线 margin 均值除以标准差加 0.5。 | E1 移线；E2 对 changed 重算 | `UNKNOWN` |
| `line_adv` | [B:1510](../../../../model/features/build_big5_v2.py#L1510) | H/Q：当前线与历史盘口均值的方向差；无历史归零。 | E1 只平移当前线，历史线/样本不重取 | `UNKNOWN` |
| `tgt_unit_mean` | [B:1511](../../../../model/features/build_big5_v2.py#L1511) | H/A/Q：历史实绩按目标四分之一线结算；单位总和除以有效数加 4。 | E2 对 changed 重算 | `UNKNOWN` |
| `tgt_vs_hist_gap` | [B:1512](../../../../model/features/build_big5_v2.py#L1512) | H/A/Q：目标线 margin 均值减各自历史线 margin 均值。 | E1 移线；E2 changed 重算，减量仍继承 | `UNKNOWN` |
| `is_int_line` | [B:1513](../../../../model/features/build_big5_v2.py#L1513) | Q：当前盘口的小数部分等于 0。 | E1 覆盖行按早盘线计算 | `UNKNOWN` |
| `is_quarter_line` | [B:1514](../../../../model/features/build_big5_v2.py#L1514) | Q：当前盘口的小数部分为 .25 或 .75。 | E1 覆盖行按早盘线计算 | `UNKNOWN` |
| `water_edge_eff` | [B:1515](../../../../model/features/build_big5_v2.py#L1515) | E/Q：按玩法投影历史 11v11 强度与当前等效盘口的差。 | E1 改等效线，不全量重建历史强度 | `UNKNOWN` |
| `mkt_water_skew` | [B:1516](../../../../model/features/build_big5_v2.py#L1516) | Q：双方有效欧赔去水后的有向概率减 0.5。 | E1 替换；缺 opening skew 填 0 | `UNKNOWN` |
| `imp_1x2_h_prob` | [B:1517](../../../../model/features/build_big5_v2.py#L1517) | Q：同源 1X2 主/平/客全部去水后，按方向投影主胜概率。 | E1 替换；缺 1X2 用 0.44 | `UNKNOWN` |
| `imp_1x2_d_prob` | [B:1518](../../../../model/features/build_big5_v2.py#L1518) | Q：同组三方去水后的平局概率乘方向。 | E1 替换；缺 1X2 用 0.27 | `UNKNOWN` |
| `imp_1x2_gap` | [B:1519](../../../../model/features/build_big5_v2.py#L1519) | Q：同组三方去水后的主胜减客胜概率乘方向。 | E1 替换；缺 1X2 用 0.15 | `UNKNOWN` |
| `sos_edge_all` | [B:1520](../../../../model/features/build_big5_v2.py#L1520) | E/A/Q：历史 11v11 率、对手被攻/被角/被牌、队级半全场缩放，对当前线投影。 | E1 移线；E3 重放 | `UNKNOWN` |
| `open_bm_spread` | [B:1521](../../../../model/features/build_big5_v2.py#L1521) | Q：基础版多庄 opening.line 标准差，至少两项。 | 早盘 E4 置 0 | `UNKNOWN` |
| `open_line_shift_abs` | [B:1522](../../../../model/features/build_big5_v2.py#L1522) | Q：基础版当前盘口相对多庄 opening.line 均值的绝对差。 | 早盘 E4 置 0 | `UNKNOWN` |
| `xm_hcap_cor_dir` | [B:1523](../../../../model/features/build_big5_v2.py#L1523) | Q：角让等效线减 2×球让等效线，按方向投影。 | E1 替换；缺源盘用 0 | `UNKNOWN` |
| `xm_cor_to_goal` | [B:1524](../../../../model/features/build_big5_v2.py#L1524) | Q：总角等效线除以 max(0.5,总球等效线)，按方向投影。 | E1 替换；缺源盘用 3.8 | `UNKNOWN` |
| `xm_half_cor_ratio` | [B:1525](../../../../model/features/build_big5_v2.py#L1525) | Q：半场总角等效线除以 max(1,全场总角等效线)，按方向投影。 | E1 替换；缺源盘用 0.47 | `UNKNOWN` |
| `ev11_rate_edge` | [B:1526](../../../../model/features/build_big5_v2.py#L1526) | E/A/Q：较长历史 11v11 率、半场缩放及当前线，按方向投影。 | E1 仅调整目标线 | `UNKNOWN` |
| `ev11_r5_edge` | [B:1527](../../../../model/features/build_big5_v2.py#L1527) | E/A/Q：最近 5 场 11v11 率按方向、期段和当前线算残差。 | E1 仅调整目标线 | `UNKNOWN` |
| `ev11_h1_ratio_edge` | [B:1528](../../../../model/features/build_big5_v2.py#L1528) | E/A：历史半场/全场球角比例按主客和玩法投影。 | 继承 | `UNKNOWN` |
| `ev11_late_push_edge` | [B:1529](../../../../model/features/build_big5_v2.py#L1529) | E：事件中 75 分钟及以后角球记录，取主客合量、差或单侧。 | 继承 | `UNKNOWN` |
| `cond_style_edge` | [B:1530](../../../../model/features/build_big5_v2.py#L1530) | X：TM 教练与历史 ESPN 首发连续性权重的主客差。 | 继承 | `UNKNOWN` |
| `xg_edge_all` | [B:1531](../../../../model/features/build_big5_v2.py#L1531) | P：stats 的历史全场 xG（npxG 优先）慢窗口，按方向投影。 | E3 重放；其余继承 | `UNKNOWN` |
| `xg_edge_r5` | [B:1532](../../../../model/features/build_big5_v2.py#L1532) | P：同源最近 5 场 xG，按方向投影。 | E3 重放；其余继承 | `UNKNOWN` |
| `luck_overperf` | [B:1533](../../../../model/features/build_big5_v2.py#L1533) | P/E：历史慢窗口 xG 减 11v11 率，再按方向投影；模型另可对非进球置零。 | E3 重放；其余继承 | `UNKNOWN` |
| `ppda_edge` | [B:1534](../../../../model/features/build_big5_v2.py#L1534) | P：advanced.teams[].defending.ppda 最近 5 场，按方向投影。 | 继承；E3 未重算 | `UNKNOWN` |
| `field_tilt_edge` | [B:1535](../../../../model/features/build_big5_v2.py#L1535) | P：advanced 的 territory.field_tilt 或历史字段回退，取季内队级均值。 | 继承；E3 未重算 | `UNKNOWN` |
| `box_touches_edge` | [B:1536](../../../../model/features/build_big5_v2.py#L1536) | P：advanced 的 territory.box_entries 或 touches_opp_box/box_entries 回退，取季内队级均值。 | 继承；E3 未重算 | `UNKNOWN` |
| `has_pitch_mask` | [B:1537](../../../../model/features/build_big5_v2.py#L1537) | P：基础版 xg_edge_all 非 NaN 标记。 | 继承；E3 不随 xG 重放同步更新 | `UNKNOWN` |
| `has_ev11_mask` | [B:1538](../../../../model/features/build_big5_v2.py#L1538) | E：基础版 11v11 历史样本存在标记。 | 继承 | `UNKNOWN` |
| `pts_gap_dir` | [B:1539](../../../../model/features/build_big5_v2.py#L1539) | S/A：同季历史赛果累计积分的主客差。 | E3 重放；其余继承 | `UNKNOWN` |
| `rank_diff_dir` | [B:1540](../../../../model/features/build_big5_v2.py#L1540) | S/A：同季历史积分榜排名差，缺失可置 0。 | E3 重放；其余继承 | `UNKNOWN` |
| `relegation_pressure_dir` | [B:1541](../../../../model/features/build_big5_v2.py#L1541) | S/A：同季双方距降级线分差的绝对值差。 | E3 重放；其余继承 | `UNKNOWN` |
| `euro_race_dir` | [B:1542](../../../../model/features/build_big5_v2.py#L1542) | S/A：同季双方距欧战线分差的绝对值差。 | E3 重放；其余继承 | `UNKNOWN` |
| `rest_days_dir` | [B:1543](../../../../model/features/build_big5_v2.py#L1543) | S：距历史最近 kickoff 的间隔天数（上限 14）。 | 继承 | `UNKNOWN` |
| `games_7d_dir` | [B:1544](../../../../model/features/build_big5_v2.py#L1544) | S：主客各自近 7.5 天的历史赛程条数。 | 继承 | `UNKNOWN` |
| `games_14d_dir` | [B:1545](../../../../model/features/build_big5_v2.py#L1545) | S：主客各自近 14.5 天的历史赛程条数。 | 继承 | `UNKNOWN` |
| `sandwich_euro_dir` | [B:1546](../../../../model/features/build_big5_v2.py#L1546) | S：目标开赛后 4.5 天内有无标记为 cup 的赛程。 | 继承，当前表非冻结赛程 | `UNKNOWN` |
| `fifa_callups_dir` | [B:1547](../../../../model/features/build_big5_v2.py#L1547) | F：同队同季 FIFA 窗口征召人数，窗口结束距开赛 0.5–14 天。 | 继承 | `UNKNOWN` |
| `fifa_starters_dir` | [B:1548](../../../../model/features/build_big5_v2.py#L1548) | F：同一窗口国脚主力出场人数。 | 继承 | `UNKNOWN` |
| `fifa_longhaul_dir` | [B:1549](../../../../model/features/build_big5_v2.py#L1549) | F：同一窗口跨洲出场人数。 | 继承 | `UNKNOWN` |
| `fifa_mins_dir` | [B:1550](../../../../model/features/build_big5_v2.py#L1550) | F：同一窗口国脚累计分钟 ÷ 1000。 | 继承 | `UNKNOWN` |
| `ref_cards_bayes` | [B:1552](../../../../model/features/build_big5_v2.py#L1552) | R：当前裁判名、历史有效黄/红牌数与联赛先验。 | E3 重放，缺失可填 4.0 | `UNKNOWN` |
| `ref_cards_r5` | [B:1553](../../../../model/features/build_big5_v2.py#L1553) | R：当前裁判最近 5 场有效牌与个体/联赛基线。 | E3 重放，缺失回退牌基线 | `UNKNOWN` |
| `ref_cards_r10` | [B:1554](../../../../model/features/build_big5_v2.py#L1554) | R：当前裁判最近 10 场有效牌与个体/联赛基线。 | E3 重放，缺失回退牌基线 | `UNKNOWN` |
| `ref_cards_std` | [B:1555](../../../../model/features/build_big5_v2.py#L1555) | R：该裁判历史有效牌标准差。 | E3 重放，缺失填 1.8 | `UNKNOWN` |
| `ref_red_rate` | [B:1556](../../../../model/features/build_big5_v2.py#L1556) | R：该裁判历史双方红牌计数经过平滑。 | E3 重放，缺失填 0.12 | `UNKNOWN` |
| `ref_home_bias_dir` | [B:1557](../../../../model/features/build_big5_v2.py#L1557) | R：该裁判历史客队有效牌减主队有效牌，平滑并按方向投影。 | E3 重放，缺失填 0 | `UNKNOWN` |
| `ref_fouls_bayes` | [B:1558](../../../../model/features/build_big5_v2.py#L1558) | R：历史 PitchAPI 全场双方犯规总数与联赛先验。 | E3 重放，缺失可填 23.0 | `UNKNOWN` |
| `card_ref_inter` | [B:1559](../../../../model/features/build_big5_v2.py#L1559) | R：仅牌市场：方向×（裁判有效牌基线 − 4）。 | E3 重放 | `UNKNOWN` |
| `is_max100` | [B:1560](../../../../model/features/build_big5_v2.py#L1560) | H：历史至少 4 场且全不败的指定方向或单边状态。 | 继承 | `UNKNOWN` |
| `r3_unit_min` | [B:1561](../../../../model/features/build_big5_v2.py#L1561) | H：双队最近 3 场单位均值取较弱一边；让盘/单队盘取该方向均值。 | 继承 | `UNKNOWN` |
| `card_clash_edge` | [B:1562](../../../../model/features/build_big5_v2.py#L1562) | E/R：牌市场双方历史事件强度和减 4，再乘裁判有效牌因子与方向。 | E3 重放 | `UNKNOWN` |
| `ref_mkt_unit` | [B:1563](../../../../model/features/build_big5_v2.py#L1563) | R/H：裁判×大类×玩法的主要方向历史结算单位 ÷（n＋8）。 | E3 重放，仍读基座历史 unit | `UNKNOWN` |
| `new_coach_w5_dir` | [B:1564](../../../../model/features/build_big5_v2.py#L1564) | X：TM 任期定位当前教练，其成熟执教场数不足 5 则置 1。 | 继承 | `UNKNOWN` |
| `continuity_w_dir` | [B:1565](../../../../model/features/build_big5_v2.py#L1565) | X：教练连续性 × 历史首发留存率，按方向投影。 | 继承 | `UNKNOWN` |
| `tm_injury_loss_dir` | [B:1567](../../../../model/features/build_big5_v2.py#L1567) | X：有效期内伤病、近期 ESPN 首发次数、伤停衰减、TM 赛季身价。 | 继承，不在 V3.4 Early 注册集合 | `UNKNOWN` |
| `tm_fresh_injury_dir` | [B:1568](../../../../model/features/build_big5_v2.py#L1568) | X：上述伤病中 fresh 阶段折损。 | 继承，不在 V3.4 Early 注册集合 | `UNKNOWN` |
| `tm_susp_loss_dir` | [B:1569](../../../../model/features/build_big5_v2.py#L1569) | X：有效期内 suspension 按同一出场和身价口径的折损。 | 继承，不在 V3.4 Early 注册集合 | `UNKNOWN` |
| `is_bookmaker_crown` | [B:1577](../../../../model/features/build_big5_v2.py#L1577) | Q：基础版亚洲让角 Titan 补位的皇冠标记，推算盘为 0。 | 继承的是基础值，不当早盘书商凭据 | `UNKNOWN` |
| `tm_injury_lag1d_dir` | [B:1585](../../../../model/features/build_big5_v2.py#L1585) | X：伤病折损，额外要求 from_date 严格早于比赛日期。 | 继承；日期条件不是公布时间 | `UNKNOWN` |
| `tm_fresh_injury_lag1d_dir` | [B:1586](../../../../model/features/build_big5_v2.py#L1586) | X：同 lag1d 伤病条件且阶段为 fresh。 | 继承 | `UNKNOWN` |
| `tm_susp_lag1d_dir` | [B:1587](../../../../model/features/build_big5_v2.py#L1587) | X：同 lag1d 条件的 suspension 折损。 | 继承 | `UNKNOWN` |
| `has_live_xi_mask` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：源解析存在目标场首发时为真（有不完整分支）。 | 继承，不能作早盘证据 | `UNKNOWN` |
| `live_xi_overlap_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场 starters 与上一场 starters 的交集占比。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_unexpected_out_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L/X：上一场首发减当前首发，再过滤 TM 已知伤停。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_unexpected_in_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场首发减上一场首发的新增数。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_gk_chg_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场门将与上一场门将是否不同。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_form_chg_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场阵型与历史上一阵型是否改变。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_form_att_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场阵型各线人数解析所得攻击结构。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_form_def_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场阵型各线人数解析所得防守结构。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_xi_foul_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场首发各自历史 fouls committed 均值，缺样本用 0.9。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_xi_cards_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场首发各自历史黄牌＋2×红牌均值，缺样本用 0.18。 | 继承，依赖当场首发 | `UNKNOWN` |
| `live_xi_mins_share_dir` | [B:1590](../../../../model/features/build_big5_v2.py#L1590-L1594) | L：当场首发在近期首发集合中出现比例均值，不是实际分钟。 | 继承，依赖当场首发 | `UNKNOWN` |
| `state_adj_event_edge` | [S:1098](../../../../model/features/v32_new_features.py#L1098) | E/A/Q：历史比分状态下球/角/牌及暴露时间、目标 1X2、目标等效线；F09 残差。 | 继承基座；另有早盘 sidecar | `UNKNOWN` |
| `state_adj_corner_shift` | [S:1099](../../../../model/features/v32_new_features.py#L1099) | E/A/Q：F09 比分状态预期与普通速率差，按期段、市场、方向投影。 | 继承基座；另有早盘 sidecar | `UNKNOWN` |
| `ad_event_edge` | [S:1100](../../../../model/features/v32_new_features.py#L1100) | A/Q：按历史已成熟球/角/牌拟合攻防强度，再与目标等效线投影。 | 继承基座；另有早盘 sidecar | `UNKNOWN` |

### 9 项上下文字段

这些字段有助于复现资格或分母，不默认视为模型输入。价格与合同键、结算标签、价格/时点元数据和标记（如 `referee_valid`）按各自合同另核，不为了凑 99 把它们并入。

| 字段 | 源码生成 | 源组与直接依赖 | 早盘处理 | 逐值 available_at |
| --- | --- | --- | --- | --- |
| `season_round` | [B:1463](../../../../model/features/build_big5_v2.py#L1463) | S：赛季最早 kickoff 起的 7 日桶加 1，不是原始轮次。 | 继承 | `UNKNOWN` |
| `rel_round` | [B:1464](../../../../model/features/build_big5_v2.py#L1464) | S：全样本首次 kickoff 起的 7 日桶。 | 继承 | `UNKNOWN` |
| `team_played_min` | [B:1465](../../../../model/features/build_big5_v2.py#L1465) | S/A：同联赛同赛季的已成熟完赛计数，取主客较小值。 | 继承；暖机与资格上下文 | `UNKNOWN` |
| `home_continuity_w` | [B:1466](../../../../model/features/build_big5_v2.py#L1466) | X：主队历史核心 XI 留存率 × 同教练权重。 | 继承 | `UNKNOWN` |
| `away_continuity_w` | [B:1467](../../../../model/features/build_big5_v2.py#L1467) | X：客队历史核心 XI 留存率 × 同教练权重。 | 继承 | `UNKNOWN` |
| `min_continuity_w` | [B:1468](../../../../model/features/build_big5_v2.py#L1468) | X：两个权重较小者。 | 继承 | `UNKNOWN` |
| `is_half` | [B:1475](../../../../model/features/build_big5_v2.py#L1475) | Q：市场入口声明的全/半场身份。 | 继承；不是来源时间 | `UNKNOWN` |
| `is_star` | [B:1476](../../../../model/features/build_big5_v2.py#L1476) | Q：市场入口声明的派生盘身份。 | 继承；早盘真实/派生另核 price_origin | `UNKNOWN` |
| `hist_n` | [B:1478](../../../../model/features/build_big5_v2.py#L1478) | H：基础版同方向历史队列的结算样本数。 | 继承；E2 不回写该计数 | `UNKNOWN` |

## 标签成熟：有时间值，无成熟来源证明

1. [`build_match_spine`](../../../../model/features/match_spine.py#L212-L275) 从 `PRAGMA table_info(fixtures)` 探查 `actual_end_at`、`available_at`、`label_available_at`，仅存在时读入，缺失置空；刻意不将事后 `fetched_at` 当成熟时间。
2. [`compute_ready_at()`](../../../../model/features/history_buffer.py#L34-L45) 对四类 UTC 候选（开球＋150 分钟、实际结束、数据可得、标签可得）取最大，忽略缺失/不可解析值；返回时间标量，不返回胜出的字段、原值是否存在、数据版本、来源或变更依据。即使输出恰等于「＋150」，也不能区分全部显式时间缺失、显式时间更早和并列。输出更晚仍不能区分哪个字段、哪项赛果或哪一版资料导致。
3. [B 计算](../../../../model/features/build_big5_v2.py#L877-L907) 和 [逐合同发出](../../../../model/features/build_big5_v2.py#L1455-L1464) 只落盘合成的 `label_available_at`。训练底表不保存这三个原始时钟或原始成熟来源，不能把合成字段反当供应商 `label_available_at`。B 内部 [入队载荷](../../../../model/features/build_big5_v2.py#L1654-L1684) 可以携带三个候选原值，缓存若曾保留对应待处理载荷，只能作为另行核验线索，不是所有合同的成熟收据。[生成清单](../../../../model/features/v2_loaders.py#L393-L405) 是文件与依赖指纹，不保存逐标签证明。
4. [E 重新结算](../../../../model/features/early1900_builder.py#L666-L688) 用归档实际球/角/牌和早盘盘口重做 `unit/outcome/y_win/y_unb/y_push` 和 shift 列，未重新获得每种标签的显式可得时间。标签非空、同线、单场赛果已就绪，都不能证明半场角球、有效牌事件或犯规等来源已就绪。
5. D39/CLK03/CLK16 允许记录明确且可辩护的保守历史边界 T3A，用途仅限合格历史研究；T3B/J1 代理不作真实生产验收。静态源码无法给试点的任何成熟证据重新分级，不把整批 `+150` 直接升为 T3A，也不因缺可选字段把全部历史自动判死。D124 要求实际标签成熟时间 **严格早于拟合截点**；应按每个真实拟合窗口检查，不能用「早于下季第一场」替代。

## 核验优先级（静态风险，不是实测故障）

1. **E2 目标线重算与显式延迟不一致。** [`_target_history`](../../../../model/features/early1900_builder.py#L691-L727) 仅用历史 `kickoff+150min` 后按截点 ASOF，和 E3 的 [`_ready_at_series`](../../../../model/features/early1900_builder.py#L397-L403) 读显式时钟不同。条件反例：同赛季同队历史结果的 150 分钟线在本波截点前、可信标签晚于本波截点，且这次进入 `changed` 分支。E2 可能提前纳入；先在本机用实际匹配钥匙统计这样的分叉样本，不推断线上影响。相关列为 `tgt_unit_mean/tgt_margin_mean/tgt_margin_sharpe/tgt_vs_hist_gap`。
2. **重定价非全量重建。** [E3 字典](../../../../model/features/early1900_builder.py#L867-L922) 不重放 PPDA、territory、box、历史结算/人员/赛程/FIFA 等继承列；跨源赔率特征不继承目标盘口的时间凭证；`open_bm_spread/open_line_shift_abs` 清零也不是当时没有分歧。[S 级三列](../../../../model/features/v32_new_features.py#L321-L357) 的默认决策映射在无外部覆盖时 [用 kickoff](../../../../model/features/v32_new_features.py#L362-L371)，而早盘 CLI [未传 `as_of_utc`](../../../../model/features/v32_new_features.py#L1143-L1154) 且读取列不含 `decision_as_of_utc`；辅助表可用早盘价但不能因此视为所有历史状态均按 19:00 筛选。先用冻结列清单核实这些字段是否在目标产品/窗口实际被消费。不能用未被消费的底表列判定生产事故。
3. **边界相等需单列。** [现有 `v2_engine` 校准拆分](../../../../model/core/v2_engine.py#L552-L567) 用 `head_ready <= tail_earliest`；[S 级 F14 月度历史](../../../../model/features/v32_new_features.py#L735-L758) 用 `ready_ns <= cutoff_ns`。这些是有定位的 legacy 比较式，不代表实际出现同秒行或该次试点调用这些分支。对照 D124，以真实 `fit_cutoff` 核对实际消费集合，报告等时样本；不改旧行为或冻结门槛。
4. **报价与来源不能共用一张证书。** E1 选归档记录 `recorded_at <= cutoff`，E4 同值写报价/兼容采集时间，并无独立可用时间；接受时还须同市场、同书商、双方同线，且 `available_at <= decision_at < kickoff_at`。早盘 `_cutoffs_1900` 源码用 `kickoff.ge(cutoff)`，恰好同刻不能按正式严格赛前准入。表内市场、风险标记以及非空默认值从来不是源记录。

## 本机最小补证（不上传原始数据）

- 从试点实际运行脚本或收据恢复**同一选择表达式和有序列名**，另记底表 SHA、schema 与有序列名指纹（例如 SHA-256 of UTF-8 LF-joined names）。只读查看 Parquet 元数据可用 `python -B -c "import pyarrow.parquet as p; print(p.read_schema(r'<frozen-early.parquet>').names)"`；它只回答实际 schema，**不能**代替被选中/消费的 99 列清单。不用推断数值类型过滤器补造原选择。
- 只读核对 `PRAGMA table_info(fixtures)` 与既有快照版本。用同一个 22/23 英超让球试点，冻结 `match_id(Int64),market_key,side_tag,line,clock,quote_identity`，保留 T1/T2/T3A/T3B/`UNKNOWN` 分层；真实生产 18:55 波次与历史 19:00 不混写。逐依赖记录供应商/列名/源版、证据类型、可用时间及回退分支；无时间的填 `UNKNOWN`，不拿 `quote_time` 或所选比较截点补其他特征的源时间。
- 对目标合同分别统计「赛果字段存在」「实际来源证实」「合法 T3A 保守成熟」「只观察到 150 分钟计算值/来源未知」；全/半场、球/角/牌分开。以每个实际拟合截止来核 `ready_at < fit_cutoff`，提交数量及集合指纹，单列同秒、缺源、不可唯一对齐和只由归档快照支持的项。
- 当前只确认代码可追踪性和时间证据缺口。已报告 576 行同线/558 行指定列齐全不能作为联合准入数；**M0.08 真实联合门禁仍未通过**。不扩大到其他市场、训练或动原始数据。
