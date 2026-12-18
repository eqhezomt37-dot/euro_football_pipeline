# M0.2-A 本地 SQLite 数据库审计报告

- 审计时间：2026-12-18T23:32:09+08:00（本机时区）
- 范围：本地两份 SQLite；代码仓静态读写依赖扫描 `code/`、`model/`、`scripts/`、`v4/`、`web_studio/`。
- 运行态说明：审计时后台仍在跑 19/20–21/22 国内杯赛补库，当前覆盖不是最终全量覆盖；统计为只读时点快照。
- 方法限制：连接均使用 `sqlite3.connect("file:<path>?mode=ro", uri=True)`；未执行任何写操作或触写 PRAGMA。数据库并发更新可能导致跨表计数时点轻微漂移。静态代码扫描不覆盖反射/拼接/外部调度器等动态依赖。

## 1. 库级总览

### 欧洲足球库
- 文件：`D:\euro_football_pipeline\data\europe_football.sqlite3`；主库文件 4030.32 MB；WAL 5.01 MB（存在=True）；SHM 0.03 MB。
- 对象：表 38 张、视图 0 个；表行数合计 1,435,995。dbstat 不可用。

### 竞彩库
- 文件：`D:\euro_football_pipeline\data\jingcai_lottery.sqlite3`；主库文件 111.73 MB；WAL 0.00 MB（存在=True）；SHM 0.03 MB。
- 对象：表 10 张、视图 0 个；表行数合计 258,845。dbstat 不可用。

## 2. 全量表/视图盘点总表

### 欧洲足球库

| 名称 | 类型 | 行数 | 列数 | 主键/核心字段 | 索引数 | 体积 MB | 主要写入脚本（最多 3） | 主要读取脚本（最多 3） | D05 分类 | V4 建议 |
|---|---:|---:|---:|---|---:|---:|---|---|---|---|
| `betarchives_match` | table | 788 | 8 | match_slug | 1 | N/A | 静态扫描未命中 | `code/app/audit_data.py`<br>`code/app/check_freshness.py`<br>`code/ingest/sync_betarchives.py` | 标准主数据 | KEEP |
| `betarchives_odds` | table | 16948 | 8 | match_slug, market, line, selection | 1 | N/A | 静态扫描未命中 | `code/app/audit_data.py`<br>`code/ingest/sync_betarchives.py`<br>`code/ingest/sync_titan_corner.py` | 标准主数据 | KEEP |
| `context_raw` | table | 254426 | 7 | source, competition, season, match_id, kind | 3 | N/A | `code/ingest/sync_espn_context.py`<br>`code/ingest/sync_pitch_fixtures_and_officials.py` | `code/app/audit_data.py`<br>`code/app/check_freshness.py`<br>`code/core/common.py` | 原始付费/生产事实（永久保护） | KEEP |
| `elo_club_ratings` | table | 124623 | 7 | snapshot_date, club | 3 | N/A | `code/ingest/sync_clubelo.py` | `code/core/zc_elo.py`<br>`code/ingest/sync_clubelo.py` | 标准主数据 | KEEP |
| `elo_national_matches` | table | 8928 | 18 | match_key | 2 | N/A | `code/ingest/sync_eloratings.py` | `code/core/zc_elo.py`<br>`code/ingest/sync_eloratings.py` | 标准主数据 | KEEP |
| `elo_national_teams` | table | 331 | 6 | team_code | 1 | N/A | `code/ingest/sync_eloratings.py` | `code/core/zc_elo.py`<br>`code/ingest/sync_eloratings.py` | 标准主数据 | KEEP |
| `fd_matches` | table | 41921 | 55 | match_id | 1 | N/A | `code/ingest/sync_football_data_history.py` | `code/app/audit_data.py`<br>`code/app/check_freshness.py`<br>`code/ingest/sync_football_data_history.py` | 标准主数据 | KEEP |
| `fixture_events` | table | 42484 | 3 | fixture_id | 0 | N/A | `code/ingest/sync_big5.py`<br>`code/ingest/sync_ultra_5dollar.py` | `code/core/settlement.py`<br>`code/ingest/sync_big5.py`<br>`code/ingest/sync_ultra_5dollar.py` | 标准主数据 | KEEP |
| `fixture_extra` | table | 2 | 4 | fixture_id, kind | 1 | N/A | 静态扫描未命中 | 静态扫描未命中 | 标准主数据 | KEEP |
| `fixture_odds` | table | 42488 | 4 | fixture_id | 0 | N/A | `code/core/common.py` | `code/app/audit_data.py`<br>`code/core/common.py`<br>`code/core/settlement.py` | 标准主数据 | KEEP |
| `fixture_odds_history` | table | 342136 | 9 | fixture_id, market, bookmaker | 1 | N/A | `code/ingest/sync_odds_history_5dollar.py` | `code/core/common.py`<br>`code/core/zc_history.py`<br>`code/ingest/sync_odds_history_5dollar.py` | 原始付费/生产事实（永久保护） | KEEP |
| `fixture_odds_multi` | table | 339874 | 5 | fixture_id, bookmaker | 2 | N/A | `code/ingest/oddspapi_quotes.py`<br>`code/ingest/sync_presnap.py`<br>`code/ingest/sync_ultra_5dollar.py` | `code/ingest/oddspapi_quotes.py`<br>`code/ingest/sync_presnap.py`<br>`code/ingest/sync_ultra_5dollar.py` | 标准主数据 | KEEP |
| `fixture_revisions` | table | 0 | 8 | fixture_id, changed_at, old_kickoff, new_kickoff, old_home_id | 0 | N/A | `code/core/common.py` | `code/app/audit_data.py`<br>`code/core/common.py`<br>`model/features/match_spine.py` | 标准主数据 | KEEP |
| `fixtures` | table | 42488 | 19 | fixture_id | 2 | N/A | `code/core/common.py` | `code/app/audit_data.py`<br>`code/app/check_freshness.py`<br>`code/app/cloud_scheduler.py` | 标准主数据 | KEEP |
| `lineup_snapshots` | table | 4174 | 8 | id | 1 | N/A | `code/ingest/sync_presnap.py` | `code/app/check_freshness.py`<br>`code/export/export_context_features.py`<br>`code/ingest/sync_presnap.py` | 原始付费/生产事实（永久保护） | KEEP |
| `match_links` | table | 608 | 6 | match_id | 1 | N/A | `code/export/big5_report.py` | `code/app/audit_data.py`<br>`code/export/big5_report.py`<br>`code/export/export_context_features.py` | 标准主数据 | KEEP |
| `odds_snapshots` | table | 2465 | 11 | id | 1 | N/A | `code/ingest/sync_presnap.py` | `code/app/check_freshness.py`<br>`code/core/picks_common.py`<br>`code/export/export_context_features.py` | 原始付费/生产事实（永久保护） | KEEP |
| `pitch_raw` | table | 1824 | 5 | match_id, kind | 1 | N/A | `code/core/pitch_data.py` | `code/app/check_freshness.py`<br>`code/core/pitch_data.py`<br>`code/export/export_context_features.py` | 原始付费/生产事实（永久保护） | KEEP |
| `player_links` | table | 15965 | 9 | tm_player_id | 3 | N/A | 静态扫描未命中 | `model/features/build_big5_v2.py`<br>`model/features/context_align.py`<br>`model/features/v2_loaders.py` | 标准主数据 | KEEP |
| `predictions` | table | 0 | 17 | id | 1 | N/A | 静态扫描未命中 | `code/app/cleanup_runtime.py`<br>`code/app/local_auto_refresh.py`<br>`code/app/predictions.py` | 原始付费/生产事实（永久保护） | KEEP |
| `source_raw` | table | 4134 | 6 | source, source_id | 1 | N/A | `code/ingest/sync_big5.py` | `code/app/audit_data.py`<br>`code/app/check_freshness.py`<br>`code/core/common.py` | 原始付费/生产事实（永久保护） | KEEP |
| `team_name_cache` | table | 149 | 4 | source, source_team_id, name | 1 | N/A | `code/ingest/sync_teams.py` | `code/app/audit_data.py`<br>`code/ingest/sync_teams.py` | 标准主数据 | KEEP |
| `the_odds_snapshots` | table | 73 | 10 | id | 0 | N/A | 静态扫描未命中 | 静态扫描未命中 | 原始付费/生产事实（永久保护） | KEEP |
| `titan_corner_odds` | table | 8716 | 25 | titan_match_id | 2 | N/A | `code/ingest/sync_titan_corner.py` | `code/ingest/sync_titan_corner.py`<br>`model/features/build_big5_v2.py`<br>`model/features/match_spine.py` | 标准主数据 | KEEP |
| `tm_absences_runs` | table | 102 | 6 | snapshot_date, fetched_at, league, absence_type | 1 | N/A | `code/ingest/sync_absences_tm.py` | `code/ingest/sync_absences_tm.py` | 标准主数据 | KEEP |
| `tm_absences_snapshot` | table | 3925 | 14 | snapshot_date, league, absence_type, tm_player_id, fetched_at | 1 | N/A | `code/ingest/sync_absences_tm.py` | `code/ingest/sync_absences_tm.py`<br>`model/features/context_align.py`<br>`model/features/v2_prematch.py` | 原始付费/生产事实（永久保护） | KEEP |
| `tm_clubs` | table | 303 | 7 | tm_club_id | 1 | N/A | `code/ingest/sync_coaches_tm.py` | `code/ingest/sync_absences_tm.py`<br>`code/ingest/sync_coaches_tm.py`<br>`model/features/build_big5_v2.py` | 标准主数据 | KEEP |
| `tm_coach_sync_log` | table | 25 | 4 | tm_club_id | 1 | N/A | `code/ingest/sync_coaches_tm.py` | `code/ingest/sync_coaches_tm.py` | 遗留待核（无活跃读写） | UNKNOWN |
| `tm_coach_tenures` | table | 3158 | 11 | tm_club_id, coach_id, start_date | 1 | N/A | `code/ingest/sync_coaches_tm.py` | `code/app/check_freshness.py`<br>`code/ingest/sync_coaches_tm.py`<br>`model/features/build_big5_v2.py` | 标准主数据 | KEEP |
| `tm_player_absences_history` | table | 62951 | 11 | tm_player_id, absence_type, season, reason, from_date | 1 | N/A | 静态扫描未命中 | `model/features/build_big5_v2.py`<br>`model/features/context_align.py`<br>`model/features/v2_loaders.py` | 原始付费/生产事实（永久保护） | KEEP |
| `tm_player_history_sync` | table | 3494 | 5 | tm_player_id | 1 | N/A | 静态扫描未命中 | `model/features/v2_loaders.py` | 原始付费/生产事实（永久保护） | KEEP |
| `tm_player_roster` | table | 49525 | 12 | tm_player_id, tm_club_id, season | 1 | N/A | 静态扫描未命中 | `model/features/build_big5_v2.py`<br>`model/features/context_align.py`<br>`model/features/v2_loaders.py` | 标准主数据 | KEEP |
| `upcoming_fixtures` | table | 173 | 6 | league, fixture_id | 1 | N/A | `code/ingest/sync_presnap.py` | `code/app/check_freshness.py`<br>`code/app/cloud_scheduler.py`<br>`code/app/feed_state.py` | 标准主数据 | KEEP |
| `v2_decisions` | table | 47 | 16 | decision_id | 2 | N/A | 静态扫描未命中 | `code/app/local_auto_refresh.py`<br>`code/app/predictions.py`<br>`code/app/publish_to_modelscope.py` | 原始付费/生产事实（永久保护） | KEEP |
| `v2_forecasts` | table | 4880 | 22 | forecast_id | 1 | N/A | 静态扫描未命中 | `code/app/predictions.py`<br>`code/app/publish_to_modelscope.py`<br>`model/pipelines/monitor_v2.py` | 原始付费/生产事实（永久保护） | KEEP |
| `v2_quotes` | table | 4880 | 16 | quote_id | 1 | N/A | 静态扫描未命中 | `code/app/predictions.py` | 原始付费/生产事实（永久保护） | KEEP |
| `v2_settlements` | table | 47 | 11 | decision_id | 1 | N/A | `code/app/predictions.py` | `code/app/local_auto_refresh.py`<br>`code/app/predictions.py`<br>`code/app/publish_to_modelscope.py` | 原始付费/生产事实（永久保护） | KEEP |
| `web_odds_5d` | table | 6940 | 14 | fixture_id | 0 | N/A | 静态扫描未命中 | `code/ingest/sync_titan_corner.py`<br>`code/ingest/sync_ultra_5dollar.py`<br>`model/features/addon_features.py` | 标准主数据 | KEEP |

### 竞彩库

| 名称 | 类型 | 行数 | 列数 | 主键/核心字段 | 索引数 | 体积 MB | 主要写入脚本（最多 3） | 主要读取脚本（最多 3） | D05 分类 | V4 建议 |
|---|---:|---:|---:|---|---:|---:|---|---|---|---|
| `jc_extra_odds_raw` | table | 5806 | 9 | match_id | 0 | N/A | 静态扫描未命中 | 静态扫描未命中 | 原始付费/生产事实（永久保护） | KEEP |
| `jc_matches` | table | 19249 | 41 | match_id | 2 | N/A | 静态扫描未命中 | 静态扫描未命中 | 标准主数据 | KEEP |
| `jc_odds_history` | table | 184902 | 11 | match_id, pool_code, update_time_bjt, seq_idx | 2 | N/A | 静态扫描未命中 | 静态扫描未命中 | 原始付费/生产事实（永久保护） | KEEP |
| `jc_onsale_snapshots` | table | 35 | 33 | snapshot_time_bjt, match_id | 2 | N/A | `code/ingest/sync_sporttery_onsale.py` | `code/ingest/sync_sporttery_onsale.py`<br>`model/pipelines/predict_addons.py` | 原始付费/生产事实（永久保护） | KEEP |
| `jc_ttg_history` | table | 20503 | 11 | match_id, seq_idx | 2 | N/A | 静态扫描未命中 | 静态扫描未命中 | 遗留待核（无活跃读写） | ARCHIVE |
| `lottery_fixture_bridge` | table | 15765 | 10 | source_type, source_key | 2 | N/A | 静态扫描未命中 | 静态扫描未命中 | 标准主数据 | KEEP |
| `zc_issue_matches` | table | 11704 | 14 | draw_num, match_num | 2 | N/A | `code/ingest/sync_sporttery_zc.py` | `code/app/local_auto_refresh.py`<br>`code/ingest/sync_sporttery_zc.py`<br>`model/pipelines/predict_addons.py` | 标准主数据 | KEEP |
| `zc_issues` | table | 836 | 19 | draw_num | 2 | N/A | `code/ingest/sync_sporttery_zc.py` | `code/app/cloud_scheduler.py`<br>`code/app/publish_to_modelscope.py`<br>`code/ingest/sync_sporttery_zc.py` | 标准主数据 | KEEP |
| `zc_onsale_issues` | table | 3 | 6 | draw_num | 1 | N/A | `code/ingest/sync_sporttery_zc.py` | `code/app/cloud_scheduler.py`<br>`code/app/local_auto_refresh.py`<br>`code/app/publish_to_modelscope.py` | 标准主数据 | KEEP |
| `zc_onsale_matches` | table | 42 | 12 | draw_num, match_num | 1 | N/A | `code/ingest/sync_sporttery_zc.py` | `code/ingest/sync_sporttery_zc.py`<br>`model/pipelines/predict_addons.py` | 标准主数据 | KEEP |

## 3. 重点大表与高风险发现

### 欧洲足球库：行数前 10 表（dbstat 不可用，无法精确排序物理体积）

1. `fixture_odds_history`：342,136 行，9 列，N/A MB；字段：fixture_id, market, bookmaker, ticks_json, tick_count, min_recorded_at, max_recorded_at, is_complete, fetched_at。
2. `fixture_odds_multi`：339,874 行，5 列，N/A MB；字段：fixture_id, bookmaker, bookmaker_name, odds_json, fetched_at。
3. `context_raw`：254,426 行，7 列，N/A MB；字段：source, competition, season, match_id, kind, payload, fetched_at。
4. `elo_club_ratings`：124,623 行，7 列，N/A MB；字段：snapshot_date, club, country, elo, rank, source, fetched_at。
5. `tm_player_absences_history`：62,951 行，11 列，N/A MB；字段：tm_player_id, player_name, absence_type, season, competition, reason, from_date, until_date, days, games_missed, fetched_at。
6. `tm_player_roster`：49,525 行，12 列，N/A MB；字段：tm_player_id, player_name, player_slug, tm_club_id, team_id, league, season, appearances, minutes, market_value, market_value_eur, fetched_at。
7. `fixture_odds`：42,488 行，4 列，N/A MB；字段：fixture_id, bet365_json, raw_json, fetched_at。
8. `fixtures`：42,488 行，19 列，N/A MB；字段：fixture_id, league_id, kickoff_utc, season, status, home_id, home_team, away_id, away_team, home_corners, away_corners, home_yellows, away_yellows, home_reds, away_reds, home_goals, away_goals, raw_json, fetched_at。
9. `fixture_events`：42,484 行，3 列，N/A MB；字段：fixture_id, events_json, fetched_at。
10. `fd_matches`：41,921 行，55 列，N/A MB；字段：match_id, season, league, div_code, match_date, kickoff_utc, home_team, away_team, referee, fthg, ftag, hthg, htag, hs, as_, hst, ast, hf, af, hc, ac, hy, ay, hr…。
### 竞彩库：行数前 10 表（dbstat 不可用，无法精确排序物理体积）

1. `jc_odds_history`：184,902 行，11 列，N/A MB；字段：match_id, pool_code, update_time_bjt, seq_idx, goal_line, h, d, a, hf, df, af。
2. `jc_ttg_history`：20,503 行，11 列，N/A MB；字段：match_id, update_time_bjt, seq_idx, s0, s1, s2, s3, s4, s5, s6, s7。
3. `jc_matches`：19,249 行，41 列，N/A MB；字段：match_id, match_date, match_num, match_num_str, league_id, league_name, league_abbr, home_team_id, home_team, home_team_all, away_team_id, away_team, away_team_all, goal_line, betting_single_raw, betting_single_had, betting_single_hhad, half_score, full_score, home_goals, away_goals, win_flag, pool_status, is_cancel…。
4. `lottery_fixture_bridge`：15,765 行，10 列，N/A MB；字段：source_type, source_key, main_fixture_id, main_season, main_league_id, match_method, date_diff_days, score_verified, confidence, updated_at。
5. `zc_issue_matches`：11,704 行，14 列，N/A MB；字段：draw_num, match_num, match_name, start_time, home_team, home_team_all, away_team, away_team_all, result, half_score, full_score, home_goals, away_goals, infohub_match_id。
6. `jc_extra_odds_raw`：5,806 行，9 列，N/A MB；字段：match_id, ttg_count, hafu_count, crs_count, ttg_list_json, hafu_list_json, crs_list_json, single_list_json, fetched_at。
7. `zc_issues`：836 行，19 列，N/A MB；字段：draw_num, draw_time, sale_begin_time, sale_end_time, draw_result, sfc_sale_amount, sfc_pool_balance, rj9_sale_amount, rj9_pool_balance, sfc_first_count, sfc_first_amount, sfc_second_count, sfc_second_amount, rj9_count, rj9_amount, is_delay, prize_list_json, raw_json, fetched_at。
8. `zc_onsale_matches`：42 行，12 列，N/A MB；字段：draw_num, match_num, match_name, start_time, home_team, home_team_all, away_team, away_team_all, ref_h, ref_d, ref_a, infohub_match_id。
9. `jc_onsale_snapshots`：35 行，33 列，N/A MB；字段：snapshot_time_bjt, match_id, business_date, match_num_str, match_date, match_time, league_abbr, league_name, home_team, away_team, sell_status, had_h, had_d, had_a, hhad_goal_line, hhad_h, hhad_d, hhad_a, ttg_s0, ttg_s1, ttg_s2, ttg_s3, ttg_s4, ttg_s5…。
10. `zc_onsale_issues`：3 行，6 列，N/A MB；字段：draw_num, sale_begin_time, sale_end_time, estimate_draw_time, fetched_at, raw_json。

膨胀点与 D60：高风险 JSON 明细为 `fixture_odds_history.ticks_json`（单行多 tick）、`fixture_odds_multi.odds_json`、`odds_snapshots.odds_json`（该独立快照表覆盖 362 场）、`fixtures.raw_json`、`context_raw.payload`；本环境未启用 dbstat，行数榜不能代表物理体积排名。D60 要求保留原始 JSON，并增量派生含 fixture、庄家、市场、tick 身份、源时间、盘口、水位、异常与来源的明细；JSON 展开仅作为派生层迁 Parquet 候选，原始事实保留。

#### 疑似孤立表/死表

##### 欧洲足球库
- `fixture_extra`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
- `the_odds_snapshots`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
##### 竞彩库
- `jc_extra_odds_raw`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
- `jc_matches`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
- `jc_odds_history`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
- `jc_ttg_history`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。
- `lottery_fixture_bridge`：扫描范围内零文本引用；候选遗留/死表，仅可标记待核，动态 SQL、外部使用和采集入口须另核。

#### `sync_cloud_delta.py` / SYNC01 只读核查

- 静态路径：`code/app/sync_cloud_delta.py` 的 TABLES 为 `odds_snapshots`、`lineup_snapshots`、`v2_forecasts`、`v2_quotes`、`v2_decisions`、`v2_settlements`。导出路径使用只读源连接，筛选 odds/lineup 的 `collected_at`、forecast/decision 的 `run_date`，再按外键/时间窗导出 quotes 与 settlements。
- merge 路径在非 dry-run 会以普通可写连接 `BEGIN IMMEDIATE`，按身份键跳过已存在行；快照身份为 source/league/season/fixture_id/collected_at[/bookmaker]，台账身份为 forecast_id/quote_id/decision_id，settlement 以 decision_id。审计未执行该脚本。
- 修订跳过风险：冲突检查以“键存在即跳过”为主，不比较已有行与输入行的字段差异；同一快照身份或生产主键发生实质修订时，旧值会阻止新值覆盖。`INSERT OR IGNORE` 还会隐藏约束冲突细节。需确认 SYNC01 是否预期保留修订历史或通过修订表/新身份同步；只读静态检查不能裁定协议意图。

## 4. 各赛季数据覆盖初探快照

只读快照按 season 汇总 `fixtures`，并尝试连接赔率、事件、统计、伤停、阵容主表；若字段或表缺失，在对应覆盖列注明 N/A。完赛和赛果均要求状态为 finished/complete 等已完赛枚举；赛果还要求主客比分非空。角球/牌类按 fixtures 事实列；赔率快照覆盖按 `fixture_odds` 的非空 JSON fixture 识别，赔率 history 按 `fixture_odds_history` 是否至少一条记录识别。

| 库 | season | 总场次 | 五大联赛 | 完赛 | 有赛果 | 有角球 | 有红黄牌 | 有赔率快照 | 有赔率 history |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
<!-- season detail for 欧洲足球库; fixture source=fixtures -->
| 欧洲足球库 | 19/20 | 5143 | 1641/5143 (31.91%) | 5143/5143 (100.00%) | 5143/5143 (100.00%) | 5143/5143 (100.00%) | 5143/5143 (100.00%) | 5143/5143 (100.00%) | 4524/5143 (87.96%) |
| 欧洲足球库 | 20/21 | 5353 | 1738/5353 (32.47%) | 5353/5353 (100.00%) | 5353/5353 (100.00%) | 5353/5353 (100.00%) | 5353/5353 (100.00%) | 5353/5353 (100.00%) | 5202/5353 (97.18%) |
| 欧洲足球库 | 21/22 | 5278 | 1674/5278 (31.72%) | 5278/5278 (100.00%) | 5278/5278 (100.00%) | 5278/5278 (100.00%) | 5278/5278 (100.00%) | 5278/5278 (100.00%) | 5267/5278 (99.79%) |
| 欧洲足球库 | 22/23 | 5806 | 1747/5806 (30.09%) | 5806/5806 (100.00%) | 5806/5806 (100.00%) | 5806/5806 (100.00%) | 5806/5806 (100.00%) | 5806/5806 (100.00%) | 5717/5806 (98.47%) |
| 欧洲足球库 | 23/24 | 6191 | 1668/6191 (26.94%) | 6189/6191 (99.97%) | 6189/6191 (99.97%) | 6191/6191 (100.00%) | 6191/6191 (100.00%) | 6191/6191 (100.00%) | 6088/6191 (98.34%) |
| 欧洲足球库 | 24/25 | 6200 | 1999/6200 (32.24%) | 6200/6200 (100.00%) | 6200/6200 (100.00%) | 6200/6200 (100.00%) | 6200/6200 (100.00%) | 6200/6200 (100.00%) | 5934/6200 (95.71%) |
| 欧洲足球库 | 25/26 | 5997 | 2046/5997 (34.12%) | 5997/5997 (100.00%) | 5997/5997 (100.00%) | 5997/5997 (100.00%) | 5997/5997 (100.00%) | 5997/5997 (100.00%) | 5996/5997 (99.98%) |
| 欧洲足球库 | 26/27 | 2520 | 774/2520 (30.71%) | 2520/2520 (100.00%) | 2520/2520 (100.00%) | 2520/2520 (100.00%) | 2520/2520 (100.00%) | 2520/2520 (100.00%) | 2471/2520 (98.06%) |
<!-- season detail for 竞彩库; fixture source=missing -->
| 竞彩库 | N/A | — | — | — | — | — | — | — | — | — |

### 覆盖快照口径与缺口

- 本快照可识别的赛事/赔率等表名与字段依赖见上表及 schema；跨源 ID、赛果字段语义、状态枚举需在迁移契约核验。角球与红黄牌只按 fixtures 上明确列识别；若事实仅存在事件表，覆盖指标暂无法完整还原。
- 竞彩库若无 `fixtures`/`season` 规范实体，其赛季覆盖不适用；本表将按可识别字段报告 N/A。

## 方法与审计限制

- 每张对象的行数通过 `COUNT(*)`；体积优先取 `dbstat` 的对象页字节数，视图无独立存储记为 N/A。索引数按 `PRAGMA index_list`，仅对基表有意义。
- 主要读写脚本是目标目录内基于表名/SQL模式的静态文本命中，最多列 3 条；动态构造、通用 DAO、外部调度及间接视图依赖可能漏报。没有写脚本静态命中不证明该表没有写入者。
- 分类依据 DECISIONS D05/D60/D62/D78；属于本次审计建议，非已确认的物理迁移/删除批准。永久保护类不得删除；处置须后续依赖清单、等价验证、备份与审批。
- WAL/SHM 文件大小仅为审计时文件系统观察；只读连接可能看到 WAL 中已提交数据，本报告不执行 checkpoint。
