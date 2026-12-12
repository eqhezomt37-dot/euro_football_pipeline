<!-- 本文件由 `scripts/generate_data_catalog.py` 自动生成，请勿手工修改。 -->
# 本地大文件与数据库元数据视图

自动生成时间：`2026-12-13 00:43:56`。业务口径与特征定义请查阅 [数据口径与运行手册](../数据口径与运行手册.md) 与 [特征字典](feature_dictionary.md)。

## 概览清单（未入库的本地大文件）

| 路径 | 类型 | 体积 | 规模摘要 | 最后修改 |
| --- | --- | --- | --- | --- |
| `data/europe_football.sqlite3` | SQLite DB | 2795.05 MB | 37 张表/视图，共 958,345 行 | 2026-12-11 17:31:01 |
| `data/jingcai_lottery.sqlite3` | SQLite DB | 111.73 MB | 10 张表/视图，共 258,845 行 | 2026-12-11 01:25:36 |
| `output/分析基础/球员出场分钟.csv` | CSV | 12.72 MB | 114,911 行 × 13 列 | 2026-11-30 18:57:12 |
| `research/experiments/EXP-JC-v1/outputs/parlays_ledger.csv` | CSV | 46.24 MB | 298,965 行 × 18 列 | 2026-12-03 19:00:39 |
| `research/experiments/EXP-P7-05_derived_star_eval/reprice_rows.csv` | CSV | 64.40 MB | 230,104 行 × 47 列 | 2026-12-01 22:21:23 |
| `research/experiments/EXP-V31-WAVE2-BASELINE/outputs/audit_tables/settlement_diff.csv` | CSV | 117.22 MB | 724,372 行 × 25 列 | 2026-12-05 06:15:04 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 05:18:20 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2024-25_duals.npz` | NPZ Checkpoint | 1.89 MB | 12 个数组 | 2026-12-06 05:19:16 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2025-26_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 05:20:06 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2026-27_duals.npz` | NPZ Checkpoint | 0.67 MB | 12 个数组 | 2026-12-06 05:22:45 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 05:18:53 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2024-25_duals.npz` | NPZ Checkpoint | 1.89 MB | 12 个数组 | 2026-12-06 05:19:59 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2025-26_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 05:20:55 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2026-27_duals.npz` | NPZ Checkpoint | 0.67 MB | 12 个数组 | 2026-12-06 05:23:50 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 05:19:09 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2024-25_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 05:20:38 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2025-26_duals.npz` | NPZ Checkpoint | 1.92 MB | 12 个数组 | 2026-12-06 05:22:50 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2026-27_duals.npz` | NPZ Checkpoint | 0.67 MB | 12 个数组 | 2026-12-06 05:24:11 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2023-24_duals.npz` | NPZ Checkpoint | 11.47 MB | 72 个数组 | 2026-12-06 05:06:27 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2024-25_duals.npz` | NPZ Checkpoint | 11.36 MB | 72 个数组 | 2026-12-06 05:07:49 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2025-26_duals.npz` | NPZ Checkpoint | 11.50 MB | 72 个数组 | 2026-12-06 05:09:09 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2026-27_duals.npz` | NPZ Checkpoint | 4.01 MB | 72 个数组 | 2026-12-06 05:10:06 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 04:23:07 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2024-25_duals.npz` | NPZ Checkpoint | 1.89 MB | 12 个数组 | 2026-12-06 04:24:10 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2025-26_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 04:25:07 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2026-27_duals.npz` | NPZ Checkpoint | 0.67 MB | 12 个数组 | 2026-12-06 04:28:08 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 04:23:44 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2024-25_duals.npz` | NPZ Checkpoint | 1.89 MB | 12 个数组 | 2026-12-06 04:24:59 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2025-26_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 04:26:02 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2026-27_duals.npz` | NPZ Checkpoint | 0.66 MB | 12 个数组 | 2026-12-06 04:29:10 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2023-24_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 04:23:47 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2024-25_duals.npz` | NPZ Checkpoint | 1.90 MB | 12 个数组 | 2026-12-06 04:25:12 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2025-26_duals.npz` | NPZ Checkpoint | 1.91 MB | 12 个数组 | 2026-12-06 04:27:33 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2026-27_duals.npz` | NPZ Checkpoint | 0.67 MB | 12 个数组 | 2026-12-06 04:29:07 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2023-24_duals.npz` | NPZ Checkpoint | 11.47 MB | 72 个数组 | 2026-12-06 04:09:32 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2024-25_duals.npz` | NPZ Checkpoint | 11.36 MB | 72 个数组 | 2026-12-06 04:11:06 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2025-26_duals.npz` | NPZ Checkpoint | 11.50 MB | 72 个数组 | 2026-12-06 04:12:37 |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2026-27_duals.npz` | NPZ Checkpoint | 4.01 MB | 72 个数组 | 2026-12-06 04:13:49 |

## 1. SQLite 数据库详情

### `data/europe_football.sqlite3`

- **文件大小**：2795.05 MB | **表/视图数**：37 | **总行数(表)**：958,345 | **更新时间**：2026-12-11 17:31:01

| 表/视图名 | 类型 | 行数 | 列数 | 主键 |
| --- | --- | --- | --- | --- |
| `betarchives_match` | table | 788 | 8 | `match_slug` |
| `betarchives_odds` | table | 16,948 | 8 | `match_slug`, `market`, `line`, `selection` |
| `context_raw` | table | 180,739 | 7 | `source`, `competition`, `season`, `match_id`, `kind` |
| `elo_club_ratings` | table | 91,678 | 7 | `snapshot_date`, `club` |
| `elo_national_matches` | table | 8,928 | 18 | `match_key` |
| `elo_national_teams` | table | 331 | 6 | `team_code` |
| `fd_matches` | table | 19,303 | 55 | `match_id` |
| `fixture_events` | table | 26,710 | 3 | `fixture_id` |
| `fixture_extra` | table | 2 | 4 | `fixture_id`, `kind` |
| `fixture_odds` | table | 26,714 | 4 | `fixture_id` |
| `fixture_odds_history` | table | 229,722 | 9 | `fixture_id`, `market`, `bookmaker` |
| `fixture_odds_multi` | table | 213,682 | 5 | `fixture_id`, `bookmaker` |
| `fixtures` | table | 26,714 | 19 | `fixture_id` |
| `lineup_snapshots` | table | 2,166 | 8 | `id` |
| `match_links` | table | 608 | 6 | `match_id` |
| `odds_snapshots` | table | 1,268 | 11 | `id` |
| `pitch_raw` | table | 1,824 | 5 | `match_id`, `kind` |
| `player_links` | table | 9,214 | 9 | `tm_player_id` |
| `predictions` | table | 0 | 17 | `id` |
| `source_raw` | table | 4,134 | 6 | `source`, `source_id` |
| `team_name_cache` | table | 149 | 4 | `source`, `source_team_id`, `name` |
| `the_odds_snapshots` | table | 73 | 10 | `id` |
| `titan_corner_odds` | table | 8,716 | 25 | `titan_match_id` |
| `tm_absences_runs` | table | 48 | 6 | `snapshot_date`, `fetched_at`, `league`, `absence_type` |
| `tm_absences_snapshot` | table | 2,313 | 14 | `snapshot_date`, `league`, `absence_type`, `tm_player_id`, `fetched_at` |
| `tm_clubs` | table | 303 | 7 | `tm_club_id` |
| `tm_coach_sync_log` | table | 15 | 4 | `tm_club_id` |
| `tm_coach_tenures` | table | 3,148 | 11 | `tm_club_id`, `coach_id`, `start_date` |
| `tm_player_absences_history` | table | 40,269 | 11 | `tm_player_id`, `absence_type`, `season`, `reason`, `from_date` |
| `tm_player_history_sync` | table | 3,494 | 5 | `tm_player_id` |
| `tm_player_roster` | table | 25,183 | 12 | `tm_player_id`, `tm_club_id`, `season` |
| `upcoming_fixtures` | table | 173 | 6 | `league`, `fixture_id` |
| `v2_decisions` | table | 24 | 16 | `decision_id` |
| `v2_forecasts` | table | 3,000 | 22 | `forecast_id` |
| `v2_quotes` | table | 3,000 | 16 | `quote_id` |
| `v2_settlements` | table | 24 | 11 | `decision_id` |
| `web_odds_5d` | table | 6,940 | 14 | `fixture_id` |

#### 表 `betarchives_match`（table，788 行）

```sql
CREATE TABLE betarchives_match (
            match_slug TEXT PRIMARY KEY,
            match_date TEXT NOT NULL,
            league TEXT NOT NULL,
            home_name TEXT,
            away_name TEXT,
            home_goals INTEGER,
            away_goals INTEGER,
            scraped_at TEXT NOT NULL
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_slug` | TEXT | 0.0% | 788 | Top值: `wolverhampton-vs-blackburn-…` (0.1%), `sheff-utd-vs-birmingham-202…` (0.1%), `bristol-city-vs-millwall-20…` (0.1%), `middlesbrough-vs-lincoln-ci…` (0.1%), `charlton-vs-derby-2026-08-15` (0.1%) |
| `match_date` | TEXT | 0.0% | 75 | 范围: 2026-08-07 ~ 2026-11-24 |
| `league` | TEXT | 0.0% | 6 | Top值: `英冠` (23.9%), `西乙` (19.7%), `意乙` (15.0%), `法乙` (14.8%), `荷甲` (14.1%) |
| `home_name` | TEXT | 0.0% | 120 | Top值: `Bristol City` (1.1%), `Charlton` (1.1%), `Portsmouth` (1.1%), `Cardiff` (1.1%), `Girona` (1.1%) |
| `away_name` | TEXT | 0.0% | 120 | Top值: `Lincoln City` (1.1%), `Swansea` (1.1%), `West Ham` (1.1%), `Southampton` (1.1%), `Millwall` (1.0%) |
| `home_goals` | INTEGER | 0.0% | 7 | min=0, p25=1, med=1, mean=1.5838, p75=2, max=6 |
| `away_goals` | INTEGER | 0.0% | 9 | min=0, p25=0, med=1, mean=1.3668, p75=2, max=9 |
| `scraped_at` | TEXT | 0.0% | 788 | Top值: `2026-11-22T16:55:27.376000+…` (0.1%), `2026-11-22T16:55:29.662478+…` (0.1%), `2026-11-22T16:55:31.985310+…` (0.1%), `2026-11-22T16:55:34.251297+…` (0.1%), `2026-11-22T16:55:36.502365+…` (0.1%) |

**前 5 行样例**

| match_slug | match_date | league | home_name | away_name | home_goals | away_goals | scraped_at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wolverhampton-vs-blackburn-2026-08-14 | 2026-08-14 | 英冠 | Wolverhampton | Blackburn | 2 | 2 | 2026-11-22T16:55:27.376000+00:00 |
| sheff-utd-vs-birmingham-2026-08-15 | 2026-08-15 | 英冠 | Sheff Utd | Birmingham | 0 | 0 | 2026-11-22T16:55:29.662478+00:00 |
| bristol-city-vs-millwall-2026-08-15 | 2026-08-15 | 英冠 | Bristol City | Millwall | 0 | 2 | 2026-11-22T16:55:31.985310+00:00 |
| middlesbrough-vs-lincoln-city-2026-08-15 | 2026-08-15 | 英冠 | Middlesbrough | Lincoln City | 2 | 1 | 2026-11-22T16:55:34.251297+00:00 |
| charlton-vs-derby-2026-08-15 | 2026-08-15 | 英冠 | Charlton | Derby | 2 | 1 | 2026-11-22T16:55:36.502365+00:00 |

#### 表 `betarchives_odds`（table，16,948 行）

```sql
CREATE TABLE betarchives_odds (
            match_slug TEXT NOT NULL,
            market TEXT NOT NULL,
            line REAL,
            is_main INTEGER NOT NULL DEFAULT 0,
            selection TEXT NOT NULL,
            opening REAL,
            closing REAL,
            won INTEGER,
            PRIMARY KEY (match_slug, market, line, selection)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_slug` | TEXT | 0.0% | 787 | Top值: `lincoln-city-vs-burnley-202…` (0.2%), `sheff-utd-vs-derby-2026-10-…` (0.2%), `las-palmas-vs-real-sociedad…` (0.2%), `cardiff-vs-watford-2026-10-…` (0.2%), `middlesbrough-vs-cardiff-20…` (0.2%) |
| `market` | TEXT | 0.0% | 7 | Top值: `goals` (39.8%), `asian_handicap` (14.3%), `corner_asian` (11.3%), `corners` (10.8%), `ht_corners` (10.1%) |
| `line` | REAL | 0.0% | 47 | min=-6, p25=0.25, med=3.5, mean=3.2826, p75=5.5, max=11.5 |
| `is_main` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0646, p75=0, max=1 |
| `selection` | TEXT | 0.0% | 4 | Top值: `over` (34.1%), `under` (34.1%), `home` (15.9%), `away` (15.9%) |
| `opening` | REAL | 0.0% | 101 | min=1, p25=1.8, med=1.9, mean=3.895, p75=2, max=51 |
| `closing` | REAL | 0.0% | 100 | min=1, p25=1.8, med=1.9, mean=3.9431, p75=2, max=51 |
| `won` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.3911, p75=1, max=1 |

**前 5 行样例**

| match_slug | market | line | is_main | selection | opening | closing | won |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wolverhampton-vs-blackburn-2026-08-14 | asian_handicap | -1.0 | 0 | home | 1.88 | 1.85 | 0 |
| wolverhampton-vs-blackburn-2026-08-14 | asian_handicap | -1.0 | 0 | away | 1.98 | 2.0 | 1 |
| wolverhampton-vs-blackburn-2026-08-14 | goals | 2.5 | 1 | over | 1.88 | 1.88 | 1 |
| wolverhampton-vs-blackburn-2026-08-14 | goals | 2.5 | 1 | under | 1.98 | 1.98 | 0 |
| wolverhampton-vs-blackburn-2026-08-14 | corners | 10.0 | 0 | over | 1.93 | 2.0 | 0 |

#### 表 `context_raw`（table，180,739 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE context_raw (
            source TEXT NOT NULL, competition TEXT NOT NULL, season TEXT NOT NULL,
            match_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, fetched_at TEXT NOT NULL,
            PRIMARY KEY (source, competition, season, match_id, kind)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `source` | TEXT | 0.0% | 2 | Top值: `ESPN` (86.3%), `PitchAPI` (13.7%) |
| `competition` | TEXT | 0.0% | 30 | Top值: `英冠` (9.2%), `意乙` (9.0%), `西乙` (7.9%), `德乙` (7.4%), `法乙` (7.2%) |
| `season` | TEXT | 0.0% | 3 | Top值: `2025-26` (64.2%), `2026-27` (22.1%), `2026/2027` (13.7%) |
| `match_id` | TEXT | 0.0% | 9,323 | Top值: `m_18MAD7` (0.0%), `m_2kSET4` (0.0%), `m_1LdzQe` (0.0%), `m_2qX8A6` (0.0%), `m_0pk6hw` (0.0%) |
| `kind` | TEXT | 0.0% | 7 | Top值: `fixture` (34.1%), `summary` (29.4%), `referee` (26.7%), `coach` (6.7%), `summary_missing` (1.1%) |
| `payload` | TEXT | 0.0% | 14,918 | Top值: `{"referee": null, "finished…` (17.5%), `{}` (1.1%), `{"referee": "Serdar Gözübüy…` (0.1%), `{"referee": "Allard Lindhou…` (0.1%), `{"referee": "Joey Kooij", "…` (0.1%) |
| `fetched_at` | TEXT | 0.0% | 11,327 | Top值: `2026-11-24T11:50:24.542032+…` (24.2%), `2026-11-24T08:50:53.146559+…` (1.2%), `2026-11-24T08:51:15.330584+…` (1.2%), `2026-11-24T11:49:05.015307+…` (0.9%), `2026-11-24T08:52:48.848825+…` (0.8%) |

**前 5 行样例**

| source | competition | season | match_id | kind | payload | fetched_at |
| --- | --- | --- | --- | --- | --- | --- |
| PitchAPI | 欧冠 | 2026/2027 | m_18MAD7 | lineups | {"match_id": "m_18MAD7", "home_team": {"id": "t_2jeqmO", "name": "AEK Athens", … | 2026-11-22T12:10:16.078367+00:00 |
| PitchAPI | 欧冠 | 2026/2027 | m_18MAD7 | events | {"match_id": "m_18MAD7", "events": [{"event_type": "yellowcard", "minute": 11, … | 2026-11-22T12:10:16.532068+00:00 |
| PitchAPI | 欧冠 | 2026/2027 | m_2kSET4 | lineups | {"match_id": "m_2kSET4", "home_team": {"id": "t_1mTmMO", "name": "Club Brugge",… | 2026-11-22T12:10:16.987283+00:00 |
| PitchAPI | 欧冠 | 2026/2027 | m_2kSET4 | events | {"match_id": "m_2kSET4", "events": [{"event_type": "yellowcard", "minute": 9, "… | 2026-11-22T12:10:16.994356+00:00 |
| PitchAPI | 欧冠 | 2026/2027 | m_1LdzQe | lineups | {"match_id": "m_1LdzQe", "home_team": {"id": "t_4NZcri", "name": "Real Madrid",… | 2026-11-22T12:10:16.998360+00:00 |

#### 表 `elo_club_ratings`（table，91,678 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE elo_club_ratings (
            snapshot_date TEXT NOT NULL,
            club TEXT NOT NULL,
            country TEXT NOT NULL DEFAULT '',
            elo REAL NOT NULL,
            rank INTEGER,
            source TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (snapshot_date, club)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `snapshot_date` | TEXT | 0.0% | 49 | 范围: 2020-07-01 ~ 2022-07-01 |
| `club` | TEXT | 0.0% | 492 | Top值: `Aalborg` (0.2%), `Aarhus` (0.2%), `Aberdeen` (0.2%), `Admira` (0.2%), `AEK` (0.2%) |
| `country` | TEXT | 0.0% | 19 | Top值: `ENG` (10.7%), `ESP` (10.2%), `ITA` (9.7%), `FRA` (9.7%), `GER` (8.7%) |
| `elo` | REAL | 0.0% | 14,228 | min=1,069.68, p25=1,374.945, med=1,465.28, mean=1,488.2215, p75=1,585.5575, max=2,066.39 |
| `rank` | INTEGER | 100.0% | 0 | 全为空值 |
| `source` | TEXT | 0.0% | 1 | Top值: `clubelo_archive` (100.0%) |
| `fetched_at` | TEXT | 0.0% | 1 | Top值: `2026-12-03T09:33:29.939122+…` (100.0%) |

**前 5 行样例**

| snapshot_date | club | country | elo | rank | source | fetched_at |
| --- | --- | --- | --- | --- | --- | --- |
| 2020-07-01 | Aalborg | DEN | 1380.6 |  | clubelo_archive | 2026-12-03T09:33:29.939122+00:00 |
| 2020-07-01 | Aalesund | NOR | 1229.32 |  | clubelo_archive | 2026-12-03T09:33:29.939122+00:00 |
| 2020-07-01 | Aarhus | DEN | 1452.05 |  | clubelo_archive | 2026-12-03T09:33:29.939122+00:00 |
| 2020-07-01 | Aberdeen | SCO | 1406.13 |  | clubelo_archive | 2026-12-03T09:33:29.939122+00:00 |
| 2020-07-01 | Admira | AUT | 1359.75 |  | clubelo_archive | 2026-12-03T09:33:29.939122+00:00 |

#### 表 `elo_national_matches`（table，8,928 行）

```sql
CREATE TABLE elo_national_matches (
            match_key TEXT PRIMARY KEY,
            match_date TEXT NOT NULL,
            year INTEGER NOT NULL,
            team1_code TEXT NOT NULL,
            team2_code TEXT NOT NULL,
            score1 INTEGER,
            score2 INTEGER,
            comp_code TEXT,
            venue_code TEXT,
            is_neutral INTEGER NOT NULL,
            elo_change INTEGER,
            team1_elo_pre INTEGER,
            team2_elo_pre INTEGER,
            team1_elo_post INTEGER,
            team2_elo_post INTEGER,
            team1_rank_post INTEGER,
            team2_rank_post INTEGER,
            fetched_at TEXT NOT NULL
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_key` | TEXT | 0.0% | 8,928 | Top值: `2018-01-02_IQ_AE_GLF` (0.0%), `2018-01-02_OM_BH_GLF` (0.0%), `2018-01-05_OM_AE_GLF` (0.0%), `2018-01-07_EE_SE_F` (0.0%), `2018-01-11_FI_JO_F` (0.0%) |
| `match_date` | TEXT | 0.0% | 1,219 | 范围: 2018-01-02 ~ 2026-11-17 |
| `year` | INTEGER | 0.0% | 9 | min=2,018, p25=2,020, med=2,022, mean=2,022.2086, p75=2,024, max=2,026 |
| `team1_code` | TEXT | 0.3% | 226 | Top值: `US` (1.3%), `MA` (1.1%), `JP` (1.0%), `QA` (1.0%), `DZ` (0.9%) |
| `team2_code` | TEXT | 0.7% | 230 | Top值: `PA` (0.9%), `SY` (0.8%), `MX` (0.8%), `ZM` (0.8%), `TN` (0.7%) |
| `score1` | INTEGER | 0.0% | 16 | min=0, p25=1, med=2, mean=1.8196, p75=3, max=15 |
| `score2` | INTEGER | 0.0% | 11 | min=0, p25=0, med=1, mean=0.8877, p75=1, max=11 |
| `comp_code` | TEXT | 0.0% | 88 | Top值: `F` (27.1%), `WQ` (16.5%), `FQ` (7.5%), `EQ` (5.6%), `WQS` (3.3%) |
| `venue_code` | TEXT | 67.7% | 139 | Top值: `US` (14.3%), `QA` (9.5%), `MA` (7.5%), `ZA` (6.8%), `AE` (5.5%) |
| `is_neutral` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.3235, p75=1, max=1 |
| `elo_change` | INTEGER | 0.0% | 130 | min=-69, p25=-5, med=4, mean=3.4475, p75=12, max=80 |
| `team1_elo_pre` | INTEGER | 0.0% | 1,469 | min=372, p25=1,297.75, med=1,518, mean=1,496.3677, p75=1,731, max=2,290 |
| `team2_elo_pre` | INTEGER | 0.0% | 1,535 | min=376, p25=1,242, med=1,436.5, mean=1,427.4337, p75=1,673, max=2,287 |
| `team1_elo_post` | INTEGER | 0.0% | 1,479 | min=388, p25=1,302, med=1,521, mean=1,499.8152, p75=1,735, max=2,282 |
| `team2_elo_post` | INTEGER | 0.0% | 1,530 | min=369, p25=1,238, med=1,432, mean=1,423.9862, p75=1,668, max=2,290 |
| `team1_rank_post` | INTEGER | 0.0% | 240 | min=1, p25=36, med=77, mean=87.6904, p75=135, max=243 |
| `team2_rank_post` | INTEGER | 0.0% | 242 | min=1, p25=47, med=96, mean=101.5646, p75=152, max=244 |
| `fetched_at` | TEXT | 0.0% | 2 | Top值: `2026-12-03T09:23:50.551993+…` (88.7%), `2026-12-04T08:51:20.755627+…` (11.3%) |

**前 5 行样例**

| match_key | match_date | year | team1_code | team2_code | score1 | score2 | comp_code | venue_code | is_neutral | elo_change | team1_elo_pre | team2_elo_pre | team1_elo_post | team2_elo_post | team1_rank_post | team2_rank_post | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018-01-02_IQ_AE_GLF | 2018-01-02 | 2018 | IQ | AE | 0 | 0 | GLF | KW | 1 | -1 | 1572 | 1563 | 1571 | 1564 | 67 | 69 | 2026-12-03T09:23:50.551993+00:00 |
| 2018-01-02_OM_BH_GLF | 2018-01-02 | 2018 | OM | BH | 1 | 0 | GLF | KW | 1 | 15 | 1516 | 1420 | 1531 | 1405 | 75 | 108 | 2026-12-03T09:23:50.551993+00:00 |
| 2018-01-05_OM_AE_GLF | 2018-01-05 | 2018 | OM | AE | 0 | 0 | GLF | KW | 1 | 2 | 1531 | 1564 | 1533 | 1562 | 74 | 71 | 2026-12-03T09:23:50.551993+00:00 |
| 2018-01-07_EE_SE_F | 2018-01-07 | 2018 | EE | SE | 1 | 1 | F | AE | 1 | 7 | 1506 | 1823 | 1513 | 1816 | 79 | 20 | 2026-12-03T09:23:50.551993+00:00 |
| 2018-01-11_FI_JO_F | 2018-01-11 | 2018 | FI | JO | 2 | 1 | F | AE | 1 | 7 | 1594 | 1481 | 1601 | 1474 | 63 | 87 | 2026-12-03T09:23:50.551993+00:00 |

#### 表 `elo_national_teams`（table，331 行）

```sql
CREATE TABLE elo_national_teams (
            team_code TEXT PRIMARY KEY,
            team_name TEXT NOT NULL,
            aliases TEXT,
            current_elo INTEGER,
            current_rank INTEGER,
            fetched_at TEXT NOT NULL
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `team_code` | TEXT | 0.3% | 330 | Top值: `DN` (0.3%), `AF` (0.3%), `AL` (0.3%), `DZ` (0.3%), `AD` (0.3%) |
| `team_name` | TEXT | 0.0% | 331 | Top值: `Aden` (0.3%), `Afghanistan` (0.3%), `Albania` (0.3%), `Algeria` (0.3%), `Andorra` (0.3%) |
| `aliases` | TEXT | 71.6% | 94 | Top值: `Antigua & Barbuda\|Antigua/B…` (1.1%), `in Bahamas` (1.1%), `Belg Congo` (1.1%), `Bohemia & Moravia\|Bohemia/M…` (1.1%), `Bosnia & Herzegovina\|Bosnia…` (1.1%) |
| `current_elo` | INTEGER | 26.3% | 225 | min=369, p25=1,013, med=1,338, mean=1,303.9631, p75=1,636.75, max=2,258 |
| `current_rank` | INTEGER | 26.3% | 225 | min=1, p25=61.75, med=121, mean=122.418, p75=183.25, max=244 |
| `fetched_at` | TEXT | 0.0% | 1 | Top值: `2026-12-04T08:51:20.755627+…` (100.0%) |

**前 5 行样例**

| team_code | team_name | aliases | current_elo | current_rank | fetched_at |
| --- | --- | --- | --- | --- | --- |
| DN | Aden |  |  |  | 2026-12-04T08:51:20.755627+00:00 |
| AF | Afghanistan |  | 961 | 192 | 2026-12-04T08:51:20.755627+00:00 |
| AL | Albania |  | 1650 | 55 | 2026-12-04T08:51:20.755627+00:00 |
| DZ | Algeria |  | 1688 | 45 | 2026-12-04T08:51:20.755627+00:00 |
| AD | Andorra |  | 1067 | 177 | 2026-12-04T08:51:20.755627+00:00 |

#### 表 `fd_matches`（table，19,303 行）

```sql
CREATE TABLE fd_matches (
        match_id TEXT PRIMARY KEY,
        season TEXT NOT NULL,
        league TEXT NOT NULL,
        div_code TEXT NOT NULL,
        match_date TEXT NOT NULL,
        kickoff_utc TEXT,
        home_team TEXT NOT NULL,
        away_team TEXT NOT NULL,
        referee TEXT,
        fthg INTEGER, ftag INTEGER, hthg INTEGER, htag INTEGER,
        hs INTEGER, as_ INTEGER, hst INTEGER, ast INTEGER,
        hf INTEGER, af INTEGER, hc INTEGER, ac INTEGER,
        hy INTEGER, ay INTEGER, hr INTEGER, ar INTEGER,
        b365h REAL, b365d REAL, b365a REAL,
        b365ch REAL, b365cd REAL, b365ca REAL,
        psh REAL, psd REAL, psa REAL,
        psch REAL, pscd REAL, psca REAL,
        ahh REAL, b365ahh REAL, b365aha REAL,
        ahch REAL, b365cahh REAL, b365caha REAL,
        pcahh REAL, pcaha REAL,
        b365_o25 REAL, b365_u25 REAL, b365c_o25 REAL, b365c_u25 REAL,
        p_o25 REAL, p_u25 REAL, pc_o25 REAL, pc_u25 REAL,
        raw_json TEXT NOT NULL,
        fetched_at TEXT NOT NULL
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | TEXT | 0.0% | 19,303 | Top值: `FD-2526-E0:2025-08-15:Liver…` (0.0%), `FD-2526-E0:2025-08-16:Aston…` (0.0%), `FD-2526-E0:2025-08-16:Brigh…` (0.0%), `FD-2526-E0:2025-08-16:Sunde…` (0.0%), `FD-2526-E0:2025-08-16:Totte…` (0.0%) |
| `season` | TEXT | 0.0% | 5 | Top值: `2022-23` (23.4%), `2023-24` (23.0%), `2024-25` (22.6%), `2025-26` (22.6%), `2026-27` (8.3%) |
| `league` | TEXT | 0.0% | 12 | Top值: `英冠` (12.6%), `西乙` (10.5%), `西甲` (8.6%), `意乙` (8.6%), `意甲` (8.5%) |
| `div_code` | TEXT | 0.0% | 12 | Top值: `E1` (12.6%), `SP2` (10.5%), `SP1` (8.6%), `I2` (8.6%), `I1` (8.5%) |
| `match_date` | TEXT | 0.0% | 1,061 | 范围: 2022-07-15 ~ 2026-12-02 |
| `kickoff_utc` | TEXT | 0.0% | 8,260 | 范围: 2022-07-15T18:30:00+00:00 ~ 2026-12-02T20:30:00+00:00 |
| `home_team` | TEXT | 0.0% | 303 | Top值: `Middlesbrough` (0.5%), `Norwich` (0.5%), `QPR` (0.5%), `Stoke` (0.5%), `West Brom` (0.5%) |
| `away_team` | TEXT | 0.0% | 303 | Top值: `Watford` (0.5%), `Swansea` (0.5%), `Millwall` (0.5%), `Preston` (0.5%), `Blackburn` (0.5%) |
| `referee` | TEXT | 78.9% | 72 | Top值: `D Webb` (3.0%), `M Donohue` (3.0%), `A Taylor` (2.9%), `M Oliver` (2.9%), `J Smith` (2.9%) |
| `fthg` | INTEGER | 0.0% | 10 | min=0, p25=1, med=1, mean=1.5059, p75=2, max=9 |
| `ftag` | INTEGER | 0.0% | 10 | min=0, p25=0, med=1, mean=1.2132, p75=2, max=9 |
| `hthg` | INTEGER | 0.0% | 7 | min=0, p25=0, med=0, mean=0.6743, p75=1, max=6 |
| `htag` | INTEGER | 0.0% | 6 | min=0, p25=0, med=0, mean=0.5353, p75=1, max=5 |
| `hs` | INTEGER | 0.0% | 43 | min=0, p25=10, med=13, mean=13.8827, p75=17, max=43 |
| `as_` | INTEGER | 0.0% | 38 | min=0, p25=8, med=11, mean=11.3804, p75=14, max=39 |
| `hst` | INTEGER | 0.0% | 21 | min=0, p25=3, med=4, mean=4.7508, p75=6, max=20 |
| `ast` | INTEGER | 0.0% | 16 | min=0, p25=2, med=4, mean=3.8908, p75=5, max=15 |
| `hf` | INTEGER | 0.0% | 31 | min=0, p25=9, med=12, mean=12.0787, p75=15, max=31 |
| `af` | INTEGER | 0.0% | 32 | min=0, p25=10, med=12, mean=12.3759, p75=15, max=31 |
| `hc` | INTEGER | 0.0% | 24 | min=0, p25=3, med=5, mean=5.3839, p75=7, max=26 |
| `ac` | INTEGER | 0.0% | 20 | min=0, p25=2, med=4, mean=4.3834, p75=6, max=19 |
| `hy` | INTEGER | 0.0% | 10 | min=0, p25=1, med=2, mean=1.9573, p75=3, max=9 |
| `ay` | INTEGER | 0.0% | 10 | min=0, p25=1, med=2, mean=2.2273, p75=3, max=9 |
| `hr` | INTEGER | 0.0% | 4 | min=0, p25=0, med=0, mean=0.0918, p75=0, max=3 |
| `ar` | INTEGER | 0.0% | 4 | min=0, p25=0, med=0, mean=0.1076, p75=0, max=3 |
| `b365h` | REAL | 0.1% | 149 | min=1.04, p25=1.75, med=2.2, mean=2.5831, p75=2.85, max=23 |
| `b365d` | REAL | 0.1% | 59 | min=1.91, p25=3.25, med=3.5, mean=3.8152, p75=3.9, max=19 |
| `b365a` | REAL | 0.1% | 141 | min=1.1, p25=2.45, med=3.25, mean=3.9947, p75=4.5, max=29 |
| `b365ch` | REAL | 0.0% | 152 | min=1.03, p25=1.75, med=2.2, mean=2.6002, p75=2.88, max=21 |
| `b365cd` | REAL | 0.0% | 57 | min=2.45, p25=3.25, med=3.5, mean=3.8218, p75=4, max=21 |
| `b365ca` | REAL | 0.0% | 141 | min=1.1, p25=2.45, med=3.3, mean=4.0137, p75=4.5, max=34 |
| `psh` | REAL | 21.0% | 854 | min=1.05, p25=1.81, med=2.28, mean=2.6626, p75=2.93, max=23.39 |
| `psd` | REAL | 21.0% | 728 | min=1.97, p25=3.29, med=3.58, mean=3.9166, p75=4.02, max=18.13 |
| `psa` | REAL | 21.0% | 1,365 | min=1.09, p25=2.56, med=3.39, mean=4.186, p75=4.67, max=41.8 |
| `psch` | REAL | 20.9% | 884 | min=1.04, p25=1.81, med=2.28, mean=2.7157, p75=3, max=26.6 |
| `pscd` | REAL | 20.9% | 714 | min=2.45, p25=3.26, med=3.55, mean=3.9085, p75=4.01, max=25.88 |
| `psca` | REAL | 20.9% | 1,362 | min=1.09, p25=2.57, med=3.48, mean=4.3319, p75=4.83, max=51 |
| `ahh` | REAL | 0.0% | 27 | min=-3.5, p25=-0.75, med=-0.25, mean=-0.2842, p75=0, max=2.75 |
| `b365ahh` | REAL | 0.1% | 54 | min=1.35, p25=1.86, med=1.93, mean=1.9354, p75=2.01, max=4.5 |
| `b365aha` | REAL | 0.1% | 57 | min=1.19, p25=1.85, med=1.93, mean=1.9308, p75=2, max=3.1 |
| `ahch` | REAL | 0.0% | 28 | min=-3.75, p25=-0.75, med=-0.25, mean=-0.2822, p75=0, max=2.75 |
| `b365cahh` | REAL | 0.0% | 61 | min=1.5, p25=1.85, med=1.93, mean=1.9306, p75=2.01, max=2.5 |
| `b365caha` | REAL | 0.0% | 62 | min=1.58, p25=1.86, med=1.94, mean=1.9374, p75=2.02, max=2.8 |
| `pcahh` | REAL | 20.9% | 86 | min=1.45, p25=1.88, med=1.95, mean=1.9561, p75=2.03, max=2.8 |
| `pcaha` | REAL | 20.9% | 88 | min=1.58, p25=1.88, med=1.95, mean=1.96, p75=2.04, max=2.8 |
| `b365_o25` | REAL | 0.1% | 107 | min=1.1, p25=1.67, med=1.93, mean=1.9335, p75=2.15, max=4.2 |
| `b365_u25` | REAL | 0.1% | 102 | min=1.22, p25=1.67, med=1.92, mean=2.004, p75=2.2, max=7 |
| `b365c_o25` | REAL | 0.0% | 108 | min=1.08, p25=1.67, med=1.94, mean=1.9508, p75=2.2, max=4.33 |
| `b365c_u25` | REAL | 0.0% | 104 | min=1.2, p25=1.67, med=1.92, mean=2.0126, p75=2.2, max=8 |
| `p_o25` | REAL | 21.4% | 234 | min=0, p25=1.71, med=1.98, mean=1.9942, p75=2.23, max=3.83 |
| `p_u25` | REAL | 21.4% | 279 | min=0, p25=1.69, med=1.9, mean=2.0029, p75=2.21, max=6.04 |
| `pc_o25` | REAL | 21.2% | 267 | min=0, p25=1.71, med=1.99, mean=2.0224, p75=2.27, max=4.3 |
| `pc_u25` | REAL | 21.2% | 310 | min=0, p25=1.68, med=1.91, mean=2.013, p75=2.23, max=7.38 |
| `raw_json` | TEXT | 0.0% | 19,303 | Top值: `{"Div": "E0", "Date": "15/0…` (0.0%), `{"Div": "E0", "Date": "16/0…` (0.0%), `{"Div": "E0", "Date": "16/0…` (0.0%), `{"Div": "E0", "Date": "16/0…` (0.0%), `{"Div": "E0", "Date": "16/0…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 4 | Top值: `2026-11-26T06:14:12.027076+…` (64.3%), `2026-11-24T08:32:51.514777+…` (21.0%), `2026-12-04T08:51:02.183841+…` (8.3%), `2026-12-03T09:23:36.539115+…` (6.3%) |

**前 5 行样例**

| match_id | season | league | div_code | match_date | kickoff_utc | home_team | away_team | referee | fthg | ftag | hthg | htag | hs | as_ | hst | ast | hf | af | hc | ac | hy | ay | hr | ar | b365h | b365d | b365a | b365ch | b365cd | b365ca | psh | psd | psa | psch | pscd | psca | ahh | b365ahh | b365aha | ahch | b365cahh | b365caha | pcahh | pcaha | b365_o25 | b365_u25 | b365c_o25 | b365c_u25 | p_o25 | p_u25 | pc_o25 | pc_u25 | raw_json | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FD-2526-E0:2025-08-15:Liverpool:Bournemouth | 2025-26 | 英超 | E0 | 2025-08-15 | 2025-08-15T19:00:00+00:00 | Liverpool | Bournemouth | A Taylor | 4 | 2 | 1 | 0 | 19 | 10 | 10 | 3 | 7 | 10 | 6 | 7 | 1 | 2 | 0 | 0 | 1.3 | 6.0 | 8.5 | 1.29 | 6.25 | 9.0 | 1.28 | 6.56 | 9.07 | 1.29 | 6.55 | 9.75 | -1.5 | 1.83 | 2.03 | -1.75 | 2.03 | 1.78 | 2.07 | 1.85 | 1.36 | 3.2 | 1.36 | 3.2 | 1.37 | 3.26 | 1.41 | 2.95 | {"Div": "E0", "Date": "15/08/2025", "Time": "20:00", "HomeTeam": "Liverpool", "… | 2026-11-24T08:32:51.514777+00:00 |
| FD-2526-E0:2025-08-16:Aston Villa:Newcastle | 2025-26 | 英超 | E0 | 2025-08-16 | 2025-08-16T11:30:00+00:00 | Aston Villa | Newcastle | C Pawson | 0 | 0 | 0 | 0 | 3 | 16 | 3 | 3 | 13 | 11 | 3 | 6 | 1 | 1 | 1 | 0 | 2.25 | 3.5 | 2.9 | 2.45 | 3.4 | 2.8 | 2.24 | 3.72 | 3.13 | 2.32 | 3.63 | 3.07 | -0.25 | 2.0 | 1.85 | -0.25 | 2.05 | 1.8 | 2.02 | 1.89 | 1.62 | 2.3 | 1.83 | 2.03 | 1.65 | 2.33 | 1.66 | 2.31 | {"Div": "E0", "Date": "16/08/2025", "Time": "12:30", "HomeTeam": "Aston Villa",… | 2026-11-24T08:32:51.514777+00:00 |
| FD-2526-E0:2025-08-16:Brighton:Fulham | 2025-26 | 英超 | E0 | 2025-08-16 | 2025-08-16T14:00:00+00:00 | Brighton | Fulham | S Barrott | 1 | 1 | 0 | 0 | 10 | 7 | 4 | 2 | 16 | 15 | 4 | 3 | 3 | 3 | 0 | 0 | 1.91 | 3.6 | 4.0 | 1.8 | 3.7 | 4.33 | 1.94 | 3.73 | 3.98 | 1.92 | 3.66 | 4.27 | -0.5 | 1.93 | 1.93 | -0.5 | 1.83 | 2.03 | 1.93 | 2.0 | 1.73 | 2.1 | 1.88 | 1.98 | 1.76 | 2.15 | 1.91 | 2.0 | {"Div": "E0", "Date": "16/08/2025", "Time": "15:00", "HomeTeam": "Brighton", "A… | 2026-11-24T08:32:51.514777+00:00 |
| FD-2526-E0:2025-08-16:Sunderland:West Ham | 2025-26 | 英超 | E0 | 2025-08-16 | 2025-08-16T14:00:00+00:00 | Sunderland | West Ham | R Jones | 3 | 0 | 0 | 0 | 10 | 12 | 5 | 4 | 8 | 10 | 5 | 7 | 0 | 1 | 0 | 0 | 3.25 | 3.4 | 2.25 | 3.4 | 3.2 | 2.25 | 3.27 | 3.43 | 2.29 | 3.55 | 3.24 | 2.29 | 0.25 | 1.9 | 1.95 | 0.25 | 1.95 | 1.9 | 1.97 | 1.95 | 1.93 | 1.93 | 2.1 | 1.73 | 1.98 | 1.91 | 2.24 | 1.7 | {"Div": "E0", "Date": "16/08/2025", "Time": "15:00", "HomeTeam": "Sunderland", … | 2026-11-24T08:32:51.514777+00:00 |
| FD-2526-E0:2025-08-16:Tottenham:Burnley | 2025-26 | 英超 | E0 | 2025-08-16 | 2025-08-16T14:00:00+00:00 | Tottenham | Burnley | M Oliver | 3 | 0 | 1 | 0 | 16 | 14 | 6 | 4 | 14 | 8 | 6 | 5 | 0 | 0 | 0 | 0 | 1.38 | 4.75 | 8.5 | 1.55 | 3.9 | 6.25 | 1.4 | 4.71 | 8.79 | 1.56 | 4.2 | 6.7 | -1.25 | 1.88 | 1.98 | -1.0 | 1.98 | 1.88 | 1.99 | 1.93 | 1.73 | 2.1 | 1.93 | 1.93 | 1.74 | 2.17 | 1.91 | 2.0 | {"Div": "E0", "Date": "16/08/2025", "Time": "15:00", "HomeTeam": "Tottenham", "… | 2026-11-24T08:32:51.514777+00:00 |

#### 表 `fixture_events`（table，26,710 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE fixture_events (
            fixture_id INTEGER PRIMARY KEY,
            events_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 20,000 | min=111,088, p25=7.998e+08, med=1.619e+09, mean=1.609e+09, p75=2.414e+09, max=3.217e+09 |
| `events_json` | TEXT | 0.0% | 19,993 | Top值: `[]` (0.0%), `[{"type": "period_score", "…` (0.0%), `[{"type": "period_score", "…` (0.0%), `[{"type": "yellow_card", "m…` (0.0%), `[{"type": "goal", "minute":…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 19,991 | Top值: `2026-12-04T16:50:04.952411+…` (0.0%), `2026-12-07T08:07:13.635491+…` (0.0%), `2026-11-27T16:39:57.642560+…` (0.0%), `2026-12-04T01:18:43.915088+…` (0.0%), `2026-11-27T16:05:16.735717+…` (0.0%) |

**前 5 行样例**

| fixture_id | events_json | fetched_at |
| --- | --- | --- |
| 111088 | [{"type": "yellow_card", "minute": 24, "team": "away", "count": 1}, {"type": "y… | 2026-11-27T16:47:03.809851+00:00 |
| 206527 | [{"type": "goal", "minute": 31, "team": "away", "count": 1}, {"type": "corner",… | 2026-12-03T23:55:54.050407+00:00 |
| 269907 | [{"type": "corner", "minute": 29, "team": "home", "count": 1}, {"type": "corner… | 2026-12-04T02:24:50.416135+00:00 |
| 277168 | [{"type": "corner", "minute": 1, "team": "away", "count": 1}, {"type": "corner"… | 2026-11-27T03:59:15.014328+00:00 |
| 781596 | [{"type": "corner", "minute": 8, "team": "away", "count": 1}, {"type": "goal", … | 2026-12-04T00:02:25.540951+00:00 |

#### 表 `fixture_extra`（table，2 行）

```sql
CREATE TABLE fixture_extra (
      fixture_id INTEGER, kind TEXT, raw_json TEXT NOT NULL, fetched_at TEXT,
      PRIMARY KEY(fixture_id, kind)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 1 | min=3.406e+09, p25=3.406e+09, med=3.406e+09, mean=3.406e+09, p75=3.406e+09, max=3.406e+09 |
| `kind` | TEXT | 0.0% | 2 | Top值: `statistics` (50.0%), `events` (50.0%) |
| `raw_json` | TEXT | 0.0% | 2 | Top值: `{"success": 1, "data": {"fi…` (50.0%), `{"success": 1, "data": {"fi…` (50.0%) |
| `fetched_at` | TEXT | 0.0% | 2 | Top值: `2026-11-20T08:20:05.654116+…` (50.0%), `2026-11-20T08:20:06.658144+…` (50.0%) |

**前 2 行样例**

| fixture_id | kind | raw_json | fetched_at |
| --- | --- | --- | --- |
| 3405776829 | statistics | {"success": 1, "data": {"fixture_id": 3405776829, "statistics": {"attacks": {"h… | 2026-11-20T08:20:05.654116+00:00 |
| 3405776829 | events | {"success": 1, "data": {"fixture_id": 3405776829, "events": [{"type": "corner",… | 2026-11-20T08:20:06.658144+00:00 |

#### 表 `fixture_odds`（table，26,714 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE fixture_odds (
      fixture_id INTEGER PRIMARY KEY, bet365_json TEXT NOT NULL,
      raw_json TEXT NOT NULL, fetched_at TEXT,
      FOREIGN KEY(fixture_id) REFERENCES fixtures(fixture_id)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 20,000 | min=111,088, p25=7.99e+08, med=1.619e+09, mean=1.609e+09, p75=2.414e+09, max=3.216e+09 |
| `bet365_json` | TEXT | 0.0% | 20,000 | Top值: `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%) |
| `raw_json` | TEXT | 0.0% | 20,000 | Top值: `{"success": 1, "data": {"fi…` (0.0%), `{"success": 1, "data": {"fi…` (0.0%), `{"success": 1, "data": {"fi…` (0.0%), `{"success": 1, "data": {"fi…` (0.0%), `{"success": 1, "data": {"fi…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 20,000 | Top值: `2026-11-27T10:35:40.938276+…` (0.0%), `2026-11-27T19:04:10.172839+…` (0.0%), `2026-11-27T20:35:48.967671+…` (0.0%), `2026-11-27T07:04:49.549994+…` (0.0%), `2026-11-27T19:10:31.215366+…` (0.0%) |

**前 5 行样例**

| fixture_id | bet365_json | raw_json | fetched_at |
| --- | --- | --- | --- |
| 111088 | {"1x2": {"opening": {"home": 1.7, "draw": 3.4, "away": 5.25, "opened_at": "2024… | {"success": 1, "data": {"fixture_id": 111088, "bookmakers": [{"name": "Bet 365"… | 2026-11-27T10:35:40.938276+00:00 |
| 206527 | {"1x2": {"opening": {"home": 4.5, "draw": 3.6, "away": 1.667, "opened_at": "202… | {"success": 1, "data": {"fixture_id": 206527, "bookmakers": [{"name": "Bet 365"… | 2026-11-27T19:04:10.172839+00:00 |
| 269907 | {"1x2": {"opening": {"home": 7.5, "draw": 4.333, "away": 1.444, "opened_at": "2… | {"success": 1, "data": {"fixture_id": 269907, "bookmakers": [{"name": "Bet 365"… | 2026-11-27T20:35:48.967671+00:00 |
| 277168 | {"1x2": {"opening": {"home": 3.5, "draw": 3.3, "away": 1.96, "opened_at": "2025… | {"success": 1, "data": {"fixture_id": 277168, "bookmakers": [{"name": "Bet 365"… | 2026-11-27T07:04:49.549994+00:00 |
| 781596 | {"1x2": {"opening": {"home": 29, "draw": 13, "away": 1.04, "opened_at": "2025-1… | {"success": 1, "data": {"fixture_id": 781596, "bookmakers": [{"name": "Bet 365"… | 2026-11-27T19:10:31.215366+00:00 |

#### 表 `fixture_odds_history`（table，229,722 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE fixture_odds_history (
            fixture_id INTEGER NOT NULL,
            market TEXT NOT NULL,
            bookmaker TEXT NOT NULL DEFAULT 'bet365',
            ticks_json TEXT NOT NULL,
            tick_count INTEGER NOT NULL,
            min_recorded_at TEXT,
            max_recorded_at TEXT,
            is_complete INTEGER NOT NULL DEFAULT 1,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (fixture_id, market, bookmaker)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 2,000 | min=2.842e+06, p25=1.084e+09, med=2.179e+09, mean=2.158e+09, p75=3.228e+09, max=4.291e+09 |
| `market` | TEXT | 0.0% | 10 | Top值: `1x2` (10.0%), `goalline_half` (10.0%), `goalline` (10.0%), `asian` (10.0%), `asian_half` (10.0%) |
| `bookmaker` | TEXT | 0.0% | 1 | Top值: `bet365` (100.0%) |
| `ticks_json` | TEXT | 0.0% | 18,650 | Top值: `[]` (5.7%), `[{"minute":null,"line":4.5,…` (0.0%), `[{"minute":null,"line":9.5,…` (0.0%), `[{"minute":null,"line":9.5,…` (0.0%), `[{"minute":null,"line":4,"o…` (0.0%) |
| `tick_count` | INTEGER | 0.0% | 74 | min=0, p25=2, med=6, mean=8.6282, p75=14, max=119 |
| `min_recorded_at` | TEXT | 5.7% | 5,896 | Top值: `2026-02-19T02:59:04+00:00` (0.7%), `2026-03-11T04:36:51+00:00` (0.6%), `2026-03-10T16:50:11+00:00` (0.5%), `2026-03-03T18:47:52+00:00` (0.5%), `2026-01-13T17:16:17+00:00` (0.4%) |
| `max_recorded_at` | TEXT | 5.7% | 8,120 | Top值: `2026-03-11T04:36:51+00:00` (0.3%), `2026-02-24T23:47:15+00:00` (0.2%), `2026-02-19T02:59:04+00:00` (0.2%), `2026-03-03T18:47:52+00:00` (0.2%), `2025-11-26T13:47:02+00:00` (0.2%) |
| `is_complete` | INTEGER | 0.0% | 1 | min=1, p25=1, med=1, mean=1, p75=1, max=1 |
| `fetched_at` | TEXT | 0.0% | 20,000 | Top值: `2026-12-02T07:39:58.220759+…` (0.0%), `2026-12-02T07:40:02.837791+…` (0.0%), `2026-12-02T07:40:05.240458+…` (0.0%), `2026-12-02T07:40:05.514318+…` (0.0%), `2026-12-02T07:40:07.100111+…` (0.0%) |

**前 5 行样例**

| fixture_id | market | bookmaker | ticks_json | tick_count | min_recorded_at | max_recorded_at | is_complete | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 551477808 | 1x2 | bet365 | [{"minute":null,"home":1.8,"draw":3.8,"away":3.9,"score":{"home":null,"away":nu… | 13 | 2026-11-08T23:48:00+00:00 | 2026-11-29T19:24:07+00:00 | 1 | 2026-12-02T07:39:58.220759+00:00 |
| 551477808 | goalline_half | bet365 | [{"minute":null,"line":1.25,"over":1.9,"under":1.9,"score":{"home":null,"away":… | 12 | 2026-11-08T23:58:58+00:00 | 2026-11-29T19:24:07+00:00 | 1 | 2026-12-02T07:40:02.837791+00:00 |
| 551477808 | goalline | bet365 | [{"minute":null,"line":3,"over":1.875,"under":1.975,"score":{"home":null,"away"… | 14 | 2026-11-08T23:58:58+00:00 | 2026-11-29T19:50:23+00:00 | 1 | 2026-12-02T07:40:05.240458+00:00 |
| 551477808 | asian | bet365 | [{"minute":null,"line":-0.5,"home":1.825,"away":2.025,"score":{"home":null,"awa… | 12 | 2026-11-08T23:58:58+00:00 | 2026-11-29T20:01:34+00:00 | 1 | 2026-12-02T07:40:05.514318+00:00 |
| 551477808 | asian_half | bet365 | [{"minute":null,"line":-0.25,"home":1.925,"away":1.875,"score":{"home":null,"aw… | 10 | 2026-11-08T23:58:58+00:00 | 2026-11-29T20:01:34+00:00 | 1 | 2026-12-02T07:40:07.100111+00:00 |

#### 表 `fixture_odds_multi`（table，213,682 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE fixture_odds_multi (
            fixture_id INTEGER NOT NULL,
            bookmaker TEXT NOT NULL,
            bookmaker_name TEXT,
            odds_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (fixture_id, bookmaker)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 2,500 | min=277,168, p25=1.116e+09, med=2.143e+09, mean=2.16e+09, p75=3.213e+09, max=4.295e+09 |
| `bookmaker` | TEXT | 0.0% | 8 | Top值: `bet365` (12.5%), `pinnacle` (12.5%), `crown` (12.5%), `macauslot` (12.5%), `williamhill` (12.5%) |
| `bookmaker_name` | TEXT | 0.0% | 8 | Top值: `Bet 365` (12.5%), `Pinnacle` (12.5%), `Crown` (12.5%), `Macauslot` (12.5%), `William Hill` (12.5%) |
| `odds_json` | TEXT | 0.0% | 17,187 | Top值: `{}` (14.0%), `{"goal_line": {"opening": {…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 2,500 | Top值: `2026-11-27T05:38:09.926373+…` (0.0%), `2026-11-27T05:38:12.315074+…` (0.0%), `2026-11-27T05:38:14.556997+…` (0.0%), `2026-11-27T05:38:16.764112+…` (0.0%), `2026-11-27T05:38:19.012159+…` (0.0%) |

**前 5 行样例**

| fixture_id | bookmaker | bookmaker_name | odds_json | fetched_at |
| --- | --- | --- | --- | --- |
| 386675038 | bet365 | Bet 365 | {"1x2": {"opening": {"home": 2.25, "draw": 3.25, "away": 3, "opened_at": "2026-… | 2026-11-27T05:38:09.926373+00:00 |
| 386675038 | pinnacle | Pinnacle | {"1x2": {"opening": {"home": 2.37, "draw": 3.3, "away": 3.01}, "closing": {"hom… | 2026-11-27T05:38:09.926373+00:00 |
| 386675038 | crown | Crown | {"1x2": {"opening": {"home": 2.31, "draw": 3.35, "away": 2.86}, "closing": {"ho… | 2026-11-27T05:38:09.926373+00:00 |
| 386675038 | macauslot | Macauslot | {"1x2": {"opening": {"home": 2.18, "draw": 3.41, "away": 2.68}, "closing": {"ho… | 2026-11-27T05:38:09.926373+00:00 |
| 386675038 | williamhill | William Hill | {"1x2": {"opening": {"home": 2.4, "draw": 3.1, "away": 2.9}, "closing": {"home"… | 2026-11-27T05:38:09.926373+00:00 |

#### 表 `fixtures`（table，26,714 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE fixtures (
      fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
      season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
      away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
      home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
      home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 20,000 | min=111,088, p25=7.99e+08, med=1.619e+09, mean=1.609e+09, p75=2.414e+09, max=3.216e+09 |
| `league_id` | INTEGER | 0.0% | 43 | min=3.837e+07, p25=1.162e+09, med=2.409e+09, mean=2.363e+09, p75=3.614e+09, max=4.27e+09 |
| `kickoff_utc` | TEXT | 0.0% | 9,137 | 范围: 2022-07-15T18:30:00+00:00 ~ 2026-12-07T20:00:00+00:00 |
| `season` | TEXT | 0.0% | 5 | Top值: `23/24` (23.4%), `24/25` (23.3%), `25/26` (22.4%), `22/23` (21.6%), `26/27` (9.4%) |
| `status` | TEXT | 0.0% | 2 | Top值: `finished` (100.0%), `canceled` (0.0%) |
| `home_id` | INTEGER | 0.0% | 1,163 | min=68,242, p25=1.207e+09, med=2.279e+09, mean=2.222e+09, p75=3.224e+09, max=4.294e+09 |
| `home_team` | TEXT | 0.0% | 1,165 | Top值: `Inter Milan` (0.5%), `Man City` (0.5%), `Barcelona` (0.5%), `Bristol City` (0.5%), `Arsenal` (0.5%) |
| `away_id` | INTEGER | 0.0% | 959 | min=68,242, p25=1.201e+09, med=2.25e+09, mean=2.21e+09, p75=3.224e+09, max=4.294e+09 |
| `away_team` | TEXT | 0.0% | 961 | Top值: `Atletico Madrid` (0.5%), `Barcelona` (0.5%), `Chelsea` (0.5%), `Roma` (0.5%), `Man City` (0.5%) |
| `home_corners` | INTEGER | 0.0% | 22 | min=0, p25=3, med=5, mean=5.2685, p75=7, max=21 |
| `away_corners` | INTEGER | 0.0% | 21 | min=0, p25=2, med=4, mean=4.3445, p75=6, max=20 |
| `home_yellows` | INTEGER | 0.0% | 10 | min=0, p25=1, med=2, mean=1.836, p75=3, max=9 |
| `away_yellows` | INTEGER | 0.0% | 10 | min=0, p25=1, med=2, mean=2.0954, p75=3, max=9 |
| `home_reds` | INTEGER | 0.0% | 4 | min=0, p25=0, med=0, mean=0.0826, p75=0, max=3 |
| `away_reds` | INTEGER | 0.0% | 4 | min=0, p25=0, med=0, mean=0.0975, p75=0, max=3 |
| `home_goals` | INTEGER | 0.0% | 14 | min=0, p25=1, med=1, mean=1.5089, p75=2, max=14 |
| `away_goals` | INTEGER | 0.0% | 13 | min=0, p25=0, med=1, mean=1.2541, p75=2, max=12 |
| `raw_json` | TEXT | 0.0% | 20,000 | Top值: `{"id": 111088, "league": {"…` (0.0%), `{"id": 206527, "league": {"…` (0.0%), `{"id": 269907, "league": {"…` (0.0%), `{"id": 277168, "league": {"…` (0.0%), `{"id": 781596, "league": {"…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 3,206 | Top值: `2026-11-27T05:24:31.687545+…` (0.2%), `2026-11-27T05:24:10.228227+…` (0.2%), `2026-11-27T05:24:13.014819+…` (0.2%), `2026-11-27T05:24:15.477632+…` (0.1%), `2026-11-27T05:32:32.616463+…` (0.1%) |

**前 5 行样例**

| fixture_id | league_id | kickoff_utc | season | status | home_id | home_team | away_id | away_team | home_corners | away_corners | home_yellows | away_yellows | home_reds | away_reds | home_goals | away_goals | raw_json | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 111088 | 4212821298 | 2024-02-17T15:15:00+00:00 | 23/24 | finished | 761977800 | Osasuna | 2787380240 | Cadiz | 5 | 4 | 3 | 3 | 0 | 0 | 2 | 0 | {"id": 111088, "league": {"id": 4212821298, "name": "Spain Primera Liga"}, "tea… | 2026-11-27T05:31:30.745841+00:00 |
| 206527 | 4270478511 | 2026-01-10T17:45:00+00:00 | 25/26 | finished | 947789669 | Cambridge Utd | 2054632202 | Birmingham | 2 | 0 | 1 | 0 | 0 | 0 | 2 | 3 | {"id": 206527, "league": {"id": 4270478511, "name": "England FA Cup"}, "teams":… | 2026-11-27T18:39:29.907462+00:00 |
| 269907 | 2629778952 | 2022-10-27T19:00:00+00:00 | 22/23 | finished | 488390575 | Omonia Nicosia | 513478939 | Real Sociedad | 1 | 2 | 3 | 2 | 0 | 0 | 0 | 2 | {"id": 269907, "league": {"id": 2629778952, "name": "UEFA Europa League"}, "tea… | 2026-11-27T18:41:18.795754+00:00 |
| 277168 | 1161691669 | 2025-11-25T19:45:00+00:00 | 25/26 | finished | 2133281510 | Hull | 2014429473 | Ipswich | 3 | 6 | 2 | 2 | 0 | 0 | 0 | 2 | {"id": 277168, "league": {"id": 1161691669, "name": "England Championship"}, "t… | 2026-11-27T05:26:37.225084+00:00 |
| 781596 | 2003453852 | 2025-11-29T12:30:00+00:00 | 25/26 | finished | 765565462 | Montceau | 532231051 | Montpellier | 1 | 10 | 0 | 1 | 0 | 0 | 0 | 2 | {"id": 781596, "league": {"id": 2003453852, "name": "France Cup"}, "teams": {"h… | 2026-11-27T18:39:47.179609+00:00 |

#### 表 `lineup_snapshots`（table，2,166 行）

```sql
CREATE TABLE lineup_snapshots (
            id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL, season TEXT NOT NULL,
            fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL, collected_at TEXT NOT NULL,
            payload TEXT NOT NULL)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `id` | INTEGER | 0.0% | 2,166 | min=1, p25=542.25, med=1,083.5, mean=1,083.5, p75=1,624.75, max=2,166 |
| `source` | TEXT | 0.0% | 1 | Top值: `PitchAPI` (100.0%) |
| `league` | TEXT | 0.0% | 12 | Top值: `意乙` (14.0%), `西乙` (11.6%), `西甲` (9.4%), `意甲` (9.4%), `英超` (8.9%) |
| `season` | TEXT | 0.0% | 1 | Top值: `2026-27` (100.0%) |
| `fixture_id` | TEXT | 0.0% | 277 | Top值: `m_2Q1o5z` (1.5%), `m_10ii0c` (1.5%), `m_2QI0Cp` (1.5%), `m_07hL1E` (1.5%), `m_3Zac6y` (1.5%) |
| `kickoff_utc` | TEXT | 0.0% | 121 | 范围: 2026-11-22T16:15:00+00:00 ~ 2026-12-08T18:30:00+00:00 |
| `collected_at` | TEXT | 0.0% | 2,159 | Top值: `2026-11-24T10:28:41.841559+…` (0.1%), `2026-12-04T08:51:29.374957+…` (0.1%), `2026-12-04T08:51:30.080402+…` (0.1%), `2026-12-04T08:59:22.141317+…` (0.1%), `2026-12-04T10:42:46.807667+…` (0.1%) |
| `payload` | TEXT | 0.0% | 458 | Top值: `{"match_id": "m_07hL1E", "h…` (1.5%), `{"match_id": "m_3Zac6y", "h…` (1.4%), `{"match_id": "m_2Q1o5z", "h…` (1.3%), `{"match_id": "m_10ii0c", "h…` (1.3%), `{"match_id": "m_2QI0Cp", "h…` (1.3%) |

**前 5 行样例**

| id | source | league | season | fixture_id | kickoff_utc | collected_at | payload |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PitchAPI | 英超 | 2026-27 | m_4Pdd0e | 2026-11-22T16:30:00+00:00 | 2026-11-22T16:07:37.114872+00:00 | {"match_id": "m_4Pdd0e", "home_team": {"id": "t_0BrMnM", "name": "Liverpool", "… |
| 2 | PitchAPI | 英超 | 2026-27 | m_2FVfvL | 2026-11-23T20:00:00+00:00 | 2026-11-22T16:07:37.474090+00:00 | {"match_id": "m_2FVfvL", "home_team": {"id": "t_2ihyjC", "name": "Brentford", "… |
| 3 | PitchAPI | 西甲 | 2026-27 | m_25yFU8 | 2026-11-22T17:30:00+00:00 | 2026-11-22T16:07:38.305125+00:00 | {"match_id": "m_25yFU8", "home_team": {"id": "t_0HBI4G", "name": "Osasuna", "im… |
| 4 | PitchAPI | 西甲 | 2026-27 | m_3ZF56r | 2026-11-22T20:00:00+00:00 | 2026-11-22T16:07:38.743871+00:00 | {"match_id": "m_3ZF56r", "home_team": {"id": "t_3i7zAH", "name": "Getafe", "ima… |
| 5 | PitchAPI | 西甲 | 2026-27 | m_3jVoFq | 2026-11-23T20:00:00+00:00 | 2026-11-22T16:07:39.119535+00:00 | {"match_id": "m_3jVoFq", "home_team": {"id": "t_0NnBSa", "name": "Levante", "im… |

#### 表 `match_links`（table，608 行）

```sql
CREATE TABLE match_links (
            match_id TEXT PRIMARY KEY, season TEXT NOT NULL, league TEXT NOT NULL,
            espn_id TEXT NOT NULL, api_id TEXT NOT NULL, duplicate_api_ids TEXT
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | TEXT | 0.0% | 608 | Top值: `ESPN-401882926` (0.2%), `ESPN-401882918` (0.2%), `ESPN-401882920` (0.2%), `ESPN-401882922` (0.2%), `ESPN-401882923` (0.2%) |
| `season` | TEXT | 0.0% | 1 | Top值: `2026-27` (100.0%) |
| `league` | TEXT | 0.0% | 5 | Top值: `西甲` (23.2%), `英超` (21.4%), `意甲` (21.4%), `法甲` (17.8%), `德甲` (16.3%) |
| `espn_id` | TEXT | 0.0% | 608 | min=4.019e+08, p25=4.019e+08, med=4.019e+08, mean=4.019e+08, p75=4.019e+08, max=4.019e+08 |
| `api_id` | TEXT | 0.0% | 608 | min=7.093e+06, p25=1.118e+09, med=2.277e+09, mean=2.175e+09, p75=3.271e+09, max=4.29e+09 |
| `duplicate_api_ids` | TEXT | 99.8% | 1 | min=2.716e+09, p25=2.716e+09, med=2.716e+09, mean=2.716e+09, p75=2.716e+09, max=2.716e+09 |

**前 5 行样例**

| match_id | season | league | espn_id | api_id | duplicate_api_ids |
| --- | --- | --- | --- | --- | --- |
| ESPN-401882926 | 2026-27 | 西甲 | 401882926 | 3064979286 |  |
| ESPN-401882918 | 2026-27 | 西甲 | 401882918 | 3006569256 |  |
| ESPN-401882920 | 2026-27 | 西甲 | 401882920 | 4119372646 |  |
| ESPN-401882922 | 2026-27 | 西甲 | 401882922 | 1771351496 |  |
| ESPN-401882923 | 2026-27 | 西甲 | 401882923 | 3308019339 | 2716010485 |

#### 表 `odds_snapshots`（table，1,268 行）

```sql
CREATE TABLE odds_snapshots (
            id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL,
            season TEXT NOT NULL, fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
            home_team TEXT NOT NULL, away_team TEXT NOT NULL, collected_at TEXT NOT NULL,
            bookmaker TEXT NOT NULL, odds_json TEXT NOT NULL)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `id` | INTEGER | 0.0% | 1,268 | min=1, p25=317.75, med=634.5, mean=634.5, p75=951.25, max=1,268 |
| `source` | TEXT | 0.0% | 1 | Top值: `5Dollar` (100.0%) |
| `league` | TEXT | 0.0% | 12 | Top值: `西乙` (11.0%), `英超` (10.1%), `法甲` (9.9%), `西甲` (9.6%), `荷甲` (9.1%) |
| `season` | TEXT | 0.0% | 1 | Top值: `2026-27` (100.0%) |
| `fixture_id` | TEXT | 0.0% | 236 | min=2.682e+07, p25=1.404e+09, med=2.198e+09, mean=2.196e+09, p75=3.105e+09, max=4.271e+09 |
| `kickoff_utc` | TEXT | 0.0% | 107 | 范围: 2026-11-22T16:30:00+00:00 ~ 2026-12-11T20:15:00+00:00 |
| `home_team` | TEXT | 0.0% | 202 | Top值: `AC Milan` (1.4%), `Marseille` (1.4%), `Burnley` (1.4%), `Darmstadt` (1.4%), `St Pauli` (1.4%) |
| `away_team` | TEXT | 0.0% | 203 | Top值: `Elche` (1.4%), `Parma` (1.4%), `Preston` (1.4%), `Eintracht Braunschweig` (1.4%), `Heidenheim` (1.4%) |
| `collected_at` | TEXT | 0.0% | 1,267 | Top值: `2026-12-04T08:59:24.885521+…` (0.2%), `2026-11-22T16:06:05.185468+…` (0.1%), `2026-11-22T16:06:10.074823+…` (0.1%), `2026-11-22T16:06:13.933381+…` (0.1%), `2026-11-22T16:06:18.052118+…` (0.1%) |
| `bookmaker` | TEXT | 0.0% | 1 | Top值: `Bet365` (100.0%) |
| `odds_json` | TEXT | 0.0% | 554 | Top值: `{"1x2": {"opening": {"home"…` (1.1%), `{"1x2": {"opening": {"home"…` (1.0%), `{"1x2": {"opening": {"home"…` (0.9%), `{"1x2": {"opening": {"home"…` (0.9%), `{"1x2": {"opening": {"home"…` (0.9%) |

**前 5 行样例**

| id | source | league | season | fixture_id | kickoff_utc | home_team | away_team | collected_at | bookmaker | odds_json |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5Dollar | 英超 | 2026-27 | 3610624692 | 2026-11-22T16:30:00+00:00 | Liverpool | Man Utd | 2026-11-22T16:06:05.185468+00:00 | Bet365 | {"1x2": {"opening": {"home": 1.8, "draw": 4, "away": 4, "opened_at": "2026-10-3… |
| 2 | 5Dollar | 西甲 | 2026-27 | 3206476975 | 2026-11-22T17:30:00+00:00 | Osasuna | Malaga | 2026-11-22T16:06:10.074823+00:00 | Bet365 | {"1x2": {"opening": {"home": 1.7, "draw": 3.7, "away": 4.75, "opened_at": "2026… |
| 3 | 5Dollar | 西甲 | 2026-27 | 582801727 | 2026-11-22T20:00:00+00:00 | Getafe | Atletico Madrid | 2026-11-22T16:06:13.933381+00:00 | Bet365 | {"1x2": {"opening": {"home": 4.75, "draw": 3.5, "away": 1.727, "opened_at": "20… |
| 4 | 5Dollar | 意甲 | 2026-27 | 3716624522 | 2026-11-22T17:00:00+00:00 | AC Milan | Frosinone | 2026-11-22T16:06:18.052118+00:00 | Bet365 | {"1x2": {"opening": {"home": 1.4, "draw": 4.75, "away": 6.25, "opened_at": "202… |
| 5 | 5Dollar | 意甲 | 2026-27 | 3506046360 | 2026-11-22T19:45:00+00:00 | Atalanta | Inter Milan | 2026-11-22T16:06:22.079176+00:00 | Bet365 | {"1x2": {"opening": {"home": 4.5, "draw": 4.2, "away": 1.65, "opened_at": "2026… |

#### 表 `pitch_raw`（table，1,824 行）

```sql
CREATE TABLE pitch_raw (
        match_id TEXT NOT NULL, pitch_id TEXT NOT NULL, kind TEXT NOT NULL,
        payload TEXT NOT NULL, fetched_at TEXT NOT NULL, PRIMARY KEY (match_id, kind)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | TEXT | 0.0% | 608 | Top值: `ESPN-401884809` (0.2%), `ESPN-401884811` (0.2%), `ESPN-401884812` (0.2%), `ESPN-401884816` (0.2%), `ESPN-401884814` (0.2%) |
| `pitch_id` | TEXT | 0.0% | 608 | Top值: `m_3OT7Pa` (0.2%), `m_2y7UBZ` (0.2%), `m_31UW5F` (0.2%), `m_2yz0ic` (0.2%), `m_2eLwiz` (0.2%) |
| `kind` | TEXT | 0.0% | 3 | Top值: `stats` (33.3%), `advanced` (33.3%), `fixture` (33.3%) |
| `payload` | TEXT | 0.0% | 1,824 | Top值: `{"home_id": "t_0qsY4J", "ra…` (0.1%), `{"home_id": "t_1VWvPZ", "ra…` (0.1%), `{"home_id": "t_1VWvPZ", "ra…` (0.1%), `{"home_id": "t_3pp390", "ra…` (0.1%), `{"home_id": "t_386iz1", "ra…` (0.1%) |
| `fetched_at` | TEXT | 0.0% | 1,816 | Top值: `2026-11-30T10:54:11.705845+…` (0.1%), `2026-11-30T10:54:13.662488+…` (0.1%), `2026-11-30T10:54:16.489057+…` (0.1%), `2026-11-30T10:54:17.030753+…` (0.1%), `2026-11-30T10:54:17.031752+…` (0.1%) |

**前 5 行样例**

| match_id | pitch_id | kind | payload | fetched_at |
| --- | --- | --- | --- | --- |
| ESPN-401884809 | m_3OT7Pa | stats | {"home_id": "t_0qsY4J", "raw": {"data": {"match_id": "m_3OT7Pa", "home_team": {… | 2026-11-20T13:54:28.615933+00:00 |
| ESPN-401884811 | m_2y7UBZ | advanced | {"home_id": "t_1VWvPZ", "raw": {"data": {"match_id": "m_2y7UBZ", "teams": [{"te… | 2026-11-20T13:54:28.623512+00:00 |
| ESPN-401884811 | m_2y7UBZ | stats | {"home_id": "t_1VWvPZ", "raw": {"data": {"match_id": "m_2y7UBZ", "home_team": {… | 2026-11-20T13:54:28.626574+00:00 |
| ESPN-401884812 | m_31UW5F | stats | {"home_id": "t_3pp390", "raw": {"data": {"match_id": "m_31UW5F", "home_team": {… | 2026-11-20T13:54:30.374316+00:00 |
| ESPN-401884816 | m_2yz0ic | stats | {"home_id": "t_386iz1", "raw": {"data": {"match_id": "m_2yz0ic", "home_team": {… | 2026-11-20T13:54:33.619681+00:00 |

#### 表 `player_links`（table，9,214 行）

```sql
CREATE TABLE player_links (
        tm_player_id TEXT PRIMARY KEY,
        espn_athlete_id TEXT NOT NULL UNIQUE,
        tm_name TEXT NOT NULL,
        espn_name TEXT NOT NULL,
        match_method TEXT NOT NULL,
        confidence TEXT NOT NULL,
        matched_team_id TEXT,
        matched_season TEXT,
        updated_at TEXT NOT NULL
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_player_id` | TEXT | 0.0% | 9,214 | min=2,857, p25=325,278, med=568,697, mean=598,977.1007, p75=877,659, max=1.631e+06 |
| `espn_athlete_id` | TEXT | 0.0% | 9,214 | min=3,141, p25=224,327.75, med=297,370.5, mean=342,856.7448, p75=356,948.25, max=5.335e+06 |
| `tm_name` | TEXT | 0.0% | 9,181 | Top值: `Diego López` (0.0%), `Diego González` (0.0%), `Wesley` (0.0%), `Álvaro García` (0.0%), `Allan` (0.0%) |
| `espn_name` | TEXT | 0.0% | 9,184 | Top值: `Diego López` (0.0%), `Raúl García` (0.0%), `Diego González` (0.0%), `Álvaro García` (0.0%), `Juanpe` (0.0%) |
| `match_method` | TEXT | 0.0% | 5 | Top值: `team_season_exact` (85.4%), `global_exact` (6.5%), `team_season_fuzzy` (6.0%), `team_exact` (1.9%), `team_fuzzy` (0.2%) |
| `confidence` | TEXT | 0.0% | 3 | Top值: `high` (87.3%), `low` (6.5%), `medium` (6.1%) |
| `matched_team_id` | TEXT | 6.5% | 229 | Top值: `PITCH-t_3i7zAH` (1.0%), `PITCH-t_0msSwp` (0.9%), `PITCH-t_4bz4EP` (0.9%), `PITCH-t_0HSzvM` (0.8%), `PITCH-t_1pp2Qa` (0.8%) |
| `matched_season` | TEXT | 6.5% | 6 | Top值: `2025-26` (40.6%), `2026-27` (35.7%), `2024-25` (8.0%), `2022-23` (7.8%), `2023-24` (7.6%) |
| `updated_at` | TEXT | 0.0% | 1 | 范围: 2026-11-28T06:25:06Z ~ 2026-11-28T06:25:06Z |

**前 5 行样例**

| tm_player_id | espn_athlete_id | tm_name | espn_name | match_method | confidence | matched_team_id | matched_season | updated_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000135 | 376208 | Joselu Pérez | Joselu Pérez | team_season_exact | high | PITCH-t_3i7zAH | 2026-27 | 2026-11-28T06:25:06Z |
| 1000136 | 347511 | Gorka Rivera | Gorka Rivera | team_season_exact | high | PITCH-t_3i7zAH | 2024-25 | 2026-11-28T06:25:06Z |
| 1000626 | 394463 | Enric García | Enric García | team_season_exact | high | PITCH-t_1pKstK | 2024-25 | 2026-11-28T06:25:06Z |
| 1000630 | 376418 | Pablo López | Pablo López | team_season_exact | high | PITCH-t_3TftmE | 2025-26 | 2026-11-28T06:25:06Z |
| 1000675 | 371484 | Alejo Sarco | Alejo Sarco | team_season_exact | high | PITCH-t_2lHR8t | 2025-26 | 2026-11-28T06:25:06Z |

#### 表 `predictions`（table，0 行）

```sql
CREATE TABLE predictions (
            id INTEGER PRIMARY KEY, snapshot_id INTEGER NOT NULL, fixture_id TEXT NOT NULL,
            league TEXT NOT NULL, kickoff_utc TEXT NOT NULL, predicted_at TEXT NOT NULL,
            model TEXT NOT NULL, market TEXT NOT NULL, direction TEXT NOT NULL,
            line REAL NOT NULL, odds REAL NOT NULL, probability REAL NOT NULL,
            outcome TEXT, result_value REAL, settled_at TEXT, brier REAL, strategy_id TEXT,
            FOREIGN KEY(snapshot_id) REFERENCES odds_snapshots(id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `id` | INTEGER | 0.0% | 0 | 全为空值 |
| `snapshot_id` | INTEGER | 0.0% | 0 | 全为空值 |
| `fixture_id` | TEXT | 0.0% | 0 | 全为空值 |
| `league` | TEXT | 0.0% | 0 | 全为空值 |
| `kickoff_utc` | TEXT | 0.0% | 0 | 全为空值 |
| `predicted_at` | TEXT | 0.0% | 0 | 全为空值 |
| `model` | TEXT | 0.0% | 0 | 全为空值 |
| `market` | TEXT | 0.0% | 0 | 全为空值 |
| `direction` | TEXT | 0.0% | 0 | 全为空值 |
| `line` | REAL | 0.0% | 0 | 全为空值 |
| `odds` | REAL | 0.0% | 0 | 全为空值 |
| `probability` | REAL | 0.0% | 0 | 全为空值 |
| `outcome` | TEXT | 0.0% | 0 | 全为空值 |
| `result_value` | REAL | 0.0% | 0 | 全为空值 |
| `settled_at` | TEXT | 0.0% | 0 | 全为空值 |
| `brier` | REAL | 0.0% | 0 | 全为空值 |
| `strategy_id` | TEXT | 0.0% | 0 | 全为空值 |

**前 0 行样例**

_（空表）_

#### 表 `source_raw`（table，4,134 行）

```sql
CREATE TABLE source_raw (source TEXT, league TEXT, season TEXT, source_id TEXT, payload TEXT NOT NULL, fetched_at TEXT NOT NULL, PRIMARY KEY(source, source_id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `source` | TEXT | 0.0% | 2 | Top值: `ESPN` (57.1%), `5Dollar` (42.9%) |
| `league` | TEXT | 0.0% | 5 | Top值: `西甲` (22.1%), `意甲` (21.8%), `英超` (21.8%), `德甲` (17.2%), `法甲` (17.1%) |
| `season` | TEXT | 0.0% | 2 | Top值: `25/26` (70.6%), `26/27` (29.4%) |
| `source_id` | TEXT | 0.0% | 4,134 | min=736,784, p25=746,685.25, med=4.019e+08, mean=9.887e+08, p75=1.848e+09, max=4.291e+09 |
| `payload` | TEXT | 0.0% | 4,134 | Top值: `{"success": 1, "data": {"id…` (0.0%), `{"success": 1, "data": {"id…` (0.0%), `{"success": 1, "data": {"id…` (0.0%), `{"success": 1, "data": {"id…` (0.0%), `{"success": 1, "data": {"id…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 4,134 | Top值: `2026-11-20T10:15:24.962369+…` (0.0%), `2026-11-20T10:15:26.774338+…` (0.0%), `2026-11-20T10:15:27.373779+…` (0.0%), `2026-11-20T10:15:28.860437+…` (0.0%), `2026-11-20T10:15:30.461107+…` (0.0%) |

**前 5 行样例**

| source | league | season | source_id | payload | fetched_at |
| --- | --- | --- | --- | --- | --- |
| 5Dollar | 英超 | 26/27 | 4049986423 | {"success": 1, "data": {"id": 4049986423, "league": {"id": 4160026622, "name": … | 2026-11-20T10:15:24.962369+00:00 |
| 5Dollar | 英超 | 26/27 | 1990541564 | {"success": 1, "data": {"id": 1990541564, "league": {"id": 4160026622, "name": … | 2026-11-20T10:15:26.774338+00:00 |
| 5Dollar | 英超 | 26/27 | 330194893 | {"success": 1, "data": {"id": 330194893, "league": {"id": 4160026622, "name": "… | 2026-11-20T10:15:27.373779+00:00 |
| 5Dollar | 英超 | 26/27 | 644735148 | {"success": 1, "data": {"id": 644735148, "league": {"id": 4160026622, "name": "… | 2026-11-20T10:15:28.860437+00:00 |
| 5Dollar | 英超 | 26/27 | 3269753172 | {"success": 1, "data": {"id": 3269753172, "league": {"id": 4160026622, "name": … | 2026-11-20T10:15:30.461107+00:00 |

#### 表 `team_name_cache`（table，149 行）

```sql
CREATE TABLE team_name_cache (
            source TEXT, source_team_id TEXT, name TEXT, league TEXT,
            PRIMARY KEY(source,source_team_id,name))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `source` | TEXT | 0.0% | 2 | Top值: `5Dollar` (76.5%), `Wikidata` (23.5%) |
| `source_team_id` | TEXT | 0.0% | 143 | Top值: `PITCH-t_3vogVq` (1.3%), `PITCH-t_3uKyHi` (1.3%), `PITCH-t_3RXU7k` (1.3%), `PITCH-t_06N2GA` (1.3%), `PITCH-t_3pELAG` (1.3%) |
| `name` | TEXT | 0.0% | 149 | Top值: `巴勒莫足球俱樂部` (0.7%), `阿斯科利足球俱樂部` (0.7%), `維羅納足球俱樂部` (0.7%), `曼托瓦足球俱樂部` (0.7%), `卡坦扎羅1929體育會` (0.7%) |
| `league` | TEXT | 0.0% | 35 | Top值: `英超` (13.4%), `西甲` (13.4%), `意甲` (13.4%), `德甲` (12.1%), `法甲` (12.1%) |

**前 5 行样例**

| source | source_team_id | name | league |
| --- | --- | --- | --- |
| Wikidata | PITCH-t_3ZOp3T | 巴勒莫足球俱樂部 | http://www.wikidata.org/entity/Q2674 |
| Wikidata | PITCH-t_1C8A0F | 阿斯科利足球俱樂部 | http://www.wikidata.org/entity/Q6630 |
| Wikidata | PITCH-t_0YcbNh | 維羅納足球俱樂部 | http://www.wikidata.org/entity/Q8639 |
| Wikidata | PITCH-t_2TF856 | 曼托瓦足球俱樂部 | http://www.wikidata.org/entity/Q430993 |
| Wikidata | PITCH-t_2GekAE | 卡坦扎羅1929體育會 | http://www.wikidata.org/entity/Q501372 |

#### 表 `the_odds_snapshots`（table，73 行）

```sql
CREATE TABLE the_odds_snapshots (
            id INTEGER PRIMARY KEY, season TEXT NOT NULL, league TEXT NOT NULL,
            sport TEXT NOT NULL, event_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
            home_team TEXT NOT NULL, away_team TEXT NOT NULL, collected_at TEXT NOT NULL,
            payload TEXT NOT NULL)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `id` | INTEGER | 0.0% | 73 | min=1, p25=19, med=37, mean=37, p75=55, max=73 |
| `season` | TEXT | 0.0% | 1 | Top值: `2026-27` (100.0%) |
| `league` | TEXT | 0.0% | 2 | Top值: `英冠` (87.7%), `德乙` (12.3%) |
| `sport` | TEXT | 0.0% | 2 | Top值: `soccer_efl_champ` (87.7%), `soccer_germany_bundesliga2` (12.3%) |
| `event_id` | TEXT | 0.0% | 33 | Top值: `61d1126751ba67227ac2819624e…` (4.1%), `0eb7f35d744c1cebeb53be32f50…` (4.1%), `9dfe9df3ad88c453e3572872bf5…` (4.1%), `77dfddf6dea97d5ecb5e2463b29…` (4.1%), `32b8e3ea76d9d8b2b36577063d4…` (4.1%) |
| `kickoff_utc` | TEXT | 0.0% | 12 | 范围: 2026-11-24T19:45:00+00:00 ~ 2026-11-29T12:30:00+00:00 |
| `home_team` | TEXT | 0.0% | 33 | Top值: `Burnley` (4.1%), `Watford` (4.1%), `Bolton Wanderers` (4.1%), `Stoke City` (4.1%), `Southampton` (4.1%) |
| `away_team` | TEXT | 0.0% | 33 | Top值: `Birmingham City` (4.1%), `Blackburn Rovers` (4.1%), `West Bromwich Albion` (4.1%), `Millwall` (4.1%), `Middlesbrough` (4.1%) |
| `collected_at` | TEXT | 0.0% | 73 | Top值: `2026-11-22T16:15:29.429598+…` (1.4%), `2026-11-22T16:15:30.794036+…` (1.4%), `2026-11-22T16:15:32.089652+…` (1.4%), `2026-11-22T16:15:33.011755+…` (1.4%), `2026-11-22T16:15:33.969103+…` (1.4%) |
| `payload` | TEXT | 0.0% | 73 | Top值: `{"id": "92c74d2f4a4275568fe…` (1.4%), `{"id": "ae887a08eef3ff58053…` (1.4%), `{"id": "6d21b6408d1f1c42def…` (1.4%), `{"id": "e239a6d57b2cf15091f…` (1.4%), `{"id": "cbb9284b5d072d869a3…` (1.4%) |

**前 5 行样例**

| id | season | league | sport | event_id | kickoff_utc | home_team | away_team | collected_at | payload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-27 | 英冠 | soccer_efl_champ | 92c74d2f4a4275568feff8072ed15e73 | 2026-11-24T19:45:00+00:00 | Bristol City | Wrexham AFC | 2026-11-22T16:15:29.429598+00:00 | {"id": "92c74d2f4a4275568feff8072ed15e73", "sport_key": "soccer_efl_champ", "sp… |
| 2 | 2026-27 | 英冠 | soccer_efl_champ | ae887a08eef3ff58053488dbddde28a3 | 2026-11-24T19:45:00+00:00 | Cardiff City | Preston North End | 2026-11-22T16:15:30.794036+00:00 | {"id": "ae887a08eef3ff58053488dbddde28a3", "sport_key": "soccer_efl_champ", "sp… |
| 3 | 2026-27 | 英冠 | soccer_efl_champ | 6d21b6408d1f1c42def270b7f1ae5b21 | 2026-11-24T19:45:00+00:00 | Charlton Athletic | Lincoln City | 2026-11-22T16:15:32.089652+00:00 | {"id": "6d21b6408d1f1c42def270b7f1ae5b21", "sport_key": "soccer_efl_champ", "sp… |
| 4 | 2026-27 | 英冠 | soccer_efl_champ | e239a6d57b2cf15091f673c2448fbf4f | 2026-11-24T19:45:00+00:00 | Middlesbrough | Swansea City | 2026-11-22T16:15:33.011755+00:00 | {"id": "e239a6d57b2cf15091f673c2448fbf4f", "sport_key": "soccer_efl_champ", "sp… |
| 5 | 2026-27 | 英冠 | soccer_efl_champ | cbb9284b5d072d869a395ba3ffb8bbff | 2026-11-24T19:45:00+00:00 | Norwich City | Queens Park Rangers | 2026-11-22T16:15:33.969103+00:00 | {"id": "cbb9284b5d072d869a395ba3ffb8bbff", "sport_key": "soccer_efl_champ", "sp… |

#### 表 `titan_corner_odds`（table，8,716 行）

```sql
CREATE TABLE titan_corner_odds (
            titan_match_id INTEGER PRIMARY KEY,
            league TEXT,
            season TEXT,
            kickoff_utc TEXT,
            home_team TEXT,
            away_team TEXT,
            fivedollar_id TEXT,
            bookmaker TEXT,
            corner_ah_open_line REAL,
            corner_ah_open_h REAL,
            corner_ah_open_a REAL,
            corner_ah_close_line REAL,
            corner_ah_close_h REAL,
            corner_ah_close_a REAL,
            corner_ou_open_line REAL,
            corner_ou_open_o REAL,
            corner_ou_open_u REAL,
            corner_ou_close_line REAL,
            corner_ou_close_o REAL,
            corner_ou_close_u REAL,
            corner_ou_half_close_line REAL,
            corner_ou_half_close_o REAL,
            corner_ou_half_close_u REAL,
            raw_json TEXT,
            fetched_at TEXT
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `titan_match_id` | INTEGER | 0.0% | 8,716 | min=2.213e+06, p25=2.601e+06, med=2.791e+06, mean=2.696e+06, p75=2.808e+06, max=3.004e+06 |
| `league` | TEXT | 0.0% | 15 | Top值: `英冠` (12.4%), `法乙` (10.7%), `英超` (9.7%), `欧协联` (8.7%), `西乙` (7.5%) |
| `season` | TEXT | 0.0% | 5 | Top值: `2025-26` (57.5%), `2024-25` (28.0%), `2022-23` (8.1%), `2023-24` (4.8%), `2026-27` (1.6%) |
| `kickoff_utc` | TEXT | 0.0% | 3,769 | 范围: 2022-07-29T19:00:00+00:00 ~ 2026-11-23T20:00:00+00:00 |
| `home_team` | TEXT | 0.0% | 624 | Top值: `卢顿` (0.8%), `拉瓦勒` (0.7%), `瓦尔韦克` (0.6%), `圣埃蒂安` (0.6%), `伊普斯维奇` (0.6%) |
| `away_team` | TEXT | 0.0% | 624 | Top值: `卢顿` (0.7%), `拉瓦勒` (0.6%), `罗德兹` (0.6%), `瓦尔韦克` (0.6%), `伊普斯维奇` (0.6%) |
| `fivedollar_id` | TEXT | 10.6% | 7,791 | min=277,168, p25=1.057e+09, med=2.162e+09, mean=2.156e+09, p75=3.244e+09, max=4.295e+09 |
| `bookmaker` | TEXT | 0.1% | 3 | Top值: `36*` (50.0%), `Crow*` (41.1%), `平*` (8.8%) |
| `corner_ah_open_line` | REAL | 13.7% | 48 | min=-5.75, p25=0, med=1, mean=0.9252, p75=2, max=7 |
| `corner_ah_open_h` | REAL | 13.7% | 40 | min=0.47, p25=0.85, med=0.9, mean=0.9036, p75=0.95, max=1.2 |
| `corner_ah_open_a` | REAL | 13.7% | 41 | min=0.65, p25=0.85, med=0.9, mean=0.9001, p75=0.95, max=1.6 |
| `corner_ah_close_line` | REAL | 13.7% | 51 | min=-6, p25=0, med=1, mean=0.9308, p75=2, max=8 |
| `corner_ah_close_h` | REAL | 13.7% | 55 | min=0.47, p25=0.85, med=0.9, mean=0.8999, p75=0.95, max=1.35 |
| `corner_ah_close_a` | REAL | 13.7% | 55 | min=0.57, p25=0.85, med=0.9, mean=0.9053, p75=0.96, max=1.6 |
| `corner_ou_open_line` | REAL | 0.2% | 13 | min=2.5, p25=9, med=9.5, mean=9.6054, p75=10, max=12 |
| `corner_ou_open_o` | REAL | 0.2% | 37 | min=0.7, p25=0.85, med=0.9, mean=0.9069, p75=0.96, max=1.2 |
| `corner_ou_open_u` | REAL | 0.2% | 36 | min=0.65, p25=0.84, med=0.9, mean=0.8939, p75=0.95, max=1.1 |
| `corner_ou_close_line` | REAL | 0.2% | 13 | min=4.5, p25=9, med=9.5, mean=9.5924, p75=10, max=12.5 |
| `corner_ou_close_o` | REAL | 0.2% | 50 | min=0.65, p25=0.85, med=0.9, mean=0.9035, p75=0.96, max=1.28 |
| `corner_ou_close_u` | REAL | 0.2% | 50 | min=0.58, p25=0.84, med=0.9, mean=0.8986, p75=0.95, max=1.17 |
| `corner_ou_half_close_line` | REAL | 2.0% | 13 | min=2, p25=4, med=4.5, mean=4.4467, p75=4.5, max=6.5 |
| `corner_ou_half_close_o` | REAL | 2.0% | 60 | min=0.55, p25=0.8, med=0.9, mean=0.8948, p75=0.98, max=1.25 |
| `corner_ou_half_close_u` | REAL | 2.0% | 60 | min=0.6, p25=0.81, med=0.9, mean=0.9022, p75=1, max=1.33 |
| `raw_json` | TEXT | 0.0% | 7,991 | Top值: `{"ah": [], "ou": [{"bookmak…` (0.6%), `{"ah": [], "ou": [{"bookmak…` (0.4%), `{"ah": [], "ou": [{"bookmak…` (0.4%), `{"ah": [], "ou": [{"bookmak…` (0.3%), `{"ah": [], "ou": [{"bookmak…` (0.3%) |
| `fetched_at` | TEXT | 0.0% | 8,716 | Top值: `2026-11-28T09:57:27.293833+…` (0.0%), `2026-11-28T09:56:47.841001+…` (0.0%), `2026-11-28T09:55:37.392842+…` (0.0%), `2026-11-28T10:01:16.623618+…` (0.0%), `2026-11-28T10:01:10.606602+…` (0.0%) |

**前 5 行样例**

| titan_match_id | league | season | kickoff_utc | home_team | away_team | fivedollar_id | bookmaker | corner_ah_open_line | corner_ah_open_h | corner_ah_open_a | corner_ah_close_line | corner_ah_close_h | corner_ah_close_a | corner_ou_open_line | corner_ou_open_o | corner_ou_open_u | corner_ou_close_line | corner_ou_close_o | corner_ou_close_u | corner_ou_half_close_line | corner_ou_half_close_o | corner_ou_half_close_u | raw_json | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2213228 | 荷甲 | 2022-23 | 2022-08-07T12:30:00+00:00 | 维特斯 | 费耶诺德 | 2182829811 | 36* | -0.5 | 0.9 | 0.9 | -0.5 | 0.9 | 0.9 | 9.5 | 0.8 | 1.0 | 9.5 | 0.8 | 1.0 | 4.5 | 0.82 | 0.98 | {"ah": [{"bookmaker": "Crow*", "open_h": 0.96, "open_line": -0.5, "open_a": 0.8… | 2026-11-28T09:57:27.293833+00:00 |
| 2213231 | 荷甲 | 2022-23 | 2022-08-06T19:00:00+00:00 | 瓦尔韦克 | 乌德勒支 | 1103804927 | 36* | -0.5 | 0.93 | 0.88 | -0.5 | 0.93 | 0.88 | 9.5 | 0.82 | 0.98 | 9.5 | 0.82 | 0.98 | 4.5 | 0.85 | 0.95 | {"ah": [{"bookmaker": "Crow*", "open_h": 0.86, "open_line": -1.0, "open_a": 0.9… | 2026-11-28T09:56:47.841001+00:00 |
| 2213234 | 荷甲 | 2022-23 | 2022-08-06T14:30:00+00:00 | 福图纳锡塔德 | 阿贾克斯 |  | 36* | -4.0 | 0.95 | 0.85 | -4.0 | 0.95 | 0.85 | 9.5 | 0.98 | 0.82 | 10.0 | 0.9 | 0.9 | 4.5 | 0.75 | 1.05 | {"ah": [{"bookmaker": "Crow*", "open_h": 0.9, "open_line": -4.0, "open_a": 0.92… | 2026-11-28T09:55:37.392842+00:00 |
| 2213241 | 荷甲 | 2022-23 | 2022-08-13T18:00:00+00:00 | 埃门 | 瓦尔韦克 | 910889473 | 36* | 1.0 | 0.93 | 0.88 | 1.0 | 0.93 | 0.88 | 9.5 | 0.88 | 0.93 | 9.5 | 0.88 | 0.93 | 4.5 | 0.9 | 0.9 | {"ah": [{"bookmaker": "Crow*", "open_h": 0.87, "open_line": 1.0, "open_a": 0.95… | 2026-11-28T10:01:16.623618+00:00 |
| 2213244 | 荷甲 | 2022-23 | 2022-08-12T18:00:00+00:00 | SBV精英 | 维特斯 | 3250780677 | 36* | -1.5 | 0.93 | 0.88 | -1.5 | 0.93 | 0.88 | 9.5 | 0.82 | 0.98 | 9.5 | 0.82 | 0.98 | 4.5 | 0.85 | 0.95 | {"ah": [{"bookmaker": "Crow*", "open_h": 0.97, "open_line": -1.0, "open_a": 0.8… | 2026-11-28T10:01:10.606602+00:00 |

#### 表 `tm_absences_runs`（table，48 行）

```sql
CREATE TABLE tm_absences_runs (
        snapshot_date TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        league TEXT NOT NULL,
        absence_type TEXT NOT NULL,
        status TEXT NOT NULL,
        row_count INTEGER,
        PRIMARY KEY (snapshot_date, fetched_at, league, absence_type)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `snapshot_date` | TEXT | 0.0% | 2 | 范围: 2026-11-30 ~ 2026-12-04 |
| `fetched_at` | TEXT | 0.0% | 48 | Top值: `2026-11-30T10:55:58Z` (2.1%), `2026-11-30T10:56:00Z` (2.1%), `2026-11-30T10:56:05Z` (2.1%), `2026-11-30T10:56:07Z` (2.1%), `2026-11-30T10:56:09Z` (2.1%) |
| `league` | TEXT | 0.0% | 12 | Top值: `英超` (8.3%), `西甲` (8.3%), `意甲` (8.3%), `德甲` (8.3%), `法甲` (8.3%) |
| `absence_type` | TEXT | 0.0% | 2 | Top值: `suspension` (50.0%), `injury` (50.0%) |
| `status` | TEXT | 0.0% | 1 | Top值: `ok` (100.0%) |
| `row_count` | INTEGER | 0.0% | 26 | min=0, p25=2.75, med=15.5, mean=24.5208, p75=46.25, max=88 |

**前 5 行样例**

| snapshot_date | fetched_at | league | absence_type | status | row_count |
| --- | --- | --- | --- | --- | --- |
| 2026-11-30 | 2026-11-30T10:55:58Z | 英超 | suspension | ok | 2 |
| 2026-11-30 | 2026-11-30T10:56:00Z | 英超 | injury | ok | 45 |
| 2026-11-30 | 2026-11-30T10:56:05Z | 西甲 | suspension | ok | 6 |
| 2026-11-30 | 2026-11-30T10:56:07Z | 西甲 | injury | ok | 32 |
| 2026-11-30 | 2026-11-30T10:56:09Z | 意甲 | suspension | ok | 0 |

#### 表 `tm_absences_snapshot`（table，2,313 行）

```sql
CREATE TABLE "tm_absences_snapshot" (
                snapshot_date TEXT NOT NULL,
                league TEXT NOT NULL,
                absence_type TEXT NOT NULL,
                tm_player_id TEXT NOT NULL,
                player_name TEXT NOT NULL,
                position TEXT,
                tm_club_id TEXT,
                club_name TEXT NOT NULL,
                team_id TEXT,
                reason TEXT,
                until_date TEXT,
                matches_missed INTEGER,
                market_value TEXT,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (snapshot_date, fetched_at, league, absence_type, tm_player_id)
            )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `snapshot_date` | TEXT | 0.0% | 4 | 范围: 2026-11-26 ~ 2026-12-04 |
| `league` | TEXT | 0.0% | 12 | Top值: `德甲` (14.2%), `意甲` (12.4%), `荷甲` (12.4%), `德乙` (9.5%), `法甲` (9.1%) |
| `absence_type` | TEXT | 0.0% | 2 | Top值: `injury` (94.7%), `suspension` (5.3%) |
| `tm_player_id` | TEXT | 0.0% | 737 | min=17,259, p25=361,112, med=566,723, mean=609,255.211, p75=842,420, max=1.542e+06 |
| `player_name` | TEXT | 0.0% | 740 | Top值: `Jesús Owono` (0.3%), `Óscar Zambrano` (0.2%), `Kieran Dowell` (0.2%), `Benjamin Lecomte` (0.2%), `Martín Zubimendi` (0.2%) |
| `position` | TEXT | 0.0% | 14 | Top值: `Centre-Back` (22.2%), `Centre-Forward` (14.4%), `Central Midfield` (11.5%), `Defensive Midfield` (8.3%), `Left-Back` (7.7%) |
| `tm_club_id` | TEXT | 0.0% | 210 | min=2, p25=131, med=458, mean=1,376.8111, p75=1,082, max=30,204 |
| `club_name` | TEXT | 0.0% | 210 | Top值: `Le Havre AC` (1.6%), `Derby County` (1.6%), `SV Werder Bremen` (1.4%), `FC Bayern Munich` (1.3%), `1.FC Union Berlin` (1.3%) |
| `team_id` | TEXT | 0.2% | 208 | Top值: `PITCH-t_4BCeSu` (1.6%), `PITCH-t_0S9tP7` (1.6%), `PITCH-t_2vkbPM` (1.4%), `PITCH-t_1cpjqO` (1.3%), `PITCH-t_1VWvPZ` (1.3%) |
| `reason` | TEXT | 0.0% | 116 | Top值: `Cruciate ligament tear` (13.8%), `Hamstring injury` (9.2%), `unknown injury` (8.6%), `Knee injury` (5.2%), `Muscle injury` (5.1%) |
| `until_date` | TEXT | 64.5% | 78 | 范围: 2026-11-27 ~ 2027-10-12 |
| `matches_missed` | INTEGER | 94.7% | 6 | min=0, p25=1, med=1, mean=1.6179, p75=2, max=12 |
| `market_value` | TEXT | 5.3% | 78 | Top值: `€2.50M` (5.3%), `€1.00M` (4.9%), `€1.50M` (4.3%), `€4.00M` (4.1%), `€10.00M` (3.8%) |
| `fetched_at` | TEXT | 0.0% | 81 | Top值: `2026-12-04T08:52:04Z` (3.8%), `2026-11-30T10:56:15Z` (3.6%), `2026-11-26T07:18:43Z` (3.5%), `2026-11-26T07:18:46Z` (3.3%), `2026-11-28T06:11:35Z` (3.2%) |

**前 5 行样例**

| snapshot_date | league | absence_type | tm_player_id | player_name | position | tm_club_id | club_name | team_id | reason | until_date | matches_missed | market_value | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-26 | 英超 | suspension | 893658 | Óscar Zambrano | Defensive Midfield | 3008 | Hull City | PITCH-t_0HV3k6 | No eligibility |  | 0 |  | 2026-11-26T07:18:34Z |
| 2026-11-26 | 英超 | suspension | 258916 | Kieran Dowell | Attacking Midfield | 3008 | Hull City | PITCH-t_0HV3k6 | No eligibility |  | 0 |  | 2026-11-26T07:18:34Z |
| 2026-11-26 | 英超 | injury | 262749 | David Raya | Goalkeeper | 11 | Arsenal FC | PITCH-t_1gkhxH | Shoulder injury | 2026-12-04 |  | €30.00M | 2026-11-26T07:18:35Z |
| 2026-11-26 | 英超 | injury | 127181 | Benjamin Lecomte | Goalkeeper | 931 | Fulham FC | PITCH-t_1c1ZPD | Achilles tendon rupture | 2027-06-30 |  | €800.0K | 2026-11-26T07:18:35Z |
| 2026-11-26 | 英超 | injury | 423440 | Martín Zubimendi | Defensive Midfield | 11 | Arsenal FC | PITCH-t_1gkhxH | Thigh problems | 2026-12-11 |  | €65.00M | 2026-11-26T07:18:35Z |

#### 表 `tm_clubs`（table，303 行）

```sql
CREATE TABLE tm_clubs (
        tm_club_id TEXT PRIMARY KEY,
        club_name TEXT NOT NULL,
        leagues TEXT NOT NULL,
        seasons TEXT NOT NULL,
        club_slug TEXT NOT NULL,
        fetched_at TEXT NOT NULL
    , team_id TEXT)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_club_id` | TEXT | 0.0% | 303 | min=2, p25=331.5, med=990, mean=2,631.802, p75=2,424.5, max=110,302 |
| `club_name` | TEXT | 0.0% | 303 | Top值: `Manchester City` (0.3%), `Arsenal FC` (0.3%), `Chelsea FC` (0.3%), `Liverpool FC` (0.3%), `Tottenham Hotspur` (0.3%) |
| `leagues` | TEXT | 0.0% | 17 | Top值: `英冠` (8.9%), `意乙` (8.9%), `葡超` (8.6%), `西乙` (8.3%), `荷甲` (8.3%) |
| `seasons` | TEXT | 0.0% | 26 | Top值: `2022-23\|2023-24\|2024-25\|202…` (58.1%), `2022-23` (4.6%), `2025-26\|2026-27` (4.3%), `2022-23\|2023-24` (4.0%), `2024-25\|2025-26\|2026-27` (3.6%) |
| `club_slug` | TEXT | 0.0% | 303 | Top值: `manchester-city` (0.3%), `fc-arsenal` (0.3%), `fc-chelsea` (0.3%), `fc-liverpool` (0.3%), `tottenham-hotspur` (0.3%) |
| `fetched_at` | TEXT | 0.0% | 2 | Top值: `2026-11-27T17:47:27.339158+…` (91.4%), `2026-12-04T16:47:52.381431+…` (8.6%) |
| `team_id` | TEXT | 18.2% | 248 | Top值: `PITCH-t_0UCNPX` (0.4%), `PITCH-t_1gkhxH` (0.4%), `PITCH-t_4R934X` (0.4%), `PITCH-t_0BrMnM` (0.4%), `PITCH-t_4A7FfD` (0.4%) |

**前 5 行样例**

| tm_club_id | club_name | leagues | seasons | club_slug | fetched_at | team_id |
| --- | --- | --- | --- | --- | --- | --- |
| 281 | Manchester City | 英超 | 2022-23\|2023-24\|2024-25\|2025-26\|2026-27 | manchester-city | 2026-11-27T17:47:27.339158+00:00 | PITCH-t_0UCNPX |
| 11 | Arsenal FC | 英超 | 2022-23\|2023-24\|2024-25\|2025-26\|2026-27 | fc-arsenal | 2026-11-27T17:47:27.339158+00:00 | PITCH-t_1gkhxH |
| 631 | Chelsea FC | 英超 | 2022-23\|2023-24\|2024-25\|2025-26\|2026-27 | fc-chelsea | 2026-11-27T17:47:27.339158+00:00 | PITCH-t_4R934X |
| 31 | Liverpool FC | 英超 | 2022-23\|2023-24\|2024-25\|2025-26\|2026-27 | fc-liverpool | 2026-11-27T17:47:27.339158+00:00 | PITCH-t_0BrMnM |
| 148 | Tottenham Hotspur | 英超 | 2022-23\|2023-24\|2024-25\|2025-26\|2026-27 | tottenham-hotspur | 2026-11-27T17:47:27.339158+00:00 | PITCH-t_4A7FfD |

#### 表 `tm_coach_sync_log`（table，15 行）

```sql
CREATE TABLE tm_coach_sync_log (
        tm_club_id TEXT PRIMARY KEY,
        last_synced_at TEXT NOT NULL,
        trigger_reason TEXT NOT NULL,
        status TEXT NOT NULL
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_club_id` | TEXT | 0.0% | 15 | min=11, p25=329, med=1,010, mean=2,615.4667, p75=2,787, max=20,519 |
| `last_synced_at` | TEXT | 0.0% | 3 | Top值: `2026-11-30T10:55:15.135582+…` (46.7%), `2026-12-04T08:51:27.127622+…` (46.7%), `2026-11-24T11:19:49.664623+…` (6.7%) |
| `trigger_reason` | TEXT | 0.0% | 3 | Top值: `同源环比变动且跨源不一致` (66.7%), `跨源不一致` (20.0%), `同源环比变动` (13.3%) |
| `status` | TEXT | 0.0% | 1 | Top值: `ok` (100.0%) |

**前 5 行样例**

| tm_club_id | last_synced_at | trigger_reason | status |
| --- | --- | --- | --- |
| 20519 | 2026-11-24T11:19:49.664623+00:00 | 同源环比变动且跨源不一致 | ok |
| 2655 | 2026-11-30T10:55:15.135582+00:00 | 同源环比变动且跨源不一致 | ok |
| 4255 | 2026-11-30T10:55:15.135582+00:00 | 同源环比变动且跨源不一致 | ok |
| 2919 | 2026-11-30T10:55:15.135582+00:00 | 同源环比变动 | ok |
| 749 | 2026-11-30T10:55:15.135582+00:00 | 同源环比变动且跨源不一致 | ok |

#### 表 `tm_coach_tenures`（table，3,148 行）

```sql
CREATE TABLE tm_coach_tenures (
        tm_club_id TEXT NOT NULL,
        coach_id TEXT NOT NULL,
        coach_name TEXT NOT NULL,
        dob TEXT,
        start_date TEXT NOT NULL,
        end_date TEXT,
        days INTEGER,
        matches INTEGER,
        ppg REAL,
        is_current INTEGER NOT NULL,
        fetched_at TEXT NOT NULL,
        PRIMARY KEY (tm_club_id, coach_id, start_date)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_club_id` | TEXT | 0.0% | 303 | min=2, p25=347, med=1,010, mean=2,536.5019, p75=2,448, max=110,302 |
| `coach_id` | TEXT | 0.0% | 1,557 | min=3, p25=7,805.25, med=24,432, mean=33,989.9774, p75=52,873.75, max=164,756 |
| `coach_name` | TEXT | 0.0% | 1,553 | Top值: `Marco Baroni` (0.3%), `Filippo Inzaghi` (0.3%), `Pierpaolo Bisoli` (0.3%), `Davide Nicola` (0.3%), `Fabio Caserta` (0.3%) |
| `dob` | TEXT | 0.2% | 1,461 | Top值: `1973-03-05` (0.4%), `1977-11-28` (0.3%), `1963-09-11` (0.3%), `1973-08-09` (0.3%), `1966-11-20` (0.3%) |
| `start_date` | TEXT | 0.0% | 1,552 | 范围: 1996-10-01 ~ 2026-12-07 |
| `end_date` | TEXT | 9.7% | 1,372 | 范围: 2018-01-02 ~ 2027-06-30 |
| `days` | INTEGER | 0.0% | 915 | min=1, p25=85.75, med=198, mean=357.3507, p75=476, max=7,942 |
| `matches` | INTEGER | 0.0% | 243 | min=0, p25=8, med=22, mean=41.2052, p75=52, max=1,231 |
| `ppg` | REAL | 2.8% | 226 | min=0, p25=1, med=1.35, mean=1.31, p75=1.62, max=3 |
| `is_current` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0972, p75=0, max=1 |
| `fetched_at` | TEXT | 0.0% | 303 | Top值: `2026-11-27T17:51:03.329993+…` (0.8%), `2026-11-30T10:55:37.727125+…` (0.7%), `2026-11-27T17:50:19.555773+…` (0.7%), `2026-11-27T17:50:24.499525+…` (0.7%), `2026-12-04T16:48:19.758023+…` (0.7%) |

**前 5 行样例**

| tm_club_id | coach_id | coach_name | dob | start_date | end_date | days | matches | ppg | is_current | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 59373 | Oliver Kirch | 1982-08-21 | 2026-07-01 |  | 146 | 13 | 1.31 | 1 | 2026-11-24T08:35:36.230152+00:00 |
| 10 | 35168 | Mitch Kniat | 1985-11-18 | 2023-07-01 | 2026-06-30 | 1095 | 132 | 1.62 | 0 | 2026-11-24T08:35:36.230152+00:00 |
| 10 | 4688 | Uwe Koschinat | 1971-09-01 | 2023-03-09 | 2023-06-30 | 113 | 13 | 1.0 | 0 | 2026-11-24T08:35:36.230152+00:00 |
| 10 | 13103 | Daniel Scherning | 1983-10-29 | 2022-08-18 | 2023-03-07 | 201 | 20 | 1.05 | 0 | 2026-11-24T08:35:36.230152+00:00 |
| 10 | 5374 | Uli Forte | 1974-04-30 | 2022-07-01 | 2022-08-17 | 47 | 5 | 0.6 | 0 | 2026-11-24T08:35:36.230152+00:00 |

#### 表 `tm_player_absences_history`（table，40,269 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE tm_player_absences_history (
        tm_player_id TEXT NOT NULL,
        player_name TEXT NOT NULL,
        absence_type TEXT NOT NULL,
        season TEXT NOT NULL,
        competition TEXT,
        reason TEXT NOT NULL,
        from_date TEXT NOT NULL,
        until_date TEXT,
        days INTEGER,
        games_missed INTEGER,
        fetched_at TEXT NOT NULL,
        PRIMARY KEY (tm_player_id, absence_type, season, from_date, reason)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_player_id` | TEXT | 0.0% | 3,977 | min=2,857, p25=232,355, med=388,198, mean=417,287.515, p75=568,177, max=1.364e+06 |
| `player_name` | TEXT | 0.0% | 3,970 | Top值: `Ramy Bensebaini` (0.2%), `Mattia Zaccagni` (0.2%), `Marcos Acuña` (0.2%), `Nicolò Zaniolo` (0.2%), `Victor Osimhen` (0.2%) |
| `absence_type` | TEXT | 0.0% | 2 | Top值: `injury` (87.7%), `suspension` (12.3%) |
| `season` | TEXT | 0.0% | 6 | Top值: `2024-25` (21.3%), `2025-26` (19.8%), `2023-24` (19.4%), `2021-22` (17.7%), `2022-23` (17.2%) |
| `competition` | TEXT | 88.7% | 111 | Top值: `Serie A` (19.6%), `LaLiga` (14.0%), `Bundesliga` (11.5%), `Premier League` (10.2%), `UEFA Champions League` (6.6%) |
| `reason` | TEXT | 0.0% | 291 | Top值: `unknown injury` (10.6%), `Yellow card suspension` (6.3%), `Hamstring injury` (5.9%), `Muscle injury` (4.5%), `Ill` (4.0%) |
| `from_date` | TEXT | 0.0% | 1,955 | 范围: 2019-04-14 ~ 2026-11-27 |
| `until_date` | TEXT | 1.3% | 1,948 | 范围: 2019-04-20 ~ 2027-07-24 |
| `days` | INTEGER | 0.0% | 429 | min=1, p25=8, med=17, mean=37.9859, p75=40, max=1,537 |
| `games_missed` | INTEGER | 0.4% | 82 | min=0, p25=1, med=2, mean=4.8966, p75=5, max=131 |
| `fetched_at` | TEXT | 0.0% | 855 | Top值: `2026-11-26T08:21:09.720799+…` (57.0%), `2026-11-27T07:56:38.644626+…` (0.2%), `2026-11-27T08:16:44.761537+…` (0.2%), `2026-11-27T08:30:06.108726+…` (0.2%), `2026-11-27T09:30:00.469828+…` (0.2%) |

**前 5 行样例**

| tm_player_id | player_name | absence_type | season | competition | reason | from_date | until_date | days | games_missed | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 811779 | Alejandro Garnacho | injury | 2025-26 |  | Muscle injury | 2026-05-03 | 2026-05-15 | 13 | 2 | 2026-11-26T07:29:19.889536+00:00 |
| 811779 | Alejandro Garnacho | injury | 2022-23 |  | Ankle injury | 2023-03-13 | 2023-05-05 | 54 | 12 | 2026-11-26T07:29:19.889536+00:00 |
| 240306 | Bruno Fernandes | suspension | 2024-25 | Premier League | Indirect card suspension | 2024-12-30 | 2024-12-30 | 1 | 1 | 2026-11-26T07:29:21.948333+00:00 |
| 240306 | Bruno Fernandes | suspension | 2024-25 | UEFA Europa League | Indirect card suspension | 2024-10-03 | 2024-10-25 | 23 | 1 | 2026-11-26T07:29:21.948333+00:00 |
| 240306 | Bruno Fernandes | suspension | 2023-24 | Premier League | Yellow card suspension | 2023-12-10 | 2023-12-18 | 9 | 1 | 2026-11-26T07:29:21.948333+00:00 |

#### 表 `tm_player_history_sync`（table，3,494 行）

```sql
CREATE TABLE tm_player_history_sync (
        tm_player_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        suspension_rows INTEGER NOT NULL DEFAULT 0,
        injury_rows INTEGER NOT NULL DEFAULT 0,
        synced_at TEXT NOT NULL
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_player_id` | TEXT | 0.0% | 3,494 | min=3,333, p25=234,961.25, med=398,047.5, mean=449,296.583, p75=624,582, max=1.524e+06 |
| `status` | TEXT | 0.0% | 1 | Top值: `ok` (100.0%) |
| `suspension_rows` | INTEGER | 0.0% | 19 | min=0, p25=1, med=2, mean=2.5037, p75=4, max=20 |
| `injury_rows` | INTEGER | 0.0% | 27 | min=0, p25=2, med=5, mean=5.5942, p75=8, max=29 |
| `synced_at` | TEXT | 0.0% | 3,494 | Top值: `2026-11-26T07:29:19.889536+…` (0.0%), `2026-11-26T07:29:21.948333+…` (0.0%), `2026-11-26T07:29:25.033369+…` (0.0%), `2026-11-26T07:29:27.468719+…` (0.0%), `2026-11-26T07:29:28.972139+…` (0.0%) |

**前 5 行样例**

| tm_player_id | status | suspension_rows | injury_rows | synced_at |
| --- | --- | --- | --- | --- |
| 811779 | ok | 0 | 2 | 2026-11-26T07:29:19.889536+00:00 |
| 240306 | ok | 6 | 3 | 2026-11-26T07:29:21.948333+00:00 |
| 340456 | ok | 2 | 19 | 2026-11-26T07:29:25.033369+00:00 |
| 144028 | ok | 2 | 9 | 2026-11-26T07:29:27.468719+00:00 |
| 475959 | ok | 2 | 6 | 2026-11-26T07:29:28.972139+00:00 |

#### 表 `tm_player_roster`（table，25,183 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE tm_player_roster (
        tm_player_id TEXT NOT NULL,
        player_name TEXT NOT NULL,
        player_slug TEXT,
        tm_club_id TEXT NOT NULL,
        team_id TEXT,
        league TEXT NOT NULL,
        season TEXT NOT NULL,
        appearances INTEGER,
        minutes INTEGER,
        market_value TEXT,
        market_value_eur INTEGER,
        fetched_at TEXT NOT NULL,
        PRIMARY KEY (tm_player_id, tm_club_id, season)
    )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `tm_player_id` | TEXT | 0.0% | 8,384 | min=2,857, p25=260,841, med=431,571, mean=501,603.2336, p75=673,497.5, max=1.631e+06 |
| `player_name` | TEXT | 0.0% | 8,360 | Top值: `Nico González` (0.1%), `Bruno Fernandes` (0.0%), `Juan Cruz` (0.0%), `Youssef Maleh` (0.0%), `Hamed Traoré` (0.0%) |
| `player_slug` | TEXT | 0.0% | 8,343 | Top值: `nico-gonzalez` (0.1%), `ederson` (0.0%), `bruno-fernandes` (0.0%), `juan-cruz` (0.0%), `youssef-maleh` (0.0%) |
| `tm_club_id` | TEXT | 0.0% | 275 | min=2, p25=150, med=543, mean=1,462.1674, p75=1,050, max=30,204 |
| `team_id` | TEXT | 5.0% | 225 | Top值: `PITCH-t_4R934X` (1.3%), `PITCH-t_3eV7Ev` (1.2%), `PITCH-t_2I313i` (1.1%), `PITCH-t_4RqKpo` (1.1%), `PITCH-t_4XayA9` (1.1%) |
| `league` | TEXT | 0.0% | 11 | Top值: `意甲` (20.9%), `英超` (20.3%), `西甲` (19.3%), `德甲` (14.1%), `英冠` (5.5%) |
| `season` | TEXT | 0.0% | 6 | Top值: `2025-26` (26.1%), `2024-25` (22.1%), `2023-24` (19.7%), `2022-23` (18.0%), `2026-27` (11.0%) |
| `appearances` | INTEGER | 27.4% | 62 | min=0, p25=1, med=12, mean=16.2387, p75=30, max=65 |
| `minutes` | INTEGER | 27.4% | 3,481 | min=0, p25=16, med=596, mean=1,039.2158, p75=1,810, max=5,556 |
| `market_value` | TEXT | 5.2% | 152 | Top值: `€1.00M` (4.1%), `€2.00M` (4.1%), `€1.50M` (4.0%), `€3.00M` (3.6%), `€2.50M` (3.3%) |
| `market_value_eur` | INTEGER | 5.2% | 125 | min=10,000, p25=700,000, med=2.5e+06, mean=8.626e+06, p75=9.5e+06, max=2.2e+08 |
| `fetched_at` | TEXT | 0.0% | 3 | Top值: `2026-11-26T07:30:01.816491+…` (68.6%), `2026-11-26T08:21:09.720799+…` (27.4%), `2026-11-26T07:28:35.968461+…` (4.0%) |

**前 5 行样例**

| tm_player_id | player_name | player_slug | tm_club_id | team_id | league | season | appearances | minutes | market_value | market_value_eur | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 238223 | Ederson | ederson | 281 | PITCH-t_0UCNPX | 英超 | 2024-25 | 40 | 3611 | €20.00M | 20000000 | 2026-11-26T07:28:35.968461+00:00 |
| 85941 | Stefan Ortega | stefan-ortega | 281 | PITCH-t_0UCNPX | 英超 | 2024-25 | 22 | 1909 | €8.00M | 8000000 | 2026-11-26T07:28:35.968461+00:00 |
| 116648 | Marcus Bettinelli | marcus-bettinelli | 281 | PITCH-t_0UCNPX | 英超 | 2024-25 | 0 | 0 | €600.0K | 600000 | 2026-11-26T07:28:35.968461+00:00 |
| 14555 | Scott Carson | scott-carson | 281 | PITCH-t_0UCNPX | 英超 | 2024-25 | 0 | 0 | €100.0K | 100000 | 2026-11-26T07:28:35.968461+00:00 |
| 1080903 | Spike Brits | spike-brits | 281 | PITCH-t_0UCNPX | 英超 | 2024-25 | 0 | 0 |  |  | 2026-11-26T07:28:35.968461+00:00 |

#### 表 `upcoming_fixtures`（table，173 行）

```sql
CREATE TABLE upcoming_fixtures (
            league TEXT NOT NULL, fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
            home_team TEXT NOT NULL, away_team TEXT NOT NULL, fetched_at TEXT NOT NULL,
            PRIMARY KEY (league, fixture_id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `league` | TEXT | 0.0% | 12 | Top值: `英超` (11.6%), `西甲` (11.6%), `意甲` (11.6%), `德甲` (10.4%), `法甲` (10.4%) |
| `fixture_id` | TEXT | 0.0% | 173 | min=4.961e+07, p25=1.044e+09, med=2.276e+09, mean=2.208e+09, p75=3.305e+09, max=4.266e+09 |
| `kickoff_utc` | TEXT | 0.0% | 79 | 范围: 2026-12-11T17:30:00+00:00 ~ 2027-01-03T15:00:00+00:00 |
| `home_team` | TEXT | 0.0% | 160 | Top值: `Liverpool` (1.2%), `Man City` (1.2%), `Arsenal` (1.2%), `Brighton` (1.2%), `Sunderland` (1.2%) |
| `away_team` | TEXT | 0.0% | 161 | Top值: `Newcastle` (1.2%), `Everton` (1.2%), `Aston Villa` (1.2%), `Man Utd` (1.2%), `Tottenham` (1.2%) |
| `fetched_at` | TEXT | 0.0% | 12 | Top值: `2026-12-11T09:30:43.116370+…` (11.6%), `2026-12-11T09:30:42.534157+…` (11.6%), `2026-12-11T09:30:42.868841+…` (11.6%), `2026-12-11T09:30:44.735833+…` (10.4%), `2026-12-11T09:30:44.885082+…` (10.4%) |

**前 5 行样例**

| league | fixture_id | kickoff_utc | home_team | away_team | fetched_at |
| --- | --- | --- | --- | --- | --- |
| 英超 | 268331539 | 2026-12-12T15:00:00+00:00 | Fulham | Brentford | 2026-12-11T09:30:43.116370+00:00 |
| 英超 | 3160732508 | 2026-12-12T15:00:00+00:00 | Ipswich | Newcastle | 2026-12-11T09:30:43.116370+00:00 |
| 英超 | 2959027790 | 2026-12-12T15:00:00+00:00 | Liverpool | Leeds | 2026-12-11T09:30:43.116370+00:00 |
| 英超 | 768621988 | 2026-12-12T17:30:00+00:00 | Man City | Chelsea | 2026-12-11T09:30:43.116370+00:00 |
| 英超 | 448877662 | 2026-12-13T14:00:00+00:00 | Arsenal | Bournemouth | 2026-12-11T09:30:43.116370+00:00 |

#### 表 `v2_decisions`（table，24 行）

```sql
CREATE TABLE v2_decisions (
      decision_id TEXT PRIMARY KEY, forecast_id TEXT, quote_id TEXT, run_date TEXT, model_id TEXT,
      role TEXT CHECK(role IN ('prod','shadow')), match_id TEXT, pair_id TEXT,
      decision_type TEXT CHECK(decision_type IN ('official_pick','watchlist_only')), signal_tier TEXT,
      stake_units REAL, exec_hk REAL, exec_line REAL, reason TEXT, created_at_utc TEXT, track TEXT,
      FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id), FOREIGN KEY(quote_id) REFERENCES v2_quotes(quote_id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `decision_id` | TEXT | 0.0% | 24 | Top值: `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%) |
| `forecast_id` | TEXT | 0.0% | 24 | Top值: `prod-v30-early-20261202:pro…` (4.2%), `prod-v30-early-20261202:pro…` (4.2%), `prod-v30-early-20261202:pro…` (4.2%), `prod-v30-early-20261202:pro…` (4.2%), `prod-v30-early-20261202:pro…` (4.2%) |
| `quote_id` | TEXT | 0.0% | 24 | Top值: `8bfa2794-8422-590c-ab29-d0b…` (4.2%), `f6c851fa-3542-5110-8e9f-aa0…` (4.2%), `a8dc3ab7-9b96-58a5-8019-a04…` (4.2%), `389a59c6-4e8a-5224-aafb-302…` (4.2%), `961593b0-7453-5ed9-b05a-c54…` (4.2%) |
| `run_date` | TEXT | 0.0% | 4 | 范围: 2026-12-02 ~ 2026-12-06 |
| `model_id` | TEXT | 0.0% | 3 | Top值: `big5.closing_proxy_early.mu…` (33.3%), `big5.closing_proxy_early.mu…` (33.3%), `big5.closing_proxy_early.mu…` (33.3%) |
| `role` | TEXT | 0.0% | 1 | Top值: `prod` (100.0%) |
| `match_id` | TEXT | 0.0% | 24 | Top值: `5Dollar-3655596721` (4.2%), `5Dollar-1776580751` (4.2%), `5Dollar-1014416005` (4.2%), `5Dollar-3433960992` (4.2%), `5Dollar-656093763` (4.2%) |
| `pair_id` | TEXT | 0.0% | 24 | Top值: `3655596721_home_card_ft` (4.2%), `1776580751_home_card_ft` (4.2%), `1014416005_card_line` (4.2%), `3433960992_home_card_ft` (4.2%), `656093763_home_corner_ft` (4.2%) |
| `decision_type` | TEXT | 0.0% | 2 | Top值: `official_pick` (66.7%), `watchlist_only` (33.3%) |
| `signal_tier` | TEXT | 0.0% | 4 | Top值: `稳健参考` (33.3%), `焦点观察` (33.3%), `常规精选` (29.2%), `高强度信号` (4.2%) |
| `stake_units` | REAL | 0.0% | 3 | min=0, p25=0, med=0.5, mean=0.5, p75=1, max=1 |
| `exec_hk` | REAL | 0.0% | 19 | min=0.767, p25=0.7848, med=0.8115, mean=0.8203, p75=0.8312, max=0.928 |
| `exec_line` | REAL | 0.0% | 12 | min=0, p25=1.75, med=2.5, mean=3.0104, p75=4.125, max=6.5 |
| `reason` | TEXT | 0.0% | 3 | Top值: `formal_pick` (33.3%), `reference_pick` (33.3%), `watchlist_only` (33.3%) |
| `created_at_utc` | TEXT | 0.0% | 4 | 范围: 2026-12-02T11:15:04.019955+00:00 ~ 2026-12-06T11:55:08.724738+00:00 |
| `track` | TEXT | 25.0% | 1 | Top值: `early` (100.0%) |

**前 5 行样例**

| decision_id | forecast_id | quote_id | run_date | model_id | role | match_id | pair_id | decision_type | signal_tier | stake_units | exec_hk | exec_line | reason | created_at_utc | track |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02:prod:dec:5Dollar-3655596721:3655596721_home_card_ft:over | prod-v30-early-20261202:prod:5Dollar-3655596721:3655596721_home_card_ft:over | 8bfa2794-8422-590c-ab29-d0b419c98839 | 2026-12-02 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | 5Dollar-3655596721 | 3655596721_home_card_ft | official_pick | 常规精选 | 1.0 | 0.807 | 1.75 | formal_pick | 2026-12-02T11:15:04.019955+00:00 |  |
| 2026-12-02:prod:dec:5Dollar-1776580751:1776580751_home_card_ft:over | prod-v30-early-20261202:prod:5Dollar-1776580751:1776580751_home_card_ft:over | f6c851fa-3542-5110-8e9f-aa0cf166a31a | 2026-12-02 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | 5Dollar-1776580751 | 1776580751_home_card_ft | official_pick | 常规精选 | 1.0 | 0.813 | 1.75 | formal_pick | 2026-12-02T11:15:04.019955+00:00 |  |
| 2026-12-02:prod:dec:5Dollar-1014416005:1014416005_card_line:over | prod-v30-early-20261202:prod:5Dollar-1014416005:1014416005_card_line:over | a8dc3ab7-9b96-58a5-8019-a0467ea3a572 | 2026-12-02 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | 5Dollar-1014416005 | 1014416005_card_line | official_pick | 常规精选 | 1.0 | 0.825 | 3.5 | formal_pick | 2026-12-02T11:15:04.019955+00:00 |  |
| 2026-12-02:prod:dec:5Dollar-3433960992:3433960992_home_card_ft:over | prod-v30-early-20261202:prod:5Dollar-3433960992:3433960992_home_card_ft:over | 389a59c6-4e8a-5224-aafb-302d3a93cdff | 2026-12-02 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | 5Dollar-3433960992 | 3433960992_home_card_ft | official_pick | 稳健参考 | 0.5 | 0.793 | 1.75 | reference_pick | 2026-12-02T11:15:04.019955+00:00 |  |
| 2026-12-02:prod:dec:5Dollar-656093763:656093763_home_corner_ft:over | prod-v30-early-20261202:prod:5Dollar-656093763:656093763_home_corner_ft:over | 961593b0-7453-5ed9-b05a-c5468e058993 | 2026-12-02 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | 5Dollar-656093763 | 656093763_home_corner_ft | watchlist_only | 焦点观察 | 0.0 | 0.856 | 5.75 | watchlist_only | 2026-12-02T11:15:04.019955+00:00 |  |

#### 表 `v2_forecasts`（table，3,000 行）

```sql
CREATE TABLE v2_forecasts (
      forecast_id TEXT PRIMARY KEY, run_date TEXT, as_of_utc TEXT, model_id TEXT, role TEXT CHECK(role IN ('prod','shadow')),
      track TEXT CHECK(track IN ('early','live')), match_id TEXT, pair_id TEXT, league TEXT, kickoff_utc TEXT,
      home_team TEXT, away_team TEXT, mcat TEXT, kind TEXT, is_half INTEGER, side_tag TEXT, line REAL, score REAL,
      signal_tier TEXT, explanation_json TEXT, created_at_utc TEXT, target_team TEXT)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `forecast_id` | TEXT | 0.0% | 3,000 | Top值: `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%) |
| `run_date` | TEXT | 0.0% | 4 | 范围: 2026-12-02 ~ 2026-12-06 |
| `as_of_utc` | TEXT | 0.0% | 5 | 范围: 2026-12-02T11:14:05.684349+00:00 ~ 2026-12-06T11:51:18.135319+00:00 |
| `model_id` | TEXT | 0.0% | 3 | Top值: `big5.closing_proxy_early.mu…` (61.3%), `big5.closing_proxy_early.mu…` (20.0%), `big5.closing_proxy_early.mu…` (18.7%) |
| `role` | TEXT | 0.0% | 1 | Top值: `prod` (100.0%) |
| `track` | TEXT | 0.0% | 1 | Top值: `early` (100.0%) |
| `match_id` | TEXT | 0.0% | 52 | Top值: `5Dollar-2749312631` (2.7%), `5Dollar-1154879476` (2.7%), `5Dollar-1457759905` (2.7%), `5Dollar-2402810102` (2.7%), `5Dollar-26824400` (2.7%) |
| `pair_id` | TEXT | 0.0% | 1,040 | Top值: `2749312631_asian_handicap` (0.1%), `2749312631_goal_line` (0.1%), `2749312631_asian_handicap_h…` (0.1%), `2749312631_goal_line_half` (0.1%), `2749312631_corner_asian` (0.1%) |
| `league` | TEXT | 0.0% | 5 | Top值: `英超` (30.7%), `德甲` (20.0%), `法甲` (18.7%), `西甲` (17.3%), `意甲` (13.3%) |
| `kickoff_utc` | TEXT | 0.0% | 26 | 范围: 2026-12-02T18:00:00+00:00 ~ 2026-12-06T20:00:00+00:00 |
| `home_team` | TEXT | 0.0% | 47 | Top值: `伯恩茅斯` (4.0%), `布伦特福德` (4.0%), `阿斯顿维拉` (4.0%), `巴塞罗那` (4.0%), `纽卡斯尔联` (2.7%) |
| `away_team` | TEXT | 0.0% | 47 | Top值: `水晶宫` (4.0%), `布莱顿` (4.0%), `皇家马德里` (2.7%), `桑德兰` (2.7%), `阿森纳` (2.7%) |
| `mcat` | TEXT | 0.0% | 3 | Top值: `goal` (40.0%), `corner` (40.0%), `card` (20.0%) |
| `kind` | TEXT | 0.0% | 3 | Top值: `team_total` (50.0%), `hcap` (25.0%), `total` (25.0%) |
| `is_half` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.4, p75=1, max=1 |
| `side_tag` | TEXT | 0.0% | 4 | Top值: `over` (37.5%), `under` (37.5%), `home` (12.5%), `away` (12.5%) |
| `line` | REAL | 0.0% | 52 | min=-5.5, p25=0.5, med=1.5, mean=2.1802, p75=3.25, max=11 |
| `score` | REAL | 0.0% | 2,160 | min=-2.6516, p25=-0.6209, med=-0.0556, mean=-0.0737, p75=0.4556, max=2.6516 |
| `signal_tier` | TEXT | 0.0% | 5 | Top值: `焦点观察` (98.3%), `稳健参考` (0.8%), `常规精选` (0.5%), `超级强信号` (0.2%), `高强度信号` (0.2%) |
| `explanation_json` | TEXT | 0.0% | 3,000 | Top值: `{"match": "皇家社会 vs 皇家马德里", …` (0.0%), `{"match": "皇家社会 vs 皇家马德里", …` (0.0%), `{"match": "皇家社会 vs 皇家马德里", …` (0.0%), `{"match": "皇家社会 vs 皇家马德里", …` (0.0%), `{"match": "皇家社会 vs 皇家马德里", …` (0.0%) |
| `created_at_utc` | TEXT | 0.0% | 5 | 范围: 2026-12-02T11:15:04.015434+00:00 ~ 2026-12-06T11:55:08.692057+00:00 |
| `target_team` | TEXT | 100.0% | 0 | 全为空值 |

**前 5 行样例**

| forecast_id | run_date | as_of_utc | model_id | role | track | match_id | pair_id | league | kickoff_utc | home_team | away_team | mcat | kind | is_half | side_tag | line | score | signal_tier | explanation_json | created_at_utc | target_team |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap:home | 2026-12-02 | 2026-12-02T11:14:05.684349+00:00 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | early | 5Dollar-3480503213 | 3480503213_asian_handicap | 西甲 | 2026-12-02T18:00:00+00:00 | 皇家社会 | 皇家马德里 | goal | hcap | 0 | home | 1.5 | -0.34109724749916837 | 焦点观察 | {"match": "皇家社会 vs 皇家马德里", "main_reasons": ["主推模型评分 -0.341，对应焦点观察", "水位位置：低水侧（同… | 2026-12-02T11:15:04.015434+00:00 |  |
| prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap:away | 2026-12-02 | 2026-12-02T11:14:05.684349+00:00 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | early | 5Dollar-3480503213 | 3480503213_asian_handicap | 西甲 | 2026-12-02T18:00:00+00:00 | 皇家社会 | 皇家马德里 | goal | hcap | 0 | away | -1.5 | 0.12044311381104406 | 焦点观察 | {"match": "皇家社会 vs 皇家马德里", "main_reasons": ["主推模型评分 +0.120，对应焦点观察", "水位位置：高水侧（同… | 2026-12-02T11:15:04.015434+00:00 |  |
| prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_goal_line:over | 2026-12-02 | 2026-12-02T11:14:05.684349+00:00 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | early | 5Dollar-3480503213 | 3480503213_goal_line | 西甲 | 2026-12-02T18:00:00+00:00 | 皇家社会 | 皇家马德里 | goal | total | 0 | over | 3.75 | -0.9642761508106492 | 焦点观察 | {"match": "皇家社会 vs 皇家马德里", "main_reasons": ["主推模型评分 -0.964，对应焦点观察", "水位位置：高水侧（同… | 2026-12-02T11:15:04.015434+00:00 |  |
| prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_goal_line:under | 2026-12-02 | 2026-12-02T11:14:05.684349+00:00 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | early | 5Dollar-3480503213 | 3480503213_goal_line | 西甲 | 2026-12-02T18:00:00+00:00 | 皇家社会 | 皇家马德里 | goal | total | 0 | under | 3.75 | 0.6862879372662452 | 焦点观察 | {"match": "皇家社会 vs 皇家马德里", "main_reasons": ["主推模型评分 +0.686，对应焦点观察", "水位位置：低水侧（同… | 2026-12-02T11:15:04.015434+00:00 |  |
| prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap_half:… | 2026-12-02 | 2026-12-02T11:14:05.684349+00:00 | big5.closing_proxy_early.multi.v30_clean-v3.0.0 | prod | early | 5Dollar-3480503213 | 3480503213_asian_handicap_half | 西甲 | 2026-12-02T18:00:00+00:00 | 皇家社会 | 皇家马德里 | goal | hcap | 1 | home | 0.5 | -1.1400699537179744 | 焦点观察 | {"match": "皇家社会 vs 皇家马德里", "main_reasons": ["主推模型评分 -1.140，对应焦点观察", "水位位置：高水侧（同… | 2026-12-02T11:15:04.015434+00:00 |  |

#### 表 `v2_quotes`（table，3,000 行）

```sql
CREATE TABLE "v2_quotes" (
                quote_id TEXT PRIMARY KEY, forecast_id TEXT, snapshot_id TEXT, match_id TEXT, pair_id TEXT,
                market_key TEXT, side_tag TEXT, quote_source TEXT, bookmaker TEXT, quote_time_utc TEXT,
                hk_odds REAL, line REAL, alt_hk REAL, alt_line REAL,
                pool_tag TEXT CHECK(pool_tag IN ('real_main','real_alt_quote','derived_star')), created_at_utc TEXT,
                FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `quote_id` | TEXT | 0.0% | 3,000 | Top值: `1d62233d-6786-52f5-ae63-916…` (0.0%), `6344f765-d893-50d8-a779-e8f…` (0.0%), `19cb8b66-11ce-5e2a-b6e2-739…` (0.0%), `b4609c1e-5222-5ca6-849c-425…` (0.0%), `8b8958e6-4803-5b76-99a0-4e8…` (0.0%) |
| `forecast_id` | TEXT | 0.0% | 3,000 | Top值: `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%), `prod-v30-early-20261202:pro…` (0.0%) |
| `snapshot_id` | TEXT | 0.0% | 75 | min=111, p25=390, med=440, mean=492.56, p75=461, max=1,048 |
| `match_id` | TEXT | 0.0% | 52 | Top值: `5Dollar-2749312631` (2.7%), `5Dollar-1154879476` (2.7%), `5Dollar-1457759905` (2.7%), `5Dollar-2402810102` (2.7%), `5Dollar-26824400` (2.7%) |
| `pair_id` | TEXT | 0.0% | 1,040 | Top值: `2749312631_asian_handicap` (0.1%), `2749312631_goal_line` (0.1%), `2749312631_asian_handicap_h…` (0.1%), `2749312631_goal_line_half` (0.1%), `2749312631_corner_asian` (0.1%) |
| `market_key` | TEXT | 0.0% | 20 | Top值: `asian_handicap` (5.0%), `goal_line` (5.0%), `asian_handicap_half` (5.0%), `goal_line_half` (5.0%), `corner_asian` (5.0%) |
| `side_tag` | TEXT | 0.0% | 4 | Top值: `over` (37.5%), `under` (37.5%), `home` (12.5%), `away` (12.5%) |
| `quote_source` | TEXT | 0.0% | 75 | Top值: `赛前快照#119` (1.3%), `赛前快照#111` (1.3%), `赛前快照#113` (1.3%), `赛前快照#114` (1.3%), `赛前快照#112` (1.3%) |
| `bookmaker` | TEXT | 86.7% | 1 | Top值: `Bet365` (100.0%) |
| `quote_time_utc` | TEXT | 0.0% | 75 | 范围: 2026-12-02T11:01:05.307291+00:00 ~ 2026-12-06T11:51:03.725524+00:00 |
| `hk_odds` | REAL | 0.0% | 397 | min=0.594, p25=0.828, med=0.9, mean=0.9031, p75=0.975, max=1.338 |
| `line` | REAL | 0.0% | 52 | min=-5.5, p25=0.5, med=1.5, mean=2.1802, p75=3.25, max=11 |
| `alt_hk` | REAL | 100.0% | 0 | 全为空值 |
| `alt_line` | REAL | 100.0% | 0 | 全为空值 |
| `pool_tag` | TEXT | 0.0% | 2 | Top值: `real_main` (52.3%), `derived_star` (47.7%) |
| `created_at_utc` | TEXT | 0.0% | 5 | 范围: 2026-12-02T11:15:04.018434+00:00 ~ 2026-12-06T11:55:08.709562+00:00 |

**前 5 行样例**

| quote_id | forecast_id | snapshot_id | match_id | pair_id | market_key | side_tag | quote_source | bookmaker | quote_time_utc | hk_odds | line | alt_hk | alt_line | pool_tag | created_at_utc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1d62233d-6786-52f5-ae63-9161446380c5 | prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap:home | 119 | 5Dollar-3480503213 | 3480503213_asian_handicap | asian_handicap | home | 赛前快照#119 | Bet365 | 2026-12-02T11:01:23.731982+00:00 | 0.875 | 1.5 |  |  | real_main | 2026-12-02T11:15:04.018434+00:00 |
| 6344f765-d893-50d8-a779-e8f861358308 | prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap:away | 119 | 5Dollar-3480503213 | 3480503213_asian_handicap | asian_handicap | away | 赛前快照#119 | Bet365 | 2026-12-02T11:01:23.731982+00:00 | 0.975 | -1.5 |  |  | real_main | 2026-12-02T11:15:04.018434+00:00 |
| 19cb8b66-11ce-5e2a-b6e2-739988d0e8c8 | prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_goal_line:over | 119 | 5Dollar-3480503213 | 3480503213_goal_line | goal_line | over | 赛前快照#119 | Bet365 | 2026-12-02T11:01:23.731982+00:00 | 0.95 | 3.75 |  |  | real_main | 2026-12-02T11:15:04.018434+00:00 |
| b4609c1e-5222-5ca6-849c-4259303f4bfd | prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_goal_line:under | 119 | 5Dollar-3480503213 | 3480503213_goal_line | goal_line | under | 赛前快照#119 | Bet365 | 2026-12-02T11:01:23.731982+00:00 | 0.9 | 3.75 |  |  | real_main | 2026-12-02T11:15:04.018434+00:00 |
| 8b8958e6-4803-5b76-99a0-4e8586e5e753 | prod-v30-early-20261202:prod:5Dollar-3480503213:3480503213_asian_handicap_half:… | 119 | 5Dollar-3480503213 | 3480503213_asian_handicap_half | asian_handicap_half | home | 赛前快照#119 | Bet365 | 2026-12-02T11:01:23.731982+00:00 | 1.025 | 0.5 |  |  | real_main | 2026-12-02T11:15:04.018434+00:00 |

#### 表 `v2_settlements`（table，24 行）

```sql
CREATE TABLE v2_settlements (
      decision_id TEXT PRIMARY KEY, settled_at_utc TEXT, match_id TEXT, actual_home_score REAL, actual_away_score REAL,
      actual_metric_value REAL, unit REAL CHECK(unit IN (1,0.5,0,-0.5,-1)), real_pnl_u REAL,
      outcome_label TEXT CHECK(outcome_label IN ('full_win','half_win','push','half_loss','full_loss')),
      is_unbeaten INTEGER CHECK(is_unbeaten IN (0,1)), is_profit INTEGER CHECK(is_profit IN (0,1)),
      FOREIGN KEY(decision_id) REFERENCES v2_decisions(decision_id))
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `decision_id` | TEXT | 0.0% | 24 | Top值: `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%), `2026-12-02:prod:dec:5Dollar…` (4.2%) |
| `settled_at_utc` | TEXT | 0.0% | 22 | 范围: 2026-12-04T08:59:11.446418+00:00 ~ 2026-12-06T23:00:53.191092+00:00 |
| `match_id` | TEXT | 0.0% | 24 | Top值: `5Dollar-3655596721` (4.2%), `5Dollar-1776580751` (4.2%), `5Dollar-1014416005` (4.2%), `5Dollar-3433960992` (4.2%), `5Dollar-656093763` (4.2%) |
| `actual_home_score` | REAL | 0.0% | 6 | min=0, p25=1, med=1, mean=1.5833, p75=2, max=5 |
| `actual_away_score` | REAL | 0.0% | 4 | min=0, p25=0, med=1, mean=0.9583, p75=1, max=6 |
| `actual_metric_value` | REAL | 0.0% | 9 | min=0, p25=1.75, med=2.5, mean=3.2917, p75=4, max=12 |
| `unit` | REAL | 0.0% | 4 | min=-1, p25=-1, med=1, mean=0.1458, p75=1, max=1 |
| `real_pnl_u` | REAL | 0.0% | 13 | min=-1, p25=-1, med=0.775, mean=0.0496, p75=0.816, max=0.928 |
| `outcome_label` | TEXT | 0.0% | 4 | 范围: full_loss ~ push |
| `is_unbeaten` | INTEGER | 0.0% | 2 | min=0, p25=0, med=1, mean=0.5833, p75=1, max=1 |
| `is_profit` | INTEGER | 0.0% | 2 | min=0, p25=0, med=1, mean=0.5417, p75=1, max=1 |

**前 5 行样例**

| decision_id | settled_at_utc | match_id | actual_home_score | actual_away_score | actual_metric_value | unit | real_pnl_u | outcome_label | is_unbeaten | is_profit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02:prod:dec:5Dollar-3655596721:3655596721_home_card_ft:over | 2026-12-04T08:59:11.446418+00:00 | 5Dollar-3655596721 | 0.0 | 0.0 | 1.0 | -1.0 | -1.0 | full_loss | 0 | 0 |
| 2026-12-02:prod:dec:5Dollar-1776580751:1776580751_home_card_ft:over | 2026-12-04T08:59:11.447942+00:00 | 5Dollar-1776580751 | 2.0 | 1.0 | 3.0 | 1.0 | 0.813 | full_win | 1 | 1 |
| 2026-12-02:prod:dec:5Dollar-1014416005:1014416005_card_line:over | 2026-12-04T08:59:11.448359+00:00 | 5Dollar-1014416005 | 1.0 | 1.0 | 3.0 | -1.0 | -1.0 | full_loss | 0 | 0 |
| 2026-12-02:prod:dec:5Dollar-3433960992:3433960992_home_card_ft:over | 2026-12-04T08:59:11.448726+00:00 | 5Dollar-3433960992 | 1.0 | 1.0 | 3.0 | 1.0 | 0.793 | full_win | 1 | 1 |
| 2026-12-02:prod:dec:5Dollar-656093763:656093763_home_corner_ft:over | 2026-12-04T08:59:11.448726+00:00 | 5Dollar-656093763 | 2.0 | 1.0 | 12.0 | 1.0 | 0.856 | full_win | 1 | 1 |

#### 表 `web_odds_5d`（table，6,940 行）

```sql
CREATE TABLE web_odds_5d (
            fixture_id INTEGER PRIMARY KEY,
            league TEXT,
            season TEXT,
            kickoff_utc TEXT,
            home_team TEXT,
            away_team TEXT,
            fd_match_id TEXT,
            espn_id TEXT,
            score_json TEXT,
            bet365_json TEXT,
            estimated_half_json TEXT,
            source_url TEXT,
            fetched_at TEXT
        , events_json TEXT)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `fixture_id` | INTEGER | 0.0% | 6,940 | min=277,168, p25=1.043e+09, med=2.117e+09, mean=2.124e+09, p75=3.193e+09, max=4.295e+09 |
| `league` | TEXT | 0.0% | 11 | Top值: `英超` (14.1%), `意甲` (13.4%), `西甲` (11.9%), `德甲` (11.5%), `法甲` (10.6%) |
| `season` | TEXT | 0.0% | 6 | Top值: `24/25` (26.8%), `23/24` (24.2%), `22/23` (23.1%), `25/26` (10.6%), `2025-26` (8.2%) |
| `kickoff_utc` | TEXT | 0.0% | 4,363 | 范围: 2022-07-15T18:30:00+00:00 ~ 2026-11-25T20:00:00+00:00 |
| `home_team` | TEXT | 0.0% | 211 | Top值: `Wolverhampton` (0.9%), `West Ham` (0.9%), `Girona` (0.8%), `Nottm Forest` (0.8%), `Fiorentina` (0.8%) |
| `away_team` | TEXT | 0.0% | 211 | Top值: `West Ham` (0.9%), `Wolverhampton` (0.9%), `Mallorca` (0.8%), `Nottm Forest` (0.8%), `Bournemouth` (0.8%) |
| `fd_match_id` | TEXT | 0.0% | 6,940 | Top值: `FD-2526-E1:2025-11-25:Hull:…` (0.0%), `FD-2223-I1:2023-02-26:Bolog…` (0.0%), `FD-2526-D2:2025-11-22:Fortu…` (0.0%), `FD-2627-F2:2026-10-09:Montp…` (0.0%), `FD-2425-SP1:2025-05-25:Vill…` (0.0%) |
| `espn_id` | TEXT | 1.0% | 6,868 | min=637,195, p25=671,194.5, med=704,571.5, mean=2.937e+07, p75=736,864.25, max=4.019e+08 |
| `score_json` | TEXT | 0.0% | 6,924 | Top值: `{"home_goals": 0, "away_goa…` (0.0%), `{"home_goals": 2, "away_goa…` (0.0%), `{"home_goals": 0, "away_goa…` (0.0%), `{"home_goals": 0, "away_goa…` (0.0%), `{"home_goals": 0, "away_goa…` (0.0%) |
| `bet365_json` | TEXT | 0.0% | 6,934 | Top值: `{"1x2": {"opening": null, "…` (0.1%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%), `{"1x2": {"opening": {"home"…` (0.0%) |
| `estimated_half_json` | TEXT | 0.0% | 114 | Top值: `{"is_estimated_half": true,…` (11.6%), `{"is_estimated_half": true,…` (8.0%), `{"is_estimated_half": true,…` (7.0%), `{"is_estimated_half": true,…` (6.1%), `{"is_estimated_half": true,…` (5.6%) |
| `source_url` | TEXT | 0.0% | 6,940 | Top值: `https://5dollarfootballapi.…` (0.0%), `https://5dollarfootballapi.…` (0.0%), `https://5dollarfootballapi.…` (0.0%), `https://5dollarfootballapi.…` (0.0%), `https://5dollarfootballapi.…` (0.0%) |
| `fetched_at` | TEXT | 0.0% | 6,940 | Top值: `2026-11-27T03:59:15.014328+…` (0.0%), `2026-11-26T11:52:21.466919+…` (0.0%), `2026-11-26T12:24:19.623999+…` (0.0%), `2026-11-26T15:53:08.039447+…` (0.0%), `2026-11-26T08:25:33.232331+…` (0.0%) |
| `events_json` | TEXT | 0.0% | 6,938 | Top值: `[]` (0.0%), `[{"type": "corner", "minute…` (0.0%), `[{"type": "corner", "minute…` (0.0%), `[{"type": "corner", "minute…` (0.0%), `[{"type": "yellow_card", "m…` (0.0%) |

**前 5 行样例**

| fixture_id | league | season | kickoff_utc | home_team | away_team | fd_match_id | espn_id | score_json | bet365_json | estimated_half_json | source_url | fetched_at | events_json |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 277168 | 英冠 | 25/26 | 2025-11-25T19:45:00+00:00 | Hull | Ipswich | FD-2526-E1:2025-11-25:Hull:Ipswich | 744796 | {"home_goals": 0, "away_goals": 2, "half_home_goals": 0, "half_away_goals": 0, … | {"1x2": {"opening": {"home": 3.5, "draw": 3.3, "away": 1.96}, "closing": {"home… | {"is_estimated_half": true, "asian_handicap_half": {"line": 0.25, "source_perio… | https://5dollarfootballapi.com/scores/277168 | 2026-11-27T03:59:15.014328+00:00 | [{"type": "corner", "minute": 1, "team": "away", "count": 1}, {"type": "corner"… |
| 895205 | 意甲 | 22/23 | 2023-02-26T11:30:00+00:00 | Bologna | Inter Milan | FD-2223-I1:2023-02-26:Bologna:Inter | 644847 | {"home_goals": 1, "away_goals": 0, "half_home_goals": 0, "half_away_goals": 0, … | {"1x2": {"opening": {"home": 5.25, "draw": 3.5, "away": 1.7}, "closing": {"home… | {"is_estimated_half": true, "asian_handicap_half": {"line": 0.25, "source_perio… | https://5dollarfootballapi.com/scores/895205 | 2026-11-26T11:52:21.466919+00:00 | [{"type": "corner", "minute": 17, "team": "away", "count": 1}, {"type": "corner… |
| 983835 | 德乙 | 25/26 | 2025-11-22T12:00:00+00:00 | Fortuna Dusseldorf | Magdeburg | FD-2526-D2:2025-11-22:Fortuna Dusseldorf:Magdeburg | 747138 | {"home_goals": 2, "away_goals": 1, "half_home_goals": 1, "half_away_goals": 0, … | {"1x2": {"opening": {"home": 2.3, "draw": 3.7, "away": 2.7}, "closing": {"home"… | {"is_estimated_half": true, "asian_handicap_half": {"line": -0.25, "source_peri… | https://5dollarfootballapi.com/scores/983835 | 2026-11-26T12:24:19.623999+00:00 | [{"type": "corner", "minute": 3, "team": "away", "count": 1}, {"type": "corner"… |
| 1077383 | 法乙 | 26/27 | 2026-10-09T18:00:00+00:00 | Montpellier | Grenoble | FD-2627-F2:2026-10-09:Montpellier:Grenoble | 401876733 | {"home_goals": 2, "away_goals": 0, "half_home_goals": 1, "half_away_goals": 0, … | {"1x2": {"opening": {"home": 1.62, "draw": 3.4, "away": 5.0}, "closing": {"home… | {"is_estimated_half": true, "asian_handicap_half": {"line": -0.25, "source_peri… | https://5dollarfootballapi.com/scores/1077383 | 2026-11-26T15:53:08.039447+00:00 | [{"type": "yellow_card", "minute": 4, "team": "away", "count": 1}, {"type": "co… |
| 2704381 | 西甲 | 24/25 | 2025-05-25T14:15:00+00:00 | Villarreal | Sevilla | FD-2425-SP1:2025-05-25:Villarreal:Sevilla | 705031 | {"home_goals": 4, "away_goals": 2, "half_home_goals": 3, "half_away_goals": 1, … | {"1x2": {"opening": {"home": 1.5, "draw": 4.75, "away": 5.5}, "closing": {"home… | {"is_estimated_half": true, "asian_handicap_half": {"line": -0.25, "source_peri… | https://5dollarfootballapi.com/scores/2704381 | 2026-11-26T08:25:33.232331+00:00 | [{"type": "goal", "minute": 4, "team": "home", "count": 1}, {"type": "goal", "m… |

### `data/jingcai_lottery.sqlite3`

- **文件大小**：111.73 MB | **表/视图数**：10 | **总行数(表)**：258,845 | **更新时间**：2026-12-11 01:25:36

| 表/视图名 | 类型 | 行数 | 列数 | 主键 |
| --- | --- | --- | --- | --- |
| `jc_extra_odds_raw` | table | 5,806 | 9 | `match_id` |
| `jc_matches` | table | 19,249 | 41 | `match_id` |
| `jc_odds_history` | table | 184,902 | 11 | `match_id`, `pool_code`, `update_time_bjt`, `seq_idx` |
| `jc_onsale_snapshots` | table | 35 | 33 | `snapshot_time_bjt`, `match_id` |
| `jc_ttg_history` | table | 20,503 | 11 | `match_id`, `seq_idx` |
| `lottery_fixture_bridge` | table | 15,765 | 10 | `source_type`, `source_key` |
| `zc_issue_matches` | table | 11,704 | 14 | `draw_num`, `match_num` |
| `zc_issues` | table | 836 | 19 | `draw_num` |
| `zc_onsale_issues` | table | 3 | 6 | `draw_num` |
| `zc_onsale_matches` | table | 42 | 12 | `draw_num`, `match_num` |

#### 表 `jc_extra_odds_raw`（table，5,806 行）

```sql
CREATE TABLE jc_extra_odds_raw (
            match_id INTEGER PRIMARY KEY,
            ttg_count INTEGER NOT NULL,
            hafu_count INTEGER NOT NULL,
            crs_count INTEGER NOT NULL,
            ttg_list_json TEXT,
            hafu_list_json TEXT,
            crs_list_json TEXT,
            single_list_json TEXT,
            fetched_at TEXT NOT NULL
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | INTEGER | 0.0% | 5,806 | min=1.014e+06, p25=1.022e+06, med=1.029e+06, mean=1.483e+06, p75=2.036e+06, max=2.043e+06 |
| `ttg_count` | INTEGER | 0.0% | 16 | min=0, p25=2, med=3, mean=3.5313, p75=5, max=16 |
| `hafu_count` | INTEGER | 0.0% | 15 | min=0, p25=2, med=3, mean=3.3178, p75=4, max=16 |
| `crs_count` | INTEGER | 0.0% | 12 | min=0, p25=2, med=3, mean=2.8119, p75=4, max=11 |
| `ttg_list_json` | TEXT | 0.0% | 5,798 | Top值: `[]` (0.2%), `[{"s3":"3.70","s4":"3.85","…` (0.0%), `[{"s3":"3.65","s4":"5.50","…` (0.0%), `[{"s3":"3.55","s4":"4.50","…` (0.0%), `[{"s3":"3.50","s4":"4.30","…` (0.0%) |
| `hafu_list_json` | TEXT | 0.0% | 5,797 | Top值: `[]` (0.2%), `[{"aa":"4.70","dd":"5.20","…` (0.0%), `[{"aa":"1.95","dd":"9.65","…` (0.0%), `[{"aa":"2.60","dd":"5.30","…` (0.0%), `[{"aa":"17.00","dd":"8.00",…` (0.0%) |
| `crs_list_json` | TEXT | 0.0% | 5,798 | Top值: `[]` (0.2%), `[{"s05s00":"250.0","s-1sd":…` (0.0%), `[{"s05s00":"600.0","s-1sd":…` (0.0%), `[{"s05s00":"24.00","s-1sd":…` (0.0%), `[{"s05s00":"1000","s-1sd":"…` (0.0%) |
| `single_list_json` | TEXT | 0.0% | 98 | Top值: `[{"single":0,"poolCode":"HH…` (44.0%), `[{"single":0,"poolCode":"HH…` (13.8%), `[{"single":0,"poolCode":"HA…` (6.8%), `[{"single":0,"poolCode":"HH…` (3.2%), `[{"single":1,"poolCode":"HA…` (2.4%) |
| `fetched_at` | TEXT | 0.0% | 118 | Top值: `2026-12-10 01:26:57` (0.9%), `2026-12-10 01:26:51` (0.9%), `2026-12-10 01:26:45` (0.9%), `2026-12-10 01:26:39` (0.9%), `2026-12-10 01:26:33` (0.9%) |

**前 5 行样例**

| match_id | ttg_count | hafu_count | crs_count | ttg_list_json | hafu_list_json | crs_list_json | single_list_json | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1014139 | 2 | 2 | 2 | [{"s3":"3.70","s4":"3.85","updateDate":"2022-08-04","s5":"6.00","s6f":"0","s6":… | [{"aa":"1.95","dd":"9.65","hh":"8.25","updateDate":"2022-08-04","adf":"0","ad":… | [{"s05s00":"250.0","s-1sd":"60.00","s02s00f":"0","s-1sh":"40.00","s01s00":"30.0… | [{"single":1,"poolCode":"HAFU"},{"single":1,"poolCode":"CRS"},{"single":1,"pool… | 2026-12-10 01:26:58 |
| 1014141 | 6 | 5 | 4 | [{"s3":"3.65","s4":"5.50","updateDate":"2022-08-04","s5":"10.00","s6f":"0","s6"… | [{"aa":"2.60","dd":"5.30","hh":"7.00","updateDate":"2022-08-04","adf":"0","ad":… | [{"s05s00":"600.0","s-1sd":"200.0","s02s00f":"0","s-1sh":"125.0","s01s00":"13.0… | [{"single":1,"poolCode":"HAFU"},{"single":1,"poolCode":"CRS"},{"single":1,"pool… | 2026-12-10 01:26:57 |
| 1014144 | 5 | 3 | 1 | [{"s3":"3.55","s4":"4.50","updateDate":"2022-08-04","s5":"7.50","s6f":"0","s6":… | [{"aa":"17.00","dd":"8.00","hh":"1.68","updateDate":"2022-08-04","adf":"0","ad"… | [{"s05s00":"24.00","s-1sd":"250.0","s02s00f":"0","s-1sh":"20.00","s01s00":"6.20… | [{"single":1,"poolCode":"HAFU"},{"single":1,"poolCode":"CRS"},{"single":1,"pool… | 2026-12-10 01:26:57 |
| 1014160 | 5 | 4 | 4 | [{"s3":"3.50","s4":"4.30","updateDate":"2022-08-05","s5":"7.00","s6f":"0","s6":… | [{"aa":"1.70","dd":"9.00","hh":"14.00","updateDate":"2022-08-05","adf":"0","ad"… | [{"s05s00":"1000","s-1sd":"175.0","s02s00f":"0","s-1sh":"150.0","s01s00":"24.00… | [{"single":0,"poolCode":"HAD"},{"single":0,"poolCode":"HHAD"},{"single":1,"pool… | 2026-12-10 01:26:57 |
| 1014165 | 1 | 2 | 1 | [{"s3":"3.50","s4":"5.10","updateDate":"2022-08-05","s5":"9.25","s6f":"0","s6":… | [{"aa":"3.45","dd":"5.10","hh":"5.00","updateDate":"2022-08-05","adf":"0","ad":… | [{"s05s00":"250.0","s-1sd":"150.0","s02s00f":"0","s-1sh":"70.00","s01s00":"9.75… | [{"single":0,"poolCode":"HAD"},{"single":0,"poolCode":"HHAD"},{"single":1,"pool… | 2026-12-10 01:26:57 |

#### 表 `jc_matches`（table，19,249 行）

```sql
CREATE TABLE jc_matches (
    match_id            INTEGER PRIMARY KEY,
    match_date          TEXT NOT NULL,
    match_num           TEXT,
    match_num_str       TEXT,
    league_id           INTEGER,
    league_name         TEXT,
    league_abbr         TEXT,
    home_team_id        INTEGER,
    home_team           TEXT,
    home_team_all       TEXT,
    away_team_id        INTEGER,
    away_team           TEXT,
    away_team_all       TEXT,
    goal_line           INTEGER,
    betting_single_raw  INTEGER,
    betting_single_had  INTEGER,
    betting_single_hhad INTEGER,
    half_score          TEXT,
    full_score          TEXT,
    home_goals          INTEGER,
    away_goals          INTEGER,
    win_flag            TEXT,
    pool_status         TEXT,
    is_cancel           INTEGER DEFAULT 0,
    opening_had_h       REAL,
    opening_had_d       REAL,
    opening_had_a       REAL,
    closing_had_h       REAL,
    closing_had_d       REAL,
    closing_had_a       REAL,
    opening_hhad_h      REAL,
    opening_hhad_d      REAL,
    opening_hhad_a      REAL,
    closing_hhad_h      REAL,
    closing_hhad_d      REAL,
    closing_hhad_a      REAL,
    result_list_json    TEXT,
    raw_list_json       TEXT,
    odds_fetched        INTEGER DEFAULT 0,
    odds_fetched_at     TEXT,
    updated_at          TEXT NOT NULL
)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | INTEGER | 0.0% | 19,249 | min=1.014e+06, p25=1.021e+06, med=1.028e+06, mean=1.476e+06, p75=2.035e+06, max=2.043e+06 |
| `match_date` | TEXT | 0.0% | 1,521 | 范围: 2022-07-01 ~ 2026-12-03 |
| `match_num` | TEXT | 0.0% | 679 | min=1,001, p25=4,001, med=6,008, mean=5,076.2067, p75=7,002, max=7,218 |
| `match_num_str` | TEXT | 0.0% | 679 | Top值: `周日001` (1.1%), `周六002` (1.0%), `周六003` (1.0%), `周六004` (1.0%), `周六005` (1.0%) |
| `league_id` | INTEGER | 0.0% | 76 | min=0, p25=28, med=42, mean=56,041.0768, p75=62, max=2.071e+06 |
| `league_name` | TEXT | 0.0% | 78 | Top值: `英格兰超级联赛` (7.5%), `意大利甲级联赛` (6.8%), `西班牙甲级联赛` (6.6%), `德国甲级联赛` (5.3%), `英格兰冠军联赛` (5.0%) |
| `league_abbr` | TEXT | 0.0% | 78 | Top值: `英超` (7.5%), `意甲` (6.8%), `西甲` (6.6%), `德甲` (5.3%), `英冠` (5.0%) |
| `home_team_id` | INTEGER | 0.0% | 1,033 | min=1, p25=146, med=438, mean=37,020.4628, p75=937, max=2.079e+06 |
| `home_team` | TEXT | 0.0% | 1,033 | Top值: `皇马` (0.6%), `曼城` (0.6%), `利物浦` (0.6%), `曼联` (0.6%), `阿森纳` (0.6%) |
| `home_team_all` | TEXT | 0.0% | 1,033 | Top值: `皇家马德里` (0.6%), `曼彻斯特城` (0.6%), `利物浦` (0.6%), `曼彻斯特联` (0.6%), `阿森纳` (0.6%) |
| `away_team_id` | INTEGER | 0.0% | 1,049 | min=1, p25=147, med=448, mean=37,841.8143, p75=959, max=2.074e+06 |
| `away_team` | TEXT | 0.0% | 1,049 | Top值: `曼城` (0.6%), `利物浦` (0.6%), `切尔西` (0.6%), `国际米兰` (0.6%), `阿森纳` (0.6%) |
| `away_team_all` | TEXT | 0.0% | 1,049 | Top值: `曼彻斯特城` (0.6%), `利物浦` (0.6%), `切尔西` (0.6%), `国际米兰` (0.6%), `阿森纳` (0.6%) |
| `goal_line` | INTEGER | 0.2% | 11 | min=-7, p25=-1, med=-1, mean=-0.4017, p75=1, max=5 |
| `betting_single_raw` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.1566, p75=0, max=1 |
| `betting_single_had` | INTEGER | 4.8% | 2 | min=0, p25=0, med=0, mean=0.1596, p75=0, max=1 |
| `betting_single_hhad` | INTEGER | 0.2% | 2 | min=0, p25=0, med=0, mean=0.0047, p75=0, max=1 |
| `half_score` | TEXT | 0.7% | 33 | Top值: `0:0` (28.5%), `1:0` (19.7%), `0:1` (15.6%), `1:1` (10.5%), `2:0` (7.4%) |
| `full_score` | TEXT | 0.0% | 67 | Top值: `1:1` (11.1%), `1:0` (9.2%), `2:1` (8.8%), `0:1` (7.2%), `1:2` (7.1%) |
| `home_goals` | INTEGER | 0.7% | 12 | min=0, p25=1, med=1, mean=1.5937, p75=2, max=14 |
| `away_goals` | INTEGER | 0.7% | 10 | min=0, p25=0, med=1, mean=1.2612, p75=2, max=9 |
| `win_flag` | TEXT | 5.2% | 3 | Top值: `H` (43.3%), `A` (31.7%), `D` (25.1%) |
| `pool_status` | TEXT | 4.8% | 3 | Top值: `Payout` (99.6%), `Refund` (0.4%), `OddsIn` (0.0%) |
| `is_cancel` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0023, p75=0, max=1 |
| `opening_had_h` | REAL | 4.8% | 432 | min=1.1, p25=1.59, med=2.05, mean=2.5215, p75=2.82, max=14.5 |
| `opening_had_d` | REAL | 4.8% | 269 | min=2, p25=3.2, med=3.5, mean=3.687, p75=3.93, max=7.5 |
| `opening_had_a` | REAL | 4.8% | 492 | min=1.1, p25=2.14, med=3, mean=3.6438, p75=4.4, max=18 |
| `closing_had_h` | REAL | 4.8% | 500 | min=1.02, p25=1.56, med=2.05, mean=2.5764, p75=2.95, max=18 |
| `closing_had_d` | REAL | 4.8% | 298 | min=1.94, p25=3.18, med=3.5, mean=3.7267, p75=4, max=9.65 |
| `closing_had_a` | REAL | 4.8% | 541 | min=1.04, p25=2.09, med=3.04, mean=3.7218, p75=4.6, max=22 |
| `opening_hhad_h` | REAL | 0.2% | 361 | min=1.31, p25=1.91, med=2.6, mean=2.8966, p75=3.7, max=7.5 |
| `opening_hhad_d` | REAL | 0.2% | 144 | min=2.85, p25=3.45, med=3.65, mean=3.684, p75=3.9, max=5.8 |
| `opening_hhad_a` | REAL | 0.2% | 364 | min=1.3, p25=1.72, med=2.15, mean=2.5468, p75=3, max=7.4 |
| `closing_hhad_h` | REAL | 0.2% | 443 | min=1.21, p25=1.9, med=2.6, mean=2.9367, p75=3.75, max=9.75 |
| `closing_hhad_d` | REAL | 0.2% | 206 | min=2.7, p25=3.4, med=3.65, mean=3.6667, p75=3.9, max=7.2 |
| `closing_hhad_a` | REAL | 0.2% | 418 | min=1.16, p25=1.7, med=2.18, mean=2.5597, p75=3.05, max=9 |
| `result_list_json` | TEXT | 0.0% | 19,122 | Top值: `[]` (0.7%), `[{"code":"HHAD","combinatio…` (0.0%), `[{"code":"HAFU","combinatio…` (0.0%), `[{"code":"HHAD","combinatio…` (0.0%), `[{"code":"HHAD","combinatio…` (0.0%) |
| `raw_list_json` | TEXT | 0.0% | 19,249 | Top值: `{"a":"4.00","allAwayTeam":"…` (0.0%), `{"a":"","allAwayTeam":"奥斯汀F…` (0.0%), `{"a":"4.65","allAwayTeam":"…` (0.0%), `{"a":"3.90","allAwayTeam":"…` (0.0%), `{"a":"1.23","allAwayTeam":"…` (0.0%) |
| `odds_fetched` | INTEGER | 0.0% | 1 | min=1, p25=1, med=1, mean=1, p75=1, max=1 |
| `odds_fetched_at` | TEXT | 0.0% | 386 | Top值: `2026-12-03T07:31:12+00:00` (0.3%), `2026-12-03T07:31:24+00:00` (0.3%), `2026-12-03T07:31:36+00:00` (0.3%), `2026-12-03T07:31:49+00:00` (0.3%), `2026-12-03T07:32:04+00:00` (0.3%) |
| `updated_at` | TEXT | 0.0% | 386 | 范围: 2026-12-03T06:54:11+00:00 ~ 2026-12-03T08:15:41+00:00 |

**前 5 行样例**

| match_id | match_date | match_num | match_num_str | league_id | league_name | league_abbr | home_team_id | home_team | home_team_all | away_team_id | away_team | away_team_all | goal_line | betting_single_raw | betting_single_had | betting_single_hhad | half_score | full_score | home_goals | away_goals | win_flag | pool_status | is_cancel | opening_had_h | opening_had_d | opening_had_a | closing_had_h | closing_had_d | closing_had_a | opening_hhad_h | opening_hhad_d | opening_hhad_a | closing_hhad_h | closing_hhad_d | closing_hhad_a | result_list_json | raw_list_json | odds_fetched | odds_fetched_at | updated_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1013550 | 2022-07-01 | 4001 | 周四001 | 7 | 巴西杯 | 巴西杯 | 1559 | 米美洲 | 米内罗美洲 | 566 | 博塔弗戈 | 博塔弗戈 | -1 | 0 | 0 | 0 | 2:0 | 3:0 | 3 | 0 | H | Payout | 0 | 1.81 | 2.97 | 4.0 | 1.81 | 2.97 | 4.0 | 3.82 | 3.35 | 1.73 | 3.82 | 3.35 | 1.73 | [{"code":"HHAD","combination":"H","combinationDesc":"(-1)胜","goalLine":"-1","li… | {"a":"4.00","allAwayTeam":"博塔弗戈","allHomeTeam":"米内罗美洲","awayTeam":"博塔弗戈","awayT… | 1 | 2026-12-03T07:31:12+00:00 | 2026-12-03T07:31:12+00:00 |
| 1013551 | 2022-07-01 | 4002 | 周四002 | 50 | 美国职业大联盟 | 美职 | 1034472 | 夏洛特FC | 夏洛特FC | 1026677 | 奥斯汀FC | 奥斯汀FC |  | 0 |  |  |  | 取消 |  |  |  |  | 1 |  |  |  |  |  |  |  |  |  |  |  |  | [] | {"a":"","allAwayTeam":"奥斯汀FC","allHomeTeam":"夏洛特FC","awayTeam":"奥斯汀FC","awayTea… | 1 | 2026-12-03T07:31:12+00:00 | 2026-12-03T07:31:12+00:00 |
| 1013552 | 2022-07-01 | 4003 | 周四003 | 50 | 美国职业大联盟 | 美职 | 912 | 纽约红牛 | 纽约红牛 | 2472 | 亚特联 | 亚特兰大联 | -1 | 0 | 0 | 0 | 0:0 | 2:1 | 2 | 1 | H | Payout | 0 | 1.59 | 3.6 | 4.3 | 1.51 | 3.81 | 4.65 | 2.72 | 3.65 | 2.01 | 2.68 | 3.4 | 2.12 | [{"code":"HAFU","combination":"D:H","combinationDesc":"平胜","goalLine":"","lineS… | {"a":"4.65","allAwayTeam":"亚特兰大联","allHomeTeam":"纽约红牛","awayTeam":"亚特联","awayTe… | 1 | 2026-12-03T07:31:12+00:00 | 2026-12-03T07:31:12+00:00 |
| 1013553 | 2022-07-01 | 4004 | 周四004 | 49 | 南美解放者杯 | 解放者杯 | 573 | 福塔雷萨 | 福塔雷萨 | 795 | 拉普大学 | 拉普拉塔大学生 | -1 | 0 | 0 | 0 | 0:0 | 1:1 | 1 | 1 | D | Payout | 0 | 1.77 | 3.05 | 4.05 | 1.82 | 3.0 | 3.9 | 3.65 | 3.3 | 1.78 | 3.85 | 3.4 | 1.71 | [{"code":"HHAD","combination":"A","combinationDesc":"(-1)负","goalLine":"-1","li… | {"a":"3.90","allAwayTeam":"拉普拉塔大学生","allHomeTeam":"福塔雷萨","awayTeam":"拉普大学","awa… | 1 | 2026-12-03T07:31:12+00:00 | 2026-12-03T07:31:12+00:00 |
| 1013564 | 2022-07-02 | 5001 | 周五001 | 58 | 瑞典超级联赛 | 瑞超 | 598 | 松兹瓦尔 | 松兹瓦尔 | 606 | 马尔默 | 马尔默 | 1 | 0 | 0 | 0 | 2:1 | 2:1 | 2 | 1 | H | Payout | 0 | 8.0 | 5.0 | 1.23 | 8.0 | 5.0 | 1.23 | 3.15 | 3.5 | 1.88 | 3.2 | 3.5 | 1.85 | [{"code":"HHAD","combination":"H","combinationDesc":"(+1)胜","goalLine":"+1","li… | {"a":"1.23","allAwayTeam":"马尔默","allHomeTeam":"松兹瓦尔","awayTeam":"马尔默","awayTeam… | 1 | 2026-12-03T07:31:12+00:00 | 2026-12-03T07:31:12+00:00 |

#### 表 `jc_odds_history`（table，184,902 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE jc_odds_history (
    match_id        INTEGER NOT NULL,
    pool_code       TEXT NOT NULL,
    update_time_bjt TEXT NOT NULL,
    seq_idx         INTEGER NOT NULL DEFAULT 0,
    goal_line       INTEGER,
    h               REAL,
    d               REAL,
    a               REAL,
    hf              INTEGER,
    df              INTEGER,
    af              INTEGER,
    PRIMARY KEY (match_id, pool_code, update_time_bjt, seq_idx),
    FOREIGN KEY (match_id) REFERENCES jc_matches(match_id) ON DELETE CASCADE
)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | INTEGER | 0.0% | 2,248 | min=1.014e+06, p25=1.017e+06, med=1.021e+06, mean=1.02e+06, p75=1.023e+06, max=1.026e+06 |
| `pool_code` | TEXT | 0.0% | 2 | Top值: `HHAD` (52.0%), `HAD` (48.0%) |
| `update_time_bjt` | TEXT | 0.0% | 15,852 | 范围: 2022-08-04 14:34:43 ~ 2024-06-02 22:54:48 |
| `seq_idx` | INTEGER | 0.0% | 16 | min=0, p25=1, med=2, mean=2.2721, p75=3, max=15 |
| `goal_line` | INTEGER | 0.0% | 8 | min=-4, p25=-1, med=0, mean=-0.1753, p75=0, max=3 |
| `h` | REAL | 0.0% | 458 | min=1.07, p25=1.75, med=2.3, mean=2.7135, p75=3.3, max=12.6 |
| `d` | REAL | 0.0% | 233 | min=2.48, p25=3.3, med=3.6, mean=3.6888, p75=3.9, max=7.3 |
| `a` | REAL | 0.0% | 473 | min=1.09, p25=1.83, med=2.47, mean=3.0384, p75=3.6, max=15 |
| `hf` | INTEGER | 0.0% | 3 | min=-1, p25=-1, med=0, mean=0.0614, p75=1, max=1 |
| `df` | INTEGER | 0.0% | 3 | min=-1, p25=-1, med=0, mean=-0.0307, p75=0, max=1 |
| `af` | INTEGER | 0.0% | 3 | min=-1, p25=-1, med=0, mean=0.0065, p75=1, max=1 |

**前 5 行样例**

| match_id | pool_code | update_time_bjt | seq_idx | goal_line | h | d | a | hf | df | af |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1014139 | HAD | 2022-08-04 14:34:43 | 0 | 0 | 5.25 | 4.6 | 1.37 | 0 | 0 | 0 |
| 1014139 | HHAD | 2022-08-04 14:34:43 | 0 | 1 | 2.55 | 3.9 | 2.04 | 0 | 0 | 0 |
| 1014141 | HAD | 2022-08-04 14:34:43 | 0 | 0 | 4.2 | 3.4 | 1.65 | 0 | 0 | 0 |
| 1014141 | HAD | 2022-08-05 11:25:12 | 1 | 0 | 4.3 | 3.45 | 1.62 | 1 | 1 | -1 |
| 1014141 | HAD | 2022-08-05 13:39:36 | 2 | 0 | 4.45 | 3.5 | 1.59 | 1 | 1 | -1 |

#### 表 `jc_onsale_snapshots`（table，35 行）

```sql
CREATE TABLE jc_onsale_snapshots (
            snapshot_time_bjt TEXT NOT NULL,
            match_id INTEGER NOT NULL,
            business_date TEXT,
            match_num_str TEXT,
            match_date TEXT,
            match_time TEXT,
            league_abbr TEXT,
            league_name TEXT,
            home_team TEXT,
            away_team TEXT,
            sell_status TEXT,
            had_h REAL, had_d REAL, had_a REAL,
            hhad_goal_line TEXT,
            hhad_h REAL, hhad_d REAL, hhad_a REAL,
            ttg_s0 REAL, ttg_s1 REAL, ttg_s2 REAL, ttg_s3 REAL,
            ttg_s4 REAL, ttg_s5 REAL, ttg_s6 REAL, ttg_s7 REAL,
            single_had INTEGER,
            single_hhad INTEGER,
            single_ttg INTEGER,
            single_flags_json TEXT,
            hafu_json TEXT,
            crs_json TEXT,
            vote_json TEXT,
            PRIMARY KEY (snapshot_time_bjt, match_id)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `snapshot_time_bjt` | TEXT | 0.0% | 2 | 范围: 2026-12-10 01:22:03 ~ 2026-12-11 01:25:35 |
| `match_id` | INTEGER | 0.0% | 27 | min=2.043e+06, p25=2.043e+06, med=2.043e+06, mean=2.043e+06, p75=2.043e+06, max=2.043e+06 |
| `business_date` | TEXT | 0.0% | 3 | 范围: 2026-12-09 ~ 2026-12-11 |
| `match_num_str` | TEXT | 0.0% | 27 | Top值: `周四001` (5.7%), `周四002` (5.7%), `周四003` (5.7%), `周四004` (5.7%), `周四006` (5.7%) |
| `match_date` | TEXT | 0.0% | 3 | 范围: 2026-12-10 ~ 2026-12-12 |
| `match_time` | TEXT | 0.0% | 7 | 范围: 01:30:00 ~ 18:45:00 |
| `league_abbr` | TEXT | 0.0% | 10 | Top值: `欧罗巴` (45.7%), `欧冠` (20.0%), `英冠` (8.6%), `欧协联` (5.7%), `澳超` (5.7%) |
| `league_name` | TEXT | 0.0% | 10 | Top值: `欧罗巴联赛` (45.7%), `欧洲冠军联赛` (20.0%), `英格兰冠军联赛` (8.6%), `欧洲协会联赛` (5.7%), `澳大利亚超级联赛` (5.7%) |
| `home_team` | TEXT | 0.0% | 27 | Top值: `马赛` (5.7%), `比亚韦` (5.7%), `安德莱` (5.7%), `阿尔克马` (5.7%), `AC米兰` (5.7%) |
| `away_team` | TEXT | 0.0% | 27 | Top值: `塞尔塔` (5.7%), `水晶宫` (5.7%), `霍芬海姆` (5.7%), `格风暴` (5.7%), `桑德兰` (5.7%) |
| `sell_status` | TEXT | 0.0% | 1 | min=2, p25=2, med=2, mean=2, p75=2, max=2 |
| `had_h` | REAL | 5.7% | 32 | min=1.22, p25=1.57, med=2.34, mean=2.4139, p75=3.02, max=4.85 |
| `had_d` | REAL | 5.7% | 26 | min=2.91, p25=3.35, med=3.55, mean=3.7682, p75=4, max=5.35 |
| `had_a` | REAL | 5.7% | 31 | min=1.45, p25=1.95, med=2.41, mean=3.3209, p75=4.4, max=7.65 |
| `hhad_goal_line` | TEXT | 0.0% | 3 | min=-2, p25=-1, med=-1, mean=-0.2, p75=1, max=1 |
| `hhad_h` | REAL | 0.0% | 33 | min=1.4, p25=1.7, med=2.17, mean=2.5997, p75=3.35, max=5.55 |
| `hhad_d` | REAL | 0.0% | 25 | min=2.8, p25=3.375, med=3.6, mean=3.6409, p75=3.975, max=4.6 |
| `hhad_a` | REAL | 0.0% | 33 | min=1.41, p25=1.805, med=2.65, mean=2.8774, p75=3.63, max=5.3 |
| `ttg_s0` | REAL | 0.0% | 19 | min=10.5, p25=14, med=22, mean=19.9714, p75=24.5, max=34 |
| `ttg_s1` | REAL | 0.0% | 29 | min=4.6, p25=5.425, med=7.25, mean=6.8271, p75=7.75, max=10 |
| `ttg_s2` | REAL | 0.0% | 26 | min=2.9, p25=3.525, med=4.25, mean=4.0886, p75=4.625, max=5.3 |
| `ttg_s3` | REAL | 0.0% | 14 | min=3, p25=3.325, med=3.4, mean=3.3929, p75=3.5, max=3.7 |
| `ttg_s4` | REAL | 0.0% | 22 | min=3.85, p25=4.1, med=4.35, mean=4.61, p75=4.95, max=6.8 |
| `ttg_s5` | REAL | 0.0% | 25 | min=5.6, p25=6.4, med=6.75, mean=7.6986, p75=8.6, max=13 |
| `ttg_s6` | REAL | 0.0% | 19 | min=8.5, p25=10.5, med=11.5, mean=13.97, p75=17, max=29 |
| `ttg_s7` | REAL | 0.0% | 20 | min=8.75, p25=12.5, med=14.5, mean=19.6214, p75=25, max=48 |
| `single_had` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0286, p75=0, max=1 |
| `single_hhad` | INTEGER | 0.0% | 1 | min=0, p25=0, med=0, mean=0, p75=0, max=0 |
| `single_ttg` | INTEGER | 0.0% | 1 | min=1, p25=1, med=1, mean=1, p75=1, max=1 |
| `single_flags_json` | TEXT | 0.0% | 4 | Top值: `{"HHAD":0,"HAFU":1,"CRS":1,…` (45.7%), `{"HAFU":1,"HHAD":0,"CRS":1,…` (45.7%), `{"HAFU":1,"HHAD":0,"CRS":1,…` (5.7%), `{"HHAD":0,"HAFU":1,"CRS":1,…` (2.9%) |
| `hafu_json` | TEXT | 0.0% | 34 | Top值: `{"aa":"12.00","aaf":"0","ad…` (5.7%), `{"aa":"3.75","aaf":"0","ad"…` (2.9%), `{"aa":"3.70","aaf":"0","ad"…` (2.9%), `{"aa":"2.55","aaf":"0","ad"…` (2.9%), `{"aa":"3.20","aaf":"0","ad"…` (2.9%) |
| `crs_json` | TEXT | 0.0% | 35 | Top值: `{"goalLine":"","goalLineVal…` (2.9%), `{"goalLine":"","goalLineVal…` (2.9%), `{"goalLine":"","goalLineVal…` (2.9%), `{"goalLine":"","goalLineVal…` (2.9%), `{"goalLine":"","goalLineVal…` (2.9%) |
| `vote_json` | TEXT | 0.0% | 1 | Top值: `{}` (100.0%) |

**前 5 行样例**

| snapshot_time_bjt | match_id | business_date | match_num_str | match_date | match_time | league_abbr | league_name | home_team | away_team | sell_status | had_h | had_d | had_a | hhad_goal_line | hhad_h | hhad_d | hhad_a | ttg_s0 | ttg_s1 | ttg_s2 | ttg_s3 | ttg_s4 | ttg_s5 | ttg_s6 | ttg_s7 | single_had | single_hhad | single_ttg | single_flags_json | hafu_json | crs_json | vote_json |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-10 01:22:03 | 2043342 | 2026-12-09 | 周三002 | 2026-12-10 | 01:45:00 | 欧冠 | 欧洲冠军联赛 | 贝蒂斯 | 科莫 | 2 | 2.46 | 3.15 | 2.41 | +1 | 1.4 | 4.25 | 5.3 | 22.0 | 7.75 | 4.6 | 3.45 | 4.3 | 6.6 | 9.5 | 12.0 | 0 | 0 | 1 | {"HHAD":0,"HAFU":1,"CRS":1,"TTG":1,"HAD":0} | {"aa":"3.75","aaf":"0","ad":"12.00","adf":"0","ah":"21.00","ahf":"0","da":"5.70… | {"goalLine":"","goalLineValue":"","s00s00":"22.00","s00s00f":"0","s00s01":"13.0… | {} |
| 2026-12-10 01:22:03 | 2043343 | 2026-12-09 | 周三003 | 2026-12-10 | 03:45:00 | 英冠 | 英格兰冠军联赛 | 林肯城 | 斯托克城 | 2 | 3.32 | 3.3 | 1.87 | +1 | 1.67 | 3.1 | 4.6 | 10.5 | 4.6 | 2.9 | 3.15 | 6.8 | 13.0 | 29.0 | 48.0 | 0 | 0 | 1 | {"HAFU":1,"HHAD":0,"CRS":1,"TTG":1,"HAD":0} | {"aa":"3.70","aaf":"0","ad":"17.00","adf":"0","ah":"49.00","ahf":"0","da":"3.80… | {"goalLine":"","goalLineValue":"","s00s00":"10.50","s00s00f":"0","s00s01":"6.30… | {} |
| 2026-12-10 01:22:03 | 2043344 | 2026-12-09 | 周三004 | 2026-12-10 | 04:00:00 | 欧冠 | 欧洲冠军联赛 | 埃因霍温 | 马竞 | 2 | 4.05 | 4.35 | 1.51 | +1 | 2.12 | 2.92 | 3.07 | 27.0 | 8.25 | 4.8 | 3.35 | 3.85 | 6.5 | 10.5 | 12.5 | 0 | 0 | 1 | {"HHAD":0,"HAFU":1,"CRS":1,"TTG":1,"HAD":0} | {"aa":"2.55","aaf":"0","ad":"14.50","adf":"0","ah":"25.00","ahf":"0","da":"4.60… | {"goalLine":"","goalLineValue":"","s00s00":"27.00","s00s00f":"0","s00s01":"11.0… | {} |
| 2026-12-10 01:22:03 | 2043345 | 2026-12-09 | 周三005 | 2026-12-10 | 04:00:00 | 欧冠 | 欧洲冠军联赛 | LASK林茨 | 费内巴切 | 2 | 3.05 | 3.7 | 1.85 | +1 | 1.69 | 3.52 | 3.8 | 26.0 | 8.4 | 4.75 | 3.25 | 3.95 | 6.25 | 10.5 | 14.5 | 0 | 0 | 1 | {"HHAD":0,"HAFU":1,"CRS":1,"TTG":1,"HAD":0} | {"aa":"3.20","aaf":"0","ad":"13.50","adf":"0","ah":"24.00","ahf":"0","da":"5.40… | {"goalLine":"","goalLineValue":"","s00s00":"26.00","s00s00f":"0","s00s01":"12.0… | {} |
| 2026-12-10 01:22:03 | 2043346 | 2026-12-09 | 周三006 | 2026-12-10 | 04:00:00 | 欧冠 | 欧洲冠军联赛 | 朗斯 | 博德闪耀 | 2 | 2.34 | 3.75 | 2.25 | -1 | 4.6 | 4.6 | 1.42 | 28.0 | 8.75 | 4.9 | 3.5 | 4.05 | 6.0 | 9.45 | 10.5 | 0 | 0 | 1 | {"HHAD":0,"HAFU":1,"CRS":1,"TTG":1,"HAD":0} | {"aa":"3.50","aaf":"0","ad":"13.00","adf":"0","ah":"20.00","ahf":"0","da":"6.75… | {"goalLine":"","goalLineValue":"","s00s00":"28.00","s00s00f":"0","s00s01":"14.5… | {} |

#### 表 `jc_ttg_history`（table，20,503 行）（分布基于前 20,000 行抽样，总行数为精确值）

```sql
CREATE TABLE jc_ttg_history (
            match_id INTEGER NOT NULL,
            update_time_bjt TEXT NOT NULL,
            seq_idx INTEGER NOT NULL,
            s0 REAL, s1 REAL, s2 REAL, s3 REAL,
            s4 REAL, s5 REAL, s6 REAL, s7 REAL,
            PRIMARY KEY (match_id, seq_idx)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | INTEGER | 0.0% | 5,601 | min=1.015e+06, p25=1.023e+06, med=1.029e+06, mean=1.491e+06, p75=2.036e+06, max=2.043e+06 |
| `update_time_bjt` | TEXT | 0.0% | 15,180 | 范围: 2022-09-02 10:03:38 ~ 2026-12-02 21:51:46 |
| `seq_idx` | INTEGER | 0.0% | 16 | min=0, p25=0, med=1, mean=1.7467, p75=3, max=15 |
| `s0` | REAL | 0.0% | 123 | min=4.4, p25=11, med=14, mean=16.4518, p75=19, max=130 |
| `s1` | REAL | 0.0% | 179 | min=2.75, p25=4.6, med=5.5, mean=5.9481, p75=6.75, max=30 |
| `s2` | REAL | 0.0% | 126 | min=2.55, p25=3.3, med=3.65, mean=3.8434, p75=4.15, max=12 |
| `s3` | REAL | 0.0% | 68 | min=2.85, p25=3.5, med=3.65, mean=3.6872, p75=3.8, max=6.9 |
| `s4` | REAL | 0.0% | 125 | min=3.6, p25=4.5, med=5.05, mean=5.3571, p75=6, max=12.5 |
| `s5` | REAL | 0.0% | 149 | min=4.5, p25=7.25, med=9, mean=9.6814, p75=11.5, max=35 |
| `s6` | REAL | 0.0% | 142 | min=5.25, p25=12.5, med=16, mean=17.7642, p75=22, max=70 |
| `s7` | REAL | 0.0% | 207 | min=3.1, p25=16, med=24, mean=25.938, p75=34, max=100 |

**前 5 行样例**

| match_id | update_time_bjt | seq_idx | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2043198 | 2026-12-01 09:37:32 | 0 | 38.0 | 11.0 | 5.7 | 3.9 | 4.0 | 5.2 | 7.6 | 7.6 |
| 2043198 | 2026-12-02 14:40:25 | 1 | 38.0 | 12.0 | 6.0 | 3.75 | 3.85 | 5.2 | 7.7 | 7.7 |
| 2043198 | 2026-12-02 19:19:30 | 2 | 32.0 | 10.0 | 5.5 | 3.75 | 3.85 | 5.7 | 8.2 | 8.5 |
| 2043197 | 2026-12-01 09:37:32 | 0 | 22.0 | 7.5 | 4.2 | 3.5 | 4.3 | 6.5 | 10.5 | 14.5 |
| 2043197 | 2026-12-02 11:40:12 | 1 | 22.0 | 8.15 | 4.05 | 3.4 | 4.3 | 6.55 | 11.0 | 14.5 |

#### 表 `lottery_fixture_bridge`（table，15,765 行）

```sql
CREATE TABLE lottery_fixture_bridge (
    source_type      TEXT NOT NULL,
    source_key       TEXT NOT NULL,
    main_fixture_id  INTEGER NOT NULL,
    main_season      TEXT,
    main_league_id   INTEGER,
    match_method     TEXT NOT NULL,
    date_diff_days   INTEGER,
    score_verified   INTEGER NOT NULL DEFAULT 0,
    confidence       REAL NOT NULL DEFAULT 1.0,
    updated_at       TEXT NOT NULL,
    PRIMARY KEY (source_type, source_key)
)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `source_type` | TEXT | 0.0% | 2 | Top值: `jc` (55.6%), `zc` (44.4%) |
| `source_key` | TEXT | 0.0% | 15,765 | Top值: `1013794` (0.0%), `1013817` (0.0%), `1013818` (0.0%), `1013819` (0.0%), `1013842` (0.0%) |
| `main_fixture_id` | INTEGER | 0.0% | 10,050 | min=269,907, p25=1.072e+09, med=2.167e+09, mean=2.156e+09, p75=3.221e+09, max=4.295e+09 |
| `main_season` | TEXT | 0.0% | 5 | Top值: `25/26` (26.1%), `24/25` (23.7%), `22/23` (20.5%), `23/24` (20.2%), `26/27` (9.5%) |
| `main_league_id` | INTEGER | 0.0% | 18 | min=5.2e+07, p25=1.533e+09, med=3.406e+09, mean=2.839e+09, p75=4.16e+09, max=4.27e+09 |
| `match_method` | TEXT | 0.0% | 2 | Top值: `all_name_cn` (99.9%), `abbr_name_cn` (0.1%) |
| `date_diff_days` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0004, p75=0, max=1 |
| `score_verified` | INTEGER | 0.0% | 2 | min=0, p25=1, med=1, mean=0.9995, p75=1, max=1 |
| `confidence` | REAL | 0.0% | 2 | min=0.8, p25=1, med=1, mean=0.9999, p75=1, max=1 |
| `updated_at` | TEXT | 0.0% | 1 | 范围: 2026-12-03T08:17:24+00:00 ~ 2026-12-03T08:17:24+00:00 |

**前 5 行样例**

| source_type | source_key | main_fixture_id | main_season | main_league_id | match_method | date_diff_days | score_verified | confidence | updated_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jc | 1013794 | 80977882 | 22/23 | 2408766419 | all_name_cn | 0 | 1 | 1.0 | 2026-12-03T08:17:24+00:00 |
| jc | 1013817 | 460823708 | 22/23 | 2408766419 | all_name_cn | 0 | 1 | 1.0 | 2026-12-03T08:17:24+00:00 |
| jc | 1013818 | 4229548470 | 22/23 | 2408766419 | all_name_cn | 0 | 1 | 1.0 | 2026-12-03T08:17:24+00:00 |
| jc | 1013819 | 3182945384 | 22/23 | 2408766419 | all_name_cn | 0 | 1 | 1.0 | 2026-12-03T08:17:24+00:00 |
| jc | 1013842 | 1355252072 | 22/23 | 2408766419 | all_name_cn | 0 | 1 | 1.0 | 2026-12-03T08:17:24+00:00 |

#### 表 `zc_issue_matches`（table，11,704 行）

```sql
CREATE TABLE zc_issue_matches (
    draw_num            TEXT NOT NULL,
    match_num           INTEGER NOT NULL,
    match_name          TEXT,
    start_time          TEXT,
    home_team           TEXT,
    home_team_all       TEXT,
    away_team           TEXT,
    away_team_all       TEXT,
    result              TEXT,
    half_score          TEXT,
    full_score          TEXT,
    home_goals          INTEGER,
    away_goals          INTEGER,
    infohub_match_id    INTEGER,
    PRIMARY KEY (draw_num, match_num),
    FOREIGN KEY (draw_num) REFERENCES zc_issues(draw_num) ON DELETE CASCADE
)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `draw_num` | TEXT | 0.0% | 836 | min=22,073, p25=23,129.75, med=24,164.5, mean=24,357.8995, p75=25,165.25, max=26,180 |
| `match_num` | INTEGER | 0.0% | 14 | min=1, p25=4, med=7.5, mean=7.5, p75=11, max=14 |
| `match_name` | TEXT | 0.0% | 62 | Top值: `英超` (11.4%), `德甲` (9.6%), `西甲` (8.8%), `意甲` (8.7%), `欧冠` (7.1%) |
| `start_time` | TEXT | 0.0% | 1,287 | 范围: 2022-06-25 ~ 2026-12-10 |
| `home_team` | TEXT | 0.0% | 830 | Top值: `曼城` (0.9%), `皇马` (0.9%), `拜仁` (0.8%), `利物浦` (0.8%), `阿森纳` (0.8%) |
| `home_team_all` | TEXT | 0.0% | 815 | Top值: `曼彻斯特城` (0.9%), `皇家马德里` (0.9%), `拜仁慕尼黑` (0.8%), `利物浦` (0.8%), `阿森纳` (0.8%) |
| `away_team` | TEXT | 0.0% | 846 | Top值: `拜仁` (0.9%), `维拉` (0.9%), `曼城` (0.8%), `巴萨` (0.8%), `勒沃` (0.8%) |
| `away_team_all` | TEXT | 0.0% | 834 | Top值: `拜仁慕尼黑` (0.9%), `曼彻斯特城` (0.9%), `阿斯顿维拉` (0.9%), `巴塞罗那` (0.8%), `勒沃库森` (0.8%) |
| `result` | TEXT | 0.0% | 4 | Top值: `3` (45.2%), `0` (30.6%), `1` (23.7%), `*` (0.6%) |
| `half_score` | TEXT | 17.5% | 30 | Top值: `0:0` (28.5%), `1:0` (19.5%), `0:1` (15.8%), `1:1` (10.2%), `2:0` (7.4%) |
| `full_score` | TEXT | 0.0% | 64 | Top值: `1:1` (10.9%), `1:0` (9.3%), `2:1` (8.7%), `1:2` (7.0%), `0:1` (7.0%) |
| `home_goals` | INTEGER | 0.6% | 12 | min=0, p25=1, med=1, mean=1.6108, p75=2, max=14 |
| `away_goals` | INTEGER | 0.6% | 10 | min=0, p25=0, med=1, mean=1.2541, p75=2, max=9 |
| `infohub_match_id` | INTEGER | 0.0% | 1 | min=0, p25=0, med=0, mean=0, p75=0, max=0 |

**前 5 行样例**

| draw_num | match_num | match_name | start_time | home_team | home_team_all | away_team | away_team_all | result | half_score | full_score | home_goals | away_goals | infohub_match_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 26175 | 1 | 亚冠精英 | 2026-12-01 | 浦项 | 浦项制铁 | 海港 | 上海海港 | 3 | 2:0 | 2:1 | 2 | 1 | 0 |
| 26175 | 2 | 亚冠精英 | 2026-12-01 | 布里兰 | 布里兰 | 京都 | 京都不死鸟 | 3 | 0:0 | 1:0 | 1 | 0 | 0 |
| 26175 | 3 | 亚冠精英 | 2026-12-01 | 国安 | 北京国安 | 叻武里 | 叻武里 | 0 | 0:1 | 0:1 | 0 | 1 | 0 |
| 26175 | 4 | 亚冠精英 | 2026-12-01 | 柔佛 | 柔佛 | 大田 | 大田市民 | 3 | 1:1 | 3:1 | 3 | 1 | 0 |
| 26175 | 5 | 英超 | 2026-12-02 | 考文垂 | 考文垂 | 伊普斯 | 伊普斯维奇 | 3 | 1:0 | 2:0 | 2 | 0 | 0 |

#### 表 `zc_issues`（table，836 行）

```sql
CREATE TABLE zc_issues (
    draw_num            TEXT PRIMARY KEY,
    draw_time           TEXT,
    sale_begin_time     TEXT,
    sale_end_time       TEXT,
    draw_result         TEXT,
    sfc_sale_amount     REAL,
    sfc_pool_balance    REAL,
    rj9_sale_amount     REAL,
    rj9_pool_balance    REAL,
    sfc_first_count     INTEGER,
    sfc_first_amount    REAL,
    sfc_second_count    INTEGER,
    sfc_second_amount   REAL,
    rj9_count           INTEGER,
    rj9_amount          REAL,
    is_delay            INTEGER DEFAULT 0,
    prize_list_json     TEXT,
    raw_json            TEXT,
    fetched_at          TEXT NOT NULL
)
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `draw_num` | TEXT | 0.0% | 836 | min=22,073, p25=23,129.75, med=24,164.5, mean=24,357.8995, p75=25,165.25, max=26,180 |
| `draw_time` | TEXT | 0.0% | 789 | 范围: 2022-07-04 ~ 2026-12-10 |
| `sale_begin_time` | TEXT | 0.0% | 422 | 范围: 2022-06-22 20:00:00 ~ 2026-12-06 20:00:00 |
| `sale_end_time` | TEXT | 0.0% | 836 | 范围: 2022-06-25 21:30:00 ~ 2026-12-08 22:00:00 |
| `draw_result` | TEXT | 0.0% | 836 | Top值: `3 3 0 3 3 3 3 0 0 3 1 3 1 3` (0.1%), `0 0 0 1 1 0 0 3 3 0 0 0 3 0` (0.1%), `3 0 1 3 1 3 3 1 0 3 0 0 0 0` (0.1%), `3 3 1 3 3 1 0 3 1 * 1 3 * 0` (0.1%), `0 0 3 0 1 3 3 3 3 1 3 0 1 0` (0.1%) |
| `sfc_sale_amount` | REAL | 0.0% | 836 | min=25,074, p25=1.959e+07, med=2.531e+07, mean=2.784e+07, p75=3.345e+07, max=1.339e+08 |
| `sfc_pool_balance` | REAL | 0.0% | 181 | min=0, p25=0, med=0, mean=2.316e+06, p75=0, max=4.81e+07 |
| `rj9_sale_amount` | REAL | 0.0% | 836 | min=40,732, p25=1.671e+07, med=2.006e+07, mean=2.015e+07, p75=2.327e+07, max=3.729e+07 |
| `rj9_pool_balance` | REAL | 0.0% | 1 | min=0, p25=0, med=0, mean=0, p75=0, max=0 |
| `sfc_first_count` | INTEGER | 0.0% | 273 | min=0, p25=3, med=16.5, mean=505.7404, p75=107, max=95,882 |
| `sfc_first_amount` | REAL | 0.0% | 659 | min=0, p25=26,753, med=303,856, mean=1.139e+06, p75=1.598e+06, max=5e+06 |
| `sfc_second_count` | INTEGER | 0.0% | 657 | min=0, p25=128.5, med=583.5, mean=6,928.9641, p75=2,741.25, max=702,404 |
| `sfc_second_amount` | REAL | 0.0% | 809 | min=0, p25=1,842.5, med=8,475, mean=102,076.4653, p75=35,277.25, max=5e+06 |
| `rj9_count` | INTEGER | 0.0% | 794 | min=5, p25=887.75, med=3,464, mean=25,282.3553, p75=16,438.75, max=1.738e+06 |
| `rj9_amount` | REAL | 0.0% | 801 | min=3, p25=735.5, med=3,254.5, mean=23,772.6998, p75=13,332.75, max=1.949e+06 |
| `is_delay` | INTEGER | 0.0% | 2 | min=0, p25=0, med=0, mean=0.0622, p75=0, max=1 |
| `prize_list_json` | TEXT | 0.0% | 836 | Top值: `[{"awardType":0,"group":"10…` (0.1%), `[{"awardType":0,"group":"10…` (0.1%), `[{"awardType":0,"group":"10…` (0.1%), `[{"awardType":0,"group":"10…` (0.1%), `[{"awardType":0,"group":"10…` (0.1%) |
| `raw_json` | TEXT | 0.0% | 836 | Top值: `{"dataFrom":"","emptyFlag":…` (0.1%), `{"dataFrom":"","emptyFlag":…` (0.1%), `{"dataFrom":"","emptyFlag":…` (0.1%), `{"dataFrom":"","emptyFlag":…` (0.1%), `{"dataFrom":"","emptyFlag":…` (0.1%) |
| `fetched_at` | TEXT | 0.0% | 253 | Top值: `2026-12-03T06:13:26+00:00` (0.7%), `2026-12-03T06:13:30+00:00` (0.7%), `2026-12-03T06:14:34+00:00` (0.7%), `2026-12-03T06:15:44+00:00` (0.7%), `2026-12-03T06:16:01+00:00` (0.7%) |

**前 5 行样例**

| draw_num | draw_time | sale_begin_time | sale_end_time | draw_result | sfc_sale_amount | sfc_pool_balance | rj9_sale_amount | rj9_pool_balance | sfc_first_count | sfc_first_amount | sfc_second_count | sfc_second_amount | rj9_count | rj9_amount | is_delay | prize_list_json | raw_json | fetched_at |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 26175 | 2026-12-02 | 2026-11-25 20:00:00 | 2026-11-30 22:00:00 | 3 3 0 3 3 3 3 0 0 3 1 3 1 3 | 14604852.0 | 0.0 | 12161088.0 | 0.0 | 59 | 110897.0 | 1827 | 1534.0 | 14684 | 530.0 | 0 | [{"awardType":0,"group":"10","lotteryCondition":"","prizeLevel":"一等奖","sort":10… | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… | 2026-12-03T06:13:12+00:00 |
| 26174 | 2026-11-30 | 2026-11-25 20:00:00 | 2026-11-29 21:35:00 | 0 0 0 1 1 0 0 3 3 0 0 0 3 0 | 18608394.0 | 0.0 | 17704128.0 | 0.0 | 3 | 2778853.0 | 178 | 20071.0 | 1910 | 5932.0 | 0 | [{"awardType":0,"group":"10","lotteryCondition":"","prizeLevel":"一等奖","sort":10… | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… | 2026-12-03T06:13:12+00:00 |
| 26173 | 2026-11-29 | 2026-11-25 20:00:00 | 2026-11-28 22:00:00 | 3 0 1 3 1 3 3 1 0 3 0 0 0 0 | 22502606.0 | 0.0 | 18237902.0 | 0.0 | 304 | 52748.0 | 6217 | 694.0 | 25728 | 453.0 | 0 | [{"awardType":0,"group":"10","lotteryCondition":"","prizeLevel":"一等奖","sort":10… | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… | 2026-12-03T06:13:12+00:00 |
| 26172 | 2026-11-29 | 2026-11-25 20:00:00 | 2026-11-27 22:00:00 | 3 3 1 3 3 1 0 3 1 * 1 3 * 0 | 13291088.0 | 5954407.42 | 13820578.0 | 0.0 | 0 | 0.0 | 43 | 59346.0 | 506 | 17480.0 | 1 | [{"awardType":0,"group":"10","lotteryCondition":"","prizeLevel":"一等奖","sort":10… | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… | 2026-12-03T06:13:12+00:00 |
| 26171 | 2026-11-27 | 2026-11-22 20:00:00 | 2026-11-26 22:00:00 | 0 0 3 0 1 3 3 3 3 1 3 0 1 0 | 21120020.0 | 0.0 | 14096922.0 | 0.0 | 3 | 3153922.0 | 138 | 29384.0 | 624 | 14458.0 | 0 | [{"awardType":0,"group":"10","lotteryCondition":"","prizeLevel":"一等奖","sort":10… | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… | 2026-12-03T06:13:12+00:00 |

#### 表 `zc_onsale_issues`（table，3 行）

```sql
CREATE TABLE zc_onsale_issues (
            draw_num TEXT PRIMARY KEY,
            sale_begin_time TEXT,
            sale_end_time TEXT,
            estimate_draw_time TEXT,
            fetched_at TEXT NOT NULL,
            raw_json TEXT
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `draw_num` | TEXT | 0.0% | 3 | min=26,182, p25=26,182.5, med=26,183, mean=26,183, p75=26,183.5, max=26,184 |
| `sale_begin_time` | TEXT | 0.0% | 1 | 范围: 2026-12-09 20:00:00 ~ 2026-12-09 20:00:00 |
| `sale_end_time` | TEXT | 0.0% | 3 | 范围: 2026-12-11 22:00:00 ~ 2026-12-13 21:30:00 |
| `estimate_draw_time` | TEXT | 0.0% | 3 | 范围: 2026-12-12 00:00:00 ~ 2026-12-14 00:00:00 |
| `fetched_at` | TEXT | 0.0% | 1 | Top值: `2026-12-11 01:25:35` (100.0%) |
| `raw_json` | TEXT | 0.0% | 3 | Top值: `{"dataFrom":"","emptyFlag":…` (33.3%), `{"dataFrom":"","emptyFlag":…` (33.3%), `{"dataFrom":"","emptyFlag":…` (33.3%) |

**前 3 行样例**

| draw_num | sale_begin_time | sale_end_time | estimate_draw_time | fetched_at | raw_json |
| --- | --- | --- | --- | --- | --- |
| 26182 | 2026-12-09 20:00:00 | 2026-12-11 22:00:00 | 2026-12-12 00:00:00 | 2026-12-11 01:25:35 | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… |
| 26183 | 2026-12-09 20:00:00 | 2026-12-12 22:00:00 | 2026-12-13 00:00:00 | 2026-12-11 01:25:35 | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… |
| 26184 | 2026-12-09 20:00:00 | 2026-12-13 21:30:00 | 2026-12-14 00:00:00 | 2026-12-11 01:25:35 | {"dataFrom":"","emptyFlag":false,"errorCode":"0","errorMessage":"处理成功","success… |

#### 表 `zc_onsale_matches`（table，42 行）

```sql
CREATE TABLE zc_onsale_matches (
            draw_num TEXT NOT NULL,
            match_num INTEGER NOT NULL,
            match_name TEXT,
            start_time TEXT,
            home_team TEXT,
            home_team_all TEXT,
            away_team TEXT,
            away_team_all TEXT,
            ref_h REAL,
            ref_d REAL,
            ref_a REAL,
            infohub_match_id INTEGER,
            PRIMARY KEY (draw_num, match_num)
        )
```

| 列名 | SQLite类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `draw_num` | TEXT | 0.0% | 3 | min=26,182, p25=26,182, med=26,183, mean=26,183, p75=26,184, max=26,184 |
| `match_num` | INTEGER | 0.0% | 14 | min=1, p25=4, med=7.5, mean=7.5, p75=11, max=14 |
| `match_name` | TEXT | 0.0% | 10 | Top值: `德甲` (21.4%), `英超` (19.0%), `意甲` (14.3%), `西甲` (14.3%), `法乙` (11.9%) |
| `start_time` | TEXT | 0.0% | 3 | 范围: 2026-12-12 ~ 2026-12-14 |
| `home_team` | TEXT | 0.0% | 42 | Top值: `博尔顿` (2.4%), `汉  堡` (2.4%), `比勒费` (2.4%), `马格德` (2.4%), `乌迪内` (2.4%) |
| `home_team_all` | TEXT | 0.0% | 42 | Top值: `博尔顿` (2.4%), `汉堡` (2.4%), `比勒费尔德` (2.4%), `马格德堡` (2.4%), `乌迪内斯` (2.4%) |
| `away_team` | TEXT | 0.0% | 42 | Top值: `雷克斯` (2.4%), `沙尔克` (2.4%), `凯  泽` (2.4%), `纽伦堡` (2.4%), `弗洛西` (2.4%) |
| `away_team_all` | TEXT | 0.0% | 42 | Top值: `雷克斯汉姆` (2.4%), `沙尔克04` (2.4%), `凯泽斯劳滕` (2.4%), `纽伦堡` (2.4%), `弗洛西诺内` (2.4%) |
| `ref_h` | REAL | 85.7% | 5 | min=1.78, p25=2.3, med=2.6, mean=2.78, p75=3.335, max=3.92 |
| `ref_d` | REAL | 85.7% | 6 | min=3.09, p25=3.275, med=3.425, mean=3.4317, p75=3.575, max=3.8 |
| `ref_a` | REAL | 85.7% | 6 | min=1.67, p25=1.86, med=2.21, mean=2.2833, p75=2.5675, max=3.18 |
| `infohub_match_id` | INTEGER | 0.0% | 26 | min=0, p25=0, med=2.043e+06, mean=1.216e+06, p75=2.043e+06, max=2.043e+06 |

**前 5 行样例**

| draw_num | match_num | match_name | start_time | home_team | home_team_all | away_team | away_team_all | ref_h | ref_d | ref_a | infohub_match_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 26182 | 1 | 英冠 | 2026-12-12 | 博尔顿 | 博尔顿 | 雷克斯 | 雷克斯汉姆 | 2.6 | 3.09 | 2.32 | 2043396 |
| 26182 | 2 | 德甲 | 2026-12-12 | 汉  堡 | 汉堡 | 沙尔克 | 沙尔克04 | 2.2 | 3.25 | 2.65 | 2043393 |
| 26182 | 3 | 德乙 | 2026-12-12 | 比勒费 | 比勒费尔德 | 凯  泽 | 凯泽斯劳滕 |  |  |  | 0 |
| 26182 | 4 | 德乙 | 2026-12-12 | 马格德 | 马格德堡 | 纽伦堡 | 纽伦堡 | 1.78 | 3.8 | 3.18 | 2043392 |
| 26182 | 5 | 意甲 | 2026-12-12 | 乌迪内 | 乌迪内斯 | 弗洛西 | 弗洛西诺内 | 2.6 | 3.6 | 2.1 | 2043394 |

## 2. 大体积 CSV 文件详情

### `output/分析基础/球员出场分钟.csv`

- **文件大小**：12.72 MB | **行数**：114,911 | **列数**：13 | **更新时间**：2026-11-30 18:57:12
- **时间跨度**：`开赛UTC`: 2026-08-01T14:00Z ~ 2026-11-29T20:00Z

| 列名 | 推断类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `赛事` | str | 0.0% | 23 | Top值: `英冠` (7.5%), `欧冠` (6.9%), `欧联` (6.9%), `西乙` (6.7%), `欧国联` (6.2%) |
| `赛季` | str | 0.0% | 1 | Top值: `2026-27` (100.0%) |
| `来源` | str | 0.0% | 2 | Top值: `ESPN` (90.3%), `PitchAPI` (9.7%) |
| `比赛ID` | str | 0.0% | 2,665 | Top值: `401874981` (0.0%), `401931956` (0.0%), `401874983` (0.0%), `401913267` (0.0%), `401914141` (0.0%) |
| `开赛UTC` | date/str | 0.0% | 953 | 范围: 2026-08-01T14:00Z ~ 2026-11-29T20:00Z |
| `球队ID` | str | 0.0% | 748 | Top值: `244` (0.4%), `85` (0.4%), `102` (0.4%), `89` (0.4%), `1068` (0.4%) |
| `球员ID` | str | 0.0% | 18,705 | Top值: `250460` (0.0%), `328008` (0.0%), `281564` (0.0%), `295771` (0.0%), `328023` (0.0%) |
| `球员` | str | 0.0% | 16,474 | Top值: `Juanjo` (0.0%), `Vitinha` (0.0%), `Ben Davies` (0.0%), `Javi López` (0.0%), `David López` (0.0%) |
| `是否首发` | bool | 0.0% | 2 | Top值: `True` (50.9%), `False` (49.1%) |
| `换入时间` | str | 78.1% | 188 | Top值: `45'` (8.4%), `62'` (2.9%), `71'` (2.8%), `63'` (2.8%), `61'` (2.6%) |
| `换下时间` | str | 78.1% | 189 | Top值: `45'` (8.4%), `62'` (2.9%), `71'` (2.8%), `63'` (2.8%), `61'` (2.6%) |
| `常规时间分钟` | int | 0.0% | 91 | min=0, p25=0, med=45, mean=45.8179, p75=90, max=90 |
| `分钟口径` | str | 0.0% | 3 | Top值: `估算，未计补时及红牌` (72.8%), `未出场` (24.4%), `名单替补未见换入` (2.8%) |

**前 5 行样例**

| 赛事 | 赛季 | 来源 | 比赛ID | 开赛UTC | 球队ID | 球员ID | 球员 | 是否首发 | 换入时间 | 换下时间 | 常规时间分钟 | 分钟口径 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 意甲 | 2026-27 | ESPN | 401874742 | 2026-08-30T18:45Z | 112 | 265140 | Christos Mandas | True |  |  | 90 | 估算，未计补时及红牌 |
| 意甲 | 2026-27 | ESPN | 401874742 | 2026-08-30T18:45Z | 112 | 333311 | Oliver Provstgaard | True |  |  | 90 | 估算，未计补时及红牌 |
| 意甲 | 2026-27 | ESPN | 401874742 | 2026-08-30T18:45Z | 112 | 233622 | Danilho Doekhi | True |  |  | 90 | 估算，未计补时及红牌 |
| 意甲 | 2026-27 | ESPN | 401874742 | 2026-08-30T18:45Z | 112 | 288901 | Nuno Tavares | True |  | 63' | 63 | 估算，未计补时及红牌 |
| 意甲 | 2026-27 | ESPN | 401874742 | 2026-08-30T18:45Z | 112 | 330041 | Romano Floriani | True |  | 80' | 80 | 估算，未计补时及红牌 |

### `research/experiments/EXP-JC-v1/outputs/parlays_ledger.csv`

- **文件大小**：46.24 MB | **行数**：298,965 | **列数**：18 | **更新时间**：2026-12-03 19:00:39
- **时间跨度**：`decision_date`: 2024-08-15 ~ 2026-11-29

| 列名 | 推断类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `decision_date` | date/str | 0.0% | 369 | 范围: 2024-08-15 ~ 2026-11-29 |
| `season` | str | 0.0% | 3 | Top值: `25/26` (43.8%), `24/25` (41.2%), `26/27` (15.0%) |
| `match_id_1` | int | 0.0% | 2,397 | min=1.027e+06, p25=1.03e+06, med=2.034e+06, mean=1.775e+06, p75=2.039e+06, max=2.043e+06 |
| `match_id_2` | int | 0.0% | 2,401 | min=1.027e+06, p25=1.03e+06, med=2.034e+06, mean=1.775e+06, p75=2.039e+06, max=2.043e+06 |
| `option_1` | str | 0.0% | 7 | Top值: `hhad_a` (37.7%), `had_h` (17.2%), `hhad_h` (17.0%), `had_a` (12.3%), `double_draw` (8.2%) |
| `option_2` | str | 0.0% | 7 | Top值: `hhad_a` (35.4%), `had_h` (17.4%), `hhad_h` (17.0%), `had_a` (13.1%), `double_draw` (9.0%) |
| `odds_1` | float | 0.0% | 839 | min=1.25, p25=1.43, med=1.54, mean=1.8771, p75=1.8247, max=12 |
| `odds_2` | float | 0.0% | 817 | min=1.25, p25=1.43, med=1.54, mean=1.8886, p75=1.87, max=10.75 |
| `combo_odds` | float | 0.0% | 5,776 | min=1.8018, p25=2.0736, med=2.4252, mean=3.8494, p75=3.8622, max=57.3125 |
| `p_hit` | float | 0.0% | 18,863 | min=0.0178, p25=0.2507, med=0.3501, mean=0.3152, p75=0.396, max=0.5362 |
| `ev` | float | 0.0% | 18,863 | min=-0.4832, p25=-0.1983, med=-0.1406, mean=-0.1029, p75=0.0091, max=0.5264 |
| `hit` | bool | 0.0% | 2 | Top值: `False` (69.7%), `True` (30.3%) |
| `profit` | float | 0.0% | 1,954 | min=-1, p25=-1, med=-1, mean=-0.1615, p75=1.0002, max=23.174 |
| `model` | str | 0.0% | 6 | Top值: `M2_mix_tree` (20.7%), `M2_mix` (17.8%), `M2_jc` (17.6%), `M2_ww` (17.4%), `M1` (15.7%) |
| `odds_floor` | float | 0.0% | 3 | min=1.8, p25=1.8, med=1.9, mean=1.9, p75=2, max=2 |
| `leg_floor` | float | 0.0% | 3 | min=1.25, p25=1.25, med=1.3, mean=1.3, p75=1.35, max=1.35 |
| `daily_cap` | int | 0.0% | 3 | min=1, p25=2, med=2, mean=2.234, p75=3, max=3 |
| `track` | str | 0.0% | 4 | Top值: `S1_single_leg_only` (32.5%), `S1_with_double_draw` (32.5%), `S2_single_leg_only` (17.6%), `S2_with_double_draw` (17.4%) |

**前 5 行样例**

| decision_date | season | match_id_1 | match_id_2 | option_1 | option_2 | odds_1 | odds_2 | combo_odds | p_hit | ev | hit | profit | model | odds_floor | leg_floor | daily_cap | track |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024-08-15 | 24/25 | 1026513 | 1026517 | had_h | hhad_a | 1.42 | 1.52 | 2.1584 | 0.372641441854468 | -0.1956907119013162 | False | -1.0 | M0 | 1.8 | 1.25 | 1 | S1_single_leg_only |
| 2024-08-16 | 24/25 | 1026531 | 1026533 | had_a | hhad_h | 1.31 | 1.47 | 1.9257 | 0.416744471413485 | -0.1974751713990519 | True | 0.9257 | M0 | 1.8 | 1.25 | 1 | S1_single_leg_only |
| 2024-08-17 | 24/25 | 1026549 | 1026551 | had_h | hhad_h | 1.27 | 1.45 | 1.8415 | 0.4342910412110597 | -0.2002530476098335 | False | -1.0 | M0 | 1.8 | 1.25 | 1 | S1_single_leg_only |
| 2024-08-18 | 24/25 | 1026578 | 1026590 | hhad_a | had_h | 1.45 | 1.3 | 1.885 | 0.4262950355195858 | -0.1964338580455806 | False | -1.0 | M0 | 1.8 | 1.25 | 1 | S1_single_leg_only |
| 2024-08-19 | 24/25 | 1026597 | 1026603 | hhad_a | had_h | 1.57 | 1.31 | 2.0567 | 0.3923764728353158 | -0.1929993083196058 | False | -1.0 | M0 | 1.8 | 1.25 | 1 | S1_single_leg_only |

### `research/experiments/EXP-P7-05_derived_star_eval/reprice_rows.csv`

- **文件大小**：64.40 MB | **行数**：230,104 | **列数**：47 | **更新时间**：2026-12-01 22:21:23
- **时间跨度**：`kickoff_utc`: 2023-08-11T17:30:00+00:00 ~ 2026-11-23T20:00:00+00:00

| 列名 | 推断类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | int | 0.0% | 5,797 | min=111,088, p25=1.057e+09, med=2.118e+09, mean=2.131e+09, p75=3.184e+09, max=4.295e+09 |
| `pair_id` | str | 0.0% | 115,052 | Top值: `91714764_asian_handicap` (0.0%), `1998167012_card_line` (0.0%), `534035384_corner_asian_half` (0.0%), `534035384_corner_asian` (0.0%), `534035384_card_line` (0.0%) |
| `season` | str | 0.0% | 4 | Top值: `2025-26` (30.4%), `2023-24` (30.2%), `2024-25` (30.0%), `2026-27` (9.5%) |
| `league` | str | 0.0% | 5 | Top值: `西甲` (22.0%), `意甲` (21.8%), `英超` (21.7%), `德甲` (17.4%), `法甲` (17.1%) |
| `kickoff_utc` | date/str | 0.0% | 3,513 | 范围: 2023-08-11T17:30:00+00:00 ~ 2026-11-23T20:00:00+00:00 |
| `season_round` | int | 0.0% | 43 | min=1, p25=10, med=20, mean=20.9558, p75=31, max=43 |
| `rel_round` | int | 0.0% | 130 | min=52, p25=88, med=133, mean=135.0536, p75=178, max=224 |
| `pool_tag` | str | 0.0% | 2 | Top值: `Real_Asian` (50.0%), `Derived_Star` (50.0%) |
| `mcat` | str | 0.0% | 3 | Top值: `corner` (40.3%), `goal` (40.2%), `card` (19.5%) |
| `kind` | str | 0.0% | 3 | Top值: `team_total` (50.0%), `total` (25.0%), `hcap` (25.0%) |
| `market` | str | 0.0% | 20 | Top值: `全场让球` (5.0%), `全场主队进球*` (5.0%), `全场大小球` (5.0%), `全场客队进球*` (5.0%), `全场大小角` (5.0%) |
| `market_key` | str | 0.0% | 20 | Top值: `asian_handicap` (5.0%), `home_goal_ft` (5.0%), `goal_line` (5.0%), `away_goal_ft` (5.0%), `corner_line` (5.0%) |
| `side_tag` | str | 0.0% | 4 | Top值: `over` (37.5%), `under` (37.5%), `home` (12.5%), `away` (12.5%) |
| `is_half` | int | 0.0% | 2 | min=0, p25=0, med=0, mean=0.4022, p75=1, max=1 |
| `is_star` | int | 0.0% | 2 | min=0, p25=0, med=1, mean=0.5502, p75=1, max=1 |
| `line` | float | 0.0% | 68 | min=-7, p25=0.5, med=1.5, mean=2.0892, p75=3.25, max=12.5 |
| `eff_line` | float | 0.0% | 19,834 | min=-6.8034, p25=0.5809, med=1.75, mean=2.2236, p75=3.2945, max=12.4261 |
| `hk_odds` | float | 0.0% | 1,054 | min=0.05, p25=0.837, med=0.9, mean=0.9085, p75=0.975, max=9.192 |
| `unit` | float | 0.0% | 5 | min=-1, p25=-1, med=0, mean=0, p75=1, max=1 |
| `shift_line` | float | 55.0% | 64 | min=-7.25, p25=0, med=1.25, mean=2.3362, p75=4.25, max=12.75 |
| `shift_hk` | float | 55.0% | 248 | min=0.2, p25=0.54, med=0.664, mean=0.6516, p75=0.781, max=1.584 |
| `shift_unit` | float | 55.0% | 5 | min=-1, p25=-1, med=0.5, mean=0.1147, p75=1, max=1 |
| `score` | float | 0.0% | 230,104 | min=-2.9423, p25=-0.6405, med=-0.0722, mean=-0.0734, p75=0.4892, max=2.9423 |
| `opp_hk_odds` | float | 0.0% | 1,368 | min=0.05, p25=0.83, med=0.9, mean=0.9086, p75=0.975, max=9.192 |
| `query_line_-0.50` | float | 4.4% | 72 | min=-7.5, p25=0.5, med=1.5, mean=2.1082, p75=3.25, max=13 |
| `unit_-0.50` | float | 4.4% | 5 | min=-1, p25=-1, med=-1, mean=-0.2433, p75=1, max=1 |
| `query_line_-0.25` | float | 2.1% | 71 | min=-7.25, p25=0.5, med=1.5, mean=2.0535, p75=3.25, max=12.75 |
| `unit_-0.25` | float | 2.1% | 5 | min=-1, p25=-1, med=-0.5, mean=-0.1277, p75=1, max=1 |
| `query_line_+0.00` | float | 0.0% | 68 | min=-7, p25=0.5, med=1.5, mean=2.0107, p75=3, max=12.5 |
| `unit_+0.00` | float | 0.0% | 5 | min=-1, p25=-1, med=0, mean=0, p75=1, max=1 |
| `query_line_+0.25` | float | 2.1% | 71 | min=-7.25, p25=0.5, med=1.5, mean=2.0535, p75=3.25, max=12.75 |
| `unit_+0.25` | float | 2.1% | 5 | min=-1, p25=-1, med=0.5, mean=0.1277, p75=1, max=1 |
| `query_line_+0.50` | float | 4.4% | 72 | min=-7.5, p25=0.5, med=1.5, mean=2.1082, p75=3.25, max=13 |
| `unit_+0.50` | float | 4.4% | 5 | min=-1, p25=-1, med=1, mean=0.2433, p75=1, max=1 |
| `line_old` | float | 0.0% | 68 | min=-7, p25=0.5, med=1.5, mean=2.0876, p75=3, max=12.5 |
| `hk_old` | float | 0.0% | 1,054 | min=0.05, p25=0.83, med=0.9, mean=0.9086, p75=0.975, max=9.192 |
| `eff_line_old` | float | 0.0% | 24,047 | min=-6.8034, p25=0.5801, med=1.7477, mean=2.2227, p75=3.2886, max=12.4261 |
| `hg` | int | 0.0% | 9 | min=0, p25=1, med=1, mean=1.5508, p75=2, max=8 |
| `ag` | int | 0.0% | 9 | min=0, p25=0, med=1, mean=1.2816, p75=2, max=8 |
| `hg_h1` | int | 0.0% | 7 | min=0, p25=0, med=0, mean=0.6919, p75=1, max=6 |
| `ag_h1` | int | 0.0% | 6 | min=0, p25=0, med=0, mean=0.5613, p75=1, max=5 |
| `hc` | int | 0.0% | 23 | min=0, p25=3, med=5, mean=5.3464, p75=7, max=26 |
| `ac` | int | 0.0% | 18 | min=0, p25=2, med=4, mean=4.2929, p75=6, max=18 |
| `hc_h1` | int | 0.0% | 14 | min=0, p25=1, med=2, mean=2.5168, p75=4, max=13 |
| `ac_h1` | int | 0.0% | 13 | min=0, p25=1, med=2, mean=2.0056, p75=3, max=12 |
| `hec` | int | 0.0% | 10 | min=0, p25=1, med=2, mean=1.9933, p75=3, max=9 |
| `aec` | int | 0.0% | 12 | min=0, p25=1, med=2, mean=2.2663, p75=3, max=11 |

**前 5 行样例**

| match_id | pair_id | season | league | kickoff_utc | season_round | rel_round | pool_tag | mcat | kind | market | market_key | side_tag | is_half | is_star | line | eff_line | hk_odds | unit | shift_line | shift_hk | shift_unit | score | opp_hk_odds | query_line_-0.50 | unit_-0.50 | query_line_-0.25 | unit_-0.25 | query_line_+0.00 | unit_+0.00 | query_line_+0.25 | unit_+0.25 | query_line_+0.50 | unit_+0.50 | line_old | hk_old | eff_line_old | hg | ag | hg_h1 | ag_h1 | hc | ac | hc_h1 | ac_h1 | hec | aec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 91714764 | 91714764_asian_handicap | 2023-24 | 西甲 | 2023-08-11T17:30:00+00:00 | 1 | 52 | Real_Asian | goal | hcap | 全场让球 | asian_handicap | home | 0 | 0 | 0.0 | -0.0432 | 0.9 | -1.0 | 0.25 | 0.594 | -1.0 | 0.7436616821218256 | 1.0300000000000002 | -0.5 | -1.0 | -0.25 | -1.0 | 0.0 | -1.0 | 0.25 | -1.0 | 0.5 | -1.0 | 0.0 | 0.9 | -0.0432 | 0 | 2 | 0 | 2 | 8 | 3 | 2 | 2 | 1 | 3 |
| 91714764 | 91714764_asian_handicap | 2023-24 | 西甲 | 2023-08-11T17:30:00+00:00 | 1 | 52 | Real_Asian | goal | hcap | 全场让球 | asian_handicap | away | 0 | 0 | -0.0 | 0.0432 | 1.03 | 1.0 | -0.25 | 0.684 | 1.0 | -0.8226731102017417 | 0.9000000000000001 | 0.5 | 1.0 | 0.25 | 1.0 | 0.0 | 1.0 | -0.25 | 1.0 | -0.5 | 1.0 | -0.0 | 1.03 | 0.0432 | 0 | 2 | 0 | 2 | 8 | 3 | 2 | 2 | 1 | 3 |
| 91714764 | 91714764_asian_handicap_half | 2023-24 | 西甲 | 2023-08-11T17:30:00+00:00 | 1 | 52 | Real_Asian | goal | hcap | 半场让球 | asian_handicap_half | home | 1 | 0 | 0.0 | -0.0173 | 0.875 | -1.0 | 0.25 | 0.367 | -1.0 | 0.7307124485196702 | 0.975 | -0.5 | -1.0 | -0.25 | -1.0 | 0.0 | -1.0 | 0.25 | -1.0 | 0.5 | -1.0 | 0.0 | 0.875 | -0.0173 | 0 | 2 | 0 | 2 | 8 | 3 | 2 | 2 | 1 | 3 |
| 91714764 | 91714764_asian_handicap_half | 2023-24 | 西甲 | 2023-08-11T17:30:00+00:00 | 1 | 52 | Real_Asian | goal | hcap | 半场让球 | asian_handicap_half | away | 1 | 0 | -0.0 | 0.0173 | 0.975 | 1.0 | -0.25 | 0.419 | 1.0 | -0.8339493139758711 | 0.8750000000000001 | 0.5 | 1.0 | 0.25 | 1.0 | 0.0 | 1.0 | -0.25 | 1.0 | -0.5 | 1.0 | -0.0 | 0.975 | 0.0173 | 0 | 2 | 0 | 2 | 8 | 3 | 2 | 2 | 1 | 3 |
| 91714764 | 91714764_away_card_ft | 2023-24 | 西甲 | 2023-08-11T17:30:00+00:00 | 1 | 52 | Derived_Star | card | team_total | 全场客队牌数* | away_card_ft | over | 0 | 1 | 2.0 | 2.2675 | 0.931 | 1.0 |  |  |  | -0.8575686401440643 | 0.861 | 2.5 | 1.0 | 2.25 | 1.0 | 2.0 | 1.0 | 1.75 | 1.0 | 1.5 | 1.0 | 2.0 | 0.931 | 2.2675 | 0 | 2 | 0 | 2 | 8 | 3 | 2 | 2 | 1 | 3 |

### `research/experiments/EXP-V31-WAVE2-BASELINE/outputs/audit_tables/settlement_diff.csv`

- **文件大小**：117.22 MB | **行数**：724,372 | **列数**：25 | **更新时间**：2026-12-05 06:15:04

| 列名 | 推断类型 | 缺失率 | 唯一值数 | 分布 / Top 值 |
| --- | --- | --- | --- | --- |
| `match_id` | float | 0.0% | 7,676 | min=111,088, p25=1.054e+09, med=2.124e+09, mean=2.132e+09, p75=3.2e+09, max=4.295e+09 |
| `market_key` | str | 0.0% | 21 | Top值: `asian_handicap` (5.3%), `home_goal_ft` (5.3%), `goal_line` (5.3%), `away_goal_ft` (5.3%), `corner_line` (5.3%) |
| `side_tag` | str | 0.0% | 6 | Top值: `over` (37.2%), `under` (37.2%), `away` (12.1%), `home` (12.1%), `no` (0.7%) |
| `line` | float | 5.1% | 65 | min=-7, p25=0.5, med=1.5, mean=2.1405, p75=3, max=12 |
| `unit_old` | float | 5.4% | 5 | min=-1, p25=-1, med=0, mean=0, p75=1, max=1 |
| `hk_odds_old` | float | 5.3% | 1,047 | min=0.291, p25=0.829, med=0.9, mean=0.9086, p75=0.979, max=2.568 |
| `kind_old` | str | 0.3% | 4 | Top值: `team_total` (48.2%), `total` (26.3%), `hcap` (24.1%), `btts` (1.4%) |
| `is_half_old` | float | 0.3% | 2 | min=0, p25=0, med=0, mean=0.3923, p75=1, max=1 |
| `unit_new` | float | 5.1% | 5 | min=-1, p25=-1, med=0, mean=0, p75=1, max=1 |
| `hk_odds_new` | float | 5.1% | 1,046 | min=0.291, p25=0.829, med=0.9, mean=0.9085, p75=0.978, max=2.568 |
| `price_origin` | str | 5.1% | 2 | Top值: `model_derived` (52.2%), `observed` (47.8%) |
| `kind_new` | str | 0.1% | 4 | Top值: `team_total` (48.2%), `total` (26.3%), `hcap` (24.1%), `btts` (1.4%) |
| `is_half_new` | float | 0.1% | 2 | min=0, p25=0, med=0, mean=0.3921, p75=1, max=1 |
| `_merge` | str | 0.0% | 3 | Top值: `both` (99.7%), `right_only` (0.3%), `left_only` (0.0%) |
| `line_old` | float | 5.3% | 65 | min=-7, p25=0.5, med=1.5, mean=2.1405, p75=3, max=12 |
| `line_new` | float | 5.1% | 65 | min=-7, p25=0.5, med=1.5, mean=2.1412, p75=3, max=12 |
| `price_origin_old` | empty | 100.0% | 0 | 全为空值 |
| `price_origin_new` | empty | 100.0% | 0 | 全为空值 |
| `pnl_old` | float | 0.0% | 1,546 | min=-11,638.7215, p25=-1, med=0, mean=-0.0808, p75=0.85, max=2.179 |
| `pnl_new` | float | 0.0% | 1,547 | min=-11,638.7215, p25=-1, med=0, mean=-0.081, p75=0.85, max=2.179 |
| `repair_class` | str | 0.0% | 4 | Top值: `unchanged` (99.7%), `contract_added` (0.3%), `contract_removed` (0.0%), `unit` (0.0%) |
| `comparison` | str | 0.0% | 3 | Top值: `early_dataset` (42.9%), `B0_selection` (28.5%), `T3_selection` (28.5%) |
| `delta_pnl` | float | 0.0% | 194 | min=-24.941, p25=0, med=0, mean=-0.0002, p75=0, max=2.1 |
| `contract_count` | float | 100.0% | 8 | min=80, p25=100, med=376, mean=60,363.3333, p75=51,960.5, max=310,008 |
| `record_type` | str | 0.0% | 2 | Top值: `contract_detail` (100.0%), `repair_class_summary` (0.0%) |

**前 5 行样例**

| match_id | market_key | side_tag | line | unit_old | hk_odds_old | kind_old | is_half_old | unit_new | hk_odds_new | price_origin | kind_new | is_half_new | _merge | line_old | line_new | price_origin_old | price_origin_new | pnl_old | pnl_new | repair_class | comparison | delta_pnl | contract_count | record_type |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 111088.0 | asian_handicap | away | 0.5 | -1.0 | 1.08 | hcap | 0.0 | -1.0 | 1.08 | observed | hcap | 0.0 | both | 0.5 | 0.5 |  |  | -1.0 | -1.0 | unchanged | early_dataset | 0.0 |  | contract_detail |
| 111088.0 | asian_handicap | home | -0.5 | 1.0 | 0.8200000000000001 | hcap | 0.0 | 1.0 | 0.8200000000000001 | observed | hcap | 0.0 | both | -0.5 | -0.5 |  |  | 0.8200000000000001 | 0.8200000000000001 | unchanged | early_dataset | 0.0 |  | contract_detail |
| 111088.0 | asian_handicap_half | away | 0.25 | 0.5 | 0.825 | hcap | 1.0 | 0.5 | 0.825 | observed | hcap | 1.0 | both | 0.25 | 0.25 |  |  | 0.4125 | 0.4125 | unchanged | early_dataset | 0.0 |  | contract_detail |
| 111088.0 | asian_handicap_half | home | -0.25 | -0.5 | 1.025 | hcap | 1.0 | -0.5 | 1.025 | observed | hcap | 1.0 | both | -0.25 | -0.25 |  |  | -0.5 | -0.5 | unchanged | early_dataset | 0.0 |  | contract_detail |
| 111088.0 | away_card_ft | over | 3.0 | 0.0 | 0.909 | team_total | 0.0 | 0.0 | 0.909 | model_derived | team_total | 0.0 | both | 3.0 | 3.0 |  |  | 0.0 | 0.0 | unchanged | early_dataset | 0.0 |  | contract_detail |

## 3. 模型权重 / Checkpoint（.npz）详情

| 文件路径 | 大小 | 更新时间 | 内部数组 (key: dtype(shape) [min, max]) |
| --- | --- | --- | --- |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2023-24_duals.npz` | 1.91 MB | 2026-12-06 05:18:20 | `s42__L6d__catboost`: float32(68742) [-0.3501, 0.3501]; `s42__L6c__catboost`: float32(68742) [-0.3574, 0.3574]; `s42__L3c__catboost`: float32(68742) [-0.3003, 0.3003]; `s42__L7d__catboost`: float32(68742) [-0.3501, 0.3501]; `s42__Lfh__catboost`: float32(68742) [-0.3501, 0.3501]; `s42__L1c__catboost`: float32(68742) [-0.2642, 0.2642]; `s2024__L6d__catboost`: float32(68742) [-0.3378, 0.3378]; `s2024__L6c__catboost`: float32(68742) [-0.3513, 0.3513]; `s2024__L3c__catboost`: float32(68742) [-0.3031, 0.3031]; `s2024__L7d__catboost`: float32(68742) [-0.3378, 0.3378]; `s2024__Lfh__catboost`: float32(68742) [-0.3378, 0.3378]; `s2024__L1c__catboost`: float32(68742) [-0.2345, 0.2345] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2024-25_duals.npz` | 1.89 MB | 2026-12-06 05:19:16 | `s42__L6d__catboost`: float32(68076) [-0.3096, 0.3096]; `s42__L6c__catboost`: float32(68076) [-0.2987, 0.2987]; `s42__L3c__catboost`: float32(68076) [-0.272, 0.272]; `s42__L7d__catboost`: float32(68076) [-0.3096, 0.3096]; `s42__Lfh__catboost`: float32(68076) [-0.3096, 0.3096]; `s42__L1c__catboost`: float32(68076) [-0.2258, 0.2258]; `s2024__L6d__catboost`: float32(68076) [-0.2934, 0.2934]; `s2024__L6c__catboost`: float32(68076) [-0.2905, 0.2905]; `s2024__L3c__catboost`: float32(68076) [-0.29, 0.29]; `s2024__L7d__catboost`: float32(68076) [-0.2934, 0.2934]; `s2024__Lfh__catboost`: float32(68076) [-0.2934, 0.2934]; `s2024__L1c__catboost`: float32(68076) [-0.2306, 0.2306] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2025-26_duals.npz` | 1.90 MB | 2026-12-06 05:20:06 | `s42__L6d__catboost`: float32(69054) [-0.2472, 0.2472]; `s42__L6c__catboost`: float32(69054) [-0.2442, 0.2442]; `s42__L3c__catboost`: float32(69054) [-0.2567, 0.2567]; `s42__L7d__catboost`: float32(69054) [-0.2472, 0.2472]; `s42__Lfh__catboost`: float32(69054) [-0.2472, 0.2472]; `s42__L1c__catboost`: float32(69054) [-0.1764, 0.1764]; `s2024__L6d__catboost`: float32(69054) [-0.2527, 0.2527]; `s2024__L6c__catboost`: float32(69054) [-0.2422, 0.2422]; `s2024__L3c__catboost`: float32(69054) [-0.2598, 0.2598]; `s2024__L7d__catboost`: float32(69054) [-0.2527, 0.2527]; `s2024__Lfh__catboost`: float32(69054) [-0.2527, 0.2527]; `s2024__L1c__catboost`: float32(69054) [-0.1841, 0.1841] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d3_l25/2026-27_duals.npz` | 0.67 MB | 2026-12-06 05:22:45 | `s42__L6d__catboost`: float32(24018) [-0.2062, 0.2062]; `s42__L6c__catboost`: float32(24018) [-0.2043, 0.2043]; `s42__L3c__catboost`: float32(24018) [-0.1855, 0.1855]; `s42__L7d__catboost`: float32(24018) [-0.2062, 0.2062]; `s42__Lfh__catboost`: float32(24018) [-0.2062, 0.2062]; `s42__L1c__catboost`: float32(24018) [-0.1416, 0.1416]; `s2024__L6d__catboost`: float32(24018) [-0.2125, 0.2125]; `s2024__L6c__catboost`: float32(24018) [-0.2055, 0.2055]; `s2024__L3c__catboost`: float32(24018) [-0.1994, 0.1994]; `s2024__L7d__catboost`: float32(24018) [-0.2125, 0.2125]; `s2024__Lfh__catboost`: float32(24018) [-0.2125, 0.2125]; `s2024__L1c__catboost`: float32(24018) [-0.1501, 0.1501] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2023-24_duals.npz` | 1.91 MB | 2026-12-06 05:18:53 | `s42__L6d__catboost`: float32(68742) [-0.331, 0.331]; `s42__L6c__catboost`: float32(68742) [-0.3118, 0.3118]; `s42__L3c__catboost`: float32(68742) [-0.3139, 0.3139]; `s42__L7d__catboost`: float32(68742) [-0.331, 0.331]; `s42__Lfh__catboost`: float32(68742) [-0.331, 0.331]; `s42__L1c__catboost`: float32(68742) [-0.2123, 0.2123]; `s2024__L6d__catboost`: float32(68742) [-0.3041, 0.3041]; `s2024__L6c__catboost`: float32(68742) [-0.2854, 0.2854]; `s2024__L3c__catboost`: float32(68742) [-0.2744, 0.2744]; `s2024__L7d__catboost`: float32(68742) [-0.3041, 0.3041]; `s2024__Lfh__catboost`: float32(68742) [-0.3041, 0.3041]; `s2024__L1c__catboost`: float32(68742) [-0.2109, 0.2109] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2024-25_duals.npz` | 1.89 MB | 2026-12-06 05:19:59 | `s42__L6d__catboost`: float32(68076) [-0.2934, 0.2934]; `s42__L6c__catboost`: float32(68076) [-0.3213, 0.3213]; `s42__L3c__catboost`: float32(68076) [-0.3065, 0.3065]; `s42__L7d__catboost`: float32(68076) [-0.2934, 0.2934]; `s42__Lfh__catboost`: float32(68076) [-0.2934, 0.2934]; `s42__L1c__catboost`: float32(68076) [-0.2184, 0.2184]; `s2024__L6d__catboost`: float32(68076) [-0.3031, 0.3031]; `s2024__L6c__catboost`: float32(68076) [-0.3054, 0.3054]; `s2024__L3c__catboost`: float32(68076) [-0.3007, 0.3007]; `s2024__L7d__catboost`: float32(68076) [-0.3031, 0.3031]; `s2024__Lfh__catboost`: float32(68076) [-0.3031, 0.3031]; `s2024__L1c__catboost`: float32(68076) [-0.2194, 0.2194] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2025-26_duals.npz` | 1.90 MB | 2026-12-06 05:20:55 | `s42__L6d__catboost`: float32(69054) [-0.2445, 0.2445]; `s42__L6c__catboost`: float32(69054) [-0.255, 0.255]; `s42__L3c__catboost`: float32(69054) [-0.2678, 0.2678]; `s42__L7d__catboost`: float32(69054) [-0.2445, 0.2445]; `s42__Lfh__catboost`: float32(69054) [-0.2445, 0.2445]; `s42__L1c__catboost`: float32(69054) [-0.1857, 0.1857]; `s2024__L6d__catboost`: float32(69054) [-0.2344, 0.2344]; `s2024__L6c__catboost`: float32(69054) [-0.2381, 0.2381]; `s2024__L3c__catboost`: float32(69054) [-0.2549, 0.2549]; `s2024__L7d__catboost`: float32(69054) [-0.2344, 0.2344]; `s2024__Lfh__catboost`: float32(69054) [-0.2344, 0.2344]; `s2024__L1c__catboost`: float32(69054) [-0.1763, 0.1763] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_cb_d4_l50/2026-27_duals.npz` | 0.67 MB | 2026-12-06 05:23:50 | `s42__L6d__catboost`: float32(24018) [-0.2049, 0.2049]; `s42__L6c__catboost`: float32(24018) [-0.2029, 0.2029]; `s42__L3c__catboost`: float32(24018) [-0.1977, 0.1977]; `s42__L7d__catboost`: float32(24018) [-0.2049, 0.2049]; `s42__Lfh__catboost`: float32(24018) [-0.2049, 0.2049]; `s42__L1c__catboost`: float32(24018) [-0.1508, 0.1508]; `s2024__L6d__catboost`: float32(24018) [-0.2083, 0.2083]; `s2024__L6c__catboost`: float32(24018) [-0.2044, 0.2044]; `s2024__L3c__catboost`: float32(24018) [-0.1954, 0.1954]; `s2024__L7d__catboost`: float32(24018) [-0.2083, 0.2083]; `s2024__Lfh__catboost`: float32(24018) [-0.2083, 0.2083]; `s2024__L1c__catboost`: float32(24018) [-0.1567, 0.1567] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2023-24_duals.npz` | 1.91 MB | 2026-12-06 05:19:09 | `s42__L6d__mlp`: float32(68742) [-0.6086, 0.6086]; `s42__L6c__mlp`: float32(68742) [-0.715, 0.715]; `s42__L3c__mlp`: float32(68742) [-0.3221, 0.3221]; `s42__L7d__mlp`: float32(68742) [-0.6086, 0.6086]; `s42__Lfh__mlp`: float32(68742) [-0.6086, 0.6086]; `s42__L1c__mlp`: float32(68742) [-0.1506, 0.1506]; `s2024__L6d__mlp`: float32(68742) [-0.6231, 0.6231]; `s2024__L6c__mlp`: float32(68742) [-0.7306, 0.7306]; `s2024__L3c__mlp`: float32(68742) [-0.3247, 0.3247]; `s2024__L7d__mlp`: float32(68742) [-0.6231, 0.6231]; `s2024__Lfh__mlp`: float32(68742) [-0.6231, 0.6231]; `s2024__L1c__mlp`: float32(68742) [-0.1314, 0.1314] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2024-25_duals.npz` | 1.90 MB | 2026-12-06 05:20:38 | `s42__L6d__mlp`: float32(68076) [-0.4402, 0.4402]; `s42__L6c__mlp`: float32(68076) [-0.3237, 0.3237]; `s42__L3c__mlp`: float32(68076) [-0.2524, 0.2524]; `s42__L7d__mlp`: float32(68076) [-0.4402, 0.4402]; `s42__Lfh__mlp`: float32(68076) [-0.4402, 0.4402]; `s42__L1c__mlp`: float32(68076) [-0.1393, 0.1393]; `s2024__L6d__mlp`: float32(68076) [-0.3987, 0.3987]; `s2024__L6c__mlp`: float32(68076) [-0.4729, 0.4729]; `s2024__L3c__mlp`: float32(68076) [-0.287, 0.287]; `s2024__L7d__mlp`: float32(68076) [-0.3987, 0.3987]; `s2024__Lfh__mlp`: float32(68076) [-0.3987, 0.3987]; `s2024__L1c__mlp`: float32(68076) [-0.1595, 0.1595] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2025-26_duals.npz` | 1.92 MB | 2026-12-06 05:22:50 | `s42__L6d__mlp`: float32(69054) [-0.2908, 0.2908]; `s42__L6c__mlp`: float32(69054) [-0.2689, 0.2689]; `s42__L3c__mlp`: float32(69054) [-0.1744, 0.1744]; `s42__L7d__mlp`: float32(69054) [-0.2908, 0.2908]; `s42__Lfh__mlp`: float32(69054) [-0.2908, 0.2908]; `s42__L1c__mlp`: float32(69054) [-0.1318, 0.1318]; `s2024__L6d__mlp`: float32(69054) [-0.2685, 0.2685]; `s2024__L6c__mlp`: float32(69054) [-0.3351, 0.3351]; `s2024__L3c__mlp`: float32(69054) [-0.1913, 0.1913]; `s2024__L7d__mlp`: float32(69054) [-0.2685, 0.2685]; `s2024__Lfh__mlp`: float32(69054) [-0.2685, 0.2685]; `s2024__L1c__mlp`: float32(69054) [-0.1412, 0.1412] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/E2_mlp_reg/2026-27_duals.npz` | 0.67 MB | 2026-12-06 05:24:11 | `s42__L6d__mlp`: float32(24018) [-0.2406, 0.2406]; `s42__L6c__mlp`: float32(24018) [-0.2087, 0.2087]; `s42__L3c__mlp`: float32(24018) [-0.1428, 0.1428]; `s42__L7d__mlp`: float32(24018) [-0.2406, 0.2406]; `s42__Lfh__mlp`: float32(24018) [-0.2406, 0.2406]; `s42__L1c__mlp`: float32(24018) [-0.0986, 0.0986]; `s2024__L6d__mlp`: float32(24018) [-0.2232, 0.2232]; `s2024__L6c__mlp`: float32(24018) [-0.2251, 0.2251]; `s2024__L3c__mlp`: float32(24018) [-0.1799, 0.1799]; `s2024__L7d__mlp`: float32(24018) [-0.2232, 0.2232]; `s2024__Lfh__mlp`: float32(24018) [-0.2232, 0.2232]; `s2024__L1c__mlp`: float32(24018) [-0.105, 0.105] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2023-24_duals.npz` | 11.47 MB | 2026-12-06 05:06:27 | `s42__L6d__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s42__L6d__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s42__L6d__krr_nys`: float32(68742) [-0.1369, 0.1369]; `s42__L6d__lgb_reg`: float32(68742) [-0.387, 0.387]; `s42__L6d__xgb_reg`: float32(68742) [-0.3718, 0.3718]; `s42__L6d__lgb_cls`: float32(68742) [-0.7663, 0.7663]; `s42__L6c__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s42__L6c__cls_bt`: float32(68742) [-1.0259, 1.0259]; `s42__L6c__krr_nys`: float32(68742) [-0.1392, 0.1392]; `s42__L6c__lgb_reg`: float32(68742) [-0.3991, 0.3991]; `s42__L6c__xgb_reg`: float32(68742) [-0.3982, 0.3982]; `s42__L6c__lgb_cls`: float32(68742) [-0.7302, 0.7302]; `s42__L3c__lin_reg`: float32(68742) [-0.3844, 0.3844]; `s42__L3c__cls_bt`: float32(68742) [-0.9383, 0.9383]; `s42__L3c__krr_nys`: float32(68742) [-0.1425, 0.1425]; `s42__L3c__lgb_reg`: float32(68742) [-0.3606, 0.3606]; `s42__L3c__xgb_reg`: float32(68742) [-0.362, 0.362]; `s42__L3c__lgb_cls`: float32(68742) [-0.7348, 0.7348]; `s42__L7d__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s42__L7d__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s42__L7d__krr_nys`: float32(68742) [-0.1369, 0.1369]; `s42__L7d__lgb_reg`: float32(68742) [-0.387, 0.387]; `s42__L7d__xgb_reg`: float32(68742) [-0.3718, 0.3718]; `s42__L7d__lgb_cls`: float32(68742) [-0.7663, 0.7663]; `s42__Lfh__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s42__Lfh__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s42__Lfh__krr_nys`: float32(68742) [-0.1369, 0.1369]; `s42__Lfh__lgb_reg`: float32(68742) [-0.3957, 0.3957]; `s42__Lfh__xgb_reg`: float32(68742) [-0.3718, 0.3718]; `s42__Lfh__lgb_cls`: float32(68742) [-0.9339, 0.9339]; `s42__L1c__lin_reg`: float32(68742) [-0.312, 0.312]; `s42__L1c__cls_bt`: float32(68742) [-0.7312, 0.7312]; `s42__L1c__krr_nys`: float32(68742) [-0.1172, 0.1172]; `s42__L1c__lgb_reg`: float32(68742) [-0.212, 0.212]; `s42__L1c__xgb_reg`: float32(68742) [-0.1953, 0.1953]; `s42__L1c__lgb_cls`: float32(68742) [-0.5408, 0.5408]; `s2024__L6d__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s2024__L6d__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s2024__L6d__krr_nys`: float32(68742) [-0.1368, 0.1368]; `s2024__L6d__lgb_reg`: float32(68742) [-0.3978, 0.3978]; `s2024__L6d__xgb_reg`: float32(68742) [-0.3592, 0.3592]; `s2024__L6d__lgb_cls`: float32(68742) [-0.7714, 0.7714]; `s2024__L6c__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s2024__L6c__cls_bt`: float32(68742) [-1.0259, 1.0259]; `s2024__L6c__krr_nys`: float32(68742) [-0.1391, 0.1391]; `s2024__L6c__lgb_reg`: float32(68742) [-0.4072, 0.4072]; `s2024__L6c__xgb_reg`: float32(68742) [-0.3854, 0.3854]; `s2024__L6c__lgb_cls`: float32(68742) [-0.7901, 0.7901]; `s2024__L3c__lin_reg`: float32(68742) [-0.3844, 0.3844]; `s2024__L3c__cls_bt`: float32(68742) [-0.9383, 0.9383]; `s2024__L3c__krr_nys`: float32(68742) [-0.1425, 0.1425]; `s2024__L3c__lgb_reg`: float32(68742) [-0.3686, 0.3686]; `s2024__L3c__xgb_reg`: float32(68742) [-0.3327, 0.3327]; `s2024__L3c__lgb_cls`: float32(68742) [-0.7259, 0.7259]; `s2024__L7d__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s2024__L7d__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s2024__L7d__krr_nys`: float32(68742) [-0.1368, 0.1368]; `s2024__L7d__lgb_reg`: float32(68742) [-0.3978, 0.3978]; `s2024__L7d__xgb_reg`: float32(68742) [-0.3592, 0.3592]; `s2024__L7d__lgb_cls`: float32(68742) [-0.7714, 0.7714]; `s2024__Lfh__lin_reg`: float32(68742) [-0.3825, 0.3825]; `s2024__Lfh__cls_bt`: float32(68742) [-1.0316, 1.0316]; `s2024__Lfh__krr_nys`: float32(68742) [-0.1368, 0.1368]; `s2024__Lfh__lgb_reg`: float32(68742) [-0.3978, 0.3978]; `s2024__Lfh__xgb_reg`: float32(68742) [-0.3592, 0.3592]; `s2024__Lfh__lgb_cls`: float32(68742) [-0.9098, 0.9098]; `s2024__L1c__lin_reg`: float32(68742) [-0.312, 0.312]; `s2024__L1c__cls_bt`: float32(68742) [-0.7312, 0.7312]; `s2024__L1c__krr_nys`: float32(68742) [-0.1173, 0.1173]; `s2024__L1c__lgb_reg`: float32(68742) [-0.2116, 0.2116]; `s2024__L1c__xgb_reg`: float32(68742) [-0.2014, 0.2014]; `s2024__L1c__lgb_cls`: float32(68742) [-0.5591, 0.5591] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2024-25_duals.npz` | 11.36 MB | 2026-12-06 05:07:49 | `s42__L6d__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s42__L6d__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s42__L6d__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s42__L6d__lgb_reg`: float32(68076) [-0.3695, 0.3695]; `s42__L6d__xgb_reg`: float32(68076) [-0.369, 0.369]; `s42__L6d__lgb_cls`: float32(68076) [-0.7888, 0.7888]; `s42__L6c__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s42__L6c__cls_bt`: float32(68076) [-0.9155, 0.9155]; `s42__L6c__krr_nys`: float32(68076) [-0.155, 0.155]; `s42__L6c__lgb_reg`: float32(68076) [-0.374, 0.374]; `s42__L6c__xgb_reg`: float32(68076) [-0.3744, 0.3744]; `s42__L6c__lgb_cls`: float32(68076) [-0.7741, 0.7741]; `s42__L3c__lin_reg`: float32(68076) [-0.3302, 0.3302]; `s42__L3c__cls_bt`: float32(68076) [-0.7799, 0.7799]; `s42__L3c__krr_nys`: float32(68076) [-0.154, 0.154]; `s42__L3c__lgb_reg`: float32(68076) [-0.3563, 0.3563]; `s42__L3c__xgb_reg`: float32(68076) [-0.3473, 0.3473]; `s42__L3c__lgb_cls`: float32(68076) [-0.7144, 0.7144]; `s42__L7d__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s42__L7d__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s42__L7d__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s42__L7d__lgb_reg`: float32(68076) [-0.3695, 0.3695]; `s42__L7d__xgb_reg`: float32(68076) [-0.369, 0.369]; `s42__L7d__lgb_cls`: float32(68076) [-0.7888, 0.7888]; `s42__Lfh__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s42__Lfh__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s42__Lfh__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s42__Lfh__lgb_reg`: float32(68076) [-0.3695, 0.3695]; `s42__Lfh__xgb_reg`: float32(68076) [-0.369, 0.369]; `s42__Lfh__lgb_cls`: float32(68076) [-0.9485, 0.9485]; `s42__L1c__lin_reg`: float32(68076) [-0.2665, 0.2665]; `s42__L1c__cls_bt`: float32(68076) [-0.5963, 0.5963]; `s42__L1c__krr_nys`: float32(68076) [-0.1094, 0.1094]; `s42__L1c__lgb_reg`: float32(68076) [-0.2188, 0.2188]; `s42__L1c__xgb_reg`: float32(68076) [-0.2167, 0.2167]; `s42__L1c__lgb_cls`: float32(68076) [-0.5242, 0.5242]; `s2024__L6d__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s2024__L6d__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s2024__L6d__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s2024__L6d__lgb_reg`: float32(68076) [-0.3807, 0.3807]; `s2024__L6d__xgb_reg`: float32(68076) [-0.3709, 0.3709]; `s2024__L6d__lgb_cls`: float32(68076) [-0.8129, 0.8129]; `s2024__L6c__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s2024__L6c__cls_bt`: float32(68076) [-0.9155, 0.9155]; `s2024__L6c__krr_nys`: float32(68076) [-0.1549, 0.1549]; `s2024__L6c__lgb_reg`: float32(68076) [-0.3885, 0.3885]; `s2024__L6c__xgb_reg`: float32(68076) [-0.3559, 0.3559]; `s2024__L6c__lgb_cls`: float32(68076) [-0.7891, 0.7891]; `s2024__L3c__lin_reg`: float32(68076) [-0.3302, 0.3302]; `s2024__L3c__cls_bt`: float32(68076) [-0.7799, 0.7799]; `s2024__L3c__krr_nys`: float32(68076) [-0.154, 0.154]; `s2024__L3c__lgb_reg`: float32(68076) [-0.3544, 0.3544]; `s2024__L3c__xgb_reg`: float32(68076) [-0.3502, 0.3502]; `s2024__L3c__lgb_cls`: float32(68076) [-0.7402, 0.7402]; `s2024__L7d__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s2024__L7d__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s2024__L7d__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s2024__L7d__lgb_reg`: float32(68076) [-0.3807, 0.3807]; `s2024__L7d__xgb_reg`: float32(68076) [-0.3709, 0.3709]; `s2024__L7d__lgb_cls`: float32(68076) [-0.8129, 0.8129]; `s2024__Lfh__lin_reg`: float32(68076) [-0.3494, 0.3494]; `s2024__Lfh__cls_bt`: float32(68076) [-0.8995, 0.8995]; `s2024__Lfh__krr_nys`: float32(68076) [-0.1525, 0.1525]; `s2024__Lfh__lgb_reg`: float32(68076) [-0.3807, 0.3807]; `s2024__Lfh__xgb_reg`: float32(68076) [-0.3709, 0.3709]; `s2024__Lfh__lgb_cls`: float32(68076) [-0.9394, 0.9394]; `s2024__L1c__lin_reg`: float32(68076) [-0.2665, 0.2665]; `s2024__L1c__cls_bt`: float32(68076) [-0.5963, 0.5963]; `s2024__L1c__krr_nys`: float32(68076) [-0.1096, 0.1096]; `s2024__L1c__lgb_reg`: float32(68076) [-0.2159, 0.2159]; `s2024__L1c__xgb_reg`: float32(68076) [-0.2107, 0.2107]; `s2024__L1c__lgb_cls`: float32(68076) [-0.5214, 0.5214] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2025-26_duals.npz` | 11.50 MB | 2026-12-06 05:09:09 | `s42__L6d__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s42__L6d__cls_bt`: float32(69054) [-0.868, 0.868]; `s42__L6d__krr_nys`: float32(69054) [-0.147, 0.147]; `s42__L6d__lgb_reg`: float32(69054) [-0.2906, 0.2906]; `s42__L6d__xgb_reg`: float32(69054) [-0.281, 0.281]; `s42__L6d__lgb_cls`: float32(69054) [-0.7649, 0.7649]; `s42__L6c__lin_reg`: float32(69054) [-0.3083, 0.3083]; `s42__L6c__cls_bt`: float32(69054) [-0.8915, 0.8915]; `s42__L6c__krr_nys`: float32(69054) [-0.1493, 0.1493]; `s42__L6c__lgb_reg`: float32(69054) [-0.2921, 0.2921]; `s42__L6c__xgb_reg`: float32(69054) [-0.2916, 0.2916]; `s42__L6c__lgb_cls`: float32(69054) [-0.7871, 0.7871]; `s42__L3c__lin_reg`: float32(69054) [-0.2837, 0.2837]; `s42__L3c__cls_bt`: float32(69054) [-0.6695, 0.6695]; `s42__L3c__krr_nys`: float32(69054) [-0.1574, 0.1574]; `s42__L3c__lgb_reg`: float32(69054) [-0.2934, 0.2934]; `s42__L3c__xgb_reg`: float32(69054) [-0.3034, 0.3034]; `s42__L3c__lgb_cls`: float32(69054) [-0.6134, 0.6134]; `s42__L7d__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s42__L7d__cls_bt`: float32(69054) [-0.868, 0.868]; `s42__L7d__krr_nys`: float32(69054) [-0.147, 0.147]; `s42__L7d__lgb_reg`: float32(69054) [-0.2906, 0.2906]; `s42__L7d__xgb_reg`: float32(69054) [-0.281, 0.281]; `s42__L7d__lgb_cls`: float32(69054) [-0.7649, 0.7649]; `s42__Lfh__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s42__Lfh__cls_bt`: float32(69054) [-0.868, 0.868]; `s42__Lfh__krr_nys`: float32(69054) [-0.147, 0.147]; `s42__Lfh__lgb_reg`: float32(69054) [-0.2906, 0.2906]; `s42__Lfh__xgb_reg`: float32(69054) [-0.281, 0.281]; `s42__Lfh__lgb_cls`: float32(69054) [-0.9161, 0.9161]; `s42__L1c__lin_reg`: float32(69054) [-0.2464, 0.2464]; `s42__L1c__cls_bt`: float32(69054) [-0.5379, 0.5379]; `s42__L1c__krr_nys`: float32(69054) [-0.1137, 0.1137]; `s42__L1c__lgb_reg`: float32(69054) [-0.1795, 0.1795]; `s42__L1c__xgb_reg`: float32(69054) [-0.1811, 0.1811]; `s42__L1c__lgb_cls`: float32(69054) [-0.4273, 0.4273]; `s2024__L6d__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s2024__L6d__cls_bt`: float32(69054) [-0.868, 0.868]; `s2024__L6d__krr_nys`: float32(69054) [-0.147, 0.147]; `s2024__L6d__lgb_reg`: float32(69054) [-0.2785, 0.2785]; `s2024__L6d__xgb_reg`: float32(69054) [-0.2845, 0.2845]; `s2024__L6d__lgb_cls`: float32(69054) [-0.7837, 0.7837]; `s2024__L6c__lin_reg`: float32(69054) [-0.3083, 0.3083]; `s2024__L6c__cls_bt`: float32(69054) [-0.8915, 0.8915]; `s2024__L6c__krr_nys`: float32(69054) [-0.1493, 0.1493]; `s2024__L6c__lgb_reg`: float32(69054) [-0.2985, 0.2985]; `s2024__L6c__xgb_reg`: float32(69054) [-0.2794, 0.2794]; `s2024__L6c__lgb_cls`: float32(69054) [-0.7394, 0.7394]; `s2024__L3c__lin_reg`: float32(69054) [-0.2837, 0.2837]; `s2024__L3c__cls_bt`: float32(69054) [-0.6695, 0.6695]; `s2024__L3c__krr_nys`: float32(69054) [-0.1574, 0.1574]; `s2024__L3c__lgb_reg`: float32(69054) [-0.2977, 0.2977]; `s2024__L3c__xgb_reg`: float32(69054) [-0.2912, 0.2912]; `s2024__L3c__lgb_cls`: float32(69054) [-0.6118, 0.6118]; `s2024__L7d__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s2024__L7d__cls_bt`: float32(69054) [-0.868, 0.868]; `s2024__L7d__krr_nys`: float32(69054) [-0.147, 0.147]; `s2024__L7d__lgb_reg`: float32(69054) [-0.2785, 0.2785]; `s2024__L7d__xgb_reg`: float32(69054) [-0.2845, 0.2845]; `s2024__L7d__lgb_cls`: float32(69054) [-0.7837, 0.7837]; `s2024__Lfh__lin_reg`: float32(69054) [-0.3056, 0.3056]; `s2024__Lfh__cls_bt`: float32(69054) [-0.868, 0.868]; `s2024__Lfh__krr_nys`: float32(69054) [-0.147, 0.147]; `s2024__Lfh__lgb_reg`: float32(69054) [-0.2785, 0.2785]; `s2024__Lfh__xgb_reg`: float32(69054) [-0.2845, 0.2845]; `s2024__Lfh__lgb_cls`: float32(69054) [-0.9573, 0.9573]; `s2024__L1c__lin_reg`: float32(69054) [-0.2464, 0.2464]; `s2024__L1c__cls_bt`: float32(69054) [-0.5379, 0.5379]; `s2024__L1c__krr_nys`: float32(69054) [-0.1137, 0.1137]; `s2024__L1c__lgb_reg`: float32(69054) [-0.1903, 0.1903]; `s2024__L1c__xgb_reg`: float32(69054) [-0.1808, 0.1808]; `s2024__L1c__lgb_cls`: float32(69054) [-0.4416, 0.4416] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/early/V32_BASE/2026-27_duals.npz` | 4.01 MB | 2026-12-06 05:10:06 | `s42__L6d__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s42__L6d__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s42__L6d__krr_nys`: float32(24018) [-0.1148, 0.1148]; `s42__L6d__lgb_reg`: float32(24018) [-0.2594, 0.2594]; `s42__L6d__xgb_reg`: float32(24018) [-0.26, 0.26]; `s42__L6d__lgb_cls`: float32(24018) [-0.6974, 0.6974]; `s42__L6c__lin_reg`: float32(24018) [-0.2785, 0.2785]; `s42__L6c__cls_bt`: float32(24018) [-0.7178, 0.7178]; `s42__L6c__krr_nys`: float32(24018) [-0.1188, 0.1188]; `s42__L6c__lgb_reg`: float32(24018) [-0.2399, 0.2399]; `s42__L6c__xgb_reg`: float32(24018) [-0.2497, 0.2497]; `s42__L6c__lgb_cls`: float32(24018) [-0.7043, 0.7043]; `s42__L3c__lin_reg`: float32(24018) [-0.2444, 0.2444]; `s42__L3c__cls_bt`: float32(24018) [-0.6468, 0.6468]; `s42__L3c__krr_nys`: float32(24018) [-0.1314, 0.1314]; `s42__L3c__lgb_reg`: float32(24018) [-0.2393, 0.2393]; `s42__L3c__xgb_reg`: float32(24018) [-0.2374, 0.2374]; `s42__L3c__lgb_cls`: float32(24018) [-0.5426, 0.5426]; `s42__L7d__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s42__L7d__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s42__L7d__krr_nys`: float32(24018) [-0.1148, 0.1148]; `s42__L7d__lgb_reg`: float32(24018) [-0.2594, 0.2594]; `s42__L7d__xgb_reg`: float32(24018) [-0.26, 0.26]; `s42__L7d__lgb_cls`: float32(24018) [-0.6974, 0.6974]; `s42__Lfh__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s42__Lfh__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s42__Lfh__krr_nys`: float32(24018) [-0.1148, 0.1148]; `s42__Lfh__lgb_reg`: float32(24018) [-0.2594, 0.2594]; `s42__Lfh__xgb_reg`: float32(24018) [-0.26, 0.26]; `s42__Lfh__lgb_cls`: float32(24018) [-0.8655, 0.8655]; `s42__L1c__lin_reg`: float32(24018) [-0.1935, 0.1935]; `s42__L1c__cls_bt`: float32(24018) [-0.4127, 0.4127]; `s42__L1c__krr_nys`: float32(24018) [-0.1053, 0.1053]; `s42__L1c__lgb_reg`: float32(24018) [-0.155, 0.155]; `s42__L1c__xgb_reg`: float32(24018) [-0.1589, 0.1589]; `s42__L1c__lgb_cls`: float32(24018) [-0.4263, 0.4263]; `s2024__L6d__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s2024__L6d__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s2024__L6d__krr_nys`: float32(24018) [-0.115, 0.115]; `s2024__L6d__lgb_reg`: float32(24018) [-0.2462, 0.2462]; `s2024__L6d__xgb_reg`: float32(24018) [-0.2475, 0.2475]; `s2024__L6d__lgb_cls`: float32(24018) [-0.6803, 0.6803]; `s2024__L6c__lin_reg`: float32(24018) [-0.2785, 0.2785]; `s2024__L6c__cls_bt`: float32(24018) [-0.7178, 0.7178]; `s2024__L6c__krr_nys`: float32(24018) [-0.1191, 0.1191]; `s2024__L6c__lgb_reg`: float32(24018) [-0.2452, 0.2452]; `s2024__L6c__xgb_reg`: float32(24018) [-0.2505, 0.2505]; `s2024__L6c__lgb_cls`: float32(24018) [-0.6989, 0.6989]; `s2024__L3c__lin_reg`: float32(24018) [-0.2444, 0.2444]; `s2024__L3c__cls_bt`: float32(24018) [-0.6468, 0.6468]; `s2024__L3c__krr_nys`: float32(24018) [-0.1313, 0.1313]; `s2024__L3c__lgb_reg`: float32(24018) [-0.2554, 0.2554]; `s2024__L3c__xgb_reg`: float32(24018) [-0.2298, 0.2298]; `s2024__L3c__lgb_cls`: float32(24018) [-0.5738, 0.5738]; `s2024__L7d__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s2024__L7d__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s2024__L7d__krr_nys`: float32(24018) [-0.115, 0.115]; `s2024__L7d__lgb_reg`: float32(24018) [-0.2462, 0.2462]; `s2024__L7d__xgb_reg`: float32(24018) [-0.2475, 0.2475]; `s2024__L7d__lgb_cls`: float32(24018) [-0.6803, 0.6803]; `s2024__Lfh__lin_reg`: float32(24018) [-0.2722, 0.2722]; `s2024__Lfh__cls_bt`: float32(24018) [-0.7007, 0.7007]; `s2024__Lfh__krr_nys`: float32(24018) [-0.115, 0.115]; `s2024__Lfh__lgb_reg`: float32(24018) [-0.2462, 0.2462]; `s2024__Lfh__xgb_reg`: float32(24018) [-0.2475, 0.2475]; `s2024__Lfh__lgb_cls`: float32(24018) [-0.9017, 0.9017]; `s2024__L1c__lin_reg`: float32(24018) [-0.1935, 0.1935]; `s2024__L1c__cls_bt`: float32(24018) [-0.4127, 0.4127]; `s2024__L1c__krr_nys`: float32(24018) [-0.1051, 0.1051]; `s2024__L1c__lgb_reg`: float32(24018) [-0.1548, 0.1548]; `s2024__L1c__xgb_reg`: float32(24018) [-0.1519, 0.1519]; `s2024__L1c__lgb_cls`: float32(24018) [-0.4172, 0.4172] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2023-24_duals.npz` | 1.91 MB | 2026-12-06 04:23:07 | `s42__L6d__catboost`: float32(68742) [-0.3359, 0.3359]; `s42__L6c__catboost`: float32(68742) [-0.3206, 0.3206]; `s42__L3c__catboost`: float32(68742) [-0.3064, 0.3064]; `s42__L7d__catboost`: float32(68742) [-0.3359, 0.3359]; `s42__Lfh__catboost`: float32(68742) [-0.3359, 0.3359]; `s42__L1c__catboost`: float32(68742) [-0.2156, 0.2156]; `s2024__L6d__catboost`: float32(68742) [-0.3555, 0.3555]; `s2024__L6c__catboost`: float32(68742) [-0.3594, 0.3594]; `s2024__L3c__catboost`: float32(68742) [-0.313, 0.313]; `s2024__L7d__catboost`: float32(68742) [-0.3555, 0.3555]; `s2024__Lfh__catboost`: float32(68742) [-0.3555, 0.3555]; `s2024__L1c__catboost`: float32(68742) [-0.2723, 0.2723] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2024-25_duals.npz` | 1.89 MB | 2026-12-06 04:24:10 | `s42__L6d__catboost`: float32(68076) [-0.3129, 0.3129]; `s42__L6c__catboost`: float32(68076) [-0.309, 0.309]; `s42__L3c__catboost`: float32(68076) [-0.2963, 0.2963]; `s42__L7d__catboost`: float32(68076) [-0.3129, 0.3129]; `s42__Lfh__catboost`: float32(68076) [-0.3129, 0.3129]; `s42__L1c__catboost`: float32(68076) [-0.2432, 0.2432]; `s2024__L6d__catboost`: float32(68076) [-0.3161, 0.3161]; `s2024__L6c__catboost`: float32(68076) [-0.3346, 0.3346]; `s2024__L3c__catboost`: float32(68076) [-0.3019, 0.3019]; `s2024__L7d__catboost`: float32(68076) [-0.3161, 0.3161]; `s2024__Lfh__catboost`: float32(68076) [-0.3161, 0.3161]; `s2024__L1c__catboost`: float32(68076) [-0.2417, 0.2417] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2025-26_duals.npz` | 1.90 MB | 2026-12-06 04:25:07 | `s42__L6d__catboost`: float32(69054) [-0.2544, 0.2544]; `s42__L6c__catboost`: float32(69054) [-0.2632, 0.2632]; `s42__L3c__catboost`: float32(69054) [-0.2456, 0.2456]; `s42__L7d__catboost`: float32(69054) [-0.2544, 0.2544]; `s42__Lfh__catboost`: float32(69054) [-0.2544, 0.2544]; `s42__L1c__catboost`: float32(69054) [-0.1811, 0.1811]; `s2024__L6d__catboost`: float32(69054) [-0.2543, 0.2543]; `s2024__L6c__catboost`: float32(69054) [-0.258, 0.258]; `s2024__L3c__catboost`: float32(69054) [-0.2594, 0.2594]; `s2024__L7d__catboost`: float32(69054) [-0.2543, 0.2543]; `s2024__Lfh__catboost`: float32(69054) [-0.2543, 0.2543]; `s2024__L1c__catboost`: float32(69054) [-0.1801, 0.1801] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d3_l25/2026-27_duals.npz` | 0.67 MB | 2026-12-06 04:28:08 | `s42__L6d__catboost`: float32(24018) [-0.2121, 0.2121]; `s42__L6c__catboost`: float32(24018) [-0.2066, 0.2066]; `s42__L3c__catboost`: float32(24018) [-0.1808, 0.1808]; `s42__L7d__catboost`: float32(24018) [-0.2085, 0.2085]; `s42__Lfh__catboost`: float32(24018) [-0.2085, 0.2085]; `s42__L1c__catboost`: float32(24018) [-0.1331, 0.1331]; `s2024__L6d__catboost`: float32(24018) [-0.2165, 0.2165]; `s2024__L6c__catboost`: float32(24018) [-0.2036, 0.2036]; `s2024__L3c__catboost`: float32(24018) [-0.1928, 0.1928]; `s2024__L7d__catboost`: float32(24018) [-0.2165, 0.2165]; `s2024__Lfh__catboost`: float32(24018) [-0.2165, 0.2165]; `s2024__L1c__catboost`: float32(24018) [-0.1279, 0.1279] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2023-24_duals.npz` | 1.91 MB | 2026-12-06 04:23:44 | `s42__L6d__catboost`: float32(68742) [-0.2947, 0.2947]; `s42__L6c__catboost`: float32(68742) [-0.3348, 0.3348]; `s42__L3c__catboost`: float32(68742) [-0.3058, 0.3058]; `s42__L7d__catboost`: float32(68742) [-0.3236, 0.3236]; `s42__Lfh__catboost`: float32(68742) [-0.2917, 0.2917]; `s42__L1c__catboost`: float32(68742) [-0.235, 0.235]; `s2024__L6d__catboost`: float32(68742) [-0.3393, 0.3393]; `s2024__L6c__catboost`: float32(68742) [-0.301, 0.301]; `s2024__L3c__catboost`: float32(68742) [-0.3061, 0.3061]; `s2024__L7d__catboost`: float32(68742) [-0.3463, 0.3463]; `s2024__Lfh__catboost`: float32(68742) [-0.3393, 0.3393]; `s2024__L1c__catboost`: float32(68742) [-0.2221, 0.2221] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2024-25_duals.npz` | 1.89 MB | 2026-12-06 04:24:59 | `s42__L6d__catboost`: float32(68076) [-0.3219, 0.3219]; `s42__L6c__catboost`: float32(68076) [-0.3129, 0.3129]; `s42__L3c__catboost`: float32(68076) [-0.2942, 0.2942]; `s42__L7d__catboost`: float32(68076) [-0.3219, 0.3219]; `s42__Lfh__catboost`: float32(68076) [-0.3219, 0.3219]; `s42__L1c__catboost`: float32(68076) [-0.2363, 0.2363]; `s2024__L6d__catboost`: float32(68076) [-0.3256, 0.3256]; `s2024__L6c__catboost`: float32(68076) [-0.3165, 0.3165]; `s2024__L3c__catboost`: float32(68076) [-0.299, 0.299]; `s2024__L7d__catboost`: float32(68076) [-0.3256, 0.3256]; `s2024__Lfh__catboost`: float32(68076) [-0.3256, 0.3256]; `s2024__L1c__catboost`: float32(68076) [-0.24, 0.24] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2025-26_duals.npz` | 1.90 MB | 2026-12-06 04:26:02 | `s42__L6d__catboost`: float32(69054) [-0.2666, 0.2666]; `s42__L6c__catboost`: float32(69054) [-0.2856, 0.2856]; `s42__L3c__catboost`: float32(69054) [-0.2709, 0.2709]; `s42__L7d__catboost`: float32(69054) [-0.2666, 0.2666]; `s42__Lfh__catboost`: float32(69054) [-0.2666, 0.2666]; `s42__L1c__catboost`: float32(69054) [-0.1847, 0.1847]; `s2024__L6d__catboost`: float32(69054) [-0.2571, 0.2571]; `s2024__L6c__catboost`: float32(69054) [-0.2663, 0.2663]; `s2024__L3c__catboost`: float32(69054) [-0.2547, 0.2547]; `s2024__L7d__catboost`: float32(69054) [-0.2571, 0.2571]; `s2024__Lfh__catboost`: float32(69054) [-0.2571, 0.2571]; `s2024__L1c__catboost`: float32(69054) [-0.1859, 0.1859] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_cb_d4_l50/2026-27_duals.npz` | 0.66 MB | 2026-12-06 04:29:10 | `s42__L6d__catboost`: float32(24018) [-0.1995, 0.1995]; `s42__L6c__catboost`: float32(24018) [-0.2154, 0.2154]; `s42__L3c__catboost`: float32(24018) [-0.1874, 0.1874]; `s42__L7d__catboost`: float32(24018) [-0.1995, 0.1995]; `s42__Lfh__catboost`: float32(24018) [-0.1995, 0.1995]; `s42__L1c__catboost`: float32(24018) [-0.1421, 0.1421]; `s2024__L6d__catboost`: float32(24018) [-0.2131, 0.2131]; `s2024__L6c__catboost`: float32(24018) [-0.214, 0.214]; `s2024__L3c__catboost`: float32(24018) [-0.1951, 0.1951]; `s2024__L7d__catboost`: float32(24018) [-0.2131, 0.2131]; `s2024__Lfh__catboost`: float32(24018) [-0.2131, 0.2131]; `s2024__L1c__catboost`: float32(24018) [-0.1359, 0.1359] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2023-24_duals.npz` | 1.91 MB | 2026-12-06 04:23:47 | `s42__L6d__mlp`: float32(68742) [-1.0073, 1.0073]; `s42__L6c__mlp`: float32(68742) [-1.0725, 1.0725]; `s42__L3c__mlp`: float32(68742) [-0.633, 0.633]; `s42__L7d__mlp`: float32(68742) [-1.0073, 1.0073]; `s42__Lfh__mlp`: float32(68742) [-1.0073, 1.0073]; `s42__L1c__mlp`: float32(68742) [-0.1697, 0.1697]; `s2024__L6d__mlp`: float32(68742) [-1.3517, 1.3517]; `s2024__L6c__mlp`: float32(68742) [-1.3823, 1.3823]; `s2024__L3c__mlp`: float32(68742) [-0.6397, 0.6397]; `s2024__L7d__mlp`: float32(68742) [-1.3517, 1.3517]; `s2024__Lfh__mlp`: float32(68742) [-1.3517, 1.3517]; `s2024__L1c__mlp`: float32(68742) [-0.1664, 0.1664] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2024-25_duals.npz` | 1.90 MB | 2026-12-06 04:25:12 | `s42__L6d__mlp`: float32(68076) [-0.7589, 0.7589]; `s42__L6c__mlp`: float32(68076) [-1.0032, 1.0032]; `s42__L3c__mlp`: float32(68076) [-0.3245, 0.3245]; `s42__L7d__mlp`: float32(68076) [-0.7589, 0.7589]; `s42__Lfh__mlp`: float32(68076) [-0.7589, 0.7589]; `s42__L1c__mlp`: float32(68076) [-0.1339, 0.1339]; `s2024__L6d__mlp`: float32(68076) [-0.7355, 0.7355]; `s2024__L6c__mlp`: float32(68076) [-0.8163, 0.8163]; `s2024__L3c__mlp`: float32(68076) [-0.2925, 0.2925]; `s2024__L7d__mlp`: float32(68076) [-0.7355, 0.7355]; `s2024__Lfh__mlp`: float32(68076) [-0.7355, 0.7355]; `s2024__L1c__mlp`: float32(68076) [-0.1296, 0.1296] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2025-26_duals.npz` | 1.91 MB | 2026-12-06 04:27:33 | `s42__L6d__mlp`: float32(69054) [-0.5527, 0.5527]; `s42__L6c__mlp`: float32(69054) [-0.679, 0.679]; `s42__L3c__mlp`: float32(69054) [-0.2104, 0.2104]; `s42__L7d__mlp`: float32(69054) [-0.5527, 0.5527]; `s42__Lfh__mlp`: float32(69054) [-0.6041, 0.6041]; `s42__L1c__mlp`: float32(69054) [-0.1399, 0.1399]; `s2024__L6d__mlp`: float32(69054) [-0.581, 0.581]; `s2024__L6c__mlp`: float32(69054) [-0.6806, 0.6806]; `s2024__L3c__mlp`: float32(69054) [-0.1775, 0.1775]; `s2024__L7d__mlp`: float32(69054) [-0.581, 0.581]; `s2024__Lfh__mlp`: float32(69054) [-0.6401, 0.6401]; `s2024__L1c__mlp`: float32(69054) [-0.1152, 0.1152] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/E2_mlp_reg/2026-27_duals.npz` | 0.67 MB | 2026-12-06 04:29:07 | `s42__L6d__mlp`: float32(24018) [-0.6779, 0.6779]; `s42__L6c__mlp`: float32(24018) [-0.8418, 0.8418]; `s42__L3c__mlp`: float32(24018) [-0.1665, 0.1665]; `s42__L7d__mlp`: float32(24018) [-0.6779, 0.6779]; `s42__Lfh__mlp`: float32(24018) [-0.8154, 0.8154]; `s42__L1c__mlp`: float32(24018) [-0.1057, 0.1057]; `s2024__L6d__mlp`: float32(24018) [-0.8415, 0.8415]; `s2024__L6c__mlp`: float32(24018) [-0.8503, 0.8503]; `s2024__L3c__mlp`: float32(24018) [-0.1584, 0.1584]; `s2024__L7d__mlp`: float32(24018) [-0.8415, 0.8415]; `s2024__Lfh__mlp`: float32(24018) [-0.8415, 0.8415]; `s2024__L1c__mlp`: float32(24018) [-0.0835, 0.0835] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2023-24_duals.npz` | 11.47 MB | 2026-12-06 04:09:32 | `s42__L6d__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s42__L6d__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s42__L6d__krr_nys`: float32(68742) [-0.1289, 0.1289]; `s42__L6d__lgb_reg`: float32(68742) [-0.3868, 0.3868]; `s42__L6d__xgb_reg`: float32(68742) [-0.394, 0.394]; `s42__L6d__lgb_cls`: float32(68742) [-0.7875, 0.7875]; `s42__L6c__lin_reg`: float32(68742) [-0.3813, 0.3813]; `s42__L6c__cls_bt`: float32(68742) [-1.0156, 1.0156]; `s42__L6c__krr_nys`: float32(68742) [-0.1307, 0.1307]; `s42__L6c__lgb_reg`: float32(68742) [-0.3891, 0.3891]; `s42__L6c__xgb_reg`: float32(68742) [-0.3736, 0.3736]; `s42__L6c__lgb_cls`: float32(68742) [-0.7496, 0.7496]; `s42__L3c__lin_reg`: float32(68742) [-0.3929, 0.3929]; `s42__L3c__cls_bt`: float32(68742) [-0.971, 0.971]; `s42__L3c__krr_nys`: float32(68742) [-0.1359, 0.1359]; `s42__L3c__lgb_reg`: float32(68742) [-0.3592, 0.3592]; `s42__L3c__xgb_reg`: float32(68742) [-0.3408, 0.3408]; `s42__L3c__lgb_cls`: float32(68742) [-0.6447, 0.6447]; `s42__L7d__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s42__L7d__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s42__L7d__krr_nys`: float32(68742) [-0.1289, 0.1289]; `s42__L7d__lgb_reg`: float32(68742) [-0.3868, 0.3868]; `s42__L7d__xgb_reg`: float32(68742) [-0.394, 0.394]; `s42__L7d__lgb_cls`: float32(68742) [-0.7875, 0.7875]; `s42__Lfh__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s42__Lfh__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s42__Lfh__krr_nys`: float32(68742) [-0.1289, 0.1289]; `s42__Lfh__lgb_reg`: float32(68742) [-0.4159, 0.4159]; `s42__Lfh__xgb_reg`: float32(68742) [-0.394, 0.394]; `s42__Lfh__lgb_cls`: float32(68742) [-0.9491, 0.9491]; `s42__L1c__lin_reg`: float32(68742) [-0.3331, 0.3331]; `s42__L1c__cls_bt`: float32(68742) [-0.7723, 0.7723]; `s42__L1c__krr_nys`: float32(68742) [-0.1179, 0.1179]; `s42__L1c__lgb_reg`: float32(68742) [-0.2148, 0.2148]; `s42__L1c__xgb_reg`: float32(68742) [-0.2079, 0.2079]; `s42__L1c__lgb_cls`: float32(68742) [-0.5479, 0.5479]; `s2024__L6d__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s2024__L6d__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s2024__L6d__krr_nys`: float32(68742) [-0.1287, 0.1287]; `s2024__L6d__lgb_reg`: float32(68742) [-0.3817, 0.3817]; `s2024__L6d__xgb_reg`: float32(68742) [-0.3728, 0.3728]; `s2024__L6d__lgb_cls`: float32(68742) [-0.8201, 0.8201]; `s2024__L6c__lin_reg`: float32(68742) [-0.3813, 0.3813]; `s2024__L6c__cls_bt`: float32(68742) [-1.0156, 1.0156]; `s2024__L6c__krr_nys`: float32(68742) [-0.1305, 0.1305]; `s2024__L6c__lgb_reg`: float32(68742) [-0.3808, 0.3808]; `s2024__L6c__xgb_reg`: float32(68742) [-0.366, 0.366]; `s2024__L6c__lgb_cls`: float32(68742) [-0.7546, 0.7546]; `s2024__L3c__lin_reg`: float32(68742) [-0.3929, 0.3929]; `s2024__L3c__cls_bt`: float32(68742) [-0.971, 0.971]; `s2024__L3c__krr_nys`: float32(68742) [-0.136, 0.136]; `s2024__L3c__lgb_reg`: float32(68742) [-0.3479, 0.3479]; `s2024__L3c__xgb_reg`: float32(68742) [-0.316, 0.316]; `s2024__L3c__lgb_cls`: float32(68742) [-0.6872, 0.6872]; `s2024__L7d__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s2024__L7d__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s2024__L7d__krr_nys`: float32(68742) [-0.1287, 0.1287]; `s2024__L7d__lgb_reg`: float32(68742) [-0.3817, 0.3817]; `s2024__L7d__xgb_reg`: float32(68742) [-0.3728, 0.3728]; `s2024__L7d__lgb_cls`: float32(68742) [-0.8201, 0.8201]; `s2024__Lfh__lin_reg`: float32(68742) [-0.3812, 0.3812]; `s2024__Lfh__cls_bt`: float32(68742) [-1.0273, 1.0273]; `s2024__Lfh__krr_nys`: float32(68742) [-0.1287, 0.1287]; `s2024__Lfh__lgb_reg`: float32(68742) [-0.3817, 0.3817]; `s2024__Lfh__xgb_reg`: float32(68742) [-0.3728, 0.3728]; `s2024__Lfh__lgb_cls`: float32(68742) [-0.9739, 0.9739]; `s2024__L1c__lin_reg`: float32(68742) [-0.3331, 0.3331]; `s2024__L1c__cls_bt`: float32(68742) [-0.7723, 0.7723]; `s2024__L1c__krr_nys`: float32(68742) [-0.1179, 0.1179]; `s2024__L1c__lgb_reg`: float32(68742) [-0.2147, 0.2147]; `s2024__L1c__xgb_reg`: float32(68742) [-0.2048, 0.2048]; `s2024__L1c__lgb_cls`: float32(68742) [-0.562, 0.562] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2024-25_duals.npz` | 11.36 MB | 2026-12-06 04:11:06 | `s42__L6d__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s42__L6d__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s42__L6d__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s42__L6d__lgb_reg`: float32(68076) [-0.4004, 0.4004]; `s42__L6d__xgb_reg`: float32(68076) [-0.4042, 0.4042]; `s42__L6d__lgb_cls`: float32(68076) [-0.8244, 0.8244]; `s42__L6c__lin_reg`: float32(68076) [-0.3676, 0.3676]; `s42__L6c__cls_bt`: float32(68076) [-0.9492, 0.9492]; `s42__L6c__krr_nys`: float32(68076) [-0.1476, 0.1476]; `s42__L6c__lgb_reg`: float32(68076) [-0.4031, 0.4031]; `s42__L6c__xgb_reg`: float32(68076) [-0.397, 0.397]; `s42__L6c__lgb_cls`: float32(68076) [-0.8209, 0.8209]; `s42__L3c__lin_reg`: float32(68076) [-0.3273, 0.3273]; `s42__L3c__cls_bt`: float32(68076) [-0.795, 0.795]; `s42__L3c__krr_nys`: float32(68076) [-0.1461, 0.1461]; `s42__L3c__lgb_reg`: float32(68076) [-0.3522, 0.3522]; `s42__L3c__xgb_reg`: float32(68076) [-0.35, 0.35]; `s42__L3c__lgb_cls`: float32(68076) [-0.7515, 0.7515]; `s42__L7d__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s42__L7d__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s42__L7d__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s42__L7d__lgb_reg`: float32(68076) [-0.4004, 0.4004]; `s42__L7d__xgb_reg`: float32(68076) [-0.4042, 0.4042]; `s42__L7d__lgb_cls`: float32(68076) [-0.8244, 0.8244]; `s42__Lfh__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s42__Lfh__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s42__Lfh__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s42__Lfh__lgb_reg`: float32(68076) [-0.4004, 0.4004]; `s42__Lfh__xgb_reg`: float32(68076) [-0.4042, 0.4042]; `s42__Lfh__lgb_cls`: float32(68076) [-0.9584, 0.9584]; `s42__L1c__lin_reg`: float32(68076) [-0.2636, 0.2636]; `s42__L1c__cls_bt`: float32(68076) [-0.5884, 0.5884]; `s42__L1c__krr_nys`: float32(68076) [-0.1058, 0.1058]; `s42__L1c__lgb_reg`: float32(68076) [-0.234, 0.234]; `s42__L1c__xgb_reg`: float32(68076) [-0.2223, 0.2223]; `s42__L1c__lgb_cls`: float32(68076) [-0.5533, 0.5533]; `s2024__L6d__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s2024__L6d__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s2024__L6d__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s2024__L6d__lgb_reg`: float32(68076) [-0.4051, 0.4051]; `s2024__L6d__xgb_reg`: float32(68076) [-0.3954, 0.3954]; `s2024__L6d__lgb_cls`: float32(68076) [-0.8816, 0.8816]; `s2024__L6c__lin_reg`: float32(68076) [-0.3676, 0.3676]; `s2024__L6c__cls_bt`: float32(68076) [-0.9492, 0.9492]; `s2024__L6c__krr_nys`: float32(68076) [-0.1476, 0.1476]; `s2024__L6c__lgb_reg`: float32(68076) [-0.4045, 0.4045]; `s2024__L6c__xgb_reg`: float32(68076) [-0.407, 0.407]; `s2024__L6c__lgb_cls`: float32(68076) [-0.8271, 0.8271]; `s2024__L3c__lin_reg`: float32(68076) [-0.3273, 0.3273]; `s2024__L3c__cls_bt`: float32(68076) [-0.795, 0.795]; `s2024__L3c__krr_nys`: float32(68076) [-0.1462, 0.1462]; `s2024__L3c__lgb_reg`: float32(68076) [-0.3904, 0.3904]; `s2024__L3c__xgb_reg`: float32(68076) [-0.3551, 0.3551]; `s2024__L3c__lgb_cls`: float32(68076) [-0.7475, 0.7475]; `s2024__L7d__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s2024__L7d__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s2024__L7d__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s2024__L7d__lgb_reg`: float32(68076) [-0.4051, 0.4051]; `s2024__L7d__xgb_reg`: float32(68076) [-0.3954, 0.3954]; `s2024__L7d__lgb_cls`: float32(68076) [-0.8816, 0.8816]; `s2024__Lfh__lin_reg`: float32(68076) [-0.3592, 0.3592]; `s2024__Lfh__cls_bt`: float32(68076) [-0.9342, 0.9342]; `s2024__Lfh__krr_nys`: float32(68076) [-0.1478, 0.1478]; `s2024__Lfh__lgb_reg`: float32(68076) [-0.4051, 0.4051]; `s2024__Lfh__xgb_reg`: float32(68076) [-0.3954, 0.3954]; `s2024__Lfh__lgb_cls`: float32(68076) [-0.9181, 0.9181]; `s2024__L1c__lin_reg`: float32(68076) [-0.2636, 0.2636]; `s2024__L1c__cls_bt`: float32(68076) [-0.5884, 0.5884]; `s2024__L1c__krr_nys`: float32(68076) [-0.106, 0.106]; `s2024__L1c__lgb_reg`: float32(68076) [-0.2342, 0.2342]; `s2024__L1c__xgb_reg`: float32(68076) [-0.2082, 0.2082]; `s2024__L1c__lgb_cls`: float32(68076) [-0.5538, 0.5538] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2025-26_duals.npz` | 11.50 MB | 2026-12-06 04:12:37 | `s42__L6d__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s42__L6d__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s42__L6d__krr_nys`: float32(69054) [-0.1528, 0.1528]; `s42__L6d__lgb_reg`: float32(69054) [-0.3179, 0.3179]; `s42__L6d__xgb_reg`: float32(69054) [-0.3047, 0.3047]; `s42__L6d__lgb_cls`: float32(69054) [-0.7208, 0.7208]; `s42__L6c__lin_reg`: float32(69054) [-0.3365, 0.3365]; `s42__L6c__cls_bt`: float32(69054) [-0.9412, 0.9412]; `s42__L6c__krr_nys`: float32(69054) [-0.1522, 0.1522]; `s42__L6c__lgb_reg`: float32(69054) [-0.3289, 0.3289]; `s42__L6c__xgb_reg`: float32(69054) [-0.298, 0.298]; `s42__L6c__lgb_cls`: float32(69054) [-0.6905, 0.6905]; `s42__L3c__lin_reg`: float32(69054) [-0.3013, 0.3013]; `s42__L3c__cls_bt`: float32(69054) [-0.7295, 0.7295]; `s42__L3c__krr_nys`: float32(69054) [-0.1526, 0.1526]; `s42__L3c__lgb_reg`: float32(69054) [-0.323, 0.323]; `s42__L3c__xgb_reg`: float32(69054) [-0.2986, 0.2986]; `s42__L3c__lgb_cls`: float32(69054) [-0.691, 0.691]; `s42__L7d__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s42__L7d__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s42__L7d__krr_nys`: float32(69054) [-0.1528, 0.1528]; `s42__L7d__lgb_reg`: float32(69054) [-0.3179, 0.3179]; `s42__L7d__xgb_reg`: float32(69054) [-0.3047, 0.3047]; `s42__L7d__lgb_cls`: float32(69054) [-0.7208, 0.7208]; `s42__Lfh__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s42__Lfh__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s42__Lfh__krr_nys`: float32(69054) [-0.1528, 0.1528]; `s42__Lfh__lgb_reg`: float32(69054) [-0.3179, 0.3179]; `s42__Lfh__xgb_reg`: float32(69054) [-0.3047, 0.3047]; `s42__Lfh__lgb_cls`: float32(69054) [-0.9021, 0.9021]; `s42__L1c__lin_reg`: float32(69054) [-0.2245, 0.2245]; `s42__L1c__cls_bt`: float32(69054) [-0.4878, 0.4878]; `s42__L1c__krr_nys`: float32(69054) [-0.1046, 0.1046]; `s42__L1c__lgb_reg`: float32(69054) [-0.192, 0.192]; `s42__L1c__xgb_reg`: float32(69054) [-0.1887, 0.1887]; `s42__L1c__lgb_cls`: float32(69054) [-0.4382, 0.4382]; `s2024__L6d__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s2024__L6d__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s2024__L6d__krr_nys`: float32(69054) [-0.1529, 0.1529]; `s2024__L6d__lgb_reg`: float32(69054) [-0.3033, 0.3033]; `s2024__L6d__xgb_reg`: float32(69054) [-0.314, 0.314]; `s2024__L6d__lgb_cls`: float32(69054) [-0.746, 0.746]; `s2024__L6c__lin_reg`: float32(69054) [-0.3365, 0.3365]; `s2024__L6c__cls_bt`: float32(69054) [-0.9412, 0.9412]; `s2024__L6c__krr_nys`: float32(69054) [-0.1523, 0.1523]; `s2024__L6c__lgb_reg`: float32(69054) [-0.3394, 0.3394]; `s2024__L6c__xgb_reg`: float32(69054) [-0.3078, 0.3078]; `s2024__L6c__lgb_cls`: float32(69054) [-0.7024, 0.7024]; `s2024__L3c__lin_reg`: float32(69054) [-0.3013, 0.3013]; `s2024__L3c__cls_bt`: float32(69054) [-0.7295, 0.7295]; `s2024__L3c__krr_nys`: float32(69054) [-0.1527, 0.1527]; `s2024__L3c__lgb_reg`: float32(69054) [-0.3069, 0.3069]; `s2024__L3c__xgb_reg`: float32(69054) [-0.3109, 0.3109]; `s2024__L3c__lgb_cls`: float32(69054) [-0.6607, 0.6607]; `s2024__L7d__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s2024__L7d__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s2024__L7d__krr_nys`: float32(69054) [-0.1529, 0.1529]; `s2024__L7d__lgb_reg`: float32(69054) [-0.3033, 0.3033]; `s2024__L7d__xgb_reg`: float32(69054) [-0.314, 0.314]; `s2024__L7d__lgb_cls`: float32(69054) [-0.746, 0.746]; `s2024__Lfh__lin_reg`: float32(69054) [-0.3335, 0.3335]; `s2024__Lfh__cls_bt`: float32(69054) [-0.9293, 0.9293]; `s2024__Lfh__krr_nys`: float32(69054) [-0.1529, 0.1529]; `s2024__Lfh__lgb_reg`: float32(69054) [-0.3033, 0.3033]; `s2024__Lfh__xgb_reg`: float32(69054) [-0.314, 0.314]; `s2024__Lfh__lgb_cls`: float32(69054) [-0.9126, 0.9126]; `s2024__L1c__lin_reg`: float32(69054) [-0.2245, 0.2245]; `s2024__L1c__cls_bt`: float32(69054) [-0.4878, 0.4878]; `s2024__L1c__krr_nys`: float32(69054) [-0.1046, 0.1046]; `s2024__L1c__lgb_reg`: float32(69054) [-0.1906, 0.1906]; `s2024__L1c__xgb_reg`: float32(69054) [-0.1812, 0.1812]; `s2024__L1c__lgb_cls`: float32(69054) [-0.4485, 0.4485] |
| `research/experiments/EXP-V33-OVERNIGHT/ckpt_l2/live/V32_BASE/2026-27_duals.npz` | 4.01 MB | 2026-12-06 04:13:49 | `s42__L6d__lin_reg`: float32(24018) [-0.3436, 0.3436]; `s42__L6d__cls_bt`: float32(24018) [-0.8651, 0.8651]; `s42__L6d__krr_nys`: float32(24018) [-0.1064, 0.1064]; `s42__L6d__lgb_reg`: float32(24018) [-0.2652, 0.2652]; `s42__L6d__xgb_reg`: float32(24018) [-0.2496, 0.2496]; `s42__L6d__lgb_cls`: float32(24018) [-0.7696, 0.7696]; `s42__L6c__lin_reg`: float32(24018) [-0.3413, 0.3413]; `s42__L6c__cls_bt`: float32(24018) [-0.8675, 0.8675]; `s42__L6c__krr_nys`: float32(24018) [-0.1031, 0.1031]; `s42__L6c__lgb_reg`: float32(24018) [-0.2793, 0.2793]; `s42__L6c__xgb_reg`: float32(24018) [-0.2627, 0.2627]; `s42__L6c__lgb_cls`: float32(24018) [-0.7734, 0.7734]; `s42__L3c__lin_reg`: float32(24018) [-0.2378, 0.2378]; `s42__L3c__cls_bt`: float32(24018) [-0.668, 0.668]; `s42__L3c__krr_nys`: float32(24018) [-0.1106, 0.1106]; `s42__L3c__lgb_reg`: float32(24018) [-0.2083, 0.2083]; `s42__L3c__xgb_reg`: float32(24018) [-0.2, 0.2]; `s42__L3c__lgb_cls`: float32(24018) [-0.5837, 0.5837]; `s42__L7d__lin_reg`: float32(24018) [-0.3436, 0.3436]; `s42__L7d__cls_bt`: float32(24018) [-0.8651, 0.8651]; `s42__L7d__krr_nys`: float32(24018) [-0.1064, 0.1064]; `s42__L7d__lgb_reg`: float32(24018) [-0.2652, 0.2652]; `s42__L7d__xgb_reg`: float32(24018) [-0.2496, 0.2496]; `s42__L7d__lgb_cls`: float32(24018) [-0.7696, 0.7696]; `s42__Lfh__lin_reg`: float32(24018) [-0.3268, 0.3268]; `s42__Lfh__cls_bt`: float32(24018) [-0.909, 0.909]; `s42__Lfh__krr_nys`: float32(24018) [-0.1115, 0.1115]; `s42__Lfh__lgb_reg`: float32(24018) [-0.2652, 0.2652]; `s42__Lfh__xgb_reg`: float32(24018) [-0.2501, 0.2501]; `s42__Lfh__lgb_cls`: float32(24018) [-0.863, 0.863]; `s42__L1c__lin_reg`: float32(24018) [-0.2002, 0.2002]; `s42__L1c__cls_bt`: float32(24018) [-0.4314, 0.4314]; `s42__L1c__krr_nys`: float32(24018) [-0.0923, 0.0923]; `s42__L1c__lgb_reg`: float32(24018) [-0.1401, 0.1401]; `s42__L1c__xgb_reg`: float32(24018) [-0.138, 0.138]; `s42__L1c__lgb_cls`: float32(24018) [-0.4177, 0.4177]; `s2024__L6d__lin_reg`: float32(24018) [-0.3436, 0.3436]; `s2024__L6d__cls_bt`: float32(24018) [-0.8651, 0.8651]; `s2024__L6d__krr_nys`: float32(24018) [-0.1067, 0.1067]; `s2024__L6d__lgb_reg`: float32(24018) [-0.2685, 0.2685]; `s2024__L6d__xgb_reg`: float32(24018) [-0.2569, 0.2569]; `s2024__L6d__lgb_cls`: float32(24018) [-0.7772, 0.7772]; `s2024__L6c__lin_reg`: float32(24018) [-0.3413, 0.3413]; `s2024__L6c__cls_bt`: float32(24018) [-0.8675, 0.8675]; `s2024__L6c__krr_nys`: float32(24018) [-0.1033, 0.1033]; `s2024__L6c__lgb_reg`: float32(24018) [-0.2588, 0.2588]; `s2024__L6c__xgb_reg`: float32(24018) [-0.2659, 0.2659]; `s2024__L6c__lgb_cls`: float32(24018) [-0.778, 0.778]; `s2024__L3c__lin_reg`: float32(24018) [-0.2378, 0.2378]; `s2024__L3c__cls_bt`: float32(24018) [-0.668, 0.668]; `s2024__L3c__krr_nys`: float32(24018) [-0.1103, 0.1103]; `s2024__L3c__lgb_reg`: float32(24018) [-0.2167, 0.2167]; `s2024__L3c__xgb_reg`: float32(24018) [-0.21, 0.21]; `s2024__L3c__lgb_cls`: float32(24018) [-0.5944, 0.5944]; `s2024__L7d__lin_reg`: float32(24018) [-0.3436, 0.3436]; `s2024__L7d__cls_bt`: float32(24018) [-0.8651, 0.8651]; `s2024__L7d__krr_nys`: float32(24018) [-0.1067, 0.1067]; `s2024__L7d__lgb_reg`: float32(24018) [-0.2685, 0.2685]; `s2024__L7d__xgb_reg`: float32(24018) [-0.2569, 0.2569]; `s2024__L7d__lgb_cls`: float32(24018) [-0.7772, 0.7772]; `s2024__Lfh__lin_reg`: float32(24018) [-0.3268, 0.3268]; `s2024__Lfh__cls_bt`: float32(24018) [-0.909, 0.909]; `s2024__Lfh__krr_nys`: float32(24018) [-0.1116, 0.1116]; `s2024__Lfh__lgb_reg`: float32(24018) [-0.2884, 0.2884]; `s2024__Lfh__xgb_reg`: float32(24018) [-0.2744, 0.2744]; `s2024__Lfh__lgb_cls`: float32(24018) [-0.8841, 0.8841]; `s2024__L1c__lin_reg`: float32(24018) [-0.2002, 0.2002]; `s2024__L1c__cls_bt`: float32(24018) [-0.4314, 0.4314]; `s2024__L1c__krr_nys`: float32(24018) [-0.0924, 0.0924]; `s2024__L1c__lgb_reg`: float32(24018) [-0.1399, 0.1399]; `s2024__L1c__xgb_reg`: float32(24018) [-0.1405, 0.1405]; `s2024__L1c__lgb_cls`: float32(24018) [-0.4315, 0.4315] |
