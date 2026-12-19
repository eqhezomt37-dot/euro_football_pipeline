# 跨源对齐与可补项

## 2026-12-19 补录结果

- 5Dollar 新增 99 场原始详情，10 个市场共 990 条逐笔历史均有数据。17 场红牌事件仍缺 count，保留原始值。
- ESPN 补入 99 场，双方各 11 名首发均已核实。法甲 4 场通过 AJ Auxerre 和 Le Havre AC 两个别名恢复匹配。PitchAPI 新增 297 行，fixture、stats、advanced 各 99 行。
- 26/27 五大联赛按 big5_rows 实测可关联 707 场。5Dollar 原始 708 条含一条重复，ESPN 和 match_links 各 707 条，PitchAPI 三类数据分别覆盖 707 场。此为本地已关联范围，未包含仍隔离的西甲时间冲突场次。
- TM 补入 59 个队季组合、2,158 行名单。历史 31 个俱乐部均已查到源名，6 个标准 ID 候选尚未确认，未按名称强行关联。详见 [TM 核对清单](20261219_tm_mapping.md)。
- [法甲与西甲异常](20261219_fixture_exceptions.md)保留独立证据，未更改主源赛果、状态或开球时间。

## 补录前只读快照（以下各节）

- **核查时间与权限**：2026-12-19；主库和竞彩库均通过 `core.common.open_readonly_db()` 只读查询，没有外网请求或数据库写入。已知事实参照根 `HANDOFF.md`、`docs/数据已知事实与例外台账.md`，并结合 V4 `HANDOFF.md`、M0.06 和数据复核证据。此前已查明的 25/26 法甲三场与 5Dollar 角盘结论见 [数据复核](20261219_data_recheck.md) 和 [逐笔覆盖](20261219_history_gaps.md)，这里不重复展开。

## 1. 26/27 当前数据边界

| 来源 | 本地位置 | 26/27 当前实存与范围 | 交叉映射状态 |
| --- | --- | --- | --- |
| ESPN | 主库 `source_raw` | Big5 共 608 场，含 608 份有效双方 11 人首发；最新比赛日期为 12-03 | `match_links` 608 条均可按 `espn_id` 连接；ESPN Big5 不在 `context_raw`，只查该表会误报零。 |
| 5Dollar | 主库 `source_raw` | Big5 共 609 行，分联赛最新日期为德甲 11-29、意甲 11-30、法甲 11-29、英超 12-03、西甲 12-02 | `match_links` 只保留 608 个 canonical 比赛。西甲原始 ID `3308019339` 和 `2716010485` 是同一场，必须去重。 |
| PitchAPI | 主库 `pitch_raw`、`context_raw` | canonical `pitch_raw` 有 608 场 `stats`，有效 periods 608/608；`context_raw` 五大 stats 只有 97 行 | 608 条 `pitch_raw` 均可经 `match_links.match_id` 对齐。97 行的 `context_raw` 数量不能代表主表映射覆盖。 |
| Football-Data | 主库 `fd_matches` | 五大 705 场，90 分钟比分 705/705；日期截至 12-14 | 比 `fixtures` 末日更晚，尚未对 12-11–14 新场建立完整 canonical fixture 连接。 |
| ClubElo | 主库 `elo_club_ratings`、`data/reference/elo_team_aliases.json` | 124,623 条、231 个快照日；最新为 12-18，含 1,733 个俱乐部 | 现有 `core.zc_elo.pull_elo()` 按名称别名和比赛日前最近快照对齐，并禁止把同日快照当作赛前已知值。未发现需要重拉历史档案的证据；核验具体球队时应沿用该函数的映射与 as-of 规则。 |
| 竞彩 / 传足 | 独立库 `data/jingcai_lottery.sqlite3` 的 `lottery_fixture_bridge` | 26/27 竞彩 793 条且 793 条核实比分，传足 699 条且 699 条核实比分；这些桥接 ID 都存在于主库 `fixtures` | 已有 bridge 覆盖当前入库数据；主库与竞彩库须分开查询，不能只审主库就报桥接缺失。 |

## 2. 需要实际补齐的部分

- **12-04–12-07 的 Big5 时点资料**：主库 `fixtures` 有 48 场完赛记录，日期晚于 ESPN/5Dollar 当前 12-03 末点；`source_raw`、`match_links` 当前没有对应的 48 场 ESPN/5Dollar 链接。优先为这 48 场补齐或回流 ESPN 事件/summary、合法时点盘口身份及 PitchAPI stats，再按 canonical key 更新 `match_links`。不要从现有比分倒推首发或盘口。
- **12-11–12-14 的 Big5 赛程与结果**：`fd_matches` 已有 48 场比分完整的更新比赛，而 `fixtures` 当前完赛记录停在 12-07。下一步用已有 `match_spine` 的队名归一和日期窗口，将这 48 条 FD 记录与已存在的源记录核对；确无 canonical 赛程行的，再从 ESPN/5Dollar/PitchAPI 已有本地归档确认比赛身份后补赛程与映射。FD 可以补赛果核对，但不替代 19:00 报价、临场报价或首发证据。
- **来源边界**：当前 `source_raw` / `match_links` 截至 12-03；`fixtures` 截至 12-07；FD 截至 12-14。由此可解释 608/657/705 的数字差异：48 场 12-04–07 在 `fixtures` 中，另 48 场 12-11–14 仅在 FD 新范围中；西甲已知重复 ID 是额外的源行别名，不是另一场比赛。未按 canonical key 完成逐场对账前，不把行数差直接写成独立漏赛数。
- **ClubElo**：本地历史和实时快照已到 12-18，不建议重复补同一历史档案。只有逐场 as-of 检查发现某队没有比赛日前可用评分，才列具体球队与比赛日期，再走当前 `sync_clubelo.py` 的既有数据流程；不能用晚于比赛日的快照回填赛前值。
- **竞彩 / 传足**：26/27 bridge 已全部连到本地 `fixtures`，当前没有需要重建的批次。仅对 `score_verified=0` 的记录做名单级复核，不能用队名相似度覆盖既有 ID。

## 3. 线上资料回流路径与限制

- 现有 [云端增量同步脚本](../../scripts/sync_cloud_delta_weekly.ps1) 通过 `code/app/sync_cloud_delta.py` 回流六张 ECS 实盘表：`odds_snapshots`、`lineup_snapshots`、`v2_forecasts`、`v2_quotes`、`v2_decisions`、`v2_settlements`。它默认近 14 天，可用 `-Days 30` 覆盖 12-02 起的 M0.06 档案期；回流范围不包含 `source_raw`、`context_raw`、`pitch_raw`、`fd_matches`、`fixtures`、`elo_club_ratings` 或独立竞彩库。
- 对 M0.06 缺失的 Live/WW/JC/ZC 生产票面，增量 SQLite 包不能替代具体候选、发布 JSON/CSV 和结算文件。应先从现有 ECS `output/studio_feed` 档案路径回流原文件，再核 SHA、日期、lane、match/fixture ID 与来源时间。不要把候选审计快照当正式票面。
- ESPN/PitchAPI/5Dollar 缺少的赛前数据不在上述线上增量包内。当前本地数据库已证明的回流前沿如第 1 节所示；本核查不访问 ECS 或外站，也不宣称这些来源的后续资料已经可回流。补充只能复用项目现有各来源采集与映射入口，完成后重算同一组覆盖矩阵。

## 4. 建议执行顺序

- 先冻结当前 SQLite 文件时间戳和 SHA-256，保留只读复核输入身份。
- 以 12-03 为边界生成 26/27 Big5 canonical 比赛键清单，按 5Dollar 原 ID、ESPN ID、PitchAPI ID、FD 键和重复 ID 归并，不以行数相减找缺场。
- 先核对 `fixtures` 内 12-04–07 的 48 场，再核对 FD 12-11–14 的 48 场。按已存在源文件定向补映射；外部源缺失则明确登记缺什么、能否从 ECS 原档案回流。
- 独立核验 ClubElo 比赛日前快照匹配和 lottery bridge 的低置信/未核分数记录；当前 26/27 已 verified 的条目不重跑、不重建。
- 最后用 ECS 增量回流与生产文件原档案补 M0.06。生产数据仅追加导入本地验证副本，完成 SHA 和逐键核对后再用于 A/A。
