# V4 数据治理修补与本机证据

- 日期：2026-12-20。生产 SQLite 全程只读连接 `file:...europe_football.sqlite3?mode=ro`；没有改写或修补生产库。无法由现有本地证据支撑的事项保留 `PARTIAL`。

## TM 31 个历史俱乐部与来源命名空间

- 输入：[TM 复核底稿](20261219_tm_mapping.md)、[球队对照.csv](../../../../data/reference/球队对照.csv)、[球队别名.csv](../../../../data/reference/球队别名.csv)、本机 `D:\euro_football_pipeline\data\runtime\tm_roster_staging\legacy_tm_club_listing.json` 和只读主库 `fixtures`。
- 以精确英文队名、TM 清单中的赛季/联赛及主库同赛季/联赛唯一球队 ID 交叉核对后，新增 10 个确凿实体映射：`94→ESPN-3849`、`349→5D-3031832444`、`1085→5D-3381218204`、`1557→ESPN-17491`、`4083→5D-1096932239`、`4331→5D-674333178`、`4795→5D-978702126`、`16486→5D-860243882`、`21331→5D-835478318`、`24420→ESPN-7206`。别名表保留 TM 原始 ID 与 5Dollar/ESPN 命名空间 ID。
- 其余 21 个历史小俱乐部只以 `TM:<club_id>` 登记，不推断其对应标准 ID。初始 6 个精确候选中，94、1557、24420 有历史赛季主库唯一键支撑；52、2805、10868 未达到“历史赛季/联赛主库唯一键”要求，因此不升级候选。候选表中的精确队名相同不足以替代赛季与赛事证据。
- `code/core/team_lookup.py::source_team_key` 现在要求裸数字 ID 同时给出 `source`，或传入带命名空间的 ID；来源与显式命名空间不一致时拒绝。单测覆盖 ESPN `349` 与 TM `349` 分别成为 `espn:349`、`tm:349`，阻断 Bournemouth/Barnsley 裸数字串用。CSV 共新增 28 行球队对照与 41 行来源别名。
- 判定：有主库唯一键证据的 10 项 `PASS`；其他 21 项命名空间隔离 `PASS`；初始 6 个候选未获证据的 3 项保留隔离，不标成已映射。

## 重复 API ID 与西甲 `4019389726`

- 只读扫描 `match_links.duplicate_api_ids`。确认 `3308019339` ↔ `2716010485`：规范 ID 自身无亚洲盘历史，关联重复 ID 有 17 条；`v4.odds_expand.expand_5dollar_history` 现在可接受规范 ID 和链接的重复 ID，将 tick 合并到规范 `Int64` fixture ID，保留同刻异价冲突。
- `4019389726`（巴列卡诺 vs 毕尔巴鄂竞技）：本机主库 `fixtures`、`match_links`、`source_raw`、`fixture_odds_history` 均未找到该 ID 的可核对行。脱敏源证据中 ESPN 与 PitchAPI 均给出 `2026-12-09 19:00 UTC`、0–5；5Dollar 记录为 `15:59:32 UTC`，存在时间冲突。
- 证据结论：**当前最有支持的开球时间为 2026-12-09 19:00 UTC（中等把握）**，因为两个来源一致；但本地主库无该场四表证据，不能把它写成已由主库定案。已作为本报告的已知例外记录，验收 `PARTIAL`，待取得该 ID 的原始源载荷/时区语义再封闭。

## 红牌事件缺少 `count`

- 对只读主库 `fixture_events` 与 `fixtures.home_reds/away_reds` 全扫：发现 7,900 条 `red_card` 事件，涉及 6,951 场；其中事件 `count` 缺失数为 7,900。用户提出的“17 场”分母不能从当前全库口径复现，未将其硬凑成统计结果。
- 按事件 `team` 分组，仅当完整事件数与对应 `fixtures` 红牌汇总相等时，才可精确恢复 1 起、2 起等逐队序号：7,598 条可恢复；302 条涉及权威汇总缺失或不一致，保持缺失，不补 0。事件枚举只接受明确的 `home`/`away`。
- 新增 `v4/events.py::load_fixture_events` 作为 V4 事件 JSON 读取入口，调用 `normalize_red_card_counts`：返回副本，只对逐队数量严格对齐且缺 `count` 的红牌补序号，保留既有 `count`；缺汇总/不一致时保持缺失。事件枚举只接受明确的 `home`/`away`。
- 回归：`tests/test_v4_events.py` 覆盖 JSON 读取、可重算、汇总不一致、来源缺失与原值保留；状态 `PASS`（读取 helper 与边界契约），生产库没有写回。

## `label_ready_source`

- `v4/feature_registry.py` 新增枚举值 `actual_end_at`、`observed_settlement`、`kickoff_plus_150min_proxy`；`v4/sample_recipe.py::Sample` 保留成熟时间来源凭证，并拒绝未知来源、代理时间不等于开球后 150 分钟的样本。
- 历史单窗 760 行 slice 的成熟时间是 `kickoff_plus_150min_proxy`，不得冒充真实完赛或结算观测。现有验证确认凭证可穿过 `prepare_fold`，边界测试覆盖真实观测型早于代理时间与错误代理值拒绝。
- 回归：`tests/test_v4_feature_registry.py`、`tests/test_v4_sample_recipe.py`；状态 `PASS`（契约与历史代理来源标记）。若上游没有 `actual_end_at` 或 `observed_settlement`，字段不推造真实来源。

## 附加离线资产与物理边界核实（非五大角球资产 / 法甲 3 场 / 乌龙场 / PitchAPI）

- **非五大 7 联赛 + 欧战 `corner_overlay`（`PASS`）**：基于主库存量 `titan_corner_odds` 与刚补入的 `26/27` 缺口行离线导出至 `D:\euro_football_pipeline\output\v4\corner_overlay_20261220_nonbig5\nonbig5_corner_overlay_all.parquet`，共 **18,712 行 / 6,638 个 `fixture_id`**（显式 `Int64`，含 `26/27` 34 行，标记 `decision_snapshot_eligible=false`）。
- **离线提取 `titan_corner_odds.raw_json.half_ou` Open 初盘（`PASS`）**：零爬虫扫描 15,958 条存量 Titan 记录，离线输出 `titan_half_ou_open.parquet` 共 **25,889 行**（13,248 行已关联 `fixture_id`，2,929 行缺映射保留空 ID）。
- **乌龙场 `4267814228` 显式排除（`PASS`）**：`fixtures.raw_json` 将 `Arsenal – Man Utd` 错标为西甲（`league.id=4212821298`），已作为源赛事标签矛盾例外记入 `manifest.json` 并从非五大/西甲资产中排除。
- **`25/26` 法甲 3 场漏行（`PARTIAL` / 诚实未硬写）**：ESPN `746677` / `746679` / `746681` 在主库缺少对应的 5Dollar `fixture_id` 与完整权威字段，按禁止编造主键红线未硬写；`746714` 保持 `STATUS_ABANDONED` 不动。
- **`26/27` 球探非五大/欧战缺口补拉（`PARTIAL`）**：筛出 91 场缺盘口，成功补入并关联 **7 场**（已清掉越界英冠 28 行）；另 19 场无唯一 Titan 赛程匹配，65 场因本机 Chrome/Edge 无头上下文启动失败中止。SQLite `quick_check` 为 `ok`。
- **PitchAPI `22/23–23/24` 德/意/法/西甲 4 场抽查（确认永久物理缺失）**：`m_0LYoBI`（德甲）、`m_3LuS7m`（意甲）、`m_0gM5ZR`（法甲）、`m_0j8Wng`（西甲）调用 `/matches/{id}/advanced` 均返回 `HTTP 404 ANALYTICS_UNAVAILABLE`，维持缺失掩码口径、不跑全量。

## 安全边界与回归

- 主库均以只读 URI 连接；临时运行文件在用户指定 scratch。未编辑 `active.json`、未将验证数据写回 SQLite、未推送。
- 目标代码、数据与单测的完整最终结果记录在 `v4/HANDOFF.md`。用户指定的“17 场”不能由当前扫描复现，以及 `4019389726` 缺少本地主库行，均作为证据限制保留。
