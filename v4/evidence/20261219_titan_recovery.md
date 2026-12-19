# Titan 角球剩余缺口定向复核

- 复核日期：2026-12-19（Asia/Shanghai）。
- 数据库：通过项目 `core.common.open_readonly_db()` 只读访问 `data/europe_football.sqlite3`；未写主库或改动既有数据文件。
- 缺盘口径：5Dollar 指定时点须同时有盘口线及双边十进制价格（`> 1`）；Titan 指定时点须同时有线及双边港式水位（`> 0`）。

## 剩余缺口

以下数量均为每个 Open 或 Close 时点的比赛数。相同比赛可能缺多个市场。

| 5Dollar 比赛 ID | 赛季 / 联赛 | 比赛 | 缺失市场时点 | 当前 Titan 状态 | 本地赛程缓存 |
|---:|---|---|---|---|---|
| 1643681907 | 23/24 意甲 | Udinese – Roma | 让角 Open/Close；全场大小角 Open/Close | Titan ID `2419849` 已在表内；`raw_json` 的 `ah`、`ou` 均为空，半场大小角有两行 | 已有关联记录 |
| 4206618795 | 19/20 法甲 | Montpellier – Toulouse | 让角 Open/Close | Titan ID `1723709` 已在表内；`ah` 为空，`ou` 有两家，半场大小角有一行 | 已有关联记录 |
| 2669041737 | 26/27 法甲 | Marseille – Strasbourg | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 4040354208 | 21/22 西甲 | Real Madrid – Espanyol | 让角、全场大小角、半场大小角 Open/Close | 无 Titan 表记录 | `2021-2022_31.json` 可将比赛映射到 Titan ID `2038669`；缓存开球时间与项目赛程相差约 12 分钟 |
| 1528007689 | 24/25 西甲 | Getafe – Leganes | 让角 Open/Close | Titan ID `2596664` 已在表内；`ah` 为空，`ou` 与半场大小角均有记录 | 已有关联记录 |
| 4267814228 | 24/25 西甲 | Arsenal – Man Utd | 让角、全场大小角、半场大小角 Open/Close | 无 Titan 表记录 | 西甲本地赛程缓存无匹配；`fixtures.raw_json` 自身将赛事标为 `Spain Primera Liga`，队名仍是 Arsenal – Man Utd，属于源记录标签矛盾 |
| 2716010485 | 26/27 西甲 | Deportivo A Coruna – Elche | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 3006569256 | 26/27 西甲 | Sevilla – Rayo Vallecano | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 3064979286 | 26/27 西甲 | CD Alaves – Getafe | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 3308019339 | 26/27 西甲 | Deportivo La Coruna – Elche | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 4119372646 | 26/27 西甲 | Racing Santander – Villarreal | 让角 Open/Close | 无 Titan 表记录 | 无 26/27 赛季缓存 |
| 2003256264 | 20/21 意甲 | Torino – Lazio | 半场大小角 Open/Close | Titan ID `1915325` 已在表内；`raw_json.half_ou` 为空 | 已有关联记录 |

- 让角共剩 11 场，Open 和 Close 各 11 个比赛时点。
- 全场大小角共剩 3 场，Open 和 Close 各 3 个比赛时点。
- 半场大小角共剩 3 场，Open 和 Close 各 3 个比赛时点。
- `4267814228` 原始 `fixtures.raw_json` 同时记有 `league.id=4212821298`、`league.name="Spain Primera Liga"` 和 Arsenal/Man Utd 队名，错误标签来自原始赛程记录；当前代码按该 `league_id` 保留为西甲。无法仅凭本地证据断定其真实比赛赛事 ID，应按“源赛事标签矛盾”处理，不应塞入西甲 Titan 赛程。
- 其余 26/27 缺口在本地没有 `2026-2027` 球探赛程缓存，不能据此生成 Titan 比赛 ID。
- 对缺 Titan 表行的目标，按联赛、规范化队名和开球时间（±24 小时）检索过整张 Titan 表（包括 `fivedollar_id` 为空或关联到别场的行）；未发现可离线认领的同场孤儿记录。

## 原始数据字段复核

- 主工作区未提交版与 V4 版的 `titan_corner_odds` 都只有半场大小角 Close 专用列。`raw_json.half_ou` 保留解析出的各公司完整盘口行，包括 `bookmaker`、`open_line/open_h/open_a` 和 `close_line/close_h/close_a`。
- 15,951 行中，15,603 行的 `raw_json.half_ou` 有效 Open，Close 同为 15,603 行。当前 Close 专用列与按 `_pick_half_ou_row` 规则从 JSON 复算的 Close 逐条一致。新增专用 Open 字段可从现有 JSON 离线恢复。
- `open_h/open_a` 在大小角市场表示 Over/Under，写入时应对应 `_o/_u`。若需要与 5Dollar Bet365 同公司，须在 `half_ou` 中选 `bookmaker == "36*"`；不能直接将当前主 `bookmaker` 或某个跨公司 fallback 当作该市场公司。
- Titan 页面 11 列格式把 Open 放在 cells 1–3、Close 放在 cells 7–9，中间滚球为 cells 4–6。旧 7–9 列格式解析器把 cells 4–6 回退标作 Close；raw JSON 不记录原 HTML 列数，因此这类旧行的 Close 时间语义无法离线证明。

## 定向获取可行性

- 已有本地赛程缓存可将 `fixture_id=4040354208` 精确对应到 Titan `2038669`。但目前 CLI 没有只输入单场 Titan ID 的选项；`--missing-only` 会跳过已有 Titan 行，因此不能重试 `4206618795` 或其它已有空盘口行。通过缓存获取 `2038669` 的 ID 后，仍需单场抓取入口才能重取盘面。
- 初次核验曾用两次无 Cookie HTTP 请求访问 `2038669` 半场大小角页面，一次经系统代理，一次直连，均未收到 HTTP 状态或页面内容。按后续限定改用仓库 Playwright Chromium 匿名上下文后，单次页面访问返回 `net::ERR_HTTP2_PROTOCOL_ERROR`，没有 HTML、登录提示或挑战页。未取同场其他页面，也未继续请求。网络回执分别保存在 `data/runtime/titan_recovery_probe_2038669_half.json` 和 `data/runtime/titan_recovery_chromium_probe_2038669_half.json`。
- 两个常被追问的原 ID 状态不同：`4206618795` 已有 Titan ID `1723709`，但原始 `ah` 确实为空；`4040354208` 尚无数据库盘面行，不过本地缓存给出 Titan ID `2038669`。两者都没有可离线恢复的让角原始报价。后者只差一个定向盘面请求，当前网络连接未成功。

## 代码与复验位置

- `code/ingest/sync_titan_corner.py` 和 `v4/code/ingest/sync_titan_corner.py`：赛程缓存、公开赛程映射、`parse_corner_table_html()`、`_pick_half_ou_row()` 与 `--missing-only` 筛选。
- `data/raw/titan_schedules/2021-2022_31.json`：`fixture_id=4040354208` 的缓存赛程映射。
- `data/runtime/titan_recovery_probe_2038669_half.json`、`data/runtime/titan_recovery_chromium_probe_2038669_half.json`：单场网络尝试回执；均无原始盘口 HTML。
- 本次数据库核查全程只读；未抓取成功数据、未改库、未提交。
