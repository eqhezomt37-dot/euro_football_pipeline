# Fixture result exceptions — 2026-12-19

本记录依据本机只读快照核验，生成时没有发起网络请求，也没有写入生产主库。法甲比赛以 5Dollar 的候选快照为入口，再核对 Football-Data、ESPN、PitchAPI；5Dollar 原始 `status=unknown` / `result_unconfirmed` 不作为完赛确认依据。

## 2025/26 法甲候选赛果

| 比赛（2026-04-19 UTC） | Football-Data | ESPN | PitchAPI | 5Dollar 快照 | 判断 |
|---|---|---|---|---|---|
| Metz–Paris FC | FT 1–3；HT 1–1；角球 6–5；黄牌 2–2；红牌 0–0 | FT 1–3；赛后状态完整 | FT 1–3；角球 6–5；半场角球 3–1；黄牌 2–2；红牌 0–0 | FT 快照 1–1、HT 1–1；角球 3–1；状态未确认 | 三个独立来源支持 1–3；5Dollar 的 FT 与角球快照不一致，不能直接采信 |
| Nantes–Brest | FT 1–1；HT 1–0；角球 11–0；黄牌 2–2；红牌 1–0 | FT 1–1；赛后状态完整 | FT 1–1；角球 11–0；半场角球 5–0；黄牌 2–2；红牌 0–0 | FT 快照 1–0、HT 1–0；角球 8–0；红牌 0–0；状态未确认 | FT 和角球一致；主队红牌来源冲突（FD=1、PitchAPI=0），红牌暂不定值 |
| Strasbourg–Rennes | FT 0–3；HT 0–1；角球 2–9；黄牌 0–1；红牌 0–0 | FT 0–3；赛后状态完整 | FT 0–3；角球 2–9；半场角球 2–4；黄牌缺主队值；红牌 0–0 | FT 快照 0–3、HT 0–1；角球 2–6；黄牌 0–1；状态未确认 | 三个来源支持 FT；角球以 FD 与 PitchAPI 一致值 2–9 为准，5Dollar 快照不一致 |

ESPN 的本地原始比赛事件仅确认 FT 比分与赛后状态，不含可用的半场比分、角球或牌数。PitchAPI 的 `time_utc` 明确为 UTC 时间；半场角球取 `FirstHalf` 统计。空字符串代表来源缺值，不按 0 处理。

## 2026/27 西甲 Rayo Vallecano–Athletic Club 日期冲突

| 来源 | 主键 | 原始开赛时间 | 赛果/补充 |
|---|---|---|---|
| Football-Data | `FD-2627-SP1:2026-10-10:Vallecano:Ath Bilbao` | 2026-10-10 12:00 UTC | FT 0–5，HT 0–2，角球 3–7，黄牌 1–2，红牌 0–0 |
| ESPN scoreboard | `401882849` | `2026-12-09T19:00Z`（event 与 competition `startDate` 一致） | Athletic Club at Rayo Vallecano，FT 状态，比分 0–5；场地 Estadio de Vallecas |
| PitchAPI | `m_19qggZ` | `time_utc=2026-12-09T19:00:00Z` | Rayo Vallecano–Athletic Club，finished，FT 0–5 |
| 5Dollar | `4019389726` | `2026-12-09T15:59:32+00:00` | FT 0–5、HT 0–2；角球 3–7；黄牌 1–2；红牌 0–0 |
| 主库 `fixtures` / `match_links` | 未找到匹配行 | — | 本地生产库当前没有对应主键或映射行 |

ESPN 与 PitchAPI 在同一赛事、同一北京时间/UTC 开球点（2026-12-09 19:00 UTC）、同一主客队与 0–5 赛果上相互印证；这确认了 12 月 9 日确有这场比赛。5Dollar 日期也为 12 月 9 日，但其原始时刻 15:59:32 UTC 比 ESPN / PitchAPI 早 3 小时 28 秒，不能按该时刻直接对齐。Football-Data 的 10 月 10 日同主客、同比分记录与该赛程冲突；当前证据不能证明它是另一场真实比赛，需标为异常候选，不能合并到 12 月 9 日 fixture，也不应自动改写任何来源时间。

## 核验边界

- 三份法甲逐场来源证据保存在 `data/runtime/v4_20261219/<5Dollar fixture ID>.verified.json`，原始响应保存在同目录对应 `.json`；西甲 ESPN 赛事来自 `data/runtime/v4_context_stage/espn_scoreboard_esp_1_202612.json`，PitchAPI 来自主库 `context_raw` 只读快照。
- 本结论描述的是该批本地快照可见的覆盖范围，不等于上游当前状态；后续补证应保留原来源主键与原始时间。
- 只读检查未写主库、未改采集逻辑，也未清洗或重编号任一来源记录。
