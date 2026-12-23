# V4 全库覆盖缺口复核与球探网角球审计

- 核查时点：2026-12-19（Asia/Shanghai）；5Dollar 队列于 01:47:31 完成 8/8 步骤后复核。
- 范围：2019/20–2026/27 完赛赛程，Big5、M2、欧战与杯赛三组；主库开盘/终盘赔率与逐笔历史、赛果和事件、扩展源、竞彩/传足桥接，以及球探网角球表。
- 数据库：使用项目 `open_readonly_db` 只读打开共享主库 `D:\euro_football_pipeline\data\europe_football.sqlite3` 和 `jingcai_lottery.sqlite3`。主库初扫为 4,231,659,520 bytes，复核为 4,244,529,152 bytes；文件大小随补库变化，不作为扫描身份。本审计未发网络请求、未写数据库、未启动/停止/干扰补库任务。
- 口径：分母为 `fixtures.status=finished`。基础比分字段代表常规时间；盘口有值率按 5Dollar `fixture_odds.bet365_json` 对应市场至少有一组开盘或终盘数值统计，并非纯终盘有值率；逐笔历史覆盖以 `fixture_odds_history` 比赛×市场记录行和非空 tick 分开统计。
- 分组映射：Big5 = 英超、西甲、意甲、德甲、法甲；M2 = 英冠、西乙、意乙、德乙、法乙、荷甲、葡超；欧战与杯赛 = 其余 `fixtures.league_id`，包括欧战、国内杯赛及国际赛事。

> **补录前快照说明**：下方历史矩阵与初始结论形成于 12/04–18 的 99 场补录之前，保留用于追溯。后续已补入 48+51 场，10 市场 990/990 条有非空 tick，`source_raw` 增加 99 条 5Dollar 记录；当前仍需完成 M0.08 COV。补录后的角球和 Titan 字段见[角球补充资产](20261219_corner_overlay.md)及[Titan 定向复核](20261219_titan_recovery.md)。

## 初扫描结论（补录前快照）

- 5Dollar 的 8/8 补库步骤已结束；修正旧 `hcov` 分组键覆盖问题后，25/26 五大 1,748 场各市场均有 history 行，但 `corner_asian` 仅 280 场有非空 tick。该结果不证明 19:00 或 T-20 报价有效、及时。
- 25/26 法甲本地底表有 302 场 finished，完整赛程应为 306 场，其中 3 场底表缺失、1 场腰斩。26/27 五大 49 条核心市场缺行候选含 1 条重复，优先按 48 场唯一比赛核验。
- Football-Data 与 PitchAPI 赛季标签已更正。26/27 Big5 ESPN `context_raw` 为 0 不代表无数据：`source_raw` 与 `match_links` 各有 608 场双方 11 人首发，`pitch_raw` 有 608 份 stats。Transfermarkt 历史名单另有 2,030 行缺 `team_id`，当前五大伤停 10/10 来自另一采集链路。
- 老季 Big5 角盘候选 451 场中 449 场有有效 Titan 报价；其余 2 场分别为 Titan `ah` 为空和无 Titan 记录。
- 优先行动：核对法甲 4 场赛程差额；按唯一 `fixture_id` 核验 48 场缺行并安排受控补抓；确认 TM 未映射俱乐部身份；定向核查 2 场老季 Titan 角盘。完成前 M0.08 保持未通过。
- 复核明细见[数据复核](20261219_data_recheck.md)与[历史数据缺口](20261219_history_gaps.md)。以下细项保留扫描明细与来源边界。

## 既有补库与来源记录

- **A｜可利用的现成补角数据**：25/26 五大 `corner_asian` 空 tick 的 1,468 场均已在 `titan_corner_odds` 以 `fivedollar_id` 精确关联，且有让角初盘、终盘线与双方水位；另有全场大小角和半场大小角终盘。它们是独立来源字段，不能当作 Bet365 报价。逐场清单见附录 A。
- **A｜老季 Big5 角盘复核**：19/20、20/21、21/22 五大按 5Dollar 缺有效 `corner_asian` 的候选分别为 161、174、116 场，共 451 场。当前只读数据库中，449 场已精确匹配 Titan 记录，且有有效开盘或终盘让角线与双方水位；1 场虽有 Titan 记录但 `ah` 为空（`fixture_id=4206618795`），另 1 场尚无 Titan 记录（`fixture_id=4040354208`）。所以仍有 2 场没有可用让角报价，不能把“已入表”当作“有盘口”。详细候选清单保留在附录 B。
- **Titan 队列边界**：`2639` 是跨多个联赛和赛事的 Titan 队列差集，不是这 451 场五大候选。当前数据库已有老季 Titan 记录，不应再次使用全范围命令。脚本先按 `titan_match_id` 跳过已入表比赛，再按其他主源有效角盘过滤；即使 Titan 行的 `ah` 为空，也会被视为已处理，不会自动重试。剩余 2 场需定向核对。
- **B｜上游/市场边界**：5Dollar 牌数盘口在 22/23 以前为 0/值缺失（与交接台账一致）；M2、杯赛的牌数盘口在多个赛季低于 95%，不能把“有赛程”当成“上游开过牌盘”。历史 `fixture_odds` 里的 `corner_asian` 空值不等于逐场漏爬：台账确认 5Dollar 在 2024-09–11、2025-05、2025-08 至 2026-04 中旬存在 Bet365 让角断窗，另有市场/赛事本来不开盘。无盘比赛不得造值。
- **C｜补库队列状态已更新**：`output/logs/backfill_all_gaps_20261217.log` 记录覆盖多个赛事的队列 8 个步骤于 2026-12-19 01:47:31 全部结束（exit 0），并非仅国内杯赛。下方逐笔覆盖已在队列结束后按当前主库重算；仍需区分记录行与非空 tick。
- **当前无已证实的 5Dollar 原表 A 类**：赛事牌数历史缺失和 25/26 五大让角断窗可找到替代来源，但未发现已存在、可把替代来源安全并入 `fixture_odds.bet365_json` 的本地补库脚本。故“替代数据存在”与“原源盘口已补齐”必须分开标记。

## 基础赛果与事件覆盖矩阵

完赛样本各赛季×组的场次数及有效字段计数如下；本地库 19/20–26/27 当前赛程均已完赛落库，少数赛事合并多个分组项。

```text
19/20 Big5 total 1719 finished 1719 score90 1719 corners 1719 yellow 1719 red 1719 events 1719
19/20 M2 total 2494 finished 2494 score90 2494 corners 2494 yellow 2494 red 2494 events 2494
19/20 欧战与杯赛 total 930 finished 930 score90 930 corners 930 yellow 930 red 930 events 930
20/21 Big5 total 1815 finished 1815 score90 1815 corners 1815 yellow 1815 red 1815 events 1814
20/21 M2 total 2680 finished 2680 score90 2680 corners 2680 yellow 2680 red 2680 events 2680
20/21 欧战与杯赛 total 858 finished 858 score90 858 corners 858 yellow 858 red 858 events 858
21/22 Big5 total 1758 finished 1758 score90 1758 corners 1758 yellow 1758 red 1758 events 1758
21/22 M2 total 2583 finished 2583 score90 2583 corners 2583 yellow 2583 red 2583 events 2582
21/22 欧战与杯赛 total 937 finished 937 score90 937 corners 937 yellow 937 red 937 events 937
22/23 Big5 total 1820 finished 1820 score90 1820 corners 1820 yellow 1820 red 1820 events 1819
22/23 M2 total 2700 finished 2700 score90 2700 corners 2700 yellow 2700 red 2700 events 2700
22/23 欧战与杯赛 total 1286 finished 1286 score90 1286 corners 1286 yellow 1286 red 1286 events 1285
23/24 Big5 total 1754 finished 1752 score90 1752 corners 1752 yellow 1752 red 1752 events 1752
23/24 M2 total 2706 finished 2706 score90 2706 corners 2706 yellow 2706 red 2706 events 2706
23/24 欧战与杯赛 total 1731 finished 1731 score90 1731 corners 1731 yellow 1731 red 1731 events 1727
24/25 Big5 total 1750 finished 1750 score90 1750 corners 1750 yellow 1750 red 1750 events 1748
24/25 M2 total 2626 finished 2626 score90 2626 corners 2626 yellow 2626 red 2626 events 2624
24/25 欧战与杯赛 total 1824 finished 1824 score90 1824 corners 1824 yellow 1824 red 1824 events 1824
25/26 Big5 total 1748 finished 1748 score90 1748 corners 1748 yellow 1748 red 1748 events 1748
25/26 M2 total 2636 finished 2636 score90 2636 corners 2636 yellow 2636 red 2636 events 2635
25/26 欧战与杯赛 total 1613 finished 1613 score90 1613 corners 1613 yellow 1613 red 1613 events 1612
26/27 Big5 total 657 finished 657 score90 657 corners 657 yellow 657 red 657 events 656
26/27 M2 total 953 finished 953 score90 953 corners 953 yellow 953 red 953 events 953
26/27 欧战与杯赛 total 910 finished 910 score90 910 corners 910 yellow 910 red 910 events 910

```
- 唯一事件缺值（完整赛季范围内 15 场）：20/21 Fiorentina–Benevento；21/22 Gil Vicente–Paços Ferreira；22/23 Lille–Marseille、Birmingham–Blackburn；23/24 Morocco–South Africa、Iran–Syria、Stockport–Worksop Town、Bahrain–Japan；24/25 Fulham–Aston Villa、Newcastle–Brighton、Sassuolo–Carrarese、Arouca–Estrela Amadora；25/26 Athletic Bilbao–Sporting、Virtus Entella–Frosinone；26/27 Deportivo La Coruña–Elche。进程中的队列是否会回填其中赛事未能从本机日志证实。

## 5Dollar 开盘或终盘赔率有值率

- 市场映射：`asian` = `asian_handicap`；`goalline` = `goal_line`；`asian_half` = `asian_handicap_half`；`goalline_half` = `goal_line_half`；`corner` = `corner_line`；`corner_half` = `corner_line_half`；`cards` = `card_line`；`cards_half` = `card_asian`。括号内为有值场次/完赛总场次（%）。

```text
19/20 Big5 N=1719 1x2:1719/1719(100.0%) asian:1719/1719(100.0%) goalline:1719/1719(100.0%) asian_half:1712/1719(99.6%) goalline_half:1713/1719(99.7%) corner:1719/1719(100.0%) corner_half:1713/1719(99.7%) corner_asian:1563/1719(90.9%) cards:0/1719(0.0%) cards_half:0/1719(0.0%)
19/20 M2 N=2494 1x2:2491/2494(99.9%) asian:2489/2494(99.8%) goalline:2490/2494(99.8%) asian_half:2489/2494(99.8%) goalline_half:2489/2494(99.8%) corner:2489/2494(99.8%) corner_half:2488/2494(99.8%) corner_asian:652/2494(26.1%) cards:0/2494(0.0%) cards_half:0/2494(0.0%)
19/20 欧战与杯赛 N=930 1x2:924/930(99.4%) asian:917/930(98.6%) goalline:918/930(98.7%) asian_half:914/930(98.3%) goalline_half:914/930(98.3%) corner:807/930(86.8%) corner_half:810/930(87.1%) corner_asian:273/930(29.4%) cards:0/930(0.0%) cards_half:0/930(0.0%)
20/21 Big5 N=1815 1x2:1813/1815(99.9%) asian:1812/1815(99.8%) goalline:1813/1815(99.9%) asian_half:1808/1815(99.6%) goalline_half:1808/1815(99.6%) corner:1788/1815(98.5%) corner_half:1788/1815(98.5%) corner_asian:1641/1815(90.4%) cards:0/1815(0.0%) cards_half:0/1815(0.0%)
20/21 M2 N=2680 1x2:2676/2680(99.9%) asian:2666/2680(99.5%) goalline:2667/2680(99.5%) asian_half:2651/2680(98.9%) goalline_half:2653/2680(99.0%) corner:2630/2680(98.1%) corner_half:2615/2680(97.6%) corner_asian:619/2680(23.1%) cards:0/2680(0.0%) cards_half:0/2680(0.0%)
20/21 欧战与杯赛 N=858 1x2:854/858(99.5%) asian:828/858(96.5%) goalline:826/858(96.3%) asian_half:816/858(95.1%) goalline_half:816/858(95.1%) corner:783/858(91.3%) corner_half:781/858(91.0%) corner_asian:321/858(37.4%) cards:0/858(0.0%) cards_half:0/858(0.0%)
21/22 Big5 N=1758 1x2:1756/1758(99.9%) asian:1756/1758(99.9%) goalline:1756/1758(99.9%) asian_half:1747/1758(99.4%) goalline_half:1747/1758(99.4%) corner:1691/1758(96.2%) corner_half:1691/1758(96.2%) corner_asian:1642/1758(93.4%) cards:0/1758(0.0%) cards_half:0/1758(0.0%)
21/22 M2 N=2583 1x2:2574/2583(99.7%) asian:2574/2583(99.7%) goalline:2574/2583(99.7%) asian_half:2557/2583(99.0%) goalline_half:2559/2583(99.1%) corner:2537/2583(98.2%) corner_half:2527/2583(97.8%) corner_asian:1517/2583(58.7%) cards:0/2583(0.0%) cards_half:0/2583(0.0%)
21/22 欧战与杯赛 N=937 1x2:937/937(100.0%) asian:921/937(98.3%) goalline:921/937(98.3%) asian_half:917/937(97.9%) goalline_half:917/937(97.9%) corner:795/937(84.8%) corner_half:782/937(83.5%) corner_asian:493/937(52.6%) cards:0/937(0.0%) cards_half:0/937(0.0%)
22/23 Big5 N=1820 1x2:1819/1820(99.9%) asian:1819/1820(99.9%) goalline:1819/1820(99.9%) asian_half:1819/1820(99.9%) goalline_half:1819/1820(99.9%) corner:1819/1820(99.9%) corner_half:1819/1820(99.9%) corner_asian:1819/1820(99.9%) cards:1244/1820(68.4%) cards_half:1276/1820(70.1%)
22/23 M2 N=2700 1x2:2697/2700(99.9%) asian:2697/2700(99.9%) goalline:2697/2700(99.9%) asian_half:2697/2700(99.9%) goalline_half:2697/2700(99.9%) corner:2695/2700(99.8%) corner_half:2695/2700(99.8%) corner_asian:2303/2700(85.3%) cards:409/2700(15.1%) cards_half:419/2700(15.5%)
22/23 欧战与杯赛 N=1286 1x2:1280/1286(99.5%) asian:1279/1286(99.5%) goalline:1279/1286(99.5%) asian_half:1279/1286(99.5%) goalline_half:1279/1286(99.5%) corner:1199/1286(93.2%) corner_half:1190/1286(92.5%) corner_asian:934/1286(72.6%) cards:365/1286(28.4%) cards_half:365/1286(28.4%)
23/24 Big5 N=1752 1x2:1751/1752(99.9%) asian:1751/1752(99.9%) goalline:1751/1752(99.9%) asian_half:1751/1752(99.9%) goalline_half:1749/1752(99.8%) corner:1751/1752(99.9%) corner_half:1751/1752(99.9%) corner_asian:1750/1752(99.9%) cards:1673/1752(95.5%) cards_half:1673/1752(95.5%)
23/24 M2 N=2706 1x2:2700/2706(99.8%) asian:2700/2706(99.8%) goalline:2700/2706(99.8%) asian_half:2700/2706(99.8%) goalline_half:2700/2706(99.8%) corner:2699/2706(99.7%) corner_half:2699/2706(99.7%) corner_asian:2545/2706(94.1%) cards:554/2706(20.5%) cards_half:554/2706(20.5%)
23/24 欧战与杯赛 N=1731 1x2:1729/1731(99.9%) asian:1720/1731(99.4%) goalline:1720/1731(99.4%) asian_half:1673/1731(96.6%) goalline_half:1673/1731(96.6%) corner:1609/1731(93.0%) corner_half:1599/1731(92.4%) corner_asian:1272/1731(73.5%) cards:720/1731(41.6%) cards_half:719/1731(41.5%)
24/25 Big5 N=1750 1x2:1748/1750(99.9%) asian:1748/1750(99.9%) goalline:1748/1750(99.9%) asian_half:1732/1750(99.0%) goalline_half:1737/1750(99.3%) corner:1748/1750(99.9%) corner_half:1747/1750(99.8%) corner_asian:1295/1750(74.0%) cards:1649/1750(94.2%) cards_half:1648/1750(94.2%)
24/25 M2 N=2626 1x2:2620/2626(99.8%) asian:2620/2626(99.8%) goalline:2620/2626(99.8%) asian_half:2557/2626(97.4%) goalline_half:2579/2626(98.2%) corner:2619/2626(99.7%) corner_half:2619/2626(99.7%) corner_asian:1957/2626(74.5%) cards:548/2626(20.9%) cards_half:548/2626(20.9%)
24/25 欧战与杯赛 N=1824 1x2:1824/1824(100.0%) asian:1824/1824(100.0%) goalline:1824/1824(100.0%) asian_half:1667/1824(91.4%) goalline_half:1705/1824(93.5%) corner:1713/1824(93.9%) corner_half:1710/1824(93.8%) corner_asian:950/1824(52.1%) cards:724/1824(39.7%) cards_half:718/1824(39.4%)
25/26 Big5 N=1748 1x2:1748/1748(100.0%) asian:1748/1748(100.0%) goalline:1748/1748(100.0%) asian_half:1748/1748(100.0%) goalline_half:1748/1748(100.0%) corner:1748/1748(100.0%) corner_half:1748/1748(100.0%) corner_asian:280/1748(16.0%) cards:1741/1748(99.6%) cards_half:1741/1748(99.6%)
25/26 M2 N=2636 1x2:2634/2636(99.9%) asian:2634/2636(99.9%) goalline:2634/2636(99.9%) asian_half:2633/2636(99.9%) goalline_half:2633/2636(99.9%) corner:2634/2636(99.9%) corner_half:2634/2636(99.9%) corner_asian:347/2636(13.2%) cards:910/2636(34.5%) cards_half:908/2636(34.4%)
25/26 欧战与杯赛 N=1613 1x2:1613/1613(100.0%) asian:1613/1613(100.0%) goalline:1613/1613(100.0%) asian_half:1608/1613(99.7%) goalline_half:1608/1613(99.7%) corner:1495/1613(92.7%) corner_half:1454/1613(90.1%) corner_asian:112/1613(6.9%) cards:792/1613(49.1%) cards_half:790/1613(49.0%)
26/27 Big5 N=657 1x2:657/657(100.0%) asian:657/657(100.0%) goalline:657/657(100.0%) asian_half:657/657(100.0%) goalline_half:657/657(100.0%) corner:657/657(100.0%) corner_half:657/657(100.0%) corner_asian:651/657(99.1%) cards:654/657(99.5%) cards_half:653/657(99.4%)
26/27 M2 N=953 1x2:953/953(100.0%) asian:952/953(99.9%) goalline:952/953(99.9%) asian_half:947/953(99.4%) goalline_half:947/953(99.4%) corner:952/953(99.9%) corner_half:952/953(99.9%) corner_asian:864/953(90.7%) cards:499/953(52.4%) cards_half:498/953(52.3%)
26/27 欧战与杯赛 N=910 1x2:910/910(100.0%) asian:910/910(100.0%) goalline:910/910(100.0%) asian_half:910/910(100.0%) goalline_half:910/910(100.0%) corner:842/910(92.5%) corner_half:826/910(90.8%) corner_asian:565/910(62.1%) cards:357/910(39.2%) cards_half:357/910(39.2%)

```
- 明确低于 95% 的盘：8 大核心市场中的 `corner_asian`（19/20–26/27 多组），以及 `cards`/`cards_half`（除五大 23/24、25/26、26/27 接近或超过 95% 外，M2 与杯赛大多明显低于 95%）。`asian`、`goalline` 等核心主盘整体接近全覆盖，例外主要落在部分早季杯赛/次级联赛半场盘。
- 25/26 Big5 的 `corner_asian` 为 280/1,748（16.0%）；失值不是赛果或基础角球缺失：同组终盘总角、半场总角均为 100%。与台账记录的 Bet365 上游让角断窗一致。

## 5Dollar 逐笔赔率历史覆盖

- fixture_odds_history 当前共 347,214 行，均为 bet365，含 10 个市场。表中每格为“有记录场次/tick_count>0 场次”，分母 N 是该组完赛场次；is_complete=1 只表示历史分页采集结束，不能据此认定有有效 tick。
- 本次覆盖数于 2026-12-19 重新从只读主库计算。早先扫描把联赛计数写进同一个“赛季×分组×市场”键，最后只留下该组最后一个联赛的数据，造成 Big5 看起来约 380 场；现按市场及联赛重核。19/20–21/22 多赛事逐笔队列已于 2026-12-19 01:47:31 完成 8/8 步骤（exit 0），并非只覆盖国内杯赛；以下为结束后存量快照。

```text
19/20 Big5 N=1719 1x2=1719/1719 asian=1719/1719 asian_half=1712/1712 cards=0/0 cards_asian=0/0 corner=1719/1719 corner_asian=1563/1558 corner_half=1713/1713 goalline=1719/1719 goalline_half=1713/1713
19/20 M2 N=2494 1x2=2491/2491 asian=2489/2489 asian_half=2489/2489 cards=0/0 cards_asian=0/0 corner=2489/2489 corner_asian=652/652 corner_half=2488/2488 goalline=2490/2490 goalline_half=2489/2489
19/20 欧战与杯赛 N=930 1x2=924/924 asian=917/917 asian_half=914/914 cards=0/0 cards_asian=0/0 corner=807/807 corner_asian=273/273 corner_half=810/810 goalline=918/918 goalline_half=914/914
20/21 Big5 N=1815 1x2=1813/1813 asian=1812/1812 asian_half=1808/1808 cards=0/0 cards_asian=0/0 corner=1788/1788 corner_asian=1641/1641 corner_half=1788/1788 goalline=1813/1813 goalline_half=1808/1808
20/21 M2 N=2680 1x2=2676/2676 asian=2666/2666 asian_half=2651/2651 cards=0/0 cards_asian=0/0 corner=2630/2630 corner_asian=619/618 corner_half=2615/2615 goalline=2667/2667 goalline_half=2653/2653
20/21 欧战与杯赛 N=858 1x2=854/854 asian=828/828 asian_half=816/816 cards=0/0 cards_asian=0/0 corner=783/783 corner_asian=321/321 corner_half=781/781 goalline=826/826 goalline_half=816/816
21/22 Big5 N=1758 1x2=1756/1756 asian=1756/1756 asian_half=1747/1747 cards=0/0 cards_asian=0/0 corner=1691/1691 corner_asian=1642/1642 corner_half=1691/1691 goalline=1756/1756 goalline_half=1747/1747
21/22 M2 N=2583 1x2=2574/2574 asian=2574/2574 asian_half=2557/2557 cards=0/0 cards_asian=0/0 corner=2537/2537 corner_asian=1517/1517 corner_half=2527/2527 goalline=2574/2574 goalline_half=2559/2559
21/22 欧战与杯赛 N=937 1x2=937/937 asian=921/921 asian_half=917/917 cards=0/0 cards_asian=0/0 corner=795/795 corner_asian=493/493 corner_half=782/782 goalline=921/921 goalline_half=917/917
22/23 Big5 N=1820 1x2=1820/1819 asian=1820/1819 asian_half=1820/1819 cards=1820/1244 cards_asian=1820/1276 corner=1820/1819 corner_asian=1820/1819 corner_half=1820/1819 goalline=1820/1819 goalline_half=1820/1819
22/23 M2 N=2700 1x2=2700/2697 asian=2700/2697 asian_half=2697/2697 cards=550/375 cards_asian=550/385 corner=2700/2695 corner_asian=2303/2303 corner_half=2700/2695 goalline=2700/2697 goalline_half=2697/2697
22/23 欧战与杯赛 N=1286 1x2=1197/1192 asian=1197/1191 asian_half=1191/1191 cards=512/361 cards_asian=512/361 corner=1111/1111 corner_asian=878/878 corner_half=1102/1102 goalline=1197/1191 goalline_half=1191/1191
23/24 Big5 N=1752 1x2=1752/1751 asian=1752/1751 asian_half=1752/1751 cards=1752/1673 cards_asian=1752/1673 corner=1752/1751 corner_asian=1752/1750 corner_half=1752/1751 goalline=1752/1751 goalline_half=1752/1749
23/24 M2 N=2706 1x2=2706/2700 asian=2706/2700 asian_half=2700/2700 cards=559/550 cards_asian=559/550 corner=2706/2699 corner_asian=2545/2545 corner_half=2706/2699 goalline=2706/2700 goalline_half=2700/2700
23/24 欧战与杯赛 N=1731 1x2=1630/1628 asian=1630/1619 asian_half=1586/1586 cards=831/716 cards_asian=831/715 corner=1516/1516 corner_asian=1266/1266 corner_half=1508/1505 goalline=1630/1619 goalline_half=1586/1586
24/25 Big5 N=1750 1x2=1750/1748 asian=1750/1748 asian_half=1750/1732 cards=1750/1649 cards_asian=1750/1648 corner=1750/1748 corner_asian=1750/1295 corner_half=1750/1747 goalline=1750/1748 goalline_half=1750/1737
24/25 M2 N=2626 1x2=2626/2620 asian=2626/2620 asian_half=2557/2557 cards=564/546 cards_asian=564/546 corner=2626/2619 corner_asian=1957/1957 corner_half=2626/2619 goalline=2626/2620 goalline_half=2579/2579
24/25 欧战与杯赛 N=1824 1x2=1558/1558 asian=1558/1558 asian_half=1452/1452 cards=777/653 cards_asian=772/648 corner=1450/1450 corner_asian=870/870 corner_half=1447/1447 goalline=1558/1558 goalline_half=1478/1478
25/26 Big5 N=1748 1x2=1748/1748 asian=1748/1748 asian_half=1748/1748 cards=1748/1741 cards_asian=1748/1741 corner=1748/1748 corner_asian=1748/280 corner_half=1748/1748 goalline=1748/1748 goalline_half=1748/1748
25/26 M2 N=2636 1x2=2636/2634 asian=2636/2634 asian_half=2633/2633 cards=861/861 cards_asian=861/859 corner=2636/2634 corner_asian=347/347 corner_half=2636/2634 goalline=2636/2634 goalline_half=2633/2633
25/26 欧战与杯赛 N=1613 1x2=1612/1612 asian=1612/1612 asian_half=1607/1607 cards=931/791 cards_asian=930/789 corner=1494/1494 corner_asian=112/112 corner_half=1458/1453 goalline=1612/1612 goalline_half=1607/1607
26/27 Big5 N=657 1x2=608/608 asian=608/608 asian_half=608/608 cards=608/605 cards_asian=608/604 corner=608/608 corner_asian=608/603 corner_half=608/608 goalline=608/608 goalline_half=608/608
26/27 M2 N=953 1x2=953/953 asian=953/952 asian_half=953/947 cards=487/487 cards_asian=486/486 corner=953/952 corner_asian=918/863 corner_half=953/952 goalline=953/952 goalline_half=953/947
26/27 欧战与杯赛 N=910 1x2=910/910 asian=910/910 asian_half=910/910 cards=422/357 cards_asian=422/357 corner=842/842 corner_asian=565/563 corner_half=826/826 goalline=910/910 goalline_half=910/910
```
- 表中统计已存比赛×市场记录，不代表每场均有 tick：25/26 Big5 的让角 corner_asian 有 1,748 条采集完成记录，但仅 280 场 tick_count>0，按完赛场数计有效 tick 覆盖为 16.0%。
- 早先“每季约 380 场”的 Big5 history 结论是分组聚合键被逐联赛覆盖造成的统计错误。25/26 五大各市场均有 1,748 条 history 行，但非空 tick 数以表中第二个数为准；`corner_asian` 仅 280 场有 tick。行数不能代表报价存在或时点新鲜，19:00/T-20 可用点见[数据复核](20261219_data_recheck.md)。
- 26/27 Big5 完赛库存 657 场中，核心市场缺 history 行的候选是 49 条记录，含 1 条重复，实际应按 48 场唯一比赛核验；各市场 `608/608` 表示已有 608 场记录行均非空，不表示覆盖 657 场。

## 扩展与上下文数据源

- 以下数据来自主库只读快照，使用项目 `open_readonly_db` 按源表赛季与赛事字段重算。Football-Data 与 PitchAPI 赛季标签已更正；ESPN/PitchAPI 按 `(source, season, competition, kind, match_id)` 去重。各源不是同一套比赛主键，源行数不能直接等同于与 `fixtures` 逐场对齐的覆盖率。
- 赛季统一为 `19/20`–`26/27`。PitchAPI 原始标签 `2021/2022`、`2022/2023` 等已按起止年份映射；`season=2022` 的 64 条、`season=2026` 的 104 条保留为日历年记录。ESPN 使用 `YYYY-YY` 标签。此前 PitchAPI、Football-Data 的赛季标注及 TM 伤停赛事归类已更正，以下数字按修正映射统计。

| 来源/表 | 当前总量 | 正确解读 |
|---|---:|---|
| `fd_matches`（Football-Data） | 41,921 行；19/20–21/22 共 36 个联赛-赛季组合、13,279 行 | 当前 12 个目标联赛均有源行。19/20–21/22 的数据库实数与 HANDOFF 记载的 32,841 行不一致，需以源记录和逐场关联审计查清差异。源行数本身不证明和本地赛程逐场对齐。 |
| `context_raw` ESPN | 每季 fixture 行数：6,091、6,161、6,227、6,069、6,388、6,412、6,474、4,256；referee：5,637、6,113、6,184、6,023、6,368、6,396、5,714、2,641；summary_missing：18、37、42、37、95、68、165、206 | 此列仅统计 `context_raw`。26/27 Big5 在该表为 0，但 `source_raw` 与 `match_links` 各有 608 场双方 11 人首发，不能据此判断无 ESPN 数据。 |
| `context_raw` PitchAPI | 21/22–26/27 fixture 行数：3,675、3,714、3,637、3,761、4,926、4,929 | 历史源行并未全缺，先前全零来自 `YYYY/YYYY` 标签映射错误。26/27 Big5 另有 `pitch_raw` 608 份 stats。各字段与赛事组分布见下表，源比赛 ID 与本地 `fixture_id` 不同，不能将源行数视为已对齐数。 |
| Transfermarkt | roster 59,407；absence history 62,951；coach tenures 3,158；player links 16,847 | 历史名单有 2,030 行缺 `team_id`；伤停按球员记录。当前 46,616 条伤停没有 `competition` 标签，须作为未知单列，不能归入欧战或杯赛。当前五大伤停另由另一条链路采集，12/18 核验 10/10。以上总量均不等同比赛覆盖。 |
| `elo_club_ratings` / `elo_national_matches` | 124,623 个俱乐部×快照 / 8,928 场 | 时间序列数据；俱乐部 Elo 要按开赛前快照匹配，国家队 Elo 仅适用于国家队比赛。 |
| 竞彩/传足独立库 | `jc_matches` 19,249；`jc_odds_history` 184,902；`zc_issues` 836；`zc_issue_matches` 11,704；`lottery_fixture_bridge` 15,765 | bridge 从 22/23 起覆盖。JC 映射 1,773/1,693/2,085/2,425/793，其中已核比分 1,772/1,693/2,081/2,423/793；ZC 映射 1,457/1,499/1,650/1,691/699，其中已核比分 1,457/1,499/1,649/1,691/699。传足按 issue 期次组织，不能直接放入联赛赛季矩阵。 |

### ESPN 与 PitchAPI 按赛季×赛事组计数

- 每格顺序为 ESPN `fixture/referee/summary` 与 PitchAPI `fixture/referee/stats/coach/advanced`。这是源内分赛事、分字段去重后的记录数之和，不是跨源唯一比赛数。PitchAPI 的 19/20、20/21 无记录；台账已记载对应上游范围无数据。
- “其他”包括欧战、杯赛及其他国家/地区赛事。源站未覆盖或端点返回 404 的格子属于上游边界，不自动列为可补缺口。法乙 PitchAPI `stats` 在 22/23–24/25 为 0；个别 `advanced` 端点上游返回 404，详见台账。

| 赛季 | 赛事组 | ESPN fixture/referee/summary | PitchAPI fixture/referee/stats/coach/advanced |
|---|---|---:|---:|
| 19/20 | Big5 | 1,842/1,741/1,741 | 0/0/0/0/0 |
| 19/20 | M2 | 2,714/2,540/2,540 | 0/0/0/0/0 |
| 19/20 | 其他 | 1,535/1,356/1,338 | 0/0/0/0/0 |
| 20/21 | Big5 | 1,836/1,836/1,836 | 0/0/0/0/0 |
| 20/21 | M2 | 2,765/2,764/2,763 | 0/0/0/0/0 |
| 20/21 | 其他 | 1,560/1,513/1,477 | 0/0/0/0/0 |
| 21/22 | Big5 | 1,826/1,826/1,826 | 1,826/1,826/1,826/1,826/380 |
| 21/22 | M2 | 2,724/2,722/2,722 | 1,447/1,447/1,447/1,447/609 |
| 21/22 | 其他 | 1,677/1,636/1,594 | 402/402/402/402/125 |
| 22/23 | Big5 | 1,827/1,822/1,822 | 1,827/1,827/1,827/1,827/380 |
| 22/23 | M2 | 2,690/2,673/2,673 | 1,481/1,481/1,481/1,481/614 |
| 22/23 | 其他 | 1,552/1,528/1,491 | 406/406/406/406/125 |
| 23/24 | Big5 | 1,752/1,752/1,752 | 1,752/1,751/1,751/1,751/380 |
| 23/24 | M2 | 2,527/2,527/2,527 | 1,478/1,478/1,478/1,478/612 |
| 23/24 | 其他 | 2,109/2,089/1,994 | 407/407/407/407/125 |
| 24/25 | Big5 | 1,752/1,752/1,752 | 1,752/1,751/1,751/1,751/1,733 |
| 24/25 | M2 | 2,642/2,642/2,642 | 1,478/1,478/1,478/1,478/1,470 |
| 24/25 | 其他 | 2,018/2,002/1,934 | 531/531/531/531/523 |
| 25/26 | Big5 | 1,752/1,751/1,751 | 1,752/1,752/1,752/1,752/1,752 |
| 25/26 | M2 | 2,636/2,636/2,636 | 2,643/2,636/2,636/2,636/2,636 |
| 25/26 | 其他 | 2,086/1,327/1,881 | 531/531/531/531/531 |
| 26/27 | Big5 | 0/0/0 | 1,752/199/97/705/97 |
| 26/27 | M2 | 2,618/1,218/1,157 | 2,781/1,195/1,129/1,129/1,128 |
| 26/27 | 其他 | 1,638/1,423/1,170 | 396/324/324/178/324 |

### Football-Data 与 Transfermarkt 按赛季×赛事组计数

- Football-Data 列为数据库比赛行/含裁判行/有记录联赛数。19/20–21/22 的 36 组均有记录，合计 13,279 行。裁判字段只出现在英超、英冠，不能概括为所有联赛均含裁判。
- TM 列为名单行/有记录联赛数；伤停列为总记录/赛事未知记录。空赛事名单独报告，不分配到“其他”或杯赛。TM 记录不以比赛 ID 为键，不能解释成 fixture 覆盖。

| 赛季 | 赛事组 | Football-Data 行/裁判/联赛数 | TM 名单行/联赛数 | TM 伤停总行/赛事未知行 |
|---|---|---:|---:|---:|
| 19/20 | Big5 | 1,725/380/5 | 3,561/5 | — |
| 19/20 | M2 | 2,518/552/7 | 5,062/7 | — |
| 19/20 | 伤停总数 | — | — | 5,048/3,375 |
| 20/21 | Big5 | 1,826/380/5 | 3,713/5 | — |
| 20/21 | M2 | 2,692/552/7 | 5,217/7 | — |
| 20/21 | 伤停总数 | — | — | 5,760/4,265 |
| 21/22 | Big5 | 1,826/380/5 | 3,882/5 | — |
| 21/22 | M2 | 2,692/552/7 | 445/7 | — |
| 21/22 | 伤停总数 | — | — | 9,507/7,089 |
| 22/23 | Big5 | 1,826/380/5 | 3,228/5 | — |
| 22/23 | M2 | 2,692/552/7 | 844/7 | — |
| 22/23 | 伤停总数 | — | — | 9,140/6,740 |
| 23/24 | Big5 | 1,752/380/5 | 3,279/5 | — |
| 23/24 | M2 | 2,691/552/7 | 1,283/7 | — |
| 23/24 | 伤停总数 | — | — | 9,866/7,335 |
| 24/25 | Big5 | 1,752/380/5 | 3,412/5 | — |
| 24/25 | M2 | 2,618/552/7 | 2,078/7 | — |
| 24/25 | 伤停总数 | — | — | 10,466/7,817 |
| 25/26 | Big5 | 1,752/380/5 | 3,588/5 | — |
| 25/26 | M2 | 2,617/552/7 | 3,454/7 | — |
| 25/26 | 伤停总数 | — | — | 9,883/7,467 |
| 26/27 | Big5 | 705/150/5 | 3,167/5 | — |
| 26/27 | M2 | 1,157/252/7 | 3,886/7 | — |
| 26/27 | 伤停总数 | — | — | 3,281/2,528 |

- TM 名册矩阵只列 19/20–26/27；59,407 行总数另含 18/19 的 9,308 行。M2 自 21/22 起只有 445、844、1,283、2,078、3,454、3,886 行，虽七个联赛均有记录，仍不能据此判定队伍/球员名单完整。此前 HANDOFF 所称 19/20–21/22 名单补库完成针对五大联赛，不覆盖 M2。
- 竞彩历史表包含较早年份比赛与变动历史；桥接表按项目赛季映射且从 22/23 起覆盖。表内是当前库表存量，不代替逐场匹配审计。

## 球探网角球盘口可行性

- 复核时 `titan_corner_odds` 共 15,951 行，覆盖 2019-20 至 2026-27；其中五大老季候选有效让角 449/451，25/26 五大 1,468 场 5Dollar 缺值样本有效 Titan 让角 1,468/1,468。当前表含 12 个联赛（五大+英冠/西乙/意乙/德乙/法乙/荷甲/葡超）与 3 个欧战（欧冠/欧联/欧协联）；代码无国内杯赛球探赛事 ID 映射。
- 字段：全场让角初盘/终盘线与主客水、全场大小角初盘/终盘线与大/小水、半场大小角**仅终盘**线与大/小水；没有半场让角字段。保存 `bookmaker`、原始 JSON 和采集时间 `fetched_at`，未保存每个盘口报价时间戳。所谓“open/close”是源站盘口阶段值，不足以证明开盘具体时刻或 19:00 可见。
- 庄家：代码按同家公司覆盖让角与大小角优先、再按 `36* > Crow* > 其他` 选取；当前表中公司标签计数 `36* 8,960`、`Crow* 6,114`、`平* 769`、空值 108。5Dollar `fixture_odds.bet365_json` 是 Bet365 字段。球探记录有 36*（Bet365 记号），但大量为皇冠或其他公司；25/26 缺值场中 1,130 场 Crown、338 场 36*。因此样本的庄家口径不统一。
- `fixture_id` 精确关联的 1,468 场 25/26 五大缺盘样本全部有 Titan 让角终盘与开盘值；庄家为 Crown 的 1,130 场、36* 的 338 场。能补有来源标签的角球盘，不能补成 Bet365 盘口。该表与 5Dollar 同时有有效让角值的匹配样本仅 29 场，均非 Titan `36*`，不足以宣称盘口/水位口径一致；请勿跨庄择优替换。
- **时间因果结论**：不适合补 19:00 早盘快照或临场 T-20 输入。没有报价级时间戳，终盘字段显式属于 closing；初盘只表示 open、无开盘发生时刻。适合补充赛后市场档案、外部角球盘存在性/市场结构审计，或单独实验中使用带 source/bookmaker/phase 的引用字段；不适合用作历史决策时点特征。
- 老季可行性：本机表已有 19/20–21/22 Titan 盘口实据。按 451 场 5Dollar 缺值候选逐场匹配后，449 场有有效 Titan 让角报价，2 场仍未解决（1 场无 `ah`，1 场无 Titan 记录）。历史源覆盖了绝大多数候选，但不能保证全部补齐。对 domestic cups 没有映射，不能承诺补。

### 建议执行顺序（审计建议，未执行）

- 只剩附录 B 的 2 场需要定向核对。当前 `--missing-only` 会按 Titan 比赛 ID 跳过已有记录，即使其中 `ah` 为空；直接重跑不会补回该场。新采集前还应核对公开赛程 ID 和比赛对应关系。
- 对 25/26 的 1,468 场，保留 Titan 独立来源与 bookmaker/phase 标记；不得直接覆盖 Bet365 终盘或早盘。若业务上要建立规范化跨来源视图，需另立数据合同/导入实现，不属于本只读审计范围。

## 附录 A：25/26 五大联赛缺失 `corner_asian` 的逐场清单

- 下表 1,468 场：`fixture_id`、UTC 开赛、比赛、Titan ID、公司、Titan 让角终盘线及主/客水。对应开盘字段及全场/半场大小角的完整值已存在于 `titan_corner_odds`，可按 `titan_match_id` 回查。没有球探 ID（若有）或盘口空值的场次仍保留在清单中；本次计数验证缺失角盘记录均已精确链接并完整有值。

| fixture_id | UTC开赛 | 联赛 | 比赛 | titan_match_id | 公司 | AH终盘（线/主水/客水） |
|---:|---|---|---|---:|---|---|
| 3642760006 | 2025-08-22T18:30:00+00:00 | 德甲 | Bayern Munich – RB Leipzig | 2799407 | 36* | 4.0 / 0.85 / 0.95 |
| 145080801 | 2025-08-23T13:30:00+00:00 | 德甲 | SC Freiburg – Augsburg | 2799411 | 36* | 1.5 / 0.95 / 0.85 |
| 764793252 | 2025-08-23T13:30:00+00:00 | 德甲 | Bayer Leverkusen – TSG Hoffenheim | 2799408 | 36* | 3.0 / 0.9 / 0.9 |
| 2343458940 | 2025-08-23T13:30:00+00:00 | 德甲 | Union Berlin – VfB Stuttgart | 2799415 | 36* | -1.0 / 0.8 / 1.0 |
| 2393023510 | 2025-08-23T13:30:00+00:00 | 德甲 | Heidenheim – Wolfsburg | 2799412 | 36* | 0.0 / 0.82 / 0.98 |
| 2504881552 | 2025-08-23T13:30:00+00:00 | 德甲 | Eintracht Frankfurt – Werder Bremen | 2799410 | 36* | 1.5 / 0.8 / 1.0 |
| 3911965984 | 2025-08-23T16:30:00+00:00 | 德甲 | St Pauli – Borussia Dortmund | 2799414 | 36* | -1.0 / 0.95 / 0.85 |
| 462296467 | 2025-08-24T13:30:00+00:00 | 德甲 | Mainz – Cologne | 2799413 | 36* | 1.5 / 0.85 / 0.95 |
| 2400673998 | 2025-08-24T15:30:00+00:00 | 德甲 | Borussia M'gladbach – Hamburg | 2799409 | 36* | 0.5 / 0.8 / 1.0 |
| 118456749 | 2025-08-29T18:30:00+00:00 | 德甲 | Hamburg – St Pauli | 2799419 | 36* | 0.0 / 0.88 / 0.93 |
| 1405151042 | 2025-08-30T13:30:00+00:00 | 德甲 | RB Leipzig – Heidenheim | 2799421 | 36* | 2.0 / 0.8 / 1.0 |
| 2274483747 | 2025-08-30T13:30:00+00:00 | 德甲 | TSG Hoffenheim – Eintracht Frankfurt | 2799420 | 36* | 0.0 / 0.85 / 0.95 |
| 3216458251 | 2025-08-30T13:30:00+00:00 | 德甲 | Werder Bremen – Bayer Leverkusen | 2799423 | 36* | -1.5 / 0.85 / 0.95 |
| 3474750563 | 2025-08-30T13:30:00+00:00 | 德甲 | VfB Stuttgart – Borussia M'gladbach | 2799422 | 36* | 2.5 / 0.85 / 0.95 |
| 3062758858 | 2025-08-30T16:30:00+00:00 | 德甲 | Augsburg – Bayern Munich | 2799416 | 36* | -3.5 / 0.82 / 0.98 |
| 1847559281 | 2025-08-31T13:30:00+00:00 | 德甲 | Wolfsburg – Mainz | 2799424 | 36* | 0.5 / 0.82 / 0.98 |
| 3733983339 | 2025-08-31T15:30:00+00:00 | 德甲 | Borussia Dortmund – Union Berlin | 2799417 | 36* | 3.0 / 0.85 / 0.95 |
| 818859595 | 2025-08-31T17:30:00+00:00 | 德甲 | Cologne – SC Freiburg | 2799418 | 36* | 0.5 / 0.85 / 0.95 |
| 533745350 | 2025-09-12T18:30:00+00:00 | 德甲 | Bayer Leverkusen – Eintracht Frankfurt | 2799425 | 36* | 1.0 / 0.9 / 0.9 |
| 85246651 | 2025-09-13T13:30:00+00:00 | 德甲 | Union Berlin – TSG Hoffenheim | 2799432 | 36* | 0.5 / 1.0 / 0.8 |
| 922910107 | 2025-09-13T13:30:00+00:00 | 德甲 | Wolfsburg – Cologne | 2799433 | 36* | 1.0 / 0.93 / 0.88 |
| 1128111720 | 2025-09-13T13:30:00+00:00 | 德甲 | SC Freiburg – VfB Stuttgart | 2799428 | 36* | -0.5 / 0.85 / 0.95 |
| 2114849429 | 2025-09-13T13:30:00+00:00 | 德甲 | Heidenheim – Borussia Dortmund | 2799429 | 36* | -1.5 / 0.9 / 0.9 |
| 3692835903 | 2025-09-13T13:30:00+00:00 | 德甲 | Mainz – RB Leipzig | 2799430 | 36* | 1.0 / 0.95 / 0.85 |
| 3199781148 | 2025-09-13T16:30:00+00:00 | 德甲 | Bayern Munich – Hamburg | 2799426 | 36* | 6.0 / 1.0 / 0.8 |
| 2772956465 | 2025-09-14T13:30:00+00:00 | 德甲 | St Pauli – Augsburg | 2799431 | 36* | 1.5 / 0.98 / 0.82 |
| 1959876938 | 2025-09-14T15:30:00+00:00 | 德甲 | Borussia M'gladbach – Werder Bremen | 2799427 | 36* | 1.0 / 0.82 / 0.98 |
| 3387698705 | 2025-09-19T18:30:00+00:00 | 德甲 | VfB Stuttgart – St Pauli | 2799441 | Crow* | 1.5 / 0.92 / 0.9 |
| 247768353 | 2025-09-20T13:30:00+00:00 | 德甲 | Augsburg – Mainz | 2799434 | Crow* | -0.25 / 0.9 / 0.92 |
| 649109807 | 2025-09-20T13:30:00+00:00 | 德甲 | Werder Bremen – SC Freiburg | 2799442 | Crow* | 0.25 / 0.97 / 0.85 |
| 772783788 | 2025-09-20T13:30:00+00:00 | 德甲 | Hamburg – Heidenheim | 2799438 | Crow* | 0.75 / 0.83 / 0.99 |
| 4203247051 | 2025-09-20T13:30:00+00:00 | 德甲 | TSG Hoffenheim – Bayern Munich | 2799439 | Crow* | -3.0 / 0.96 / 0.86 |
| 1563322535 | 2025-09-20T16:30:00+00:00 | 德甲 | RB Leipzig – Cologne | 2799440 | Crow* | 1.75 / 0.93 / 0.89 |
| 385620775 | 2025-09-21T13:30:00+00:00 | 德甲 | Eintracht Frankfurt – Union Berlin | 2799437 | Crow* | 2.5 / 0.92 / 0.9 |
| 1010578188 | 2025-09-21T15:30:00+00:00 | 德甲 | Bayer Leverkusen – Borussia M'gladbach | 2799435 | Crow* | 2.75 / 0.99 / 0.83 |
| 3395631970 | 2025-09-21T17:30:00+00:00 | 德甲 | Borussia Dortmund – Wolfsburg | 2799436 | Crow* | 2.5 / 0.91 / 0.91 |
| 2943761195 | 2025-09-26T18:30:00+00:00 | 德甲 | Bayern Munich – Werder Bremen | 2799443 | Crow* | 5.5 / 0.91 / 0.91 |
| 490610186 | 2025-09-27T13:30:00+00:00 | 德甲 | St Pauli – Bayer Leverkusen | 2799449 | Crow* | -0.5 / 0.85 / 0.97 |
| 1303215920 | 2025-09-27T13:30:00+00:00 | 德甲 | Heidenheim – Augsburg | 2799447 | Crow* | 0.25 / 0.97 / 0.85 |
| 3062999198 | 2025-09-27T13:30:00+00:00 | 德甲 | Wolfsburg – RB Leipzig | 2799451 | Crow* | 0.5 / 0.99 / 0.83 |
| 3545692460 | 2025-09-27T13:30:00+00:00 | 德甲 | Mainz – Borussia Dortmund | 2799448 | Crow* | 0.0 / 0.92 / 0.9 |
| 3097745958 | 2025-09-27T16:30:00+00:00 | 德甲 | Borussia M'gladbach – Eintracht Frankfurt | 2799444 | Crow* | 0.0 / 1.0 / 0.82 |
| 3749233024 | 2025-09-28T13:30:00+00:00 | 德甲 | SC Freiburg – TSG Hoffenheim | 2799446 | Crow* | 1.0 / 0.97 / 0.85 |
| 4242255110 | 2025-09-28T15:30:00+00:00 | 德甲 | Cologne – VfB Stuttgart | 2799445 | Crow* | -0.25 / 0.86 / 0.96 |
| 1945593818 | 2025-09-28T17:30:00+00:00 | 德甲 | Union Berlin – Hamburg | 2799450 | Crow* | 1.0 / 0.86 / 0.96 |
| 3151198731 | 2025-10-03T18:30:00+00:00 | 德甲 | TSG Hoffenheim – Cologne | 2799458 | Crow* | 1.5 / 0.93 / 0.89 |
| 409050150 | 2025-10-04T13:30:00+00:00 | 德甲 | Bayer Leverkusen – Union Berlin | 2799453 | Crow* | 2.25 / 0.85 / 0.97 |
| 1516490007 | 2025-10-04T13:30:00+00:00 | 德甲 | Augsburg – Wolfsburg | 2799452 | Crow* | 0.75 / 0.96 / 0.86 |
| 1919748329 | 2025-10-04T13:30:00+00:00 | 德甲 | Werder Bremen – St Pauli | 2799460 | Crow* | 0.0 / 0.98 / 0.84 |
| 3614663162 | 2025-10-04T13:30:00+00:00 | 德甲 | Borussia Dortmund – RB Leipzig | 2799455 | Crow* | 1.5 / 0.85 / 0.97 |
| 964255414 | 2025-10-04T16:30:00+00:00 | 德甲 | Eintracht Frankfurt – Bayern Munich | 2799456 | Crow* | -2.25 / 0.93 / 0.89 |
| 1882787249 | 2025-10-05T13:30:00+00:00 | 德甲 | VfB Stuttgart – Heidenheim | 2799459 | Crow* | 3.0 / 0.95 / 0.87 |
| 1874977868 | 2025-10-05T15:30:00+00:00 | 德甲 | Hamburg – Mainz | 2799457 | Crow* | -0.5 / 1.0 / 0.82 |
| 3869297257 | 2025-10-05T17:30:00+00:00 | 德甲 | Borussia M'gladbach – SC Freiburg | 2799454 | Crow* | 0.5 / 0.87 / 0.95 |
| 719669445 | 2025-10-17T18:30:00+00:00 | 德甲 | Union Berlin – Borussia M'gladbach | 2799468 | 36* | 0.5 / 0.9 / 0.9 |
| 1659834082 | 2025-10-18T13:30:00+00:00 | 德甲 | Heidenheim – Werder Bremen | 2799464 | 36* | 0.0 / 0.82 / 0.98 |
| 2719581081 | 2025-10-18T13:30:00+00:00 | 德甲 | Wolfsburg – VfB Stuttgart | 2799469 | 36* | 0.0 / 0.98 / 0.82 |
| 2850507179 | 2025-10-18T13:30:00+00:00 | 德甲 | Cologne – Augsburg | 2799462 | 36* | 1.5 / 1.0 / 0.8 |
| 3552757233 | 2025-10-18T13:30:00+00:00 | 德甲 | RB Leipzig – Hamburg | 2799466 | 36* | 2.5 / 0.82 / 0.98 |
| 3556614340 | 2025-10-18T13:30:00+00:00 | 德甲 | Mainz – Bayer Leverkusen | 2799465 | 36* | 0.5 / 0.9 / 0.9 |
| 1958106384 | 2025-10-18T16:30:00+00:00 | 德甲 | Bayern Munich – Borussia Dortmund | 2799461 | 36* | 3.5 / 0.95 / 0.85 |
| 3634649071 | 2025-10-19T13:30:00+00:00 | 德甲 | SC Freiburg – Eintracht Frankfurt | 2799463 | 36* | 0.5 / 0.95 / 0.85 |
| 2174933678 | 2025-10-19T15:30:00+00:00 | 德甲 | St Pauli – TSG Hoffenheim | 2799467 | 36* | 1.5 / 0.98 / 0.82 |
| 1004119302 | 2025-10-24T18:30:00+00:00 | 德甲 | Werder Bremen – Union Berlin | 2799478 | 36* | 0.5 / 0.82 / 0.98 |
| 1157545063 | 2025-10-25T13:30:00+00:00 | 德甲 | Eintracht Frankfurt – St Pauli | 2799474 | 36* | 1.5 / 0.95 / 0.85 |
| 1684132427 | 2025-10-25T13:30:00+00:00 | 德甲 | Hamburg – Wolfsburg | 2799475 | 36* | 0.5 / 0.95 / 0.85 |
| 2299392956 | 2025-10-25T13:30:00+00:00 | 德甲 | Augsburg – RB Leipzig | 2799470 | 36* | -0.5 / 0.82 / 0.98 |
| 2822508406 | 2025-10-25T13:30:00+00:00 | 德甲 | Borussia M'gladbach – Bayern Munich | 2799472 | 36* | -3.5 / 0.95 / 0.85 |
| 2936531924 | 2025-10-25T13:30:00+00:00 | 德甲 | TSG Hoffenheim – Heidenheim | 2799476 | 36* | 1.5 / 0.82 / 0.98 |
| 1732349370 | 2025-10-25T16:30:00+00:00 | 德甲 | Borussia Dortmund – Cologne | 2799473 | 36* | 3.0 / 0.95 / 0.85 |
| 2644760398 | 2025-10-26T14:30:00+00:00 | 德甲 | Bayer Leverkusen – SC Freiburg | 2799471 | 36* | 1.5 / 0.85 / 0.95 |
| 1175902590 | 2025-10-26T16:30:00+00:00 | 德甲 | VfB Stuttgart – Mainz | 2799477 | 36* | 1.5 / 0.95 / 0.85 |
| 1230989308 | 2025-10-31T19:30:00+00:00 | 德甲 | Augsburg – Borussia Dortmund | 2799479 | Crow* | -1.5 / 0.99 / 0.83 |
| 335587793 | 2025-11-01T14:30:00+00:00 | 德甲 | RB Leipzig – VfB Stuttgart | 2799484 | Crow* | 1.0 / 0.96 / 0.86 |
| 611118006 | 2025-11-01T14:30:00+00:00 | 德甲 | Union Berlin – SC Freiburg | 2799486 | Crow* | 0.0 / 0.85 / 0.97 |
| 664472728 | 2025-11-01T14:30:00+00:00 | 德甲 | St Pauli – Borussia M'gladbach | 2799485 | Crow* | 1.5 / 0.85 / 0.97 |
| 2427101228 | 2025-11-01T14:30:00+00:00 | 德甲 | Heidenheim – Eintracht Frankfurt | 2799482 | Crow* | -0.5 / 0.92 / 0.9 |
| 2988873649 | 2025-11-01T14:30:00+00:00 | 德甲 | Mainz – Werder Bremen | 2799483 | Crow* | 2.0 / 0.9 / 0.92 |
| 927960849 | 2025-11-01T17:30:00+00:00 | 德甲 | Bayern Munich – Bayer Leverkusen | 2799480 | Crow* | 4.0 / 0.94 / 0.88 |
| 3831641365 | 2025-11-02T14:30:00+00:00 | 德甲 | Cologne – Hamburg | 2799481 | Crow* | 1.0 / 1.02 / 0.8 |
| 4037778573 | 2025-11-02T16:30:00+00:00 | 德甲 | Wolfsburg – TSG Hoffenheim | 2799487 | Crow* | 0.25 / 0.95 / 0.87 |
| 2215769394 | 2025-11-07T19:30:00+00:00 | 德甲 | Werder Bremen – Wolfsburg | 2799496 | Crow* | 0.75 / 0.8 / 1.02 |
| 668316262 | 2025-11-08T14:30:00+00:00 | 德甲 | Union Berlin – Bayern Munich | 2799495 | Crow* | -3.5 / 1.02 / 0.8 |
| 2770711000 | 2025-11-08T14:30:00+00:00 | 德甲 | Hamburg – Borussia Dortmund | 2799492 | Crow* | -1.0 / 0.9 / 0.92 |
| 3066506926 | 2025-11-08T14:30:00+00:00 | 德甲 | TSG Hoffenheim – RB Leipzig | 2799493 | Crow* | 0.5 / 0.97 / 0.85 |
| 3548401525 | 2025-11-08T14:30:00+00:00 | 德甲 | Bayer Leverkusen – Heidenheim | 2799488 | Crow* | 3.0 / 0.99 / 0.83 |
| 1995280200 | 2025-11-08T17:30:00+00:00 | 德甲 | Borussia M'gladbach – Cologne | 2799489 | Crow* | 0.75 / 0.92 / 0.9 |
| 14828138 | 2025-11-09T14:30:00+00:00 | 德甲 | SC Freiburg – St Pauli | 2799491 | Crow* | 1.0 / 0.85 / 0.97 |
| 1840649422 | 2025-11-09T16:30:00+00:00 | 德甲 | VfB Stuttgart – Augsburg | 2799494 | Crow* | 2.5 / 0.82 / 1.0 |
| 1871208272 | 2025-11-09T18:30:00+00:00 | 德甲 | Eintracht Frankfurt – Mainz | 2799490 | Crow* | 1.0 / 0.88 / 0.94 |
| 3092269038 | 2025-11-21T19:30:00+00:00 | 德甲 | Mainz – TSG Hoffenheim | 2799502 | Crow* | 0.75 / 0.97 / 0.85 |
| 1725598221 | 2025-11-22T14:30:00+00:00 | 德甲 | Heidenheim – Borussia M'gladbach | 2799501 | Crow* | 0.0 / 0.88 / 0.94 |
| 2240211795 | 2025-11-22T14:30:00+00:00 | 德甲 | Wolfsburg – Bayer Leverkusen | 2799505 | Crow* | -1.0 / 0.88 / 0.94 |
| 2677548184 | 2025-11-22T14:30:00+00:00 | 德甲 | Borussia Dortmund – VfB Stuttgart | 2799499 | Crow* | 2.0 / 0.94 / 0.88 |
| 2926276332 | 2025-11-22T14:30:00+00:00 | 德甲 | Augsburg – Hamburg | 2799497 | Crow* | 1.0 / 0.96 / 0.86 |
| 3689527155 | 2025-11-22T14:30:00+00:00 | 德甲 | Bayern Munich – SC Freiburg | 2799498 | Crow* | 4.25 / 0.97 / 0.85 |
| 4007373817 | 2025-11-22T17:30:00+00:00 | 德甲 | Cologne – Eintracht Frankfurt | 2799500 | Crow* | 0.0 / 0.91 / 0.91 |
| 2172130686 | 2025-11-23T14:30:00+00:00 | 德甲 | RB Leipzig – Werder Bremen | 2799503 | Crow* | 2.25 / 0.85 / 0.97 |
| 2224528789 | 2025-11-23T16:30:00+00:00 | 德甲 | St Pauli – Union Berlin | 2799504 | Crow* | 1.5 / 0.96 / 0.86 |
| 1060371563 | 2025-11-28T19:30:00+00:00 | 德甲 | Borussia M'gladbach – RB Leipzig | 2799508 | Crow* | -0.5 / 0.95 / 0.87 |
| 60886930 | 2025-11-29T14:30:00+00:00 | 德甲 | Union Berlin – Heidenheim | 2799513 | Crow* | 1.75 / 0.83 / 0.99 |
| 474676594 | 2025-11-29T14:30:00+00:00 | 德甲 | Werder Bremen – Cologne | 2799514 | Crow* | 0.75 / 0.91 / 0.91 |
| 1208086822 | 2025-11-29T14:30:00+00:00 | 德甲 | Bayern Munich – St Pauli | 2799507 | Crow* | 4.5 / 0.93 / 0.89 |
| 2299029854 | 2025-11-29T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Augsburg | 2799512 | Crow* | 1.75 / 0.92 / 0.9 |
| 2224006348 | 2025-11-29T17:30:00+00:00 | 德甲 | Bayer Leverkusen – Borussia Dortmund | 2799506 | Crow* | 0.75 / 0.97 / 0.85 |
| 258332921 | 2025-11-30T14:30:00+00:00 | 德甲 | Hamburg – VfB Stuttgart | 2799511 | Crow* | -0.75 / 0.93 / 0.89 |
| 527965486 | 2025-11-30T16:30:00+00:00 | 德甲 | Eintracht Frankfurt – Wolfsburg | 2799509 | Crow* | 2.0 / 0.9 / 0.92 |
| 61865148 | 2025-11-30T18:30:00+00:00 | 德甲 | SC Freiburg – Mainz | 2799510 | Crow* | 1.0 / 0.91 / 0.91 |
| 2185028150 | 2025-12-05T19:30:00+00:00 | 德甲 | Mainz – Borussia M'gladbach | 2799520 | Crow* | 1.25 / 0.97 / 0.85 |
| 620295560 | 2025-12-06T14:30:00+00:00 | 德甲 | Augsburg – Bayer Leverkusen | 2799515 | Crow* | -0.75 / 0.88 / 0.94 |
| 1945705676 | 2025-12-06T14:30:00+00:00 | 德甲 | VfB Stuttgart – Bayern Munich | 2799522 | Crow* | -1.5 / 0.9 / 0.92 |
| 2612998173 | 2025-12-06T14:30:00+00:00 | 德甲 | Cologne – St Pauli | 2799517 | Crow* | 1.0 / 1.05 / 0.77 |
| 2975087809 | 2025-12-06T14:30:00+00:00 | 德甲 | Wolfsburg – Union Berlin | 2799523 | Crow* | 0.5 / 0.88 / 0.94 |
| 3968991577 | 2025-12-06T14:30:00+00:00 | 德甲 | Heidenheim – SC Freiburg | 2799519 | Crow* | -0.5 / 0.97 / 0.85 |
| 3433051962 | 2025-12-06T17:30:00+00:00 | 德甲 | RB Leipzig – Eintracht Frankfurt | 2799521 | Crow* | 1.5 / 0.95 / 0.87 |
| 2333193770 | 2025-12-07T14:30:00+00:00 | 德甲 | Hamburg – Werder Bremen | 2799518 | Crow* | 0.75 / 0.92 / 0.9 |
| 2651736883 | 2025-12-07T16:30:00+00:00 | 德甲 | Borussia Dortmund – TSG Hoffenheim | 2799516 | Crow* | 2.0 / 0.85 / 0.97 |
| 1747724836 | 2025-12-12T19:30:00+00:00 | 德甲 | Union Berlin – RB Leipzig | 2799531 | 36* | -0.5 / 0.85 / 0.95 |
| 485983117 | 2025-12-13T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Hamburg | 2799529 | 36* | 1.5 / 0.82 / 0.98 |
| 3258736887 | 2025-12-13T14:30:00+00:00 | 德甲 | St Pauli – Heidenheim | 2799530 | 36* | 2.0 / 1.0 / 0.8 |
| 3712605587 | 2025-12-13T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – Augsburg | 2799527 | 36* | 1.5 / 0.82 / 0.98 |
| 4101117250 | 2025-12-13T14:30:00+00:00 | 德甲 | Borussia M'gladbach – Wolfsburg | 2799526 | 36* | 1.5 / 0.85 / 0.95 |
| 2477112952 | 2025-12-13T17:30:00+00:00 | 德甲 | Bayer Leverkusen – Cologne | 2799524 | 36* | 2.5 / 0.85 / 0.95 |
| 6851350 | 2025-12-14T14:30:00+00:00 | 德甲 | SC Freiburg – Borussia Dortmund | 2799528 | 36* | -0.5 / 0.95 / 0.85 |
| 506259288 | 2025-12-14T16:30:00+00:00 | 德甲 | Bayern Munich – Mainz | 2799525 | 36* | 4.5 / 0.85 / 0.95 |
| 3779367829 | 2025-12-14T18:30:00+00:00 | 德甲 | Werder Bremen – VfB Stuttgart | 2799532 | 36* | -0.5 / 0.82 / 0.98 |
| 1610899922 | 2025-12-19T19:30:00+00:00 | 德甲 | Borussia Dortmund – Borussia M'gladbach | 2799534 | Crow* | 2.75 / 0.86 / 0.96 |
| 163284204 | 2025-12-20T14:30:00+00:00 | 德甲 | Wolfsburg – SC Freiburg | 2799541 | Crow* | 0.0 / 0.94 / 0.88 |
| 1371405398 | 2025-12-20T14:30:00+00:00 | 德甲 | Cologne – Union Berlin | 2799535 | Crow* | 0.75 / 0.96 / 0.86 |
| 2731494279 | 2025-12-20T14:30:00+00:00 | 德甲 | VfB Stuttgart – TSG Hoffenheim | 2799540 | Crow* | 1.5 / 0.92 / 0.9 |
| 3515840285 | 2025-12-20T14:30:00+00:00 | 德甲 | Augsburg – Werder Bremen | 2799533 | Crow* | 1.0 / 0.8 / 1.02 |
| 3681575510 | 2025-12-20T14:30:00+00:00 | 德甲 | Hamburg – Eintracht Frankfurt | 2799536 | Crow* | 0.0 / 0.84 / 0.98 |
| 1101927596 | 2025-12-20T17:30:00+00:00 | 德甲 | RB Leipzig – Bayer Leverkusen | 2799539 | Crow* | 1.0 / 1.0 / 0.82 |
| 1279042793 | 2025-12-21T14:30:00+00:00 | 德甲 | Mainz – St Pauli | 2799538 | Crow* | 1.5 / 0.85 / 0.97 |
| 351792700 | 2025-12-21T16:30:00+00:00 | 德甲 | Heidenheim – Bayern Munich | 2799537 | Crow* | -3.75 / 0.88 / 0.94 |
| 2420096002 | 2026-01-09T19:30:00+00:00 | 德甲 | Eintracht Frankfurt – Borussia Dortmund | 2799545 | Crow* | -0.5 / 1.02 / 0.8 |
| 158960924 | 2026-01-10T14:30:00+00:00 | 德甲 | Heidenheim – Cologne | 2799547 | Crow* | 0.75 / 0.94 / 0.88 |
| 1840486711 | 2026-01-10T14:30:00+00:00 | 德甲 | SC Freiburg – Hamburg | 2799546 | Crow* | 2.0 / 0.97 / 0.85 |
| 2574251322 | 2026-01-10T14:30:00+00:00 | 德甲 | Union Berlin – Mainz | 2799549 | Crow* | 1.0 / 0.85 / 0.97 |
| 1260889367 | 2026-01-10T17:30:00+00:00 | 德甲 | Bayer Leverkusen – VfB Stuttgart | 2799542 | Crow* | 0.75 / 0.82 / 1.0 |
| 2805559847 | 2026-01-11T14:30:00+00:00 | 德甲 | Borussia M'gladbach – Augsburg | 2799544 | Crow* | 1.0 / 0.8 / 1.02 |
| 2941684479 | 2026-01-11T16:30:00+00:00 | 德甲 | Bayern Munich – Wolfsburg | 2799543 | Crow* | 5.5 / 0.8 / 1.02 |
| 1037905428 | 2026-01-13T17:30:00+00:00 | 德甲 | VfB Stuttgart – Eintracht Frankfurt | 2799558 | Crow* | 1.75 / 0.85 / 0.97 |
| 748053320 | 2026-01-13T19:30:00+00:00 | 德甲 | Borussia Dortmund – Werder Bremen | 2799552 | Crow* | 3.25 / 0.93 / 0.89 |
| 1725547509 | 2026-01-13T19:30:00+00:00 | 德甲 | Mainz – Heidenheim | 2799556 | Crow* | 2.0 / 0.91 / 0.91 |
| 3201254659 | 2026-01-14T17:30:00+00:00 | 德甲 | Wolfsburg – St Pauli | 2799559 | Crow* | 0.25 / 0.93 / 0.89 |
| 1221498527 | 2026-01-14T19:30:00+00:00 | 德甲 | TSG Hoffenheim – Borussia M'gladbach | 2799555 | Crow* | 1.75 / 0.88 / 0.94 |
| 2373497396 | 2026-01-14T19:30:00+00:00 | 德甲 | Cologne – Bayern Munich | 2799553 | Crow* | -3.5 / 0.91 / 0.91 |
| 2841023355 | 2026-01-14T19:30:00+00:00 | 德甲 | RB Leipzig – SC Freiburg | 2799557 | Crow* | 1.0 / 0.92 / 0.9 |
| 2938618818 | 2026-01-15T19:30:00+00:00 | 德甲 | Augsburg – Union Berlin | 2799551 | Crow* | 0.5 / 0.97 / 0.85 |
| 3613978375 | 2026-01-16T19:30:00+00:00 | 德甲 | Werder Bremen – Eintracht Frankfurt | 2799567 | Crow* | -0.25 / 0.96 / 0.86 |
| 1068200433 | 2026-01-17T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Bayer Leverkusen | 2799564 | Crow* | 0.5 / 0.83 / 0.99 |
| 1810777095 | 2026-01-17T14:30:00+00:00 | 德甲 | Borussia Dortmund – St Pauli | 2799561 | Crow* | 3.0 / 0.76 / 1.06 |
| 2298861323 | 2026-01-17T14:30:00+00:00 | 德甲 | Hamburg – Borussia M'gladbach | 2799563 | Crow* | 0.5 / 0.95 / 0.87 |
| 3298854093 | 2026-01-17T14:30:00+00:00 | 德甲 | Cologne – Mainz | 2799562 | Crow* | 0.25 / 1.02 / 0.8 |
| 3351574728 | 2026-01-17T14:30:00+00:00 | 德甲 | Wolfsburg – Heidenheim | 2799568 | Crow* | 1.0 / 0.94 / 0.88 |
| 2770715918 | 2026-01-17T17:30:00+00:00 | 德甲 | RB Leipzig – Bayern Munich | 2799565 | Crow* | -2.0 / 0.86 / 0.96 |
| 1801975649 | 2026-01-18T14:30:00+00:00 | 德甲 | VfB Stuttgart – Union Berlin | 2799566 | Crow* | 2.25 / 0.85 / 0.97 |
| 2320049322 | 2026-01-18T16:30:00+00:00 | 德甲 | Augsburg – SC Freiburg | 2799560 | Crow* | 0.0 / 0.78 / 1.04 |
| 2552687649 | 2026-01-23T19:30:00+00:00 | 德甲 | St Pauli – Hamburg | 2799576 | Crow* | 0.75 / 0.97 / 0.85 |
| 99883945 | 2026-01-24T14:30:00+00:00 | 德甲 | Heidenheim – RB Leipzig | 2799574 | Crow* | -1.25 / 0.92 / 0.9 |
| 413552889 | 2026-01-24T14:30:00+00:00 | 德甲 | Mainz – Wolfsburg | 2799575 | Crow* | 1.5 / 0.77 / 1.05 |
| 1556445213 | 2026-01-24T14:30:00+00:00 | 德甲 | Bayern Munich – Augsburg | 2799570 | Crow* | 5.25 / 0.92 / 0.9 |
| 1642950652 | 2026-01-24T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – TSG Hoffenheim | 2799572 | Crow* | 0.5 / 1.06 / 0.76 |
| 3558010952 | 2026-01-24T14:30:00+00:00 | 德甲 | Bayer Leverkusen – Werder Bremen | 2799569 | Crow* | 2.5 / 0.73 / 1.09 |
| 1948622617 | 2026-01-24T17:30:00+00:00 | 德甲 | Union Berlin – Borussia Dortmund | 2799577 | Crow* | -0.25 / 0.96 / 0.86 |
| 235583397 | 2026-01-25T14:30:00+00:00 | 德甲 | Borussia M'gladbach – VfB Stuttgart | 2799571 | Crow* | -0.5 / 0.97 / 0.85 |
| 4020957597 | 2026-01-25T16:30:00+00:00 | 德甲 | SC Freiburg – Cologne | 2799573 | Crow* | 1.75 / 1.0 / 0.82 |
| 2443515703 | 2026-01-27T19:30:00+00:00 | 德甲 | St Pauli – RB Leipzig | 2799548 | Crow* | -0.75 / 0.98 / 0.84 |
| 3890946884 | 2026-01-27T19:30:00+00:00 | 德甲 | Werder Bremen – TSG Hoffenheim | 2799550 | Crow* | -0.75 / 0.85 / 0.97 |
| 2667049714 | 2026-01-30T19:30:00+00:00 | 德甲 | Cologne – Wolfsburg | 2799581 | Crow* | 1.75 / 0.94 / 0.88 |
| 603668512 | 2026-01-31T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – Bayer Leverkusen | 2799580 | Crow* | -0.5 / 0.89 / 0.93 |
| 689452511 | 2026-01-31T14:30:00+00:00 | 德甲 | Werder Bremen – Borussia M'gladbach | 2799586 | Crow* | 0.75 / 1.0 / 0.82 |
| 1842821473 | 2026-01-31T14:30:00+00:00 | 德甲 | Augsburg – St Pauli | 2799578 | Crow* | 1.0 / 0.91 / 0.91 |
| 2127987063 | 2026-01-31T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Union Berlin | 2799583 | Crow* | 1.5 / 0.93 / 0.89 |
| 2798064110 | 2026-01-31T14:30:00+00:00 | 德甲 | RB Leipzig – Mainz | 2799584 | Crow* | 1.5 / 0.85 / 0.97 |
| 1010001156 | 2026-01-31T17:30:00+00:00 | 德甲 | Hamburg – Bayern Munich | 2799582 | Crow* | -2.75 / 0.93 / 0.89 |
| 1179054083 | 2026-02-01T14:30:00+00:00 | 德甲 | VfB Stuttgart – SC Freiburg | 2799585 | Crow* | 2.0 / 0.9 / 0.92 |
| 1782197529 | 2026-02-01T16:30:00+00:00 | 德甲 | Borussia Dortmund – Heidenheim | 2799579 | Crow* | 3.75 / 0.89 / 0.93 |
| 908158125 | 2026-02-06T19:30:00+00:00 | 德甲 | Union Berlin – Eintracht Frankfurt | 2799594 | Crow* | 1.0 / 0.76 / 1.06 |
| 1585082131 | 2026-02-07T14:30:00+00:00 | 德甲 | Wolfsburg – Borussia Dortmund | 2799595 | Crow* | -1.5 / 0.97 / 0.85 |
| 1759384626 | 2026-02-07T14:30:00+00:00 | 德甲 | St Pauli – VfB Stuttgart | 2799593 | Crow* | -1.0 / 0.84 / 0.98 |
| 2594737989 | 2026-02-07T14:30:00+00:00 | 德甲 | Heidenheim – Hamburg | 2799591 | Crow* | 0.5 / 1.02 / 0.8 |
| 2906322097 | 2026-02-07T14:30:00+00:00 | 德甲 | SC Freiburg – Werder Bremen | 2799590 | Crow* | 1.5 / 0.97 / 0.85 |
| 3585249353 | 2026-02-07T14:30:00+00:00 | 德甲 | Mainz – Augsburg | 2799592 | Crow* | 1.75 / 0.85 / 0.97 |
| 3975722539 | 2026-02-07T17:30:00+00:00 | 德甲 | Borussia M'gladbach – Bayer Leverkusen | 2799588 | Crow* | -1.0 / 0.98 / 0.84 |
| 859571324 | 2026-02-08T14:30:00+00:00 | 德甲 | Cologne – RB Leipzig | 2799589 | Crow* | -0.75 / 0.85 / 0.97 |
| 1632174397 | 2026-02-08T16:30:00+00:00 | 德甲 | Bayern Munich – TSG Hoffenheim | 2799587 | Crow* | 4.0 / 0.86 / 0.96 |
| 2178008927 | 2026-02-13T19:30:00+00:00 | 德甲 | Borussia Dortmund – Mainz | 2799598 | Crow* | 2.25 / 0.86 / 0.96 |
| 159903693 | 2026-02-14T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – Borussia M'gladbach | 2799599 | Crow* | 1.5 / 0.97 / 0.85 |
| 1103775712 | 2026-02-14T14:30:00+00:00 | 德甲 | Bayer Leverkusen – St Pauli | 2799597 | Crow* | 2.0 / 0.85 / 0.97 |
| 1274186549 | 2026-02-14T14:30:00+00:00 | 德甲 | Werder Bremen – Bayern Munich | 2799604 | Crow* | -3.5 / 0.85 / 0.97 |
| 2818759735 | 2026-02-14T14:30:00+00:00 | 德甲 | Hamburg – Union Berlin | 2799600 | Crow* | 0.0 / 0.91 / 0.91 |
| 3335464650 | 2026-02-14T14:30:00+00:00 | 德甲 | TSG Hoffenheim – SC Freiburg | 2799601 | Crow* | 1.25 / 0.82 / 1.0 |
| 4248899673 | 2026-02-14T17:30:00+00:00 | 德甲 | VfB Stuttgart – Cologne | 2799603 | Crow* | 2.75 / 0.96 / 0.86 |
| 1459814863 | 2026-02-15T14:30:00+00:00 | 德甲 | Augsburg – Heidenheim | 2799596 | Crow* | 1.25 / 0.87 / 0.95 |
| 3097805594 | 2026-02-15T16:30:00+00:00 | 德甲 | RB Leipzig – Wolfsburg | 2799602 | Crow* | 3.0 / 0.89 / 0.93 |
| 1694124030 | 2026-02-20T19:30:00+00:00 | 德甲 | Mainz – Hamburg | 2799609 | Crow* | 1.25 / 0.86 / 0.96 |
| 918690476 | 2026-02-21T14:30:00+00:00 | 德甲 | Cologne – TSG Hoffenheim | 2799606 | Crow* | -0.75 / 0.88 / 0.94 |
| 2044520494 | 2026-02-21T14:30:00+00:00 | 德甲 | Union Berlin – Bayer Leverkusen | 2799612 | Crow* | 0.0 / 0.95 / 0.87 |
| 3699741017 | 2026-02-21T14:30:00+00:00 | 德甲 | Wolfsburg – Augsburg | 2799613 | Crow* | 0.75 / 0.96 / 0.86 |
| 4086907367 | 2026-02-21T14:30:00+00:00 | 德甲 | Bayern Munich – Eintracht Frankfurt | 2799605 | Crow* | 4.75 / 0.9 / 0.92 |
| 1941173718 | 2026-02-21T17:30:00+00:00 | 德甲 | RB Leipzig – Borussia Dortmund | 2799610 | Crow* | 0.75 / 0.85 / 0.97 |
| 1929139931 | 2026-02-22T14:30:00+00:00 | 德甲 | SC Freiburg – Borussia M'gladbach | 2799607 | Crow* | 1.25 / 1.03 / 0.79 |
| 4037342333 | 2026-02-22T16:30:00+00:00 | 德甲 | St Pauli – Werder Bremen | 2799611 | Crow* | 0.75 / 0.85 / 0.97 |
| 2428344280 | 2026-02-22T18:30:00+00:00 | 德甲 | Heidenheim – VfB Stuttgart | 2799608 | Crow* | -1.5 / 0.9 / 0.92 |
| 3457989813 | 2026-02-27T19:30:00+00:00 | 德甲 | Augsburg – Cologne | 2799614 | Crow* | 1.0 / 0.95 / 0.87 |
| 166680624 | 2026-02-28T14:30:00+00:00 | 德甲 | Borussia M'gladbach – Union Berlin | 2799616 | Crow* | 0.25 / 0.92 / 0.9 |
| 1033713160 | 2026-02-28T14:30:00+00:00 | 德甲 | Werder Bremen – Heidenheim | 2799622 | Crow* | 1.75 / 0.87 / 0.95 |
| 1595614952 | 2026-02-28T14:30:00+00:00 | 德甲 | Bayer Leverkusen – Mainz | 2799615 | Crow* | 2.0 / 0.97 / 0.85 |
| 2603757992 | 2026-02-28T14:30:00+00:00 | 德甲 | TSG Hoffenheim – St Pauli | 2799620 | Crow* | 2.5 / 0.97 / 0.85 |
| 874112432 | 2026-02-28T17:30:00+00:00 | 德甲 | Borussia Dortmund – Bayern Munich | 2799617 | Crow* | -1.5 / 0.92 / 0.9 |
| 4163665483 | 2026-03-01T14:30:00+00:00 | 德甲 | VfB Stuttgart – Wolfsburg | 2799621 | Crow* | 3.5 / 0.8 / 1.02 |
| 3099531130 | 2026-03-01T16:30:00+00:00 | 德甲 | Eintracht Frankfurt – SC Freiburg | 2799618 | Crow* | 0.5 / 0.94 / 0.88 |
| 2227396020 | 2026-03-01T18:30:00+00:00 | 德甲 | Hamburg – RB Leipzig | 2799619 | Crow* | -0.75 / 0.89 / 0.93 |
| 2263694838 | 2026-03-04T19:30:00+00:00 | 德甲 | Hamburg – Bayer Leverkusen | 2799554 | Crow* | -0.75 / 0.97 / 0.85 |
| 694638655 | 2026-03-06T19:30:00+00:00 | 德甲 | Bayern Munich – Borussia M'gladbach | 2799623 | Crow* | 4.75 / 0.82 / 1.0 |
| 34630172 | 2026-03-07T14:30:00+00:00 | 德甲 | RB Leipzig – Augsburg | 2799628 | Crow* | 2.5 / 0.8 / 1.02 |
| 208483833 | 2026-03-07T14:30:00+00:00 | 德甲 | Heidenheim – TSG Hoffenheim | 2799626 | Crow* | -1.25 / 1.04 / 0.78 |
| 730160993 | 2026-03-07T14:30:00+00:00 | 德甲 | Mainz – VfB Stuttgart | 2799627 | Crow* | -0.25 / 0.93 / 0.89 |
| 1504278307 | 2026-03-07T14:30:00+00:00 | 德甲 | Wolfsburg – Hamburg | 2799631 | Crow* | 0.0 / 0.96 / 0.86 |
| 2373854334 | 2026-03-07T14:30:00+00:00 | 德甲 | SC Freiburg – Bayer Leverkusen | 2799625 | Crow* | -0.75 / 0.85 / 0.97 |
| 3815556651 | 2026-03-07T17:30:00+00:00 | 德甲 | Cologne – Borussia Dortmund | 2799624 | Crow* | -1.5 / 0.97 / 0.85 |
| 1811414824 | 2026-03-08T14:30:00+00:00 | 德甲 | St Pauli – Eintracht Frankfurt | 2799629 | Crow* | 0.5 / 0.83 / 0.99 |
| 3871482210 | 2026-03-08T16:30:00+00:00 | 德甲 | Union Berlin – Werder Bremen | 2799630 | Crow* | 1.0 / 1.0 / 0.82 |
| 4186671151 | 2026-03-13T19:30:00+00:00 | 德甲 | Borussia M'gladbach – St Pauli | 2799633 | Crow* | 1.0 / 0.78 / 1.04 |
| 223947363 | 2026-03-14T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Wolfsburg | 2799638 | Crow* | 3.5 / 0.85 / 0.97 |
| 552992421 | 2026-03-14T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – Heidenheim | 2799635 | Crow* | 2.0 / 0.88 / 0.94 |
| 2471908445 | 2026-03-14T14:30:00+00:00 | 德甲 | Bayer Leverkusen – Bayern Munich | 2799632 | Crow* | -1.75 / 1.08 / 0.74 |
| 2696280743 | 2026-03-14T14:30:00+00:00 | 德甲 | Borussia Dortmund – Augsburg | 2799634 | Crow* | 2.75 / 0.88 / 0.94 |
| 3074450996 | 2026-03-14T17:30:00+00:00 | 德甲 | Hamburg – Cologne | 2799637 | Crow* | 1.0 / 0.95 / 0.87 |
| 2098595391 | 2026-03-15T14:30:00+00:00 | 德甲 | Werder Bremen – Mainz | 2799640 | Crow* | 0.5 / 0.94 / 0.88 |
| 727659168 | 2026-03-15T16:30:00+00:00 | 德甲 | SC Freiburg – Union Berlin | 2799636 | Crow* | 0.75 / 0.87 / 0.95 |
| 3244290952 | 2026-03-15T18:30:00+00:00 | 德甲 | VfB Stuttgart – RB Leipzig | 2799639 | Crow* | 1.0 / 0.91 / 0.91 |
| 3617884499 | 2026-03-20T19:30:00+00:00 | 德甲 | RB Leipzig – TSG Hoffenheim | 2799647 | Crow* | 1.25 / 0.92 / 0.9 |
| 823152415 | 2026-03-21T14:30:00+00:00 | 德甲 | Bayern Munich – Union Berlin | 2799642 | Crow* | 4.75 / 0.85 / 0.97 |
| 856756413 | 2026-03-21T14:30:00+00:00 | 德甲 | Heidenheim – Bayer Leverkusen | 2799645 | Crow* | -1.75 / 0.93 / 0.89 |
| 971527157 | 2026-03-21T14:30:00+00:00 | 德甲 | Cologne – Borussia M'gladbach | 2799644 | Crow* | 1.0 / 0.94 / 0.88 |
| 1964482890 | 2026-03-21T14:30:00+00:00 | 德甲 | Wolfsburg – Werder Bremen | 2799649 | Crow* | 0.0 / 0.93 / 0.89 |
| 2891344414 | 2026-03-21T17:30:00+00:00 | 德甲 | Borussia Dortmund – Hamburg | 2799643 | Crow* | 3.5 / 0.9 / 0.92 |
| 3045874719 | 2026-03-22T14:30:00+00:00 | 德甲 | Mainz – Eintracht Frankfurt | 2799646 | Crow* | 1.25 / 0.87 / 0.95 |
| 1216796862 | 2026-03-22T16:30:00+00:00 | 德甲 | St Pauli – SC Freiburg | 2799648 | Crow* | 0.5 / 0.87 / 0.95 |
| 3183890951 | 2026-03-22T18:30:00+00:00 | 德甲 | Augsburg – VfB Stuttgart | 2799641 | Crow* | -0.75 / 0.88 / 0.94 |
| 39384583 | 2026-04-04T13:30:00+00:00 | 德甲 | Hamburg – Augsburg | 2799654 | Crow* | 1.0 / 0.97 / 0.85 |
| 196518724 | 2026-04-04T13:30:00+00:00 | 德甲 | SC Freiburg – Bayern Munich | 2799653 | Crow* | -2.75 / 0.77 / 1.05 |
| 259790418 | 2026-04-04T13:30:00+00:00 | 德甲 | TSG Hoffenheim – Mainz | 2799655 | Crow* | 1.25 / 0.95 / 0.87 |
| 1852348319 | 2026-04-04T13:30:00+00:00 | 德甲 | Borussia M'gladbach – Heidenheim | 2799651 | Crow* | 1.75 / 0.95 / 0.87 |
| 1888203057 | 2026-04-04T13:30:00+00:00 | 德甲 | Bayer Leverkusen – Wolfsburg | 2799650 | Crow* | 3.25 / 0.92 / 0.9 |
| 2048633655 | 2026-04-04T13:30:00+00:00 | 德甲 | Werder Bremen – RB Leipzig | 2799658 | Crow* | -0.5 / 0.92 / 0.9 |
| 2788558784 | 2026-04-04T16:30:00+00:00 | 德甲 | VfB Stuttgart – Borussia Dortmund | 2799656 | Crow* | 0.5 / 0.94 / 0.88 |
| 3487830597 | 2026-04-05T13:30:00+00:00 | 德甲 | Union Berlin – St Pauli | 2799657 | Crow* | 0.75 / 0.97 / 0.85 |
| 817833009 | 2026-04-05T15:30:00+00:00 | 德甲 | Eintracht Frankfurt – Cologne | 2799652 | Crow* | 1.0 / 0.87 / 0.95 |
| 3001504196 | 2026-04-10T18:30:00+00:00 | 德甲 | Augsburg – TSG Hoffenheim | 2799659 | Crow* | -0.75 / 0.95 / 0.87 |
| 135882553 | 2026-04-11T13:30:00+00:00 | 德甲 | Borussia Dortmund – Bayer Leverkusen | 2799660 | Crow* | 1.0 / 0.89 / 0.93 |
| 2291174630 | 2026-04-11T13:30:00+00:00 | 德甲 | Heidenheim – Union Berlin | 2799662 | Crow* | 0.0 / 0.98 / 0.84 |
| 3157259056 | 2026-04-11T13:30:00+00:00 | 德甲 | RB Leipzig – Borussia M'gladbach | 2799664 | Crow* | 2.5 / 0.88 / 0.94 |
| 3205543451 | 2026-04-11T13:30:00+00:00 | 德甲 | Wolfsburg – Eintracht Frankfurt | 2799667 | Crow* | 0.0 / 0.96 / 0.86 |
| 3059107523 | 2026-04-11T16:30:00+00:00 | 德甲 | St Pauli – Bayern Munich | 2799665 | Crow* | -3.0 / 0.88 / 0.94 |
| 4171997702 | 2026-04-12T13:30:00+00:00 | 德甲 | Cologne – Werder Bremen | 2799661 | Crow* | 0.75 / 0.91 / 0.91 |
| 3265930999 | 2026-04-12T15:30:00+00:00 | 德甲 | VfB Stuttgart – Hamburg | 2799666 | Crow* | 3.5 / 0.86 / 0.96 |
| 2348072829 | 2026-04-12T17:30:00+00:00 | 德甲 | Mainz – SC Freiburg | 2799663 | Crow* | 1.5 / 1.02 / 0.8 |
| 1251003502 | 2025-08-23T16:30:00+00:00 | 意甲 | Genoa – Lecce | 2784485 | 36* | 1.0 / 0.85 / 0.95 |
| 1379858365 | 2025-08-23T16:30:00+00:00 | 意甲 | Sassuolo – Napoli | 2784490 | 36* | -2.0 / 0.95 / 0.85 |
| 1463097929 | 2025-08-23T18:45:00+00:00 | 意甲 | AC Milan – Cremonese | 2784488 | 36* | 2.5 / 0.8 / 1.0 |
| 1907767877 | 2025-08-23T18:45:00+00:00 | 意甲 | Roma – Bologna | 2784489 | 36* | 0.5 / 1.0 / 0.8 |
| 661465690 | 2025-08-24T16:30:00+00:00 | 意甲 | Como – Lazio | 2784484 | 36* | 0.5 / 0.95 / 0.85 |
| 4287514159 | 2025-08-24T16:30:00+00:00 | 意甲 | Cagliari – Fiorentina | 2784483 | 36* | 0.0 / 0.98 / 0.82 |
| 191304574 | 2025-08-24T18:45:00+00:00 | 意甲 | Juventus – Parma | 2784487 | 36* | 2.5 / 0.95 / 0.85 |
| 3378392572 | 2025-08-24T18:45:00+00:00 | 意甲 | Atalanta – Pisa | 2784482 | Crow* | 3.25 / 0.89 / 0.93 |
| 2777709359 | 2025-08-25T16:30:00+00:00 | 意甲 | Udinese – Verona | 2784491 | 36* | 1.0 / 0.8 / 1.0 |
| 149145740 | 2025-08-25T18:45:00+00:00 | 意甲 | Inter Milan – Torino | 2784486 | 36* | 3.0 / 0.82 / 0.98 |
| 3175656030 | 2025-08-29T16:30:00+00:00 | 意甲 | Cremonese – Sassuolo | 2784493 | 36* | 1.0 / 0.85 / 0.95 |
| 1096303668 | 2025-08-29T18:45:00+00:00 | 意甲 | Lecce – AC Milan | 2784497 | 36* | -1.5 / 0.98 / 0.82 |
| 3562675391 | 2025-08-30T16:30:00+00:00 | 意甲 | Bologna – Como | 2784492 | 36* | 1.0 / 0.9 / 0.9 |
| 3685810755 | 2025-08-30T16:30:00+00:00 | 意甲 | Parma – Atalanta | 2784499 | 36* | -1.5 / 1.0 / 0.8 |
| 2146998662 | 2025-08-30T18:45:00+00:00 | 意甲 | Pisa – Roma | 2784500 | 36* | -1.0 / 0.85 / 0.95 |
| 4127693755 | 2025-08-30T18:45:00+00:00 | 意甲 | Napoli – Cagliari | 2784498 | 36* | 3.5 / 0.85 / 0.95 |
| 2179106506 | 2025-08-31T16:30:00+00:00 | 意甲 | Torino – Fiorentina | 2784501 | 36* | -0.5 / 0.82 / 0.98 |
| 3282664780 | 2025-08-31T16:30:00+00:00 | 意甲 | Genoa – Juventus | 2784494 | 36* | -1.0 / 0.85 / 0.95 |
| 1182305591 | 2025-08-31T18:45:00+00:00 | 意甲 | Inter Milan – Udinese | 2784495 | 36* | 3.5 / 1.0 / 0.8 |
| 3382194392 | 2025-08-31T18:45:00+00:00 | 意甲 | Lazio – Verona | 2784496 | 36* | 3.5 / 0.98 / 0.82 |
| 1882479930 | 2025-09-13T13:00:00+00:00 | 意甲 | Cagliari – Parma | 2784503 | 36* | 1.0 / 0.85 / 0.95 |
| 2560451130 | 2025-09-13T16:00:00+00:00 | 意甲 | Juventus – Inter Milan | 2784506 | 36* | 0.0 / 0.8 / 1.0 |
| 1785094986 | 2025-09-13T18:45:00+00:00 | 意甲 | Fiorentina – Napoli | 2784505 | 36* | -0.5 / 0.85 / 0.95 |
| 2363762372 | 2025-09-14T10:30:00+00:00 | 意甲 | Roma – Torino | 2784509 | 36* | 3.0 / 1.0 / 0.8 |
| 1734826197 | 2025-09-14T13:00:00+00:00 | 意甲 | Atalanta – Lecce | 2784502 | 36* | 3.5 / 0.85 / 0.95 |
| 2140685494 | 2025-09-14T13:00:00+00:00 | 意甲 | Pisa – Udinese | 2784508 | 36* | 0.5 / 0.85 / 0.95 |
| 2012853962 | 2025-09-14T16:00:00+00:00 | 意甲 | Sassuolo – Lazio | 2784510 | 36* | -1.0 / 0.85 / 0.95 |
| 2996746998 | 2025-09-14T18:45:00+00:00 | 意甲 | AC Milan – Bologna | 2784507 | 36* | 1.0 / 0.95 / 0.85 |
| 2596023906 | 2025-09-15T16:30:00+00:00 | 意甲 | Verona – Cremonese | 2784511 | 36* | 0.0 / 0.8 / 1.0 |
| 1535408301 | 2025-09-15T18:45:00+00:00 | 意甲 | Como – Genoa | 2784504 | 36* | 2.5 / 1.0 / 0.8 |
| 25954582 | 2025-09-19T18:45:00+00:00 | 意甲 | Lecce – Cagliari | 2784517 | Crow* | 0.75 / 0.91 / 0.91 |
| 406938486 | 2025-09-20T13:00:00+00:00 | 意甲 | Bologna – Genoa | 2784512 | Crow* | 2.5 / 0.85 / 0.97 |
| 4136397002 | 2025-09-20T16:00:00+00:00 | 意甲 | Verona – Juventus | 2784521 | Crow* | -1.5 / 0.84 / 0.98 |
| 3594990474 | 2025-09-20T18:45:00+00:00 | 意甲 | Udinese – AC Milan | 2784520 | Crow* | -1.0 / 0.94 / 0.88 |
| 2080905220 | 2025-09-21T10:30:00+00:00 | 意甲 | Lazio – Roma | 2784516 | Crow* | 0.5 / 0.92 / 0.9 |
| 640334513 | 2025-09-21T13:00:00+00:00 | 意甲 | Cremonese – Parma | 2784513 | Crow* | 0.5 / 0.92 / 0.9 |
| 3361904855 | 2025-09-21T13:00:00+00:00 | 意甲 | Torino – Atalanta | 2784519 | Crow* | -0.75 / 0.86 / 0.96 |
| 2600799508 | 2025-09-21T16:00:00+00:00 | 意甲 | Fiorentina – Como | 2784514 | Crow* | 0.0 / 0.91 / 0.91 |
| 3551301272 | 2025-09-21T18:45:00+00:00 | 意甲 | Inter Milan – Sassuolo | 2784515 | Crow* | 3.75 / 0.87 / 0.95 |
| 2829431907 | 2025-09-22T18:45:00+00:00 | 意甲 | Napoli – Pisa | 2784518 | Crow* | 4.0 / 0.85 / 0.97 |
| 1582047125 | 2025-09-27T13:00:00+00:00 | 意甲 | Como – Cremonese | 2784523 | Crow* | 2.5 / 0.9 / 0.92 |
| 241122949 | 2025-09-27T16:00:00+00:00 | 意甲 | Juventus – Atalanta | 2784525 | Crow* | 0.75 / 0.85 / 0.97 |
| 1802849107 | 2025-09-27T18:45:00+00:00 | 意甲 | Cagliari – Inter Milan | 2784522 | Crow* | -1.75 / 1.03 / 0.79 |
| 4119285230 | 2025-09-28T10:30:00+00:00 | 意甲 | Sassuolo – Udinese | 2784531 | Crow* | 0.5 / 0.91 / 0.91 |
| 1651406535 | 2025-09-28T13:00:00+00:00 | 意甲 | Roma – Verona | 2784530 | Crow* | 3.5 / 1.02 / 0.8 |
| 1662397942 | 2025-09-28T13:00:00+00:00 | 意甲 | Pisa – Fiorentina | 2784529 | Crow* | -0.25 / 0.96 / 0.86 |
| 924664311 | 2025-09-28T16:00:00+00:00 | 意甲 | Lecce – Bologna | 2784526 | Crow* | -1.5 / 0.9 / 0.92 |
| 2139814519 | 2025-09-28T18:45:00+00:00 | 意甲 | AC Milan – Napoli | 2784527 | Crow* | 0.5 / 0.85 / 0.97 |
| 163970439 | 2025-09-29T16:30:00+00:00 | 意甲 | Parma – Torino | 2784528 | Crow* | 1.0 / 0.91 / 0.91 |
| 4177459015 | 2025-09-29T18:45:00+00:00 | 意甲 | Genoa – Lazio | 2784524 | Crow* | -0.75 / 0.9 / 0.92 |
| 2387365374 | 2025-10-03T18:45:00+00:00 | 意甲 | Verona – Sassuolo | 2784541 | Crow* | 0.75 / 0.91 / 0.91 |
| 1211715641 | 2025-10-04T13:00:00+00:00 | 意甲 | Parma – Lecce | 2784539 | Crow* | 1.5 / 0.92 / 0.9 |
| 1427976623 | 2025-10-04T13:00:00+00:00 | 意甲 | Lazio – Torino | 2784537 | Crow* | 2.25 / 1.02 / 0.8 |
| 2092745319 | 2025-10-04T16:00:00+00:00 | 意甲 | Inter Milan – Cremonese | 2784535 | Crow* | 3.75 / 0.88 / 0.94 |
| 4023574120 | 2025-10-04T18:45:00+00:00 | 意甲 | Atalanta – Como | 2784532 | Crow* | 1.0 / 0.91 / 0.91 |
| 1362230242 | 2025-10-05T10:30:00+00:00 | 意甲 | Udinese – Cagliari | 2784540 | Crow* | 1.0 / 0.88 / 0.94 |
| 1239576432 | 2025-10-05T13:00:00+00:00 | 意甲 | Fiorentina – Roma | 2784534 | Crow* | -0.25 / 0.94 / 0.88 |
| 3273982019 | 2025-10-05T13:00:00+00:00 | 意甲 | Bologna – Pisa | 2784533 | Crow* | 3.0 / 0.85 / 0.97 |
| 3923488204 | 2025-10-05T16:00:00+00:00 | 意甲 | Napoli – Genoa | 2784538 | Crow* | 3.25 / 0.87 / 0.95 |
| 1132998821 | 2025-10-05T18:45:00+00:00 | 意甲 | Juventus – AC Milan | 2784536 | Crow* | 0.5 / 0.95 / 0.87 |
| 1928566457 | 2025-10-18T13:00:00+00:00 | 意甲 | Lecce – Sassuolo | 2784547 | 36* | 0.5 / 1.0 / 0.8 |
| 3987731923 | 2025-10-18T13:00:00+00:00 | 意甲 | Pisa – Verona | 2784549 | 36* | 0.5 / 0.8 / 1.0 |
| 3895898422 | 2025-10-18T16:00:00+00:00 | 意甲 | Torino – Napoli | 2784551 | 36* | -1.5 / 0.82 / 0.98 |
| 951329268 | 2025-10-18T18:45:00+00:00 | 意甲 | Roma – Inter Milan | 2784550 | 36* | 0.0 / 0.95 / 0.85 |
| 1848840950 | 2025-10-19T10:30:00+00:00 | 意甲 | Como – Juventus | 2784544 | 36* | 0.5 / 0.85 / 0.95 |
| 927525566 | 2025-10-19T13:00:00+00:00 | 意甲 | Genoa – Parma | 2784546 | 36* | 0.5 / 0.85 / 0.95 |
| 2733643086 | 2025-10-19T13:00:00+00:00 | 意甲 | Cagliari – Bologna | 2784543 | 36* | -1.0 / 0.98 / 0.82 |
| 1078352550 | 2025-10-19T16:00:00+00:00 | 意甲 | Atalanta – Lazio | 2784542 | 36* | 1.5 / 0.85 / 0.95 |
| 2849056767 | 2025-10-19T18:45:00+00:00 | 意甲 | AC Milan – Fiorentina | 2784548 | 36* | 2.0 / 0.85 / 0.95 |
| 1998167012 | 2025-10-20T18:45:00+00:00 | 意甲 | Cremonese – Udinese | 2784545 | 36* | 0.5 / 0.98 / 0.82 |
| 534035384 | 2025-10-24T18:45:00+00:00 | 意甲 | AC Milan – Pisa | 2784555 | 36* | 4.0 / 0.95 / 0.85 |
| 933181037 | 2025-10-25T13:00:00+00:00 | 意甲 | Parma – Como | 2784557 | 36* | -0.5 / 1.0 / 0.8 |
| 2879711929 | 2025-10-25T13:00:00+00:00 | 意甲 | Udinese – Lecce | 2784560 | 36* | 1.0 / 0.85 / 0.95 |
| 1769150633 | 2025-10-25T16:00:00+00:00 | 意甲 | Napoli – Inter Milan | 2784556 | 36* | 0.5 / 0.95 / 0.85 |
| 1973295404 | 2025-10-25T18:45:00+00:00 | 意甲 | Cremonese – Atalanta | 2784552 | 36* | -1.5 / 0.95 / 0.85 |
| 1855255809 | 2025-10-26T11:30:00+00:00 | 意甲 | Torino – Genoa | 2784559 | 36* | 1.0 / 0.9 / 0.9 |
| 1307740343 | 2025-10-26T14:00:00+00:00 | 意甲 | Verona – Cagliari | 2784561 | 36* | 1.0 / 1.0 / 0.8 |
| 2127085986 | 2025-10-26T14:00:00+00:00 | 意甲 | Sassuolo – Roma | 2784558 | 36* | -1.0 / 0.95 / 0.85 |
| 3701418331 | 2025-10-26T17:00:00+00:00 | 意甲 | Fiorentina – Bologna | 2784553 | 36* | 0.0 / 0.98 / 0.82 |
| 835698565 | 2025-10-26T19:45:00+00:00 | 意甲 | Lazio – Juventus | 2784554 | 36* | 0.5 / 0.95 / 0.85 |
| 457341503 | 2025-10-28T17:30:00+00:00 | 意甲 | Lecce – Napoli | 2784569 | 36* | -2.0 / 0.9 / 0.9 |
| 1161943484 | 2025-10-28T19:45:00+00:00 | 意甲 | Atalanta – AC Milan | 2784562 | 36* | 1.0 / 1.0 / 0.8 |
| 1208379233 | 2025-10-29T17:30:00+00:00 | 意甲 | Como – Verona | 2784565 | 36* | 2.5 / 0.88 / 0.93 |
| 3431433917 | 2025-10-29T17:30:00+00:00 | 意甲 | Juventus – Udinese | 2784568 | 36* | 3.5 / 0.98 / 0.82 |
| 4122275385 | 2025-10-29T17:30:00+00:00 | 意甲 | Roma – Parma | 2784571 | 36* | 3.0 / 0.85 / 0.95 |
| 1682611557 | 2025-10-29T19:45:00+00:00 | 意甲 | Genoa – Cremonese | 2784566 | 36* | 1.0 / 0.9 / 0.9 |
| 2124124398 | 2025-10-29T19:45:00+00:00 | 意甲 | Bologna – Torino | 2784563 | 36* | 2.0 / 0.8 / 1.0 |
| 2238137173 | 2025-10-29T19:45:00+00:00 | 意甲 | Inter Milan – Fiorentina | 2784567 | 36* | 3.0 / 0.9 / 0.9 |
| 119033210 | 2025-10-30T17:30:00+00:00 | 意甲 | Cagliari – Sassuolo | 2784564 | Crow* | 0.5 / 0.8 / 1.02 |
| 1053748014 | 2025-10-30T19:45:00+00:00 | 意甲 | Pisa – Lazio | 2784570 | Crow* | -1.0 / 0.85 / 0.97 |
| 3539850702 | 2025-11-01T14:00:00+00:00 | 意甲 | Udinese – Atalanta | 2784580 | Crow* | -1.75 / 0.87 / 0.95 |
| 920329905 | 2025-11-01T17:00:00+00:00 | 意甲 | Napoli – Como | 2784576 | Crow* | 2.0 / 0.98 / 0.84 |
| 2140707924 | 2025-11-01T19:45:00+00:00 | 意甲 | Cremonese – Juventus | 2784572 | Crow* | -2.0 / 0.97 / 0.85 |
| 843769454 | 2025-11-02T11:30:00+00:00 | 意甲 | Verona – Inter Milan | 2784581 | Crow* | -2.25 / 0.94 / 0.88 |
| 270226021 | 2025-11-02T14:00:00+00:00 | 意甲 | Torino – Pisa | 2784579 | Crow* | 1.75 / 0.85 / 0.97 |
| 1760629951 | 2025-11-02T14:00:00+00:00 | 意甲 | Fiorentina – Lecce | 2784573 | Crow* | 2.0 / 0.88 / 0.94 |
| 1502775922 | 2025-11-02T17:00:00+00:00 | 意甲 | Parma – Bologna | 2784577 | Crow* | -1.25 / 0.97 / 0.85 |
| 996410409 | 2025-11-02T19:45:00+00:00 | 意甲 | AC Milan – Roma | 2784575 | Crow* | 0.75 / 0.94 / 0.88 |
| 1015088182 | 2025-11-03T17:30:00+00:00 | 意甲 | Sassuolo – Genoa | 2784578 | Crow* | 0.5 / 0.91 / 0.91 |
| 2020312441 | 2025-11-03T19:45:00+00:00 | 意甲 | Lazio – Cagliari | 2784574 | Crow* | 2.5 / 0.91 / 0.91 |
| 3493210131 | 2025-11-07T19:45:00+00:00 | 意甲 | Pisa – Cremonese | 2784590 | Crow* | 1.0 / 0.92 / 0.9 |
| 1751436752 | 2025-11-08T14:00:00+00:00 | 意甲 | Lecce – Verona | 2784588 | Crow* | 0.5 / 0.85 / 0.97 |
| 2499030502 | 2025-11-08T14:00:00+00:00 | 意甲 | Como – Cagliari | 2784584 | Crow* | 2.75 / 0.94 / 0.88 |
| 451972849 | 2025-11-08T17:00:00+00:00 | 意甲 | Juventus – Torino | 2784587 | Crow* | 2.75 / 0.97 / 0.85 |
| 1469937608 | 2025-11-08T19:45:00+00:00 | 意甲 | Parma – AC Milan | 2784589 | Crow* | -1.75 / 0.91 / 0.91 |
| 1403729047 | 2025-11-09T11:30:00+00:00 | 意甲 | Atalanta – Sassuolo | 2784582 | Crow* | 3.0 / 0.82 / 1.0 |
| 1535955710 | 2025-11-09T14:00:00+00:00 | 意甲 | Bologna – Napoli | 2784583 | Crow* | 0.25 / 0.86 / 0.96 |
| 1563220003 | 2025-11-09T14:00:00+00:00 | 意甲 | Genoa – Fiorentina | 2784585 | Crow* | 0.0 / 0.95 / 0.87 |
| 2605409994 | 2025-11-09T17:00:00+00:00 | 意甲 | Roma – Udinese | 2784591 | Crow* | 3.0 / 0.86 / 0.96 |
| 4026462914 | 2025-11-09T19:45:00+00:00 | 意甲 | Inter Milan – Lazio | 2784586 | Crow* | 3.5 / 0.9 / 0.92 |
| 640531568 | 2025-11-22T14:00:00+00:00 | 意甲 | Cagliari – Genoa | 2784592 | Crow* | 0.25 / 0.97 / 0.85 |
| 913592208 | 2025-11-22T14:00:00+00:00 | 意甲 | Udinese – Bologna | 2784600 | Crow* | -1.0 / 0.89 / 0.93 |
| 2958662620 | 2025-11-22T17:00:00+00:00 | 意甲 | Fiorentina – Juventus | 2784594 | Crow* | -0.5 / 0.91 / 0.91 |
| 1568235127 | 2025-11-22T19:45:00+00:00 | 意甲 | Napoli – Atalanta | 2784597 | Crow* | 1.0 / 0.88 / 0.94 |
| 2497906109 | 2025-11-23T11:30:00+00:00 | 意甲 | Verona – Parma | 2784601 | Crow* | 1.0 / 0.88 / 0.94 |
| 1072915152 | 2025-11-23T14:00:00+00:00 | 意甲 | Cremonese – Roma | 2784593 | Crow* | -2.25 / 0.94 / 0.88 |
| 592543443 | 2025-11-23T17:00:00+00:00 | 意甲 | Lazio – Lecce | 2784596 | Crow* | 2.25 / 0.91 / 0.91 |
| 1719635520 | 2025-11-23T19:45:00+00:00 | 意甲 | Inter Milan – AC Milan | 2784595 | Crow* | 2.0 / 1.02 / 0.8 |
| 3108665672 | 2025-11-24T17:30:00+00:00 | 意甲 | Torino – Como | 2784599 | Crow* | -0.75 / 0.91 / 0.91 |
| 4123555285 | 2025-11-24T19:45:00+00:00 | 意甲 | Sassuolo – Pisa | 2784598 | Crow* | 1.25 / 0.85 / 0.97 |
| 1719642931 | 2025-11-28T19:45:00+00:00 | 意甲 | Como – Sassuolo | 2784604 | Crow* | 2.5 / 0.85 / 0.97 |
| 2868350378 | 2025-11-29T14:00:00+00:00 | 意甲 | Parma – Udinese | 2784609 | Crow* | 0.5 / 0.96 / 0.86 |
| 3293043024 | 2025-11-29T14:00:00+00:00 | 意甲 | Genoa – Verona | 2784605 | Crow* | 1.25 / 0.85 / 0.97 |
| 460387397 | 2025-11-29T17:00:00+00:00 | 意甲 | Juventus – Cagliari | 2784606 | Crow* | 3.5 / 0.89 / 0.93 |
| 2115081605 | 2025-11-29T19:45:00+00:00 | 意甲 | AC Milan – Lazio | 2784608 | Crow* | 1.5 / 0.85 / 0.97 |
| 2629399578 | 2025-11-30T11:30:00+00:00 | 意甲 | Lecce – Torino | 2784607 | Crow* | 0.0 / 0.84 / 0.98 |
| 810982267 | 2025-11-30T14:00:00+00:00 | 意甲 | Pisa – Inter Milan | 2784610 | Crow* | -3.0 / 1.02 / 0.8 |
| 2510379838 | 2025-11-30T17:00:00+00:00 | 意甲 | Atalanta – Fiorentina | 2784602 | Crow* | 2.0 / 0.85 / 0.97 |
| 1946215214 | 2025-11-30T19:45:00+00:00 | 意甲 | Roma – Napoli | 2784611 | Crow* | 0.5 / 0.87 / 0.95 |
| 971380056 | 2025-12-01T19:45:00+00:00 | 意甲 | Bologna – Cremonese | 2784603 | Crow* | 3.5 / 0.95 / 0.87 |
| 1199901521 | 2025-12-06T14:00:00+00:00 | 意甲 | Sassuolo – Fiorentina | 2784618 | Crow* | 0.0 / 0.98 / 0.84 |
| 1985269821 | 2025-12-06T17:00:00+00:00 | 意甲 | Inter Milan – Como | 2784614 | Crow* | 2.25 / 0.79 / 1.03 |
| 2188181826 | 2025-12-06T19:45:00+00:00 | 意甲 | Verona – Atalanta | 2784621 | Crow* | -1.5 / 0.92 / 0.9 |
| 3457225308 | 2025-12-07T11:30:00+00:00 | 意甲 | Cremonese – Lecce | 2784613 | Crow* | 0.25 / 0.92 / 0.9 |
| 2575780008 | 2025-12-07T14:00:00+00:00 | 意甲 | Cagliari – Roma | 2784612 | Crow* | -1.5 / 1.04 / 0.78 |
| 4122559750 | 2025-12-07T17:00:00+00:00 | 意甲 | Lazio – Bologna | 2784615 | Crow* | 0.0 / 0.83 / 0.99 |
| 2595981280 | 2025-12-07T19:45:00+00:00 | 意甲 | Napoli – Juventus | 2784616 | Crow* | 1.0 / 0.92 / 0.9 |
| 3493196868 | 2025-12-08T14:00:00+00:00 | 意甲 | Pisa – Parma | 2784617 | Crow* | 0.25 / 0.96 / 0.86 |
| 4183110470 | 2025-12-08T17:00:00+00:00 | 意甲 | Udinese – Genoa | 2784620 | Crow* | 1.0 / 0.85 / 0.97 |
| 2752409023 | 2025-12-08T19:45:00+00:00 | 意甲 | Torino – AC Milan | 2784619 | Crow* | -0.75 / 0.91 / 0.91 |
| 4084833040 | 2025-12-12T19:45:00+00:00 | 意甲 | Lecce – Pisa | 2784626 | 36* | 1.0 / 0.85 / 0.95 |
| 3742259939 | 2025-12-13T14:00:00+00:00 | 意甲 | Torino – Cremonese | 2784630 | 36* | 1.5 / 1.0 / 0.8 |
| 4134326235 | 2025-12-13T17:00:00+00:00 | 意甲 | Parma – Lazio | 2784628 | 36* | -1.0 / 0.8 / 1.0 |
| 2728242242 | 2025-12-13T19:45:00+00:00 | 意甲 | Atalanta – Cagliari | 2784622 | 36* | 4.0 / 0.95 / 0.85 |
| 853484850 | 2025-12-14T11:30:00+00:00 | 意甲 | AC Milan – Sassuolo | 2784627 | 36* | 3.0 / 0.9 / 0.9 |
| 879520399 | 2025-12-14T14:00:00+00:00 | 意甲 | Fiorentina – Verona | 2784624 | 36* | 2.0 / 0.85 / 0.95 |
| 1993181727 | 2025-12-14T14:00:00+00:00 | 意甲 | Udinese – Napoli | 2784631 | 36* | -1.5 / 0.82 / 0.98 |
| 3686330876 | 2025-12-14T17:00:00+00:00 | 意甲 | Genoa – Inter Milan | 2784625 | 36* | -2.5 / 0.8 / 1.0 |
| 2864286018 | 2025-12-14T19:45:00+00:00 | 意甲 | Bologna – Juventus | 2784623 | 36* | 1.0 / 0.9 / 0.9 |
| 1654793525 | 2025-12-15T19:45:00+00:00 | 意甲 | Roma – Como | 2784629 | 36* | 0.5 / 0.85 / 0.95 |
| 4044071070 | 2025-12-20T17:00:00+00:00 | 意甲 | Lazio – Cremonese | 2784638 | Crow* | 3.0 / 1.0 / 0.82 |
| 2066188853 | 2025-12-20T19:45:00+00:00 | 意甲 | Juventus – Roma | 2784637 | Crow* | 1.0 / 0.98 / 0.84 |
| 2357201875 | 2025-12-21T11:30:00+00:00 | 意甲 | Cagliari – Pisa | 2784632 | Crow* | 1.25 / 0.85 / 0.97 |
| 1241848066 | 2025-12-21T14:00:00+00:00 | 意甲 | Sassuolo – Torino | 2784640 | Crow* | 0.5 / 0.85 / 0.97 |
| 1827819703 | 2025-12-21T17:00:00+00:00 | 意甲 | Fiorentina – Udinese | 2784634 | Crow* | 1.25 / 0.97 / 0.85 |
| 2924809276 | 2025-12-21T19:45:00+00:00 | 意甲 | Genoa – Atalanta | 2784635 | Crow* | -1.5 / 0.97 / 0.85 |
| 2230717712 | 2025-12-27T11:30:00+00:00 | 意甲 | Parma – Fiorentina | 2784647 | Crow* | -0.5 / 0.91 / 0.91 |
| 1121772672 | 2025-12-27T14:00:00+00:00 | 意甲 | Lecce – Como | 2784645 | Crow* | -1.0 / 0.85 / 0.97 |
| 3011115868 | 2025-12-27T14:00:00+00:00 | 意甲 | Torino – Cagliari | 2784650 | Crow* | 1.5 / 0.9 / 0.92 |
| 767399409 | 2025-12-27T17:00:00+00:00 | 意甲 | Udinese – Lazio | 2784651 | Crow* | 0.0 / 0.97 / 0.85 |
| 901066561 | 2025-12-27T19:45:00+00:00 | 意甲 | Pisa – Juventus | 2784648 | Crow* | -2.0 / 0.95 / 0.87 |
| 3994588853 | 2025-12-28T11:30:00+00:00 | 意甲 | AC Milan – Verona | 2784646 | Crow* | 3.0 / 0.88 / 0.94 |
| 2305918963 | 2025-12-28T14:00:00+00:00 | 意甲 | Cremonese – Napoli | 2784644 | Crow* | -2.25 / 0.91 / 0.91 |
| 3527577719 | 2025-12-28T17:00:00+00:00 | 意甲 | Bologna – Sassuolo | 2784643 | Crow* | 2.25 / 0.85 / 0.97 |
| 2996074268 | 2025-12-28T19:45:00+00:00 | 意甲 | Atalanta – Inter Milan | 2784642 | Crow* | -0.25 / 0.97 / 0.85 |
| 3163914523 | 2025-12-29T19:45:00+00:00 | 意甲 | Roma – Genoa | 2784649 | Crow* | 3.0 / 0.88 / 0.94 |
| 2814805271 | 2026-01-02T19:45:00+00:00 | 意甲 | Cagliari – AC Milan | 2784653 | Crow* | -1.75 / 0.96 / 0.86 |
| 3643581844 | 2026-01-03T11:30:00+00:00 | 意甲 | Como – Udinese | 2784654 | Crow* | 2.0 / 0.92 / 0.9 |
| 110487784 | 2026-01-03T14:00:00+00:00 | 意甲 | Sassuolo – Parma | 2784660 | Crow* | 1.25 / 0.86 / 0.96 |
| 3209261201 | 2026-01-03T14:00:00+00:00 | 意甲 | Genoa – Pisa | 2784656 | Crow* | 1.5 / 0.96 / 0.86 |
| 2104488167 | 2026-01-03T17:00:00+00:00 | 意甲 | Juventus – Lecce | 2784658 | Crow* | 3.5 / 0.87 / 0.95 |
| 3763281179 | 2026-01-03T19:45:00+00:00 | 意甲 | Atalanta – Roma | 2784652 | Crow* | 0.75 / 0.93 / 0.89 |
| 2004910468 | 2026-01-04T11:30:00+00:00 | 意甲 | Lazio – Napoli | 2784659 | Crow* | -0.75 / 0.88 / 0.94 |
| 1275389856 | 2026-01-04T14:00:00+00:00 | 意甲 | Fiorentina – Cremonese | 2784655 | Crow* | 2.25 / 0.91 / 0.91 |
| 347871163 | 2026-01-04T17:00:00+00:00 | 意甲 | Verona – Torino | 2784661 | Crow* | 0.0 / 0.85 / 0.97 |
| 954364863 | 2026-01-04T19:45:00+00:00 | 意甲 | Inter Milan – Bologna | 2784657 | Crow* | 2.25 / 0.85 / 0.97 |
| 3813133202 | 2026-01-06T14:00:00+00:00 | 意甲 | Pisa – Como | 2784669 | Crow* | -1.5 / 0.96 / 0.86 |
| 1580358012 | 2026-01-06T17:00:00+00:00 | 意甲 | Lecce – Roma | 2784665 | Crow* | -2.0 / 0.86 / 0.96 |
| 4163195954 | 2026-01-06T19:45:00+00:00 | 意甲 | Sassuolo – Juventus | 2784670 | Crow* | -1.75 / 0.89 / 0.93 |
| 1924167156 | 2026-01-07T17:30:00+00:00 | 意甲 | Napoli – Verona | 2784667 | Crow* | 3.75 / 0.8 / 1.02 |
| 2898902910 | 2026-01-07T17:30:00+00:00 | 意甲 | Bologna – Atalanta | 2784662 | Crow* | 0.25 / 0.86 / 0.96 |
| 308830042 | 2026-01-07T19:45:00+00:00 | 意甲 | Torino – Udinese | 2784671 | Crow* | 1.0 / 0.97 / 0.85 |
| 620895831 | 2026-01-07T19:45:00+00:00 | 意甲 | Parma – Inter Milan | 2784668 | Crow* | -2.75 / 1.04 / 0.78 |
| 1721447517 | 2026-01-07T19:45:00+00:00 | 意甲 | Lazio – Fiorentina | 2784664 | Crow* | 1.0 / 0.98 / 0.84 |
| 155711548 | 2026-01-08T17:30:00+00:00 | 意甲 | Cremonese – Cagliari | 2784663 | Crow* | 0.25 / 0.97 / 0.85 |
| 2421175883 | 2026-01-08T19:45:00+00:00 | 意甲 | AC Milan – Genoa | 2784666 | Crow* | 3.25 / 0.89 / 0.93 |
| 619435237 | 2026-01-10T14:00:00+00:00 | 意甲 | Udinese – Pisa | 2784680 | Crow* | 1.5 / 0.94 / 0.88 |
| 1515445449 | 2026-01-10T14:00:00+00:00 | 意甲 | Como – Bologna | 2784673 | Crow* | 1.0 / 0.96 / 0.86 |
| 2912955570 | 2026-01-10T17:00:00+00:00 | 意甲 | Roma – Sassuolo | 2784679 | Crow* | 2.5 / 0.97 / 0.85 |
| 4280520486 | 2026-01-10T19:45:00+00:00 | 意甲 | Atalanta – Torino | 2784672 | Crow* | 2.0 / 0.78 / 1.04 |
| 2679041549 | 2026-01-11T11:30:00+00:00 | 意甲 | Lecce – Parma | 2784678 | Crow* | 1.0 / 0.97 / 0.85 |
| 3949970273 | 2026-01-11T14:00:00+00:00 | 意甲 | Fiorentina – AC Milan | 2784674 | Crow* | -0.5 / 0.86 / 0.96 |
| 1734668890 | 2026-01-11T17:00:00+00:00 | 意甲 | Verona – Lazio | 2784681 | Crow* | -0.5 / 0.93 / 0.89 |
| 446730960 | 2026-01-11T19:45:00+00:00 | 意甲 | Inter Milan – Napoli | 2784676 | Crow* | 1.5 / 0.85 / 0.97 |
| 3364405843 | 2026-01-12T17:30:00+00:00 | 意甲 | Genoa – Cagliari | 2784675 | Crow* | 0.75 / 0.93 / 0.89 |
| 1730182805 | 2026-01-12T19:45:00+00:00 | 意甲 | Juventus – Cremonese | 2784677 | Crow* | 4.0 / 0.82 / 1.0 |
| 3777640537 | 2026-01-14T17:30:00+00:00 | 意甲 | Napoli – Parma | 2784639 | Crow* | 3.75 / 0.89 / 0.93 |
| 2840306972 | 2026-01-14T19:45:00+00:00 | 意甲 | Inter Milan – Lecce | 2784636 | Crow* | 5.0 / 0.97 / 0.85 |
| 573450115 | 2026-01-15T17:30:00+00:00 | 意甲 | Verona – Bologna | 2784641 | Crow* | -1.25 / 0.92 / 0.9 |
| 2122324181 | 2026-01-15T19:45:00+00:00 | 意甲 | Como – AC Milan | 2784633 | Crow* | 0.25 / 0.85 / 0.97 |
| 3451006427 | 2026-01-16T19:45:00+00:00 | 意甲 | Pisa – Atalanta | 2784689 | Crow* | -2.0 / 0.84 / 0.98 |
| 2170828847 | 2026-01-17T14:00:00+00:00 | 意甲 | Udinese – Inter Milan | 2784691 | Crow* | -2.5 / 0.89 / 0.93 |
| 2175602865 | 2026-01-17T17:00:00+00:00 | 意甲 | Napoli – Sassuolo | 2784687 | Crow* | 3.5 / 0.92 / 0.9 |
| 40610347 | 2026-01-17T19:45:00+00:00 | 意甲 | Cagliari – Juventus | 2784683 | Crow* | -2.0 / 0.93 / 0.89 |
| 3341123908 | 2026-01-18T11:30:00+00:00 | 意甲 | Parma – Genoa | 2784688 | Crow* | 0.5 / 0.85 / 0.97 |
| 2676186323 | 2026-01-18T14:00:00+00:00 | 意甲 | Bologna – Fiorentina | 2784682 | Crow* | 1.0 / 0.82 / 1.0 |
| 3308615701 | 2026-01-18T17:00:00+00:00 | 意甲 | Torino – Roma | 2784690 | Crow* | -0.75 / 0.92 / 0.9 |
| 2458010914 | 2026-01-18T19:45:00+00:00 | 意甲 | AC Milan – Lecce | 2784686 | Crow* | 3.75 / 0.93 / 0.89 |
| 443918045 | 2026-01-19T17:30:00+00:00 | 意甲 | Cremonese – Verona | 2784684 | Crow* | 0.25 / 0.86 / 0.96 |
| 1162295143 | 2026-01-19T19:45:00+00:00 | 意甲 | Lazio – Como | 2784685 | Crow* | 0.25 / 0.91 / 0.91 |
| 1285121230 | 2026-01-23T19:45:00+00:00 | 意甲 | Inter Milan – Pisa | 2784696 | Crow* | 4.25 / 0.87 / 0.95 |
| 925575120 | 2026-01-24T14:00:00+00:00 | 意甲 | Como – Torino | 2784693 | Crow* | 2.25 / 0.91 / 0.91 |
| 971353522 | 2026-01-24T17:00:00+00:00 | 意甲 | Fiorentina – Cagliari | 2784694 | Crow* | 2.5 / 0.93 / 0.89 |
| 1515388615 | 2026-01-24T19:45:00+00:00 | 意甲 | Lecce – Lazio | 2784698 | Crow* | -0.75 / 0.9 / 0.92 |
| 960290776 | 2026-01-25T11:30:00+00:00 | 意甲 | Sassuolo – Cremonese | 2784700 | Crow* | 1.5 / 0.9 / 0.92 |
| 2296468347 | 2026-01-25T14:00:00+00:00 | 意甲 | Atalanta – Parma | 2784692 | Crow* | 3.0 / 0.75 / 1.07 |
| 4021045562 | 2026-01-25T14:00:00+00:00 | 意甲 | Genoa – Bologna | 2784695 | Crow* | -1.25 / 0.97 / 0.85 |
| 1744743614 | 2026-01-25T17:00:00+00:00 | 意甲 | Juventus – Napoli | 2784697 | Crow* | 1.0 / 0.92 / 0.9 |
| 3975963161 | 2026-01-25T19:45:00+00:00 | 意甲 | Roma – AC Milan | 2784699 | Crow* | 0.75 / 0.94 / 0.88 |
| 2929422546 | 2026-01-26T19:45:00+00:00 | 意甲 | Verona – Udinese | 2784701 | Crow* | 0.25 / 0.93 / 0.89 |
| 25201065 | 2026-01-30T19:45:00+00:00 | 意甲 | Lazio – Genoa | 2784706 | Crow* | 2.0 / 0.97 / 0.85 |
| 3518377954 | 2026-01-31T14:00:00+00:00 | 意甲 | Pisa – Sassuolo | 2784709 | Crow* | 0.5 / 0.92 / 0.9 |
| 3639722493 | 2026-01-31T17:00:00+00:00 | 意甲 | Napoli – Fiorentina | 2784707 | Crow* | 2.5 / 1.0 / 0.82 |
| 2630372900 | 2026-01-31T19:45:00+00:00 | 意甲 | Cagliari – Verona | 2784703 | Crow* | 0.75 / 0.9 / 0.92 |
| 2348270307 | 2026-02-01T11:30:00+00:00 | 意甲 | Torino – Lecce | 2784710 | Crow* | 1.5 / 0.94 / 0.88 |
| 354759642 | 2026-02-01T14:00:00+00:00 | 意甲 | Como – Atalanta | 2784704 | Crow* | 0.75 / 0.92 / 0.9 |
| 2980302923 | 2026-02-01T17:00:00+00:00 | 意甲 | Cremonese – Inter Milan | 2784705 | Crow* | -3.5 / 0.97 / 0.85 |
| 1385991167 | 2026-02-01T19:45:00+00:00 | 意甲 | Parma – Juventus | 2784708 | Crow* | -2.5 / 0.99 / 0.83 |
| 430044506 | 2026-02-02T19:45:00+00:00 | 意甲 | Udinese – Roma | 2784711 | Crow* | -1.0 / 0.97 / 0.85 |
| 3604279675 | 2026-02-03T19:45:00+00:00 | 意甲 | Bologna – AC Milan | 2784702 | Crow* | 0.75 / 0.94 / 0.88 |
| 1694130463 | 2026-02-06T19:45:00+00:00 | 意甲 | Verona – Pisa | 2784721 | Crow* | 1.0 / 1.0 / 0.82 |
| 3224551947 | 2026-02-07T17:00:00+00:00 | 意甲 | Genoa – Napoli | 2784715 | Crow* | -2.0 / 0.91 / 0.91 |
| 506667458 | 2026-02-07T19:45:00+00:00 | 意甲 | Fiorentina – Torino | 2784714 | Crow* | 1.75 / 0.93 / 0.89 |
| 1589668335 | 2026-02-08T11:30:00+00:00 | 意甲 | Bologna – Parma | 2784713 | Crow* | 3.0 / 0.9 / 0.92 |
| 3651283519 | 2026-02-08T14:00:00+00:00 | 意甲 | Lecce – Udinese | 2784717 | Crow* | 0.0 / 0.89 / 0.93 |
| 3332821943 | 2026-02-08T17:00:00+00:00 | 意甲 | Sassuolo – Inter Milan | 2784720 | Crow* | -2.5 / 0.88 / 0.94 |
| 2749153961 | 2026-02-08T19:45:00+00:00 | 意甲 | Juventus – Lazio | 2784716 | Crow* | 2.5 / 0.94 / 0.88 |
| 1509359369 | 2026-02-09T17:30:00+00:00 | 意甲 | Atalanta – Cremonese | 2784712 | Crow* | 3.5 / 0.87 / 0.95 |
| 547443103 | 2026-02-09T19:45:00+00:00 | 意甲 | Roma – Cagliari | 2784719 | Crow* | 3.5 / 0.85 / 0.97 |
| 2636435060 | 2026-02-13T19:45:00+00:00 | 意甲 | Pisa – AC Milan | 2784729 | Crow* | -1.5 / 0.93 / 0.89 |
| 2861597792 | 2026-02-14T14:00:00+00:00 | 意甲 | Como – Fiorentina | 2784723 | Crow* | 1.75 / 0.82 / 1.0 |
| 327328747 | 2026-02-14T17:00:00+00:00 | 意甲 | Lazio – Atalanta | 2784726 | Crow* | 0.0 / 0.98 / 0.84 |
| 4168917583 | 2026-02-14T19:45:00+00:00 | 意甲 | Inter Milan – Juventus | 2784725 | Crow* | 1.5 / 0.91 / 0.91 |
| 1612913506 | 2026-02-15T11:30:00+00:00 | 意甲 | Udinese – Sassuolo | 2784731 | Crow* | 1.0 / 0.96 / 0.86 |
| 2872148737 | 2026-02-15T14:00:00+00:00 | 意甲 | Parma – Verona | 2784728 | Crow* | 0.75 / 0.85 / 0.97 |
| 3787205621 | 2026-02-15T14:00:00+00:00 | 意甲 | Cremonese – Genoa | 2784724 | Crow* | 0.0 / 0.85 / 0.97 |
| 2920872265 | 2026-02-15T17:00:00+00:00 | 意甲 | Torino – Bologna | 2784730 | Crow* | -0.5 / 0.92 / 0.9 |
| 117573620 | 2026-02-15T19:45:00+00:00 | 意甲 | Napoli – Roma | 2784727 | Crow* | 1.0 / 0.97 / 0.85 |
| 3646836396 | 2026-02-16T19:45:00+00:00 | 意甲 | Cagliari – Lecce | 2784722 | Crow* | 0.5 / 0.89 / 0.93 |
| 189667017 | 2026-02-18T19:45:00+00:00 | 意甲 | AC Milan – Como | 2784718 | Crow* | 0.25 / 0.87 / 0.95 |
| 2995911851 | 2026-02-20T19:45:00+00:00 | 意甲 | Sassuolo – Verona | 2784741 | Crow* | 1.5 / 0.86 / 0.96 |
| 728534264 | 2026-02-21T14:00:00+00:00 | 意甲 | Juventus – Como | 2784737 | Crow* | 1.0 / 0.98 / 0.84 |
| 2336484501 | 2026-02-21T17:00:00+00:00 | 意甲 | Lecce – Inter Milan | 2784738 | Crow* | -2.5 / 0.9 / 0.92 |
| 3636457150 | 2026-02-21T19:45:00+00:00 | 意甲 | Cagliari – Lazio | 2784734 | Crow* | -0.75 / 0.85 / 0.97 |
| 675707077 | 2026-02-22T11:30:00+00:00 | 意甲 | Genoa – Torino | 2784736 | Crow* | 0.5 / 0.96 / 0.86 |
| 2977692792 | 2026-02-22T14:00:00+00:00 | 意甲 | Atalanta – Napoli | 2784732 | Crow* | 0.25 / 0.88 / 0.94 |
| 910985796 | 2026-02-22T17:00:00+00:00 | 意甲 | AC Milan – Parma | 2784739 | Crow* | 3.0 / 0.87 / 0.95 |
| 3156949804 | 2026-02-22T19:45:00+00:00 | 意甲 | Roma – Cremonese | 2784740 | Crow* | 4.25 / 0.83 / 0.99 |
| 3812733388 | 2026-02-23T17:30:00+00:00 | 意甲 | Fiorentina – Pisa | 2784735 | Crow* | 2.25 / 0.85 / 0.97 |
| 889982220 | 2026-02-23T19:45:00+00:00 | 意甲 | Bologna – Udinese | 2784733 | Crow* | 2.0 / 0.89 / 0.93 |
| 1972366934 | 2026-02-27T19:45:00+00:00 | 意甲 | Parma – Cagliari | 2784745 | Crow* | 1.25 / 0.86 / 0.96 |
| 2154650245 | 2026-02-28T14:00:00+00:00 | 意甲 | Como – Lecce | 2784742 | Crow* | 3.75 / 0.92 / 0.9 |
| 1322361838 | 2026-02-28T17:00:00+00:00 | 意甲 | Verona – Napoli | 2784751 | Crow* | -2.0 / 1.02 / 0.8 |
| 779985924 | 2026-02-28T19:45:00+00:00 | 意甲 | Inter Milan – Genoa | 2784744 | Crow* | 4.5 / 0.8 / 1.02 |
| 2138127072 | 2026-03-01T11:30:00+00:00 | 意甲 | Cremonese – AC Milan | 2784743 | Crow* | -2.25 / 0.96 / 0.86 |
| 1726941977 | 2026-03-01T14:00:00+00:00 | 意甲 | Sassuolo – Atalanta | 2784748 | Crow* | -1.0 / 0.8 / 1.02 |
| 3385157642 | 2026-03-01T17:00:00+00:00 | 意甲 | Torino – Lazio | 2784749 | Crow* | 0.0 / 0.91 / 0.91 |
| 3990193257 | 2026-03-01T19:45:00+00:00 | 意甲 | Roma – Juventus | 2784747 | Crow* | 0.75 / 0.97 / 0.85 |
| 3055390500 | 2026-03-02T17:30:00+00:00 | 意甲 | Pisa – Bologna | 2784746 | Crow* | -1.5 / 0.97 / 0.85 |
| 3479730927 | 2026-03-02T19:45:00+00:00 | 意甲 | Udinese – Fiorentina | 2784750 | Crow* | 0.25 / 0.92 / 0.9 |
| 3531481429 | 2026-03-06T19:45:00+00:00 | 意甲 | Napoli – Torino | 2784761 | Crow* | 3.0 / 0.84 / 0.98 |
| 4101293737 | 2026-03-07T14:00:00+00:00 | 意甲 | Cagliari – Como | 2784754 | Crow* | -2.25 / 0.94 / 0.88 |
| 3353224134 | 2026-03-07T17:00:00+00:00 | 意甲 | Atalanta – Udinese | 2784752 | Crow* | 2.75 / 0.97 / 0.85 |
| 4058509290 | 2026-03-07T19:45:00+00:00 | 意甲 | Juventus – Pisa | 2784757 | Crow* | 4.0 / 0.85 / 0.97 |
| 2431124131 | 2026-03-08T11:30:00+00:00 | 意甲 | Lecce – Cremonese | 2784759 | Crow* | 1.5 / 0.85 / 0.97 |
| 718708400 | 2026-03-08T14:00:00+00:00 | 意甲 | Fiorentina – Parma | 2784755 | Crow* | 1.5 / 0.87 / 0.95 |
| 1183533463 | 2026-03-08T14:00:00+00:00 | 意甲 | Bologna – Verona | 2784753 | Crow* | 3.0 / 0.91 / 0.91 |
| 2961559812 | 2026-03-08T17:00:00+00:00 | 意甲 | Genoa – Roma | 2784756 | Crow* | -1.5 / 0.91 / 0.91 |
| 1416797037 | 2026-03-08T19:45:00+00:00 | 意甲 | AC Milan – Inter Milan | 2784760 | Crow* | -1.0 / 0.9 / 0.92 |
| 1322839737 | 2026-03-09T19:45:00+00:00 | 意甲 | Lazio – Sassuolo | 2784758 | Crow* | 1.5 / 0.89 / 0.93 |
| 1478121715 | 2026-03-13T19:45:00+00:00 | 意甲 | Torino – Parma | 2784769 | Crow* | 1.0 / 0.93 / 0.89 |
| 3426764557 | 2026-03-14T14:00:00+00:00 | 意甲 | Inter Milan – Atalanta | 2784764 | Crow* | 2.75 / 0.84 / 0.98 |
| 1895868916 | 2026-03-14T17:00:00+00:00 | 意甲 | Napoli – Lecce | 2784766 | Crow* | 3.5 / 0.93 / 0.89 |
| 1832357795 | 2026-03-14T19:45:00+00:00 | 意甲 | Udinese – Juventus | 2784770 | Crow* | -1.5 / 1.01 / 0.81 |
| 3200955992 | 2026-03-15T11:30:00+00:00 | 意甲 | Verona – Genoa | 2784771 | Crow* | 0.5 / 0.99 / 0.83 |
| 1470117353 | 2026-03-15T14:00:00+00:00 | 意甲 | Pisa – Cagliari | 2784767 | Crow* | 1.0 / 0.9 / 0.92 |
| 2886919810 | 2026-03-15T14:00:00+00:00 | 意甲 | Sassuolo – Bologna | 2784768 | Crow* | -0.5 / 0.85 / 0.97 |
| 4131800396 | 2026-03-15T17:00:00+00:00 | 意甲 | Como – Roma | 2784762 | Crow* | 0.75 / 0.85 / 0.97 |
| 4142488271 | 2026-03-15T19:45:00+00:00 | 意甲 | Lazio – AC Milan | 2784765 | Crow* | -0.25 / 0.87 / 0.95 |
| 2843435266 | 2026-03-16T19:45:00+00:00 | 意甲 | Cremonese – Fiorentina | 2784763 | Crow* | -1.0 / 0.97 / 0.85 |
| 4136406974 | 2026-03-20T17:30:00+00:00 | 意甲 | Cagliari – Napoli | 2784774 | Crow* | -2.0 / 0.97 / 0.85 |
| 2724326817 | 2026-03-20T19:45:00+00:00 | 意甲 | Genoa – Udinese | 2784777 | Crow* | 0.5 / 0.87 / 0.95 |
| 4199801195 | 2026-03-21T14:00:00+00:00 | 意甲 | Parma – Cremonese | 2784780 | Crow* | 1.5 / 0.85 / 0.97 |
| 2589690374 | 2026-03-21T17:00:00+00:00 | 意甲 | AC Milan – Torino | 2784779 | Crow* | 3.0 / 0.9 / 0.92 |
| 339239371 | 2026-03-21T19:45:00+00:00 | 意甲 | Juventus – Sassuolo | 2784778 | Crow* | 3.5 / 0.9 / 0.92 |
| 3846666000 | 2026-03-22T11:30:00+00:00 | 意甲 | Como – Pisa | 2784775 | Crow* | 3.75 / 0.85 / 0.97 |
| 1181220691 | 2026-03-22T14:00:00+00:00 | 意甲 | Atalanta – Verona | 2784772 | Crow* | 3.5 / 0.85 / 0.97 |
| 1316184491 | 2026-03-22T14:00:00+00:00 | 意甲 | Bologna – Lazio | 2784773 | Crow* | 1.5 / 0.88 / 0.94 |
| 3743926365 | 2026-03-22T17:00:00+00:00 | 意甲 | Roma – Lecce | 2784781 | Crow* | 3.5 / 0.94 / 0.88 |
| 1138488671 | 2026-03-22T19:45:00+00:00 | 意甲 | Fiorentina – Inter Milan | 2784776 | Crow* | -2.25 / 0.85 / 0.97 |
| 612269996 | 2026-04-04T13:00:00+00:00 | 意甲 | Sassuolo – Cagliari | 2784790 | Crow* | 1.5 / 0.96 / 0.86 |
| 2781661417 | 2026-04-04T16:00:00+00:00 | 意甲 | Verona – Fiorentina | 2784792 | Crow* | -0.75 / 0.91 / 0.91 |
| 2264294923 | 2026-04-04T18:45:00+00:00 | 意甲 | Lazio – Parma | 2784785 | Crow* | 2.0 / 0.94 / 0.88 |
| 3679934353 | 2026-04-05T13:00:00+00:00 | 意甲 | Cremonese – Bologna | 2784782 | Crow* | -1.25 / 0.92 / 0.9 |
| 819333367 | 2026-04-05T16:00:00+00:00 | 意甲 | Pisa – Torino | 2784789 | Crow* | 0.0 / 0.84 / 0.98 |
| 1498472297 | 2026-04-05T18:45:00+00:00 | 意甲 | Inter Milan – Roma | 2784783 | Crow* | 2.0 / 0.79 / 1.03 |
| 503938978 | 2026-04-06T10:30:00+00:00 | 意甲 | Udinese – Como | 2784791 | Crow* | -1.5 / 1.02 / 0.8 |
| 580272509 | 2026-04-06T13:00:00+00:00 | 意甲 | Lecce – Atalanta | 2784786 | Crow* | -1.5 / 0.97 / 0.85 |
| 378678614 | 2026-04-06T16:00:00+00:00 | 意甲 | Juventus – Genoa | 2784784 | Crow* | 3.25 / 0.88 / 0.94 |
| 901514349 | 2026-04-06T18:45:00+00:00 | 意甲 | Napoli – AC Milan | 2784787 | Crow* | 1.5 / 0.85 / 0.97 |
| 1654822862 | 2026-04-10T18:45:00+00:00 | 意甲 | Roma – Pisa | 2784801 | Crow* | 3.75 / 0.92 / 0.9 |
| 3119356116 | 2026-04-11T13:00:00+00:00 | 意甲 | Cagliari – Cremonese | 2784795 | Crow* | 1.25 / 0.95 / 0.87 |
| 4119813337 | 2026-04-11T13:00:00+00:00 | 意甲 | Torino – Verona | 2784802 | Crow* | 1.0 / 0.92 / 0.9 |
| 519311466 | 2026-04-11T16:00:00+00:00 | 意甲 | AC Milan – Udinese | 2784799 | Crow* | 2.5 / 0.81 / 1.01 |
| 2344006589 | 2026-04-11T18:45:00+00:00 | 意甲 | Atalanta – Juventus | 2784793 | Crow* | 0.0 / 0.94 / 0.88 |
| 1076554966 | 2026-04-12T10:30:00+00:00 | 意甲 | Genoa – Sassuolo | 2784798 | Crow* | 0.5 / 0.85 / 0.97 |
| 3517503392 | 2026-04-12T13:00:00+00:00 | 意甲 | Parma – Napoli | 2784800 | Crow* | -1.5 / 1.02 / 0.8 |
| 1830555147 | 2026-04-12T16:00:00+00:00 | 意甲 | Bologna – Lecce | 2784794 | Crow* | 2.5 / 0.91 / 0.91 |
| 2816141828 | 2026-04-12T18:45:00+00:00 | 意甲 | Como – Inter Milan | 2784796 | Crow* | 0.0 / 0.97 / 0.85 |
| 1656366997 | 2026-04-13T18:45:00+00:00 | 意甲 | Fiorentina – Lazio | 2784797 | Crow* | 1.0 / 0.98 / 0.84 |
| 1645139444 | 2025-08-15T18:45:00+00:00 | 法甲 | Rennes – Marseille | 2800027 | 36* | -0.5 / 1.0 / 0.8 |
| 2661968038 | 2025-08-16T15:00:00+00:00 | 法甲 | Lens – Lyon | 2800022 | 36* | 1.0 / 0.9 / 0.9 |
| 4262751600 | 2025-08-16T17:00:00+00:00 | 法甲 | Monaco – Le Havre | 2800024 | 36* | 3.0 / 0.9 / 0.9 |
| 1139660598 | 2025-08-16T19:05:00+00:00 | 法甲 | Nice – Toulouse | 2800026 | 36* | 1.0 / 0.95 / 0.85 |
| 3862675439 | 2025-08-17T13:00:00+00:00 | 法甲 | Brest – Lille | 2800021 | 36* | -0.5 / 0.95 / 0.85 |
| 1266695942 | 2025-08-17T15:15:00+00:00 | 法甲 | Metz – Strasbourg | 2800023 | 36* | 0.0 / 0.85 / 0.95 |
| 1950463132 | 2025-08-17T15:15:00+00:00 | 法甲 | Angers – Paris FC | 2800019 | 36* | 0.0 / 0.9 / 0.9 |
| 2200162647 | 2025-08-17T15:15:00+00:00 | 法甲 | Auxerre – Lorient | 2800020 | 36* | -0.5 / 0.8 / 1.0 |
| 2730131868 | 2025-08-17T18:45:00+00:00 | 法甲 | Nantes – PSG | 2800025 | 36* | -3.5 / 0.8 / 1.0 |
| 1923432807 | 2025-08-22T18:45:00+00:00 | 法甲 | PSG – Angers | 2800034 | 36* | 5.0 / 0.82 / 0.98 |
| 2237441807 | 2025-08-23T15:00:00+00:00 | 法甲 | Marseille – Paris FC | 2800032 | 36* | 3.0 / 0.8 / 1.0 |
| 1576893887 | 2025-08-23T17:00:00+00:00 | 法甲 | Nice – Auxerre | 2800033 | 36* | 2.0 / 0.9 / 0.9 |
| 2790906075 | 2025-08-23T19:05:00+00:00 | 法甲 | Lyon – Metz | 2800031 | 36* | 3.0 / 0.9 / 0.9 |
| 780617250 | 2025-08-24T13:00:00+00:00 | 法甲 | Lorient – Rennes | 2800030 | 36* | 0.0 / 0.8 / 1.0 |
| 553698527 | 2025-08-24T15:15:00+00:00 | 法甲 | Toulouse – Brest | 2800036 | 36* | 1.5 / 0.85 / 0.95 |
| 626201506 | 2025-08-24T15:15:00+00:00 | 法甲 | Le Havre – Lens | 2800028 | 36* | -1.0 / 0.9 / 0.9 |
| 1462003923 | 2025-08-24T15:15:00+00:00 | 法甲 | Strasbourg – Nantes | 2800035 | 36* | 1.5 / 0.8 / 1.0 |
| 2274188869 | 2025-08-24T18:45:00+00:00 | 法甲 | Lille – Monaco | 2800029 | 36* | -0.5 / 0.85 / 0.95 |
| 1580626348 | 2025-08-29T18:45:00+00:00 | 法甲 | Lens – Brest | 2800039 | Crow* | 1.75 / 0.96 / 0.86 |
| 203529699 | 2025-08-30T15:00:00+00:00 | 法甲 | Lorient – Lille | 2800040 | 36* | 0.0 / 0.82 / 0.98 |
| 3816290743 | 2025-08-30T17:00:00+00:00 | 法甲 | Nantes – Auxerre | 2800043 | 36* | 0.5 / 1.0 / 0.8 |
| 1077557461 | 2025-08-30T19:05:00+00:00 | 法甲 | Toulouse – PSG | 2800045 | 36* | -2.0 / 0.98 / 0.82 |
| 1558419476 | 2025-08-31T13:00:00+00:00 | 法甲 | Angers – Rennes | 2800037 | 36* | -0.5 / 0.95 / 0.85 |
| 918955432 | 2025-08-31T15:15:00+00:00 | 法甲 | Le Havre – Nice | 2800038 | 36* | -1.0 / 0.82 / 0.98 |
| 1619745075 | 2025-08-31T15:15:00+00:00 | 法甲 | Monaco – Strasbourg | 2800042 | 36* | 2.0 / 0.82 / 0.98 |
| 2674865317 | 2025-08-31T15:15:00+00:00 | 法甲 | Paris FC – Metz | 2800044 | 36* | 1.5 / 1.0 / 0.8 |
| 1057490142 | 2025-08-31T18:45:00+00:00 | 法甲 | Lyon – Marseille | 2800041 | 36* | -0.5 / 0.9 / 0.9 |
| 3968899334 | 2025-09-12T18:45:00+00:00 | 法甲 | Marseille – Lorient | 2800049 | Crow* | 3.0 / 0.8 / 1.02 |
| 1118410952 | 2025-09-13T15:00:00+00:00 | 法甲 | Nice – Nantes | 2800051 | 36* | 2.5 / 0.9 / 0.9 |
| 944221938 | 2025-09-13T19:05:00+00:00 | 法甲 | Auxerre – Monaco | 2800046 | 36* | -2.0 / 0.82 / 0.98 |
| 4240821448 | 2025-09-14T13:00:00+00:00 | 法甲 | Lille – Toulouse | 2800048 | 36* | 1.5 / 0.8 / 1.0 |
| 378640408 | 2025-09-14T15:15:00+00:00 | 法甲 | Strasbourg – Le Havre | 2800054 | 36* | 1.5 / 0.82 / 0.98 |
| 454438671 | 2025-09-14T15:15:00+00:00 | 法甲 | Metz – Angers | 2800050 | 36* | 0.0 / 0.8 / 1.0 |
| 598802143 | 2025-09-14T15:15:00+00:00 | 法甲 | Brest – Paris FC | 2800047 | 36* | 0.5 / 0.85 / 0.95 |
| 3628018432 | 2025-09-14T15:15:00+00:00 | 法甲 | PSG – Lens | 2800052 | 36* | 3.0 / 0.85 / 0.95 |
| 2211461204 | 2025-09-14T18:45:00+00:00 | 法甲 | Rennes – Lyon | 2800053 | 36* | 0.5 / 0.95 / 0.85 |
| 484246084 | 2025-09-19T18:45:00+00:00 | 法甲 | Lyon – Angers | 2800059 | Crow* | 3.25 / 0.97 / 0.85 |
| 1352034820 | 2025-09-20T15:00:00+00:00 | 法甲 | Nantes – Rennes | 2800062 | Crow* | -0.75 / 0.99 / 0.83 |
| 204051748 | 2025-09-20T17:00:00+00:00 | 法甲 | Brest – Nice | 2800056 | Crow* | 0.0 / 0.99 / 0.83 |
| 1062078328 | 2025-09-20T19:05:00+00:00 | 法甲 | Lens – Lille | 2800058 | Crow* | 0.25 / 0.95 / 0.87 |
| 3951574755 | 2025-09-21T13:00:00+00:00 | 法甲 | Paris FC – Strasbourg | 2800063 | Crow* | 0.0 / 0.88 / 0.94 |
| 3626727718 | 2025-09-21T15:15:00+00:00 | 法甲 | Monaco – Metz | 2800061 | Crow* | 3.5 / 0.97 / 0.85 |
| 4139027738 | 2025-09-21T15:15:00+00:00 | 法甲 | Auxerre – Toulouse | 2800055 | Crow* | 0.0 / 0.91 / 0.91 |
| 4242256559 | 2025-09-21T15:15:00+00:00 | 法甲 | Le Havre – Lorient | 2800057 | Crow* | 0.5 / 0.85 / 0.97 |
| 1935703452 | 2025-09-22T18:00:00+00:00 | 法甲 | Marseille – PSG | 2800060 | Crow* | -0.5 / 0.9 / 0.92 |
| 3494020261 | 2025-09-26T18:45:00+00:00 | 法甲 | Strasbourg – Marseille | 2800071 | Crow* | -1.0 / 0.97 / 0.85 |
| 3935495229 | 2025-09-27T15:00:00+00:00 | 法甲 | Lorient – Monaco | 2800066 | Crow* | -1.5 / 0.9 / 0.92 |
| 2537840133 | 2025-09-27T17:00:00+00:00 | 法甲 | Toulouse – Nantes | 2800072 | Crow* | 2.0 / 0.93 / 0.89 |
| 843283634 | 2025-09-27T19:05:00+00:00 | 法甲 | PSG – Auxerre | 2800069 | Crow* | 4.75 / 0.88 / 0.94 |
| 4204857067 | 2025-09-28T13:00:00+00:00 | 法甲 | Nice – Paris FC | 2800068 | Crow* | 1.5 / 0.95 / 0.87 |
| 126457642 | 2025-09-28T15:15:00+00:00 | 法甲 | Angers – Brest | 2800064 | Crow* | -0.5 / 0.97 / 0.85 |
| 2671939201 | 2025-09-28T15:15:00+00:00 | 法甲 | Metz – Le Havre | 2800067 | Crow* | -0.25 / 0.92 / 0.9 |
| 3191853447 | 2025-09-28T15:15:00+00:00 | 法甲 | Lille – Lyon | 2800065 | Crow* | 0.5 / 0.82 / 1.0 |
| 2748699339 | 2025-09-28T18:45:00+00:00 | 法甲 | Rennes – Lens | 2800070 | Crow* | 0.5 / 0.87 / 0.95 |
| 2828805493 | 2025-10-03T18:45:00+00:00 | 法甲 | Paris FC – Lorient | 2800080 | Crow* | 1.0 / 0.95 / 0.87 |
| 1944634983 | 2025-10-04T15:00:00+00:00 | 法甲 | Metz – Marseille | 2800078 | Crow* | -2.5 / 0.96 / 0.86 |
| 830226521 | 2025-10-04T17:00:00+00:00 | 法甲 | Brest – Nantes | 2800074 | Crow* | 2.0 / 1.02 / 0.8 |
| 943953983 | 2025-10-04T19:05:00+00:00 | 法甲 | Auxerre – Lens | 2800073 | Crow* | -0.5 / 0.98 / 0.84 |
| 1763634436 | 2025-10-05T13:00:00+00:00 | 法甲 | Lyon – Toulouse | 2800077 | Crow* | 1.5 / 0.87 / 0.95 |
| 187252523 | 2025-10-05T15:15:00+00:00 | 法甲 | Le Havre – Rennes | 2800075 | Crow* | -0.5 / 0.85 / 0.97 |
| 2051841602 | 2025-10-05T15:15:00+00:00 | 法甲 | Strasbourg – Angers | 2800081 | Crow* | 2.5 / 1.03 / 0.79 |
| 2988923188 | 2025-10-05T15:15:00+00:00 | 法甲 | Monaco – Nice | 2800079 | Crow* | 1.0 / 1.0 / 0.82 |
| 554155158 | 2025-10-05T18:45:00+00:00 | 法甲 | Lille – PSG | 2800076 | Crow* | -1.25 / 0.79 / 1.03 |
| 2030256235 | 2025-10-17T18:45:00+00:00 | 法甲 | PSG – Strasbourg | 2800088 | 36* | 4.0 / 0.85 / 0.95 |
| 3945504887 | 2025-10-18T15:00:00+00:00 | 法甲 | Nice – Lyon | 2800087 | 36* | 0.5 / 0.9 / 0.9 |
| 251408493 | 2025-10-18T17:00:00+00:00 | 法甲 | Angers – Monaco | 2800082 | 36* | -2.0 / 0.8 / 1.0 |
| 3909353086 | 2025-10-18T19:05:00+00:00 | 法甲 | Marseille – Le Havre | 2800085 | 36* | 3.5 / 0.98 / 0.82 |
| 1252488797 | 2025-10-19T13:00:00+00:00 | 法甲 | Lens – Paris FC | 2800083 | 36* | 1.5 / 0.8 / 1.0 |
| 1828257645 | 2025-10-19T15:15:00+00:00 | 法甲 | Lorient – Brest | 2800084 | 36* | 0.5 / 0.95 / 0.85 |
| 2632094233 | 2025-10-19T15:15:00+00:00 | 法甲 | Toulouse – Metz | 2800090 | 36* | 2.5 / 0.95 / 0.85 |
| 2721921752 | 2025-10-19T15:15:00+00:00 | 法甲 | Rennes – Auxerre | 2800089 | 36* | 2.0 / 1.0 / 0.8 |
| 2872285465 | 2025-10-19T18:45:00+00:00 | 法甲 | Nantes – Lille | 2800086 | 36* | -1.5 / 0.95 / 0.85 |
| 4108514907 | 2025-10-24T18:45:00+00:00 | 法甲 | Paris FC – Nantes | 2800098 | 36* | 2.0 / 0.8 / 1.0 |
| 3470339507 | 2025-10-25T15:00:00+00:00 | 法甲 | Brest – PSG | 2800093 | 36* | -2.5 / 0.85 / 0.95 |
| 790009711 | 2025-10-25T17:00:00+00:00 | 法甲 | Monaco – Toulouse | 2800097 | 36* | 1.5 / 0.85 / 0.95 |
| 4180274685 | 2025-10-25T19:00:00+00:00 | 法甲 | Lens – Marseille | 2800094 | 36* | 0.0 / 0.95 / 0.85 |
| 3720926561 | 2025-10-26T14:00:00+00:00 | 法甲 | Lille – Metz | 2800095 | 36* | 3.5 / 0.85 / 0.95 |
| 1030710128 | 2025-10-26T16:15:00+00:00 | 法甲 | Rennes – Nice | 2800099 | Crow* | 1.5 / 0.9 / 0.92 |
| 1425144575 | 2025-10-26T16:15:00+00:00 | 法甲 | Auxerre – Le Havre | 2800092 | 36* | 0.5 / 0.9 / 0.9 |
| 3265721735 | 2025-10-26T16:15:00+00:00 | 法甲 | Angers – Lorient | 2800091 | 36* | 0.0 / 0.98 / 0.82 |
| 1615407234 | 2025-10-26T19:45:00+00:00 | 法甲 | Lyon – Strasbourg | 2800096 | 36* | 1.5 / 0.98 / 0.82 |
| 1096277735 | 2025-10-29T18:00:00+00:00 | 法甲 | Nice – Lille | 2800105 | 36* | -0.5 / 0.9 / 0.9 |
| 1853408779 | 2025-10-29T18:00:00+00:00 | 法甲 | Lorient – PSG | 2800101 | 36* | -3.5 / 0.82 / 0.98 |
| 2520858879 | 2025-10-29T18:00:00+00:00 | 法甲 | Metz – Lens | 2800103 | 36* | -2.0 / 0.82 / 0.98 |
| 3059671433 | 2025-10-29T18:00:00+00:00 | 法甲 | Le Havre – Brest | 2800100 | 36* | 0.0 / 0.9 / 0.9 |
| 831018982 | 2025-10-29T20:05:00+00:00 | 法甲 | Paris FC – Lyon | 2800106 | 36* | -0.5 / 0.8 / 1.0 |
| 1449755297 | 2025-10-29T20:05:00+00:00 | 法甲 | Strasbourg – Auxerre | 2800107 | 36* | 1.5 / 0.95 / 0.85 |
| 2431480237 | 2025-10-29T20:05:00+00:00 | 法甲 | Nantes – Monaco | 2800104 | 36* | -2.0 / 0.95 / 0.85 |
| 3886988144 | 2025-10-29T20:05:00+00:00 | 法甲 | Marseille – Angers | 2800102 | 36* | 4.0 / 0.85 / 0.95 |
| 4024242059 | 2025-10-29T20:05:00+00:00 | 法甲 | Toulouse – Rennes | 2800108 | 36* | 0.5 / 0.8 / 1.0 |
| 2825181851 | 2025-11-01T16:00:00+00:00 | 法甲 | PSG – Nice | 2800115 | Crow* | 4.5 / 0.98 / 0.84 |
| 1462219108 | 2025-11-01T18:00:00+00:00 | 法甲 | Monaco – Paris FC | 2800113 | Crow* | 1.5 / 0.94 / 0.88 |
| 1914852088 | 2025-11-01T20:05:00+00:00 | 法甲 | Auxerre – Marseille | 2800109 | Crow* | -1.75 / 0.85 / 0.97 |
| 520719273 | 2025-11-02T14:00:00+00:00 | 法甲 | Rennes – Strasbourg | 2800116 | Crow* | 1.0 / 0.96 / 0.86 |
| 1102078007 | 2025-11-02T16:15:00+00:00 | 法甲 | Toulouse – Le Havre | 2800117 | Crow* | 2.0 / 0.92 / 0.9 |
| 3515007819 | 2025-11-02T16:15:00+00:00 | 法甲 | Nantes – Metz | 2800114 | Crow* | 1.5 / 1.02 / 0.8 |
| 3723049381 | 2025-11-02T16:15:00+00:00 | 法甲 | Lens – Lorient | 2800111 | Crow* | 2.5 / 0.96 / 0.86 |
| 3977199044 | 2025-11-02T16:15:00+00:00 | 法甲 | Lille – Angers | 2800112 | Crow* | 3.5 / 0.9 / 0.92 |
| 1248543680 | 2025-11-02T19:45:00+00:00 | 法甲 | Brest – Lyon | 2800110 | Crow* | -0.75 / 0.88 / 0.94 |
| 1816276487 | 2025-11-07T19:45:00+00:00 | 法甲 | Paris FC – Rennes | 2800125 | Crow* | 0.25 / 0.9 / 0.92 |
| 2404045310 | 2025-11-08T16:00:00+00:00 | 法甲 | Marseille – Brest | 2800122 | Crow* | 2.75 / 0.93 / 0.89 |
| 1502463186 | 2025-11-08T18:00:00+00:00 | 法甲 | Le Havre – Nantes | 2800119 | Crow* | 1.5 / 0.85 / 0.97 |
| 432632160 | 2025-11-08T20:05:00+00:00 | 法甲 | Monaco – Lens | 2800124 | Crow* | 1.0 / 0.96 / 0.86 |
| 2632477333 | 2025-11-09T14:00:00+00:00 | 法甲 | Lorient – Toulouse | 2800120 | Crow* | 0.0 / 0.98 / 0.84 |
| 496128285 | 2025-11-09T16:15:00+00:00 | 法甲 | Angers – Auxerre | 2800118 | Crow* | 0.0 / 0.89 / 0.93 |
| 2429077813 | 2025-11-09T16:15:00+00:00 | 法甲 | Strasbourg – Lille | 2800126 | Crow* | -0.5 / 0.93 / 0.89 |
| 3145041362 | 2025-11-09T16:15:00+00:00 | 法甲 | Metz – Nice | 2800123 | Crow* | -0.5 / 0.84 / 0.98 |
| 4273172595 | 2025-11-09T19:45:00+00:00 | 法甲 | Lyon – PSG | 2800121 | Crow* | -2.0 / 1.03 / 0.79 |
| 3236769045 | 2025-11-21T19:45:00+00:00 | 法甲 | Nice – Marseille | 2800132 | Crow* | -1.75 / 1.03 / 0.79 |
| 3899098956 | 2025-11-22T16:00:00+00:00 | 法甲 | Lens – Strasbourg | 2800129 | Crow* | 1.5 / 0.85 / 0.97 |
| 3118364242 | 2025-11-22T18:00:00+00:00 | 法甲 | Rennes – Monaco | 2800134 | Crow* | 0.5 / 0.86 / 0.96 |
| 2028984965 | 2025-11-22T20:05:00+00:00 | 法甲 | PSG – Le Havre | 2800133 | Crow* | 4.5 / 0.86 / 0.96 |
| 1501648062 | 2025-11-23T14:00:00+00:00 | 法甲 | Auxerre – Lyon | 2800127 | Crow* | -0.75 / 0.85 / 0.97 |
| 855035738 | 2025-11-23T16:15:00+00:00 | 法甲 | Toulouse – Angers | 2800135 | Crow* | 2.25 / 0.86 / 0.96 |
| 2638264382 | 2025-11-23T16:15:00+00:00 | 法甲 | Nantes – Lorient | 2800131 | Crow* | 0.0 / 1.02 / 0.8 |
| 3436581025 | 2025-11-23T16:15:00+00:00 | 法甲 | Brest – Metz | 2800128 | Crow* | 2.0 / 0.99 / 0.83 |
| 3663266753 | 2025-11-23T19:45:00+00:00 | 法甲 | Lille – Paris FC | 2800130 | Crow* | 2.5 / 0.82 / 1.0 |
| 3459607202 | 2025-11-28T19:45:00+00:00 | 法甲 | Metz – Rennes | 2800141 | Crow* | -1.0 / 1.0 / 0.82 |
| 3580500411 | 2025-11-29T16:00:00+00:00 | 法甲 | Monaco – PSG | 2800142 | Crow* | -2.0 / 0.91 / 0.91 |
| 2159295650 | 2025-11-29T18:00:00+00:00 | 法甲 | Paris FC – Auxerre | 2800143 | Crow* | 1.5 / 0.92 / 0.9 |
| 931038623 | 2025-11-29T20:05:00+00:00 | 法甲 | Marseille – Toulouse | 2800140 | Crow* | 2.25 / 0.91 / 0.91 |
| 76436279 | 2025-11-30T14:00:00+00:00 | 法甲 | Strasbourg – Brest | 2800144 | Crow* | 1.0 / 0.82 / 1.0 |
| 413735881 | 2025-11-30T16:15:00+00:00 | 法甲 | Angers – Lens | 2800136 | Crow* | -1.5 / 0.94 / 0.88 |
| 2968141583 | 2025-11-30T16:15:00+00:00 | 法甲 | Lorient – Nice | 2800138 | Crow* | 0.5 / 0.9 / 0.92 |
| 3865790206 | 2025-11-30T16:15:00+00:00 | 法甲 | Le Havre – Lille | 2800137 | Crow* | -1.5 / 0.96 / 0.86 |
| 457266612 | 2025-11-30T19:45:00+00:00 | 法甲 | Lyon – Nantes | 2800139 | Crow* | 3.5 / 0.84 / 0.98 |
| 2903039693 | 2025-12-05T18:00:00+00:00 | 法甲 | Brest – Monaco | 2800146 | Crow* | -0.5 / 0.94 / 0.88 |
| 1493776504 | 2025-12-05T20:00:00+00:00 | 法甲 | Lille – Marseille | 2800148 | Crow* | 0.5 / 0.87 / 0.95 |
| 3704119110 | 2025-12-06T16:00:00+00:00 | 法甲 | Nantes – Lens | 2800150 | Crow* | -1.5 / 0.96 / 0.86 |
| 134191355 | 2025-12-06T18:00:00+00:00 | 法甲 | Toulouse – Strasbourg | 2800153 | Crow* | 1.0 / 0.91 / 0.91 |
| 2280287433 | 2025-12-06T20:05:00+00:00 | 法甲 | PSG – Rennes | 2800152 | Crow* | 3.5 / 0.87 / 0.95 |
| 2056731933 | 2025-12-07T14:00:00+00:00 | 法甲 | Nice – Angers | 2800151 | Crow* | 2.0 / 1.03 / 0.79 |
| 2926720312 | 2025-12-07T16:15:00+00:00 | 法甲 | Auxerre – Metz | 2800145 | Crow* | 1.5 / 0.91 / 0.91 |
| 2929919777 | 2025-12-07T16:15:00+00:00 | 法甲 | Le Havre – Paris FC | 2800147 | Crow* | 0.0 / 0.8 / 1.02 |
| 1951914447 | 2025-12-07T19:45:00+00:00 | 法甲 | Lorient – Lyon | 2800149 | Crow* | -0.5 / 0.95 / 0.87 |
| 536700599 | 2025-12-12T19:45:00+00:00 | 法甲 | Angers – Nantes | 2800154 | 36* | 1.0 / 0.82 / 0.98 |
| 4180738102 | 2025-12-13T16:00:00+00:00 | 法甲 | Rennes – Brest | 2800161 | 36* | 1.5 / 0.85 / 0.95 |
| 2117095584 | 2025-12-13T18:00:00+00:00 | 法甲 | Metz – PSG | 2800159 | 36* | -3.5 / 0.98 / 0.82 |
| 1867936470 | 2025-12-13T20:05:00+00:00 | 法甲 | Paris FC – Toulouse | 2800160 | 36* | 0.0 / 0.82 / 0.98 |
| 899159433 | 2025-12-14T14:00:00+00:00 | 法甲 | Lyon – Le Havre | 2800157 | 36* | 2.5 / 0.95 / 0.85 |
| 159759062 | 2025-12-14T16:15:00+00:00 | 法甲 | Auxerre – Lille | 2800155 | 36* | -1.5 / 0.82 / 0.98 |
| 2865471681 | 2025-12-14T16:15:00+00:00 | 法甲 | Lens – Nice | 2800156 | 36* | 2.5 / 0.8 / 1.0 |
| 2881191879 | 2025-12-14T16:15:00+00:00 | 法甲 | Strasbourg – Lorient | 2800162 | 36* | 1.0 / 0.95 / 0.85 |
| 1608077336 | 2025-12-14T19:45:00+00:00 | 法甲 | Marseille – Monaco | 2800158 | 36* | 1.5 / 0.85 / 0.95 |
| 3084807558 | 2026-01-02T19:45:00+00:00 | 法甲 | Toulouse – Lens | 2800171 | Crow* | 0.0 / 0.85 / 0.97 |
| 1816308593 | 2026-01-03T16:00:00+00:00 | 法甲 | Monaco – Lyon | 2800168 | Crow* | 0.5 / 0.85 / 0.97 |
| 3751473189 | 2026-01-03T18:00:00+00:00 | 法甲 | Nice – Strasbourg | 2800169 | Crow* | 0.25 / 1.0 / 0.82 |
| 3572118324 | 2026-01-03T20:05:00+00:00 | 法甲 | Lille – Rennes | 2800165 | Crow* | 2.0 / 0.95 / 0.87 |
| 461443494 | 2026-01-04T14:00:00+00:00 | 法甲 | Marseille – Nantes | 2800167 | Crow* | 4.5 / 0.89 / 0.93 |
| 1696002594 | 2026-01-04T16:15:00+00:00 | 法甲 | Brest – Auxerre | 2800163 | Crow* | 1.0 / 0.85 / 0.97 |
| 2338243886 | 2026-01-04T16:15:00+00:00 | 法甲 | Lorient – Metz | 2800166 | Crow* | 1.5 / 0.9 / 0.92 |
| 3607990893 | 2026-01-04T16:15:00+00:00 | 法甲 | Le Havre – Angers | 2800164 | Crow* | 1.25 / 0.88 / 0.94 |
| 3552685159 | 2026-01-04T19:45:00+00:00 | 法甲 | PSG – Paris FC | 2800170 | Crow* | 4.75 / 0.92 / 0.9 |
| 1858505371 | 2026-01-16T18:00:00+00:00 | 法甲 | Monaco – Lorient | 2800175 | Crow* | 2.0 / 0.82 / 1.0 |
| 3902947294 | 2026-01-16T20:00:00+00:00 | 法甲 | PSG – Lille | 2800177 | Crow* | 3.5 / 0.92 / 0.9 |
| 2624713126 | 2026-01-17T16:00:00+00:00 | 法甲 | Lens – Auxerre | 2800173 | Crow* | 3.0 / 0.96 / 0.86 |
| 2050905168 | 2026-01-17T18:00:00+00:00 | 法甲 | Toulouse – Nice | 2800180 | Crow* | 1.25 / 0.9 / 0.92 |
| 629769237 | 2026-01-17T20:05:00+00:00 | 法甲 | Angers – Marseille | 2800172 | Crow* | -2.0 / 0.97 / 0.85 |
| 2363528058 | 2026-01-18T14:00:00+00:00 | 法甲 | Strasbourg – Metz | 2800179 | Crow* | 2.5 / 0.94 / 0.88 |
| 820155869 | 2026-01-18T16:15:00+00:00 | 法甲 | Rennes – Le Havre | 2800178 | Crow* | 2.0 / 0.89 / 0.93 |
| 2225920172 | 2026-01-18T16:15:00+00:00 | 法甲 | Nantes – Paris FC | 2800176 | Crow* | -0.25 / 0.81 / 1.01 |
| 2690129055 | 2026-01-18T19:45:00+00:00 | 法甲 | Lyon – Brest | 2800174 | Crow* | 2.0 / 0.8 / 1.02 |
| 4127770546 | 2026-01-23T19:00:00+00:00 | 法甲 | Auxerre – PSG | 2800181 | Crow* | -2.75 / 1.05 / 0.77 |
| 3605936739 | 2026-01-24T16:00:00+00:00 | 法甲 | Rennes – Lorient | 2800189 | Crow* | 2.0 / 0.88 / 0.94 |
| 347408475 | 2026-01-24T18:00:00+00:00 | 法甲 | Le Havre – Monaco | 2800183 | Crow* | -0.5 / 0.85 / 0.97 |
| 2904703796 | 2026-01-24T20:05:00+00:00 | 法甲 | Marseille – Lens | 2800185 | Crow* | 1.5 / 1.02 / 0.8 |
| 768331008 | 2026-01-25T14:00:00+00:00 | 法甲 | Nantes – Nice | 2800187 | Crow* | -0.5 / 0.88 / 0.94 |
| 99243817 | 2026-01-25T16:15:00+00:00 | 法甲 | Paris FC – Angers | 2800188 | Crow* | 1.75 / 0.96 / 0.86 |
| 455439966 | 2026-01-25T16:15:00+00:00 | 法甲 | Metz – Lyon | 2800186 | Crow* | -1.75 / 0.91 / 0.91 |
| 3534473787 | 2026-01-25T16:15:00+00:00 | 法甲 | Brest – Toulouse | 2800182 | Crow* | 0.25 / 0.86 / 0.96 |
| 2096197615 | 2026-01-25T19:45:00+00:00 | 法甲 | Lille – Strasbourg | 2800184 | Crow* | 1.0 / 0.87 / 0.95 |
| 4157510542 | 2026-01-30T19:45:00+00:00 | 法甲 | Lens – Le Havre | 2800191 | Crow* | 2.5 / 0.82 / 1.0 |
| 3284254297 | 2026-01-31T16:00:00+00:00 | 法甲 | Paris FC – Marseille | 2800196 | Crow* | -1.25 / 0.99 / 0.83 |
| 2442779003 | 2026-01-31T18:00:00+00:00 | 法甲 | Lorient – Nantes | 2800192 | Crow* | 1.5 / 0.97 / 0.85 |
| 2927906149 | 2026-01-31T20:05:00+00:00 | 法甲 | Monaco – Rennes | 2800194 | Crow* | 1.0 / 0.88 / 0.94 |
| 1272041327 | 2026-02-01T14:00:00+00:00 | 法甲 | Lyon – Lille | 2800193 | Crow* | 0.75 / 0.95 / 0.87 |
| 438876298 | 2026-02-01T16:15:00+00:00 | 法甲 | Nice – Brest | 2800195 | Crow* | 0.75 / 0.86 / 0.96 |
| 1654094879 | 2026-02-01T16:15:00+00:00 | 法甲 | Angers – Metz | 2800190 | Crow* | 1.0 / 0.95 / 0.87 |
| 3724419020 | 2026-02-01T16:15:00+00:00 | 法甲 | Toulouse – Auxerre | 2800198 | Crow* | 1.5 / 0.92 / 0.9 |
| 371892849 | 2026-02-01T19:45:00+00:00 | 法甲 | Strasbourg – PSG | 2800197 | Crow* | -2.5 / 0.9 / 0.92 |
| 4209233647 | 2026-02-06T19:45:00+00:00 | 法甲 | Metz – Lille | 2800204 | Crow* | -2.5 / 0.82 / 1.0 |
| 593239092 | 2026-02-07T16:00:00+00:00 | 法甲 | Lens – Rennes | 2800203 | Crow* | 1.5 / 0.89 / 0.93 |
| 1785524825 | 2026-02-07T18:00:00+00:00 | 法甲 | Brest – Lorient | 2800201 | Crow* | 1.25 / 0.87 / 0.95 |
| 332892459 | 2026-02-07T20:05:00+00:00 | 法甲 | Nantes – Lyon | 2800205 | Crow* | -1.5 / 0.94 / 0.88 |
| 2381132384 | 2026-02-08T14:00:00+00:00 | 法甲 | Nice – Monaco | 2800206 | Crow* | -0.25 / 0.99 / 0.83 |
| 2829995188 | 2026-02-08T16:15:00+00:00 | 法甲 | Angers – Toulouse | 2800199 | Crow* | -0.5 / 0.88 / 0.94 |
| 2841750403 | 2026-02-08T16:15:00+00:00 | 法甲 | Auxerre – Paris FC | 2800200 | Crow* | 1.25 / 1.02 / 0.8 |
| 4020020607 | 2026-02-08T16:15:00+00:00 | 法甲 | Le Havre – Strasbourg | 2800202 | Crow* | -0.25 / 0.96 / 0.86 |
| 2063552944 | 2026-02-08T19:45:00+00:00 | 法甲 | PSG – Marseille | 2800207 | Crow* | 2.5 / 0.89 / 0.93 |
| 3462369929 | 2026-02-13T18:00:00+00:00 | 法甲 | Rennes – PSG | 2800216 | Crow* | -1.75 / 1.02 / 0.8 |
| 104992204 | 2026-02-13T20:05:00+00:00 | 法甲 | Monaco – Nantes | 2800214 | Crow* | 2.75 / 0.85 / 0.97 |
| 722960941 | 2026-02-14T16:00:00+00:00 | 法甲 | Marseille – Strasbourg | 2800212 | Crow* | 2.0 / 1.01 / 0.81 |
| 1574516215 | 2026-02-14T18:00:00+00:00 | 法甲 | Lille – Brest | 2800209 | Crow* | 2.75 / 0.96 / 0.86 |
| 221329360 | 2026-02-14T20:05:00+00:00 | 法甲 | Paris FC – Lens | 2800215 | Crow* | -1.0 / 0.87 / 0.95 |
| 3749127202 | 2026-02-15T14:00:00+00:00 | 法甲 | Le Havre – Toulouse | 2800208 | Crow* | 0.0 / 0.91 / 0.91 |
| 1238329591 | 2026-02-15T16:15:00+00:00 | 法甲 | Metz – Auxerre | 2800213 | Crow* | -0.5 / 0.86 / 0.96 |
| 2145997356 | 2026-02-15T16:15:00+00:00 | 法甲 | Lorient – Angers | 2800210 | Crow* | 1.5 / 0.97 / 0.85 |
| 518862625 | 2026-02-15T19:45:00+00:00 | 法甲 | Lyon – Nice | 2800211 | Crow* | 2.0 / 1.02 / 0.8 |
| 2067928620 | 2026-02-20T19:45:00+00:00 | 法甲 | Brest – Marseille | 2800219 | Crow* | -1.0 / 0.87 / 0.95 |
| 1002885832 | 2026-02-21T16:00:00+00:00 | 法甲 | Lens – Monaco | 2800220 | Crow* | 1.75 / 0.89 / 0.93 |
| 3167133594 | 2026-02-21T18:00:00+00:00 | 法甲 | Toulouse – Paris FC | 2800225 | Crow* | 1.75 / 0.85 / 0.97 |
| 1346141953 | 2026-02-21T20:05:00+00:00 | 法甲 | PSG – Metz | 2800223 | Crow* | 5.75 / 0.95 / 0.87 |
| 4157574285 | 2026-02-22T14:00:00+00:00 | 法甲 | Auxerre – Rennes | 2800218 | Crow* | 0.0 / 1.02 / 0.8 |
| 442698073 | 2026-02-22T16:15:00+00:00 | 法甲 | Angers – Lille | 2800217 | Crow* | -1.5 / 0.94 / 0.88 |
| 1399371230 | 2026-02-22T16:15:00+00:00 | 法甲 | Nice – Lorient | 2800222 | Crow* | 1.0 / 0.82 / 1.0 |
| 3325524447 | 2026-02-22T16:15:00+00:00 | 法甲 | Nantes – Le Havre | 2800221 | Crow* | 0.25 / 0.89 / 0.93 |
| 3648042598 | 2026-02-22T19:45:00+00:00 | 法甲 | Strasbourg – Lyon | 2800224 | Crow* | 0.5 / 0.95 / 0.87 |
| 3967884899 | 2026-02-27T19:45:00+00:00 | 法甲 | Strasbourg – Lens | 2800234 | Crow* | 0.25 / 0.94 / 0.88 |
| 546398235 | 2026-02-28T16:00:00+00:00 | 法甲 | Rennes – Toulouse | 2800233 | Crow* | 1.0 / 0.8 / 1.02 |
| 2735024755 | 2026-02-28T18:00:00+00:00 | 法甲 | Monaco – Angers | 2800231 | Crow* | 2.5 / 0.89 / 0.93 |
| 366044886 | 2026-02-28T20:05:00+00:00 | 法甲 | Le Havre – PSG | 2800226 | Crow* | -3.0 / 1.07 / 0.75 |
| 698851127 | 2026-03-01T14:00:00+00:00 | 法甲 | Paris FC – Nice | 2800232 | Crow* | 0.5 / 0.97 / 0.85 |
| 1866677589 | 2026-03-01T16:15:00+00:00 | 法甲 | Lille – Nantes | 2800227 | Crow* | 3.5 / 0.95 / 0.87 |
| 1883322389 | 2026-03-01T16:15:00+00:00 | 法甲 | Lorient – Auxerre | 2800228 | Crow* | 1.0 / 0.95 / 0.87 |
| 4231365367 | 2026-03-01T16:15:00+00:00 | 法甲 | Metz – Brest | 2800230 | Crow* | -0.5 / 0.83 / 0.99 |
| 771432399 | 2026-03-01T19:45:00+00:00 | 法甲 | Marseille – Lyon | 2800229 | Crow* | 1.5 / 0.88 / 0.94 |
| 3741207493 | 2026-03-06T19:45:00+00:00 | 法甲 | PSG – Monaco | 2800242 | Crow* | 3.75 / 0.94 / 0.88 |
| 2376289372 | 2026-03-07T16:00:00+00:00 | 法甲 | Nantes – Angers | 2800240 | Crow* | 1.5 / 0.99 / 0.83 |
| 1307620739 | 2026-03-07T18:00:00+00:00 | 法甲 | Auxerre – Strasbourg | 2800235 | Crow* | 0.0 / 0.98 / 0.84 |
| 4207516805 | 2026-03-07T20:05:00+00:00 | 法甲 | Toulouse – Marseille | 2800243 | Crow* | -0.25 / 0.95 / 0.87 |
| 3140253306 | 2026-03-08T14:00:00+00:00 | 法甲 | Lens – Metz | 2800237 | Crow* | 3.75 / 0.95 / 0.87 |
| 190479718 | 2026-03-08T16:15:00+00:00 | 法甲 | Lille – Lorient | 2800238 | Crow* | 3.0 / 0.85 / 0.97 |
| 1220354857 | 2026-03-08T16:15:00+00:00 | 法甲 | Nice – Rennes | 2800241 | Crow* | 0.0 / 0.97 / 0.85 |
| 3501139557 | 2026-03-08T16:15:00+00:00 | 法甲 | Brest – Le Havre | 2800236 | Crow* | 1.0 / 1.0 / 0.82 |
| 2902434563 | 2026-03-08T19:45:00+00:00 | 法甲 | Lyon – Paris FC | 2800239 | Crow* | 2.0 / 0.93 / 0.89 |
| 3001251802 | 2026-03-13T19:45:00+00:00 | 法甲 | Marseille – Auxerre | 2800247 | Crow* | 3.0 / 0.95 / 0.87 |
| 3845681477 | 2026-03-14T16:00:00+00:00 | 法甲 | Lorient – Lens | 2800246 | Crow* | -1.5 / 0.95 / 0.87 |
| 3592366994 | 2026-03-14T18:00:00+00:00 | 法甲 | Angers – Nice | 2800244 | Crow* | -0.5 / 0.97 / 0.85 |
| 1988024433 | 2026-03-14T20:05:00+00:00 | 法甲 | Monaco – Brest | 2800249 | Crow* | 2.25 / 0.93 / 0.89 |
| 3673632099 | 2026-03-15T14:00:00+00:00 | 法甲 | Strasbourg – Paris FC | 2800252 | Crow* | 1.75 / 0.79 / 1.03 |
| 134757369 | 2026-03-15T16:15:00+00:00 | 法甲 | Metz – Toulouse | 2800248 | Crow* | -1.0 / 0.82 / 1.0 |
| 767054257 | 2026-03-15T16:15:00+00:00 | 法甲 | Le Havre – Lyon | 2800245 | Crow* | -0.75 / 0.85 / 0.97 |
| 382433021 | 2026-03-15T19:45:00+00:00 | 法甲 | Rennes – Lille | 2800251 | Crow* | 0.5 / 0.83 / 0.99 |
| 451253641 | 2026-03-20T19:45:00+00:00 | 法甲 | Lens – Angers | 2800254 | Crow* | 4.0 / 0.8 / 1.02 |
| 2485282231 | 2026-03-21T16:00:00+00:00 | 法甲 | Toulouse – Lorient | 2800261 | Crow* | 2.0 / 0.9 / 0.92 |
| 1142616232 | 2026-03-21T18:00:00+00:00 | 法甲 | Auxerre – Brest | 2800253 | Crow* | 1.5 / 1.02 / 0.8 |
| 640690403 | 2026-03-21T20:00:00+00:00 | 法甲 | Nice – PSG | 2800258 | Crow* | -2.5 / 1.02 / 0.8 |
| 105104937 | 2026-03-22T14:00:00+00:00 | 法甲 | Lyon – Monaco | 2800255 | Crow* | 0.5 / 0.88 / 0.94 |
| 1515973907 | 2026-03-22T16:15:00+00:00 | 法甲 | Marseille – Lille | 2800256 | Crow* | 1.0 / 0.9 / 0.92 |
| 2679763592 | 2026-03-22T16:15:00+00:00 | 法甲 | Paris FC – Le Havre | 2800259 | Crow* | 1.0 / 0.95 / 0.87 |
| 3890979090 | 2026-03-22T16:15:00+00:00 | 法甲 | Rennes – Metz | 2800260 | Crow* | 3.25 / 0.88 / 0.94 |
| 2124055514 | 2026-03-22T19:45:00+00:00 | 法甲 | Nantes – Strasbourg | 2800257 | Crow* | -0.75 / 0.85 / 0.97 |
| 3728663287 | 2026-04-03T18:45:00+00:00 | 法甲 | PSG – Toulouse | 2800269 | Crow* | 4.0 / 0.79 / 1.03 |
| 3466587187 | 2026-04-04T15:00:00+00:00 | 法甲 | Strasbourg – Nice | 2800270 | Crow* | 1.0 / 0.93 / 0.89 |
| 3204210548 | 2026-04-04T17:00:00+00:00 | 法甲 | Brest – Rennes | 2800263 | Crow* | -0.25 / 0.94 / 0.88 |
| 897685414 | 2026-04-04T19:05:00+00:00 | 法甲 | Lille – Lens | 2800265 | Crow* | 0.5 / 0.99 / 0.83 |
| 3278405958 | 2026-04-05T13:00:00+00:00 | 法甲 | Angers – Lyon | 2800262 | Crow* | -1.0 / 1.13 / 0.7 |
| 1599403484 | 2026-04-05T15:15:00+00:00 | 法甲 | Le Havre – Auxerre | 2800264 | Crow* | 0.25 / 0.85 / 0.97 |
| 2917666054 | 2026-04-05T15:15:00+00:00 | 法甲 | Lorient – Paris FC | 2800266 | Crow* | 0.75 / 0.94 / 0.88 |
| 3857493641 | 2026-04-05T15:15:00+00:00 | 法甲 | Metz – Nantes | 2800267 | Crow* | 0.0 / 0.84 / 0.98 |
| 3657987538 | 2026-04-05T18:45:00+00:00 | 法甲 | Monaco – Marseille | 2800268 | Crow* | 0.25 / 0.88 / 0.94 |
| 1989196462 | 2026-04-10T17:00:00+00:00 | 法甲 | Paris FC – Monaco | 2800277 | Crow* | -0.5 / 0.89 / 0.93 |
| 1350135617 | 2026-04-10T19:05:00+00:00 | 法甲 | Marseille – Metz | 2800275 | Crow* | 3.75 / 0.79 / 1.03 |
| 2219875286 | 2026-04-11T17:00:00+00:00 | 法甲 | Auxerre – Nantes | 2800271 | Crow* | 2.0 / 0.88 / 0.94 |
| 2234164994 | 2026-04-11T19:05:00+00:00 | 法甲 | Rennes – Angers | 2800278 | Crow* | 3.75 / 0.92 / 0.9 |
| 3897354057 | 2026-04-12T15:15:00+00:00 | 法甲 | Nice – Le Havre | 2800276 | Crow* | 1.5 / 0.95 / 0.87 |
| 4134701256 | 2026-04-12T15:15:00+00:00 | 法甲 | Toulouse – Lille | 2800279 | Crow* | -0.75 / 0.85 / 0.97 |
| 806219668 | 2026-04-12T18:45:00+00:00 | 法甲 | Lyon – Lorient | 2800274 | Crow* | 2.25 / 0.87 / 0.95 |
| 1618314487 | 2025-08-15T19:00:00+00:00 | 英超 | Liverpool – Bournemouth | 2789129 | 36* | 3.0 / 0.85 / 0.95 |
| 214218193 | 2025-08-16T11:30:00+00:00 | 英超 | Aston Villa – Newcastle | 2789130 | 36* | 1.0 / 0.95 / 0.85 |
| 729605110 | 2025-08-16T14:00:00+00:00 | 英超 | Tottenham – Burnley | 2789134 | 36* | 3.0 / 0.85 / 0.95 |
| 1626389407 | 2025-08-16T14:00:00+00:00 | 英超 | Brighton – Fulham | 2789131 | 36* | 1.0 / 0.85 / 0.95 |
| 3185965220 | 2025-08-16T14:00:00+00:00 | 英超 | Sunderland – West Ham | 2789133 | 36* | -0.5 / 0.9 / 0.9 |
| 3581236345 | 2025-08-16T16:30:00+00:00 | 英超 | Wolverhampton – Man City | 2789135 | 36* | -2.5 / 1.0 / 0.8 |
| 2489105670 | 2025-08-17T13:00:00+00:00 | 英超 | Nottm Forest – Brentford | 2789132 | 36* | 1.0 / 0.85 / 0.95 |
| 3690795778 | 2025-08-17T13:00:00+00:00 | 英超 | Chelsea – Crystal Palace | 2789136 | 36* | 2.5 / 0.9 / 0.9 |
| 282076113 | 2025-08-17T15:30:00+00:00 | 英超 | Man Utd – Arsenal | 2789137 | 36* | -2.0 / 0.82 / 0.98 |
| 3500384084 | 2025-08-18T19:00:00+00:00 | 英超 | Leeds – Everton | 2789138 | 36* | 0.5 / 0.8 / 1.0 |
| 3312773182 | 2025-08-22T19:00:00+00:00 | 英超 | West Ham – Chelsea | 2789148 | 36* | -1.5 / 1.0 / 0.8 |
| 2039404728 | 2025-08-23T11:30:00+00:00 | 英超 | Man City – Tottenham | 2789146 | 36* | 4.0 / 0.95 / 0.85 |
| 403730855 | 2025-08-23T14:00:00+00:00 | 英超 | Bournemouth – Wolverhampton | 2789140 | 36* | 2.0 / 1.0 / 0.8 |
| 2389970270 | 2025-08-23T14:00:00+00:00 | 英超 | Brentford – Aston Villa | 2789141 | 36* | -0.5 / 0.95 / 0.85 |
| 4182081302 | 2025-08-23T14:00:00+00:00 | 英超 | Burnley – Sunderland | 2789142 | 36* | 0.5 / 0.98 / 0.82 |
| 1460417287 | 2025-08-23T16:30:00+00:00 | 英超 | Arsenal – Leeds | 2789139 | 36* | 4.5 / 0.95 / 0.85 |
| 1403665795 | 2025-08-24T13:00:00+00:00 | 英超 | Crystal Palace – Nottm Forest | 2789143 | 36* | 1.0 / 0.82 / 0.98 |
| 1542370032 | 2025-08-24T13:00:00+00:00 | 英超 | Everton – Brighton | 2789144 | 36* | 0.0 / 0.98 / 0.82 |
| 3658419874 | 2025-08-24T15:30:00+00:00 | 英超 | Fulham – Man Utd | 2789145 | 36* | 0.0 / 0.85 / 0.95 |
| 463027913 | 2025-08-25T19:00:00+00:00 | 英超 | Newcastle – Liverpool | 2789147 | 36* | -0.5 / 0.98 / 0.82 |
| 4265236388 | 2025-08-30T11:30:00+00:00 | 英超 | Chelsea – Fulham | 2789151 | 36* | 3.0 / 0.9 / 0.9 |
| 1576420796 | 2025-08-30T14:00:00+00:00 | 英超 | Tottenham – Bournemouth | 2789157 | 36* | 1.0 / 0.95 / 0.85 |
| 2570066160 | 2025-08-30T14:00:00+00:00 | 英超 | Wolverhampton – Everton | 2789158 | 36* | 1.0 / 0.85 / 0.95 |
| 3035319913 | 2025-08-30T14:00:00+00:00 | 英超 | Man Utd – Burnley | 2789154 | 36* | 3.5 / 0.9 / 0.9 |
| 3954366819 | 2025-08-30T14:00:00+00:00 | 英超 | Sunderland – Brentford | 2789156 | 36* | 0.5 / 0.85 / 0.95 |
| 61342093 | 2025-08-30T16:30:00+00:00 | 英超 | Leeds – Newcastle | 2789152 | 36* | -0.5 / 1.0 / 0.8 |
| 253240906 | 2025-08-31T13:00:00+00:00 | 英超 | Brighton – Man City | 2789150 | 36* | -1.5 / 1.0 / 0.8 |
| 3661882695 | 2025-08-31T13:00:00+00:00 | 英超 | Nottm Forest – West Ham | 2789155 | 36* | 2.0 / 1.0 / 0.8 |
| 3747110281 | 2025-08-31T15:30:00+00:00 | 英超 | Liverpool – Arsenal | 2789153 | 36* | 0.5 / 0.9 / 0.9 |
| 2952065347 | 2025-08-31T18:00:00+00:00 | 英超 | Aston Villa – Crystal Palace | 2789149 | 36* | 2.5 / 0.9 / 0.9 |
| 3297079346 | 2025-09-13T11:30:00+00:00 | 英超 | Arsenal – Nottm Forest | 2789159 | 36* | 4.0 / 0.95 / 0.85 |
| 800224494 | 2025-09-13T14:00:00+00:00 | 英超 | Fulham – Leeds | 2789165 | 36* | 1.5 / 0.82 / 0.98 |
| 1665782394 | 2025-09-13T14:00:00+00:00 | 英超 | Everton – Aston Villa | 2789164 | 36* | 0.0 / 1.0 / 0.8 |
| 2456049794 | 2025-09-13T14:00:00+00:00 | 英超 | Newcastle – Wolverhampton | 2789167 | 36* | 4.0 / 0.98 / 0.82 |
| 2863708044 | 2025-09-13T14:00:00+00:00 | 英超 | Bournemouth – Brighton | 2789160 | 36* | 1.0 / 0.95 / 0.85 |
| 3947037355 | 2025-09-13T14:00:00+00:00 | 英超 | Crystal Palace – Sunderland | 2789163 | 36* | 2.5 / 0.95 / 0.85 |
| 228461249 | 2025-09-13T16:30:00+00:00 | 英超 | West Ham – Tottenham | 2789168 | 36* | 0.0 / 0.82 / 0.98 |
| 2132206022 | 2025-09-13T19:00:00+00:00 | 英超 | Brentford – Chelsea | 2789161 | 36* | -2.0 / 0.85 / 0.95 |
| 4173684416 | 2025-09-14T13:00:00+00:00 | 英超 | Burnley – Liverpool | 2789162 | 36* | -3.5 / 0.8 / 1.0 |
| 2611768663 | 2025-09-14T15:30:00+00:00 | 英超 | Man City – Man Utd | 2789166 | 36* | 3.0 / 0.88 / 0.93 |
| 2891936319 | 2025-09-20T11:30:00+00:00 | 英超 | Liverpool – Everton | 2789174 | 36* | 3.5 / 0.95 / 0.85 |
| 559820863 | 2025-09-20T14:00:00+00:00 | 英超 | West Ham – Crystal Palace | 2789177 | 36* | 0.0 / 0.82 / 0.98 |
| 698647866 | 2025-09-20T14:00:00+00:00 | 英超 | Wolverhampton – Leeds | 2789178 | Crow* | 0.25 / 0.94 / 0.88 |
| 1879368634 | 2025-09-20T14:00:00+00:00 | 英超 | Burnley – Nottm Forest | 2789172 | 36* | 0.0 / 1.0 / 0.8 |
| 3380333362 | 2025-09-20T14:00:00+00:00 | 英超 | Brighton – Tottenham | 2789171 | 36* | 0.5 / 0.95 / 0.85 |
| 2903857305 | 2025-09-20T16:30:00+00:00 | 英超 | Man Utd – Chelsea | 2789175 | 36* | 0.0 / 1.0 / 0.8 |
| 3589959125 | 2025-09-20T19:00:00+00:00 | 英超 | Fulham – Brentford | 2789173 | 36* | 2.5 / 1.0 / 0.8 |
| 2636681717 | 2025-09-21T13:00:00+00:00 | 英超 | Sunderland – Aston Villa | 2789176 | 36* | -1.0 / 0.82 / 0.98 |
| 3858490878 | 2025-09-21T13:00:00+00:00 | 英超 | Bournemouth – Newcastle | 2789170 | 36* | 1.0 / 0.85 / 0.95 |
| 1913916223 | 2025-09-21T15:30:00+00:00 | 英超 | Arsenal – Man City | 2789169 | 36* | 1.0 / 0.85 / 0.95 |
| 1370208235 | 2025-09-27T11:30:00+00:00 | 英超 | Brentford – Man Utd | 2789180 | Crow* | 0.0 / 1.07 / 0.75 |
| 1097495251 | 2025-09-27T14:00:00+00:00 | 英超 | Chelsea – Brighton | 2789181 | Crow* | 1.75 / 0.91 / 0.91 |
| 1913333226 | 2025-09-27T14:00:00+00:00 | 英超 | Man City – Burnley | 2789185 | Crow* | 5.0 / 0.89 / 0.93 |
| 2219873332 | 2025-09-27T14:00:00+00:00 | 英超 | Crystal Palace – Liverpool | 2789182 | Crow* | -1.75 / 0.87 / 0.95 |
| 3074685799 | 2025-09-27T14:00:00+00:00 | 英超 | Leeds – Bournemouth | 2789184 | Crow* | -0.25 / 0.91 / 0.91 |
| 4020713093 | 2025-09-27T16:30:00+00:00 | 英超 | Nottm Forest – Sunderland | 2789187 | Crow* | 1.5 / 0.8 / 1.02 |
| 3595529324 | 2025-09-27T19:00:00+00:00 | 英超 | Tottenham – Wolverhampton | 2789188 | Crow* | 3.0 / 0.95 / 0.87 |
| 3113986657 | 2025-09-28T13:00:00+00:00 | 英超 | Aston Villa – Fulham | 2789179 | Crow* | 1.25 / 0.92 / 0.9 |
| 3868887401 | 2025-09-28T15:30:00+00:00 | 英超 | Newcastle – Arsenal | 2789186 | Crow* | -1.0 / 0.95 / 0.87 |
| 230990253 | 2025-09-29T19:00:00+00:00 | 英超 | Everton – West Ham | 2789183 | Crow* | 1.75 / 0.9 / 0.92 |
| 1817668463 | 2025-10-03T19:00:00+00:00 | 英超 | Bournemouth – Fulham | 2789191 | Crow* | 1.75 / 0.97 / 0.85 |
| 3286755892 | 2025-10-04T11:30:00+00:00 | 英超 | Leeds – Tottenham | 2789195 | Crow* | 0.5 / 0.94 / 0.88 |
| 405048446 | 2025-10-04T14:00:00+00:00 | 英超 | Arsenal – West Ham | 2789189 | Crow* | 5.0 / 0.91 / 0.91 |
| 3164216748 | 2025-10-04T14:00:00+00:00 | 英超 | Man Utd – Sunderland | 2789196 | Crow* | 2.5 / 0.82 / 1.0 |
| 35500874 | 2025-10-04T16:30:00+00:00 | 英超 | Chelsea – Liverpool | 2789193 | Crow* | 0.25 / 0.91 / 0.91 |
| 1478639212 | 2025-10-05T13:00:00+00:00 | 英超 | Aston Villa – Burnley | 2789190 | Crow* | 2.75 / 0.88 / 0.94 |
| 1524298592 | 2025-10-05T13:00:00+00:00 | 英超 | Newcastle – Nottm Forest | 2789197 | Crow* | 2.5 / 0.82 / 1.0 |
| 1645632960 | 2025-10-05T13:00:00+00:00 | 英超 | Everton – Crystal Palace | 2789194 | Crow* | 0.75 / 0.85 / 0.97 |
| 3017293122 | 2025-10-05T13:00:00+00:00 | 英超 | Wolverhampton – Brighton | 2789198 | Crow* | -0.75 / 0.9 / 0.92 |
| 2764129164 | 2025-10-05T15:30:00+00:00 | 英超 | Brentford – Man City | 2789192 | Crow* | -2.5 / 0.9 / 0.92 |
| 1606400652 | 2025-10-18T11:30:00+00:00 | 英超 | Nottm Forest – Chelsea | 2789205 | 36* | -1.0 / 0.85 / 0.95 |
| 126857358 | 2025-10-18T14:00:00+00:00 | 英超 | Man City – Everton | 2789204 | 36* | 4.0 / 0.85 / 0.95 |
| 459329627 | 2025-10-18T14:00:00+00:00 | 英超 | Crystal Palace – Bournemouth | 2789201 | 36* | -0.5 / 0.82 / 0.98 |
| 2002519065 | 2025-10-18T14:00:00+00:00 | 英超 | Sunderland – Wolverhampton | 2789206 | 36* | 1.5 / 0.85 / 0.95 |
| 2364859570 | 2025-10-18T14:00:00+00:00 | 英超 | Burnley – Leeds | 2789200 | 36* | -0.5 / 0.98 / 0.82 |
| 3326577661 | 2025-10-18T14:00:00+00:00 | 英超 | Brighton – Newcastle | 2789199 | 36* | 0.5 / 0.85 / 0.95 |
| 2043243976 | 2025-10-18T16:30:00+00:00 | 英超 | Fulham – Arsenal | 2789202 | 36* | -2.0 / 0.9 / 0.9 |
| 3724355167 | 2025-10-19T13:00:00+00:00 | 英超 | Tottenham – Aston Villa | 2789207 | 36* | 0.5 / 0.85 / 0.95 |
| 3102731894 | 2025-10-19T15:30:00+00:00 | 英超 | Liverpool – Man Utd | 2789203 | 36* | 2.0 / 0.85 / 0.95 |
| 259739170 | 2025-10-20T19:00:00+00:00 | 英超 | West Ham – Brentford | 2789208 | 36* | 0.0 / 0.8 / 1.0 |
| 3788107532 | 2025-10-24T19:00:00+00:00 | 英超 | Leeds – West Ham | 2789215 | 36* | 2.5 / 0.9 / 0.9 |
| 1545416461 | 2025-10-25T14:00:00+00:00 | 英超 | Chelsea – Sunderland | 2789213 | 36* | 3.0 / 1.0 / 0.8 |
| 2581555499 | 2025-10-25T14:00:00+00:00 | 英超 | Newcastle – Fulham | 2789217 | 36* | 2.5 / 0.95 / 0.85 |
| 923057497 | 2025-10-25T16:30:00+00:00 | 英超 | Man Utd – Brighton | 2789216 | 36* | 1.0 / 1.0 / 0.8 |
| 2359529149 | 2025-10-25T19:00:00+00:00 | 英超 | Brentford – Liverpool | 2789212 | 36* | -1.5 / 0.9 / 0.9 |
| 256857496 | 2025-10-26T14:00:00+00:00 | 英超 | Arsenal – Crystal Palace | 2789209 | 36* | 4.0 / 0.9 / 0.9 |
| 1309928618 | 2025-10-26T14:00:00+00:00 | 英超 | Aston Villa – Man City | 2789210 | 36* | -1.0 / 0.85 / 0.95 |
| 3480597624 | 2025-10-26T14:00:00+00:00 | 英超 | Bournemouth – Nottm Forest | 2789211 | 36* | 2.5 / 0.95 / 0.85 |
| 3672798800 | 2025-10-26T14:00:00+00:00 | 英超 | Wolverhampton – Burnley | 2789218 | 36* | 1.5 / 0.9 / 0.9 |
| 566526672 | 2025-10-26T16:30:00+00:00 | 英超 | Everton – Tottenham | 2789214 | 36* | 0.0 / 0.95 / 0.85 |
| 522843702 | 2025-11-01T15:00:00+00:00 | 英超 | Burnley – Arsenal | 2789220 | Crow* | -4.5 / 0.96 / 0.86 |
| 2136579365 | 2025-11-01T15:00:00+00:00 | 英超 | Nottm Forest – Man Utd | 2789225 | Crow* | -0.5 / 0.85 / 0.97 |
| 2328982717 | 2025-11-01T15:00:00+00:00 | 英超 | Brighton – Leeds | 2789219 | Crow* | 0.5 / 0.86 / 0.96 |
| 2336803179 | 2025-11-01T15:00:00+00:00 | 英超 | Crystal Palace – Brentford | 2789221 | Crow* | 0.75 / 0.88 / 0.94 |
| 3321200516 | 2025-11-01T15:00:00+00:00 | 英超 | Fulham – Wolverhampton | 2789222 | Crow* | 1.5 / 0.87 / 0.95 |
| 251454631 | 2025-11-01T17:30:00+00:00 | 英超 | Tottenham – Chelsea | 2789227 | Crow* | 0.0 / 0.85 / 0.97 |
| 2750966147 | 2025-11-01T20:00:00+00:00 | 英超 | Liverpool – Aston Villa | 2789223 | Crow* | 2.5 / 0.99 / 0.83 |
| 2502810259 | 2025-11-02T14:00:00+00:00 | 英超 | West Ham – Newcastle | 2789228 | Crow* | -1.5 / 0.98 / 0.84 |
| 3829391192 | 2025-11-02T16:30:00+00:00 | 英超 | Man City – Bournemouth | 2789224 | Crow* | 2.75 / 0.9 / 0.92 |
| 3308154322 | 2025-11-03T20:00:00+00:00 | 英超 | Sunderland – Everton | 2789226 | Crow* | 0.0 / 0.93 / 0.89 |
| 3737859599 | 2025-11-08T12:30:00+00:00 | 英超 | Tottenham – Man Utd | 2789237 | Crow* | 0.5 / 0.91 / 0.91 |
| 367422325 | 2025-11-08T15:00:00+00:00 | 英超 | Everton – Fulham | 2789233 | Crow* | 0.25 / 0.86 / 0.96 |
| 3648471053 | 2025-11-08T15:00:00+00:00 | 英超 | West Ham – Burnley | 2789238 | Crow* | 1.5 / 0.87 / 0.95 |
| 3995311418 | 2025-11-08T17:30:00+00:00 | 英超 | Sunderland – Arsenal | 2789236 | Crow* | -3.0 / 0.96 / 0.86 |
| 634845652 | 2025-11-08T20:00:00+00:00 | 英超 | Chelsea – Wolverhampton | 2789231 | Crow* | 4.0 / 0.94 / 0.88 |
| 66484090 | 2025-11-09T14:00:00+00:00 | 英超 | Crystal Palace – Brighton | 2789232 | Crow* | 0.25 / 0.91 / 0.91 |
| 641485424 | 2025-11-09T14:00:00+00:00 | 英超 | Aston Villa – Bournemouth | 2789229 | Crow* | 0.75 / 0.92 / 0.9 |
| 1521980368 | 2025-11-09T14:00:00+00:00 | 英超 | Brentford – Newcastle | 2789230 | Crow* | -0.25 / 0.91 / 0.91 |
| 3962325565 | 2025-11-09T14:00:00+00:00 | 英超 | Nottm Forest – Leeds | 2789235 | Crow* | 0.5 / 0.94 / 0.88 |
| 2752193861 | 2025-11-09T16:30:00+00:00 | 英超 | Man City – Liverpool | 2789234 | Crow* | 1.5 / 0.82 / 1.0 |
| 1812720188 | 2025-11-22T12:30:00+00:00 | 英超 | Burnley – Chelsea | 2789242 | Crow* | -2.5 / 1.02 / 0.8 |
| 426605254 | 2025-11-22T15:00:00+00:00 | 英超 | Brighton – Brentford | 2789241 | Crow* | 1.5 / 0.92 / 0.9 |
| 966003832 | 2025-11-22T15:00:00+00:00 | 英超 | Fulham – Sunderland | 2789243 | Crow* | 1.75 / 0.82 / 1.0 |
| 2067128406 | 2025-11-22T15:00:00+00:00 | 英超 | Liverpool – Nottm Forest | 2789245 | Crow* | 3.5 / 0.97 / 0.85 |
| 2359897519 | 2025-11-22T15:00:00+00:00 | 英超 | Bournemouth – West Ham | 2789240 | Crow* | 2.75 / 0.8 / 1.02 |
| 3597090635 | 2025-11-22T15:00:00+00:00 | 英超 | Wolverhampton – Crystal Palace | 2789248 | Crow* | -0.5 / 0.92 / 0.9 |
| 3917645410 | 2025-11-22T17:30:00+00:00 | 英超 | Newcastle – Man City | 2789247 | Crow* | -0.75 / 0.97 / 0.85 |
| 4113080398 | 2025-11-23T14:00:00+00:00 | 英超 | Leeds – Aston Villa | 2789244 | Crow* | 0.5 / 0.92 / 0.9 |
| 2926836448 | 2025-11-23T16:30:00+00:00 | 英超 | Arsenal – Tottenham | 2789239 | Crow* | 3.75 / 0.97 / 0.85 |
| 2443355123 | 2025-11-24T20:00:00+00:00 | 英超 | Man Utd – Everton | 2789246 | Crow* | 2.0 / 0.88 / 0.94 |
| 1592419180 | 2025-11-29T15:00:00+00:00 | 英超 | Sunderland – Bournemouth | 2789256 | Crow* | -1.0 / 0.91 / 0.91 |
| 3644436315 | 2025-11-29T15:00:00+00:00 | 英超 | Brentford – Burnley | 2789250 | Crow* | 3.25 / 0.87 / 0.95 |
| 3940098189 | 2025-11-29T15:00:00+00:00 | 英超 | Man City – Leeds | 2789254 | Crow* | 3.75 / 0.82 / 1.0 |
| 3410162295 | 2025-11-29T17:30:00+00:00 | 英超 | Everton – Newcastle | 2789253 | Crow* | -0.25 / 0.8 / 1.02 |
| 1993861540 | 2025-11-29T20:00:00+00:00 | 英超 | Tottenham – Fulham | 2789257 | Crow* | 1.0 / 0.92 / 0.9 |
| 1508703355 | 2025-11-30T12:00:00+00:00 | 英超 | Crystal Palace – Man Utd | 2789252 | Crow* | 0.5 / 0.96 / 0.86 |
| 1100025741 | 2025-11-30T14:05:00+00:00 | 英超 | West Ham – Liverpool | 2789258 | Crow* | -2.25 / 0.91 / 0.91 |
| 2281141053 | 2025-11-30T14:05:00+00:00 | 英超 | Nottm Forest – Brighton | 2789255 | Crow* | 0.25 / 0.86 / 0.96 |
| 3877909439 | 2025-11-30T14:05:00+00:00 | 英超 | Aston Villa – Wolverhampton | 2789249 | Crow* | 3.0 / 0.85 / 0.97 |
| 741618747 | 2025-11-30T16:30:00+00:00 | 英超 | Chelsea – Arsenal | 2789251 | Crow* | -0.25 / 0.96 / 0.86 |
| 995157494 | 2025-12-02T19:30:00+00:00 | 英超 | Fulham – Man City | 2789263 | Crow* | -2.0 / 0.95 / 0.87 |
| 2868236882 | 2025-12-02T19:30:00+00:00 | 英超 | Bournemouth – Everton | 2789260 | Crow* | 1.75 / 0.82 / 1.0 |
| 3093838622 | 2025-12-02T20:15:00+00:00 | 英超 | Newcastle – Tottenham | 2789267 | Crow* | 2.0 / 0.95 / 0.87 |
| 333031598 | 2025-12-03T19:30:00+00:00 | 英超 | Burnley – Crystal Palace | 2789262 | Crow* | -1.25 / 0.95 / 0.87 |
| 2872531614 | 2025-12-03T19:30:00+00:00 | 英超 | Wolverhampton – Nottm Forest | 2789268 | Crow* | -0.5 / 0.9 / 0.92 |
| 2965786616 | 2025-12-03T19:30:00+00:00 | 英超 | Brighton – Aston Villa | 2789261 | Crow* | 0.5 / 0.86 / 0.96 |
| 4103425008 | 2025-12-03T19:30:00+00:00 | 英超 | Arsenal – Brentford | 2789259 | Crow* | 4.0 / 0.94 / 0.88 |
| 1097053241 | 2025-12-03T20:15:00+00:00 | 英超 | Leeds – Chelsea | 2789264 | Crow* | -0.75 / 0.95 / 0.87 |
| 3501169629 | 2025-12-03T20:15:00+00:00 | 英超 | Liverpool – Sunderland | 2789265 | Crow* | 3.25 / 0.9 / 0.92 |
| 492295706 | 2025-12-04T20:00:00+00:00 | 英超 | Man Utd – West Ham | 2789266 | Crow* | 2.75 / 0.89 / 0.93 |
| 3040545505 | 2025-12-06T12:30:00+00:00 | 英超 | Aston Villa – Arsenal | 2789269 | Crow* | -1.5 / 0.85 / 0.97 |
| 425554986 | 2025-12-06T15:00:00+00:00 | 英超 | Bournemouth – Chelsea | 2789270 | Crow* | 0.0 / 0.97 / 0.85 |
| 850963465 | 2025-12-06T15:00:00+00:00 | 英超 | Tottenham – Brentford | 2789277 | Crow* | 1.25 / 0.92 / 0.9 |
| 1271582182 | 2025-12-06T15:00:00+00:00 | 英超 | Newcastle – Burnley | 2789276 | Crow* | 4.0 / 0.91 / 0.91 |
| 2518873311 | 2025-12-06T15:00:00+00:00 | 英超 | Everton – Nottm Forest | 2789272 | Crow* | 0.75 / 0.92 / 0.9 |
| 3032709435 | 2025-12-06T15:00:00+00:00 | 英超 | Man City – Sunderland | 2789275 | Crow* | 4.75 / 0.9 / 0.92 |
| 210923620 | 2025-12-06T17:30:00+00:00 | 英超 | Leeds – Liverpool | 2789274 | Crow* | -1.0 / 0.85 / 0.97 |
| 3581057220 | 2025-12-07T14:00:00+00:00 | 英超 | Brighton – West Ham | 2789271 | Crow* | 2.5 / 0.9 / 0.92 |
| 2626031802 | 2025-12-07T16:30:00+00:00 | 英超 | Fulham – Crystal Palace | 2789273 | Crow* | 1.0 / 0.92 / 0.9 |
| 2584570299 | 2025-12-08T20:00:00+00:00 | 英超 | Wolverhampton – Man Utd | 2789278 | Crow* | -1.5 / 0.85 / 0.97 |
| 1910144540 | 2025-12-13T15:00:00+00:00 | 英超 | Liverpool – Brighton | 2789284 | 36* | 1.5 / 0.82 / 0.98 |
| 3322403597 | 2025-12-13T15:00:00+00:00 | 英超 | Chelsea – Everton | 2789282 | 36* | 3.0 / 0.85 / 0.95 |
| 381418326 | 2025-12-13T17:30:00+00:00 | 英超 | Burnley – Fulham | 2789281 | 36* | -1.5 / 0.85 / 0.95 |
| 2282925010 | 2025-12-13T20:00:00+00:00 | 英超 | Arsenal – Wolverhampton | 2789279 | 36* | 5.5 / 0.82 / 0.98 |
| 2509822706 | 2025-12-14T14:00:00+00:00 | 英超 | West Ham – Aston Villa | 2789288 | 36* | -1.0 / 0.9 / 0.9 |
| 2696612280 | 2025-12-14T14:00:00+00:00 | 英超 | Nottm Forest – Tottenham | 2789286 | 36* | 0.5 / 0.9 / 0.9 |
| 2955341122 | 2025-12-14T14:00:00+00:00 | 英超 | Sunderland – Newcastle | 2789287 | 36* | -0.5 / 0.9 / 0.9 |
| 3406994650 | 2025-12-14T14:00:00+00:00 | 英超 | Crystal Palace – Man City | 2789283 | 36* | -1.5 / 0.98 / 0.82 |
| 909360986 | 2025-12-14T16:30:00+00:00 | 英超 | Brentford – Leeds | 2789280 | 36* | 0.5 / 0.82 / 0.98 |
| 1565607158 | 2025-12-15T20:00:00+00:00 | 英超 | Man Utd – Bournemouth | 2789285 | 36* | 0.5 / 0.82 / 0.98 |
| 3571344190 | 2025-12-20T12:30:00+00:00 | 英超 | Newcastle – Chelsea | 2789296 | Crow* | 0.25 / 0.97 / 0.85 |
| 753951236 | 2025-12-20T15:00:00+00:00 | 英超 | Bournemouth – Burnley | 2789290 | Crow* | 3.0 / 0.8 / 1.02 |
| 1267660132 | 2025-12-20T15:00:00+00:00 | 英超 | Wolverhampton – Brentford | 2789298 | Crow* | -1.0 / 0.9 / 0.92 |
| 1891416578 | 2025-12-20T15:00:00+00:00 | 英超 | Brighton – Sunderland | 2789291 | Crow* | 2.0 / 0.82 / 1.0 |
| 2830264614 | 2025-12-20T15:00:00+00:00 | 英超 | Man City – West Ham | 2789295 | Crow* | 4.75 / 0.87 / 0.95 |
| 2651306385 | 2025-12-20T17:30:00+00:00 | 英超 | Tottenham – Liverpool | 2789297 | Crow* | -0.5 / 0.91 / 0.91 |
| 113031839 | 2025-12-20T20:00:00+00:00 | 英超 | Leeds – Crystal Palace | 2789294 | Crow* | 0.5 / 0.85 / 0.97 |
| 2526998293 | 2025-12-20T20:00:00+00:00 | 英超 | Everton – Arsenal | 2789292 | Crow* | -2.25 / 0.94 / 0.88 |
| 3122739726 | 2025-12-21T16:30:00+00:00 | 英超 | Aston Villa – Man Utd | 2789289 | Crow* | 1.0 / 0.85 / 0.97 |
| 2917860087 | 2025-12-22T20:00:00+00:00 | 英超 | Fulham – Nottm Forest | 2789293 | Crow* | 1.0 / 0.87 / 0.95 |
| 1399792536 | 2025-12-26T20:00:00+00:00 | 英超 | Man Utd – Newcastle | 2789305 | Crow* | 1.0 / 1.07 / 0.75 |
| 1663965564 | 2025-12-27T12:30:00+00:00 | 英超 | Nottm Forest – Man City | 2789306 | Crow* | -2.0 / 0.8 / 1.02 |
| 476309936 | 2025-12-27T15:00:00+00:00 | 英超 | Arsenal – Brighton | 2789299 | Crow* | 3.0 / 0.83 / 0.99 |
| 2543137186 | 2025-12-27T15:00:00+00:00 | 英超 | Burnley – Everton | 2789301 | Crow* | -0.75 / 0.9 / 0.92 |
| 3609605845 | 2025-12-27T15:00:00+00:00 | 英超 | West Ham – Fulham | 2789308 | Crow* | -0.25 / 0.88 / 0.94 |
| 3699593683 | 2025-12-27T15:00:00+00:00 | 英超 | Brentford – Bournemouth | 2789300 | Crow* | 0.25 / 0.89 / 0.93 |
| 4092020255 | 2025-12-27T15:00:00+00:00 | 英超 | Liverpool – Wolverhampton | 2789304 | Crow* | 4.5 / 0.82 / 1.0 |
| 1614834528 | 2025-12-27T17:30:00+00:00 | 英超 | Chelsea – Aston Villa | 2789302 | Crow* | 2.0 / 0.91 / 0.91 |
| 2772873879 | 2025-12-28T14:00:00+00:00 | 英超 | Sunderland – Leeds | 2789307 | Crow* | 0.25 / 0.97 / 0.85 |
| 585840188 | 2025-12-28T16:30:00+00:00 | 英超 | Crystal Palace – Tottenham | 2789303 | Crow* | 0.75 / 0.92 / 0.9 |
| 511998594 | 2025-12-30T19:30:00+00:00 | 英超 | Chelsea – Bournemouth | 2789312 | Crow* | 2.0 / 0.91 / 0.91 |
| 1386653124 | 2025-12-30T19:30:00+00:00 | 英超 | West Ham – Brighton | 2789318 | Crow* | -1.0 / 0.85 / 0.97 |
| 2047824168 | 2025-12-30T19:30:00+00:00 | 英超 | Burnley – Newcastle | 2789311 | Crow* | -1.75 / 0.91 / 0.91 |
| 2406140234 | 2025-12-30T19:30:00+00:00 | 英超 | Nottm Forest – Everton | 2789316 | Crow* | 1.5 / 0.97 / 0.85 |
| 420148215 | 2025-12-30T20:15:00+00:00 | 英超 | Arsenal – Aston Villa | 2789309 | Crow* | 3.25 / 0.91 / 0.91 |
| 2945697389 | 2025-12-30T20:15:00+00:00 | 英超 | Man Utd – Wolverhampton | 2789315 | Crow* | 3.0 / 0.82 / 1.0 |
| 1586637013 | 2026-01-01T17:30:00+00:00 | 英超 | Crystal Palace – Fulham | 2789313 | Crow* | 0.5 / 0.84 / 0.98 |
| 3390299135 | 2026-01-01T17:30:00+00:00 | 英超 | Liverpool – Leeds | 2789314 | Crow* | 2.25 / 0.85 / 0.97 |
| 1028205887 | 2026-01-01T20:00:00+00:00 | 英超 | Brentford – Tottenham | 2789310 | Crow* | 0.5 / 1.02 / 0.8 |
| 2180657791 | 2026-01-01T20:00:00+00:00 | 英超 | Sunderland – Man City | 2789317 | Crow* | -3.0 / 0.85 / 0.97 |
| 2527655503 | 2026-01-03T12:30:00+00:00 | 英超 | Aston Villa – Nottm Forest | 2789319 | Crow* | 1.25 / 0.92 / 0.9 |
| 3512124164 | 2026-01-03T15:00:00+00:00 | 英超 | Brighton – Burnley | 2789321 | Crow* | 2.75 / 0.8 / 1.02 |
| 4163438224 | 2026-01-03T15:00:00+00:00 | 英超 | Wolverhampton – West Ham | 2789328 | Crow* | 0.25 / 0.96 / 0.86 |
| 717137425 | 2026-01-03T17:30:00+00:00 | 英超 | Bournemouth – Arsenal | 2789320 | Crow* | -1.75 / 0.96 / 0.86 |
| 2537738657 | 2026-01-04T12:30:00+00:00 | 英超 | Leeds – Man Utd | 2789324 | Crow* | 0.75 / 0.96 / 0.86 |
| 416095788 | 2026-01-04T15:00:00+00:00 | 英超 | Newcastle – Crystal Palace | 2789326 | Crow* | 2.0 / 0.91 / 0.91 |
| 1426071823 | 2026-01-04T15:00:00+00:00 | 英超 | Tottenham – Sunderland | 2789327 | Crow* | 1.5 / 0.92 / 0.9 |
| 1889945319 | 2026-01-04T15:00:00+00:00 | 英超 | Everton – Brentford | 2789322 | Crow* | 0.5 / 0.91 / 0.91 |
| 700699476 | 2026-01-04T15:15:00+00:00 | 英超 | Fulham – Liverpool | 2789323 | Crow* | -0.75 / 0.9 / 0.92 |
| 641194005 | 2026-01-04T17:30:00+00:00 | 英超 | Man City – Chelsea | 2789325 | Crow* | 2.0 / 0.8 / 1.02 |
| 915780756 | 2026-01-06T20:00:00+00:00 | 英超 | West Ham – Nottm Forest | 2789338 | Crow* | -0.75 / 0.97 / 0.85 |
| 7867092 | 2026-01-07T19:30:00+00:00 | 英超 | Crystal Palace – Aston Villa | 2789333 | Crow* | -0.25 / 0.92 / 0.9 |
| 1688545012 | 2026-01-07T19:30:00+00:00 | 英超 | Fulham – Chelsea | 2789335 | Crow* | -0.5 / 0.95 / 0.87 |
| 2050957703 | 2026-01-07T19:30:00+00:00 | 英超 | Brentford – Sunderland | 2789331 | Crow* | 1.5 / 0.97 / 0.85 |
| 2681320240 | 2026-01-07T19:30:00+00:00 | 英超 | Everton – Wolverhampton | 2789334 | Crow* | 2.0 / 0.85 / 0.97 |
| 2931146663 | 2026-01-07T19:30:00+00:00 | 英超 | Bournemouth – Tottenham | 2789330 | Crow* | 1.5 / 0.91 / 0.91 |
| 3182222762 | 2026-01-07T19:30:00+00:00 | 英超 | Man City – Brighton | 2789336 | Crow* | 3.0 / 0.8 / 1.02 |
| 2648009686 | 2026-01-07T20:15:00+00:00 | 英超 | Burnley – Man Utd | 2789332 | Crow* | -1.5 / 0.85 / 0.97 |
| 3041156237 | 2026-01-07T20:15:00+00:00 | 英超 | Newcastle – Leeds | 2789337 | Crow* | 1.75 / 0.85 / 0.97 |
| 3250063082 | 2026-01-08T20:00:00+00:00 | 英超 | Arsenal – Liverpool | 2789329 | Crow* | 2.25 / 0.88 / 0.94 |
| 2166170329 | 2026-01-17T12:30:00+00:00 | 英超 | Man Utd – Man City | 2789344 | Crow* | -1.5 / 0.82 / 1.0 |
| 607056590 | 2026-01-17T15:00:00+00:00 | 英超 | Tottenham – West Ham | 2789347 | Crow* | 2.0 / 0.91 / 0.91 |
| 2706846717 | 2026-01-17T15:00:00+00:00 | 英超 | Chelsea – Brentford | 2789341 | Crow* | 2.75 / 0.93 / 0.89 |
| 3308065161 | 2026-01-17T15:00:00+00:00 | 英超 | Liverpool – Burnley | 2789343 | Crow* | 4.5 / 0.95 / 0.87 |
| 3440667899 | 2026-01-17T15:00:00+00:00 | 英超 | Leeds – Fulham | 2789342 | Crow* | 1.5 / 0.97 / 0.85 |
| 3993285999 | 2026-01-17T15:00:00+00:00 | 英超 | Sunderland – Crystal Palace | 2789346 | Crow* | 0.75 / 0.91 / 0.91 |
| 1066113014 | 2026-01-17T17:30:00+00:00 | 英超 | Nottm Forest – Arsenal | 2789345 | Crow* | -2.0 / 0.91 / 0.91 |
| 3926742031 | 2026-01-18T14:00:00+00:00 | 英超 | Wolverhampton – Newcastle | 2789348 | Crow* | -1.75 / 0.92 / 0.9 |
| 1193724744 | 2026-01-18T16:30:00+00:00 | 英超 | Aston Villa – Everton | 2789339 | Crow* | 2.5 / 0.94 / 0.88 |
| 2003018449 | 2026-01-19T20:00:00+00:00 | 英超 | Brighton – Bournemouth | 2789340 | Crow* | 1.0 / 0.9 / 0.92 |
| 1244032491 | 2026-01-24T12:30:00+00:00 | 英超 | West Ham – Sunderland | 2789358 | Crow* | 0.5 / 0.88 / 0.94 |
| 985607111 | 2026-01-24T15:00:00+00:00 | 英超 | Fulham – Brighton | 2789355 | Crow* | 0.5 / 0.91 / 0.91 |
| 1179459889 | 2026-01-24T15:00:00+00:00 | 英超 | Man City – Wolverhampton | 2789356 | Crow* | 5.25 / 0.97 / 0.85 |
| 1234019277 | 2026-01-24T15:00:00+00:00 | 英超 | Burnley – Tottenham | 2789352 | Crow* | -1.0 / 0.95 / 0.87 |
| 264555119 | 2026-01-24T17:30:00+00:00 | 英超 | Bournemouth – Liverpool | 2789350 | Crow* | -0.75 / 0.92 / 0.9 |
| 1790836598 | 2026-01-25T14:00:00+00:00 | 英超 | Newcastle – Aston Villa | 2789357 | Crow* | 1.5 / 0.97 / 0.85 |
| 1896827506 | 2026-01-25T14:00:00+00:00 | 英超 | Crystal Palace – Chelsea | 2789353 | Crow* | -0.75 / 0.94 / 0.88 |
| 2282033280 | 2026-01-25T14:00:00+00:00 | 英超 | Brentford – Nottm Forest | 2789351 | Crow* | 1.0 / 0.94 / 0.88 |
| 3724389931 | 2026-01-25T16:30:00+00:00 | 英超 | Arsenal – Man Utd | 2789349 | Crow* | 3.25 / 0.97 / 0.85 |
| 1430492799 | 2026-01-26T20:00:00+00:00 | 英超 | Everton – Leeds | 2789354 | Crow* | 0.0 / 0.96 / 0.86 |
| 1091986647 | 2026-01-31T15:00:00+00:00 | 英超 | Brighton – Everton | 2789360 | Crow* | 2.0 / 0.93 / 0.89 |
| 1633431805 | 2026-01-31T15:00:00+00:00 | 英超 | Leeds – Arsenal | 2789362 | Crow* | -2.0 / 0.92 / 0.9 |
| 2607432997 | 2026-01-31T15:00:00+00:00 | 英超 | Wolverhampton – Bournemouth | 2789368 | Crow* | -0.5 / 0.97 / 0.85 |
| 3515562514 | 2026-01-31T17:30:00+00:00 | 英超 | Chelsea – West Ham | 2789361 | Crow* | 3.25 / 0.88 / 0.94 |
| 785020723 | 2026-01-31T20:00:00+00:00 | 英超 | Liverpool – Newcastle | 2789363 | Crow* | 2.0 / 0.81 / 1.01 |
| 223763725 | 2026-02-01T14:00:00+00:00 | 英超 | Man Utd – Fulham | 2789364 | Crow* | 2.0 / 0.8 / 1.02 |
| 260386798 | 2026-02-01T14:00:00+00:00 | 英超 | Nottm Forest – Crystal Palace | 2789365 | Crow* | 1.5 / 0.98 / 0.84 |
| 4243342478 | 2026-02-01T14:00:00+00:00 | 英超 | Aston Villa – Brentford | 2789359 | Crow* | 1.75 / 0.97 / 0.85 |
| 522473649 | 2026-02-01T16:30:00+00:00 | 英超 | Tottenham – Man City | 2789367 | Crow* | -1.5 / 0.91 / 0.91 |
| 2490685258 | 2026-02-02T20:00:00+00:00 | 英超 | Sunderland – Burnley | 2789366 | Crow* | 1.75 / 0.96 / 0.86 |
| 4038626521 | 2026-02-06T20:00:00+00:00 | 英超 | Leeds – Nottm Forest | 2789374 | Crow* | 1.0 / 0.93 / 0.89 |
| 1594161580 | 2026-02-07T12:30:00+00:00 | 英超 | Man Utd – Tottenham | 2789376 | Crow* | 1.5 / 0.89 / 0.93 |
| 99948409 | 2026-02-07T15:00:00+00:00 | 英超 | Burnley – West Ham | 2789372 | Crow* | 0.0 / 0.94 / 0.88 |
| 3568551803 | 2026-02-07T15:00:00+00:00 | 英超 | Wolverhampton – Chelsea | 2789378 | Crow* | -1.5 / 0.98 / 0.84 |
| 3578773485 | 2026-02-07T15:00:00+00:00 | 英超 | Bournemouth – Aston Villa | 2789370 | Crow* | 0.25 / 0.92 / 0.9 |
| 4068520459 | 2026-02-07T15:00:00+00:00 | 英超 | Arsenal – Sunderland | 2789369 | Crow* | 4.5 / 0.85 / 0.97 |
| 4218306936 | 2026-02-07T15:00:00+00:00 | 英超 | Fulham – Everton | 2789373 | Crow* | 1.5 / 0.95 / 0.87 |
| 660164779 | 2026-02-07T17:30:00+00:00 | 英超 | Newcastle – Brentford | 2789377 | Crow* | 2.25 / 0.97 / 0.85 |
| 566954693 | 2026-02-08T14:00:00+00:00 | 英超 | Brighton – Crystal Palace | 2789371 | Crow* | 1.5 / 0.92 / 0.9 |
| 2688930354 | 2026-02-08T16:30:00+00:00 | 英超 | Liverpool – Man City | 2789375 | Crow* | 0.25 / 0.86 / 0.96 |
| 85273789 | 2026-02-10T19:30:00+00:00 | 英超 | Tottenham – Newcastle | 2789387 | Crow* | 0.0 / 0.89 / 0.93 |
| 517737191 | 2026-02-10T19:30:00+00:00 | 英超 | Chelsea – Leeds | 2789381 | Crow* | 2.25 / 0.88 / 0.94 |
| 964492183 | 2026-02-10T19:30:00+00:00 | 英超 | Everton – Bournemouth | 2789383 | Crow* | 0.5 / 0.91 / 0.91 |
| 946518557 | 2026-02-10T20:15:00+00:00 | 英超 | West Ham – Man Utd | 2789388 | Crow* | -1.25 / 0.92 / 0.9 |
| 843561757 | 2026-02-11T19:30:00+00:00 | 英超 | Nottm Forest – Wolverhampton | 2789385 | Crow* | 2.5 / 0.94 / 0.88 |
| 1482113832 | 2026-02-11T19:30:00+00:00 | 英超 | Aston Villa – Brighton | 2789379 | Crow* | 1.25 / 0.85 / 0.97 |
| 2176311772 | 2026-02-11T19:30:00+00:00 | 英超 | Man City – Fulham | 2789384 | Crow* | 4.0 / 1.0 / 0.82 |
| 2906582271 | 2026-02-11T19:30:00+00:00 | 英超 | Crystal Palace – Burnley | 2789382 | Crow* | 2.5 / 0.87 / 0.95 |
| 1092234992 | 2026-02-11T20:15:00+00:00 | 英超 | Sunderland – Liverpool | 2789386 | Crow* | -2.0 / 0.9 / 0.92 |
| 600450694 | 2026-02-12T20:00:00+00:00 | 英超 | Brentford – Arsenal | 2789380 | Crow* | -2.5 / 0.97 / 0.85 |
| 4183117043 | 2026-02-18T20:00:00+00:00 | 英超 | Wolverhampton – Arsenal | 2789438 | Crow* | -3.75 / 1.02 / 0.8 |
| 1441625333 | 2026-02-21T15:00:00+00:00 | 英超 | Brentford – Brighton | 2789390 | Crow* | 0.75 / 0.88 / 0.94 |
| 3793942493 | 2026-02-21T15:00:00+00:00 | 英超 | Aston Villa – Leeds | 2789389 | Crow* | 2.0 / 0.92 / 0.9 |
| 4098913335 | 2026-02-21T15:00:00+00:00 | 英超 | Chelsea – Burnley | 2789391 | Crow* | 4.25 / 0.91 / 0.91 |
| 544146672 | 2026-02-21T17:30:00+00:00 | 英超 | West Ham – Bournemouth | 2789398 | Crow* | 0.0 / 0.91 / 0.91 |
| 3241483179 | 2026-02-21T20:00:00+00:00 | 英超 | Man City – Newcastle | 2789394 | Crow* | 2.5 / 0.89 / 0.93 |
| 365040454 | 2026-02-22T14:00:00+00:00 | 英超 | Nottm Forest – Liverpool | 2789395 | Crow* | -0.75 / 0.97 / 0.85 |
| 1620555919 | 2026-02-22T14:00:00+00:00 | 英超 | Crystal Palace – Wolverhampton | 2789392 | Crow* | 2.5 / 0.97 / 0.85 |
| 2552109695 | 2026-02-22T14:00:00+00:00 | 英超 | Sunderland – Fulham | 2789396 | Crow* | 0.0 / 0.89 / 0.93 |
| 930576807 | 2026-02-22T16:30:00+00:00 | 英超 | Tottenham – Arsenal | 2789397 | Crow* | -2.25 / 1.02 / 0.8 |
| 1278455924 | 2026-02-23T20:00:00+00:00 | 英超 | Everton – Man Utd | 2789393 | Crow* | -0.5 / 0.88 / 0.94 |
| 4125516328 | 2026-02-27T20:00:00+00:00 | 英超 | Wolverhampton – Aston Villa | 2789408 | Crow* | -1.5 / 0.97 / 0.85 |
| 643158669 | 2026-02-28T12:30:00+00:00 | 英超 | Bournemouth – Sunderland | 2789400 | Crow* | 2.0 / 0.94 / 0.88 |
| 2367571543 | 2026-02-28T15:00:00+00:00 | 英超 | Burnley – Brentford | 2789402 | Crow* | -1.25 / 0.91 / 0.91 |
| 2656209518 | 2026-02-28T15:00:00+00:00 | 英超 | Liverpool – West Ham | 2789405 | Crow* | 3.5 / 0.87 / 0.95 |
| 3435581343 | 2026-02-28T15:00:00+00:00 | 英超 | Newcastle – Everton | 2789407 | Crow* | 2.5 / 0.99 / 0.83 |
| 1899246959 | 2026-02-28T17:30:00+00:00 | 英超 | Leeds – Man City | 2789404 | Crow* | -1.75 / 1.02 / 0.8 |
| 244999669 | 2026-03-01T14:00:00+00:00 | 英超 | Man Utd – Crystal Palace | 2789406 | Crow* | 1.75 / 0.94 / 0.88 |
| 379889033 | 2026-03-01T14:00:00+00:00 | 英超 | Fulham – Tottenham | 2789403 | Crow* | 1.25 / 0.87 / 0.95 |
| 2566786806 | 2026-03-01T14:00:00+00:00 | 英超 | Brighton – Nottm Forest | 2789401 | Crow* | 1.0 / 0.91 / 0.91 |
| 1472988861 | 2026-03-01T16:30:00+00:00 | 英超 | Arsenal – Chelsea | 2789399 | Crow* | 2.75 / 0.91 / 0.91 |
| 1220114841 | 2026-03-03T19:30:00+00:00 | 英超 | Everton – Burnley | 2789412 | Crow* | 2.0 / 0.8 / 1.02 |
| 1507318010 | 2026-03-03T19:30:00+00:00 | 英超 | Leeds – Sunderland | 2789414 | Crow* | 1.75 / 0.85 / 0.97 |
| 3984183500 | 2026-03-03T19:30:00+00:00 | 英超 | Bournemouth – Brentford | 2789410 | Crow* | 1.0 / 0.97 / 0.85 |
| 175743267 | 2026-03-03T20:15:00+00:00 | 英超 | Wolverhampton – Liverpool | 2789418 | Crow* | -2.75 / 0.92 / 0.9 |
| 441550631 | 2026-03-04T19:30:00+00:00 | 英超 | Aston Villa – Chelsea | 2789409 | Crow* | 0.25 / 0.86 / 0.96 |
| 1252941030 | 2026-03-04T19:30:00+00:00 | 英超 | Man City – Nottm Forest | 2789415 | Crow* | 3.5 / 0.95 / 0.87 |
| 2038963156 | 2026-03-04T19:30:00+00:00 | 英超 | Brighton – Arsenal | 2789411 | Crow* | -1.75 / 0.95 / 0.87 |
| 3679172334 | 2026-03-04T19:30:00+00:00 | 英超 | Fulham – West Ham | 2789413 | Crow* | 2.0 / 0.97 / 0.85 |
| 3405854328 | 2026-03-04T20:15:00+00:00 | 英超 | Newcastle – Man Utd | 2789416 | Crow* | 1.5 / 0.91 / 0.91 |
| 2555182345 | 2026-03-05T20:00:00+00:00 | 英超 | Tottenham – Crystal Palace | 2789417 | Crow* | 1.0 / 0.96 / 0.86 |
| 230614293 | 2026-03-14T15:00:00+00:00 | 英超 | Sunderland – Brighton | 2789427 | Crow* | -0.5 / 0.93 / 0.89 |
| 3468637135 | 2026-03-14T15:00:00+00:00 | 英超 | Burnley – Bournemouth | 2789421 | Crow* | -1.25 / 0.97 / 0.85 |
| 349494338 | 2026-03-14T17:30:00+00:00 | 英超 | Arsenal – Everton | 2789419 | Crow* | 4.0 / 0.95 / 0.87 |
| 1823076223 | 2026-03-14T17:30:00+00:00 | 英超 | Chelsea – Newcastle | 2789422 | Crow* | 1.5 / 0.94 / 0.88 |
| 1699292073 | 2026-03-14T20:00:00+00:00 | 英超 | West Ham – Man City | 2789428 | Crow* | -2.5 / 0.98 / 0.84 |
| 848268604 | 2026-03-15T14:00:00+00:00 | 英超 | Crystal Palace – Leeds | 2789423 | Crow* | 0.5 / 0.95 / 0.87 |
| 3458200706 | 2026-03-15T14:00:00+00:00 | 英超 | Nottm Forest – Fulham | 2789426 | Crow* | 1.0 / 0.92 / 0.9 |
| 3935428564 | 2026-03-15T14:00:00+00:00 | 英超 | Man Utd – Aston Villa | 2789425 | Crow* | 1.0 / 0.8 / 1.02 |
| 1734699945 | 2026-03-15T16:30:00+00:00 | 英超 | Liverpool – Tottenham | 2789424 | Crow* | 3.75 / 0.91 / 0.91 |
| 3534640107 | 2026-03-16T20:00:00+00:00 | 英超 | Brentford – Wolverhampton | 2789420 | Crow* | 2.75 / 0.88 / 0.94 |
| 2093152318 | 2026-03-20T20:00:00+00:00 | 英超 | Bournemouth – Man Utd | 2789430 | Crow* | 0.25 / 0.88 / 0.94 |
| 411757545 | 2026-03-21T12:30:00+00:00 | 英超 | Brighton – Liverpool | 2789431 | Crow* | -0.5 / 0.86 / 0.96 |
| 2480346270 | 2026-03-21T15:00:00+00:00 | 英超 | Fulham – Burnley | 2789433 | Crow* | 2.75 / 0.82 / 1.0 |
| 808675385 | 2026-03-21T17:30:00+00:00 | 英超 | Everton – Chelsea | 2789432 | Crow* | -0.75 / 1.02 / 0.8 |
| 656003051 | 2026-03-21T20:00:00+00:00 | 英超 | Leeds – Brentford | 2789434 | Crow* | 1.0 / 0.85 / 0.97 |
| 3078156626 | 2026-03-22T12:00:00+00:00 | 英超 | Newcastle – Sunderland | 2789436 | Crow* | 2.5 / 0.86 / 0.96 |
| 3766417452 | 2026-03-22T14:15:00+00:00 | 英超 | Tottenham – Nottm Forest | 2789437 | Crow* | 0.5 / 0.91 / 0.91 |
| 4233836944 | 2026-03-22T14:15:00+00:00 | 英超 | Aston Villa – West Ham | 2789429 | Crow* | 2.5 / 0.89 / 0.93 |
| 3316716923 | 2026-04-10T19:00:00+00:00 | 英超 | West Ham – Wolverhampton | 2789448 | Crow* | 1.5 / 0.8 / 1.02 |
| 380773178 | 2026-04-11T11:30:00+00:00 | 英超 | Arsenal – Bournemouth | 2789439 | Crow* | 3.5 / 0.92 / 0.9 |
| 452389073 | 2026-04-11T14:00:00+00:00 | 英超 | Brentford – Everton | 2789440 | Crow* | 1.0 / 0.88 / 0.94 |
| 1720921446 | 2026-04-11T14:00:00+00:00 | 英超 | Burnley – Brighton | 2789441 | Crow* | -1.25 / 0.95 / 0.87 |
| 812106879 | 2026-04-11T16:30:00+00:00 | 英超 | Liverpool – Fulham | 2789444 | Crow* | 2.75 / 0.9 / 0.92 |
| 706345322 | 2026-04-12T13:00:00+00:00 | 英超 | Nottm Forest – Aston Villa | 2789446 | Crow* | 0.5 / 0.89 / 0.93 |
| 2292912044 | 2026-04-12T13:00:00+00:00 | 英超 | Sunderland – Tottenham | 2789447 | Crow* | 0.25 / 0.94 / 0.88 |
| 3527954948 | 2026-04-12T13:00:00+00:00 | 英超 | Crystal Palace – Newcastle | 2789443 | Crow* | -0.25 / 0.89 / 0.93 |
| 312614813 | 2026-04-12T15:30:00+00:00 | 英超 | Chelsea – Man City | 2789442 | Crow* | -0.75 / 0.94 / 0.88 |
| 2121652840 | 2026-04-13T19:00:00+00:00 | 英超 | Man Utd – Leeds | 2789445 | Crow* | 1.75 / 0.8 / 1.02 |
| 2773971228 | 2025-08-15T17:00:00+00:00 | 西甲 | Girona – Rayo Vallecano | 2804299 | 36* | 0.5 / 0.8 / 1.0 |
| 4240142941 | 2025-08-15T19:30:00+00:00 | 西甲 | Villarreal – Real Oviedo | 2804303 | 36* | 3.0 / 0.82 / 0.98 |
| 2296547270 | 2025-08-16T17:30:00+00:00 | 西甲 | Mallorca – Barcelona | 2804300 | 36* | -2.5 / 0.9 / 0.9 |
| 1856443262 | 2025-08-16T19:30:00+00:00 | 西甲 | Valencia – Real Sociedad | 2804302 | 36* | 1.0 / 0.95 / 0.85 |
| 2400624477 | 2025-08-16T19:30:00+00:00 | 西甲 | CD Alaves – Levante | 2804294 | 36* | 1.5 / 0.85 / 0.95 |
| 3232205697 | 2025-08-17T15:00:00+00:00 | 西甲 | Celta Vigo – Getafe | 2804296 | 36* | 1.5 / 0.85 / 0.95 |
| 2274112741 | 2025-08-17T17:30:00+00:00 | 西甲 | Athletic Bilbao – Sevilla | 2804295 | 36* | 2.0 / 0.8 / 1.0 |
| 1752940669 | 2025-08-17T19:30:00+00:00 | 西甲 | Espanyol – Atletico Madrid | 2804298 | 36* | -1.5 / 0.85 / 0.95 |
| 2856398511 | 2025-08-18T19:00:00+00:00 | 西甲 | Elche – Real Betis | 2804297 | 36* | -0.5 / 0.8 / 1.0 |
| 1013056039 | 2025-08-19T19:00:00+00:00 | 西甲 | Real Madrid – Osasuna | 2804301 | 36* | 4.0 / 1.0 / 0.8 |
| 227382399 | 2025-08-22T19:30:00+00:00 | 西甲 | Real Betis – CD Alaves | 2804306 | 36* | 2.0 / 0.98 / 0.82 |
| 1675119094 | 2025-08-23T15:00:00+00:00 | 西甲 | Mallorca – Celta Vigo | 2804308 | 36* | -0.5 / 0.82 / 0.98 |
| 3678206615 | 2025-08-23T17:30:00+00:00 | 西甲 | Atletico Madrid – Elche | 2804305 | 36* | 3.5 / 0.85 / 0.95 |
| 1764744864 | 2025-08-23T19:30:00+00:00 | 西甲 | Levante – Barcelona | 2804307 | 36* | -3.5 / 0.95 / 0.85 |
| 2512066568 | 2025-08-24T15:00:00+00:00 | 西甲 | Osasuna – Valencia | 2804309 | 36* | 1.0 / 0.9 / 0.9 |
| 1077853903 | 2025-08-24T17:30:00+00:00 | 西甲 | Villarreal – Girona | 2804313 | 36* | 2.0 / 0.9 / 0.9 |
| 2582497787 | 2025-08-24T17:30:00+00:00 | 西甲 | Real Sociedad – Espanyol | 2804310 | 36* | 2.5 / 0.82 / 0.98 |
| 1536394820 | 2025-08-24T19:30:00+00:00 | 西甲 | Real Oviedo – Real Madrid | 2804311 | 36* | -3.5 / 0.85 / 0.95 |
| 1753334930 | 2025-08-25T17:30:00+00:00 | 西甲 | Athletic Bilbao – Rayo Vallecano | 2804304 | 36* | 2.0 / 0.85 / 0.95 |
| 3383815473 | 2025-08-25T19:30:00+00:00 | 西甲 | Sevilla – Getafe | 2804312 | 36* | 1.0 / 0.85 / 0.95 |
| 618777250 | 2025-08-27T19:00:00+00:00 | 西甲 | Celta Vigo – Real Betis | 2804346 | 36* | 1.0 / 1.0 / 0.8 |
| 2509348507 | 2025-08-29T17:30:00+00:00 | 西甲 | Elche – Levante | 2804317 | 36* | 1.5 / 0.95 / 0.85 |
| 3759026911 | 2025-08-29T19:30:00+00:00 | 西甲 | Valencia – Getafe | 2804323 | 36* | 1.0 / 0.9 / 0.9 |
| 1604909079 | 2025-08-30T15:00:00+00:00 | 西甲 | CD Alaves – Atletico Madrid | 2804314 | 36* | -0.5 / 0.9 / 0.9 |
| 1594862104 | 2025-08-30T17:00:00+00:00 | 西甲 | Real Oviedo – Real Sociedad | 2804322 | 36* | -1.0 / 0.8 / 1.0 |
| 1447598703 | 2025-08-30T17:30:00+00:00 | 西甲 | Girona – Sevilla | 2804319 | 36* | 0.5 / 0.85 / 0.95 |
| 1604515827 | 2025-08-30T19:30:00+00:00 | 西甲 | Real Madrid – Mallorca | 2804321 | 36* | 5.0 / 0.8 / 1.0 |
| 2710471651 | 2025-08-31T15:00:00+00:00 | 西甲 | Celta Vigo – Villarreal | 2804316 | 36* | 0.5 / 0.98 / 0.82 |
| 1752447791 | 2025-08-31T17:00:00+00:00 | 西甲 | Real Betis – Athletic Bilbao | 2804315 | 36* | 0.0 / 0.85 / 0.95 |
| 3400171765 | 2025-08-31T17:30:00+00:00 | 西甲 | Espanyol – Osasuna | 2804318 | 36* | 0.5 / 0.95 / 0.85 |
| 1077494288 | 2025-08-31T19:30:00+00:00 | 西甲 | Rayo Vallecano – Barcelona | 2804320 | 36* | -2.0 / 1.0 / 0.8 |
| 524912235 | 2025-09-12T19:00:00+00:00 | 西甲 | Sevilla – Elche | 2804333 | 36* | 1.0 / 0.85 / 0.95 |
| 1156875813 | 2025-09-13T12:00:00+00:00 | 西甲 | Getafe – Real Oviedo | 2804329 | 36* | 1.5 / 0.98 / 0.82 |
| 1177596743 | 2025-09-13T14:15:00+00:00 | 西甲 | Real Sociedad – Real Madrid | 2804332 | 36* | -1.5 / 0.85 / 0.95 |
| 3286933719 | 2025-09-13T16:30:00+00:00 | 西甲 | Athletic Bilbao – CD Alaves | 2804324 | 36* | 2.5 / 0.8 / 1.0 |
| 1829975920 | 2025-09-13T19:00:00+00:00 | 西甲 | Atletico Madrid – Villarreal | 2804325 | 36* | 2.0 / 1.0 / 0.8 |
| 2084381483 | 2025-09-14T12:00:00+00:00 | 西甲 | Celta Vigo – Girona | 2804327 | 36* | 2.0 / 0.9 / 0.9 |
| 4026601896 | 2025-09-14T14:15:00+00:00 | 西甲 | Levante – Real Betis | 2804330 | 36* | -1.0 / 0.82 / 0.98 |
| 2000799269 | 2025-09-14T16:30:00+00:00 | 西甲 | Osasuna – Rayo Vallecano | 2804331 | 36* | 0.0 / 0.9 / 0.9 |
| 2432408625 | 2025-09-14T19:00:00+00:00 | 西甲 | Barcelona – Valencia | 2804326 | 36* | 4.5 / 0.8 / 1.0 |
| 3659419449 | 2025-09-15T19:00:00+00:00 | 西甲 | Espanyol – Mallorca | 2804328 | 36* | 1.5 / 0.85 / 0.95 |
| 2140494967 | 2025-09-19T19:00:00+00:00 | 西甲 | Real Betis – Real Sociedad | 2804336 | Crow* | 1.0 / 0.85 / 0.97 |
| 2409036732 | 2025-09-20T12:00:00+00:00 | 西甲 | Girona – Levante | 2804338 | Crow* | 2.0 / 0.92 / 0.9 |
| 1877308480 | 2025-09-20T14:15:00+00:00 | 西甲 | Real Madrid – Espanyol | 2804341 | Crow* | 4.75 / 0.9 / 0.92 |
| 3749025194 | 2025-09-20T16:30:00+00:00 | 西甲 | Villarreal – Osasuna | 2804343 | Crow* | 2.0 / 0.83 / 0.99 |
| 4226040202 | 2025-09-20T16:30:00+00:00 | 西甲 | CD Alaves – Sevilla | 2804334 | Crow* | 1.0 / 0.86 / 0.96 |
| 1745508397 | 2025-09-20T19:00:00+00:00 | 西甲 | Valencia – Athletic Bilbao | 2804342 | Crow* | -0.75 / 0.85 / 0.97 |
| 3608769256 | 2025-09-21T12:00:00+00:00 | 西甲 | Rayo Vallecano – Celta Vigo | 2804340 | Crow* | 1.0 / 0.92 / 0.9 |
| 3924837505 | 2025-09-21T14:15:00+00:00 | 西甲 | Mallorca – Atletico Madrid | 2804339 | Crow* | -1.25 / 0.96 / 0.86 |
| 2730720240 | 2025-09-21T16:30:00+00:00 | 西甲 | Elche – Real Oviedo | 2804337 | Crow* | 2.0 / 0.98 / 0.84 |
| 4096779112 | 2025-09-21T19:00:00+00:00 | 西甲 | Barcelona – Getafe | 2804335 | Crow* | 4.25 / 0.97 / 0.85 |
| 2651387723 | 2025-09-23T17:00:00+00:00 | 西甲 | Athletic Bilbao – Girona | 2804344 | Crow* | 3.0 / 0.83 / 0.99 |
| 2961349841 | 2025-09-23T17:00:00+00:00 | 西甲 | Espanyol – Valencia | 2804347 | Crow* | 0.5 / 1.02 / 0.8 |
| 2847150310 | 2025-09-23T19:30:00+00:00 | 西甲 | Sevilla – Villarreal | 2804353 | Crow* | -0.25 / 0.85 / 0.97 |
| 3945465048 | 2025-09-23T19:30:00+00:00 | 西甲 | Levante – Real Madrid | 2804349 | Crow* | -3.0 / 0.99 / 0.83 |
| 1571124686 | 2025-09-24T17:00:00+00:00 | 西甲 | Getafe – CD Alaves | 2804348 | Crow* | 0.75 / 0.89 / 0.93 |
| 1981558165 | 2025-09-24T19:30:00+00:00 | 西甲 | Atletico Madrid – Rayo Vallecano | 2804345 | Crow* | 2.25 / 0.87 / 0.95 |
| 2237175507 | 2025-09-24T19:30:00+00:00 | 西甲 | Real Sociedad – Mallorca | 2804351 | Crow* | 2.5 / 0.83 / 0.99 |
| 3978439685 | 2025-09-25T17:30:00+00:00 | 西甲 | Osasuna – Elche | 2804350 | Crow* | 1.0 / 0.85 / 0.97 |
| 4193880568 | 2025-09-25T19:30:00+00:00 | 西甲 | Real Oviedo – Barcelona | 2804352 | Crow* | -4.0 / 1.05 / 0.77 |
| 3087687376 | 2025-09-26T19:00:00+00:00 | 西甲 | Girona – Espanyol | 2804359 | Crow* | 1.0 / 0.92 / 0.9 |
| 733490522 | 2025-09-27T12:00:00+00:00 | 西甲 | Getafe – Levante | 2804358 | Crow* | 1.25 / 0.93 / 0.89 |
| 3545887483 | 2025-09-27T14:15:00+00:00 | 西甲 | Atletico Madrid – Real Madrid | 2804354 | Crow* | 0.25 / 1.04 / 0.78 |
| 3278955507 | 2025-09-27T16:30:00+00:00 | 西甲 | Mallorca – CD Alaves | 2804360 | Crow* | 0.25 / 0.86 / 0.96 |
| 105346940 | 2025-09-27T19:00:00+00:00 | 西甲 | Villarreal – Athletic Bilbao | 2804363 | Crow* | 0.5 / 0.87 / 0.95 |
| 1169364372 | 2025-09-28T12:00:00+00:00 | 西甲 | Rayo Vallecano – Sevilla | 2804361 | Crow* | 2.0 / 0.95 / 0.87 |
| 998345293 | 2025-09-28T14:15:00+00:00 | 西甲 | Elche – Celta Vigo | 2804357 | Crow* | 0.25 / 0.97 / 0.85 |
| 947685474 | 2025-09-28T16:30:00+00:00 | 西甲 | Barcelona – Real Sociedad | 2804355 | Crow* | 3.5 / 1.02 / 0.8 |
| 301000363 | 2025-09-28T19:00:00+00:00 | 西甲 | Real Betis – Osasuna | 2804356 | Crow* | 1.75 / 0.88 / 0.94 |
| 2354814602 | 2025-09-30T18:00:56+00:00 | 西甲 | Valencia – Real Oviedo | 2804362 | Crow* | 2.75 / 0.92 / 0.9 |
| 3175920005 | 2025-10-03T19:00:00+00:00 | 西甲 | Osasuna – Getafe | 2804369 | Crow* | 1.0 / 0.85 / 0.97 |
| 1878364197 | 2025-10-04T12:00:00+00:00 | 西甲 | Real Oviedo – Levante | 2804372 | Crow* | 0.75 / 0.92 / 0.9 |
| 3841413214 | 2025-10-04T14:15:00+00:00 | 西甲 | Girona – Valencia | 2804368 | Crow* | 0.75 / 0.89 / 0.93 |
| 4251500414 | 2025-10-04T16:30:00+00:00 | 西甲 | Athletic Bilbao – Mallorca | 2804365 | Crow* | 3.5 / 1.02 / 0.8 |
| 4192723824 | 2025-10-04T19:00:00+00:00 | 西甲 | Real Madrid – Villarreal | 2804370 | Crow* | 2.75 / 0.9 / 0.92 |
| 58673343 | 2025-10-05T12:00:00+00:00 | 西甲 | CD Alaves – Elche | 2804364 | Crow* | 1.0 / 0.93 / 0.89 |
| 2411271699 | 2025-10-05T14:15:00+00:00 | 西甲 | Sevilla – Barcelona | 2804373 | Crow* | -2.5 / 0.9 / 0.92 |
| 2666516681 | 2025-10-05T16:30:00+00:00 | 西甲 | Real Sociedad – Rayo Vallecano | 2804371 | Crow* | 1.0 / 0.87 / 0.95 |
| 2750490650 | 2025-10-05T16:30:00+00:00 | 西甲 | Espanyol – Real Betis | 2804367 | Crow* | 0.0 / 0.99 / 0.83 |
| 590440233 | 2025-10-05T19:00:00+00:00 | 西甲 | Celta Vigo – Atletico Madrid | 2804366 | Crow* | -0.75 / 1.05 / 0.77 |
| 6308686 | 2025-10-17T19:00:00+00:00 | 西甲 | Real Oviedo – Espanyol | 2804381 | 36* | 0.0 / 0.85 / 0.95 |
| 2117780255 | 2025-10-18T12:00:00+00:00 | 西甲 | Sevilla – Mallorca | 2804382 | 36* | 2.0 / 0.98 / 0.82 |
| 595004774 | 2025-10-18T14:15:00+00:00 | 西甲 | Barcelona – Girona | 2804376 | 36* | 5.0 / 1.0 / 0.8 |
| 3271653205 | 2025-10-18T16:30:00+00:00 | 西甲 | Villarreal – Real Betis | 2804383 | 36* | 1.5 / 0.8 / 1.0 |
| 2031126367 | 2025-10-18T19:00:00+00:00 | 西甲 | Atletico Madrid – Osasuna | 2804375 | 36* | 3.5 / 0.95 / 0.85 |
| 246740440 | 2025-10-19T12:00:00+00:00 | 西甲 | Elche – Athletic Bilbao | 2804378 | 36* | -1.0 / 0.85 / 0.95 |
| 1856553511 | 2025-10-19T14:15:00+00:00 | 西甲 | Celta Vigo – Real Sociedad | 2804377 | 36* | 0.5 / 0.8 / 1.0 |
| 2725198433 | 2025-10-19T16:30:00+00:00 | 西甲 | Levante – Rayo Vallecano | 2804380 | 36* | -1.0 / 0.85 / 0.95 |
| 2374624555 | 2025-10-19T19:00:00+00:00 | 西甲 | Getafe – Real Madrid | 2804379 | 36* | -2.0 / 0.98 / 0.82 |
| 2006754227 | 2025-10-20T19:00:00+00:00 | 西甲 | CD Alaves – Valencia | 2804374 | 36* | 1.5 / 0.85 / 0.95 |
| 1436339332 | 2025-10-24T19:00:00+00:00 | 西甲 | Real Sociedad – Sevilla | 2804392 | 36* | 2.0 / 0.95 / 0.85 |
| 2820719055 | 2025-10-25T12:00:00+00:00 | 西甲 | Girona – Real Oviedo | 2804387 | 36* | 2.0 / 0.98 / 0.82 |
| 2608016850 | 2025-10-25T14:15:00+00:00 | 西甲 | Espanyol – Elche | 2804386 | 36* | 0.5 / 0.95 / 0.85 |
| 1686855324 | 2025-10-25T16:30:00+00:00 | 西甲 | Athletic Bilbao – Getafe | 2804384 | 36* | 2.5 / 0.82 / 0.98 |
| 4157884276 | 2025-10-25T19:00:00+00:00 | 西甲 | Valencia – Villarreal | 2804393 | 36* | 0.0 / 0.95 / 0.85 |
| 1335662164 | 2025-10-26T13:00:00+00:00 | 西甲 | Mallorca – Levante | 2804388 | Crow* | 0.75 / 0.8 / 1.02 |
| 3915279075 | 2025-10-26T15:15:00+00:00 | 西甲 | Real Madrid – Barcelona | 2804391 | 36* | 1.0 / 0.85 / 0.95 |
| 3006864833 | 2025-10-26T17:30:00+00:00 | 西甲 | Osasuna – Celta Vigo | 2804389 | 36* | 0.5 / 0.8 / 1.0 |
| 1762664697 | 2025-10-26T20:00:00+00:00 | 西甲 | Rayo Vallecano – CD Alaves | 2804390 | 36* | 1.5 / 0.85 / 0.95 |
| 4210302041 | 2025-10-27T20:00:00+00:00 | 西甲 | Real Betis – Atletico Madrid | 2804385 | 36* | 0.0 / 0.9 / 0.9 |
| 3474425814 | 2025-10-31T20:00:00+00:00 | 西甲 | Getafe – Girona | 2804398 | Crow* | 1.0 / 0.83 / 0.99 |
| 3354013434 | 2025-11-01T13:00:00+00:00 | 西甲 | Villarreal – Rayo Vallecano | 2804403 | Crow* | 1.5 / 0.89 / 0.93 |
| 691760762 | 2025-11-01T15:15:00+00:00 | 西甲 | Atletico Madrid – Sevilla | 2804395 | Crow* | 3.0 / 0.9 / 0.92 |
| 4038106698 | 2025-11-01T17:30:00+00:00 | 西甲 | Real Sociedad – Athletic Bilbao | 2804401 | Crow* | 0.5 / 0.94 / 0.88 |
| 3519112806 | 2025-11-01T20:00:00+00:00 | 西甲 | Real Madrid – Valencia | 2804400 | Crow* | 4.25 / 0.75 / 1.07 |
| 128967384 | 2025-11-02T13:00:00+00:00 | 西甲 | Levante – Celta Vigo | 2804399 | Crow* | 0.0 / 1.0 / 0.82 |
| 3072331515 | 2025-11-02T15:15:00+00:00 | 西甲 | CD Alaves – Espanyol | 2804394 | Crow* | 1.5 / 0.82 / 1.0 |
| 574369700 | 2025-11-02T17:30:00+00:00 | 西甲 | Barcelona – Elche | 2804396 | Crow* | 4.25 / 0.91 / 0.91 |
| 3271437 | 2025-11-02T20:00:00+00:00 | 西甲 | Real Betis – Mallorca | 2804397 | Crow* | 2.5 / 0.76 / 1.06 |
| 280513558 | 2025-11-03T20:00:00+00:00 | 西甲 | Real Oviedo – Osasuna | 2804402 | Crow* | 0.0 / 1.01 / 0.81 |
| 4166252541 | 2025-11-07T20:00:00+00:00 | 西甲 | Elche – Real Sociedad | 2804407 | Crow* | 0.0 / 0.86 / 0.96 |
| 1157845320 | 2025-11-08T13:00:00+00:00 | 西甲 | Girona – CD Alaves | 2804409 | Crow* | 0.5 / 0.88 / 0.94 |
| 993400382 | 2025-11-08T15:15:00+00:00 | 西甲 | Sevilla – Osasuna | 2804412 | Crow* | 1.5 / 0.88 / 0.94 |
| 1171347531 | 2025-11-08T17:30:00+00:00 | 西甲 | Atletico Madrid – Levante | 2804405 | Crow* | 4.5 / 0.82 / 1.0 |
| 181534776 | 2025-11-08T20:00:00+00:00 | 西甲 | Espanyol – Villarreal | 2804408 | Crow* | 0.0 / 0.81 / 1.01 |
| 4178883150 | 2025-11-09T13:00:00+00:00 | 西甲 | Athletic Bilbao – Real Oviedo | 2804404 | Crow* | 3.25 / 1.02 / 0.8 |
| 4083151524 | 2025-11-09T15:15:00+00:00 | 西甲 | Rayo Vallecano – Real Madrid | 2804411 | Crow* | -1.5 / 0.97 / 0.85 |
| 2257366559 | 2025-11-09T17:30:00+00:00 | 西甲 | Mallorca – Getafe | 2804410 | Crow* | 0.0 / 0.8 / 1.02 |
| 2490188640 | 2025-11-09T17:30:00+00:00 | 西甲 | Valencia – Real Betis | 2804413 | Crow* | 0.0 / 0.85 / 0.97 |
| 3664647655 | 2025-11-09T20:00:00+00:00 | 西甲 | Celta Vigo – Barcelona | 2804406 | Crow* | -1.75 / 0.84 / 0.98 |
| 2074123853 | 2025-11-21T20:00:00+00:00 | 西甲 | Valencia – Levante | 2804422 | Crow* | 2.0 / 0.88 / 0.94 |
| 1343695361 | 2025-11-22T13:00:00+00:00 | 西甲 | CD Alaves – Celta Vigo | 2804414 | Crow* | 1.0 / 0.9 / 0.92 |
| 606142311 | 2025-11-22T15:15:00+00:00 | 西甲 | Barcelona – Athletic Bilbao | 2804415 | Crow* | 2.75 / 0.98 / 0.84 |
| 1234403371 | 2025-11-22T17:30:00+00:00 | 西甲 | Osasuna – Real Sociedad | 2804420 | Crow* | 0.25 / 0.96 / 0.86 |
| 809577626 | 2025-11-22T20:00:00+00:00 | 西甲 | Villarreal – Mallorca | 2804423 | Crow* | 3.0 / 0.85 / 0.97 |
| 1891122768 | 2025-11-23T13:00:00+00:00 | 西甲 | Real Oviedo – Rayo Vallecano | 2804421 | Crow* | -1.0 / 0.86 / 0.96 |
| 4008183736 | 2025-11-23T15:15:00+00:00 | 西甲 | Real Betis – Girona | 2804416 | Crow* | 2.25 / 0.91 / 0.91 |
| 701985939 | 2025-11-23T17:30:00+00:00 | 西甲 | Getafe – Atletico Madrid | 2804419 | Crow* | -1.0 / 0.98 / 0.84 |
| 1915677256 | 2025-11-23T20:00:00+00:00 | 西甲 | Elche – Real Madrid | 2804417 | Crow* | -2.0 / 1.0 / 0.82 |
| 2137784893 | 2025-11-24T20:00:00+00:00 | 西甲 | Espanyol – Sevilla | 2804418 | Crow* | 1.0 / 0.91 / 0.91 |
| 3109845103 | 2025-11-28T20:00:00+00:00 | 西甲 | Getafe – Elche | 2804427 | Crow* | 1.0 / 0.86 / 0.96 |
| 2204898573 | 2025-11-29T13:00:00+00:00 | 西甲 | Mallorca – Osasuna | 2804430 | Crow* | 0.5 / 0.94 / 0.88 |
| 1890559604 | 2025-11-29T15:15:00+00:00 | 西甲 | Barcelona – CD Alaves | 2804425 | Crow* | 4.0 / 0.86 / 0.96 |
| 1337582115 | 2025-11-29T17:30:00+00:00 | 西甲 | Levante – Athletic Bilbao | 2804429 | Crow* | -1.5 / 0.95 / 0.87 |
| 549766047 | 2025-11-29T20:00:00+00:00 | 西甲 | Atletico Madrid – Real Oviedo | 2804424 | Crow* | 5.0 / 0.8 / 1.02 |
| 2762930619 | 2025-11-30T13:00:00+00:00 | 西甲 | Real Sociedad – Villarreal | 2804432 | Crow* | 0.75 / 0.9 / 0.92 |
| 1488328337 | 2025-11-30T15:15:00+00:00 | 西甲 | Sevilla – Real Betis | 2804433 | Crow* | 0.5 / 0.91 / 0.91 |
| 2654027826 | 2025-11-30T17:30:00+00:00 | 西甲 | Celta Vigo – Espanyol | 2804426 | Crow* | 1.75 / 0.9 / 0.92 |
| 240265303 | 2025-11-30T20:00:00+00:00 | 西甲 | Girona – Real Madrid | 2804428 | Crow* | -2.25 / 0.92 / 0.9 |
| 2183327115 | 2025-12-01T20:00:00+00:00 | 西甲 | Rayo Vallecano – Valencia | 2804431 | Crow* | 2.0 / 0.95 / 0.87 |
| 3068781813 | 2025-12-02T20:00:00+00:00 | 西甲 | Barcelona – Atletico Madrid | 2804475 | Crow* | 1.5 / 0.85 / 0.97 |
| 3727796507 | 2025-12-03T18:00:00+00:00 | 西甲 | Athletic Bilbao – Real Madrid | 2804474 | Crow* | -0.5 / 0.91 / 0.91 |
| 3137040173 | 2025-12-05T20:00:00+00:00 | 西甲 | Real Oviedo – Mallorca | 2804441 | Crow* | 0.75 / 0.85 / 0.97 |
| 17959935 | 2025-12-06T13:00:00+00:00 | 西甲 | Villarreal – Getafe | 2804443 | Crow* | 2.0 / 0.97 / 0.85 |
| 4200001472 | 2025-12-06T15:15:00+00:00 | 西甲 | CD Alaves – Real Sociedad | 2804434 | Crow* | 0.5 / 0.91 / 0.91 |
| 700550383 | 2025-12-06T17:30:00+00:00 | 西甲 | Real Betis – Barcelona | 2804436 | Crow* | -1.0 / 0.97 / 0.85 |
| 888286351 | 2025-12-06T20:00:00+00:00 | 西甲 | Athletic Bilbao – Atletico Madrid | 2804435 | Crow* | -0.25 / 0.91 / 0.91 |
| 2704909827 | 2025-12-07T13:00:00+00:00 | 西甲 | Elche – Girona | 2804437 | Crow* | 1.0 / 0.82 / 1.0 |
| 4038874486 | 2025-12-07T15:15:00+00:00 | 西甲 | Valencia – Sevilla | 2804442 | Crow* | 1.0 / 0.96 / 0.86 |
| 2712622894 | 2025-12-07T17:30:00+00:00 | 西甲 | Espanyol – Rayo Vallecano | 2804438 | Crow* | 0.25 / 0.91 / 0.91 |
| 3226785045 | 2025-12-07T20:00:00+00:00 | 西甲 | Real Madrid – Celta Vigo | 2804440 | Crow* | 4.0 / 0.87 / 0.95 |
| 3753163267 | 2025-12-08T20:00:00+00:00 | 西甲 | Osasuna – Levante | 2804439 | Crow* | 2.25 / 0.9 / 0.92 |
| 2289728942 | 2025-12-12T20:00:00+00:00 | 西甲 | Real Sociedad – Girona | 2804452 | 36* | 2.0 / 0.82 / 0.98 |
| 3127806329 | 2025-12-13T13:00:00+00:00 | 西甲 | Atletico Madrid – Valencia | 2804445 | 36* | 4.0 / 0.9 / 0.9 |
| 3492862210 | 2025-12-13T15:15:00+00:00 | 西甲 | Mallorca – Elche | 2804450 | 36* | -0.5 / 0.8 / 1.0 |
| 2036145794 | 2025-12-13T17:30:00+00:00 | 西甲 | Barcelona – Osasuna | 2804446 | 36* | 4.0 / 0.9 / 0.9 |
| 3229752582 | 2025-12-13T20:00:00+00:00 | 西甲 | Getafe – Espanyol | 2804448 | 36* | 1.0 / 0.95 / 0.85 |
| 1001454300 | 2025-12-14T13:00:00+00:00 | 西甲 | Sevilla – Real Oviedo | 2804453 | 36* | 2.5 / 0.85 / 0.95 |
| 3338649293 | 2025-12-14T15:15:00+00:00 | 西甲 | Celta Vigo – Athletic Bilbao | 2804447 | 36* | 0.0 / 0.8 / 1.0 |
| 3263988145 | 2025-12-14T20:00:00+00:00 | 西甲 | CD Alaves – Real Madrid | 2804444 | 36* | -1.5 / 0.9 / 0.9 |
| 4236773573 | 2025-12-15T20:00:00+00:00 | 西甲 | Rayo Vallecano – Real Betis | 2804451 | 36* | 1.0 / 0.95 / 0.85 |
| 986062683 | 2025-12-19T20:00:00+00:00 | 西甲 | Valencia – Mallorca | 2804462 | Crow* | 2.0 / 0.85 / 0.97 |
| 1848546211 | 2025-12-20T13:00:00+00:00 | 西甲 | Real Oviedo – Celta Vigo | 2804461 | Crow* | -0.5 / 0.94 / 0.88 |
| 1074415068 | 2025-12-20T15:15:00+00:00 | 西甲 | Levante – Real Sociedad | 2804458 | Crow* | -1.0 / 0.87 / 0.95 |
| 3211200728 | 2025-12-20T17:30:00+00:00 | 西甲 | Osasuna – CD Alaves | 2804459 | Crow* | 1.0 / 0.98 / 0.84 |
| 1673839906 | 2025-12-20T20:00:00+00:00 | 西甲 | Real Madrid – Sevilla | 2804460 | Crow* | 4.5 / 0.95 / 0.87 |
| 677956153 | 2025-12-21T13:00:00+00:00 | 西甲 | Girona – Atletico Madrid | 2804457 | Crow* | -1.5 / 0.92 / 0.9 |
| 3216566000 | 2025-12-21T15:15:00+00:00 | 西甲 | Villarreal – Barcelona | 2804463 | Crow* | -0.75 / 0.92 / 0.9 |
| 3451657900 | 2025-12-21T17:30:00+00:00 | 西甲 | Elche – Rayo Vallecano | 2804456 | Crow* | 0.0 / 0.78 / 1.04 |
| 294586591 | 2025-12-21T20:00:00+00:00 | 西甲 | Real Betis – Getafe | 2804455 | Crow* | 1.75 / 0.94 / 0.88 |
| 3311582276 | 2025-12-22T20:00:00+00:00 | 西甲 | Athletic Bilbao – Espanyol | 2804454 | Crow* | 2.75 / 0.97 / 0.85 |
| 705526408 | 2026-01-02T20:00:00+00:00 | 西甲 | Rayo Vallecano – Getafe | 2804470 | Crow* | 1.5 / 0.92 / 0.9 |
| 747489134 | 2026-01-03T13:00:00+00:00 | 西甲 | Celta Vigo – Valencia | 2804465 | Crow* | 1.25 / 1.06 / 0.76 |
| 4227620413 | 2026-01-03T15:15:00+00:00 | 西甲 | Osasuna – Athletic Bilbao | 2804469 | Crow* | 0.0 / 1.02 / 0.8 |
| 1072482910 | 2026-01-03T17:30:00+00:00 | 西甲 | Elche – Villarreal | 2804466 | Crow* | 0.0 / 0.8 / 1.02 |
| 1213817581 | 2026-01-03T20:00:00+00:00 | 西甲 | Espanyol – Barcelona | 2804467 | Crow* | -2.5 / 0.85 / 0.97 |
| 3238463942 | 2026-01-04T13:00:00+00:00 | 西甲 | Sevilla – Levante | 2804473 | Crow* | 2.5 / 0.93 / 0.89 |
| 277641408 | 2026-01-04T15:15:00+00:00 | 西甲 | Real Madrid – Real Betis | 2804471 | Crow* | 3.5 / 0.94 / 0.88 |
| 1541624271 | 2026-01-04T17:30:00+00:00 | 西甲 | Mallorca – Girona | 2804468 | Crow* | 0.5 / 0.97 / 0.85 |
| 3175789277 | 2026-01-04T17:30:00+00:00 | 西甲 | CD Alaves – Real Oviedo | 2804464 | Crow* | 2.0 / 0.91 / 0.91 |
| 3510148831 | 2026-01-04T20:00:00+00:00 | 西甲 | Real Sociedad – Atletico Madrid | 2804472 | Crow* | -0.25 / 0.92 / 0.9 |
| 2520023848 | 2026-01-09T20:00:00+00:00 | 西甲 | Getafe – Real Sociedad | 2804476 | Crow* | 0.0 / 1.0 / 0.82 |
| 4163818750 | 2026-01-10T13:00:00+00:00 | 西甲 | Real Oviedo – Real Betis | 2804480 | Crow* | -1.0 / 0.96 / 0.86 |
| 1883174218 | 2026-01-10T15:15:00+00:00 | 西甲 | Villarreal – CD Alaves | 2804483 | Crow* | 2.0 / 0.83 / 0.99 |
| 3595241744 | 2026-01-10T17:30:00+00:00 | 西甲 | Girona – Osasuna | 2804477 | Crow* | 0.5 / 0.87 / 0.95 |
| 1056862919 | 2026-01-10T20:00:00+00:00 | 西甲 | Valencia – Elche | 2804482 | Crow* | 1.0 / 0.91 / 0.91 |
| 1507655643 | 2026-01-11T13:00:00+00:00 | 西甲 | Rayo Vallecano – Mallorca | 2804479 | Crow* | 2.5 / 0.85 / 0.97 |
| 103290562 | 2026-01-11T15:15:00+00:00 | 西甲 | Levante – Espanyol | 2804478 | Crow* | -0.25 / 0.97 / 0.85 |
| 2477750933 | 2026-01-12T20:00:00+00:00 | 西甲 | Sevilla – Celta Vigo | 2804481 | Crow* | 1.0 / 0.92 / 0.9 |
| 3562671517 | 2026-01-16T20:00:00+00:00 | 西甲 | Espanyol – Girona | 2804488 | Crow* | 1.5 / 0.85 / 0.97 |
| 2455575275 | 2026-01-17T13:00:00+00:00 | 西甲 | Real Madrid – Levante | 2804492 | Crow* | 5.25 / 0.97 / 0.85 |
| 4194221567 | 2026-01-17T15:15:00+00:00 | 西甲 | Mallorca – Athletic Bilbao | 2804490 | Crow* | -1.25 / 0.92 / 0.9 |
| 846483517 | 2026-01-17T17:30:00+00:00 | 西甲 | Osasuna – Real Oviedo | 2804491 | Crow* | 1.75 / 0.92 / 0.9 |
| 2867661618 | 2026-01-17T20:00:00+00:00 | 西甲 | Real Betis – Villarreal | 2804485 | Crow* | 1.0 / 1.0 / 0.82 |
| 525408147 | 2026-01-18T13:00:00+00:00 | 西甲 | Getafe – Valencia | 2804489 | Crow* | 1.0 / 0.97 / 0.85 |
| 2300303584 | 2026-01-18T15:15:00+00:00 | 西甲 | Atletico Madrid – CD Alaves | 2804484 | Crow* | 3.0 / 0.85 / 0.97 |
| 3157239168 | 2026-01-18T17:30:00+00:00 | 西甲 | Celta Vigo – Rayo Vallecano | 2804486 | Crow* | 0.75 / 0.96 / 0.86 |
| 251563001 | 2026-01-18T20:00:00+00:00 | 西甲 | Real Sociedad – Barcelona | 2804493 | Crow* | -1.0 / 1.03 / 0.79 |
| 1980951354 | 2026-01-19T20:00:00+00:00 | 西甲 | Elche – Sevilla | 2804487 | Crow* | 1.0 / 0.98 / 0.84 |
| 72736143 | 2026-01-23T20:00:00+00:00 | 西甲 | Levante – Elche | 2804498 | Crow* | 0.0 / 0.91 / 0.91 |
| 4274102340 | 2026-01-24T13:00:00+00:00 | 西甲 | Rayo Vallecano – Osasuna | 2804499 | Crow* | 1.75 / 0.93 / 0.89 |
| 2895748281 | 2026-01-24T15:15:00+00:00 | 西甲 | Valencia – Espanyol | 2804502 | Crow* | 1.0 / 0.86 / 0.96 |
| 1805187671 | 2026-01-24T17:30:00+00:00 | 西甲 | Sevilla – Athletic Bilbao | 2804501 | Crow* | 0.25 / 0.85 / 0.97 |
| 2912015641 | 2026-01-24T20:00:00+00:00 | 西甲 | Villarreal – Real Madrid | 2804503 | Crow* | -1.0 / 0.92 / 0.9 |
| 2841831682 | 2026-01-25T13:00:00+00:00 | 西甲 | Atletico Madrid – Mallorca | 2804495 | Crow* | 4.5 / 0.97 / 0.85 |
| 1060374332 | 2026-01-25T15:15:00+00:00 | 西甲 | Barcelona – Real Oviedo | 2804496 | Crow* | 5.25 / 0.96 / 0.86 |
| 3656610914 | 2026-01-25T17:30:00+00:00 | 西甲 | Real Sociedad – Celta Vigo | 2804500 | Crow* | 2.5 / 0.92 / 0.9 |
| 2573496575 | 2026-01-25T20:00:00+00:00 | 西甲 | CD Alaves – Real Betis | 2804494 | Crow* | 0.5 / 0.91 / 0.91 |
| 3539229905 | 2026-01-26T20:00:00+00:00 | 西甲 | Girona – Getafe | 2804497 | Crow* | 0.75 / 1.02 / 0.8 |
| 2085994868 | 2026-01-30T20:00:00+00:00 | 西甲 | Espanyol – CD Alaves | 2804507 | Crow* | 1.0 / 0.88 / 0.94 |
| 877406968 | 2026-01-31T13:00:00+00:00 | 西甲 | Real Oviedo – Girona | 2804513 | Crow* | 0.75 / 0.91 / 0.91 |
| 1297397613 | 2026-01-31T15:15:00+00:00 | 西甲 | Osasuna – Villarreal | 2804511 | Crow* | 0.5 / 0.8 / 1.02 |
| 1240667757 | 2026-01-31T17:30:00+00:00 | 西甲 | Levante – Atletico Madrid | 2804509 | Crow* | -2.25 / 0.91 / 0.91 |
| 561959846 | 2026-01-31T20:00:00+00:00 | 西甲 | Elche – Barcelona | 2804506 | Crow* | -2.75 / 0.93 / 0.89 |
| 2826647495 | 2026-02-01T13:00:00+00:00 | 西甲 | Real Madrid – Rayo Vallecano | 2804512 | Crow* | 3.5 / 0.85 / 0.97 |
| 1958595760 | 2026-02-01T15:15:00+00:00 | 西甲 | Real Betis – Valencia | 2804505 | Crow* | 2.0 / 0.95 / 0.87 |
| 42845245 | 2026-02-01T17:30:00+00:00 | 西甲 | Getafe – Celta Vigo | 2804508 | Crow* | 0.75 / 0.92 / 0.9 |
| 1213069641 | 2026-02-01T19:45:38+00:00 | 西甲 | Athletic Club – Real Sociedad | 2804504 | Crow* | 1.75 / 1.01 / 0.81 |
| 2106642994 | 2026-02-02T20:00:00+00:00 | 西甲 | Mallorca – Sevilla | 2804510 | Crow* | 0.0 / 0.92 / 0.9 |
| 3101897998 | 2026-02-06T20:00:00+00:00 | 西甲 | Celta Vigo – Osasuna | 2804518 | Crow* | 1.25 / 0.91 / 0.91 |
| 3665240954 | 2026-02-07T15:15:00+00:00 | 西甲 | Barcelona – Mallorca | 2804517 | Crow* | 6.0 / 0.91 / 0.91 |
| 2326716539 | 2026-02-07T20:00:00+00:00 | 西甲 | Real Sociedad – Elche | 2804520 | Crow* | 2.5 / 0.9 / 0.92 |
| 1652330354 | 2026-02-08T13:00:00+00:00 | 西甲 | CD Alaves – Getafe | 2804514 | Crow* | 1.0 / 0.89 / 0.93 |
| 4060908695 | 2026-02-08T15:05:02+00:00 | 西甲 | Athletic Club – Levante | 2804515 | Crow* | 3.5 / 0.93 / 0.89 |
| 4154549288 | 2026-02-08T15:15:00+00:00 | 西甲 | Sevilla – Girona | 2804521 | Crow* | 1.5 / 0.85 / 0.97 |
| 1731852046 | 2026-02-08T17:30:00+00:00 | 西甲 | Atletico Madrid – Real Betis | 2804516 | Crow* | 3.0 / 0.85 / 0.97 |
| 1373050490 | 2026-02-08T20:00:00+00:00 | 西甲 | Valencia – Real Madrid | 2804522 | Crow* | -1.5 / 1.0 / 0.82 |
| 4150334109 | 2026-02-09T20:00:00+00:00 | 西甲 | Villarreal – Espanyol | 2804523 | Crow* | 1.75 / 0.95 / 0.87 |
| 1802644111 | 2026-02-13T20:00:00+00:00 | 西甲 | Elche – Osasuna | 2804524 | Crow* | 0.75 / 0.89 / 0.93 |
| 2386560992 | 2026-02-14T13:00:00+00:00 | 西甲 | Espanyol – Celta Vigo | 2804525 | Crow* | 0.75 / 0.92 / 0.9 |
| 1637917802 | 2026-02-14T15:15:00+00:00 | 西甲 | Getafe – Villarreal | 2804526 | Crow* | 0.5 / 0.89 / 0.93 |
| 550125653 | 2026-02-14T17:30:00+00:00 | 西甲 | Sevilla – CD Alaves | 2804533 | Crow* | 1.5 / 0.92 / 0.9 |
| 1615646244 | 2026-02-14T20:00:00+00:00 | 西甲 | Real Madrid – Real Sociedad | 2804531 | Crow* | 3.25 / 0.89 / 0.93 |
| 1619461981 | 2026-02-15T13:00:00+00:00 | 西甲 | Real Oviedo – Athletic Club | 2804532 | Crow* | -1.25 / 0.8 / 1.02 |
| 240133417 | 2026-02-15T15:15:00+00:00 | 西甲 | Rayo Vallecano – Atletico Madrid | 2804530 | Crow* | -0.5 / 0.97 / 0.85 |
| 2348086238 | 2026-02-15T17:30:00+00:00 | 西甲 | Levante – Valencia | 2804528 | Crow* | 0.0 / 0.91 / 0.91 |
| 3784417488 | 2026-02-15T20:00:00+00:00 | 西甲 | Mallorca – Real Betis | 2804529 | Crow* | -0.5 / 0.92 / 0.9 |
| 2029244751 | 2026-02-16T20:00:00+00:00 | 西甲 | Girona – Barcelona | 2804527 | Crow* | -2.75 / 1.02 / 0.8 |
| 3405769002 | 2026-02-18T19:00:00+00:00 | 西甲 | Levante – Villarreal | 2804449 | Crow* | -0.5 / 0.85 / 0.97 |
| 1713755832 | 2026-02-20T20:00:00+00:00 | 西甲 | Athletic Club – Elche | 2804535 | Crow* | 2.5 / 0.92 / 0.9 |
| 3480250618 | 2026-02-21T13:00:00+00:00 | 西甲 | Real Sociedad – Real Oviedo | 2804542 | Crow* | 3.0 / 0.97 / 0.85 |
| 3695066802 | 2026-02-21T15:15:00+00:00 | 西甲 | Real Betis – Rayo Vallecano | 2804538 | Crow* | 1.0 / 0.97 / 0.85 |
| 1247185657 | 2026-02-21T17:30:00+00:00 | 西甲 | Osasuna – Real Madrid | 2804541 | Crow* | -1.5 / 0.96 / 0.86 |
| 1345344617 | 2026-02-21T20:00:00+00:00 | 西甲 | Atletico Madrid – Espanyol | 2804536 | Crow* | 3.25 / 0.9 / 0.92 |
| 725074754 | 2026-02-22T13:00:00+00:00 | 西甲 | Getafe – Sevilla | 2804540 | Crow* | 0.75 / 0.85 / 0.97 |
| 3973139812 | 2026-02-22T15:15:00+00:00 | 西甲 | Barcelona – Levante | 2804537 | Crow* | 6.0 / 0.96 / 0.86 |
| 1597490290 | 2026-02-22T17:30:00+00:00 | 西甲 | Celta Vigo – Mallorca | 2804539 | Crow* | 2.0 / 0.89 / 0.93 |
| 519656992 | 2026-02-22T20:00:00+00:00 | 西甲 | Villarreal – Valencia | 2804543 | Crow* | 1.5 / 0.96 / 0.86 |
| 3442679220 | 2026-02-23T20:00:00+00:00 | 西甲 | CD Alaves – Girona | 2804534 | Crow* | 1.0 / 0.86 / 0.96 |
| 2558494656 | 2026-02-27T20:00:00+00:00 | 西甲 | Levante – CD Alaves | 2804548 | Crow* | 0.0 / 0.84 / 0.98 |
| 2224617973 | 2026-02-28T13:00:00+00:00 | 西甲 | Rayo Vallecano – Athletic Club | 2804550 | Crow* | 0.5 / 0.91 / 0.91 |
| 2713188601 | 2026-02-28T15:15:00+00:00 | 西甲 | Barcelona – Villarreal | 2804544 | Crow* | 4.5 / 0.88 / 0.94 |
| 518955221 | 2026-02-28T17:30:00+00:00 | 西甲 | Mallorca – Real Sociedad | 2804549 | Crow* | -0.75 / 0.9 / 0.92 |
| 3536332080 | 2026-02-28T20:00:00+00:00 | 西甲 | Real Oviedo – Atletico Madrid | 2804552 | Crow* | -1.25 / 0.92 / 0.9 |
| 698091702 | 2026-03-01T13:00:00+00:00 | 西甲 | Elche – Espanyol | 2804546 | Crow* | 1.0 / 0.94 / 0.88 |
| 1808712479 | 2026-03-01T15:15:00+00:00 | 西甲 | Valencia – Osasuna | 2804553 | Crow* | 0.5 / 0.9 / 0.92 |
| 2138133817 | 2026-03-01T17:30:00+00:00 | 西甲 | Real Betis – Sevilla | 2804545 | Crow* | 1.25 / 0.88 / 0.94 |
| 2110676126 | 2026-03-01T20:00:00+00:00 | 西甲 | Girona – Celta Vigo | 2804547 | Crow* | 0.75 / 0.97 / 0.85 |
| 697194386 | 2026-03-02T20:00:00+00:00 | 西甲 | Real Madrid – Getafe | 2804551 | Crow* | 3.75 / 0.85 / 0.97 |
| 3563404030 | 2026-03-04T18:00:00+00:00 | 西甲 | Rayo Vallecano – Real Oviedo | 2804519 | Crow* | 2.25 / 0.91 / 0.91 |
| 2311143207 | 2026-03-06T20:00:00+00:00 | 西甲 | Celta Vigo – Real Madrid | 2804556 | Crow* | -0.5 / 0.91 / 0.91 |
| 3392047473 | 2026-03-07T13:00:00+00:00 | 西甲 | Osasuna – Mallorca | 2804560 | Crow* | 2.0 / 0.85 / 0.97 |
| 4291313598 | 2026-03-07T15:15:00+00:00 | 西甲 | Levante – Girona | 2804559 | Crow* | 0.0 / 0.91 / 0.91 |
| 588237419 | 2026-03-07T17:30:00+00:00 | 西甲 | Atletico Madrid – Real Sociedad | 2804555 | Crow* | 2.25 / 0.97 / 0.85 |
| 840692539 | 2026-03-07T20:00:00+00:00 | 西甲 | Athletic Club – Barcelona | 2804554 | Crow* | -1.25 / 0.91 / 0.91 |
| 157830879 | 2026-03-08T13:00:00+00:00 | 西甲 | Villarreal – Elche | 2804563 | Crow* | 2.0 / 0.97 / 0.85 |
| 945353462 | 2026-03-08T15:15:00+00:00 | 西甲 | Getafe – Real Betis | 2804558 | Crow* | 0.75 / 0.97 / 0.85 |
| 1110926028 | 2026-03-08T17:30:00+00:00 | 西甲 | Sevilla – Rayo Vallecano | 2804561 | Crow* | 0.5 / 0.9 / 0.92 |
| 3804176180 | 2026-03-08T20:00:00+00:00 | 西甲 | Valencia – CD Alaves | 2804562 | Crow* | 1.5 / 0.94 / 0.88 |
| 2913163704 | 2026-03-09T20:00:00+00:00 | 西甲 | Espanyol – Real Oviedo | 2804557 | Crow* | 1.75 / 0.9 / 0.92 |
| 388687613 | 2026-03-13T20:00:00+00:00 | 西甲 | CD Alaves – Villarreal | 2804564 | Crow* | 0.75 / 0.97 / 0.85 |
| 1421717030 | 2026-03-14T13:00:00+00:00 | 西甲 | Girona – Athletic Club | 2804568 | Crow* | 0.0 / 0.88 / 0.94 |
| 2945833177 | 2026-03-14T15:15:00+00:00 | 西甲 | Atletico Madrid – Getafe | 2804565 | Crow* | 2.5 / 0.85 / 0.97 |
| 2386080831 | 2026-03-14T17:30:00+00:00 | 西甲 | Real Oviedo – Valencia | 2804573 | Crow* | 0.25 / 0.92 / 0.9 |
| 3976880962 | 2026-03-14T20:00:00+00:00 | 西甲 | Real Madrid – Elche | 2804571 | Crow* | 3.75 / 0.94 / 0.88 |
| 1957961650 | 2026-03-15T13:00:00+00:00 | 西甲 | Mallorca – Espanyol | 2804569 | Crow* | 0.0 / 0.85 / 0.97 |
| 1251987676 | 2026-03-15T15:15:00+00:00 | 西甲 | Barcelona – Sevilla | 2804566 | Crow* | 4.5 / 1.0 / 0.82 |
| 645362170 | 2026-03-15T17:30:00+00:00 | 西甲 | Real Betis – Celta Vigo | 2804567 | Crow* | 1.25 / 0.85 / 0.97 |
| 4279653092 | 2026-03-15T20:00:00+00:00 | 西甲 | Real Sociedad – Osasuna | 2804572 | Crow* | 1.5 / 0.85 / 0.97 |
| 3615605198 | 2026-03-16T20:00:00+00:00 | 西甲 | Rayo Vallecano – Levante | 2804570 | Crow* | 2.75 / 0.92 / 0.9 |
| 171459944 | 2026-03-20T20:00:00+00:00 | 西甲 | Villarreal – Real Sociedad | 2804583 | Crow* | 0.5 / 0.88 / 0.94 |
| 17101717 | 2026-03-21T13:00:00+00:00 | 西甲 | Elche – Mallorca | 2804577 | Crow* | 2.0 / 0.91 / 0.91 |
| 4072930096 | 2026-03-21T15:15:00+00:00 | 西甲 | Espanyol – Getafe | 2804578 | Crow* | 1.25 / 0.98 / 0.84 |
| 666100182 | 2026-03-21T17:30:00+00:00 | 西甲 | Levante – Real Oviedo | 2804579 | Crow* | 1.25 / 0.97 / 0.85 |
| 3104113631 | 2026-03-21T17:30:00+00:00 | 西甲 | Osasuna – Girona | 2804580 | Crow* | 1.5 / 0.85 / 0.97 |
| 4118880616 | 2026-03-21T20:00:00+00:00 | 西甲 | Sevilla – Valencia | 2804582 | Crow* | 1.5 / 0.92 / 0.9 |
| 782240265 | 2026-03-22T13:00:00+00:00 | 西甲 | Barcelona – Rayo Vallecano | 2804575 | Crow* | 4.0 / 0.78 / 1.04 |
| 1599711872 | 2026-03-22T15:15:00+00:00 | 西甲 | Celta Vigo – CD Alaves | 2804576 | Crow* | 1.25 / 0.97 / 0.85 |
| 1566910075 | 2026-03-22T17:30:00+00:00 | 西甲 | Athletic Club – Real Betis | 2804574 | Crow* | 1.75 / 0.91 / 0.91 |
| 3013826926 | 2026-03-22T20:00:00+00:00 | 西甲 | Real Madrid – Atletico Madrid | 2804581 | Crow* | 1.5 / 0.87 / 0.95 |
| 597847651 | 2026-04-03T19:00:00+00:00 | 西甲 | Rayo Vallecano – Elche | 2804590 | Crow* | 2.0 / 0.86 / 0.96 |
| 3802598418 | 2026-04-04T12:00:00+00:00 | 西甲 | Real Sociedad – Levante | 2804591 | Crow* | 2.5 / 0.85 / 0.97 |
| 146282956 | 2026-04-04T14:15:00+00:00 | 西甲 | Mallorca – Real Madrid | 2804589 | Crow* | -2.5 / 0.96 / 0.86 |
| 2734773003 | 2026-04-04T16:30:00+00:00 | 西甲 | Real Betis – Espanyol | 2804586 | Crow* | 1.5 / 0.85 / 0.97 |
| 280735474 | 2026-04-04T19:00:00+00:00 | 西甲 | Atletico Madrid – Barcelona | 2804585 | Crow* | -0.5 / 0.96 / 0.86 |
| 2581377181 | 2026-04-05T12:00:00+00:00 | 西甲 | Getafe – Athletic Club | 2804587 | Crow* | 0.0 / 0.97 / 0.85 |
| 3416025364 | 2026-04-05T14:15:00+00:00 | 西甲 | Valencia – Celta Vigo | 2804593 | Crow* | 1.0 / 0.86 / 0.96 |
| 3605177274 | 2026-04-05T16:30:00+00:00 | 西甲 | Real Oviedo – Sevilla | 2804592 | Crow* | 0.0 / 0.91 / 0.91 |
| 3618006114 | 2026-04-05T19:00:00+00:00 | 西甲 | CD Alaves – Osasuna | 2804584 | Crow* | 0.75 / 1.0 / 0.82 |
| 1884511611 | 2026-04-06T19:00:00+00:00 | 西甲 | Girona – Villarreal | 2804588 | Crow* | 0.5 / 0.93 / 0.89 |
| 1311586521 | 2026-04-10T19:00:00+00:00 | 西甲 | Real Madrid – Girona | 2804601 | Crow* | 3.75 / 0.97 / 0.85 |
| 2123474460 | 2026-04-11T12:00:00+00:00 | 西甲 | Real Sociedad – CD Alaves | 2804602 | Crow* | 1.75 / 0.9 / 0.92 |
| 2995872028 | 2026-04-11T14:15:00+00:00 | 西甲 | Elche – Valencia | 2804597 | Crow* | 0.75 / 0.92 / 0.9 |
| 780926536 | 2026-04-11T16:30:00+00:00 | 西甲 | Barcelona – Espanyol | 2804595 | Crow* | 4.5 / 0.9 / 0.92 |
| 1747596678 | 2026-04-11T19:00:00+00:00 | 西甲 | Sevilla – Atletico Madrid | 2804603 | Crow* | 0.25 / 0.89 / 0.93 |
| 3216965329 | 2026-04-12T12:00:00+00:00 | 西甲 | Osasuna – Real Betis | 2804600 | Crow* | 1.0 / 0.95 / 0.87 |
| 318747732 | 2026-04-12T14:15:00+00:00 | 西甲 | Mallorca – Rayo Vallecano | 2804599 | Crow* | 0.0 / 0.96 / 0.86 |
| 4205283136 | 2026-04-12T16:30:00+00:00 | 西甲 | Celta Vigo – Real Oviedo | 2804596 | Crow* | 2.0 / 0.96 / 0.86 |
| 1818008347 | 2026-04-12T19:00:00+00:00 | 西甲 | Athletic Club – Villarreal | 2804594 | Crow* | 2.25 / 0.92 / 0.9 |
| 2804959354 | 2026-04-13T19:00:00+00:00 | 西甲 | Levante – Getafe | 2804598 | Crow* | 0.5 / 0.96 / 0.86 |

## 附录 B：19/20–21/22 Big5 `corner_asian` 老季候选缺口

- 共 451 场：均为 `fixtures` 完赛且 5Dollar Bet365 opening/closing 都没有有效让角线+双方水位的比赛，是上文 A 类球探历史采集候选；不代表球探源站已核实有盘。

| fixture_id | 赛季 | UTC开赛 | 联赛 | 比赛 |
|---:|---|---|---|---|
| 2608621898 | 19/20 | 2019-08-10T15:30:00+00:00 | 法甲 | Marseille – Reims |
| 685193991 | 19/20 | 2019-08-10T18:00:00+00:00 | 法甲 | Angers – Bordeaux |
| 2578874592 | 19/20 | 2019-08-10T18:00:00+00:00 | 法甲 | Brest – Toulouse |
| 3489065085 | 19/20 | 2019-08-10T18:00:00+00:00 | 法甲 | Nice – Amiens |
| 3791365832 | 19/20 | 2019-08-10T18:00:00+00:00 | 法甲 | Dijon – St Etienne |
| 1627154695 | 19/20 | 2019-08-17T15:30:00+00:00 | 法甲 | Nantes – Marseille |
| 283900231 | 19/20 | 2019-08-17T18:00:00+00:00 | 法甲 | Nimes – Nice |
| 1719969523 | 19/20 | 2019-08-17T18:00:00+00:00 | 法甲 | Amiens – Lille |
| 2384716363 | 19/20 | 2019-08-17T18:00:00+00:00 | 法甲 | Toulouse – Dijon |
| 4139248071 | 19/20 | 2019-08-17T18:00:00+00:00 | 法甲 | Bordeaux – Montpellier |
| 417053788 | 19/20 | 2019-08-24T18:00:00+00:00 | 法甲 | Angers – Metz |
| 1551788974 | 19/20 | 2019-08-24T18:00:00+00:00 | 法甲 | Dijon – Bordeaux |
| 1587224381 | 19/20 | 2019-08-24T18:00:00+00:00 | 法甲 | Brest – Reims |
| 2095486630 | 19/20 | 2019-08-24T18:00:00+00:00 | 法甲 | Amiens – Nantes |
| 1999586709 | 19/20 | 2019-08-31T15:30:00+00:00 | 法甲 | Lyon – Bordeaux |
| 261154029 | 19/20 | 2019-08-31T18:00:00+00:00 | 法甲 | Toulouse – Amiens |
| 1586701429 | 19/20 | 2019-08-31T18:00:00+00:00 | 法甲 | Nimes – Brest |
| 2901050201 | 19/20 | 2019-08-31T18:00:00+00:00 | 法甲 | Angers – Dijon |
| 3289870562 | 19/20 | 2019-08-31T18:00:00+00:00 | 法甲 | Nantes – Montpellier |
| 3068892901 | 19/20 | 2019-09-01T13:00:00+00:00 | 法甲 | Rennes – Nice |
| 3521654278 | 19/20 | 2019-09-13T17:00:00+00:00 | 法甲 | Lille – Angers |
| 1789318375 | 19/20 | 2019-09-14T15:30:00+00:00 | 法甲 | PSG – Strasbourg |
| 2868685654 | 19/20 | 2019-09-14T18:00:00+00:00 | 法甲 | Dijon – Nimes |
| 3135505631 | 19/20 | 2019-09-14T18:00:00+00:00 | 法甲 | Brest – Rennes |
| 3402733736 | 19/20 | 2019-09-14T18:00:00+00:00 | 法甲 | Montpellier – Nice |
| 783245135 | 19/20 | 2019-09-21T15:30:00+00:00 | 法甲 | Marseille – Montpellier |
| 1293610572 | 19/20 | 2019-09-21T18:00:00+00:00 | 法甲 | Nimes – Toulouse |
| 2955592516 | 19/20 | 2019-09-21T18:00:00+00:00 | 法甲 | Metz – Amiens |
| 3130049073 | 19/20 | 2019-09-21T18:00:00+00:00 | 法甲 | Nice – Dijon |
| 3957173709 | 19/20 | 2019-09-21T18:00:00+00:00 | 法甲 | Bordeaux – Brest |
| 317366212 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | Lille – Strasbourg |
| 771449951 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | Amiens – Bordeaux |
| 1255087866 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | Nantes – Rennes |
| 1443573696 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | Montpellier – Nimes |
| 1750193735 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | Toulouse – Angers |
| 3036150951 | 19/20 | 2019-09-25T17:00:00+00:00 | 法甲 | St Etienne – Metz |
| 3660594873 | 19/20 | 2019-09-28T15:30:00+00:00 | 法甲 | Bordeaux – PSG |
| 987087076 | 19/20 | 2019-09-28T18:00:00+00:00 | 法甲 | Angers – Amiens |
| 2310523130 | 19/20 | 2019-09-28T18:00:00+00:00 | 法甲 | Reims – Dijon |
| 3979193687 | 19/20 | 2019-09-28T18:00:00+00:00 | 法甲 | Monaco – Brest |
| 4146647522 | 19/20 | 2019-09-28T18:00:00+00:00 | 法甲 | Metz – Toulouse |
| 3777025494 | 19/20 | 2019-10-05T15:30:00+00:00 | 法甲 | PSG – Angers |
| 3147527074 | 19/20 | 2019-10-05T18:00:00+00:00 | 法甲 | Dijon – Strasbourg |
| 3313496944 | 19/20 | 2019-10-05T18:00:00+00:00 | 法甲 | Brest – Metz |
| 3641429158 | 19/20 | 2019-10-05T18:00:00+00:00 | 法甲 | Nantes – Nice |
| 3780759354 | 19/20 | 2019-10-05T18:00:00+00:00 | 法甲 | Toulouse – Bordeaux |
| 1373293836 | 19/20 | 2019-10-19T15:30:00+00:00 | 法甲 | Lyon – Dijon |
| 688455142 | 19/20 | 2019-10-19T18:00:00+00:00 | 法甲 | Metz – Nantes |
| 1242262458 | 19/20 | 2019-10-19T18:00:00+00:00 | 法甲 | Reims – Montpellier |
| 3110830970 | 19/20 | 2019-10-19T18:00:00+00:00 | 法甲 | Toulouse – Lille |
| 3241440444 | 19/20 | 2019-10-19T18:00:00+00:00 | 法甲 | Nimes – Amiens |
| 3393210188 | 19/20 | 2019-10-19T18:00:00+00:00 | 法甲 | Angers – Brest |
| 1893964932 | 19/20 | 2019-10-26T15:30:00+00:00 | 法甲 | Lille – Bordeaux |
| 47246511 | 19/20 | 2019-10-26T18:00:00+00:00 | 法甲 | Reims – Nimes |
| 692271325 | 19/20 | 2019-10-26T18:00:00+00:00 | 法甲 | Strasbourg – Nice |
| 1516706373 | 19/20 | 2019-10-26T18:00:00+00:00 | 法甲 | Montpellier – Angers |
| 2156405377 | 19/20 | 2019-10-26T18:00:00+00:00 | 法甲 | Brest – Dijon |
| 683456207 | 19/20 | 2019-11-02T16:30:00+00:00 | 法甲 | Marseille – Lille |
| 1542361824 | 19/20 | 2019-11-02T19:00:00+00:00 | 法甲 | Angers – Strasbourg |
| 1600745182 | 19/20 | 2019-11-02T19:00:00+00:00 | 法甲 | Amiens – Brest |
| 3738296762 | 19/20 | 2019-11-02T19:00:00+00:00 | 法甲 | Toulouse – Lyon |
| 4178602282 | 19/20 | 2019-11-02T19:00:00+00:00 | 法甲 | Metz – Montpellier |
| 672449441 | 19/20 | 2019-11-09T16:30:00+00:00 | 法甲 | Brest – PSG |
| 745345807 | 19/20 | 2019-11-09T19:00:00+00:00 | 法甲 | Lille – Metz |
| 1932339077 | 19/20 | 2019-11-09T19:00:00+00:00 | 法甲 | Monaco – Dijon |
| 3666016875 | 19/20 | 2019-11-09T19:00:00+00:00 | 法甲 | Reims – Angers |
| 3676335315 | 19/20 | 2019-11-09T19:00:00+00:00 | 法甲 | Strasbourg – Nimes |
| 4206618795 | 19/20 | 2019-11-10T16:00:00+00:00 | 法甲 | Montpellier – Toulouse |
| 1045112966 | 19/20 | 2019-11-23T16:30:00+00:00 | 法甲 | Lyon – Nice |
| 1067288537 | 19/20 | 2019-11-23T19:00:00+00:00 | 法甲 | Brest – Nantes |
| 1188539822 | 19/20 | 2019-11-23T19:00:00+00:00 | 法甲 | Amiens – Strasbourg |
| 1280059949 | 19/20 | 2019-11-23T19:00:00+00:00 | 法甲 | Dijon – Rennes |
| 1896842545 | 19/20 | 2019-11-23T19:00:00+00:00 | 法甲 | Angers – Nimes |
| 2439725610 | 19/20 | 2019-11-23T19:00:00+00:00 | 法甲 | Metz – Reims |
| 78340239 | 19/20 | 2019-11-24T14:00:00+00:00 | 法甲 | Bordeaux – Monaco |
| 2296896825 | 19/20 | 2019-11-30T16:30:00+00:00 | 法甲 | Strasbourg – Lyon |
| 127255731 | 19/20 | 2019-11-30T19:00:00+00:00 | 法甲 | Nice – Angers |
| 838345136 | 19/20 | 2019-11-30T19:00:00+00:00 | 法甲 | Montpellier – Amiens |
| 3325486790 | 19/20 | 2019-11-30T19:00:00+00:00 | 法甲 | Nimes – Metz |
| 3475165691 | 19/20 | 2019-11-30T19:00:00+00:00 | 法甲 | Lille – Dijon |
| 1333613050 | 19/20 | 2019-12-01T14:00:00+00:00 | 法甲 | Nantes – Toulouse |
| 1896349075 | 19/20 | 2019-12-03T18:00:00+00:00 | 法甲 | Brest – Strasbourg |
| 3337982203 | 19/20 | 2019-12-03T18:00:00+00:00 | 法甲 | Bordeaux – Nimes |
| 862049406 | 19/20 | 2019-12-04T18:00:00+00:00 | 法甲 | Dijon – Montpellier |
| 1079841819 | 19/20 | 2019-12-04T18:00:00+00:00 | 法甲 | St Etienne – Nice |
| 2513195842 | 19/20 | 2019-12-04T18:00:00+00:00 | 法甲 | Metz – Rennes |
| 3789903627 | 19/20 | 2019-12-06T18:00:00+00:00 | 法甲 | Lille – Brest |
| 2159336419 | 19/20 | 2019-12-07T16:30:00+00:00 | 法甲 | Montpellier – PSG |
| 598639519 | 19/20 | 2019-12-07T19:00:00+00:00 | 法甲 | Rennes – Angers |
| 1587994942 | 19/20 | 2019-12-07T19:00:00+00:00 | 法甲 | Strasbourg – Toulouse |
| 3336890464 | 19/20 | 2019-12-07T19:00:00+00:00 | 法甲 | Nice – Metz |
| 2724481343 | 19/20 | 2019-12-08T14:00:00+00:00 | 法甲 | Reims – St Etienne |
| 3898496456 | 19/20 | 2019-12-14T16:30:00+00:00 | 法甲 | Metz – Marseille |
| 239640208 | 19/20 | 2019-12-14T19:00:00+00:00 | 法甲 | Toulouse – Reims |
| 1027274247 | 19/20 | 2019-12-14T19:00:00+00:00 | 法甲 | Nimes – Nantes |
| 2618158664 | 19/20 | 2019-12-14T19:00:00+00:00 | 法甲 | Amiens – Dijon |
| 4058871567 | 19/20 | 2019-12-14T19:00:00+00:00 | 法甲 | Brest – Nice |
| 169690037 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Nice – Toulouse |
| 910901835 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Strasbourg – St Etienne |
| 1298368797 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Rennes – Bordeaux |
| 1778541604 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Monaco – Lille |
| 1870786126 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Nantes – Angers |
| 2063571391 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Dijon – Metz |
| 3376109507 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Montpellier – Brest |
| 3500251972 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Marseille – Nimes |
| 4244210251 | 19/20 | 2019-12-21T19:45:00+00:00 | 法甲 | Reims – Lyon |
| 1871206699 | 19/20 | 2020-01-11T16:30:00+00:00 | 法甲 | Bordeaux – Lyon |
| 1918803263 | 19/20 | 2020-01-11T19:00:00+00:00 | 法甲 | Nimes – Reims |
| 2422021166 | 19/20 | 2020-01-11T19:00:00+00:00 | 法甲 | Angers – Nice |
| 2919765643 | 19/20 | 2020-01-11T19:00:00+00:00 | 法甲 | Amiens – Montpellier |
| 3696021047 | 19/20 | 2020-01-11T19:00:00+00:00 | 法甲 | Toulouse – Brest |
| 921738642 | 19/20 | 2020-01-15T18:00:00+00:00 | 法甲 | Nimes – Rennes |
| 3190707306 | 19/20 | 2020-01-15T18:00:00+00:00 | 法甲 | Amiens – Reims |
| 3389314605 | 19/20 | 2020-01-24T19:45:00+00:00 | 法甲 | Nice – Rennes |
| 878287414 | 19/20 | 2020-01-25T16:30:00+00:00 | 法甲 | Marseille – Angers |
| 656681102 | 19/20 | 2020-01-25T19:00:00+00:00 | 法甲 | Reims – Metz |
| 753670851 | 19/20 | 2020-01-25T19:00:00+00:00 | 法甲 | St Etienne – Nimes |
| 1833116091 | 19/20 | 2020-01-25T19:00:00+00:00 | 法甲 | Brest – Amiens |
| 2818587586 | 19/20 | 2020-01-25T19:00:00+00:00 | 法甲 | Montpellier – Dijon |
| 1964095083 | 19/20 | 2020-02-01T16:30:00+00:00 | 法甲 | PSG – Montpellier |
| 699538038 | 19/20 | 2020-02-01T19:00:00+00:00 | 法甲 | Amiens – Toulouse |
| 984840823 | 19/20 | 2020-02-01T19:00:00+00:00 | 法甲 | Dijon – Brest |
| 1148893105 | 19/20 | 2020-02-01T19:00:00+00:00 | 法甲 | Nimes – Monaco |
| 2862873653 | 19/20 | 2020-02-01T19:00:00+00:00 | 法甲 | Angers – Reims |
| 2665476991 | 19/20 | 2020-02-04T18:00:00+00:00 | 法甲 | Monaco – Angers |
| 1966433790 | 19/20 | 2020-02-05T18:00:00+00:00 | 法甲 | Brest – Bordeaux |
| 2106385411 | 19/20 | 2020-02-05T18:00:00+00:00 | 法甲 | Nimes – Dijon |
| 2669754276 | 19/20 | 2020-02-05T18:00:00+00:00 | 法甲 | Montpellier – Metz |
| 3639774185 | 19/20 | 2020-02-05T18:00:00+00:00 | 法甲 | Reims – Nice |
| 4182463263 | 19/20 | 2020-02-05T18:00:00+00:00 | 法甲 | Toulouse – Strasbourg |
| 1140084739 | 19/20 | 2020-02-08T16:30:00+00:00 | 法甲 | Marseille – Toulouse |
| 1155323164 | 19/20 | 2020-02-08T19:00:00+00:00 | 法甲 | Metz – Bordeaux |
| 1877560105 | 19/20 | 2020-02-08T19:00:00+00:00 | 法甲 | Dijon – Nantes |
| 2511099285 | 19/20 | 2020-02-08T19:00:00+00:00 | 法甲 | Nice – Nimes |
| 3593627398 | 19/20 | 2020-02-08T19:00:00+00:00 | 法甲 | Amiens – Monaco |
| 2344906642 | 19/20 | 2020-02-15T16:30:00+00:00 | 法甲 | Amiens – PSG |
| 980915224 | 19/20 | 2020-02-15T19:00:00+00:00 | 法甲 | Nantes – Metz |
| 1397199676 | 19/20 | 2020-02-15T19:00:00+00:00 | 法甲 | Toulouse – Nice |
| 2856204574 | 19/20 | 2020-02-15T19:00:00+00:00 | 法甲 | Nimes – Angers |
| 89756443 | 19/20 | 2020-02-16T16:00:00+00:00 | 法甲 | Reims – Rennes |
| 3133012793 | 19/20 | 2020-02-16T16:00:00+00:00 | 法甲 | Brest – St Etienne |
| 658088056 | 19/20 | 2020-02-21T18:00:00+00:00 | 法甲 | Nice – Brest |
| 2364587028 | 19/20 | 2020-02-22T16:30:00+00:00 | 法甲 | Marseille – Nantes |
| 1416645095 | 19/20 | 2020-02-22T19:00:00+00:00 | 法甲 | Strasbourg – Amiens |
| 3718844293 | 19/20 | 2020-02-22T19:00:00+00:00 | 法甲 | Angers – Montpellier |
| 3767497788 | 19/20 | 2020-02-22T19:00:00+00:00 | 法甲 | Dijon – Monaco |
| 1856937607 | 19/20 | 2020-02-29T16:30:00+00:00 | 法甲 | PSG – Dijon |
| 592492894 | 19/20 | 2020-02-29T19:00:00+00:00 | 法甲 | Amiens – Metz |
| 761361429 | 19/20 | 2020-02-29T19:00:00+00:00 | 法甲 | Brest – Angers |
| 3219135217 | 19/20 | 2020-02-29T19:00:00+00:00 | 法甲 | Toulouse – Rennes |
| 4040018746 | 19/20 | 2020-02-29T19:00:00+00:00 | 法甲 | Montpellier – Strasbourg |
| 4253454040 | 19/20 | 2020-02-29T19:00:00+00:00 | 法甲 | Monaco – Reims |
| 1331496985 | 19/20 | 2020-03-07T19:00:00+00:00 | 法甲 | Angers – Nantes |
| 1356013588 | 19/20 | 2020-03-07T19:00:00+00:00 | 法甲 | Dijon – Toulouse |
| 2684015554 | 19/20 | 2020-03-07T19:00:00+00:00 | 法甲 | Reims – Brest |
| 4132701161 | 19/20 | 2020-03-07T19:00:00+00:00 | 法甲 | Metz – Nimes |
| 1718554374 | 19/20 | 2019-08-18T13:00:00+00:00 | 英超 | Sheff Utd – Crystal Palace |
| 2194643708 | 19/20 | 2019-08-18T15:30:00+00:00 | 英超 | Chelsea – Leicester |
| 2572383081 | 19/20 | 2019-08-19T19:00:00+00:00 | 英超 | Wolverhampton – Man Utd |
| 1436543378 | 19/20 | 2020-07-22T17:00:00+00:00 | 英超 | Man Utd – West Ham |
| 1496810512 | 19/20 | 2020-07-22T19:15:00+00:00 | 英超 | Liverpool – Chelsea |
| 1244994713 | 20/21 | 2020-09-26T16:30:00+00:00 | 德甲 | Schalke – Werder Bremen |
| 1773102532 | 20/21 | 2021-01-29T19:30:00+00:00 | 德甲 | VfB Stuttgart – Mainz |
| 1866771750 | 20/21 | 2021-01-30T14:30:00+00:00 | 德甲 | Bayern Munich – TSG Hoffenheim |
| 2701245805 | 20/21 | 2021-01-30T14:30:00+00:00 | 德甲 | Eintracht Frankfurt – Hertha Berlin |
| 2949671162 | 20/21 | 2021-01-30T14:30:00+00:00 | 德甲 | Union Berlin – Borussia M'gladbach |
| 3560184446 | 20/21 | 2021-01-30T14:30:00+00:00 | 德甲 | Werder Bremen – Schalke |
| 3702341681 | 20/21 | 2021-01-30T14:30:00+00:00 | 德甲 | Borussia Dortmund – Augsburg |
| 2729037017 | 20/21 | 2020-09-19T16:00:00+00:00 | 意甲 | Fiorentina – Torino |
| 834586671 | 20/21 | 2020-09-20T10:30:00+00:00 | 意甲 | Parma – Napoli |
| 3801622425 | 20/21 | 2020-09-20T13:00:00+00:00 | 意甲 | Genoa – Crotone |
| 1617521290 | 20/21 | 2020-09-20T16:00:00+00:00 | 意甲 | Sassuolo – Cagliari |
| 2003256264 | 20/21 | 2020-11-01T14:00:00+00:00 | 意甲 | Torino – Lazio |
| 1503792612 | 20/21 | 2021-01-29T19:45:00+00:00 | 意甲 | Torino – Fiorentina |
| 2964607820 | 20/21 | 2021-01-30T14:00:00+00:00 | 意甲 | Bologna – AC Milan |
| 3538912439 | 20/21 | 2021-03-19T19:45:00+00:00 | 意甲 | Parma – Genoa |
| 2359379981 | 20/21 | 2021-03-20T14:01:47+00:00 | 意甲 | Crotone – Bologna |
| 3542462334 | 20/21 | 2021-03-20T17:00:00+00:00 | 意甲 | Spezia – Cagliari |
| 1858128714 | 20/21 | 2020-08-21T16:59:51+00:00 | 法甲 | Bordeaux – Nantes |
| 2308652031 | 20/21 | 2020-08-22T15:00:00+00:00 | 法甲 | Dijon – Angers |
| 1875449278 | 20/21 | 2020-08-23T13:00:00+00:00 | 法甲 | Nimes – Brest |
| 176340575 | 20/21 | 2020-08-23T15:00:00+00:00 | 法甲 | Nice – Lens |
| 682745254 | 20/21 | 2020-08-30T13:00:00+00:00 | 法甲 | Angers – Bordeaux |
| 2463499905 | 20/21 | 2020-08-30T13:00:00+00:00 | 法甲 | St Etienne – Lorient |
| 3299734382 | 20/21 | 2020-08-30T13:00:00+00:00 | 法甲 | Nantes – Nimes |
| 2373316919 | 20/21 | 2020-09-12T15:00:00+00:00 | 法甲 | Montpellier – Nice |
| 4118975309 | 20/21 | 2020-09-12T19:00:00+00:00 | 法甲 | St Etienne – Strasbourg |
| 2609357810 | 20/21 | 2020-09-13T13:00:00+00:00 | 法甲 | Lorient – Lens |
| 3220444208 | 20/21 | 2020-09-13T13:00:00+00:00 | 法甲 | Angers – Reims |
| 3245378915 | 20/21 | 2020-09-13T13:00:00+00:00 | 法甲 | Dijon – Brest |
| 611235864 | 20/21 | 2020-09-19T15:00:00+00:00 | 法甲 | Lens – Bordeaux |
| 2917955435 | 20/21 | 2020-09-20T13:00:00+00:00 | 法甲 | Strasbourg – Dijon |
| 3128959145 | 20/21 | 2020-09-20T13:00:00+00:00 | 法甲 | Brest – Lorient |
| 3943536873 | 20/21 | 2020-09-20T13:00:00+00:00 | 法甲 | Metz – Reims |
| 1567249406 | 20/21 | 2020-09-27T13:00:00+00:00 | 法甲 | Dijon – Montpellier |
| 3456047021 | 20/21 | 2020-09-27T13:00:00+00:00 | 法甲 | Nimes – Lens |
| 3968173924 | 20/21 | 2020-09-27T13:00:00+00:00 | 法甲 | Angers – Brest |
| 1651040806 | 20/21 | 2020-10-04T13:00:00+00:00 | 法甲 | Strasbourg – Lille |
| 1755819903 | 20/21 | 2020-10-04T13:00:00+00:00 | 法甲 | Bordeaux – Dijon |
| 3378942647 | 20/21 | 2020-10-04T13:00:00+00:00 | 法甲 | Metz – Lorient |
| 2564431031 | 20/21 | 2020-10-16T17:00:00+00:00 | 法甲 | Dijon – Rennes |
| 718958340 | 20/21 | 2020-10-18T13:00:00+00:00 | 法甲 | Monaco – Montpellier |
| 1044746294 | 20/21 | 2020-10-18T13:00:00+00:00 | 法甲 | Angers – Metz |
| 4055449174 | 20/21 | 2020-10-18T13:00:00+00:00 | 法甲 | Nantes – Brest |
| 1332113433 | 20/21 | 2020-10-25T14:00:00+00:00 | 法甲 | Brest – Strasbourg |
| 1978245950 | 20/21 | 2020-10-25T14:00:00+00:00 | 法甲 | Metz – St Etienne |
| 2942410064 | 20/21 | 2020-10-25T14:00:00+00:00 | 法甲 | Montpellier – Reims |
| 297518801 | 20/21 | 2020-11-01T14:00:00+00:00 | 法甲 | Nimes – Metz |
| 814293178 | 20/21 | 2020-11-01T14:00:00+00:00 | 法甲 | Dijon – Lorient |
| 3336978829 | 20/21 | 2020-11-01T14:00:00+00:00 | 法甲 | Reims – Strasbourg |
| 1002926411 | 20/21 | 2020-11-08T14:00:00+00:00 | 法甲 | Metz – Dijon |
| 1119382889 | 20/21 | 2020-11-08T14:00:00+00:00 | 法甲 | Nimes – Angers |
| 1635201165 | 20/21 | 2020-11-08T14:00:00+00:00 | 法甲 | Lorient – Nantes |
| 3255727366 | 20/21 | 2020-11-21T16:00:00+00:00 | 法甲 | Brest – St Etienne |
| 2719536711 | 20/21 | 2020-11-22T14:00:00+00:00 | 法甲 | Reims – Nimes |
| 3806922768 | 20/21 | 2020-11-22T14:00:00+00:00 | 法甲 | Dijon – Lens |
| 3275796255 | 20/21 | 2020-11-25T18:00:00+00:00 | 法甲 | Lens – Nantes |
| 72304674 | 20/21 | 2020-11-29T14:00:00+00:00 | 法甲 | Lorient – Montpellier |
| 919739845 | 20/21 | 2020-11-29T14:00:00+00:00 | 法甲 | Lens – Angers |
| 3677508747 | 20/21 | 2020-11-29T14:00:00+00:00 | 法甲 | Metz – Brest |
| 1365223201 | 20/21 | 2020-12-06T14:00:00+00:00 | 法甲 | Nantes – Strasbourg |
| 2059729188 | 20/21 | 2020-12-06T14:00:00+00:00 | 法甲 | Dijon – St Etienne |
| 2313341549 | 20/21 | 2020-12-06T14:00:00+00:00 | 法甲 | Angers – Lorient |
| 1461752200 | 20/21 | 2020-12-13T14:00:00+00:00 | 法甲 | Nantes – Dijon |
| 2234462348 | 20/21 | 2020-12-13T14:00:00+00:00 | 法甲 | Brest – Reims |
| 3578589118 | 20/21 | 2020-12-13T14:00:00+00:00 | 法甲 | Lorient – Nimes |
| 285375545 | 20/21 | 2020-12-16T18:00:00+00:00 | 法甲 | Angers – Strasbourg |
| 588071104 | 20/21 | 2020-12-16T18:00:00+00:00 | 法甲 | Nimes – Nice |
| 1149199666 | 20/21 | 2020-12-16T18:00:00+00:00 | 法甲 | Reims – Nantes |
| 3436589592 | 20/21 | 2020-12-16T18:00:00+00:00 | 法甲 | Montpellier – Metz |
| 675051407 | 20/21 | 2020-12-16T20:00:00+00:00 | 法甲 | Monaco – Lens |
| 1615092955 | 20/21 | 2020-12-16T20:00:00+00:00 | 法甲 | Lyon – Brest |
| 1928508412 | 20/21 | 2020-12-16T20:00:00+00:00 | 法甲 | Rennes – Marseille |
| 3436690466 | 20/21 | 2020-12-16T20:00:00+00:00 | 法甲 | Bordeaux – St Etienne |
| 225795660 | 20/21 | 2020-12-20T14:00:00+00:00 | 法甲 | Nantes – Angers |
| 1989893785 | 20/21 | 2020-12-20T14:00:00+00:00 | 法甲 | St Etienne – Nimes |
| 3510810177 | 20/21 | 2020-12-20T14:00:00+00:00 | 法甲 | Strasbourg – Bordeaux |
| 2112631508 | 20/21 | 2020-12-23T18:00:00+00:00 | 法甲 | Nice – Lorient |
| 2251229625 | 20/21 | 2020-12-23T18:00:00+00:00 | 法甲 | Rennes – Metz |
| 3993551597 | 20/21 | 2020-12-23T18:00:00+00:00 | 法甲 | Nimes – Dijon |
| 1948490646 | 20/21 | 2020-12-23T20:00:00+00:00 | 法甲 | Lyon – Nantes |
| 2271431673 | 20/21 | 2020-12-23T20:00:00+00:00 | 法甲 | Monaco – St Etienne |
| 2273596422 | 20/21 | 2020-12-23T20:00:00+00:00 | 法甲 | Montpellier – Lille |
| 701751115 | 20/21 | 2021-01-06T18:00:00+00:00 | 法甲 | Lorient – Monaco |
| 1951388908 | 20/21 | 2021-01-06T18:00:00+00:00 | 法甲 | Strasbourg – Nimes |
| 3744168314 | 20/21 | 2021-01-06T18:00:00+00:00 | 法甲 | Metz – Bordeaux |
| 530580242 | 20/21 | 2021-01-06T20:00:00+00:00 | 法甲 | Lyon – Lens |
| 2259909163 | 20/21 | 2021-01-06T20:00:00+00:00 | 法甲 | Lille – Angers |
| 3521570969 | 20/21 | 2021-01-06T20:00:00+00:00 | 法甲 | Reims – Dijon |
| 190273073 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Monaco – Angers |
| 378375152 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Nimes – Lille |
| 1675995554 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Reims – St Etienne |
| 1722433781 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Metz – Nice |
| 2671517423 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Dijon – Marseille |
| 3103240865 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Bordeaux – Lorient |
| 4008399012 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Lens – Strasbourg |
| 4281016751 | 20/21 | 2021-01-09T20:00:00+00:00 | 法甲 | Montpellier – Nantes |
| 3537922781 | 20/21 | 2021-01-17T14:00:00+00:00 | 法甲 | Strasbourg – St Etienne |
| 3864618607 | 20/21 | 2021-01-17T14:00:00+00:00 | 法甲 | Nice – Bordeaux |
| 3139058654 | 20/21 | 2021-01-20T20:00:00+00:00 | 法甲 | Marseille – Lens |
| 1114360159 | 20/21 | 2021-01-24T14:00:00+00:00 | 法甲 | Dijon – Strasbourg |
| 1385798525 | 20/21 | 2021-01-24T14:00:00+00:00 | 法甲 | Reims – Brest |
| 43056036 | 20/21 | 2021-01-27T20:00:00+00:00 | 法甲 | Lorient – Dijon |
| 691330995 | 20/21 | 2021-01-29T20:00:00+00:00 | 法甲 | Lyon – Bordeaux |
| 352403188 | 20/21 | 2021-01-30T16:00:00+00:00 | 法甲 | Montpellier – Lens |
| 59519913 | 20/21 | 2021-02-07T14:00:00+00:00 | 法甲 | Montpellier – Dijon |
| 319904797 | 20/21 | 2021-02-07T14:00:00+00:00 | 法甲 | St Etienne – Metz |
| 4068735370 | 20/21 | 2021-02-07T14:00:00+00:00 | 法甲 | Nice – Angers |
| 3923577412 | 20/21 | 2021-02-13T18:00:00+00:00 | 法甲 | Reims – Lens |
| 258175327 | 20/21 | 2021-02-14T14:00:00+00:00 | 法甲 | Metz – Strasbourg |
| 1538010063 | 20/21 | 2021-02-14T14:00:00+00:00 | 法甲 | Dijon – Nimes |
| 2502848941 | 20/21 | 2021-02-14T14:00:00+00:00 | 法甲 | Angers – Nantes |
| 1668461582 | 20/21 | 2021-02-21T14:00:00+00:00 | 法甲 | Lens – Dijon |
| 2392468564 | 20/21 | 2021-02-21T14:00:00+00:00 | 法甲 | Strasbourg – Angers |
| 3045949537 | 20/21 | 2021-02-21T14:00:00+00:00 | 法甲 | Nice – Metz |
| 3015984442 | 20/21 | 2021-02-24T18:00:00+00:00 | 法甲 | Nimes – Lorient |
| 3306805307 | 20/21 | 2021-02-27T16:00:00+00:00 | 法甲 | Dijon – PSG |
| 133135730 | 20/21 | 2021-02-28T14:00:00+00:00 | 法甲 | Reims – Montpellier |
| 1774568548 | 20/21 | 2021-02-28T14:00:00+00:00 | 法甲 | Nimes – Nantes |
| 4175677206 | 20/21 | 2021-02-28T14:00:00+00:00 | 法甲 | Angers – Lens |
| 1681530776 | 20/21 | 2021-03-03T18:00:00+00:00 | 法甲 | Nice – Nimes |
| 3785765660 | 20/21 | 2021-03-03T18:00:00+00:00 | 法甲 | Brest – Dijon |
| 3978655760 | 20/21 | 2021-03-03T18:00:00+00:00 | 法甲 | Metz – Angers |
| 436673536 | 20/21 | 2021-03-03T20:00:00+00:00 | 法甲 | Montpellier – Lorient |
| 3278824278 | 20/21 | 2021-03-03T20:00:00+00:00 | 法甲 | Nantes – Reims |
| 3542807380 | 20/21 | 2021-03-12T20:00:00+00:00 | 法甲 | Reims – Lyon |
| 1064478654 | 20/21 | 2021-03-14T14:00:00+00:00 | 法甲 | Dijon – Bordeaux |
| 1382939678 | 20/21 | 2021-03-14T14:00:00+00:00 | 法甲 | Lorient – Nice |
| 1651932394 | 20/21 | 2021-03-14T14:00:00+00:00 | 法甲 | Lens – Metz |
| 969850554 | 20/21 | 2021-03-19T20:00:00+00:00 | 法甲 | St Etienne – Monaco |
| 715802090 | 20/21 | 2021-03-20T16:00:00+00:00 | 法甲 | Nice – Marseille |
| 1292961295 | 20/21 | 2021-03-21T14:00:00+00:00 | 法甲 | Dijon – Reims |
| 1761794584 | 20/21 | 2021-03-21T14:00:00+00:00 | 法甲 | Montpellier – Bordeaux |
| 2374312317 | 20/21 | 2021-03-21T14:00:00+00:00 | 法甲 | Brest – Angers |
| 2644726022 | 20/21 | 2021-03-21T14:00:00+00:00 | 法甲 | Nantes – Lorient |
| 1699468037 | 20/21 | 2021-04-04T13:00:00+00:00 | 法甲 | Lorient – Brest |
| 2614504392 | 20/21 | 2021-04-04T13:00:00+00:00 | 法甲 | Bordeaux – Strasbourg |
| 2905540049 | 20/21 | 2021-04-04T13:00:00+00:00 | 法甲 | Nantes – Nice |
| 777712360 | 20/21 | 2021-04-11T13:00:00+00:00 | 法甲 | Nice – Reims |
| 1209428151 | 20/21 | 2021-04-11T13:00:00+00:00 | 法甲 | Lens – Lorient |
| 2686797947 | 20/21 | 2021-04-11T13:00:00+00:00 | 法甲 | Brest – Nimes |
| 2425320988 | 20/21 | 2021-04-18T13:00:00+00:00 | 法甲 | Dijon – Nice |
| 2505697571 | 20/21 | 2021-04-18T13:00:00+00:00 | 法甲 | Reims – Metz |
| 3080734326 | 20/21 | 2021-04-18T13:00:00+00:00 | 法甲 | Nimes – Strasbourg |
| 945224241 | 20/21 | 2021-04-25T13:00:00+00:00 | 法甲 | Lens – Nimes |
| 3298501741 | 20/21 | 2021-04-25T13:00:00+00:00 | 法甲 | Rennes – Dijon |
| 4091275815 | 20/21 | 2021-04-25T13:00:00+00:00 | 法甲 | Strasbourg – Nantes |
| 1206758905 | 20/21 | 2021-05-02T13:00:00+00:00 | 法甲 | Lorient – Angers |
| 1739184678 | 20/21 | 2021-05-02T13:00:00+00:00 | 法甲 | Nimes – Reims |
| 1992211759 | 20/21 | 2021-05-02T13:00:00+00:00 | 法甲 | Dijon – Metz |
| 361524534 | 20/21 | 2021-05-09T13:00:00+00:00 | 法甲 | Angers – Dijon |
| 1627632669 | 20/21 | 2021-05-09T13:00:00+00:00 | 法甲 | Metz – Nimes |
| 3158111020 | 20/21 | 2021-05-09T13:00:00+00:00 | 法甲 | Nice – Brest |
| 277446110 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Nimes – Lyon |
| 719332539 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Dijon – Nantes |
| 1009430436 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Nice – Strasbourg |
| 1407157402 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Lorient – Metz |
| 2548804496 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Montpellier – Brest |
| 3511327222 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Marseille – Angers |
| 3934856783 | 20/21 | 2021-05-16T19:00:00+00:00 | 法甲 | Bordeaux – Lens |
| 145763464 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | Rennes – Nimes |
| 513748689 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | St Etienne – Dijon |
| 2557078894 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | Nantes – Montpellier |
| 3362925387 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | Strasbourg – Lorient |
| 3450435332 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | Reims – Bordeaux |
| 4139602684 | 20/21 | 2021-05-23T19:00:00+00:00 | 法甲 | Metz – Marseille |
| 837415425 | 20/21 | 2021-01-13T20:02:07+00:00 | 英超 | Tottenham – Fulham |
| 3061144805 | 20/21 | 2021-01-30T12:30:00+00:00 | 英超 | Everton – Newcastle |
| 618009414 | 20/21 | 2021-01-30T15:00:00+00:00 | 英超 | Man City – Sheff Utd |
| 676995264 | 20/21 | 2021-01-30T15:00:00+00:00 | 英超 | Crystal Palace – Wolverhampton |
| 1286821449 | 20/21 | 2021-01-30T15:00:00+00:00 | 英超 | West Brom – Fulham |
| 2367919201 | 20/21 | 2021-05-15T18:46:41+00:00 | 英超 | Brighton – West Ham |
| 2748351611 | 20/21 | 2021-01-29T20:00:00+00:00 | 西甲 | Valladolid – Huesca |
| 4036907130 | 20/21 | 2021-01-30T13:00:00+00:00 | 西甲 | Eibar – Sevilla |
| 1607606941 | 20/21 | 2021-01-30T15:15:00+00:00 | 西甲 | Real Madrid – Levante |
| 3498225175 | 21/22 | 2021-08-13T18:30:00+00:00 | 德甲 | Borussia M'gladbach – Bayern Munich |
| 450567855 | 21/22 | 2021-08-14T13:30:00+00:00 | 德甲 | Union Berlin – Bayer Leverkusen |
| 1142505636 | 21/22 | 2021-08-14T13:30:00+00:00 | 德甲 | Wolfsburg – Bochum |
| 2341394421 | 21/22 | 2021-08-14T13:30:00+00:00 | 德甲 | Arminia Bielefeld – SC Freiburg |
| 3303821469 | 21/22 | 2021-08-14T13:30:00+00:00 | 德甲 | VfB Stuttgart – Greuther Furth |
| 3485088970 | 21/22 | 2021-08-14T13:30:00+00:00 | 德甲 | Augsburg – TSG Hoffenheim |
| 3409241317 | 21/22 | 2021-08-14T16:30:00+00:00 | 德甲 | Borussia Dortmund – Eintracht Frankfurt |
| 2873222782 | 21/22 | 2021-08-15T13:30:00+00:00 | 德甲 | Mainz – RB Leipzig |
| 2004966394 | 21/22 | 2021-08-15T15:30:00+00:00 | 德甲 | Cologne – Hertha Berlin |
| 1938758502 | 21/22 | 2021-12-03T19:30:00+00:00 | 德甲 | Union Berlin – RB Leipzig |
| 1332521327 | 21/22 | 2021-12-04T14:30:00+00:00 | 德甲 | Mainz – Wolfsburg |
| 1586331377 | 21/22 | 2021-12-04T14:30:00+00:00 | 德甲 | Arminia Bielefeld – Cologne |
| 1603716281 | 21/22 | 2021-12-04T14:30:00+00:00 | 德甲 | TSG Hoffenheim – Eintracht Frankfurt |
| 3952859855 | 21/22 | 2021-12-04T14:30:00+00:00 | 德甲 | Bayer Leverkusen – Greuther Furth |
| 4203067858 | 21/22 | 2021-12-04T14:30:00+00:00 | 德甲 | Augsburg – Bochum |
| 1558353411 | 21/22 | 2021-12-04T17:30:00+00:00 | 德甲 | Borussia Dortmund – Bayern Munich |
| 4102915403 | 21/22 | 2021-12-05T14:30:00+00:00 | 德甲 | VfB Stuttgart – Hertha Berlin |
| 1128017011 | 21/22 | 2021-12-05T16:30:00+00:00 | 德甲 | Borussia M'gladbach – SC Freiburg |
| 1374197213 | 21/22 | 2022-02-06T14:30:00+00:00 | 德甲 | Borussia Dortmund – Bayer Leverkusen |
| 4076998056 | 21/22 | 2022-02-06T16:30:00+00:00 | 德甲 | Wolfsburg – Greuther Furth |
| 557787505 | 21/22 | 2021-12-04T14:00:00+00:00 | 意甲 | AC Milan – Salernitana |
| 3501423448 | 21/22 | 2021-12-04T17:00:00+00:00 | 意甲 | Roma – Inter Milan |
| 1650311711 | 21/22 | 2021-12-04T19:45:00+00:00 | 意甲 | Napoli – Atalanta |
| 4237986196 | 21/22 | 2021-12-05T11:30:00+00:00 | 意甲 | Bologna – Fiorentina |
| 3276911115 | 21/22 | 2021-12-05T14:00:00+00:00 | 意甲 | Spezia – Sassuolo |
| 3839740712 | 21/22 | 2021-12-05T14:00:00+00:00 | 意甲 | Venezia – Verona |
| 2199237729 | 21/22 | 2021-12-05T17:00:00+00:00 | 意甲 | Sampdoria – Lazio |
| 1312975115 | 21/22 | 2021-12-05T19:45:00+00:00 | 意甲 | Juventus – Genoa |
| 356135701 | 21/22 | 2021-12-06T17:30:00+00:00 | 意甲 | Empoli – Udinese |
| 355874617 | 21/22 | 2021-12-06T19:45:00+00:00 | 意甲 | Cagliari – Torino |
| 908098157 | 21/22 | 2022-02-06T11:30:00+00:00 | 意甲 | Atalanta – Cagliari |
| 3772035273 | 21/22 | 2022-02-06T14:00:00+00:00 | 意甲 | Sampdoria – Sassuolo |
| 4191902239 | 21/22 | 2022-02-06T14:00:00+00:00 | 意甲 | Bologna – Empoli |
| 3072448527 | 21/22 | 2022-02-06T14:00:33+00:00 | 意甲 | Venezia – Napoli |
| 1996067363 | 21/22 | 2022-02-06T17:00:00+00:00 | 意甲 | Udinese – Torino |
| 2551781181 | 21/22 | 2022-02-06T19:45:00+00:00 | 意甲 | Juventus – Verona |
| 2573087582 | 21/22 | 2022-02-07T19:45:00+00:00 | 意甲 | Salernitana – Spezia |
| 2222882084 | 21/22 | 2022-04-02T15:48:56+00:00 | 意甲 | Lazio – Sassuolo |
| 1159723609 | 21/22 | 2021-08-08T13:00:00+00:00 | 法甲 | Strasbourg – Angers |
| 2734511692 | 21/22 | 2021-08-08T13:00:00+00:00 | 法甲 | St Etienne – Lorient |
| 3535676835 | 21/22 | 2021-08-08T13:00:00+00:00 | 法甲 | Nice – Reims |
| 3080000084 | 21/22 | 2021-08-13T19:00:00+00:00 | 法甲 | Lorient – Monaco |
| 138930190 | 21/22 | 2021-08-14T15:00:00+00:00 | 法甲 | Lille – Nice |
| 2155307128 | 21/22 | 2021-08-14T19:00:00+00:00 | 法甲 | PSG – Strasbourg |
| 3551563101 | 21/22 | 2021-08-15T11:00:00+00:00 | 法甲 | Angers – Lyon |
| 296299614 | 21/22 | 2021-08-15T13:00:00+00:00 | 法甲 | Reims – Montpellier |
| 1357053621 | 21/22 | 2021-08-15T13:00:00+00:00 | 法甲 | Brest – Rennes |
| 3391810406 | 21/22 | 2021-08-15T13:00:00+00:00 | 法甲 | Nantes – Metz |
| 4011571145 | 21/22 | 2021-08-15T13:00:00+00:00 | 法甲 | Clermont Foot – Troyes |
| 2833534432 | 21/22 | 2021-08-15T15:00:00+00:00 | 法甲 | Lens – St Etienne |
| 1693201345 | 21/22 | 2021-08-15T18:45:00+00:00 | 法甲 | Marseille – Bordeaux |
| 987083343 | 21/22 | 2021-09-17T19:00:00+00:00 | 法甲 | Strasbourg – Metz |
| 2494799153 | 21/22 | 2021-09-18T15:00:00+00:00 | 法甲 | Lens – Lille |
| 1035144865 | 21/22 | 2021-09-18T19:00:00+00:00 | 法甲 | St Etienne – Bordeaux |
| 2409269365 | 21/22 | 2021-09-19T11:00:00+00:00 | 法甲 | Nice – Monaco |
| 1299442606 | 21/22 | 2021-09-19T13:00:00+00:00 | 法甲 | Reims – Lorient |
| 1537763233 | 21/22 | 2021-09-19T13:00:00+00:00 | 法甲 | Clermont Foot – Brest |
| 2881002721 | 21/22 | 2021-09-19T13:00:00+00:00 | 法甲 | Troyes – Montpellier |
| 88163468 | 21/22 | 2021-09-22T17:00:00+00:00 | 法甲 | Nantes – Brest |
| 1334546492 | 21/22 | 2021-09-22T17:00:00+00:00 | 法甲 | Montpellier – Bordeaux |
| 3503779921 | 21/22 | 2021-09-22T17:00:00+00:00 | 法甲 | Rennes – Clermont Foot |
| 601749426 | 21/22 | 2021-09-22T19:00:00+00:00 | 法甲 | Lorient – Nice |
| 1795694833 | 21/22 | 2021-09-22T19:00:00+00:00 | 法甲 | Lyon – Troyes |
| 2670352078 | 21/22 | 2021-09-22T19:00:00+00:00 | 法甲 | Lens – Strasbourg |
| 2132395379 | 21/22 | 2021-09-25T15:00:00+00:00 | 法甲 | St Etienne – Nice |
| 2667028698 | 21/22 | 2021-09-25T19:00:00+00:00 | 法甲 | Lyon – Lorient |
| 1360026335 | 21/22 | 2021-09-26T13:00:00+00:00 | 法甲 | Troyes – Angers |
| 3535959754 | 21/22 | 2021-09-26T13:00:00+00:00 | 法甲 | Brest – Metz |
| 2024753594 | 21/22 | 2021-12-04T16:00:00+00:00 | 法甲 | Marseille – Brest |
| 2996227261 | 21/22 | 2021-12-04T18:00:00+00:00 | 法甲 | Lille – Troyes |
| 3949600974 | 21/22 | 2021-12-04T20:00:00+00:00 | 法甲 | Lens – PSG |
| 1841212496 | 21/22 | 2021-12-05T12:00:00+00:00 | 法甲 | St Etienne – Rennes |
| 365180900 | 21/22 | 2021-12-05T14:00:00+00:00 | 法甲 | Monaco – Metz |
| 1142676638 | 21/22 | 2021-12-05T14:00:00+00:00 | 法甲 | Reims – Angers |
| 1255417680 | 21/22 | 2021-12-05T14:00:00+00:00 | 法甲 | Lorient – Nantes |
| 2500548783 | 21/22 | 2021-12-05T14:00:00+00:00 | 法甲 | Montpellier – Clermont Foot |
| 1300534883 | 21/22 | 2021-12-05T16:00:00+00:00 | 法甲 | Nice – Strasbourg |
| 1134404039 | 21/22 | 2021-12-05T19:45:00+00:00 | 法甲 | Bordeaux – Lyon |
| 3773736589 | 21/22 | 2021-12-04T12:30:00+00:00 | 英超 | West Ham – Chelsea |
| 1851054094 | 21/22 | 2021-12-04T15:00:00+00:00 | 英超 | Wolverhampton – Liverpool |
| 2460390049 | 21/22 | 2021-12-04T15:00:00+00:00 | 英超 | Newcastle – Burnley |
| 2726969991 | 21/22 | 2021-12-04T15:00:00+00:00 | 英超 | Southampton – Brighton |
| 3710685958 | 21/22 | 2021-12-04T17:30:00+00:00 | 英超 | Watford – Man City |
| 733678164 | 21/22 | 2021-12-05T14:00:00+00:00 | 英超 | Leeds – Brentford |
| 1623558829 | 21/22 | 2021-12-05T14:00:00+00:00 | 英超 | Tottenham – Norwich |
| 3472168358 | 21/22 | 2021-12-05T14:00:00+00:00 | 英超 | Man Utd – Crystal Palace |
| 3113014952 | 21/22 | 2021-12-05T16:30:00+00:00 | 英超 | Aston Villa – Leicester |
| 2553213673 | 21/22 | 2021-12-06T20:00:00+00:00 | 英超 | Everton – Arsenal |
| 104543676 | 21/22 | 2021-12-28T15:00:00+00:00 | 英超 | Watford – West Ham |
| 738470940 | 21/22 | 2021-12-28T15:00:00+00:00 | 英超 | Crystal Palace – Norwich |
| 3288216717 | 21/22 | 2021-12-28T15:00:00+00:00 | 英超 | Southampton – Tottenham |
| 809935726 | 21/22 | 2021-12-28T20:00:00+00:00 | 英超 | Leicester – Liverpool |
| 3393596202 | 21/22 | 2021-12-29T19:30:00+00:00 | 英超 | Chelsea – Brighton |
| 1872193946 | 21/22 | 2021-12-29T20:15:00+00:00 | 英超 | Brentford – Man City |
| 4022944425 | 21/22 | 2021-12-30T20:15:00+00:00 | 英超 | Man Utd – Burnley |
| 3918833662 | 21/22 | 2021-08-13T19:00:00+00:00 | 西甲 | Valencia – Getafe |
| 580196129 | 21/22 | 2021-08-14T17:30:00+00:00 | 西甲 | Cadiz – Levante |
| 1705394572 | 21/22 | 2021-08-14T17:30:00+00:00 | 西甲 | Mallorca – Real Betis |
| 350685207 | 21/22 | 2021-08-14T20:00:00+00:00 | 西甲 | CD Alaves – Real Madrid |
| 462534249 | 21/22 | 2021-08-14T20:00:40+00:00 | 西甲 | Osasuna – Espanyol |
| 3366279944 | 21/22 | 2021-08-15T15:30:00+00:00 | 西甲 | Celta Vigo – Atletico Madrid |
| 4103415559 | 21/22 | 2021-08-15T18:00:00+00:00 | 西甲 | Barcelona – Real Sociedad |
| 2283847916 | 21/22 | 2021-08-15T20:15:00+00:00 | 西甲 | Sevilla – Rayo Vallecano |
| 1702145831 | 21/22 | 2021-08-16T18:00:00+00:00 | 西甲 | Villarreal – Granada |
| 928266427 | 21/22 | 2021-08-16T20:00:00+00:00 | 西甲 | Elche – Athletic Bilbao |
| 84533634 | 21/22 | 2021-12-03T20:00:00+00:00 | 西甲 | Granada – CD Alaves |
| 3519107538 | 21/22 | 2021-12-04T13:00:00+00:00 | 西甲 | Sevilla – Villarreal |
| 267416977 | 21/22 | 2021-12-04T15:15:00+00:00 | 西甲 | Barcelona – Real Betis |
| 157165837 | 21/22 | 2021-12-04T17:30:00+00:00 | 西甲 | Atletico Madrid – Mallorca |
| 1291670754 | 21/22 | 2021-12-04T20:00:00+00:00 | 西甲 | Real Sociedad – Real Madrid |
| 2051147548 | 21/22 | 2021-12-05T13:00:00+00:00 | 西甲 | Rayo Vallecano – Espanyol |
| 1571938393 | 21/22 | 2021-12-05T15:15:00+00:00 | 西甲 | Elche – Cadiz |
| 3234181304 | 21/22 | 2021-12-05T17:30:00+00:00 | 西甲 | Levante – Osasuna |
| 2333415810 | 21/22 | 2021-12-05T20:00:00+00:00 | 西甲 | Celta Vigo – Valencia |
| 1751969363 | 21/22 | 2021-12-06T20:00:00+00:00 | 西甲 | Getafe – Athletic Bilbao |
| 4040354208 | 21/22 | 2022-04-30T14:02:42+00:00 | 西甲 | Real Madrid – Espanyol |

## 附录 C：文档/代码依据与复验边界

- `code/ingest/sync_titan_corner.py`：球探公开赛程映射、`titan_corner_odds` 字段、庄家优先级、`link_fivedollar_ids()`、`--direct-schedule/--missing-only` 实现。
- `docs/数据已知事实与例外台账.md`：5Dollar 让角断窗与牌盘上限、ESPN summary 上游差异、PitchAPI 上游历史边界。
- `HANDOFF.md`：5Dollar 三季补库计划与历史网络边界；队列日志和数据库内容分别核对，不以旧计划推断当前运行状态。
- 数据库复核通过项目 `core.common.open_readonly_db()` 只读完成；Titan 表最新记录时间为 2026-12-19 05:23 UTC。Titan 港式水位按大于 0 判断，不能套用 Bet365 十进制赔率大于 1 的判定。复核未发网络请求，也未写数据库。

