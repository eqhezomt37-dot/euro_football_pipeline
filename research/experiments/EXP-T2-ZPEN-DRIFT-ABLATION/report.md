# EXP-T2-ZPEN-DRIFT-ABLATION：36 窗严格因果消融

## 结论摘要

- 工件：`D:\euro_football_pipeline\research\experiments\EXP-V33-F2-F5-L3-PK\V33_F2_F5_d991\raw_oof\V33_F2_F5_d991_live`，36 个临场 T−20 月窗，V33 F2/F5 双 seed。该实验目录仅发现 live 轨 OOF；未发现对应 early 轨 36 窗 OOF，故不伪造早盘结论。
- 当前部署：`active.json` 的牌盘阈值为 `+0.06`。早盘包 `prod-v33-early-20261207-c1` 与临场包 `prod-v33-live-20261214-c1-j1` 均解包确认两个 seed 组件的 `zpen_gamma=0.30`、`mkt_zcal=false`；对应 package 路径分别为 `model/artifacts/runs/prod-v33-early-20261207-c1/model_package.joblib`、`model/artifacts/runs/prod-v33-live-20261214-c1-j1/model_package.joblib`。OOF metadata 也记录双 seed `zpen_gamma=0.30`。`zpen` 作用于 goal/corner/card 各市场的可配对评分；仅在同场、同 mcat、同 kind、同方向及同主客队目标下匹配另一半/全时段，按组标准差归一化后，仅较高的孤立冲顶侧扣分。
- B1：使用 1.8 regular 分数门槛、HK≥0.76、R5+、all_20 池和生产候选/同场截断逻辑。下表比较 gamma 0/0.15/0.30/0.60；被替换单按类别及赛季列出。
- B2：逐候选 T−20 时点回溯 540 天；仅使用当时已完赛且 kickoff 至少早 150 分钟的比赛；只用 Bet365 closing（缺失时 opening）牌盘反解泊松均值。现役漂移状态计算、红牌有效牌数口径及熔断作用域复用生产函数。
- 牌盘熔断只拦截 `card_line/home_card_ft/away_card_ft` 的 under；over、大牌、其他品类不拦截。阈值判定严格为 `delta_log_mkt > threshold`。

## 口径与复现限制

- 所有选择评分均由同窗 OOF RawOOFStore 以相同六家族、校准尾窗及生产后处理重放；仅 gamma 变化。每窗决策时点为开球前 20 分钟，标签成熟时间取 kickoff+150 分钟与可得标签时间的最大值。
- OOF 的实际 unit/赔率作为结算来源。ROI = 港水净盈利 / 注数；最大回撤按北京时间销售日聚合净盈利后计算。去走胜率剔除 unit=0 的走水。
- 漂移历史从本地 SQLite 只读连接抽取；对未来比赛即使当前数据库标为完赛，也会先按历史决策时点和成熟门禁排除。数据库当前记录若改写了旧开球时间或赛前盘口，本报告属于按当前留存快照进行的历史重建，不等同当时落盘的漂移快照。
- 加速实现每个 RawOOF 月窗仅读一次 valid/cal Parquet；多 gamma 共用已读双 seed 数组和尺度，并缓存单位 gamma 的 zpen peer 差后线性生成各档评分。牌盘漂移对排序历史预建指数衰减前缀，按区间二分索引查询，避免每场重复扫描历史。全程单线程、`python -B -u`、禁用字节码缓存。本次运行耗时约 37.745 秒。
- gamma 评分缓存按每条记录与生产 `combine_view_family_duals(gamma=0.30)` 直接调用对账 229890 条，最大绝对误差 `4.440892098500626e-16`，`≤1e-12`：`True`。向量化漂移查询按相同衰减递推，与生产 helper 对账 4858 条，最大绝对误差 `1.1102230246251565e-15`，`≤1e-12`：`True`。

## B1：zpen 消融

### 触发扣分与总选择指标

|   gamma |   candidate_rows |   rows_with_penalty |   trigger_pct |   mean_penalty |   picks |
|--------:|-----------------:|--------------------:|--------------:|---------------:|--------:|
|    0    |           229890 |                   0 |         0     |       0        |    1376 |
|    0.15 |           229890 |               93500 |        40.672 |       0.03168  |    1332 |
|    0.3  |           229890 |               93500 |        40.672 |       0.063359 |    1304 |
|    0.6  |           229890 |               93500 |        40.672 |       0.126718 |    1277 |

### 扣分触发分季 / 品类

|   gamma | season   | category   |   candidates |   triggered |   trigger_pct |   mean_penalty |
|--------:|:---------|:-----------|-------------:|------------:|--------------:|---------------:|
|    0    | 2023-24  | card       |        13144 |           0 |         0     |       0        |
|    0    | 2023-24  | corner     |        27808 |           0 |         0     |       0        |
|    0    | 2023-24  | goal       |        27790 |           0 |         0     |       0        |
|    0    | 2024-25  | card       |        12972 |           0 |         0     |       0        |
|    0    | 2024-25  | corner     |        27740 |           0 |         0     |       0        |
|    0    | 2024-25  | goal       |        27364 |           0 |         0     |       0        |
|    0    | 2025-26  | card       |        13712 |           0 |         0     |       0        |
|    0    | 2025-26  | corner     |        27652 |           0 |         0     |       0        |
|    0    | 2025-26  | goal       |        27690 |           0 |         0     |       0        |
|    0    | 2026-27  | card       |         4794 |           0 |         0     |       0        |
|    0    | 2026-27  | corner     |         9560 |           0 |         0     |       0        |
|    0    | 2026-27  | goal       |         9664 |           0 |         0     |       0        |
|    0.15 | 2023-24  | card       |        13144 |           0 |         0     |       0        |
|    0.15 | 2023-24  | corner     |        27808 |       14128 |        50.806 |       0.026649 |
|    0.15 | 2023-24  | goal       |        27790 |       14028 |        50.479 |       0.044362 |
|    0.15 | 2024-25  | card       |        12972 |           0 |         0     |       0        |
|    0.15 | 2024-25  | corner     |        27740 |       14120 |        50.901 |       0.026284 |
|    0.15 | 2024-25  | goal       |        27364 |       13584 |        49.642 |       0.052746 |
|    0.15 | 2025-26  | card       |        13712 |           0 |         0     |       0        |
|    0.15 | 2025-26  | corner     |        27652 |       14018 |        50.694 |       0.028577 |
|    0.15 | 2025-26  | goal       |        27690 |       13940 |        50.343 |       0.055848 |
|    0.15 | 2026-27  | card       |         4794 |           0 |         0     |       0        |
|    0.15 | 2026-27  | corner     |         9560 |        4834 |        50.565 |       0.026137 |
|    0.15 | 2026-27  | goal       |         9664 |        4848 |        50.166 |       0.056909 |
|    0.3  | 2023-24  | card       |        13144 |           0 |         0     |       0        |
|    0.3  | 2023-24  | corner     |        27808 |       14128 |        50.806 |       0.053298 |
|    0.3  | 2023-24  | goal       |        27790 |       14028 |        50.479 |       0.088724 |
|    0.3  | 2024-25  | card       |        12972 |           0 |         0     |       0        |
|    0.3  | 2024-25  | corner     |        27740 |       14120 |        50.901 |       0.052567 |
|    0.3  | 2024-25  | goal       |        27364 |       13584 |        49.642 |       0.105493 |
|    0.3  | 2025-26  | card       |        13712 |           0 |         0     |       0        |
|    0.3  | 2025-26  | corner     |        27652 |       14018 |        50.694 |       0.057154 |
|    0.3  | 2025-26  | goal       |        27690 |       13940 |        50.343 |       0.111696 |
|    0.3  | 2026-27  | card       |         4794 |           0 |         0     |       0        |
|    0.3  | 2026-27  | corner     |         9560 |        4834 |        50.565 |       0.052273 |
|    0.3  | 2026-27  | goal       |         9664 |        4848 |        50.166 |       0.113818 |
|    0.6  | 2023-24  | card       |        13144 |           0 |         0     |       0        |
|    0.6  | 2023-24  | corner     |        27808 |       14128 |        50.806 |       0.106595 |
|    0.6  | 2023-24  | goal       |        27790 |       14028 |        50.479 |       0.177449 |
|    0.6  | 2024-25  | card       |        12972 |           0 |         0     |       0        |
|    0.6  | 2024-25  | corner     |        27740 |       14120 |        50.901 |       0.105134 |
|    0.6  | 2024-25  | goal       |        27364 |       13584 |        49.642 |       0.210986 |
|    0.6  | 2025-26  | card       |        13712 |           0 |         0     |       0        |
|    0.6  | 2025-26  | corner     |        27652 |       14018 |        50.694 |       0.114309 |
|    0.6  | 2025-26  | goal       |        27690 |       13940 |        50.343 |       0.223392 |
|    0.6  | 2026-27  | card       |         4794 |           0 |         0     |       0        |
|    0.6  | 2026-27  | corner     |         9560 |        4834 |        50.565 |       0.104546 |
|    0.6  | 2026-27  | goal       |         9664 |        4848 |        50.166 |       0.227636 |

### 分季、品类及替换单实际结算

`b1_metrics.csv` 保留全部分季与类别行；以下列出完整汇总与换单归因。

| variant    | scope       | season   | category   |    n |   wins |   losses |   push |   win_rate |     roi |     pnl |      dd |   base_picks |   changed_matches |   change_rate_pct |   removed_without_replacement |   added_without_prior_pick |
|:-----------|:------------|:---------|:-----------|-----:|-------:|---------:|-------:|-----------:|--------:|--------:|--------:|-------------:|------------------:|------------------:|------------------------------:|---------------------------:|
| gamma=0.00 | selected    | 2023-24  | all        |  496 |    272 |      183 |     41 |      59.78 |    7.9  |  39.186 |  14.795 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2023-24  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2023-24  | corner     |   39 |     26 |       12 |      1 |      68.42 |   23.57 |   9.193 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2023-24  | card       |  456 |    246 |      170 |     40 |      59.13 |    6.8  |  30.994 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2024-25  | all        |  581 |    334 |      193 |     54 |      63.38 |   12.83 |  74.532 |   6.261 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2024-25  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2024-25  | corner     |   54 |     30 |       18 |      6 |      62.5  |    8.19 |   4.425 |   4.205 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2024-25  | card       |  526 |    304 |      174 |     48 |      63.6  |   13.52 |  71.108 |   7.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2025-26  | all        |  268 |    138 |      109 |     21 |      55.87 |    1.15 |   3.089 |  11.045 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2025-26  | goal       |    2 |      1 |        1 |      0 |      50    |   -4.38 |  -0.088 |   0.5   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2025-26  | corner     |   54 |     30 |       21 |      3 |      58.82 |    2.55 |   1.376 |   4.252 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2025-26  | card       |  212 |    107 |       87 |     18 |      55.15 |    0.85 |   1.801 |  10.901 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2026-27  | all        |   31 |     13 |       15 |      3 |      46.43 |  -12.59 |  -3.902 |   4.428 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2026-27  | corner     |   10 |      3 |        6 |      1 |      33.33 |  -31.31 |  -3.131 |   4.225 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 2026-27  | card       |   21 |     10 |        9 |      2 |      52.63 |   -3.67 |  -0.771 |   2.528 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 合计     | all        | 1376 |    757 |      500 |    119 |      60.22 |    8.21 | 112.905 |  14.795 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 合计     | goal       |    4 |      1 |        3 |      0 |      25    |  -52.19 |  -2.087 |   2.5   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 合计     | corner     |  157 |     89 |       57 |     11 |      60.96 |    7.56 |  11.862 |   7.334 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | selected    | 合计     | card       | 1215 |    667 |      440 |    108 |      60.25 |    8.49 | 103.131 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2023-24  | all        |    3 |      1 |        1 |      1 |      50    |   -7.5  |  -0.225 |   0.225 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2023-24  | corner     |    1 |      0 |        0 |      1 |     nan    |    0    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2023-24  | card       |    2 |      1 |        1 |      0 |      50    |  -11.25 |  -0.225 |   0.225 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2024-25  | all        |    8 |      4 |        3 |      1 |      57.14 |    3.3  |   0.264 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2024-25  | corner     |    2 |      0 |        2 |      0 |       0    | -100    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2024-25  | card       |    6 |      4 |        1 |      1 |      80    |   37.73 |   2.264 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2025-26  | all        |    5 |      0 |        2 |      3 |       0    |  -40    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2025-26  | corner     |    1 |      0 |        0 |      1 |     nan    |    0    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 2025-26  | card       |    4 |      0 |        2 |      2 |       0    |  -50    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 合计     | all        |   16 |      5 |        6 |      5 |      45.45 |  -12.26 |  -1.961 |   3     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 合计     | corner     |    4 |      0 |        2 |      2 |       0    |  -50    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | removed     | 合计     | card       |   12 |      5 |        4 |      3 |      55.56 |    0.33 |   0.039 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2023-24  | all        |   15 |     10 |        4 |      1 |      71.43 |   27.6  |   4.139 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2023-24  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2023-24  | corner     |   14 |     10 |        3 |      1 |      76.92 |   36.71 |   5.139 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2023-24  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2024-25  | all        |   31 |     17 |       11 |      3 |      60.71 |    3.33 |   1.032 |   3.001 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2024-25  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2024-25  | corner     |   30 |     17 |       10 |      3 |      62.96 |    6.77 |   2.032 |   2.001 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2024-25  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2025-26  | all        |   36 |     17 |       16 |      3 |      51.52 |   -9.65 |  -3.473 |   6.437 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2025-26  | goal       |    2 |      1 |        1 |      0 |      50    |   -4.38 |  -0.088 |   0.5   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2025-26  | corner     |   34 |     16 |       15 |      3 |      51.61 |   -9.96 |  -3.386 |   6.349 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2025-26  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2026-27  | all        |    6 |      2 |        3 |      1 |      40    |  -15.42 |  -0.925 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2026-27  | corner     |    6 |      2 |        3 |      1 |      40    |  -15.42 |  -0.925 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 2026-27  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 合计     | all        |   88 |     46 |       34 |      8 |      57.5  |    0.88 |   0.773 |   8.136 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 合计     | goal       |    4 |      1 |        3 |      0 |      25    |  -52.19 |  -2.087 |   2.5   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 合计     | corner     |   84 |     45 |       31 |      8 |      59.21 |    3.41 |   2.861 |   8.049 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | added       | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.00 | change_rate | 合计     | all        |  nan |    nan |      nan |    nan |     nan    |  nan    | nan     | nan     |         1304 |                16 |             1.227 |                             0 |                         72 |
| gamma=0.15 | selected    | 2023-24  | all        |  491 |    269 |      180 |     42 |      59.91 |    8.07 |  39.611 |  14.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2023-24  | corner     |   33 |     22 |        9 |      2 |      70.97 |   26.8  |   8.843 |   1.88  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2023-24  | card       |  458 |    247 |      171 |     40 |      59.09 |    6.72 |  30.769 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2024-25  | all        |  567 |    327 |      189 |     51 |      63.37 |   13.15 |  74.544 |   6.261 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2024-25  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2024-25  | corner     |   38 |     21 |       14 |      3 |      60    |    7.44 |   2.828 |   4.205 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2024-25  | card       |  528 |    306 |      174 |     48 |      63.75 |   13.77 |  72.716 |   7.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2025-26  | all        |  247 |    127 |       99 |     21 |      56.19 |    1.82 |   4.494 |  11.172 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2025-26  | corner     |   33 |     20 |       10 |      3 |      66.67 |   14.22 |   4.694 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2025-26  | card       |  214 |    107 |       89 |     18 |      54.59 |   -0.09 |  -0.2   |  12.902 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2026-27  | all        |   27 |     12 |       13 |      2 |      48    |  -11.77 |  -3.177 |   3.449 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2026-27  | corner     |    6 |      2 |        4 |      0 |      33.33 |  -40.1  |  -2.406 |   4     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 2026-27  | card       |   21 |     10 |        9 |      2 |      52.63 |   -3.67 |  -0.771 |   2.528 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 合计     | all        | 1332 |    735 |      481 |    116 |      60.44 |    8.67 | 115.472 |  14.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 合计     | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 合计     | corner     |  110 |     65 |       37 |      8 |      63.73 |   12.69 |  13.959 |   5.2   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | selected    | 合计     | card       | 1221 |    670 |      443 |    108 |      60.2  |    8.4  | 102.513 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2024-25  | all        |    6 |      2 |        3 |      1 |      40    |  -22.4  |  -1.344 |   2.125 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2024-25  | corner     |    2 |      0 |        2 |      0 |       0    | -100    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2024-25  | card       |    4 |      2 |        1 |      1 |      66.67 |   16.4  |   0.656 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2025-26  | all        |    2 |      0 |        0 |      2 |     nan    |    0    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2025-26  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 2025-26  | card       |    2 |      0 |        0 |      2 |     nan    |    0    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 合计     | all        |    8 |      2 |        3 |      3 |      40    |  -16.8  |  -1.344 |   2.125 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 合计     | corner     |    2 |      0 |        2 |      0 |       0    | -100    |  -2     |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | removed     | 合计     | card       |    6 |      2 |        1 |      3 |      66.67 |   10.93 |   0.656 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2023-24  | all        |    7 |      6 |        0 |      1 |     100    |   68.43 |   4.79  |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2023-24  | corner     |    7 |      6 |        0 |      1 |     100    |   68.43 |   4.79  |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2023-24  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2024-25  | all        |   15 |      8 |        7 |      0 |      53.33 |   -3.76 |  -0.564 |   3.362 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2024-25  | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2024-25  | corner     |   14 |      8 |        6 |      0 |      57.14 |    3.11 |   0.436 |   2.362 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2024-25  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2025-26  | all        |   12 |      6 |        4 |      2 |      60    |   -0.57 |  -0.069 |   3     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2025-26  | corner     |   12 |      6 |        4 |      2 |      60    |   -0.57 |  -0.069 |   3     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2025-26  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2026-27  | all        |    2 |      1 |        1 |      0 |      50    |  -10    |  -0.2   |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2026-27  | corner     |    2 |      1 |        1 |      0 |      50    |  -10    |  -0.2   |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 2026-27  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 合计     | all        |   36 |     21 |       12 |      3 |      63.64 |   10.99 |   3.957 |   3.362 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 合计     | goal       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 合计     | corner     |   35 |     21 |       11 |      3 |      65.62 |   14.16 |   4.957 |   3.2   |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | added       | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.15 | change_rate | 合计     | all        |  nan |    nan |      nan |    nan |     nan    |  nan    | nan     | nan     |         1304 |                 8 |             0.613 |                             0 |                         28 |
| gamma=0.30 | selected    | 2023-24  | all        |  484 |    263 |      180 |     41 |      59.37 |    7.19 |  34.822 |  14.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |   1.88  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2023-24  | card       |  458 |    247 |      171 |     40 |      59.09 |    6.72 |  30.769 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2024-25  | all        |  558 |    321 |      185 |     52 |      63.44 |   13.22 |  73.763 |   8.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |   3.205 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2024-25  | card       |  532 |    308 |      175 |     49 |      63.77 |   13.79 |  73.371 |   8.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2025-26  | all        |  237 |    121 |       95 |     21 |      56.02 |    1.93 |   4.563 |  11.748 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2025-26  | card       |  216 |    107 |       89 |     20 |      54.59 |   -0.09 |  -0.2   |  12.902 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2026-27  | all        |   25 |     11 |       12 |      2 |      47.83 |  -11.91 |  -2.977 |   2.977 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |   3     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 2026-27  | card       |   21 |     10 |        9 |      2 |      52.63 |   -3.67 |  -0.771 |   2.528 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 合计     | all        | 1304 |    716 |      472 |    116 |      60.27 |    8.45 | 110.171 |  14.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |   4     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | selected    | 合计     | card       | 1227 |    672 |      444 |    111 |      60.22 |    8.41 | 103.169 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | removed     | 合计     | all        |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | removed     | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | removed     | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | removed     | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | added       | 合计     | all        |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | added       | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | added       | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | added       | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.30 | change_rate | 合计     | all        |  nan |    nan |      nan |    nan |     nan    |  nan    | nan     | nan     |         1304 |                 0 |             0     |                             0 |                          0 |
| gamma=0.60 | selected    | 2023-24  | all        |  478 |    258 |      179 |     41 |      59.04 |    6.44 |  30.77  |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2023-24  | corner     |   19 |     11 |        7 |      1 |      61.11 |    5.27 |   1.001 |   3.418 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2023-24  | card       |  459 |    247 |      172 |     40 |      58.95 |    6.49 |  29.769 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2024-25  | all        |  548 |    315 |      182 |     51 |      63.38 |   13.13 |  71.944 |   8.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2024-25  | corner     |   16 |      7 |        7 |      2 |      50    |   -8.92 |  -1.428 |   3.621 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2024-25  | card       |  532 |    308 |      175 |     49 |      63.77 |   13.79 |  73.371 |   8.06  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2025-26  | all        |  227 |    114 |       92 |     21 |      55.34 |    1.05 |   2.377 |  12.54  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2025-26  | corner     |   11 |      7 |        3 |      1 |      70    |   23.42 |   2.576 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2025-26  | card       |  216 |    107 |       89 |     20 |      54.59 |   -0.09 |  -0.2   |  12.902 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2026-27  | all        |   24 |     11 |       11 |      2 |      50    |   -8.24 |  -1.977 |   2.728 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2026-27  | corner     |    3 |      1 |        2 |      0 |      33.33 |  -40.2  |  -1.206 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 2026-27  | card       |   21 |     10 |        9 |      2 |      52.63 |   -3.67 |  -0.771 |   2.528 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 合计     | all        | 1277 |    698 |      464 |    115 |      60.07 |    8.07 | 103.112 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 合计     | corner     |   49 |     26 |       19 |      4 |      57.78 |    1.92 |   0.943 |   4.013 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | selected    | 合计     | card       | 1228 |    672 |      445 |    111 |      60.16 |    8.32 | 102.169 |  13.295 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2023-24  | all        |   10 |      6 |        4 |      0 |      60    |   18.42 |   1.842 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2023-24  | corner     |   10 |      6 |        4 |      0 |      60    |   18.42 |   1.842 |   2     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2023-24  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2024-25  | all        |   10 |      6 |        3 |      1 |      66.67 |   18.2  |   1.82  |   2.201 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2024-25  | corner     |   10 |      6 |        3 |      1 |      66.67 |   18.2  |   1.82  |   2.201 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2024-25  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2025-26  | all        |   11 |      7 |        4 |      0 |      63.64 |   10.78 |   1.186 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2025-26  | corner     |   11 |      7 |        4 |      0 |      63.64 |   10.78 |   1.186 |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2025-26  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2026-27  | all        |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2026-27  | corner     |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 2026-27  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 合计     | all        |   32 |     19 |       12 |      1 |      61.29 |   12.03 |   3.848 |   2.386 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 合计     | corner     |   32 |     19 |       12 |      1 |      61.29 |   12.03 |   3.848 |   2.386 |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | removed     | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2023-24  | all        |    4 |      1 |        3 |      0 |      25    |  -55.25 |  -2.21  |   2.21  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2023-24  | corner     |    3 |      1 |        2 |      0 |      33.33 |  -40.33 |  -1.21  |   1.21  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2023-24  | card       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2025-26  | all        |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2025-26  | corner     |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 2025-26  | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 合计     | all        |    5 |      1 |        4 |      0 |      20    |  -64.2  |  -3.21  |   3.21  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |   0     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 合计     | corner     |    4 |      1 |        3 |      0 |      25    |  -55.25 |  -2.21  |   2.21  |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | added       | 合计     | card       |    1 |      0 |        1 |      0 |       0    | -100    |  -1     |   1     |          nan |               nan |           nan     |                           nan |                        nan |
| gamma=0.60 | change_rate | 合计     | all        |  nan |    nan |      nan |    nan |     nan    |  nan    | nan     | nan     |         1304 |                 5 |             0.383 |                            27 |                          0 |

**建议：**以 `gamma=0` 与现役 `0.30` 的相同 OOF 对照、换单率以及被踢/顶替两组实绩判断；若更弱扣分档保留更多净盈利且跨季不退化，倾向调低或关闭。结果为描述性 OOF，不把邻居档位当作已独立留出的确认集。

**本轮结论：调参候选 `gamma=0.15`。** 相比现役 `0.30`，净盈利差 +5.301u，ROI 差 +0.22 个百分点，最大回撤差 +0.000u；被踢 8 单合计 -1.344u，顶替 36 单合计 +3.957u。`gamma=0` 合计 +112.905u，`gamma=0.60` 合计 +103.112u；强惩罚没有收益优势。选择 `0.15` 是基于同一 OOF 的探索结论，须用新前向窗口确认。

## B2：牌盘漂移硬熔断

### 阈值触发规模与被拦截单

|   threshold |   league_months |   unique_matches |   blocked_recommendations |   blocked_over |   blocked_under |   blocked_win_rate |   blocked_roi_pct |   blocked_pnl_u |
|------------:|----------------:|-----------------:|--------------------------:|---------------:|----------------:|-------------------:|------------------:|----------------:|
|        0.04 |              40 |              209 |                        25 |              0 |              25 |              63.64 |             14.48 |           3.621 |
|        0.06 |              19 |               87 |                         9 |              0 |               9 |              75    |             32.77 |           2.949 |
|        0.08 |              11 |               41 |                         4 |              0 |               4 |             100    |             62.38 |           2.495 |
|        0.1  |               5 |               17 |                         1 |              0 |               1 |             100    |             85    |           0.85  |

### OFF/阈值方案的分季牌盘与全组合指标

| variant   | scope   | season   | category   |    n |   wins |   losses |   push |   win_rate |     roi |     pnl |     dd |
|:----------|:--------|:---------|:-----------|-----:|-------:|---------:|-------:|-----------:|--------:|--------:|-------:|
| OFF       | kept    | 2023-24  | all        |  484 |    263 |      180 |     41 |      59.37 |    7.19 |  34.822 | 14.295 |
| OFF       | kept    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | kept    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |  1.88  |
| OFF       | kept    | 2023-24  | card       |  458 |    247 |      171 |     40 |      59.09 |    6.72 |  30.769 | 13.295 |
| OFF       | kept    | 2024-25  | all        |  558 |    321 |      185 |     52 |      63.44 |   13.22 |  73.763 |  8.06  |
| OFF       | kept    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | kept    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |  3.205 |
| OFF       | kept    | 2024-25  | card       |  532 |    308 |      175 |     49 |      63.77 |   13.79 |  73.371 |  8.06  |
| OFF       | kept    | 2025-26  | all        |  237 |    121 |       95 |     21 |      56.02 |    1.93 |   4.563 | 11.748 |
| OFF       | kept    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | kept    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |  2     |
| OFF       | kept    | 2025-26  | card       |  216 |    107 |       89 |     20 |      54.59 |   -0.09 |  -0.2   | 12.902 |
| OFF       | kept    | 2026-27  | all        |   25 |     11 |       12 |      2 |      47.83 |  -11.91 |  -2.977 |  2.977 |
| OFF       | kept    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | kept    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |  3     |
| OFF       | kept    | 2026-27  | card       |   21 |     10 |        9 |      2 |      52.63 |   -3.67 |  -0.771 |  2.528 |
| OFF       | kept    | 合计     | all        | 1304 |    716 |      472 |    116 |      60.27 |    8.45 | 110.171 | 14.295 |
| OFF       | kept    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | kept    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |  4     |
| OFF       | kept    | 合计     | card       | 1227 |    672 |      444 |    111 |      60.22 |    8.41 | 103.169 | 13.295 |
| OFF       | blocked | 合计     | all        |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | blocked | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | blocked | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| OFF       | blocked | 合计     | card       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 2023-24  | all        |  476 |    261 |      174 |     41 |      60    |    8.32 |  39.609 | 12.295 |
| >0.04     | kept    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |  1.88  |
| >0.04     | kept    | 2023-24  | card       |  450 |    245 |      165 |     40 |      59.76 |    7.9  |  35.556 | 11.295 |
| >0.04     | kept    | 2024-25  | all        |  553 |    318 |      184 |     51 |      63.35 |   12.97 |  71.71  |  8.06  |
| >0.04     | kept    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |  3.205 |
| >0.04     | kept    | 2024-25  | card       |  527 |    305 |      174 |     48 |      63.67 |   13.53 |  71.319 |  8.06  |
| >0.04     | kept    | 2025-26  | all        |  229 |    114 |       95 |     20 |      54.55 |   -0.52 |  -1.18  | 15.865 |
| >0.04     | kept    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |  2     |
| >0.04     | kept    | 2025-26  | card       |  208 |    100 |       89 |     19 |      52.91 |   -2.86 |  -5.943 | 17.019 |
| >0.04     | kept    | 2026-27  | all        |   21 |      9 |       11 |      1 |      45    |  -17.1  |  -3.59  |  3.59  |
| >0.04     | kept    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |  3     |
| >0.04     | kept    | 2026-27  | card       |   17 |      8 |        8 |      1 |      50    |   -8.14 |  -1.384 |  2.378 |
| >0.04     | kept    | 合计     | all        | 1279 |    702 |      464 |    113 |      60.21 |    8.33 | 106.55  | 15.866 |
| >0.04     | kept    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | kept    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |  4     |
| >0.04     | kept    | 合计     | card       | 1202 |    658 |      436 |    108 |      60.15 |    8.28 |  99.549 | 17.019 |
| >0.04     | blocked | 2023-24  | all        |    8 |      2 |        6 |      0 |      25    |  -59.85 |  -4.788 |  4.788 |
| >0.04     | blocked | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2023-24  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2023-24  | card       |    8 |      2 |        6 |      0 |      25    |  -59.85 |  -4.788 |  4.788 |
| >0.04     | blocked | 2024-25  | all        |    5 |      3 |        1 |      1 |      75    |   41.06 |   2.053 |  0.5   |
| >0.04     | blocked | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2024-25  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2024-25  | card       |    5 |      3 |        1 |      1 |      75    |   41.06 |   2.053 |  0.5   |
| >0.04     | blocked | 2025-26  | all        |    8 |      7 |        0 |      1 |     100    |   71.79 |   5.743 |  0     |
| >0.04     | blocked | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2025-26  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2025-26  | card       |    8 |      7 |        0 |      1 |     100    |   71.79 |   5.743 |  0     |
| >0.04     | blocked | 2026-27  | all        |    4 |      2 |        1 |      1 |      66.67 |   15.33 |   0.613 |  1     |
| >0.04     | blocked | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2026-27  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 2026-27  | card       |    4 |      2 |        1 |      1 |      66.67 |   15.33 |   0.613 |  1     |
| >0.04     | blocked | 合计     | all        |   25 |     14 |        8 |      3 |      63.64 |   14.48 |   3.621 |  4.788 |
| >0.04     | blocked | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.04     | blocked | 合计     | card       |   25 |     14 |        8 |      3 |      63.64 |   14.48 |   3.621 |  4.788 |
| >0.06     | kept    | 2023-24  | all        |  482 |    263 |      178 |     41 |      59.64 |    7.64 |  36.822 | 13.295 |
| >0.06     | kept    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | kept    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |  1.88  |
| >0.06     | kept    | 2023-24  | card       |  456 |    247 |      169 |     40 |      59.38 |    7.19 |  32.769 | 12.295 |
| >0.06     | kept    | 2024-25  | all        |  557 |    320 |      185 |     52 |      63.37 |   13.08 |  72.882 |  8.06  |
| >0.06     | kept    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | kept    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |  3.205 |
| >0.06     | kept    | 2024-25  | card       |  531 |    307 |      175 |     49 |      63.69 |   13.65 |  72.489 |  8.06  |
| >0.06     | kept    | 2025-26  | all        |  234 |    118 |       95 |     21 |      55.4  |    0.9  |   2.108 | 13.401 |
| >0.06     | kept    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | kept    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |  2     |
| >0.06     | kept    | 2025-26  | card       |  213 |    104 |       89 |     20 |      53.89 |   -1.25 |  -2.654 | 14.555 |
| >0.06     | kept    | 2026-27  | all        |   22 |      9 |       12 |      1 |      42.86 |  -20.86 |  -4.59  |  4.59  |
| >0.06     | kept    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | kept    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |  3     |
| >0.06     | kept    | 2026-27  | card       |   18 |      8 |        9 |      1 |      47.06 |  -13.24 |  -2.384 |  3.378 |
| >0.06     | kept    | 合计     | all        | 1295 |    710 |      470 |    115 |      60.17 |    8.28 | 107.221 | 13.402 |
| >0.06     | kept    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | kept    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |  4     |
| >0.06     | kept    | 合计     | card       | 1218 |    666 |      442 |    110 |      60.11 |    8.23 | 100.221 | 14.555 |
| >0.06     | blocked | 2023-24  | all        |    2 |      0 |        2 |      0 |       0    | -100    |  -2     |  2     |
| >0.06     | blocked | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2023-24  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2023-24  | card       |    2 |      0 |        2 |      0 |       0    | -100    |  -2     |  2     |
| >0.06     | blocked | 2024-25  | all        |    1 |      1 |        0 |      0 |     100    |   88.2  |   0.882 |  0     |
| >0.06     | blocked | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2024-25  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2024-25  | card       |    1 |      1 |        0 |      0 |     100    |   88.2  |   0.882 |  0     |
| >0.06     | blocked | 2025-26  | all        |    3 |      3 |        0 |      0 |     100    |   81.8  |   2.454 |  0     |
| >0.06     | blocked | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2025-26  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2025-26  | card       |    3 |      3 |        0 |      0 |     100    |   81.8  |   2.454 |  0     |
| >0.06     | blocked | 2026-27  | all        |    3 |      2 |        0 |      1 |     100    |   53.77 |   1.613 |  0     |
| >0.06     | blocked | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2026-27  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 2026-27  | card       |    3 |      2 |        0 |      1 |     100    |   53.77 |   1.613 |  0     |
| >0.06     | blocked | 合计     | all        |    9 |      6 |        2 |      1 |      75    |   32.77 |   2.949 |  2     |
| >0.06     | blocked | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.06     | blocked | 合计     | card       |    9 |      6 |        2 |      1 |      75    |   32.77 |   2.949 |  2     |
| >0.08     | kept    | 2023-24  | all        |  484 |    263 |      180 |     41 |      59.37 |    7.19 |  34.822 | 14.295 |
| >0.08     | kept    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | kept    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |  1.88  |
| >0.08     | kept    | 2023-24  | card       |  458 |    247 |      171 |     40 |      59.09 |    6.72 |  30.769 | 13.295 |
| >0.08     | kept    | 2024-25  | all        |  557 |    320 |      185 |     52 |      63.37 |   13.08 |  72.882 |  8.06  |
| >0.08     | kept    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | kept    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |  3.205 |
| >0.08     | kept    | 2024-25  | card       |  531 |    307 |      175 |     49 |      63.69 |   13.65 |  72.489 |  8.06  |
| >0.08     | kept    | 2025-26  | all        |  237 |    121 |       95 |     21 |      56.02 |    1.93 |   4.563 | 11.748 |
| >0.08     | kept    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | kept    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |  2     |
| >0.08     | kept    | 2025-26  | card       |  216 |    107 |       89 |     20 |      54.59 |   -0.09 |  -0.2   | 12.902 |
| >0.08     | kept    | 2026-27  | all        |   22 |      9 |       12 |      1 |      42.86 |  -20.86 |  -4.59  |  4.59  |
| >0.08     | kept    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | kept    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |  3     |
| >0.08     | kept    | 2026-27  | card       |   18 |      8 |        9 |      1 |      47.06 |  -13.24 |  -2.384 |  3.378 |
| >0.08     | kept    | 合计     | all        | 1300 |    713 |      472 |    115 |      60.17 |    8.28 | 107.676 | 14.295 |
| >0.08     | kept    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | kept    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |  4     |
| >0.08     | kept    | 合计     | card       | 1223 |    669 |      444 |    110 |      60.11 |    8.23 | 100.674 | 13.295 |
| >0.08     | blocked | 2024-25  | all        |    1 |      1 |        0 |      0 |     100    |   88.2  |   0.882 |  0     |
| >0.08     | blocked | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 2024-25  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 2024-25  | card       |    1 |      1 |        0 |      0 |     100    |   88.2  |   0.882 |  0     |
| >0.08     | blocked | 2026-27  | all        |    3 |      2 |        0 |      1 |     100    |   53.77 |   1.613 |  0     |
| >0.08     | blocked | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 2026-27  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 2026-27  | card       |    3 |      2 |        0 |      1 |     100    |   53.77 |   1.613 |  0     |
| >0.08     | blocked | 合计     | all        |    4 |      3 |        0 |      1 |     100    |   62.38 |   2.495 |  0     |
| >0.08     | blocked | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.08     | blocked | 合计     | card       |    4 |      3 |        0 |      1 |     100    |   62.38 |   2.495 |  0     |
| >0.10     | kept    | 2023-24  | all        |  484 |    263 |      180 |     41 |      59.37 |    7.19 |  34.822 | 14.295 |
| >0.10     | kept    | 2023-24  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | kept    | 2023-24  | corner     |   26 |     16 |        9 |      1 |      64    |   15.59 |   4.053 |  1.88  |
| >0.10     | kept    | 2023-24  | card       |  458 |    247 |      171 |     40 |      59.09 |    6.72 |  30.769 | 13.295 |
| >0.10     | kept    | 2024-25  | all        |  558 |    321 |      185 |     52 |      63.44 |   13.22 |  73.763 |  8.06  |
| >0.10     | kept    | 2024-25  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | kept    | 2024-25  | corner     |   26 |     13 |       10 |      3 |      56.52 |    1.51 |   0.392 |  3.205 |
| >0.10     | kept    | 2024-25  | card       |  532 |    308 |      175 |     49 |      63.77 |   13.79 |  73.371 |  8.06  |
| >0.10     | kept    | 2025-26  | all        |  237 |    121 |       95 |     21 |      56.02 |    1.93 |   4.563 | 11.748 |
| >0.10     | kept    | 2025-26  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | kept    | 2025-26  | corner     |   21 |     14 |        6 |      1 |      70    |   22.68 |   4.762 |  2     |
| >0.10     | kept    | 2025-26  | card       |  216 |    107 |       89 |     20 |      54.59 |   -0.09 |  -0.2   | 12.902 |
| >0.10     | kept    | 2026-27  | all        |   24 |     10 |       12 |      2 |      45.45 |  -15.95 |  -3.827 |  3.827 |
| >0.10     | kept    | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | kept    | 2026-27  | corner     |    4 |      1 |        3 |      0 |      25    |  -55.15 |  -2.206 |  3     |
| >0.10     | kept    | 2026-27  | card       |   20 |      9 |        9 |      2 |      50    |   -8.1  |  -1.621 |  3.378 |
| >0.10     | kept    | 合计     | all        | 1303 |    715 |      472 |    116 |      60.24 |    8.39 | 109.321 | 14.295 |
| >0.10     | kept    | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | kept    | 合计     | corner     |   77 |     44 |       28 |      5 |      61.11 |    9.09 |   7.001 |  4     |
| >0.10     | kept    | 合计     | card       | 1226 |    671 |      444 |    111 |      60.18 |    8.35 | 102.32  | 13.295 |
| >0.10     | blocked | 2026-27  | all        |    1 |      1 |        0 |      0 |     100    |   85    |   0.85  |  0     |
| >0.10     | blocked | 2026-27  | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | blocked | 2026-27  | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | blocked | 2026-27  | card       |    1 |      1 |        0 |      0 |     100    |   85    |   0.85  |  0     |
| >0.10     | blocked | 合计     | all        |    1 |      1 |        0 |      0 |     100    |   85    |   0.85  |  0     |
| >0.10     | blocked | 合计     | goal       |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | blocked | 合计     | corner     |    0 |      0 |        0 |      0 |     nan    |  nan    |   0     |  0     |
| >0.10     | blocked | 合计     | card       |    1 |      1 |        0 |      0 |     100    |   85    |   0.85  |  0     |

**建议：**若被拦截单本身盈利，熔断直接减掉历史收益；若结果连续发生，优先关闭。若被拦截单亏损且跨季稳定，才保留当前阈值。对本地快照重建的历史指标不作线上效果保证。

**本轮结论：砍掉历史硬熔断。** `>+0.06` 拦截单合计 +2.949u、去走胜率 75.00%、ROI 32.77%；组合净盈利从 OFF 的 110.171u 降为 107.221u，最大回撤从 14.295u 变为 13.402u。四个阈值档被拦截单均盈利，当前样本不支持熔断。

## 产物

- `run_ablation.py`：实验入口。
- `zpen_penalty.csv`、`zpen_penalty_by_season_category.csv`、`b1_metrics.csv`：B1 扣分、选择、收益与替换归因。
- `card_drift_history.csv`、`drift_thresholds.csv`、`b2_metrics.csv`：B2 历史漂移及阈值对照。
- `run_summary.json`：配置与计数。
