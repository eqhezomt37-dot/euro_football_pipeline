# EXP-P7-04：V2.5 固定方向跨盘口档位体检

选单只在 `Real_Executable / orig_main / min_hk=0.76` 上按 V2.5 原始 score 固定一次；±0.25、±0.50 档只重结算，不重选比赛。`Dev_all` 仅含 2023-24、2024-25、2025-26，2026-27 独立列示。

## score≥1.7 重心单跨档结果

| 范围    |   step |   可重结算注数 |   不败率% |   去走胜率% |   全输率% |     h_be |
|:--------|-------:|---------------:|----------:|------------:|----------:|---------:|
| Dev_all |   0.5  |            679 |   72.9013 |     70.418  |   27.0987 | 0.420091 |
| Dev_all |   0.25 |            679 |   64.5066 |     64.5066 |   27.0987 | 0.522755 |
| Dev_all |   0    |            679 |   64.5066 |     60.8766 |   35.4934 | 0.645248 |
| Dev_all |  -0.25 |            679 |   55.2283 |     55.0296 |   35.4934 | 0.812221 |
| Dev_all |  -0.5  |            679 |   54.7865 |     49.3399 |   44.7717 | 1.02174  |
| 2026-27 |   0.5  |             55 |   72.7273 |     69.3878 |   27.2727 | 0.441176 |
| 2026-27 |   0.25 |             55 |   61.8182 |     61.8182 |   27.2727 | 0.5625   |
| 2026-27 |   0    |             55 |   61.8182 |     58.8235 |   38.1818 | 0.7      |
| 2026-27 |  -0.25 |             55 |   54.5455 |     54.5455 |   38.1818 | 0.807018 |
| 2026-27 |  -0.5  |             55 |   54.5455 |     51.9231 |   45.4545 | 0.925926 |

Dev_all 原盘基线：679 注，不败率 64.51%，去走胜率 60.88%，保本港水 0.6452。

## 按玩法拆分

| 范围    | mcat   | market_key          |   step | evidence_level   |   注数 |   原注数 |   不败率% |   去走胜率% |   全输率% |       h_be |
|:--------|:-------|:--------------------|-------:|:-----------------|-------:|---------:|----------:|------------:|----------:|-----------:|
| Dev_all | card   | card_asian          |   0.5  | L2_CONTRACT      |    253 |      253 |   77.0751 |     74.2222 |   22.9249 |   0.347305 |
| Dev_all | card   | card_asian          |   0.25 | L2_CONTRACT      |    253 |      253 |   66.0079 |     66.0079 |   22.9249 |   0.484848 |
| Dev_all | card   | card_asian          |   0    | L2_CONTRACT      |    253 |      253 |   66.0079 |     60.1852 |   33.9921 |   0.661538 |
| Dev_all | card   | card_asian          |  -0.25 | L2_CONTRACT      |    253 |      253 |   51.3834 |     51.3834 |   33.9921 |   0.928889 |
| Dev_all | card   | card_asian          |  -0.5  | L2_CONTRACT      |    253 |      253 |   51.3834 |     43.578  |   48.6166 |   1.29474  |
| Dev_all | card   | card_line           |   0.5  | L2_CONTRACT      |    273 |      273 |   73.2601 |     71.0317 |   26.7399 |   0.407821 |
| Dev_all | card   | card_line           |   0.25 | L2_CONTRACT      |    273 |      273 |   65.5678 |     65.5678 |   26.7399 |   0.488304 |
| Dev_all | card   | card_line           |   0    | L2_CONTRACT      |    273 |      273 |   65.5678 |     63.4241 |   34.4322 |   0.576687 |
| Dev_all | card   | card_line           |  -0.25 | L2_CONTRACT      |    273 |      273 |   59.707  |     59.707  |   34.4322 |   0.689189 |
| Dev_all | card   | card_line           |  -0.5  | L2_CONTRACT      |    273 |      273 |   59.707  |     54.7325 |   40.293  |   0.827068 |
| Dev_all | corner | corner_asian        |   0.5  | L2_CONTRACT      |     99 |       99 |   61.6162 |     60.8247 |   38.3838 |   0.644068 |
| Dev_all | corner | corner_asian        |   0.25 | L2_CONTRACT      |     99 |       99 |   59.596  |     59.596  |   38.3838 |   0.690265 |
| Dev_all | corner | corner_asian        |   0    | L2_CONTRACT      |     99 |       99 |   59.596  |     57.4468 |   40.404  |   0.740741 |
| Dev_all | corner | corner_asian        |  -0.25 | L2_CONTRACT      |     99 |       99 |   54.5455 |     54.5455 |   40.404  |   0.817308 |
| Dev_all | corner | corner_asian        |  -0.5  | L2_CONTRACT      |     99 |       99 |   54.5455 |     52.6316 |   45.4545 |   0.9      |
| Dev_all | corner | corner_line         |   0.5  | L2_CONTRACT      |     29 |       29 |   75.8621 |     74.0741 |   24.1379 |   0.35     |
| Dev_all | corner | corner_line         |   0.25 | L2_CONTRACT      |     29 |       29 |   68.9655 |     68.9655 |   24.1379 |   0.421053 |
| Dev_all | corner | corner_line         |   0    | L2_CONTRACT      |     29 |       29 |   68.9655 |     66.6667 |   31.0345 |   0.5      |
| Dev_all | corner | corner_line         |  -0.25 | L2_CONTRACT      |     29 |       29 |   62.069  |     62.069  |   31.0345 |   0.625    |
| Dev_all | corner | corner_line         |  -0.5  | L2_CONTRACT      |     29 |       29 |   62.069  |     56      |   37.931  |   0.785714 |
| Dev_all | corner | corner_line_half    |   0.5  | L2_CONTRACT      |     10 |       10 |   50      |     28.5714 |   50      |   2.5      |
| Dev_all | corner | corner_line_half    |   0.25 | L2_CONTRACT      |     10 |       10 |   20      |     20      |   50      |   4.33333  |
| Dev_all | corner | corner_line_half    |   0    | L2_CONTRACT      |     10 |       10 |   20      |     11.1111 |   80      |   8        |
| Dev_all | corner | corner_line_half    |  -0.25 | L2_CONTRACT      |     10 |       10 |   10      |     10      |   80      |   8.5      |
| Dev_all | corner | corner_line_half    |  -0.5  | L2_CONTRACT      |     10 |       10 |   10      |     10      |   90      |   9        |
| Dev_all | goal   | asian_handicap      |   0.5  | L2_CONTRACT      |      4 |        4 |  100      |    100      |    0      |   0        |
| Dev_all | goal   | asian_handicap      |   0.25 | L2_CONTRACT      |      4 |        4 |  100      |    100      |    0      |   0        |
| Dev_all | goal   | asian_handicap      |   0    | L2_CONTRACT      |      4 |        4 |  100      |    100      |    0      |   0        |
| Dev_all | goal   | asian_handicap      |  -0.25 | L2_CONTRACT      |      4 |        4 |   50      |     50      |    0      |   0.5      |
| Dev_all | goal   | asian_handicap      |  -0.5  | L2_CONTRACT      |      4 |        4 |   50      |     50      |   50      |   1        |
| Dev_all | goal   | asian_handicap_half |   0.5  | L2_CONTRACT      |      5 |        5 |   80      |     75      |   20      |   0.333333 |
| Dev_all | goal   | asian_handicap_half |   0.25 | L2_CONTRACT      |      5 |        5 |   60      |     60      |   20      |   0.5      |
| Dev_all | goal   | asian_handicap_half |   0    | L2_CONTRACT      |      5 |        5 |   60      |     60      |   40      |   1        |
| Dev_all | goal   | asian_handicap_half |  -0.25 | L2_CONTRACT      |      5 |        5 |   60      |     33.3333 |   40      |   2        |
| Dev_all | goal   | asian_handicap_half |  -0.5  | L2_CONTRACT      |      5 |        5 |   20      |     20      |   40      |   3        |
| Dev_all | goal   | goal_line           |   0.5  | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| Dev_all | goal   | goal_line           |   0.25 | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| Dev_all | goal   | goal_line           |   0    | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| Dev_all | goal   | goal_line           |  -0.25 | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| Dev_all | goal   | goal_line           |  -0.5  | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| Dev_all | goal   | goal_line_half      |   0.5  | L2_CONTRACT      |      5 |        5 |   80      |     80      |   20      |   0.25     |
| Dev_all | goal   | goal_line_half      |   0.25 | L2_CONTRACT      |      5 |        5 |   80      |     80      |   20      |   0.25     |
| Dev_all | goal   | goal_line_half      |   0    | L2_CONTRACT      |      5 |        5 |   80      |     80      |   20      |   0.285714 |
| Dev_all | goal   | goal_line_half      |  -0.25 | L2_CONTRACT      |      5 |        5 |   80      |     75      |   20      |   0.333333 |
| Dev_all | goal   | goal_line_half      |  -0.5  | L2_CONTRACT      |      5 |        5 |   60      |     60      |   20      |   0.5      |
| 2026-27 | card   | card_asian          |   0.5  | L2_CONTRACT      |      8 |        8 |   75      |     71.4286 |   25      |   0.4      |
| 2026-27 | card   | card_asian          |   0.25 | L2_CONTRACT      |      8 |        8 |   62.5    |     62.5    |   25      |   0.555556 |
| 2026-27 | card   | card_asian          |   0    | L2_CONTRACT      |      8 |        8 |   62.5    |     57.1429 |   37.5    |   0.75     |
| 2026-27 | card   | card_asian          |  -0.25 | L2_CONTRACT      |      8 |        8 |   50      |     50      |   37.5    |   1        |
| 2026-27 | card   | card_asian          |  -0.5  | L2_CONTRACT      |      8 |        8 |   50      |     42.8571 |   50      |   1.33333  |
| 2026-27 | card   | card_line           |   0.5  | L2_CONTRACT      |     26 |       26 |   73.0769 |     69.5652 |   26.9231 |   0.4375   |
| 2026-27 | card   | card_line           |   0.25 | L2_CONTRACT      |     26 |       26 |   61.5385 |     61.5385 |   26.9231 |   0.566667 |
| 2026-27 | card   | card_line           |   0    | L2_CONTRACT      |     26 |       26 |   61.5385 |     58.3333 |   38.4615 |   0.714286 |
| 2026-27 | card   | card_line           |  -0.25 | L2_CONTRACT      |     26 |       26 |   53.8462 |     53.8462 |   38.4615 |   0.814815 |
| 2026-27 | card   | card_line           |  -0.5  | L2_CONTRACT      |     26 |       26 |   53.8462 |     52      |   46.1538 |   0.923077 |
| 2026-27 | corner | corner_asian        |   0.5  | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| 2026-27 | corner | corner_asian        |   0.25 | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| 2026-27 | corner | corner_asian        |   0    | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| 2026-27 | corner | corner_asian        |  -0.25 | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| 2026-27 | corner | corner_asian        |  -0.5  | L2_CONTRACT      |      1 |        1 |    0      |      0      |  100      | nan        |
| 2026-27 | corner | corner_line         |   0.5  | L2_CONTRACT      |      9 |        9 |   77.7778 |     75      |   22.2222 |   0.333333 |
| 2026-27 | corner | corner_line         |   0.25 | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   22.2222 |   0.416667 |
| 2026-27 | corner | corner_line         |   0    | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   33.3333 |   0.5      |
| 2026-27 | corner | corner_line         |  -0.25 | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   33.3333 |   0.5      |
| 2026-27 | corner | corner_line         |  -0.5  | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   33.3333 |   0.5      |
| 2026-27 | corner | corner_line_half    |   0.5  | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   33.3333 |   0.5      |
| 2026-27 | corner | corner_line_half    |   0.25 | L2_CONTRACT      |      9 |        9 |   66.6667 |     66.6667 |   33.3333 |   0.545455 |
| 2026-27 | corner | corner_line_half    |   0    | L2_CONTRACT      |      9 |        9 |   66.6667 |     62.5    |   33.3333 |   0.6      |
| 2026-27 | corner | corner_line_half    |  -0.25 | L2_CONTRACT      |      9 |        9 |   55.5556 |     55.5556 |   33.3333 |   0.777778 |
| 2026-27 | corner | corner_line_half    |  -0.5  | L2_CONTRACT      |      9 |        9 |   55.5556 |     50      |   44.4444 |   1        |
| 2026-27 | goal   | goal_line_half      |   0.5  | L2_CONTRACT      |      2 |        2 |  100      |    100      |    0      |   0        |
| 2026-27 | goal   | goal_line_half      |   0.25 | L2_CONTRACT      |      2 |        2 |   50      |     50      |    0      |   0.5      |
| 2026-27 | goal   | goal_line_half      |   0    | L2_CONTRACT      |      2 |        2 |   50      |     50      |   50      |   1        |
| 2026-27 | goal   | goal_line_half      |  -0.25 | L2_CONTRACT      |      2 |        2 |   50      |     50      |   50      |   1        |
| 2026-27 | goal   | goal_line_half      |  -0.5  | L2_CONTRACT      |      2 |        2 |   50      |     50      |   50      |   1        |

## 如何读结果

- `cross_line_summary.csv` 给出三种固定选单在五档盘口、Dev 分季和 2026-27 独立观察区的真实赛果统计与保本水位。
- `cross_line_by_market.csv` 拆出重心单各玩法；重点检查大小牌、大小角和让角的半档承受力。
- `price_curve_grid.csv` 是恒定假设港水的情景 ROI 网格，不代表皇冠真实成交。

## 证据边界

真实赛果重结算标记为 `L2_CONTRACT`；假设恒定港水 ROI 标记为 `L3_SCENARIO`。结果不代表皇冠成交收益，也不证明实际替代盘口报价可得。
