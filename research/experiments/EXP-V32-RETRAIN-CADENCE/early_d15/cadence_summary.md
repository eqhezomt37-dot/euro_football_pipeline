# V3.2 半月重训（d>=15）vs 自然月重训快验报告（early）

验证赛季：`2024-25, 2025-26`；补训下半月窗数：20。

## 1. 全量候选合同 Spearman 排序力（核心老化判据）

| subset                  | cadence   |   rows |   spearman |
|:------------------------|:----------|-------:|-----------:|
| H1_D01_14(上半月对照)   | monthly   |  60032 |    0.06949 |
| H2_D15_31(下半月老模型) | monthly   |  77098 |    0.06638 |
| H2_D15_31(下半月中补训) | biweekly  |  77098 |    0.06668 |
| ALL_两季全量            | monthly   | 137130 |    0.06772 |
| ALL_两季全量            | biweekly  | 137130 |    0.06788 |

## 2. 固定门槛选单对照（hk>=0.76, score>=1.8）

| track   | pool             | slice     | cadence   |   bets |   unbeaten_pct |   win_dec_pct |   unit_sum |   unit_max_dd |   pnl_sum |   pnl_max_dd |   roi_pct |   sale_day_unit_dd |   sale_day_pnl_dd |   longest_losing_bet_streak |   longest_losing_sale_days |
|:--------|:-----------------|:----------|:----------|-------:|---------------:|--------------:|-----------:|--------------:|----------:|-------------:|----------:|-------------------:|------------------:|----------------------------:|---------------------------:|
| early   | excl_corner_hcap | H2_D15_31 | monthly   |    510 |          58.82 |         56.43 |       53.5 |          15.5 |     6.63  |       18.018 |     1.3   |               15.5 |            18.018 |                          11 |                          6 |
| early   | excl_corner_hcap | H2_D15_31 | biweekly  |    502 |          59.16 |         56.48 |       53   |          17.5 |     6.825 |       19.698 |     1.36  |               17.5 |            19.698 |                          12 |                          6 |
| early   | excl_corner_hcap | ALL       | monthly   |    917 |          61.83 |         58.63 |      134   |          13.5 |    46.871 |       17.057 |     5.111 |               13.5 |            17.057 |                           9 |                          7 |
| early   | excl_corner_hcap | ALL       | biweekly  |    909 |          62.05 |         58.68 |      133.5 |          15.5 |    47.066 |       18.737 |     5.178 |               15.5 |            18.737 |                          10 |                          7 |
| early   | excl_corner_hcap | 2024-25   | monthly   |    594 |          62.63 |         59.41 |       91.5 |          13.5 |    36.411 |       17.057 |     6.13  |               13.5 |            17.057 |                           9 |                          6 |
| early   | excl_corner_hcap | 2024-25   | biweekly  |    587 |          63.03 |         59.67 |       93   |          15.5 |    38.166 |       18.737 |     6.502 |               15.5 |            18.737 |                          10 |                          6 |
| early   | excl_corner_hcap | 2025-26   | monthly   |    323 |          60.37 |         57.19 |       42.5 |           7.5 |    10.46  |       12.405 |     3.239 |                7.5 |            12.405 |                           6 |                          7 |
| early   | excl_corner_hcap | 2025-26   | biweekly  |    322 |          60.25 |         56.9  |       40.5 |           9.5 |     8.9   |       13.441 |     2.764 |                9.5 |            13.441 |                           8 |                          7 |
| early   | Real_Asian       | H2_D15_31 | monthly   |    334 |          62.28 |         59.49 |       59.5 |           6   |    27.7   |        8.275 |     8.293 |                6   |             8.275 |                           5 |                          5 |
| early   | Real_Asian       | H2_D15_31 | biweekly  |    326 |          61.35 |         58.28 |       50   |           6   |    20     |        9.125 |     6.135 |                6   |             9.125 |                           5 |                          4 |
| early   | Real_Asian       | ALL       | monthly   |    612 |          64.54 |         60.62 |      117.5 |           6   |    60.075 |        8.25  |     9.816 |                6   |             8.25  |                           5 |                          9 |
| early   | Real_Asian       | ALL       | biweekly  |    604 |          64.07 |         59.96 |      108   |           7   |    52.375 |        9.1   |     8.671 |                7   |             9.1   |                           5 |                          9 |
| early   | Real_Asian       | 2024-25   | monthly   |    379 |          65.17 |         61.29 |       77.5 |           5   |    43.35  |        8.25  |    11.438 |                5   |             8.25  |                           5 |                          5 |
| early   | Real_Asian       | 2024-25   | biweekly  |    375 |          65.07 |         61.01 |       74   |           5   |    40.7   |        9.1   |    10.853 |                5   |             9.1   |                           5 |                          4 |
| early   | Real_Asian       | 2025-26   | monthly   |    233 |          63.52 |         59.52 |       40   |           6   |    16.725 |        6.775 |     7.178 |                6   |             6.775 |                           4 |                          9 |
| early   | Real_Asian       | 2025-26   | biweekly  |    229 |          62.45 |         58.25 |       34   |           7   |    11.675 |        8.475 |     5.098 |                7   |             8.475 |                           5 |                          9 |

## 3. 7 日循环区块 Bootstrap（biweekly - monthly）

| track   | pool             | slice     | challenger   | baseline   |   delta_pnl |   ci95_low |   ci95_high |   prob_positive |
|:--------|:-----------------|:----------|:-------------|:-----------|------------:|-----------:|------------:|----------------:|
| early   | excl_corner_hcap | H2_D15_31 | biweekly     | monthly    |      0.1945 |   -15.2108 |    13.2205  |        0.499499 |
| early   | excl_corner_hcap | ALL       | biweekly     | monthly    |      0.1945 |   -15.183  |    13.6673  |        0.522523 |
| early   | excl_corner_hcap | 2024-25   | biweekly     | monthly    |      1.7545 |   -10.6696 |    13.8121  |        0.632633 |
| early   | excl_corner_hcap | 2025-26   | biweekly     | monthly    |     -1.56   |    -8.151  |     4.94805 |        0.325325 |
| early   | Real_Asian       | H2_D15_31 | biweekly     | monthly    |     -7.7    |   -17.3075 |     1.4025  |        0.045045 |
| early   | Real_Asian       | ALL       | biweekly     | monthly    |     -7.7    |   -17.35   |     1.02625 |        0.045045 |
| early   | Real_Asian       | 2024-25   | biweekly     | monthly    |     -2.65   |   -10.78   |     4.9775  |        0.263263 |
| early   | Real_Asian       | 2025-26   | biweekly     | monthly    |     -5.05   |   -10.255  |    -0.35    |        0.018018 |
