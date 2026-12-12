# 2026-27 真实北京时间 19:00 早盘零水份大考

> [!WARNING]
> `all_20` 模型表现结论待 `EXP-V31-derived-nb-fix` 重测；旧单队角球/牌数 `Derived_Star` 盘口存在系统性压低 `0.25~0.50` 档偏差，且 `_opening_frame` 漏重算 `tgt_unit_mean`、`tgt_margin_sharpe`、`ev11_r5_edge`、`sos_edge_all`。`19:00` 采集覆盖统计与单队进球分项可保留，原始数字仅作历史记录。

- 覆盖口径：总场次 `594`，北京时间 `12:00 ~ 19:00` 已开球未覆盖 `3` 场，纳入评估 `591` 场，19:00 vs closing 同线率 `81.68%`。

## 18 项正式池核心对比（orig_main / 0.76）

| track   | pool             | season_group   |   min_hk |   score_gate | execution   |   bets |   unbeaten_pct |   win_dec_pct |   unit_sum |   unit_max_dd |   pnl_sum |   roi_pct |   pnl_max_dd |   dev_pos_seasons_unit |   dev_pos_seasons_pnl | candidate           | view     |
|:--------|:-----------------|:---------------|---------:|-------------:|:------------|-------:|---------------:|--------------:|-----------:|--------------:|----------:|----------:|-------------:|-----------------------:|----------------------:|:--------------------|:---------|
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.6 | orig_main   |    310 |          61.94 |         60.4  |       59   |           6.5 |     27.8  |      8.97 |         7.38 |                      0 |                     0 | v30_early_base      | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.7 | orig_main   |    264 |          64.77 |         63.1  |       64   |           4   |     36.24 |     13.73 |         4    |                      0 |                     0 | v30_early_base      | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.8 | orig_main   |    208 |          65.38 |         63.45 |       52.5 |           5   |     30.46 |     14.64 |         5.87 |                      0 |                     0 | v30_early_base      | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.9 | orig_main   |    159 |          64.78 |         62.42 |       39   |           5   |     22.05 |     13.87 |         5.87 |                      0 |                     0 | v30_early_base      | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          2   | orig_main   |    109 |          63.3  |         60.78 |       24   |           3.5 |     12.39 |     11.37 |         4.29 |                      0 |                     0 | v30_early_base      | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.6 | orig_main   |    378 |          56.35 |         54.92 |       38.5 |           9.5 |     15.69 |      4.15 |        11.51 |                      0 |                     0 | v30_no_water_skew   | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.7 | orig_main   |    344 |          56.1  |         54.52 |       32   |           8.5 |     11.33 |      3.29 |         9.06 |                      0 |                     0 | v30_no_water_skew   | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.8 | orig_main   |    289 |          56.4  |         54.84 |       26.5 |           9   |      8.95 |      3.1  |         9.92 |                      0 |                     0 | v30_no_water_skew   | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.9 | orig_main   |    242 |          57.02 |         55.36 |       25   |           9   |     10.23 |      4.23 |         9.43 |                      0 |                     0 | v30_no_water_skew   | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          2   | orig_main   |    192 |          57.29 |         55.68 |       22   |           9.5 |     10.07 |      5.24 |        10.8  |                      0 |                     0 | v30_no_water_skew   | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.6 | orig_main   |    368 |          59.78 |         58.07 |       56.5 |           8.5 |     29.87 |      8.12 |         9.72 |                      0 |                     0 | v30_open_water_skew | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.7 | orig_main   |    326 |          60.74 |         58.97 |       53.5 |           7.5 |     29.46 |      9.04 |        10.32 |                      0 |                     0 | v30_open_water_skew | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.8 | orig_main   |    261 |          60.92 |         59.04 |       43.5 |           9.5 |     24.19 |      9.27 |        12.09 |                      0 |                     0 | v30_open_water_skew | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          1.9 | orig_main   |    221 |          61.99 |         60    |       40.5 |          10.5 |     24.2  |     10.95 |        10.94 |                      0 |                     0 | v30_open_water_skew | bjt_1900 |
| early   | excl_corner_hcap | 2026-27        |     0.76 |          2   | orig_main   |    178 |          64.04 |         62.13 |       40   |           6.5 |     26.04 |     14.63 |         6.94 |                      0 |                     0 | v30_open_water_skew | bjt_1900 |

## 19:00 各市场历史切片覆盖率

| market        |   covered |   eligible |     rate |
|:--------------|----------:|-----------:|---------:|
| 1x2           |       590 |        591 | 0.998308 |
| asian         |       590 |        591 | 0.998308 |
| asian_half    |       589 |        591 | 0.996616 |
| goalline      |       590 |        591 | 0.998308 |
| goalline_half |       589 |        591 | 0.996616 |
| corner        |       590 |        591 | 0.998308 |
| corner_half   |       582 |        591 | 0.984772 |
| corner_asian  |       577 |        591 | 0.976311 |
| cards         |       585 |        591 | 0.989848 |
| cards_asian   |       584 |        591 | 0.988156 |
