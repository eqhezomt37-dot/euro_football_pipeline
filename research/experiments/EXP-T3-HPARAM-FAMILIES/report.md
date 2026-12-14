# Luna-4 全量 36 窗评估

生产基线对照使用 `scripts/eval_benchmark.py` 的 RawOOFStore 回放、active.json 阈值/池/单场限选与实水 PnL 算法。
新增候选采用单一 `L3c` 视角；加第 7 族臂将现役 L3c 六族与候选按等权族配方重放，替换臂以候选 raw 替代 L3c 的 `lgb_reg`。
训练底表为 `big5_v32_live_t20_train_clean.parquet`，因为它的 `2025-26_2025-10` 截止训练和 42,508 行 cal key 与现役 RawOOFStore 完全吻合。V33 ModelSpec/train 默认 `dataset_filename` 为 `big5_v32_dataset.parquet`；该表同窗 cal tail 有 42,508 行但与现役仅重合 37,010 行（新表多 7,906、缺 5,498），不能与现役 raw 在同一校准行集内嫁接。按 V3.3 `skew_jitter_sigma=0.008` 对每个 seed 的训练前缀施加反对称抖动，使用 seed 42 / 2024。

## Dev 三季全量及类别

指标列为注数、PnL、ROI、最大回撤及相对 `V3.3_live_prod_baseline` 的 ΔPnL / ΔROI / ΔDD。

| 候选臂 | 口径 | 范围 | 注数 | PnL (u) | ROI (%) | DD (u) | ΔPnL | ΔROI | ΔDD |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3.3_live_prod_baseline | B0_bare | all | 1406 | +111.209 | +7.91 | 15.356 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | goal | 12 | -6.038 | -50.31 | 7.225 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | corner | 208 | +15.125 | +7.27 | 7.363 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | card | 1186 | +102.121 | +8.61 | 12.767 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | season:2023-24 | 520 | +43.458 | +8.36 | 15.140 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | season:2024-25 | 603 | +65.963 | +10.94 | 7.261 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | B0_bare | season:2025-26 | 283 | +1.788 | +0.63 | 15.355 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | all | 1345 | +116.807 | +8.68 | 14.795 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | goal | 4 | -2.087 | -52.19 | 2.500 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | corner | 147 | +14.993 | +10.20 | 4.252 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | card | 1194 | +103.901 | +8.70 | 13.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | season:2023-24 | 496 | +39.186 | +7.90 | 14.795 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | season:2024-25 | 581 | +74.532 | +12.83 | 6.261 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | season:2025-26 | 268 | +3.089 | +1.15 | 11.045 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | all | 1305 | +118.649 | +9.09 | 14.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | goal | 1 | -1.000 | -100.00 | 1.000 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | corner | 104 | +16.364 | +15.74 | 4.205 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | card | 1200 | +103.285 | +8.61 | 13.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | season:2023-24 | 491 | +39.612 | +8.07 | 14.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | season:2024-25 | 567 | +74.543 | +13.15 | 6.261 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | season:2025-26 | 247 | +4.494 | +1.82 | 11.172 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | all | 1279 | +113.148 | +8.85 | 14.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | corner | 73 | +9.207 | +12.61 | 3.205 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | card | 1206 | +103.941 | +8.62 | 13.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | season:2023-24 | 484 | +34.822 | +7.19 | 14.295 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | season:2024-25 | 558 | +73.764 | +13.22 | 8.060 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | season:2025-26 | 237 | +4.562 | +1.93 | 11.748 | +0.000 | +0.00 | +0.000 |
| baseline_l3c | B0_bare | all | 1696 | +122.126 | +7.20 | 14.980 | +10.917 | -0.71 | -0.376 |
| baseline_l3c | B0_bare | goal | 14 | -3.565 | -25.46 | 5.915 | +2.473 | +24.85 | -1.310 |
| baseline_l3c | B0_bare | corner | 275 | +31.946 | +11.62 | 10.278 | +16.821 | +4.35 | +2.915 |
| baseline_l3c | B0_bare | card | 1407 | +93.745 | +6.66 | 17.421 | -8.376 | -1.95 | +4.654 |
| baseline_l3c | B0_bare | season:2023-24 | 616 | +44.045 | +7.15 | 14.980 | +0.587 | -1.21 | -0.160 |
| baseline_l3c | B0_bare | season:2024-25 | 696 | +70.817 | +10.17 | 7.584 | +4.854 | -0.77 | +0.323 |
| baseline_l3c | B0_bare | season:2025-26 | 384 | +7.263 | +1.89 | 10.800 | +5.475 | +1.26 | -4.555 |
| baseline_l3c | +watchlist_6 | all | 1630 | +117.603 | +7.21 | 14.340 | +0.796 | -1.47 | -0.455 |
| baseline_l3c | +watchlist_6 | goal | 6 | -4.190 | -69.83 | 4.190 | -2.103 | -17.64 | +1.690 |
| baseline_l3c | +watchlist_6 | corner | 202 | +26.364 | +13.05 | 5.827 | +11.371 | +2.85 | +1.575 |
| baseline_l3c | +watchlist_6 | card | 1422 | +95.429 | +6.71 | 17.421 | -8.472 | -1.99 | +4.126 |
| baseline_l3c | +watchlist_6 | season:2023-24 | 588 | +36.340 | +6.18 | 14.340 | -2.846 | -1.72 | -0.455 |
| baseline_l3c | +watchlist_6 | season:2024-25 | 668 | +73.356 | +10.98 | 7.584 | -1.176 | -1.85 | +1.323 |
| baseline_l3c | +watchlist_6 | season:2025-26 | 374 | +7.907 | +2.11 | 13.643 | +4.818 | +0.96 | +2.598 |
| baseline_l3c | +zpen_0.15 | all | 1571 | +111.944 | +7.13 | 17.028 | -6.705 | -1.96 | +2.733 |
| baseline_l3c | +zpen_0.15 | goal | 3 | -3.000 | -100.00 | 3.000 | -2.000 | +0.00 | +2.000 |
| baseline_l3c | +zpen_0.15 | corner | 141 | +19.150 | +13.58 | 7.325 | +2.786 | -2.16 | +3.120 |
| baseline_l3c | +zpen_0.15 | card | 1427 | +95.794 | +6.71 | 18.421 | -7.491 | -1.90 | +5.126 |
| baseline_l3c | +zpen_0.15 | season:2023-24 | 568 | +34.215 | +6.02 | 15.790 | -5.397 | -2.05 | +1.495 |
| baseline_l3c | +zpen_0.15 | season:2024-25 | 652 | +71.481 | +10.96 | 8.091 | -3.062 | -2.19 | +1.830 |
| baseline_l3c | +zpen_0.15 | season:2025-26 | 351 | +6.249 | +1.78 | 17.027 | +1.755 | -0.04 | +5.855 |
| baseline_l3c | +zpen_0.30 | all | 1536 | +117.812 | +7.67 | 15.790 | +4.664 | -1.18 | +1.495 |
| baseline_l3c | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| baseline_l3c | +zpen_0.30 | corner | 106 | +19.470 | +18.37 | 5.347 | +10.263 | +5.76 | +2.142 |
| baseline_l3c | +zpen_0.30 | card | 1430 | +98.343 | +6.88 | 17.646 | -5.598 | -1.74 | +4.351 |
| baseline_l3c | +zpen_0.30 | season:2023-24 | 562 | +35.559 | +6.33 | 15.790 | +0.737 | -0.86 | +1.495 |
| baseline_l3c | +zpen_0.30 | season:2024-25 | 633 | +74.678 | +11.80 | 6.760 | +0.914 | -1.42 | -1.300 |
| baseline_l3c | +zpen_0.30 | season:2025-26 | 341 | +7.574 | +2.22 | 15.634 | +3.012 | +0.29 | +3.886 |
| add7_catboost_reg | B0_bare | all | 1741 | +118.720 | +6.82 | 15.379 | +7.511 | -1.09 | +0.023 |
| add7_catboost_reg | B0_bare | goal | 2 | -0.225 | -11.25 | 1.000 | +5.813 | +39.06 | -6.225 |
| add7_catboost_reg | B0_bare | corner | 43 | +6.399 | +14.88 | 3.000 | -8.726 | +7.61 | -4.363 |
| add7_catboost_reg | B0_bare | card | 1696 | +112.546 | +6.64 | 15.495 | +10.425 | -1.97 | +2.728 |
| add7_catboost_reg | B0_bare | season:2023-24 | 603 | +35.311 | +5.86 | 14.877 | -8.147 | -2.50 | -0.263 |
| add7_catboost_reg | B0_bare | season:2024-25 | 715 | +78.332 | +10.96 | 9.758 | +12.369 | +0.02 | +2.497 |
| add7_catboost_reg | B0_bare | season:2025-26 | 423 | +5.078 | +1.20 | 15.379 | +3.290 | +0.57 | +0.024 |
| add7_catboost_reg | +watchlist_6 | all | 1727 | +119.368 | +6.91 | 16.495 | +2.561 | -1.77 | +1.700 |
| add7_catboost_reg | +watchlist_6 | goal | 0 | +0.000 | +0.00 | 0.000 | +2.087 | +52.19 | -2.500 |
| add7_catboost_reg | +watchlist_6 | corner | 24 | +5.130 | +21.37 | 3.500 | -9.863 | +11.17 | -0.752 |
| add7_catboost_reg | +watchlist_6 | card | 1703 | +114.239 | +6.71 | 16.495 | +10.338 | -1.99 | +3.200 |
| add7_catboost_reg | +watchlist_6 | season:2023-24 | 595 | +33.930 | +5.70 | 16.495 | -5.256 | -2.20 | +1.700 |
| add7_catboost_reg | +watchlist_6 | season:2024-25 | 710 | +79.361 | +11.18 | 10.618 | +4.829 | -1.65 | +4.357 |
| add7_catboost_reg | +watchlist_6 | season:2025-26 | 422 | +6.078 | +1.44 | 15.379 | +2.989 | +0.29 | +4.334 |
| add7_catboost_reg | +zpen_0.15 | all | 1714 | +118.370 | +6.91 | 16.495 | -0.279 | -2.18 | +2.200 |
| add7_catboost_reg | +zpen_0.15 | goal | 0 | +0.000 | +0.00 | 0.000 | +1.000 | +100.00 | -1.000 |
| add7_catboost_reg | +zpen_0.15 | corner | 10 | +3.243 | +32.43 | 2.000 | -13.121 | +16.69 | -2.205 |
| add7_catboost_reg | +zpen_0.15 | card | 1704 | +115.127 | +6.76 | 16.495 | +11.842 | -1.85 | +3.200 |
| add7_catboost_reg | +zpen_0.15 | season:2023-24 | 593 | +35.518 | +5.99 | 16.495 | -4.094 | -2.08 | +2.200 |
| add7_catboost_reg | +zpen_0.15 | season:2024-25 | 703 | +77.360 | +11.00 | 10.618 | +2.817 | -2.15 | +4.357 |
| add7_catboost_reg | +zpen_0.15 | season:2025-26 | 418 | +5.493 | +1.31 | 15.379 | +0.999 | -0.51 | +4.207 |
| add7_catboost_reg | +zpen_0.30 | all | 1710 | +115.140 | +6.73 | 16.495 | +1.992 | -2.12 | +2.200 |
| add7_catboost_reg | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| add7_catboost_reg | +zpen_0.30 | corner | 6 | +0.014 | +0.23 | 2.000 | -9.193 | -12.38 | -1.205 |
| add7_catboost_reg | +zpen_0.30 | card | 1704 | +115.127 | +6.76 | 16.495 | +11.186 | -1.86 | +3.200 |
| add7_catboost_reg | +zpen_0.30 | season:2023-24 | 591 | +33.862 | +5.73 | 16.495 | -0.960 | -1.46 | +2.200 |
| add7_catboost_reg | +zpen_0.30 | season:2024-25 | 701 | +75.786 | +10.81 | 10.618 | +2.022 | -2.41 | +2.558 |
| add7_catboost_reg | +zpen_0.30 | season:2025-26 | 418 | +5.493 | +1.31 | 15.379 | +0.931 | -0.62 | +3.631 |
| add7_cat_inner_tuned | B0_bare | all | 1748 | +133.661 | +7.65 | 17.095 | +22.452 | -0.26 | +1.739 |
| add7_cat_inner_tuned | B0_bare | goal | 2 | -0.225 | -11.25 | 1.000 | +5.813 | +39.06 | -6.225 |
| add7_cat_inner_tuned | B0_bare | corner | 43 | +6.399 | +14.88 | 3.000 | -8.726 | +7.61 | -4.363 |
| add7_cat_inner_tuned | B0_bare | card | 1703 | +127.486 | +7.49 | 17.870 | +25.365 | -1.12 | +5.103 |
| add7_cat_inner_tuned | B0_bare | season:2023-24 | 615 | +41.475 | +6.74 | 17.095 | -1.983 | -1.62 | +1.955 |
| add7_cat_inner_tuned | B0_bare | season:2024-25 | 720 | +81.171 | +11.27 | 9.758 | +15.208 | +0.33 | +2.497 |
| add7_cat_inner_tuned | B0_bare | season:2025-26 | 413 | +11.014 | +2.67 | 13.189 | +9.226 | +2.04 | -2.166 |
| add7_cat_inner_tuned | +watchlist_6 | all | 1734 | +134.308 | +7.75 | 18.870 | +17.501 | -0.93 | +4.075 |
| add7_cat_inner_tuned | +watchlist_6 | goal | 0 | +0.000 | +0.00 | 0.000 | +2.087 | +52.19 | -2.500 |
| add7_cat_inner_tuned | +watchlist_6 | corner | 24 | +5.130 | +21.37 | 3.500 | -9.863 | +11.17 | -0.752 |
| add7_cat_inner_tuned | +watchlist_6 | card | 1710 | +129.179 | +7.55 | 18.870 | +25.278 | -1.15 | +5.575 |
| add7_cat_inner_tuned | +watchlist_6 | season:2023-24 | 607 | +40.095 | +6.61 | 18.870 | +0.909 | -1.29 | +4.075 |
| add7_cat_inner_tuned | +watchlist_6 | season:2024-25 | 715 | +82.200 | +11.50 | 10.618 | +7.668 | -1.33 | +4.357 |
| add7_cat_inner_tuned | +watchlist_6 | season:2025-26 | 412 | +12.014 | +2.92 | 13.189 | +8.925 | +1.77 | +2.144 |
| add7_cat_inner_tuned | +zpen_0.15 | all | 1721 | +131.922 | +7.67 | 18.870 | +13.273 | -1.42 | +4.575 |
| add7_cat_inner_tuned | +zpen_0.15 | goal | 0 | +0.000 | +0.00 | 0.000 | +1.000 | +100.00 | -1.000 |
| add7_cat_inner_tuned | +zpen_0.15 | corner | 11 | +2.744 | +24.94 | 2.500 | -13.620 | +9.20 | -1.705 |
| add7_cat_inner_tuned | +zpen_0.15 | card | 1710 | +129.179 | +7.55 | 18.870 | +25.894 | -1.06 | +5.575 |
| add7_cat_inner_tuned | +zpen_0.15 | season:2023-24 | 605 | +40.294 | +6.66 | 18.870 | +0.682 | -1.41 | +4.575 |
| add7_cat_inner_tuned | +zpen_0.15 | season:2024-25 | 708 | +80.198 | +11.33 | 10.618 | +5.655 | -1.82 | +4.357 |
| add7_cat_inner_tuned | +zpen_0.15 | season:2025-26 | 408 | +11.429 | +2.80 | 13.189 | +6.935 | +0.98 | +2.017 |
| add7_cat_inner_tuned | +zpen_0.30 | all | 1717 | +130.080 | +7.58 | 18.870 | +16.932 | -1.27 | +4.575 |
| add7_cat_inner_tuned | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| add7_cat_inner_tuned | +zpen_0.30 | corner | 6 | +0.014 | +0.23 | 2.000 | -9.193 | -12.38 | -1.205 |
| add7_cat_inner_tuned | +zpen_0.30 | card | 1711 | +130.067 | +7.60 | 18.870 | +26.126 | -1.02 | +5.575 |
| add7_cat_inner_tuned | +zpen_0.30 | season:2023-24 | 603 | +40.026 | +6.64 | 18.870 | +5.204 | -0.55 | +4.575 |
| add7_cat_inner_tuned | +zpen_0.30 | season:2024-25 | 706 | +78.625 | +11.14 | 10.618 | +4.861 | -2.08 | +2.558 |
| add7_cat_inner_tuned | +zpen_0.30 | season:2025-26 | 408 | +11.429 | +2.80 | 13.189 | +6.867 | +0.87 | +1.441 |
| replace_lgb_catboost_reg | B0_bare | all | 1758 | +119.460 | +6.80 | 20.187 | +8.251 | -1.11 | +4.831 |
| replace_lgb_catboost_reg | B0_bare | goal | 1 | -1.000 | -100.00 | 1.000 | +5.038 | -49.69 | -6.225 |
| replace_lgb_catboost_reg | B0_bare | corner | 21 | +1.758 | +8.37 | 3.500 | -13.367 | +1.10 | -3.863 |
| replace_lgb_catboost_reg | B0_bare | card | 1736 | +118.702 | +6.84 | 20.187 | +16.581 | -1.77 | +7.420 |
| replace_lgb_catboost_reg | B0_bare | season:2023-24 | 600 | +37.924 | +6.32 | 16.701 | -5.534 | -2.04 | +1.561 |
| replace_lgb_catboost_reg | B0_bare | season:2024-25 | 722 | +85.591 | +11.85 | 9.587 | +19.628 | +0.91 | +2.326 |
| replace_lgb_catboost_reg | B0_bare | season:2025-26 | 436 | -4.054 | -0.93 | 20.187 | -5.842 | -1.56 | +4.832 |
| replace_lgb_catboost_reg | +watchlist_6 | all | 1747 | +123.971 | +7.10 | 20.187 | +7.164 | -1.58 | +5.392 |
| replace_lgb_catboost_reg | +watchlist_6 | goal | 0 | +0.000 | +0.00 | 0.000 | +2.087 | +52.19 | -2.500 |
| replace_lgb_catboost_reg | +watchlist_6 | corner | 9 | +3.628 | +40.31 | 2.000 | -11.365 | +30.11 | -2.252 |
| replace_lgb_catboost_reg | +watchlist_6 | card | 1738 | +120.343 | +6.92 | 20.187 | +16.442 | -1.78 | +6.892 |
| replace_lgb_catboost_reg | +watchlist_6 | season:2023-24 | 593 | +40.210 | +6.78 | 16.701 | +1.024 | -1.12 | +1.906 |
| replace_lgb_catboost_reg | +watchlist_6 | season:2024-25 | 718 | +87.816 | +12.23 | 9.587 | +13.284 | -0.60 | +3.326 |
| replace_lgb_catboost_reg | +watchlist_6 | season:2025-26 | 436 | -4.054 | -0.93 | 20.187 | -7.143 | -2.08 | +9.142 |
| replace_lgb_catboost_reg | +zpen_0.15 | all | 1741 | +120.932 | +6.95 | 20.187 | +2.283 | -2.14 | +5.892 |
| replace_lgb_catboost_reg | +zpen_0.15 | goal | 0 | +0.000 | +0.00 | 0.000 | +1.000 | +100.00 | -1.000 |
| replace_lgb_catboost_reg | +zpen_0.15 | corner | 2 | -0.192 | -9.60 | 1.000 | -16.556 | -25.34 | -3.205 |
| replace_lgb_catboost_reg | +zpen_0.15 | card | 1739 | +121.124 | +6.97 | 20.187 | +17.839 | -1.64 | +6.892 |
| replace_lgb_catboost_reg | +zpen_0.15 | season:2023-24 | 591 | +38.554 | +6.52 | 16.701 | -1.058 | -1.55 | +2.406 |
| replace_lgb_catboost_reg | +zpen_0.15 | season:2024-25 | 714 | +86.433 | +12.11 | 9.587 | +11.890 | -1.04 | +3.326 |
| replace_lgb_catboost_reg | +zpen_0.15 | season:2025-26 | 436 | -4.054 | -0.93 | 20.187 | -8.548 | -2.75 | +9.015 |
| replace_lgb_catboost_reg | +zpen_0.30 | all | 1741 | +120.932 | +6.95 | 20.187 | +7.784 | -1.90 | +5.892 |
| replace_lgb_catboost_reg | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| replace_lgb_catboost_reg | +zpen_0.30 | corner | 2 | -0.192 | -9.60 | 1.000 | -9.399 | -22.21 | -2.205 |
| replace_lgb_catboost_reg | +zpen_0.30 | card | 1739 | +121.124 | +6.97 | 20.187 | +17.183 | -1.65 | +6.892 |
| replace_lgb_catboost_reg | +zpen_0.30 | season:2023-24 | 591 | +38.554 | +6.52 | 16.701 | +3.732 | -0.67 | +2.406 |
| replace_lgb_catboost_reg | +zpen_0.30 | season:2024-25 | 714 | +86.433 | +12.11 | 9.587 | +12.669 | -1.11 | +1.527 |
| replace_lgb_catboost_reg | +zpen_0.30 | season:2025-26 | 436 | -4.054 | -0.93 | 20.187 | -8.616 | -2.86 | +8.439 |
| replace_lgb_cat_inner_tuned | B0_bare | all | 1782 | +132.565 | +7.44 | 17.516 | +21.356 | -0.47 | +2.160 |
| replace_lgb_cat_inner_tuned | B0_bare | goal | 1 | -1.000 | -100.00 | 1.000 | +5.038 | -49.69 | -6.225 |
| replace_lgb_cat_inner_tuned | B0_bare | corner | 21 | +1.758 | +8.37 | 3.500 | -13.367 | +1.10 | -3.863 |
| replace_lgb_cat_inner_tuned | B0_bare | card | 1760 | +131.807 | +7.49 | 17.516 | +29.686 | -1.12 | +4.749 |
| replace_lgb_cat_inner_tuned | B0_bare | season:2023-24 | 625 | +44.432 | +7.11 | 15.275 | +0.974 | -1.25 | +0.135 |
| replace_lgb_cat_inner_tuned | B0_bare | season:2024-25 | 731 | +86.064 | +11.77 | 9.587 | +20.101 | +0.83 | +2.326 |
| replace_lgb_cat_inner_tuned | B0_bare | season:2025-26 | 426 | +2.069 | +0.49 | 17.516 | +0.281 | -0.14 | +2.161 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | all | 1771 | +137.076 | +7.74 | 17.516 | +20.269 | -0.94 | +2.721 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | goal | 0 | +0.000 | +0.00 | 0.000 | +2.087 | +52.19 | -2.500 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | corner | 9 | +3.628 | +40.31 | 2.000 | -11.365 | +30.11 | -2.252 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | card | 1762 | +133.448 | +7.57 | 17.516 | +29.547 | -1.13 | +4.221 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | season:2023-24 | 618 | +46.718 | +7.56 | 14.437 | +7.532 | -0.34 | -0.358 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | season:2024-25 | 727 | +88.288 | +12.14 | 9.587 | +13.756 | -0.69 | +3.326 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | season:2025-26 | 426 | +2.069 | +0.49 | 17.516 | -1.020 | -0.66 | +6.471 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | all | 1765 | +134.037 | +7.59 | 17.516 | +15.388 | -1.50 | +3.221 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | goal | 0 | +0.000 | +0.00 | 0.000 | +1.000 | +100.00 | -1.000 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | corner | 2 | -0.192 | -9.60 | 1.000 | -16.556 | -25.34 | -3.205 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | card | 1763 | +134.229 | +7.61 | 17.516 | +30.944 | -1.00 | +4.221 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | season:2023-24 | 616 | +45.062 | +7.32 | 14.437 | +5.450 | -0.75 | +0.142 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | season:2024-25 | 723 | +86.906 | +12.02 | 9.587 | +12.363 | -1.13 | +3.326 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | season:2025-26 | 426 | +2.069 | +0.49 | 17.516 | -2.425 | -1.33 | +6.344 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | all | 1765 | +134.037 | +7.59 | 17.516 | +20.889 | -1.26 | +3.221 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | goal | 0 | +0.000 | +0.00 | 0.000 | +0.000 | +0.00 | +0.000 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | corner | 2 | -0.192 | -9.60 | 1.000 | -9.399 | -22.21 | -2.205 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | card | 1763 | +134.229 | +7.61 | 17.516 | +30.288 | -1.01 | +4.221 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | season:2023-24 | 616 | +45.062 | +7.32 | 14.437 | +10.240 | +0.13 | +0.142 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | season:2024-25 | 723 | +86.906 | +12.02 | 9.587 | +13.142 | -1.20 | +1.527 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | season:2025-26 | 426 | +2.069 | +0.49 | 17.516 | -2.493 | -1.44 | +5.768 |

## 2026-27 开放参考季

此季单独展示，不并入 Dev 三季胜负判断。

| 候选臂 | 口径 | 注数 | PnL (u) | ROI (%) | DD (u) | ΔPnL | ΔROI | ΔDD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3.3_live_prod_baseline | B0_bare | 34 | -1.239 | -3.64 | 3.250 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +watchlist_6 | 31 | -3.902 | -12.59 | 4.428 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.15 | 27 | -3.177 | -11.77 | 3.449 | +0.000 | +0.00 | +0.000 |
| V3.3_live_prod_baseline | +zpen_0.30 | 25 | -2.977 | -11.91 | 2.977 | +0.000 | +0.00 | +0.000 |
| baseline_l3c | B0_bare | 65 | -0.676 | -1.04 | 6.906 | +0.563 | +2.60 | +3.656 |
| baseline_l3c | +watchlist_6 | 62 | -1.717 | -2.77 | 5.528 | +2.185 | +9.82 | +1.100 |
| baseline_l3c | +zpen_0.15 | 50 | -1.525 | -3.05 | 4.567 | +1.652 | +8.72 | +1.118 |
| baseline_l3c | +zpen_0.30 | 47 | -2.217 | -4.72 | 4.367 | +0.760 | +7.19 | +1.390 |
| add7_catboost_reg | B0_bare | 69 | +2.540 | +3.68 | 4.361 | +3.779 | +7.32 | +1.111 |
| add7_catboost_reg | +watchlist_6 | 67 | +0.924 | +1.38 | 4.361 | +4.826 | +13.97 | -0.067 |
| add7_catboost_reg | +zpen_0.15 | 66 | +0.130 | +0.20 | 4.361 | +3.307 | +11.97 | +0.912 |
| add7_catboost_reg | +zpen_0.30 | 65 | +1.130 | +1.74 | 4.086 | +4.107 | +13.65 | +1.109 |
| add7_cat_inner_tuned | B0_bare | 71 | +4.784 | +6.74 | 3.700 | +6.023 | +10.38 | +0.450 |
| add7_cat_inner_tuned | +watchlist_6 | 69 | +3.167 | +4.59 | 3.700 | +7.069 | +17.18 | -0.728 |
| add7_cat_inner_tuned | +zpen_0.15 | 68 | +2.373 | +3.49 | 3.700 | +5.550 | +15.26 | +0.251 |
| add7_cat_inner_tuned | +zpen_0.30 | 67 | +3.373 | +5.04 | 3.700 | +6.350 | +16.95 | +0.723 |
| replace_lgb_catboost_reg | B0_bare | 72 | +4.460 | +6.20 | 3.821 | +5.699 | +9.84 | +0.571 |
| replace_lgb_catboost_reg | +watchlist_6 | 71 | +3.620 | +5.10 | 3.821 | +7.522 | +17.69 | -0.607 |
| replace_lgb_catboost_reg | +zpen_0.15 | 69 | +3.825 | +5.54 | 3.821 | +7.002 | +17.31 | +0.372 |
| replace_lgb_catboost_reg | +zpen_0.30 | 69 | +3.825 | +5.54 | 3.821 | +6.802 | +17.45 | +0.844 |
| replace_lgb_cat_inner_tuned | B0_bare | 72 | +4.460 | +6.20 | 3.821 | +5.699 | +9.84 | +0.571 |
| replace_lgb_cat_inner_tuned | +watchlist_6 | 71 | +3.620 | +5.10 | 3.821 | +7.522 | +17.69 | -0.607 |
| replace_lgb_cat_inner_tuned | +zpen_0.15 | 69 | +3.825 | +5.54 | 3.821 | +7.002 | +17.31 | +0.372 |
| replace_lgb_cat_inner_tuned | +zpen_0.30 | 69 | +3.825 | +5.54 | 3.821 | +6.802 | +17.45 | +0.844 |

逐项数据：`metrics.csv`；机器可读结果：`stage2_metrics.json`。
