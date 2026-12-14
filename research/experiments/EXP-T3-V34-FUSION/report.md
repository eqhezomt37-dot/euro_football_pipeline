# Luna-5 双轨 6 视角合体与插件重审

零训练重放现存 OOF；Dev 三季比较以销售日为配对单位，对同插件底座差异执行 3,000 次 bootstrap，并按插件方案分别做 Holm 校正。26-27 独立列示，仅作开放参考。

## 结论摘要

| 轨道 | 预选导出底座 | 比较插件 | Dev 注数 | PnL (u) | ROI (%) | 最大回撤 (u) |
|---|---|---|---:|---:|---:|---:|
| live | F3_tree75_drop_Lfh | 5 项观察名单 + zpen 0.15 + 派生半场豁免 | 1,426 | +132.579 | 9.30 | 10.578 |
| early | F1_tree75 | 5 项观察名单 + zpen 0.15 + 派生半场豁免 | 963 | +92.297 | 9.58 | 11.193 |

- F0 生产硬门禁通过：live 1,279 注 / +113.148u；early 748 注 / +53.211u。
- 临场 Cat 嫁接 F6 在该插件下为 +130.240u、ROI 7.90%、最大回撤 14.541u；F3 的收益、ROI 和回撤更优，Cat 嫁接未形成三杀。
- 早盘 F4_trim3 达到 +100.341u，但最大回撤 15.301u；选择 F1_tree75 作为收益、ROI 与回撤较均衡且可直接按标准 6 视角配方重放的导出候选。
- 同插件底座相对 F0 的销售日配对 bootstrap 均为 3,000 次；本次 Holm 校正后候选 p 值均为 1.000，不能据此宣称统计显著。
- `metrics.csv` 每行 `metrics_json` 保存 Dev 三季、goal/corner/card 及 2026-27 参考季完整指标；其余配对检验字段同时列出原始 p 值、95% 区间及 Holm p 值。
- 标准导出：live `V34_live_F3_tree75_5view`；early `V34_early_F1_tree75_6view`，各 36 窗。
- `raw_oof/` 另保留对照臂 `V34_live_F6_tree75_80_cat20` 与 `V34_early_F3_tree75_5view`，各 36 窗，便于复核早先候选；它们不是最终选定的导出臂。
- live 导出已由 `scripts/eval_benchmark.py` 验证：`+zpen_0.30` 为 1,362 注 / +126.552u，ROI 9.29%，最大回撤 11.525u；与矩阵对应底座一致。

## 已选底座分季、分类与参考季

| 轨道 / 底座 | 切片 | 注数 | PnL (u) | ROI (%) | 最大回撤 (u) |
|---|---|---:|---:|---:|---:|
| live / F3_tree75_drop_Lfh | Dev 全部 | 1426 | +132.579 | 9.30 | 10.578 |
| live / F3_tree75_drop_Lfh | 2023-24 | 538 | +51.517 | 9.58 | 10.578 |
| live / F3_tree75_drop_Lfh | 2024-25 | 594 | +73.730 | 12.41 | 10.437 |
| live / F3_tree75_drop_Lfh | 2025-26 | 294 | +7.333 | 2.49 | 7.621 |
| live / F3_tree75_drop_Lfh | goal | 1 | -1.000 | -100.00 | 1.000 |
| live / F3_tree75_drop_Lfh | corner | 188 | +18.925 | 10.07 | 5.324 |
| live / F3_tree75_drop_Lfh | card | 1237 | +114.655 | 9.27 | 13.579 |
| live / F3_tree75_drop_Lfh | 2026-27 参考 | 31 | -2.875 | -9.27 | 5.200 |
| early / F1_tree75 | Dev 全部 | 963 | +92.297 | 9.58 | 11.193 |
| early / F1_tree75 | 2023-24 | 371 | +21.713 | 5.85 | 9.472 |
| early / F1_tree75 | 2024-25 | 424 | +44.930 | 10.60 | 11.193 |
| early / F1_tree75 | 2025-26 | 168 | +25.654 | 15.27 | 6.874 |
| early / F1_tree75 | goal | 20 | +0.051 | 0.26 | 2.642 |
| early / F1_tree75 | corner | 252 | +21.167 | 8.40 | 6.045 |
| early / F1_tree75 | card | 691 | +71.079 | 10.29 | 12.513 |
| early / F1_tree75 | 2026-27 参考 | 41 | -0.024 | -0.06 | 6.421 |

完整 91 组底座 × 插件结果和每组的分季、分类及参考季字段均保存在 `metrics.csv` 的 `metrics_json`。

| Track | 底座 | 插件 | 注数 | PnL (u) | ROI (%) | 最大回撤 (u) |
|---|---|---|---:|---:|---:|---:|
| live | F0_baseline | B0_bare | 1406 | 111.209 | 7.91 | 15.356 |
| live | F0_baseline | +watchlist_6 | 1345 | 116.807 | 8.68 | 14.795 |
| live | F0_baseline | +watchlist_5_no_home_cor | 1350 | 119.526 | 8.85 | 14.795 |
| live | F0_baseline | +watchlist_5_zpen_0.15 | 1307 | 119.743 | 9.16 | 14.295 |
| live | F0_baseline | +watchlist_5_zpen_0.15_no_derived | 1327 | 115.585 | 8.71 | 14.795 |
| live | F0_baseline | +watchlist_6_zpen_0.15 | 1305 | 118.649 | 9.09 | 14.295 |
| live | F0_baseline | +watchlist_6_zpen_0.30 | 1279 | 113.148 | 8.85 | 14.295 |
| live | F1_tree75 | B0_bare | 1474 | 127.805 | 8.67 | 13.017 |
| live | F1_tree75 | +watchlist_6 | 1415 | 129.293 | 9.14 | 13.646 |
| live | F1_tree75 | +watchlist_5_no_home_cor | 1421 | 130.657 | 9.19 | 13.646 |
| live | F1_tree75 | +watchlist_5_zpen_0.15 | 1372 | 125.136 | 9.12 | 14.5 |
| live | F1_tree75 | +watchlist_5_zpen_0.15_no_derived | 1399 | 128.822 | 9.21 | 13.66 |
| live | F1_tree75 | +watchlist_6_zpen_0.15 | 1368 | 123.602 | 9.04 | 14.5 |
| live | F1_tree75 | +watchlist_6_zpen_0.30 | 1337 | 118.016 | 8.83 | 13.5 |
| live | F5a_80_20 | B0_bare | 1650 | 126.534 | 7.67 | 17.641 |
| live | F5a_80_20 | +watchlist_6 | 1648 | 128.534 | 7.8 | 17.641 |
| live | F5a_80_20 | +watchlist_5_no_home_cor | 1648 | 128.534 | 7.8 | 17.641 |
| live | F5a_80_20 | +watchlist_5_zpen_0.15 | 1645 | 126.087 | 7.66 | 17.641 |
| live | F5a_80_20 | +watchlist_5_zpen_0.15_no_derived | 1646 | 126.864 | 7.71 | 17.641 |
| live | F5a_80_20 | +watchlist_6_zpen_0.15 | 1645 | 126.087 | 7.66 | 17.641 |
| live | F5a_80_20 | +watchlist_6_zpen_0.30 | 1644 | 122.99 | 7.48 | 17.641 |
| live | F5b_70_30 | B0_bare | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_6 | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_5_no_home_cor | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_5_zpen_0.15 | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_5_zpen_0.15_no_derived | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_6_zpen_0.15 | 1915 | 142.883 | 7.46 | 17.879 |
| live | F5b_70_30 | +watchlist_6_zpen_0.30 | 1915 | 142.883 | 7.46 | 17.879 |
| live | F2_drop_Lfh | B0_bare | 1457 | 128.613 | 8.83 | 14.576 |
| live | F2_drop_Lfh | +watchlist_6 | 1389 | 135.992 | 9.79 | 11.847 |
| live | F2_drop_Lfh | +watchlist_5_no_home_cor | 1406 | 138.272 | 9.83 | 11.847 |
| live | F2_drop_Lfh | +watchlist_5_zpen_0.15 | 1328 | 120.072 | 9.04 | 14.229 |
| live | F2_drop_Lfh | +watchlist_5_zpen_0.15_no_derived | 1347 | 124.907 | 9.27 | 14.229 |
| live | F2_drop_Lfh | +watchlist_6_zpen_0.15 | 1321 | 117.542 | 8.9 | 14.229 |
| live | F2_drop_Lfh | +watchlist_6_zpen_0.30 | 1293 | 122.588 | 9.48 | 13.229 |
| live | F3_tree75_drop_Lfh | B0_bare | 1515 | 134.133 | 8.85 | 11.123 |
| live | F3_tree75_drop_Lfh | +watchlist_6 | 1454 | 134.603 | 9.26 | 11.578 |
| live | F3_tree75_drop_Lfh | +watchlist_5_no_home_cor | 1470 | 136.451 | 9.28 | 11.578 |
| live | F3_tree75_drop_Lfh | +watchlist_5_zpen_0.15 | 1402 | 132.498 | 9.45 | 10.937 |
| live | F3_tree75_drop_Lfh | +watchlist_5_zpen_0.15_no_derived | 1426 | 132.579 | 9.3 | 10.578 |
| live | F3_tree75_drop_Lfh | +watchlist_6_zpen_0.15 | 1396 | 130.682 | 9.36 | 11.525 |
| live | F3_tree75_drop_Lfh | +watchlist_6_zpen_0.30 | 1362 | 126.552 | 9.29 | 11.525 |
| live | F6_5view_tree75_plus_cat | B0_bare | 1655 | 132.284 | 7.99 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_6 | 1653 | 134.284 | 8.12 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_5_no_home_cor | 1653 | 134.284 | 8.12 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_5_zpen_0.15 | 1647 | 127.675 | 7.75 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_5_zpen_0.15_no_derived | 1648 | 130.24 | 7.9 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_6_zpen_0.15 | 1647 | 127.675 | 7.75 | 14.541 |
| live | F6_5view_tree75_plus_cat | +watchlist_6_zpen_0.30 | 1647 | 127.675 | 7.75 | 14.541 |
| live | F4_tree75_trim3 | B0_bare | 1592 | 114.579 | 7.2 | 13.874 |
| live | F4_tree75_trim3 | +watchlist_6 | 1517 | 109.816 | 7.24 | 13.949 |
| live | F4_tree75_trim3 | +watchlist_5_no_home_cor | 1528 | 114.424 | 7.49 | 13.464 |
| live | F4_tree75_trim3 | +watchlist_5_zpen_0.15 | 1403 | 112.508 | 8.02 | 12.813 |
| live | F4_tree75_trim3 | +watchlist_5_zpen_0.15_no_derived | 1419 | 113.459 | 8.0 | 12.646 |
| live | F4_tree75_trim3 | +watchlist_6_zpen_0.15 | 1394 | 108.144 | 7.76 | 13.649 |
| live | F4_tree75_trim3 | +watchlist_6_zpen_0.30 | 1285 | 119.109 | 9.27 | 13.857 |
| early | F0_baseline | B0_bare | 925 | 46.399 | 5.02 | 15.692 |
| early | F0_baseline | +watchlist_6 | 830 | 58.883 | 7.09 | 16.781 |
| early | F0_baseline | +watchlist_5_no_home_cor | 836 | 68.132 | 8.15 | 15.457 |
| early | F0_baseline | +watchlist_5_zpen_0.15 | 779 | 61.634 | 7.91 | 11.831 |
| early | F0_baseline | +watchlist_5_zpen_0.15_no_derived | 797 | 64.497 | 8.09 | 11.831 |
| early | F0_baseline | +watchlist_6_zpen_0.15 | 773 | 55.219 | 7.14 | 13.155 |
| early | F0_baseline | +watchlist_6_zpen_0.30 | 748 | 53.211 | 7.11 | 12.537 |
| early | F1_tree75 | B0_bare | 1084 | 77.073 | 7.11 | 12.005 |
| early | F1_tree75 | +watchlist_6 | 990 | 84.994 | 8.59 | 13.38 |
| early | F1_tree75 | +watchlist_5_no_home_cor | 995 | 91.51 | 9.2 | 13.38 |
| early | F1_tree75 | +watchlist_5_zpen_0.15 | 939 | 89.004 | 9.48 | 11.546 |
| early | F1_tree75 | +watchlist_5_zpen_0.15_no_derived | 963 | 92.297 | 9.58 | 11.193 |
| early | F1_tree75 | +watchlist_6_zpen_0.15 | 935 | 82.488 | 8.82 | 11.546 |
| early | F1_tree75 | +watchlist_6_zpen_0.30 | 899 | 75.485 | 8.4 | 12.395 |
| early | F2_drop_Lfh | B0_bare | 919 | 60.429 | 6.58 | 13.142 |
| early | F2_drop_Lfh | +watchlist_6 | 820 | 65.597 | 8.0 | 14.131 |
| early | F2_drop_Lfh | +watchlist_5_no_home_cor | 830 | 74.577 | 8.99 | 12.807 |
| early | F2_drop_Lfh | +watchlist_5_zpen_0.15 | 758 | 75.099 | 9.91 | 9.632 |
| early | F2_drop_Lfh | +watchlist_5_zpen_0.15_no_derived | 780 | 75.543 | 9.69 | 10.113 |
| early | F2_drop_Lfh | +watchlist_6_zpen_0.15 | 753 | 65.899 | 8.75 | 10.956 |
| early | F2_drop_Lfh | +watchlist_6_zpen_0.30 | 711 | 58.166 | 8.18 | 11.713 |
| early | F3_tree75_drop_Lfh | B0_bare | 1067 | 78.233 | 7.33 | 11.901 |
| early | F3_tree75_drop_Lfh | +watchlist_6 | 974 | 88.436 | 9.08 | 11.541 |
| early | F3_tree75_drop_Lfh | +watchlist_5_no_home_cor | 984 | 91.831 | 9.33 | 11.541 |
| early | F3_tree75_drop_Lfh | +watchlist_5_zpen_0.15 | 915 | 83.184 | 9.09 | 12.729 |
| early | F3_tree75_drop_Lfh | +watchlist_5_zpen_0.15_no_derived | 935 | 89.796 | 9.6 | 11.562 |
| early | F3_tree75_drop_Lfh | +watchlist_6_zpen_0.15 | 908 | 78.669 | 8.66 | 11.546 |
| early | F3_tree75_drop_Lfh | +watchlist_6_zpen_0.30 | 864 | 71.215 | 8.24 | 12.642 |
| early | F4_tree75_trim3 | B0_bare | 1326 | 87.662 | 6.61 | 16.029 |
| early | F4_tree75_trim3 | +watchlist_6 | 1232 | 99.041 | 8.04 | 15.521 |
| early | F4_tree75_trim3 | +watchlist_5_no_home_cor | 1238 | 102.657 | 8.29 | 15.521 |
| early | F4_tree75_trim3 | +watchlist_5_zpen_0.15 | 1127 | 102.314 | 9.08 | 15.301 |
| early | F4_tree75_trim3 | +watchlist_5_zpen_0.15_no_derived | 1140 | 100.341 | 8.8 | 15.301 |
| early | F4_tree75_trim3 | +watchlist_6_zpen_0.15 | 1121 | 95.034 | 8.48 | 15.301 |
| early | F4_tree75_trim3 | +watchlist_6_zpen_0.30 | 1014 | 106.621 | 10.51 | 11.301 |

配对检验字段 `delta_pnl_u_vs_F0`、95% 区间、原始 p 值与 Holm 校正 p 值见 metrics.csv。
