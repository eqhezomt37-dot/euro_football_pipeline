# V3.2 L0 特征零训练残差体检（early，耗时 19.1s）

## 1. 高共线性告警（|Spearman| >= 0.85）

| feature                 | role      |   max_corr_base | most_similar            |   missing_pct |   drift_z_2627 |
|:------------------------|:----------|----------------:|:------------------------|--------------:|---------------:|
| tgt_vs_hist_gap         | base      |           0.996 | line_adv                |          0    |          0.002 |
| line_adv                | base      |           0.996 | tgt_vs_hist_gap         |          0    |          0.001 |
| rel_age_x_edge          | candidate |           0.985 | water_edge_eff          |          0    |          0     |
| margin_sharpe           | base      |           0.977 | margin_mean             |          0    |          0.001 |
| margin_mean             | base      |           0.977 | margin_sharpe           |          0    |         -0.001 |
| tgt_margin_sharpe       | base      |           0.974 | tgt_margin_mean         |          0    |          0.004 |
| tgt_margin_mean         | base      |           0.974 | tgt_margin_sharpe       |          0    |          0.001 |
| rel_sample_x_edge       | candidate |           0.967 | water_edge_eff          |          0    |          0     |
| water_edge_eff          | base      |           0.966 | ev11_rate_edge          |          0    |          0     |
| ev11_rate_edge          | base      |           0.966 | water_edge_eff          |          0    |          0     |
| rel_line_x_edge         | candidate |           0.955 | water_edge_eff          |          0    |          0     |
| fifa_callups_dir        | base      |           0.951 | fifa_mins_dir           |          0    |          0     |
| fifa_mins_dir           | base      |           0.951 | fifa_callups_dir        |          0    |          0     |
| imp_1x2_d_prob          | base      |           0.944 | xm_cor_to_goal          |          0    |          0     |
| xm_cor_to_goal          | base      |           0.944 | imp_1x2_d_prob          |          0    |          0     |
| relegation_pressure_dir | base      |           0.936 | pts_gap_dir             |          0    |          0     |
| pts_gap_dir             | base      |           0.936 | relegation_pressure_dir |          0    |          0     |
| rank_diff_dir           | base      |           0.933 | pts_gap_dir             |          0    |          0     |
| ref_cards_r5            | base      |           0.932 | ref_cards_bayes         |          0    |          0     |
| ref_cards_bayes         | base      |           0.932 | ref_cards_r5            |          0    |          0     |
| fifa_starters_dir       | base      |           0.925 | fifa_callups_dir        |          0    |          0     |
| ev11_late_push_edge     | candidate |           0.916 | xg_edge_all             |          0    |          0     |
| continuity_w_dir        | base      |           0.912 | xg_edge_all             |          0    |          0     |
| xg_edge_all             | base      |           0.912 | continuity_w_dir        |          0.43 |          0     |
| games_7d_dir            | base      |           0.897 | games_14d_dir           |          0    |          0     |
| games_14d_dir           | base      |           0.897 | games_7d_dir            |          0    |          0     |
| rest_days_dir           | base      |           0.887 | xg_edge_all             |          0    |          0     |
| fifa_longhaul_dir       | base      |           0.862 | fifa_callups_dir        |          0    |          0     |
| ev11_h1_ratio_edge      | candidate |           0.855 | xg_edge_all             |          0    |          0     |
| ref_fouls_bayes         | base      |           0.854 | ref_cards_bayes         |          0    |          0     |
| euro_race_dir           | base      |           0.851 | pts_gap_dir             |          0    |          0     |

## 2. 候选特征对 B0 36窗残差的增量 IC（按 |resid_ic_dev| 排序）

| feature                | role      |   missing_pct |   pair_diff_std |   drift_z_2627 |   max_corr_base | most_similar    |   resid_ic_dev |   resid_ic_2627 |   dev_3ssn_same_sign |   ic_goal |   ic_corner |   ic_card |
|:-----------------------|:----------|--------------:|----------------:|---------------:|----------------:|:----------------|---------------:|----------------:|---------------------:|----------:|------------:|----------:|
| ad_event_edge          | candidate |          0    |         0.77743 |          0.007 |           0.73  | rest_days_dir   |       -0.14003 |        -0.14427 |                    3 |   0.04392 |    -0.22314 |  -0.1886  |
| ev11_h1_ratio_edge     | candidate |          0    |         0.42268 |          0     |           0.855 | xg_edge_all     |        0.13766 |         0.15029 |                    3 |  -0.02651 |     0.24486 |   0.21551 |
| ev11_late_push_edge    | candidate |          0    |         1.48915 |          0     |           0.916 | xg_edge_all     |        0.11919 |         0.13979 |                    3 |  -0.03677 |     0.22497 |   0.20886 |
| state_adj_corner_shift | candidate |          0    |         0.18751 |          0     |           0.331 | tgt_vs_hist_gap |        0.09134 |         0.08822 |                    3 |  -0.02495 |     0.13082 |   0.15953 |
| ref_mkt_unit_v2        | candidate |          0    |         0.12605 |          0     |           0.719 | ref_mkt_unit    |       -0.08072 |        -0.1027  |                    3 |  -0.01817 |    -0.13259 |  -0.09213 |
| hk_move_24h            | candidate |          0    |         0.06425 |         -0.004 |           0.248 | mkt_water_skew  |        0.05074 |         0.07256 |                    3 |   0.07106 |     0.02999 |   0.05218 |
| ha_unb_bayes           | candidate |          0    |         0.10446 |          0.029 |           0.471 | margin_sharpe   |       -0.04976 |        -0.00445 |                    3 |  -0.01916 |    -0.06527 |  -0.07994 |
| ha_win_bayes           | candidate |          0    |         0.10437 |          0.024 |           0.476 | margin_sharpe   |       -0.04883 |        -0.00398 |                    3 |  -0.01619 |    -0.06656 |  -0.07884 |
| hk_move_6h             | candidate |          0    |         0.05688 |         -0.001 |           0.207 | mkt_water_skew  |        0.04215 |         0.0632  |                    3 |   0.05918 |     0.01988 |   0.05037 |
| sandwich_euro_dir      | candidate |          0    |         0.48113 |          0     |           0.428 | xg_edge_all     |        0.03917 |         0.05217 |                    3 |  -0.02796 |     0.08188 |   0.08083 |
| ad_attack_diff         | candidate |          0    |         2.24845 |          0     |           0.624 | xg_edge_all     |        0.03828 |         0.06085 |                    3 |  -0.05902 |     0.07965 |   0.11209 |
| state_adj_event_edge   | candidate |          0    |         0.57978 |          0.01  |           0.421 | sos_edge_all    |        0.03428 |         0.0495  |                    3 |   0.04494 |     0.06427 |  -0.0213  |
| cond_unit_prior        | candidate |          0    |         0.09203 |          0     |           0.107 | luck_overperf   |       -0.03276 |        -0.02335 |                    3 |  -0.01431 |    -0.05019 |  -0.03435 |
| xm_half_cond_resid_z   | candidate |          0    |         0.24506 |          0     |           0.121 | luck_overperf   |       -0.03061 |        -0.06475 |                    3 |   0.00259 |    -0.07729 | nan       |
| rel_line_x_edge        | candidate |          0    |         0.13881 |          0     |           0.955 | water_edge_eff  |        0.02892 |         0.02585 |                    2 |   0.04894 |     0.0252  |   0.01355 |
| rel_age_x_edge         | candidate |          0    |         0.62436 |          0     |           0.985 | water_edge_eff  |        0.02858 |         0.02479 |                    2 |   0.03764 |     0.03611 |   0.01413 |
| xm_cond_resid_z        | candidate |          0    |         0.82528 |          0     |           0.221 | line_adv        |       -0.02825 |        -0.08133 |                    3 | nan       |    -0.01757 |  -0.06558 |
| rel_sample_x_edge      | candidate |          0    |         0.52509 |          0     |           0.967 | water_edge_eff  |        0.02753 |         0.02646 |                    2 |   0.04137 |     0.02637 |   0.01705 |
| pin_vs_b365_line_diff  | candidate |          0    |         0.18454 |          0     |           0.228 | imp_1x2_h_prob  |        0.02682 |         0.04359 |                    3 |  -0.00615 |     0.04661 |   0.05754 |
| line_move_24h          | candidate |          0    |         0.05267 |          0.034 |           0.146 | mkt_water_skew  |       -0.02433 |        -0.03026 |                    3 |  -0.03964 |    -0.00192 |  -0.01262 |
| line_move_6h           | candidate |          0    |         0.04004 |          0.029 |           0.129 | mkt_water_skew  |       -0.02049 |        -0.0303  |                    3 |  -0.03283 |     0.00031 |  -0.01384 |
| xga_edge_all           | candidate |          0.18 |         0.9968  |          0     |           0.567 | xg_edge_all     |       -0.01716 |        -0.01264 |                    3 |  -0.04544 |   nan       | nan       |
| xg_xga_matchup         | candidate |          0.24 |         0.99558 |          0     |           0.579 | xg_edge_all     |       -0.01657 |        -0.01478 |                    2 |  -0.04595 |   nan       | nan       |
| elo_diff_dir           | candidate |          0    |        77.7655  |         -0.067 |           0.383 | imp_1x2_gap     |       -0.01456 |        -0.02607 |                    3 |   5e-05   |    -0.04652 |   0.01147 |
| elo_win_prob_gap       | candidate |          0    |         0.19252 |         -0.063 |           0.383 | imp_1x2_gap     |       -0.01456 |        -0.02607 |                    3 |   5e-05   |    -0.04652 |   0.01147 |
| ev11_rate_edge_v2      | candidate |          0    |         0.69104 |          0     |           0.73  | sos_edge_all    |       -0.00839 |         0.00626 |                    1 |  -0.01574 |     0.05885 |  -0.12076 |
| pts_gap_dir_v2         | candidate |          0    |        14.0092  |          0     |           0.75  | pts_gap_dir     |       -0.00704 |         0.01708 |                    2 |  -0.05806 |     0.0022  |   0.06497 |
| card_clash_edge_v2     | candidate |          0    |         0.48272 |          0     |           0.613 | card_clash_edge |        0.00607 |        -0.01618 |                    2 | nan       |   nan       |   0.02821 |
| luck_overperf_goal     | candidate |          0.18 |         0.36326 |          0     |           0.312 | luck_overperf   |        0.00205 |        -0.01443 |                    2 |   0.00653 |   nan       | nan       |
| pin_vs_b365_prob_diff  | candidate |          0    |         0.02372 |          0     |           0.107 | imp_1x2_d_prob  |       -0.00158 |         0.02147 |                    2 |   0.0006  |    -0.02225 |   0.01839 |
| ad_defense_allow_edge  | candidate |          0    |         0.17732 |          0     |           0.267 | ev11_rate_edge  |       -0.00109 |        -0.00179 |                    2 |   0.00793 |    -0.0404  |   0.0536  |
| sos_edge_loo           | candidate |          0    |         0.69239 |          0     |           0.768 | sos_edge_all    |       -0.00058 |         0.00225 |                    1 |  -0.01247 |     0.06424 |  -0.10363 |
| jc_ww_home_gap         | candidate |          0    |         0       |          0.111 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| is_int_line            | candidate |          0    |         0       |          0.007 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| elo_mean               | candidate |          0    |         0       |          0.392 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_elo                | candidate |          0    |         0       |          0     |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_jc_1900            | candidate |          0    |         0       |          0.078 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| quote_age_hours        | candidate |          0    |         0       |          0.088 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_goal_line           | candidate |          0    |         0       |          0.054 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_away_prob       | candidate |          0    |         0       |          0.109 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_draw_prob       | candidate |          0    |         0       |          0.021 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_home_prob       | candidate |          0    |         0       |          0.034 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_odds_traj          | candidate |          0    |         0       |          0.039 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |
| is_quarter_line        | candidate |          0    |         0       |         -0.029 |           0     |                 |        0       |         0       |                    3 |   0       |     0       |   0       |

## 3. 现役特征跨季漂移 Top 12（Dev vs 2026-27）

| feature           |   missing_pct |   drift_z_2627 |   max_corr_base | most_similar      |   resid_ic_dev |
|:------------------|--------------:|---------------:|----------------:|:------------------|---------------:|
| is_max100         |             0 |          0.136 |           0.167 | margin_sharpe     |       -0.00828 |
| tgt_margin_sharpe |             0 |          0.004 |           0.974 | tgt_margin_mean   |        0.01554 |
| r3_unit_min       |             0 |         -0.002 |           0.766 | margin_r3         |       -0.02882 |
| tgt_vs_hist_gap   |             0 |          0.002 |           0.996 | line_adv          |        0.04506 |
| tgt_unit_mean     |             0 |          0.002 |           0.848 | tgt_margin_sharpe |       -0.01876 |
| tgt_margin_mean   |             0 |          0.001 |           0.974 | tgt_margin_sharpe |        0.02338 |
| margin_sharpe     |             0 |          0.001 |           0.977 | margin_mean       |       -0.02128 |
| line_adv          |             0 |          0.001 |           0.996 | tgt_vs_hist_gap   |        0.04442 |
| margin_mean       |             0 |         -0.001 |           0.977 | margin_sharpe     |       -0.01972 |
| ev11_r5_edge      |             0 |          0     |           0.786 | ev11_rate_edge    |        0.02099 |
| imp_1x2_gap       |             0 |          0     |           0.765 | imp_1x2_h_prob    |        0.01289 |
| water_edge_eff    |             0 |          0     |           0.966 | ev11_rate_edge    |        0.02641 |
