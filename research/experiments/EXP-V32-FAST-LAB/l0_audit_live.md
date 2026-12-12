# V3.2 L0 特征零训练残差体检（live，耗时 23.6s）

## 1. 高共线性告警（|Spearman| >= 0.85）

| feature                 | role      |   max_corr_base | most_similar            |   missing_pct |   drift_z_2627 |
|:------------------------|:----------|----------------:|:------------------------|--------------:|---------------:|
| line_adv                | base      |           0.998 | tgt_vs_hist_gap         |          0    |          0.001 |
| tgt_vs_hist_gap         | base      |           0.998 | line_adv                |          0    |          0.001 |
| rel_age_x_edge          | candidate |           0.985 | water_edge_eff          |          0    |          0     |
| margin_mean             | base      |           0.977 | margin_sharpe           |          0    |         -0.001 |
| margin_sharpe           | base      |           0.977 | margin_mean             |          0    |          0.001 |
| tgt_margin_sharpe       | base      |           0.974 | tgt_margin_mean         |          0    |          0.002 |
| tgt_margin_mean         | base      |           0.974 | tgt_margin_sharpe       |          0    |          0     |
| rel_sample_x_edge       | candidate |           0.967 | water_edge_eff          |          0    |          0     |
| water_edge_eff          | base      |           0.966 | ev11_rate_edge          |          0    |          0     |
| ev11_rate_edge          | base      |           0.966 | water_edge_eff          |          0    |          0     |
| live_xi_mins_share_dir  | base      |           0.956 | live_xi_overlap_dir     |          0    |          0     |
| rel_line_x_edge         | candidate |           0.955 | water_edge_eff          |          0    |          0     |
| live_xi_overlap_dir     | base      |           0.955 | live_xi_mins_share_dir  |          0    |          0     |
| fifa_callups_dir        | base      |           0.951 | fifa_mins_dir           |          0    |          0     |
| fifa_mins_dir           | base      |           0.951 | fifa_callups_dir        |          0    |          0     |
| live_unexpected_out_dir | base      |           0.947 | live_unexpected_in_dir  |          0    |          0     |
| live_unexpected_in_dir  | base      |           0.947 | live_unexpected_out_dir |          0    |          0     |
| imp_1x2_d_prob          | base      |           0.944 | xm_cor_to_goal          |          0    |          0     |
| xm_cor_to_goal          | base      |           0.944 | imp_1x2_d_prob          |          0    |          0     |
| relegation_pressure_dir | base      |           0.936 | pts_gap_dir             |          0    |          0     |
| pts_gap_dir             | base      |           0.936 | relegation_pressure_dir |          0    |          0     |
| rank_diff_dir           | base      |           0.934 | pts_gap_dir             |          0    |          0     |
| ref_cards_r5            | base      |           0.932 | ref_cards_bayes         |          0    |          0     |
| ref_cards_bayes         | base      |           0.932 | ref_cards_r5            |          0    |          0     |
| live_xi_cards_dir       | base      |           0.93  | live_form_def_dir       |          0    |          0     |
| live_form_def_dir       | base      |           0.93  | live_xi_cards_dir       |          0    |          0     |
| fifa_starters_dir       | base      |           0.925 | fifa_callups_dir        |          0    |          0     |
| live_form_att_dir       | base      |           0.924 | live_form_def_dir       |          0    |          0     |
| live_xi_foul_dir        | base      |           0.923 | live_xi_cards_dir       |          0    |          0     |
| ev11_late_push_edge     | candidate |           0.916 | xg_edge_all             |          0    |          0     |
| continuity_w_dir        | base      |           0.912 | xg_edge_all             |          0    |          0     |
| xg_edge_all             | base      |           0.912 | continuity_w_dir        |          0.43 |          0     |
| games_7d_dir            | base      |           0.897 | games_14d_dir           |          0    |          0     |
| games_14d_dir           | base      |           0.897 | games_7d_dir            |          0    |          0     |
| rest_days_dir           | base      |           0.893 | live_form_def_dir       |          0    |          0     |
| ev11_h1_ratio_edge      | candidate |           0.89  | live_form_def_dir       |          0    |          0     |
| fifa_longhaul_dir       | base      |           0.862 | fifa_callups_dir        |          0    |          0     |
| euro_race_dir           | base      |           0.857 | pts_gap_dir             |          0    |          0     |
| ref_fouls_bayes         | base      |           0.854 | ref_cards_bayes         |          0    |          0     |

## 2. 候选特征对 B0 36窗残差的增量 IC（按 |resid_ic_dev| 排序）

| feature                 | role      |   missing_pct |   pair_diff_std |   drift_z_2627 |   max_corr_base | most_similar      |   resid_ic_dev |   resid_ic_2627 |   dev_3ssn_same_sign |   ic_goal |   ic_corner |   ic_card |
|:------------------------|:----------|--------------:|----------------:|---------------:|----------------:|:------------------|---------------:|----------------:|---------------------:|----------:|------------:|----------:|
| ev11_h1_ratio_edge      | candidate |          0    |         0.42268 |          0     |           0.89  | live_form_def_dir |        0.14317 |         0.14547 |                    3 |  -0.01616 |     0.24501 |   0.2205  |
| ad_event_edge           | candidate |          0    |         0.77744 |          0.007 |           0.73  | rest_days_dir     |       -0.141   |        -0.13436 |                    3 |   0.0363  |    -0.21775 |  -0.18978 |
| ev11_late_push_edge     | candidate |          0    |         1.48915 |          0     |           0.916 | xg_edge_all       |        0.12394 |         0.13723 |                    3 |  -0.02608 |     0.22328 |   0.2121  |
| state_adj_corner_shift  | candidate |          0    |         0.18752 |          0     |           0.33  | tgt_vs_hist_gap   |        0.08868 |         0.0819  |                    3 |  -0.02075 |     0.12083 |   0.1622  |
| ref_mkt_unit_v2         | candidate |          0    |         0.12606 |          0     |           0.719 | ref_mkt_unit      |       -0.08059 |        -0.09954 |                    3 |  -0.01603 |    -0.13216 |  -0.09417 |
| ha_unb_bayes            | candidate |          0    |         0.10446 |          0.029 |           0.471 | margin_sharpe     |       -0.04994 |        -0.00684 |                    3 |  -0.02067 |    -0.06499 |  -0.07836 |
| ha_win_bayes            | candidate |          0    |         0.10437 |          0.024 |           0.476 | margin_sharpe     |       -0.04899 |        -0.00617 |                    3 |  -0.01744 |    -0.06648 |  -0.07718 |
| sandwich_euro_dir       | candidate |          0    |         0.48113 |          0     |           0.428 | xg_edge_all       |        0.04432 |         0.05436 |                    3 |  -0.02068 |     0.0873  |   0.08128 |
| ad_attack_diff          | candidate |          0    |         2.24845 |          0     |           0.624 | xg_edge_all       |        0.04005 |         0.05866 |                    3 |  -0.05257 |     0.0781  |   0.11209 |
| cond_unit_prior         | candidate |          0    |         0.09203 |          0     |           0.107 | luck_overperf     |       -0.03432 |        -0.02423 |                    3 |  -0.01255 |    -0.05424 |  -0.03648 |
| state_adj_event_edge    | candidate |          0    |         0.57977 |          0.01  |           0.42  | sos_edge_all      |        0.03356 |         0.04973 |                    3 |   0.04709 |     0.06079 |  -0.02192 |
| xm_cond_resid_z         | candidate |          0    |         0.82516 |          0     |           0.221 | tgt_vs_hist_gap   |       -0.02808 |        -0.0785  |                    3 | nan       |    -0.01777 |  -0.06526 |
| xm_half_cond_resid_z    | candidate |          0    |         0.24505 |          0     |           0.121 | luck_overperf     |       -0.0274  |        -0.05534 |                    3 |   0.00765 |    -0.07372 | nan       |
| pin_vs_b365_line_diff   | candidate |          0    |         0.18454 |          0     |           0.228 | imp_1x2_h_prob    |        0.02633 |         0.04004 |                    3 |  -0.00361 |     0.04134 |   0.05697 |
| rel_line_x_edge         | candidate |          0    |         0.13881 |          0     |           0.955 | water_edge_eff    |        0.02494 |         0.01986 |                    2 |   0.04594 |     0.01831 |   0.01303 |
| rel_age_x_edge          | candidate |          0    |         0.62435 |          0     |           0.985 | water_edge_eff    |        0.02458 |         0.01806 |                    2 |   0.03502 |     0.02851 |   0.01368 |
| rel_sample_x_edge       | candidate |          0    |         0.52509 |          0     |           0.967 | water_edge_eff    |        0.02415 |         0.01992 |                    2 |   0.03896 |     0.0201  |   0.01686 |
| hk_move_24h             | candidate |          0    |         0.07272 |         -0.004 |           0.035 | mkt_water_skew    |        0.01549 |         0.01132 |                    3 |   0.01756 |     0.00619 |   0.02717 |
| hk_move_6h              | candidate |          0    |         0.06396 |          0     |           0.096 | mkt_water_skew    |       -0.01536 |        -0.02919 |                    3 |  -0.0265  |    -0.01142 |  -0.00136 |
| line_move_6h            | candidate |          0    |         0.05092 |          0.003 |           0.076 | mkt_water_skew    |        0.01166 |         0.01107 |                    3 |   0.01358 |     0.00751 |   0.01654 |
| ev11_rate_edge_v2       | candidate |          0    |         0.69103 |          0     |           0.723 | sos_edge_all      |       -0.0106  |        -0.00171 |                    2 |  -0.01143 |     0.0505  |  -0.12196 |
| xga_edge_all            | candidate |          0.18 |         0.9968  |          0     |           0.567 | xg_edge_all       |       -0.0102  |        -0.00567 |                    2 |  -0.03432 |   nan       | nan       |
| xg_xga_matchup          | candidate |          0.24 |         0.99558 |          0     |           0.579 | xg_edge_all       |       -0.00946 |        -0.00723 |                    2 |  -0.03467 |   nan       | nan       |
| elo_win_prob_gap        | candidate |          0    |         0.19252 |         -0.063 |           0.383 | imp_1x2_gap       |       -0.00919 |        -0.01386 |                    3 |   0.00255 |    -0.03416 |   0.01079 |
| elo_diff_dir            | candidate |          0    |        77.7655  |         -0.067 |           0.383 | imp_1x2_gap       |       -0.00919 |        -0.01386 |                    3 |   0.00255 |    -0.03416 |   0.01079 |
| card_clash_edge_v2      | candidate |          0    |         0.48267 |          0     |           0.613 | card_clash_edge   |        0.00485 |        -0.02009 |                    2 | nan       |   nan       |   0.02537 |
| pts_gap_dir_v2          | candidate |          0    |        14.0092  |          0     |           0.75  | pts_gap_dir       |       -0.00403 |         0.01842 |                    2 |  -0.05418 |     0.0064  |   0.0641  |
| move_line_dir           | candidate |          0    |         0.00209 |          0.003 |           0.013 | margin_sharpe     |        0.00365 |       nan       |                    1 |   0.00337 |     0.00517 | nan       |
| sos_edge_loo            | candidate |          0    |         0.69238 |          0     |           0.762 | sos_edge_all      |       -0.00268 |        -0.00583 |                    2 |  -0.0072  |     0.05558 |  -0.10504 |
| ad_defense_allow_edge   | candidate |          0    |         0.17732 |          0     |           0.267 | ev11_rate_edge    |       -0.00196 |        -0.00204 |                    2 |   0.00398 |    -0.03922 |   0.05554 |
| line_move_24h           | candidate |          0    |         0.06449 |          0.023 |           0.045 | xm_hcap_cor_dir   |       -0.00195 |         0.00893 |                    2 |  -0.00697 |     0.00998 |  -0.00338 |
| move_eff_line_dir       | candidate |          0    |         0.00152 |          0.003 |           0.018 | is_max100         |        0.00177 |       nan       |                    1 |   0.00238 |     0.00272 | nan       |
| pin_vs_b365_prob_diff   | candidate |          0    |         0.02372 |          0     |           0.107 | imp_1x2_d_prob    |       -0.00166 |         0.02211 |                    2 |   0.00175 |    -0.02406 |   0.01854 |
| luck_overperf_goal      | candidate |          0.18 |         0.36318 |          0     |           0.312 | luck_overperf     |        0.00092 |        -0.01561 |                    2 |   0.00424 |   nan       | nan       |
| move_prob_dir           | candidate |          0    |         0.00099 |         -0     |           0.018 | is_max100         |       -0.00027 |       nan       |                    1 |  -0.00028 |    -0.00021 | nan       |
| is_int_line             | candidate |          0    |         0       |          0.007 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_ww_home_gap          | candidate |          0    |         0       |          0.056 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_move_t20            | candidate |          0    |         0       |          0     |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| elo_mean                | candidate |          0    |         0       |          0.392 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_elo                 | candidate |          0    |         0       |          0     |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_jc_1900             | candidate |          0    |         0       |          0.078 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| quote_age_hours         | candidate |          0    |         0       |          0.027 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_goal_line            | candidate |          0    |         0       |          0.054 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_away_prob        | candidate |          0    |         0       |          0.109 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_draw_prob        | candidate |          0    |         0       |          0.022 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| jc_had_home_prob        | candidate |          0    |         0       |          0.033 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| has_odds_traj           | candidate |          0    |         0       |          0.04  |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| is_quarter_line         | candidate |          0    |         0       |         -0.029 |           0     |                   |        0       |         0       |                    3 |   0       |     0       |   0       |
| live_xi_value_ratio_dir | candidate |          0    |         0.05102 |          0     |           0.023 | is_max100         |      nan       |        -0.00364 |                    0 | nan       |   nan       | nan       |
| live_xi_goal_impact     | candidate |          0    |         0.16863 |          0     |           0.048 | rank_diff_dir     |      nan       |         0.00375 |                    0 | nan       |   nan       | nan       |
| live_xi_corner_impact   | candidate |          0    |         0.38443 |          0     |           0.028 | rank_diff_dir     |      nan       |        -0.00179 |                    0 | nan       |   nan       | nan       |
| live_xi_card_impact     | candidate |          0    |         0.03156 |          0     |           0.034 | is_max100         |      nan       |         0.02415 |                    0 | nan       |   nan       | nan       |

## 3. 现役特征跨季漂移 Top 12（Dev vs 2026-27）

| feature                 |   missing_pct |   drift_z_2627 |   max_corr_base | most_similar            |   resid_ic_dev |
|:------------------------|--------------:|---------------:|----------------:|:------------------------|---------------:|
| is_max100               |             0 |          0.136 |           0.167 | margin_sharpe           |       -0.00819 |
| r3_unit_min             |             0 |         -0.002 |           0.766 | margin_r3               |       -0.02876 |
| tgt_margin_sharpe       |             0 |          0.002 |           0.974 | tgt_margin_mean         |        0.0157  |
| margin_mean             |             0 |         -0.001 |           0.977 | margin_sharpe           |       -0.01804 |
| margin_sharpe           |             0 |          0.001 |           0.977 | margin_mean             |       -0.01933 |
| tgt_unit_mean           |             0 |          0.001 |           0.848 | tgt_margin_sharpe       |       -0.01979 |
| tgt_vs_hist_gap         |             0 |          0.001 |           0.998 | line_adv                |        0.04249 |
| line_adv                |             0 |          0.001 |           0.998 | tgt_vs_hist_gap         |        0.04191 |
| fifa_mins_dir           |             0 |          0     |           0.951 | fifa_callups_dir        |        0.03912 |
| rank_diff_dir           |             0 |          0     |           0.934 | pts_gap_dir             |        0.04755 |
| pts_gap_dir             |             0 |          0     |           0.936 | relegation_pressure_dir |       -0.04717 |
| relegation_pressure_dir |             0 |          0     |           0.936 | pts_gap_dir             |       -0.04417 |
