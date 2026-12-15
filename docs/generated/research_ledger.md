<!-- 本文件由 `code/app/sync_docs.py` 自动生成，请勿手工修改。 -->
# 研究实验总账机器视图

状态按 `research/ledger.csv` 原样呈现；`legacy_unbound` 表示旧记录未绑定数据指纹，`invalidated` 与 `inconclusive` 不代表正向验证。

| 实验 | 日期 | 证据状态 | 结论状态 | 样本数 | R@5 不败率 | R@5 单位收益 | 摘要 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `2026-11-29_audit_features` | 2026-11-29 | `legacy_unbound` | `inconclusive` | 260 |  |  | [摘要](../../research/experiments/2026-11-29_audit_features/summary.md) |
| `2026-11-29_cadence_decay` | 2026-11-29 | `legacy_unbound` | `invalidated` | 96364 |  |  | [摘要](../../research/experiments/2026-11-29_cadence_decay/summary.md) |
| `2026-11-29_challenger_pk` | 2026-11-29 | `legacy_unbound` | `invalidated` | 182186 |  |  | [摘要](../../research/experiments/2026-11-29_challenger_pk/summary.md) |
| `2026-11-29_components` | 2026-11-29 | `legacy_unbound` | `inconclusive` | 96364 |  |  | [摘要](../../research/experiments/2026-11-29_components/summary.md) |
| `2026-11-29_market_ablation_4groups` | 2026-11-29 | `legacy_unbound` | `inconclusive` | 96364 |  |  | [摘要](../../research/experiments/2026-11-29_market_ablation_4groups/summary.md) |
| `2026-11-29_season_scope` | 2026-11-29 | `legacy_unbound` | `inconclusive` | 96364 |  |  | [摘要](../../research/experiments/2026-11-29_season_scope/summary.md) |
| `ENGINE-001_lossless_speed` | 2026-11-29 | `verified_clean` | `supported` | 162000 |  |  | [摘要](../../research/experiments/ENGINE-001_lossless_speed/summary.md) |
| `EXP-P5-01_strategies` | 2026-11-29 | `verified_clean` | `inconclusive` | 566 | 62.37 | 0.0626 | [摘要](../../research/experiments/EXP-P5-01_strategies/summary.md) |
| `EXP-P5-02_early_vs_live_cadence` | 2026-11-29 | `verified_clean` | `supported` | 466 | 62.23 | 0.0699 | [摘要](../../research/experiments/EXP-P5-02_early_vs_live_cadence/summary.md) |
| `EXP-P5-03_ablations` | 2026-11-29 | `verified_clean` | `inconclusive` | 561 | 63.28 | 0.0669 | [摘要](../../research/experiments/EXP-P5-03_ablations/summary.md) |
| `EXP-P5-04_dist_challenger` | 2026-11-29 | `verified_clean` | `rejected` | 568 | 43.13 | -0.139 | [摘要](../../research/experiments/EXP-P5-04_dist_challenger/summary.md) |
| `EXP-P6-01_deep_features` | 2026-11-29 | `verified_clean` | `rejected` | 561 | 60.25 | 0.012 | [摘要](../../research/experiments/EXP-P6-01_deep_features/summary.md) |
| `EXP-P6-02_v25_monthly_pk` | 2026-11-29 | `verified_clean` | `inconclusive` | 561 | 63.1 | 0.0712 | [摘要](../../research/experiments/EXP-P6-02_v25_monthly_pk/summary.md) |
| `EXP-P6-03_water_skew_ablation` | 2026-11-29 | `formal_fast_screen` | `inconclusive` | 561 | 58.82 | 0.0321 | [摘要](../../research/experiments/EXP-P6-03_water_skew_ablation/summary.md) |
| `EXP-P6-04_v26_combo_verify` | 2026-11-30 | `verified_clean` | `rejected` | 561 | 59.54 | 0.0458 | [摘要](../../research/experiments/EXP-P6-04_v26_combo_verify/summary.md) |
| `EXP-P7-01` | 2026-11-30 | `verified_clean` | `inconclusive` | 496 |  |  | [摘要](../../research/experiments/EXP-P7-01_cross_mcat_and_tiers/report.md) |
| `EXP-P7-02` | 2026-11-30 | `fast_screen` | `rejected` | 961152 | 64.53 | 0.07792869875222817 | [摘要](../../research/experiments/EXP-P7-02_water_decouple_screen/summary.md) |
| `EXP-P7-03` | 2026-12-01 | `verified_clean` | `rejected` | 240288 | 67.763 | 0.0279 | [摘要](../../research/experiments/EXP-P7-03_prob_calibrator/summary.md) |
| `EXP-P7-04` | 2026-12-01 | `verified_clean` | `descriptive_only` | 103502 | 64.507 | 0.0972 | [摘要](../../research/experiments/EXP-P7-04_cross_line_robustness/summary.md) |
| `EXP-P7-05` | 2026-12-01 | `verified_clean` | `descriptive_only` | 230104 |  |  | [摘要](../../research/experiments/EXP-P7-05_derived_star_eval/summary.md) |
| `EXP-V30-upgrade-verify` | 2026-12-02 | `verified_clean` | `supported` | 310254 | 64.0 | 0.0954 | [摘要](../../research/experiments/EXP-V30-upgrade-verify/summary.md) |
| `EXP-V30-live-ab` | 2026-12-02 | `verified_clean` | `supported` | 310254 | 66.67 | 0.1467 | [摘要](../../research/experiments/EXP-V30-live-ab/outputs/formal/summary.md) |
| `EXP-V30-early-dewater` | 2026-12-02 | `verified_clean` | `rejected` | 242074 | 65.38 | 0.1464 | [摘要](../../research/experiments/EXP-V30-early-dewater/outputs/formal/summary.md) |
| `EXP-JC-v1` | 2026-12-03 | `verified_clean` | `supported` | 3473 | 45.3 | 0.223 | [摘要](../../research/experiments/EXP-JC-v1/outputs/summary.md) |
| `EXP-ZC-v1` | 2026-12-03 | `verified_clean` | `supported` | 833 | 42.23 | -0.132 | [摘要](../../research/experiments/EXP-ZC-v1/outputs/summary.md) |
| `EXP-ZC-v2` | 2026-12-03 | `verified_clean` | `supported` | 833 | 50.46 | -0.022 | [摘要](../../research/experiments/EXP-ZC-v2/outputs/summary.md) |
| `EXP-V31-WAVE2-BASELINE` | 2026-12-05 | `verified_clean` | `supported` | 99514 |  |  | [摘要](../../research/experiments/EXP-V31-WAVE2-BASELINE/outputs/wave2_baseline_report.md) |
| `EXP-V31-WAVE3-CARDS` | 2026-12-05 | `verified_clean` | `rejected` | 1055 |  |  | [摘要](../../research/experiments/EXP-V31-WAVE3-CARDS/outputs/wave3_cards_summary.md) |
| `EXP-V31-WAVE4-PK` | 2026-12-05 | `verified_clean` | `inconclusive` | 204024 |  |  | [摘要](../../research/experiments/EXP-V31-WAVE4-PK/outputs/wave4_pk_summary.md) |
| `EXP-V32-W1-BASELINE` | 2026-12-05 | `verified_clean` | `supported` | 206694 | 62.77 | 0.0715 | [摘要](../../research/experiments/EXP-V32-W1-BASELINE/pk/wave4_pk_summary.md) |
| `EXP-V32-RETRAIN-CADENCE` | 2026-12-05 | `verified_clean` | `rejected` | 77098 | 59.16 | 0.0136 | [摘要](../../research/experiments/EXP-V32-RETRAIN-CADENCE/early_d15/cadence_summary.md) |
| `EXP-V32-FAST-LAB` | 2026-12-05 | `fast_screen` | `supported` | 229890 | 61.67 | 0.0698 | [摘要](../../research/experiments/EXP-V32-FAST-LAB/l1_proxy_live_summary.md) |
| `EXP-V32-L2-COMBO` | 2026-12-05 | `formal_fast_screen` | `supported` | 229890 | 62.22 | 0.0635 | [摘要](../../research/experiments/EXP-V32-L2-COMBO/season_frozen_live/w2_screen_summary.md) |
| `EXP-V32-L3-PK` | 2026-12-06 | `verified_clean` | `supported` | 229890 | 63.53 | 0.0874 | [摘要](../../research/experiments/EXP-V32-L3-PK/live/l3_pk_summary.md) |
| `EXP-V32-L3-EARLY-D991` | 2026-12-06 | `verified_clean` | `rejected` | 229890 | 62.2 | 0.063 | [摘要](../../research/experiments/EXP-V32-L3-PK/early_d991/early/l3_pk_summary.md) |
| `EXP-V32-W4-STRATEGY` | 2026-12-06 | `verified_clean` | `supported` | 229890 | 64.34 | 0.097 | [摘要](../../research/experiments/EXP-V32-W4-STRATEGY/w4_strategy_summary.md) |
| `EXP-V32-W05-CALENDAR` | 2026-12-06 | `verified_clean` | `rejected` | 229890 | 62.31 | 0.0676 | [摘要](../../HANDOFF.md) |
| `EXP-V33-OVERNIGHT` | 2026-12-06 | `verified_clean` | `rejected` | 229890 | 64.86 | 0.1139 | [摘要](../../research/experiments/EXP-V33-OVERNIGHT/v33_overnight_report.md) |
| `EXP-V33-STRATEGY-LAB` | 2026-12-06 | `verified_clean` | `supported` | 911 | 65.31 | 0.1196 | [摘要](../../research/experiments/EXP-V33-STRATEGY-LAB/p0_strategy_report.md) |
| `EXP-V33-FAST-LAB` | 2026-12-06 | `fast_screen` | `descriptive_only` | 310744 |  |  | [摘要](../../research/experiments/EXP-V33-PROB-HEAD/outputs/v33_full_ablation_report.md) |
| `EXP-V33-PROB-HEAD` | 2026-12-06 | `verified_clean` | `supported` | 432 | 70.14 | 0.1189 | [摘要](../../research/experiments/EXP-V33-PROB-HEAD/outputs/v33_full_ablation_report.md) |
| `EXP-V33-C0-C1` | 2026-12-07 | `verified_clean` | `supported` | 1102 | 65.43 | 0.1206 | [摘要](../../research/experiments/EXP-V33-C0-C1/C1_2seed_final_validation.md) |
| `EXP-WW-V33-WIN-DD` | 2026-12-09 | `verified_clean` | `supported` | 5081 | 70.2 | 0.0519 | [摘要](../外庄欧让与双平赔率推算规范.md) |
| `EXP-JC-V33-M2-FULLFEAT` | 2026-12-10 | `verified_clean` | `rejected` | 1592 | 17.6 | -0.5755 | [摘要](../../research/experiments/EXP-JC-V33-BIG5/JC_V33_m2_fullfeat_report.md) |
| `EXP-ZC-V33-RJ9` | 2026-12-10 | `verified_clean` | `rejected` | 668 | 28.89 | -0.3397 | [摘要](../../research/experiments/EXP-ZC-V33/ZC_V33_rj9_report.md) |
| `EXP-JC-V33-TTG` | 2026-12-10 | `verified_clean` | `rejected` | 3710 | 15.1 | -0.2671 | [摘要](../../research/experiments/EXP-JC-V33-TTG/JC_V33_ttg_sota_report.md) |
| `EXP-V33-WATER-GATE` | 2026-12-12 | `legacy_unbound` | `descriptive_only` | 4629 |  |  | [摘要](../../research/experiments/EXP-V33-WATER-GATE/water_gate_scan_v33.md) |
| `EXP-ZC-V33-SFC14-BUDGET` | 2026-12-12 | `legacy_unbound` | `descriptive_only` | 125 |  |  | [摘要](../../research/experiments/EXP-ZC-V33/outputs/budget_sfc14/sfc14_budget_report.md) |
| `EXP-V33-CLEAN-REBASE` | 2026-12-14 | `verified_clean` | `supported` | 1143 | 63.43 | 0.0884 | [摘要](../../research/experiments/EXP-V33-CLEAN-REBASE/report.md) |
| `EXP-T2-ZPEN-DRIFT-ABLATION` | 2026-12-14 | `verified_clean` | `supported` | 1304 | 60.17 | 0.0828 | [摘要](../../research/experiments/EXP-T2-ZPEN-DRIFT-ABLATION/report.md) |
| `EXP-T2-H0F2-LINEFIX` | 2026-12-14 | `verified_clean` | `inconclusive` | 124856 |  |  | [摘要](../../research/experiments/EXP-T2-H0F2-LINEFIX/report.md) |
| `EXP-T3-ADDONS-AUDIT` | 2026-12-14 | `verified_clean` | `descriptive_only` | 7673 |  |  | [摘要](../../research/experiments/EXP-T3-ADDONS-AUDIT/report.md) |
| `EXP-T3-ENSEMBLE-WEIGHTS` | 2026-12-14 | `verified_clean` | `rejected` | 1279 |  | 0.0885 | [摘要](../../research/experiments/EXP-T3-ENSEMBLE-WEIGHTS/report.md) |
| `EXP-T3-HPARAM-FAMILIES` | 2026-12-14 | `verified_clean` | `rejected` | 1765 |  | 0.0759 | [摘要](../../research/experiments/EXP-T3-HPARAM-FAMILIES/report.md) |
| `EXP-T3-V34-FUSION` | 2026-12-14 | `verified_clean` | `supported` | 963 |  | 0.0958 | [摘要](../../research/experiments/EXP-T3-V34-FUSION/report.md) |
| `EXP-T3-SKEW-ROBUSTNESS` | 2026-12-14 | `verified_clean` | `inconclusive` | 1218 | 64.20 | 0.1171 | [摘要](../../research/experiments/EXP-T3-SKEW-ROBUSTNESS/report.md) |
| `EXP-T3-J1-CLOSING-SIGMA` | 2026-12-14 | `verified_clean` | `rejected` | 1140 | 64.21 | 0.0982 | [摘要](../../research/experiments/EXP-T3-J1-CLOSING-SIGMA/report.md) |
| `EXP-V34-NORTHSTAR-VERIFY` | 2026-12-14 | `verified_clean` | `supported` | 1183 | 63.74 | 0.093 | [摘要](../../research/experiments/EXP-V34-NORTHSTAR-VERIFY/product_reselect_and_vip_report.md) |
| `EXP-V34-J1-SIGMA-BRACKET` | 2026-12-14 | `verified_clean` | `supported` | 184241 | 64.04 | 0.0954 | [摘要](../../research/experiments/EXP-V34-J1-SIGMA-BRACKET/blend_probe_report.md) |
| `EXP-V34-V32-CANONICAL-AUDIT` | 2026-12-14 | `verified_clean` | `supported` | 184253 | 64.04 | 0.0949 | [摘要](../../research/experiments/EXP-V34-V32-CANONICAL-AUDIT/report.md) |
| `EXP-V34-CROSS-MARKET-L1` | 2026-12-15 | `verified_clean` | `inconclusive` | 1382 | 65.35 | 0.1229 | [摘要](../../research/experiments/EXP-V34-CROSS-MARKET-L1/report.md) |
| `EXP-V34-OPPORTUNITY-GATE` | 2026-12-14 | `verified_clean` | `rejected` | 1183 | 63.74 | 0.0930 | [摘要](../../research/experiments/EXP-V34-OPPORTUNITY-GATE/report.md) |
| `EXP-V34-AWAY-CORNER-FLOOR` | 2026-12-15 | `verified_clean` | `supported` | 1382 | 64.54 | 0.1108 | [摘要](../../research/experiments/EXP-V34-AWAY-CORNER-FLOOR/report.md) |
| `EXP-V34-M2-EXPLORE` | 2026-12-15 | `verified_clean` | `supported` | 1370 | 63.28 | 0.0912 | [摘要](../../research/experiments/EXP-V34-M2-EXPLORE/report_l2.md) |
| `EXP-V34-M2-L3` | 2026-12-15 | `verified_clean` | `rejected` | 1221 | 63.39 | 0.0952 | [摘要](../../research/experiments/EXP-V34-M2-EXPLORE/report_l3_w03.md) |
| `EXP-ZC-V34-55F-SWAP` | 2026-12-15 | `verified_clean` | `inconclusive` | 628 | 57.53 |  | [摘要](../../research/experiments/EXP-ZC-V34-55F-SWAP/report.md) |
| `EXP-V34-EARLY-VOLUME` | 2026-12-15 | `verified_clean` | `inconclusive` | 714 | 65.55 | 0.1282 | [摘要](../../research/experiments/EXP-V34-EARLY-VOLUME/report.md) |
| `EXP-V35-CATBOOST-AUDIT` | 2026-12-15 | `verified_clean` | `rejected` | 1300 | 63.38 |  | [摘要](../../research/experiments/EXP-V35-L2-SCREEN/catboost_bare_audit.md) |
| `EXP-V35-ZERO-RETRAIN-PROBES` | 2026-12-15 | `verified_clean` | `inconclusive` | 5001 | 64.22 |  | [摘要](../../research/experiments/EXP-V35-ZERO-RETRAIN-PROBES/report.md) |
| `EXP-V35-P1-L1C` | 2026-12-15 | `verified_clean` | `rejected` | 5001 | 64.54 | 11.08 | [摘要](../../research/experiments/EXP-V35-P1-L1C/report.md) |
| `EXP-V35-VIEW-SLIM` | 2026-12-15 | `verified_clean` | `supported` | 5001 | 64.48 | 10.96 | [摘要](../../research/experiments/EXP-V35-VIEW-SLIM/report.md) |

## 发现索引

| 发现 | 实验摘要 |
| --- | --- |
| `2026-11-29_audit_features` · [01](../../research/experiments/2026-11-29_audit_features/findings/01.md) | [摘要](../../research/experiments/2026-11-29_audit_features/summary.md) |
| `2026-11-29_challenger_pk` · [01](../../research/experiments/2026-11-29_challenger_pk/findings/01.md) | [摘要](../../research/experiments/2026-11-29_challenger_pk/summary.md) |
| `2026-11-29_components` · [01](../../research/experiments/2026-11-29_components/findings/01.md) | [摘要](../../research/experiments/2026-11-29_components/summary.md) |
| `ENGINE-001_lossless_speed` · [F001_deterministic_seed_reuse](../../research/experiments/ENGINE-001_lossless_speed/findings/F001_deterministic_seed_reuse.md) | [摘要](../../research/experiments/ENGINE-001_lossless_speed/summary.md) |
| `ENGINE-001_lossless_speed` · [F002_calibration_replay](../../research/experiments/ENGINE-001_lossless_speed/findings/F002_calibration_replay.md) | [摘要](../../research/experiments/ENGINE-001_lossless_speed/summary.md) |
| `ENGINE-001_lossless_speed` · [F003_scheduler](../../research/experiments/ENGINE-001_lossless_speed/findings/F003_scheduler.md) | [摘要](../../research/experiments/ENGINE-001_lossless_speed/summary.md) |
