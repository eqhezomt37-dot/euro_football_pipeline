<!-- 本文件由 `code/app/sync_docs.py` 自动生成，请勿手工修改。 -->
# 当前部署机器视图

## 日常部署

addons=`{'jc_big5_2x1': {'model_name': 'jc_big5_lin_avg_06_12_20', 'package_path': 'model/artifacts/addons/jc_big5_lin_avg.joblib', 'package_sha256': 'b2d413b08d2956841a13f3eeaca2c676bee9679ee76b33139e29374ce5200ce5', 'trained_at_utc': '2026-12-14T14:27:20+00:00', 'train_matches': 7673}, 'ww_win_dd': {'model_name': 'ww_win_dd_v2_ens_l2_120', 'package_path': 'model/artifacts/addons/ww_win_dd_ens.joblib', 'package_sha256': '29f8f2e732e34761f53522b9052d4e82261579c8f2e4cb6c565fe35a8c07d32e', 'trained_at_utc': '2026-12-14T14:27:20+00:00', 'train_matches': 7673}, 'zc_leadgen': {'model_name': 'zc_leadgen_5feat_temp_v1', 'package_path': 'model/artifacts/addons/zc_leadgen_base.joblib', 'package_sha256': '4a4630196783c9aefd13328ffd230f767a8f2a82f79180b4b5eff6e85825ac58', 'trained_at_utc': '2026-12-14T14:27:20+00:00', 'train_matches': 8843, 'max_sale_end': '2026-11-30 22:00:00', 'rj9_top50_threshold': 0.3929, 'sfc14_top50_threshold': 0.05548, 'rule': {'rj9_budget': 1296, 'rj9_max_slips': 4, 'sfc14_budget': 6144, 'top_frac': 0.5}}}`, baseline_run_id=`EXP-V34-NORTHSTAR-VERIFY`, card_drift_breaker_threshold=`None`, corner_ext_vip_threshold=`None`, daily_watchlist_top_n=`2`, default_track=`early`, early_drop_derived_corner=`True`, enable_corner_solo=`False`, feature_version=`v3`, kappa_profile=`poisson`, live_confirm_policy=`route_b_layered`, live_market_regular_thresholds=`{'全场客队角球*': 1.6, '半场客队角球*': 1.6}`, live_steam_veto_threshold=`None`, max_picks_per_match=`1`, min_hk=`0.76`, min_season_round=`5`, packages=`{'prod': {'canonical_id': 'big5.closing_proxy_early.multi.v34_clean-v3.4.0', 'run_id': 'prod-v34-early-20261214', 'kappa_profile': 'poisson', 'package_path': 'model/artifacts/runs/prod-v34-early-20261214/model_package.joblib', 'package_sha256': 'f1659685ba3bfd72d034f4ef1dafbb7eb0cd7a92ac3b9d762d3369ddfe62aa8f'}, 'prod_live': {'canonical_id': 'big5.closing_proxy_live.multi.v34_clean-v3.4.0', 'run_id': 'prod-v34-live-20261214-j1', 'kappa_profile': 'poisson', 'package_path': 'model/artifacts/runs/prod-v34-live-20261214-j1/model_package.joblib', 'package_sha256': 'e6a79d7687948be81cf970c72dc07cd2c4981317e77615c53231779c9022282b'}, 'rollback_target': {'canonical_id': 'big5.closing_proxy_early.multi.v30_clean-v3.0.0', 'run_id': 'prod-v30-early-20261202', 'package_path': 'model/artifacts/runs/prod-v30-early-20261202/model_package.joblib', 'package_sha256': 'c005c9f6b5f8de40dbd3f6024ed188e400d71b419c1c8a90cec176d7b2a12014'}}`, pool=`all_20`, prob_head_path=`model/artifacts/prob_heads/h0_f2_live_v33_closing_j1.joblib`, prod=`big5.closing_proxy_early.multi.v34_clean-v3.4.0`, prod_live=`big5.closing_proxy_live.multi.v34_clean-v3.4.0`, rollback_target=`big5.closing_proxy_early.multi.v30_clean-v3.0.0`, schema_version=`1.0`, shadow=`已下线`, shift_min_hk=`0.72`, thresholds=`{'reference': 1.6, 'regular': 1.82, 'high_confidence': 2.0, 'super_signal': 2.2}`, track_thresholds=`{'early': {'regular': 1.85}, 'live': {'regular': 1.82}}`, updated_at_utc=`2026-12-14T15:25:00+00:00`, vip_consensus_early_min=`1.9`, vip_policy=`early_live_consensus`, vip_stake_units=`1.5`, watchlist_only_markets=`['全场让角', '半场主让角*', '半场大小角', '全场主队角球*', '半场大小球', '半场让球']`

## 已登记模型配方

| canonical_id | recipe_id | status |
| --- | --- | --- |
| `big5.closing_proxy.multi.btri-v1.0.0` | `btri_v3` | `deployable` |
| `big5.closing_proxy.multi.dist_challenger-v1.0.0` | `dist_challenger` | `prototype` |
| `big5.closing_proxy.multi.het6v-v1.1.0` | `het6v_zpen30` | `deployable` |
| `big5.closing_proxy_early.multi.v23_clean-v2.3.0` | `v23_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v24_clean-v2.4.0` | `v24_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v25_clean-v2.5.0` | `v25_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v30_clean-v3.0.0` | `v30_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v31_clean-v3.1.0` | `v31_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v32_clean-v3.2.0` | `v32_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v33_clean-v3.3.0` | `v33_early_clean` | `trainable` |
| `big5.closing_proxy_early.multi.v34_clean-v3.4.0` | `v34_early_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v23_clean-v2.3.0` | `v23_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v24_clean-v2.4.0` | `v24_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v30_clean-v3.0.0` | `v30_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v31_clean-v3.1.0` | `v31_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v32_clean-v3.2.0` | `v32_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v33_clean-v3.3.0` | `v33_live_clean` | `trainable` |
| `big5.closing_proxy_live.multi.v34_clean-v3.4.0` | `v34_live_clean` | `trainable` |

## 已废弃老简称

- `v2_early_champ`：老冠军简称已废弃，请改用 v23_early_clean / v24_early_clean 等显式早盘规范 ID。
- `v2_live_champ`：老冠军简称已废弃，请改用 v23_live_clean / v24_live_clean 等显式临场规范 ID。
