# 模型发布卡：prod-v34-early-20261214

## 身份与配方真源
- canonical_id：`big5.closing_proxy_early.multi.v34_clean-v3.4.0`
- 短名 config_name：`v34_early_clean`；版本：`v3.4.0`
- feature_set：`V3_3_EARLY_CLEAN`；recipe_hash：`707245db31c82b80ac799cb3d2ecc10cc9b5f0d8ca4f0108ca2e5521f97d74fc`
- feature_schema_id：`2cf767c0dee201284319e5e48886eceb7a607d074403c98b8786058cebf1f02c`
- data_snapshot_id：`9f4a26c345daa38c86ec24313b59d392255c4e2ba7a021ca9ce61721e6da37ab`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`D:\euro_football_pipeline\model\artifacts\runs\prod-v34-early-20261214\model_package.joblib`
- 生成 UTC 时间：`2026-12-14T12:31:28+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-12-03T20:00:00+00:00`
- train_max_rel_round：`225.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 53964 行，zpen_sd=0.8770563132193252
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 53964 行，zpen_sd=0.876273540194041

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v33_clean-v3.3.0`
- 当前 shadow：`None`
- rollback_target：`big5.closing_proxy_early.multi.v30_clean-v3.0.0`
- 阈值口径：regular=`1.8`，high_confidence=`2.0`，super_signal=`2.2`
