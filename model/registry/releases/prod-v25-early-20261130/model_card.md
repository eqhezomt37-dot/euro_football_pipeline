# 模型发布卡：prod-v25-early-20261130

## 身份与配方真源
- canonical_id：`big5.closing_proxy_early.multi.v25_clean-v2.5.0`
- 短名 config_name：`v25_early_clean`；版本：`v2.5_clean`
- feature_set：`V2_5_EARLY_CLEAN`；recipe_hash：`dbc74e9fc5f87cc4c7c74e77d82d1e9819bf7a65dd181900042a3b3f170e9aa5`
- feature_schema_id：`0843f25f2b2ab59197d415c9b2ac98bf8931f70b46cd45b51f347c18a3dcf8ad`
- data_snapshot_id：`d144c02d0d69ba81dfbf5be751728d0cb9ab06a7af7b3d51b78c415c9ae8cf41`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`D:\euro_football_pipeline\model\artifacts\runs\prod-v25-early-20261130\model_package.joblib`
- 生成 UTC 时间：`2026-11-30T13:01:58+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-11-23T20:00:00+00:00`
- train_max_rel_round：`224.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（176.0, 177.0, 178.0…），样本 65210 行，zpen_sd=0.8982132803729916
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（176.0, 177.0, 178.0…），样本 65210 行，zpen_sd=0.8985308677202496

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v25_clean-v2.5.0`
- 当前 shadow：`big5.closing_proxy_early.multi.v24_clean-v2.4.0`
- rollback_target：`big5.closing_proxy_early.multi.v24_clean-v2.4.0`
- 阈值口径：regular=`2.1`，high_confidence=`2.2`，super_signal=`2.5`
