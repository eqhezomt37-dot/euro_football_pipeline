# 模型发布卡：shadow-v23-early-20261129

## 身份与配方真源
- canonical_id：`big5.closing_proxy_early.multi.v23_clean-v2.3.0`
- 短名 config_name：`v23_early_clean`；版本：`v2.3_clean`
- feature_set：`V2_1_EARLY_CLEAN`；recipe_hash：`dfd60c8d045e37f80b12d440ace7daec3f0afb42eb5a14c0401f6e91167f0220`
- feature_schema_id：`0a36c754a4312084b40166ac051dc91507307da7c24f5b27d1b1a5f60ebd471b`
- data_snapshot_id：`d144c02d0d69ba81dfbf5be751728d0cb9ab06a7af7b3d51b78c415c9ae8cf41`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`model\artifacts\runs\shadow-v23-early-20261129\model_package.joblib`
- 生成 UTC 时间：`2026-11-29T10:33:05+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-11-23T20:00:00+00:00`
- train_max_rel_round：`224.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（176.0, 177.0, 178.0…），样本 65210 行，zpen_sd=0.9002279121546003
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（176.0, 177.0, 178.0…），样本 65210 行，zpen_sd=0.9051131573259477

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v24_clean-v2.4.0`
- 当前 shadow：`big5.closing_proxy_early.multi.v23_clean-v2.3.0`
- rollback_target：`big5.closing_proxy_early.multi.v23_clean-v2.3.0`
- 阈值口径：regular=`2.1`，high_confidence=`2.2`，super_signal=`2.5`
