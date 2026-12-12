# 模型发布卡：prod-v30-early-20261202

## 身份与配方真源
- canonical_id：`big5.closing_proxy_early.multi.v30_clean-v3.0.0`
- 短名 config_name：`v30_early_clean`；版本：`v3.0.0`
- feature_set：`V3_0_EARLY_CLEAN`；recipe_hash：`25a2a61dd4124148eb37ca731820bb9d9d261d123a35ea82503c8d923d7269bb`
- feature_schema_id：`dc5ff2efd3b37f296c6af45c3a6a316f4a761fc5eeafbb3ef35fad3744c380fa`
- data_snapshot_id：`a0bf561db1a86aef65a8aac0b4d130d76fa17e04cea4025d69989944937a22b6`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`D:\euro_football_pipeline\model\artifacts\runs\prod-v30-early-20261202\model_package.joblib`
- 生成 UTC 时间：`2026-12-02T05:11:07+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-11-29T20:00:00+00:00`
- train_max_rel_round：`225.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 62482 行，zpen_sd=0.8916436129686864
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 62482 行，zpen_sd=0.8907043385391507

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v25_clean-v2.5.0`
- 当前 shadow：`big5.closing_proxy_early.multi.v24_clean-v2.4.0`
- rollback_target：`big5.closing_proxy_early.multi.v24_clean-v2.4.0`
- 阈值口径：regular=`1.7`，high_confidence=`2.2`，super_signal=`2.5`
