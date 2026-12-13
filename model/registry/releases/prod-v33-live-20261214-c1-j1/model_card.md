# 模型发布卡：prod-v33-live-20261214-c1-j1

## 身份与配方真源
- canonical_id：`big5.closing_proxy_live.multi.v33_clean-v3.3.0`
- 短名 config_name：`v33_live_clean`；版本：`v3.3.0`
- feature_set：`V3_3_LIVE_CLEAN`；recipe_hash：`2be1f7394fe75e13d0dc9c1595f4e59522fbc790731744def915909fd82ce2c4`
- feature_schema_id：`63ba59ae89ed60f7e2cca6124fa663e311a85e40d410288c1ad57eddb377a9bf`
- data_snapshot_id：`6569729fdcead8e78ffe8540fff0dc4b030cfdbaf0c41deaf0bf221cc33c2b8a`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`d:\euro_football_pipeline\model\artifacts\runs\prod-v33-live-20261214-c1-j1\model_package.joblib`
- 生成 UTC 时间：`2026-12-13T16:49:03+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-12-03T20:00:00+00:00`
- train_max_rel_round：`225.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 63062 行，zpen_sd=0.8681042965852351
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 63062 行，zpen_sd=0.8667013660471165

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v33_clean-v3.3.0`
- 当前 shadow：`None`
- rollback_target：`big5.closing_proxy_early.multi.v30_clean-v3.0.0`
- 阈值口径：regular=`1.8`，high_confidence=`2.0`，super_signal=`2.2`
