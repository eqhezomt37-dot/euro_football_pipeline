# 模型发布卡：prod-v33-live-20261207-c1

## 身份与配方真源
- canonical_id：`big5.closing_proxy_live.multi.v33_clean-v3.3.0`
- 短名 config_name：`v33_live_clean`；版本：`v3.3.0`
- feature_set：`V3_2_LIVE_CLEAN`；recipe_hash：`a88b4dab5a8f69aff9fedde9512c3a61ed7f2db6863a023646427aff57f86804`
- feature_schema_id：`63ba59ae89ed60f7e2cca6124fa663e311a85e40d410288c1ad57eddb377a9bf`
- data_snapshot_id：`f00529b69b59bf89c2be2e7188f35766228613274cd9f1701899907a8b7c3a1d`
- environment_lock_sha：`bb99b98c085407b10f3a594292932f2439dfd1b2c492eed5699c5d1ccedc57df`
- 模型包路径：`D:\euro_football_pipeline\model\artifacts\runs\prod-v33-live-20261207-c1\model_package.joblib`
- 生成 UTC 时间：`2026-12-07T15:25:48+00:00`

## 训练数据范围
- train_max_kickoff_utc：`2026-12-03T20:00:00+00:00`
- train_max_rel_round：`225.0`
- 标尺 1：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 62272 行，zpen_sd=0.880154090455365
- 标尺 2：basis=raw_dual_oos，校准轮次 34 轮（177.0, 178.0, 179.0…），样本 62272 行，zpen_sd=0.8796445542816781

## 验证口径与适用边界
- 验证口径：`Real_Executable / orig_main` 真实可执行主盘；最小港水 `0.76`、同场最多 1 单、S10 `availability_buffer_min = 150`。
- 适用轨道：早盘 `early`、临盘 `live`；本卡标识训练产物，不代表两条轨道均已部署。
- 本卡与历史回测不能替代未来未见轮次的前瞻验证。

## 部署与回滚配置
- 当前 prod：`big5.closing_proxy_early.multi.v32_clean-v3.2.0`
- 当前 shadow：`None`
- rollback_target：`big5.closing_proxy_early.multi.v30_clean-v3.0.0`
- 阈值口径：regular=`1.8`，high_confidence=`2.0`，super_signal=`2.2`
