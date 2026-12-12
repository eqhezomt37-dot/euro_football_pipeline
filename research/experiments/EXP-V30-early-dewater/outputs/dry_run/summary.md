# P0-A V3.0 早盘“挤水份”单窗试跑

## 方案与对比口径

- `v30_early_base` 使用 `V3_0_EARLY_CLEAN` 45 个现役特征；`v30_no_water_skew` 仅移除 `mkt_water_skew`；`v30_open_water_skew` 仅将该列替换为 opening 水位倾斜度。三者均调用标准 `fit_v2_spec_bundle`，训练数据保持原终盘代理口径。
- 已完成 `2026-27_2026-08` 单窗，训练集 276,340 行、验证集 4,034 行；本轮没有启动 35 窗全量运行。
- 输出含 closing 与 opening 两种验证得分；opening 视角按实际可用 opening 盘口重算盘口衍生项并重结算。历史队列特征 `tgt_unit_mean` 等未重算，变线场次沿用原值。

## 单窗资源与数据覆盖

- Opening 预计算耗时：15.9 秒；7,662 场、144,776 条轻量化盘口查找记录。
- 三个变体拟合耗时：`v30_early_base` 170.3 秒，`v30_no_water_skew` 164.1 秒，`v30_open_water_skew` 164.9 秒；拟合合计 499.3 秒，最高采样 RSS 10.14 GiB。
- 真实亚洲盘 opening 覆盖 738/1,748 行（42.22%）；衍生盘口 opening 行 820/1,908。具备可比较盘口线的行中，Opening 与 closing 同线 1,128/1,722 行，即 65.51%。另按全验证特征行计算，存在 opening 线的覆盖率为 42.69%。

## 归档 OOF E0 对照

- 按 `match_id + pair_id + side_tag` 对齐，归档命中 4,034/4,034 行；逐位相同 4,034 行，最大绝对误差 0，平均绝对误差 0。
- 核对明细见 `archive_oof_e0_check.parquet`。评分存在差异时需结合窗口训练切分及归档对应模型配置审阅；该文件保留逐行差值供主代理检查。

## 产物

- 已生成 `water_threshold_scan.csv`、`season_breakdown.csv`、`water_buckets.csv`、`market_season_matrix.csv`、`topk_fair_comparison.csv`，以及 opening 覆盖和窗口运行时间记录。
- 当前报告只覆盖一个 `2026-27` 月窗，不能据此得出跨季稳定性结论；正式全量运行等待主代理审阅放行。
