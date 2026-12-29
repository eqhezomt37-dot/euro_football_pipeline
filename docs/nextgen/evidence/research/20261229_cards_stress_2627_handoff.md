# 冻结牌头与 2026–27 只读体检（2026-12-29）

**结论：开发季账本已复核，压力季模型表现仍未知。** 600 场本季真实全场牌盘与赛果成功配对；平均盘口 4.33 → 3.94，实际场均有效牌数 4.28 → 4.08。这里比较的是市场与赛果，不能据此说模型掉单或连黑。双方都至少踢过 4 场的口径单列，不拿它替换原合同。

## 已有输出

默认目录：`artifacts/v4_cards_catchup/stress_2627_new15col_v1/`。15 列主表 `main_15col.csv` 共 24 行，分季表 `season_4yr.csv` 共 96 行，`drift_2627.csv` 共 390 行；`receipt.json` 记录签名、范围、实测时间、缺项和实水回撤。基线的 12 组均水来自逐单重放，不从盈亏反推；新牌头的 12 组缺逐单名单，均水留空。当前 24 个压力季成绩栏均未知，不是 0 单。开发季实际报价、日上限 5、港赔至少 0.76：不败率 57.52% → 57.28%，纯收益 +180.5 → +159，模拟实水 +26.46 → +12.14，纯收益回撤 17 → 19.5、实水回撤 24.26 → 25.51。

## 怎样复算

从仓库根目录执行。没有独立逐行证据时，默认只出能验签的开发季账本与压力季盘口/赛果；不写预测，不覆写既有报告。
```powershell
python -u -B -m scripts.v4_cards_stress_2627 --out artifacts/v4_cards_catchup/stress_2627_repeat
```

1. 恢复原始 `artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet`，SHA-256 必须为 `223d317e728d4551851249e07a0e1328c95b62e7b371f3ddd8c32e26ad1c4b36`。文件名相同不算。恢复 `artifacts/v4_cards_catchup/resid_dual_31w_v1/summary.json` 和该清单的全部 31 份牌盘样本外预测，用于接续原选择历史，**不重训 31 窗**。
2. 运行一个独立的开发季进程。拒收任何 2026-07-01 UTC 及以后决策或未成熟标签；只保存 1 份原配方卡模型（两个前向平滑先验、一个部署平滑先验、一个部署 XGB 残差树，若实跑共 4 次物理子拟合）。已有权重目录不会重复训练。本轮实际为 0。
```powershell
python -u -B -m scripts.v4_cards_stress_2627 --freeze-only
```
3. 用独立的时点归档建证据清单，不从赛后目标宽表复制值。清单字段：`role=read_only_stress`、`source_kind=independent_timestamped_archive`、`recipe=unchanged_dev_contract`、`calibration_fits=0`、`raw_sha256`、`model_asset_id`、`frozen_f14_sha256`，若有新牌头还需 `card_asset_sha256`（冻结牌头清单指纹）；`sha256` 映射全套三份文件。三个文件与清单同目录：
   - `quotes.parquet`：覆盖固定的 25,436 项候选，保留原始强键 `match_id/market_key/side_tag/line/is_star/price_origin`、输入 `row_no`、`eligible/exclusion_reason`。合格行有 `decision_at`、真实 `snapshot_id/quote_source_id/quote_time/bookmaker/hk_odds` 和 `actual_end_at/first_available_at/revision_available_at/maturity_source_id/settled_unit`。使用实录反侧价时需 `opp_hk_odds/opp_quote_source_id/opp_quote_time`，否则只按同一快照配对。
   - `features.parquet`：每一合格输入行 × 固定 54 列，含 `row_no/feature/source_id/available_at/value`。按行保留当时缺值，不能把“未知”填零。三列 F14/事件特征按冻结参数重新产生 float64，不靠强转。
   - `dev_maturity.parquet`：开发季 5,247 场按 `match_id` 唯一，附实际终场、首次可见、采用修订时刻和来源。两组比较沿用同一冻结策略及严格成熟时刻；赛果不进入预测。
4. 独立验清单签名后再运行（命令中的 SHA 由验收端提供，不从待验证文件临时算一个冒充独立签名）：
```powershell
python -u -B -m scripts.v4_cards_stress_2627 --strict-evidence D:\dot_bus\v4_cards_2627_stress_and_new15col_20261229\strict\manifest.json --strict-sha (Read-Host "粘贴独立验收的64位 SHA256") --out artifacts/v4_cards_catchup/stress_2627_strict_v1
```
开发季回放单进程实测约 55 秒；完整恢复后的冻结 + 24 格跨季回放粗估 3–12 分钟、1–4 GiB，未经实测，交 AGY 后台。无逐单资料则留空，不根据暴露季调参数或选模型。
