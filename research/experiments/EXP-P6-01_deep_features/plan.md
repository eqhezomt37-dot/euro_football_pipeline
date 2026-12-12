# EXP-P6-01：深度特征增量因果评估

## 目标

按 E09–E11 检验 22 个赛前深度特征整体及五个特征组在 V2.4 干净早盘基线上的增量价值，遵守 ADR-001 的 3A 宁缺毋滥门禁。

## 口径

- 从完赛 `fixtures` 与可用的 `fixture_events` 按开赛时间生成比赛级深度特征，按 `match_id = fixture_id` 只读拼接至 V2 数据集。
- 按 `season_frozen` 或 `half_season` 因果滚动评估；训练赛果须早于验证开赛至少 150 分钟。
- 使用 `Real_Executable / orig_main / min_hk=0.76`，每场最多一单；报告 Top-3、Top-5 与固定分数门槛 `>=2.1`。
- Dev 为 2023-24 至 2025-26；2026-27 只作描述性参考，不参与门禁。

## 判定与产物

- `promote` 要求 Top-5 不败率逐季提升至少 0.5pp、最大回撤不恶化且至少 2/3 赛季改善；否则 `reject`。
- 输出指标 CSV、中文 Markdown 报告与运行元数据；窗口断点存于项目缓存目录。
- Smoke 使用 `--window-limit` 并写入 `runs/smoke/`，正式运行写入 `runs/formal/`。
