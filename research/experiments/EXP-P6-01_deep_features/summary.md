# 实验总结

- **实验 ID / 日期**：EXP-P6-01_deep_features / 2026-11-29
- **结论状态**：rejected
- **证据状态**：正式 `season_frozen` Dev 三季评估（数据指纹 `1916d27e4af4adab`，150 分钟赛果可用缓冲）；`2026-27` 仅作只读参考，不参与门禁。
- **问题与方法**：修复 `deep_features.py` 的 F09 冷启动未来泄漏后，按 E09–E11 对 5 组深度特征（`shared_context`、`attack_defense_elo`、`score_state_rates`、`corner_card_special`、`player_uncertainty`）及 `all_deep` 进行因果增量评估。执行口径为 `Real_Executable / orig_main / min_hk=0.76`，同场最多 1 单；评估 Top-3、Top-5 与 `threshold_2.1`。
- **结果**：3A 门禁结论为 `reject`。6 个候选的 Top-5 汇总不败率均低于基线 `60.61%`，没有候选满足逐季至少提升 `0.5pp`、回撤不恶化的晋级条件。
  - 基线 Top-5：`60.61% / +11.743u / 回撤 21.65u`。
  - `shared_context`：`60.43% / +9.218u / 回撤 19.75u`。
  - `attack_defense_elo`：`60.43% / +9.118u / 回撤 23.55u`。
  - `score_state_rates`：`60.43% / +9.218u / 回撤 19.75u`。
  - `corner_card_special`：`60.43% / +9.118u / 回撤 23.55u`。
  - `player_uncertainty`：`60.43% / +9.218u / 回撤 19.75u`。
  - `all_deep`：`60.25% / +6.743u / 回撤 19.75u`。
- **限制**：评估为 `season_frozen` 三个 Dev 季，不替代其他节奏的复核；`2026-27` 参考结果不得用于调参或推广。深度特征不合入主线。
- **运行与产物**：`research/experiments/EXP-P6-01_deep_features/runs/formal/season_frozen/deep_eval_metrics.csv`、`deep_eval_report.md`、`run_meta.json`。
