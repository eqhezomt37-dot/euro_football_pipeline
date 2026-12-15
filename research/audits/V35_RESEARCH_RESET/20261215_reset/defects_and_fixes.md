# V3.5 Research Reset：P0 评估器缺陷实锤与修复台账（BUG-01 ~ BUG-13）

- **执行分支**：`audit/v35-research-reset-20261215`（基于 `refactor/v35-architecture @ e722333`，未改动 `main` 或现役部署指针）
- **核验日期**：2026-12-15

| ID | 问题描述 | 本地源码核验 | 修复状态 | 修改路径与回归单测 |
| :--- | :--- | :--- | :--- | :--- |
| `BUG-01` | Early 生产资格漏传 `early_drop_derived_corner`（788 vs 714 单） | **实锤**：`SelectorPolicy` 与 `auto_adapt._select_with_candidate` 均未透传早盘停推算角开关，导致 `EXP-V35-VIEW-SLIM` 与 `EXP-V35-P1-L1C` 在错误早盘宇宙（788 单）上评估 | **已修复** | `model/core/selector.py`（新增 `is_derived_corner_mask` 与 `drop_derived_corner`）+ `model/policy/auto_adapt.py`（新增 `default_early_verify_grid`）；`test_t01_early_drop_derived_corner_before_match_competition` |
| `BUG-02` | `auto_adapt` 缺失 `unit` 静默填 `0.0` 算走盘/不败 | **实锤**：原第 87 行 `.fillna(0.0)` 会将缺失/未结算单计入不败率 | **已修复** | `model/policy/auto_adapt.py::summarize_picks_dual_ledger`（`strict=True` 报错，非严格模式拆分 `unsettled_bets`）；`test_t04` |
| `BUG-03` | 缺失 `hk_odds` 静默填 `0.85`、缺失 `price_origin` 静默归 `observed` | **实锤**：原第 88、123 行静默补默认值 | **已修复** | `model/policy/auto_adapt.py::summarize_picks_dual_ledger`（缺水位拒算/置空，报价来源拆 `observed / model_derived / unknown` 三账）；`test_t04` |
| `BUG-04` | `scripts/exp.py adapt` 硬编码 Live `1.82/1.55`，忽略 `lane` | **实锤**：原第 1024–1025 行写死临场 P0 与网格 | **已修复** | `model/policy/auto_adapt.py::resolve_lane_policy_spec` + `scripts/exp.py::_cmd_adapt`（按 lane 解析权威配置，未支持 lane 硬阻断）；`test_t07` |
| `BUG-05` | 多套 verdict 口径不一、风险字段缺失静默跳过 | **实锤**：`exp.py::evaluate_verdict` 对缺失 `pure_unit_dd / max_losing_streak / roi_pct` 用 `is not None` 跳过 | **已修复** | `scripts/exp.py::evaluate_verdict`（各 lane 必填风控字段缺失一律 fail-closed 判 `REJECT_EVIDENCE_INVALID`）；`test_t10` |
| `BUG-06` | `run_block_placebo_test` 按单键覆盖同场增量破坏多市场对偶向量 | **实锤**：原第 391 行 `first_delta` 抹平正反双边与同场跨市场相关向量 | **已修复** | `model/policy/auto_adapt.py::run_block_placebo_test`（按 `season×league` 整场置换完整 `(market_key, side_tag)` 向量，并预计算不变 `A_star` 无损提速）；`test_t09` |
| `BUG-07` | 候选族外层选优未纳入置换检验 | **实锤**：原 `run_p1_l1c.py` 对多档选出最佳后再单看最佳 | **已修复** | `run_block_placebo_test` 支持 `candidate_cols` 全族同步置换与精确置换 `p_value`；`test_t09` |
| `BUG-08` | `EXP-ZC-V34-55F-SWAP` 按 `match_id` 直接替换未核对 `19:00 <= sale_end - 3h` | **实锤**：原脚本第 116 行全局 dict 替换，未剔除截售前 3h 尚不可用的未来 19:00 早盘场次 | **已复验落账** | 本轮 `run_aa_and_replays.py::run_addons_aa_and_zc_asof_swap` 逐场按 `resolve_early_cutoff_utc <= sale_end - 3h` 严格复验，拆出合法/未来穿越/午场场次并重算任 9/任 14 |
| `BUG-09` | `research/ledger.csv` 的 `r5_unit` 混存 ROI 小数、百分数与纯 unit | **实锤**：如 `EXP-V34-AWAY-CORNER-FLOOR` 为 `0.1108`，而 `EXP-V35-P1-L1C` 为 `11.08` | **已建预览表** | 原 `research/ledger.csv` 保持原值不动；生成 `ledger_v2_preview.csv` 拆出 `legacy_r5_unit_raw` / `hk_roi_pct_typed` / `r5_unit_ambiguous`，模糊项不盲猜乘 100 |
| `BUG-10` | Live 1,382 单连黑存在 `6` 与 `8` 两种口径差异 | **实锤**：原 `auto_adapt` 未按开球时间排序且走盘不打断连黑；`eval_benchmark` 按 `(kickoff_utc, match_id)` 排序且走盘打断 | **已修复并溯源** | `auto_adapt.py::_chronological_sort_picks` 对齐 `eval_benchmark` 权威连黑，另留 `max_loss_streak_ignore_push` 副字段；`test_t06` 与 `aa_receipts.json` 四组合溯源 |
| `BUG-11` | `_choose_inner_policy` 对不同 lane 使用同一混合目标 | **实锤**：早盘与临场共用 `1.0u` 回撤容忍与 `0.35` 纯 unit 权重 | **已修复** | `_choose_inner_policy` 支持 `lane` profile（早盘收紧回撤上限 `0.5u`、更侧重不败率与稳健度） |
| `BUG-12` | `run_nested_policy_adapt` 每次默认返回 `26/27` 结果易致反馈泄露 | **实锤**：原第 329 行无条件计算并返回 `ref_2627` | **已修复** | 默认 `include_ref_2627=False` + 输出 `dev_decision_hash`；冻结后显式调用 `evaluate_frozen_reference_season` 或 `--unlock-ref-2627` 才读压力季；`test_t08` |
| `BUG-13` | 收据不完整仍可能判 PASS | **实锤**：风控字段为空时可绕过检查 | **已修复** | `scripts/exp.py::evaluate_verdict` 补齐五线全部必填风控收据检查，缺失即 `REJECT_EVIDENCE_INVALID`；`test_t10` |
