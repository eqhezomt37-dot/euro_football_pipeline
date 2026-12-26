# V4 Agent B 稳定研究接口

本文冻结 V4 研究比较口径与 Agent B 的输入、输出接口。代码合同以 `products/policy.py:select_v4_online` 和 `verification/v4_inference_bundle.py` 为准。

## 共同评估协议

- Dev 使用 31 个窗口，覆盖 `2023-24` 至 `2025-26`；`2026-27` 永久禁止进入训练、校准、选优和晋级判断，只作只读压力观察。
- Early 决策锚定北京时间 `19:00`；Live 使用严格 `T-20`。评分、报价和赛程均按决策时点截断。
- 置信区间使用 7 日移动块 Bootstrap，报告 95% CI。
- 固定等量预测评价与自然单量决策评价是两条独立轨道：前者固定每场/窗口的评价数量，后者保留策略自然产生的单量与空窗；不得混成一个分母或互相替代。

## 研究基准

- Early `g0.70`，Live `g0.60`；双轨使用 `DUAL_eq`，评分语义为 `EV_unit`。
- 在线合同：`wave_fixture_best`、`history_ev_floor=0.02`、`mature_only`、`expanding`、`q25`、Cap 5。
- `q50` 与 `locked_q25` 仅用于探索性分析，不晋级为正式基准。

## 概率、合法池与 EV

- 每个机会输出五态 `FL / HL / P / HW / FW` 的合法概率支撑；概率质量不得落入非法状态，非法质量必须为 `0.0000`。
- `EV_unit` 按单位投注定义，并使用 `products/settlement.py` 的实水结算合同核对。预测概率、执行赔率与结算结果分别保留，不能以代理 EV 替代实际结算。
- `ALL20_LEGAL` 池要求提供的 `legal_mask`、`legal_mask_b`、`legal_mask_c` 全部大于 0；未通过的机会不参与历史或执行选择。

## 冻结 OOF 输出 Schema

每行是一项可执行机会，至少包含：

- `match_id`：显式 `int64`；禁止平台默认整数转换。
- `opportunity_key`：非空、稳定且可复现的字符串，标识同一比赛的一项市场机会；同一候选身份不得因行顺序改变。
- `decision_at`、`kickoff_utc`、`label_available_at`：带时区 UTC 时间。历史成熟需标签可得时间非空、严格早于当前决策，且不早于开球；同时开球后 150 分钟成熟地板也必须严格早于当前决策。
- `ev_unit`：有限数值；`eligible`、`status` 以及存在时的 `legal_mask*` 明确表达历史资格和合法性。
- `hk_odds`：只要任一水门启用，就必须为有限、非空数值。
- `window_id` 或 `window_idx`：使用 `prior_mature_windows` 时必需。
- 可选 `available_at` 用于拒绝决策时点之后才可见的输入。禁止用赛后修订覆盖当时快照。

## 唯一在线选择器

Agent B 直接调用验签映射与唯一选择器，不复制或改写选择逻辑；禁止调用前隐式预聚合历史样本。

```python
from verification.v4_inference_bundle import strategy_recipe_to_online_kwargs
from products.policy import select_v4_online

# strategy 是 load_strategy_recipe / load_candidate_lane 返回的已验签 v2 策略。
kwargs = strategy_recipe_to_online_kwargs(strategy)
picks, receipt = select_v4_online(candidates, history=history, **kwargs)
```

历史参考池和当前执行池分别应用 `history_water_min` 与 `exec_water_min`。修改执行水门不得改变历史池、历史分位或历史键摘要。`history_unit="wave_fixture_best"` 按每个历史波次、每场比赛取确定性 Top1；`opportunity_row` 只用于研究对照。逐波回执提供样本数、跨波重复场次数、历史键 SHA-256、分位值、拒绝数和选中键。

## 模型版本与历史评分尺度

- `history_binding` 必须精确包含 `model_recipe_id`、`feature_contract_id`、`prior_contract_id`、`score_semantics`、`oof_source_id`、`clock_and_pool_id` 六个非空字符串；其中 `score_semantics` 必须与策略一致。
- 同一模型与评分语义可跨月滚动积累成熟历史；历史窗按当前波时点和成熟证据截断。
- 新模型不得继承旧模型历史分位数。策略与历史同时声明模型身份时必须相同。
- `warmup_action="ev_only"` 在无历史样本时仅执行 EV 门槛；`"no_action"` 在启用分位门槛而无历史样本时该波不推荐。

## 版本与资产身份

- Schema 版本：`schema_version="v2_decision_contract"`，字段集合固定且精确。
- Release 版本：由 Release 清单 SHA-256 标识，引用各自 lane 的模型与配方。
- 策略配方版本：由独立 recipe 字节 SHA-256 标识，可单独回滚。
- 实现版本：`implementation_sha256` 绑定消费者持有的选择器字节。四种身份各自记录，不互相替代。
