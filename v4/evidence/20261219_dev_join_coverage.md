# 22/23 英超亚洲让球 Dev 联键试点

- 核查日期：2026-12-19（Asia/Shanghai）。
- 范围：`2022-23` 英超，单市场 `asian_handicap`；只读读取现役早盘与临盘主底表，并对主库做 2 场报价来源抽查。没有重跑四季时点矩阵，没有写库或访问外网。
- 底表：`D:\euro_football_pipeline\model\artifacts\datasets\big5_v32_early1900_dataset.parquet`（SHA-256 `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af`）；`D:\euro_football_pipeline\model\artifacts\datasets\big5_v32_dataset.parquet`（SHA-256 `c38af59adbc4981ec8240e30e33cdd0683d8fe05fdc92fc374db66841162e84a`）。
- 同市场时点库存矩阵已有独立回执，见[四季历史时点覆盖](20261219_dev_clock_coverage.md)；本探针只核这两个底表的逐行交集与成熟边界。

## 测量

- 两底表在该季/联赛/市场各有 `760` 行，即 `380` 场×主客两侧；`(match_id, market_key, side_tag)` 一对一对齐 `760/760`。
- 加入盘口线组成精确合约键 `(match_id, market_key, side_tag, line)` 后交集为 `576` 行、`288` 场；另 `184` 行、`92` 场跨时点盘口线不同，不能按相同投注合约合并。这个 `576` 是两轨底表的跨轨同线结构交集，不代表独立赛道覆盖或 M0.08 门槛。
- 该 `576` 行中，早盘均为 `price_origin=observed`，`line`、`hk_odds`、`quote_time` 与 `decision_as_of_utc` 非空，且逐行 `quote_time <= decision_as_of_utc`。临盘同线行也均有观测价；但临盘底表没有报价时间列，不能从该表认证临盘报价的 `as-of`。
- 早盘 `99` 个特征列中，`558/576` 个同线行非空；其余 `18` 行对应 `9` 场，缺 `xg_edge_all`、`xg_edge_r5`、`luck_overperf`、`ppda_edge`、`field_tilt_edge`、`box_touches_edge` 六列。全体 `760` 行中，`740` 行 99 列齐全，`20` 行缺这六列（`10` 场）。这是指定列的非空诊断数，不是全部模型特征时点证据。
- `label_available_at` 在 `760/760` 行非空，值均不早于 `kickoff_utc + 150min`；按该字段与下季首个英超早盘决策时点 `2023-08-11T11:00:00Z` 比较，`760/760` 标签值早于该截点，同线交集 `576/576` 亦然。但 `model/features/build_big5_v2.py` 通过 `compute_ready_at()` 生成此训练就绪时间，只保留最终时间值，不保留该值来自硬 `150min` 下限还是显式 `actual_end_at` / `available_at` / `label_available_at` 的来源证明。因此这里是按完赛后 `150min` 下限的成熟候选，不能称作已独立证实的实际标签发布时间。
- 早盘报价年龄（决策时点减 `quote_time`）中位数 `21.9` 分钟，P90 `156.7` 分钟，P95 `314.7` 分钟，最大 `8,278.1` 分钟；`18` 行超过 24 小时。这里未设定新鲜度门槛，故这些行只能证明归档报价时间不晚于早盘截止，不能据此声称报价接近截止或当时在线可见。

## 证据强度与边界

- **可证实的结构交集：** `576` 行（`288` 场）是跨轨同线底表键交集；其中 `558` 行的指定 `99` 列非空。这两个数字都只是结构/非空诊断，不是独立轨道覆盖结论，也不是 M0.08 准入数。
- **时间证明缺口：** 早盘表有行级 `decision_as_of_utc`，但没有逐特征 `available_at` / 来源时间清单；临盘表也没有报价/特征决策时间列，且是硬终盘代理身份。V4 当前单窗 OOF 收据标记 `LEGACY_PROOF_INCOMPLETE`，不补足特征级时点证据；不得把训练时间字段当作特征可用时间，也不把临盘描述为真实 `T-20`。严格意义上的“同键、报价与全部特征均有可用时间证明、标签有实际成熟时间证明”交集当前 **未建立**。
- **原库抽查：** 只读查询 `fixture_odds_history` 的 2 场 `asian` / `bet365` 原始 tick，均找到与早盘 `quote_time` 完全相同的 tick；其中 `1583816122` 记录 `2022-08-05T10:40:02Z`、盘口 `0.5`、十进制主/客价 `2.01/1.92`；`3652947050` 记录 `2022-08-06T10:58:52Z`、盘口 `1.75`、十进制主/客价 `1.91/2.02`。这确认两个样例的时间及原始价链路，不代表对全部行做了逐 tick 独立复核。

## 下一步范围

1. 最快下一步是只读打开当前单窗 OOF 收据与 `model/features/early1900_builder.py`、`model/features/build_big5_v2.py`、`model/features/match_spine.py`，逐列登记 99 列的生成入口、输入字段及现有 `available_at` 证据；若收据无逐列来源时间，则明确标 `UNKNOWN`，不把 `decision_as_of_utc` 补作特征时间。
2. 同时核对 `compute_ready_at()` 相关收据是否保存了实际成熟来源字段；若没有，则把 `576` 保留为同线结构候选、以完赛后 150 分钟规则标注标签成熟代理，不扩成正式标签准入数。只有时间证据补齐后，再决定是否扩至其余 9 个市场；四季完整 Dev 联合覆盖不在本回执内推断或启动。
