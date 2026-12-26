# V4 LAST-MILE：在线决策科学终局研究与生产工程闭环报告

- **归档日期**：2026-12-26
- **研究分支**：`refactor/v4-clean-architecture`（基于 `4263af0`，合入 Dot `d7c202d..d16febe`）
- **生产冻结红线**：`main`（`6f711fa`）、`model/registry/deployments/active.json`、Champion Base、深圳生产 ECS 与 ModelScope 生产私库均零修改；`2026-27` 暴露季严格零参与训练、先验拟合、F14 拟合、校准、策略选择、参数优化与晋级；零重训（未动用 Early 剩余 10 fits，HPO/Optuna/PSO/JEPA 继续 `HOLD`）。
- **本机机器产物根目录**：`artifacts/v4_last_mile/`（`dot_reply.md`、`track_af/`、`track_ds/`）
- **证据等级约定**：本报告逐项区分「源码已验证」「原始数据已复算」「报告已记录」「推断」「`UNKNOWN`」「`BLOCKED`」。

---

## 1. 仓库、实验身份与科研资产核验清册（A0）

### 1.1 历史口径差异源码级闭环（源码已验证 + 原始数据已复算）

| 历史差异项 | 精确对比口径 | 逐行代码根因 | 裁决 |
| --- | --- | --- | --- |
| Early `353.0u` vs `369.0u` | 两边均为 `DUAL_eq + g0.70 + P19` | `run_track_s_all.py` 的 `q25_causal` 对 Early 单列分组 `groupby(["sales_day"])` 建字典键为 1-tuple `('YYYY-MM-DD',)`，但查找时用了标量键 `key[0]`，导致历史池恒为空、`q25` 退回 `0.02`，实际跑成 `P14`（多选 308 单、净多 `+16.0u`）。修复后 Early `P19 g0.70` 精确回归 **`1,841` 单 / `+353.0u / +139.96w`**。 | 已闭环；统一收口至权威 `products/policy.py` |
| Live `363.5u (1849)` vs `364.5u (1848)` | 均为全天排序 **Hindsight Oracle**（非可执行策略） | 唯一差注为 `1850312982 / home_card_ft / under / 3.25 / Derived_Star`（`ev_unit=0.25546`、结算 `-1.0u`）：Track A 前销售日 `q25=0.02` 放行，Track S 同日 `prior_waves q25=0.28097` 拦截。 | 已闭环；禁止再以 Oracle 作为可部署成绩 |
| Live `364.5u` vs `328.0u` | 同为 `DUAL_eq + g0.60 + P19 (1848 单)` | 全天事后排序 Oracle（`+364.5u / +135.48w`）与严格 `T-20` 逐波因果回放（`+328.0u / +103.87w`）的前视偏差（`+36.5u / +31.61w`）。 | 正式评价唯一采用逐波因果；Oracle 仅作上界诊断 |
| `q25` 两套同名实现 | Track S/A vs Track R | Track S/A 为历史正 EV 的 **25% 分位**（砍尾）；Track R `replay()` 为窗口 Top1 的 **75% 分位**（`quantile(1-0.25)`）。 | 统一命名为 `prior_positive_ev_q25`（25% 分位） |

### 1.2 核心冻结输入身份清单（原始数据已复算）

- Early 31 窗 OOF：`big5_early_B04_B_5state_init_score.parquet` + `big5_early_B04_C_hist_freq_prior_resid_xgb.parquet`（`182,644` 行 / `5,206` 场，2023-24..2025-26，严格排除 2026-27）。
- Live 严格 `T-20` 31 窗 OOF：`big5_live_B04_B_5state_init_score.parquet` + `big5_live_B04_C_hist_freq_prior_resid_xgb.parquet`（`184,534` 行 / `5,247` 场，源包 `big5_live_dev_clean.parquet` SHA-256 `223d317e728d4551...`）。
- 详细脚本 SHA-256 与文件指纹清册落盘于 `artifacts/v4_last_mile/track_af/track_af_summary.json`。

---

## 2. Early 六列时间因果最终裁决（A1）

- **源码血缘与 SQLite 语义（源码已验证 + 原始数据已复算）**：
  - `fifa_callups_dir` / `fifa_starters_dir` / `fifa_longhaul_dir` / `fifa_mins_dir`：生成于 `model/features/build_big5_v2.py:683-698,1047-1060,1547-1550`，上游输入 `output/分析基础/球队FIFA国脚损耗.csv` 无逐场官方公告 UTC。
  - `new_coach_w5_dir` / `continuity_w_dir`：生成于 `model/features/build_big5_v2.py:860,966-990,1466-1468,1564-1566`，由队伍比赛与前季核心阵容状态派生，无公告 UTC。
  - SQLite `fetched_at` / `collected_at` / `recorded_at` 均为采集/入库时间而非首次公开公告时间；57 场夏令时早开球回执中 `fetched_at` 全部晚于 19:00 BJT 锚点（评价污染已证为 `0` 场，历史训练池推断进入 `50` 场占 `0.758%`）。
- **覆盖率、相关性与零重训诊断（原始数据已复算）**：
  - 本机无 Early 冻结权重（`NO_EARLY_WEIGHTS_ON_DISK`），无法执行真实屏蔽推理（且屏蔽推理不等价于重训消融）。
  - 6 列在 Early OOF（182,644 行）覆盖率均 `100%`；非零率：FIFA 四列 `17.98%–19.87%`（与 `ev_unit` Pearson `-0.005 ~ -0.010`），`new_coach_w5_dir` `14.88%`（`-0.081`），`continuity_w_dir` `94.53%`（`-0.181`）。
  - 任一列非零子集（175,996 行）五态 LogLoss `0.920585` / RPS `0.236000`；六列全零子集（6,648 行）LogLoss `0.916061` / RPS `0.226529`（仅作子集描述，非消融因果估计）。
- **Early 数据合同裁决与待批最小消融提案**：
  - 六列全部维持 **`UNKNOWN_ANNOUNCEMENT_UTC`**（不自动改 PASS），Early 10 fits 候选部署权重维持 **`HOLD`**。
  - 若用户决定关闭该不确定性，最小合法重训消融矩阵为：**整组删除 6 列**重训 `B04_B + B04_C_xgb`（6 代表窗验证 `60 fits` 或完整 31 窗 `310 fits`，先单窗冒烟估时），或直接批准以「不含此 6 列的严格 19:00 特征契约」推进 Early 独立训练；未经批准零执行。

---

## 3. Live 逐波因果永久门禁与权威实现收敛（A2）

- **权威业务实现收敛（源码已验证，`d7c202d`）**：在 `products/policy.py` 新增唯一 V4 因果在线选单公共算子 `select_v4_online` 与 `prior_positive_ev_q25`（零新增框架、零改动现役 V3.4/WW/JC/ZC 策略）：
  - 销售日严格按 BJT `12:00`（UTC `04:00`）切分；支持 `early_batch` 与 `live_wave`（按冻结 `decision_at` 逐波不可撤销，同波确定性排序、同场互斥去重、已发不可撤换）；
  - 显式锁定 `prior_positive_ev_q25` 与 `history_maturity="mature_only"`（须 `label_available_at < decision_at` 且过 150 分钟成熟地板，无可得时刻禁以代理冒充；`prior_waves` 仅作研究对照）；
  - 原生支持固定 `cap`、事前冻结赛程 `D0` 动态容量、基于成熟正 EV 历史的简单动态质量门槛（含风险硬上限 `hard_cap`），且 `oracle_hindsight` 默认关闭并显式返回 `is_hindsight_oracle` 标志。
- **永久不变量测试（本机 `UNIT_PASS` + 全仓回归通过，`d16febe`）**：在 `tests/test_decision_invariants.py` 与 `tests/test_v4_policy.py` 新增 13 条永久门禁测试，覆盖未来波次分数暴涨/新比赛追加不改已发前缀、同场跨波/跨 BJT 12:00 切日、未成熟标签隔离与 150m 地板三点边界、冷启动/取消/延期/合法空窗、严格迟到、Oracle 反例、动态分位与 `int64 > 2^31`。四套核心测试 **`118 passed in 15.17s`**，全仓无缓存并行回归 **`2,672 passed, 49 subtests passed in 122.99s`**。

---

## 4. V3.4 与 V4 公平对比与差距归因（A3）

- **31 窗 V3.4 严格 `T-20` 重推理**：本机缺 V3.4 31 窗逐窗历史冻结权重与配套特征输入快照，维持 **`BLOCKED`**（严禁用现役单套权重回推历史 Dev）。
- **合法资产差异分解（原始数据已复算）**：
  - 报价与结算诊断（非完整重推理）：V3.4 J1 1,382 单中 1,205 单对齐 `T-20`（177 单无同合约匹配），对齐单中 24 单变盘、64 单变水、3 单变结算（Unit `230.0 → 229.5`、实水 `115.39 → 116.97`）。
  - 全历史 Live 逐波因果 `DUAL_eq + g0.60 + P19`（1,848 单，`+328.0u / +103.87w`）vs V3.4 J1 代理（1,382 单，`+287.5u / +153.15w`）：7 日块 Bootstrap 95% CI 为 ΔUnit **`[-60.01, +146.51]`**、Δ实水 **`[-138.68, +44.45]`**（均跨零）；Live 实水仍低于 J1 代理 V3.4，核心差距源于低水门（`0.60` vs `0.76`）与固定 `Cap 5` 下的跨波次机会竞争，故 Live 晋级维持 **`HOLD`**。

---

## 5. 在线机会决策科学核心报告（Track D + A4，零重训、新增配方 22 ≤ 24 预算）

> **重要科学声明**：所有结果均基于冻结 31 窗 Dev OOF（2023-24..2025-26，严禁 2026-27）离线回放；31 窗 Dev 已反复暴露，除正式冻结基线外，所有新增配方结论均标为**探索性**，不构成独立盲验或晋级依据。

### 5.1 D0 + A4 核心候选完整统计对照（Live 严格 `T-20` 逐波因果，`g0.60`，原始数据已复算）

| 策略候选 | 类别 | 单量 | 命中率 / 去走胜率 | 不败率 | 累计纯 U（每手） | 累计实水（每手） | 最大累计回撤 / 单日损 / 连黑 | P95 / P99 日亏 | 牌盘占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P00 (Cap3, EV>0.02)` | 正式基线 | 1,487 | 51.8% / 56.4% | 57.83% | +170.5 (+0.1147) | +2.89 (+0.0019) | 13.0 / 3.0 / 8 | 2.5 / 3.0 | 37.6% |
| `P14 (Cap5, EV>0.02)` | 正式基线 | 2,150 | 52.8% / 57.4% | 58.79% | +290.0 (+0.1349) | +42.97 (+0.0200) | 14.5 / 5.0 / 9 | 2.5 / 4.0 | 36.6% |
| `P11 (Cap3+q25)` | 正式基线 | 1,335 | 55.2% / 59.0% | 60.00% | +229.0 (+0.1715) | +67.03 (+0.0502) | 12.5 / 3.0 / 7 | 2.0 / 3.0 | 40.0% |
| **`P19 (Cap5+q25)`** | **正式基线** | **1,848** | **55.3% / 59.3%** | **60.34%** | **+328.0 (+0.1775)** | **+103.87 (+0.0562)** | **11.5 / 5.0 / 9** | **2.5 / 3.4** | **38.0%** |
| `NoCap_q25` | 诊断 | 3,438 | 53.9% / 58.2% | 59.48% | +523.0 (+0.1521) | +122.22 (+0.0355) | 13.0 / 7.0 / 9 | 3.0 / 5.0 | 36.9% |
| `C3_sched20` | 待独立验证 | 1,598 | 56.2% / 59.9% | 60.83% | +306.5 (+0.1918) | +109.45 (+0.0685) | 11.0 / 5.0 / 8 | 2.0 / 3.9 | 38.8% |
| `C3_sched30` | 待独立验证 | 1,998 | 55.4% / 59.2% | 60.26% | +353.0 (+0.1767) | +110.30 (+0.0552) | 14.5 / 5.5 / 8 | 2.0 / 4.0 | 37.3% |
| **`q50_hard8`（质量优先+硬上限 8）** | **探索性候选** | **1,884** | **56.9% / 59.9%** | **60.88%** | **+361.0 (+0.1916)** | **+130.07 (+0.0690)** | **10.0 / 6.0 / 6** | **2.0 / 3.6** | **41.8%** |
| `q40_hard8`（质量优先+硬上限 8） | 探索性候选 | 2,157 | 56.1% / 59.6% | 60.59% | +395.5 (+0.1834) | +133.71 (+0.0620) | 11.5 / 5.0 / 8 | 2.0 / 4.0 | 40.3% |
| `dyn_a075`（剩余赛程动态分位） | 探索性候选 | 2,190 | 56.0% / 59.7% | 60.87% | +401.5 (+0.1833) | +136.67 (+0.0624) | 15.0 / 6.0 / 8 | 2.0 / 4.0 | 40.4% |
| `P19 (Cap5+q25) Oracle` | 上界诊断 | 1,848 | — | — | +364.5 (+0.1972) | +135.48 (+0.0733) | — | — | — |

- 完整分季（23/24、24/25、25/26 全正）、分市场、Native vs Derived_Star、五态分布与 Early 全量对照见 `artifacts/v4_last_mile/track_ds/d0_a4_full_metrics.csv`。`P19 − P11` 7 日块 Bootstrap 95% CI 为 ΔUnit `[+55.98, +142.00]`、Δ实水 `[-1.30, +75.77]`。

### 5.2 D1 `q25` 机制拆解（原始数据已复算）

- **Expanding 全面优于有限滚动窗口**：Live `prior_positive_ev_q25_expanding`（`+328.0u / +103.87w`, `+0.0562w/手`）优于 `90d`（`+100.04w`）、`180d`（`+87.73w`）、`30d`（`+85.29w`）；Early `expanding`（`+353.0u / +139.96w`, 回撤 `12.5u`）全面优于 `30d/90d/180d`（`+126.17w~+128.19w`, 回撤 `16.5u`）。
- **成熟历史口径高度稳健**：`mature_only_q25`（严格 `label_available_at < decision_at`）与 `prior_waves_q25` 在 Early 完全一致（`1,841` 单），Live 仅差 1 单（`+326.5u / +102.37w` vs `+328.0u / +103.87w`）。
- **`top1_75pct` 显著劣于 `prior_positive_ev_q25`**：Live 仅 `1,046` 单 `+166.5u / +42.54w`（回撤升至 `18.0u`），Early `1,312` 单 `+229.0u / +77.70w`。
- **`q25` 的本质价值**：一方面直接砍除低质尾单（`P14→P19` 少 302 单反增 `+38.0u / +60.90w`），另一方面显著缓解了固定 Cap 下的跨波次早波抢占问题，将 Live `g0.60` 的前视偏差（Oracle − 因果）从 `P14` 的 `+75.5u / +64.45w` 压半至 `P19` 的 `+36.5u / +31.61w`。

### 5.3 D2–D5 在线跨波次决策、顺位规律与 `g0.76` 骤降根因

- **Live 高密度日早波次实水偏低（`d2_d3_density_rank.csv`）**：在 Live 高密度日真实逐波顺位中，第 1–2 顺位（最早波次）每手实水为负（`-0.0582w` / `-0.0042w`），而第 3–4 顺位（主波次）高达 `+0.0999w` / `+0.1903w`。
- **`g0.76` Oracle 强但逐波因果骤降的根因（`d5_g076_oracle_vs_causal_rca.csv`）**：Live `P19 g0.76` 因果仅 `+221.0u / +59.40w`（vs Oracle `+316.0u / +144.44w`，差距 `+95.0u / +85.04w`），91 个正差距日里后波被截断代理达 6,517 条。根因是 `0.76` 高水门大幅压缩候选后，早波次放行了大量低质高水单占满 `Cap 5`，把后续主波次高 EV 机会挤出容量。
- **质量门槛与风险硬上限解耦（D4 核心发现）**：`q50_hard8`（单量 `1,884`，与 `P19` 的 `1,848` 几乎一致）将第一波耗尽率降为 **`0.0%`**，后续错失高质机会从 `P19` 的 `3,521` 降至 `659`，逐波因果收益跃升至 **`+361.0u / +130.07w`**（每手 `+0.1916u / +0.0690w`，回撤 `10.0u`，连黑 `6`），几乎追平 `P19` 全天 Oracle（`+364.5u / +135.48w`），且比复杂的剩余赛程动态分位（`dyn_a075` 回撤 `15.0u`）更简洁、更稳健。**结论分类**：固定 `Cap3/5 + q25` 保留为**正式基线**；`q50_hard8` / `q40_hard8` 与 `C3_sched` 列为**探索性候选 / 待独立未见窗口验证**。

### 5.4 D6 Early / Live 重复暴露与联合尾部风险（统一 `mature_only` 纠偏复算，原始数据已复算）

> **A2 口径纠偏说明**：本节旧版曾误用含 Early `q25` key bug 的 `2,149` 单（`369.0u`）与 Live `prior_waves` `1,848` 单（`328.0u`），报出同场重叠 `1,144` 场（`61.90%`）、合并最大回撤 `26.5u`、P95/P99 日亏 `4.00u / 6.27u` —— 该组旧值已标记为 **`SUPERSEDED`**（留存备查，不再作为正式口径）。下表为基于统一严格成熟历史 `mature_only`（机器产物 `artifacts/v4_last_mile/contract_audit/a2_corrected_overlap_summary.json`）的零重训精确复算结果：

| 对照组合 | Early / Live 单量 | 同场重叠（占 Live / 占 Early） | 同合约 / 同市同向不同线 / 同市反向 | 跨市场（同向 / 反向） | 同日双亏率（并集 / 双线均出单） | 合并回撤 / 最大日损 | 合并 P95 / P99 日亏 | 合并 P95 日暴露 |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| **正式 `mature_only` 基线**（Early `q25_cap5` × Live `q25_cap5`） | `1,841 / 1,849` | **`1,006` 场（`54.41%` / `54.64%`）** | `513 / 20 / 0` | `473`（`281 / 192`） | `13.60% / 14.31%` | **`20.0u / -8.0u`** | **`3.50u / 6.00u`** | `10.0` 单 |
| 探索性对照（Early `q25_cap5` × Live `q50_cap8`） | `1,841 / 1,884` | `1,144` 场（`60.72%` / `62.14%`） | `654 / 28 / 0` | `462`（`301 / 161`） | `13.59% / 15.60%` | `14.0u / -9.0u` | `3.00u / 6.00u` | `13.0` 单 |
| `SUPERSEDED` 旧版污染对照（Early bug `2,149` × Live `prior_waves 1,848`） | `2,149 / 1,848` | `1,144` 场（`61.90%` / `53.23%`） | `546 / 20 / 0` | `578`（`326 / 252`） | `13.71% / 14.15%` | `26.5u / -8.0u` | `4.00u / 6.27u` | `10.0` 单 |

- 纠偏后双线同市场反向仍严格为 **`0` 场**（零自相矛盾），且正式 `mature_only` 基线的同场重合率较旧版下降 `7.49pp`（`61.90% → 54.41%`）、合并最大累计回撤下降 `6.5u`（`26.5u → 20.0u`）。保持 Early / Live 独立产品语义，不用未来 Live 反向筛选 Early。

---

## 6. 历史策略最终裁决清单（Track S1–S4）

| 机制 | 源码与实证摘要 | V4 候选主链裁决 | V3.4 生产代码 |
| --- | --- | :---: | :---: |
| **Zpen**（`products/policy.py:143-185`） | 按 `mcat/kind/is_half` 分组 σ 缩放后按同场同向对立时段扣罚（只压高不抬低）。在新双模 `EV_unit` 上 Early `-13.0u/-10.61w`（改选 344 单）、Live `-4.5u/-4.09w`（改选 26 单），与先验残差/`q25` 存在重复压制。 | **`RETIRE`**（有限参数负增，不入新主链） | 保留不删 |
| **机械排除派生角**（`is_derived_corner_mask`） | 剔除后 Early `-77.5u/-73.83w`、Live `-55.0u/-48.91w`；独立分账中 Live `Derived_Star`（1,557 单 `+252.5u/+77.53w`）表现强劲。 | **`RETIRE`** 机械排除规则；**`KEEP`** Native/Derived_Star 分组诊断 | 保留不删 |
| **Live 机械波次比例预留** | `+304.5u / +82.65w` 劣于 `P19`（`+328.0u / +103.87w`）；但不否定质量/容量解耦机制。 | **`RETIRE`** 机械预留 | — |
| **Corner_EXT / VIP 1.5u** | 源包缺外庄开盘 `ext_edge` 资产。 | **`HOLD`** | 保留不删 |
| **牌盘漂移熔断** | 缺历史期望牌数源证实净增。 | 监控 **`KEEP`** / 硬熔断 **`HOLD`** | 保留不删 |
| **早临双确认** | 强过滤减单且总收益显著下降；作为联合暴露诊断保留。 | **`KNOWLEDGE`** | 保留不删 |
| **WW / JC / ZC 三副线** | 保持独立模型、组票与结算语义，不迁入 Big5 参数。 | **`KEEP`** | 保留不删 |

---

## 7. 候选资产与配方清册（Track F）

- **Live 候选资产（`CANDIDATE_ASSET_FROZEN_NOT_CHAMPION`）**：
  - 资产位置：`artifacts/m3_strategy_conv/track_f/candidate_live/`，`model_asset_id = ed9d32191043b758...`（5 LGBM + 5 XGB，严格 `< 2026-07-01`，0 行 `2026-27`）。10 个模型文件、先验、F14 及 3 套共享模型 release（`p11_g060 / p19_g060 / p19_g076`）文件 SHA-256 全部复核通过。
  - **防漂移合同实证**：因本轮 `d7c202d` 升级了 `products/policy.py`，旧 `release_live_*.json` 中绑定的旧 `selector_sha256` 触发 `load_candidate_lane` 自动 fail-closed 拒收（符合版本不可变合同；后续启用新策略前须签发新 `strategy_recipe_id` 与 release，不覆盖旧包）。
  - **合法双模联合扰动验证（最终冻结 Live 权重，10,000 行 `mkt_water_skew` 扰动，耗时 `38.18s`）**：`-0.005` `prob_mad=0.001193` / Top25 Jaccard **`0.9231`**；`+0.005` `prob_mad=0.001140` / Jaccard **`0.9231`**；`-0.020` `0.004466` / **`0.8519`**；`+0.020` `0.004396` / **`0.7857`**。*边界声明：本验证基于最终冻结 Live 权重，不等价于历史 31 窗逐窗模型的联合扰动复验。*
- **Early 候选资产**：剩余 10 fits 维持 **`HOLD`**（待 A1 六列数据合同裁决）。

---

## 8. 五线生产工程闭环验收矩阵（Track B，Dot 轨道 3 源码核验 + 本机回归）

| 工程能力 | `IMPLEMENTED` | `UNIT_PASS` | `INTEGRATION_PASS` | `WIRED` | `ISOLATED_REAL_ENV_VERIFIED` | `PRODUCTION_VERIFIED` | 关键源码核验发现（`4263af0..d16febe`） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Big5 M0.06 五阶段归档 | 部分 | 是 | 是（模拟远端） | 预测/发布旁路已接，默认 OFF | 否 | 否 | 缺同 `run_id` 成熟结算追加；预测→公开 feed 滤除后分母差可标 `UNKNOWN` |
| WW / JC / ZC M0.06 归档 | 部分 | 是 | 是（隔离函数） | 预测/发布/结算观察已接，默认 OFF | 否 | 否 | 内部未导出组合全序/首次成熟时间诚实标 `UNKNOWN` |
| ModelScope 五线事务发布 | 是 | 是 | 是（mock SDK） | 发布入口已接（本地指针 CAS） | **`BLOCKED`**（无非生产私库授权） | 否 | `prepared→verified_remote→CAS`、12s/3 次读回与单线隔离已落地 |
| spool 补录与封账 | 是 | 是 | 是（临时目录） | 采集已接，定时补录/封账调度未接 | 否 | 否 | `replay_archive_spool` / `seal_archive_run` 幂等逻辑就绪，缺生产定时接线 |
| 五时间戳观测 | 是 | 是 | 是 | `scheduled/data_asof/executed/published/kickoff` 已落点 | 否 | 否 | 真正业务容忍窗口待用户确认（不机械要求 0 秒误差） |
| V4 权威在线策略算子 | 是（`d7c202d`） | 是（`118 passed`） | 合成因果不变量全绿 | 公共纯算子已收敛，未接生产主链 | 否 | 否 | 全仓回归 `2,672 passed` |
| 2C2G 实机压测 / Shadow / 回滚 | 合同与演练是 | 是 | 是（隔离分目录/假远端） | 未启动真实 Shadow | **`HOLD`**（待用户授权） | 否 | 隔离压测方案含低/高密度跨波 RSS/CPU/swap/flock/积压/冷启/恢复 |

---

## 9. 分维度进度看板与最终诚实回答

### 9.1 分维度成熟度（严格拆开汇报，不以科研完成率代替晋级资格）

| 维度 | 当前状态 | 诚实依据 |
| --- | --- | --- |
| **管理总进度（M0–M4）** | **`95%`**（M0 `99%` / M1 `100%` / M2 `95%` / ARCH `100%` / M3 `100%` / M4 `82%`） | 本轮完成 A0–A4/D0–D6/S1–S4/F/B 全部可授权科研与代码收敛，M3 科研闭环 100%；M4 受限于真实隔离私库、2C2G 实机与 Shadow 观察期 |
| 六层成熟度（L0–L5） | **`99 / 99 / 98 / 97 / 99 / 94`** | L1/L4 补齐权威逐波因果算子与永久门禁测试；L5 完成五线源码闭环审计与冻结权重联合扰动 |
| **科研任务完成率** | **`100%`** | 所有零重训科学审计、口径纠偏与在线决策机制研究已闭环 |
| **科学正确性** | **Live `PASS` / Early `HOLD`（6 列）** | Live 逐波因果永久门禁已锁死；Early 6 列公告 UTC 仍 `UNKNOWN` |
| **候选竞争力** | **Early 强优效（待 6 列闭环） / Live `HOLD`** | Live 严格 `T-20` 逐波 `P19` 实水（`+103.87w`）仍低于 J1 代理 V3.4（`+153.15w`），探索性 `q50_hard8`（`+130.07w`）待独立窗口验证 |
| **候选资产就绪** | **Live 冻结包就绪 / Early `HOLD`** | Live 10 fits 已验签（升级策略需重签 release）；Early 10 fits 未动用 |
| **真实环境验收 & 产品晋级** | **均 `HOLD / BLOCKED`** | 待非生产私库、2C2G 隔离压测、新鲜 Shadow 与人工逐线审批 |

### 9.2 对五个终局问题的直白回答

1. **Early 是否已具备独立晋级资格？** 策略与收益层已显著优效（`+353.0u / +139.96w`），但因 6 列 FIFA/教练/连续性元数据仍为 `UNKNOWN_ANNOUNCEMENT_UTC`，**当前尚不具备无条件晋级资格，维持 `HOLD`**，待批准“删 6 列消融/重训”或明确接受其数据合同。
2. **Live 是否已超过 V3.4 的准确性、稳定性与产品质量？** **尚未充分证明**。同场改选、合法五态、抗扰动与牌盘自然去集中均已胜出，但逐波因果下 `P19` 实水仍低于 J1 代理 V3.4 且 CI 跨零，Live 晋级维持 **`HOLD`**。
3. **质量门槛、容量和水门能否收敛成一套简单的在线决策机制？** **可以**：固定 `Cap3/5 + expanding prior_positive_ev_q25 + g0.60` 保持为正式基线；本轮发现把质量筛选（更高分位如 `q50`）与风险硬上限（`hard_cap=8`）解耦后，用一个极简规则即可消除第一波耗尽并大幅逼近 Oracle 上界（标为探索性候选，待独立前向验证）。
4. **是否还有必须解决的科学问题？** 仅剩 2 项：① Early 6 列删列消融或数据合同拍板；② 在独立未见前向窗口（如未来 Shadow 期）验证 `q50_hard8` / `C3_sched` 与 Live 实水竞争力。
5. **哪些问题已不值得继续研究？** HPO/Optuna/PSO/JEPA、`G2/P5`、`B02_C/D`、`split_mcat`、均衡权重 `W02/B3`、`EV_water` 排序、`Zpen`、机械排除派生角、机械波次比例预留、补采更早外部盘口均已证据充分，不再投入算力。

---

## 10. LAST-MILE 补充验收闭环（2026-12-26，零重训 / `7ab79f3..5c3f576` + 本机逐行 A/A）

本地机器产物位于 `artifacts/v4_last_mile/supplement/`（`supplement_summary.json`、`q25_q50_cap5_cap8_mature_2x2.csv`、`e0_early_6cols_lineage.csv`、`policy_aa_and_release_summary.json`、`dot_supp_reply.md`）。

### 10.1 权威策略算子最小参数化与逐行选单 A/A（重大统计单位发现）

- **代码收敛（`7ab79f3`，不新增第二套选择器）**：`products/policy.py` 的 `select_v4_online` 与 `prior_positive_ev_q25` 最小参数化新增 `q_quantile: float = 0.25`（有限浮点 `0 < q < 1` 强校验，`bool`/`np.bool_`/边界/`NaN`/`inf` 均 fail-closed），默认 `0.25` 与旧回执逐字段一致，不自动启用探索性候选。
- **31 窗 OOF 逐行选单 A/A 实测（原始数据已复算）**：
  - **直接传入全量 `ALL20` 机会行时存在系统性分歧**：`products/policy.py:_prior_positive_scores` 当前取**全部历史正 EV 机会行（`ev_unit > 0`）**（末波 `n=91,970`，其中 `17.94%` 行 `ev <= 0.02`，`q25=0.0281`、`q50=0.0597`），使 Live `q25_cap5` 选出 `2,150` 单 / `+290.0u / +42.97w`（实质退化为无 `q25` 的 `P14`），`q50_cap8` 选出 `2,856` 单 / `+360.0u / +37.43w`。
  - **统一统计单位后 100% 逐行零误差重合**：研究脚本 `run_track_ds_study.py:q_history` 取**每波每场最佳机会且 `ev_unit > 0.02`**（末波 `n=5,241`，`q25=0.1430`、`q50=0.1748`）。当对传入 `select_v4_online` 的候选池预聚合为同一统计单位（每场最佳且 `ev > 0.02`）后，Live `q25_cap5`（`1,849/1,849`、`+326.5u/+102.37w`）与 Live `q50_cap8`（`1,884/1,884`、`+361.0u/+130.07w`）均达成 **`exact_key_set_match=True`、`only_in_ref=0`、`only_in_auth=0`、Unit/实水误差 `0.0`**。
  - **移交裁决（不静默改既有语义）**：已证波次切分、成熟过滤、容量扣减与同场互斥逻辑完全等价，唯一差异是历史分位数统计单位；按指令将「历史机会行分位数 vs 每场最佳机会分位数」正式移交平行 **`V34-H2H Agent`** 专项裁决，本轮不静默修改既有 `q25` 语义，也不将两者混为同一策略。

### 10.2 统一严格成熟历史（`mature_only`）2×2 最小核验

严格按 `label_available_at < decision_at`（含 `kickoff_utc + 150m` 成熟地板，`0` 条违规）复核 `q25/q50 × Cap5/Cap8`，明确将 `prior_waves`（Live `q25_cap5`: `1,848` 单 / `+328.0u / +103.87w`）与 `mature_only` 分列（Early 旧 `369.0u` 源自 `track_s` key bug 回落 `0.02`，非合法 `prior_waves`）：

| 轨道 | 成熟口径 | 配方 | 单量 | 纯 Unit | 每手 Unit | 实水 (w) | 每手实水 | 不败率 | 最大回撤 | 最长连黑 | 首波耗尽率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live `g0.60` | `mature_only` | `q25_cap5`（正式基线） | 1,849 | +326.5u | +0.1766 | +102.37w | +0.0554 | 60.30% | 11.5u | 9 | 0.57% |
| Live `g0.60` | `mature_only` | `q25_cap8` | 2,484 | +417.5u | +0.1681 | +120.00w | +0.0483 | 60.06% | 13.5u | 9 | 0.00% |
| Live `g0.60` | `mature_only` | `q50_cap5` | 1,498 | +304.0u | +0.2029 | +116.46w | +0.0777 | 61.15% | 12.5u | 8 | 0.00% |
| Live `g0.60` | `mature_only` | `q50_cap8`（探索性） | 1,884 | +361.0u | +0.1916 | +130.07w | +0.0690 | 60.88% | 10.0u | 6 | 0.00% |
| Early `g0.70` | `mature_only` | `q25_cap5`（正式基线） | 1,841 | +353.0u | +0.1917 | +139.96w | +0.0760 | 61.71% | 12.5u | 8 | 0.19% |
| Early `g0.70` | `mature_only` | `q25_cap8` | 2,482 | +411.5u | +0.1658 | +131.66w | +0.0530 | 60.52% | 14.0u | 9 | 0.00% |
| Early `g0.70` | `mature_only` | `q50_cap5` | 1,493 | +284.5u | +0.1906 | +110.92w | +0.0743 | 61.62% | 9.5u | 7 | 0.00% |
| Early `g0.70` | `mature_only` | `q50_cap8` | 1,880 | +316.5u | +0.1684 | +102.32w | +0.0544 | 60.48% | 12.5u | 9 | 0.00% |

Early 19:00 批量决策下 `q50` 反而低于 `q25`，反向印证 `q50_cap8` 解决的是 Live 逐波在线占坑问题；`q50_cap8` 继续标为探索性候选（31 窗 Dev 已暴露），**不得晋级**。

### 10.3 Early 六列 E0 零重训逐列血缘与最小删列提案

源码生成点在 `model/features/build_big5_v2.py:683-698,860,966-990,1044-1060,1547-1566`，`early1900_builder.py:948-1044` 仅按早盘报价覆盖率屏蔽，不重算此 6 列；只读核查主库 `tm_coach_tenures`（3,160 行）与 `lineup_snapshots`（4,174 行）均仅含本地采集时钟 `fetched_at`/`collected_at`，无首次公开公告时间：

- **类别 A（4 个 FIFA 聚合列：`fifa_callups_dir` / `fifa_starters_dir` / `fifa_longhaul_dir` / `fifa_mins_dir`）**：读取 `output/分析基础/球队FIFA国脚损耗.csv`，虽限定窗口结束于开球前 `0.5–14` 天，但字段为窗口内实际主力/跨洲出场与累计分钟汇总且无逐场 19:00 截断 → 裁决 **`UNKNOWN`**（存在赛后汇总/回填风险，不直接等同已证泄漏，也不无证据改 `PASS`）。
- **类别 B（2 个教练/连续性列：`new_coach_w5_dir` / `continuity_w_dir`）**：`coach_games_cnt`、近期首发与上季核心 XI 均由 `HistoryEventBuffer` 按已完成历史比赛推进（未读当场首发，有历史因果依据）；但当场 `c_id` 按比赛日期查 `tm_coach_tenures`，无首次公告时间证明 19:00 可得 → 裁决 **`UNKNOWN`**（coach-ID 可得性待证）。
- **待 Owner 审批的最小删列提案（本轮未启动训练）**：① **方案 A**：仅删 4 个 FIFA 聚合列（保留 2 个历史状态列并显式接受 coach-ID 公告时间 `UNKNOWN`）；② **方案 B**：删全部 6 列。两方案均仅重训 `B04_B + B04_C_xgb`（6 窗冒烟 `60 fits` / 31 窗主确认 `310 fits`，获批后须先单窗冒烟实测耗时）。

### 10.4 工程收尾、新 v2 Live Release 签发与冷加载全选单 A/A

- **M0.06 工程尾项补齐（`5c3f576`，严格受 `V4_M06_ARCHIVE_ROOT` 默认 OFF 门控）**：
  - `code/app/local_auto_refresh.py` 补齐 Big5 同 `run_id` 成熟结算观测追加（精确按 `sales_date/slot/pick_id/line/hk_odds/stake_units` 匹配，不拿刷新时钟或 150m 冒充首次成熟，缺首次成熟时间诚实标 `ready_at="UNKNOWN", mature=False, complete=False`；内容 SHA 签名幂等、改分保留旧版追加新版、主盘失败自动降级 spool）。
  - `code/app/cloud_scheduler.py` 补齐每 5 分钟到期任务后的 `_m06_sidecar("maintenance")`（10s 子进程超时、无内存队列依赖、调用 `replay_archive_spool` 与 `seal_archive_run`、dry-run 绝不触发）。
  - `tests/test_v4_m06_hotpath_wiring.py` 补齐幂等、spool 降级与独立 `python -I -B` 进程重启恢复、部分失败隔离与默认 OFF 零副作用测试。
- **新候选 Live release 签发与 10 模型冷加载全选单 A/A（零重训，不覆盖旧冻结包）**：
  - 共享原冻结 `model_asset_id = ed9d32191043b758...`，绑定最新 `products/policy.py`（`SHA256: e8f053c151c29046...`），新签发 `release_live_p11_g060_v2.json`（`id: f011372c0bd13e5c...`）与 `release_live_p19_g060_v2.json`（`id: e53f6c88e3ffa1b3...`），均通过官方 `verification.v4_inference_bundle.load_candidate_lane` 验签。
  - 真实 Live Dev 末 30 销售日（`11,194` 行 / `280` 场，零 `2026-27`）独立二次冷加载 10 模型 + `select_v4_online` 选单（`115` 单）：非法概率质量 `0.0`、最大概率差 `0.0`、最大 `ev_unit` 差 `0.0`、逐行选单键与波次收据完全一致（**`PASS_ZERO_DRIFT`**）。
  - **Schema 边界与基线新发现（Dot Track 3 只读核验）**：① `verification/v4_inference_bundle.py:169-192` 当前仅认证 `P11/P19 + prior_mature_windows(lookback=12)`，未来若要将 `expanding` 或探索性 `q50_hard8` 纳入正式 release schema 须经审批更新加载器合同；② `code/app/release/lane_pointers.py:205-230`（尤其 `:222`）在回滚合法 `EMPTY` 版本时硬编码写入 `READY`，后续隔离回滚签收前须先修复该状态忠实性缺口。
- **非生产私库与 2C2G 隔离验收准备**：完整只读前置检查命令、防误写生产私库保护点（`publish_to_modelscope.py:1710-1726,2007-2031` 仅校 `Visibility=1`，须独立测试账号/IAM + 显式 `APPROVED_SHADOW_ID != DENIED_SERVING_ID`）、独立消费者 `/api/feed?force=1` 强刷验签与 `MemoryHigh=1400M / CPUQuota=170% / Nice=10` 等价 2C2G 跨波压测方案已固化至 `artifacts/v4_last_mile/supplement/dot_supp_reply.md`。

---

## 11. 最终合同一致性验收（A1–A5，2026-12-26，`8e32e74` + 本机复算）

机器产物位于 `artifacts/v4_last_mile/contract_audit/`（`a2_corrected_overlap_summary.json`、`a2_corrected_overlap_risk.csv`、`dot_final_reply.md`）。

### 11.1 A1 研究—算子—Release 三层合同五维核验与 Agent B 接口契约

> **边界声明**：§10.4 的 `115` 单冷加载 A/A 仅证明冻结权重加载与同次算子复现确定性，**绝不代替** 31 窗研究脚本、公共算子与正式 loader 三者逐行策略等价性；三层统一逐行 A/A 当前处于 **`BLOCKED_WAITING_AGENT_B_STAT_UNIT_RULING`**，等待平行 `V34-H2H Agent`（Agent B）完成统计单位裁决后，将获批口径显式写入唯一策略合同与新版 Release Schema（不依赖调用方隐式预聚合、不新增第二套选择器、不覆盖旧 Release）。

| 合同维度 | 研究脚本（Track DS / §10） | 公共算子（`products/policy.py`） | 正式 Release Loader（`verification/v4_inference_bundle.py`） | 一致性状态 |
| --- | --- | --- | --- | --- |
| 1. 历史范围 | `expanding`（全前缀） | `history_days=None`（`expanding`）或自然天数，非 12 个成熟窗 | `:169-182` 仅认 `P11/P19` + `prior_mature_windows(lookback=12)` + `warmup` | **不一致**（待新版 Schema 显式签入 `history_scope`） |
| 2. 历史统计单位 | 每波每场最佳（`match_id` Top1） | `:1007-1020,1059-1069` 默认全部合格历史机会行；仅当波选单才同场去重 | `:169-173` 无历史统计单位字段 | **核心分歧**（待 Agent B 裁决后显式签入 `history_unit`） |
| 3. EV 门槛 | `ev_unit > 0.02` 入历史且 `> threshold` 选单 | `:1007` 历史 `ev_unit > 0`；`:1088` 选单 `ev_unit > ev_min(0.02)` 且 `>= threshold` | `:171-180` 只签选单 `ev_min=0.02`/`>` 与 `q25_comparison`，未签历史底限 | **不一致**（须分离 `history_ev_floor` 与 `ev_min`） |
| 4. 成熟条件 | `mature_only`（`label_available_at < decision_at`，含 150m 地板）；`prior_waves` 仅对照 | `:1000-1019` 默认 `mature_only`（含 `label>=kickoff` 与 `kickoff+150m<at`）；`prior_waves` 仅对照 | `:178-182` 仅窗级命名，未绑定逐行成熟规则 | **待显式绑定**（正式合同锁定 `mature_only`） |
| 5. 水门、合法池与去重序 | `ALL20`、`legal_mask>0`、Early `g0.70`/Live `g0.60`、每场 Top1 排序 | `:929-976,1083-1109` 校验时间/键/有限 EV，无内建水门/ALL20 硬验；选单按 `ev desc, match_id asc, opportunity_key asc` | `:171-192` 验 `water_min`、`tie_break` 格式与 `implementation_sha256`，不执行筛序 | **待显式绑定**（签入 `pool_rule_id` 与完整筛序） |

- **与 Agent B（`V34-H2H Agent`）的显式交接接口草案**：
  - 待 Agent B 输出「`opportunity_row` vs `wave_fixture_best`」及「`history_ev_floor`（`0` vs `0.02`）与 Top1/成熟先后顺序」的裁决结论后，在唯一公共算子 `select_v4_online` 与新版 `v4_inference_bundle.py` Release Schema 中显式新增最小受控字段：`history_scope`（`expanding` | `prior_mature_windows`）、`history_unit`（`opportunity_row` | `wave_fixture_best`）、`history_ev_floor`、`history_maturity`（正式仅 `mature_only`）、`q_quantile`、`pool_rule_id`；
  - 严禁依赖调用方隐式预聚合，旧 Release 继续保留匹配旧 Schema/SHA（零覆盖），并随后执行「研究脚本—公共算子—正式 loader」三者 31 窗全池逐行 A/A。

### 11.2 A3 `EMPTY` 回滚忠实性修复（`8e32e74`）

- 在 `code/app/release/lane_pointers.py:207-240` 修复 `rollback_lane` 硬编码 `"READY"` 的缺口：新增防路径穿越校验，严格核对目标不可变 release 的 `lane`、`release_id`、`status in ("READY", "EMPTY")`、有效 UTC `committed_at_utc` 与 64 位十六进制 `artifact_sha256`，非法记录一律 fail-closed 抛 `ValueError` 且不写指针；合法目标忠实恢复 `rel_doc["status"]`。
- 在 `tests/test_v4_shadow_and_rollback_contract.py` 新增 17 项参数化隔离测试，覆盖 `READY` / `EMPTY` 回滚、同目标连续重复回滚、CAS `expected_rev` 冲突、目标不存在、跨线隔离（其余四线含 `STALE` 线零改动）、不可变原件零修改及 15 类非法目标记录拒收（仅 V4 分支，未触碰生产指针，属 `UNIT_PASS` 而非远端实机回滚通过）。

### 11.3 剩余阻断项、用户审批项与下一阶段唯一行动清单

1. **与 Agent B 接口（阻塞 A1 三者逐行 A/A）**：等待平行 `V34-H2H Agent` 完成统计单位与历史 EV 底限裁决后，将获批口径显式写入 `products/policy.py` 与新版 `v4_inference_bundle.py` Schema，并执行研究脚本—公共算子—正式 loader 三者 31 窗逐行 A/A。
2. **用户审批项 1（Early 数据合同）**：Early 6 列保持 `HOLD`，等待在方案 A（删 4 个 FIFA 聚合列）与方案 B（删全 6 列）统一训练矩阵间审批（6 窗 `60 fits` / 31 窗 `310 fits`），或显式接受现行合同。
3. **用户审批项 2（真实隔离验收授权）**：提供非生产 ModelScope 私库授权、五时间戳业务容忍窗口与 2C2G 隔离环境实测授权；正式 Shadow 与 Champion 晋级继续 **`HOLD`**。
4. **保持既有研究与工程边界（A4）**：`q25 Cap5` 保留为研究基准；`q50 Cap5` 与 `q50 Cap8` 均保留为探索性候选，不自动晋级。

---

## 12. 决策合同终态收敛与 Early As-Of 闭环（2026-12-27）

轻量化远端审查包已归档至 `research/experiments/EXP-V4-DECISION-CONTRACT/receipts/`（9 文件，`105,988 B`）与 `research/experiments/EXP-V4-EARLY-ASOF/receipts/`（3 文件，`18,209 B`）。

### 12.1 A1/A2 正式主合同裁决与双水门解耦（严格 `mature_only`）

- **A1 统计总体裁决**：单场合法机会数在 `10–40` 行间变化（`4.0×`）；`opportunity_row` 使历史样本膨胀 `13.7×–17.5×` 并把 `q25` 压低至 `0.028–0.046` 导致门槛退化。正式主合同批准 **`wave_fixture_best` + `history_ev_floor=0.02` + `mature_only` + `expanding` + `q_quantile=0.25` + `pool_rule_id=ALL20_LEGAL`**（`opportunity_row` 仅保留作显式研究对照，不隐式回退）。在 `wave_fixture_best` 下 `history_ev_floor=0.02` 与 `0` 在 31 窗双轨实测等价，不宣称 `0.02` 普遍最优。
- **A2 双水门解耦复核**：Live 严格 `mature_only` 2×2×2 正交分解精确闭合 `-42.97w`（纯直筛 `+30.68w`、`q25` 阈值下移 `-57.91w`、容量 DiD `-15.38w`、三阶耦合 `-0.36w`），证实高水门下移 `q25` 门槛是 `g0.76` 崩塌头号主因（相对 `g0.76_self` 增厚 `+58.28w`，95% CI `[+23.27w, +96.06w]`）。但 `g0.76 + locked_g060_q25 + Cap5`（`1,659` 单 / `+273.0u / +117.68w`）相对 `g0.60` 基准（`1,849` 单 / `+326.5u / +102.37w`）全期净差 `+15.30w` 的 7 日块 Bootstrap 95% CI **`[-45.14w, +79.69w]` 跨零**，且正增益主要集中于 `2024-25` 单季（`+22.42w` vs `23-24 -4.66w`、`25-26 -2.46w`），维持探索性诊断不晋级。

### 12.2 A3/A4 三层 31 窗逐行 A/A 与 A5 稳定接口

- **唯一权威算子与 v2 Schema**：`products/policy.py:select_v4_online` 显式落地双水门独立池、权威 5 步顺序（合法性/历史水门 → 严格成熟与时钟冲突 fail-closed → 历史底限 → 每波每场 Top1 → 分位数）、模型身份隔离与逐波收据；`verification/v4_inference_bundle.py` 新增 `schema_version="v2_decision_contract"` 严格 22 字段验签与 `strategy_recipe_to_online_kwargs`（旧 v1 保留追溯，不覆盖旧 Release）。
- **层次 A（冻结 31 窗 Dev OOF 三层逐行等价，`PASS_ZERO_DRIFT`）**：Early `g0.70`（`547` 波 / `1,841` 单）、Live `g0.60`（`3,190` 波 / `1,849` 单）、Live 解耦 `g0.76/hist=0.60`（`3,190` 波 / `1,659` 单）及新签发 `release_live_p19_g060_v3_contract.json`（`e89c65ea...`）经 `load_candidate_lane` → `strategy_recipe_to_online_kwargs` → `select_v4_online` 与研究评估器逐行零差异（选单键、拒绝原因、历史样本数与 SHA、阈值最大差 `0.0`、概率/EV/Unit/实水最大差 `0.0`）；3,190 波双水门解耦不变量历史样本数/SHA/阈值差严格 `0`。
- **层次 B（10-model 冻结权重冷加载，`PASS_ZERO_DRIFT`）**：显式声明 31 窗历史逐窗权重不齐，不以层次 A 冒充完整层次 B；在末 30 销售日（`11,194` 行 / `153` 波 / `105` 单）对新 `v3_contract` Release 完成 10-model 冷加载 A/A，概率、EV、非法质量（`0.0`）与选单收据严格零漂移。
- **A5 接口与 A6/Early As-Of 同步**：Agent B 接口合同独立归档于 `20261226_v4_agent_b_research_interface.md`；`EARLY-ASOF-CONTRACT-CLOSURE` 独立归档于 `20261227_early_asof_contract_closure.md`（修复 5 列 19:00 因果重算与 128 键/22 场生存者偏差，旧 Early 底表标 `SUPERSEDED`，旧 Early OOF 仅作 `HISTORICAL_DIAGNOSTIC_ONLY`）。
