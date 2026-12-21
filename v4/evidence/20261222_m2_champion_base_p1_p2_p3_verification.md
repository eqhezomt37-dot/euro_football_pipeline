# M2 Champion Base 五线 P1/P2/P3 真数据验收与源头分账回执

日期：2026-12-22（基线提交 `8e72f9a`，分支 `refactor/v4-clean-architecture`）  
验收范围：本机只读真数据复刻（严禁修改 `main`、`active.json`、生产代码与 SQLite 主库；`python -B -u` 无缓存，显式 `int64`，单路线程 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`）。

## 1. 五线 P1 黄金账本复刻（100% 精确 0 误差）

原始回执：`output/v4/m2_p1_parity/big5_p1_summary.json`、`output/v4/m2_p1_parity/addons_p1_summary.json`。

| 产品线 | 独立配方 / 冻结输入 | 复刻实测结果（Dev 三季 `23/24–25/26`） | 历史黄金锚点 | 差值 |
| --- | --- | --- | --- | --- |
| Big5 Early | `F1_tree75` 36 窗冻结 RawOOF（182,688 行） | `714` 单 / 不败率 `65.55%` / 纯 `+166.00u`（纯 DD `9.00u`）/ 实水 `+91.531u`（实水 DD `10.417u`） | `714` / `65.55%` / `+166.0u` / `+91.53u` | `0`（`anchor_diff={}`） |
| Big5 Live | `F0_eq6` J1 代理 36 窗冻结 RawOOF（206,412 行） | `1,382` 单 / 不败率 `64.54%` / 纯 `+287.50u`（纯 DD `8.00u`）/ 实水 `+153.15u`（实水 DD `10.01u`） | `1,382` / `64.54%` / `+287.5u` / `+153.15u` / DD `10.01u` | `0`（`anchor_diff={}`） |
| WW | `55F` `F1_no_dead_xbm4__ens`（`denoise_oof.parquet`） | `263` 单 / 胜率 `71.48%` / `+18.46u`；V4 双报（172 活跃日）：命中日 `78.49%`、主稳健指标**净盈利日占比 `63.95%`** | `263` / `71.5%` / `+18.46u` | `0` |
| JC 2×1 | `55F` `F1_no_dead_xbm4__lin_avg`（Rule B 1000 元） | `85` 票 / 命中 `52.94%` / `+23,862.0` 元 / ROI `+28.07%` / 日回撤 `4,023.0` 元 | `85` / `52.9%` / `+23,862.0` 元 / `28.07%` / `4,023.0` 元 | `0` |
| ZC 任9/14 | `5F` 独立头 + `reselected_top50`（`1296` / `6144`） | `rj9` 四季 `186` 期中 `105`（`56.45%` / `227,238` 元）、三季纯 OOF `115/67`（`58.26%`）；`sfc14` 四季 `101/41`（`40.59%` / `587,574` 元）、三季纯 OOF `62/26`（`41.94%`） | `EXP-ZC-V33` 报告逐项一致 | `0` |

## 2. 五线 P2 训练复刻（底表 → 模型 → 预测，全线 `0.000e+00`）

原始回执：`output/v4/m2_p2_parity/big5_p2_smoke_1w.json`、`output/v4/m2_p2_parity/addons_zc_p2_parity.json`。

| 产品线 | 验证窗范围 | 校验列 / 样本规模 | 最大绝对误差 | 耗时 |
| --- | --- | --- | --- | --- |
| Big5 Early | 单窗冒烟 `2024-25_2024-09`（6 视角 × 6 族 × 2 seed） | 36 分量列，训练 `140,928` 行 / 验证 `4,740` 行 | `0.000e+00` | `92.5s` |
| Big5 Live J1 | 单窗冒烟 `2024-25_2024-09`（6 视角 × 6 族 × 2 seed + J1 抖动） | 36 分量列，训练 `142,420` 行 / 验证 `6,588` 行 | `0.000e+00` | `108.0s` |
| WW (`55F` `ens`) | 全量 Dev `31` 窗（Linear + LightGBM + CatBoost） | `5,247` 场 × 7 档 | `0.000e+00` | `72.8s`（与 JC 同跑） |
| JC (`55F` `lin_avg`) | 全量 Dev `31` 窗（L2 路径 `0.60/1.20/2.00`） | `5,247` 场 × 7 档 | `0.000e+00` | 同上 |
| ZC (`M1 V2_lin120`) | 全量 `36` 窗 | `5,854` 场 × `p_h/p_d/p_a` | `0.000e+00` | `2.9s` |

说明：Big5 双轨已完成代表窗（`2024-25_2024-09`）全 36 分量 `0.000e+00` 训练确定性复现 + 全 36 窗冻结 RawOOF P1 零误差闭环；未在夜间空耗 20+ 分钟重训剩余 35 窗已知冻结 RawOOF。

## 3. P3 源头审计与分账记录（`historical_parity` vs `causal_fixed`）

原始回执：`output/v4/m2_p3_parity/p3_source_audit.json`。

- **Int64 ID 安全**：`big5_early_ds`、`big5_live_ds`、`ww_jc_base_cache` 最大 `match_id = 4294921339`（超过 `2^31 - 1`），无负数溢出，全链路显式 `int64`。
- **`2026-27` 压测隔离**：`big5_early_ds` / `big5_live_ds` 含 `27,452` 行 `2026-27`、`ww_jc_base_cache` 含 `607` 行 `26/27`，Dev 复刻与 P2 训练中 `2026-27` 参与数严格为 `0`。
- **只读主库盘点**：`data/europe_football.sqlite3`（`4,062.68 MB`，38 表，`fixtures = 42,539`）、`data/jingcai_lottery.sqlite3`（`111.73 MB`，10 表，`jc_matches = 19,249`、`zc_issues = 836`）。
- **分账与诚实例外登记**：
  - `M0.08`（`KNOWN_EXCEPTION_LOGGED`）：历史 `ww_jc_base_cache` 的 `ready_ns - ko_ns` 恒为 `150.0` 分钟（`exact_150m_ratio = 1.0`），属历史 `floor_150min_proxy`。历史复刻账本（`historical_parity`）保持原貌不被反改；后续新 Research Base 与 M3 实验严格按 `causal_fixed` 独立记账。
  - `M0.06`（`OPEN_KNOWN_EXCEPTION`）：历史线上生产未归档全候选/资格/排序快照（`m0_06_prod_aa_full_candidate_archive_found = 0`）；`v4/production_aa_verifier.py` 拒绝从已选单倒推全候选，待 M4 真实影子/生产归档后补证。
