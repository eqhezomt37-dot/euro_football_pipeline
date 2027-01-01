# 下一代工程交接：V4 LAST-MILE 在线决策科学收官与生产工程闭环

这是 V4 当前进度的唯一入口；架构边界见[架构手册](../ARCHITECTURE.md)。上半场工程收敛、M2 五线历史复刻、Research Base v1 冻结、M3 全系列科研（首轮 12 格、Batch 1–4、M3-T/T2、M3-MIC、M3-FINAL-CONVERGENCE/VALIDATION、M3-S）及 **V4 LAST-MILE 在线决策科学终局研究与生产工程闭环**均已完成；当前处于 **M4 生产实机验收前准备阶段（非发布切流）**。
现役 V3.4、`main`（`6f711fa`）、`active.json` 和生产部署保持冻结；V3.4 历史运行状态查[归档交接](../../archive/HANDOFF_v34_legacy.md)。

## 当前最新进展（2027-01-01 · Stage 0 验收合入与全绿推送、仓外全自动 `v7` 流水线运行中、ECS 告警派查中）

- **Stage 0 工程修复与 31 窗底座全绿合入（`refactor/v4-clean-architecture @ 819b442`，已推送远端，主仓全量无缓存 FAST `2,441 passed / 0 failed`）**：
  - 独立验收并快进合入 Dot Max 提交 `3a28545`（12 文件，`+565/-124`），并补齐 3 处精准修补（`scripts/v4_clean_rebuild_6w.py:selected_window` 兼容单窗缺 `window_id`、`tests/test_p2_prematch_speed_e0.py` 对齐 `status` 列与 45 天回看左边界、`tests/test_architecture_health.py` 动态对齐 `len(DOCS)`）。
  - **已落地的核心工程闭环**：① 仅在 `v4.native_missing.v1` 下将 `season_round` 统一为成熟已赛轮次 `team_played_min + 1`（`1..38`，越界拒收，V3.4 `native_live=False` 零影响）；② `prediction/feature_transforms.py` 统一线上/线下裁剪、分箱、归零与按盘种冻结均值变换，`verification/live_cutover.py` 新增可选 LF 归一 `NUMERIC_CORE` 的 `code_sha256` 数值核心验签（老 54F 包无字段零影响）；③ 修复 **P1-1**（`products/policy.py:_reconcile_maturity` 仅在历史账归并 `NaT -> KO+150m` 合法成熟升级，拒绝一切分数/赛时/报价/冲突时间戳）与 **P1-2**（`W-SUN` 跨月跨年周限额先扣历史再截月）；④ 打通 `--windows all31,freeze --continuous-oof`（28 非空开发月连续时轴 OOF + 压力季隔离）；⑤ `scripts/v4_recipes.py` 新增显式 4 臂（`Slim38F_dyn3`、`M1a_split3_48m`、`Slim38F_D1_bin05`、`Slim38F_D2_zero_water`）并扩展 `±0.03` 水位抖动体检。
- **仓外零 AI 额度独立流水线正在自动推进（桌面黑框 `V4_OVERNIGHT_RUNNER`，产物目录 `D:\v4_local_runs\overnight_20270101\`）**：
  - 由 `D:\v4_local_runs\overnight_20270101\v4_overnight_runner.py` 脱离 AGY 进程树独立执行（`state.json` 已标记 `stage0=DONE`，实时日志 `runner.log`，阶段汇报自动追加至 `MORNING_REPORT.md`，已提前修复 `_stage2_post_audit` 适配 `base_hk`/`base_p_*` 列名）。
  - **自动串联 4 个阶段**：① **Stage 0.5（运行中）**：串行重建 `artifacts/v4_true_t20_native_strict7_v7/{dev,stress}` 与 `proxy7_v7/{dev,stress}`，4/4 `validate_builder` + `season_round == team_played_min + 1` + `wrong_1900_lock_count == 0` 验签，瘦身打包并同步 Kaggle 主力号 `xiao1129695` 私有集；② **Stage 1**：`strict7_v7` 上 9 臂 × 6 窗 + `freeze` × 2 种子补课波（双 Colab T4 专跑 XGBoost + Kaggle 5×4C CPU 专跑 LightGBM/CatBoost + 本地 2×4 自动补漏），按透明硬规则从新臂中选出 Top 1 与 `A0`、`Slim38F` 共同晋级；③ **Stage 2**：`strict7_v7` 上全 31 窗（28 活跃月）+ `freeze` × 5 种子正赛（`--continuous-oof`）+ 0 拟合 `EV+0.25·p_NB`、早/冬/春拆表、五态结算与 `(0.10, 0.20]` 角球影子审计；④ **Stage 3**：`proxy7_v7` 皇冠权重降权诊断（`1/0.5/0.25/0`），结束 `finally` 强制执行双 Colab `stop-all`。
- **ECS 告警只读排障进行中（`Dot → GPT-6.2 Astra Max`，任务 `D:\dot_bus\ecs_alert_diag_20270101\`）**：已于 `11:46` 签收开工，严格只读排查深圳 2C2G ECS 的 `systemd` / `journalctl` / `flock`、`run_status_*.json`、磁盘内存 OOM、SQLite 完整性及魔搭接口；待 `002_dot.ready` 落盘后由 AGY 验收并向 Owner 汇报根因与最小修复方案（严禁擅自写盘或重启）。
- **未完事项与后续待办清单（接手必看）**：
  - **P0（立即收菜）**：读取 `D:\dot_bus\ecs_alert_diag_20270101\002_dot.md`，核验 ECS 告警根因、业务影响与最小修复方案，待 Owner 拍板后处置。
  - **P1（核心实验验收与 V4 新 Baseline 定案）**：核查 `D:\v4_local_runs\overnight_20270101\{state.json,MORNING_REPORT.md,runner.log}` 与双 Colab `status all` 无残留；抽验 `strict7_v7` / `proxy7_v7` 4/4 验签及 Stage 1–3 全套结果（若有异常或漏格则局部续跑补齐）；按完整 15 列 `ALL 20` + 6 列 `observed_only` + `26-27` 只读（禁选型）+「底表 + 窗数 + 种子数」标签汇总，用权威 `_LiveReplay` 选单复核冠军臂早/冬/春与五态明细，请 Owner 拍板封定修好的 V4 新 Baseline，并同步刷新 `HANDOFF.md`、`FINDINGS.md` 及转发画图 AI。
  - **P2（第二波本地特征与可选消融，待 Baseline 立住后）**：在定案后的 31 窗新 Baseline 上以独立 sidecar（不破 `v7` 构表签名）评估本地新矿特征（`ct_prevxi_collision8`、传中成功率、进球-射正差、近场总球波动率、`euro_race_per_game` 等）及必要时的单列留一精简；若重测比赛等权（**P1-3**）须先均值归 1 并冻结先验。
  - **P3（M4 上线切流前准备，待 Owner 授权）**：为最终定案臂签发全新独立冻结包（显式写入 `feature_missing_contract`、`feature_transforms`、`center_means`、LF 归一 `code_sha256`），补齐 ECS 端 FIFA 自动同步脚本并完成隔离私库与 2C2G 干跑压测；未获明确批准前严禁触碰 `main`、`active.json` 与现役 V3.4 生产。
- **诚实分维状态**：Stage 0 P1 修复与 31 窗引擎合入 **`DONE / VERIFIED（819b442，2,441 passed）`**｜Stage 0.5–3 仓外独立流水线 **`RUNNING（Stage 0.5 建 strict7_v7/dev 中）`**｜ECS 告警只读排查 **`RUNNING（Dot Max 已签收）`**｜V4 新 Baseline 封板 / 第二波特征 / M4 冻结包与 2C2G 干跑 **`PENDING`**｜`main` / `active.json` / 现役 V3.4 生产 **`UNCHANGED（冻结不切流）`**。

## 历史进展（2026-12-31 · `strict7_v6` 第一波全 9 臂 2 种子 6 窗收官、Dot 满编专家团 P1 审计与异构拆族基础设施合入）

- **第一波全 9 臂 6 窗 + `freeze` 2 种子快筛收官（`strict7_v6 · 共同 6 窗 + 26-27 只读 · 2 种子快筛 [42, 2024]`，63/63 格 SHA-256 验签通过，产物 `D:\v4_local_runs\v6_6w_fast2s_merged\evaluation_grid\`）**：
  - **`Slim38F`（39F 保守瘦身）双账断层第一**：默认 `EV>0.10 · 纯单位期望` 下，全池 `ALL 20` 达 `235` 单 / 不败 **`68.51%`**（去走 `66.21%`）/ **`+71.5U`**（三季 `+26 / +31.5 / +14`）/ 回撤 **`4.0U`** / 实水 **`+43.34W (+18.44% ROI)`** / 连黑 `4/2d`（对比 `A0` 51F `65.96% / +64.0U / +35.71W`）；独立纯真盘 `observed_only` 达 `220` 单 / **`68.18%`** / **`+65.0U`** / **`+38.95W (+17.70% ROI)`**；`26-27` 只读 `140` 单 / `57.14%` / `+11U / -2.33W`（严禁选型）。
  - **0 拟合 4×5 策略网格再提纯**：`Slim38F · EV>0.10 · 期望+0.25×不败概率` 同单量 `235` 单升至 **`70.21%` / `+76.5U` / 回撤 `4.0U` / `+47.78W (+20.33%)`**（纯真盘 `220` 单 / `69.09% / +69.0U / +42.43W`）；`EV>0.08 · 期望+0.25×不败概率` 达全场最高 **`240` 单 / `70.42%` / `+79.5U` / 回撤 `4.0U` / `+49.97W (+20.82%)`**（纯真盘 `238` 单 / `69.33% / +75.5U / +46.63W`）。
  - **其余 8 臂分档定性**：`F_center` 全池次席且最低回撤 `3.0U`（`66.67% / +70.5U / +40.47W`，纯真盘 `+33.38W` 略弱）；`X49_no_xi_discipline` 纯真盘 `+39.15W` 且为唯一 `26-27` 实水正臂（`+2.91W`）；`P3_bucket_b04c` 全池 `+37.34W` 略胜 `A0` 但纯真盘 `+30.80W` 略弱；`R0_market_only` 纯真盘仅 `61.00% / +11.45W (4.75%)`，实锤非盘口特征贡献 `+7.18pp / +12.95pp ROI` 硬 Alpha；`Core26F`（`+19.25W`）过度裁切证伪；`F_plus_ready`（`+22.23W`）因混入残缺 `ppda`（750/1009）与错位自然周 `season_round` 证伪；`W1_match`（`+25.55W`）实锤混入未归一权重缩扁 8–31× 强正则。
- **Dot 满编专家团（`1 Ultra + 5 Max`）全栈只读审计（`AGY ACCEPTED`）实锤 3 条代码级 P1**：
  - **P1-1（V4 切流阻断）**：日内早波（`label_available_at=NaT`）与满 `KO+150m` 成熟历史在 `products/policy.py:1268-1285` 被判冲突抛 `ValueError`（6 窗 44 销售日 / 463 场晚波具备前置条件，V4 切流前必先修，不动现役 V3.4）；另 `Slim38F`（39F/裁剪 `±3`/缺失 `NaN`）须建独立新版本包，不可复用 54F 旧冻结包。
  - **P1-2（评估器周限额）**：`scripts/v4_clean_rebuild_6w.py:622,709-720` `daycap` 逐月重置周配额（仅影响 `weekly_max=6/8/11`，不影响无上限主表）。
  - **P1-3（权重混改）**：`W1/W2` 未做均值归 1，树叶门与正则相对有效样本量被放大 8–31 倍；后续重测比赛等权须先归一均值至 1 并冻结先验。
  - **88.5% 牌集中与第二波本地特征定案**：集中源自基础分 95 分位差异（球 `0.111`/角 `0.148`/牌 `0.255`）+ 同场 Top-1 + 60d Q70（中位 `0.246`），拒绝给角球硬配保底名额（顶替原单亏 `-20.23W`）；第二波新特征优先仅加 `ct_prevxi_collision8`（只吃历史完赛名单），淘汰早晚反号的 `st_corn_per_shot`。
- **训练与算力基础设施永久升级（`refactor/v4-clean-architecture @ 3981fa1`）**：合入跨种子树容器零差复用 + `--seeds` 2 种子快筛（`c68b10a`）与 `--families` / `--merge-families` 异构拆族合并推理（`3981fa1`，Colab T4 专跑 XGBoost、本机 + `xiao1129695` 5×4C CPU 专跑 LightGBM）；`AGENTS.md` 固化评估表必标「底表 + 窗数 + 种子数」与两栏守护看板规范。
- **底座回溯（2026-12-31 · 7 季 `v6` 终版底表签发与 10,729 场 ESPN 补齐，`f9b1f1d`，348 passed + 20 subtests）**：
  - **S1 + S2 安全简化已合入（`580ea8d`）**：9 个 AST 一致的亚洲盘结算叶子收口至 `infrastructure/settlement_leaves.py`（10,836 组穷举零差，保留双边导入与上层合同）；新增唯一纯数据研究配方表 `scripts/v4_recipes.py` 并去除 `old.d.b4` 四层套娃引用，贯通来源审计列。
  - **二轮深度排雷（`6.3-Astra` 只读深审 + Dot Ultra 专家团修复 `f9b1f1d`）与 2019–2025 ESPN 补抓**：
    - 补抓 `2019-20..2024-25` 五大联赛 **`10,729 / 10,729` 场（0 失败）** ESPN 完整球员统计进 `source_raw`（全 8 季 `13,211` 场 100% 命中 `foulsCommitted`/`yellowCards`），同时代码将缺失球员纪律统计由假常数 `0.9/0.18` 改为原生 `NaN`；补齐后 `live_xi_foul_dir` 7 季方差齐平（`0.83 vs 0.80`）且牌大盘单侧 `IC` 跃升至 **`+0.0391`（全表前三）**。
    - 统一关闭 V4 原生训练与线上的首发伤停扣除（消除 2019–2026-11 vs 2026-12 口径分裂，`out!=in` 严格为 0）；踢掉 `F1` 中的补采伤停 `tm_injury_lag1d_dir` 并加训练禁入硬拦截；修复 `B04_B` 半场让球中文 `"全场大小球"` 兜底 Bug、`F09` `0:0` 假进球与 302 场脏黄牌分品类安检、`luck_overperf` 统一进球口径（三市场尺度齐平且全正）、风险排序不改日容量、跨市场竞争增补可售池排名；收严线上 22 人 ESPN 首发/门将身份映射（现有 ESPN 快照 160/162 通过，7 季历史首发保留率 `99.95%` 零损失）；补全 13 个核心特征文件进入构表源码签名；放宽线上 `T-20` 采集容错窗（默认 `V4_LIVE_CAPTURE_EARLY/LATE_SEC=300` 保留真实时点与告警，未触碰冻结生产验签）。
  - **最终干净版 7 季双账 `v6` 底表已全量构建并通过 4/4 `validate_builder` 独立验签**（13 文件源码 SHA 全匹配、`clock_provenance_version=2`、`wrong_1900_lock_count=0`、`out!=in=0`）：
    - 严格账 `artifacts/v4_true_t20_native_strict7_v6/`：Dev `415,604` 行（SHA `be3cffc6e015`，`proxy=0`，`foul_sd=0.8332`）、Stress `28,110` 行（SHA `8298564b1afb`，`proxy=0`，`foul_sd=0.7990`）。
    - 代理账 `artifacts/v4_true_t20_native_proxy7_v6/`：Dev `443,586` 行（SHA `c72103e9c3d5`，`proxy=89,828`）、Stress `28,126` 行（SHA `dc4031c1eaa3`，`proxy=68`）。
  - **全 51F + 沉睡特征真实信号体检（剥离大小盘 `±1` 方向）**：发现 3 列 100% 重复三胞胎（`live_xi_overlap / unexpected_out / unexpected_in`）、15 列未中心化全正数特征在大小盘上假相关 `0.98–0.996`、2 列 30 倍小样本尖刺（`margin_sharpe / tgt_margin_sharpe`）、4 组高共线家族与 1 列僵尸列（`is_max100` 99.5% 为 0）；同时发现底表现成未入模强信号 `early_to_t20_water_delta`（四类盘口全正、牌 `+0.0326`）与 `ppda/box_touches/field_tilt`。待 Owner 最终确认特征阶梯（`R0 → Core26F → Slim38F → 51F + 去中心化 + 现成金矿`）后上云四路齐发 6 窗实验。
- **现役生产状态不变（绝不切流）**：`main`（`6f711fa`）、`active.json` 与现役 V3.4 继续稳守生产；原 2026-12-30 上午基于旧重构盘口得出的 `63.09% / +146.11W` 及“一刀切上线推进”结论**正式作废撤销**。
- **全新干净真 T-20 底表与 28 窗 + `freeze` 正式收齐（`refactor/v4-clean-architecture @ e29c50f`）**：
  - 数据清洗与底表重建闭环：彻底消除 19:00 误锁与缺失填 0（切为 `v4.native_missing.v1`），隔离 Bet365 半场球串线窗 `2024-10-07..2024-10-25`（`5d00639` / `a91ff6f`），签发全新干净真 T-20 底表 `artifacts/v4_true_t20_native_v1/{dev,stress}/rows.parquet`（Dev `252,652` 行 / Stress `28,110` 行）。
  - 主基线正式结果（`54F · 牌36m`，全池 `ALL 20`，产物 `artifacts/v4_t20_card_window_and_51f_v1/formal/evaluation/{all15,observed6,pressure_both}.csv`）：
    - **31 窗开发三季**：`1,175` 单 / **不败 `58.38%`** / **`+168.5U`** / **实水 `+34.84W (+2.97%)`**（纯真盘 `+27.21W`）；牌头 36 个月滚动窗显著优于 4 季全量（`+28.80W`）。
    - **共同 6 窗（初筛尺子）**：`54F · 牌36m` `261` 单 / **不败 `63.60%`** / **`+56.5U`** / **实水 `+23.73W (+9.09%)`**；`51F · 牌36m`（删 3 个 `live_form_*` 阵型特征）`265` 单 / **不败 `64.15%`** / **`+61.5U`** / **实水 `+27.08W (+10.22%)`**（待补全 31 窗验证）。
    - **`26-27` 只读体检（严禁用于选型或否决）**：`54F · 牌36m` `140` 单 / `51.43%` / `+1.5U / -10.42W`（`goal` 27 单占 `-9.69W`，`20–60m` 真临场 `44.7% / -8.10W`）；同底表冻结 V3.4（`<2026-07-01`）达 `97` 单 / **`64.9%`** / **`+19.5U`** / **`+9.49W (+9.79%)`**（`observed_only` `50` 单 / `66.0%` / `+4.35W`）。
- **当前并行推进的 3 条主线（2026-12-31 上午最新状态）**：
  - **主线 1（路线 1：收盘训练 + `0.008` 反对称微扰 6 窗四臂 24 fits）**：**已全量跑完并双双证伪淘汰**（`artifacts/v4_t20_jitter_close_6w_v1/evaluation/`），不再扩 31 窗。
  - **主线 2（全新干净真 T-20 底表 V3.4 新基线，已合入 `refactor/v4-clean-architecture @ 591bc48`）**：**已全量跑完 6 窗 + `freeze` 7/7 窗并通过 14 项离线单测**（产物 `artifacts/v34_true_t20_baseline_6w_v1/formal/evaluation/{all15,observed6}.csv`）：
    - **共同 6 窗（全池 `ALL 20`）**：V3.4 原生 `244` 单 / 不败 `61.48%`（去走 `58.59%`）/ `+38.50U` / 回撤 `6.00U` / 实水 `+15.11W (+6.19%)`（纯真盘 `159` 单 / `64.78%` / `+33.00U` / `+17.55W`）；同底表 V4 `54F · 牌36m` 以 `261` 单 / **`63.60%`** / **`+56.50U`** / 回撤 **`3.00U`** / **`+23.73W (+9.09%)`** 全面领先（纯真盘 `+23.40W`）。
    - **`26-27` 只读体检**：同底表原生重训 V3.4 为 `87` 单 / `59.77%` / `+6.5U / -1.08W`（实水转微负）。
  - **主线 3（底表与模型底座全链路 P0 只读扫雷）**：**已完成（`0 P0`，底表可信、B04_B 底座与冻结推理无硬 Bug，无需返工）**；记录 3 项 P1 分布观察（`25-26` `corner/model_derived` 覆蓋仅 `280` 场、`live_form_chg_dir` 零值率 `90.25%→56.29%`、`continuity_w_dir / xm_hcap_cor_dir` 缺失率跨期下降）。
  - **主线 4（`51F` 开发季全 31 窗补跑，已全量收齐验签，产物 `artifacts/v4_t20_card_window_and_51f_v1/formal_51f_31w/evaluation/{all15,observed6,pressure_both}.csv`）**：补齐全部 22 个缺失窗（308 fits）并通过 0 拟合验签汇总（`align_narrow` 跳过展示列 `quote_timing` 且保留全部核心合同/赔率/标签严格校验，21 测全绿）。**`51F`（删 3 个 `live_form_*` 阵型特征）在开发三季全 31 窗全面胜出 `54F`**：
    - **全池 `ALL 20` 31 窗**：`1,168` 单（周均 `11.45`）/ 分季纯 U **`+84 / +57.5 / +43.5`**（三季全胜）/ 不败 **`59.16%`**（`+0.78pp`，去走 `58.38%`）/ **`+185.00U`**（`+16.50U`）/ 回撤 **`10.50U`**（`-2.00U`）/ 实水 **`+49.12W (+4.21%)`**（`+14.28W`）/ 连黑连亏日 **`5 / 3d`**（对比 `54F` `1,175` 单 / `58.38%` / `+168.50U` / 回撤 `12.50U` / `+34.84W` / `6 / 4d`）。
    - **纯真盘 `observed_only` 31 窗**：`1,154` 单 / 不败 **`59.53%`**（`+0.73pp`）/ **`+182.00U`**（`+20.00U`）/ 实水 **`+46.40W (+4.02%)`**（`+19.19W`，对比 `54F` `+27.21W`）。
    - **共同 6 窗三方同台（全池 `ALL 20`）**：`51F` **`264` 单 / `64.39%` / `+62.00U` / 回撤 `3.00U` / `+27.71W (+10.50%)`**（纯真盘 `+26.00W`）> `54F` `261` 单 / `63.60%` / `+56.50U` / `+23.73W` > 同底表 V3.4 原生 `244` 单 / `61.48%` / `+38.50U` / `+15.11W`。
    - **`26-27` 只读体检（严禁用于选型或否决）**：`51F` `143` 单 / `50.35%` / `-4.00U / -16.18W`（纯真盘 `132` 单 / `53.03%` / `+2.50U / -10.07W`）；与 `54F`（`-10.42W`）、同底表重训 V3.4（`-1.08W`）一致呈现压力季走弱，进一步说明 `26-27` 瓶颈在出单量/选单门槛与牌头收缩而非阵型特征。
  - **运维小修（2026-12-31 上午）**：ECS 已通过 `_SUPPRESSED_PICKS` 下架 `2026-12-30` 水晶宫 vs 伯恩茅斯（`704090840`）bug 单并热修 `fixture_count` 累计显示（`12-30` 已恢复 `7` 场）；本机与 ECS `2104126602` 事件流已对齐；`scripts/sync_ecs.py` 已过滤赛后修订类表噪音告警邮件（12 测全绿）；已清理 `D:\dot_bus\` 下 8 个 `12-30` 残留 worktree 及双 Kaggle 17 个历史老实验数据集。
- **待定线索（半成品草稿区，研究透后升级入 [FINDINGS.md](../FINDINGS.md)）**：
  - **Owner 已拍板锁定 V4 临场候选新底座与极简常量（2026-12-31，停止选单扫格）**：正式锁定 **`51F · 牌36m`（`alpha=0`，淘汰 `CardSmooth` 收缩）+ 方案 B 极简选单常量 `ev > 0.10 / hk >= 0.70 / 60d q70 / 动态 30% Cap`**（开发 31 窗全池 `ALL 20`：`1,136` 单 / 不败 `59.33%` / `+184.50U` / 回撤 `8.50U` / 连黑 `5 / 3d` / 实水 `+52.05W (+4.58%)`；纯真盘护栏 `1,062` 单 / `59.60%` / `+47.78W (+4.50%)`；完整对比见 `artifacts/v4_51f_cardsmooth_gate_31w_v1/`）。下一步待 Owner 确认直接推进 V4 线上推理与 ECS 实机干跑验收，还是并行扩展其他纯预测线；`main` / `active.json` / 现役 V3.4 生产保持冻结不切流。
- **诚实分维状态**：干净 7 季 `v6` 底表与 348 测底座 **`DONE / VERIFIED`**｜第一波全 9 臂 6 窗 2 种子快筛与 4×5 策略网格 **`DONE / VERIFIED（Slim38F 胜出）`**｜Dot 满编专家团全栈 P1 审计 **`AGY ACCEPTED（3 P1 待修）`**｜异构拆族 `--families` / `--merge-families` **`MERGED`**｜正式 5 种子 × 31 窗冠军终验与 P1-1/P1-2 工程修复 **`READY（待 Owner 拍板 A/B/C 推进顺序）`**｜`main` / `active.json` / 现役 V3.4 生产 **`UNCHANGED（冻结不切流）`**。

## 历史记录（2026-12-30 上午 · 旧重构盘口结论已作废，仅留档溯源）

- **V4 临场极简底座正式封板（彻底停止模型微调）**：统一以全池 `ALL_20` 为唯一主基准（`observed_only` 仅 1 行护栏，`2026-27` 只读同表直出且严禁选型）。第三波唯一苗头——联合损失 `(CE5 + CE_nonloss)/2` 6 窗终验彻底证伪（`232` 单 / `66.81%` [`-2.04pp`, 95% CI `[-6.07, -0.04]`] / `+64.0U` / 实水 `+34.81W` [`-12.23W`]，纯真盘护栏亦走弱），正式锁定现行 V4 极简底座（同底表 31 窗 LGBM+XGB 双树 + 牌残差专头 `C_resid_reg_xgb` + 0 拟合双边镜像 + 锁死 4 常数 `ev>0.06 / hk>=0.70 / 60天q70 / 动态30% Cap`）：
  - **31 窗开发三季**：`1,322` 单（周均 `11.7`）/ 不败 **`63.09%`** / **`+298.0U`** / 回撤 **`7.0U`** / 实水 **`+146.11W`（`+11.05%`）**（纯真盘护栏 `1,326 / 61.76% / +103.31W`）。
  - **共同 6 窗正面完胜现役 V3.4**：V4 **`244` 单 / `68.85%` / `+78.5U` / 回撤 `3.0U` / `+47.04W`（`+19.28%`）** vs V3.4 原生 `64.17% / +50.5U / 回撤 7.0U / +25.50W`。
  - **`2026-27` 只读压力季**：`165` 单 / `59.39%` / `+17.0U` / `+0.71W`。
- **Wave 1–3 全部探索已收官（详见 [FINDINGS.md](../FINDINGS.md)）**：CatBoost 三连证伪、6 项后处理微调见顶、联合损失 6 窗显著为负；WW/JC/ZC 维持 V3.4；P0+P1 本地数据补齐 5/5 跑通（刷新至 `2026-12-30`）；特征覆盖率红线（禁拿 `!= 0` 替代 `has_*_mask`）已写入 [AGENTS.md](../../../AGENTS.md)。
- **当前并行执行主线（2026-12-30）**：
  - **主线 A（一刀切上线准备，不跑 Shadow）**：Owner 拍板验清后直接切换 `active.json` 顶替 V3.4（保留一键回滚）；正将 V4 临场推理 + 全量 20 池双边报价/首发/裁判原始落盘接进 ECS 调度，本机干跑验绿后切流。
  - **独立扩展 B（五小 7 联赛，不卡五大主线）**：Owner 已授权「历史 T-20 截断代理口径」，`dot/v4-m2-proxy-t20-20261230 @ 3d12a74`（37 测全绿 + 240 场含德乙真实小样通过）已验收，正后台构建全量 7 联赛 54F 代理底表（`artifacts/v4_m2_t20/m2_live_t20_proxy_54f.parquet`），完成后直推 Kaggle/Colab 跑三臂；欧战绝不排除，后续按真 54 列单独评估。
- **诚实分维状态**：V4 临场极简底座 **`FROZEN（正式封板）`**｜Wave 1–3 探索与联合损失终验 **`DONE / VERIFIED`**｜ECS 一刀切上线接入 **`IN_PROGRESS`**｜五小 7 联赛全量代理构表 **`RUNNING`**｜`main` / `active.json` / 生产部署 **`UNCHANGED`**。

## 历史进展（2026-12-29 · V4 牌市场追赶研究 `v4_cards_catchup_20261228` 阶段收官）

- **唯一评价标尺已固化（2026-12-28 Owner 拍板，详见 [模型评估与实验规范 §1](../../模型评估与实验规范.md#1-核心考核北极星与双口径)）**：V4 追赶实验统一采用双层标尺——先过**一票否决硬护栏**（水位下限防刷低水 + 实盘真盘口模拟实水 `W > 0` + 严格 `T-20` 零泄漏与零接触 `2026-27` + 合法五态概率质量 `0.0000`），再按**不败率（赢 + 走水）与累计纯 `U` 并列第一**并绑定连黑、日净值回撤与 7 日块 95% CI 评优（竞彩仍按实赔实水）；所有模型/策略对比统一输出 §2.4 标准 15 列精简表。
- **核心架构突破：全 31 窗牌市场「线性平滑先验 + 正则残差树」单挑反超 V3.4（分支 `dot/v4-cards-decomp-20261228`，本地产物 `artifacts/v4_cards_catchup/resid_dual_31w_v1/`）**：
  - **六窗消融止损 + 31 窗放量验证**：6 窗消融淘汰 `Tanh` 有界输入（机制 A）、裁判样条（机制 B）与固定对数修正减半（Brier 变差 `+0.003954`）；仅保留**机制 C（`CardSmooth` 严格时序前向 OOF 先验 + 强正则残差树）**扩至全 31 窗（严格 `T-20`、40,458 行、非法概率质量 `0.0000`）。
  - **牌市场单挑反超 V3.4（实盘 `observed` 等量 Top519）**：`C_resid_reg_xgb` 达不败 **`65.32%`**（去走胜率 **`63.93%`**）、**`+139.0 U`**（超 V3.4 `L-TT-S` `+127.0 U` 达 `+12.0 U`）、实水 **`+62.23 W`**（超 V3.4 `+54.00 W` 达 `+8.23 W`，ROI `11.99%`）、日回撤 `7.0 U / 7.85 W`（V3.4 为 `8.0 U / 13.73 W`）、3 季全正（`+59 / +43 / +37 U`）；`C_resid_dual`（LGBM+XGB）达 `64.74% / +130.0 U / +56.58 W`、最低实水回撤 `7.33 W`。
  - **Codex CLI 独立背靠背零误差验签（`gpt-6.2-sol`，100% 只读）**：核验全 31 外折 + 62 内折 `0` 泄漏、`0.0000` 非法质量，独立重训 3 跨季代表窗（`2023-09 / 2025-02 / 2025-11`）最大绝对误差严格 **`0.0`**，15 列口径完全吻合；同步提示 7 日块 95% CI 相对 `L-TT-S` 仍跨零，且须经真实逐波水门策略复验。
- **全市场 31 窗 15 列反超 + 角球残差证伪（`artifacts/v4_cards_catchup/corner_resid_dual_31w_v1/`）**：
  - **全市场等量 Top538（实盘 `observed`，113 活跃周，仅替换牌头、球/角沿用 `D-Live`）**：`V4 牌换双树 (LGBM+XGB)` 达 `64.13%` 不败 / **`+131.5 U`** / **`+58.66 W`** / ROI `10.90%` / 回撤 **`5.0 U / 6.10 W`**（实水回撤比 V3.4 `14.15 W` 降 **57%**，最长连亏日 `3` 天）；`V4 牌换单树 (XGB)` 达 `63.94% / +129.5 U / +57.63 W / 6.33 W DD`，双双反超 V3.4（`+129.5 U / +53.61 W / 14.15 W DD`）与原 V4 `D-Live`（`+112.5 U / +44.79 W`）。
  - **角球 31 窗残差证伪（果断止损）**：将同类「线性平滑 + 残差树」迁至角球全 31 窗全面跑输原 `D-Live`（`CornerSmooth -17.70 W`、`C_resid_reg +7.48 W`、`C_resid_reg_xgb +4.45 W`、`C_resid_dual +1.40 W` vs `D-Live +96.0 U / +36.50 W`），**正式淘汰角球残差，锁定最佳组合：牌 = 新残差头，球与角 = 原 `D-Live` 双树**。
- **全 36 组真实逐波在线策略 15 列回放 + 20× 双层工程加速（`artifacts/v4_cards_catchup/online_policy_replay_31w_v1/`）**：
  - **双层无损提速（15.6 分钟 → 45.8 秒，20×）**：为 `products/policy.py:select_v4_online` 新增可选 `include_wave_receipts=False` 纯 NumPy 逐波快速通道（默认 `True` 零改动，39 项测试全绿，快慢两版与原 `D-Live` 1,849 单老回执 `0.0` 逐单一致），配合 `scripts/v4_fullmarket_online_replay.py` 6 进程多核并行，全 36 组（3 底座 × 3 水门 `0.60/0.70/0.76` × 2 配方 `P19/P11` × 2 池 `all/observed_only`）45.8 秒跑完。
  - **逐波自然选单核心结论（`C_resid_reg_xgb` 明确胜出 `C_resid_dual`）**：
    - **全池 `P19 · 0.70`（创全场最高实水与 ROI）**：`C_resid_reg_xgb` 达 **`60.76%` 不败 / `+306.5 U` / `+103.89 W` / ROI `5.73%` / 回撤 `11.5 U / 18.60 W`**（对比原 `D-Live` `59.21% / +279.5 U / +77.09 W`，**+1.55pp / +27.0 U / +26.80 W**）；其中真盘口子账（1,192 单）达 **`60.91% / +193.0 U / +56.26 W`**（vs `D-Live` `+157.5 U / +29.23 W`，实水近乎翻倍）。
    - **全池 `P19 · 0.60`**：总账 `C_resid_reg_xgb` `+312.5 U / +95.26 W` 略低于 `D-Live` `+326.5 U / +102.37 W`（因牌占比升至 46% 挤出约 100 单高收益推导盘），但**真盘口子账反超 `+26.0 U / +15.90 W`**（`61.11% / +188.0 U / +50.35 W` vs `60.28% / +162.0 U / +34.45 W`，回撤 `12.0 U` vs `19.5 U`）。
    - **纯实盘真报价池 `observed_only`（0 推导盘）**：`C_resid_reg_xgb` 在 `0.60` 与 `0.70` 全线碾压 `D-Live`——`P19 · 0.60` **`59.88% / +232.0 U / +29.49 W`**（vs `58.78% / +214.0 U / +11.11 W`），**`P11 · 0.60` 直接将原版实水由 `-2.30 W` 救正至 `+33.48 W`（纯 U `+184.0` vs `+144.5`，不败率 `+2.22pp`）**；仅在 `0.76` 高水门上 `C_resid_reg_xgb` 略弱于 `D-Live`（`+159.0 U / +12.14 W` vs `+180.5 U / +26.46 W`）。
  - **跨市场尺度对齐（0-fit，不设为默认）与 `0.76` 高水门归因**：`scripts/v4_cards_scale_align.py` 将全池 `P19 · 0.60` 救回至 `60.67% / +325.5 U / +103.55 W`（牌占比 `46.0% → 38.6%`），但打坏全池 `P19 · 0.70`（`+103.89 → +76.38 W`，`-27.51 W`），故不设为默认；`scripts/v4_cards_076_evidence.py` 证实 `0.76` 高水门跌幅 81% 来自牌市场且完全由 `2024-25` 单季波动（`-38.5 U / -35.05 W`）造成，`23-24 / 25-26` 两季仍胜过 `D-Live`，不针对 `0.76` 重训。
- **`2026-27` 牌盘口倒挂压力体检、V3.4 同台验证与 Owner 新拍板（`artifacts/v4_cards_catchup/full_template_v34_v4_v1/`）**：
  - **盘口倒挂实锤**：`2026-27`（600 场）全场牌均盘由 Dev 均值 `4.33` 下移 `-0.39` 档至 `3.94`（踢够 4 场的 409 场实发 `4.22` vs 均盘 `3.96`，盘口低于实际发牌 `-0.26` 张）；只读复核 ECS 现役 V3.4 实盘 26 单中 23 单（88.5%）单边死压小牌（不败率 `39.1%`，角球 3 单 `66.7%` 正常）。
  - **`2026-27` 604 场等量前 10% 正面单挑（均冻结于 `< 2026-07-01`，非法概率质量 `0.0000`）**：纯真盘牌市场（60 单）上 **`C_resid_reg_xgb` 达 `61.67% / +7.0 U / +0.65 W`**（全场唯一实水正盈利，较原双树 `D-Live` `46.67% / -7.0 U / -12.25 W` 暴涨 `+15.0pp / +12.90 W`，且反超冻结老 V3.4 `58.33% / +3.0 U / -2.75 W`）；纯真盘全市场（61 单）上 **`C_resid_reg_xgb` 达 `63.93% / +9.5 U / +2.75 W`** 全场第一（`D-Live +2.23 W`，老 V3.4 `-2.21 W`）。
  - **核心瓶颈转向“收紧 V4 选单门槛”**：冻结老 V3.4 原生高门槛在 `26-27` 仅出 `76` 单（`+14.0 U / +6.24 W`），而 V4 现行 `q25 + Cap 5` 在盘口变紧年份硬凑出 `191~196` 单，把原双树 `D-Live` 实水拖入负值（`-4.33 W ~ -22.44 W`，仅纯真盘 `P11 · 0.76` 为正 `+1.05 W`）；下一步优先在开发三季做 0-fit 选单收紧快筛（提高最低期望边际、`q25 → q10~q15`、滚动窗口对比）并补齐 `C_resid_reg_xgb` 31 窗逐行底稿以填满 15 列均水与本季自然选单。
  - **2026-12-29 Owner 已拍板规则（同步生效）**：① 评价表升级为新版 15 列（新增分季纯 U、均水、连黑/连亏日合并、`26-27 (单数 · 纯U / 实水W)`，附 4 季拆解表）；② **`2026-27` 允许随时只读体检**，严禁参与训练、校准、调参或选型；③ **Early 线锁定 43 特征基座**——保留 FIFA 4 列（上线前为 ECS 补自动同步脚本）+ 保留教练/阵容连续性 2 列（不折腾比赛当天换帅 0.02% 极小边角）。
  - **诚实分维状态**：牌残差 31 窗验证、`26-27` 等量压力体检与 14 提交合入 `refactor/v4-clean-architecture` **`DONE / VERIFIED`**｜尺度对齐默认化 / 角球残差 / 固定减半 / 样条 / Tanh **`STOPPED`**｜下步主攻（V4 Live 选单门槛收紧 + 补 31 窗逐行底稿，或切攻 Early 43F）**`READY`**｜Shadow 接线前置（ECS FIFA 自动同步、`v32_new_features.py` 冻结 F14、`v2_prematch.py` 3 列 `float64` 齐平）**`DEFERRED_TO_SHADOW`**｜`main` / `active.json` / 生产部署 **`UNCHANGED`**。

## 近期收官归档（2026-12-28 · V3.4 同底座复现与性能归因全 31 窗闭环）

- **V3.4 同底座复现与性能归因（Phase 0 / 1A / 1B 全 31 窗 + 0-fit 正交融合与分市场拆账，已正式结项归档，研究台账 `v34_repro_attribution_20261228`，提交链 `6be91ef..b171310`，详见 [Phase 1A 6 窗归因报告](../evidence/research/20261228_v34_phase1a_live6w.md) 与 [Phase 1B 31 窗 0-fit 融合报告](../evidence/research/20261228_v34_phase1b_fusion_0fit.md)）**：
  - **Phase 0 & Phase 1A 6 窗五臂归因（`6be91ef` / `03da40c`）**：6 窗 J1 独立重训 L1–L6 最大误差全为 `0.0`、原生 278 单逐键差 `0`；坐实 `L-JJ → L-JT` 实水差（`-24.90 W`）主因是候选覆盖变化与共同域重选，同盘口等覆盖中性 Top10% 仅差 `+0.24 W`（95% CI 跨零）；`live_xi` 0-fit 审计证实两套冻结特征表（V3.4 J1 217,136 行、V4 T-20 184,534 行）首发特征覆盖率均为 **100%（`mask=1`）**，排除缺特征假说。
  - **Phase 1B 全 31 窗严格 `T-20` 正面对决（`55a857c`，本地归位 `artifacts/v4_phase1b_live31w/tt_s_only/full_31w_evaluation/`，9/9 SHA256 PASS）**：Kaggle Python 3.13 预装新版库实测 `parity` 漂移 `0.0596` 被自动拦截后，全部 25 新窗 + 6 复用窗 = **31 窗（5,247 场 / 184,534 行）**在纯本机冻结环境精确 `0.0` 完成（零接触 `2026-27`）。实盘真盘口 `observed`（89,590 行）上 `L-TT-S`（V3.4 机制）全面领先 `D-Live`（V4 现役双头）：同场 Spearman IC **`0.0623` vs `0.0489`（+27.4%）**，中性 Top10%（538 单）不败率 **`65.43%` vs `62.45%`（+2.97pp）**、实水 **`+53.61 W` vs `+44.79 W`（+8.82 W）**；全池不败率 **3 季全胜**（`66.36%` vs `62.83%`），推导盘口不败率 `+4.83pp`（`p=0.015` 显著），全池/实盘 U/W 7 日块 95% CI 仍跨零。
  - **0-fit 全 31 窗正交融合与分市场拆账（`b171310`，本地归位 `artifacts/v4_phase1b_fusion0fit/`，10/10 SHA256 PASS）**：两模型主账 `score_raw` 相关 `0.729`、Top538 重合仅 **`16.58%`**；因果 z 等权融合 `F-Z50` 主账点估计升至命中 `332` / 不败 `352（65.43%）` / `+142.5 U` / **`+65.43 W`** / 最差窗日回撤 **`6.025 W`**，但相对任一基准的配对 95% CI 均跨零且单臂不败区间略宽（`8.09pp`），**保留 `F-Z50` 为冻结独立时段对照，不扫权重、不改生产**；场内 rank 等权 `F-Rank50` 丢失跨场分辨率（503/538 名额靠截点并列决定）予以淘汰。分市场 0-fit 拆账（主账实盘）进一步坐实两处真因：① V4 在**牌 / 角球 / 进球**三大市场同场 IC 全线低于 V3.4，其中**牌市场** IC 落后 25%（`0.0739` vs `0.0927`）、独立 Top519 实水落后 `-15.42 W`（`+38.58 W` vs `+54.00 W`），而 **V4 在实盘角球 Top538 实水反超 `+7.08 W`**（`+36.50 W` vs `+29.42 W`）；② 跨市场分数振幅上 V3.4 天然按信噪比拉开（牌 `std 1.186` >> 角球 `0.905` >> 进球 `0.690`，81% 选牌），而 V4 牌/角球几乎等幅（`0.116` ≈ `0.106`），分流了优质牌市场名额。
  - **诚实分维状态**：V3.4 同底座复现与归因研究 **`DONE / ARCHIVED`**｜`F-Z50` 冻结对照 **`HOLD（待独立时段验证）`**｜现役 Champion / `main` / 生产部署 **`UNCHANGED`**｜下一新研究方向建议：**V4 牌市场非树平滑基学习器（线性/核岭回归）最小消融 + 跨市场信噪比校准**。

## 当前最新收官进展（2026-12-27 · Early 数据合同终局与发布工程 W1–W2 收口）

- **Early 43F 数据合同终局与发布工程 W1–W2 闭环（已收官，远端轻量审查包 `research/experiments/EXP-V4-EARLY-CONTRACT-V2/receipts/`，详见 [Early 合同终局与发布工程收口报告](../evidence/engineering/20261227_early_contract_v2_and_release_closure.md)）**：
  - **`P1-Early-01` 权威公式收口（`8690e01`）**：在 `model/features/v2_loaders.py` 唯一收敛 `target_market_stats` 与 `recent_total_history`，`early1900_builder.py` 改用未裁剪原始底表合法市场桶 + `HistoryEventBuffer`（`ready_at <= cutoff_1900_utc`）对全部 `opening_covered` 行统一重算 `tgt_*` 4 列，彻底消除未来终盘变线分支依赖，现役默认路径零数值漂移。
  - **Owner 拍板恢复 Early 六列（完整 43F 基座 + 同表 37F 消融对照，0 fits）**：FIFA 4 列在 `v2_loaders.py` / `build_big5_v2.py` 落地 `最晚国脚出场UTC + 150m <= decision_cutoff_utc` 严格护栏（纯征召 0 出场豁免，拉丁队名 `loose_key` 兜底找回 `AC Ajaccio / Salernitana` 414 行真实负荷，`code/app/check_freshness.py --fifa-shadow` 本机实测 **`OK`**，`cloud_scheduler.py` 新增默认关闭低峰原子换代钩子）；教练/连续性 2 列落地联赛当地日历 `start_date < cutoff_date` 与同日双教练冲突转 `NaN` 护栏（覆盖 4 场同日上任与 `tm_club_id=1038` 5 例重叠）。
  - **独立版本化 43F 资产签发（旧冻结资产 SHA 逐字节未变）**：生成 `artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet`（`250,024 × 144`，SHA `4c13f4ca...`，`2026-27 == 0`，覆盖键与旧 Dev `250,024/250,024` 100% 对齐，修复 5 列 `0` 漂移，同表有序 37F 投影即公平消融对照）；128 键维持 `e3_128_keys_full_audit.csv` 三层隔离；正式交付 Agent B 独立验收并重新核定 Early 训练预算（不机械沿用旧 42 fits）。
  - **发布工程 W1–W2 收口（`ac6b724` / `1583234` / `4385c1e` / `66c76c1` / `76c1c02`）**：落地两阶段冻包验签（`verify_bundle_assets_stage1/stage2`、真实 `f14_dev_frozen_v1` 校验与 6 项独立 `history_binding`）、`products/policy.py` `P1-Policy-01/02` 闭环、`run_a4_three_layer_aa.py` 不可变升版 `P1-Release-01`（禁覆写旧 `v3_contract`）、以及 `v32_new_features.py` / `v2_prematch.py` 冻结 F14 在线消费 + 3 列 S-tier 无损 `float32 -> float64` 齐平（已通过本机真实 `f14_dev_frozen_20260701.json` 验签，现役无参 V3.4 零漂移）。
  - **诚实分维状态**：Early 43F/37F 数据合同与 `P1-Early-01` **`DONE / VERIFIED`**｜F14 消费 / S-tier 齐平 / Policy & Release P1 **`DONE / VERIFIED`**｜Agent B 独立验收与重定 Early 训练计划 **`PENDING_AGENT_B`**｜隔离私有验证库 & 2C2G 实机压测 **`BLOCKED`**｜正式 Shadow / M0.06 开启 / Champion 晋级维持 **`HOLD（待 Owner 授权）`**。

## 当前最新收官进展（2026-12-27 · PROD-EVIDENCE-AUDIT 生产实证审计与 Early As-Of 对账闭环）

- **PROD-EVIDENCE-AUDIT 与 EARLY-ASOF-RECONCILIATION 闭环（已收官，远端轻量审查包 `research/experiments/EXP-V4-PROD-EVIDENCE-AUDIT/receipts/`，12 张 300 DPI 图表见本机 `artifacts/v4_prod_evidence_audit/charts/`，详见 [生产实证审计与 Early 对账报告](../evidence/engineering/20261227_prod_evidence_audit.md)）**：
  - **E1 首批 6 列实证裁决（推翻一刀切 `UNKNOWN`）**：FIFA 4 列在 4 季 1,362 窗口场（2,603 有分钟队侧）**`0` 违规**（`最晚国脚出场UTC + 150m <= cutoff_1900_utc`，最小裕度 `+32.5h`；121 缺时间戳队侧全表 `mins == 0`），历史因果清洁但 ECS 缺自动更新任务（`11-30` 手动滞后于 `11-17` 窗口），裁决为**历史 `KEEP` / 线上 `REBUILD-OPS`**；教练与连续性 2 列在 ECS 90 场实盘活跃（`continuity_w_dir` 非零 `97.78%`、`new_coach_w5_dir` 非零 `4.44%`），历史 14,018 队侧跨日违规 **`0` 例**、仅 **4 场（`0.0285%`）同日上任**，加 `start_date < k_date` 护栏即可 **`KEEP`**（是否恢复入模待 Owner 审批，不擅自修改 Agent B 冻结 37F 矩阵）。
  - **E2 第二批 5 列对账与最小修复（与 Agent B `679911d` 双盲吻合，正式撤销旧 Early `SUPERSEDED` 误判）**：19:00 至开球区间己队晚熟完赛严格 **`0` 场**；`84b817f` 报出的 27%–59% 变化中 **`99.58%–100.00%`** 源自其自身全球触发器与 4 处公式/符号 Bug（`team_total` 错加对手权重与硬减 `2.4`、`hcap` 客侧反号致 `max Δ=24.0`、固定 `0.45` 半场比）。本次已最小修复 `model/features/early1900_builder.py`（撤回手写公式与 `_expand_opening_candidates`，新增复用 `v3_common` 与 `loose_key` 的 `_repair_schedule_asof`，同步根治 `AC Ajaccio`/`Salernitana` 114 场队名失配）及 `model/features/build_big5_v2.py`（排除 `canceled/postponed` 非完赛赛程）；三方重放证实修复后权威版与旧 `big5_v32_early1900_dataset.parquet` 在全部 `250,032` 共同键上 5 列 **`r=1.0000 / MAE=0.0`（100.00% 精确一致）**。**正式恢复 `big5_v32_early1900_dataset.parquet`（SHA `1C7A4D2E...`）与 `big5_early_dev_clean.parquet`（SHA `7DC2587F...`）为有效权威资产，解除因 `84b817f` 误判引起的 Early 37F 42 fits 阻断。**
  - **E3 128 键核验与三层隔离**：124/128（96.9%）非终盘撤盘，系 5Dollar 重复/VAR 进球污染半场比分被 `_clean_half_label` 依法过滤（经查主库 18 场/106 键在 `fixture_events.period_score`、余 3 场/18 键在 `fd_matches` 有官方半场比分）；`_expand_opening_candidates` 把 FT 模板错抄进 H1（26/26 `home_goal_h1` 误抄 `away_goal_ft`）已移除，线上 `v2_prematch` 天然无终盘左连偏差。
  - **E4 五线 21.7 天实盘健康与 `811c0cb` P1 最小修复**：深圳 ECS（21.7 天、28,977 行日志）确认 **P0=`0`**，Big5 Early `22/22`、Live `77/79`（仅 12-06 2 败）、WW `10/10`、JC `10/10`、ZC `132/132`、ModelScope `295` 次 `Commit succeeded`，去重 45 波次真实同波 E2E 延迟 P50 `133.0s` / P95 `196.8s`；同步最小修复 `products/policy.py` 与 `verification/v4_inference_bundle.py` 的 3 处 P1 边界缺陷（空池/取消盘水门不崩溃、移除 `history_model_id` 自比较、允许 `early_batch <= 19:00` 兼容 `18:55` 生产触发）。
  - **诚实分维状态**：生产健康与因果核验 **`PASS（P0=0）`**｜Early 37F 研究基座 **`VALID / UNBLOCKED`**（可放行 Agent B 已批准 42 fits）｜Early 6 列恢复运维与入模 **`待 Owner 审批`**｜Shadow 接线前待补 F14 消费与 3 列 `float64` 齐平｜隔离私库 **`BLOCKED`**｜2C2G 实机/Shadow/Champion 晋级维持 **`HOLD`**。
- **TEST-PERF V4 测试体系清理与提速闭环（已收官并通过 Dot 独立红队复审整改，回执 `research/experiments/EXP-V4-TEST-PERF/receipts/test_perf_summary.json`，详见 [TEST-PERF 验收报告](../evidence/engineering/20261227_v4_test_perf_cleanup.md)）**：
  - 根除 `tests/test_v4_assets.py` 双次全量读取 10.25 GiB `artifacts/` 引发的单 worker **20.5 GiB OOM 炸弹**与 >824s 卡死；安全删除 31 个已退役 `legacy.m3_*` / Batch 1–4 一次性研究测试文件（`167 → 136` 文件，`-6,655` 行），通过真实降算力（进程内调用、保留 6 视角/88 行真实分组 fit 与双窗真多进程池、`BLAS/OMP=1`、`worksteal` 封顶 6 worker）将 `FULL` 工作流耗时压至 **`~47s`**（2,114 passed，进程树峰值 RSS `~2.5 GiB`；GitHub Actions 7 套核心门禁实测从 `17.35s` 降至 **`7.76s` / 186 passed**），`RESEARCH` 独立分层，0 新增 skip/xfail、0 缓存残留；已全部闭环 Dot 复审指出的 2 项 P1（`NEXTGEN_REQUIRE_M2_RECEIPTS=1` 强制生效不绕开、恢复 6 视角与 >=80 行真实分组 A/A）与 5 项 P2（回收 `LogisticAdapter` 全 NaN 与 `ordered_rps` 金标、小冻结文件恢复逐字节校验、移除 shadow 共享 worker RSS 硬阈值、清理未使用 Hypothesis 配置与修正回执口径、`_schedule_team_key` 优先查权威别名表覆盖重音拉丁名与中文别名）。

## 当前最新收官进展（2026-12-27 · V4 决策合同终态收敛与 Early As-Of 专项，历史记录）

- **V4-DECISION-CONTRACT-CLOSURE 决策合同终态收敛（已收官，远端轻量审查包 `research/experiments/EXP-V4-DECISION-CONTRACT/receipts/`，详见 [LAST-MILE 收官报告 §12](../evidence/research/20261226_v4_last_mile_closure.md) 与 [Agent B 稳定研究接口](../evidence/research/20261226_v4_agent_b_research_interface.md)）**：
  - **A1/A2 正式主合同裁决与双水门解耦（0-fit，31 窗严格 `mature_only`）**：批准 `history_unit=wave_fixture_best`、`history_ev_floor=0.02`（与 `0` 在当前每场最佳总体下实测等价，不宣称 `0.02` 普遍最优）、`history_maturity=mature_only`、`history_scope=expanding`、`q_quantile=0.25`、`pool_rule_id=ALL20_LEGAL` 与显式拆分 `history_water_min` / `exec_water_min`（`opportunity_row` 仅保留作显式对照，绝不隐式回退）。严格 `mature_only` 复核证实 `g0.76` 相对 `g0.60` 跌 `-42.97w` 的头号主因是 `q25` 阈值下移（`-57.91w`）而非单纯容量挤出；但解耦臂 `g0.76 + locked_g060_q25 + Cap5` 相对 `g0.60` 基准（`+15.30w`，7 日块 Bootstrap 95% CI `[-45.14w, +79.69w]` 跨零）主要来自 `2024-25` 单季（`+22.42w` vs 另两季 `-4.66w / -2.46w`），因此 `q50 Cap5`、`q50 Cap8` 与 `g0.76 locked_q25` 均维持探索性候选，不自动晋级。
  - **A3/A4 唯一权威算子、v2 Release Schema 与三层 31 窗逐行 A/A**：在 `products/policy.py:select_v4_online` 落地完整显式合同、真正解耦双水门、权威 5 步成熟/Top1 顺序、模型身份隔离与逐波收据；在 `verification/v4_inference_bundle.py` 新增 `schema_version="v2_decision_contract"` 严格 22 字段验签与 `strategy_recipe_to_online_kwargs`（旧 v1 可追溯但不兼容显式拒收，不覆盖旧 Release）。31 窗 **Layer A**（研究评估器 → `select_v4_online` → `load_candidate_lane` 新 `v3_contract` Release）全场景（Early `1,841` 单 / Live `1,849` 单 / Live 解耦 `1,659` 单）与 3,190 波双水门解耦均达 **`PASS_ZERO_DRIFT`**（确定性差 `0`、浮点最大差 `0.0`）；**Layer B** 复用既有 10-model Live 冻结权重（末 30 销售日 `11,194` 行 / `105` 单）冷加载 **`PASS_ZERO_DRIFT`**（显式声明 31 窗逐窗权重不齐，不冒充完整逐窗冷加载）。
  - **A5/A6 稳定研究接口与历史结论纠偏**：交付 [Agent B 稳定研究接口](../evidence/research/20261226_v4_agent_b_research_interface.md)（冻结 31 窗协议、OOF Schema、唯一算子调用与 `history_binding` 6 字段尺度隔离）；同步落实 Agent B（`9d9ca68`）历史结论降级：Early 不再称无条件强优效（全期累计占优但 `24-25 / 25-26` 近两季落后、6 列未知公告时点未闭环）；模型×策略交互项经 Holm 校正后降级（Live J1 不显著、Early `25-26` 归零）；`g0.76` 原始 Oracle 差值非完整因果归因；V3.4 特征列名一致不代表实际输入矩阵一致。
- **EARLY-ASOF-CONTRACT-CLOSURE 专项（已收官，远端轻量回执 `research/experiments/EXP-V4-EARLY-ASOF/receipts/`，详见 [Early As-Of 专项报告](../evidence/research/20261227_early_asof_contract_closure.md)）**：
  - 量化并修复 `model/features/early1900_builder.py` 的 5 列 19:00 因果遗漏（`ev11_rate_edge` / `ev11_r5_edge` / `rest_days_dir` / `games_7d_dir` / `games_14d_dir`，4 季分别影响 `68,062–147,740` 行，赛程重算覆盖只读主库全赛事含杯赛/非五大 `kickoff+150m` 成熟截点）及终盘左连生存者偏差（补回 `128` 键 / `22` 场 19:00 真实有盘但终盘撤盘机会），补齐特征 as-of、未来追加与未来撤盘不变量测试。旧 Early 底表（`big5_v31/v32_early1900_dataset*`、`big5_early_dev_clean.parquet`）标为 **`SUPERSEDED`**，旧 Early OOF 仅保留为 **`HISTORICAL_DIAGNOSTIC_ONLY`**；0 新增预测训练，Live 基座零改动。
  - **诚实分维状态**：科研与决策合同收敛 **`100%`**｜三层 31 窗 Layer A 逐行 A/A **`PASS_ZERO_DRIFT`**｜10-model Layer B 冷加载 **`PASS_ZERO_DRIFT`**（31 窗逐窗权重不齐）｜Early 晋级 **`HOLD`**（6 列待审批 + 旧底表已 `SUPERSEDED`）｜Live 晋级 **`HOLD`**｜隔离私库 **`BLOCKED`**｜2C2G 实机与 Shadow **`HOLD`**。

## 当前最新收官进展（2026-12-26 · V4 LAST-MILE，历史基线）

- **V4 LAST-MILE 终局研究与工程闭环（已收官，详见[V4 LAST-MILE 收官报告](../evidence/research/20261226_v4_last_mile_closure.md)，机器产物 `artifacts/v4_last_mile/`）**：
  - **A0/A1/A3 科学闭环（0-fit）**：彻底闭环 Early `353.0u` vs `369.0u`（旧 `track_s` 单列 `groupby` 元组/标量键不匹配致 `q25` 退回 `0.02`）与 Live Oracle `363.5u` vs `364.5u`（单注 `1850312982` 前销售日 vs 前波次阈值差）；Early 六列（FIFA 4 列 + 教练/连续性 2 列）维持 `UNKNOWN_ANNOUNCEMENT_UTC` 且 Early 10 fits 继续 **`HOLD`**（提供整组删 6 列 60/310 fits 最小消融提案待批）；V3.4 31 窗 `T-20` 重推理维持 **`BLOCKED`**。
  - **A2 权威在线策略收敛与永久门禁（合入 Dot `d7c202d..d16febe`）**：在 `products/policy.py` 收敛唯一的 V4 因果在线选单公共算子 `select_v4_online` 与 `prior_positive_ev_q25`（严格 BJT 12:00 切日、逐波不可撤销、成熟历史地板、显式 `is_hindsight_oracle`），在 `tests/test_decision_invariants.py` 与 `tests/test_v4_policy.py` 补齐 13 条跨波次因果永久门禁测试；四套核心测试 `118 passed`，全仓无缓存并行回归 **`2,672 passed`**。
  - **Track D/S 在线机会决策科学（0-fit，新增 22 ≤ 24 组配方）**：精确复现 5 组 Live `g0.60` 逐波因果基线（正式 `mature_only` 基线 `q25_cap5: 1,849 单 / +326.5u / +102.37w`；`prior_waves` 对照 `P19: 1,848 单 / +328.0u / +103.87w`）；证实 Expanding `prior_positive_ev_q25` 优于滚动窗与 `top1_75pct`；解释 Live `g0.76` 逐波骤降源于高密度日早波次实水偏低占满 `Cap 5`；发现质量门槛与风险硬上限解耦（探索性候选 `q50_cap8` 在 `1,884` 单下达 `+361.0u / +130.07w`、回撤 `10.0u`、首波耗尽 `0.0%`，`q50_cap5` 与 `q50_cap8` 均保留探索性不晋级）；完成 `Zpen` / 机械排除派生角 / 机械波次预留 `RETIRE` 终裁与严格 `mature_only` 下 Early/Live 联合暴露复算（同场重叠 **`54.41%` / `1,006` 场**、同市场反向 `0` 场、合并最大回撤 `20.0u`、最大日损 `-8.0u`；旧 `61.90%` 系 Early `2,149` bug 样本已标 `SUPERSEDED`）。
  - **Track F/B 候选资产与五线工程闭环**：Live 10 fits（`ed9d32191043b758`）文件 SHA 全过，完成冻结权重 10,000 行真实双模联合扰动（`±0.005` Top25 Jaccard `0.9231`）；完成五线 M0.06 / ModelScope / 五时间戳 / Shadow 回滚源码级六层验收矩阵。
  - **LAST-MILE 补充与最终合同一致性验收（2026-12-26，合入 `7ab79f3..8e32e74` + 本机复算）**：
    - **A1 三层合同核验与 Agent B 接口**：`products/policy.py` 新增最小参数 `q_quantile: float = 0.25`（fail-closed 校验，默认零漂移）；已核验研究脚本—`products/policy.py`—`v4_inference_bundle.py` 在历史范围（`expanding` vs `lookback=12`）、统计单位（全机会行 vs 每场最佳）、历史 EV 底限（`>0` vs `>0.02`）、成熟条件与水门/去重序的 5 维差异。115 单冷加载 A/A 仅证权重加载与单算子确定性，不代替 31 窗三层等价性；三者逐行 A/A 等待平行 `V34-H2H Agent`（Agent B）裁决统计单位后统一落地，不依赖调用方隐式预聚合、不新增第二套选择器、不覆盖旧 Release。
    - **A2/A3 历史纠偏与 `EMPTY` 回滚忠实性**：纠偏报告 §5.4 联合暴露至统一 `mature_only` 正式基线（`54.41%` / `1,006` 场）并标清旧 `2,149`/`369.0u`/`61.90%`/Oracle/`prior_waves` 为 `SUPERSEDED` 或独立对照；合入 `8e32e74` 修复 `code/app/release/lane_pointers.py:rollback_lane` 硬编码 `READY` 缺口并补齐 17 项 `READY`/`EMPTY`/非法目标/CAS/跨线隔离/重复回滚测试（`UNIT_PASS`）。
    - **A4 工程收尾与边界保持**：合入 Big5 M0.06 同 `run_id` 结算追加与每 5 分钟 spool 维护接线（默认 OFF）；签发绑定最新 `products/policy.py`（`e8f053c1...`）的新候选 `release_live_{p11,p19}_g060_v2.json` 并通过 `load_candidate_lane` 验签；Early 6 列（类别 A 4 FIFA + 类别 B 2 教练/连续性）均维持 `UNKNOWN` 且 Early 保持 `HOLD`。
  - **诚实分维状态**：科研任务完成率 **`100%`**｜管理总进度 **`96%`**（M3 `100%` / M4 `88%`）｜三层合同统一 A/A **`BLOCKED`**（待 Agent B 统计单位裁决）｜Early 晋级 **`HOLD`**｜Live 晋级 **`HOLD`**｜隔离私库 **`BLOCKED`**｜2C2G 实机与 Shadow **`HOLD`**。

## 近期多线收官归档（2026-12-26）

- **M3-S-STRATEGY-CONVERGENCE & M4-CANDIDATE-READINESS 策略终局收敛、Track R 科学闭环与候选资产就绪（已收官，详见[策略收敛与候选就绪主报告](../evidence/research/20261226_m3_strategy_convergence_and_m4_candidate_readiness.md)）**：
  - **Track A & Track R（0-fit 科学闭环）**：A1 证实 Early 57 场早开球在 31 窗 OOF 及 V3.4/P11/P19 评价中出现 `0` 场（排除前后差值 `0.00`）；A2 六列元数据维持 `UNKNOWN_ANNOUNCEMENT_UTC`；A3 完整 V3.4 `T-20` 重推理标 `BLOCKED`（缺逐窗历史权重）；A5 证实 `DUAL_eq` 概率融合与标量 EV 线性等价（误差 `≤1.67e-16`，非法质量 `0.0000`）。R1 锁定 `50:50` 等权 `DUAL_eq`；R2 证实 `EV_unit` 在纯 Unit 与实水双维均显著碾压 `EV_water`；R4 证实因果温度校准降 LogLoss 但降产品实水。
  - **Track S & S-CAP（CAP4 纠偏 + 历史机制消融 + 机会密度容量）**：纠偏上轮 Live 全天事后排序（Hindsight Oracle）为严格 `T-20` 逐波因果回放（Live `g0.60 P19` 因果 `+328.0u / +103.87w` vs Oracle `+364.5u / +135.48w`，`g0.76 P19` 因果 `+221.0u / +59.40w` vs Oracle `+316.0u / +144.44w`，Live 维持 **`CONDITIONAL`**）；淘汰 `Zpen`（双轨负收益 `RETIRE`）、Early 停推算角（`RETIRE`）与 Live 机械波次预留（`RETIRE`）；保留固定 `Cap3/Cap5 + q25` 为正式基线，`C3_sched` 赛程密度动态容量列为 **`CONDITIONAL`**。
  - **Track B & Track F3/F4（Dot `4d0a242..41370d1` 已合入 + Live 10 fits 冷加载 0.0 A/A）**：补齐 WW/JC/ZC M0.06 旁路归档（默认 OFF）与独立版本化候选加载合同（`load_candidate_lane`）；按批准预算完成 **Live 10 fits**（严格 `< 2026-07-01`，`model_asset_id: ed9d32191043b758`，3 套配方共享同一权重包，冷加载 A/A 误差 `0.000e+00`、非法质量 `0.0`）；**Early 10 fits 因 A2 六列维持 `UNKNOWN_ANNOUNCEMENT_UTC` 暂 `HOLD`**。隔离真实私库继续 **`BLOCKED`**，实机 ECS / Shadow / Champion / M4 继续 **`HOLD`**（全局进度 `91% → 93%`，M4 `65% → 78%`）。
- **M3-FINAL-VALIDATION 31 窗严格 `T-20` 终局验证与生产调用链就绪（已收官，详见[终局验证主报告](../evidence/research/20261226_m3_final_validation.md)）**：
  - **Track A（310-fit 31 窗严格 `T-20` + Early 19:00 因果核验与五级 H2H）**：Colab T4 GPU 完成 `B04_C_xgb`（`155 fits`）并自动停机，本机 12 核完成 `B04_B`（`155 fits`）并通过官方 `--resume` 全 31 窗验签（`0.0000` 非法质量）。双轨 31 窗下等权双模 `DUAL_eq`（`B04_B + B04_C_xgb`）全面超越单模：Early `DUAL_eq + g0.70 + P19` 达 `+353.0u / +139.96w`（vs V3.4 `+187.0u`，95% CI `[+98.49, +278.00]` 严格 `>0`，获 **`PASS_FOR_CANDIDATE_FREEZE`**）；Live 严格 `T-20` `DUAL_eq + g0.60 + P19` 达 `+363.5u / +134.48w`、`g0.76 + P19` 达 `+316.0u / +144.44w`（同场改选双正、牌盘占比降至 `36%–42%`，但实水略低于 J1 代理 V3.4 且 CI 跨零，判 **`CONDITIONAL`**）。Early A2 确认 8 列滚动/赛程 `0` 跨 `19:00→kickoff` 赛果泄露并披露 57 场夏令时早开球与 6 列元数据 `UNKNOWN_ANNOUNCEMENT_UTC`。
  - **Track B（Dot `dot/m3-final-prod-wiring-20261226 @ 95cc97c` 已合入 `refactor/v4-clean-architecture`）**：落地 Big5 M0.06 五阶段旁路热路径（默认关闭，含 B7 五时间戳观测）、`verification/v4_inference_bundle.py` 九项冻结资产与三类生命周期合同、隔离 Shadow/回滚/五线回归与资源基准（热段 `+13.10ms`、RSS `+1.05 MiB`）；专项 9 套测试 `184 passed`。隔离真实私库、真实 Champion 打包、Shadow 启动与 M4 发布继续 **`HOLD`**（全局进度 `86% → 91%`）。
- **M3-FINAL-CONVERGENCE 终局机制收敛、产品归因与生产防阻塞闭环（已收官，详见[终局收敛主报告](../evidence/research/20261226_m3_final_convergence.md)）**：
  - **Track A（54-fit 严格 `T-20` 6 窗机制复验）**：`A0_B04_B`（纯理论先验残差，0.0 非法质量）在核心水门（`g0.60 +77.5u/+43.33w`）、抗扰动（`±0.005` 仅 `0.0717pp / Jaccard 91.50%`）及因果策略（`g0.60 P19 +84.0u/+42.00w`，`g0.76 P19 +66.5u/+36.94w`）全面领先 `A1_B04_B_G2` 与 `A2_P5_w025`；淘汰 `G2` 与 `P5` 增量复杂度。
  - **Track B（全历史 H2H 差距归因 + Early A5 + 严格 `T-20` B4 复盘）**：坐实 Live 共同池 `-63.5u` 源自 `Cap 5` 截断与 `0.60` 低水门稀释（同场直接改选 B 类 V4 赢 `+32.5u/+31.51w`）；Early 完整池等量 `714` 单 V4 双模 `R3/R4`（`+0.249 u/单`）已超越 V3.4 `R0`（`+0.232 u/单`）；严格 `T-20` 下 `P11 (Cap3+q25)` 与 `P19 (Cap5+q25)` 均证实 `q25` 稳定提纯增实水。
  - **Track C（Dot 生产防阻塞包合入 + 跨平台修复）**：合入 `dot/prod-resilience-hardening-20261226`（`f13ec5d`：C1 `prepared` 续接、C2 `12s/3次` 限时读回、C3 五线隔离、C4 M0.06 旁路 spool 补录、C5 WW/JC `partial` / Live 零分告警 / SQL 假空修复、C8 19 项隔离故障注入），并修复 Windows `m06_candidate_archiver` `FileExistsError` 跨平台边界（`2436b52`）；专项测试 `204 passed`。31 窗严格 `T-20` 终局验证预算（`310 fits`）待用户审批，Champion / HPO / M4 继续 **`HOLD`**。
- **PRE_CHAMPION 工程包 + 26/27 因果合同（已合入 `refactor/v4-clean-architecture`）**：
  - 合入 Dot 三轨 `PRE_CHAMPION`（`c5fcc96`：CI 串行门禁、两阶段全载荷指纹+远端读回+CAS 发布幂等、`verification/m06_candidate_archiver.py` 五阶段归档与 `drift_monitor.py` `UNKNOWN`/诊断 HHI——注：M0.06 已实现并接入监控但尚未接入现役发布热路径）及 Track E1（`0691f2a`：「冻结学习参数、不冻结现实状态」合同澄清 + 8 条自动化正反例测试）。
- **M3-T2 跨季 6 代表窗严格 `T-20` 重训 POC（6/6 窗收官，详见[M3-T2 六窗报告](../evidence/research/20261226_m3_t2_strict_t20_6win_poc.md)）**：
  - 180 次真实拟合（0 重复键、0 非法质量）；严格 `T-20` 重训（Q3）下 **`P2 (B04_B 理论先验残差)` 全面反超称王**（共同池 `g0.60 +79.0u/+44.67w`、`g0.76 +48.0u/+24.48w`，显著优于 `Q2 J1→T20` 的 `+60.5u/+38.0u` 及 `P3/P1/P0-A/P0-B`），且抗扰动优势完整保留（`±0.005` 仅 `0.149pp`、`Top25 重合 97.8%`）。
- **MIC 补充专项、全历史 H2H 与 14 日反事实 + F14 恢复（已收官，详见[MIC 补充与 14D 报告](../evidence/research/20261226_m3_mic_supplement_and_h2h_14d.md)）**：
  - N1–N3 坐实牌盘集中度主源于模型评分阶段（Live `75.5%`），V4 无需配额即可自然降集中；E-P19 2×2 拆解证实 `q25` 主效应（`+53.60u`）与 `Cap×q25` 正交互（`+29.98u`）为主驱动；全历史 Dev `M3-H2H` 中 V4 `R4` 尚未在共同 fixture 上稳定超越 V3.4，维持 **`HOLD`**。
  - Track C-F14 仅用 `< 2026-07-01` 的 12,362 场完赛恢复独立冻结资产 `f14_dev_frozen_20260701.joblib`（`SHA256: 96b47a4902fd`），零重训复用 10 份 Live 权重在 14 日 20 张正式 Live 单上实现单合约拒单 `13` 单（避开 `10` 黑、含 12-20 全部 3 张 Live 小牌 3/3 自然拒单）；完整 40 候选池改选仍标 `BLOCKED`。
- **PROD-RESILIENCE 生产健壮性独立审计（20.8 天补证终版收官，详见[生产健壮性审计报告](../evidence/engineering/20261226_prod_resilience_audit.md)）**：
  - 基于深圳 ECS 20.8 天精修脱敏实测包，确认无 P0 业务错误、不支持停机；梳理 9 项必继承 V3.4 能力、6 项共有 P1 断链与 PRE_CHAMPION 4 项上线前防阻塞整改，并将 F14 特征学习参数纳入 V4 推理资产冻结清单。HPO / Champion 晋级 / M4 正式发布继续 **`HOLD`**。
- **M3-MIC 机制收敛（10/10 轨）、M4-PRE-L 发布准备审计与 PROD-RCA-M 现役异常根因**均已归档（见 [evidence/README.md](../evidence/README.md)），等待用户拍板下一阶段最小消融与生产工程整改优先级。

0. **科研审计 — M3-T 时点因果性、盘口真实性与抗扰动专项审计已收官（详见[M3-T 专项审计主报告](../evidence/research/20261226_m3_t_timing_causality_and_robustness_audit.md)，本机回执 `artifacts/m3_t_audit/`）**：
   - **独立裁决**：历史机制研究 **`GO`**｜严格时点候选复验 **`CONDITIONAL_GO`**｜Champion 晋级与 M4 发布维持 **`HOLD`**。
   - **核心硬事实**：Early 原生 19:00 零泄露（100% 覆盖、正确沿用 51,936 行 `≥48h` 有效 tick），但候选分母由收盘左连且 14 列直接继承 `kickoff` 状态；Live `closing_proxy` 100.00% 精确匹配 `fixture_odds.bet365_json.closing`（33.7% 晚于 `T-20`，非真 `T-20`）；Live `J1 → T-20` 仅 `3.56%` 变盘、全场结算态改变仅 `1.002%`，固定选单下纯 Unit 高度免疫（T3-A 差值 `0.0`，T3-B 全场 `-0.5u ~ +1.0u`），真正大波动来自派生盘覆盖率与 `0.76` 水门跨界（`g0.60` 仅 0.002% 跨界 vs `g0.76` 1.41%）。
   - **关键纠偏与下一步**：纠偏 `C08` vs `B04` 跨目标 `prob_mad` 维度不可直比（`B04_B` 在排序/决策层确为全场最稳）及 `eval_m3_batch4.py` 跨代融合实为标量 EV 融合（概率层直融会带回 `5.51%–6.50%` 非法质量）；因 Batch 3/4 未保存模型权重，下一步优先做 **L0 + T3-C 最小代表窗严格时点 POC**（仅跑直接合法五态 / `B04_B` / `B04_C` 3 臂）。
1. **科研主线 — M3 Batch 4（34/34 臂全部收官，六层评估已完成，详见[Batch 4 34 臂主报告](../evidence/research/20261226_m3_batch4_34arm_evaluation.md)）**：
   - 全部 34 臂（Early 17 + Live 17，含 34 份水位扰动回执）已 100% 收齐并通过统一六层科学评估（`artifacts/m3_batch4_v1/eval_full_34arms/batch4_eval_summary.{json,md}`），所有云端算力已释放、本地临时缓存已清理。
   - **核心胜出机制**：五态先验残差族（`B04_B_5state_init_score`、`B04_C_hist_freq_prior_resid_{lgbm,xgb}`）在零新增复杂度下实现 `0.0000` 非法质量、全池 LogLoss 再降 `-0.0062 ~ -0.0080`、扰动 `prob_mad` 减半，Live 单臂达 **`+258.5u / +111.51 实水`**（日回撤 `8.0u`）；零重训异构诊断组合在 Live `≥0.76`（`+247.5u, p=0.010`）与 Early `≥0.60`（`+257.5u, p=0.027`）显著领先 Batch 3 基线。淘汰 `B02_C / B02_D` 高复杂度拆模与 `UNB` 单特征分支。
   - **当前状态**：暂未自动启动下一轮实验，待用户审阅 Batch 4 正式报告后，启动 **机制组合与反向消融 → Optuna/PSO → 完整验证与新 Champion** 深度收敛阶段。
2. **M3 特征表示学习研究 — JEPA / LeJEPA（Phase J0–J2 已收官，31 窗 J3 判 `HOLD`，详见[收敛实证报告](../evidence/research/20261225_jepa_lejepa_poc_j0_to_j2.md)）**：
   - 正式归位为 `M3 — Feature Representation Research`，严守统一 V4 Research Pipeline，不另建独立 J3 Pipeline。
   - **J1.1–J2 实证结论**：K2（Epps–Pulley SIGReg）成功修复纯 EMA 维度塌缩，跨三季双 Seed 测试有效秩稳定由 `1.16–1.35` 提升至 Early `7.66–7.93` / Live `7.28–8.15`（**H3 `CONDITIONAL_GO`**）；但 24 项主损失族经 Holm 校正后 0 项显著胜出，仅 `Early UNIT`（尤其 0.5/0.5 OOF 零重训融合）存在弱描述性互补信号，Live 与 5STATE 无增量（**H1/H2/H4/H5 `MORE_EVIDENCE`、H6 `HOLD`、31 窗 J3 `HOLD`**）。停止 K0 压缩与 K3 扩展；R05（结构记忆与预测记忆分离）登记为低优先级后续候选假设。
3. **独立支线 — Decision Model API POC（Phase 0–2 阶段性收官，暂不启动 Phase 3，详见[Phase 2 独立验证报告](../evidence/research/20261225_decision_api_poc_phase2.md)）**：
   - 在冻结的 **83 例零重叠独立压力集**（P01 26 / P02 22 / P03 28 / P04 7；高风险 60.2%、事前决策 49.4%）上，`gemini-decision-2`（`B2`）判别力统计显著优于 `gemini-3.5-flash-lite`（`+16.9pp`，95% CI `[+6.0%, +27.7%]`；事前决策子集达 `70.7% / 73.2%`），并接近本地参考 `B3_Codex`。
   - 零 API 调用移除误带入的 `escalate_sys2 < 0.5` 硬门槛后，严格复用 Phase 1.1 冻结的 `Max-Prob 0.80`（`B5_080_fixed`）将自动覆盖从 `B0` 的 `14.5%` 提至 **`27.7%`（`23/83`）**，放行可接受率 **`23/23 (100.0%)`**、高代价错误 **`0/23`（Wilson 上限 `14.3%`）**；Phase 2C 检索增量标为 **`HOLD / UNMEASURED`**。不接入 CI 硬门禁，全员回归主线。
4. **科研知识检索入口 — V4 Research Wiki（W0–W3 已以 `CONDITIONAL_GO` 收官，不再追加工程建设）**：
   - W2 20 题只读 MCP 实测 20/20 调用与源定位成功、19/20 答案完全无误、2/2 证据不足零幻觉拒答（检出 Q13 一处跨 Batch 时效混用，印证须回 GitHub 原文核验）；W1 凭据已唯一收敛至 `~/.research-wiki/` 严 ACL 目录，轻量单文件 `SKILL.md` 已固化。
   - **战略转向**：JEPA 封存、Decision AI Phase 2 与 Research Wiki 均已阶段收官，全员 100% 回归 **Batch 4 34 臂收官 → 机制组合与反向消融 → Optuna/PSO → 完整验证与新 Champion** 深度收敛主线。

## M3-C0 Final Convergence 与永久无损性能优化进度（2026-12-25 15:15）

- **已完成（本地 `refactor/v4-clean-architecture`，详见[最终收敛总账](../evidence/engineering/20261225_m3_c0_final_convergence_ledger.md)）**：
  - **Wave 1 整块退役与全仓绿灯**：退役 A0 死代码与 B1–B2 无 V4 依赖模块及纯 V3.4 测试（恢复 3 个仍由 `cloud_scheduler.py` subprocess 调用的采集脚本避免悬空）；恢复 79 条历史 v1 协议测试与 10 条假绿负例；`sys_path` 棘轮从 **278 收紧至 204**（0 违规）。
  - **Wave 2 薄桥切断、C3 只读特征解耦与科研资产清理**：切断 V4 核心层至 `predict_addons`、`predict_daily`、`auto_adapt`、`deployment`、`sync_ultra_5dollar`、旧 `paths` 与 `eval_benchmark` 的薄桥并由架构门禁永久锁死；完成 C3 只读特征薄桥解耦（`03c4649`，`BIG5_LEAGUES` / water κ / 11v11 纯算子迁入 `dataprep/odds.py` 与 `dataprep/events.py`，旧 `model/features/` 保持同名 `re-export`）；在逐件内容核验后安全退役 35 个非科研临时/重复测试文件（保留 15 个科研价值文件与 4 个仍被台账/文档引用文件）。
  - **跨会话永久无损性能优化（Wave 1–2）**：`pytest.ini` 默认 `-p no:cacheprovider -n auto --dist worksteal`（全仓测试 `590.6s → 81.61s`，2,496 passed）；`unified_feature_builder` **3.22×**、`analyze_m3_batch4_zero_retrain` **13.72×**、`early1900_builder` **1.63×**、Batch 4 原子磁盘缓存冷→热 **1.46×**；`aee5a14` 合入 Parquet 按需列裁剪（OS 峰值内存 `1,876.0 → 928.0 MiB`，**-50.5%**）与 48 组扰动批推（CPU 单线程 LGBM `66.92s → 60.92s` / Py 峰值内存 `-48.2%`）；`daa0b64..965da49` 合入逐窗可验证断点（删除整臂产物后 `--resume` **4.04s** 精确复原）、LGBM 11/13 臂同折跨 seed `Dataset` 复用、D04/LOCO 去重排序及 `five_state_geometry` 唯一键查表回填（250,024 行真实数据 **3.73×**），全部 OOF SHA-256 逐字节一致且 52 项扰动指标严格 `0.000e+00` 差。
- **M3-D0 与 Batch 4 科学状态**：`M3-D0` 清洗包与合同测试已闭环；Batch 4 双 Kaggle 账号并行稳跑中（主账号 GPU 8 臂 XGB `caliyritwagner/euro-football-v4-m3-batch-4-gpu-xgb-v2`，副账号 CPU 26 臂 LGBM `xiao1129695/euro-football-v4-m3-batch-4-cpu-lgbm`）；`M3-C0` 核心收敛、C3 解耦与 Wave 2 性能优化已全部验收，剩余 M4 生产切流后物理退役队列已登记于总账。

## Batch 4 / M3-C0 / M3-D0 夜间断点（2026-12-25 01:07，历史记录）

- **已完成**：科学原则 `S01–S08` 升级；Batch 4-A 零重训全量审计（发现 P0 方向 `causal_hist_freq_5state` 满池概率优于 5 态树，根因是五态树含 10.7%–12.2% 非法格点概率）；`C00–C02` 真实 ticks 审计（47,232 轨迹，双边变水 99.98% 反向成对，历史 J1 异步率 98.0%）；`B06` 本机预热审计；一阶段 39 组 PNG/JSON 科研图；`M3-C0` 全仓只读审计、`research/` 7 类保护清单与架构门禁/棘轮落盘；`M3-D0` 全量 SQLite 审计与独立干净包清洗闭环（隔离 Early 20 行 / Live 36 行负半场总盘，保留 1,812 行 `SUSPECT` 账本，194 条无缓存业务合同测试全绿，冻结 RB v1 原文件 SHA256 零改动）。
- **暂停的链路**：Batch 4 干净独立包真实数据冒烟（因 `kaggle_m3_six_cell_map.load_config` 强校验 `research_base_v1` 冻结指纹，未擅自改写加载器，已停机等待确认）；Kaggle CPU+GPU 双轨重训尚未提交。
- **待人工拍板**：1) 是否允许在 `configs/architecture_ratchet.json` 登记 `scripts/kaggle_m3_batch4_runner.py` 与 `scripts/eval_m3_batch4.py`（当前架构棘轮门禁因这两条未登记而红灯）；2) `M3-D0` 标记为 `SUSPECT` 的 1,812 行（含 Live `1133516847` 的 `0.08` 港水半场总盘，因 `asian_half` 与 `goalline_half` 源时间相差 24m32s）是否继续保留或追加时间窗规则；3) `kaggle_m3_batch4_runner.py` 读取独立干净包 `artifacts/m3_d0_clean/rb_v1_clean/` 的配置加载口径（新增显式 `--clean-manifest` 或允许读取独立清洗候选 YAML）。

## 阶段一览

| 阶段 | 当前状态 | 接手动作 |
| --- | --- | --- |
| M0 数据与生产对账 | 主体完成；M0.06、M0.08 保留已知例外 | 例外只限制对应结论，见下文 |
| M1 公共合同 | 时钟、数据、独立配方、结算与评估受合同保护；38 条 [Decision 不变量测试](../../../tests/test_decision_invariants.py)覆盖关键反例 | 改实现先跑相应合同 |
| M2 双基座 | 五线 Champion Base 锁死；Big5 Early / Live 各 36 窗、合计 72 窗 P2 真重训，最大绝对差 `0.000e+00` | 对账读本机回执，不把历史 J1 当真 T−20 |
| ARCH-2 架构 | Wave 0–3 全部收官 | 停止主动扩大重构，只为具体研究需求改工程 |
| M3 研究 | **100% 闭环**：首轮 12 格、Batch 1–4、M3-T/T2、M3-MIC、M3-FINAL/M3-S 及 V4 LAST-MILE 全部收官 | 固定基线 `DUAL_eq + EV_unit + Cap3/5 + q25`；探索性候选 `q50_hard8` / `C3_sched` 待独立未见窗口验证；Early 待 6 列数据合同拍板 |
| M4 发布 | 旧 M3.11 冻结卡 HOLD；M4 准备 `90%`，正式发布与 Shadow 均维持 **`HOLD`**；隔离私库 **`BLOCKED`** | 唯一决策合同、v2 Release Schema、`EMPTY` 回滚忠实性与 31 窗 Layer A 逐行 A/A 已闭环；待决：Agent B 预测机制训练审批、Early 6 列/新底表重训审批、非生产私库授权与 2C2G 隔离压测；不切流、不把单测当实机验收 |

## M2 回执：哪里看数字

- P1 逐键重放：`artifacts/m2_p1_parity/`。P2 冻结底表重训：`artifacts/m2_p2_parity/`。
- Big5 全窗结果以 `artifacts/m2_p2_parity/big5_p2_full_36w.json` 为准；P3 源头分账见 `artifacts/m2_p3_parity/`。
- [五线历史验收回执](../evidence/baseline/20261222_m2_champion_base_p1_p2_p3_verification.md)保留当时的单窗范围，不用旧报告替代后续全窗机器回执。
- [基线锁定测试](../../../tests/test_v4_m2_baseline_lock.py)是入口；本机必须备齐真实资产并用 `NEXTGEN_REQUIRE_M2_RECEIPTS=1 python -B -m pytest -q tests/test_v4_m2_baseline_lock.py` 验证（开启 `NEXTGEN_REQUIRE_M2_RECEIPTS=1` 时自动解除 `research` 过滤，缺回执强制失败）。
- 全窗复刻须区分 Dev 窗和暴露季评估窗；暴露季对账不等于允许用该季数据拟合或选择配方。

## 两个仍缺证的地方

- **M0.06**：生产历史缺全候选、资格或排序归档。[生产 A/A](../../../verification/production_aa_verifier.py)缺层就阻断，不能从选中的单反推。
- **M0.08**：历史成熟时间含地板代理。`historical_parity` 保留原账，`causal_fixed` 必须另有可得时间与成熟证据。
- 真 T−20 的报价/特征时点、标签成熟、市场与来源覆盖分开核对。通过其中一项不等于完成其余两项。

## M3：Batch 1、Batch 2 与 Batch 3 均已完成

1. [冻结配置](../../../configs/research_base_v1.yaml)仍是四组有序特征、模型参数、双 seed、数据指纹与成熟规则的唯一真源；首轮 12 格产物在 `artifacts/m3_six_cell_v1/`，报告见 [20261222_m3_six_cell_capability_map.md](../evidence/research/20261222_m3_six_cell_capability_map.md)。
2. 第一批夜间 58 项单变量实验（58/58 DONE）报告见 [20261223_m3_night_batch_experiments.md](../evidence/research/20261223_m3_night_batch_experiments.md)，产物在 `artifacts/m3_night_batch_v1/`。
3. Batch 2 三线并行（30/30 完成 + 零重训纯 Unit 地图 + Evidence 整理）主报告见 [20261224_m3_batch2_history_and_zero_retrain.md](../evidence/research/20261224_m3_batch2_history_and_zero_retrain.md)。
4. **Batch 3 目标对齐、市场专业化与纯 Unit 产品研究收官**（详见主报告 [20261224_m3_batch3_target_market_product.md](../evidence/research/20261224_m3_batch3_target_market_product.md)，核心规律已沉淀至 [FINDINGS](../FINDINGS.md)）：
   - **Kaggle 32 项全量完赛**：`caliyritwagner/euro-football-v4-m3-batch-3-p0`（32/32 `DONE`，SHA256 零误差），产物落盘于 `artifacts/m3_batch3_v1/kaggle_run/`；统一评估与融合落盘于 `artifacts/m3_batch3_eval/`。
   - **本地零重训全量审计**：A01–A02 水位与去水门拆解落盘于 `artifacts/m3_batch3_audit/`，A03–A05 上轮补齐落盘于 `artifacts/m3_batch3_prev_evidence/`，C2–C4 纯 Unit 独立产品策略落盘于 `artifacts/m3_batch3_product/`。
   - **收拢 Pareto 候选池 `R0–R5`**：主力锁定统一大池 5 种子 `LGBM/XGB 5STATE` 及其等权融合（`ENS_LGBM_XGB_5STATE_EV`），配 `0.60–0.65` 水门与因果分位/Cap 3–5；放弃全面 `split_mcat` 与默认市场均衡权重，暂缓无效 B2×B3 组合重训。
5. Live 仍固定为 `closing_J1_proxy_not_true_T20` 历史对照，成熟时间仍显式记账 `m008_floor_proxy_150m`；不自动晋升 Champion，不修改 Research Base v1。

`2026-27` 永久只读压测：不进 Kaggle 开发包，不参与训练、校准、选参或晋级。
WW、JC、ZC 按各自独立基座开展，不混入 Big5 的比较分母。

## 最小检查

- 项目配置：`python -B -m football_cli doctor`。返回 `CONFIG_OK_ONLY` 只说明配置能读取，不是资产验收。
- 机器生成文档：`python -B code/app/sync_docs.py --root . --check`。检查源文件与视图是否一致，不重写正文。

## 分工与追溯

- 协作红线看 [AGENTS](../../../AGENTS.md)，找模块看 [ARCHITECTURE](../ARCHITECTURE.md)，判断旧结论可否复用看 [FINDINGS](../FINDINGS.md)。
- 只读归档：[总计划](20261221_master_plan_v4.md)、[原实施合同](20261221_execution_plan_m0_m4.md)、[决策原文](20261221_decisions_d01_d171.md)。
- 归档保留原字节；跟随原文中的相对链接，请用[迁移前固定版本](https://github.com/eqhezomt37-dot/euro_football_pipeline/tree/fc0a7d32fd95bea615aa7b5e692bca7f8f2dd8db/docs/nextgen)。
- [证据索引](../evidence/README.md)与[证据路径迁移表](../evidence/MIGRATION_INDEX.md)连接原始收据，不在此重抄。
