# 项目交接手册（HANDOFF）

本手册供新窗口快速接管：现役配置以 [部署视图](docs/generated/current_deployment.md) 和 [active.json](model/registry/deployments/active.json) 为准，研究结论查 [模型全景](docs/研究发现与模型全景.md)，晋级规则查 [评估规范](docs/模型评估与实验规范.md)，历史过程见[交接归档](docs/archive/交接历史日志_2026-12-08至12-14.md)。

## 1. 当前线上现役快照（截至 2026-12-14 V3.4 全线投产）

- **五大早盘**：`prod-v34-early-20261214`（`big5.closing_proxy_early.multi.v34_clean-v3.4.0`，`F1_tree75 + zpen=0.30 @ 1.85 + 停推算角`），北京时间 18:55 运行、赛程窗口锚定 19:00；早盘预览按完整销售日 `[19:00, 次日 12:00)`。
- **五大临场**：`prod-v34-live-20261214-j1`（`big5.closing_proxy_live.multi.v34_clean-v3.4.0`，`F0_eq6 + zpen=0.15 @ 1.82`，原生硬终盘 `J1` `σ=0.008`），`live_j1` 为现役评估锚点；结算按 90 分钟常规时间。
- **数据源**：API-Football 提供赛前主裁备用抓取；ESPN 确认首发优先，API-Football 仅补 ESPN 未确认首发。赛前主裁/首发已移除 PitchAPI 抓取；历史和进阶数据仍按独立管道维护。
- **策略**：`route_b_layered`，每场最多一条最强主推；观察名单 6 项；早盘启用 `early_drop_derived_corner=true`（推算角球仅入研究观察）。牌盘漂移熔断、临盘 6h 避雷针、角球跨庄拉升和独立角球 VIP 均已关停；临场 VIP 切换为 `early_live_consensus`（同销售日早盘正式单 `>= 1.90` ∩ 临场正式单同场同盘同向双确认升 `1.5u` 并展示 `★ 重点`，彻底废弃旧 `H0+F2` 概率头加注）。
- **四条产品线**：五大早临主线（V3.4）；`ww_win_dd` 胜/双平早盘辅助池（55 列去跨庄噪列、胜单取消早盘硬去重）；竞彩五大 `jc_big5_2x1` 规则 B（55 列去跨庄噪列）；传足 `zc_leadgen` 任 9 `1,296 元 / 最多 4 票`、任 14 `6,144 元 / 1 票`，采用严格因果 OOF 门槛。
- **运行环境**：深圳单台 `2C2G` ECS 由 `systemd` 定时器和单机 `flock` 串行调度；模型托管看板为 ModelScope `kenny12334/data_board`。V3.4 代码、双轨模型包与看板前端（`5952fa9`）已全线同步至 GitHub、深圳 ECS（SHA-256 与实机加载验绿）及魔搭创空间（`Running`）。

## 2. 最新阶段进展与待办清单

- **2026-12-14 V3.4 全线投产并同步 ECS 与魔搭（均已登记 [研究总账](docs/generated/research_ledger.md)）**：
  - **产品主尺定稿**：竞彩二串一以 `1000` 元一手实赔收益为主；五大全维临盘以纯 `unit` + 不败率/连黑/纯 `unit` 回撤为先；五大早盘稳选以不败率/去走胜率 + 稳健度为先（均已落入 `AGENTS.md` 与 [评估规范](docs/模型评估与实验规范.md)）。
  - **V3.4 双轨 + V7 VIP 锁定并实训上线**：临盘 `F0_eq6 + zpen=0.15 @ 1.82`（Dev 1,183 单，不败 `63.74%`，纯 `unit` `+224.5` / 回撤 `6.5` / 连黑 `4`，26-27 `+11.0`）；早盘 A 档 `F1_tree75 + zpen=0.30 @ 1.85 + 停推算角`（Dev 714 单，不败 `65.55%`，去走 `62.90%`，纯 `unit` `+166.0` / 连亏日 `4`）；纯双确认 VIP（`early >= 1.90 ∩ live >= 1.82`，286 单，整盘仅 `33.2%`，不败 `67.83%`，独立纯 `unit` `+76.0` / 回撤 `4.0`，叠加总临盘纯 `unit` `+262.5`）。
  - **硬终盘 `σ` 零训练连续探针（`EXP-V34-J1-SIGMA-BRACKET`）**：确认 `σ=0.008` 为清晰单峰顶点，正式锁峰不再扩扫。
  - **`v32_new_features.py` 规范球队键隔离排雷（`EXP-V34-V32-CANONICAL-AUDIT`）**：主底表已规范化、36 窗无任何退化、冻结临盘包跨 1.80 翻转 0 单；同时抓出并修复 `scripts/retrain_monthly.py` 漏刷 `big5_v32_s_tier_early_cols.parquet` 的月训隐患，本机已刷新该表并重训出包。
- **2026-12-14 晚间健康体检、S1 止损与扩展线 55 列去噪升级**：
  - **`EXP-V34-HEALTH-AUDIT`**：确认 `margin_sharpe` 黄灯良性、`S1` 第零关资格门裁决 `INCONCLUSIVE` 止损（核实 5Dollar 牌盘历史采集频次存在跨赛季断层）；抓出 ECS `tm_absences_snapshot` 停更 10 天隐患，并补齐本机双周同步脚本 `scripts/sync_absences_local_to_ecs.ps1`（周二/五 09:15 定时任务，已实刷五大 10 批 317 条至 `2026-12-14` 并推送 ECS）。
  - **`EXP-V34-ADDON-DENOISE`**：按扩展线“先纯模型本体+Top-K 裸选、再逐层叠插件与单项 LOO”两阶段流程（已写入 [评估规范](docs/模型评估与实验规范.md) §2.1），证实 55 列 `F1_no_dead_xbm4`（删 2 个恒零列 + 2 个重复计价的 Pinnacle 跨庄噪列、保留有效 `tm` 伤停 3 列；52 列删 `tm` 致二串一收益暴跌 80% 已证伪）在 4 季纯概率 4/4 全降，二串一 Dev 实赔 `+12,734 → +23,862 元`（日 DD 腰斩 `7,891 → 4,023 元`），`ww_win_dd` 叠加取消胜单早盘硬去重后 Dev 由 `70.2% / +13.29u / DD 7.49u` 升至 `73.4% / +27.64u / DD 5.32u`（4 季全正增厚；另复核纯线性 `lin_120` 误杀 117 笔 70.1% 好单，维持 `F1_ens` 不动）。新 55 列扩展包已重训并同步 ECS 验绿，同时提前解除 12-27 降级 Pro 断 Pinnacle 特征依赖。
  - **`EXP-V34-OPPORTUNITY-GATE` 与第 2 批防呆加固**：① G0-a 验证评测与生产选单逐键 0 误差，查明 `1,220 = 1,183 Dev + 37 (26/27)`；② G0-b / G1 零训练重放彻底证伪真报价空场分位漏斗（`A1_fixed / A1_roll84` 真报价角球 `[1.60,1.82)` Dev 71 单不败仅 `46.48%` 实亏 `-11.62u`、`26/27` 真报价牌盘 `[1.60,1.82)` 不败 `38.46%` 实亏 `-4.75u`）及同场角球替换牌单（`A2` 被挤 46 单角球 `+0.99u` 远弱于原 B0 牌单 `+11.39u`）；③ 核查 `X2`（55 列 + `Prior_V2` 已完整吃进 Bet365 1X2/AH/OU，体彩 HAD/HHAD 已在二串一直接套用）直接结案；④ `scripts/eval_benchmark.py` 默认轨修正为现役 `live_j1 + zpen=0.15`，`sync_absences_tm.py` 补齐 10 批次完整性与 7 天新鲜度校验（`--check-health`）。**五大临场 V3.4 现役真报价策略正式封板定型**。
- **待办事项**：
  1. 跟踪 V3.4 首批线上临场波次与次日 `18:55` 早盘实跑，抽查 ECS 调度日志与魔搭 `/api/feed?force=1`，确认早盘推算角球过滤与纯早临双确认 `★ 重点`（`1.5u`）在实盘流水中表现正常。
  2. 后续迭代优化早盘出单量与角/牌结构均衡（当前 V3.4 早盘 A 档以高不败率 `65.55%` 为先）。
  3. 5Dollar Ultra 将于 `2026-12-27` 到期，按计划降级 Pro 并复核请求间隔与 ECS 覆盖；`2027-01-04` 按修复后的 `scripts/retrain_monthly.py` 执行月度例行重训。
- A/B 评估与晋级结论统一按 [评估规范](docs/模型评估与实验规范.md) 输出，基准和榜单由 [统一评测入口](scripts/eval_benchmark.py) 与 [模型实验冠军总榜](docs/模型实验冠军总榜.md) 维护。

## 3. 已拍板核心红线与永久淘汰黑名单

- 研究、回测、推理只读主库，统一使用 `open_readonly_db()`；生产更新走正式调度。不得在 `2C2G` ECS 上训练或运行重型回测。
- Windows 下处理 `match_id` / `fixture_id` 等无符号 32 位大整数 ID 一律显式使用 `np.int64` / `"int64"`，严禁 `.astype(int)` 触发有符号 `int32` 静默溢出（旧 Parquet 负数 ID 按 `raw + (1 << 32)` 还原）。
- 比分按 90 分钟常规时间；销售日北京时间 12:00 切日；早盘 18:55 触发、窗口从 19:00 起；临场 `T-20` 触发、对外展示 15 分钟。同一球队同一比赛日最多一场。
- 评估先比较红黑走、不败率与覆盖，再比较连黑、连亏日、纯 `unit` 和实水日级回撤，最后看纯 `unit`、实盘港水 PnL / ROI；不得只按 ROI 排名。临盘现役基准是原生 J1 36 窗 `live_j1`，不可退回无抖动旧 OOF。
- watchlist 6 项只观察不推正式单；早盘禁推模型推算角球；不得恢复牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄 VIP、独立角球 VIP 或旧 `H0+F2` 概率头 `1.5u` 加注（现役 VIP 仅允许 V3.4 纯早临同场同盘同向双确认 `early >= 1.90 ∩ live >= 1.82` 升 `1.5u`）。
- `L5b` 旧 `+147u` 等无抖动旧账已被 2026-12-14 干净双轨北极星复核替代；`A8-30` 已弃用，禁止作为候选或安排前向影子。
- 永久止损的产品与策略：M2 次级联赛外盘干净池、M2 主任模型/迁移/救腿/细粒度挑池与进球线；竞彩 `TTG/HAFU`、传足盈利化；纯赔率不带基本面、`cap>1`、单平腿、低于规则 B 的总赔门槛、`1X/X2`；传足不加欧战剔除开关或 S 级人工标签。
- 永久止损的插件与模型方向：`A8-30`、牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄/独立副赛道、同场 `top1-top2` 门控、6 族分歧/共识门控、球角盘口漂移熔断、V4.0 参数头替换高分选单、角球独立拆训及角球专项特征注入、**同盘口跨庄择优执行（`X1`，用户拍板永久不做）**、**五大临场真报价分位漏斗扩量（`A1_fixed / A1_roll84`）与同场角球替换牌单（`A2`）**。
- 已证伪的特征与训练路线不得静默复活：`C1_early(decay=0.991)`、`F2+F5` 重训、分品类衰减、半月/开季加速重训、`Over` 放宽、`bm_goal_disp`、跨庄反对踢单或跨庄强挺救单、M2 进球玩法；以及 `F15_role` / `F08_pin` / `F09_tm` / `HK_move` / `Move_T20` / `v25_h1_pace` / `v25_ha_prior` / `deep_features`、异构新族和六族 HPO/E1/E3/COMBO。
- 保留已评估资产：V3.0 回滚包不可删；研究工具和历史数据修复脚本不得仅因暂未在线调用而清理。上游缺盘、延期、取消和队名漂移按入口去重、唯一匹配及缺失门禁处理，不补造数据。

## 4. 新窗口第一步自检命令与文档导航

```powershell
Set-Location "D:\euro_football_pipeline"
Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" | Select-Object ProcessId, CommandLine
git status --short
Invoke-RestMethod -Uri "https://kenny12334-data-board.ms.show/api/feed?force=1" -TimeoutSec 20 | Select-Object updated_at_bjt, slot, current_sales_date
python -B code/app/sync_docs.py --check
python -B -m pytest -p no:cacheprovider tests/test_doc_contract.py -q
```

- [模型实验冠军总榜](docs/模型实验冠军总榜.md) · [模型评估与实验规范](docs/模型评估与实验规范.md) · [研究发现与模型全景](docs/研究发现与模型全景.md)
- [数据口径与运行手册](docs/数据口径与运行手册.md) · [线上运维与排障手册](docs/线上运维与排障手册.md) · [交接历史归档](docs/archive/交接历史日志_2026-12-08至12-14.md)
