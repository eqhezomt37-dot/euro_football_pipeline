# 项目交接手册（HANDOFF）

本手册供新窗口快速接管：现役配置以 [部署视图](docs/generated/current_deployment.md) 和 [active.json](model/registry/deployments/active.json) 为准，研究结论查 [模型全景](docs/研究发现与模型全景.md)，晋级规则查 [评估规范](docs/模型评估与实验规范.md)，历史过程见[交接归档](docs/archive/交接历史日志_2026-12-08至12-14.md)。

## 1. 当前线上现役快照（截至 2026-12-14）

- **五大早盘**：`prod-v33-early-20261207-c1`，`V3.3 C1`，北京时间 18:55 运行、赛程窗口锚定 19:00；早盘预览按完整销售日 `[19:00, 次日 12:00)`。
- **五大临场**：`prod-v33-live-20261214-c1-j1`，原生 `J1` 36 窗抖动版，`live_j1` 为现役评估锚点；保留 `equal_6fam`，结算按 90 分钟常规时间。
- **数据源**：API-Football 提供赛前主裁备用抓取；ESPN 确认首发优先，API-Football 仅补 ESPN 未确认首发。赛前主裁/首发已移除 PitchAPI 抓取；历史和进阶数据仍按独立管道维护。
- **策略**：`route_b_layered`，每场最多一条最强主推；观察名单 6 项。牌盘漂移熔断、临盘 6h 避雷针、角球跨庄拉升和独立角球 VIP 均已关停；临场 VIP `1.5u` 暂停，全单统一 `1.0u`。
- **四条产品线**：五大早临主线；`ww_win_dd` 胜/双平早盘辅助池；竞彩五大 `jc_big5_2x1` 规则 B；传足 `zc_leadgen` 任 9 `1,296 元 / 最多 4 票`、任 14 `6,144 元 / 1 票`，采用严格因果 OOF 门槛。
- **运行环境**：深圳单台 `2C2G` ECS 由 `systemd` 定时器和单机 `flock` 串行调度；模型托管看板为 ModelScope `kenny12334/data_board`，当前正常运行。

## 2. 当前在研进展与待拍板项

- Tier 3 统一北极星基准升级中；无泄漏早盘 `tree75 + 瘦身插件 + 门槛重扫` 已通过完整北极星验证。
- 五大临盘 `live_j1` 维持 `eq6 + σ=0.008` 守擂：`EXP-T3-J1-CLOSING-SIGMA`（硬终盘 36 窗同 `seed=42` 完整北极星初筛）已实证放大抖动（`σ=0.020 / 0.035`）导致不败率单调下滑（`64.21% → 63.66% → 63.13%`）、回撤恶化且近两季走弱，已淘汰，不再补跑 `seed=2024`。
- `model/features/v2_schedule_reader.py` 已改为直接只读 SQLite；研究、回测和推理不得写生产主库。
- `model/features/v32_new_features.py` 继续严格隔离，留待 `2027-01-04` 月训统一刷新底表后评估。
- 5Dollar Ultra 将于 `2026-12-27` 到期，按计划降级 Pro 并复核请求间隔与 ECS 覆盖。
- A/B 评估与晋级结论统一按 [评估规范](docs/模型评估与实验规范.md) 输出，基准和榜单由 [统一评测入口](scripts/eval_benchmark.py) 与 [模型实验冠军总榜](docs/模型实验冠军总榜.md)维护。

## 3. 已拍板核心红线与永久淘汰黑名单

- 研究、回测、推理只读主库，统一使用 `open_readonly_db()`；生产更新走正式调度。不得在 `2C2G` ECS 上训练或运行重型回测。
- 比分按 90 分钟常规时间；销售日北京时间 12:00 切日；早盘 18:55 触发、窗口从 19:00 起；临场 `T-20` 触发、对外展示 15 分钟。同一球队同一比赛日最多一场。
- 评估先比较红黑走、不败率与覆盖，再比较连黑、连亏日、纯 `unit` 和实水日级回撤，最后看纯 `unit`、实盘港水 PnL / ROI；不得只按 ROI 排名。临盘现役基准是原生 J1 36 窗 `live_j1`，不可退回无抖动旧 OOF。
- watchlist 6 项只观察不推正式单；不得恢复牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄 VIP、独立角球 VIP 或临场 `1.5u` 加注。
- `L5b` 旧 `+147u` 等无抖动旧账已被 2026-12-14 干净双轨北极星复核替代；`A8-30` 已弃用，禁止作为候选或安排前向影子。
- 永久止损的产品与策略：M2 次级联赛外盘干净池、M2 主任模型/迁移/救腿/细粒度挑池与进球线；竞彩 `TTG/HAFU`、传足盈利化；纯赔率不带基本面、`cap>1`、单平腿、低于规则 B 的总赔门槛、`1X/X2`；传足不加欧战剔除开关或 S 级人工标签。
- 永久止损的插件与模型方向：`A8-30`、牌盘强上漂熔断、临盘 6h 避雷针、角球跨庄/独立副赛道、同场 `top1-top2` 门控、6 族分歧/共识门控、球角盘口漂移熔断、V4.0 参数头替换高分选单、角球独立拆训及角球专项特征注入。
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
