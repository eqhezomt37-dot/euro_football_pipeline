# 欧洲主流足球赛事数据与预测工程

整理欧洲五大联赛、欧洲非五大联赛、国内杯赛、欧战和国家队赛事的赛果、盘口、阵容与进阶统计，并内置零泄露预测模型。荷乙（Eerste Divisie）永久排除。代码、配置与测试优先于文档。

- 项目里程碑、版本原则、`M1–M4` 多生态路线与研究定级：[研究发现与模型全景](docs/archive/研究发现与模型全景.md)。
- 模型评估与 A/B 实验规范：[模型评估与实验规范](docs/模型评估与实验规范.md)。
- 统一北极星成绩与晋级记录：[模型实验冠军总榜](docs/archive/模型实验冠军总榜.md)。
- 数据口径和运行命令（含机器特征辞典入口）：[数据口径与运行手册](docs/数据口径与运行手册.md)。
- 本地未入库数据库、大体积 CSV 与模型检查点的表结构、行数、分布和样例（自动生成）：[数据表结构与样本全览](docs/数据表结构与样本全览.md)。
- 数据例外与审计台账：[数据已知事实与例外台账](docs/数据已知事实与例外台账.md)。
- 线上部署、运维排障、回滚与套餐备忘：[线上运维与排障手册](docs/线上运维与排障手册.md)。
- V3.4 历史交接（归档）：[HANDOFF.md](docs/archive/HANDOFF_v34_legacy.md)。
- V4 独立离线重构进度、下一阶段与接手命令：[V4 重构接手手册](docs/nextgen/HANDOFF.md)。
- 机器自动生成真源视图：[当前部署](docs/generated/current_deployment.md)、[模型配方](docs/generated/model_evolution.md)、[特征中文辞典](docs/generated/feature_dictionary.md)、[实验总账](docs/generated/research_ledger.md)。
- 实验统一账本与归档：[research/ledger.csv](research/ledger.csv)（长模型 ID 注册表见 `model/registry/__init__.py`）。
- 外部专家原版审计与研究归档：[首次完整审计原版](research/audits/2026-12-02_expert_audit_original.md)、[特征与模型研究专题原版](research/audits/2026-12-02_feature_model_research_original.md)。

## 数据从哪来

| 来源 | 提供什么 | 获取方式 |
| --- | --- | --- |
| 5DollarFootballAPI | 赛程、Bet365 盘口、比分、角球、红黄牌，赛果以它为主 | API |
| ESPN | 球员名单、换人、阵型、球队基础统计与确认首发 | API |
| API-Football | 赛前主裁备用源；仅在 ESPN 缺少双方确认首发时补查 | API |
| PitchAPI | 历史与进阶统计、非点球 xG；赛前主裁和首发抓取已移除 | API |
| Football-Data.co.uk | 12 联赛历史与当季赛果、犯规与收盘线 | CSV 下载 |
| ClubElo / eloratings.net | 俱乐部跨联赛与国家队赛前 Elo（实时增量更新） | CSV / TSV |
| BetArchives | 次级联赛角球/牌数盘口历史存档（已停用新抓） | 本地 `--fill-only` 回填 |

全项目核心链路已全面 API/CSV 化（BetArchives 仅保留本地历史存档回填）。

## 目录结构

```
code/                      数据同步、导出与业务应用（四层架构）
  core/                    基础设施：common / picks_common / team_lookup / settlement / pitch_data
  ingest/                  外部采集：sync_big5 / sync_secondary / sync_football_data_history / sync_pitch_fixtures_and_officials /
                                    sync_espn_context / sync_presnap / sync_teams / sync_coaches_tm /
                                    sync_absences_tm / sync_betarchives / sync_odds_history_5dollar
  export/                  汇总导出：big5_report / export_context_features
  app/                     业务入口：cloud_scheduler / local_auto_refresh / feed_state / publish_to_modelscope /
                                    run_pipeline / check_freshness / predictions / audit_data / cleanup_runtime / sync_cloud_delta
web_studio/                魔搭创空间轻量 FastAPI + Gradio 会员看板前端与接口
model/                     五大联赛预测模型子系统（五区架构）
  configs/                 冻结与研究模型配方注册表
  core/                    公共模型内核：V2 引擎 / 反对称 / 特征集 / 后处理 / 池筛选 / 评估
  features/                零泄露特征工程：build_big5_v2 与 5 季对齐底座
  pipelines/               统一运行入口：train / predict / predict_daily / monitor_v2 / backtest
  artifacts/               本地构建产物：datasets / weights / predictions（二进制文件不入库）
scripts/                   本机运维与评测脚本：retrain_monthly / eval_benchmark / sync_cloud_delta_weekly / sync_coaches_local_to_ecs
docs/                      进度、特征辞典、研究全景与数据运行手册
data/                      europe_football.sqlite3
  reference/               球队对照表（需要版本管理）
  raw/                     下载缓存（不入库）
  runtime/                 运行日志（不入库）
output/                    导出的中文 CSV，按四大目录分类（不入库）
tools/                     本机自用辅助工具（如 Gemini 网页端换肤与监控扩展，已忽略不入库）
tests/                     pytest 自动化测试（含数据管道与模型内核单测）
```

## 三分钟上手

需要 Python 3.10+，安装依赖：`pip install -r requirements.txt`。

```powershell
# 1. 数据更新与就绪检查
python -B code/app/run_pipeline.py            # 默认增量跑完整轮更新，可加 --skip 跳步或 --full 全量校准
python -B code/app/check_freshness.py         # 检查数据到没到位（加 --strict 作为出单前硬门禁）
python -B code/app/audit_data.py              # 只读数据完整性与已知例外台账巡检

# 2. 五大联赛 V3.4 双轨本地维护与早盘补跑
python -B -m model.features.build_big5_v2 --feature-version v3 --kappa-profile poisson
python -B code/app/check_freshness.py --check-v2                # V2 部署指针、数据集与模型包门禁
python -B -m model.pipelines.predict_daily --date YYYY-MM-DD --engine v2 --track early --fetch-oddspapi --record
# ECS 每日北京时间 18:55 触发早盘（赛程窗口与对外展示锚定 19:00），逐场 T-20 跑临场
# all_20（剔除 6 项观察玩法），早盘 >=1.85 且停推算角、临场 >=1.82（zpen=0.15），min_hk = 0.76；详见 docs/generated/current_deployment.md

# 训练、单轨预测与 Walk-Forward 研究入口
python -B -m model.pipelines.train --config v34_early_clean --track early
python -B -m model.pipelines.train --config v34_live_clean --track live
python -B -m model.pipelines.predict --config v34_early_clean --rel-round 4 --top-k 8
python -B -m model.pipelines.backtest --config v34_early_clean --split holdout

# 3. 回归测试
python -B -m pytest tests -p no:cacheprovider -q
```

现役为 V3.4 早临双轨包（早盘 `F1_tree75 + zpen=0.30 @ 1.85 + 停推算角`、临场 `F0_eq6 + zpen=0.15 @ 1.82`，原生硬终盘 `J1` `σ=0.008`），采用 `route_b_layered` 早临分层纯主推（6 项观察名单）；牌盘强上漂硬熔断、临盘 6h 避雷针、角球跨庄拉升和旧 `H0+F2` 概率头加注均已关停，临场 VIP 采用纯早临双确认 `early_live_consensus`（同场同盘同向 `early >= 1.90 ∩ live >= 1.82` 升 `1.5u` 并展示 `★ 重点`），V3.0 为冻结回滚目标。销售日为北京时间当日 `12:00`（含）到次日 `12:00`（不含），早盘 `18:55` 触发、赛程窗口从 `19:00` 起算，临场按各场 `T-20` 触发，同一开球时刻才同波。次日 `08:00` 热备后用 `--ckpt-only` 滚动现役检查点。包名和参数见[当前部署机器视图](docs/generated/current_deployment.md)。

改期或特殊赛况保留原销售日记录与早盘合同直至结算，临场暂停更新。红单照常，特殊赛况非红、终止或到期无有效赛果的单折叠撤回并从黑单统计排除。看板赛果沿用红、走、黑三档。

密钥放在项目根目录的 `.env`，已加入忽略列表，环境变量优先：

- `FIVEDOLLAR_API_KEY`：5Dollar 赛程、盘口、赛果
- `API_FOOTBALL_KEY`：赛前主裁备用源；ESPN 未确认双方首发时按需补查
- `PITCHAPI_KEY`：历史与进阶统计；已不用于赛前主裁或首发抓取
- `ODDSPAPI_API_KEY`：可选，赛前皇冠/平博实时角球与牌盘核价

## 回答“预测今日某联赛”

先确认数据更新到位，再跑五大联赛推荐脚本（默认全天混排、只读不发外网）：

```powershell
python -B code/app/check_freshness.py --date 2026-11-24 --league 西甲 --strict
python -B -m model.pipelines.predict_daily --date 2026-11-24 --league 西甲 --engine v2 --track early
```

脚本按北京时间当天 12:00（含）至次日 12:00（不含）推测销售日，在「盘口来源」列明确区分赛前快照（`#ID`）、历史表回退（`收盘线`）与 `待核实`；竞彩收录、窗口边界和过期赛程仍需按需核实。命令与详细规则见[数据口径与运行手册](docs/数据口径与运行手册.md)。

真实预测写入数据库，不允许事后补造：

```powershell
python -B -m model.pipelines.predict_daily --date YYYY-MM-DD --engine v2 --track early --record
python -B code/app/predictions.py --settle-v2 --export-v2-csv output/每日推荐/v2_tables
```

## 队名与中文名

所有导出表的队名列都使用中文：五大联赛、次级联赛、欧战和杯赛统一按 `data/reference/球队对照.csv` 的 `标准中文名` 输出，并支持按 `联赛/赛事` 上下文自动消歧跨类型同名（如国家队与俱乐部）。对照表里没有中文名的低级别杯赛球队保留英文原名，不会留空。

```powershell
python -B code/ingest/sync_teams.py --names-only   # 单独刷新导出表队名
```

完整流程的最后一步会自动执行它。同上下文内名称对应多个球队且中文名不一致时，会写入 `output/分析基础/球队中文名冲突.csv`。

## 手动运行的两个脚本

- `python -B code/ingest/sync_betarchives.py --fill-only`：可见浏览器新抓已停用，仅保留 `--fill-only` 把已有 BetArchives 历史存档本地回填进次级联赛盘口表；`output/次级联赛/01_盘口.csv` 每次重新生成后，`run_pipeline.py` 会自动执行此回填。
- `python -B code/ingest/sync_football_data_history.py --current-only`：更新 Football-Data 历史赛果与盘口，导出 `output/历史基座/01_FootballData历史赛果与盘口.csv`。
