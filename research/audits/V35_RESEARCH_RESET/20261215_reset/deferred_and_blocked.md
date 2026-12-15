# V3.5 Research Reset：延期、阻断与待主理人审批清单

- **生成时间**：2026-12-15（隔离分支 `audit/v35-research-reset-20261215`）

## 1. 明确延期项（保护后台补库与 ADR-007 排期，今晚主动不做）

1. **所有主模型 L2 / L3 重训（含 `EXP-V33-OVERNIGHT` 补训、V3.5 四季大重训）**：
   - **延期原因**：5Dollar Ultra `19/20–21/22` 3 棒全自动补库（PID `15040/26500`）与 Transfermarkt 历史伤停补库（PID `17928`）正在本机运行，2026-12-27 降级 Pro 前的数据抢救优先级最高；且待三季历史到位后用 `21/22` 暖机 + `22/23–25/26` 四季 Dev 一次性联合评估性价比更高。
   - **续跑条件**：确认 `output/logs/backfill_1922_ultra.log` 全部 3 棒圆满收工并通过只读完整性验收后，再启动 P2 四季重训。
2. **S1-A 早盘特征管线合并与 `predict_daily.py / predict_addons.py` 热路径瘦身**：
   - **延期原因**：遵循 `ADR-007 §3`，安排在补库验收后随 P2 四季大重训一并推进，不在夜间触碰生产推理热路径。
3. **退役策略死分支清理（如 `H0+F2` 概率头加载代码等）**：
   - **延期原因**：`active.json` 仍保留 `prob_head_path` 引用，需先核全调用图和回滚兼容性后另立独立工程 PR。

## 2. 待主理人审批后才能执行的清理与迁移操作（当前 0 物理删除）

1. **本地过期可重建缓存清理（10.69 GB，186,847 个文件）**：
   - `cleanup_runtime.py --dry-run --keep-days 14` 已通过全部正式引用完整性校验；批准后执行：
     ```powershell
     python -B code/app/cleanup_runtime.py --apply --keep-days 14
     ```
2. **Git 工作树冗余文件清理（白名单见 `cleanup_plan.csv`，34 项）**：
   - 第一批低风险候选：`1,032` 个历史双后缀 `.manifest.manifest.json`（`98 KB`，经全仓检索现役代码 0 引用、0 写入）以及非受保护目录的历史 `checkpoints/.b0_eval_cache`（`2,267` 文件 / `324.5 MB`）。
   - 第二批归档迁出 Git 候选：`17` 个体积 `>= 1 MB` 的 Git-tracked 明细 JSON/CSV（合计 `30.57 MB`，含刚提交 `e722333` 中 `EXP-V35-M1M2-POLICY-AUDIT/summary.json` `2.77 MB`），建议转本地受保护归档，Git 仅留报告与索引。
3. **`research/ledger.csv` 正式升代迁移**：
   - 当前原文件一字未动；新 typed 预览已生成在 `ledger_v2_preview.csv`（修复 `BUG-09` `r5_unit` 混用并补全分层判词），经审阅后决定是否替换并同步 `sync_docs.py`。
4. **把 `audit/v35-research-reset-20261215` 上的 P0 评估器修复合回 `refactor/v35-architecture`**：
   - 本分支只改动了评估器与契约单测，未改 `main`、ECS、魔搭或现役部署指针；明早确认报告后可一键 merge 到 `refactor/v35-architecture`。
