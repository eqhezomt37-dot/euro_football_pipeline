# V4 历史研究资产归档

原始证据冻结于 V3.5 commit `e722333d05def9691d74019e0c254eaf027be471`（保留旧分支及历史，不重写 Git）。

本次从 V4 工作树移除 **2392 个已跟踪文件、36,903,280 字节**；详细路径、原始 blob/tree SHA 与大小见 [archive_index.json](archive_index.json)。

- 18 棵旧 checkpoint 子树（仅 JSON）、历史日志，以及旧实验 outputs/pipeline/dry_run/runs 下大批生成的 CSV/JSON/TXT 明细。
- 保留报告、实验脚本、ledger、result/run/summary 等核心证据、冻结 manifests、近期 V34/V35 实验，以及已知现役 OOF / add-on 训练入口依赖的目录（除历史日志）。
- 本次是从 V4 当前 Git 树归档移除，不是对本机数据库、缓存、模型包、未跟踪 RawOOF 的清理。旧实验脚本可能需要从归档恢复历史明细后才能重放；不是全仓依赖测试通过的证明。
- 不允许把已归档的旧 checkpoint 重新混入新协议训练。后续实验明细进入 output/v4 或受控资产存储。

2026-12-16 依赖静态复核（V4 `22064d0`）：检查 354 份 Python 源码文本（生产、模型、脚本、V4、研究和测试）及归档索引，未找到现役读取归档的完整路径字符串；71 条实验总账的摘要路径均仍在 Git 树，无归档摘要。已确认旧 `EXP-T3-ENSEMBLE-WEIGHTS/summarize_results.py` 会读取已归档的 `outputs/metrics.csv` 和 `outputs/weights.csv`。只查旧证据时用下述独立历史工作树，不要在 V4 恢复旧 checkpoint 或重算覆盖报告。此为静态路径及同目录读文件检查，不能证明动态路径和全仓测试全部通过。

## 查阅与恢复

历史证据：[V3.5 固定归档](https://github.com/eqhezomt37-dot/euro_football_pipeline/tree/e722333d05def9691d74019e0c254eaf027be471/research/experiments)。

需要完整历史目录时，在另一工作树只读检验：

```bash
git worktree add --detach ../football-v35-archive e722333d05def9691d74019e0c254eaf027be471
````

不要在运行补库或训练的工作树直接切换或执行 git clean。Git 历史体积不会因本次归档自动缩小。
