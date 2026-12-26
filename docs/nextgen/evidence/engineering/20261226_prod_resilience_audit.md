# PROD-RESILIENCE 现役生产健壮性与容错独立审计（20.8 天实测补证终版）

- **证据状态**：`AUDIT_ONLY`（Dot `2/2 GPT-6.2 Astra Ultra` 原生子代理独立完成 + 主会话 ECS 只读 8 项脱敏取证；零仓库写入、零生产修改、零服务重启、零故障注入）。
- **对照基线**：`origin/main @ 6f711fa814115bd7f16d881609ac20e26499c61e` vs `V4 PRE_CHAMPION @ c5fcc9645379667dfecff9c53b89dfc26c2f40c3`。
- **完整底稿**：`artifacts/m3_mic/prod_resilience/ecs_30d_sanitized_evidence_for_audit.md`、`dot_prod_resilience_final_report.md`。

## 1. 终版裁决与实际观测边界

- **总体裁决**：**现有实测不支持停机**。未证实 P0 业务正确性错误（错场/错盘/过开球新单/非法价/重复结算/未来信息），但存在已发生的局部 P1 可用性事件与源码静态可达的恢复断链/假绿风险。M4 正式发布继续 `HOLD`。
- **真实覆盖区间（不得冒充完整 30 天）**：`journalctl` 覆盖 **`2026-12-05T20:29:04+0800` 至 `2026-12-26T15:52:12+0800`**（约 **20.8 天**，`221,957` 行 / 非 skip `128,977` 行）；去重 `wave_stage` 覆盖 `12-14` 至 `12-25`（`n=40`）；`addons_status` 覆盖 `12-12` 至 `12-25`；`cloud_scheduler_state.json` 备份覆盖 `12-05` 至 `12-17`（`150` 条任务）；`dmesg` 覆盖 `12-05 21:01` 重启至今。
- **明确缺失范围**：`11-26` 至 `12-05 20:29` 日志及重启前 `dmesg` 已轮转；现役运行态 `cloud_scheduler_state.json` 不在 `output/` 下；`12-14` 前无 `wave_stage` 且缺 `data_asof_utc` 与五线标签；`main` 未启用 ModelScope 远端 SHA 读回；主库无历史改期版本表。

## 2. 20.8 天实测延迟、资源与十类事件归类

- **资源快照（12-26 15:52 BJT，非历史峰值）**：2C2G 深圳 ECS，`uptime 20d 18h51m`，`load 0.28/0.16/0.10`，Mem `301/1736 MiB`（可用 `1265 MiB`），Swap `62/4095 MiB`，Disk `15G/40G (38%)`，`0` OOM/Killed，`0` failed units；CPU 耗时（`n=27,220`）`P50=2.29s / P99=2.856s / max=250.033s`。
- **实测延迟（各阶段 P95 不可直接相加冒充端到端 P95）**：
  - 定时器启动偏移（`n=29,652`）：`P50=19s / P95=20s / P99=20s / max=59s`；
  - 去重 `wave_stage`（`n=40`）：启动延迟 `P50=24s / P95=57s / max=110s`；`presnap P50=28s / P95=58s`；`predict P50=38s / P95=100s`；`feed_built P50=16s / P95=44s / max=676s`；`publish P50=3s / P95=4s`。
  - 12-20 三场 Live 快照晚于严格 `T-20` `38.6–40.9s`、决策晚 `52–71s`，吻合正常启动与抓盘时延，不自动认定为故障（但与科研严格 `T-20` 分账）。
- **十类实测事件分级**：
  - **P1（局部可用性故障）**：① 12-05 20:41 `UnpicklingError ×2` 后于 21:01 重启并在 21:19 自动恢复 `early:12-05`；② 12-06 `07:04–08:20` `cloud_scheduler.py` 权限不足约 76 分钟（构成 358 次 `systemd status=2` 的主要同根因簇，非 358 次独立事故）；③ 12-11 缺 `catboost` 致扩展早盘失败（Big5 隔离）；④ 12-12 HTML `PermissionError` 撞定稿截止规则进入 `exhausted/cooldown` 后于 19:32 补救成功；⑤ 12-17 `--early-lane all` CLI 参数错（`exit 2 ×3`，Big5 隔离）。
  - **P2（可容忍异常）**：12-05 21:01–21:02 重启后 4 次真实 `locked` 互斥；12-17 `676s` 慢波；外部源异常（去 PID 误匹配后：`429=0`、连接错 `=0`、ESPN `ReadTimeout=2`、`HTTPError=30`、5Dollar 杯赛 `404=2`、TM `exit 1`）均降级隔离。
  - **P3（正常业务状态）**：`12-07` 至 `12-23` ≥12 天凌晨 `[v2_builder] 历史修订回滚` 局部重放；12-13~16 扩展与 12-22~25 Big5 Early 合法空仓；ModelScope `274` 次 `Commit succeeded`、`0` 报错/重试（缺远端读回证明）。

## 3. V3.4 成熟能力继承、源码 P1 断链与 V4 PRE_CHAMPION 防阻塞审查

- **必须继承的 9 项成熟能力**：销售日/分线日历、`flock`/job 幂等去重、有限重试与 `cooldown`、Early 合规冻结重算与成品重发、Live 逐波与过期保护、主线与扩展物理隔离、可选源降级、成熟结算补查与历史修订回放、`pending_publish` 有限重发。
- **现役共有源码 P1 隐患（`main` 与 `c5fcc96` 主调度同 Blob）**：WW/JC `partial` 缺自动恢复入口；Live 无早盘票时 0 评分兜底告警条件矛盾；SQL 查询异常折返 `[]/False` 且 `systemd` 退出 `0`（假绿）；非 ZC 单场失败扩大至整波；内层 `O_EXCL` 锁遇 `SIGKILL`/重启可能残留至多 6h；ZC 定稿前仅按文件存在跳过。
- **V4 PRE_CHAMPION（`c5fcc96` 最高 `UNIT_PASS`）上线前防阻塞项**：
  1. `pending` 重试会重建 feed 引发公开字段变化与幂等键漂移，应优先按已有 journal 恢复原波次 `prepared` 冻结字节；
  2. 新事务仅上传 1 次 + 远端读回 1 次，短时读到旧 SHA 易误堵，应在剩余操作时间内允许有限次只读回期望字节（不盲重传、守 SHA 与 CAS）；
  3. 日级 `last_error` 与旧 `addons_status*.json` 缺逐线隔离，须区分合法 `done_empty`、缺供 `UNKNOWN`、运行失败，禁以 `EMPTY` 覆盖 `last_good`；
  4. `M0.06` 归档能力已实现并接入 `drift_monitor.py`（未接热路径），未来接入须走**旁路追加**（`ARCHIVE_PENDING/UNKNOWN`），不得挂在发布热路径前自锁。

## 4. 待用户批准的延迟容错候选与 V4 推理资产冻结清单

- **待批延迟容错规则（仅候选，未固化）**：`0–1min` 正常留档；`1–2min` 标慢波并聚合告警；`2–5min` 逐场核对盘口与剩余操作时间、仅异常场隔离；`>5min` 不机械拒单，仍未开赛/停售且报价有效、剩余操作时间满足待批预算即可标迟到继续，否则跳过（补历史禁冒充可执行新单）。
- **V4 完整推理资产冻结清单（Track C-F14 同步纳入）**：模型权重、特征 schema 与顺序、**特征生成器学习参数（如 F14 `f14_attack_defense_params`，强校验 `cutoff_utc <= model_training_cutoff_utc`）**、学习型先验、校准器、策略参数、缺失与冷启动规则、代码/数据版本与 SHA 回执；动态因果状态（如 F09 `team_t/team_ev`）独立管理，绝不与冻结学习参数混淆。
