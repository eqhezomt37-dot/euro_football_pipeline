# Early 43F + Live 54F 双线切流操作清单（2026-12-30）

当前仍禁止切流。父分支 Live 适配未接真实逐波独立录制/当日已出单前缀对账，Early 同样缺原始证据生产者；本轮补齐 Early 冻结工具、验签、独立切换及共同前4轮预过滤，不声称现场已验收。

## 1. 固定资产、零选型压力体验

主仓 `model/artifacts/v4_prod/big5_early_v4/` 仍为空预留。本轮烟测真实 3,784 行/96 场，2 fits（仅 seed42，两种树），用时 8.33 秒、峰值 1806.3MiB；重载预测差异为0，非法质量0。该烟测包的 `smoke=true`、2拟合，生产验签永远拒绝。正式包 182,056 行、36个月成熟截止 <2026-07-01、5种子×双树=10 fits；不读26-27，不复用历史窗最后月代替完整冻结，固定43列顺序。当前估计 5–12 分钟、3–5 GiB（样本外推，未实测正式拟合），交 AGY 本机后台，使用 6 线程、单进程。

以下命令仅由 AGY 在独立已验收工作区实际执行，明确唯一输出路径，本轮没有写入主仓资产：

```powershell
$env:PYTHONPATH='code;.'
$env:PYTHONDONTWRITEBYTECODE='1'
python -u -B -m scripts.v4_early43f_freeze --threads 6 --out D:\euro_football_pipeline\model\artifacts\v4_prod\big5_early_v4
$P='D:\euro_football_pipeline\model\artifacts\v4_prod'
$E=(Get-FileHash -Algorithm SHA256 "$P\big5_early_v4\MANIFEST.json").Hash.ToLower()
python -u -B -m scripts.v4_live_cutover verify --lane early --assets $P --manifest-sha $E
python -u -B -m scripts.v4_live_cutover verify --lane live --assets $P
python -u -B -m scripts.v4_early43f_cutover_parity --assets $P
python -u -B -m scripts.v4_early43f_stress --assets $P --manifest-sha $E --out D:\euro_football_pipeline\artifacts\v4_early_contract_v2\stress_frozen_43f_v1
```

上述固定压力命令只评估完整冻结权重，预检27,452行/656场中25,866行、652场符合现有重建时点及 ALL20 来源，1,586 行排除（含 BTTS/未知来源），25,866 行全理论先验可计算。预测前不读取压力结算，预测结束后才连接成熟标签，严格不训练、不调参、不选型。初段同配方成熟历史冷启动，之后只滚动此前成熟观测，不将整季成绩回流设参。独立 V3.4 历史复刻旧母集资料可作背景；如存在经 AGY 验签的早盘同钟逐单档，添加 `--v34-dev 路径 --v34-dev-sha SHA --v34-stress 路径 --v34-stress-sha SHA`。没有同钟档时 V3.4 压力项缺证，不冒充0单。15列主战表与6列真盘护栏输出到新目录；真实 2C2G 验收不能被本机重建压力结果代替。

Live 生产资产实际已归位为 `big5_live_v4/dual/`、`card/` 与 schema/F14；验签器现直接使用这个目录，也保留旧研究目录显式只读核验。Live min_season_round=5 改变策略身份，请 AGY 以新的 release 和旧原权重 SHA 生成新的生产外层清单，不覆盖旧 release 记录；禁止将旧清单的 release ID 冒充新配方。

## 2. 调度、前四轮、正式门禁

两线均从原有 `run_daily_v2` 路由，用 `prod` 和 `prod_live` 独立选择；默认仍是 V3.4，WW/JC/ZC 独立轨不变。Early43F 是完整双树（没有牌专头/F14），Live54F 是原双树＋牌残差；共享合法五态、镜像、严格 EV>0.06、港水>=.70、60天成熟历史q70（等于门槛可入）、当前波/批优先池可见场数×30%向上取整、至少2、无固定5上限。按双方已赛最少场数+1作为当时已知赛季轮数，先对当前/历史机会整场过滤 <5，再做镜像、报价门槛、历史分位和容量，不删事后选中名单。配置为可调但冻结身份变更须重新验收。

- Early 18:55 调度；真实 presnap freeze 在18:55–19:00（截止仅此），严格 19:00 以后开球进入新底座，单销售日单批，拒绝重选已发批次。严格43F上下文、FIFA与教练原始来源需可核验；禁止用 Live S-tier 或 F14 重建。
- Live严格 T−20 波；延后执行不能扩大数据截止。两线分别 `V4_EARLY_*` / `V4_LIVE_*` INPUT_ROOT、ASSETS_ROOT、CHECKPOINT（传真实冻结滚动状态检查点），调度传真实 roster。原子 packet/manifest/signature/prefix/data schema 见父清单。
- Early原生 --record 调用仅接到独立 V4 暂存/私账回执，不将概率伪装成 V3.4 score 写旧预测记录；真实旧业务台账续接与 Early WW/JC/早临发布重复分支必须验清。**任何替代台账尚未接通，都不能正式切换 Early。** 现役副线不切换，模拟测试不等于真实发单。
- 现场先在隔离 Linux 2C2G 不跑 Shadow，核验实际 CPU/RSS/swap/flock、正常/空/缺盘、真实原始时点、已发单前缀、M0.06原始留痕、试验私库发布读回与不可变指针回滚。不得在真实生产库演练。
- 独立验收回执 `live_cutover_acceptance_v1` 必含 `release,pointer_before,sequence_sha256,environment=isolated_linux_2c2g` 及 `strict_t20_raw,reconciled_prefix,actual_publish_readback,normal_empty_missing,rollback_readback,resource_pass`；Early 另需 `early_43f_sources,early_ledger_continuity,early_addons_unchanged`。这些字段必须由真实底层证据支持，不能自报 true。

## 3. 正式另行批准后的双线原子切换与回滚

AGY 暂停调度、清空在途任务、获取真实 scheduler lock；验证五线现有不可变 Release/指针 SHA 及真实业务回读。每次仅修改自身 JSON 字符串字节、保留 BOM/CRLF 和其余键。单线备份不同路径。先完成一条线再用**当前**新 SHA 切另一条，两个预检回执必须绑定各自切换前 SHA。

```sh
# Linux，AGY真实路径变量；未到审批或验收失败不要执行
python -u -B -m scripts.v4_live_cutover switch --lane live --assets "$ASSETS" --pointer "$ACTIVE" --backup "$L_BACKUP" --expected "$BEFORE" --scheduler-lock "$LOCK" --preflight "$L_ACCEPT" --preflight-sha "$L_ACCEPT_SHA"
python -u -B -m scripts.v4_live_cutover switch --lane early --assets "$ASSETS" --manifest-sha "$E_MANIFEST_SHA" --pointer "$ACTIVE" --backup "$E_BACKUP" --expected "$AFTER_LIVE" --scheduler-lock "$LOCK" --preflight "$E_ACCEPT" --preflight-sha "$E_ACCEPT_SHA"
# 各自独立回滚，选取当前总文件 SHA（不假定另一线已回滚），分别传原备份的 SHA
python -u -B -m scripts.v4_live_cutover rollback --lane early --rollback-release "$E_RELEASE" --assets "$ASSETS" --pointer "$ACTIVE" --backup "$E_BACKUP" --expected "$CURRENT" --backup-sha "$E_BACKUP_SHA" --scheduler-lock "$LOCK"
python -u -B -m scripts.v4_live_cutover rollback --lane live --rollback-release "$L_RELEASE" --assets "$ASSETS" --pointer "$ACTIVE" --backup "$L_BACKUP" --expected "$CURRENT_AFTER_E" --backup-sha "$L_BACKUP_SHA" --scheduler-lock "$LOCK"
```

如有已发错误看板，独立回滚产品指针到原不可变 release 后读回；仅回滚模型字符串不会自动恢复看板。完成两线回滚后总 active.json 原字节恢复（BOM/CRLF亦一致）；回滚其中一线不覆盖另一线。若其他产品键被外部修改，保守拒绝，不强覆盖。恢复定时器后核对下一波、不重复发布、两条副线和 ZC SHA 及原业务输出无回归。
