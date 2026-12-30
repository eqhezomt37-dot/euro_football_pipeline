# Early 43F + Live 54F 双线切流操作清单（2026-12-30）

当前仍禁止切流。父分支实现早临冻结、独立切换和共同前4轮预过滤。本轮 P0/P1 修补后，真实模型NaN合同、业务无裁判牌排除、非正大小盘清洗、独立源到正式 packet 生产器均有本机测试；仍需真实采集证据提供端、业务台账对接和隔离2C2G验收。

## 1. 固定资产、零选型压力体验

主仓正式 Early 已由 AGY 在本轮开始前独立冻结，Owner 指定 MANIFEST SHA 为 `61989de336fa835d010a2dc96902440f3b3e82b61058369c2638c142cd8592bc`，本轮只读验签、不重复训练。历史准备阶段记录如下（仅作已有资产来历）：本轮烟测真实 3,784 行/96 场，2 fits（仅 seed42，两种树），用时 8.33 秒、峰值 1806.3MiB；重载预测差异为0，非法质量0。该烟测包的 `smoke=true`、2拟合，生产验签永远拒绝。正式包 182,056 行、36个月成熟截止 <2026-07-01、5种子×双树=10 fits；不读26-27，不复用历史窗最后月代替完整冻结，固定43列顺序。当前估计 5–12 分钟、3–5 GiB（样本外推，未实测正式拟合），交 AGY 本机后台，使用 6 线程、单进程。

以下为原产物生成命令留档。正式 Early 包已经存在，**只执行 verify 与 parity，不重复执行 freeze**；压力命令是否获批由 Owner 决定。本轮未写主仓资产：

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

## P0/P1 修复验收与采集交接（本次续单）

- [x] 缺失合同 `native_tree_nan_and_uniform_legal_prior_fallback` 与历史兼容：严格 dtype/列、finite 非空值，模型原生NaN明确可用；ID/时间/价格/线、赛季轮数、合法质量不借NaN兜底。真实Dev签名273,252行中有2,366行缺Pitch两列；冻结原件真实缺测样本6场192行预测合法质量0。原训练数据可识别缺首发200行，10个XI列全部为0（非NaN），仅V4显式真缺XI恢复该语义。旧路由不动。
- [x] 无裁判牌机会在当前与成熟历史候选统一标记不可入，原评分保留，不阻塞其它市场。非正总盘/球队大小盘及非法价格在原生报价进派生前先删、派生后再验证；0让球合法；不做非法ID/无穷概率回退。
- [x] 预测进程在 presnap 后、评分前检查 packet；缺时调用 `app.v4_cutover_input.produce`。从 `V4_EARLY_CAPTURE_ROOT` / `V4_LIVE_CAPTURE_ROOT` 对应UTC纳秒目录消费独立采集端的 `capture.ready`（capture.json SHA），核对精确计划/冻结时点、release、已知 roster。所需文件：`matches.json`（已观测真实原始 fixture/quote/snapshot）、`proof.json`（独立列值+来源ID+available_at，含 referee_valid、round、同期五态先验）、`day_prefix.parquet`、`mature_history.parquet`、`ledger.json`、`published_receipt.json`、`maturity_receipt.json`。每个原件 SHA 均在 manifest。ledger 与独立发布/成熟回执引用对应 parquet 摘要、release、可见时点，已发名单必须完全一致；不能用文件 mtime 或事后评分补证明。
- [x] 生产器实际读同一时点之前的 SQLite 原始赔率/阵容，用 snapshot id、完整 payload 及采集时刻复核，实际构表与独立列证据对齐；同波正常共享构表，一场失败只隔离该场，保留 unavailable 和真实错误；不能把未知源伪装 confirmed_empty。目录同盘原子 rename，packet.ready随完整manifest出现；消费端再次检查绑定原件。测试以两个合成真实SQLite记录验证早/临时钟、坏场后到报价、好场有真实原报价但缺首发/裁判及NaN、候选过滤/原子交接/选单/本地发布CSV。
- [ ] **现场真实独立录制端尚未验通。** 本仓现有 raw/M0.06 只记录报价/首发/裁判和采集时刻，不足以证明所有43/54列在该时点可知；本轮没有从特征表反填 proof，也没有伪造历史已发或结算成熟证据。源 adapter 是已实现的交接，不等于已有真实独立记录服务。独立 registrar 必须交实际证据源文件并验清：缺合格来源时失败、不宣称线上已验。对那些字段本身真实缺测的情况，按独立来源审查记 null，不将 unknown 数据时间冒充已观测。
- [ ] 原业务 Early 台账连续性、现场按当前波完整发布/异常场独立保留和2C2G真实端到端仍需实测；模型原件诊断与本机模拟输入链是两个证据，不能拼成现场闭环。

P2仅开发季2026-03：同源36个月卡头40,516训练行 vs全部成熟45,466行，新4诊断fits、1312验证行，最大概率差0.0472，牌内Top1重合141/164；固定其它头和策略时40→43单、同单39、撤1增4，不败50.00→48.84%、纯-1.5→-2.5、实水-4.67→-5.84。保留现36月，不因单窗调候选。早盘Bet365真实归档166场：18:55 1435对→19:00 1490对，共同数值0变化，55迟到对涉及31场；19:00基准42单、61.90%、+6.5，有9单所在场受迟到账影响，0个直接同迟到原生盘。缺对应月度模型权重以及完整18:55 43F点时重建，无法给真实18:55改单量/重合/不败/收益；不伪用2026-07冻结模型回测以前月份。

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
