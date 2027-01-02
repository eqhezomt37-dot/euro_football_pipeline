# M4 Slim39F：离线候选，不是生产发布

**裁决：仅可进入隔离影子验收。不切线上。** 本工具不碰既有 54F Release、生产注册表、采集进程或 `active.json`。五态逐行复现，不等于在真实赛前时刻拿到了全部源，也不等于历史成交或上线获批。

## 从已训练模型封包（0 新拟合）

在本隔离提交根目录，Python 环境包含项目依赖和现有冻结 LGB/XGB 兼容版本。`D:/v4_local_runs/overnight_20270101/wave_b/cells` 为输入，`OUT_NEW` 必须是不存在的候选目录。任务回执已有候选，可直接复用。

```text
python -u -B -m release.m4_slim39 --cells D:/v4_local_runs/overnight_20270101/wave_b/cells --destination OUT_NEW --expected-grid-sha 356b2e28b72c673736c12015e931e79414aca7aa70e36723343231e3ed7092f9
```

独立登记的候选模型清单 SHA-256：`7b6ac6d172145df4472429cdb08bb76e02366f5a31580b18daf665ed82ea12df`。源：已冻 Wave B Slim39F，输入数据 strict7_v7；球+角 48 月，牌 36 月。每头五种子、每种子各一个 LGB 模型和一个 XGB 模型（LGB 理论市场先验残差 / XGB 按合法状态经验先验残差，共 20 个模型文件），裁判资格不充当概率；39 列按签名列名投影、原生缺失，margin_sharpe 限幅，不把 54F 旧头改名当新头。历史金本核验只比较强键、五态和 EV，不投影压力赛果。

## 真包输入，不得现场造金本

本地已证：冻结概率逐行 20,514 数值行、514 场，最大五态与 EV 差为 0，非法概率为 0。尚未证明：任一真实实时波上的独立源供应、同波端到端金本与真实 2C2G 资源。AGY 需在候选代码之外登记以下素材 SHA；不能用本入口的输出反填 expected。

- 目录 `packet/`：`packet.json` schema=`m4-slim39-shadow-wave-v1`；`decision_at`、`started_at`（真实启动日志时间）、模型 `release_sha256`、独立 FIFA 授权单 `fifa_sha256`、冻结代码 `code_sha256`、`files`（精确列举下面六件的 SHA-256）。代码指纹可用 `python -B -c "from verification.slim39_wave_candidate import code_pin;print(code_pin())"` 在已审提交上获取，比对后登记。
- `rows.parquet`：当前未结算、未镜像、按经济方向的完整双边 T−20 原始行，39 项原始数值特征（保留 NaN）、两个 ID 均为 int64、机会强键、盘口类型/市场/方向、原始报价及类型、五态理论先验、资格/已赛场数/裁判有效性。不得传入赛果/修订后指标，不能以收盘代理冒充可采集 T−20。输入已按 round 5+ 合同供给。
- `proof.json`：同波每个 `<match_id>/<opportunity_key>` 的领域事实，每项 `{source_id, available_at, value}`。特征、盘口和资格必须由上游真实单独证据提供；不能从要验的数据行自填。固定场次表 `fixtures.json` 是 `match_id → {season, kickoff_utc, home, away}`，双方均为 `[league, stable_id, cn_name]`。
- `earlier_today.parquet`、`history.parquet`、`issued.json`：当日先前波候选、过去 60 天成熟历史和已出单顺序（`[[match_id,opportunity_key], ...]`）。前二者非空时必须是同码同包的 `score_stage=post_mirror`、`model_recipe_id=m4.slim39.<release_sha256>.<code_sha256>`，保留原波证据时间；空账用真实、预签的空文件，不得把缺文件当作空账。冻结门槛 EV>0.10 / 港赔≥0.70 / 成熟历史 Q70 / 动态30%、至少2、无硬5；对剩余额度按日内已出票重放，不追回旧单。
- `fifa/`：独立 `calendar.csv`、该窗口应到俱乐部 `roster.csv`、实收 `export.csv`、`fifa.json`（schema=`m4-fifa-asof-v1`，calendar/roster/export 各自的 source_id、sha256、published_at、received_at，calendar 另带 covered_from/covered_to）。数据齐备、没有参赛/没有受窗口影响才是 0；不拿最近一次名单、文件修改时间或“库里没找到”证明本次完整。
- `golden.parquet`：独立参考端同包同码、同价格、同闭市时钟但不是这次候选输出。需包含两头的代表性混合波。按 `decision_at,match_id,opportunity_key` 对齐：逐行五态、EV、合法掩码、资格、选单及价格；参考须有 packet 和 release 两个身份列。

## Linux 2C2G 隔离演练

不接生产，输入只读。AGY 使用已装相同依赖的隔离容器或 VM；限制实际 2 CPU / 2 GiB、cgroup v2、空白临时目录。仓库和冻结数据只读，专门给 `<repo>/data/runtime/_pytest_tmp` 挂独立临时可写目录（公共测试夹具硬编码该处）。不给生产凭据、线上库和发布目录。独立注入已经审过的 `PACKET_SHA`、`GOLDEN_SHA`，不在现场重签待测输出。若没有独立金本/源，停在离线候选，不能把 smoke 升作上线通过。

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/code"
python -u -B -m verification.slim39_isolation_drill \
  --package /in/candidate --release-sha256 7b6ac6d172145df4472429cdb08bb76e02366f5a31580b18daf665ed82ea12df \
  --packet /in/packet --packet-sha256 "$PACKET_SHA" --fifa-dir /in/fifa \
  --expected /in/golden.parquet --expected-sha256 "$GOLDEN_SHA" --scratch /scratch/new-wave
```

收回 `drill.json` 及连续日志：真实波输出强键逐行验签、真实 cgroup 资源/峰值/OOM，另跑已知空单、缺供、迟到301秒、临时指针回退字节一致四个公共控制用例。这四例是隔离夹具，不冒称在生产场景实际切换；检测到错误、期限越界、无支持证据或资源未知即不通过。没有影子波，不得进生产；正式准入仍需 AGY 按 M4 原版 shadow/monitor/rollback 门验收。

### 无实时包时可先做的模型层演练

随本单的 `outputs/bundle/corpus8` 只有 8 场 314 行模型输入和历史概率金本，**无赛果**，不替代上面的真实单波。可先把它连同已签的模型候选挂到 Linux /in/，无需等待采集或重新训练：
```sh
python -u -B -m scripts.probe_slim39_cpu --package /in/candidate --model-sha 7b6ac6d172145df4472429cdb08bb76e02366f5a31580b18daf665ed82ea12df --corpus /in/corpus8 --corpus-sha 31a17ea945d67f4bdda77b818e6ff5bb8048f7c55efd3b9f9a341677a2f525bd
```
本轮在 Windows 独立工作树单线程实跑，装包 2.24 秒、314 行推理 0.27 秒，峰值约 304 MiB；不是 Linux 限额内的进程树吞吐承诺。
