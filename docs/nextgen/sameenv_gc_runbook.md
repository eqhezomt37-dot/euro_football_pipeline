# 同运行环境球角复验（AGY 后台执行）

结论范围：只隔离**两臂之间球角训练的运行环境**并冻结牌输出，默认训练两臂比较包含报价变化和新增训练机会，不是纯价效应，不替换现役。不在这里运行全量；二选一执行，不可把全本机与异构清单相加。

## 1. 预算与试跑
- `strict7_v7`，31 个登记月中 28 非空；另做一个仅训练 Dev、预测压力季的冻结折。两臂 × 29 折 × 5 种子 × 2 树族 = **580 次球角拟合、0 次牌拟合**。本次仅实跑 1 种子 1 窗 2 轮每模型（4 fits，非400轮）。
- 2023-09 真实全折：原球角训练 196,668 行、挑战者 197,932 行，双方同 3,808 个验证球角合约；928 个牌合约原样复制。Wall 26.09s，峰值 2,284 MiB（Windows 整进程 peak working set）。本机实际两臂 CPU / LightGBM 4.5.0 / XGBoost 2.0.3。每对在同一工作进程同一设备同一种子训练；真实设备取模型配置，不拿 GPU 可见充数。
- ETA规划：旧整轮训练日志29窗前5次球角更新（不含牌）合计 XGB 3,647s、近似39列 LGB 4,057s；两臂×2条6线程工作线约 2–2.5h（全 CPU），不是已完成时长。2进程峰值建议准备至少 6–8 GiB 可用内存。异构不保证相同 ETA，以第一真实分片重估。
- 输入为开发期签名角收盘文件，不是部署时的可见报价。验证/输出始终使用原严格 T−20 候选。所有训练只用 cutoff 前已成熟的 Dev 行，冻结折亦不以压力结果作训练/校准/选型。

## 2. 可直接运行的本机方案（仅 AGY 获准后）
本次 `outputs/launch` 已在本机生成全套清单，**不要再次调用 prepare 到同一路径**；重开批次则换新目录/作业ID。
```powershell
$t="D:/dot_bus/v4_sameenv_corner_and_obs_pick_20270102"
$w="$t/worktree"; $src="D:/euro_football_pipeline/artifacts/v4_true_t20_native_strict7_v7"
$cl="D:/v4_local_runs/corner_close_stress_007d/build/corner_close_dev.parquet"
$anchor="D:/v4_local_runs/overnight_20270101/wave_b/cells/Slim39F"
$tools="$HOME/.gemini/config/skills/cloud-compute-harvest/scripts"
$env:PYTHONPATH="$w;$w/code;$w/model;$tools";$env:V4_RESEARCH_ROOT="D:/euro_football_pipeline"
$env:PYTHONDONTWRITEBYTECODE="1";$env:PYTHONUTF8="1"
Set-Location $w
python -u -B "$tools/watch_and_harvest.py" --spec "$t/outputs/launch/allcpu/watch.json"
# watcher rc=0 且所有本轮回执已齐才合并；故障先查原日志，不换环境重试一侧。
$cells="$t/outputs/launch/allcpu/cells"; $out="$t/outputs/launch/allcpu/paired"
python -u -B -m scripts.v4_sameenv_anchor pair --shards $cells --anchors $anchor --output $out --all --seeds 42 2024 7 100 2025
python -u -B -m scripts.v4_sameenv_anchor pair --shards $cells --anchors $anchor --output $out --window freeze --allow-readonly-freeze --seeds 42 2024 7 100 2025
python -u -B -m scripts.v4_sameenv_score --pairs $out --source $src --out "$t/outputs/launch/allcpu/score"
```
每条命令须 rc=0 才继续。不同阶段的命令分开交 AGY；重新生成例：`python -u -B -m scripts.v4_sameenv_jobs prepare --source $src --close $cl --dest "$t/outputs/new_launch"`（0 fits）。合并核对每个原锚牌五态浮点位模式、双臂环境、训练折时钟/身份、5 种子；均值的两种结合次序最大差须≤1e−12。禁止拿 smoke 做正式评价。

## 3. 异构替代方案（未进行真实云调用）
- `outputs/launch/hybrid/plan.json` 固定两台 Colab T4 各自 15/14 折 XGB；两个 Kaggle CPU 各承担 10/9 折 LGB，本机取剩余 10 折。每个同窗树族两臂绝不拆往不同机器。云端版本未被本机的旧 pip 锁死；每对两臂的真实版本、主机、设备/线程、算法签名有差则立即拒收。物理 GPU 序号/实际型号请另以现场作业日志确认。
- AGY 通过已部署 cloud-compute-harvest 技能私有打包当前提交、已签 strict7_v7 底表及独立 Close 表+回执。不要执行旧 CC31 启动器：那会重训牌。先走真实第一片，然后按已有资源展开。**本工具生成分片与验签，不负责帐号登录、付款、云机申请、自动上传/提交或终止云机会话**。
- 对已挂载签名输入、代码与 `cloud_transfer_guard.py` 的每个云作业：把 `worktree:worktree/code:worktree/model:guard脚本目录` 加进 PYTHONPATH 并在对应 worktree 根运行。例如 `python -u -B -m scripts.v4_sameenv_jobs remote-shard --plan /data/hybrid --shard c1-xgb --source /data/v4_true_t20_native_strict7_v7 --close /data/close/corner_close_dev.parquet --dest /content/unique/out`。其余 shard 取 `plan.json` 的精确名称；Kaggle 加 `--dest /kaggle/temp/<run>-sealed --kaggle-working-root /kaggle/working`；它会核 SHA/CRC，仅把本轮签名文件跨盘发布到 Kaggle 收菜根，summary 最后发布。
- 本机 `hybrid/local-watch-fragment.json` 只含本机片，**不可当作云已启动/完成**。提交云作业后用统一 watcher 将各自 contract（run_id,shard,parts）与实际 Kaggle slug、私有作业号、Colab session/remote_dir/pid_file/log_file 和本地 harvest 路径配齐并监听。只有全分片都收齐、身份/CRC/SHA通过后，逐云分片运行 `python -u -B -m scripts.v4_sameenv_jobs import-shard --contract <任务/xxx.contract.json> --harvest <该片已验签目录> --dest <hybrid/cells>`。随后用上面同一 pair 和 score 命令，改 cells/output 前缀。
- 新代码环境初次运行尚未实云验收。本机/云都只认既定 28 非空开发月+单列压力；不要用多看压力季来选 arm。

## 4. 科学判断
同键真报价角球先比较合法五态 Brier（`true_corner_brier.csv` 以总平方误差/实际合约数加权，双方同样镜像）；策略端看同钟 ALL20 不败率/纯U/实水W/回撤，再独立真盘重选。0/1/半/走均用真实结算，禁止拿推算水当真实成交。两主臂比较的是“全部可用收盘角行情+覆盖”；29折仅在训练 T20/Close 共有的(match_id,market_key,side)上比较 MatchedT20 vs MatchedClose 才更接近纯换价（可随报价变线改变合法标签、输入）。只筛验证场不能隔离训练支持。已核全部 T20 角键都有 Close 对应；如批准额外一臂，先验 Base 与 MatchedT20 训练输入完全一致，再以 MatchedClose 多290次分离这两项。未批准，不运行。
