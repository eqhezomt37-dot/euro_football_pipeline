# 原生缺失代际：牌头历史与阵型三列

同一新母表、权威双树及牌残差头、冻结策略比较，不晋级、不生产接线。 `v4.native_missing.v1` 独立代际，开发和压力均按供应商末笔 T−20 截断重构，不能证明历史实采。当前源码明确允许历史 ESPN 首发事实补齐；`has_live_xi_mask` 表示模型可用，并非独立 T−20 采集。`confirmed_xi_at_cutoff` 单列审计。数据不可覆写。

- 36 个月牌头 vs 全部成熟历史（至多 4 季）：仅增加牌训练样本；球/角双树、五个种子、两折前向平滑和 XGB 牌头配方固定。早期训练集合相同直接复用。
- 54F vs 删三列 51F：固定六个共同窗，同一母表、种子、目标、盘口及第 5 轮开始过滤。窗外使用同源 54F 成熟历史，因此称“六窗干预”，不冒称 51F 独立31窗。若六窗没有可用且变化的阵型字段则停训 51F。
- 机会与历史门槛、真实可见场次容量同步执行 `team_played_min >= 4`，剔除零机会整月并记账；全20池与真报价池独立重新选单。固定镜像、60日成熟历史、q70、最低港水0.70、期望纯单位>0.06、当波容量30%至少2；不扫参。
- 正式出表 15列、真报价6列、压力两池分表、逐单签名。现役 V3.4 同六窗独立旧盘口参考从已归档证据取，不能称新报价同母表重跑。冻结模型使用权威 `prediction/frozen_live_heads.predict` 读回，2026-07-01之前开发标签成熟；之后才读取压力表，压力不用于选型或训练。

## 实跑与正式命令

```powershell
Set-Location 'D:\dot_bus\v4_t20_card_window_and_51f_20261230\worktree'
$env:PYTHONPATH='code;.'; $env:V4_RESEARCH_ROOT='D:/euro_football_pipeline'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONUTF8='1'
$py='D:\Anaconda\python.exe'
& $py -u -B -m scripts.v4_t20_card_window_and_51f --mode preflight --workers 1 --threads 6
# AGY 后台执行，待两个 native 代际完整发布才启动：
& $py -u -B -m scripts.v4_t20_card_window_and_51f --mode full --workers 2 --threads 6 2>&1 | Tee-Object -FilePath 'D:\dot_bus\v4_t20_card_window_and_51f_20261230\full.log'
# 独立后台终端并行运行：
& $py -u -B scripts/local_task_watchdog.py --match '-m scripts.v4_t20_card_window_and_51f --mode full' --log-file 'D:\dot_bus\v4_t20_card_window_and_51f_20261230\full.log'
```

可选 3×4，不与 2×6 同时运行。每窗独立原子提交、训练和配置、源文件及权重/OOF 字节验签恢复；失败不用旧预测补洞。目标绝对路径 `D:/euro_football_pipeline/artifacts/v4_t20_card_window_and_51f_v1`。最终两臂有机会的月份28，共用基础14×28，新增历史的7月×4，51F六窗×14，冻结14+4+14，预计536个正式物理拟合；三个8月无机会。实测旧母表单窗整场子样本：验证896行、牌历史1144/1306行、单种子双树+两种牌头合计10 fits，训练段6.73秒/峰值约1.6GiB；权重回读一致（≤1e−12）、非法五态零质量。后续仅修签名、零机会月份、统计和 provenance；不是新 native 数据业务验证。正式训练预计1–3小时，预留至少12GiB可用；受本机负荷影响，先以首个正式窗校准ETA，若明显超时由 AGY 决定按月份隔离的外部算力方案。**本单不跑正式全量，不报告不败率、纯单位或实水涨跌。**

证据见 receipts/，所有旧源仅标烟测或独立参考。
