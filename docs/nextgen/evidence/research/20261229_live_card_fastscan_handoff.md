# V4 Live 快回放与新牌底表：不混母池

- 新开发切片 SHA `12a9c9f2…`，含 2022–23 冷启动训练与开发三季。三季牌盘 39,828 行，旧双树 40,458 行，共有 35,688 强键；新独有 1,304 真报价 + 2,836 推算，旧独有 1,618 真报价 + 3,152 推算。共有键中 7,475 行港水变动，开球、预测/成熟时刻、标签、五态合法掩码都相等；不是 ID 或时区假差。两套完整母池不能拼接。不把交集当全池，不沿用旧 C 指标。
- 新牌模型用固定 54 个特征，按原 36 月成熟窗重新学外层平滑先验、两折训练内前向先验和一棵强正则 XGB。首窗 2023-08：9,726 训练行、920 验证记录、4 次物理拟合、非法概率 0。新签名 `1b851bdb…`。其余 30 窗待 AGY。原 v1 冻结资产未覆写。
- 快速选择器每个（模型、来源池、最低期望边际、最低港水）组共享候选排序、成熟历史和波次边界；同滚动长度的分位数一起算，容量变化复用阈值。2023-08 真实历史全池 4,912 行，40 格同原 Git 代码逐单行号、阈值、纯收益、实水严格一致，选择器用时 5.578→0.125s。局部样本约 44.6 倍，不外推为全网格 5 倍；统计聚合、I/O 与并发开销未实测。
- 既有 D 回放只在完整 960 格回执出现后读取，核对原 Git 基线的五个源码签名和逐格 SHA，再写到独立版本缓存；进行中的原目录完全不写、不删。不接未签名半成品。原 D 后台还在跑，未实际导入 960 格。

## AGY 后台接力（先停止竞争，保留 worktree 至新分片验收）

```powershell
$env:V4_RESEARCH_ROOT = 'D:\euro_football_pipeline'
$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
# 相同验证源码字节；代码工作区仅用于执行，所有大表读取或写出都在主仓独立路径。
Set-Location 'D:\dot_bus\v4_card_oof_fastscan_20261229\worktree'
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_devonly_oof --mode audit
# 仅当需要独立新母池C档案时：首窗已验签，余30窗120 fits，6进程预计1–5min/≤10GiB，未实测全程。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_devonly_oof --mode full31 --workers 6
# 原D完成旧签名回执后，安全复用已算960格；不再扫描旧目录。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_policy_tighten --card-source devonly_v2 --step scan-d --workers 6
# 下列两条仅在双模型全部同一母池、报价、时钟、合法几何验签通过后执行。
# 当前真实数据不满足，scan 必然拒收；不执行 stress。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_policy_tighten --card-source devonly_v2 --step scan --workers 6
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_policy_tighten --card-source devonly_v2 --step stress
```

要解决联合扫描硬卡点，A 路是找回与原 D 精确一致的开发包（Owner 已确认旧包无备份，目前不能走）；B 路是用同一个新开发切片，严格按相同 31 窗重算 B04_B/B04_C 的两个原始 D 预测成员、保留全部合约行，签署独立的新 D OOF 后与相同新源 C 对齐，创建新的独立版本评价合同（旧 D960 缓存仍只对旧母池有效）。这不是修改输出标签或补齐缺失列，需单独安排 D 重训练；本单未实施、未启动。任何路径均必须先锁定开发候选再做一次冻结压力体检；本单不开 2026–27。
