# Live 固定历史体检与同底表三档复核

## 本轮结果
- 28 个预先给定的旧双树合同（两池、三水位），冻结模型一次性历史体检，604 场、24,018 行、83.8 秒、0 拟合。输出 `artifacts/v4_cards_catchup/live_policy_tighten_v2/d_live_stress_2627/` 五个明细及签名。真报价 0.60 原基线 196 单，52.6% 不败，-3.5 纯收益、-22.44 实水；前50%近90天仍 -22.14 实水，前30%近60天 -13.55；预先给定的14个真报价合同中13个实水为负。只描述固定结果，不从该季选参数。分账示例：0.60 原基线让牌32单、37.5%不败、-11.73 实水，小牌25单、-2.57；同价高量收紧的让牌仍 -13.25。V3.4冻结原生历史对照76单、63.2%不败、+14纯收益、+6.24实水；其开发可复原仅6/31窗，不能与旧双树31窗直接比较。
- 同新开发源第一窗（2023-08）跑种子42两个原配方成员，训练67,380行、验证4,888行，非法概率0；新C的920牌行强键、价格、开球/决策及成熟时刻、结算和合法掩码全部一致。实际50.14秒（超过预期30秒，未再跑），峰值1,348MiB；仅诊断目录，不能充作完整五种子分片。
- 三档独立最低单量改为每季75%/55%/35%，两池相对各自基线的不败率与纯收益均非劣且至少一项提高、三季纯收益正、真实来源实水正、纯收益回撤、连黑/连亏日不恶化仍保留。按真盘不败率增量、纯收益增量、实水增量与固定键排序，各档每模型至多1，允许空档；同一候选满足多档可能重复归档，实际压力回放只去重算一次。压力结果不进入排序。

## AGY 接力命令
```powershell
$env:V4_RESEARCH_ROOT='D:\euro_football_pipeline'
$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
Set-Location 'D:\dot_bus\v4_live_ab_stress_and_dual_align_20261229\worktree'
# 全31窗必须两个原配方×五种子×31=310 fits；单种子首窗不作断点替代。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_dual_devonly --mode full31 --workers 6
# 同源五种子冻结权重（10 fits，仅Dev，36月）；缺此权重不得用旧D冒充新D压力结果。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_dual_freeze_devonly
# 联合完整新D新C验签后，只在开发季做1,920格并封三档。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_policy_tighten --dual-source devonly_v2 --card-source devonly_v2 --step scan --workers 6
# 只在前置全部成功后执行一次，既有旧D体检不重跑。
& D:\Anaconda\python.exe -u -B -m scripts.v4_live_policy_tighten --dual-source devonly_v2 --card-source devonly_v2 --step stress
```
完整新D耗时按竞争态首窗估约20分钟至1小时，6进程建议预留12–16GiB，不是全程实测；CPU冻结配方优先本机空闲6核或CPU云端，GPU未做无损对齐，不把GPU提速当等价。独立冻结入口仅单测/静态复查，尚未实际完成10拟合/重载验收。老D现成960格只属于老母池，不能作为新D缓存；既有V3.4老OOF若不能同新源验签则新联合比较不附其开发候选，不填假值。
