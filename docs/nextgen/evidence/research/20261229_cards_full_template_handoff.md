# V3.4/V4 四季同台：授权底表重构（2026-12-29）

Owner 已授权直接使用 `big5_v32_live_t20_train_clean.parquet`。模型以历史重构的输入对照，不称线上真 T−20（老维护规则记载了软初盘代理，当前快照编号全缺）。参考表与授权表共 241,136 强键，水位及部分赔率特征存在真实差异，不借用旧表凑结果。

## 下一步后台命令

本轮已分离 `artifacts/v4_cards_catchup/full_template_v34_v4_v1/dev_only.parquet` 与 `dev.json`，273,252 行，标签最晚成熟 2026-05-24 21:30 UTC，不含 26/27。训练必须使用这一已签名的切片；源训练数据保留当时的 F14 历史列。冻结的 F14 截止点不能晚于任何预测决策，所以新季推理从七月冻结参数重算 3 列 float64，不能拿七月参数反填三年前特征。

从仓库根运行：
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
python -u -B -m scripts.v4_cards_full_template --step freeze-card
if ($LASTEXITCODE) { throw '牌头失败，不启动下一任务' }
python -u -B -m scripts.v4_cards_full_template --step freeze-v34
if ($LASTEXITCODE) { throw '旧模型冻结失败，不覆盖或重试' }
python -u -B -m scripts.v4_cards_full_template --step report
```
- 第一步仅输出一份新授权来源的牌头；配方保持两个严格向前平滑先验、一个最终平滑先验、一个正则残差树。不是重复训练 31 窗。
- 第二步仅产出一组隔离的旧原生配方模型和标尺。生产 2026-12-14 模型卡真实训练截止在 2026-12-07，不能用它评整个 26/27。使用旧生产训练入口、隔离权重及发布卡路径；不修改部署指针。该组是授权重构模型，不是逐窗 TT-S 的同一组模型。
- 第三步使用冻结参数和原策略；旧分数不冒充五态概率或 E[Unit]。原双树/新牌头逐波历史继承原同模型成绩，Top-K 固定为每季、每市场同一池一场一行、前 10%。本季结果不进入下一步选型。两个旧模型账本均只用可验签的同池历史；本地缺失的 25 窗 V3.4、31 窗新牌头全机会 OOF 及 C 逐单均水仍须 AGY 从原已归档资产恢复，不重训练、不倒推分数、不能将空格当零。旧模型缺窗时主表明确“仅 6 窗”，不会与 31 窗声称同分母。恢复目录按原 `input_sha256.json` 和 `resid_dual_31w_v1/summary.json` 签名核对。
- 正式冻结+报告预估 5–25 分钟、2–8 GiB（旧模型耗时未实测），交 AGY 后台；中断后先验对应目录，禁止覆盖已有冻结权重。开发季预览不涉及本季选型。
