# V3.2 二次代码审计与落地裁决

**审阅日期：2026-12-05（北京时间）**  
**对象：五大联赛 ww 主线；18／20 池主攻，10 池 Real_Asian 辅助**  
**审阅包：v32_clean_house_expert_pack_20261205.7z**

> **裁决：跳过 V3.1，先做 V3.2 的底座清理与重建；随后优先验证分轨校准和可执行风控，再做有限语义修正、新模型族、系统调参和 LUPI。当前材料不足以签署“34 项修复全部端到端闭合”“严格 T−45 回测通过”或“B0＋M06A 已证明真 Alpha”。这不等于现有模型没有价值，也不等于全部历史收益都应作废。**
>
> **池子安排：早盘以 18 池作为下一轮默认候选，20 池做挑战者；临盘先以 18 池承担风险基准，20 池保留增益挑战资格。10 池只做辅助对照。保留全部单队盘研究与产品合同，不以退回 9 池绕开定价、特征或执行问题。**

## 阅读导航

1. 第一部分：结论、证据边界、34 项旧修复逐项复核。
2. 第二部分：新增／残留问题，按 P0、P1、P2 给出代码定位、复现与修复范围。
3. 第三部分：今天结果能证明什么，旧 V3.1 实验应该留下什么。
4. 第四部分：单队盘早临差异、牌角球偏科、定价与分数标尺的识别实验。
5. 第五部分：V3.2 架构、风险公式、新模型族、HPO 与 LUPI。
6. 第六部分：分 Wave 执行单、统计门禁、重算范围与交付清单。
7. 附录：独立足彩／原型复核、复现记录、资料索引。

---

# 第一部分：先把结论说清楚

## 1. 对下一步的直接裁决

### 1.1 先做什么

**先关闭时间、标签、报价合同、记录幂等这四类缺口，重新产生一个可审计的 V32-B0。** 这一阶段保持六族、既有大部分特征、默认 `min_hk=.76 / score≥1.8 / match_cap=1` 不变。必要的语义修复单独编号，避免把修 Bug 和追求收益混成一次模型升级。

底座闭环后，第一优先级是验证 **B0 raw／global 校准／M06A** 的同源差值，以及早临分别校准之后的可执行选择规则。原因是：已有结果支持“标尺和选择可能有价值”，但角球／进球新增特征并未有同等强度的确定证据。**现在不能把“释放 48 单角球”当作已经存在的利润，也不能直接把动态水门和退盘上线。**

如要插入 1—2 个特征实验，优先处理已有信号的目标角色与时间口径，例如单队牌的 own／opponent 分离、裁判全半场桶；不先追加一批新的 xG、赔率轨迹或队名特征。`T4_drop` 可保留为一个独立清理挑战者，不与新族、校准同时改动。

### 1.2 不同方向的当前状态

| 方向 | 当前裁决 | 重新进入下一阶段的条件 |
|---|---|---|
| B0＋M06A | 优先确认，尚未批准替换生产 | 最新双轨 18／20／10 产物可复验；同源 raw/global/M06A 对照；严格时间与合同审计通过 |
| 早盘 18 池 | 下一轮默认候选 | 修复后仍在共同预算下保持利润与回撤优势 |
| 临盘 20 池 | 保留为挑战者 | 先重建真实 T−45；相对 18 池的增量补偿其回撤与敞口 |
| 10 池 Real_Asian | 辅助诊断 | 统一池注册表；不要混同“全为观察到的真实报价” |
| 进球盘 | 保留候选与预测任务，允许暂时少交易 | OOF 概率／有效胜率改善及报价后的净优势均成立；不强行追求出单数量 |
| T3 全系统推广 | 不通过 | 现有证据不支持迁移到主池和 live；保留旧早盘局部研究结果 |
| 已失败的 R1b／G_openpool 等具体配方 | 继续归档 | 只有发现实现前提错误或出现新数据，才按一个新假设重开 |
| 新模型族 | 按顺序小权重接入 | 真正增加条件信息或残差多样性，且牌类不劣于基准 |
| 当前 LUPI 探针 | 不能用于判定蒸馏有效 | 重做同合同教师、alpha=0 对照、时间 OOF 和可执行选择 |

## 2. 审查范围与证据等级

### 2.1 实际做了什么

已解压并完整阅读根目录 [PROMPT_FOR_EXPERT_AI.md](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/PROMPT_FOR_EXPERT_AI.md)、[PROJECT_MANIFEST_AND_SCHEMA.md](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/PROJECT_MANIFEST_AND_SCHEMA.md)；再按照阅读地图，交叉审查引擎、反对称投影、后处理、特征构建／在线恢复、报价／结算／记录，以及 Wave1—Wave4 和 LUPI 实验。也对照了上一轮 34 项审计原稿及本次新增测试。

本包共 **133 个文件**，解压后 **2,913,233 字节**。其中 **92 个 Python 文件、35,650 行**完成语法编译／AST 检查，未发现语法错误。该检查不等于这些文件已全部通过运行时和业务语义验证。

本轮另运行四组隔离复现，并补做统一时间 helper 检查，使用原函数或从源码 AST 提取的原函数体、合成 DataFrame 和临时 SQLite；未修改包内源码，未连接生产数据库，未训练模型，未操作生产部署。

### 2.2 不能冒充已经做过的工作

包内没有完整主库、真实 Parquet／OOF、模型产物和全部测试依赖。清单描述的主库约 2.53 GB，但没有随包提供；给出的是 schema、样例及若干汇总 CSV。因此：

- **没有复跑“230 passed”，也没有独立复算 36 月窗全量回测。** 包内仅 10 个测试文件，运行环境缺少 pytest、pyarrow 和若干训练依赖。
- 清单中的 fixtures 25,818、lineup_snapshots 572、odds_snapshots 168 等是**清单报告值**，不是本轮查询主库所得。小快照数不能单独证明泄漏；主调用链使用 kickoff／closing proxy 才是明确的口径证据。
- 对事件红牌、延迟标签、重复推荐、NULL snapshot 等问题，给出了触发条件和可复现错误；**实际覆盖多少历史比赛、影响多少收益，仍须在历史只读副本统计**。
- 已知 42 场比分修订、弃赛／判罚例外等不重新包装成新发现。也不把历史回填抓取时间晚于比赛，机械判成模型使用未来信息；必须区分首次可得时间与档案下载时间。

### 2.3 本报告的等级与用语

| 标记 | 含义 |
|---|---|
| **已复现** | 本轮隔离环境实际执行原函数／精确函数体，观察到明确反例 |
| **源码确认** | 主调用链与字段定义可直接证明；历史发生率尚未量化 |
| **清单报告值** | 用户最新提示中的结果，包内缺少对应完整产物，不能写成独立复算 |
| **待全量核验** | 需要真实事件、OOF、生成 manifest 或订单记录才能裁决 |
| **P0** | 阻止相关路径／结论获准上线或认证：泄漏、确定算错、记录阻断；不表示全部生产系统必须停机 |
| **P1** | 显著影响比较、收益解释或新架构准入；须在使用该路径前关闭 |
| **P2** | 诊断、文档、冗余与提速；不能与 P0 混在一起追收益 |

代码根目录固定为：

`/workspace/scratch/2809f157ca3f/v32_review_pack_20261205`

下文文件名链接指向本次包内原文件；行号均为本次包的**单行定位**，不是旧报告行号。修复方案是建议，本轮没有替用户修改生产代码。

## 3. 34 项旧审计的逐项结论

**“原反例通过”只说明原缺陷得到修复，不代表同类所有路径均已证明正确。** 下表刻意区分辅助函数、主调用链、历史产物、上线契约。

### 3.1 A01—A15

| 编号 | 原问题 | 本轮结论 | 当前定位与依据 |
|---|---|---|---|
| A01 | 单队盘后处理丢主客身份 | 原问题已修，源码和既有断言相符 | [model/core/raw_oof_store.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/raw_oof_store.py) 行 69 保留身份；[model/core/postprocess.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/postprocess.py) 行 76 按目标队分组；[tests/test_v31_audit_fixes_core.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/tests/test_v31_audit_fixes_core.py) 行 68、69 断言主队 2.28 且不受客队修改影响 |
| A02 | 真报价／派生价混淆 | **部分闭合** | early 的 [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 242、880 已保留来源；base/live 的 [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 1451 仍统一写 Bet365；见 H11 |
| A03 | 同队同分钟黄红扣点 | 旧“不同球员同分钟”通过；**仍有直红与特征支路错误** | [code/core/settlement.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/core/settlement.py) 行 201、202；[model/features/v2_loaders.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_loaders.py) 行 229、242；见 H04 |
| A04 | 新决策复用旧方向结算 | 原反例通过 | [code/app/predictions.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/predictions.py) 行 431；同场 over2.5 与 under2.5 已分别重算，结果相反 |
| A05 | 未知结算当零风险 | 核心风险函数原问题通过 | [model/core/evaluation.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/evaluation.py) 行 529；NaN unit 明确拒绝，不等于所有研究汇总都已报告缺失覆盖 |
| A06 | 去掉走盘后重算同场权重 | 原问题通过 | [model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 152、207、270；完整候选集合先固定权重，再过滤有效标签 |
| A07 | 选单与切片索引错配 | 原问题通过 | [model/experiments/run_v31_wave1_diagnostics.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_diagnostics.py) 行 472；用合同键关联，未入选切片不再误计单量 |
| A08 | SOS 读取旧对手截止后赛果 | 原反例通过；**修补引入窗口／半场定义漂移** | [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 740、813；旧对手未来比分 6→60 不再改变截止 SOS，但新定义与生产不一致；见 H06 |
| A09 | κ 使用未来标定信息 | **主链未闭合** | [model/features/water_lines.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/water_lines.py) 行 39、73；因果 helper 未接构表／fold；见 H02 |
| A10 | 150 分钟与真实 availability | 显式延迟分支通过；**helper 与主链仍须统一 150 分钟下限** | [model/features/history_buffer.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/history_buffer.py) 行 7；[model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 1540；[model/features/context_align.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/context_align.py) 行 531；见 H03 |
| A11 | 离在线 κ 不一致 | 当前报价已传入 profile；**checkpoint 未绑定** | [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 638、647、651；见 H11 |
| A12 | 外部 B0 缺数据来源核验 | 数据／合同原缺口已补；**引擎、recipe、Wave4 复用仍不全** | [model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) 行 444；[model/experiments/run_v31_wave4_pk.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave4_pk.py) 行 522、556；见 H16 |
| A13 | 把冲突偶部叫族间标准差 | 原问题通过；多组件另有新诊断边界 | [model/core/raw_oof_store.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/raw_oof_store.py) 行 66、101 分开存储；[model/experiments/run_v31_wave1_diagnostics.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_diagnostics.py) 行 624 明确说明；见 H19 |
| A14 | T2_raw 摘要和 bootstrap 不同策略 | 原问题通过 | [model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 474；共同读取 candidate_score_column |
| A15 | 审计漏支持集、未知时点报成功 | unknown 标识已修；**支持集不完整且现成 CSV 有失败** | [model/experiments/run_v31_wave1_diagnostics.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_diagnostics.py) 行 537、559、585；见 H10 |

### 3.2 B01—B13

| 编号 | 原问题 | 本轮结论 | 当前定位与依据 |
|---|---|---|---|
| B01 | legacy rate 全季替代最近 15 场 | 原函数通过 | [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 660；16 场极端样例返回近期 rate=1.0；不覆盖 H06 的新 SOS 漂移 |
| B02 | _quote_hk 缺 return | 原问题通过 | [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 112、119 的 _quote_hk；标量／hk／hk_odds 三种 .9 输入均得 .9，NaN 得 None |
| B03 | 缺对侧／同向配对 | 旧反例通过；**NULL snapshot 新边界** | [model/core/pools.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/pools.py) 行 24、35；见 H14 |
| B04 | 半场客队盘口符号／赔率制式 | 原问题通过 | [model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 105；主 −.25 转客 +.25，欧赔 1.9 转 HK .9 |
| B05 | 时间与执行资格 | helper 部分通过；**状态投影和后续覆盖未闭合** | [model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 182、488；[code/core/picks_common.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/core/picks_common.py) 行 215；见 H12、H13 |
| B06 | sqlite.Row 增量引用 | 原反例通过 | [code/app/predictions.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/predictions.py) 行 226；已有 forecast/quote 后仅写新 decision 成功 |
| B07 | 不可变 ID／重复 record | **同快照重跑仍阻断，业务幂等未闭合** | [model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 612、618；[code/app/predictions.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/predictions.py) 行 237；见 H05、H15 |
| B08 | loss 与 gradient 不一致 | 原反例通过 | [model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 51、104；饱和误分类 logit=100，loss 与解析／数值梯度相符 |
| B09 | 净零日连亏定义不同 | 原问题通过 | 同脚本行 465；净零活跃日中断连亏，逐单 push 跳过，两者语义区分 |
| B10 | 销售日 UTC 偏移误释 | 当前业务口径正确 | 北京 12:00 对应 UTC 04:00；UTC 时间减 4 小时再取日，不应改为北京 04:00 |
| B11 | B0 错扣 T3 偶部 | 原问题通过 | 同脚本行 481；惩罚来源分开，B0 raw 仍用原 B0_score |
| B12 | 同长度 raw 内容修订缓存不失效 | 原反例通过 | [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 553、564、567；内容 hash 参与 exact 判断，同长度 JSON 改动改变签名 |
| B13 | 全期 Top-K 冒充可执行 | 原脚本标识已修；**LUPI 又出现同类问题** | [model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 547、566 已分诊断／策略；[model/experiments/run_lupi_probe.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_lupi_probe.py) 行 282 未闭合；见 H18 |

### 3.3 Z01—Z03、P01—P03

| 编号 | 本轮结论 | 当前定位与边界 |
|---|---|---|
| Z01 | 已封顶旧反例通过；**空开 stale carry 分支仍算错** | [model/experiments/zc_v2_accounting.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/zc_v2_accounting.py) 行 271；见独立附录 ZN01 |
| Z02 | 完整相邻两期通过；**中间 closing 缺失会错误跨期继承** | 同文件行 196、221；见 ZN02 |
| Z03 | 路径＋schema 隔离保护旧反例通过 | [code/ingest/jingcai_db.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/ingest/jingcai_db.py) 行 99、115；未触碰真实主库，也不扩展为所有 OS 别名均已验证 |
| P01 | Dixon–Coles rho 符号与合法边界通过 | [model/core/prob_distribution.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/prob_distribution.py) 行 32；在 λH=λA=1 的合成例中，rho=−.05 时 00／11 局部修正系数均为 1.05；只是原型公式通过 |
| P02 | 进球让分 H−A 轴通过 | 同文件行 173；H=0、A=2 时质量位于 −2，主 −.5 全输；角／牌让分分布尚未实现 |
| P03 | deep 默认门禁和延迟更新通过 | [model/features/deep_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/deep_features.py) 行 82、89、148 的 compute_deep_features；[tests/test_v31_audit_fixes_side.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/tests/test_v31_audit_fixes_side.py) 行 114、120；无 available_at 默认拒绝，仍明确是未验原型 |

**结论：原修复确实解决了大量问题；“34 项无一遗漏地端到端收官”这一表述需要撤回。** 缺口主要集中在主调用链没有消费 helper 的新契约、多个脚本复制了不同定义，以及报告／记账把不同层次的证据混到一起。

# 第二部分：仍需关闭的代码与口径问题

## 4. P0：先阻断错误路径，再讨论收益

### H01｜live 研究使用 kickoff／closing proxy，尚未实现用户定义的 T−45

**证据：源码确认；旁路时点已复现。**

| 文件 | 行号 | 具体行为 |
|---|---:|---|
| [model/experiments/run_v31_wave4_pk.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave4_pk.py) | 134、141、174 | cutoff、asof 都取 kickoff；规则版本名也写 from_kickoff |
| [model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) | 109 | live 的 decision 默认取 kickoff |
| [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) | 983、1450 | 使用 closing 盘，标记 closing_proxy |
| 同文件 | 877 | 读取最终历史首发 |
| [model/features/v2_loaders.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_loaders.py) | 295 | 首发读取不是逐个 T−45 snapshot as-of 选择 |

**反例：** 比赛 19:00 UTC 开赛，代码给历史特征的 asof=19:00，产品要求应为 18:15。如果另一场比赛的标签 18:30 才成熟，当前旁路可以读取，而 T−45 当时不可以。最终首发或最后 45 分钟报价也可能具有同样问题。

**影响：** 当前 live 结果可解释为“收盘／开球代理条件下的研究”，不能作为“严格 T−45，首发 11＋11 当时已确认”的实盘证据。不能据此断言所有 live 行都使用了未来值，亦不能量化 ROI 偏差大小。

**最小修复：** 单一 `decision_at` 解析器控制报价、首发、历史状态、训练截止及标尺。严格 live 表只保留 T−45 前已知的相同合同；首发不足或时间无法证明时保留缺失状态，不用后来首发补齐入场资格。当前 proxy 表另命名留作研究。

**验收／重算：** 加入“标签恰好在 T−45 与 kickoff 之间成熟”的整链测试；生成逐行 `max_parent_available_at ≤ decision_at` 证据。需要重建 live 数据与相关 OOF，不能仅把报告时点字符串改成 T−45。

### H02｜κ 因果拟合 helper 没有接主链，冻结全 Dev 常数仍污染历史 Dev 认证

**证据：源码及其 provenance 确认。**

[model/features/water_lines.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/water_lines.py) 行 39、55 写明 V31 κ 来自 7,066 场、2022–23 至 2025–26；名称改成 `frozen_global_empirical_prior`。行 73 的 `fit_kappa_from_history` 正确按可得时间过滤，但全包只有定义和测试调用。

主链仍在 [model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) 行 33、304、530 和 [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 35 使用固定 V31 映射。

**机制：** 先用完整 Dev 标签标定 κ，再评估 Dev 较早月份，随后回归器做 walk-forward 也不能消除上游标定看过未来的问题。改名不改变样本来源。V31 κ 声明不含 2026–27；默认 profile 的来源才延伸到 2026–27，二者不能混称。

**已通过的局部测试：** helper 在过去 x=.1/.2、y=.2/.4，未来 y=100 的例子仍得到 κ=2.0。问题是主链不用它。

**修复二选一：**

1. 在首个 Dev 决策之前的独立训练期拟合一次并冻结；
2. 每 fold 只用 fit_origin 前成熟标签标定，连同依赖 κ 的报价／特征一起按 fold 重建。

两条都要保存拟合成员、label 可得时间、κ 数值 hash。不能调用新 helper 后继续使用全 Dev κ 已生成的旧 Parquet。若选择从今天起把现常数作为未来固定先验，也可以，但旧 Dev 只能标为回顾性开发证据。

**影响边界：** 本轮不能重算实际 κ 或泄漏收益幅度。最直接受 κ 影响的合同包括合成半场让角及其衍生链；不应断言所有全场单队均值必然大幅改变。

### H03｜真实 availability 在主链丢失，150 分钟规则也有两套实现

**证据：主链反例已复现。**

[model/features/history_buffer.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/history_buffer.py) 行 7、30 已能处理显式时间；但：

- [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 1540 的入队 payload 未传 available／actual_end／label_available。
- [model/features/multi_season_state.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/multi_season_state.py) 行 379 同样缺少这些字段。
- [model/features/context_align.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/context_align.py) 行 448、531 的 pending 只保留 kickoff。
- [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 660、699、758、830 又硬算 kickoff＋150。
- [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 661 和 [model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) 行 121、133 仍按固定缓冲。

**反例一：** 18:00 开赛，实际结束和标签可得时间明确为 21:00；20:30 时新 helper 判不可用，但实际 SOS 主函数仍纳入该场，结果 **3.3，正确应保持先验 1.3**。

**反例二：** [model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 273 遇到显式 label_available_at 就直接用，反而不再取 150 分钟下限。09:00 开赛、10:45 标签可得，在 11:00 origin 已纳入；用户要求 11:30 才成熟。Wave3 行 151 的实现才是取 max。

**helper 本身也需修：** [model/features/history_buffer.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/history_buffer.py) 行 13、42 在存在 explicit time 时直接使用它，只有缺失才退回 kickoff＋150。本轮补充检查中，09:00 开赛、10:45 显式可得，11:00 的 helper 返回 True，buffer 也释放 1 条；按硬下限应等到 11:30。因此不能只修下游调用而保留这个替代逻辑。

**统一公式：**

$$
t_{\rm ready}
=\max(t_{\rm kickoff}+150{\rm m},\ t_{\rm actual\ end},\
t_{\rm label\ first\ available},\ t_{\rm required\ revision\ available}).
$$

不存在的元数据不能虚构。只有 kickoff proxy 的历史行明确标注其证据等级；不要把 2026 年回填下载时间直接当成几年前的首次发布时刻，也不要把后来修订的统计值无版本地回填到过去。

**验收：** 让延迟标签穿过真正 builder/state/context/train 主入口，任意改变尚不可得标签，过去输出全部不变。训练资格、特征 readiness、校准资格共用一个函数。相关特征和 OOF 必须重建；只改 helper 单测不合格。

### H04｜牌数有两类确定错误：明确直红仍误扣；11v11 特征还按队伍＋分钟合并

**证据：均已复现。**

**结算分支：** [code/core/settlement.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/core/settlement.py) 行 185 识别显式第二黄，但行 201、202 的启发式把同球员、同分钟的一黄一红推成第二黄，没有尊重 `card_subtype=straight_red`。

同球员在第 67 分钟一黄，随后明确直红：按自身 `Y+2R−second_yellow` 约定应为 **3**，实际返回 **2**。旧的“不同球员同分钟”反例已经返回 3，不应继续报旧错误。

**特征分支：** [model/features/v2_loaders.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_loaders.py) 行 206、229、242 仍按 team/minute 合并并去重；不同球员同分钟会被混为同一事件：

| 第 60 分钟主队事件 | 正确 effective_cards | 按函数自身“含首红分钟”边界应有 k90 | 实际 k90 |
|---|---:|---:|---:|
| A 黄、B 直红 | 3 | 4.5 | 3.0 |
| A 直红、B 直红 | 4 | 6.0 | 3.0 |

[model/features/multi_season_state.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/multi_season_state.py) 行 377 和 [model/experiments/run_v30_early_dewater.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v30_early_dewater.py) 行 227 还有调用 effective_cards 不传 events 的支路。事件读取 canonical／alias 优先级也未统一。

**最小修复：** 一个正规化 event loader，一个 effective-card 增量算子，统一 final label、11v11、裁判桶与历史状态。显式 straight_red 优先于推断；缺 player/subtype 时保留歧义标识，不能用队伍＋分钟制造确定第二黄。首红分钟是否纳入 11v11 暴露另做明确版本契约。

**影响边界：** 包内不能确定明确直红 subtype 的历史覆盖，不能把反例扩写成“全库牌数都错”或套用旧 38 场／92 注的统计。若修了历史事件，应向后传播重建受影响球队状态，再重训相关 OOF；只重结算当场不足。

### H05｜同报价快照、新 as_of 再次 --record 会冲突

**证据：临时 SQLite 已复现。**

[model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 595、612 使新 as_of 产生新 prediction／forecast ID；行 618 的 quote ID 仍只由报价快照和合同决定。行 634 又给该 quote 写入新的 forecast_id。

[code/app/predictions.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/predictions.py) 行 231、237 把相同 quote ID 的非 ID 字段都视为不可变，包括 forecast_id。第二次同 snapshot、新 run 的记录抛出：

```text
ValueError: v2_quotes 已存在不同合同记录，拒绝覆盖 ...
```

**可达性：** [code/app/cloud_scheduler.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/cloud_scheduler.py) 行 211、225 的默认命令带 --record。首次记录、改变 snapshot 或 record=False 不一定失败，不能说所有日推阻断。

**最小修复：** quote 是独立报价实体，一个 quote 可以被多次 forecast／decision 引用。建立引用关系或移除 quote 对单次 forecast 的强归属，继续校验真正价格合同的不可变性。不要仅把新 run_id 塞进 quote ID，从而隐藏关系错误和重复推荐。

**验收：** 同 as_of 幂等、同快照新 as_of、新快照、prod/shadow 共用 quote 四条测试；每次预测保留版本，实际头寸不能随重跑倍增。此项不要求重训，但上线前需通过记录链路验收。

## 5. P1：比较、策略和新模型准入的剩余缺口

### H06｜SOS 补丁改变近 15 场定义，并把团队半场比例改成固定 .45

**证据：两个数值反例均已复现。**

生产在 [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 660、691 与 [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 362 使用最近 15 场 ev11；新修复 [model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行 740 用 `team_games[key][:count]`，包含整季可见历史。

16 场中首场极端、其后 15 场正常时，生产 SOS=**1.3**，新修复=**1.925**。于是同名 sos_edge_all 会因是否命中 repair mask 而换统计定义。普通 legacy rate 的 B01 已修，不能代表这条 SOS 路径也统一了。

另在同修复文件行 813，半场统一乘 .45；生产 [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 90、1277 使用主客各自 half ratio。主均值4、客均值2，half ratio=.6/.3、line=0：生产 **1.8**，repair **.9**。

**修复：** own-team SOS 窗口统一最近 15 场；旧对手 conceded 均值仍遵循原约定的可见季内口径，不一起误改。半场投影共享生产算子和截止时点的比例状态。offline／online／repair 三方按同历史同合同逐值核对。重建受影响特征和 OOF。

### H07｜参考季被纳入后续参考月训练，违背“绝不拟合”的本次规则

[model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) 行 133 只检查 mature 与标签完整，没有排除 REF；[model/experiments/run_v30_live_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v30_live_ab.py) 行 106 的窗口同时包含 Dev 和参考季。[model/experiments/run_lupi_probe.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_lupi_probe.py) 行 139 也有相同问题。

**反例已复现：** 参考季九月训练集合包含此前八月的参考季标签。

这可以是合法的事前预注册在线学习，却不能同时称“2026–27 永不参与任何参数拟合”。**没有据此证明 Dev 使用了未来参考季标签。** 部分零重训／M02 分支已经正确排除 REF，不一概而论。

**修复：** 模型、κ、标尺、校准、HPO 统一 training eligibility。参考季开始前冻结参数；若允许用已完赛参考比赛更新非参数历史协变量状态，也须事前声明，与重新估计参数分开。已经反复查看的参考季不能恢复成全新的盲测集。

### H08｜池名路由不统一，Real_Asian 会静默变成 18 池

**位置：** [model/experiments/run_v31_b0_eval.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_b0_eval.py) 行 66、79；[model/core/pools.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/pools.py) 行 63、93；[model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 389；[model/experiments/run_v31_wave1_zero_retrain_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_zero_retrain_ab.py) 行 732。

**已复现：**

- b0_eval 不认识 Real_Asian 时，兜底按“去让角”处理，得到 18 池逻辑。
- 未知／拼错名字也静默返回该池。
- canonical Derived_Star 是 10 个单队盘；旧研究分支还把半场让角星盘混进去。
- 日推除 all_20 外的其他非空池名落到旧 Real_Executable；部分实验 CLI 直接拒绝 18／10 新口径。

**边界：** active 当前 all_20，不意味着这条路由已造成当前日推出错；最新清单表也未证明由该错误入口生成。

**修复：** 建唯一 PoolSpec 注册表，显式列 20 个 market_key；所有研究、日推、shadow、账本调用同一解析器，未知值 fail-fast。输出 resolved_pool 和集合 hash。每个入口测试市场集合相等，不只比较最终单量。

### H09｜同键不等于同合同；配对审计不查水位与标签一致性

[model/experiments/run_v31_wave4_pk.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave4_pk.py) 行 43 声明 CONTRACT_FIELDS，行 321 的共同候选逻辑却只取 KEY 交集；行 389 的 identity 只证明各自账本内部自洽。

**已执行真实 _pk_tables 的两例：**

| 其他字段相同 | 差异字段 | 得到的模型 PnL 差 | identity |
|---|---|---:|---|
| score=2、unit=+1、同 KEY | HK .8→.9 | +.1u | 全通过 |
| score=2、HK=.8、同 KEY | unit +1→−1 | −1.8u | 全通过 |

公共 [model/core/evaluation.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/evaluation.py) 行 79 的合同核验也遗漏 hk_odds、exec_hk、exec_line、target_team、price_origin；.8／1.2 两侧模型样本可以正常 merge，并丢掉右侧价格。

**影响：** 证明“同分母认证”防线不完整；未证明实际现成 OOF 已错配。若目的是用统一左侧合同评估不同预测，必须显式先统一合同、只从右侧读预测，不能静默混合两份账本。

**修复：** 选择前强制比较合同价格、方向／目标队／period、unit、来源、决策／报价时间、snapshot、settlement_rule_version。必须字段缺失不能靠“只比较共同存在列”通过。另报 cross_model_contract_pass，再保留现金恒等式。

### H10｜五态支持集检查仍漏检，包内实际审计 CSV 已有失败

[model/experiments/run_v31_wave1_diagnostics.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave1_diagnostics.py) 行 537、559 只查全局五态集合及部分四分线方向，遗漏具体线型支持集。

**已复现：** 2.5 线配 (0,0)、2.0 线配 (+.5,−.5)、2.25 线配 (0,0)，都非法，但 finite／five-state／quarter／complementary 四项全绿。

这里的支持集针对正常完成、未撤销的整数计数盘口；若实际合同作废，应由明确void状态解释0并单列，不能把作废与正常90分钟结算混为同一种标签。

实际 [research/experiments/EXP-V31-WAVE2-BASELINE/outputs/diagnostics/08_time_and_symmetry_audit.csv](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/research/experiments/EXP-V31-WAVE2-BASELINE/outputs/diagnostics/08_time_and_symmetry_audit.csv) 行 2、3、4 中，B0/T2/T3 的 quarter_side_support 均 failed、violations=4；quote／feature／label 时间各有 **206,632 行 unknown**。

**裁决：** 不能说所有时点已经全量验证为零泄漏。也不能在没有 4 条合同明细时，直接认定一定是标签错——可能是检查器的方向约定错。

**修复：** 用正式结算器枚举合法整数结果，推导该合同允许的 unit 集，再查行级支持；非法线／side／NaN 单列。失败输出合同键、原始统计与算子版本。训练时序审计必须查**训练成员** label_available，不要把目标 OOF 自己未来才发生的结果与 fit_origin 比，从而误判正常预测。

### H11｜价格来源和在线 checkpoint 还未贯穿统一契约

**两处不同缺口：**

1. [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行 1451 仍给 base/live 的派生单队行写 Bet365；其 schema 缺 early 已有的 price_origin／parent quote ids。early 与在线局部已修，不能重复说毫无修复。
2. [model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行 647 默认读 `big5_{feature_version}_dataset_state.joblib`；行 651 恢复时不比较 κ hash。当前盘口可用 V31 κ，历史 checkpoint 却来自 V30。离线 builder 行 246、316 已有较好的隔离，在线没有跟上。

**最明确影响：** 合成半场让角及其后续单队半场角球状态。全场联合求解方程并不直接依赖 κ，κ可仅作为初值，不能扩大为全部 Derived 均必然漂移。

**修复：** 把 price_origin、父报价及可得时点、pricing_model_version、overround、κ hash、feature schema、time policy、checkpoint artifact 写进同一 model manifest。恢复不一致即拒绝。保留 18／20 市场，只将“业务市场”与“价来自哪里、是否实际可成交”分成独立维度。

### H12｜“未核验”在日推投影后变“已核价”

[model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 182 生成 *_quote_time_status；行 488 的 peer_columns 漏传该字段；行 219、220 以 `status != '未核验'` 判通过，缺状态空串也通过；行 568 写核价日志。

**SQLite 反例：** 两家报价都有价格、fetched_at=NULL。attach 时两家均“未核验”，主链投影并落日志后变“已核价”。

**边界：** 已知未来／过旧价格已在行 189 排除；该例证明时间未知被错误认证，没有证明未来价格实际进入推荐。

**修复：** 透传状态与时间；仅显式 verified 才算核价完成，unknown 不能默认成功。报价有数值与报价已验证，是两件事。

### H13｜执行降级可被后续评分分层覆盖；shadow 的资格筛选顺序不同

[model/core/pools.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/pools.py) 行 149、216 可把无时间／未来报价降为 watchlist、0u；[code/core/picks_common.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/core/picks_common.py) 行 225、226 又按分数改 official、1u；[model/experiments/run_v31_b0_eval.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_b0_eval.py) 行 112、131 另写 stake=1。

**已复现：** 未来 quote、score2.4、HK .9，先降级再分层变正式 1u。当前日推另有独立过滤，并非证明已实际下注此类报价。

另在 [model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 414，prod 先过滤观察派生再 cap；shadow 行 658 先 cap，到行 691 才把选中的派生降 0，可能挤掉本来能选的真实候选。当前 shadow=null，属于未来启用门禁。

**修复：** 评分层不可覆盖独立的 execution_eligible。研究用 research_stake，正式批准／成交各有字段。先形成相同用途的合格候选集，再排名和 cap；派生研究仍遵从用户授权的 18／20 池。

### H14｜可选 snapshot_id 全空时，合法对侧价消失

[model/core/pools.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/pools.py) 行 24 只要列存在就纳入分组；行 35 在默认 exact_quote=False 下 dropna=True。

**已复现：** 同比赛同线 over=.9／under=.8：没有 snapshot 列可得对侧 [.8,.9]；加全 None 列后得到 [NaN,NaN]；exact_quote=True 正常。

[model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 295、[model/experiments/run_v31_b0_eval.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_b0_eval.py) 行 148 存在默认调用。清单确有 nullable snapshot，但不能据样例断言全体数据或 M06 被影响；显式 exact_quote=True 的路径不受本例影响。

**修复：** 定义缺失可选身份的显式策略；合同足够时保留 NaN 分组，否则明确拒绝原因。禁止为凑双边跨 bookmaker／真实 snapshot 配对。统计实际 NULL 占比后决定重算范围。

### H15｜推荐、成交、早临协同混用一套仓位；COEXIST 会事后改早仓

[model/experiments/run_v31_b0_eval.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_b0_eval.py) 行 284 重置 stake=1，行 285 根据 live COEXIST 把早晚两笔一起按 cap 缩小。

**已复现：** 早盘已投1u、亏−1；live另一玩法盈利+.8；cap=1。函数各改 .5u，报 **−.1u**。若早仓已满1u，可执行总收益应为 **−1u**、live不新增。若允许再加1u，则是−.2u，亦非−.1u。

另外 [model/pipelines/predict_daily.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/predict_daily.py) 行 686 每次 run 产生 decision；[code/app/predictions.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/code/app/predictions.py) 行 431 逐 decision 结算；[model/pipelines/monitor_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/pipelines/monitor_v2.py) 行 113 汇总所有 official。换快照重跑同一 over 可得到两条+.9，这可用于推荐快照研究，却不能未经订单去重当成一笔实际仓位表现。

**修复：** 分 prediction／quote／recommendation／order-fill。已成交早仓 immutable，live新增最多 `max(0, cap−early_open_exposure)`；未成交撤单、真实 cashout、反向对冲分别记账。CONFIRMED 不自动重复下注；CANCELLED 不自动删除旧损益。

### H16｜外部基线、Wave4 checkpoint、eval-only 仍缺生成指纹闭环

**条件触发，尚未证明现成产物发生混用：**

- [model/experiments/run_v31_pipeline.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_pipeline.py) 行 444 核对数据／合同，但没有把旧 baseline 的 engine／recipe 与当前需要的版本完整比较。
- [model/experiments/run_v31_wave4_pk.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave4_pk.py) 行 522 的 checkpoint key 含若干文件 hash，却缺引擎、feature_sets、recipe、实际 live sidecar 等依赖。
- 同文件行 494 读取旧 OOF，行 556 的 eval-only manifest 写当前输入 hash，未证明旧 OOF 就由这些当前输入生成。

**修复：** model_run_id 绑定 data_snapshot、feature_definition、recipe、engine、availability_rule、actual_windows、track。eval_run_id 另外生成并引用**原生成 manifest**，不能重贴当前数据 hash 来给旧 OOF“补来源”。不要只靠目录名或 mtime。

### H17｜固定标尺缺失时静默使用预测批次标准差，同一合同跨批次变分

[model/core/raw_oof_store.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/raw_oof_store.py) 行 51、54：缺少冻结 ref scale 时退回当前 dual 的 std；行 85 的可选 mkt_zcal 也有批次依赖，但当前不据此判主配置已启用。

**已复现：** 同一合同 score 从两行批次的 **1.0**，在只增加无关候选后变 **2.192645**，跨过1.8门槛。

**边界：** 触发需要 refs 缺失／不完整，不能说当前完整标尺的所有 OOF 均有问题。新模型族和稀疏分组最容易碰到该分支。

**修复：** 正式预测要求全部 frozen refs 有限且齐全，否则拒绝；研究 fallback 必须标记并禁止进入正式比较。验收性质：加入无关比赛、拆分批次、换 batch 大小，同一合同分数不变。标尺只由过去训练／校准样本得到。

### H18｜当前 LUPI 探针不能回答“蒸馏有无增益”

这项针对未上线的实验，列为 **P1 准入阻塞**，不是当前生产收益错误。

| 文件：[model/experiments/run_lupi_probe.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_lupi_probe.py) | 行号 | 缺口 |
|---|---:|---|
| 默认输入 | 25、26、27 | 指向旧 V30 OOF／底表，不是本次 clean 基线 |
| KEY 与 teacher merge | 30、108、116 | 只按 match/market/side 对齐，忽略 early 与 live 的 line |
| 训练 mask | 139 | 参考季标签可进入后续参考月训练 |
| ALPHAS／目标 | 34、179 | 没有同容量 alpha=0；把真实 unit 与原始 teacher score 混合，量纲与合同都不同 |
| 分数拉伸 | 170 | 用训练内预测标准差拉到旧 score 标尺，不等于 OOF 校准 |
| 报告选择 | 265、282 | 全 Dev 按新分数取全期 K，未来候选可替换过去下注 |
| 正结论规则 | 303 | “两个变体为正”不能替代独立对照和选择修正 |

**两个直接反例：** early over2.5 与 live over3.5 同 KEY，merge 接受并混入教师−1；再给评估集合添加一个未来高分候选，早先已经选中的 match1 会被 match3 取代。

**额外覆盖偏差：** 用 inner join 要求后续 live 教师存在，可能按未来数据覆盖筛掉早盘样本。训练时可以缺教师，评价应保留完整早盘资格集合，并与 alpha=0 在同一集合对照。

**修复：** 教师先输出同场物理结果分布，再投影到**学生早盘合同**；教师训练预测必须时间 OOF；学生同容量 alpha=0 为主对照；只用过去确定的门槛或当时可用的日内预算选单。完整替代方案见第16节。

## 6. P2：诊断名称、机器台账和可清理项

### H19｜多组件 family_std 平均不等于最终族间分歧

[model/core/raw_oof_store.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/raw_oof_store.py) 行 66 单组件标准差已正确；[model/core/v2_engine.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/v2_engine.py) 行 1033、1049 对各 bundle 数值直接平均，包括 family_std。

**已复现：** 组件一两族(+1,−1)，组件二(−1,+1)。代码返回 std=1；先把各族跨组件平均后，两族都是0，真正最终族间 std=0。主 score_policy 两行仍是0，**主评分没有在此例改变**。

**修复：** 改名 mean_component_family_std，或先聚合每族输出再计算；另存 seed／component disagreement。当前属诊断问题，未来若用它筛风险就成为 P1。

### H20｜台账 CSV 坏行、复制逻辑与失效入口

[research/ledger.csv](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/research/ledger.csv) 行 27 有未加引号的 ASCII 逗号，13 列变14列。原样 pandas 读报 `Expected 13 fields in line 27, saw 14`。用 csv.DictWriter 重建并校验 schema；不以忽略坏行来“修复”台账。

清理建议：

| 对象 | 定位 | 处理方式 | 不应做的事 |
|---|---|---|---|
| 未使用的 eff_fp／eff_cutoff 计算 | [model/core/v2_engine.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/v2_engine.py) 行 613、621、627 | 确认调用图后删除局部死赋值／多余 hash 计算 | 不为删除内部变量破坏公共调用签名 |
| 未消费的 CONTRACT_FIELDS | [model/experiments/run_v31_wave4_pk.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave4_pk.py) 行 43 | 接入 H09 真正核验 | 直接删字段、让防线继续缺失 |
| 因果 κ helper | [model/features/water_lines.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/water_lines.py) 行 73 | 接入 fold 或明确弃用替代设计 | 因“未调用”就删掉，而继续使用泄漏常数 |
| 重复池过滤 | b0_eval／zero-retrain／diagnostics／日推 | 合并到一个 PoolSpec | 只改最新报告脚本 |
| 重复时间／牌数／半场投影／收益函数 | H03／H04／H06／H15 所列路径 | 共用纯算子，薄适配层 | 把不同语义同名函数继续复制 |
| 全局 suppress warnings | [model/core/v2_engine.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/v2_engine.py) 行 55 | 改成局部已知 warning；缺身份／缺标尺进审计表 | 静默吞掉新增数据缺口 |
| 已退役 V1 配方、遗留 backend 与历史实验入口 | [model/configs/__init__.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/configs/__init__.py) 行 71、238；engine 各 backend | 已退役配方归档并禁用入口；仍使用的 V2／legacy backend 保留、版本化 | 仅凭旧名字判死代码并批量删除；native 分支仍可能可调用 |
| 审计前实验脚本及结果 | research 中旧 run_id | 标 archived/pre_audit，保留可追溯数据和配方 | 改旧结果让其看起来属于 clean run |
| 当前 LUPI 默认入口 | [model/experiments/run_lupi_probe.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_lupi_probe.py) 行 25 | 标 quarantine，替换后另立新实验 ID | 把旧结果算作 V3.2 蒸馏验证 |
| 文案“零泄漏全通过／100%根因／永久无效” | [HANDOFF.md](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/HANDOFF.md) 行 79、84、94 | 改成与证据相称的状态 | 用文档宣布代替数据与主链验收 |

**目前能够安全删除的是已确认未被读取的内部冗余；大量历史脚本应归档而非删除。** 它们仍承载实验可复现性。

# 第三部分：今天实测与旧 V3.1 实验的裁决

## 7. 最新榜单支持的判断，以及它暂时不支持的判断

### 7.1 先区分“用户报告结果”和“本包可核结果”

下表摘自 [PROMPT_FOR_EXPERT_AI.md](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/PROMPT_FOR_EXPERT_AI.md) 行 51 后的最新清单，**未由本轮独立全量复算**。ROI 使用各自实际下注量作分母，DD 为销售日口径。

| 轨道／池 | V30：单量／PnL／ROI／DD | B0＋M06A：单量／PnL／ROI／DD | ΔPnL |
|---|---|---|---:|
| early18 | 1127／90.33／8.02%／13.38 | 1124／91.18／8.11%／11.91 | +0.85u |
| early20 | 1148／85.32／7.43%／15.38 | 1146／87.05／7.60%／13.18 | +1.73u |
| early10 | 978／66.48／6.80%／11.03 | 973／66.86／6.87%／11.93 | +0.38u |
| live18 | 1300／69.89／5.38%／13.67 | 1299／74.92／5.77%／13.29 | +5.03u |
| live20 | 1349／71.92／5.33%／17.10 | 1348／80.16／5.95%／16.10 | +8.24u |
| live10 | 1115／79.21／7.10%／14.80 | 1112／82.11／7.38%／14.80 | +2.90u |

包内 [research/experiments/EXP-V31-WAVE4-PK/outputs/v30_vs_v31_pk.csv](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/research/experiments/EXP-V31-WAVE4-PK/outputs/v30_vs_v31_pk.csv) 共132行，只有 V30、B0、T2、T3、50:50 shadow；池子只有旧 Real_Executable、旧 Derived_Star、all_20。**没有最新 B0_M06、18 池、Real_Asian10 对应行。**

其中 raw V30 all20 可与最新表核对：early 1148单／85.316u、live1349单／71.924u，四舍五入吻合。最新 M06 双轨表的生成脚本、参数轨迹、决策账本和 manifest 未齐，不能据此把所有后续归因视为复验通过。

### 7.2 池子的明确取舍

**早盘：下一轮默认18池。** 据报告值，B0＋M06A early20 比 early18多22单，却少4.13u，DD多1.27u。当前证据支持18为风险基准。但两池同场排名会替换候选，“20多出来的收益”不是单独把额外让角相加即可得到。

**临盘：18做风险基准，20做收益挑战者。** live20 比 live18多5.24u，DD多2.81u，ROI高0.18个百分点。它是收益／回撤交换，不是无条件全面胜出；而且都要先接受严格T−45重算。

若需要把偏好写进预注册，可用描述性风险效用：

$$
J=P-\lambda_{\rm risk}DD.
$$

按当前报告点估计，20优于18的条件是
$$
\lambda_{\rm risk}<\frac{5.24}{2.81}\approx1.865.
$$

这只是把风险偏好显式化，**不是用历史数据拟合最优 lambda，也不是置信结论**。正式决定还需同日增量分布与共同资金上限。

**10池只做辅助。** 不以它的独立ROI直接覆盖18/20目标，也不把“18池内被选中的Real_Asian部分”当作独立10池策略。例如early18内部905笔Real_Asian与独立10池973笔，不是同一选单集合。

### 7.3 “45删3变43”是文案错，但“删常数列必为零效应”也是错

[model/core/feature_sets.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/feature_sets.py) 行191、224的真实变化：

| 轨道 | V30 | B0/V31 clean | 删除 |
|---|---:|---:|---|
| early | 45 | 43 | has_ev11_mask、is_bookmaker_crown，共2列 |
| live | 56 | 53 | 上述2列＋has_live_xi_mask，共3列 |

更关键的是，[model/core/v2_engine.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/v2_engine.py) 行258采用 `gamma=.15/X_s.shape[1]`，行357、379、407的树族采用列抽样。删掉零列仍改变核带宽或抽样候选：core维度45→43使gamma增加约4.65%，56→53增加约5.66%。

因此，B0与V30并非数学保证相同。一个月窗口的 std=0，只能证明该月该配置下观察到零差，不能证明所有月份和所有族严格相同。**不能据此宣称T3退化的100%物理原因已被证明，也不能据此直接认定已有结果算错。**

最低诊断应保存每月／每族：

```text
raw_prediction_delta
frozen_scale_delta
score_odd_delta
penalty_even_delta
calibrated_edge_delta
selection_switches
```

以此区分底层输出变化、标尺变化、后处理变化与门槛附近的离散换单。

### 7.4 M06A 是优先确认方向，不是已经得到完整概率分布

当前实现校准的是有效结算胜率。设 unit 的正负部分为 `U+ = max(U,0)`、`U− = max(−U,0)`：

$$
e(x)=\frac{E[U^+\mid x]}{E[U^++U^-\mid x]}.
$$

它既不是“不败率”，也不是“全赢概率”。已有固定同场权重、logaddexp、正斜率互补设计值得保留。最小确认矩阵应固定为：

| 基础引擎 | raw | global calibration | M06A_lam005 |
|---|---|---|---|
| V30 clean | 对照 | 单标尺对照 | 分品类偏移增益 |
| B0 clean | 对照 | 单标尺对照 | 候选 |

**主比较是 B0 M06A−B0 global／B0 raw。** 直接比较V30 raw与B0 M06A同时改变底层模型和校准，不能把差值全部归给M06A。global映射若被精确逆映射回原score、且未改其他环节，可能应严格还原原分数，可作为很有用的零效应测试。

每个品类必须输出unique_matches、有效暴露量、参数边界命中、优化器状态和真正未来OOF损失。min_hist=150不是保证三类各有150个独立有效样本，更不是盈利保证。

### 7.5 回溯门槛峰值不能直接拿来上线

early18的2.0门槛ROI12.50%、live18的2.2门槛ROI15.68%，来自已经看过的门槛扫描。它们可以生成候选，不能成为“早盘最优2.0、临盘最优2.2”已确认结论。

门槛升高还改变交易量、日历暴露与类别构成。应固定下一段的两个候选门槛，比较净增量、ROI及回撤分布；不在每个外层验证窗事后挑最好门槛。参考季已被看过，不再当新的独立选优依据。

## 8. 旧 V3.1 实验：哪些结果保留，哪些论断降级

### 8.1 旧数值必须绑定旧 run_id

审计前B0约74.95u，修后clean B0为63.695u；修后T3为74.305u，才对应当前clean差值+10.61u。旧B0、修后T3、旧置信区间不能混拼。

[research/experiments/EXP-V31-WAVE4-PK/outputs/wave4_pk_summary.md](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/research/experiments/EXP-V31-WAVE4-PK/outputs/wave4_pk_summary.md) 给出的all20边际比较：

| 相对V30 | early Dev ΔPnL／95%CI | live Dev ΔPnL／95%CI |
|---|---|---|
| B0 | −.2925／[−7.177,6.87915] | +2.543／[−6.22945,12.1595] |
| T3 | −15.222／[−38.4451,7.39938] | −9.9365／[−34.484,15.2961] |
| T2 | −31.3155／[−56.9747,−6.70867] | −34.6695／[−64.3514,−5.98228] |

这些区间仍受本报告指出的合同／时间认证边界限制，但不应随意改写其已有点估计。T3对旧辅助池B0的正差值得保留；不能外推成18/20及live普遍有效。

### 8.2 历史实验逐类处置

| 实验／结论 | 保留的经验 | 下一步状态 |
|---|---|---|
| T2 | 当前具体实现对clean底盘明显不利；复杂“去红牌/SOS修正”并不自动产生有用信号 | 继续拒绝此配方，不重开整套；“所有11v11信息永远无用”超出证据 |
| T3 | 交互特征可能只对特定轨道、盘口身份有帮助；门槛附近错误换单影响很大 | 不全系统推广；旧局部正结果归档为限定条件证据 |
| T1／T5／T7 | 粗暴拼接xG、赔率轨迹或主任信号没有获得当时的稳健增量 | 不重复搜索原配方；原数据／实现有变才能重开 |
| T4_sem／T4_bundle | 同时改多个语义和维度，负收益不能归因到单个信息源 | 保留失败组合；不捆绑重做 |
| T4_slim | 删四族后的该实现指标下降；容量、权重重分配、相关误差和标尺均可能影响，不能唯一归因于多样性损失，也不能证明“这六族和权重永远最优” | 保留六族基准；新族先小权重加法，而非删除式替代 |
| T4_drop | 仅删两个可解释的冗余列，值得一次干净、单变量复核 | 一个独立挑战者，不与新语义／新模型一起做 |
| R1b | 无条件.5/.5角牌分仓没达到门槛 | 继续归档；不能拿“被压制48笔”直接当独立增益 |
| G_strict／G_openpool | 当前水门／下界配方未建立收益与风险优势 | 不直接下探.68；未来重启须换成有覆盖验证的下界 |
| Q 退盘 | 0/1055真实邻线覆盖，策略从未切换 | 状态应是blocked_data，不是退盘数学已被证伪 |
| LUPI probe | 现探针混合同、缺alpha0、用全期K，不能识别蒸馏效果 | 旧产物不作为晋级证据，按新协议重做 |

Wave3现成结果中，R1b Δ−1.337、CI[−8.351,5.475]；G_strict −7.810、CI[−31.953,15.485]；G_openpool +.490、CI[−35.828,35.950]。拒绝这些具体配方是合理工程选择；宽区间不等于已证明整个方法族永久无效。

[model/experiments/run_v31_wave3_cards.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_v31_wave3_cards.py) 行120的G下界使用简化 `sqrt(p(1−p)/Nmatches)`，没有完整包含校准参数估计与选优误差，不可直接称覆盖经过验证的95%概率下界。

### 8.3 三个应该长期保留的研究纪律

1. **因果正确与收益高是两种验收。** 因果修复后PnL降低，不是恢复旧版本的理由；修复后PnL升高也不自动说明“修复产生Alpha”。
2. **候选被挤掉与其值得下注是两件事。** 同场强相关、已满风险额度、候选价可执行性都要进入反事实账本。
3. **否决具体配方，保留可识别的问题。** 零覆盖、旧底盘污染、全期排序和真正的样本外负增益应使用不同状态码，不能都叫“永久淘汰”。

---

# 第四部分：单队盘临盘掉血与牌角球偏科的可识别诊断

## 9. 单队盘的定价公式本身，哪些对、哪些只是固定假设

### 9.1 不能把 overround=1.055 自动说成“双重抽水”

[model/features/water_lines.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/water_lines.py) 行279、367，先按亚洲盘结算约束求进球泊松或角／牌负二项均值；行441计算有效结算胜率；行492给单队港水。

对同一个固定合同，定义五态概率：

$$
(p_{\rm FW},p_{\rm HW},p_{\rm P},p_{\rm HL},p_{\rm FL}),
\quad
W=p_{\rm FW}+\frac12p_{\rm HW},\quad
L=p_{\rm FL}+\frac12p_{\rm HL}.
$$

$$
A=W+L,\quad e=W/A,\quad
E[R_h]=hW-L=A\{(1+h)e-1\}.
$$

当未触发最低水位裁剪，派生水位
$$
h_{\rm derived}=\frac{1}{1.055e}-1
$$
使模型自身期望为
$$
E[R]=A\left(\frac1{1.055}-1\right)
\approx-0.0521327A.
$$

**不是每注固定亏5.213%。** 退款／半走不同，A不同。实际模块对牌均值2.3得到line=2、HK=.898、A=.7755404，未舍入EV=−.0404310；与公式一致。此处五态到水位的换算不是明显代数Bug。

真正待验证的是分布假设：固定NB离散度、主客独立、半场映射、报价父合同是否同一时刻与同一来源，以及理论报价能否实际执行。仅两条父盘口约束，在固定分布假设下能反解两个均值，不足以识别真实相关性与尾部。

### 9.2 +8.12% 与 +2.11% 不能直接证明一个“临盘机制”

这两个数分别来自early18内部的单队子集和live20内部的单队子集，**池不同、时间不同、候选线不同、入选集合也不同**。直接相减不是单因素实验。

固定1.055在两轨都使用，本身无法解释全部收益差。至少有六个相互混杂的来源：

1. 父盘口／水位与单队线在早临之间改变；
2. 模型看到的首发与历史状态不同；
3. 分数标尺、后处理偶部、校准不同；
4. 单队身份与XI角色定义不同；
5. 同场cap导致牌／角／球候选替换；
6. closing proxy、availability或事件标签问题。

### 9.3 最小诊断：先固定合同，再做四格

选定同一批比赛、同一目标队、同一早盘合同 `C0=(market,side,line0,period)`，保存两个时点的信息。教师／live模型必须投影到C0，不能用live换线后的原始score代替。

| 格子 | 预测信息 | 报价 | 解释 |
|---|---|---|---|
| A | early信息 | early同合同价 | 基准 |
| B | live信息，预测C0 | early同合同价 | 信息增量诊断 |
| C | early信息 | live仍可观察到的C0价 | 同合同价格移动诊断 |
| D | live信息，预测C0 | live的C0价 | 联合变化 |

B使用晚信息去解释早价，**只能作归因诊断，不能当可执行早盘利润**。若live没有C0真实报价，C/D应标缺失；可以另算定价模型情景，不与真实成交价混表。

接着分两层：

- **固定候选／固定仓位层：** 用proper loss、五态校准、EV误差评价概率与定价。
- **当时可执行选择层：** 各时点按自己的资格、报价和固定规则选单，分解进入、退出、换合同、同场顶替的现金差。

必要时用两种顺序平均的Shapley分解避免把所有交互强行归给第一步，但仍是受条件限制的归因，不是因果机制已证明。

### 9.4 必须优先检查的角色语义

[model/features/v3_common.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v3_common.py) 行52统一给10个live指标算H−A；[model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行1461、[model/features/v2_prematch.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v2_prematch.py) 行1224再对非hcap只乘over/under符号。

于是同场home team-total over与away team-total over获得相同XI差值。例如主攻击人数3、客1，两边单队大都是+2。它与其他own-team投影不一致。

**这是一项P1语义候选，不是证明H−A不能作为背景信息。** 若本意是比赛背景，改名context并保留；若本意是目标队阵容，先输出双方原始量，再投影成own／opponent。只做一个角色版本对照，不能凭临盘ROI跌就认定因果根因。

### 9.5 B批四项的清理顺序

| 项目 | 代码定位 | 正确处置 | 实验约束 |
|---|---|---|---|
| card_clash_edge单队混双方 | [model/features/build_big5_v2.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/build_big5_v2.py) 行1443；[model/features/v31_ablation_features.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/features/v31_ablation_features.py) 行801 | 拆own／opponent／match_context；双方冲突信息可有价值，不应一概删除 | 只改这一结构，其他冻结 |
| pts_gap_dir用于total | builder行1421；repair行786；T4行549 | H−A、abs gap、points sum代表不同假设；需要交换主客不变的total背景时使用明确对称量 | 不把abs gap当必然真理；先定义语义后做一次对照 |
| ref_mkt_unit全半场混桶 | builder行1444；repair行833；T4行445 | 桶加period；team_total明确目标角色／每场权重 | 当前T4只覆盖部分team_total，不能说已全修 |
| 24对高相关 | 特征审计清单 | 先删严格代数冗余；只是相关的列用收缩与条件增量判断 | 不做24对逐一按收益选删；T4_drop单独一次 |

**启动V3.2前必须统一的是“同名却不同公式／目标身份”的口径；是否删掉某个有明确信息含义的背景特征，属于模型实验。** 将二者分开，才能知道收益变化来自纠错还是信息变化。

## 10. 牌强、角少、球弱：先分清三种原因

从87笔角球盈利、33笔进球亏损，不能判断全市场信息含量。应该用所有当时可预测的候选、按比赛聚类，建立下列三层漏斗：

| 层 | 要问的问题 | 需要的统计 |
|---|---|---|
| 信息层 | 基本面是否比当时市场锚更好？ | 全候选OOF proper loss／Brier／计数似然；分品类、season、price_origin |
| 标尺层 | 相同预测优势是否给同等强度分数？ | score分布、effective win calibration、A暴露、frozen scale、选择前后校准 |
| 选择层 | 有优势候选是否被同场更强牌信号替换？ | chosen/suppressed账本、与已选单共同收益、边际风险和可执行价格 |

若信息层不改善，单纯加角／球权重只会放大噪音；若信息好但分数标尺错，先校准；若两者都好但被同场cap压住，再谈组合分配。

**进球盘的明确裁决：保留模型与候选，不强制交易。** 当前27／33笔选中进球样本太少，且是选后样本，不能证明进球市场不存在Alpha。也不应为了平衡三类出单占比，把期望为负的球盘硬塞回组合。它可以在18／20研究池中保留，执行时自然因EV门槛未达而少出单。

# 第五部分：V3.2 的具体架构与数学方案

## 11. 先固定数据合同，再分 early／live

### 11.1 分轨结论：是，但共享底层定义

**early与live独立训练／校准／门槛评估，底层合同、结算、时间解析、基本特征算子共享。** 当前已有early/live特征集差异，不需要再造两套重复工程；需要的是把差异显式版本化。

early使用19:00当时能取得的信息；live使用T−45已确认的信息。不能用“同名特征”掩盖不同成熟时刻，也不能让两个团队各写一套牌数、半场比例或池筛选。

```mermaid
flowchart TD
    A["历史版本与报价快照"] --> B["统一时点和合同校验"]
    B --> C["19:00 特征"]
    B --> D["T−45 特征"]
    C --> E["早盘模型与校准"]
    D --> F["临盘模型与校准"]
    E --> G["同合同 EV 与风险分配"]
    F --> G
    B --> G
    G --> H["推荐版本与成交账本"]
    H --> I["独立结算与配对评价"]
```

最小行级schema：

```text
identity:
  match_id, market_key, period, target_team, side, selected_side_line
  contract_id, settlement_rule_version
timing:
  track, decision_at, kickoff_utc, source_public_at, ingested_at
  feature_max_available_at, label_ready_at, availability_basis
quote:
  quote_id, snapshot_id, bookmaker, hk_odds, price_origin
  parent_quote_ids, parent_max_available_at, overround, pricing_model_version
lineage:
  data_snapshot_hash, feature_definition_hash, kappa_profile_hash
  checkpoint_id, model_run_id, calibration_run_id, policy_run_id
prediction:
  score_raw, score_odd, penalty_even, family_predictions
  effective_win_prob, exposure_A, optional_five_state_prob
decision:
  resolved_pool, research_eligible, execution_eligible, exclusion_reason
  recommendation_id, intended_stake
execution:
  order_id, accepted_at, filled_at, filled_line, filled_hk, filled_stake
  unfilled_cancelled_amount, hedge_order_id
```

日收益按北京时间12:00销售日聚合。19:00之前已开球的比赛，不能自动成为19:00早盘可下注对象；已开赛、缺时点或缺合同的行必须有明确资格结果。

### 11.2 三类一致性不变量

1. **时间不变量：** 任意修改decision之后才可得的结果／事件／报价，都不改变当时特征、参数与选择。
2. **合同不变量：** 同合同的unit／价格／规则与模型无关；模型只能改变预测及选择。
3. **批次不变量：** 同样输入的一场比赛，单独预测、并入其他比赛、重跑或分批，分数和资格一致。

验收优先测试这三类行为，不需要给每个低风险重构堆叠复述实现的单元测试。

## 12. 校准与风控：先让角、球和牌在同一尺度比较

### 12.1 分品类校准，采用收缩而不是大量独立小模型

固定OOF分数标尺后，保留现M06A的低自由度结构作为第一候选：

$$
e_{i,t}
=\sigma\!\left[
a_{0,t}\exp(\delta_{c,t})
\frac{s_{i,t}^{\rm odd}}{\sigma_{\rm frozen,t}}
\right],
\quad a_{0,t}>0,
\quad \sum_c\omega_c\delta_{c,t}=0.
$$

global基线只有公共斜率；三个品类相对global增加两个可识别偏移自由度，通过L2收缩。每轨独立，稀疏品类向global收缩，不按某个品类少量入选赢输自由调阈值。

固定每场原始候选权重 `w_i=1/n_match_contracts`，先定义后筛有效标签。损失：

$$
\mathcal L
=\frac{\sum_iw_i[-U_i^+\log e_i-U_i^-\log(1-e_i)]}{\sum_iw_i}
+\lambda\sum_c\delta_c^2.
$$

push行对数据项贡献0，但不改变其他合同原有权重。所有参数只拟合过去成熟Dev OOF。初次确认保留当前lambda=.05，不同时重扫lambda、门槛、池、仓位。

**odd与policy分数不要混：** score_odd可用于互补校准；penalty_even是策略冲突扣分，应单列，不作为概率logit含混相加。保留当前后处理作基线，但未来用概率输出时明确何处属于概率预测、何处属于决策惩罚。

### 12.2 单靠e只够判断优势符号，不够比较不同退款结构的绝对EV

$$
EV(h)=A\{(1+h)e-1\},\qquad
h_{\rm BE}=\frac{L}{W}=\frac{1-e}{e}.
$$

若只知道e，能得到盈亏平衡水位；不同盘口的A不同，绝对优势、波动及Kelly仍不完整。整数线、半数线、四分线的退款结构不能统一当二元全赢／全输。

第一阶段可用严格OOF估计 `A=E|U|` 并强收缩，或直接使用五态分布；完整分布模型尚未通过前，保留小额固定仓位，不把一个e值塞进二元Kelly便称“最优资金管理”。

### 12.3 动态水门的最小可回测定义

对当时真实可执行的水位h，预测W、L，设稳健界W_L、L_U及每u成本c：

$$
EV_{\rm lower}(h)=hW_L-L_U-c.
$$

初次候选规则：

$$
h\ge .76,\quad
EV_{\rm lower}(h)\ge\varepsilon,\quad
h\ge\frac{L_U+c+\varepsilon}{W_L}
\quad(W_L>0).
$$

其中epsilon与风险置信水平由预先资金政策给定；W/L界应来自过去按比赛／日期重采样的整条拟合流程或有覆盖验证的校准法，不使用简单二项标准误冒充完整不确定性。

这先在现有.76地板内排序和排除低优势候选。**不要第一轮就重新测试已失败的.68放宽方案。** 只有新增真实报价覆盖和有效样本外校准之后，才另立低水位实验；不能用这轮盈利结果不断回调门槛。

### 12.4 “退盘”必须是选择另一条真实合同

给定同一时点的邻线报价集合 $\mathcal Q_t$，只在当时可见且可执行的合同上求：

$$
q^*=\arg\max_{q\in\mathcal Q_t}
\left[EV_{\rm lower}(q)-\lambda_{\rm risk}\,\mathrm{risk}(q)\right].
$$

每条线都重新从同一物理分布计算五态、价格和风险。没有邻线报价时，结果就是“不切换／数据不足”；不能用公式捏造邻线成交价。同方向相邻线的累计胜负事件及固定赔率下的逐场支付关系须满足应有单调性；push、半赢、半输各态概率不要求逐项单调。所有线共享同场基础分布，不能随输入line重拟一套分布造成表面套利。

Q的0覆盖应先修数据能力，再判断策略。保存“原线／候选邻线／拒绝理由／真实价时点”账本，才可评估退盘收益。

## 13. 释放被压制角球：从计数愿望改成边际效用

### 13.1 三个约束无法同时成立

原选单规则match_cap=1是最多一笔，并不天然等于资金上限。基准每笔默认1u。若同场已经成交牌1u，再要求总资金上限stake_cap_match=1u，同时新增正角球仓位，这三件事不能同时满足。必须提前少投早仓、允许额外风险，或把角球留在影子账本；若分成两笔，还需预先修改原来的最多一笔约束。

48笔被压制角球的独立PnL最多是**机会诊断**。释放它们的正式效果应包括：

- 少投／放弃原牌单的损益；
- 两者同场相关性与总风险；
- 实际可用水位与资格；
- 新增订单执行时刻；
- 对其后销售日预算的占用。

不能只把新增角球赢利加上而保留原牌单全部收益。

### 13.2 最小组合判据

对同场候选收益向量R，使用过去OOF估计的同场联合分布或完整比赛收益向量重采样。先比较三种事前可执行政策，避免把新排序与分仓混算：

1. **原基准：** 当前score-top1，一笔1u，保留原count cap。
2. **排序对照：** 稳健EV-top1，一笔1u；这一差值单独评价换排序的效果。
3. **分仓挑战：** 在同样EV输入上允许最多两笔，另设stake_cap_match=1u，分配总额不超过1u。相对EV-top1的差值才对应组合效果。这是预注册的新策略，不是假称仍遵守原count cap。

可采用预注册的均值—方差效用：

$$
\max_{s\ge0,\ \sum_js_j\le1}
\left\{s^\top\mu_L-\frac{\gamma}{2}s^\top\Sigma_U s\right\}.
$$

这是一种独立的风险目标；若从对数效用严格作二阶展开，二次项应使用 E[RRᵀ]=Σ+μμᵀ，而不能只写协方差Σ。

或者直接在场景上优化对数财富：

$$
\max_{f\ge0}
\sum_\omega w_\omega
\log\left(1+\sum_j f_jR_{j,\omega}\right),
\quad\sum_j f_j\le f_{\rm match,max}.
$$

不能把同场牌、角、球当独立伯努利拼场景。样本少时将协方差向稳健正相关结构收缩；没有足够联合证据时默认基准。上式 $\Sigma_U$ 表示事前定义的保守协方差估计／风险包络，不是逐元素取上界后就保证正定。

两种优化形式只选一种作为第一实验，风险系数预注册。原R1b固定.5/.5已失败，只有新的校准EV／联合风险模型通过独立验证时，才有理由测试新的分仓政策。

### 13.3 真正适用五态的Fractional Kelly

对单合同的实际收益集合
$$
r=(h,\ h/2,\ 0,\ -1/2,\ -1),
$$
全Kelly求：
$$
f^*=\arg\max_{0\le f\le f_{\max}<1}
\sum_kp_k\log(1+fr_k).
$$

若一阶期望≤0，非负约束下不下注；否则求单调导数根：
$$
\sum_k\frac{p_kr_k}{1+fr_k}=0
$$
或落在给定风险上限。实际只取事前固定的分数 $\eta f^*$，例如研究起点 $\eta=0.1$，再受单场／销售日／已持仓上限约束。0.1是保守政策示例，不是从当前ROI拟出的最优值。

对数目标依赖概率可信程度。当前只有e校准、没有完整A／五态或稳健界时，不具备直接启用这条Kelly公式的证据。

### 13.4 四态协同的可执行定义

| 状态 | 可以做什么 | 账本必须保留什么 |
|---|---|---|
| CONFIRMED | 检查原订单是否成交；默认不重复加仓 | 原filled量与价格不变 |
| CANCELLED | 撤未成交部分；已成交仅能通过有真实价的cashout／新对冲处理 | 原仓仍计损益，撤单回执或对冲新单 |
| COEXIST | 在剩余额度内新增另一玩法 | 不回溯缩早仓；联合敞口 |
| ADDED | 原来无仓且live独立通过门禁时开仓 | live真实时点、价格、可用资金 |

若希望early只投.5u给live留额度，必须在early就定义此政策；后续没有live信号时，也不能回头把early改成1u。

## 14. 模型架构：保留六族，让品类背景和目标角色真正可用

### 14.1 当前“多视图”不是完全没有分品类

当前引擎已有按市场／品类的视图，不能把“再加三个category head”包装成全新发现。V3.2的实质应是清楚的目标函数、共享与品类偏移的收缩、独立校准、报价后的EV，以及新增模型与原族的残差互补。

牌类样本多，完全独立训球／角小模型可能增加方差。优先使用：

$$
g_c(x)=g_{\rm shared}(x)+\Delta_c(x),
\qquad \lambda_c\|\Delta_c\|^2.
$$

低样本品类更强收缩；再以真正OOF比较是否值得独立化。训练权重先按比赛固定，不把同场40行当40场。

### 14.2 odd信号与比赛背景分开输入

如果两侧某特征完全相同，直接做反对称差分会把它消掉。裁判严格度、节奏、阵容完整度等可能是重要背景，但不必自己带方向。

设方向信号 $x_o=(x_+-x_-)/2$，背景c在两侧相同，构造：

$$
g(x_o,c)=\frac{f(x_o,c)-f(-x_o,c)}2.
$$

这样背景能调节方向效应，同时保证 $g(-x_o,c)=-g(x_o,c)$。目标队、对手、主场身份先按合同正规化，再进入方向／背景通道；不靠随意abs或sgn修符号。

如保留半全场冲突惩罚a，应单列 $s_{\rm policy}=g-a$。它可以使两侧policy score不再严格互为负，不能再把policy score当互补概率logit。

### 14.3 新族接入顺序

**第一：CatBoost小权重挑战者。** 原论文的ordered boosting与类别处理用于减少特定预测偏移，不能替代本项目的时间切分与合同隔离。[R1] 官方has_time保留输入顺序、避免相关随机排列；同场多合同仍可能相互关联，因此第一版只用低基数类别、明确独热或严格比赛分组的历史编码，不直接喂team_id做标签记忆。[R2]

**第二：市场锚上的计数分布残差头。** 它的价值不仅是换一个回归器，而是能统一预测邻线／单队／全半场五态，服务真实EV和退盘。

$$
\log\mu_H=\log\mu_{H,\rm anchor}+f_H(X),\qquad
\log\mu_A=\log\mu_{A,\rm anchor}+f_A(X).
$$

进球先从有强收缩的泊松残差开始；角／牌可用

$$
Y\sim NB(\mu,r),\qquad \mathrm{Var}(Y)=\mu+\mu^2/r.
$$

r仅用过去训练数据估计，先固定／全局收缩再考虑品类差异。牌数本身含黄牌与两倍红牌，NB只是有效总数近似；若引入黄／红复合分布，必须与统一事件结算器一致。

物理count head按每场一份实际主客计数训练；合同head按五态投影训练，两者不能重复把同一个结果当几十份独立观测。主客相关性作为后续独立假设，不能用两条父盘就宣称已经识别。

**第三：轻量强正则MLP／TabM。** TabM属于参数共享的MLP集成方向，值得作为与树／线性不同的归纳偏置候选，但论文基准不证明本项目会盈利。[R3] 先比较小MLP；只有OOF残差互补、推理资源合格，再测小TabM。不在几十笔进球出单上单独训大网络。

### 14.4 保护六族多样性的增量融合

保留当前六族组合 $p_0$ 或统一校准后的输出，新族 $p_{\rm new}$：

$$
p_{\rm mix}=(1-\alpha)p_0+\alpha p_{\rm new},
\qquad \alpha\in\{0,0.1,0.2,0.3\}.
$$

概率融合先保证同合同、同支持集、同标尺。若仍融合分数，必须先经冻结OOF标尺校准，不能直接混合不同族的原始score。

alpha只在内层过去数据选择；外层验证保持不变。新族通过的判据是**组合后**的proper loss／经济增量／牌类非劣，不是新族单独训练loss更好，也不是“与旧族相关低”本身。

## 15. 系统HPO：先开放真正生效的参数，再限制搜索预算

### 15.1 先修参数接口和指纹

[model/core/v2_engine.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/v2_engine.py) 行306、357、379、407有硬编码参数。只改config文件而训练器没读取，或者改了参数却继续命中旧缓存，都不是真正调参。

ModelSpec应列出family_params、view_weights、family_weights、time_weight_policy、random_seed、feature_schema，并全部纳入recipe hash。记录requested_params与effective_params，禁止悄悄回退默认后仍用请求参数命名结果。

### 15.2 第一轮最小搜索空间

以下是建议的预算与候选，不声称是文献证明的最优参数：

| 对象 | 首轮开放 | 限制 |
|---|---|---|
| 现有线性／逻辑族 | 当前正则倍率{.5,1,2} | 不同时动所有族权重 |
| 现有树族 | depth{2,3,4}；L2小网格；叶最小独立比赛数 | 把按行计数的叶阈值转换／校验为比赛有效量 |
| 时间衰减 | 明确calendar-day half-life，如90／180／365／不衰减 | 若旧参数按轮次计，作为不同政策单独实验，不偷换单位 |
| CatBoost | depth3—5；L2{10,30,100}；固定小学习率与早停 | 使用过去内层窗早停，不能看外层月 |
| 小MLP | 2层、64或128宽；固定小网格dropout／weight decay | 不把深度／宽度／激活／embedding全面搜索 |
| 小TabM | 一个小规模配置与MLP同预算比较 | 先证明残差增量，再扩容 |
| 融合 | alpha{0,.1,.2,.3}或单一收缩偏移 | 不对每季每池独立寻最优权重 |

先测旧族的一个稳定小空间，再新增一个族；一个track每批 **24—32个trial上限**可作为起始工程预算。用Optuna/TPE只是组织搜索与记录的工具，不会消除选择偏差。[R4]

### 15.3 严格的嵌套时间验证

对每个外层月 $m$：

1. 只取该月最早decision前已成熟且允许拟合的历史。
2. 在其中设置若干更早的连续内层验证块；match_id不可跨训练／验证，全部盘口同组。
3. 所有预处理、κ、尺度、超参、校准和融合仅在内层决定。
4. 锁定后预测外层月；外层标签只用于最终评价。
5. 参考季按本次规则不进入参数搜索。

不能在整段Dev上选超参，再把同一Dev的旧月窗成绩当作未参与选择的泛化表现。嵌套验证用于评估“训练＋搜索”整个过程，非嵌套择优会产生乐观偏差。[R5] 本项目必须采用时间前推，不能照搬文档示例中的随机K折。

初轮优化目标用按品类等权或预定权重的OOF proper loss，同时对牌类设非劣约束；外层再看冻结政策经济结果。不要直接对几十个trial最大化厚噪声PnL。所有trial包括失败／提前停止的都登记，停止规则必须只看可比的内层信息。

## 16. LUPI：使用晚信息教学，但学生不能偷看晚信息

LUPI／广义蒸馏允许训练时使用推理时不存在的额外信息，其方法来源并不自动保证体育时间因果与合同对齐；下面是本项目的必要实现约束。[R6]

### 16.1 正确的训练数据单位

每个历史比赛m：

- 学生输入 $X_m^E$：19:00当时可得特征；
- 教师输入 $Z_m^L$：严格T−45可得信息；
- 监督标签 $Y_m$：当场正式90分钟结果；
- 学生合同 $C_m^E$：早盘时选定的线、目标队和方向。

教师输出必须是 $P(Y\mid Z^L)$ 或 $P(U(C^E)\mid Z^L)$。若教师只给“临盘3.5线的score”，不能直接教“早盘2.5线的unit”。

教师为每个训练比赛生成时间OOF预测：拟合时只用该比赛之前成熟的其他比赛；同场所有合同都排除。教师使用该场晚信息属于被授权的privileged input，使用该场标签拟合教师则不是。

### 16.2 最小可证伪损失

第一版固定T=1，在同合同五态支持集上：

$$
\mathcal L
=(1-\alpha)\,CE(y,p_S)
+\alpha T^2 KL(p_T^{\rm OOF,T}\Vert p_S^T),
\qquad \alpha\in\{0,0.1,0.25\}.
$$

若尚无五态输出，可先在同一有效结算目标上用明确的proper loss，但仍要说明退款暴露；不能把任意teacher原始score当概率。

**必要对照：**

| 对照 | 目的 |
|---|---|
| 同学生架构alpha=0 | 隔离“换模型容量”与“蒸馏” |
| alpha=.1／.25 | 限定小搜索，检验教师增量 |
| 同合同教师OOF质量 | 教师本身是否比学生可教的基线更好 |
| 无晚特征教师 | 增益是否来自privileged信息 |
| 打乱teacher配对负对照 | 检测错误接口／选择导致的伪增益 |
| 推理删除所有live列 | 学生输出必须完全不变 |

缺teacher的训练样本可用alpha=0监督，不因未来是否有teacher覆盖而删除整个早盘评价行。校准、门槛、筛选都在同一完整early候选集合上对照。

### 16.3 三道停止条件

1. 同合同教师OOF质量不优：停止蒸馏，先查teacher。
2. 教师优，但学生相对alpha0无稳定改善：停止，说明晚信息难从early特征学习，不能靠继续扫alpha补救。
3. 概率改善但冻结经济策略无稳定收益／牌类受损：保留研究，不晋级资金策略。

教师优秀不保证学生成功；后来的阵容或市场信息可能无法从早盘输入中预测。该失败本身就是可操作的研究结论。

# 第六部分：分 Wave 执行、硬门禁与重算清单

## 17. 推荐执行顺序

各Wave按**依赖和证据**推进，不以“已经投入几天”决定晋级。生产模型包保持当前选择，所需结算／记录修复另走回归；[model/registry/deployments/active.json](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/registry/deployments/active.json) 未改不能保证共享运行代码行为不变。

| Wave | 改什么／为什么先做 | 固定项与产物 | 晋级条件 | 失败时停止在哪里 |
|---|---|---|---|---|
| W0：底座闭环 | 关闭H01—H06；统一牌数、availability、κ、合同、池路由、记账；清理P1护栏 | 六族与旧主要超参不变；新clean数据、合同账本、窗口表、run manifest | 主链时点扰动测试通过；合同／支持集零未解释失败；strict集合关键时间unknown=0；记录幂等 | 只保留研究proxy；不开展新收益搜索 |
| W1：V32-B0与校准确认 | 同源V30/B0 × raw/global/M06A，先验证标尺收益 | .76／1.8、原score-top1、三池定义固定；逐月参数和逐日差值 | 最新榜单能复算；配对合同全一致；无参考季参数拟合；候选满足第18节证据门禁 | 不继续扫lambda；保留raw基线 |
| W2：可执行风控小实验 | 在冻结模型上先做EV-top1、真实邻线覆盖、不可回改早仓的协同；再测一种分配政策 | 每次只换一个选择／资金机制；候选与报价同源 | 真实可执行合同覆盖可说明；总预算相同；选择改进与分仓改进分开；风险门禁通过 | 数据不足标blocked_data；无增益归档，不下探.68 |
| W3：语义与旧族HPO | 单独验证目标角色、period桶；T4_drop一次；随后开放有限正则／深度／衰减 | 每个变体独立ID，先单变量后冻结；每批trial预算事前限制 | 全候选OOF增益、牌类非劣；外层经济结果不受损；参数实际生效且缓存隔离 | 不把多个失败语义绑成更大bundle |
| W4：新族 | CatBoost → 计数残差头 → 有条件的小MLP/TabM | 六族基准保留；小alpha；分布头共享合同投影 | 组合增益而非单模型拟合增益；五态合法；内存／延迟满足部署资源 | alpha回0，保留可用基准，不删四族硬换 |
| W5：LUPI | 同合同时间OOF教师、alpha0学生对照 | 只有早盘输入推理；完整early覆盖；固定小alpha组 | 教师优、学生胜alpha0、冻结政策增益三关都过 | 任一环失败即停止该蒸馏配方 |
| W6：前瞻影子与晋级 | 只把已获资格的单个／少量冻结候选送到新窗口 | 时间戳封存参数、代码、池、资金政策；每日记录所有资格与报价 | 工程硬门禁、统计门禁、风险预算共同通过 | 证据不足继续影子，不把“没显著亏”当胜出 |

**不用等LUPI结束才能验证风控。** W2可在W1冻结模型上先走；后续模型研究是另一条受控支线。新模型若通过，再在同一已验证选择政策下比较，最后才考虑是否需要重新校准策略。避免模型、校准、盘口集合、阈值、仓位五项一起变。

### 17.1 每个实验必须生成的最小文件

```text
manifest.json
  archive/code/data/recipe/feature/kappa/time-policy hashes
  requested_windows, covered_windows, explicit empty_windows
  training_members_hash, max_train_label_ready_at
  generation_run_id, evaluation_run_id, reference_policy

contracts.parquet
  canonical contract + quote + readiness + source provenance

predictions.parquet
  model outputs + raw families + frozen scales + calibration version

decisions.parquet
  full candidates + selected/suppressed/excluded reasons
  count cap + stake cap + planned/executed distinctions

daily_delta.parquet
  aligned sales-day cash difference and cumulative paths

audit.json
  passed / failed / unknown / not_applicable with offending IDs

trial_ledger.csv
  every attempted recipe, including failed and pruned trials
```

这些是**建议的新产物名**，不是本包已存在文件。window表必须区分“计划三季36个日历月”“实际有比赛的窗口”“参考季窗口”。当前报告的36是包含Dev＋Ref的总请求窗口计数，缺少其生成manifest，不能猜成Dev35＋Ref1，也不能认证Dev完整36窗。

## 18. 防过拟合验收：低方差指标与资金指标一起裁决

目前Dev和2026–27参考季已经被多轮查看。新的嵌套回放可以约束研究程序，但不会把已经用于形成假设的数据重新变成盲测。最终确认窗口必须从代码、参数与资金政策封存之后开始。

### 18.1 一级：硬正确性门禁，任一失败不进入择优

- 同模型相同合同的batch/replay结果一致。
- strict评估集合的quote／feature max available均≤decision；训练成员label ready≤fit_origin。
- 参考季训练成员为0；相应模型、κ、标尺、校准、HPO的来源均可追踪。
- 同合同跨模型的line、target、period、price、unit、来源及结算版本一致。
- 五态支持集失败为0，unknown／不适用与失败分开。
- 三池集合在所有入口完全相同；未知名称不能兜底。
- 早仓filled量不可回改；重跑不会重复生成同一实际头寸。
- 生成manifest与OOF校验和绑定，不给旧产物贴新来源。

合法历史缺时间的proxy研究可以保留，但应单独报告样本量与结果，不能靠删unknown后再声称全库严格无泄漏。

### 18.2 二级：全候选的配对预测指标

每场比赛m，固定合同权重后构造

$$
d_m^{\rm loss}
=\sum_{j\in m} w_{mj}
\left(\ell_{B,mj}-\ell_{N,mj}\right).
$$

正值代表候选更好。至少报告：

1. 全候选与三品类OOF effective-exposure log loss；有五态时增加multiclass log loss/Brier。
2. 牌类非劣检验与角／球增量，按比赛聚类。
3. 入选区间的校准偏差、A暴露、真实与派生价来源切片。
4. 各季符号、最大改善季占比、leave-one-season-out稳定性。
5. 原始分数、冻结标尺和后处理变动的拆解。

当前入选进球只有27／33笔，评价信息增量应主要使用完整预测合同及独立比赛，而不是只在这几十笔上拟合一个“进球模型”。

新架构的信息门禁建议事前设为：**主要proper-loss差值的选择修正后置信下界>0；牌类非劣界满足预定容忍度。** 最保守可取牌类容忍度δ=0；若业务允许非零容忍度，必须在新验证窗开始前固定，不能看到结果不通过再放宽。

### 18.3 三级：同销售日、同预算的真实现金差值

每个共同合同的现金单位收益固定：

$$
r_i=h_iU_i^+-U_i^-.
$$

策略N与基准B在销售日d的差为

$$
D_d
=\sum_{i\in d}
\left(s_{N,i}I_{N,i}-s_{B,i}I_{B,i}\right)r_i.
$$

必须有

$$
\sum_dD_d=PnL_N-PnL_B.
$$

这里s来自各自**当时**的可执行仓位，不是全期Top-K事后选中或临盘回缩后的早仓。若两策略实际预算不同，分别报告原始利润、每uROI和共同资金上限的重新执行结果；不能只挑最漂亮的一个。

至少输出：

| 指标 | 用途 |
|---|---|
| ΔPnL及其配对区间 | 是否增加真实现金收益 |
| ΔROI及总下注额 | 区分质量与交易量 |
| 选择变化场数／独选差值 | 收益是否仅来自少数换单 |
| 销售日DD、连续亏损日、逐单连黑 | 资金路径 |
| 下行尾部、最差月、最差季 | 集中风险 |
| 同场／同日最大敞口 | 预算是否偷偷扩大 |
| 新增角球／进球净贡献、牌类损失 | 是否用原有强项补贴新方向 |

M06的微小利润差、几笔换单应以配对差值看，不能用两条单独ROI各自的置信区间代替。

### 18.4 重采样与多重选择

现脚本已改成真实日历7日块和赛季分层，不重复报告旧“7个有单日”问题。下一版可沿用**7日为预注册主块长**，14／28日作敏感性，不能择其中最有利结果。

完整候选时间轴补齐无单日；所有候选使用同一组重采样索引。这样才能共同估计多个模型／池／门槛的最大统计量，而不是把不同随机种子的边际CI当作联合控制。

主比较数量事前固定。可选一种方案：

- 少量明确主假设使用Holm调整；
- 或在共同、适当中心化的块重采样下构造max-stat同时区间。

校准／HPO若是选择程序的一部分，外层评估应包含该程序；不能把选择完成后的模型当作从未搜索过。单一bootstrap的prob_positive只是重采样差值大于零的频率，不是真实Alpha为正的后验概率。

### 18.5 抗幸运性诊断，不能替代主指标

同时报告去掉最大1／3／5个盈利销售日、最差季、盘口来源切片与合理价差情景。它们用于识别收益集中，**不是删掉不喜欢的数据重新定义策略**。ww亚洲盘单注损益通常有界，这里的主要问题是选择、小样本与时间相关；不应机械套用传统足彩头奖分布模型。

如果做蒙特卡洛：

1. 以完整比赛结果／候选收益向量为单位，保留同场相关；
2. 模型在过去样本拟合，模拟评价使用冻结策略；
3. 区分条件于拟合分布的模型内不确定性，与概率模型本身误差；
4. 不把模拟一百万次当作增加了一百万场真实证据。

### 18.6 风险与晋级的具体政策

建议预先采用以下工程准入，而不声称这些常数由历史优化得到：

- 全部硬正确性门禁通过。
- 主要经济比较的选择修正后95%区间下界>0；不足则保持研究候选。
- 同资金政策下，外层DD不超过基准的1.10倍，且下行分布无明显恶化；若目标明确是降低回撤，则以不高于基准作为对应主约束。
- 牌类满足预注册非劣界；新增角／球不能靠事后减少牌类统计范围伪装增长。
- 不通过扩大单场／单日额度取得表面利润增长。
- 前瞻期参数和代码冻结，出现关键合同／时点错误即降级为观察并记录原因。

12周、200场独立比赛可以作为影子工程观察的一个起始规模，**不是自动证明Alpha的充分样本量**。需要的独立量与可检测差δ和配对差方差有关，近似为

$$
N\approx
\frac{(z_{1-\alpha}+z_{1-\beta})^2\,\sigma_\Delta^2}{\delta^2},
$$

再考虑时间聚类与多重选择。应先用训练历史估计方差、声明最小有意义改进；微小ROI增益可能需要远多于一个赛季，结果不确定时不强行拍成“成功”。

## 19. 哪些修复需要重算到哪一层

| 修复类别 | 最小重算范围 | 可以先不做什么 |
|---|---|---|
| 时间／κ／历史牌数／SOS定义／真实T−45 | 数据状态、依赖特征、相关模型OOF、校准和评价 | 不必重开所有已淘汰配方 |
| 参考季冻结资格 | 受影响参考月模型与校准 | 不因此全盘否定Dev |
| 池路由／跨模型合同审计／支持集审计 | 先检查原OOF合同；合格后重评估 | 若原预测与合同完全合法，不必仅因报表脚本改动重训 |
| 价格来源字段 | 补全provenance并核实父报价；若实际价／时点也变则向上重建 | 不能只改bookmaker字符串便称真实报价 |
| quote记录／推荐订单幂等 | 记录层回放和监控口径 | 无须重训数学模型 |
| COEXIST早仓回改 | 重做协同现金账本与风险路径 | 独立early/live普通PK不由此自动全部作废 |
| LUPI合同／OOF／对照 | 新实验ID，从数据配对重建 | 旧探针不能只改报告文字晋级 |
| family_std诊断／CSV／死赋值 | 对应诊断与文件 | 不宣称必然提高ROI |

修复优先按依赖图重建，只失效真正受影响的产物。每次失效列表写入manifest，避免“全部从头重跑”与“全部沿用旧缓存”两个极端。

## 20. 应补入下一个审阅包的证据

这不是要求用户现在手工回答问题，而是下一版流水线应自动输出的最小证据：

1. 最新B0＋M06A双轨18／20／10的实际生成脚本、参数轨迹、OOF、选单与逐日账本、hash。
2. requested／covered／empty windows和每窗训练成员来源。
3. 实际4条quarter审计失败合同及其原始统计。
4. 严格T−45报价／首发覆盖；closing proxy分层结果。
5. 每个κ／checkpoint的拟合范围、成员hash与恢复检查。
6. 明确直红／第二黄／缺球员事件频率及向后特征影响统计。
7. 相同quote多run冲突、相同业务仓位多decision统计。
8. 同合同跨模型水位／标签差异明细，包含零差确认。
9. 新旧政策预算、原始score-top1、EV-top1、分仓三者的配对账本。
10. 真实可得邻线覆盖，不能只给理论生成盘口数。

# 附录A：独立足彩与未上线原型的复核

以下属于旧34项中的Z/P部分，**不用于解释ww的18／20池、T3或M06收益**。

## A.1 ZN01｜P0：头奖空开时，用较早期可见滚存覆盖本期真实可分池

[model/experiments/zc_v2_accounting.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/zc_v2_accounting.py) 行49的build_known_rollover_map允许使用截售前最近可见的更早一期，并记录lag_issues，这个事前选择原则正确。

但 [model/experiments/run_zc_v2_pool_ab.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/run_zc_v2_pool_ab.py) 行374把known_pool传到结算，[model/experiments/zc_v2_accounting.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/zc_v2_accounting.py) 行271、275在本期空开时使用：

```python
max(actual_current_closing_pool,
    allocation_this_issue + prev_known_pool)
```

**合法合成例已复现：** 截售前最近可见滚存1000万元；中间一期后来已派完滚存；本期销量100万元、头奖空开、实际本期结余448,000元。我方新增一注命中。

固定历史可分池应是448,000元；函数拿到10,448,000，再封顶为 **5,000,000元，并标exact**。若模拟我方2元额外销售对奖池贡献，差额也只会是小于1元的该奖级分配，解释不了数百万元误差。

**修复：** known_pre_sale_carry只用于事前选期，actual_opening／actual_distributable_pool用于事后结算，两者类型与参数名分开。缺真实池只给unknown／上下界，不用stale carry的max冒充精确。全历史重点扫描lag_issues>1且当期空开的子集。

若要模拟我方参与导致后续滚存改变，必须另建完整动态反事实奖池路径，不能与固定历史奖池半混用。当前不能用本例给真实历史ROI扣除一个猜测金额。

## A.2 ZN02｜P1：任9中间期结余缺失，后一期错误沿用更早结余

[model/experiments/zc_v2_accounting.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/experiments/zc_v2_accounting.py) 行196用prev_rj9_pool当期初；行221只有新closing非空才更新，缺失时未清空。

**已复现：** 第1期allocation64、closing64；第2期支付128但closing缺失；第3期allocation64、支付64、closing0。代码把第1期64当成第3期期初，给第3期−50%误差且标known；汇总median−25%、known=2。第三期本应因紧邻closing未知而unknown。

**修复：** 每期都更新状态，missing显式置None；只有当前显式opening或紧邻已核closing可推known。跳期也要验证邻接，不能无声跨期继承。旧连续两期完整数据反例确已通过。

## A.3 原型边界

- Z03主库路径与schema写保护的旧反例通过；本轮只用临时库测试。
- P01的rho符号与合法边界已修；在λH=λA=1的测试中，rho=−.05使00／11的局部修正系数均为1.05。
- P02进球H−A轴已修；角／牌让分目前明确未实现，应继续拒绝而不是返回伪分布。
- [model/core/prob_distribution.py](sandbox:/workspace/scratch/2809f157ca3f/v32_review_pack_20261205/model/core/prob_distribution.py) 行187按候选自身market_line调整分布。要用于V3.2邻线定价，需改为同场冻结一次基础分布、不同合同仅投影；这是原型准入要求，不是当前生产ROI被污染的证据。
- P03无availability默认拒绝、pending延迟释放已通过；原型未经过性能验证，不能因单元测试通过直接并入生产。

# 附录B：本轮复现与文件证据

## B.1 可复现脚本与结构化结果

下列文件在审阅包之外创建，保留了本轮隔离反例；正文已给出所有重要输入、实际结果与预期结果，不需要依赖这些脚本才能理解结论。

| 脚本 | 结果 | 覆盖 |
|---|---|---|
| [v32_feature_repro.py](sandbox:/workspace/scratch/2809f157ca3f/v32_feature_repro.py) | [v32_feature_repro_results.json](sandbox:/workspace/scratch/2809f157ca3f/v32_feature_repro_results.json) | SOS旧反例／窗口／半场比例、延迟availability、事件计数、κ helper、缓存签名、deep |
| [v32_execution_repros.py](sandbox:/workspace/scratch/2809f157ca3f/v32_execution_repros.py) | [results.json](sandbox:/workspace/scratch/2809f157ca3f/v32_execution_repro_results/results.json) | record冲突、直红、核价状态、执行资格、NULL配对、订单统计、Z/P |
| [v32_statistics_repro.py](sandbox:/workspace/scratch/2809f157ca3f/v32_statistics_repro.py) | [v32_statistics_repro_results.json](sandbox:/workspace/scratch/2809f157ca3f/v32_statistics_repro_results.json) | 参考季训练、池路由、同键异合同、支持集、COEXIST、150分钟、CSV |
| [v32_root_repros.py](sandbox:/workspace/scratch/2809f157ca3f/v32_root_repros.py) | [v32_root_repro_results.json](sandbox:/workspace/scratch/2809f157ca3f/v32_root_repro_results.json) | LUPI跨线／参考训练／全期K、标尺批次依赖、多组件family_std |
| [v32_availability_floor_repro.py](sandbox:/workspace/scratch/2809f157ca3f/v32_availability_floor_repro.py) | [v32_availability_floor_repro_results.json](sandbox:/workspace/scratch/2809f157ca3f/v32_availability_floor_repro_results.json) | helper显式早可得时间仍绕过150分钟下限 |

运行方式为 `python -B <脚本绝对路径>`，使用本环境已有的numpy/pandas/scipy等基础依赖。脚本针对当前包路径，不是可直接替代项目测试套件的发行工具。

**实际验证性质：** 原函数／AST函数体的定向反例，全部在隔离输入上执行；不是完整生产导入、完整数据库扫描或230项pytest复验。重训练与真实OOF效果仍需在用户项目环境按本报告门禁完成。

## B.2 源包固定身份

```text
archive:
  v32_clean_house_expert_pack_20261205.7z
archive_sha256:
  c929545a8833e2ae633ea531a176ef75d4d3aebf64f24b0d52a5ea00a57335d4

PROMPT_FOR_EXPERT_AI.md_sha256:
  5b3c625984e317ab88d74ce9d110378d0a658385857850ca1db5578549c91f8f

PROJECT_MANIFEST_AND_SCHEMA.md_sha256:
  c5085fc892c23cd8e647afede1904efc57fabf66908d51e4043ae13943a29989
```

[逐文件清单及校验和](sandbox:/workspace/scratch/2809f157ca3f/v32_archive_inventory_20261205.json)与[Python语法检查清单](sandbox:/workspace/scratch/2809f157ca3f/v32_source_syntax_inventory.json)可用于锁定本报告对应版本。源码后续修改后，本报告行号需按diff迁移，不能继续套用旧行号签署验收。

# 附录C：方法的原始资料

以下资料支持方法背景；本项目的窗口、超参预算、风险限制与晋级规则是本报告提出的工程方案，不能把文献性能当作ww盈利证据。

- **[R1]** Prokhorenkova等，CatBoost，NeurIPS 2018，原始论文；支持ordered boosting／类别统计的设计背景。[论文页面](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
- **[R2]** CatBoost官方训练参数，has_time／one_hot_max_size等；has_time不替代比赛分组与时间OOF。[官方文档](https://catboost.ai/docs/en/references/training-parameters/common)
- **[R3]** TabM，ICLR 2025，参数共享MLP集成；用作异质模型候选背景。[论文页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)
- **[R4]** Optuna官方TPESampler文档；支持可记录的序贯搜索工具选择。[官方文档](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
- **[R5]** scikit-learn官方Nested versus non-nested cross-validation；支持把搜索过程纳入外层评价的必要性，本项目改为时间嵌套而非随机K折。[官方示例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- **[R6]** López-Paz、Bottou、Schölkopf、Vapnik，Unifying distillation and privileged information，ICLR 2016。[原始论文](https://arxiv.org/abs/1511.03643)

[R1]: https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html
[R2]: https://catboost.ai/docs/en/references/training-parameters/common
[R3]: https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html
[R4]: https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
[R5]: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
[R6]: https://arxiv.org/abs/1511.03643

---

## 最终拍板

**同意跳过V3.1，进入V3.2；第一里程碑是一个可复验、严格定义时点和合同的V32-B0。**

**18／20继续主攻，10辅助；早盘先18，临盘先把18立成风险基准，20以增量效用挑战。单队盘保留，但定价来源、首发目标角色与严格T−45必须先统一。**

**底座通过后，先确认M06A和可执行选择／风控，再做有限语义实验与系统HPO；新族小权重增加，LUPI最后以同合同时间OOF及alpha0对照验收。** 当前不直接释放48笔、不照搬扫描峰值、不把缺邻线数据的退盘实验判成方法无效，也不把“34项测试声明”当成主链闭环的替代品。
