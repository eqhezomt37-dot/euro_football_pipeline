# V3.1 Wave 1 只读诊断汇总

所有数据来自只读 OOF 与早盘底表；本次未连接 SQLite。
逐单连黑按 kickoff_utc、match_id 排序；全走 abs(unit)<1e-9 不打断连黑，也不计入连黑长度。

penalty_even_mean = -(s_+ + s_-)/2，表示后处理半全场冲突偶部惩罚，不是六族 family_std。

## 核心表

选单主表使用 all_20；分池汇总与日历区块区间另见 00 / 04c 表。

- `01_strategy_overlap.csv`
- `02_score_calibration.csv`
- `02b_t6_reconciliation.csv`
- `03_entry_funnel.csv`
- `03b_cap_displacement.csv`
- `04_paired_daily.csv`
- `04b_paired_bootstrap.csv`
- `04c_pool_bootstrap.csv`
- `00_pool_split_summary.csv`
- `05_reliability_slices.csv`
- `07_quote_contract_audit.csv`
- `08_time_and_symmetry_audit.csv`

## 六个关键结论

1. 重叠表利润恒等式最大残差：`1.42e-14`。
2. 校准表共输出 `240` 行；解释分数桶时同时看有效胜率、退款占比和公平港水。
3. 选单漏斗共输出 `72` 行；按品类查看每一层流失与实盘收益。
4. 配对区块 bootstrap 共 `4` 个比较；区间跨零时视为暂不能裁决。
5. 早临报价审计共 `4` 行；重点查看 19:00 后 45 分钟内开球占比及同合同匹配率。
6. 对称／时间审计共 `3` 个模型；五态支持集状态为 passed/failed/unknown，时间与合同完整性逐项报告。

本包是描述性诊断，不据此自动调阈值或宣布模型晋级。
