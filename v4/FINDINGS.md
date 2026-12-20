# V4 研究发现与淘汰清单

本文件只记录 V4 新协议下**已证实结论**与**已淘汰坑位**（每条 1 句话 + 实证链接），供跨会话快速防忘；设计契约见 [DECISIONS.md](DECISIONS.md)，详细实证见 [evidence/](evidence/README.md)，实验总账见 [research/ledger.csv](../research/ledger.csv)。V3.4 现役 `docs/` 保持只读不动，待 M4 上线再归档替换。

## 已证实结论

- **M3.01 五线 B1 基线与非劣效门槛锁定**：41 Dev 窗（`22/23–25/26`）按 `(league, market)` 真实 `legal_quote` 动态准入、`26/27` 严格只读压测，五线非劣效与覆盖门槛已锁入 [m3_preregistration.yaml](configs/m3_preregistration.yaml)（见 [M3.01 实证](evidence/20261220_m301_b1_five_lines.md)）。
- **M3.02 五大主线全市场共享 `A4_STD_LGBM_XGB` 晋级**：折内标准化 Logistic + LightGBM + XGBoost 唯一在 Early（Top-25% `68.92%` / `+4.88pp`）与 Live（`65.10%` / `+3.10pp`，回撤 `13.0u` 持平 B1）双轨双 seed（`37`/`101`）全过门禁，全面压倒五族且快 `2×`（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **M3.02 早盘轻量对照 `A2_LGBM_ONLY` 保留**：Early 排序与收益双第一（`69.92%`，提速 `6×`），仅在 `big5_early` 保留作轻量对照（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **M3.02 三副线初筛晋级（待 M3.10 真票规复核）**：`ww_win_dd` 与 `zc_leadgen(RJ9)` 初筛晋级 `A4_BLEND_LIN_LGBM`，`jc_big5_2x1` 晋级强正则 `A1_LOGIT_C01`（`+226.2 元`翻正）；因初筛使用简化占位策略（ZC 固定 200/1,000 元假想奖金、JC 仅 44 票），须在 **M3.10** 切回真实票规与实付奖金后正式裁决（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **M3.03 五大主线特征家族消融 `PASS`（已正式锁定 `SLIM_NO_SCHED_COACH_HIST_REF`）**：用户已正式拍板锁定删除 4 组噪声特征族（`F_SCHED_FIFA` + `F_COACH` + `F_HIST_LINE` + `F_REF_CARD`）的 `SLIM_NO_SCHED_COACH_HIST_REF`（早盘 `17` 维、临场 `30` 维）作为 V4 正式特征配方；`B1` 全量特征（`43`/`54` 维）保留作 M3.11 轻量对照基准。41 窗双 seed 决赛中该配方在双轨全面压倒 B1——Early Top-25% `70.09%`（`+1.18pp`，回撤 `14.25→10.50u`，提速 `2×`）、Live Top-25% `66.58%`（`+1.49pp`，回撤 `13.00→10.25u`，提速 `1.5×`），两 seed 均值 CI 下界分别为 `-0.41pp`/`-0.46pp`；分市场切片证实删 `F_REF_CARD` 后 `goal/corner/card` 三市场 Top-25% 与收益全涨，仅 Early `card` 概率校准微退（`IC -0.0045`），`F_ODDS_XM` 与 `F_FUND_EV11` 为绝对核心必留（见 [M3.03 实证](evidence/20261220_m303_feature_ablation.md)）。
- **M3.05 纯血五大历史权重周期与全生态扩池独立基线完成（待拍板锁历史周期）**：对齐 `y_unb` 不败率口径后，① **扩池分档清晰**：五小/次级（Early `61.31%` / Live `62.47%`）、国内杯赛（Live `61.25%`）与欧战（Early DD 仅 `6.0u`）信号扎实立住；葡超/荷甲（Live `-28.0u / DD 45.0u`）与国家队偏弱淘汰；混训 `big5+non_big5` 对五大无正增益（收益 `-2.5u/-16.0u`），坐实五大独立训练；② **历史窗口**：Early `H_36M_NONE_1M` 全项第一（`61.19% / DD 14.0u`），Live `H_24M_NONE_1M` 双 seed 稳定领跑（`63.00% / +1.67pp / +251.5u`，仅 DD `17.5u` 略超 `1.15×`）、`H_36M_NONE_1M` 最稳（LL/IC/DD 全优）；`19/20–20/21` 疫情老季硬入训与激进衰减 `HL180`（回撤暴涨至 `23–31u`）正式淘汰（见 [M3.05 与扩池实证](evidence/20261220_m305_expanded_and_history.md)）。

## 已淘汰坑位

- **五大主线 `A5_STD_5FAMILY`（含 CatBoost）正式淘汰**：Early 与 Live 指标均弱于 `A4_STD_LGBM_XGB`，Early seed 37 回撤达 `1.39×` 触发门禁且耗时翻倍（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **五大主线全部市场拆分方案（球/角/牌独立、球角+牌、球牌+角）正式淘汰**：12 代表窗在 Early/Live 均显著弱于全市场共享（Live 掉 `-4.66 ~ -5.52pp`、回撤超 `2×`），确认跨品类共享为强正则化器（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **临场单树 `A2_LGBM_ONLY` 与单线性 `A1_STD_LOGIT` 淘汰**：`A2_LGBM_ONLY` 在 Live 回撤翻倍（`25.5u` / `2.04×`）超门禁；单线性在双轨均欠拟合（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。
- **副线单树模型（`A2_LGBM_3CLS` / `A3_XGB_3CLS`）淘汰**：在 WW、JC、ZC 三条副线上命中率、收益或覆盖均大幅落后线性/线树融合（见 [M3.02 实证](evidence/20261220_m302_arch_screen_and_finalist.md)）。

## 待补测与后续对齐备忘

- **单族 XGB 轻量补测（已完成 12 窗）**：Early 单族 XGB 强（`70.51%`），Live 严重失稳（`+26.5u` / DD `18.5u`），坐实 `A4_STD_LGBM_XGB` 融合在 Live 不可替代。
- **M3.11 早盘双树无线性轻量对照备忘**：M3.03 特征定死后，在 **M3.11** 给 `big5_early` 单独加一组轻量对比：`A4_STD_LGBM_XGB` vs **`LGBM+XGB`（双树无线性）** vs **`A2_LGBM_ONLY` / `CTRL_XGB_ONLY`**，验证早盘能否在保留纯树爆发力的同时压住回撤。
- **五大与全生态扩池两步走顺序**：① 先用现成五大冻结表把 M3.03 特征消融跑干净；② M3.03 后、进 M3.05（历史权重周期）前，基于 SQLite（42,539 场）按消融后的干净配方一次性构建全生态统一特征表（补齐 Big5 19/20–21/22 老季 + 五小/次级、葡超、荷甲、欧战、杯赛、国家队），按 `(domain, league, market)` 动态准入跑扩池独立基线，并支撑 M3.05 真测 48/60 月历史长度及「扩池是否帮五大」受控对照。
- **收益口径锁定**：维持 `pure_units` 平注剥离水位看纯预测，实水 ROI 单独算账不混。
