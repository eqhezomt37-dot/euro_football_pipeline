"""把同次运行的审计表生成简明报告。"""

import numpy as np
import pandas as pd


def table(frame, fields):
    headers, columns, formats = zip(*fields)
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in frame.reindex(columns=columns).itertuples(index=False, name=None):
        cells = ['—' if pd.isna(value) else format(value, spec) for value, spec in zip(row, formats)]
        lines.append('| ' + ' | '.join(cell.replace('|', '\\|') for cell in cells) + ' |')
    return '\n'.join(lines)


TICKET_FIELDS = [
    ('注数', 'bets', ',.0f'), ('周均', 'bets_per_week', '.2f'), ('命中', 'hit_rate', '.1%'),
    ('均赔', 'average_odds', '.2f'), ('ROI', 'roi', '+.1%'), ('净利 u', 'profit', '+.2f'),
    ('日回撤 u', 'max_daily_drawdown', '.2f'), ('日连黑', 'longest_losing_streak', '.0f'),
]


def write_report(work, jc, oof, best, cache, coverage, prob, delta, zc, results):
    ablation = results['ticket_ablation'].copy()
    ablation['model'] = ablation.variant.replace({'B_lag': 'A_calibrated', 'C_crossbook': 'A_calibrated', 'C_joint': 'C_elo'})
    matched = ablation.variant.eq('A_calibrated_global_on_M1')
    ablation.loc[matched, 'model'] = 'A_calibrated'
    ablation['domain'] = np.where(matched, 'M1', '全体')
    ablation = ablation.merge(prob, on=['model', 'scope', 'domain'], how='left')
    structure = results['ticket_structure']
    breakdown = results['ticket_breakdown']
    tiers = results['tier_comparison']
    dev = prob[(prob.scope == 'Dev') & (prob.domain == '全体')].set_index('model')
    dev_delta = delta.loc[delta.scope.eq('Dev') & delta.control.eq('A_calibrated')].copy()
    ref_delta = delta.loc[delta.scope.eq('26/27') & delta.control.eq('A_calibrated'), ['domain', 'delta']]
    dev_delta = dev_delta.merge(ref_delta, on='domain', how='left', suffixes=('', '_ref'))
    m1 = delta.loc[delta.domain.eq('M1') & delta.challenger.eq('A_calibrated')]
    significant = dev_delta.loc[(dev_delta.upper < 0) & (dev_delta.delta_ref < 0), 'domain'].tolist()
    split_decision = (f'{"、".join(significant)} 同时满足 Dev 按周区间与参考季方向，值得保留分域校准作为专项复验。' if significant
                      else '分域温度校准没有在 Dev 按周区间和参考季同时显示稳定改善，继续使用统一基座。')
    club = oof.club_elo_diff.notna().sum()
    national = oof.national_elo_diff.notna().sum()
    cross_book = sum(np.isfinite(np.stack(oof[f'{book}_7'])).all(axis=1).sum() for book in ('crown', 'pinnacle'))
    jc_cache = cache['product'].eq('jc').sum()
    zc_cache = cache['product'].eq('zc').sum()
    zc9 = zc.calibrated_pre_sale.ge(9).sum()
    zc14 = zc.calibrated_pre_sale.eq(14).sum()
    menu_oos = (~jc.domain.isin(('M1', 'M2', 'M3', 'M4'))).sum()
    cold = int(coverage.loc[coverage.season.eq('22/23'), 'covered'].sum())
    a_bet = ablation.loc[ablation.scope.eq('Dev')].set_index('variant')
    b_base, b_lag = a_bet.loc['A_calibrated'], a_bet.loc['B_lag']
    b_ref = ablation.loc[ablation.scope.eq('26/27')].set_index('variant')
    b_ref_delta = b_ref.loc['B_lag', 'roi'] - b_ref.loc['A_calibrated', 'roi']
    b_call = ('保留为冻结规则候选' if b_lag.roi > 0 and b_lag.roi > b_base.roi and b_ref_delta > 0
              else '只保留为影子标签')
    d_bet = structure.loc[structure.scope.eq('Dev')].set_index('variant')
    d_mix = d_bet.loc['D_mix']
    d_ref = structure.loc[structure.scope.eq('26/27')].set_index('variant').loc['D_mix']
    d_call = ('保留混搭作选单候选' if d_mix.roi > 0 and d_ref.roi > 0
              else '混搭只留审计，双平继续列在正式候选腿型内')

    decision_rows = tiers[tiers.scope.isin(['Dev', '26/27'])]
    status_rows = decision_rows.loc[decision_rows.scope.eq('Dev'), ['tier', 'cap', 'candidate_status']]
    tier_decisions = '；'.join(f'{tier} cap={cap} {status}' for tier, cap, status in status_rows.itertuples(index=False, name=None))
    prob_fields = [('场数', 'n', ',.0f'), ('LogLoss', 'logloss', '.6f'), ('Brier', 'brier', '.6f')]
    lines = [
        '# EXP-JC-v32-FULL-ECO 主任竞彩足球全生态评估', '',
        f'- 读取竞彩全量 {len(jc):,} 场，按 ADR-005 纳入 M1–M4，范围外 {menu_oos:,} 场。荷乙永久排除。22/23 有 {cold:,} 场双源可用的冷启动样本。',
        f'- Dev 完成 36 个销售月，26/27 固定三季训练规则外推。Dev 平均 7 档 LogLoss 选中 `{best}`，{dev.loc[best, "logloss"]:.6f}。',
        f'- 双档结果为 {tier_decisions}。',
        f'- 任 9 缓存有 {jc_cache:,} 场竞彩 OOF 和 {zc_cache:,} 个足彩赛位的截售前概率。{zc9:,}/{len(zc):,} 期至少 9 场、{zc14:,}/{len(zc):,} 期恰好 14 场具备新模型概率。',
        '', '## 真早盘与结算口径', '',
        '北京时间 12:00 切销售日，19:00 统一取当时已存在的历史报价，距开球至少 15 分钟。周一至周五 22:00、周六至周日 23:00 停售，19:00 出稿统一早于停售。比分用主任公布的 90 分钟赛果。每张正式票 1u，按主任 19:00 可买赔率模拟实付，双平沿用 v31 的两项等回报拆注。销售日净盈亏计算回撤及连续负收益推单日，空仓日跳过。周均按纳入生态有赛程的 ISO 周计算。',
        '', '分母覆盖率有两列。真盘率以成功桥接且满足距开球时间的已结算赛事为分母，全菜单率以该域已结算赛事为分母。外盘要求完整 1X2 三项，主任要求完整 HAD 或 HHAD；双平要求两玩法平赔均存在，且 `|H|=1`。', '',
        table(coverage, [('赛季', 'season', ''), ('生态', 'domain', ''), ('结算菜单', 'settled', ',.0f'),
                         ('已桥接', 'bridged', ',.0f'), ('提前开球', 'early', ',.0f'), ('时点合规', 'eligible', ',.0f'),
                         ('外盘', 'external', ',.0f'), ('主任', 'director', ',.0f'), ('双源', 'covered', ',.0f'),
                         ('真盘率', 'rate', '.1%'), ('全菜单率', 'menu_rate', '.1%'), ('终盘补位', 'closing_fallback_used', '.0f')]),
        '', '## 四把武器与固定规则对照', '',
        '- **B0** 复用 v31 `M2_ww` 的五大 OOF，按本轮报价和结算门禁重算选票。`A_calibrated_M1` 是本轮同结构只用 M1 拟合的扩池控制。',
        '- **A** 先以相同七档泊松胜平负反解比较全生态比例去水和 Power 去水，再逐月加温度与平局偏移两个参数。22/23 冷启动，标签在开球后留 150 分钟成熟缓冲。',
        '- **B** 外盘从首条有效历史到 19:00 的概率变化减主任同玩法变化。外盘升幅至少 2 个百分点，或外盘同向升盘至少 0.25 且 1X2 同向时才识别，动量差至少 2 个百分点。HHAD 只比同一让球线，双平只比两类平局的合计。',
        f'- **C** 皇冠/平博低于 Bet365 超过 3 个百分点才触发过滤。可核验的同时间戳报价共 {cross_book:,} 条。俱乐部 Elo 命中 {club:,} 场、国家队 Elo 命中 {national:,} 场，两源单独估系数，缺值时通过掩码跳过残差。',
        '- **D** 拆玩法、双平让球方向、滞后腿与稳锚混搭。单关按实际开售单关标记核算，单列审计。',
        '', 'B、跨庄过滤与 D 只改变选单，复用同一 7 档概率。全盘 Brier 为七类平方误差之和。各玩法过滤前的概率质量与过滤后的票账同时列出。', '',
        table(ablation, [('组别', 'variant', ''), ('范围', 'scope', ''), *prob_fields, *TICKET_FIELDS]),
        '', '## 分域概率与拆模判断', '', split_decision, '',
        '分域挑战只把温度校准分开拟合，使用相同市场输入和同一七档结构。区间为 Dev 销售周聚合的配对 LogLoss 差近似 95% 区间；负值支持挑战组。M1 共同场比分别比较 v31 实际 OOF、本轮 M1 专训和全域训练。', '',
        table(dev_delta, [('生态', 'domain', ''), ('Dev 场数', 'n', ',.0f'), ('分域 − 统一', 'delta', '+.6f'),
                          ('区间下界', 'lower', '+.6f'), ('区间上界', 'upper', '+.6f'), ('26/27 差', 'delta_ref', '+.6f')]), '',
        table(m1, [('范围', 'scope', ''), ('对照组', 'control', ''), ('共同场数', 'n', ',.0f'),
                   ('全域 − 对照', 'delta', '+.6f'), ('区间下界', 'lower', '+.6f'), ('区间上界', 'upper', '+.6f')]), '',
        table(prob[prob.domain.ne('全体') & prob.model.eq(best)], [('赛季', 'scope', ''), ('生态', 'domain', ''), *prob_fields]),
        '', '## 腿型、生态域与配对损益', '',
        '各配对结构使用同一冻结概率，7 档 LogLoss 和 Brier 与对应模型行相同。结构分别重选，基准票账的域和腿型是参与口径，同一注可能出现在多个参与组中。组合分桶互斥，可加总核对总利润。所有逐季明细见 [配对结构](outputs/ticket_structure.csv) 与 [正式票拆解](outputs/ticket_breakdown.csv)。', '',
        table(structure[structure.scope.isin(['Dev', '26/27'])], [('结构', 'variant', ''), ('范围', 'scope', ''), *TICKET_FIELDS]), '',
        table(breakdown[breakdown.scope.isin(['Dev', '26/27'])],
              [('维度', 'dimension', ''), ('类别', 'bucket', ''), ('范围', 'scope', ''), *TICKET_FIELDS]),
        '', '## 稳串与价值双档', '',
        '单腿 ≥1.25、总赔 ≥1.80，每场最多用 1 次或 2 次。648 档共同要求 Dev 周均至少 0.5 单。稳串目标命中 55%–60%、均赔 2.0–2.4，合格时按连黑和回撤排序；价值目标命中 45%–52%、均赔 2.5–3.2，合格时按 ROI 排序。26/27 使用同一组冻结条件和模型。', '',
        table(tiers, [('档位', 'tier', ''), ('cap', 'cap', '.0f'), ('状态', 'candidate_status', ''), ('范围', 'scope', ''),
                      ('腿型', 'profile', ''), ('P 最低', 'p_min', '.2f'), ('EV 最低', 'ev_min', '+.2f'),
                      ('总赔下限', 'ticket_odds_min', '.2f'), ('总赔上限', 'ticket_odds_max', '.2f'),
                      ('排序', 'ranking', ''), *TICKET_FIELDS]),
        '', '## 落地与任 9 换芯', '',
        f'- 概率缓存冻结使用 `{best}`。比例去水 LogLoss {dev.loc["A_pool_linear", "logloss"]:.6f}，Power {dev.loc["A_power", "logloss"]:.6f}，温度校准 {dev.loc["A_calibrated", "logloss"]:.6f}，加 Elo {dev.loc["C_elo", "logloss"]:.6f}。',
        f'- 滞后过滤的 Dev 单量由 {b_base.bets:,} 降为 {b_lag.bets:,}，命中变化 {(b_lag.hit_rate - b_base.hit_rate) * 100:+.1f} 个百分点，ROI 变化 {(b_lag.roi - b_base.roi) * 100:+.1f} 个百分点；26/27 ROI 差 {b_ref_delta * 100:+.1f} 个百分点。{b_call}。',
        f'- 高稳锚腿配滞后腿 Dev {d_mix.bets:,} 注、26/27 {d_ref.bets:,} 注。{d_call}。皇冠与平博过滤需有合规历史报价才能复验。',
        '- [概率缓存](full_eco_1x2_oof.parquet) 的 `product=zc` 以 `source_key=期号:场次` 对接原票池，按实际停售时间与开球前 15 分钟共同倒推最新可用的北京时间 19:00。`p_home/p_draw/p_away` 对应传足 `3/1/0`，`product=jc` 以 `match_id` 或 `fixture_id` 关联。22/23 是冷启动，未导出训练内概率。',
        f'- 新模型截售前达到任选 9 覆盖门槛的实测为 {zc9:,} 期。ADR 的 702 期使用赛程覆盖口径；下一步换芯时其余赛位继续按 EXP-ZC-v2 的截售前市场锚兜底，按期重算覆盖。此次产出已带 [逐期覆盖审计](outputs/zc_coverage.csv)。',
        '', '逐月训练边界见 [窗口审计](outputs/windows.csv)，全部 [七档概率指标](outputs/probability.csv)、[双档扫描](outputs/tier_grid.csv) 和 [入选票账](outputs/tier_ledger.csv) 随报告保存。', '',
    ]
    (work / 'JC_v32_full_eco_report.md').write_text('\n'.join(lines), encoding='utf-8')
