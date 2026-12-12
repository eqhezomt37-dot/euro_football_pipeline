"""EXP-JC-v32-FULL-ECO 唯一入口。python -B -u run_experiment.py [--smoke]"""

import os
import sys
from pathlib import Path

# 数值库导入前限制线程。当前向量化流程只用一个进程。
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import numpy as np
import pandas as pd
import psutil

from margin_model import DEV, DOMAINS, MODELS, REF, had_probs, models_oof, quotes, self_test

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
SCOPES = ('Dev', *DEV, REF)
sys.path.insert(0, str(ROOT))


def prepare(jc, zc):
    eligible = (jc.main_fixture_id.notna() & jc.domain.isin(DOMAINS) & ~jc.early_excluded.fillna(True)
                & ~jc.sale_weekday_mismatch & ~jc.bridge_duplicate & ~jc.official_score_conflict)
    offered = jc.is_cancel.fillna(0).eq(0) & jc[['home_goals', 'away_goals']].notna().all(axis=1)
    ext_ok = (quotes(jc, 'ww') > 1).all(axis=1)
    director_ok = (quotes(jc, 'cutoff_had') > 1).all(axis=1) | (quotes(jc, 'cutoff_hhad') > 1).all(axis=1)
    early = jc.early_excluded.fillna(False)
    captured = eligible & ext_ok & director_ok
    audit = jc.assign(settled=offered, bridged=offered & jc.main_fixture_id.notna(),
                      early=offered & jc.main_fixture_id.notna() & early, eligible=offered & eligible,
                      mismatched_day=offered & jc.sale_weekday_mismatch, duplicate=offered & jc.bridge_duplicate,
                      score_conflict=offered & jc.official_score_conflict,
                      external=offered & eligible & ext_ok, director=offered & eligible & director_ok,
                      covered=offered & captured, closing_fallback_used=0)
    cols = ['settled', 'bridged', 'early', 'mismatched_day', 'duplicate', 'score_conflict', 'eligible', 'external',
            'director', 'covered', 'closing_fallback_used']
    audit = audit.groupby(['season', 'domain'])[cols].sum().reindex(
        pd.MultiIndex.from_product([('22/23', *DEV, REF), DOMAINS], names=['season', 'domain']), fill_value=0)
    audit['rate'] = audit.covered / audit.eligible.replace(0, np.nan)
    audit['menu_rate'] = audit.covered / audit.settled.replace(0, np.nan)
    train = jc.loc[offered & captured].copy()
    # 同一真实赛程只能进入一次训练与选票。后续 ZC 同场多期允许按期独立取价。
    assert train.main_fixture_id.is_unique and train.match_id.is_unique
    assert (train[['home_goals', 'away_goals']].to_numpy(dtype=float) >= 0).all()
    zc_ok = (zc.main_fixture_id.notna() & zc.cutoff_utc.notna() & zc.domain.isin(DOMAINS)
             & (quotes(zc, 'ww') > 1).all(axis=1))
    zc_fixtures = zc.loc[zc_ok].copy()
    for frame in (train, zc_fixtures):
        frame['main_fixture_id'] = frame.main_fixture_id.astype(np.int64)
        cutoff = pd.to_datetime(frame.cutoff_utc, format='mixed', utc=True)
        for column in (c for c in frame if c.endswith('_ts')):
            stamp = pd.to_datetime(frame[column], format='mixed', utc=True)
            assert (stamp.isna() | stamp.le(cutoff)).all(), column
        assert (frame.domain.eq('M4') | frame.national_elo_diff.isna()).all()
        assert (frame.domain.ne('M4') | frame.club_elo_diff.isna()).all()
    train['match_id'] = train.match_id.astype(np.int64)
    # 合并后仍保留整数键。ZC 的身份由期号与位次标识。
    zc_fixtures['match_id'] = np.int64(-1)
    sales = pd.to_datetime(zc_fixtures.sale_end_time, format='mixed', utc=True)
    actual = pd.to_datetime(zc_fixtures.cutoff_utc, format='mixed', utc=True)
    # 本地未带时区时间按 BJT 解释，时区已标注则使用原值。
    tz_present = zc_fixtures.sale_end_time.astype(str).str.contains(r'(?:Z|[+-]\d\d:?\d\d)$', regex=True)
    sales -= pd.to_timedelta(np.where(tz_present, 0, 8), unit='h')
    assert actual.le(sales).all()
    return train, zc_fixtures, audit.reset_index()


def probability_metrics(oof):
    rows, deltas = [], []
    eval_margin = (oof.home_goals - oof.away_goals).clip(-3, 3).to_numpy(dtype=int) + 3
    all_losses = {}
    for model in MODELS:
        packed = oof[model]
        matrix = np.stack(packed)
        prob = matrix[np.arange(len(matrix)), eval_margin]
        losses = -np.log(prob)
        brier = (matrix**2).sum(axis=1) - 2 * prob + 1
        all_losses[model] = losses
        for scope in SCOPES:
            time_mask = (oof.season.isin(DEV) if scope == 'Dev' else oof.season.eq(scope)).to_numpy()
            for domain in ('全体', *DOMAINS):
                mask = time_mask & (True if domain == '全体' else oof.domain.eq(domain).to_numpy()) & np.isfinite(losses)
                rows.append(dict(model=model, scope=scope, domain=domain, n=mask.sum(),
                                 logloss=losses[mask].mean() if mask.any() else np.nan,
                                 brier=brier[mask].mean() if mask.any() else np.nan))
    for scope in SCOPES:
        season = oof.season.isin(DEV) if scope == 'Dev' else oof.season.eq(scope)
        for domain in DOMAINS:
            for control, challenger in [('A_calibrated', 'C_domain'), ('B0_big5', 'A_calibrated'),
                                       ('A_calibrated_M1', 'A_calibrated')]:
                diff = all_losses[challenger] - all_losses[control]
                mask = season & oof.domain.eq(domain) & np.isfinite(diff)
                if not mask.any():
                    continue
                by_week = pd.DataFrame({'value': diff[mask], 'week': pd.to_datetime(oof.loc[mask, 'decision_date']).dt.to_period('W-SUN')})
                by_week = by_week.groupby('week').value.agg(['sum', 'count'])
                average = diff[mask].mean()
                block_error = np.sqrt(np.sum((by_week['sum'] - average * by_week['count'])**2)) / mask.sum()
                deltas.append(dict(scope=scope, domain=domain, control=control, challenger=challenger, n=mask.sum(),
                                   delta=average, lower=average - 1.96 * block_error, upper=average + 1.96 * block_error))
    return pd.DataFrame(rows), pd.DataFrame(deltas)


def export_cache(oof, best, zc_all):
    frame = oof.copy()
    probabilities = np.stack(frame[best])
    frame[['p_home', 'p_draw', 'p_away']] = had_probs(probabilities)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1.)
    frame['probabilities_7'] = list(probabilities)
    frame['probabilities'] = list(frame[['p_home', 'p_draw', 'p_away']].to_numpy())
    frame['model'] = best
    frame['closing_fallback_used'] = np.int8(0)
    frame['fixture_id'] = frame.main_fixture_id.astype(np.int64)
    frame['cutoff_bjt'] = pd.to_datetime(frame.cutoff_utc, format='mixed', utc=True).dt.tz_convert('Asia/Shanghai')
    frame['source_key'] = frame.match_id.astype(str)
    zc_mask = frame['product'].eq('zc')
    frame.loc[zc_mask, 'source_key'] = (frame.loc[zc_mask, 'draw_num'].astype(str) + ':'
                                      + frame.loc[zc_mask, 'match_num'].astype('int64').astype(str))
    assert not frame.duplicated(['product', 'source_key']).any()
    assert (frame.train_available_before_utc <= pd.to_datetime(frame.cutoff_utc, format='mixed', utc=True)).all()
    cols = ['product', 'source_key', 'main_fixture_id', 'fixture_id', 'match_id', 'draw_num', 'match_num', 'season',
            'domain', 'decision_date', 'cutoff_utc', 'cutoff_bjt', 'sale_end_time', 'sale_end_utc', 'kickoff_utc', 'window',
            'ww_quote_ts', 'cutoff_had_ts', 'cutoff_hhad_ts',
            'train_available_before_utc', 'p_home', 'p_draw', 'p_away', 'probabilities', 'probabilities_7', 'model',
            'closing_fallback_used']
    frame[cols].to_parquet(WORK / 'full_eco_1x2_oof.parquet', index=False)
    n = frame.loc[zc_mask].groupby('draw_num').size()
    issue_cover = zc_all.groupby('draw_num').agg(total=('match_num', 'size'), bridge=('main_fixture_id', 'count'))
    issue_cover['calibrated_pre_sale'] = n.reindex(issue_cover.index, fill_value=0)
    return frame, issue_cover.reset_index()


def main():
    if os.name == 'nt':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from load_data import load_inputs
    from tickets import evaluate, self_test as ticket_test
    from write_report import write_report

    self_test()
    ticket_test()
    if '--test' in sys.argv:
        print('离线口径测试通过', flush=True)
        return
    smoke = '--smoke' in sys.argv
    jc, zc = load_inputs()
    usable_jc, usable_zc, coverage = prepare(jc, zc)
    print(f'全库竞彩 {len(jc):,} 场，双源早盘且可结算 {len(usable_jc):,} 场；足彩票位真早盘 {len(usable_zc):,}', flush=True)
    old = pd.read_parquet(WORK.parent / 'EXP-JC-v31' / 'outputs' / 'oof_probs.parquet',
                          columns=['match_id', 'main_fixture_id', 'kickoff_utc', 'M2_ww', 'lh', 'la'])
    oof, windows = models_oof(usable_jc, usable_zc, old, smoke)
    eval_jc = oof.loc[oof['product'].eq('jc')].reset_index(drop=True)
    eval_zc = oof.loc[oof['product'].eq('zc')]
    probability, domain_delta = probability_metrics(eval_jc)
    dev_fit = probability.query("scope == 'Dev' and domain == '全体'").set_index('model')
    best = dev_fit.loc[['A_calibrated', 'C_elo'], 'logloss'].idxmin()
    print(f'Dev 概率模型 {best}，开始固定规则比较与双档扫描', flush=True)
    calendar = (jc.loc[jc.domain.isin(DOMAINS) & jc.decision_date.notna() & jc.season.isin((*DEV, REF)),
                       ['season', 'decision_date']].drop_duplicates().sort_values('decision_date'))
    if smoke:
        calendar = calendar[calendar.decision_date.str.startswith('2023-11')]
    results = evaluate(eval_jc, calendar, best)
    if smoke:
        print(f'单窗冒烟通过，竞彩 {len(eval_jc):,} 场，足彩 {len(eval_zc):,} 个赛位，扫描 {len(results["tier_grid"]):,} 档', flush=True)
        return
    assert len(windows) == 37 and windows.iloc[-1].window == REF
    assert (windows.max_label_available_utc <= windows.fit_cutoff_utc).all()
    cache, zc_coverage = export_cache(oof, best, zc)
    output = WORK / 'outputs'
    output.mkdir(exist_ok=True)
    used = eval_jc[['match_id', 'main_fixture_id', 'domain', 'decision_date', 'cutoff_utc', 'kickoff_utc', 'season',
                    'goal_line', 'home_goals', 'away_goals', *MODELS]].copy()
    used.to_parquet(output / 'jc_model_oof.parquet', index=False)
    for name, table in dict(coverage=coverage, windows=windows, probability=probability, domain_delta=domain_delta,
                            zc_coverage=zc_coverage, **results).items():
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    write_report(WORK, jc, eval_jc, best, cache, coverage, probability, domain_delta, zc_coverage, results)
    print(f'完成，报告 {WORK / "JC_v32_full_eco_report.md"}', flush=True)


if __name__ == '__main__':
    main()
