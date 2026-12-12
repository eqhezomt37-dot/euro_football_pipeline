"""用同一七档分布给全生态定价，按销售月做因果校准。"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri, softmax
from scipy.stats import skellam

SIDES = ('h', 'd', 'a')
DOMAINS = ('M1', 'M2', 'M3', 'M4')
DEV = ('23/24', '24/25', '25/26')
REF = '26/27'
MODELS = ('B0_big5', 'A_pool_linear', 'A_power', 'A_calibrated', 'A_calibrated_M1', 'C_elo', 'C_domain')
DRAW = np.equal(np.arange(7), 3)
DIRECTION = np.arange(-3, 4) / 3


def quotes(frame, prefix):
    return frame[[f'{prefix}_{side}' for side in SIDES]].to_numpy(dtype=float)


def devig(odds, power=False):
    out = np.full(odds.shape, np.nan)
    valid = (np.isfinite(odds) & (odds > 1)).all(axis=1)
    raw = 1 / odds[valid]
    if power:
        # 逐场求和为 1 的唯一幂指数，同时二分所有场次。
        lo, hi = np.zeros(len(raw)), np.full(len(raw), 32.)
        for _ in range(40):
            mid = (lo + hi) / 2
            above = np.power(raw, mid[:, None]).sum(axis=1) > 1
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        raw = np.power(raw, ((lo + hi) / 2)[:, None])
    out[valid] = raw / raw.sum(axis=1, keepdims=True)
    return out


def distribution(lh, la):
    middle = skellam.pmf(np.arange(-2, 3)[None, :], lh[:, None], la[:, None])
    probs = np.column_stack([skellam.cdf(-3, lh, la), middle, skellam.sf(2, lh, la)])
    probs = np.maximum(probs, 1e-12)
    return probs / probs.sum(axis=1, keepdims=True)


def price_anchor(probs):
    """复用 v31 的 1X2 反解泊松思路，以 Skellam 导数同时拟合全部场次。"""
    valid = np.isfinite(probs).all(axis=1)
    h, d, a = probs[valid].T
    total = np.clip(0.159 / d**2, 0.2, 25)
    diff = np.sqrt(total) * ndtri(np.clip(h + .5 * d, .0001, .9999))
    lh = np.clip((total + diff) / 2, .005, 20.)
    la = np.clip((total - diff) / 2, .005, 20.)
    for _ in range(26):
        eh, ea = h - skellam.sf(0, lh, la), a - skellam.cdf(-1, lh, la)
        minus, zero, plus = skellam.pmf(np.arange(-1, 2)[:, None], lh, la)
        det = np.maximum(zero**2 - minus * plus, 1e-9)
        dh = (zero * eh + plus * ea) / det
        da = (minus * eh + zero * ea) / det
        # 控制病态小平赔下的步长，避免跳出正强度参数空间。
        lh = np.clip(lh + np.clip(dh, -.45 * lh, 1.0), .005, 20.)
        la = np.clip(la + np.clip(da, -.45 * la, 1.0), .005, 20.)
        if np.max(np.abs(np.r_[eh, ea]), initial=0) < 1e-8:
            break
    result = np.full((len(probs), 7), np.nan)
    lambdas = np.full((len(probs), 2), np.nan)
    result[valid], lambdas[valid] = distribution(lh, la), np.column_stack([lh, la])
    return result, lambdas


def fit_temperature(base, label):
    """两个自由参数分别控制分布锐度和净胜球 0 档倾斜。"""
    logp = np.log(base)
    rows = np.arange(len(label))

    def loss(theta):
        p = softmax(theta[0] * logp + theta[1] * DRAW, axis=1)
        delta = p.copy()
        delta[rows, label] -= 1
        return (-np.log(p[rows, label]).mean(),
                np.array([(delta * logp).sum(), delta[:, 3].sum()]) / len(rows))

    fit = minimize(loss, [1., 0.], jac=True, method='L-BFGS-B', bounds=[(.5, 2.), (-.8, .8)])
    if not fit.success:
        raise RuntimeError(f'温度校准失败 {fit.message}')
    return fit.x


def calibrate(base, theta):
    return softmax(np.log(base) * theta[0] + theta[1] * DRAW, axis=1)


def elo_features(frame):
    # 保留真实缺失值。国家队和俱乐部分别拟合，只在各自有值的行写入残差。
    return frame[['club_elo_diff', 'national_elo_diff']].to_numpy(dtype=float) / 400


def elo_prediction(base, elo, theta):
    logits = np.log(base)
    for j in range(2):
        observed = np.isfinite(elo[:, j])
        logits[observed] += theta[j] * elo[observed, j, None] * DIRECTION
    return softmax(logits, axis=1)


def fit_elo(base, elo, label):
    rows = np.arange(len(label))

    def loss(theta):
        pred = elo_prediction(base, elo, theta)
        err = pred @ DIRECTION - DIRECTION[label]
        grad = []
        for j in range(2):
            observed = np.isfinite(elo[:, j])
            grad.append(err[observed] @ elo[observed, j] / len(rows))
        return (-np.log(pred[rows, label]).mean() + .005 * np.dot(theta, theta),
                np.asarray(grad) + .01 * theta)

    fit = minimize(loss, [0., 0.], jac=True, method='L-BFGS-B', bounds=[(-1.5, 1.5)] * 2)
    if not fit.success:
        raise RuntimeError(f'Elo 残差拟合失败 {fit.message}')
    return fit.x


def han_groups(probs, line):
    """滞后只比较可直接由七档算出的同线 HHAD 与双平。"""
    shifted = np.arange(-3, 4) + line[:, None]
    return np.column_stack([(probs * mask).sum(axis=1) for mask in (shifted > 0, shifted == 0, shifted < 0)])


def lag_signals(frame, anchor):
    external = devig(quotes(frame, 'ww'), power=True)
    ext_open = devig(quotes(frame, 'ww_open'), power=True)
    start_anchor, _ = price_anchor(ext_open)
    movement = external - ext_open
    director = devig(quotes(frame, 'cutoff_had'))
    director_open = devig(quotes(frame, 'open_had'))
    asian = (frame.ww_open_ah_line - frame.ww_ah_line).to_numpy(dtype=float)
    move_up = np.column_stack([asian >= .25, np.zeros(len(frame), dtype=bool), asian <= -.25])
    had = np.where((movement >= .02) | ((movement > 0) & move_up),
                   movement - (director - director_open), np.nan)

    line = frame.goal_line.to_numpy(dtype=float, na_value=np.nan)
    same_line = (line == frame.open_hhad_line.to_numpy(dtype=float, na_value=np.nan)) & (abs(line) <= 2)
    early_hhad = devig(quotes(frame, 'cutoff_hhad'))
    start_hhad = devig(quotes(frame, 'open_hhad'))
    hhad_move = han_groups(anchor - start_anchor, line)
    hhad = np.where(same_line[:, None] & ((hhad_move >= .02) | ((hhad_move > 0) & move_up)),
                    hhad_move - (early_hhad - start_hhad), np.nan)
    dd_move = movement[:, 1] + hhad_move[:, 1]
    dd = np.where(same_line & (np.abs(line) == 1) & (dd_move >= .02),
                  dd_move - (director[:, 1] - director_open[:, 1] + early_hhad[:, 1] - start_hhad[:, 1]), np.nan)
    return had, hhad, dd


def assign_model(out, name, probs, lambdas):
    out[name] = list(probs)
    out[[f'{name}_lh', f'{name}_la']] = lambdas


def models_oof(jc, zc, old, smoke=False):
    all_rows = pd.concat([jc.assign(product='jc'), zc.assign(product='zc')], ignore_index=True)
    ts = pd.to_datetime(all_rows.cutoff_utc, format='mixed', utc=True)
    kickoff = pd.to_datetime(all_rows.kickoff_utc, format='mixed', utc=True)
    assert (ts <= kickoff - pd.Timedelta(minutes=15)).all()
    assert (ts.dt.hour.eq(11) & ts.dt.minute.eq(0)).all()
    anchor_odds = quotes(all_rows, 'ww')
    linear, linear_lm = price_anchor(devig(anchor_odds))
    power, power_lm = price_anchor(devig(anchor_odds, power=True))
    assert np.isfinite(power).all()
    domain = all_rows.domain.to_numpy()
    elo = elo_features(all_rows)
    season = all_rows.season.to_numpy()
    labels = (all_rows.home_goals - all_rows.away_goals).clip(-3, 3).fillna(0).to_numpy(dtype=int) + 3
    published = all_rows['product'].eq('jc').to_numpy()
    has_label = all_rows[['home_goals', 'away_goals']].notna().all(axis=1).to_numpy()
    lag_had, lag_hhad, lag_dd = lag_signals(all_rows, power)
    all_rows['lag_had'], all_rows['lag_hhad'], all_rows['lag_dd'] = list(lag_had), list(lag_hhad), lag_dd
    for book in ('crown', 'pinnacle'):
        p, lm = price_anchor(devig(quotes(all_rows, book), power=True))
        all_rows[f'{book}_7'] = list(p)
        all_rows[[f'{book}_lh', f'{book}_la']] = lm

    # 四季评估采用同一冷启动。外推季固定用三整季 Dev 与冷启动拟合一次。
    windows = [(str(month), pd.Timestamp(month.start_time, tz='UTC') - pd.Timedelta(hours=8),
                (ts.dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m') == str(month)).to_numpy())
               for month in pd.period_range('2023-07', '2026-06', freq='M')]
    if smoke:
        windows = [item for item in windows if item[0] == '2023-11']
    else:
        windows.append((REF, pd.Timestamp('2026-06-30 16:00:00Z'), ts.ge('2026-06-30 16:00Z').to_numpy()))
    old = old.set_index('match_id')
    old_prob = np.stack(old.M2_ww)
    old_kickoff = pd.to_datetime(old.kickoff_utc, format='mixed', utc=True)
    clock = time.monotonic()
    predictions, training = [], []
    for i, (name, cutoff, mask) in enumerate(windows, 1):
        # 出结果留 150 分钟成熟缓冲，拟合与校准同样使用这个边界。
        train = published & has_label & (kickoff + pd.Timedelta(minutes=150)).le(cutoff).to_numpy() & (season != REF)
        eval_rows = np.flatnonzero(mask)
        result = all_rows.iloc[eval_rows].copy()
        if len(result):
            theta = fit_temperature(power[train], labels[train])
            p = calibrate(power[mask], theta)
            res = fit_elo(calibrate(power[train], theta), elo[train], labels[train])
            fresh_elo = elo_prediction(p, elo[mask], res)
            split = p.copy()
            m1_only = np.full_like(p, np.nan)
            for eco in DOMAINS:
                tr, va = train & (domain == eco), domain[mask] == eco
                if tr.sum() >= 100 and va.any():
                    local = calibrate(power[mask][va], fit_temperature(power[tr], labels[tr]))
                    split[va] = local
                    if eco == 'M1':
                        m1_only[va] = local

            lm = power_lm[mask]
            assign_model(result, 'A_pool_linear', linear[mask], linear_lm[mask])
            for model, values in zip(MODELS[2:], (power[mask], p, m1_only, fresh_elo, split)):
                assign_model(result, model, values, lm)
            # 冻结 v31 OOF 只在同一比赛和同一个早盘截点上对照。
            key = old.index.get_indexer(result.match_id)
            aligned = ((key >= 0) & result['product'].eq('jc') & result.domain.eq('M1')
                       & result.main_fixture_id.eq(result.match_id.map(old.main_fixture_id))
                       & result.kickoff_utc.eq(result.match_id.map(old_kickoff))).to_numpy(dtype=bool)
            b0, lm0 = np.full((len(result), 7), np.nan), np.full((len(result), 2), np.nan)
            b0[aligned] = old_prob[key[aligned]]
            lm0[aligned] = old[['lh', 'la']].to_numpy()[key[aligned]]
            assign_model(result, 'B0_big5', b0, lm0)
            result['window'] = name
            result['train_available_before_utc'] = cutoff
            predictions.append(result)
        training.append(dict(window=name, fit_cutoff_utc=cutoff, train_matches=train.sum(),
                             max_label_available_utc=(kickoff[train] + pd.Timedelta(minutes=150)).max(),
                             predict_jc=(mask & published).sum(), predict_zc=(mask & ~published).sum()))
        remaining = (time.monotonic() - clock) / i * (len(windows) - i)
        total = len(windows) - int(not smoke)
        tag = '参考季固定模型' if name == REF else f'[{i}/{total}]'
        print(f'{tag} {name} 训练 {train.sum():,} 场，预测 {len(result):,} 行，ETA {remaining:.1f}s', flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(training)


def had_probs(probs):
    return np.column_stack([probs[:, 4:].sum(axis=1), probs[:, 3], probs[:, :3].sum(axis=1)])


def self_test():
    vals = np.array([[2.15, 3.2, 3.95], [1.2, 7, 13], [4, 3.5, 1.9], [np.nan, 4, 3]])
    fair = devig(vals, power=True)
    p, lm = price_anchor(fair)
    assert np.allclose(had_probs(p[:3]), fair[:3], atol=1e-7)
    assert (lm[:3] > 0).all() and np.isnan(p[-1]).all()
    q = calibrate(p[:3], [1., 0.])
    assert np.allclose(p[:3], q)
    assert np.allclose(elo_prediction(q, np.full((3, 2), np.nan), [1., -1.]), q)
    assert np.allclose(han_groups(q, np.zeros(3)), had_probs(q))
