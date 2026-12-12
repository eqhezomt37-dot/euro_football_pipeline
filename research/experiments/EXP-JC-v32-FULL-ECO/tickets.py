"""复用 v31 的销售日贪心框架，结算七档概率对应的竞彩 2 串 1。"""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import skellam

from model.core.evaluation import drawdown_curve


DEV = ("23/24", "24/25", "25/26")
SCOPES = ("Dev", *DEV, "26/27")
OPTIONS = ("had_h", "had_d", "had_a", "hhad_h", "hhad_d", "hhad_a", "double_draw")
TYPES = ("HAD", "HAD", "HAD", "HHAD", "HHAD", "HHAD", "双平")
MODEL_NAMES = ("B0_big5", "A_pool_linear", "A_power", "A_calibrated", "A_calibrated_M1", "C_elo", "C_domain")
BASE = {"p_min": .35, "ev_min": -.06, "ticket_odds_min": 1.8, "ticket_odds_max": np.inf, "cap": 1, "ranking": "score"}
DAY_TOL = 1e-12


def option_probs(p, line, lh, la):
    """累计七档概率，深盘仅借外盘泊松拆分校准后的尾部。"""
    z = np.full((len(p), 7), np.nan)
    z[:, :3] = np.column_stack((p[:, 4:].sum(axis=1), p[:, 3], p[:, :3].sum(axis=1)))
    z[:, 6] = np.where(line == -1, p[:, 3] + p[:, 4], np.where(line == 1, p[:, 3] + p[:, 2], np.nan))
    for h in np.unique(line[np.isfinite(line)]).astype(int):
        mask = line == h
        q = p[mask]
        if -2 <= h <= 2:
            k = 3 - h
            z[mask, 3:6] = np.column_stack((q[:, k+1:].sum(axis=1), q[:, k], q[:, :k].sum(axis=1)))
            continue
        # 深盘只分割净胜或净负三球以上那一档，HHAD 仍与校准后的 HAD 同源。
        larger, smaller = (lh[mask], la[mask]) if h < 0 else (la[mask], lh[mask])
        tail = q[:, -1] if h < 0 else q[:, 0]
        normalizer = skellam.sf(2, larger, smaller)
        with np.errstate(invalid="ignore", divide="ignore"):
            win = tail * skellam.sf(abs(h), larger, smaller) / normalizer
            draw = tail * skellam.pmf(abs(h), larger, smaller) / normalizer
        mapped = np.column_stack((win, draw, 1 - win - draw))
        z[mask, 3:6] = mapped if h < 0 else mapped[:, ::-1]
    return z


def legs(frame, model):
    # Elos、跨庄或开盘缺失均保留为 NaN，照常纳入未触发该武器的对照。
    line = frame.goal_line.to_numpy(dtype=float, na_value=np.nan)
    probability = option_probs(np.stack(frame[model]), line, frame[f"{model}_lh"].to_numpy(), frame[f"{model}_la"].to_numpy())
    cutoff = frame[[f"cutoff_{name}" for name in OPTIONS[:6]]].to_numpy(dtype=float, na_value=np.nan)
    had_draw, hhad_draw = cutoff[:, 1], cutoff[:, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        dd = np.where((abs(line) == 1) & (had_draw > 1) & (hhad_draw > 1), 1 / (1 / had_draw + 1 / hhad_draw), np.nan)
    odds = np.column_stack((cutoff, dd))
    raw = frame.home_goals.to_numpy() - frame.away_goals.to_numpy()
    hcap = raw + line
    hit = np.column_stack((raw > 0, raw == 0, raw < 0, hcap > 0, hcap == 0, hcap < 0, (raw == 0) | (hcap == 0)))
    lag = np.column_stack((np.stack(frame.lag_had), np.stack(frame.lag_hhad), frame.lag_dd.to_numpy()))
    anchor = option_probs(np.stack(frame.A_power), line, frame.A_power_lh.to_numpy(), frame.A_power_la.to_numpy())
    books = [option_probs(np.stack(frame[f"{book}_7"]), line, frame[f"{book}_lh"].to_numpy(), frame[f"{book}_la"].to_numpy())
             for book in ("crown", "pinnacle")]
    crossbook = np.isfinite(books[0]) | np.isfinite(books[1])
    opposed = ((books[0] - anchor) < -.03) | ((books[1] - anchor) < -.03)
    singles = np.column_stack((np.repeat(frame.betting_single_had.eq(1).fillna(False).to_numpy(bool)[:, None], 3, axis=1),
                              np.repeat(frame.betting_single_hhad.eq(1).fillna(False).to_numpy(bool)[:, None], 3, axis=1),
                              np.zeros(len(frame), dtype=bool)))
    row, option = np.nonzero(np.isfinite(probability) & np.isfinite(odds) & (odds >= 1.25))
    data = frame[["match_id", "main_fixture_id", "season", "domain", "decision_date"]].iloc[row].reset_index(drop=True)
    p, o = probability[row, option], odds[row, option]
    return data.assign(option=np.asarray(OPTIONS)[option], kind=np.asarray(TYPES)[option], probability=p, odds=o,
                       ev=p * o - 1, hit=hit[row, option], lag=lag[row, option] >= .02,
                       dd_line=np.where(option == 6, line[row], 0), crossbook=crossbook[row, option],
                       opposed=opposed[row, option], single_allowed=singles[row, option])


def pair_days(candidates):
    """沿用 v31 的销售日配对，生成一次候选，再复用到全部门槛。"""
    books = {}
    source = candidates.sort_values(["match_id", "option"], kind="stable")
    for date, day in source.groupby("decision_date", sort=True):
        a, b = np.triu_indices(len(day), k=1)
        mids, fixture = day.match_id.to_numpy(np.int64), day.main_fixture_id.to_numpy(np.int64)
        odds, prob = day.odds.to_numpy(), day.probability.to_numpy()
        totals, p_hit = odds[a] * odds[b], prob[a] * prob[b]
        ev = totals * p_hit - 1
        # 所有扫描共用的最松门槛。两条腿必须来自不同主库比赛。
        keep = (fixture[a] != fixture[b]) & (totals >= 1.8) & (p_hit >= .28) & (ev >= -.12)
        if not keep.any():
            continue
        a, b, totals, p_hit, ev = a[keep], b[keep], totals[keep], p_hit[keep], ev[keep]
        hit = day.hit.to_numpy()[a] & day.hit.to_numpy()[b]
        option, kind, domain = day.option.to_numpy(), day.kind.to_numpy(), day.domain.to_numpy()
        lag, opposed = day.lag.to_numpy(), day.opposed.to_numpy()
        dd_line = day.dd_line.to_numpy()
        anchor = (prob >= .68) & (odds <= 1.55)
        mix = (anchor[a] & lag[b] & ~lag[a]) | (anchor[b] & lag[a] & ~lag[b])
        books[date] = pd.DataFrame({
            "i": fixture[a], "j": fixture[b], "match_id_1": mids[a], "match_id_2": mids[b],
            "season": day.season.iloc[0], "odds": totals, "p_hit": p_hit, "ev": ev,
            "score": p_hit * (1 + np.maximum(ev, -.10)), "hit": hit, "profit": np.where(hit, totals - 1, -1.),
            "option_1": option[a], "option_2": option[b], "kind_1": kind[a], "kind_2": kind[b],
            "domain_1": domain[a], "domain_2": domain[b], "lag_1": lag[a], "lag_2": lag[b],
            "dd_minus": (dd_line[a] == -1) | (dd_line[b] == -1),
            "dd_plus": (dd_line[a] == 1) | (dd_line[b] == 1),
            "lag": lag[a] | lag[b], "opposed": opposed[a] | opposed[b], "mix": mix,
        })
    return books


def pick_grid(pairs, rules, ranking):
    """v31 贪心按相同门禁去重，逐票推进所有阈值档位的场次限用计数。"""
    gates = (("p_hit", "p_min"), ("odds", "ticket_odds_min"), ("ev", "ev_min"))
    allowed = pairs.odds.to_numpy()[None, :] <= rules.ticket_odds_max.to_numpy()[:, None]
    for key, gate in gates:
        allowed &= pairs[key].to_numpy()[None, :] >= rules[gate].to_numpy()[:, None]
    signatures = np.column_stack((rules.cap.to_numpy(np.uint8), np.packbits(allowed, axis=1)))
    unique, first, inverse = np.unique(signatures, axis=0, return_index=True, return_inverse=True)
    allowed = allowed[first]
    cap = unique[:, 0]
    chosen = np.zeros_like(allowed)
    _, encounter = np.unique(np.r_[pairs.i, pairs.j], return_inverse=True)
    left, right = np.split(encounter, 2)
    used = np.zeros((len(cap), encounter.max(initial=-1) + 1), dtype=np.uint8)
    order = np.lexsort((np.arange(len(pairs)), -pairs.ev, -pairs.p_hit, -pairs[ranking]))
    for k in order[np.any(allowed, axis=0)[order]]:
        a, b = left[k], right[k]
        take = allowed[:, k] & (used[:, a] < cap) & (used[:, b] < cap)
        chosen[:, k] = take
        used[:, a] += take
        used[:, b] += take
    return chosen[inverse]


def portfolio(books, rule, policy="all"):
    config = pd.DataFrame([rule])
    rows = []
    for date, pairs in books.items():
        if policy == "lag":
            pairs = pairs[pairs.lag]
        elif policy == "avoid":
            pairs = pairs[~pairs.opposed]
        elif policy == "mix":
            pairs = pairs[pairs.mix]
        elif policy == "DD_involved":
            pairs = pairs[pairs.kind_1.eq("双平") | pairs.kind_2.eq("双平")]
        elif policy in ("DD_minus", "DD_plus"):
            pairs = pairs[pairs[policy.lower()]]
        elif policy in ("HAD_only", "HHAD_only"):
            kind = policy.split("_")[0]
            pairs = pairs[pairs.kind_1.eq(kind) & pairs.kind_2.eq(kind)]
        selected = pairs.loc[pick_grid(pairs, config, rule["ranking"])[0]]
        if not selected.empty:
            rows.append(selected.assign(decision_date=date))
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(columns=["season", "decision_date", "odds", "profit", "hit", "kind_1", "kind_2",
                                 "domain_1", "domain_2"]).assign(lag_1=np.zeros(0, bool), lag_2=np.zeros(0, bool),
                                                                 mix=np.zeros(0, bool), dd_minus=np.zeros(0, bool),
                                                                 dd_plus=np.zeros(0, bool))


def scope_mask(seasons, scope):
    return seasons.isin(DEV) if scope == "Dev" else seasons.eq(scope)


def ticket_metrics(ledger, days):
    bets = len(ledger)
    daily = ledger.groupby("decision_date", sort=True).profit.sum().to_numpy(dtype=float)
    profit = float(daily.sum())
    weeks = days.week.nunique()
    # 严格按已推单销售日净额判定连黑；空仓日不增减连黑。
    breaks = np.r_[-1, np.flatnonzero(daily >= -DAY_TOL), len(daily)]
    return {"bets": bets, "weeks": weeks, "bets_per_week": bets / max(weeks, 1),
            "hit_rate": float(ledger.hit.mean()) if bets else np.nan,
            "average_odds": float(ledger.odds.mean()) if bets else np.nan,
            "roi": profit / bets if bets else np.nan, "profit": profit,
            "max_daily_drawdown": float(drawdown_curve(daily).max(initial=0)),
            "longest_losing_streak": int((np.diff(breaks) - 1).max(initial=0))}


def scoped_metrics(ledger, days, **labels):
    return [{**labels, "scope": scope, **ticket_metrics(ledger[scope_mask(ledger.season, scope)], days[scope_mask(days.season, scope)])}
            for scope in SCOPES]


def scan_grid(books, days):
    # 单票赔率范围仅缩小搜索空间，两档最终资格仍按 Dev 实际均赔和命中率确定。
    rows = []
    for tier, ranges, minimums in (
        ("稳串", ((1.8, 2.35), (1.8, 2.60), (2., 2.60)), (.38, .42, .46, .50, .54)),
        ("价值", ((1.8, 3.5), (2.15, 3.5), (2.4, 4.0)), (.28, .32, .36, .40)),
    ):
        rows.extend({"tier": tier, "cap": cap, "profile": "含双平", "p_min": p, "ev_min": ev, "ticket_odds_min": lo,
                     "ticket_odds_max": hi, "ranking": ranking}
                    for cap, p, ev, (lo, hi), ranking in product((1, 2), minimums, (-.12, -.08, -.06, -.03, 0., .03),
                                                               ranges, ("p_hit", "ev") if tier == "价值" else ("p_hit", "score")))
    config = pd.DataFrame(rows)
    ranks = list(config.groupby("ranking", sort=False))
    dev = days[days.season.isin(DEV)]
    daily = np.zeros((len(dev), len(config), 4))
    for d, date in enumerate(dev.decision_date):
        pairs = books.get(date)
        if pairs is None:
            continue
        values = pairs[["hit", "odds", "profit"]].to_numpy(float)
        for rank, group in ranks:
            picks = pick_grid(pairs, group, rank)
            daily[d, group.index, 0] = picks.sum(axis=1)
            daily[d, group.index, 1:] = picks @ values
    count, hits, odds, pnl = daily.sum(axis=0).T
    loss = (daily[:, :, 0] > 0) & (daily[:, :, 3] < -DAY_TOL)
    reset = (daily[:, :, 0] > 0) & ~loss
    active_steps = loss.cumsum(axis=0)
    lost = active_steps - np.maximum.accumulate(np.where(reset, active_steps, 0), axis=0)
    cash = np.vstack((np.zeros(len(config)), daily[:, :, 3].cumsum(axis=0)))
    divisor = np.where(count > 0, count, np.nan)
    config = config.assign(bets=count.astype(int), bets_per_week=count / max(dev.week.nunique(), 1), hit_rate=hits / divisor,
                           average_odds=odds / divisor, roi=pnl / divisor, profit=pnl,
                           max_daily_drawdown=(np.maximum.accumulate(cash, axis=0) - cash).max(axis=0),
                           longest_losing_streak=lost.max(axis=0, initial=0).astype(int))
    for tier, h, o in (("稳串", (.55, .60), (2., 2.4)), ("价值", (.45, .52), (2.5, 3.2))):
        mask = config.tier.eq(tier)
        hit, odds = config.loc[mask, "hit_rate"], config.loc[mask, "average_odds"]
        config.loc[mask, "target_distance"] = (
            (h[0] - hit).clip(lower=0) + (hit - h[1]).clip(lower=0)
        ) / (h[1] - h[0]) + ((o[0] - odds).clip(lower=0) + (odds - o[1]).clip(lower=0)) / (o[1] - o[0])
    return config.assign(eligible=config.target_distance.eq(0) & config.bets_per_week.ge(.5))


def frozen_tiers(books, grid, days):
    scores, ledgers = [], []
    for (tier, cap), group in grid.groupby(["tier", "cap"], sort=False):
        eligible = group[group.eligible]
        status = "达标" if not eligible.empty else "未达标，展示最近档"
        ranked = eligible if not eligible.empty else group[group.bets.gt(0)]
        keys, order = ((["longest_losing_streak", "max_daily_drawdown", "roi", "bets"], [True, True, False, False])
                       if tier == "稳串" else (["roi", "max_daily_drawdown", "bets"], [False, True, False]))
        if eligible.empty:
            ranked = ranked.assign(enough_volume=ranked.bets_per_week.ge(.5))
            keys, order = ["enough_volume", "target_distance", *keys], [False, True, *order]
        if ranked.empty:
            rule = dict(BASE, cap=cap)
            ledger = portfolio({}, rule)
            status = "无出单档"
            rule = dict.fromkeys(BASE) | {"cap": cap}
        else:
            winner = ranked.sort_values(keys, ascending=order, kind="stable").iloc[0]
            rule = {name: winner[name] for name in BASE}
            ledger = portfolio(books, rule)
        scores.extend(scoped_metrics(ledger, days, tier=tier, candidate_status=status, profile="含双平", **rule))
        ledgers.append(ledger.assign(tier=tier, cap=cap, candidate_status=status))
    return pd.DataFrame(scores), pd.concat(ledgers, ignore_index=True)


def evaluate(frame, calendar, strategy_model):
    days = calendar[["season", "decision_date"]].drop_duplicates().sort_values("decision_date")
    days = days.assign(week=pd.to_datetime(days.decision_date).dt.to_period("W-SUN"))
    ablation, structure, breakdown = [], [], []
    for model in MODEL_NAMES:
        if model not in frame:
            continue
        # B0 和按 M1 训练的挑战者只在五大生成票；共同销售日历保持周均可比。
        sample = frame[frame.domain.eq("M1")] if model in ("B0_big5", "A_calibrated_M1") else frame
        candidate = legs(sample, model) if len(sample) else pd.DataFrame()
        books = pair_days(candidate) if len(candidate) else {}
        ablation.extend(scoped_metrics(portfolio(books, BASE), days, variant=model))
        if model == strategy_model:
            selected_books, selected_candidates = books, candidate
        if model == "A_calibrated":
            m1 = pair_days(candidate[candidate.domain.eq("M1")])
            ablation.extend(scoped_metrics(portfolio(m1, BASE), days, variant="A_calibrated_global_on_M1"))
            ablation.extend(scoped_metrics(portfolio(books, BASE, "lag"), days, variant="B_lag"))
            ablation.extend(scoped_metrics(portfolio(books, BASE, "avoid"), days, variant="C_crossbook"))
        if model == "C_elo":
            ablation.extend(scoped_metrics(portfolio(books, BASE, "avoid"), days, variant="C_joint"))

    books, candidate = selected_books, selected_candidates
    base_ledger = portfolio(books, BASE)
    structure.extend(scoped_metrics(base_ledger, days, variant="D_all"))
    for policy in ("HAD_only", "HHAD_only", "DD_involved", "DD_minus", "DD_plus", "mix"):
        structure.extend(scoped_metrics(portfolio(books, BASE, policy), days, variant=f"D_{policy}"))
    # 单关严格使用真实开售标记，沿用 v31 的每场最高概率顺序。
    single = candidate[candidate.single_allowed & candidate.probability.ge(.55) & candidate.ev.ge(-.06)]
    single = single.sort_values(["probability", "ev", "option"], ascending=[False, False, True], kind="stable")
    single = single.drop_duplicates(["decision_date", "main_fixture_id"])
    single = single.assign(profit=np.where(single.hit, single.odds - 1, -1.))
    structure.extend(scoped_metrics(single, days, variant="D_single_audit"))

    # 按是否含某类腿切真实已出票，重叠维度可供定位利润来源。
    for domain in ("M1", "M2", "M3", "M4"):
        mask = base_ledger.domain_1.eq(domain) | base_ledger.domain_2.eq(domain)
        breakdown.extend(scoped_metrics(base_ledger[mask], days, dimension="参与域", bucket=domain))
    for kind in ("HAD", "HHAD", "双平"):
        mask = base_ledger.kind_1.eq(kind) | base_ledger.kind_2.eq(kind)
        breakdown.extend(scoped_metrics(base_ledger[mask], days, dimension="含腿型", bucket=kind))
    breakdown.extend(scoped_metrics(base_ledger[base_ledger.lag_1 | base_ledger.lag_2], days, dimension="含腿型", bucket="滞后错价"))
    breakdown.extend(scoped_metrics(base_ledger[base_ledger.dd_minus], days, dimension="含腿型", bucket="双平 H=-1"))
    breakdown.extend(scoped_metrics(base_ledger[base_ledger.dd_plus], days, dimension="含腿型", bucket="双平 H=+1"))
    breakdown.extend(scoped_metrics(base_ledger[base_ledger.mix], days, dimension="含腿型", bucket="高稳低水锚腿＋滞后错价"))
    if not base_ledger.empty:
        # 玩法组合互斥分桶，票数和净额可与 D_all 对账。
        a, b = base_ledger.kind_1, base_ledger.kind_2
        ordered = a.le(b)
        combo = a.where(ordered, b) + "+" + b.where(ordered, a)
        for bucket, ledger in base_ledger.groupby(combo):
            breakdown.extend(scoped_metrics(ledger, days, dimension="互斥玩法组合", bucket=bucket))
    tier_grid = scan_grid(books, days)
    tier_comparison, tier_ledger = frozen_tiers(books, tier_grid, days)
    return {"ticket_ablation": pd.DataFrame(ablation), "ticket_structure": pd.DataFrame(structure),
            "ticket_breakdown": pd.DataFrame(breakdown), "tier_grid": tier_grid, "tier_comparison": tier_comparison,
            "tier_ledger": tier_ledger}


def self_test():
    p = np.array([[.05, .08, .12, .2, .25, .2, .1]] * 4)
    q = option_probs(p, np.array([-1, 1, -3, 3]), np.ones(4) * 1.6, np.ones(4) * .9)
    np.testing.assert_allclose(q[:, 3:6].sum(axis=1), 1.)
    np.testing.assert_allclose(q[:2, 6], [.45, .32])
    np.testing.assert_allclose(q[2, 3:5].sum(), .1)
    np.testing.assert_allclose(q[3, 4:6].sum(), .05)
    pair = pd.DataFrame({"i": np.array([4_270_478_511, 4_270_478_511, 3], dtype=np.int64), "j": [2, 3, 2],
                         "odds": [2., 2., 2.], "p_hit": [.55, .52, .5], "ev": [.1, .04, 0.], "score": [.6, .55, .5]})
    chosen = pick_grid(pair, pd.DataFrame([BASE, dict(BASE, cap=2)]), "score")
    np.testing.assert_array_equal(chosen, [[True, False, False], [True, True, True]])
    ledger = pd.DataFrame({"decision_date": ["1", "1", "2", "3", "4", "5"], "profit": [-1., 2., -1., -1., 0., -1.],
                           "hit": [False, True, False, False, False, False], "odds": [3.] * 6})
    score = ticket_metrics(ledger, pd.DataFrame({"week": [1]}))
    assert score["max_daily_drawdown"] == 3 and score["longest_losing_streak"] == 2
    # 改动参考季赛果时，两档的整个 Dev 搜索结果必须逐列保持一致。
    days = pd.DataFrame({"decision_date": ["2023-11-01", "2026-11-01"], "season": ["23/24", "26/27"], "week": [1, 2]})
    played = pair.assign(hit=[True, False, False], profit=[1., -1., -1.])
    selected = scan_grid({days.decision_date.iloc[0]: played, days.decision_date.iloc[1]: played}, days)
    changed = scan_grid({days.decision_date.iloc[0]: played, days.decision_date.iloc[1]: played.assign(hit=False, profit=-1.)}, days)
    pd.testing.assert_frame_equal(selected, changed)
