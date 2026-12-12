"""探索 V2_lin_l2_120 (M1 五大联赛, R5+) 的主任 2 串 1：
1. 放宽单场复用上限 cap (1/2/3) 与单日票数上限 max_daily；
2. 下调单腿最低赔率 (1.25 -> 1.20 / 1.15) 与总赔率窗口 (1.40~2.70) 以换取更高命中率。
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(EXP_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
from model.core.evaluation import drawdown_curve


def build_legs(frame: pd.DataFrame, p7_col: str, lh_col: str, la_col: str, leg_min_odds: float) -> pd.DataFrame:
    p7 = np.stack(frame[p7_col].to_numpy())
    line = frame["goal_line"].to_numpy(dtype=float, na_value=np.nan)
    lh = frame[lh_col].to_numpy(dtype=float)
    la = frame[la_col].to_numpy(dtype=float)
    prob_all = base.tk.option_probs(p7, line, lh, la)

    cutoff = frame[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a",
                    "cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]].to_numpy(dtype=float, na_value=np.nan)
    had_d, hhad_d = cutoff[:, 1], cutoff[:, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        dd_odds = np.where((np.abs(line) == 1) & (had_d > 1) & (hhad_d > 1), 1.0 / (1.0 / had_d + 1.0 / hhad_d), np.nan)
    odds_all = np.column_stack((cutoff, dd_odds))

    gd = (frame["home_goals"] - frame["away_goals"]).to_numpy(dtype=float)
    hcap = gd + line
    hit_all = np.column_stack((gd > 0, gd == 0, gd < 0, hcap > 0, hcap == 0, hcap < 0, (gd == 0) | (hcap == 0)))

    idx_arr = np.asarray(base.NO_SINGLE_DRAW_IDX, dtype=int)
    prob = prob_all[:, idx_arr]
    odds = odds_all[:, idx_arr]
    hit = hit_all[:, idx_arr]

    row, opt = np.nonzero(np.isfinite(prob) & np.isfinite(odds) & (odds >= leg_min_odds))
    out = frame[["match_id", "main_fixture_id", "season", "decision_date"]].iloc[row].reset_index(drop=True)
    p_sel, o_sel = prob[row, opt], odds[row, opt]
    return out.assign(
        domain="M1",
        option=np.asarray(base.NO_SINGLE_DRAW_OPTIONS)[opt],
        kind=np.asarray(base.NO_SINGLE_DRAW_TYPES)[opt],
        probability=p_sel,
        odds=o_sel,
        ev=p_sel * o_sel - 1.0,
        hit=hit[row, opt],
        lag=False,
        dd_line=np.where(opt == 4, line[row], 0.0),
        opposed=False,
    )


def pair_days_loose(candidates: pd.DataFrame, min_total_odds: float = 1.35) -> dict[str, pd.DataFrame]:
    books = {}
    source = candidates.sort_values(["match_id", "option"], kind="stable")
    for date, day in source.groupby("decision_date", sort=True):
        if len(day) < 2:
            continue
        a, b = np.triu_indices(len(day), k=1)
        mids = day.match_id.to_numpy(np.int64)
        fixture = day.main_fixture_id.to_numpy(np.int64)
        odds = day.odds.to_numpy()
        prob = day.probability.to_numpy()
        totals = odds[a] * odds[b]
        p_hit = prob[a] * prob[b]
        ev = totals * p_hit - 1.0
        keep = (fixture[a] != fixture[b]) & (totals >= min_total_odds) & (p_hit >= 0.28) & (ev >= -0.15)
        if not keep.any():
            continue
        a, b, totals, p_hit, ev = a[keep], b[keep], totals[keep], p_hit[keep], ev[keep]
        hit = day.hit.to_numpy()[a] & day.hit.to_numpy()[b]
        books[date] = pd.DataFrame({
            "i": fixture[a],
            "j": fixture[b],
            "season": day.season.iloc[0],
            "odds": totals,
            "p_hit": p_hit,
            "ev": ev,
            "score": p_hit * (1.0 + np.maximum(ev, -0.10)),
            "hit": hit,
            "profit": np.where(hit, totals - 1.0, -1.0),
        })
    return books


def pick_one_rule(pairs: pd.DataFrame, rule: dict) -> np.ndarray:
    allowed = (
        (pairs["p_hit"].to_numpy() >= rule["p_min"])
        & (pairs["ev"].to_numpy() >= rule["ev_min"])
        & (pairs["odds"].to_numpy() >= rule["ticket_odds_min"])
        & (pairs["odds"].to_numpy() <= rule["ticket_odds_max"])
    )
    chosen = np.zeros(len(pairs), dtype=bool)
    if not allowed.any():
        return chosen
    cap = int(rule["cap"])
    max_daily = rule.get("max_daily", None)
    ranking = rule["ranking"]
    order = np.lexsort((np.arange(len(pairs)), -pairs["ev"].to_numpy(), -pairs["p_hit"].to_numpy(), -pairs[ranking].to_numpy()))
    ii = pairs["i"].to_numpy()
    jj = pairs["j"].to_numpy()
    used: dict[int, int] = {}
    picked = 0
    for k in order:
        if not allowed[k]:
            continue
        a, b = int(ii[k]), int(jj[k])
        if used.get(a, 0) < cap and used.get(b, 0) < cap:
            chosen[k] = True
            used[a] = used.get(a, 0) + 1
            used[b] = used.get(b, 0) + 1
            picked += 1
            if max_daily is not None and picked >= max_daily:
                break
    return chosen


def run_rule(books: dict[str, pd.DataFrame], rule: dict, days_df: pd.DataFrame) -> dict[str, dict]:
    rows = []
    for date, pairs in books.items():
        mask = pick_one_rule(pairs, rule)
        if mask.any():
            rows.append(pairs.loc[mask, ["season", "odds", "p_hit", "ev", "hit", "profit"]].assign(decision_date=date))
    if rows:
        ledger = pd.concat(rows, ignore_index=True)
    else:
        ledger = pd.DataFrame(columns=["season", "decision_date", "odds", "p_hit", "ev", "hit", "profit"])

    out = {}
    for scope in ("Dev", "23/24", "24/25", "25/26", "26/27"):
        sub = ledger[base.tk.scope_mask(ledger["season"], scope)] if len(ledger) else ledger
        dsub = days_df[base.tk.scope_mask(days_df["season"], scope)]
        bets = len(sub)
        weeks = max(int(dsub["week"].nunique()), 1)
        if bets == 0:
            out[scope] = {
                "bets": 0, "bpw": 0.0, "hit_rate": np.nan, "avg_odds": np.nan,
                "profit": 0.0, "dd": 0.0, "roi": np.nan, "ls_b": 0, "ls_d": 0, "worst_day": 0.0,
            }
            continue
        daily = sub.groupby("decision_date", sort=True)["profit"].sum().to_numpy(dtype=float)
        profit = float(daily.sum())
        breaks = np.r_[-1, np.flatnonzero(daily >= -1e-12), len(daily)]
        out[scope] = {
            "bets": bets,
            "bpw": bets / weeks,
            "hit_rate": float(sub["hit"].mean()),
            "avg_odds": float(sub["odds"].mean()),
            "profit": profit,
            "dd": float(drawdown_curve(daily).max(initial=0.0)),
            "roi": profit / bets,
            "ls_b": abl.longest_losing_bets(sub["hit"].to_numpy(dtype=bool)),
            "ls_d": int((np.diff(breaks) - 1).max(initial=0)),
            "worst_day": float(daily.min()),
        }
    return out


def fmt_row(tag: str, res: dict[str, dict]) -> str:
    d, o = res["Dev"], res["26/27"]
    if d["bets"] == 0:
        return f"{tag} | 0注"
    s23, s24, s25 = res["23/24"], res["24/25"], res["25/26"]
    return (
        f"{tag} | Dev:{d['bets']:3d}注({d['bpw']:.2f}/wk) 命中{d['hit_rate']*100:5.1f}% 均赔{d['avg_odds']:.2f} "
        f"PnL{d['profit']:+6.2f} DD{d['dd']:5.2f} ROI{d['roi']*100:+6.2f}% LS{d['ls_b']}/{d['ls_d']} 单日最惨{d['worst_day']:+5.2f} | "
        f"分季[{s23['profit']:+5.2f},{s24['profit']:+5.2f},{s25['profit']:+5.2f}] | "
        f"26/27:{o['bets']:2d}注 命中{(o['hit_rate']*100 if np.isfinite(o['hit_rate']) else 0):4.1f}% PnL{o['profit']:+5.2f}"
    )


def main() -> None:
    df, _ = exp.load_or_build_explore_base()
    oof = pd.read_parquet(exp.OOF_OUT_PATH)
    v31 = pd.read_parquet(base.V31_OOF_PATH).copy()
    v31["match_id"] = pd.to_numeric(v31["main_fixture_id"], errors="coerce").astype("Int64")
    v31 = v31.dropna(subset=["match_id"]).copy()
    v31["match_id"] = v31["match_id"].astype(np.int64)
    v31 = v31.drop_duplicates("match_id")

    jc = v31.merge(df[["match_id", "team_played_min", "prior_lh", "prior_la"]], on="match_id", how="inner").merge(
        oof[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner"
    )
    jc_r5 = abl.apply_round_guard(jc, 5).reset_index(drop=True)
    days_all = jc[["decision_date", "season"]].drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    # 0. 先反查现役 Dev优选·偏稳 的精确参数
    legs_125 = build_legs(jc_r5, "V2_lin_l2_120", "prior_lh", "prior_la", 1.25)
    books_125_orig = base.tk.pair_days(legs_125)
    grid_orig = pd.DataFrame([
        {"p_min": p_min, "ev_min": ev_min, "ticket_odds_min": o_lo, "ticket_odds_max": o_hi, "cap": cap, "ranking": rank}
        for p_min in (0.32, 0.35, 0.38, 0.40, 0.42)
        for ev_min in (-0.10, -0.08, -0.06, -0.04, -0.02, 0.00)
        for o_lo, o_hi in ((1.80, 2.60), (2.00, 2.70), (2.20, 3.20), (2.40, 3.50), (1.80, 3.50))
        for cap in (1, 2)
        for rank in ("score", "ev", "p_hit")
    ])
    dev_weeks = max(int(days_all[days_all["season"].isin(base.DEV_SEASONS)]["week"].nunique()), 1)
    dev_books_125 = {dt: d for dt, d in books_125_orig.items() if d["season"].iloc[0] in base.DEV_SEASONS}
    best_steady = None
    for rank, r_sub in grid_orig.groupby("ranking", sort=False):
        r_sub = r_sub.reset_index(drop=True)
        n_rules = len(r_sub)
        bets = np.zeros(n_rules, dtype=int)
        hits = np.zeros(n_rules, dtype=int)
        sum_o = np.zeros(n_rules, dtype=float)
        sum_p = np.zeros(n_rules, dtype=float)
        for pairs in dev_books_125.values():
            mask = base.tk.pick_grid(pairs, r_sub, rank)
            bets += mask.sum(axis=1)
            hits += mask @ pairs["hit"].to_numpy(dtype=int)
            sum_o += mask @ pairs["odds"].to_numpy(dtype=float)
            sum_p += mask @ pairs["profit"].to_numpy(dtype=float)
        r_sub = r_sub.assign(
            bets=bets, bpw=bets / dev_weeks,
            hit_rate=np.where(bets > 0, hits / np.maximum(bets, 1), np.nan),
            avg_odds=np.where(bets > 0, sum_o / np.maximum(bets, 1), np.nan),
            roi=np.where(bets > 0, sum_p / np.maximum(bets, 1), np.nan),
        )
        elig = r_sub[(r_sub["bpw"] >= 0.50) & (r_sub["hit_rate"].between(0.42, 0.50)) & (r_sub["avg_odds"].between(2.20, 2.60))]
        if len(elig):
            cand = elig.sort_values(["roi", "bets"], ascending=[False, False]).iloc[0]
            if best_steady is None or cand["roi"] > best_steady["roi"]:
                best_steady = cand.to_dict()

    base_rule = {k: best_steady[k] for k in ("p_min", "ev_min", "ticket_odds_min", "ticket_odds_max", "cap", "ranking")}
    base_rule["cap"] = int(base_rule["cap"])
    print("=== 0. 现役 Dev优选·偏稳 精确参数 ===")
    print(base_rule)

    # 1. Part A: 放宽 cap 对比 (在现役 Dev优选·偏稳 精确规则上 + 固定宽松规则上)
    print("\n=== 一、放宽每场复用上限 cap (基于现役 Dev优选·偏稳 规则) ===")
    for cap, md in [(1, None), (2, None), (2, 2), (2, 3), (3, None), (3, 3), (3, 4)]:
        r = {**base_rule, "cap": cap, "max_daily": md}
        md_tag = "不限日单" if md is None else f"日限{md}单"
        res = run_rule(books_125_orig, r, days_all)
        print(fmt_row(f"cap={cap} {md_tag:4s}", res))

    print("\n=== 一(补)、放宽 cap (固定基准 p>=0.35, EV>=-0.08, 赔率1.80-2.60, score) ===")
    fix_ref = {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 2.60, "ranking": "score"}
    for cap, md in [(1, None), (2, None), (2, 2), (2, 3), (3, None), (3, 3)]:
        r = {**fix_ref, "cap": cap, "max_daily": md}
        md_tag = "不限日单" if md is None else f"日限{md}单"
        res = run_rule(books_125_orig, r, days_all)
        print(fmt_row(f"cap={cap} {md_tag:4s}", res))

    # 2. Part B: 下调赔率限制换更高命中率
    books_by_leg = {}
    for lmin in (1.25, 1.20, 1.15):
        lgs = build_legs(jc_r5, "V2_lin_l2_120", "prior_lh", "prior_la", lmin)
        books_by_leg[lmin] = pair_days_loose(lgs, min_total_odds=1.35)

    print("\n=== 二、分总赔率段结构透视 (单腿>=1.15, EV>=-0.08, cap=1, score, 无额外p门槛) ===")
    for lo, hi in [(1.35, 1.60), (1.60, 1.80), (1.80, 2.00), (2.00, 2.25), (2.25, 2.60), (2.60, 3.20)]:
        r = {"p_min": 0.28, "ev_min": -0.08, "ticket_odds_min": lo, "ticket_odds_max": hi, "cap": 1, "ranking": "score"}
        res = run_rule(books_by_leg[1.15], r, days_all)
        print(fmt_row(f"段[{lo:.2f},{hi:.2f}]", res))

    print("\n=== 三、低赔率+高命中 固定可解释规则对比 (EV>=-0.08, score, cap=1 vs cap=2) ===")
    low_specs = [
        ("现役偏稳基准", 1.25, base_rule["ticket_odds_min"], base_rule["ticket_odds_max"], base_rule["p_min"], base_rule["ev_min"], 1, base_rule["ranking"]),
        ("稍降赔1.8-2.3|腿1.25|p40", 1.25, 1.80, 2.30, 0.40, -0.08, 1, "score"),
        ("稍降赔1.8-2.3|腿1.25|p40|c2", 1.25, 1.80, 2.30, 0.40, -0.08, 2, "score"),
        ("降赔1.6-2.2|腿1.20|p45", 1.20, 1.60, 2.20, 0.45, -0.08, 1, "score"),
        ("降赔1.6-2.2|腿1.20|p45|c2", 1.20, 1.60, 2.20, 0.45, -0.08, 2, "score"),
        ("降赔1.6-2.1|腿1.20|p48", 1.20, 1.60, 2.10, 0.48, -0.08, 1, "score"),
        ("降赔1.5-2.0|腿1.15|p50", 1.15, 1.50, 2.00, 0.50, -0.08, 1, "score"),
        ("降赔1.5-2.0|腿1.15|p50|c2", 1.15, 1.50, 2.00, 0.50, -0.08, 2, "score"),
        ("低赔1.4-1.8|腿1.15|p55", 1.15, 1.40, 1.80, 0.55, -0.08, 1, "score"),
        ("低赔1.4-1.8|腿1.15|p55|c2", 1.15, 1.40, 1.80, 0.55, -0.08, 2, "score"),
        ("低赔1.5-2.0|腿1.15|p50|EV-05", 1.15, 1.50, 2.00, 0.50, -0.05, 1, "score"),
        ("降赔1.6-2.2|腿1.20|p45|EV-05", 1.20, 1.60, 2.20, 0.45, -0.05, 1, "score"),
    ]
    for name, lmin, lo, hi, pm, em, cap, rk in low_specs:
        r = {"p_min": pm, "ev_min": em, "ticket_odds_min": lo, "ticket_odds_max": hi, "cap": cap, "ranking": rk}
        res = run_rule(books_by_leg[lmin], r, days_all)
        print(fmt_row(f"{name:28s}", res))

    # 4. 按命中率梯队在 Dev 上搜一遍（防过拟合：同时打印 Dev 与盲测 26/27）
    print("\n=== 四、按 Dev 命中率梯队优选 (Dev周均>=0.50, 严格Dev选档冻结看26/27) ===")
    scan_rows = []
    for lmin in (1.25, 1.20, 1.15):
        bks = books_by_leg[lmin]
        dev_bks = {dt: d for dt, d in bks.items() if d["season"].iloc[0] in base.DEV_SEASONS}
        g_rows = [
            {"p_min": pm, "ev_min": em, "ticket_odds_min": lo, "ticket_odds_max": hi, "cap": cap, "ranking": rk}
            for pm in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
            for em in (-0.10, -0.08, -0.06, -0.04, -0.02)
            for lo, hi in ((1.40, 1.85), (1.50, 2.00), (1.60, 2.15), (1.70, 2.30), (1.80, 2.40), (1.80, 2.60), (2.00, 2.70))
            for cap in (1, 2)
            for rk in ("score", "p_hit", "ev")
        ]
        gdf = pd.DataFrame(g_rows)
        for rk, r_sub in gdf.groupby("ranking", sort=False):
            r_sub = r_sub.reset_index(drop=True)
            n_r = len(r_sub)
            bets = np.zeros(n_r, dtype=int)
            hits = np.zeros(n_r, dtype=int)
            sum_o = np.zeros(n_r, dtype=float)
            sum_p = np.zeros(n_r, dtype=float)
            for pairs in dev_bks.values():
                mask = base.tk.pick_grid(pairs, r_sub, rk)
                bets += mask.sum(axis=1)
                hits += mask @ pairs["hit"].to_numpy(dtype=int)
                sum_o += mask @ pairs["odds"].to_numpy(dtype=float)
                sum_p += mask @ pairs["profit"].to_numpy(dtype=float)
            r_sub = r_sub.assign(
                leg_min=lmin,
                bets=bets,
                bpw=bets / dev_weeks,
                hit_rate=np.where(bets > 0, hits / np.maximum(bets, 1), np.nan),
                avg_odds=np.where(bets > 0, sum_o / np.maximum(bets, 1), np.nan),
                roi=np.where(bets > 0, sum_p / np.maximum(bets, 1), np.nan),
                profit=sum_p,
            )
            scan_rows.append(r_sub[r_sub["bpw"] >= 0.50])
    all_scan = pd.concat(scan_rows, ignore_index=True)

    for bname, h_lo, h_hi in [
        ("命中45-50%", 0.45, 0.50),
        ("命中50-55%", 0.50, 0.55),
        ("命中55-60%", 0.55, 0.60),
        ("命中60-65%", 0.60, 0.65),
        ("命中65%+",   0.65, 1.00),
    ]:
        elig = all_scan[all_scan["hit_rate"].between(h_lo, h_hi)]
        if len(elig) == 0:
            print(f"{bname} | 无达标组合")
            continue
        # 分别看 cap=1 最优 ROI 和 cap=2 最优 ROI
        for cap_v in (1, 2):
            sub_c = elig[elig["cap"] == cap_v]
            if len(sub_c) == 0:
                continue
            top = sub_c.sort_values(["roi", "bets"], ascending=[False, False]).iloc[0]
            rule = {
                "p_min": float(top["p_min"]),
                "ev_min": float(top["ev_min"]),
                "ticket_odds_min": float(top["ticket_odds_min"]),
                "ticket_odds_max": float(top["ticket_odds_max"]),
                "cap": int(top["cap"]),
                "ranking": str(top["ranking"]),
            }
            lmin = float(top["leg_min"])
            res = run_rule(books_by_leg[lmin], rule, days_all)
            desc = f"{bname}|c{cap_v}|腿{lmin:.2f}|[{rule['ticket_odds_min']:.2f},{rule['ticket_odds_max']:.2f}]|p{rule['p_min']:.2f}|EV{rule['ev_min']:+.2f}|{rule['ranking']}"
            print(fmt_row(desc, res))


if __name__ == "__main__":
    main()
