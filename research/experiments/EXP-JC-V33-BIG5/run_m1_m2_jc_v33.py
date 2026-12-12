"""M1 (五大) + M2 (竞彩实际开售的5个非五大联赛: 英冠/葡超/荷甲/德乙/法乙) 分域底座与联合 2 串 1 验证。
严格遵守：19:00真早盘、R5+(真实每队每季已赛>=4场)、只读主库、严格因果月度滚动、cap=1零重叠。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
ECO_DIR = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO"
for _p in (str(EXP_DIR), str(ECO_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
import run_jc_v33_ww_explore as exp
import explore_cap_and_low_odds as ex_cap
import margin_model as mm
from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve


def load_team_played_min_all_leagues() -> pd.DataFrame:
    """从只读主库 fixtures 计算 M1+M2 全部 12 联赛每场比赛前的两队最小已赛场次（严格因果）。"""
    ids = tuple(FIVEDOLLAR_LEAGUES.values())
    marks = ",".join("?" * len(ids))
    sql = f"""
        SELECT fixture_id, league_id, season, kickoff_utc, home_id, away_id, home_goals, away_goals
        FROM fixtures
        WHERE league_id IN ({marks})
          AND season IN ('22/23','23/24','24/25','25/26','26/27')
          AND kickoff_utc IS NOT NULL
    """
    with open_readonly_db(DB) as conn:
        fx = pd.read_sql_query(sql, conn, params=ids)
    fx["ko_ts"] = pd.to_datetime(fx["kickoff_utc"], format="mixed", utc=True)
    fx = fx.sort_values(["league_id", "season", "ko_ts", "fixture_id"], kind="mergesort").reset_index(drop=True)

    played_min = np.zeros(len(fx), dtype=np.int32)
    counts: dict[tuple[int, str, int], int] = {}
    for idx, row in enumerate(fx.itertuples(index=False)):
        kh = (int(row.league_id), str(row.season), int(row.home_id))
        ka = (int(row.league_id), str(row.season), int(row.away_id))
        ch = counts.get(kh, 0)
        ca = counts.get(ka, 0)
        played_min[idx] = min(ch, ca)
        # 仅已完赛场次计入后续已赛数
        if pd.notna(row.home_goals) and pd.notna(row.away_goals):
            counts[kh] = ch + 1
            counts[ka] = ca + 1
    return pd.DataFrame({
        "main_fixture_id": fx["fixture_id"].astype(np.int64),
        "team_played_min": played_min,
    }).drop_duplicates("main_fixture_id")


def build_m2_prior_and_features(m2: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为 M2 构造 Prior_V2 (AH+GL+DC 与 1X2 功率去水对数融合) 及 19:00 早盘市场+Elo 特征矩阵。"""
    # 1. 1X2 power devig -> 7-class Skellam
    p3_early = mm.devig(mm.quotes(m2, "ww"), power=True)
    p7_1x2, lam_1x2 = mm.price_anchor(p3_early)

    # 2. AH + Total -> (lh, la) -> Dixon-Coles 7-class
    tmp = pd.DataFrame({
        "line": m2["ww_ah_line"].to_numpy(dtype=float),
        "hk_odds": m2["ww_ah_h"].to_numpy(dtype=float) - 1.0,
        "opp_hk_odds": m2["ww_ah_a"].to_numpy(dtype=float) - 1.0,
        "gl_line": m2["ww_total_line"].to_numpy(dtype=float),
        "gl_hk_odds": m2["ww_total_o"].to_numpy(dtype=float) - 1.0,
        "gl_opp_hk_odds": m2["ww_total_u"].to_numpy(dtype=float) - 1.0,
        "prior_lh": lam_1x2[:, 0],
        "prior_la": lam_1x2[:, 1],
    })
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(tmp)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)

    valid_ahgl = np.isfinite(p7_ahgl_dc).all(axis=1)
    prior_v2 = p7_1x2.copy()
    prior_v2[valid_ahgl] = base.blend_log_probs([p7_ahgl_dc[valid_ahgl], p7_1x2[valid_ahgl]])

    # 3. 19:00 早盘特征（全量 M2 零泄漏可用）
    p3_open = mm.devig(mm.quotes(m2, "ww_open"), power=True)
    ah_o_h = m2["ww_ah_h"].to_numpy(dtype=float)
    ah_o_a = m2["ww_ah_a"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ah_p_h = (1.0 / ah_o_h) / (1.0 / ah_o_h + 1.0 / ah_o_a)
        gl_o = m2["ww_total_o"].to_numpy(dtype=float)
        gl_u = m2["ww_total_u"].to_numpy(dtype=float)
        gl_p_o = (1.0 / gl_o) / (1.0 / gl_o + 1.0 / gl_u)

    ah_line = m2["ww_ah_line"].to_numpy(dtype=float)
    ah_open_line = m2["ww_open_ah_line"].to_numpy(dtype=float)
    gl_line = m2["ww_total_line"].to_numpy(dtype=float)
    gl_open_line = m2["ww_open_total_line"].to_numpy(dtype=float)
    elo_diff = m2["club_elo_diff"].to_numpy(dtype=float) / 400.0

    X = np.column_stack([
        ah_line,
        ah_p_h - 0.5,
        gl_line,
        gl_p_o - 0.5,
        p3_early[:, 0],
        p3_early[:, 1],
        p3_early[:, 0] - p3_open[:, 0],
        p3_early[:, 1] - p3_open[:, 1],
        ah_line - ah_open_line,
        gl_line - gl_open_line,
        elo_diff,
        np.isfinite(elo_diff).astype(float),
    ]).astype(np.float32)

    return prior_v2, lh_mkt, la_mkt, X


def fit_m2_rolling_linear(m2: pd.DataFrame, prior_v2: np.ndarray, X: np.ndarray, l2_list=(0.80, 1.20, 2.00)) -> dict[str, np.ndarray]:
    """严格因果按销售月滚动训练 M2 分域结构化线性残差模型。"""
    ko_ts = pd.to_datetime(m2["kickoff_utc"], format="mixed", utc=True)
    ko_ns = ko_ts.astype("int64").to_numpy()
    ready_ns = (ko_ts + pd.Timedelta(hours=3)).astype("int64").to_numpy()
    window = pd.to_datetime(m2["decision_date"]).dt.strftime("%Y-%m").to_numpy()
    y = (m2["home_goals"] - m2["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    logp = np.log(np.clip(prior_v2, 1e-12, 1.0))

    # 相对时间权重（按天数折算轮次，约每7天1轮）
    rel_round = (ko_ns - ko_ns.min()) / (7.0 * 86400.0 * 1e9)

    eval_mask = m2["season"].isin((*base.DEV_SEASONS, base.REF_SEASON)).to_numpy()
    windows = sorted(np.unique(window[eval_mask]).tolist())
    out = {f"M2_lin_l2_{int(round(l2*100)):03d}": prior_v2.copy() for l2 in l2_list}

    for wid in windows:
        start_ns = int(pd.Timestamp(f"{wid}-01", tz="UTC").value)
        va_idx = np.flatnonzero(window == wid)
        tr_idx = np.flatnonzero(ready_ns < start_ns)
        if len(va_idx) == 0 or len(tr_idx) < 200:
            continue
        assert int(ready_ns[tr_idx].max()) < start_ns
        assert int(ko_ns[va_idx].min()) >= start_ns

        ref_r = float(rel_round[tr_idx].max()) + 1.0
        sw = compute_time_weights(rel_round[tr_idx], ref_round=ref_r, decay=base.DECAY)
        X_tr, X_va = base.standardize_train_valid(X[tr_idx], X[va_idx])
        for l2 in l2_list:
            tag = f"M2_lin_l2_{int(round(l2*100)):03d}"
            out[tag][va_idx] = base.fit_structured_linear(logp[tr_idx], X_tr, y[tr_idx], sw, logp[va_idx], X_va, l2=l2)
    return out


def ll7(p7: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p7[np.arange(len(y)), y], 1e-12, 1.0))))


def build_legs_with_domain(frame: pd.DataFrame, p7_col: str, lh_col: str, la_col: str, leg_min_odds: float) -> pd.DataFrame:
    df = ex_cap.build_legs(frame, p7_col, lh_col, la_col, leg_min_odds)
    dom_map = dict(zip(frame["main_fixture_id"].to_numpy(np.int64), frame["domain"].to_numpy()))
    df["domain"] = df["main_fixture_id"].map(dom_map)
    return df


def pair_days_with_domain(candidates: pd.DataFrame, min_total_odds: float = 1.80) -> dict[str, pd.DataFrame]:
    books = {}
    source = candidates.sort_values(["match_id", "option"], kind="stable")
    for date, day in source.groupby("decision_date", sort=True):
        if len(day) < 2:
            continue
        a, b = np.triu_indices(len(day), k=1)
        fixture = day.main_fixture_id.to_numpy(np.int64)
        odds = day.odds.to_numpy()
        prob = day.probability.to_numpy()
        dom = day.domain.to_numpy()
        totals = odds[a] * odds[b]
        p_hit = prob[a] * prob[b]
        ev = totals * p_hit - 1.0
        keep = (fixture[a] != fixture[b]) & (totals >= min_total_odds) & (p_hit >= 0.28) & (ev >= -0.12)
        if not keep.any():
            continue
        a, b, totals, p_hit, ev = a[keep], b[keep], totals[keep], p_hit[keep], ev[keep]
        hit = day.hit.to_numpy()[a] & day.hit.to_numpy()[b]
        d1, d2 = dom[a], dom[b]
        combo = np.where((d1 == "M1") & (d2 == "M1"), "M1+M1", np.where((d1 == "M2") & (d2 == "M2"), "M2+M2", "M1+M2"))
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
            "combo": combo,
        })
    return books


def eval_with_breakdown(books: dict[str, pd.DataFrame], rule: dict, days_df: pd.DataFrame) -> tuple[dict[str, dict], pd.DataFrame]:
    rows = []
    for date, pairs in books.items():
        mask = ex_cap.pick_one_rule(pairs, rule)
        if mask.any():
            rows.append(pairs.loc[mask, ["season", "odds", "p_hit", "ev", "hit", "profit", "combo"]].assign(decision_date=date))
    ledger = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["season", "decision_date", "odds", "p_hit", "ev", "hit", "profit", "combo"]
    )
    out = {}
    for scope in ("Dev", "23/24", "24/25", "25/26", "26/27"):
        sub = ledger[base.tk.scope_mask(ledger["season"], scope)] if len(ledger) else ledger
        dsub = days_df[base.tk.scope_mask(days_df["season"], scope)]
        bets = len(sub)
        weeks = max(int(dsub["week"].nunique()), 1)
        if bets == 0:
            out[scope] = {"bets": 0, "bpw": 0.0, "hit_rate": np.nan, "avg_odds": np.nan,
                          "profit": 0.0, "dd": 0.0, "roi": np.nan, "ls_b": 0, "ls_d": 0, "worst_day": 0.0}
            continue
        daily = sub.groupby("decision_date", sort=True)["profit"].sum().to_numpy(dtype=float)
        profit = float(daily.sum())
        breaks = np.r_[-1, np.flatnonzero(daily >= -1e-12), len(daily)]
        out[scope] = {
            "bets": bets, "bpw": bets / weeks, "hit_rate": float(sub["hit"].mean()),
            "avg_odds": float(sub["odds"].mean()), "profit": profit,
            "dd": float(drawdown_curve(daily).max(initial=0.0)), "roi": profit / bets,
            "ls_b": abl.longest_losing_bets(sub["hit"].to_numpy(dtype=bool)),
            "ls_d": int((np.diff(breaks) - 1).max(initial=0)), "worst_day": float(daily.min()),
        }
    return out, ledger


def main() -> None:
    t0 = time.time()
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    eligible = (
        jc_raw.main_fixture_id.notna()
        & jc_raw.domain.isin(("M1", "M2"))
        & ~jc_raw.early_excluded.fillna(True)
        & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate
        & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    jc = jc_raw.loc[eligible].copy()
    jc["main_fixture_id"] = jc["main_fixture_id"].astype(np.int64)
    jc["match_id"] = jc["match_id"].astype(np.int64)

    # 合并真实每队每季已赛数 (R5+)
    tpm = load_team_played_min_all_leagues()
    jc = jc.merge(tpm, on="main_fixture_id", how="left")

    # 1. M1 接入已验证的 V2_lin_l2_120 OOF
    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner")
    m1_map = m1_map.rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "p7_v2"})

    # 2. M2 分域拟合 Prior_V2 + 线性残差 (含德乙共5个竞彩实际开售联赛)
    m2 = jc[jc["domain"] == "M2"].copy().reset_index(drop=True)
    prior_v2_m2, lh_m2, la_m2, X_m2 = build_m2_prior_and_features(m2)
    m2_preds = fit_m2_rolling_linear(m2, prior_v2_m2, X_m2, l2_list=(0.80, 1.20, 2.00))
    m2["Prior_V2"] = list(prior_v2_m2)
    m2["v2_lh"] = lh_m2
    m2["v2_la"] = la_m2
    for k, arr in m2_preds.items():
        m2[k] = list(arr)

    # 对照 EXP-JC-v32-FULL-ECO 的 A_calibrated / C_domain
    eco_oof = pd.read_parquet(ECO_DIR / "outputs/jc_model_oof.parquet")[["main_fixture_id", "A_calibrated", "C_domain"]]
    m2_cmp = m2.merge(eco_oof, on="main_fixture_id", how="left")
    y_m2 = (m2_cmp["home_goals"] - m2_cmp["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    s_m2 = m2_cmp["season"].to_numpy()
    print(f"=== 一、M2 (5个竞彩实开联赛: 英冠/葡超/荷甲/德乙/法乙, 合格总场次={len(m2)}) 分季 7档 LogLoss ===")
    print(pd.crosstab(m2["league_name"], m2["season"], margins=True))
    print("\n模型 | 23/24 | 24/25 | 25/26 | Dev汇总 | 26/27")
    for mcol in ("A_calibrated", "C_domain", "Prior_V2", "M2_lin_l2_080", "M2_lin_l2_120", "M2_lin_l2_200"):
        valid = m2_cmp[mcol].notna().to_numpy()
        p7 = np.stack(m2_cmp.loc[valid, mcol].to_numpy())
        yv = y_m2[valid]
        sv = s_m2[valid]
        s_lls = [f"{ll7(p7[sv == s], yv[sv == s]):.5f}" for s in ("23/24", "24/25", "25/26")]
        dev_m = np.isin(sv, base.DEV_SEASONS)
        oos_m = sv == base.REF_SEASON
        print(f"{mcol:14s} | {' | '.join(s_lls)} | {ll7(p7[dev_m], yv[dev_m]):.5f} | {ll7(p7[oos_m], yv[oos_m]):.5f}")

    # 3. 拼合 M1 (V2_lin_l2_120) + M2 (选用 M2_lin_l2_120，同时对照 Prior_V2)
    m1_part = jc[jc["domain"] == "M1"].merge(m1_map, on="main_fixture_id", how="inner")
    m2_part = m2.copy()
    m2_part["p7_v2"] = m2_part["M2_lin_l2_120"]

    keep_cols = [
        "match_id", "main_fixture_id", "season", "domain", "league_name", "decision_date",
        "home_goals", "away_goals", "goal_line", "team_played_min",
        "cutoff_had_h", "cutoff_had_d", "cutoff_had_a",
        "cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a",
        "v2_lh", "v2_la", "p7_v2",
    ]
    joint = pd.concat([m1_part[keep_cols], m2_part[keep_cols]], ignore_index=True)
    joint = joint[joint["season"].isin((*base.DEV_SEASONS, base.REF_SEASON))].reset_index(drop=True)
    joint_r5 = abl.apply_round_guard(joint, 5).reset_index(drop=True)

    print(f"\n[R5+ 对齐场次] M1={int((joint_r5['domain']=='M1').sum())}, M2={int((joint_r5['domain']=='M2').sum())}, 合计={len(joint_r5)} (耗时 {time.time()-t0:.1f}s)")

    days_all = joint[["decision_date", "season"]].drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    rules = [
        ("现役偏稳(腿>=1.25,[1.80,3.50],cap1)", 1.25, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 3.50, "cap": 1, "ranking": "p_hit", "max_daily": None}),
        ("稳胆配价值(腿>=1.15,[2.00,2.70],cap1)", 1.15, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": None}),
        ("稳胆配价值+日限2单", 1.15, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": 2}),
        ("稳胆配价值+日限3单", 1.15, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": 3}),
        ("现役偏稳+日限3单", 1.25, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 3.50, "cap": 1, "ranking": "p_hit", "max_daily": 3}),
    ]

    print("\n=== 二、M1单独 vs M2单独 vs M1+M2联合 2 串 1 对比 (R5+, cap=1) ===")
    for pool_name, sub_frame in [
        ("M1单独", joint_r5[joint_r5["domain"] == "M1"].reset_index(drop=True)),
        ("M2单独", joint_r5[joint_r5["domain"] == "M2"].reset_index(drop=True)),
        ("M1+M2联合", joint_r5),
    ]:
        print(f"\n--- 池子: {pool_name} ({len(sub_frame)}场) ---")
        cache_books = {}
        for rname, lmin, rule in rules:
            if pool_name != "M1+M2联合" and rule["max_daily"] is not None:
                continue
            if lmin not in cache_books:
                lgs = build_legs_with_domain(sub_frame, "p7_v2", "v2_lh", "v2_la", lmin)
                cache_books[lmin] = pair_days_with_domain(lgs, min_total_odds=1.80)
            res, ledger = eval_with_breakdown(cache_books[lmin], rule, days_all)
            print(ex_cap.fmt_row(f"{rname:34s}", res))
            if pool_name == "M1+M2联合" and rule["max_daily"] is None:
                dev_l = ledger[ledger["season"].isin(base.DEV_SEASONS)]
                oos_l = ledger[ledger["season"] == base.REF_SEASON]
                parts = []
                for cb in ("M1+M1", "M1+M2", "M2+M2"):
                    g = dev_l[dev_l["combo"] == cb]
                    go = oos_l[oos_l["combo"] == cb]
                    if len(g):
                        parts.append(f"{cb}: Dev {len(g)}注/{g['hit'].mean()*100:.1f}%/{g['profit'].sum():+.2f}(ROI {g['profit'].mean()*100:+.1f}%) | 26/27 {len(go)}注/{go['profit'].sum():+.2f}")
                print("    结构拆解 -> " + "  ||  ".join(parts))


if __name__ == "__main__":
    main()
