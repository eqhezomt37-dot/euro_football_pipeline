"""离线只读重建竞彩 JC-V3.3 (Rule B) 与外盘 ww (改良 2) 历史逐单底稿及对账报告。

严格复用离线缓存与线上 predict_addons.py 规则引擎，不修改任何数据库或冻结模型包。
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
CODE_DIR = ROOT / "code"
V33_DIR = ROOT / "research" / "experiments" / "EXP-V33-C0-C1"
for _p in (str(EXP_DIR), str(ROOT), str(CODE_DIR), str(V33_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_ww_and_template14 as t14
import run_clean_b365_dedup as clean
import run_jc_v33_ablation as abl
import run_jc_v33_big5 as base
import run_jc_v33_ww_explore as exp
from core.common import open_readonly_db
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve
from model.pipelines import predict_addons as pa

JC_PARQUET_PATH = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "jc.parquet"
OUT_DIR = EXP_DIR / "outputs" / "ledgers"
JC_LEDGER_PATH = OUT_DIR / "jc_rule_b_ledger.csv"
WW_LEDGER_PATH = OUT_DIR / "ww_win_dd_ledger.csv"
REPORT_PATH = OUT_DIR / "report.md"

L2_GRID = (0.60, 1.20, 2.00)
DEV_SEASONS = ("23/24", "24/25", "25/26")
REF_SEASON = "26/27"
ALL_SEASONS = (*DEV_SEASONS, REF_SEASON)
DEV_ACTIVE_WEEKS = 113

_WDATA: dict = {}


def init_w(payload: dict) -> None:
    base.set_below_normal_priority()
    _WDATA.clear()
    _WDATA.update(payload)


def solve_lin_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    d = _WDATA
    start_ns = d["win_start"][wid]
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}
    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    logp_tr = d["logp_v2"][tr_idx]
    logp_va = d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    ref_round = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_round, decay=base.DECAY)
    X_tr, X_va = base.standardize_train_valid(d["X"][tr_idx], d["X"][va_idx])

    preds = {}
    for l2 in L2_GRID:
        tag = f"V2_lin_l2_{int(round(l2 * 100)):03d}"
        preds[tag] = base.fit_structured_linear(logp_tr, X_tr, y_tr, sw, logp_va, X_va, l2=l2)
    return wid, va_idx, preds


def compute_metrics(df_sub: pd.DataFrame, *, hit_col: str, odds_col: str, pnl_col: str, date_col: str, weeks: int | None = None) -> dict:
    n = len(df_sub)
    if n == 0:
        return {
            "bets": 0, "bpw": 0.0 if weeks else np.nan, "hit_rate": np.nan, "avg_odds": np.nan,
            "pnl": 0.0, "dd": 0.0, "roi": np.nan, "lsb": 0, "lsd": 0,
        }
    hits = df_sub[hit_col].to_numpy(dtype=bool)
    odds = df_sub[odds_col].to_numpy(dtype=float)
    pnls = df_sub[pnl_col].to_numpy(dtype=float)
    daily = df_sub.groupby(date_col, sort=True)[pnl_col].sum().to_numpy(dtype=float)
    return {
        "bets": n,
        "bpw": n / weeks if weeks else np.nan,
        "hit_rate": float(hits.mean()),
        "avg_odds": float(odds.mean()),
        "pnl": float(pnls.sum()),
        "dd": float(drawdown_curve(daily).max(initial=0.0)),
        "roi": float(pnls.mean()),
        "lsb": int(abl.longest_losing_bets(hits)),
        "lsd": int(t14.longest_losing_days(daily)),
    }


def _leg_hit(opt: str, gl: int | None, gd: int) -> bool:
    gl_i = int(gl or 0)
    if opt == "had_h":
        return gd > 0
    if opt == "had_a":
        return gd < 0
    if opt == "hhad_h":
        return (gd + gl_i) > 0
    if opt == "hhad_a":
        return (gd + gl_i) < 0
    if opt == "double_draw":
        return gd == 0 or (gd + gl_i) == 0
    raise ValueError(f"未知竞彩选项: {opt}")


def load_fixtures_meta() -> dict[int, dict]:
    """只读加载主库 fixtures 队名与比分元数据，供底稿展示使用。"""
    with open_readonly_db(base.MAIN_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT fixture_id, home_team, away_team, home_goals, away_goals FROM fixtures"
        ).fetchall()
    return {
        int(fid): {
            "home_team": str(h or ""),
            "away_team": str(a or ""),
            "home_goals": None if hg is None else int(hg),
            "away_goals": None if ag is None else int(ag),
        }
        for fid, h, a, hg, ag in rows
    }


def build_jc_ledger(
    df: pd.DataFrame,
    p7_col: str,
    jc_source: pd.DataFrame,
    fixtures_meta: dict[int, dict],
    *,
    use_unrounded_rule_b: bool = False,
) -> pd.DataFrame:
    """按销售日分组，调用线上 build_jc_parlays_rule_b 重建竞彩 2 串 1 逐注底稿。"""
    take_cols = [c for c in ("match_id", "team_played_min", "league", "kickoff_utc", p7_col) if c in df.columns]
    merged = jc_source.merge(
        df[take_cols],
        left_on="main_fixture_id",
        right_on="match_id",
        how="inner",
        suffixes=("_jc", ""),
    )
    merged = merged.loc[merged["season"].isin(ALL_SEASONS)].copy()
    merged = abl.apply_round_guard(merged, 5).reset_index(drop=True)

    rows_out: list[dict] = []
    for sdate, grp in merged.groupby("decision_date", sort=True):
        season = str(grp["season"].iloc[0])
        meta_by_id: dict[str, dict] = {}
        cands: list[dict] = []
        for r in grp.itertuples(index=False):
            p7 = getattr(r, p7_col)
            if p7 is None or not np.isfinite(p7).all():
                continue
            mid_str = str(int(r.main_fixture_id))
            ko_utc = str(getattr(r, "kickoff_utc", "") or "")
            ko_bjt = ""
            if ko_utc:
                ko_bjt = (pd.Timestamp(ko_utc).tz_convert("Asia/Shanghai")).isoformat(timespec="minutes")
            had_h = None if pd.isna(r.cutoff_had_h) else float(r.cutoff_had_h)
            had_d = None if pd.isna(r.cutoff_had_d) else float(r.cutoff_had_d)
            had_a = None if pd.isna(r.cutoff_had_a) else float(r.cutoff_had_a)
            hhad_h = None if pd.isna(r.cutoff_hhad_h) else float(r.cutoff_hhad_h)
            hhad_d = None if pd.isna(r.cutoff_hhad_d) else float(r.cutoff_hhad_d)
            hhad_a = None if pd.isna(r.cutoff_hhad_a) else float(r.cutoff_hhad_a)
            gl = None if pd.isna(r.goal_line) else float(r.goal_line)
            hg = int(r.home_goals)
            ag = int(r.away_goals)
            fm = fixtures_meta.get(int(r.main_fixture_id), {})
            league = str(getattr(r, "league", "") or getattr(r, "league_name", "") or "")
            home = str(getattr(r, "home_team", "") or getattr(r, "home_team_jc", "") or fm.get("home_team", "") or "")
            away = str(getattr(r, "away_team", "") or getattr(r, "away_team_jc", "") or fm.get("away_team", "") or "")
            cands.append({
                "match_id": mid_str,
                "match_num_str": str(getattr(r, "match_num_str", "") or ""),
                "league": league,
                "round_no": int(r.team_played_min) + 1,
                "kickoff_utc": ko_utc,
                "kickoff_bjt": ko_bjt,
                "home_team": home,
                "away_team": away,
                "p7": list(p7),
                "had_h": had_h, "had_d": had_d, "had_a": had_a,
                "hhad_goal_line": gl,
                "hhad_h": hhad_h, "hhad_d": hhad_d, "hhad_a": hhad_a,
            })
            meta_by_id[mid_str] = {"hg": hg, "ag": ag, "gd": hg - ag}

        if not use_unrounded_rule_b:
            parlays = pa.build_jc_parlays_rule_b(cands)
        else:
            # 对照离线未四舍五入浮点版（tickets.py 口径）
            legs_u = []
            for m in cands:
                p7 = np.asarray(m["p7"], dtype=float)
                ph, pa_ = float(p7[4:].sum()), float(p7[:3].sum())
                gl = m["hhad_goal_line"]
                gl_int = int(round(gl)) if gl is not None else None
                opts = []
                if m["had_h"] and m["had_h"] >= 1.25:
                    opts.append(("had_h", "主胜", ph, m["had_h"], None))
                if m["had_a"] and m["had_a"] >= 1.25:
                    opts.append(("had_a", "客胜", pa_, m["had_a"], None))
                if gl_int is not None and abs(gl_int) == 1:
                    if gl_int == -1:
                        p_hh_h, p_hh_a, p_dd, dd_lbl = float(p7[5:].sum()), float(p7[:4].sum()), float(p7[3] + p7[4]), "主双平(平/让平)"
                    else:
                        p_hh_h, p_hh_a, p_dd, dd_lbl = float(p7[3:].sum()), float(p7[:2].sum()), float(p7[3] + p7[2]), "客双平(平/让平)"
                    if m["hhad_h"] and m["hhad_h"] >= 1.25:
                        opts.append(("hhad_h", f"让胜({gl_int:+d})", p_hh_h, m["hhad_h"], gl_int))
                    if m["hhad_a"] and m["hhad_a"] >= 1.25:
                        opts.append(("hhad_a", f"让负({gl_int:+d})", p_hh_a, m["hhad_a"], gl_int))
                    if m["had_d"] and m["hhad_d"] and m["had_d"] > 1.0 and m["hhad_d"] > 1.0:
                        o_dd = 1.0 / (1.0 / m["had_d"] + 1.0 / m["hhad_d"])
                        if o_dd >= 1.25:
                            opts.append(("double_draw", dd_lbl, p_dd, o_dd, gl_int))
                for oc, lb, pr, od, glv in opts:
                    legs_u.append({**m, "option": oc, "label": lb, "prob": pr, "odds": od, "goal_line": glv})
            pairs_u = []
            for i in range(len(legs_u)):
                for j in range(i + 1, len(legs_u)):
                    a, b = legs_u[i], legs_u[j]
                    if a["match_id"] == b["match_id"]:
                        continue
                    to = a["odds"] * b["odds"]
                    if not (2.00 <= to <= 2.70):
                        continue
                    phit = a["prob"] * b["prob"]
                    ev = phit * to - 1.0
                    if phit < 0.35 or ev < -0.08:
                        continue
                    pairs_u.append({
                        "pair_id": f"{a['match_id']}:{a['option']}+{b['match_id']}:{b['option']}",
                        "legs": [a, b], "combined_odds": to, "p_hit": phit, "ev": ev,
                    })
            pairs_u.sort(key=lambda x: (-x["p_hit"], -x["ev"], x["pair_id"]))
            parlays, used = [], {}
            for pr in pairs_u:
                m1, m2 = pr["legs"][0]["match_id"], pr["legs"][1]["match_id"]
                if used.get(m1, 0) >= 1 or used.get(m2, 0) >= 1:
                    continue
                parlays.append(pr)
                used[m1] = used.get(m1, 0) + 1
                used[m2] = used.get(m2, 0) + 1

        for pr in parlays:
            l1, l2 = pr["legs"][0], pr["legs"][1]
            m1, m2 = meta_by_id[l1["match_id"]], meta_by_id[l2["match_id"]]
            h1 = _leg_hit(l1["option"], l1.get("goal_line"), m1["gd"])
            h2 = _leg_hit(l2["option"], l2.get("goal_line"), m2["gd"])
            hit = h1 and h2
            tot_o = float(pr["combined_odds"])
            pnl = round(tot_o - 1.0, 4) if hit else -1.0
            rows_out.append({
                "season": season,
                "sales_date": str(sdate),
                "pair_id": pr["pair_id"],
                "leg1_match_id": int(l1["match_id"]),
                "leg1_league": l1["league"],
                "leg1_home_team": l1["home_team"],
                "leg1_away_team": l1["away_team"],
                "leg1_option": l1["option"],
                "leg1_label": l1["label"],
                "leg1_goal_line": l1.get("goal_line", ""),
                "leg1_odds_1900": round(float(l1["odds"]), 3),
                "leg1_prob": round(float(l1["prob"]), 4),
                "leg1_score": f"{m1['hg']}:{m1['ag']}",
                "leg1_hit": int(h1),
                "leg2_match_id": int(l2["match_id"]),
                "leg2_league": l2["league"],
                "leg2_home_team": l2["home_team"],
                "leg2_away_team": l2["away_team"],
                "leg2_option": l2["option"],
                "leg2_label": l2["label"],
                "leg2_goal_line": l2.get("goal_line", ""),
                "leg2_odds_1900": round(float(l2["odds"]), 3),
                "leg2_prob": round(float(l2["prob"]), 4),
                "leg2_score": f"{m2['hg']}:{m2['ag']}",
                "leg2_hit": int(h2),
                "combined_odds": round(tot_o, 3),
                "p_hit": round(float(pr["p_hit"]), 4),
                "ev": round(float(pr["ev"]), 4),
                "ticket_hit": int(hit),
                "pnl_u": pnl,
            })

    return pd.DataFrame(rows_out)


def build_ww_ledger(
    ww_r5: pd.DataFrame,
    v33_early_ids: set[str],
    fixtures_meta: dict[int, dict],
    *,
    dd_max_haircut: float = -0.06,
    use_est_odds_for_display: bool = False,
) -> pd.DataFrame:
    """按线上 select_ww_win_dd_v2 口径重建外盘 ww 胜/双平改良 2 逐单底稿。"""
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(ww_r5)
    bjt = pd.to_datetime(ww_r5["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_dates = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    ko_bjt_str = bjt.dt.strftime("%Y-%m-%dT%H:%M").to_numpy()

    meta_by_id: dict[str, dict] = {}
    cands: list[dict] = []
    for i, r in enumerate(ww_r5.itertuples(index=False)):
        mid_str = str(int(r.match_id))
        p7 = r.V2_ens_l2_120
        if p7 is None or not np.isfinite(p7).all():
            continue
        oh, od, oa = float(r.b365_1900_h), float(r.b365_1900_d), float(r.b365_1900_a)
        if not (np.isfinite(oh) and np.isfinite(od) and np.isfinite(oa)):
            continue
        fm = fixtures_meta.get(int(r.match_id), {})
        hg_v = fm.get("home_goals")
        ag_v = fm.get("away_goals")
        score_s = f"{hg_v}:{ag_v}" if (hg_v is not None and ag_v is not None) else f"gd={int(r.gd):+d}"
        cands.append({
            "match_id": mid_str,
            "league": str(getattr(r, "league", "") or ""),
            "round_no": int(r.team_played_min) + 1,
            "kickoff_utc": str(r.kickoff_utc),
            "kickoff_bjt": str(ko_bjt_str[i]),
            "home_team": str(getattr(r, "home_team", "") or fm.get("home_team", "") or ""),
            "away_team": str(getattr(r, "away_team", "") or fm.get("away_team", "") or ""),
            "ah_line": float(r.line),
            "lh_mkt": float(lh_mkt[i]) if np.isfinite(lh_mkt[i]) else None,
            "la_mkt": float(la_mkt[i]) if np.isfinite(la_mkt[i]) else None,
            "b365_h": oh, "b365_d": od, "b365_a": oa,
            "p7": list(p7),
        })
        meta_by_id[mid_str] = {
            "season": str(r.season_short),
            "sales_date": str(sales_dates[i]),
            "gd": int(r.gd),
            "full_score": score_s,
            "in_v33": mid_str in v33_early_ids,
        }

    if not use_est_odds_for_display:
        picks = pa.select_ww_win_dd_v2(
            cands,
            v33_early_main_ids=v33_early_ids,
            dd_max_haircut=dd_max_haircut,
        )
    else:
        # 对照：双平直接按估算赔率 R_eh_cons (R_1x2 - 2.5%) 展示与结算，且不启用 dd_max_haircut
        picks = pa.select_ww_win_dd_v2(
            cands,
            v33_early_main_ids=v33_early_ids,
            dd_max_haircut=-999.0,
        )
        # 补回因 o_dd_disp < 1.45 被挡的边缘双平单：手动按 est 口径检查
        picked_ids = {p["match_id"] for p in picks}
        for m in cands:
            if m["match_id"] in picked_ids or m["round_no"] < 5:
                continue
            ah_abs = abs(m["ah_line"])
            if ah_abs > 1.25 + 1e-6 or m["lh_mkt"] is None or m["la_mkt"] is None:
                continue
            oh, od, oa = m["b365_h"], m["b365_d"], m["b365_a"]
            p7 = np.asarray(m["p7"], dtype=float)
            p7_mkt = pa.lambdas_to_7probs(np.array([m["lh_mkt"]]), np.array([m["la_mkt"]]), rho=0.0)[0]
            r_b36 = 1.0 / (1.0 / oh + 1.0 / od + 1.0 / oa)
            r_eh_cons = float(np.clip(r_b36 - 0.025, 0.89, 0.945))
            is_ah0 = ah_abs < 1e-6
            best = None
            dirs = []
            if m["ah_line"] < -1e-6 or is_ah0:
                dirs.append(("dd_home", "[平手] 主双平" if is_ah0 else "主双平", float(p7[3] + p7[4]), float(np.clip(p7_mkt[4], 0.05, 0.45))))
            if m["ah_line"] > 1e-6 or is_ah0:
                dirs.append(("dd_away", "[平手] 客双平" if is_ah0 else "客双平", float(p7[3] + p7[2]), float(np.clip(p7_mkt[2], 0.05, 0.45))))
            for oc, lbl, p_dd, p_mw in dirs:
                o_eh = r_eh_cons / p_mw
                o_est = 1.0 / (1.0 / od + 1.0 / o_eh)
                ev_est = p_dd * o_est - 1.0
                if 1.45 <= o_est <= 2.20 and p_dd >= 0.58 and ev_est >= 0.0:
                    cand = {
                        "match_id": m["match_id"], "league": m["league"], "kickoff_bjt": m["kickoff_bjt"],
                        "home_team": m["home_team"], "away_team": m["away_team"], "ah_line": m["ah_line"],
                        "option": oc, "kind": "双平", "label": lbl, "prob": round(p_dd, 4),
                        "display_odds": round(o_est, 3), "est_odds": round(o_est, 3),
                        "odds_source": "bet365_eh_cons_est", "ev_trigger": round(ev_est, 4),
                    }
                    if best is None or cand["ev_trigger"] > best["ev_trigger"]:
                        best = cand
            if best is not None:
                picks.append(best)

    rows_out: list[dict] = []
    for p in picks:
        meta = meta_by_id[p["match_id"]]
        gd = meta["gd"]
        opt = p["option"]
        won = (
            (opt == "win_home" and gd > 0)
            or (opt == "win_away" and gd < 0)
            or (opt == "dd_home" and gd in (0, 1))
            or (opt == "dd_away" and gd in (0, -1))
        )
        disp_o = float(p["est_odds"] if use_est_odds_for_display else p["display_odds"])
        est_o = float(p["est_odds"])
        pnl_disp = round(disp_o - 1.0, 4) if won else -1.0
        pnl_est = round(est_o - 1.0, 4) if won else -1.0
        rows_out.append({
            "season": meta["season"],
            "sales_date": meta["sales_date"],
            "match_id": int(p["match_id"]),
            "league": p["league"],
            "kickoff_bjt": p["kickoff_bjt"],
            "home_team": p["home_team"],
            "away_team": p["away_team"],
            "ah_line": p["ah_line"],
            "kind": p["kind"],
            "option": opt,
            "label": p["label"],
            "prob": float(p["prob"]),
            "display_odds": disp_o,
            "est_odds": est_o,
            "odds_source": p["odds_source"],
            "ev_trigger": float(p["ev_trigger"]),
            "full_score": meta["full_score"],
            "result": "won" if won else "lost",
            "hit": int(won),
            "pnl_u": pnl_disp,
            "pnl_u_est": pnl_est,
            "in_v33_early_main": int(meta["in_v33"]),
        })
    out_df = pd.DataFrame(rows_out)
    if len(out_df):
        out_df = out_df.sort_values(["sales_date", "kickoff_bjt", "match_id"], kind="stable").reset_index(drop=True)
    return out_df


def fmt_md_table(df_ledger: pd.DataFrame, *, hit_col: str, odds_col: str, pnl_col: str, date_col: str) -> list[str]:
    lines = [
        "| 口径 | 注数 | 周均 | 命中率 | 均赔 | 实盘 PnL | 日级最大回撤 | ROI | 最长连黑单 | 最长连亏日 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, sub, wks in (
        ("23/24", df_ledger[df_ledger["season"] == "23/24"], None),
        ("24/25", df_ledger[df_ledger["season"] == "24/25"], None),
        ("25/26", df_ledger[df_ledger["season"] == "25/26"], None),
        (f"Dev 合计 ({DEV_ACTIVE_WEEKS}周)", df_ledger[df_ledger["season"].isin(DEV_SEASONS)], DEV_ACTIVE_WEEKS),
        ("26/27 (参考)", df_ledger[df_ledger["season"] == REF_SEASON], None),
    ):
        m = compute_metrics(sub, hit_col=hit_col, odds_col=odds_col, pnl_col=pnl_col, date_col=date_col, weeks=wks)
        bpw = f"{m['bpw']:.2f}" if np.isfinite(m["bpw"]) else "-"
        hr = f"{m['hit_rate']*100:.1f}%" if np.isfinite(m["hit_rate"]) else "-"
        ao = f"{m['avg_odds']:.3f}" if np.isfinite(m["avg_odds"]) else "-"
        roi = f"{m['roi']*100:+.2f}%" if np.isfinite(m["roi"]) else "-"
        lines.append(
            f"| {label} | {m['bets']} | {bpw} | {hr} | {ao} | {m['pnl']:+.2f}u | {m['dd']:.2f}u | {roi} | {m['lsb']} | {m['lsd']} |"
        )
    return lines


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[0/5] 加载离线缓存与竞彩 jc.parquet（只读）...", flush=True)

    df, ww_cols = exp.load_or_build_explore_base(refresh=False)
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(df)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(df)
    prior_v2 = base.blend_log_probs([p7_ahgl_dc, p7_cons])

    eval_mask = df["season_short"].isin(ALL_SEASONS)
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in windows}
    win_indices = {w: df.index[df["window"] == w].to_numpy() for w in windows}
    model_names = [f"V2_lin_l2_{int(round(l2 * 100)):03d}" for l2 in L2_GRID]

    print(f"[1/5] 启动 36 窗严格因果 OOF（L2=0.6/1.2/2.0，共 {len(windows)} 窗），耗时 {time.monotonic()-t0:.1f}s", flush=True)
    payload = {
        "logp_v2": np.log(np.clip(prior_v2, 1e-12, 1.0)),
        "y": df["label7"].to_numpy(dtype=int),
        "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
        "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
        "rel_round": df["rel_round"].to_numpy(dtype=float),
        "win_start": win_start,
        "win_indices": win_indices,
        "X": df[ww_cols].to_numpy(dtype=np.float32),
    }
    oof_store = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}
    ordered = sorted(windows, key=lambda w: int((df["ready_ns"].to_numpy() < win_start[w]).sum()), reverse=True)
    done_w = 0
    with ProcessPoolExecutor(max_workers=base.MAX_WORKERS, initializer=init_w, initargs=(payload,)) as ex:
        futs = [ex.submit(solve_lin_window, w) for w in ordered]
        for fut in as_completed(futs):
            wid, va_idx, preds = fut.result()
            for m, arr in preds.items():
                oof_store[m][va_idx] = arr
            done_w += 1
            if done_w % 9 == 0 or done_w == len(ordered):
                elapsed = time.monotonic() - t0
                print(f"  [OOF {done_w}/{len(ordered)}] 窗口完成，累计耗时 {elapsed:.1f}s", flush=True)

    for m in model_names:
        df[m] = list(oof_store[m])
    lin_avg = (oof_store["V2_lin_l2_060"] + oof_store["V2_lin_l2_120"] + oof_store["V2_lin_l2_200"]) / 3.0
    df["lin_avg_06_12_20"] = list(lin_avg)
    print(f"[2/5] 竞彩 lin_avg_06_12_20 OOF 完成，耗时 {time.monotonic()-t0:.1f}s；开始审计 jc.parquet 与重建 2 串 1 底稿", flush=True)

    # 审计 jc.parquet 五大 M1 缺价场次及原因
    jc_raw = pd.read_parquet(JC_PARQUET_PATH)
    jc_m1 = jc_raw.loc[jc_raw["domain"] == "M1"].copy()
    jc_m1["main_fixture_id_num"] = pd.to_numeric(jc_m1["main_fixture_id"], errors="coerce").astype("Int64")
    big5_ids = set(df.loc[df["season_short"].isin(ALL_SEASONS), "match_id"].astype(np.int64).tolist())
    jc_m1_big5 = jc_m1.loc[jc_m1["main_fixture_id_num"].isin(big5_ids)].copy()
    jc_m1_big5["main_fixture_id"] = jc_m1_big5["main_fixture_id_num"].astype(np.int64)

    had_ok = (
        jc_m1_big5[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a"]]
        .apply(pd.to_numeric, errors="coerce")
        .gt(1.0)
        .all(axis=1)
    )
    hhad_ok = (
        jc_m1_big5[["cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]]
        .apply(pd.to_numeric, errors="coerce")
        .gt(1.0)
        .all(axis=1)
        & jc_m1_big5["goal_line"].notna()
    )
    any_quote_ok = had_ok | hhad_ok

    def _miss_reason(r) -> str:
        reasons = []
        if bool(r.is_cancel):
            reasons.append("is_cancel(赛事取消)")
        if bool(r.early_excluded):
            reasons.append("early_excluded(开球早于19:15或晚于停售)")
        if bool(r.sale_weekday_mismatch):
            reasons.append("sale_weekday_mismatch(销售日星期不一致)")
        if bool(r.bridge_duplicate):
            reasons.append("bridge_duplicate(撤票重售桥接重复)")
        if not reasons:
            reasons.append("no_pre1900_jc_quote(19:00前无有效HAD/HHAD历史报价)")
        return ";".join(reasons)

    missing_df = jc_m1_big5.loc[~any_quote_ok].copy()
    missing_reason_counts = missing_df.apply(_miss_reason, axis=1).value_counts().to_dict() if len(missing_df) else {}
    partial_missing_had = int((~had_ok & hhad_ok).sum())
    partial_missing_hhad = int((had_ok & ~hhad_ok).sum())

    # 有效可参与 19:00 算票的五大 M1 场次
    jc_valid = jc_m1_big5.loc[
        any_quote_ok
        & ~jc_m1_big5["is_cancel"].fillna(False)
        & ~jc_m1_big5["early_excluded"].fillna(False)
        & ~jc_m1_big5["sale_weekday_mismatch"].fillna(False)
        & ~jc_m1_big5["bridge_duplicate"].fillna(False)
    ].drop_duplicates("main_fixture_id").copy()

    fixtures_meta = load_fixtures_meta()
    jc_ledger = build_jc_ledger(df, "lin_avg_06_12_20", jc_valid, fixtures_meta, use_unrounded_rule_b=False)
    jc_ledger.to_csv(JC_LEDGER_PATH, index=False, encoding="utf-8-sig")

    # 对照实验：未四舍五入浮点版 vs 线上四舍五入版，以及单 L2=1.20 vs lin_avg_06_12_20，以及旧 v31 OOF 场次子集
    jc_ledger_unrounded = build_jc_ledger(df, "lin_avg_06_12_20", jc_valid, fixtures_meta, use_unrounded_rule_b=True)
    jc_ledger_l2_120 = build_jc_ledger(df, "V2_lin_l2_120", jc_valid, fixtures_meta, use_unrounded_rule_b=False)
    v31 = pd.read_parquet(base.V31_OOF_PATH).copy()
    v31["main_fixture_id"] = pd.to_numeric(v31["main_fixture_id"], errors="coerce").astype("Int64")
    v31_valid = v31.dropna(subset=["main_fixture_id"]).copy()
    v31_valid["main_fixture_id"] = v31_valid["main_fixture_id"].astype(np.int64)
    v31_valid = v31_valid.drop_duplicates("main_fixture_id")
    jc_ledger_v31_linavg = build_jc_ledger(df, "lin_avg_06_12_20", v31_valid, fixtures_meta, use_unrounded_rule_b=False)
    jc_ledger_v31_l2_120 = build_jc_ledger(df, "V2_lin_l2_120", v31_valid, fixtures_meta, use_unrounded_rule_b=False)

    print(f"[3/5] 竞彩 2 串 1 底稿已写入（{len(jc_ledger)} 注），耗时 {time.monotonic()-t0:.1f}s；开始重建 ww 改良 2 底稿", flush=True)

    # Part 2: ww 胜/双平改良 2
    v33_all_mids, v33_ah_mids = clean.load_v33_early_main_picks()
    v33_all_str = {str(x) for x in v33_all_mids}
    oof_ww = pd.read_parquet(exp.OOF_OUT_PATH)
    ww_eval = df.merge(oof_ww[["match_id", "V2_ens_l2_120"]], on="match_id", how="inner")
    ww_r5 = abl.apply_round_guard(ww_eval, 5).reset_index(drop=True)

    # 主底稿：严格线上 select_ww_win_dd_v2（含 dd_max_haircut=-0.06、bet365_eh_calibrated、V3.3 早盘主推去重）
    ww_prod = build_ww_ledger(ww_r5, v33_all_str, fixtures_meta, dd_max_haircut=-0.06, use_est_odds_for_display=False)
    ww_prod.to_csv(WW_LEDGER_PATH, index=False, encoding="utf-8-sig")

    # 对照组：
    # 1) 不启用 dd_max_haircut 但仍按 bet365_eh_calibrated 结算
    ww_no_haircut_cal = build_ww_ledger(ww_r5, v33_all_str, fixtures_meta, dd_max_haircut=-999.0, use_est_odds_for_display=False)
    # 2) 原 scan_split_ev_and_odds 口径：不启用 dd_max_haircut 且双平按 R_eh_cons 估算赔率结算
    ww_est_no_haircut = build_ww_ledger(ww_r5, v33_all_str, fixtures_meta, dd_max_haircut=-999.0, use_est_odds_for_display=True)
    # 3) 未去重 V3.3 早盘主推（线上含折价保护）
    ww_nodedup_prod = build_ww_ledger(ww_r5, set(), fixtures_meta, dd_max_haircut=-0.06, use_est_odds_for_display=False)
    # 4) 未去重 V3.3 早盘主推（未含折价保护 + R_eh_cons 估算赔率）
    ww_nodedup_est = build_ww_ledger(ww_r5, set(), fixtures_meta, dd_max_haircut=-999.0, use_est_odds_for_display=True)

    print(f"[4/5] ww 改良 2 底稿已写入（{len(ww_prod)} 单），耗时 {time.monotonic()-t0:.1f}s；生成对账报告", flush=True)

    # Part 3: 生成 report.md
    jc_dev_m = compute_metrics(jc_ledger[jc_ledger["season"].isin(DEV_SEASONS)], hit_col="ticket_hit", odds_col="combined_odds", pnl_col="pnl_u", date_col="sales_date", weeks=DEV_ACTIVE_WEEKS)
    jc_oos_m = compute_metrics(jc_ledger[jc_ledger["season"] == REF_SEASON], hit_col="ticket_hit", odds_col="combined_odds", pnl_col="pnl_u", date_col="sales_date")
    ww_dev_m = compute_metrics(ww_prod[ww_prod["season"].isin(DEV_SEASONS)], hit_col="hit", odds_col="display_odds", pnl_col="pnl_u", date_col="sales_date", weeks=DEV_ACTIVE_WEEKS)
    ww_oos_m = compute_metrics(ww_prod[ww_prod["season"] == REF_SEASON], hit_col="hit", odds_col="display_odds", pnl_col="pnl_u", date_col="sales_date")

    def _brief(df_x: pd.DataFrame, hit_c: str, odds_c: str, pnl_c: str) -> str:
        dm = compute_metrics(df_x[df_x["season"].isin(DEV_SEASONS)], hit_col=hit_c, odds_col=odds_c, pnl_col=pnl_c, date_col="sales_date", weeks=DEV_ACTIVE_WEEKS)
        om = compute_metrics(df_x[df_x["season"] == REF_SEASON], hit_col=hit_c, odds_col=odds_c, pnl_col=pnl_c, date_col="sales_date")
        hr = f"{dm['hit_rate']*100:.1f}%" if np.isfinite(dm["hit_rate"]) else "-"
        return f"Dev {dm['bets']} 笔 / 命中 {hr} / 均赔 {dm['avg_odds']:.3f} / PnL {dm['pnl']:+.2f}u (DD {dm['dd']:.2f}u) | 26/27 {om['bets']} 笔 / PnL {om['pnl']:+.2f}u"

    rep: list[str] = [
        "# 竞彩 JC-V3.3 (Rule B) 与外盘 ww (改良 2) 历史逐单底稿对账报告",
        "",
        "## 一、竞彩 JC-V3.3 2 串 1（`lin_avg_06_12_20` + `build_jc_parlays_rule_b`）",
        "",
        f"- 逐注底稿：`jc_rule_b_ledger.csv`（共 {len(jc_ledger)} 注，覆盖 23/24–26/27 四个赛季，`utf-8-sig` 编码）。",
        "- 口径：五大 M1、销售日 19:00 前最后可用报价（`jc.parquet`）、36 窗严格因果 OOF `lin_avg_06_12_20`（L2=0.6/1.2/2.0 等权概率均值）、线上 `build_jc_parlays_rule_b`（`R5+`, `cap=1`, 单腿 `>=1.25`, 总赔 `[2.00, 2.70]`, `p>=0.35`, `EV>=-0.08`, 按 `p_hit` 降序）。",
        "",
        *fmt_md_table(jc_ledger, hit_col="ticket_hit", odds_col="combined_odds", pnl_col="pnl_u", date_col="sales_date"),
        "",
        "### 1.1 `jc.parquet` 匹配五大但缺有效 19:00 报价场次统计",
        "",
        f"- `jc.parquet` 中 `domain=='M1'` 总行数：{len(jc_m1)}；与 `big5_jc_base_cache`（23/24–26/27）成功按 `main_fixture_id` 匹配：{len(jc_m1_big5)} 场。",
        f"- 有效进入 19:00 算票池（有有效 HAD 或 HHAD 19:00 报价且未取消/未早于 19:15/无星期冲突/无重复桥接）：{len(jc_valid)} 场（其中仅缺 HAD 19:00 报价 {partial_missing_had} 场，仅缺 HHAD 19:00 报价 {partial_missing_hhad} 场）。",
        f"- 匹配五大但完全缺少有效 19:00 报价（HAD 与 HHAD 均无有效 19:00 报价）：**{len(missing_df)} 场**，原因拆分：",
    ]
    if missing_reason_counts:
        for reason, cnt in missing_reason_counts.items():
            rep.append(f"  - `{reason}`：{cnt} 场")
    else:
        rep.append("  - 无缺价场次（0 场）")

    rep.extend([
        "",
        "### 1.2 与历史记录（Dev 97 注 / `+15.78u` / `26/27` 10 注 `+2.72u`）对账",
        "",
        f"- 本次重建（`jc.parquet` + `lin_avg_06_12_20` + 线上 `build_jc_parlays_rule_b`）：{_brief(jc_ledger, 'ticket_hit', 'combined_odds', 'pnl_u')}",
        f"- 对照 1（`jc.parquet` + `lin_avg_06_12_20` + 未四舍五入浮点版）：{_brief(jc_ledger_unrounded, 'ticket_hit', 'combined_odds', 'pnl_u')}",
        f"- 对照 2（`jc.parquet` + 单档 `V2_lin_l2_120` + 线上版）：{_brief(jc_ledger_l2_120, 'ticket_hit', 'combined_odds', 'pnl_u')}",
        f"- 对照 3（旧 `v31 oof_probs.parquet` 4,516 场子集 + `lin_avg_06_12_20` + 线上版）：{_brief(jc_ledger_v31_linavg, 'ticket_hit', 'combined_odds', 'pnl_u')}",
        f"- 对照 4（旧 `v31 oof_probs.parquet` 4,516 场子集 + 单档 `V2_lin_l2_120` + 线上版）：{_brief(jc_ledger_v31_l2_120, 'ticket_hit', 'combined_odds', 'pnl_u')}",
        "",
        "## 二、外盘 `ww` 胜/双平改良 2（`V2_ens_l2_120` + `select_ww_win_dd_v2`）",
        "",
        f"- 逐单底稿：`ww_win_dd_ledger.csv`（共 {len(ww_prod)} 单，覆盖 23/24–26/27 四个赛季，`utf-8-sig` 编码）。",
        f"- 口径：`ww_explore_oof.parquet` 的 `V2_ens_l2_120` 36 窗 OOF + 现役 V3.3 C1 双 seed 36 窗早盘主推去重集合（{len(v33_all_mids)} 场）+ 线上 `select_ww_win_dd_v2`（胜单去重 V3.3 早盘、双平按 `bet365_eh_calibrated` 即 `R_1x2 - 4.5%` 展示并启用 `dd_max_haircut=-0.06` 与展示赔率 `>=1.45` 折价保护）。",
        "",
        *fmt_md_table(ww_prod, hit_col="hit", odds_col="display_odds", pnl_col="pnl_u", date_col="sales_date"),
        "",
        "### 2.1 与历史记录（Dev 258 单 / `70.2%` / `+13.40u` / `26/27` 24 单 `+5.12u`）及消融口径对账",
        "",
        f"- 主底稿（线上 `select_ww_win_dd_v2`：含 `dd_max_haircut=-0.06`、`bet365_eh_calibrated` 结算、V3.3 早盘去重）：{_brief(ww_prod, 'hit', 'display_odds', 'pnl_u')}（Dev 双平 {int((ww_prod['season'].isin(DEV_SEASONS) & (ww_prod['kind']=='双平')).sum())} / 胜负 {int((ww_prod['season'].isin(DEV_SEASONS) & (ww_prod['kind']=='胜负')).sum())}）",
        f"- 主底稿同批单若改按 `R_eh_cons` 估算赔率结算 PnL：{_brief(ww_prod, 'hit', 'est_odds', 'pnl_u_est')}",
        f"- 对照 A（关闭 `dd_max_haircut`，仍按 `bet365_eh_calibrated` 展示门禁与结算，V3.3 去重）：{_brief(ww_no_haircut_cal, 'hit', 'display_odds', 'pnl_u')}",
        f"- 对照 B（关闭 `dd_max_haircut` 且双平直接按 `R_eh_cons` 估算赔率与门禁，V3.3 去重，复现 `scan_split_ev_and_odds.py` 改良 2）：{_brief(ww_est_no_haircut, 'hit', 'est_odds', 'pnl_u_est')}（Dev 双平 {int((ww_est_no_haircut['season'].isin(DEV_SEASONS) & (ww_est_no_haircut['kind']=='双平')).sum())} / 胜负 {int((ww_est_no_haircut['season'].isin(DEV_SEASONS) & (ww_est_no_haircut['kind']=='胜负')).sum())}）",
        f"- 对照 C（未去重 V3.3 早盘主推，线上含折价保护与 `bet365_eh_calibrated`）：{_brief(ww_nodedup_prod, 'hit', 'display_odds', 'pnl_u')}",
        f"- 对照 D（未去重 V3.3 早盘主推，关闭折价保护 + `R_eh_cons` 估算赔率）：{_brief(ww_nodedup_est, 'hit', 'est_odds', 'pnl_u_est')}",
        "",
    ])

    REPORT_PATH.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"[5/5] 全部底稿与报告生成完成，总耗时 {time.monotonic()-t0:.1f}s", flush=True)
    print(f"JC Dev={jc_dev_m['bets']}注/{jc_dev_m['pnl']:+.2f}u, 26/27={jc_oos_m['bets']}注/{jc_oos_m['pnl']:+.2f}u", flush=True)
    print(f"WW Dev={ww_dev_m['bets']}单/{ww_dev_m['pnl']:+.2f}u, 26/27={ww_oos_m['bets']}单/{ww_oos_m['pnl']:+.2f}u", flush=True)


if __name__ == "__main__":
    main()
