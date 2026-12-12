"""EXP-ZC-V33 主线 C：传统足彩 任 9 换芯复验（Arm 0 老基线 vs Arm 1 新外盘先验 vs Arm 2 JC-V3.3 M1 换芯）。

严格遵守：
1. 全程只读数据库（open_ro_sqlite），不写主库与体彩库；
2. 严守截售前零泄漏（所有概率、外盘快照与 B0 历史特征严格早于 sale_end_time）；
3. 默认主表采用不含派奖基础奖金 + 自稀释机构账本 J/(L+n)，并列报告 Shadow / 自稀释 / 5万封顶 / 去Top1-2-5 / N_conc / Block-t。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JC_DIR = ROOT / "research/experiments/EXP-JC-V33-BIG5"
for _p in (str(EXP_DIR), str(JC_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zc_engine as eng
import run_jc_v33_big5 as jc_base
import run_jc_v33_ww_explore as jc_exp
from model.core.antisym import compute_time_weights

LOTTERY_DB = ROOT / "data/jingcai_lottery.sqlite3"
MAIN_DB = ROOT / "data/europe_football.sqlite3"
ZC_PARQUET = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/zc.parquet"
OLD_OOF_PARQUET = ROOT / "research/experiments/EXP-JC-v1/outputs/oof_probs.parquet"
M1_OOF_CACHE = EXP_DIR / "m1_v2_lin_l2_120_oof.parquet"

RJ9_BUDGETS = (128, 256, 512, 1024, 2048)


def load_or_train_m1_v2_lin120() -> pd.DataFrame:
    """单进程快速训练并缓存 M1 五大联赛 36 窗严格因果 V2_lin_l2_120 OOF（约 2 秒）。"""
    if M1_OOF_CACHE.is_file():
        return pd.read_parquet(M1_OOF_CACHE)

    t0 = time.time()
    df, ww_cols = jc_exp.load_or_build_explore_base()
    lh_mkt, la_mkt = jc_exp.solve_ah_gl_lambdas(df)
    p7_ahgl_dc = jc_exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = jc_exp.build_multi_1x2_consensus(df)
    prior_v2 = jc_base.blend_log_probs([p7_ahgl_dc, p7_cons])

    eval_mask = df["season_short"].isin((*jc_base.DEV_SEASONS, jc_base.REF_SEASON))
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())

    logp_v2 = np.log(np.clip(prior_v2, 1e-12, 1.0))
    y_all = df["label7"].to_numpy(dtype=int)
    ready_ns = df["ready_ns"].to_numpy(dtype=np.int64)
    ko_ns = df["ko_ns"].to_numpy(dtype=np.int64)
    rel_round = df["rel_round"].to_numpy(dtype=float)
    X_all = df[ww_cols].to_numpy(dtype=np.float32)

    oof_p7 = np.full((len(df), 7), np.nan, dtype=float)
    for w in windows:
        start_ns = int(pd.Timestamp(f"{w}-01", tz="UTC").value)
        va_idx = df.index[df["window"] == w].to_numpy()
        tr_idx = np.flatnonzero(ready_ns < start_ns)
        if len(va_idx) == 0 or len(tr_idx) < 300:
            continue
        assert int(ready_ns[tr_idx].max()) < start_ns
        assert int(ko_ns[va_idx].min()) >= start_ns
        ref_round = float(rel_round[tr_idx].max()) + 1.0
        sw = compute_time_weights(rel_round[tr_idx], ref_round=ref_round, decay=jc_base.DECAY)
        X_tr, X_va = jc_base.standardize_train_valid(X_all[tr_idx], X_all[va_idx])
        oof_p7[va_idx] = jc_base.fit_structured_linear(
            logp_v2[tr_idx], X_tr, y_all[tr_idx], sw, logp_v2[va_idx], X_va, l2=1.20
        )

    valid = np.isfinite(oof_p7).all(axis=1)
    cutoff_col = "cutoff_1900_utc" if "cutoff_1900_utc" in df.columns else "kickoff_utc"
    sub = df.loc[valid, ["match_id", "season_short", "kickoff_utc", cutoff_col]].copy()
    sub["match_id"] = sub["match_id"].astype(np.int64)
    # 缺失 cutoff_1900_utc 时保守回退至 kickoff_utc（确保不早报截点）
    c_utc = pd.to_datetime(sub[cutoff_col], utc=True, errors="coerce")
    k_utc = pd.to_datetime(sub["kickoff_utc"], utc=True, errors="coerce")
    sub["m1_cutoff_utc"] = c_utc.fillna(k_utc)
    p7_v = oof_p7[valid]
    pr_v = prior_v2[valid]
    sub["p_h"] = p7_v[:, 4:].sum(axis=1)
    sub["p_d"] = p7_v[:, 3]
    sub["p_a"] = p7_v[:, :3].sum(axis=1)
    sub["pr_h"] = pr_v[:, 4:].sum(axis=1)
    sub["pr_d"] = pr_v[:, 3]
    sub["pr_a"] = pr_v[:, :3].sum(axis=1)
    sub.to_parquet(M1_OOF_CACHE, index=False)
    print(f"[M1 V2_lin_l2_120 OOF 生成完成] {len(sub)} 场, 耗时={time.time()-t0:.2f}s", flush=True)
    return sub


def _team_key(value: object) -> str:
    return "".join(str(value or "").split())


def load_lottery_and_indexes():
    """只读加载 833 期足彩开奖数据、场次、主任历史 HAD 与旧外盘历史。"""
    t0 = time.time()
    lottery = eng.open_ro_sqlite(LOTTERY_DB)
    main = eng.open_ro_sqlite(MAIN_DB)
    try:
        issues = [dict(r) for r in lottery.execute("SELECT * FROM zc_issues ORDER BY draw_num").fetchall()]
        matches = [dict(r) for r in lottery.execute("SELECT * FROM zc_issue_matches ORDER BY draw_num, match_num").fetchall()]
        bridges = lottery.execute(
            "SELECT source_key, main_fixture_id FROM lottery_fixture_bridge WHERE source_type='zc'"
        ).fetchall()
        bridge_map = {str(r["source_key"]): int(r["main_fixture_id"]) for r in bridges}

        jc_matches = lottery.execute(
            "SELECT match_id, match_date, home_team, home_team_all, away_team, away_team_all FROM jc_matches"
        ).fetchall()
        jc_odds_rows = lottery.execute(
            "SELECT match_id, update_time_bjt, seq_idx, h, d, a FROM jc_odds_history WHERE pool_code='HAD'"
        ).fetchall()
        jc_odds: dict[int, list] = {}
        for r in jc_odds_rows:
            jc_odds.setdefault(int(r["match_id"]), []).append(dict(r))
        jc_index: dict[tuple[bool, tuple[str, str]], list[dict]] = {}
        for r in jc_matches:
            rd = dict(r)
            for exact in (True, False):
                h = rd["home_team_all"] if exact else rd["home_team"]
                a = rd["away_team_all"] if exact else rd["away_team"]
                k = (_team_key(h), _team_key(a))
                if all(k):
                    jc_index.setdefault((exact, k), []).append(rd)

        needed_fids = sorted(set(bridge_map.values()))
        ww_hist: dict[int, list[dict]] = {}
        for i in range(0, len(needed_fids), 800):
            chunk = needed_fids[i : i + 800]
            ph = ",".join("?" for _ in chunk)
            rows = main.execute(
                f"SELECT fixture_id, ticks_json FROM fixture_odds_history WHERE market='1x2' AND fixture_id IN ({ph})",
                chunk,
            ).fetchall()
            for r in rows:
                try:
                    ticks = json.loads(r["ticks_json"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    ticks = []
                ww_hist.setdefault(int(r["fixture_id"]), []).extend(ticks)
    finally:
        lottery.close()
        main.close()

    old_oof_idx: dict[int, list[tuple]] = {}
    if OLD_OOF_PARQUET.is_file():
        old_df = pd.read_parquet(OLD_OOF_PARQUET)
        for row in old_df.itertuples(index=False):
            try:
                fid = int(row.main_fixture_id)
                co = eng._dt(row.cutoff_bjt)
                dist = np.asarray(row.M2_ww, dtype=float)
                if co is not None and dist.shape == (7,) and np.isfinite(dist).all() and dist.sum() > 0:
                    d = dist / dist.sum()
                    old_oof_idx.setdefault(fid, []).append((co, (float(d[4:].sum()), float(d[3]), float(d[:3].sum()))))
            except Exception:
                continue

    print(f"[只读加载完成] {len(issues)} 期 / {len(matches)} 场, 耗时={time.time()-t0:.2f}s", flush=True)
    return issues, matches, bridge_map, jc_index, jc_odds, ww_hist, old_oof_idx


def _best_jc_had(match: dict, jc_index: dict, jc_odds: dict, cutoff_bjt) -> tuple[float, float, float] | None:
    start = eng._dt(match.get("start_time"))
    if start is None or cutoff_bjt is None:
        return None
    for exact in (True, False):
        h = match["home_team_all"] if exact else match["home_team"]
        a = match["away_team_all"] if exact else match["away_team"]
        cands = jc_index.get((exact, (_team_key(h), _team_key(a))), [])
        dated = []
        for jc in cands:
            jd = eng._dt(jc["match_date"])
            if jd is not None and abs((jd.date() - start.date()).days) <= 2:
                dated.append((abs((jd.date() - start.date()).days), int(jc["match_id"])))
        for _, mid in sorted(dated):
            elig = []
            for odd in jc_odds.get(mid, []):
                t = eng._dt(odd["update_time_bjt"])
                p = eng.devig_1x2(odd["h"], odd["d"], odd["a"])
                if t is not None and t <= cutoff_bjt and p is not None:
                    elig.append((t, int(odd["seq_idx"] or 0), p))
            if elig:
                return max(elig, key=lambda x: (x[0], x[1]))[2]
    return None


def _best_ww_hist(ticks: list[dict], cutoff_utc) -> tuple[float, float, float] | None:
    best_t, best_p = None, None
    for tick in ticks:
        if tick.get("minute") is not None:
            continue
        rec = eng._dt(tick.get("recorded_at"), default_tz=timezone.utc)
        if rec is None:
            continue
        rec_u = rec.astimezone(timezone.utc)
        if rec_u <= cutoff_utc:
            p = eng.devig_1x2(tick.get("home"), tick.get("draw"), tick.get("away"))
            if p is not None and (best_t is None or rec_u > best_t):
                best_t, best_p = rec_u, p
    return best_p


def build_three_arms(
    issues: list[dict],
    matches: list[dict],
    bridge_map: dict[str, int],
    jc_index: dict,
    jc_odds: dict,
    ww_hist: dict,
    old_oof_idx: dict,
    m1_oof: pd.DataFrame,
) -> tuple[dict[str, dict[str, list[dict]]], dict[str, Any]]:
    """构造 Arm 0 / Arm 1 / Arm 2 的逐期 14 场概率表，并进行严格截售前零泄漏断言。"""
    t0 = time.time()
    zc_df = pd.read_parquet(ZC_PARQUET)
    zc_ext: dict[str, tuple[tuple[float, float, float] | None, str, int | None, Any]] = {}
    for row in zc_df.itertuples(index=False):
        sk = str(row.source_key)
        p_cons = eng.consensus_devig_1x2([
            (row.ww_h, row.ww_d, row.ww_a),
            (row.crown_h, row.crown_d, row.crown_a),
            (row.pinnacle_h, row.pinnacle_d, row.pinnacle_a),
        ])
        dom = str(row.domain) if pd.notna(row.domain) else "NONE"
        fid = int(row.main_fixture_id) if pd.notna(row.main_fixture_id) else None
        zc_ext[sk] = (p_cons, dom, fid, row.cutoff_utc)

    m1_map: dict[int, tuple[tuple[float, float, float], tuple[float, float, float], Any, str]] = {}
    for row in m1_oof.itertuples(index=False):
        m1_map[int(row.match_id)] = (
            (float(row.p_h), float(row.p_d), float(row.p_a)),
            (float(row.pr_h), float(row.pr_d), float(row.pr_a)),
            row.m1_cutoff_utc.to_pydatetime(),
            str(row.season_short),
        )

    issue_cutoffs = {str(i["draw_num"]): eng._dt(i.get("sale_end_time")) for i in issues}
    arms: dict[str, dict[str, list[dict]]] = {"arm0_old": {}, "arm1_prior": {}, "arm2_v33": {}}
    stats: dict[str, Any] = {
        "arm0_sources": {},
        "arm1_sources": {},
        "arm2_sources": {},
        "m1_v33_strict_hit": 0,
        "m1_v33_blocked_by_sale_end": 0,
        "m1_v33_eval_rows": [],
    }

    for m in matches:
        draw = str(m["draw_num"])
        sk = f"{draw}:{m['match_num']}"
        cutoff_bjt = issue_cutoffs.get(draw)
        cutoff_utc = cutoff_bjt.astimezone(timezone.utc) if cutoff_bjt is not None else None
        fid = bridge_map.get(sk)
        p_ext, dom, zc_fid, _ = zc_ext.get(sk, (None, "NONE", fid, None))
        if fid is None:
            fid = zc_fid

        p_jc = _best_jc_had(m, jc_index, jc_odds, cutoff_bjt) if cutoff_bjt is not None else None

        # Arm 0: 老 EXP-ZC-v2 供给链
        p0, s0 = None, "missing"
        if cutoff_bjt is not None:
            if fid is not None and fid in old_oof_idx:
                prior = [(t, p) for t, p in old_oof_idx[fid] if t <= cutoff_bjt]
                if prior:
                    p0, s0 = max(prior, key=lambda x: x[0])[1], "old_oof_m2_ww"
            if p0 is None and fid is not None and cutoff_utc is not None:
                p_ww = _best_ww_hist(ww_hist.get(fid, []), cutoff_utc)
                if p_ww is not None:
                    p0, s0 = p_ww, "old_ww_hist"
            if p0 is None and p_jc is not None:
                p0, s0 = p_jc, "jc_hist_had"

        # Arm 1: 新外盘多庄共识先验 -> jc_hist_had 兜底
        if p_ext is not None:
            p1, s1 = p_ext, f"ext_cons_{dom}"
        elif p_jc is not None:
            p1, s1 = p_jc, "jc_hist_had"
        else:
            p1, s1 = None, "missing"

        # Arm 2: M1 严格截售前 (m1_cutoff_utc <= sale_end_utc) 换 JC-V3.3 (V2_lin_l2_120)，其余完全等同 Arm 1
        p2, s2 = p1, s1
        if fid is not None and fid in m1_map and cutoff_utc is not None:
            p_v33, p_pr2, m1_co_utc, m1_season = m1_map[fid]
            if m1_co_utc <= cutoff_utc:
                assert m1_co_utc <= cutoff_utc, "零泄漏断言失败：M1 模型截点晚于足彩截售时间！"
                p2, s2 = p_v33, "m1_v33_lin120"
                stats["m1_v33_strict_hit"] += 1
                res = str(m.get("result") or "")
                if res in ("3", "1", "0") and p1 is not None:
                    stats["m1_v33_eval_rows"].append({
                        "draw_num": draw,
                        "season": m1_season,
                        "result": res,
                        "p0": p0,
                        "p1": p1,
                        "p2": p2,
                        "p_pr2": p_pr2,
                    })
            else:
                stats["m1_v33_blocked_by_sale_end"] += 1

        stats["arm0_sources"][s0] = stats["arm0_sources"].get(s0, 0) + 1
        stats["arm1_sources"][s1] = stats["arm1_sources"].get(s1, 0) + 1
        stats["arm2_sources"][s2] = stats["arm2_sources"].get(s2, 0) + 1

        for arm_name, p_val, src in (("arm0_old", p0, s0), ("arm1_prior", p1, s1), ("arm2_v33", p2, s2)):
            arms[arm_name].setdefault(draw, []).append({
                "match_num": int(m["match_num"]),
                "result": str(m.get("result") or ""),
                "domain": dom,
                "source": src,
                "probabilities": p_val,
            })

    print(f"[三组 Arm 概率构建完成] 耗时={time.time()-t0:.2f}s", flush=True)
    return arms, stats


def eval_arm_rj9(
    arm_name: str,
    issues: list[dict],
    by_draw: dict[str, list[dict]],
    known_rollover: dict[str, dict],
) -> dict[str, Any]:
    """运行单 Arm 的全套任 9（rect9 / T3 / T4）与因果 B0 避火锅动态定档。"""
    t0 = time.time()
    jc_base.set_below_normal_priority()
    ordered = sorted(issues, key=lambda x: eng.issue_sort_key(x["draw_num"]))
    b0_preds, b0_auc = eng.b0_predict_rj9_hotpot(ordered, by_draw, known_rollover)

    ledgers: dict[str, list[dict]] = {}
    for b in RJ9_BUDGETS:
        for var in ("rect9", "t3_same_cost", "t3_same_cap", "t4_same_cap"):
            ledgers[f"{b}:{var}"] = []

    for issue in ordered:
        draw = str(issue["draw_num"])
        games = by_draw.get(draw, [])
        avail = sum(g["probabilities"] is not None for g in games)
        if avail < 9:
            continue
        results_all = [g["result"] for g in games]
        kp = known_rollover[draw]["known_pool_yuan"]

        for b in RJ9_BUDGETS:
            rect = eng.solve9_rect(games, b)
            if rect is None:
                continue
            r_hits, _ = eng.count9([results_all[i] for i in rect["selected_indices"]], rect["selections"])
            row_r = eng.settle_dual_ledger_issue(issue, rect["stake_yuan"], rj9_hits=r_hits, prev_known_pool=kp)
            row_r["h0"] = rect["h0"]
            ledgers[f"{b}:rect9"].append(row_r)

            t3_cost = eng.solve9_top_m(games, b, selected_indices=rect["selected_indices"], target_tickets=rect["tickets_count"])
            t3c_hits = eng.settle_rj9_tickets([results_all[i] for i in t3_cost["selected_indices"]], t3_cost["tickets"])
            row_t3c = eng.settle_dual_ledger_issue(issue, t3_cost["stake_yuan"], rj9_hits=t3c_hits, prev_known_pool=kp)
            row_t3c["h0"] = t3_cost["h0"]
            ledgers[f"{b}:t3_same_cost"].append(row_t3c)

            t3_cap = eng.solve9_top_m(games, b, selected_indices=rect["selected_indices"], target_tickets=b // 2)
            t3p_hits = eng.settle_rj9_tickets([results_all[i] for i in t3_cap["selected_indices"]], t3_cap["tickets"])
            row_t3p = eng.settle_dual_ledger_issue(issue, t3_cap["stake_yuan"], rj9_hits=t3p_hits, prev_known_pool=kp)
            row_t3p["h0"] = t3_cap["h0"]
            ledgers[f"{b}:t3_same_cap"].append(row_t3p)

            t4 = eng.solve9_two_group_swap(games, b)
            t4_hits = eng.settle_rj9_two_group(results_all, t4)
            row_t4 = eng.settle_dual_ledger_issue(issue, t4["stake_yuan"], rj9_hits=t4_hits, prev_known_pool=kp)
            row_t4["h0"] = t4["h0"]
            ledgers[f"{b}:t4_same_cap"].append(row_t4)

    rect128 = {r["draw_num"]: r for r in ledgers["128:rect9"]}
    rect2048 = {r["draw_num"]: r for r in ledgers["2048:rect9"]}
    t3_128 = {r["draw_num"]: r for r in ledgers["128:t3_same_cost"]}
    t3_2048 = {r["draw_num"]: r for r in ledgers["2048:t3_same_cost"]}

    b0_ledgers: dict[str, list[dict]] = {
        "fixed_2048_rect": [],
        "b0_hotpot_128_vs_2048_rect": [],
        "b0_skip_hotpot_2048_rect": [],
        "fixed_2048_t3": [],
        "b0_hotpot_128_vs_2048_t3": [],
        "b0_skip_hotpot_2048_t3": [],
    }
    for issue in ordered:
        d = str(issue["draw_num"])
        pred = b0_preds[d]
        if not pred["causal_thresh_ready"] or d not in rect2048:
            continue
        hot = pred["is_hotpot_pred"]
        b0_ledgers["fixed_2048_rect"].append(rect2048[d])
        b0_ledgers["b0_hotpot_128_vs_2048_rect"].append(rect128[d] if hot else rect2048[d])
        if not hot:
            b0_ledgers["b0_skip_hotpot_2048_rect"].append(rect2048[d])
        b0_ledgers["fixed_2048_t3"].append(t3_2048[d])
        b0_ledgers["b0_hotpot_128_vs_2048_t3"].append(t3_128[d] if hot else t3_2048[d])
        if not hot:
            b0_ledgers["b0_skip_hotpot_2048_t3"].append(t3_2048[d])

    print(f"  [{arm_name}] 任 9 全套回测完成, 耗时={time.time()-t0:.2f}s", flush=True)
    return {
        "arm": arm_name,
        "b0_auc": b0_auc,
        "ledgers": ledgers,
        "b0_ledgers": b0_ledgers,
    }


def _split_filter(ledger: list[dict], issue_map: dict[str, dict], split: str) -> list[dict]:
    if split == "ALL":
        return ledger
    out = []
    for r in ledger:
        dt = str(issue_map[r["draw_num"]].get("draw_time") or "")
        sale = str(issue_map[r["draw_num"]].get("sale_end_time") or "")
        m = int(sale[5:7]) if len(sale) >= 7 and sale[5:7].isdigit() else 0
        if split == "H1_2022_2024" and dt < "2025-01-01":
            out.append(r)
        elif split == "H2_2025_2026" and dt >= "2025-01-01":
            out.append(r)
        elif split == "V33_ACTIVE_23_27" and dt >= "2023-08-01":
            out.append(r)
        elif split == "REGULAR_8_5M" and m not in (6, 7):
            out.append(r)
        elif split == "SUMMER_6_7M" and m in (6, 7):
            out.append(r)
    return out


def _fmt_pct(v: float | None) -> str:
    return f"{v*100:+.2f}%" if v is not None else "-"


def _fmt_rate(v: float | None) -> str:
    return f"{v*100:.2f}%" if v is not None else "-"


def main() -> None:
    t_all = time.time()
    jc_base.set_below_normal_priority()

    m1_oof = load_or_train_m1_v2_lin120()
    issues, matches, bridge_map, jc_index, jc_odds, ww_hist, old_oof_idx = load_lottery_and_indexes()
    issue_map = {str(i["draw_num"]): i for i in issues}
    known_rollover = eng.build_known_rollover_map(issues)

    arms, build_stats = build_three_arms(issues, matches, bridge_map, jc_index, jc_odds, ww_hist, old_oof_idx, m1_oof)

    ev_rows = build_stats["m1_v33_eval_rows"]
    res_idx = {"3": 0, "1": 1, "0": 2}
    print(f"\n=== 一、M1 换芯截售前覆盖与 1X2 概率质量体检 ===", flush=True)
    print(f"严格截售前换入 JC-V3.3 (V2_lin_l2_120) 场次: {build_stats['m1_v33_strict_hit']} 场"
          f"（因足彩截售早于19:00早盘而按零泄漏跳过: {build_stats['m1_v33_blocked_by_sale_end']} 场）", flush=True)
    ll1 = br1 = ll2 = br2 = 0.0
    if ev_rows:
        y_arr = np.array([res_idx[r["result"]] for r in ev_rows], dtype=int)
        p1_arr = np.array([r["p1"] for r in ev_rows], dtype=float)
        p2_arr = np.array([r["p2"] for r in ev_rows], dtype=float)
        ll1 = float(-np.mean(np.log(np.clip(p1_arr[np.arange(len(y_arr)), y_arr], 1e-12, 1.0))))
        ll2 = float(-np.mean(np.log(np.clip(p2_arr[np.arange(len(y_arr)), y_arr], 1e-12, 1.0))))
        onehot = np.eye(3)[y_arr]
        br1 = float(np.mean(np.sum((p1_arr - onehot) ** 2, axis=1)))
        br2 = float(np.mean(np.sum((p2_arr - onehot) ** 2, axis=1)))
        print(f"共同 M1 有效结算 {len(ev_rows)} 场: Arm1(外盘先验) 1X2 LogLoss={ll1:.5f} Brier={br1:.5f} | "
              f"Arm2(JC-V3.3) 1X2 LogLoss={ll2:.5f} Brier={br2:.5f} (ΔLL={ll2-ll1:+.5f})", flush=True)
        sub0 = [r for r in ev_rows if r["p0"] is not None]
        if sub0:
            y0 = np.array([res_idx[r["result"]] for r in sub0], dtype=int)
            p0a = np.array([r["p0"] for r in sub0], dtype=float)
            p1a = np.array([r["p1"] for r in sub0], dtype=float)
            p2a = np.array([r["p2"] for r in sub0], dtype=float)
            ll0 = float(-np.mean(np.log(np.clip(p0a[np.arange(len(y0)), y0], 1e-12, 1.0))))
            ll1s = float(-np.mean(np.log(np.clip(p1a[np.arange(len(y0)), y0], 1e-12, 1.0))))
            ll2s = float(-np.mean(np.log(np.clip(p2a[np.arange(len(y0)), y0], 1e-12, 1.0))))
            print(f"三组共同 M1 {len(sub0)} 场: Arm0(老V1)={ll0:.5f} | Arm1(新外盘)={ll1s:.5f} | Arm2(JC-V3.3)={ll2s:.5f}", flush=True)

    t_eval = time.time()
    arm_results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {
            ex.submit(eval_arm_rj9, name, issues, arms[name], known_rollover): name
            for name in ("arm0_old", "arm1_prior", "arm2_v33")
        }
        for fut in as_completed(futs):
            res = fut.result()
            arm_results[res["arm"]] = res
    print(f"\n[3 组 Arm 任 9 回测完成] 耗时={time.time()-t_eval:.2f}s (总耗时={time.time()-t_all:.2f}s)", flush=True)

    lines: list[str] = [
        "# EXP-ZC-V33：主线 C 传统足彩任 9 换芯复验报告",
        "",
        f"- 运行日期：2026-12-10；总耗时：`{time.time()-t_all:.1f}s`；全程只读数据库、严守截售前零泄漏。",
        "- 口径红线：默认主表为**不含派奖基础奖金 + 自稀释机构账本 `J/(L+n)`**，并列报告 Shadow ROI、单期 `50,000` 元封顶 ROI、去 Top-1/2/5 ROI、`N_conc` 与 5 期分块配对 `Block-t`。",
        f"- M1 严格截售前换芯场次：`{build_stats['m1_v33_strict_hit']}` 场（因足彩截售早于 `19:00` 早盘而按零泄漏保留外盘先验：`{build_stats['m1_v33_blocked_by_sale_end']}` 场）。",
        "",
        "## 一、三组 Arm 覆盖与 B0 火锅预警 AUC",
        "",
        "| Arm | 任 9 可用期 | B0 共同评估期 | B0 火锅 AUC | B0 Brier |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, label in (
        ("arm0_old", "Arm 0（老 EXP-ZC-v2 基线）"),
        ("arm1_prior", "Arm 1（新外盘多庄共识先验）"),
        ("arm2_v33", "Arm 2（JC-V3.3 M1 换芯）"),
    ):
        r = arm_results[arm_name]
        n_rj9 = len(r["ledgers"]["2048:rect9"])
        n_b0 = len(r["b0_ledgers"]["fixed_2048_rect"])
        auc = r["b0_auc"]["roc_auc"]
        br = r["b0_auc"]["brier"]
        lines.append(f"| {label} | {n_rj9} | {n_b0} | {auc:.4f} | {br:.4f} |")

    if ev_rows:
        lines += [
            "",
            f"- 共同 M1 有效结算 `{len(ev_rows)}` 场 1X2 概率体检：Arm 1（外盘先验）LogLoss = `{ll1:.5f}` / Brier = `{br1:.5f}`；Arm 2（`JC-V3.3`）LogLoss = `{ll2:.5f}` / Brier = `{br2:.5f}`（`ΔLL = {ll2-ll1:+.5f}`）。",
        ]

    lines += [
        "",
        "## 二、任 9 因果 B0 避火锅动态定档主战表（自稀释机构账本，双账本并列）",
        "",
        "| Arm | 策略 | 分段 | 期数 | 总投(元) | 命中率 | Shadow ROI | 自稀释 ROI | 封顶5万 ROI | 去Top1 | 去Top2 | 去Top5 | N_conc | 最大回撤(元) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for strat in ("fixed_2048_rect", "b0_hotpot_128_vs_2048_rect", "b0_skip_hotpot_2048_rect", "b0_hotpot_128_vs_2048_t3"):
        for split in ("ALL", "V33_ACTIVE_23_27", "H1_2022_2024", "H2_2025_2026"):
            for arm_name in ("arm0_old", "arm1_prior", "arm2_v33"):
                sub = _split_filter(arm_results[arm_name]["b0_ledgers"][strat], issue_map, split)
                ds = eng.summarize_ledger_diagnostics(sub, "diluted_payout_yuan")
                ss = eng.summarize_ledger_diagnostics(sub, "shadow_payout_yuan")
                lines.append(
                    f"| {arm_name} | {strat} | {split} | {ds['issues']} | {ds['stake_yuan']:,.0f} | "
                    f"{_fmt_rate(ds['first_hit_rate'])} | {_fmt_pct(ss['roi'])} | {_fmt_pct(ds['roi'])} | "
                    f"{_fmt_pct(ds['capped_roi'])} | {_fmt_pct(ds['ex_top1_roi'])} | {_fmt_pct(ds['ex_top2_roi'])} | "
                    f"{_fmt_pct(ds['ex_top5_roi'])} | {ds['n_conc']:.2f} | {ds['max_drawdown_yuan']:,.0f} |"
                )

    lines += [
        "",
        "## 三、同分母配对检验（Arm 2 JC-V3.3 vs Arm 1 新外盘先验；以及 vs Arm 0 老基线）",
        "",
        "| 对决 | 策略 / 票池 | 分段 | 共同期 | 配对净差(元) | 封顶5万差(元) | ROI 差 | 去Top1 ROI 差 | Block-t |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p_label, b_arm, c_arm in (
        ("Arm2 vs Arm1", "arm1_prior", "arm2_v33"),
        ("Arm2 vs Arm0", "arm0_old", "arm2_v33"),
        ("Arm1 vs Arm0", "arm0_old", "arm1_prior"),
    ):
        for strat in ("b0_hotpot_128_vs_2048_rect", "b0_hotpot_128_vs_2048_t3", "fixed_2048_rect"):
            for split in ("ALL", "V33_ACTIVE_23_27", "H2_2025_2026"):
                bl = _split_filter(arm_results[b_arm]["b0_ledgers"][strat], issue_map, split)
                cl = _split_filter(arm_results[c_arm]["b0_ledgers"][strat], issue_map, split)
                pr = eng.compare_paired_ledgers(bl, cl, "diluted_payout_yuan")
                bt = f"{pr['block_t_stat']:+.2f}" if pr.get("block_t_stat") is not None else "-"
                lines.append(
                    f"| {p_label} | {strat} | {split} | {pr['issues']} | {pr['total_net_diff_yuan']:+,.0f} | "
                    f"{pr['capped_net_diff_yuan']:+,.0f} | {_fmt_pct(pr.get('roi_diff'))} | "
                    f"{_fmt_pct(pr.get('ex_top1_roi_diff'))} | {bt} |"
                )

    lines += [
        "",
        "## 四、任 9 非矩形票池（Rect9 / T3 / T4，V33 生效期 23/24~26/27，Arm 1 vs Arm 2）",
        "",
        "| 预算(元) | 方案 | Arm | 期数 | 理论h0 | 命中率 | Shadow ROI | 自稀释 ROI | 封顶5万 ROI | 去Top1 | N_conc | 配对净差 vs Arm1 | Block-t |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in RJ9_BUDGETS:
        for var in ("rect9", "t3_same_cost", "t4_same_cap"):
            k = f"{b}:{var}"
            l1 = _split_filter(arm_results["arm1_prior"]["ledgers"][k], issue_map, "V33_ACTIVE_23_27")
            l2 = _split_filter(arm_results["arm2_v33"]["ledgers"][k], issue_map, "V33_ACTIVE_23_27")
            pr = eng.compare_paired_ledgers(l1, l2, "diluted_payout_yuan")
            for arm_name, sub, is_c in (("arm1_prior", l1, False), ("arm2_v33", l2, True)):
                ds = eng.summarize_ledger_diagnostics(sub, "diluted_payout_yuan")
                ss = eng.summarize_ledger_diagnostics(sub, "shadow_payout_yuan")
                h0 = float(np.mean([r["h0"] for r in sub])) if sub else 0.0
                diff_s = f"{pr['total_net_diff_yuan']:+,.0f}" if is_c else "-"
                bt_s = f"{pr['block_t_stat']:+.2f}" if (is_c and pr.get("block_t_stat") is not None) else "-"
                lines.append(
                    f"| {b} | {var} | {arm_name} | {ds['issues']} | {h0*100:.2f}% | {_fmt_rate(ds['first_hit_rate'])} | "
                    f"{_fmt_pct(ss['roi'])} | {_fmt_pct(ds['roi'])} | {_fmt_pct(ds['capped_roi'])} | "
                    f"{_fmt_pct(ds['ex_top1_roi'])} | {ds['n_conc']:.2f} | {diff_s} | {bt_s} |"
                )

    report_path = EXP_DIR / "ZC_V33_rj9_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[报告已写出] {report_path}")

    print("\n=== 核心摘要：B0 避火锅 (128 vs 2048 元，自稀释 ROI) ===")
    for split in ("ALL", "V33_ACTIVE_23_27", "H2_2025_2026"):
        for strat in ("fixed_2048_rect", "b0_hotpot_128_vs_2048_rect", "b0_hotpot_128_vs_2048_t3"):
            parts = []
            for arm_name in ("arm0_old", "arm1_prior", "arm2_v33"):
                sub = _split_filter(arm_results[arm_name]["b0_ledgers"][strat], issue_map, split)
                ds = eng.summarize_ledger_diagnostics(sub, "diluted_payout_yuan")
                parts.append(f"{arm_name}:{ds['issues']}期/hit{_fmt_rate(ds['first_hit_rate'])}/dil{_fmt_pct(ds['roi'])}/cap5w{_fmt_pct(ds['capped_roi'])}/ex1{_fmt_pct(ds['ex_top1_roi'])}/Nc{ds['n_conc']:.1f}")
            print(f"[{split}][{strat}] " + " | ".join(parts))

    print("\n=== 核心配对：Arm2(JC-V3.3) vs Arm1(新外盘) ===")
    for split in ("ALL", "V33_ACTIVE_23_27", "H2_2025_2026"):
        for strat in ("b0_hotpot_128_vs_2048_rect", "b0_hotpot_128_vs_2048_t3", "fixed_2048_rect"):
            bl = _split_filter(arm_results["arm1_prior"]["b0_ledgers"][strat], issue_map, split)
            cl = _split_filter(arm_results["arm2_v33"]["b0_ledgers"][strat], issue_map, split)
            pr = eng.compare_paired_ledgers(bl, cl, "diluted_payout_yuan")
            bt = f"{pr['block_t_stat']:+.2f}" if pr.get("block_t_stat") is not None else "-"
            print(f"[{split}][{strat}] n={pr['issues']} | net={pr['total_net_diff_yuan']:+,.0f} | cap5w={pr['capped_net_diff_yuan']:+,.0f} | dROI={_fmt_pct(pr.get('roi_diff'))} | ex1={_fmt_pct(pr.get('ex_top1_roi_diff'))} | t={bt}")


if __name__ == "__main__":
    main()
