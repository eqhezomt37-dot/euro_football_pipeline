"""零重训高价值原型（第二部分）：库内字段差集 L1 覆盖审计与同层置换负控。

1. 对手诱牌超额（fd_matches -> 全场真实总牌 card_line）
2. 同比分 11v11 连角超额（fixture_events -> 全场真实总角 corner_line）
严格只读本地主库（open_readonly_db）与现役冻结 live_j1 OOF，零生产改动。
"""
from __future__ import annotations

from collections import defaultdict, deque
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from core.common import open_readonly_db
from model.core.selector import DEV_SEASONS, REFERENCE_SEASON
from scripts import eval_benchmark as eb

OUT_DIR = Path(__file__).resolve().parent
BIG5_LEAGUES = ("英超", "西甲", "德甲", "意甲", "法甲")


def _norm_team(name: str) -> str:
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


def _residualize_against_controls(y: np.ndarray, x: np.ndarray, controls: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """OLS 线性残差化，剔除原分、盘口线、水位偏斜及 league×season 固定效应。"""
    X_ctrl = pd.get_dummies(controls, drop_first=True, dtype=float).to_numpy(dtype=float)
    X_ctrl = np.column_stack([np.ones(len(y), dtype=float), X_ctrl])
    beta_y, *_ = np.linalg.lstsq(X_ctrl, y, rcond=None)
    beta_x, *_ = np.linalg.lstsq(X_ctrl, x, rcond=None)
    return y - X_ctrl @ beta_y, x - X_ctrl @ beta_x


def _stratified_permutation_p(
    y_res: np.ndarray,
    x_res: np.ndarray,
    strata: np.ndarray,
    *,
    n_perm: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """同 (season, league) 分层置换阴性对照，返回 (实测偏 IC, 双侧/单侧置换 p 值)。"""
    obs_ic = float(spearmanr(x_res, y_res, nan_policy="omit").statistic)
    if not np.isfinite(obs_ic):
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    ge_cnt = 0
    for _ in range(n_perm):
        x_perm = x_res.copy()
        for idx in groups:
            if len(idx) > 1:
                x_perm[idx] = x_res[rng.permutation(idx)]
        ic_p = float(spearmanr(x_perm, y_res, nan_policy="omit").statistic)
        if abs(ic_p) >= abs(obs_ic):
            ge_cnt += 1
    p_val = float((ge_cnt + 1) / (n_perm + 1))
    return obs_ic, p_val


def _load_live_j1_base() -> pd.DataFrame:
    """加载现役 live_j1 36 窗 OOF（仅取核心列 + 真实观察主盘）。"""
    oof = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, track="live_j1")
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    return oof


def _audit_and_test_provoke_cards(live_oof: pd.DataFrame) -> dict[str, Any]:
    """候选 1：fd_matches 对手诱牌超额 -> 全场真实总牌 card_line L1 检验。"""
    t0 = time.perf_counter()
    print("[L1-1 对手诱牌超额] 读取只读主库 fd_matches 与 fixtures...", flush=True)
    with open_readonly_db() as conn:
        fd = pd.read_sql_query(
            """
            SELECT match_id AS fd_id, season, league, match_date, kickoff_utc,
                   home_team, away_team, hf, af, hy, ay, hr, ar, fetched_at
            FROM fd_matches
            WHERE league IN ('英超', '西甲', '德甲', '意甲', '法甲')
            ORDER BY kickoff_utc, match_id
            """,
            conn,
        )
        fx = pd.read_sql_query(
            """
            SELECT fixture_id, kickoff_utc, home_team, away_team
            FROM fixtures
            """,
            conn,
        )

    fx["fixture_id"] = pd.to_numeric(fx["fixture_id"], errors="raise").astype(np.int64)
    fx["ko_date"] = pd.to_datetime(fx["kickoff_utc"], format="mixed", utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    fx["h_key"] = fx["home_team"].map(_norm_team)
    fx["a_key"] = fx["away_team"].map(_norm_team)

    # 严格因果滚动计算每队受牌率与对手诱牌残差（只用无红场且 hf>0, af>0）
    fd["ko_dt"] = pd.to_datetime(fd["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    fd["ko_date"] = fd["ko_dt"].dt.strftime("%Y-%m-%d")
    fd["h_key"] = fd["home_team"].map(_norm_team)
    fd["a_key"] = fd["away_team"].map(_norm_team)
    fd = fd.sort_values(["ko_dt", "fd_id"]).reset_index(drop=True)

    # 统计 fetched_at 回补审计
    backfill_ratio = float((pd.to_datetime(fd["fetched_at"], utc=True, errors="coerce") > fd["ko_dt"] + pd.Timedelta(days=30)).mean())

    team_foul_hist: dict[tuple[str, str], deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=24))
    team_provoke_hist: dict[tuple[str, str], deque[float]] = defaultdict(lambda: deque(maxlen=12))
    league_rate_sum: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [cards, fouls]

    h_provoke_list: list[float] = []
    a_provoke_list: list[float] = []
    h_n_list: list[int] = []
    a_n_list: list[int] = []

    prior_k = 8.0
    for row in fd.itertuples(index=False):
        lg = str(row.league)
        hk = (lg, str(row.h_key))
        ak = (lg, str(row.a_key))

        # 赛前读取双方历史诱牌超额（严格只用本场之前）
        hp_hist = team_provoke_hist[hk]
        ap_hist = team_provoke_hist[ak]
        h_prov = float(np.sum(hp_hist) / (len(hp_hist) + prior_k)) if hp_hist else np.nan
        a_prov = float(np.sum(ap_hist) / (len(ap_hist) + prior_k)) if ap_hist else np.nan
        h_provoke_list.append(h_prov)
        a_provoke_list.append(a_prov)
        h_n_list.append(len(hp_hist))
        a_n_list.append(len(ap_hist))

        # 赛后更新：仅无红且双方有完整犯规/黄牌记录
        if (
            pd.notna(row.hr) and pd.notna(row.ar) and pd.notna(row.hf) and pd.notna(row.af)
            and pd.notna(row.hy) and pd.notna(row.ay)
            and int(row.hr) == 0 and int(row.ar) == 0 and int(row.hf) > 0 and int(row.af) > 0
        ):
            lg_c, lg_f = league_rate_sum[lg]
            lg_rate = (lg_c / lg_f) if lg_f > 200 else 0.165

            def _team_prior_rate(tkey: tuple[str, str]) -> float:
                hist = team_foul_hist[tkey]
                c_sum = sum(x[0] for x in hist)
                f_sum = sum(x[1] for x in hist)
                return (c_sum + 60.0 * lg_rate) / (f_sum + 60.0)

            h_rate_before = _team_prior_rate(hk)
            a_rate_before = _team_prior_rate(ak)

            # A 受牌残差归因给对手 B 的诱牌能力
            h_card_resid = float(row.hy) - float(row.hf) * h_rate_before
            a_card_resid = float(row.ay) - float(row.af) * a_rate_before

            team_provoke_hist[ak].append(h_card_resid)  # 客队诱导主队吃牌
            team_provoke_hist[hk].append(a_card_resid)  # 主队诱导客队吃牌

            team_foul_hist[hk].append((float(row.hy), float(row.hf)))
            team_foul_hist[ak].append((float(row.ay), float(row.af)))
            league_rate_sum[lg][0] += float(row.hy + row.ay)
            league_rate_sum[lg][1] += float(row.hf + row.af)

    fd["provoke_sum"] = np.array(h_provoke_list, dtype=float) + np.array(a_provoke_list, dtype=float)
    fd["min_hist_n"] = np.minimum(np.array(h_n_list, dtype=int), np.array(a_n_list, dtype=int))

    # 通过 (ko_date, h_key, a_key) 桥接到 fixtures，再精确对齐 live_j1 全场真实总牌
    fd_bridge = fd[["ko_date", "h_key", "a_key", "provoke_sum", "min_hist_n"]].drop_duplicates(
        subset=["ko_date", "h_key", "a_key"], keep="first"
    )
    fx_bridge = fx.merge(fd_bridge, on=["ko_date", "h_key", "a_key"], how="inner")
    fx_map = fx_bridge[["fixture_id", "provoke_sum", "min_hist_n"]].drop_duplicates("fixture_id")

    card_mask = (
        live_oof["market_key"].astype(str).eq("card_line")
        & live_oof["price_origin"].astype(str).eq("observed")
        & pd.to_numeric(live_oof["is_half"], errors="coerce").fillna(0).eq(0)
        & live_oof["side_tag"].astype(str).str.lower().eq("over")
        & pd.to_numeric(live_oof["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(live_oof["hk_odds"], errors="coerce").ge(0.76)
        & live_oof["league"].astype(str).isin(BIG5_LEAGUES)
    )
    cards = live_oof.loc[card_mask].drop_duplicates("match_id").copy()
    joined = cards.merge(fx_map, left_on="match_id", right_on="fixture_id", how="left")
    valid = joined.loc[joined["provoke_sum"].notna() & (joined["min_hist_n"] >= 3)].copy()

    coverage_pct = round(float(len(valid) / max(1, len(cards)) * 100.0), 2)
    dev = valid.loc[valid["season"].astype(str).isin(DEV_SEASONS)].copy()
    ref = valid.loc[valid["season"].astype(str).eq(REFERENCE_SEASON)].copy()

    ctrl_cols = [c for c in ("score_zpen_0", "eff_line", "hk_odds") if c in dev.columns]
    ctrl_df = dev[ctrl_cols].copy()
    ctrl_df["lg_s"] = dev["league"].astype(str) + "_" + dev["season"].astype(str)
    y_res, x_res = _residualize_against_controls(
        pd.to_numeric(dev["unit"], errors="coerce").to_numpy(dtype=float),
        dev["provoke_sum"].to_numpy(dtype=float),
        ctrl_df,
    )
    strata = (dev["season"].astype(str) + "_" + dev["league"].astype(str)).to_numpy()
    dev_ic, dev_p = _stratified_permutation_p(y_res, x_res, strata, n_perm=200, seed=42)

    season_ics = {}
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sub_s = valid.loc[valid["season"].astype(str).eq(s)]
        if len(sub_s) >= 40:
            c_s = sub_s[ctrl_cols].copy()
            c_s["lg"] = sub_s["league"].astype(str)
            yr, xr = _residualize_against_controls(
                pd.to_numeric(sub_s["unit"], errors="coerce").to_numpy(dtype=float),
                sub_s["provoke_sum"].to_numpy(dtype=float),
                c_s,
            )
            season_ics[s] = {"n": int(len(sub_s)), "partial_ic": round(float(spearmanr(xr, yr).statistic), 5)}

    pos_dev_seasons = sum(1 for s in DEV_SEASONS if season_ics.get(s, {}).get("partial_ic", 0.0) > 0)
    verdict = "PASS_TO_L2" if (dev_p <= 0.05 and pos_dev_seasons >= 2 and dev_ic > 0) else "REJECT"
    print(
        f"[L1-1 对手诱牌超额] 完成 ({time.perf_counter() - t0:.1f}s): 覆盖={coverage_pct}% (Dev={len(dev)}), 偏IC={dev_ic:+.5f}, 置换p={dev_p:.4f} -> {verdict}",
        flush=True,
    )
    return {
        "feature": "provoke_card_excess",
        "target_market": "card_line (observed, FT, Over canonical)",
        "total_target_matches": int(len(cards)),
        "matched_valid_matches": int(len(valid)),
        "coverage_pct": coverage_pct,
        "fd_backfill_gt30d_ratio": round(backfill_ratio, 4),
        "dev_n": int(len(dev)),
        "dev_partial_ic": round(dev_ic, 5),
        "dev_perm_p": round(dev_p, 4),
        "by_season": season_ics,
        "verdict": verdict,
    }


def _extract_corner_cluster_stats(events_json_str: str) -> tuple[float, float, int, int]:
    """从单场 events_json 提取 11v11 同半场首角后 1-4 分钟连角事件（返回 home/away 原始连角数与首角数）。"""
    try:
        events = json.loads(events_json_str)
    except Exception:
        return 0.0, 0.0, 0, 0
    if not isinstance(events, list) or not events:
        return 0.0, 0.0, 0, 0

    # 找全队首红分钟（11v11 截止点）
    first_red_min = 999
    goal_mins: set[int] = set()
    corners: list[tuple[int, str]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        etype = str(ev.get("type") or "").lower()
        minute = ev.get("minute")
        team = str(ev.get("team") or "").lower()
        if minute is None:
            continue
        try:
            m_int = int(minute)
        except (TypeError, ValueError):
            continue
        if "red" in etype and m_int < first_red_min:
            first_red_min = m_int
        elif etype == "goal":
            goal_mins.add(m_int)
        elif etype == "corner" and team in ("home", "away") and 1 <= m_int <= 90:
            corners.append((m_int, team))

    # 仅保留 11v11 期间（严格小于首红分钟）
    corners = [(m, t) for m, t in corners if m < first_red_min]
    if not corners:
        return 0.0, 0.0, 0, 0
    corners.sort(key=lambda x: x[0])

    # 按半场分桶，不重叠首角窗口（1-4 分钟内同队再获角，且中间无进球）
    h_hit, a_hit, h_tot, a_tot = 0.0, 0.0, 0, 0
    for half_lo, half_hi in ((1, 45), (46, 90)):
        hc = [(m, t) for m, t in corners if half_lo <= m <= half_hi]
        for side in ("home", "away"):
            mins = [m for m, t in hc if t == side]
            i = 0
            while i < len(mins):
                m0 = mins[i]
                if m0 in goal_mins or m0 > half_hi - 4:
                    i += 1
                    continue
                # 检查 1..4 分钟内是否有同队再获角且区间无进球
                has_followup = False
                next_i = i + 1
                while next_i < len(mins) and mins[next_i] <= m0 + 4:
                    if mins[next_i] > m0:
                        if not any(m0 < gm <= mins[next_i] for gm in goal_mins):
                            has_followup = True
                    next_i += 1
                if side == "home":
                    h_tot += 1
                    h_hit += 1.0 if has_followup else 0.0
                else:
                    a_tot += 1
                    a_hit += 1.0 if has_followup else 0.0
                # 不重叠窗口：跳过落入 m0..m0+4 的角球
                i = next_i
    return h_hit, a_hit, h_tot, a_tot


def _audit_and_test_corner_cluster(live_oof: pd.DataFrame) -> dict[str, Any]:
    """候选 2：fixture_events 同比分 11v11 连角超额 -> 全场真实总角 corner_line L1 检验。"""
    t0 = time.perf_counter()
    print("[L1-2 11v11连角超额] 读取只读主库 fixture_events 与 fixtures...", flush=True)
    with open_readonly_db() as conn:
        df_ev = pd.read_sql_query(
            """
            SELECT f.fixture_id, f.kickoff_utc, f.home_id, f.away_id,
                   e.events_json, e.fetched_at
            FROM fixtures f
            JOIN fixture_events e ON f.fixture_id = e.fixture_id
            ORDER BY f.kickoff_utc, f.fixture_id
            """,
            conn,
        )

    df_ev["fixture_id"] = pd.to_numeric(df_ev["fixture_id"], errors="raise").astype(np.int64)
    df_ev["ko_dt"] = pd.to_datetime(df_ev["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    backfill_ratio = float(
        (pd.to_datetime(df_ev["fetched_at"], utc=True, errors="coerce") > df_ev["ko_dt"] + pd.Timedelta(days=30)).mean()
    )

    team_hist: dict[int, deque[tuple[float, int]]] = defaultdict(lambda: deque(maxlen=12))
    global_hits = 0.0
    global_tots = 0

    cluster_sum_list: list[float] = []
    min_hist_list: list[int] = []
    prior_k = 6.0

    for row in df_ev.itertuples(index=False):
        if pd.isna(row.home_id) or pd.isna(row.away_id):
            cluster_sum_list.append(np.nan)
            min_hist_list.append(0)
            continue
        hid = int(row.home_id)
        aid = int(row.away_id)
        base_rate = (global_hits / global_tots) if global_tots >= 200 else 0.14

        def _team_excess(tid: int) -> tuple[float, int]:
            h = team_hist[tid]
            if not h:
                return np.nan, 0
            hits = sum(x[0] for x in h)
            tots = sum(x[1] for x in h)
            rate = (hits + prior_k * base_rate) / (tots + prior_k)
            return float(rate - base_rate), len(h)

        he, hn = _team_excess(hid)
        ae, an = _team_excess(aid)
        cluster_sum_list.append(he + ae)
        min_hist_list.append(min(hn, an))

        # 赛后更新
        hh, ah, ht, at = _extract_corner_cluster_stats(str(row.events_json))
        if ht > 0:
            team_hist[hid].append((hh, ht))
            global_hits += hh
            global_tots += ht
        if at > 0:
            team_hist[aid].append((ah, at))
            global_hits += ah
            global_tots += at

    df_ev["cluster_corner_sum"] = np.array(cluster_sum_list, dtype=float)
    df_ev["min_hist_n"] = np.array(min_hist_list, dtype=int)
    ev_map = df_ev[["fixture_id", "cluster_corner_sum", "min_hist_n"]].drop_duplicates("fixture_id")

    corner_mask = (
        live_oof["market_key"].astype(str).eq("corner_line")
        & live_oof["price_origin"].astype(str).eq("observed")
        & pd.to_numeric(live_oof["is_half"], errors="coerce").fillna(0).eq(0)
        & live_oof["side_tag"].astype(str).str.lower().eq("over")
        & pd.to_numeric(live_oof["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(live_oof["hk_odds"], errors="coerce").ge(0.76)
        & live_oof["league"].astype(str).isin(BIG5_LEAGUES)
    )
    corners = live_oof.loc[corner_mask].drop_duplicates("match_id").copy()
    joined = corners.merge(ev_map, left_on="match_id", right_on="fixture_id", how="left")
    valid = joined.loc[joined["cluster_corner_sum"].notna() & (joined["min_hist_n"] >= 3)].copy()

    coverage_pct = round(float(len(valid) / max(1, len(corners)) * 100.0), 2)
    dev = valid.loc[valid["season"].astype(str).isin(DEV_SEASONS)].copy()

    ctrl_cols = [c for c in ("score_zpen_0", "eff_line", "hk_odds") if c in dev.columns]
    ctrl_df = dev[ctrl_cols].copy()
    ctrl_df["lg_s"] = dev["league"].astype(str) + "_" + dev["season"].astype(str)
    y_res, x_res = _residualize_against_controls(
        pd.to_numeric(dev["unit"], errors="coerce").to_numpy(dtype=float),
        dev["cluster_corner_sum"].to_numpy(dtype=float),
        ctrl_df,
    )
    strata = (dev["season"].astype(str) + "_" + dev["league"].astype(str)).to_numpy()
    dev_ic, dev_p = _stratified_permutation_p(y_res, x_res, strata, n_perm=200, seed=42)

    # 额外检查是否只影响走盘率（y_push）
    push_res, _ = _residualize_against_controls(
        pd.to_numeric(dev["y_push"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        dev["cluster_corner_sum"].to_numpy(dtype=float),
        ctrl_df,
    )
    push_ic = round(float(spearmanr(x_res, push_res).statistic), 5)

    season_ics = {}
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sub_s = valid.loc[valid["season"].astype(str).eq(s)]
        if len(sub_s) >= 40:
            c_s = sub_s[ctrl_cols].copy()
            c_s["lg"] = sub_s["league"].astype(str)
            yr, xr = _residualize_against_controls(
                pd.to_numeric(sub_s["unit"], errors="coerce").to_numpy(dtype=float),
                sub_s["cluster_corner_sum"].to_numpy(dtype=float),
                c_s,
            )
            season_ics[s] = {"n": int(len(sub_s)), "partial_ic": round(float(spearmanr(xr, yr).statistic), 5)}

    pos_dev_seasons = sum(1 for s in DEV_SEASONS if season_ics.get(s, {}).get("partial_ic", 0.0) > 0)
    verdict = "PASS_TO_L2" if (dev_p <= 0.05 and pos_dev_seasons >= 2 and abs(dev_ic) > 0.015) else "REJECT"
    print(
        f"[L1-2 11v11连角超额] 完成 ({time.perf_counter() - t0:.1f}s): 覆盖={coverage_pct}% (Dev={len(dev)}), 偏IC={dev_ic:+.5f}, 置换p={dev_p:.4f}, push_IC={push_ic:+.5f} -> {verdict}",
        flush=True,
    )
    return {
        "feature": "cluster_corner_11v11_excess",
        "target_market": "corner_line (observed, FT, Over canonical)",
        "total_target_matches": int(len(corners)),
        "matched_valid_matches": int(len(valid)),
        "coverage_pct": coverage_pct,
        "events_backfill_gt30d_ratio": round(backfill_ratio, 4),
        "dev_n": int(len(dev)),
        "dev_partial_ic": round(dev_ic, 5),
        "dev_perm_p": round(dev_p, 4),
        "dev_push_ic": push_ic,
        "by_season": season_ics,
        "verdict": verdict,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_oof = _load_live_j1_base()
    res_cards = _audit_and_test_provoke_cards(live_oof)
    res_corners = _audit_and_test_corner_cluster(live_oof)
    payload = {
        "provoke_card_excess": res_cards,
        "cluster_corner_11v11_excess": res_corners,
    }
    out_json = OUT_DIR / "feature_gap_l1_summary.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 结果已写入 {out_json} ===", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
