"""第二战场：6 个次级联赛（西乙/意乙/法乙/荷甲/葡超/德乙）5 季角球扩池快筛。

严格零泄露约定：
  1. 只读主库 (?mode=ro)，严禁任何写操作；
  2. 全程按 (kickoff_utc, fixture_id) 升序推进，ready_at = kickoff_utc + 150m 缓冲队列 flush；
  3. 盘口严格从 fixture_odds_history 按 recorded_at <= kickoff_utc - 20m 取真实 T-20 临场价，
     绝不碰 closing / inplay；辅助 1x2/AH/OU 仅取 opening；
  4. 结算复用 code/core/settlement.py 真源，评估严格区分 Dev(23/24-25/26) 与 2026-27 封存季，
     按 14 列规范分玩法、分联赛输出扩池准入建议。

用法：
  python -B -u run_secondary_corner_screen.py --stage build
  python -B -u run_secondary_corner_screen.py --stage smoke
  python -B -u run_secondary_corner_screen.py --stage full --workers 6
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from core.common import DB, FIVEDOLLAR_LEAGUES, normalize_season
from core.settlement import SCORE_UNIT, settle
from model.core.resource_scheduler import set_process_priority_windows
from model.features.v32_new_features import parse_match_score_states
from model.features.water_lines import de_vig_prob, effective_line

OUT_DIR = ROOT / "research/experiments/EXP-V33-SECONDARY-CORNER"
DATASET_PATH = OUT_DIR / "secondary_corner_dataset.parquet"
OOF_PATH = OUT_DIR / "secondary_corner_oof.parquet"

TARGET_LEAGUES = ("西乙", "意乙", "法乙", "荷甲", "葡超", "德乙")
TARGET_SEASONS_RAW = ("22/23", "23/24", "24/25", "25/26", "26/27")
EVAL_SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"

BUFFER_SEC = 150 * 60
T20_SEC = 20 * 60
PRIOR_CORNER_FT = 4.95
PRIOR_CORNER_H1 = 2.35
PRIOR_GOAL_FT = 1.32

FEATURE_COLS = [
    "is_half", "is_asian", "dir_sign", "line", "eff_line", "hk_odds", "opp_hk_odds", "imp_prob",
    "line_move", "prob_move", "has_move",
    "imp_1x2_h", "imp_1x2_d", "imp_1x2_a", "imp_1x2_gap", "ah_eff_line", "goal_eff_line",
    "round_no", "min_team_games", "rest_days_h", "rest_days_a", "rest_days_diff",
    "h_c_for_fast", "h_c_ag_fast", "a_c_for_fast", "a_c_ag_fast",
    "h_c_for_slow", "h_c_ag_slow", "a_c_for_slow", "a_c_ag_slow",
    "h_c_home_for", "h_c_home_ag", "a_c_away_for", "a_c_away_ag",
    "h_ch1_for_slow", "h_ch1_ag_slow", "a_ch1_for_slow", "a_ch1_ag_slow",
    "h_g_for_slow", "h_g_ag_slow", "a_g_for_slow", "a_g_ag_slow",
    "exp_stat_fast", "exp_stat_slow", "exp_stat_venue", "exp_stat_f09",
    "gap_fast_dir", "gap_slow_dir", "gap_venue_dir", "gap_f09_dir",
    "f09_shift_dir", "league_avg_stat", "gap_vs_league_dir",
    "h_over_rate", "a_over_rate", "team_over_bias_dir",
    "c_asym_ratio", "lg_idx",
]

_WORK_CTX: dict = {}


def _sf(v) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_ts_sec(val: str | None) -> int | None:
    if not val:
        return None
    try:
        ts = pd.Timestamp(val)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return int(ts.timestamp())
    except Exception:
        return None


def _extract_h1_corners(raw_json: str | None) -> tuple[int | None, int | None]:
    """直接读取 fixtures.raw_json['corners'] 官方精确半场主客角球数。"""
    if not raw_json:
        return None, None
    try:
        rd = json.loads(raw_json)
    except Exception:
        return None, None
    c = rd.get("corners") if isinstance(rd, dict) else None
    if not isinstance(c, dict):
        return None, None
    hh = _sf(c.get("half_home"))
    ha = _sf(c.get("half_away"))
    if hh is None or ha is None or hh < 0 or ha < 0:
        return None, None
    return int(round(hh)), int(round(ha))


def _extract_t20_and_open_tick(ticks_json: str | None, ko_sec: int) -> tuple[dict | None, dict | None, int]:
    """严格按 recorded_at <= ko_sec - 1200 且 minute is None 提取赛前最早开盘与最晚 T-20 临场盘。"""
    if not ticks_json:
        return None, None, 0
    try:
        ticks = json.loads(ticks_json)
    except Exception:
        return None, None, 0
    if not isinstance(ticks, list):
        return None, None, 0
    cut = ko_sec - T20_SEC
    pre = []
    for t in ticks:
        if not isinstance(t, dict) or t.get("minute") is not None:
            continue
        ts = _parse_ts_sec(t.get("recorded_at"))
        ln = _sf(t.get("line"))
        ov = _sf(t.get("over"))
        un = _sf(t.get("under"))
        if ts is None or ts > cut or ln is None or ov is None or un is None:
            continue
        if ov <= 1.01 or un <= 1.01:
            continue
        pre.append((ts, {"line": ln, "over": ov, "under": un}))
    if not pre:
        return None, None, 0
    pre.sort(key=lambda x: x[0])
    return pre[0][1], pre[-1][1], len(pre)


def build_secondary_dataset() -> Path:
    """只读扫描主库，严格按时间因果构造 6 个次级联赛 5 季角球底表。"""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lid_map = {str(FIVEDOLLAR_LEAGUES[k]): k for k in TARGET_LEAGUES}
    lg_to_idx = {k: i for i, k in enumerate(TARGET_LEAGUES)}
    lids = list(lid_map.keys())
    marks = ",".join("?" for _ in lids)

    print("[第二战场构表 1/4] 只读拉取 6 联赛 5 季赛果、事件流、开盘与 T-20 历史角球盘...", flush=True)
    uri = DB.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        fix_rows = cur.execute(
            f"""
            SELECT f.fixture_id, f.league_id, f.season, f.kickoff_utc,
                   f.home_id, f.home_team, f.away_id, f.away_team,
                   f.home_goals, f.away_goals, f.home_corners, f.away_corners,
                   f.home_yellows, f.away_yellows, f.home_reds, f.away_reds,
                   f.raw_json, o.bet365_json, e.events_json
            FROM fixtures f
            LEFT JOIN fixture_odds o ON o.fixture_id = f.fixture_id
            LEFT JOIN fixture_events e ON e.fixture_id = f.fixture_id
            WHERE CAST(f.league_id AS TEXT) IN ({marks})
              AND f.season IN ('22/23','23/24','24/25','25/26','26/27')
              AND f.status IN ('finished','complete','completed','FT','完赛')
              AND f.home_corners IS NOT NULL AND f.away_corners IS NOT NULL
            ORDER BY f.kickoff_utc ASC, f.fixture_id ASC
            """,
            lids,
        ).fetchall()

        hist_map: dict[tuple[int, str], str] = {}
        for fid, mkt, tj in cur.execute(
            f"""
            SELECT h.fixture_id, h.market, h.ticks_json
            FROM fixture_odds_history h
            JOIN fixtures f ON f.fixture_id = h.fixture_id
            WHERE CAST(f.league_id AS TEXT) IN ({marks})
              AND f.season IN ('22/23','23/24','24/25','25/26','26/27')
              AND h.market IN ('corner', 'corner_half')
            """,
            lids,
        ):
            hist_map[(int(fid), str(mkt))] = tj
    finally:
        conn.close()

    print(f"[第二战场构表 2/4] 解析 {len(fix_rows):,} 场事件流与 T-20 盘口，按严格因果时间轴推进...", flush=True)

    # 球队快慢衰减滚动状态（仅由已完赛且 ready_sec <= dec_sec 的历史场更新）
    alpha_fast = 1.0 - math.exp(-math.log(2.0) / 5.0)
    alpha_slow = 1.0 - math.exp(-math.log(2.0) / 15.0)

    def _new_team():
        return {
            "n": 0, "n_h": 0, "n_a": 0, "last_ko": None,
            "c_for_f": PRIOR_CORNER_FT, "c_ag_f": PRIOR_CORNER_FT,
            "c_for_s": PRIOR_CORNER_FT, "c_ag_s": PRIOR_CORNER_FT,
            "ch_for": PRIOR_CORNER_FT, "ch_ag": PRIOR_CORNER_FT,
            "ca_for": PRIOR_CORNER_FT, "ca_ag": PRIOR_CORNER_FT,
            "ch1_for": PRIOR_CORNER_H1, "ch1_ag": PRIOR_CORNER_H1,
            "g_for": PRIOR_GOAL_FT, "g_ag": PRIOR_GOAL_FT,
            "over_ewm": 0.5,
            "f09_t": np.zeros(3, dtype=np.float64),
            "f09_c": np.zeros(3, dtype=np.float64),
        }

    teams: dict[str, dict] = defaultdict(_new_team)
    season_games: dict[tuple[str, str], int] = defaultdict(int)
    lg_stat_sum: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])  # [sum, cnt]
    prior_f09_c = np.array([4.20, 5.10, 6.40], dtype=np.float64)
    kappa_min = 270.0

    # 缓冲堆：(ready_sec, fid, payload)
    buf: list[tuple[int, int, dict]] = []

    def _flush(up_to_sec: int) -> None:
        while buf and buf[0][0] <= up_to_sec:
            _, _, rec = heapq.heappop(buf)
            hid, aid, ssn, lg = rec["hid"], rec["aid"], rec["ssn"], rec["lg"]
            hc, ac = rec["hc"], rec["ac"]
            hg, ag = rec["hg"], rec["ag"]
            h1_h, h1_a = rec["h1_h"], rec["h1_a"]
            over_hit = rec["over_hit"]

            for tid, cf, ca, gf, ga, is_home, ch1f, ch1a in (
                (hid, hc, ac, hg, ag, True, h1_h, h1_a),
                (aid, ac, hc, ag, hg, False, h1_a, h1_h),
            ):
                st = teams[tid]
                st["n"] += 1
                st["last_ko"] = rec["ko_sec"]
                af = alpha_fast if st["n"] > 1 else 0.35
                as_ = alpha_slow if st["n"] > 1 else 0.20
                st["c_for_f"] = (1 - af) * st["c_for_f"] + af * cf
                st["c_ag_f"] = (1 - af) * st["c_ag_f"] + af * ca
                st["c_for_s"] = (1 - as_) * st["c_for_s"] + as_ * cf
                st["c_ag_s"] = (1 - as_) * st["c_ag_s"] + as_ * ca
                st["g_for"] = (1 - as_) * st["g_for"] + as_ * gf
                st["g_ag"] = (1 - as_) * st["g_ag"] + as_ * ga
                if is_home:
                    st["n_h"] += 1
                    ah = 0.25 if st["n_h"] > 1 else 0.20
                    st["ch_for"] = (1 - ah) * st["ch_for"] + ah * cf
                    st["ch_ag"] = (1 - ah) * st["ch_ag"] + ah * ca
                else:
                    st["n_a"] += 1
                    aa = 0.25 if st["n_a"] > 1 else 0.20
                    st["ca_for"] = (1 - aa) * st["ca_for"] + aa * cf
                    st["ca_ag"] = (1 - aa) * st["ca_ag"] + aa * ca
                if ch1f is not None and ch1a is not None:
                    st["ch1_for"] = (1 - as_) * st["ch1_for"] + as_ * ch1f
                    st["ch1_ag"] = (1 - as_) * st["ch1_ag"] + as_ * ch1a
                if over_hit is not None:
                    st["over_ewm"] = (1 - as_) * st["over_ewm"] + as_ * over_hit

            season_games[(ssn, hid)] += 1
            season_games[(ssn, aid)] += 1
            lg_stat_sum[(lg, "ft")][0] += (hc + ac)
            lg_stat_sum[(lg, "ft")][1] += 1.0
            if h1_h is not None and h1_a is not None:
                lg_stat_sum[(lg, "h1")][0] += (h1_h + h1_a)
                lg_stat_sum[(lg, "h1")][1] += 1.0

            f09_st = rec["f09_st"]
            if f09_st and f09_st.get("valid"):
                teams[hid]["f09_t"] += np.asarray(f09_st["home_t"], dtype=np.float64)
                teams[aid]["f09_t"] += np.asarray(f09_st["away_t"], dtype=np.float64)
                teams[hid]["f09_c"] += np.asarray(f09_st["home_ev"]["corner"], dtype=np.float64)
                teams[aid]["f09_c"] += np.asarray(f09_st["away_ev"]["corner"], dtype=np.float64)

    out_rows: list[dict] = []
    for row in fix_rows:
        (fid, lid, raw_ssn, ko_str, hid_raw, hteam, aid_raw, ateam,
         hg, ag, hc, ac, hy, ay, hr, ar, raw_json, b365_json, ev_json) = row
        fid = int(fid)
        lg = lid_map[str(lid)]
        ssn = normalize_season(raw_ssn)
        ko_sec = _parse_ts_sec(ko_str)
        if ko_sec is None:
            continue
        dec_sec = ko_sec - T20_SEC
        _flush(dec_sec)

        hid = f"{lid}:{hid_raw or hteam}"
        aid = f"{lid}:{aid_raw or ateam}"
        sh = teams[hid]
        sa = teams[aid]
        g_h = season_games[(ssn, hid)]
        g_a = season_games[(ssn, aid)]
        round_no = min(g_h, g_a) + 1
        min_games = min(sh["n"], sa["n"])

        rest_h = min(30.0, (ko_sec - sh["last_ko"]) / 86400.0) if sh["last_ko"] else 7.0
        rest_a = min(30.0, (ko_sec - sa["last_ko"]) / 86400.0) if sa["last_ko"] else 7.0

        # 解析赛前 opening 1x2 / AH / OU / corner_asian（绝不碰 closing）
        bd = json.loads(b365_json) if b365_json else {}
        op_1x2 = (bd.get("1x2") or {}).get("opening") or {}
        oh, od, oa = _sf(op_1x2.get("home")), _sf(op_1x2.get("draw")), _sf(op_1x2.get("away"))
        if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
            inv_s = 1.0 / oh + 1.0 / od + 1.0 / oa
            p_h, p_d, p_a = (1.0 / oh) / inv_s, (1.0 / od) / inv_s, (1.0 / oa) / inv_s
        else:
            p_h, p_d, p_a = 0.42, 0.27, 0.31

        op_ah = (bd.get("asian_handicap") or {}).get("opening") or {}
        ah_ln, ah_h, ah_a = _sf(op_ah.get("line")), _sf(op_ah.get("home")), _sf(op_ah.get("away"))
        ah_eff = effective_line(ah_ln, ah_h, ah_a, "asian_handicap") if (ah_ln is not None and ah_h and ah_a) else 0.0
        ah_eff = 0.0 if ah_eff is None else ah_eff

        op_ou = (bd.get("goal_line") or {}).get("opening") or {}
        ou_ln, ou_o, ou_u = _sf(op_ou.get("line")), _sf(op_ou.get("over")), _sf(op_ou.get("under"))
        ou_eff = effective_line(ou_ln, ou_o, ou_u, "goal_line") if (ou_ln is not None and ou_o and ou_u) else 2.5
        ou_eff = 2.5 if ou_eff is None else ou_eff

        # F09 比分状态预期角球
        w_draw = float(np.clip(0.25 + 0.45 * p_d, 0.25, 0.55))
        w_h_lead = (1.0 - w_draw) * (p_h / max(p_h + p_a, 1e-6))
        w_h_trail = (1.0 - w_draw) * (p_a / max(p_h + p_a, 1e-6))
        wh = np.array([w_h_lead, w_draw, w_h_trail], dtype=np.float64)
        wa = np.array([w_h_trail, w_draw, w_h_lead], dtype=np.float64)

        rh = (sh["f09_c"] * 90.0 + kappa_min * prior_f09_c) / (sh["f09_t"] + kappa_min)
        ra = (sa["f09_c"] * 90.0 + kappa_min * prior_f09_c) / (sa["f09_t"] + kappa_min)
        lam_h_f09 = float(np.dot(wh, rh))
        lam_a_f09 = float(np.dot(wa, ra))
        base_h_f09 = float((sh["f09_c"].sum() * 90.0 + 3 * kappa_min * prior_f09_c.mean()) / (sh["f09_t"].sum() + 3 * kappa_min))
        base_a_f09 = float((sa["f09_c"].sum() * 90.0 + 3 * kappa_min * prior_f09_c.mean()) / (sa["f09_t"].sum() + 3 * kappa_min))
        f09_total_shift = (lam_h_f09 - base_h_f09) + (lam_a_f09 - base_a_f09)
        f09_diff_shift = (lam_h_f09 - base_h_f09) - (lam_a_f09 - base_a_f09)

        # 球队滚动角球预期（全场总角、半场总角、全场角球差）
        exp_ft_fast = 0.5 * (sh["c_for_f"] + sa["c_ag_f"]) + 0.5 * (sa["c_for_f"] + sh["c_ag_f"])
        exp_ft_slow = 0.5 * (sh["c_for_s"] + sa["c_ag_s"]) + 0.5 * (sa["c_for_s"] + sh["c_ag_s"])
        exp_ft_venue = 0.5 * (sh["ch_for"] + sa["ca_ag"]) + 0.5 * (sa["ca_for"] + sh["ch_ag"])
        exp_h1_slow = 0.5 * (sh["ch1_for"] + sa["ch1_ag"]) + 0.5 * (sa["ch1_for"] + sh["ch1_ag"])
        exp_h1_fast = exp_h1_slow * (exp_ft_fast / max(exp_ft_slow, 1.0))
        exp_h1_venue = exp_h1_slow * (exp_ft_venue / max(exp_ft_slow, 1.0))
        exp_diff_fast = 0.5 * (sh["c_for_f"] + sa["c_ag_f"]) - 0.5 * (sa["c_for_f"] + sh["c_ag_f"])
        exp_diff_slow = 0.5 * (sh["c_for_s"] + sa["c_ag_s"]) - 0.5 * (sa["c_for_s"] + sh["c_ag_s"])
        exp_diff_venue = 0.5 * (sh["ch_for"] + sa["ca_ag"]) - 0.5 * (sa["ca_for"] + sh["ch_ag"])

        lg_ft_avg = (lg_stat_sum[(lg, "ft")][0] + 10.0 * 9.9) / (lg_stat_sum[(lg, "ft")][1] + 10.0)
        lg_h1_avg = (lg_stat_sum[(lg, "h1")][0] + 10.0 * 4.7) / (lg_stat_sum[(lg, "h1")][1] + 10.0)

        h1_h, h1_a = _extract_h1_corners(raw_json)
        ft_total = float(hc + ac)
        ft_diff = float(hc - ac)
        h1_total = float(h1_h + h1_a) if (h1_h is not None and h1_a is not None and (h1_h + h1_a) <= (hc + ac)) else None

        # 构造待评估的角球合同行（严格 T-20 临场价；仅对 EVAL_SEASONS + 22/23 全入底表供训练）
        open_c, t20_c, n_tk_c = _extract_t20_and_open_tick(hist_map.get((fid, "corner")), ko_sec)
        open_ch, t20_ch, n_tk_ch = _extract_t20_and_open_tick(hist_map.get((fid, "corner_half")), ko_sec)

        base_feat = {
            "match_id": fid, "season": ssn, "league": lg, "kickoff_utc": ko_str,
            "ko_sec": ko_sec, "dec_sec": dec_sec, "ready_sec": ko_sec + BUFFER_SEC,
            "home_team": hteam, "away_team": ateam,
            "round_no": round_no, "min_team_games": min_games,
            "rest_days_h": rest_h, "rest_days_a": rest_a, "rest_days_diff": rest_h - rest_a,
            "imp_1x2_h": p_h, "imp_1x2_d": p_d, "imp_1x2_a": p_a, "imp_1x2_gap": p_h - p_a,
            "ah_eff_line": ah_eff, "goal_eff_line": ou_eff,
            "h_c_for_fast": sh["c_for_f"], "h_c_ag_fast": sh["c_ag_f"],
            "a_c_for_fast": sa["c_for_f"], "a_c_ag_fast": sa["c_ag_f"],
            "h_c_for_slow": sh["c_for_s"], "h_c_ag_slow": sh["c_ag_s"],
            "a_c_for_slow": sa["c_for_s"], "a_c_ag_slow": sa["c_ag_s"],
            "h_c_home_for": sh["ch_for"], "h_c_home_ag": sh["ch_ag"],
            "a_c_away_for": sa["ca_for"], "a_c_away_ag": sa["ca_ag"],
            "h_ch1_for_slow": sh["ch1_for"], "h_ch1_ag_slow": sh["ch1_ag"],
            "a_ch1_for_slow": sa["ch1_for"], "a_ch1_ag_slow": sa["ch1_ag"],
            "h_g_for_slow": sh["g_for"], "h_g_ag_slow": sh["g_ag"],
            "a_g_for_slow": sa["g_for"], "a_g_ag_slow": sa["g_ag"],
            "h_over_rate": sh["over_ewm"], "a_over_rate": sa["over_ewm"],
            "c_asym_ratio": (sh["c_for_s"] + sa["c_ag_s"]) / max(sa["c_for_s"] + sh["c_ag_s"], 0.5),
            "lg_idx": lg_to_idx[lg],
        }

        def _emit_pair(mkey: str, kind: str, is_half: int, is_asian: int,
                       ln: float, o1: float, o2: float,
                       open_eff: float | None, open_p1: float | None, n_tk: int,
                       actual_val: float,
                       e_fast: float, e_slow: float, e_venue: float, e_f09: float,
                       f09_sh: float, lg_avg: float) -> None:
            # 亚洲盘线须为 0.25 整数倍（偶发非标线直接过滤防 settle 异常）
            if round(ln * 4.0) != ln * 4.0:
                return
            eff = effective_line(ln, o1, o2, mkey)
            eff = ln if eff is None else float(eff)
            p1 = de_vig_prob(o1, o2)
            if p1 is None:
                return
            p2 = 1.0 - p1
            l_move = (eff - open_eff) if open_eff is not None else 0.0
            p_move = (p1 - open_p1) if open_p1 is not None else 0.0
            has_mv = 1.0 if n_tk >= 2 else 0.0
            sides = (("over", 1.0, o1, o2, p1), ("under", -1.0, o2, o1, p2)) if not is_asian else (
                ("home", 1.0, o1, o2, p1), ("away", -1.0, o2, o1, p2)
            )
            for stag, dsign, dec_odd, opp_odd, imp_p in sides:
                hk = dec_odd - 1.0
                opp_hk = opp_odd - 1.0
                if not is_asian:
                    outcome = settle(actual_val, ln, stag)
                    gap_f = (e_fast - eff) * dsign
                    gap_s = (e_slow - eff) * dsign
                    gap_v = (e_venue - eff) * dsign
                    gap_09 = (e_f09 - eff) * dsign
                    gap_lg = (lg_avg - eff) * dsign
                else:
                    # 让角 line=-1.5 表示主让 1.5，等价于 (hc - ac) > +1.5，即 settle(actual_diff, -line, 'over'/'under')
                    outcome = settle(actual_val, -ln, "over" if stag == "home" else "under")
                    gap_f = (e_fast + eff) * dsign
                    gap_s = (e_slow + eff) * dsign
                    gap_v = (e_venue + eff) * dsign
                    gap_09 = (e_f09 + eff) * dsign
                    gap_lg = (0.0 + eff) * dsign
                unit = SCORE_UNIT[outcome]
                over_bias = (0.5 * (sh["over_ewm"] + sa["over_ewm"]) - 0.5) * dsign if not is_asian else 0.0
                out_rows.append({
                    **base_feat,
                    "market_key": mkey, "kind": kind, "side_tag": stag,
                    "is_half": is_half, "is_asian": is_asian, "dir_sign": dsign,
                    "line": ln, "eff_line": eff, "hk_odds": hk, "opp_hk_odds": opp_hk, "imp_prob": imp_p,
                    "line_move": l_move * dsign, "prob_move": p_move * dsign, "has_move": has_mv,
                    "exp_stat_fast": e_fast, "exp_stat_slow": e_slow, "exp_stat_venue": e_venue, "exp_stat_f09": e_f09,
                    "gap_fast_dir": gap_f, "gap_slow_dir": gap_s, "gap_venue_dir": gap_v, "gap_f09_dir": gap_09,
                    "f09_shift_dir": f09_sh * dsign, "league_avg_stat": lg_avg, "gap_vs_league_dir": gap_lg,
                    "team_over_bias_dir": over_bias,
                    "unit": float(unit),
                    "y_unb": 1.0 if unit > -0.25 else 0.0,
                    "y_win": 1.0 if unit > 0.0 else 0.0,
                })

        # 1. 全场角球大小（T-20 临场盘）
        over_hit_ft = None
        if t20_c is not None:
            o_eff = effective_line(open_c["line"], open_c["over"], open_c["under"], "corner_line") if open_c else None
            o_p1 = de_vig_prob(open_c["over"], open_c["under"]) if open_c else None
            _emit_pair(
                "corner_line", "ou", 0, 0, t20_c["line"], t20_c["over"], t20_c["under"],
                o_eff, o_p1, n_tk_c, ft_total,
                exp_ft_fast, exp_ft_slow, exp_ft_venue, lam_h_f09 + lam_a_f09, f09_total_shift, lg_ft_avg,
            )
            over_hit_ft = 1.0 if ft_total > t20_c["line"] else (0.5 if ft_total == t20_c["line"] else 0.0)

        # 2. 半场角球大小（T-20 临场盘）
        if t20_ch is not None and h1_total is not None:
            o_eff_h = effective_line(open_ch["line"], open_ch["over"], open_ch["under"], "corner_line_half") if open_ch else None
            o_p1_h = de_vig_prob(open_ch["over"], open_ch["under"]) if open_ch else None
            _emit_pair(
                "corner_line_half", "ou", 1, 0, t20_ch["line"], t20_ch["over"], t20_ch["under"],
                o_eff_h, o_p1_h, n_tk_ch, h1_total,
                exp_h1_fast, exp_h1_slow, exp_h1_venue, 0.47 * (lam_h_f09 + lam_a_f09), 0.47 * f09_total_shift, lg_h1_avg,
            )

        # 3. 全场角球让分（仅有 opening 的 67.7% 场次，严格只用赛前 opening 价）
        op_ca = (bd.get("corner_asian") or {}).get("opening") or {}
        ca_ln, ca_h, ca_a = _sf(op_ca.get("line")), _sf(op_ca.get("home")), _sf(op_ca.get("away"))
        if ca_ln is not None and ca_h and ca_a and ca_h > 1.01 and ca_a > 1.01:
            _emit_pair(
                "corner_asian", "ah", 0, 1, ca_ln, ca_h, ca_a,
                None, None, 1, ft_diff,
                exp_diff_fast, exp_diff_slow, exp_diff_venue, lam_h_f09 - lam_a_f09, f09_diff_shift, 0.0,
            )

        # 入队等待 ready_sec = ko_sec + 150m 后才能更新历史状态
        f09_st = parse_match_score_states(ev_json, hg, ag, hc, ac, hy, ay, hr, ar)
        heapq.heappush(buf, (ko_sec + BUFFER_SEC, fid, {
            "hid": hid, "aid": aid, "ssn": ssn, "lg": lg, "ko_sec": ko_sec,
            "hc": float(hc), "ac": float(ac),
            "hg": float(hg or 0), "ag": float(ag or 0),
            "h1_h": float(h1_h) if h1_h is not None else None,
            "h1_a": float(h1_a) if h1_a is not None else None,
            "over_hit": over_hit_ft, "f09_st": f09_st,
        }))

    print(f"[第二战场构表 3/4] 汇总 {len(out_rows):,} 合同行并执行基础盘口对称红线校验...", flush=True)
    df = pd.DataFrame(out_rows)
    for mkt, g in df.groupby("market_key"):
        for side, sg in g.groupby("side_tag"):
            wr = float((sg["unit"] > 0).mean())
            print(f"  [对称校验] {mkt:18s} {side:5s}: n={len(sg):5d}, mean_line={sg['line'].mean():.2f}, win={wr*100:.2f}%, mean_u={sg['unit'].mean():+.4f}", flush=True)
            if not (0.38 <= wr <= 0.62):
                raise ValueError(f"盘口基础胜率异常（疑似赛果或盘口解析错位）: {mkt} {side} win_rate={wr:.4f}")
    ko_dt = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    df["window_month"] = ko_dt.dt.strftime("%Y-%m")
    tmp = DATASET_PATH.with_name(f".{DATASET_PATH.stem}.{uuid4().hex}.tmp.parquet")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, DATASET_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[第二战场构表 4/4] 完成 -> {DATASET_PATH} ({len(df):,} 行, {df['match_id'].nunique():,} 场, {time.perf_counter()-t0:.1f}s)", flush=True)
    return DATASET_PATH


def _init_worker(ds_path: str) -> None:
    set_process_priority_windows(True)
    df = pd.read_parquet(ds_path, use_threads=False)
    _WORK_CTX.clear()
    _WORK_CTX["df"] = df


def _fit_predict_window(season: str, month: str) -> tuple[str, pd.DataFrame, float]:
    """严格按月窗因果训练 4 路互补模型族（Ridge/LogReg/LGBM/XGB）并做尾窗 z-score + 0.30 去水惩罚。"""
    t0 = time.perf_counter()
    df = _WORK_CTX["df"]
    valid = df.loc[df["season"].eq(season) & df["window_month"].eq(month)].copy().reset_index(drop=True)
    if valid.empty:
        return f"{season}_{month}", pd.DataFrame(), 0.0

    cutoff = int(valid["dec_sec"].min())
    train = df.loc[df["ready_sec"].le(cutoff)].copy().reset_index(drop=True)
    if len(train) < 500:
        return f"{season}_{month}", pd.DataFrame(), time.perf_counter() - t0

    # 按时间指数衰减权重（与主仓一致 decay 哲学，半衰期约 180 天）
    days_ago = np.maximum(0.0, (cutoff - train["ko_sec"].to_numpy(float)) / 86400.0)
    sw = np.exp(-math.log(2.0) * days_ago / 210.0)

    X_tr = train[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_u = train["unit"].to_numpy(dtype=np.float64)
    y_b = train["y_unb"].to_numpy(dtype=np.float64)
    X_va = valid[FEATURE_COLS].to_numpy(dtype=np.float32)

    # 切出最近 15% 作为严格时间尾窗标定各家族分布均值与标准差
    n_tr = len(train)
    cut_cal = int(n_tr * 0.85)
    X_fit, X_cal = X_tr[:cut_cal], X_tr[cut_cal:]
    yu_fit, yb_fit, sw_fit = y_u[:cut_cal], y_b[:cut_cal], sw[:cut_cal]

    preds_cal = []
    preds_va = []

    # 1. Ridge 回归（线性）
    m_ridge = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=30.0))])
    m_ridge.fit(X_fit, yu_fit, m__sample_weight=sw_fit)
    preds_cal.append(m_ridge.predict(X_cal))
    m_ridge.fit(X_tr, y_u, m__sample_weight=sw)
    preds_va.append(m_ridge.predict(X_va))

    # 2. LogisticRegression（分类）
    m_lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("m", LogisticRegression(C=0.25, max_iter=300))])
    m_lr.fit(X_fit, yb_fit, m__sample_weight=sw_fit)
    preds_cal.append(m_lr.predict_proba(X_cal)[:, 1])
    m_lr.fit(X_tr, y_b, m__sample_weight=sw)
    preds_va.append(m_lr.predict_proba(X_va)[:, 1])

    # 3. LightGBM 回归
    lgb_kw = dict(n_estimators=180, learning_rate=0.035, num_leaves=15, min_child_samples=80,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=1, verbose=-1)
    m_lgb = lgb.LGBMRegressor(**lgb_kw)
    m_lgb.fit(X_fit, yu_fit, sample_weight=sw_fit)
    preds_cal.append(m_lgb.predict(X_cal))
    m_lgb_full = lgb.LGBMRegressor(**lgb_kw)
    m_lgb_full.fit(X_tr, y_u, sample_weight=sw)
    preds_va.append(m_lgb_full.predict(X_va))

    # 4. XGBoost 回归
    xgb_kw = dict(n_estimators=180, learning_rate=0.035, max_depth=3, min_child_weight=50,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, random_state=42, n_jobs=1, verbosity=0)
    m_xgb = xgb.XGBRegressor(**xgb_kw)
    m_xgb.fit(X_fit, yu_fit, sample_weight=sw_fit)
    preds_cal.append(m_xgb.predict(X_cal))
    m_xgb_full = xgb.XGBRegressor(**xgb_kw)
    m_xgb_full.fit(X_tr, y_u, sample_weight=sw)
    preds_va.append(m_xgb_full.predict(X_va))

    # 按市场大类分别标准化（防止全场大小/半场大小/让角量纲互压），再叠标准 0.30 去水惩罚
    raw_z = np.zeros(len(valid), dtype=np.float64)
    cal_mkts = train["market_key"].iloc[cut_cal:].to_numpy(str)
    va_mkts = valid["market_key"].to_numpy(str)
    for pc, pv in zip(preds_cal, preds_va):
        z_m = np.zeros(len(valid), dtype=np.float64)
        for mk in np.unique(va_mkts):
            m_cal = cal_mkts == mk
            m_va = va_mkts == mk
            arr_c = pc[m_cal] if m_cal.sum() >= 30 else pc
            mu = float(np.nanmean(arr_c))
            sd = float(np.nanstd(arr_c))
            sd = sd if sd > 1e-6 else 1.0
            z_m[m_va] = (pv[m_va] - mu) / sd
        raw_z += z_m
    raw_z /= len(preds_va)
    # 与主仓对齐的隐含水压惩罚（偏向低水盘口适度扣分，防止盲追低水）
    hk = valid["hk_odds"].to_numpy(float)
    z_pen = 0.30 * np.maximum(0.0, 0.90 - hk) / 0.14
    score = raw_z - z_pen

    out = valid[["match_id", "season", "league", "kickoff_utc", "window_month",
                 "home_team", "away_team", "round_no", "market_key", "side_tag",
                 "line", "hk_odds", "unit", "y_unb", "y_win"]].copy()
    out["score_raw"] = raw_z
    out["score"] = score
    return f"{season}_{month}", out, time.perf_counter() - t0


def _sale_day(frame: pd.DataFrame) -> pd.Series:
    ko = pd.to_datetime(frame["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    return np.where(ko.dt.hour >= 12, ko.dt.strftime("%Y-%m-%d"), (ko - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))


def _eval_14col_sec(picks: pd.DataFrame, dev_weeks: int, label: str) -> dict:
    dev = picks.loc[picks["season"].isin(DEV_SEASONS)].sort_values(["kickoff_utc", "match_id"], kind="stable")
    ref = picks.loc[picks["season"].eq(REF_SEASON)].sort_values(["kickoff_utc", "match_id"], kind="stable")
    n = int(len(dev))
    if n == 0:
        return {
            "name": label, "bets": 0, "wpw": 0.0, "mix": "0% / 100% / 0%",
            "unbeaten_pct": 0.0, "win_dec_pct": 0.0, "unit_sum": 0.0, "unit_dd": 0.0,
            "pnl_sum": 0.0, "pnl_dd": 0.0, "roi_pct": 0.0, "bet_streak": 0, "day_streak": 0,
            "ref_unit": round(float(ref["unit"].sum()), 2) if len(ref) else 0.0,
            "ref_bets": int(len(ref)),
            "ref_pnl": round(float(np.where(ref["unit"] > 0, ref["unit"] * ref["hk_odds"], ref["unit"]).sum()), 2) if len(ref) else 0.0,
        }
    u = dev["unit"].to_numpy(float)
    hk = dev["hk_odds"].to_numpy(float)
    pnl = np.where(u > 0, u * hk, u)
    unb = float((u > -0.25).mean() * 100.0)
    dec = np.abs(u) >= 0.25
    win_dec = float((u[dec] > 0).mean() * 100.0) if dec.any() else 0.0

    def _max_dd(arr: np.ndarray) -> float:
        c = np.cumsum(arr)
        p = np.maximum.accumulate(np.concatenate(([0.0], c)))[1:]
        return float(np.max(p - c)) if len(c) else 0.0

    # 最长连黑单与最长连亏日
    cur_b = max_b = 0
    for x in u:
        if x < -0.25:
            cur_b += 1
            max_b = max(max_b, cur_b)
        elif x > 0.25:
            cur_b = 0
    sdays = pd.Series(_sale_day(dev), index=dev.index)
    day_pnl = pd.Series(pnl, index=dev.index).groupby(sdays, sort=True).sum()
    cur_d = max_d = 0
    for x in day_pnl:
        if x < -1e-9:
            cur_d += 1
            max_d = max(max_d, cur_d)
        elif x > 1e-9:
            cur_d = 0

    ref_u = ref["unit"].to_numpy(float) if len(ref) else np.array([])
    ref_hk = ref["hk_odds"].to_numpy(float) if len(ref) else np.array([])
    ref_pnl = float(np.where(ref_u > 0, ref_u * ref_hk, ref_u).sum()) if len(ref) else 0.0
    return {
        "name": label,
        "bets": n,
        "wpw": round(n / max(1, dev_weeks), 2),
        "mix": "0.0% / 100.0% / 0.0%",
        "unbeaten_pct": round(unb, 2),
        "win_dec_pct": round(win_dec, 2),
        "unit_sum": round(float(u.sum()), 2),
        "unit_dd": round(_max_dd(u), 2),
        "pnl_sum": round(float(pnl.sum()), 2),
        "pnl_dd": round(_max_dd(pnl), 2),
        "roi_pct": round(float(pnl.sum()) / n * 100.0, 2),
        "bet_streak": max_b,
        "day_streak": max_d,
        "ref_unit": round(float(ref_u.sum()), 2) if len(ref) else 0.0,
        "ref_bets": int(len(ref)),
        "ref_pnl": round(ref_pnl, 2),
    }


def _choose_per_match(frame: pd.DataFrame, gate: float, min_hk: float = 0.76) -> pd.DataFrame:
    sub = frame.loc[frame["round_no"].ge(5) & frame["hk_odds"].ge(min_hk) & frame["score"].ge(gate)].copy()
    if sub.empty:
        return sub
    return sub.sort_values(["score", "hk_odds", "market_key", "line"],
                           ascending=[False, False, True, True], kind="stable").drop_duplicates("match_id")


def _fmt_14_table(rows: list[dict]) -> list[str]:
    hdr = "| 方案 / 切片 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    out = [hdr, sep]
    for r in rows:
        out.append(
            f"| {r['name']} | {r['bets']} | {r['wpw']:.2f} | {r['mix']} | "
            f"{r['unbeaten_pct']:.2f}% | {r['win_dec_pct']:.2f}% | {r['unit_sum']:+.1f} | {r['unit_dd']:.1f} | "
            f"{r['pnl_sum']:+.2f}u | {r['pnl_dd']:.2f}u | {r['roi_pct']:.2f}% | {r['bet_streak']} | {r['day_streak']} | {r['ref_unit']:+.1f} |"
        )
    return out


def _generate_report(oof: pd.DataFrame) -> None:
    dev_all = oof.loc[oof["season"].isin(DEV_SEASONS)]
    sd = pd.to_datetime(_sale_day(dev_all))
    iso = sd.isocalendar()
    dev_weeks = max(1, len(set(zip(dev_all["season"].astype(str), iso.year.astype(int), iso.week.astype(int)))))

    # 1. 全量 6 联赛按玩法 × 门槛扫描（只用全覆盖的 corner_line / corner_line_half 主池，以及含 corner_asian 全池）
    ou_pool = oof.loc[oof["market_key"].isin(["corner_line", "corner_line_half"])].copy()
    scan_rows = []
    for gate in (1.0, 1.2, 1.4, 1.5, 1.6, 1.8):
        scan_rows.append(_eval_14col_sec(_choose_per_match(ou_pool, gate), dev_weeks, f"6联赛大小角(全场+半场) score≥{gate:.1f}"))
    for gate in (1.2, 1.4, 1.5, 1.6):
        scan_rows.append(_eval_14col_sec(_choose_per_match(oof, gate), dev_weeks, f"6联赛全角球(含让角) score≥{gate:.1f}"))

    # 2. 分玩法拆解（固定 gate=1.40 与 gate=1.50 对照）
    mkt_rows = []
    for mkt, cn in (("corner_line", "全场角球大小"), ("corner_line_half", "半场角球大小"), ("corner_asian", "全场角球让分")):
        sub = oof.loc[oof["market_key"].eq(mkt)]
        for gate in (1.4, 1.5):
            mkt_rows.append(_eval_14col_sec(_choose_per_match(sub, gate), dev_weeks, f"{cn} score≥{gate:.1f}"))

    # 3. 分联赛拆解（核心扩池筛选表！同时看 gate=1.4 和 gate=1.5，以及全量 Spearman 信号强度）
    lg_rows_14 = []
    lg_rows_15 = []
    lg_sig = []
    for lg in TARGET_LEAGUES:
        sub_ou = ou_pool.loc[ou_pool["league"].eq(lg)]
        sub_all = oof.loc[oof["league"].eq(lg)]
        lg_rows_14.append(_eval_14col_sec(_choose_per_match(sub_ou, 1.4), dev_weeks, f"{lg}（大小角 score≥1.4）"))
        lg_rows_15.append(_eval_14col_sec(_choose_per_match(sub_ou, 1.5), dev_weeks, f"{lg}（大小角 score≥1.5）"))
        d_sub = sub_ou.loc[sub_ou["season"].isin(DEV_SEASONS)]
        r_sub = sub_ou.loc[sub_ou["season"].eq(REF_SEASON)]
        lg_sig.append({
            "league": lg,
            "dev_matches": int(d_sub["match_id"].nunique()),
            "ref_matches": int(r_sub["match_id"].nunique()),
            "dev_spearman": round(float(d_sub["score"].corr(d_sub["unit"], method="spearman")), 5),
            "ref_spearman": round(float(r_sub["score"].corr(r_sub["unit"], method="spearman")), 5),
            "dev_roi_14": lg_rows_14[-1]["roi_pct"],
            "dev_pnl_14": lg_rows_14[-1]["pnl_sum"],
            "dev_bets_14": lg_rows_14[-1]["bets"],
            "ref_unit_14": lg_rows_14[-1]["ref_unit"],
            "ref_bets_14": lg_rows_14[-1]["ref_bets"],
            "ref_pnl_14": lg_rows_14[-1]["ref_pnl"],
            "dev_roi_15": lg_rows_15[-1]["roi_pct"],
            "dev_pnl_15": lg_rows_15[-1]["pnl_sum"],
            "dev_bets_15": lg_rows_15[-1]["bets"],
            "ref_unit_15": lg_rows_15[-1]["ref_unit"],
            "ref_bets_15": lg_rows_15[-1]["ref_bets"],
            "ref_pnl_15": lg_rows_15[-1]["ref_pnl"],
        })

    # 筛选优质联赛组合（仅按 Dev ROI >= 3% 且 Dev Spearman > 0 客观初筛，再在 2026-27 独立验尸）
    good_leagues = [x["league"] for x in lg_sig if x["dev_roi_14"] >= 3.0 and x["dev_spearman"] > 0.0]
    if good_leagues:
        sub_good = ou_pool.loc[ou_pool["league"].isin(good_leagues)]
        good_rows = [
            _eval_14col_sec(_choose_per_match(sub_good, 1.4), dev_weeks, f"Dev初筛优选池({','.join(good_leagues)}) ≥1.4"),
            _eval_14col_sec(_choose_per_match(sub_good, 1.5), dev_weeks, f"Dev初筛优选池({','.join(good_leagues)}) ≥1.5"),
        ]
    else:
        good_rows = []

    pd.DataFrame(scan_rows + mkt_rows + lg_rows_14 + lg_rows_15 + good_rows).to_csv(
        OUT_DIR / "secondary_corner_eval_14col.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(lg_sig).to_csv(OUT_DIR / "secondary_league_signal.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 第二战场：6 个次级联赛 5 季角球扩池快筛报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 覆盖范围：`西乙 / 意乙 / 法乙 / 荷甲 / 葡超 / 德乙`，22/23 纯历史冷启动，23/24–25/26 为 Dev（`{dev_weeks}` 销售周），26/27 为封存季；全量外样本 `{len(oof):,}` 合同行 / `{oof['match_id'].nunique():,}` 场。",
        "- 零泄露口径：全程 `?mode=ro`、`ready_at = kickoff + 150m`、盘口严守 `recorded_at <= kickoff - 20m` T-20 临场价、`R5+`、`hk ≥ 0.76`、逐月滚动重训 4 族等权集成（Ridge/LogReg/LGBM/XGB + 0.30 去水惩罚）。",
        "",
        "## 一、6 联赛总池门槛扫描（14 列规范）",
        "",
        *_fmt_14_table(scan_rows),
        "",
        "## 二、分玩法表现对比（全场大小角 / 半场大小角 / 全场让角）",
        "",
        *_fmt_14_table(mkt_rows),
        "",
        "## 三、分联赛扩池体检（按大小角 `score ≥ 1.4` 与 `≥ 1.5`）",
        "",
        *_fmt_14_table(lg_rows_14),
        "",
        *_fmt_14_table(lg_rows_15),
        "",
        "### 分联赛信号强度与 2026-27 独立外推明细",
        "",
        "| 联赛 | Dev场次 | 26-27场次 | Dev Spearman | 26-27 Spearman | Dev(≥1.4)单数/PnL/ROI | 26-27(≥1.4)单数/PnL | Dev(≥1.5)单数/PnL/ROI | 26-27(≥1.5)单数/PnL |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for s in lg_sig:
        lines.append(
            f"| {s['league']} | {s['dev_matches']} | {s['ref_matches']} | {s['dev_spearman']:+.5f} | {s['ref_spearman']:+.5f} | "
            f"{s['dev_bets_14']} / {s['dev_pnl_14']:+.2f}u / {s['dev_roi_14']:+.2f}% | {s['ref_bets_14']} / {s['ref_pnl_14']:+.2f}u | "
            f"{s['dev_bets_15']} / {s['dev_pnl_15']:+.2f}u / {s['dev_roi_15']:+.2f}% | {s['ref_bets_15']} / {s['ref_pnl_15']:+.2f}u |"
        )
    if good_rows:
        lines += ["", "## 四、仅按 Dev 初筛优选联赛组合（2026-27 零偷看外推）", "", *_fmt_14_table(good_rows)]

    rep = OUT_DIR / "secondary_corner_screen_report.md"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SECONDARY_REPORT_DONE -> {rep}", flush=True)


def run_eval_stage(*, smoke: bool, workers: int) -> None:
    set_process_priority_windows(True)
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"请先运行 --stage build 生成 {DATASET_PATH}")

    meta = pd.read_parquet(DATASET_PATH, columns=["season", "window_month"], use_threads=False)
    meta = meta.loc[meta["season"].isin(EVAL_SEASONS)]
    windows = sorted(meta.drop_duplicates().itertuples(index=False, name=None))
    if smoke:
        windows = [windows[-1]]
        workers = 1

    t0 = time.perf_counter()
    total = len(windows)
    print(f"[第二战场训练] stage={'smoke' if smoke else 'full'} 窗口数={total} workers={workers}", flush=True)
    parts: list[pd.DataFrame] = []
    done = 0
    if workers <= 1 or total <= 1:
        _init_worker(str(DATASET_PATH))
        try:
            for s, m in windows:
                wid, df_w, dt = _fit_predict_window(s, m)
                if not df_w.empty:
                    parts.append(df_w)
                done += 1
                eta = (time.perf_counter() - t0) / done * (total - done)
                print(f"[{done}/{total}] {wid} 完成 ({len(df_w):,} 行, 本步 {dt:.1f}s, ETA {eta:.0f}s)", flush=True)
        finally:
            _WORK_CTX.clear()
    else:
        max_w = max(1, min(6, workers, total))
        with ProcessPoolExecutor(max_workers=max_w, initializer=_init_worker, initargs=(str(DATASET_PATH),)) as pool:
            futs = [pool.submit(_fit_predict_window, s, m) for s, m in reversed(windows)]
            for fut in as_completed(futs):
                wid, df_w, dt = fut.result()
                if not df_w.empty:
                    parts.append(df_w)
                done += 1
                el = time.perf_counter() - t0
                eta = el / done * (total - done)
                print(f"[{done}/{total}] {wid} 完成 ({len(df_w):,} 行, 本步 {dt:.1f}s, 累计 {el:.0f}s, ETA {eta:.0f}s)", flush=True)

    if not smoke:
        oof = pd.concat(parts, ignore_index=True).sort_values(["kickoff_utc", "match_id", "market_key", "side_tag"])
        tmp = OOF_PATH.with_name(f".{OOF_PATH.stem}.{uuid4().hex}.tmp.parquet")
        try:
            oof.to_parquet(tmp, index=False)
            os.replace(tmp, OOF_PATH)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"[第二战场训练完成] OOF={len(oof):,} 行 -> {OOF_PATH} (总耗时 {time.perf_counter()-t0:.1f}s)", flush=True)
        _generate_report(oof)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("build", "smoke", "full", "report"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "build":
        build_secondary_dataset()
    elif args.stage == "smoke":
        run_eval_stage(smoke=True, workers=1)
    elif args.stage == "full":
        run_eval_stage(smoke=False, workers=args.workers)
    elif args.stage == "report":
        _generate_report(pd.read_parquet(OOF_PATH, use_threads=False))


if __name__ == "__main__":
    main()
