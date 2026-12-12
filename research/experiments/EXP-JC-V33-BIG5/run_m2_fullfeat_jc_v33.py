"""M2 四联赛（英冠/葡超/荷甲/德乙，剔除法乙）19:00 真早盘全特征专属 7 档残差模型验真脚本。

严格遵守防泄漏与业务红线：
1. 仅只读访问主库（open_readonly_db），严禁写库；
2. fixture_odds_multi 仅读取 opening 开盘跨庄价差（复用 v32_new_features._extract_opening_multi），严禁碰 closing；
3. Bet365 24h/6h 走势严格截断至销售日北京时间 19:00（且不晚于开球前 15 分钟）；
4. 历史 PitchAPI xG/xGA、积分/排名、赛程疲劳与队史已赛数严格满足 kickoff_utc + 150min <= decision_at；
5. 严格因果按销售月滚动训练（23/24~25/26 Dev + 26/27 锁仓），R5+，cap=1，无单平。
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
import run_m1_m2_jc_v33 as m12
import margin_model as mm
from core.common import DB, decode_json, open_readonly_db, text_id_batches
from model.core.antisym import compute_time_weights
from model.features.match_spine import build_match_spine
from model.features.multi_season_state import _parse_pitch_metrics
from model.features.v32_new_features import _extract_opening_multi

# ---------------- 顶部路径与实验常量 ----------------
M2_LEAGUES = ("英冠", "葡超", "荷甲", "德乙")
M2_JC_LEAGUE_NAMES = ("英格兰冠军联赛", "葡萄牙超级联赛", "荷兰甲级联赛", "德国乙级联赛")
ALL_SEASONS = ("22/23", "23/24", "24/25", "25/26", "26/27")
DEV_SEASONS = base.DEV_SEASONS
REF_SEASON = base.REF_SEASON
DECAY = base.DECAY
MATURITY_MIN = 150
L2_GRID = (2.00, 1.20, 0.80, 0.50)  # 从强到弱，便于暖启动极速收敛

CACHE_PATH = EXP_DIR / "m2_4leagues_fullfeat_cache.parquet"
OOF_PATH = EXP_DIR / "m2_4leagues_fullfeat_oof.parquet"
REPORT_PATH = EXP_DIR / "JC_V33_m2_fullfeat_report.md"

# M2 专属全特征（28 项）与精简核心特征（16 项），均严格为 19:00 赛前可得
FULL_FEAT_COLS = [
    # 1. 盘口锚与市场结构（6）
    "ah_line", "ah_p_h_dev", "gl_line", "gl_p_o_dev", "imp_1x2_h_prob", "imp_1x2_d_prob",
    # 2. 19:00 前 Bet365 变盘与平手退盘（7）
    "open_line_shift_abs", "ah_open_delta", "gl_open_delta",
    "line_move_24h", "hk_move_24h", "line_move_6h", "flat_retreat_0",
    # 3. 跨庄 opening 初盘分歧（4，严格禁用 closing）
    "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff",
    "crn_vs_b365_prob_diff", "open_bm_spread",
    # 4. PitchAPI 因果滚动 xG/xGA 与净胜球基本面（6）
    "xg_edge_all", "xga_edge_all", "xg_xga_matchup", "xg_edge_r5",
    "luck_overperf_goal", "goal_diff_edge_all",
    # 5. ClubElo + 积分/赛程疲劳（5）
    "elo_diff_dir", "elo_win_prob_gap", "pts_gap_dir", "rest_days_dir", "games_7d_dir",
]

SLIM_FEAT_COLS = [
    "ah_line", "ah_p_h_dev", "gl_line", "imp_1x2_h_prob", "imp_1x2_d_prob",
    "open_line_shift_abs", "line_move_24h", "line_move_6h", "flat_retreat_0",
    "pin_vs_b365_prob_diff", "crn_vs_b365_prob_diff",
    "xg_edge_all", "xga_edge_all", "elo_diff_dir", "pts_gap_dir", "rest_days_dir",
]


def _decision_ts_utc(decision_date: pd.Series, kickoff_utc: pd.Series) -> pd.Series:
    """计算销售日 19:00 BJT（= 11:00 UTC）决策时点，且不晚于开球前 15 分钟。"""
    ko = pd.to_datetime(kickoff_utc, format="mixed", utc=True)
    # decision_date 为北京时间销售日 YYYY-MM-DD，当日 19:00 BJT = 当日 11:00 UTC
    c19 = pd.to_datetime(decision_date, format="mixed", utc=True) + pd.Timedelta(hours=11)
    cap = ko - pd.Timedelta(minutes=15)
    return c19.where(c19 <= cap, cap)


def compute_causal_team_features(
    spine: pd.DataFrame,
    pitch_stats: dict[str, dict[str, float]],
    decision_map: dict[int, pd.Timestamp],
) -> pd.DataFrame:
    """基于四联赛全量赛程脊柱，按严格 150 分钟完赛门禁因果滚动计算 xG/xGA/积分/疲劳特征。"""
    df = spine.copy()
    df["fixture_id"] = df["fixture_id"].astype(np.int64)
    df["ko_ts"] = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    df["ready_ts"] = df["ko_ts"] + pd.Timedelta(minutes=MATURITY_MIN)
    df["season_s"] = df["season"].map(base.norm_season)
    df = df.sort_values(["ko_ts", "fixture_id"], kind="mergesort").reset_index(drop=True)

    # 预先挂载每场 PitchAPI xG
    h_xg = np.full(len(df), np.nan, dtype=float)
    a_xg = np.full(len(df), np.nan, dtype=float)
    for i, pid in enumerate(df["pitch_id"].tolist()):
        if pid and str(pid) in pitch_stats:
            st = pitch_stats[str(pid)]
            h_xg[i] = float(st.get("home_xg", np.nan))
            a_xg[i] = float(st.get("away_xg", np.nan))
    df["home_xg"] = h_xg
    df["away_xg"] = a_xg

    # 仅在需要时回放：用最小堆/有序队列按 ready_ts <= decision_at 冲刷已完赛记录，杜绝任何未来泄漏
    import heapq
    pending_heap: list[tuple[int, int, tuple]] = []  # (ready_ns, seq, record)
    seq = 0

    # 按 (league, season, team_id) 维护赛季内积分、净胜球、xG/xGA 历史；按 team_id 维护跨季近期赛程时间
    pts_map: dict[tuple[str, str, int], float] = defaultdict(float)
    gp_map: dict[tuple[str, str, int], int] = defaultdict(int)
    gf_map: dict[tuple[str, str, int], float] = defaultdict(float)
    ga_map: dict[tuple[str, str, int], float] = defaultdict(float)
    xg_hist: dict[tuple[str, str, int], list[tuple[float, float]]] = defaultdict(list)
    ko_hist: dict[int, list[int]] = defaultdict(list)  # team_id -> list of kickoff_ns

    def flush_until(cutoff_ns: int) -> None:
        while pending_heap and pending_heap[0][0] <= cutoff_ns:
            _, _, rec = heapq.heappop(pending_heap)
            lg, ssn, hid, aid, hg, ag, hxg, axg, ko_ns = rec
            kh, ka = (lg, ssn, hid), (lg, ssn, aid)
            gp_map[kh] += 1
            gp_map[ka] += 1
            gf_map[kh] += hg
            ga_map[kh] += ag
            gf_map[ka] += ag
            ga_map[ka] += hg
            if hg > ag:
                pts_map[kh] += 3.0
            elif hg < ag:
                pts_map[ka] += 3.0
            else:
                pts_map[kh] += 1.0
                pts_map[ka] += 1.0
            if np.isfinite(hxg) and np.isfinite(axg):
                xg_hist[kh].append((hxg, axg))
                xg_hist[ka].append((axg, hxg))
            ko_hist[hid].append(ko_ns)
            ko_hist[aid].append(ko_ns)

    out_rows: list[dict] = []
    # 按决策时点排序计算目标场次，同时把所有已完赛场次推入 pending_heap
    # 先把所有已完赛场次一次性放入堆，再按 decision_ts 升序扫目标场次，保证严格 O(N log N)
    for row in df.itertuples(index=False):
        if pd.notna(row.home_goals) and pd.notna(row.away_goals):
            seq += 1
            rec = (
                str(row.league), str(row.season_s), int(row.home_id), int(row.away_id),
                float(row.home_goals), float(row.away_goals),
                float(row.home_xg), float(row.away_xg), int(row.ko_ts.value),
            )
            heapq.heappush(pending_heap, (int(row.ready_ts.value), seq, rec))

    # 仅对有决策时点的目标场次（或全量 spine）按 decision_ts 升序提取因果特征
    target_rows = []
    for row in df.itertuples(index=False):
        fid = int(row.fixture_id)
        if fid not in decision_map:
            continue
        dec_ts = decision_map[fid]
        target_rows.append((int(dec_ts.value), fid, row))
    target_rows.sort(key=lambda x: (x[0], x[1]))

    ns_day = 86400.0 * 1e9
    for dec_ns, fid, row in target_rows:
        flush_until(dec_ns)
        lg, ssn, hid, aid = str(row.league), str(row.season_s), int(row.home_id), int(row.away_id)
        kh, ka = (lg, ssn, hid), (lg, ssn, aid)
        gph, gpa = gp_map[kh], gp_map[ka]
        team_played_min = min(gph, gpa)

        # 场均积分与场均净胜球差（贝叶斯轻度平滑，避免前几轮极端值）
        ppg_h = (pts_map[kh] + 4.0) / (gph + 3.0)
        ppg_a = (pts_map[ka] + 4.0) / (gpa + 3.0)
        gd_h = (gf_map[kh] - ga_map[kh]) / (gph + 3.0)
        gd_a = (gf_map[ka] - ga_map[ka]) / (gpa + 3.0)

        # PitchAPI 因果 xG / xGA 与运气超额（进球 - xG）
        xh, xa = xg_hist[kh], xg_hist[ka]
        if xh and xa:
            h_xgf = float(np.mean([v[0] for v in xh]))
            h_xga = float(np.mean([v[1] for v in xh]))
            a_xgf = float(np.mean([v[0] for v in xa]))
            a_xga = float(np.mean([v[1] for v in xa]))
            xg_edge_all = (h_xgf - h_xga) - (a_xgf - a_xga)
            xga_edge_all = a_xga - h_xga  # 正值代表主队防守更稳
            xg_xga_matchup = (h_xgf + a_xga) - (a_xgf + h_xga)
            h_r5 = xh[-5:]
            a_r5 = xa[-5:]
            xg_edge_r5 = float(np.mean([v[0] - v[1] for v in h_r5]) - np.mean([v[0] - v[1] for v in a_r5]))
            # 运气超额：实际净胜球均差 - xG 净胜球均差
            luck_goal = ((gf_map[kh] - ga_map[kh]) / max(gph, 1) - (h_xgf - h_xga)) - (
                (gf_map[ka] - ga_map[ka]) / max(gpa, 1) - (a_xgf - a_xga)
            )
        else:
            xg_edge_all = xga_edge_all = xg_xga_matchup = xg_edge_r5 = luck_goal = np.nan

        # 赛程疲劳：距上一场天数（上限 14 天）与近 7 天已赛场次差
        ko_ns = int(row.ko_ts.value)
        h_kos, a_kos = ko_hist[hid], ko_hist[aid]
        rest_h = min((ko_ns - h_kos[-1]) / ns_day, 14.0) if h_kos else 7.0
        rest_a = min((ko_ns - a_kos[-1]) / ns_day, 14.0) if a_kos else 7.0
        g7_h = sum(1 for t in h_kos[-4:] if (ko_ns - t) <= 7.0 * ns_day)
        g7_a = sum(1 for t in a_kos[-4:] if (ko_ns - t) <= 7.0 * ns_day)

        out_rows.append({
            "main_fixture_id": np.int64(fid),
            "team_played_min": int(team_played_min),
            "xg_edge_all": xg_edge_all,
            "xga_edge_all": xga_edge_all,
            "xg_xga_matchup": xg_xga_matchup,
            "xg_edge_r5": xg_edge_r5,
            "luck_overperf_goal": luck_goal,
            "goal_diff_edge_all": gd_h - gd_a,
            "pts_gap_dir": ppg_h - ppg_a,
            "rest_days_dir": rest_h - rest_a,
            "games_7d_dir": float(g7_h - g7_a),
        })
    return pd.DataFrame(out_rows)


def extract_b365_early_moves(
    conn,
    fids: list[int],
    decision_map: dict[int, pd.Timestamp],
) -> pd.DataFrame:
    """只读提取 Bet365 亚洲盘在 19:00 决策时点前的 24h/6h 盘口与水位走势（绝不碰决策后 tick）。"""
    # 预先将每个 fixture 的截止、-6h、-24h 转为 UTC ISO 字符串，直接做字符串比较（比逐 tick pd.Timestamp 快 50 倍）
    lim_s = {fid: ts.strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in decision_map.items()}
    t6_s = {fid: (ts - pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in decision_map.items()}
    t24_s = {fid: (ts - pd.Timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in decision_map.items()}

    out: dict[int, dict[str, float]] = {
        fid: {"line_move_24h": np.nan, "hk_move_24h": np.nan, "line_move_6h": np.nan, "flat_retreat_0": 0.0}
        for fid in fids
    }
    for batch in text_id_batches(fids, size=800):
        marks = ",".join("?" for _ in batch)
        sql = (
            f"SELECT fixture_id, ticks_json FROM fixture_odds_history "
            f"WHERE bookmaker='bet365' AND market='asian' AND fixture_id IN ({marks})"
        )
        for fid_raw, raw in conn.execute(sql, batch).fetchall():
            if not raw:
                continue
            fid = int(fid_raw)
            lim = lim_s.get(fid)
            if lim is None:
                continue
            ticks = decode_json(raw)
            if not isinstance(ticks, list):
                continue
            valid = []
            for tk_item in ticks:
                if tk_item.get("minute") is not None:
                    continue
                rec_s = tk_item.get("recorded_at")
                if not rec_s:
                    continue
                cur_s = rec_s[:19] if (rec_s.endswith("Z") or rec_s.endswith("+00:00")) else str(rec_s)[:19]
                if cur_s > lim:
                    continue
                ln, h, a = tk_item.get("line"), tk_item.get("home"), tk_item.get("away")
                if ln is not None and h and a and float(h) > 1.0 and float(a) > 1.0:
                    valid.append((cur_s, float(ln), float(h) - 1.0))
            if not valid:
                continue
            valid.sort(key=lambda x: x[0])
            open_ln = valid[0][1]
            cur_ln, cur_hk = valid[-1][1], valid[-1][2]
            # 取 <= t24 / <= t6 的最后一个合法 tick；若开盘晚于 t24/t6 则回退到最早合法开盘 tick
            c24 = [v for v in valid if v[0] <= t24_s[fid]]
            c6 = [v for v in valid if v[0] <= t6_s[fid]]
            ref24 = c24[-1] if c24 else valid[0]
            ref6 = c6[-1] if c6 else valid[0]
            out[fid] = {
                "line_move_24h": cur_ln - ref24[1],
                "hk_move_24h": cur_hk - ref24[2],
                "line_move_6h": cur_ln - ref6[1],
                "flat_retreat_0": 1.0 if (abs(cur_ln) < 1e-6 and abs(cur_ln - open_ln) > 1e-6) else 0.0,
            }
    return pd.DataFrame([{"main_fixture_id": np.int64(fid), **vals} for fid, vals in out.items()])


def extract_opening_cross_book(conn, fids: list[int]) -> pd.DataFrame:
    """只读提取 fixture_odds_multi 的 opening 初盘跨庄价差（复用 _extract_opening_multi，严禁读 closing）。"""
    per_fid: dict[int, dict[str, dict]] = defaultdict(dict)
    for batch in text_id_batches(fids, size=800):
        marks = ",".join("?" for _ in batch)
        sql = (
            f"SELECT fixture_id, bookmaker, odds_json FROM fixture_odds_multi "
            f"WHERE bookmaker IN ('pinnacle','crown','bet365') AND fixture_id IN ({marks}) AND odds_json IS NOT NULL"
        )
        for fid_raw, bm, oj in conn.execute(sql, batch).fetchall():
            per_fid[int(fid_raw)][str(bm)] = _extract_opening_multi(oj)

    rows = []
    for fid in fids:
        bms = per_fid.get(fid, {})
        b365 = bms.get("bet365", {})
        pin = bms.get("pinnacle", {})
        crn = bms.get("crown", {})

        # 1X2 主胜隐含概率跨庄差与三庄分歧度
        p_b = b365.get("1x2", (None, None, None))[0]
        p_p = pin.get("1x2", (None, None, None))[0]
        p_c = crn.get("1x2", (None, None, None))[0]
        pin_prob_diff = (p_p - p_b) if (p_p is not None and p_b is not None) else np.nan
        crn_prob_diff = (p_c - p_b) if (p_c is not None and p_b is not None) else np.nan
        probs = [x for x in (p_b, p_p, p_c) if x is not None]
        bm_spread = float(max(probs) - min(probs)) if len(probs) >= 2 else np.nan

        # 亚盘 opening 盘口差
        ah_b = b365.get("asian_handicap", (None, None, None))[0]
        ah_p = pin.get("asian_handicap", (None, None, None))[0]
        pin_line_diff = (ah_p - ah_b) if (ah_p is not None and ah_b is not None) else np.nan

        rows.append({
            "main_fixture_id": np.int64(fid),
            "pin_vs_b365_prob_diff": pin_prob_diff,
            "pin_vs_b365_line_diff": pin_line_diff,
            "crn_vs_b365_prob_diff": crn_prob_diff,
            "open_bm_spread": bm_spread,
        })
    return pd.DataFrame(rows)


def build_or_load_m2_fullfeat(refresh: bool = False) -> pd.DataFrame:
    """构建并缓存 M2 四联赛 19:00 真早盘全特征底表。"""
    if CACHE_PATH.exists() and not refresh:
        return pd.read_parquet(CACHE_PATH)

    t0 = time.perf_counter()
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    eligible = (
        jc_raw.main_fixture_id.notna()
        & (jc_raw.domain == "M2")
        & jc_raw.league_name.isin(M2_JC_LEAGUE_NAMES)
        & jc_raw.season.isin(ALL_SEASONS)
        & ~jc_raw.early_excluded.fillna(True)
        & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate
        & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    m2 = jc_raw.loc[eligible].copy().reset_index(drop=True)
    m2["main_fixture_id"] = m2["main_fixture_id"].astype(np.int64)
    m2["match_id"] = m2["match_id"].astype(np.int64)
    m2["decision_ts"] = _decision_ts_utc(m2["decision_date"], m2["kickoff_utc"])
    dec_map = dict(zip(m2["main_fixture_id"].tolist(), m2["decision_ts"].tolist()))
    fids = sorted(dec_map.keys())
    print(f"[1/4] 筛选 M2 四联赛合格早盘 {len(m2)} 场 ({time.perf_counter()-t0:.2f}s)", flush=True)

    # 1. 四联赛全量赛程脊柱 + PitchAPI xG 统计
    t1 = time.perf_counter()
    spine = build_match_spine(db_path=DB, leagues=M2_LEAGUES, seasons=ALL_SEASONS)
    pids = {str(x) for x in spine["pitch_id"].dropna().tolist() if str(x)}
    with open_readonly_db(DB) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        pitch_stats, _ = _parse_pitch_metrics(conn.cursor(), pids)
        moves_df = extract_b365_early_moves(conn, fids, dec_map)
        cross_df = extract_opening_cross_book(conn, fids)
    print(f"[2/4] 主库只读提取完成 (spine={len(spine)}, pitch={len(pitch_stats)}, {time.perf_counter()-t1:.2f}s)", flush=True)

    # 2. 因果滚动基本面（严格 150min 门禁）
    t2 = time.perf_counter()
    team_df = compute_causal_team_features(spine, pitch_stats, dec_map)
    m2 = m2.merge(team_df, on="main_fixture_id", how="left")
    m2 = m2.merge(moves_df, on="main_fixture_id", how="left")
    m2 = m2.merge(cross_df, on="main_fixture_id", how="left")
    print(f"[3/4] 因果特征组装完成 ({time.perf_counter()-t2:.2f}s)", flush=True)

    # 3. Prior_V2 与市场锚特征
    prior_v2, lh_m2, la_m2, _ = m12.build_m2_prior_and_features(m2)
    p3_early = mm.devig(mm.quotes(m2, "ww"), power=True)
    ah_h = m2["ww_ah_h"].to_numpy(dtype=float)
    ah_a = m2["ww_ah_a"].to_numpy(dtype=float)
    gl_o = m2["ww_total_o"].to_numpy(dtype=float)
    gl_u = m2["ww_total_u"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ah_p_h = (1.0 / ah_h) / (1.0 / ah_h + 1.0 / ah_a)
        gl_p_o = (1.0 / gl_o) / (1.0 / gl_o + 1.0 / gl_u)

    ah_line = m2["ww_ah_line"].to_numpy(dtype=float)
    ah_open = m2["ww_open_ah_line"].to_numpy(dtype=float)
    gl_line = m2["ww_total_line"].to_numpy(dtype=float)
    gl_open = m2["ww_open_total_line"].to_numpy(dtype=float)
    elo_diff = m2["club_elo_diff"].to_numpy(dtype=float) / 400.0
    elo_win = 1.0 / (1.0 + np.power(10.0, -elo_diff))

    m2["Prior_V2"] = list(prior_v2)
    m2["v2_lh"] = lh_m2
    m2["v2_la"] = la_m2
    m2["ah_line"] = ah_line
    m2["ah_p_h_dev"] = ah_p_h - 0.5
    m2["gl_line"] = gl_line
    m2["gl_p_o_dev"] = gl_p_o - 0.5
    m2["imp_1x2_h_prob"] = p3_early[:, 0]
    m2["imp_1x2_d_prob"] = p3_early[:, 1]
    m2["ah_open_delta"] = ah_line - ah_open
    m2["gl_open_delta"] = gl_line - gl_open
    m2["open_line_shift_abs"] = np.abs(ah_line - ah_open)
    m2["elo_diff_dir"] = elo_diff
    m2["elo_win_prob_gap"] = elo_win - p3_early[:, 0]

    # 仅保留缓存必要列（去掉 Timestamp 时区列避免跨版本 parquet 差异）
    m2 = m2.drop(columns=["decision_ts"])
    m2.to_parquet(CACHE_PATH, index=False)
    print(f"[4/4] 缓存落盘 {CACHE_PATH.name}，总耗时 {time.perf_counter()-t0:.2f}s", flush=True)
    return m2


def fit_structured_linear_fast(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    l2: float,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """与 base.fit_structured_linear 数学等价的极速暖启动求解器（手写 softmax + 热启动）。"""
    n, p = X_tr.shape
    w_norm = (sw / sw.sum()).astype(np.float64)
    rows = np.arange(n)
    X64 = np.ascontiguousarray(X_tr, dtype=np.float64)
    Xva64 = np.ascontiguousarray(X_va, dtype=np.float64)
    lp_tr = np.ascontiguousarray(logp_tr, dtype=np.float64)
    lp_va = np.ascontiguousarray(logp_va, dtype=np.float64)
    dir_v, drw_v, spr_v = base.DIR_VEC, base.DRAW_VEC, base.SPREAD_VEC

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        tau, b_draw = theta[0], theta[1]
        w_dir = theta[2 : 2 + p]
        w_drw = theta[2 + p : 2 + 2 * p]
        w_spr = theta[2 + 2 * p : 2 + 3 * p]
        logits = (
            tau * lp_tr
            + b_draw * drw_v
            + (X64 @ w_dir)[:, None] * dir_v
            + (X64 @ w_drw)[:, None] * drw_v
            + (X64 @ w_spr)[:, None] * spr_v
        )
        probs = abl.fast_softmax(logits)
        nll = -float(np.sum(w_norm * np.log(np.clip(probs[rows, y_tr], 1e-12, 1.0))))
        reg = 0.5 * l2 * (float(np.dot(w_dir, w_dir) + np.dot(w_drw, w_drw) + np.dot(w_spr, w_spr)))
        reg += 0.5 * 0.05 * ((tau - 1.0) ** 2 + b_draw ** 2)

        diff = probs
        diff[rows, y_tr] -= 1.0
        wdiff = diff * w_norm[:, None]
        g_tau = float(np.sum(wdiff * lp_tr)) + 0.05 * (tau - 1.0)
        g_bdraw = float(np.sum(wdiff[:, 3])) + 0.05 * b_draw
        g_wdir = X64.T @ (wdiff @ dir_v) + l2 * w_dir
        g_wdrw = X64.T @ wdiff[:, 3] + l2 * w_drw
        g_wspr = X64.T @ (wdiff @ spr_v) + l2 * w_spr
        return nll + reg, np.concatenate(([g_tau, g_bdraw], g_wdir, g_wdrw, g_wspr))

    if x0 is None:
        init = np.zeros(2 + 3 * p, dtype=np.float64)
        init[0] = 1.0
    else:
        init = x0.copy()
    bounds = [(0.6, 1.5), (-0.5, 0.5)] + [(-1.0, 1.0)] * (3 * p)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
    th = res.x
    logits_va = (
        th[0] * lp_va
        + th[1] * drw_v
        + (Xva64 @ th[2 : 2 + p])[:, None] * dir_v
        + (Xva64 @ th[2 + p : 2 + 2 * p])[:, None] * drw_v
        + (Xva64 @ th[2 + 2 * p : 2 + 3 * p])[:, None] * spr_v
    )
    return abl.fast_softmax(logits_va), th


def run_rolling_models(m2: pd.DataFrame, feat_specs: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """按销售月严格因果滚动训练全特征与精简特征的暖启动线性残差模型。"""
    ko_ts = pd.to_datetime(m2["kickoff_utc"], format="mixed", utc=True)
    ko_ns = ko_ts.astype("int64").to_numpy()
    ready_ns = (ko_ts + pd.Timedelta(minutes=MATURITY_MIN)).astype("int64").to_numpy()
    window = pd.to_datetime(m2["decision_date"]).dt.strftime("%Y-%m").to_numpy()
    y = (m2["home_goals"] - m2["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    prior_v2 = np.stack(m2["Prior_V2"].to_numpy())
    logp = np.log(np.clip(prior_v2, 1e-12, 1.0))
    rel_round = (ko_ns - ko_ns.min()) / (7.0 * 86400.0 * 1e9)

    eval_mask = m2["season"].isin((*DEV_SEASONS, REF_SEASON)).to_numpy()
    windows = sorted(np.unique(window[eval_mask]).tolist())
    out: dict[str, np.ndarray] = {}

    for spec_name, cols in feat_specs.items():
        X_all = m2[cols].to_numpy(dtype=np.float32)
        for l2 in L2_GRID:
            out[f"{spec_name}_l2_{int(round(l2*100)):03d}"] = prior_v2.copy()

        # 跨窗暖启动：每个 l2 保留上一月解作为下一月初值，收敛步数降约 5 倍
        prev_th: dict[float, np.ndarray | None] = {l2: None for l2 in L2_GRID}
        for wid in windows:
            start_ns = int(pd.Timestamp(f"{wid}-01", tz="UTC").value)
            va_idx = np.flatnonzero(window == wid)
            tr_idx = np.flatnonzero(ready_ns < start_ns)
            if len(va_idx) == 0 or len(tr_idx) < 200:
                continue
            assert int(ready_ns[tr_idx].max()) < start_ns
            assert int(ko_ns[va_idx].min()) >= start_ns

            ref_r = float(rel_round[tr_idx].max()) + 1.0
            sw = compute_time_weights(rel_round[tr_idx], ref_round=ref_r, decay=DECAY)
            X_tr, X_va = base.standardize_train_valid(X_all[tr_idx], X_all[va_idx])

            warm = None
            for l2 in L2_GRID:
                init_x = prev_th[l2] if prev_th[l2] is not None else warm
                pred_va, th = fit_structured_linear_fast(
                    logp[tr_idx], X_tr, y[tr_idx], sw, logp[va_idx], X_va, l2=l2, x0=init_x
                )
                prev_th[l2] = th
                warm = th
                out[f"{spec_name}_l2_{int(round(l2*100)):03d}"][va_idx] = pred_va
    return out


def format_standard_row(name: str, res: dict[str, dict]) -> str:
    """按评估规范输出零括号混排单行横表行。"""
    d, o = res["Dev"], res[REF_SEASON]
    hr = f"{d['hit_rate']*100:.1f}%" if np.isfinite(d["hit_rate"]) else "-"
    ao = f"{d['avg_odds']:.2f}" if np.isfinite(d["avg_odds"]) else "-"
    roi = f"{d['roi']*100:+.2f}%" if np.isfinite(d["roi"]) else "-"
    ohr = f"{o['hit_rate']*100:.1f}%" if np.isfinite(o["hit_rate"]) else "-"
    return (
        f"| {name} | {d['bets']} | {d['bpw']:.2f} | {hr} | {ao} | {d['profit']:+.2f}u | "
        f"{d['dd']:.2f}u | {roi} | {d['ls_b']} | {d['ls_d']} | {o['bets']} | {ohr} | {o['profit']:+.2f}u |"
    )


def main() -> None:
    t_all = time.perf_counter()
    m2 = build_or_load_m2_fullfeat(refresh=False)

    # 1. 特征非空率快检（23/24~26/27）
    eval_m2 = m2[m2["season"].isin((*DEV_SEASONS, REF_SEASON))].copy()
    feat_cov = {c: float(eval_m2[c].notna().mean() * 100.0) for c in FULL_FEAT_COLS}

    # 2. 严格因果滚动训练（全特征 28 项 vs 精简 16 项 × 4 档 l2）
    t_fit = time.perf_counter()
    feat_specs = {"M2F_full28": FULL_FEAT_COLS, "M2F_slim16": SLIM_FEAT_COLS}
    preds = run_rolling_models(m2, feat_specs)
    for k, arr in preds.items():
        m2[k] = list(arr)
    fit_sec = time.perf_counter() - t_fit
    print(f"[滚动训练完成] {len(preds)} 组模型 × 36 窗，耗时 {fit_sec:.2f}s", flush=True)

    # 3. 7 档 LogLoss 分季评估（仅评 23/24~26/27）
    m2_eval = m2[m2["season"].isin((*DEV_SEASONS, REF_SEASON))].copy().reset_index(drop=True)
    y_m2 = (m2_eval["home_goals"] - m2_eval["away_goals"]).astype(int).clip(-3, 3).to_numpy() + 3
    s_m2 = m2_eval["season"].to_numpy()
    dev_mask = np.isin(s_m2, DEV_SEASONS)
    oos_mask = s_m2 == REF_SEASON

    model_order = ["Prior_V2", *list(preds.keys())]
    ll_rows = []
    best_model = "Prior_V2"
    best_dev_ll = 999.0
    for mc in model_order:
        p7 = np.stack(m2_eval[mc].to_numpy())
        ll_dev = m12.ll7(p7[dev_mask], y_m2[dev_mask])
        ll_oos = m12.ll7(p7[oos_mask], y_m2[oos_mask])
        s_lls = [m12.ll7(p7[s_m2 == s], y_m2[s_m2 == s]) for s in DEV_SEASONS]
        ll_rows.append((mc, s_lls[0], s_lls[1], s_lls[2], ll_dev, ll_oos))
        if mc != "Prior_V2" and ll_dev < best_dev_ll:
            best_dev_ll = ll_dev
            best_model = mc

    # 落盘 OOF 供复核（严禁入 Git）
    m2_eval[["main_fixture_id", "season", "league_name", "decision_date", "team_played_min", "Prior_V2", best_model]].to_parquet(
        OOF_PATH, index=False
    )

    # 4. 拼合 M1（V2_lin_l2_120 现役定版）与 M2 最优专属模型，评估主任 2 串 1（R5+, cap=1）
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    m1_elig = (
        jc_raw.main_fixture_id.notna()
        & (jc_raw.domain == "M1")
        & jc_raw.season.isin((*DEV_SEASONS, REF_SEASON))
        & ~jc_raw.early_excluded.fillna(True)
        & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate
        & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    m1_jc = jc_raw.loc[m1_elig].copy()
    m1_jc["main_fixture_id"] = m1_jc["main_fixture_id"].astype(np.int64)
    m1_jc["match_id"] = m1_jc["match_id"].astype(np.int64)
    tpm = m12.load_team_played_min_all_leagues()
    m1_jc = m1_jc.merge(tpm, on="main_fixture_id", how="left")

    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(
        oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner"
    ).rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "p7_v2"})
    m1_part = m1_jc.merge(m1_map, on="main_fixture_id", how="inner")

    keep_cols = [
        "match_id", "main_fixture_id", "season", "domain", "league_name", "decision_date",
        "home_goals", "away_goals", "goal_line", "team_played_min",
        "cutoff_had_h", "cutoff_had_d", "cutoff_had_a",
        "cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a",
        "v2_lh", "v2_la", "p7_v2",
    ]
    m2_eval_best = m2_eval.copy()
    m2_eval_best["p7_v2"] = m2_eval_best[best_model]
    joint = pd.concat([m1_part[keep_cols], m2_eval_best[keep_cols]], ignore_index=True)
    joint_r5 = abl.apply_round_guard(joint, 5).reset_index(drop=True)
    m1_r5 = joint_r5[joint_r5["domain"] == "M1"].reset_index(drop=True)
    m2_r5 = joint_r5[joint_r5["domain"] == "M2"].reset_index(drop=True)

    # 固定活跃销售周分母
    days_all = joint[["decision_date", "season"]].drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    rules = [
        ("稳胆配价值(腿>=1.15,[2.00,2.70])", 1.15, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": None}),
        ("原偏稳(腿>=1.25,[1.80,3.50])", 1.25, {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 3.50, "cap": 1, "ranking": "p_hit", "max_daily": None}),
    ]

    # 组装报告并打印
    lines = [
        "# JC-V3.3 M2 四联赛全特征专属模型验真报告",
        "",
        f"- 覆盖联赛：英冠 / 葡超 / 荷甲 / 德乙（剔除法乙），合格早盘总场次 `{len(m2)}`（`23/24~26/27` 共 `{len(m2_eval)}` 场，`R5+` 共 `{len(m2_r5)}` 场）。",
        f"- 防泄漏口径：19:00 BJT 真早盘，`fixture_odds_multi` 仅读 `opening`（禁用 `closing`），历史统计严格 `kickoff_utc + 150min <= decision_at`。",
        f"- 耗时：滚动训练 `{fit_sec:.2f}s`，全流程 `{time.perf_counter()-t_all:.2f}s`；Dev 7 档 LogLoss 最优 M2 模型：`{best_model}`（`{best_dev_ll:.5f}`）。",
        "",
        "## 1. M2 四联赛 7 档 LogLoss 分季对比（`23/24~26/27`）",
        "",
        "| 模型 | 23/24 | 24/25 | 25/26 | Dev 汇总 | 26/27 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mc, l23, l24, l25, ldev, loos in ll_rows:
        mark = "**" if mc == best_model else ""
        lines.append(f"| {mark}{mc}{mark} | {l23:.5f} | {l24:.5f} | {l25:.5f} | {mark}{ldev:.5f}{mark} | {loos:.5f} |")

    lines.extend([
        "",
        "## 2. 主任 2 串 1 标准单行横表（`R5+`, `cap = 1`, 无单平）",
        "",
        "| 池子与规则 | Dev 注数 | Dev 周均 | Dev 命中 | Dev 均赔 | Dev 实盘 PnL | Dev 日回撤 | Dev ROI | 连黑单 | 连亏日 | 26/27 注数 | 26/27 命中 | 26/27 实盘 PnL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    season_detail_rows = []
    combo_lines = []
    pools = [("M1 单独", m1_r5), (f"M2 单独({best_model})", m2_r5), (f"M1+M2 联合({best_model})", joint_r5)]
    # 额外把 M2 单独按另一个特征族最优模型也跑一次，防全特征 vs 精简特征单挑偏差
    other_pref = "M2F_slim16" if best_model.startswith("M2F_full28") else "M2F_full28"
    other_best = min([r for r in ll_rows if r[0].startswith(other_pref)], key=lambda x: x[4])[0]
    m2_r5_other = m2_r5.copy()
    m2_r5_other["p7_v2"] = m2_eval.set_index("main_fixture_id").loc[m2_r5_other["main_fixture_id"], other_best].to_numpy()
    pools.append((f"M2 单独({other_best})", m2_r5_other))

    for pname, frame in pools:
        for rname, lmin, rule in rules:
            lgs = m12.build_legs_with_domain(frame, "p7_v2", "v2_lh", "v2_la", lmin)
            books = m12.pair_days_with_domain(lgs, min_total_odds=1.80)
            res, ledger = m12.eval_with_breakdown(books, rule, days_all)
            lines.append(format_standard_row(f"{pname} · {rname}", res))
            if rname.startswith("稳胆配价值"):
                for s in (*DEV_SEASONS, REF_SEASON):
                    n_elig = int((frame["season"] == s).sum())
                    rs = res[s]
                    rate = rs["bets"] / max(n_elig, 1) * 100.0
                    hr_s = f"{rs['hit_rate']*100:.1f}%" if np.isfinite(rs["hit_rate"]) else "-"
                    roi_s = f"{rs['roi']*100:+.2f}%" if np.isfinite(rs["roi"]) else "-"
                    season_detail_rows.append(
                        f"| {pname} | {s} | {n_elig} | {rs['bets']} | {rate:.2f}% | {hr_s} | {rs['profit']:+.2f}u | {rs['dd']:.2f}u | {roi_s} | {rs['ls_b']} | {rs['ls_d']} |"
                    )
                if pname.startswith("M1+M2 联合"):
                    dev_l = ledger[ledger["season"].isin(DEV_SEASONS)]
                    oos_l = ledger[ledger["season"] == REF_SEASON]
                    for cb in ("M1+M1", "M1+M2", "M2+M2"):
                        g = dev_l[dev_l["combo"] == cb]
                        go = oos_l[oos_l["combo"] == cb]
                        d_hr = f"{g['hit'].mean()*100:.1f}%" if len(g) else "-"
                        d_roi = f"{g['profit'].mean()*100:+.2f}%" if len(g) else "-"
                        o_hr = f"{go['hit'].mean()*100:.1f}%" if len(go) else "-"
                        combo_lines.append(
                            f"| {cb} | {len(g)} | {d_hr} | {g['profit'].sum():+.2f}u | {d_roi} | {len(go)} | {o_hr} | {go['profit'].sum():+.2f}u |"
                        )

    lines.extend([
        "",
        "## 3. 稳胆配价值规则分季逐年明细与出单率检查",
        "",
        "| 池子 | 赛季 | 有效场次 (R5+) | 注数 | 出单率 | 命中率 | 实盘 PnL | 日回撤 | ROI | 连黑单 | 连亏日 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *season_detail_rows,
        "",
        "## 4. M1+M2 联合池结构拆解（稳胆配价值）",
        "",
        "| 票型组合 | Dev 注数 | Dev 命中 | Dev 实盘 PnL | Dev ROI | 26/27 注数 | 26/27 命中 | 26/27 实盘 PnL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *combo_lines,
        "",
        "## 5. 关键特征覆盖率（`23/24~26/27` 合格早盘）",
        "",
        "- `xg_edge_all`: " + f"{feat_cov['xg_edge_all']:.1f}%，`line_move_24h`: {feat_cov['line_move_24h']:.1f}%，`pin_vs_b365_prob_diff`: {feat_cov['pin_vs_b365_prob_diff']:.1f}%，`crn_vs_b365_prob_diff`: {feat_cov['crn_vs_b365_prob_diff']:.1f}%，`elo_diff_dir`: {feat_cov['elo_diff_dir']:.1f}%。",
    ])

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    main()
