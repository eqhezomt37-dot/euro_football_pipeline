"""五大联赛 V3.3 C1 (L5b + 方案 C) 6 大未用库存极速只读快筛脚本。

核心目标：
1. 不重训 36 窗模型，复用 EXP-V34-DRIFT/selected.parquet 并叠加现役方案 C 牌盘强上漂硬熔断
   （delta_log_mkt > +0.06，零参数泊松均值反解），得到精确现役基线原单 B0；
2. 严格只读本地 SQLite（data/europe_football.sqlite3 与 data/jingcai_lottery.sqlite3），
   按主键精确过滤 + 单趟因果流式累计，在数十秒内提取 6 大库存最具代表性的 28 项核心特征；
3. 输出专家点名的 S1 第 0 关数据覆盖与时序资格表，以及全部 6 大矿区特征在固定现役原单上的
   有效覆盖率、与现役重叠度、控制原概率后的黑单残差偏相关、四季逐季同向性及 Top-15% 风险尾部体检。
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import math
import re
import sqlite3
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT, ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.common import DB, FIVEDOLLAR_LEAGUES, decode_json, open_readonly_db
from core.settlement import effective_cards
from core.zc_elo import _asof_elo, _normal_elo
from model.core.strategy_plugins import (
    CARD_DRIFT_CLIP_ABS,
    CARD_DRIFT_DECAY,
    CARD_DRIFT_LEVEL_MARKETS,
    CARD_DRIFT_PRIOR_GLOBAL,
    CARD_DRIFT_PRIOR_LEAGUE,
    evaluate_card_drift_breaker,
)
from model.features.match_spine import build_match_spine
from model.features.v2_loaders import _load_espn_lineups, _select_tm_market_value
from model.features.water_lines import de_vig_prob, solve_poisson_total_mean

OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "report.md"
SELECTED_PQ = ROOT / "research" / "experiments" / "EXP-V34-DRIFT" / "selected.parquet"
JC_DB = ROOT / "data" / "jingcai_lottery.sqlite3"
BIG5 = ("英超", "西甲", "意甲", "德甲", "法甲")
BIG5_IDS = tuple(FIVEDOLLAR_LEAGUES[lg] for lg in BIG5)
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
ALL_SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
CARD_BREAKER_THRESHOLD = 0.06


def _log(step: int, total: int, msg: str, t0: float, t_step: float) -> float:
    now = time.perf_counter()
    elapsed = now - t0
    rem = elapsed * (total - step) / max(step, 1)
    print(
        f"[{step}/{total}] {msg} | 本步 {now - t_step:.1f}s | 累计 {elapsed:.1f}s | 预计余 {rem:.1f}s",
        flush=True,
    )
    return now


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s:
        return None
    # 处理如 "24 (56%)" 或 "12/20" 格式，提取首个实数
    m = re.match(r"^-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    f = float(m.group(0))
    return f if math.isfinite(f) else None


def _parse_ts_sec(ts: Any) -> float | None:
    """将 ISO 时间快速解析为 UTC Unix 秒（标准库路径，比 pd.Timestamp 快 ~50x）。"""
    if not ts:
        return None
    if isinstance(ts, datetime):
        return (ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts).timestamp()
    s = str(ts).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _de_vig_1x2(h: Any, d: Any, a: Any) -> tuple[float, float, float] | None:
    oh, od, oa = _to_float(h), _to_float(d), _to_float(a)
    if not oh or not od or not oa or oh <= 1.0 or od <= 1.0 or oa <= 1.0:
        return None
    ih, id_, ia = 1.0 / oh, 1.0 / od, 1.0 / oa
    tot = ih + id_ + ia
    if tot <= 0:
        return None
    return ih / tot, id_ / tot, ia / tot


def _gap_1x2(h: Any, d: Any, a: Any) -> float | None:
    probs = _de_vig_1x2(h, d, a)
    if probs is None:
        return None
    ph, _, pa = probs
    if ph <= 1e-9 or pa <= 1e-9:
        return None
    return abs(math.log(ph / pa))


def _eff_line_fast(line: Any, o1: Any, o2: Any, slope: float = 0.50) -> float | None:
    """快速双边去水等效线（仅用于同场 6h 变盘幅与多庄初盘差计算）。"""
    ln, v1, v2 = _to_float(line), _to_float(o1), _to_float(o2)
    if ln is None:
        return None
    if v1 and v2 and v1 > 1.0 and v2 > 1.0:
        p1 = de_vig_prob(v1, v2)
        if p1 is not None:
            return float(ln + slope * (float(p1) - 0.5))
    return float(ln)


def _compute_plan_c_delta_map(con: sqlite3.Connection) -> dict[int, float]:
    """按现役线上方案 C 口径（零参数泊松反解 + 150min 成熟门禁 + 分层衰减）计算全五大 delta_log_mkt。"""
    ph = ",".join("?" for _ in BIG5_IDS)
    id_to_lg = {v: k for k, v in FIVEDOLLAR_LEAGUES.items()}
    rows = con.execute(
        f"""
        SELECT f.fixture_id, f.league_id, f.kickoff_utc, f.home_yellows, f.home_reds,
               f.away_yellows, f.away_reds, o.bet365_json, e.events_json
        FROM fixtures f
        LEFT JOIN fixture_odds o ON o.fixture_id = f.fixture_id
        LEFT JOIN fixture_events e ON e.fixture_id = f.fixture_id
        WHERE f.league_id IN ({ph}) AND f.status = 'finished'
        ORDER BY f.kickoff_utc, f.fixture_id
        """,
        BIG5_IDS,
    ).fetchall()

    records = []
    for fid, lid, ko_s, hy, hr, ay, ar, ojson, ejson in rows:
        ko = _parse_ts_sec(ko_s)
        if ko is None:
            continue
        mu_mkt = None
        if ojson:
            try:
                od = decode_json(ojson)
                cl = od.get("card_line") if isinstance(od, dict) else None
                if isinstance(cl, dict):
                    q = cl.get("closing") if isinstance(cl.get("closing"), dict) else cl.get("opening")
                    if not isinstance(q, dict):
                        q = cl
                    mu_mkt = solve_poisson_total_mean(q.get("line"), q.get("over"), q.get("under"), is_hk=False)
            except Exception:
                mu_mkt = None
        # 有效总牌数（两黄变红口径）
        tot_cards = None
        if hy is not None and ay is not None:
            hc = effective_cards(hy, hr or 0, ejson, "home")
            ac = effective_cards(ay, ar or 0, ejson, "away")
            if hc is not None and ac is not None:
                tot_cards = float(hc + ac)
        records.append((int(fid), id_to_lg.get(int(lid), ""), ko, ko + 9000.0, tot_cards, mu_mkt))

    # 严格因果双指针推进：仅吸收 ready_at <= cur_kickoff - 1200s (T-20) 的成熟比赛
    records.sort(key=lambda r: (r[2], r[0]))
    ready_sorted = sorted([r for r in records if r[4] is not None and r[5] is not None and r[5] > 0.2], key=lambda r: r[3])
    ptr = 0
    n_ready = len(ready_sorted)
    g_y = g_m = g_n = 0.0
    lg_st: dict[str, list[float]] = {}
    delta_map: dict[int, float] = {}

    for fid, lg, ko, _, _, _ in records:
        cutoff = ko - 1200.0
        while ptr < n_ready and ready_sorted[ptr][3] <= cutoff:
            _, rlg, _, _, ry, rm = ready_sorted[ptr]
            g_y = CARD_DRIFT_DECAY * g_y + ry
            g_m = CARD_DRIFT_DECAY * g_m + rm
            g_n = CARD_DRIFT_DECAY * g_n + 1.0
            st = lg_st.get(rlg)
            if st is None:
                lg_st[rlg] = [ry, rm, 1.0]
            else:
                st[0] = CARD_DRIFT_DECAY * st[0] + ry
                st[1] = CARD_DRIFT_DECAY * st[1] + rm
                st[2] = CARD_DRIFT_DECAY * st[2] + 1.0
            ptr += 1

        b_g = 0.0
        if g_m > 1e-6:
            raw_g = math.log(max(g_y, 1e-6) / max(g_m, 1e-6))
            b_g = (g_n * raw_g) / (g_n + CARD_DRIFT_PRIOR_GLOBAL)
        st = lg_st.get(lg)
        if st is not None and st[1] > 1e-6:
            raw_lg = math.log(max(st[0], 1e-6) / max(st[1], 1e-6))
            b_lg = (st[2] * raw_lg + CARD_DRIFT_PRIOR_LEAGUE * b_g) / (st[2] + CARD_DRIFT_PRIOR_LEAGUE)
        else:
            b_lg = b_g
        delta_map[fid] = float(max(-CARD_DRIFT_CLIP_ABS, min(CARD_DRIFT_CLIP_ABS, b_lg)))
    return delta_map


def _mine1_odds_history(con: sqlite3.Connection, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """矿区 1：fixture_odds_history 跨市场变盘传导 + 专家 S1 第 0 关资格表。"""
    mids = sorted(df["match_id"].unique().tolist())
    ph = ",".join("?" for _ in mids)
    rows = con.execute(
        f"""
        SELECT fixture_id, market, bookmaker, ticks_json
        FROM fixture_odds_history
        WHERE fixture_id IN ({ph})
          AND market IN ('1x2', 'cards', 'goalline', 'asian', 'corner')
          AND ticks_json IS NOT NULL
        """,
        mids,
    ).fetchall()

    # 解析为 fixture_id -> market -> [(ts_sec, tick_dict), ...] 按时间升序
    ticks_by_mid: dict[int, dict[str, list[tuple[float, dict]]]] = defaultdict(dict)
    for fid, mkt, bm, tjson in rows:
        if str(bm).lower() != "bet365":
            continue
        try:
            arr = decode_json(tjson)
        except Exception:
            continue
        if not isinstance(arr, list):
            continue
        parsed = []
        for it in arr:
            if not isinstance(it, dict):
                continue
            # 严禁混入赛中 tick（仅保留 minute is None 赛前报价）
            if it.get("minute") is not None:
                continue
            ts = _parse_ts_sec(it.get("recorded_at"))
            if ts is not None:
                parsed.append((ts, it))
        if parsed:
            parsed.sort(key=lambda x: x[0])
            ticks_by_mid[int(fid)][str(mkt)] = parsed

    def _asof_tick(seq: list[tuple[float, dict]] | None, t_sec: float) -> tuple[float, dict] | None:
        if not seq:
            return None
        # 二分查找最后一个 ts <= t_sec
        lo, hi = 0, len(seq) - 1
        ans = -1
        while lo <= hi:
            mid_i = (lo + hi) // 2
            if seq[mid_i][0] <= t_sec:
                ans = mid_i
                lo = mid_i + 1
            else:
                hi = mid_i - 1
        return seq[ans] if ans >= 0 else None

    out_cols = {
        "M1_s1_1x2_gap_narrow": [],
        "M1_s1_card_age_h": [],
        "M1_s1_win_len_h": [],
        "M1_s1_valid": [],
        "M1_1x2_gap_move_6h": [],
        "M1_goal_move_6h": [],
        "M1_ah_move_6h": [],
        "M1_1x2_whipsaw_6h": [],
        "M1_1x2_gap_t20": [],
    }

    for row in df.itertuples(index=False):
        fid = int(row.match_id)
        t_dec = _parse_ts_sec(row.kickoff_utc)
        if t_dec is None:
            for k in out_cols:
                out_cols[k].append(np.nan if k != "M1_s1_valid" else False)
            continue
        t_dec = t_dec - 1200.0  # T-20 临场决策时点
        t_6h = t_dec - 21600.0
        mp = ticks_by_mid.get(fid, {})
        seq_1x2 = mp.get("1x2")
        seq_cards = mp.get("cards")
        seq_gl = mp.get("goalline")
        seq_ah = mp.get("asian")

        # 1. 专家 S1 精确构造：目标牌盘在 T-20 前最后有效 tick t_c 之后，t_0 = max(T-6h, t_c) 到 T-20 的 1X2 强弱差收窄
        s1_val = np.nan
        s1_age = np.nan
        s1_win = np.nan
        s1_ok = False
        tk_c = _asof_tick(seq_cards, t_dec)
        tk_1x2_end = _asof_tick(seq_1x2, t_dec)
        g_end = _gap_1x2(tk_1x2_end[1].get("home"), tk_1x2_end[1].get("draw"), tk_1x2_end[1].get("away")) if tk_1x2_end else None
        out_cols["M1_1x2_gap_t20"].append(g_end if g_end is not None else np.nan)

        if tk_c is not None and tk_1x2_end is not None and g_end is not None:
            t_c = tk_c[0]
            s1_age = (t_dec - t_c) / 3600.0
            t_0 = max(t_6h, t_c)
            if t_dec > t_0:
                tk_1x2_0 = _asof_tick(seq_1x2, t_0)
                # 必须存在 (t_0, t_dec] 内的主盘真实记录
                has_new_tick = tk_1x2_end[0] > t_0
                if tk_1x2_0 is not None and has_new_tick:
                    g_0 = _gap_1x2(tk_1x2_0[1].get("home"), tk_1x2_0[1].get("draw"), tk_1x2_0[1].get("away"))
                    if g_0 is not None:
                        s1_val = max(g_0 - g_end, 0.0) / 0.10
                        s1_win = (t_dec - t_0) / 3600.0
                        s1_ok = True
        out_cols["M1_s1_1x2_gap_narrow"].append(s1_val)
        out_cols["M1_s1_card_age_h"].append(s1_age)
        out_cols["M1_s1_win_len_h"].append(s1_win)
        out_cols["M1_s1_valid"].append(s1_ok)

        # 2. 纯 6h 1X2 强弱差收窄 + 先升后降折返波动率
        g6_val = np.nan
        whip_val = np.nan
        tk_1x2_6h = _asof_tick(seq_1x2, t_6h)
        if tk_1x2_6h is not None and tk_1x2_end is not None and g_end is not None:
            g_6h = _gap_1x2(tk_1x2_6h[1].get("home"), tk_1x2_6h[1].get("draw"), tk_1x2_6h[1].get("away"))
            if g_6h is not None:
                g6_val = (g_6h - g_end) / 0.10
                # 路径折返长度 = sum|Δg| - |g_end - g_6h|
                path_gs = [g_6h]
                for ts_i, it_i in seq_1x2:
                    if t_6h < ts_i <= t_dec:
                        gi = _gap_1x2(it_i.get("home"), it_i.get("draw"), it_i.get("away"))
                        if gi is not None:
                            path_gs.append(gi)
                if len(path_gs) >= 2:
                    tot_path = sum(abs(path_gs[i] - path_gs[i - 1]) for i in range(1, len(path_gs)))
                    whip_val = tot_path - abs(path_gs[-1] - path_gs[0])
        out_cols["M1_1x2_gap_move_6h"].append(g6_val)
        out_cols["M1_1x2_whipsaw_6h"].append(whip_val)

        # 3. 大小球 6h 变盘绝对幅
        gl_mv = np.nan
        tk_gl0 = _asof_tick(seq_gl, t_6h)
        tk_gl1 = _asof_tick(seq_gl, t_dec)
        if tk_gl0 and tk_gl1:
            e0 = _eff_line_fast(tk_gl0[1].get("line"), tk_gl0[1].get("over"), tk_gl0[1].get("under"))
            e1 = _eff_line_fast(tk_gl1[1].get("line"), tk_gl1[1].get("over"), tk_gl1[1].get("under"))
            if e0 is not None and e1 is not None:
                gl_mv = abs(e1 - e0)
        out_cols["M1_goal_move_6h"].append(gl_mv)

        # 4. 亚盘 6h 变盘绝对幅
        ah_mv = np.nan
        tk_ah0 = _asof_tick(seq_ah, t_6h)
        tk_ah1 = _asof_tick(seq_ah, t_dec)
        if tk_ah0 and tk_ah1:
            e0 = _eff_line_fast(tk_ah0[1].get("line"), tk_ah0[1].get("home"), tk_ah0[1].get("away"))
            e1 = _eff_line_fast(tk_ah1[1].get("line"), tk_ah1[1].get("home"), tk_ah1[1].get("away"))
            if e0 is not None and e1 is not None:
                ah_mv = abs(e1 - e0)
        out_cols["M1_ah_move_6h"].append(ah_mv)

    res = pd.DataFrame(out_cols, index=df.index)
    # 汇总 S1 第 0 关资格（仅限专家精确目标池：Bet365 全场小牌 card_line + under）
    is_s1_pool = (
        df["market_key"].astype(str).eq("card_line")
        & df["side_tag"].astype(str).str.lower().eq("under")
    )
    qual_rows = []
    for ssn in ALL_SEASONS:
        m_s = df["season"].astype(str).eq(ssn)
        m_p = m_s & is_s1_pool
        m_v = m_p & res["M1_s1_valid"]
        m_nz = m_v & (res["M1_s1_1x2_gap_narrow"] > 1e-9)
        qual_rows.append({
            "season": ssn,
            "all_bets": int(m_s.sum()),
            "card_under_bets": int(m_p.sum()),
            "s1_valid": int(m_v.sum()),
            "s1_nonzero": int(m_nz.sum()),
            "med_card_age_h": float(res.loc[m_v, "M1_s1_card_age_h"].median()) if m_v.any() else float("nan"),
            "med_win_len_h": float(res.loc[m_v, "M1_s1_win_len_h"].median()) if m_v.any() else float("nan"),
        })
    return res, {"s1_qual_by_season": qual_rows}


def _mine2_clubelo(con: sqlite3.Connection, df: pd.DataFrame, fix_meta: pd.DataFrame, gap_t20: pd.Series) -> pd.DataFrame:
    """矿区 2：ClubElo 长期实力锚与 60 天动量（严格 snapshot_date < kickoff_date）。"""
    aliases = decode_json((ROOT / "data/reference/elo_team_aliases.json").read_text(encoding="utf-8-sig"))
    elo_rows = pd.read_sql_query("SELECT snapshot_date, club, elo FROM elo_club_ratings", con)
    club_aliases = aliases["club_aliases"]
    source_to_group = {raw: grp for grp, names in club_aliases.items() if isinstance(names, list) for raw in names}
    priority = {raw: i for names in club_aliases.values() if isinstance(names, list) for i, raw in enumerate(names)}
    elo_rows["club_key"] = elo_rows["club"].map(source_to_group).fillna(elo_rows["club"])
    elo_rows["priority"] = elo_rows["club"].map(priority).fillna(0)
    elo_rows["snapshot_date"] = pd.to_datetime(elo_rows["snapshot_date"]).astype("datetime64[ns]")
    elo_rows = elo_rows.sort_values("priority", kind="stable").drop_duplicates(["snapshot_date", "club_key"])

    names = pd.DataFrame({"raw": pd.unique(pd.concat([elo_rows["club"], elo_rows["club_key"]]))})
    names["club_key"] = names["raw"].map(source_to_group).fillna(names["raw"])
    names["norm"] = names["raw"].map(_normal_elo)
    names = names[["norm", "club_key"]].drop_duplicates()
    unique = names.loc[~names["norm"].duplicated(keep=False)].set_index("norm")["club_key"].to_dict()
    solved = {
        nm: source_to_group.get(val, val) if isinstance(val, str) else nm if isinstance(val, list) else None
        for nm, val in club_aliases.items()
    }
    prefixes = ("1fc", "afc", "vfb", "vfl", "tsg", "rcd", "rsc", "fc", "ac", "sc", "cf", "cd", "ud", "sd", "sv", "as", "ss", "us")

    sub = df[["match_id", "kickoff_utc"]].merge(
        fix_meta[["fixture_id", "home_team", "away_team"]],
        left_on="match_id", right_on="fixture_id", how="left",
    )
    for nm in set(sub["home_team"].dropna()) | set(sub["away_team"].dropna()):
        if nm not in solved:
            nrm = _normal_elo(nm)
            st = next((nrm[len(p):] for p in prefixes if nrm.startswith(p) and len(nrm) > len(p) + 3), nrm)
            solved[nm] = unique.get(nrm) or unique.get(st)

    sub["home_key"] = sub["home_team"].map(solved)
    sub["away_key"] = sub["away_team"].map(solved)
    ko_dt = pd.to_datetime(sub["kickoff_utc"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    sub["asof_day"] = ko_dt
    h_now = _asof_elo(sub, elo_rows, "home_key", "club_key", "snapshot_date", "elo")
    a_now = _asof_elo(sub, elo_rows, "away_key", "club_key", "snapshot_date", "elo")

    sub_60 = sub.copy()
    sub_60["asof_day"] = ko_dt - pd.Timedelta(days=60)
    h_60 = _asof_elo(sub_60, elo_rows, "home_key", "club_key", "snapshot_date", "elo")
    a_60 = _asof_elo(sub_60, elo_rows, "away_key", "club_key", "snapshot_date", "elo")

    elo_diff = (h_now - a_now).to_numpy(float)
    # 市场强弱差 g = |log(pH/pA)|；Elo 逻辑斯蒂对数赔率差约 = |ΔElo| * ln(10)/400
    elo_log_gap = np.abs(elo_diff) * (math.log(10.0) / 400.0)
    mom_h = (h_now - h_60).to_numpy(float)
    mom_a = (a_now - a_60).to_numpy(float)

    return pd.DataFrame(
        {
            "M2_elo_diff_abs": np.abs(elo_diff),
            "M2_elo_vs_mkt_gap": np.abs(elo_log_gap - gap_t20.to_numpy(float)),
            "M2_elo_mom60_diff_abs": np.abs(mom_h - mom_a),
            "M2_elo_mom60_sum": mom_h + mom_a,
        },
        index=df.index,
    )


def _mine3_multi_opening(con: sqlite3.Connection, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """矿区 3：8 家多庄初盘结构（严禁读取 closing，只读 opening）。"""
    mids = sorted(df["match_id"].unique().tolist())
    ph = ",".join("?" for _ in mids)
    rows = con.execute(
        f"SELECT fixture_id, bookmaker, odds_json FROM fixture_odds_multi WHERE fixture_id IN ({ph}) AND odds_json IS NOT NULL",
        mids,
    ).fetchall()

    sharp_bms = {"pinnacle", "crown"}
    soft_bms = {"bet365", "macauslot", "hkjc", "1xbet", "williamhill"}

    per_mid: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    card_bm_cov: dict[str, int] = defaultdict(int)

    for fid, bm, ojson in rows:
        bm_l = str(bm).lower()
        try:
            d = decode_json(ojson)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        bucket = "sharp" if bm_l in sharp_bms else ("soft" if bm_l in soft_bms else "")
        # 1x2 opening
        q1 = (d.get("1x2") or {}).get("opening") if isinstance(d.get("1x2"), dict) else None
        if isinstance(q1, dict) and bucket:
            g = _gap_1x2(q1.get("home"), q1.get("draw"), q1.get("away"))
            if g is not None:
                per_mid[int(fid)][f"{bucket}_1x2"].append(g)
        # goal_line opening
        qg = (d.get("goal_line") or {}).get("opening") if isinstance(d.get("goal_line"), dict) else None
        if isinstance(qg, dict) and bucket:
            e = _eff_line_fast(qg.get("line"), qg.get("over"), qg.get("under"))
            if e is not None:
                per_mid[int(fid)][f"{bucket}_gl"].append(e)
        # corner_line opening
        qc = (d.get("corner_line") or {}).get("opening") if isinstance(d.get("corner_line"), dict) else None
        if isinstance(qc, dict) and bucket:
            e = _eff_line_fast(qc.get("line"), qc.get("over"), qc.get("under"))
            if e is not None:
                per_mid[int(fid)][f"{bucket}_cor"].append(e)
        # card_line opening 覆盖核实 + bet365 初盘水位倾斜
        qcd = (d.get("card_line") or {}).get("opening") if isinstance(d.get("card_line"), dict) else None
        if isinstance(qcd, dict) and _to_float(qcd.get("line")) is not None:
            card_bm_cov[bm_l] += 1
            if bm_l == "bet365":
                po = de_vig_prob(_to_float(qcd.get("over")), _to_float(qcd.get("under")))
                if po is not None:
                    per_mid[int(fid)]["b365_card_po"].append(float(po))

    c_1x2, c_gl, c_cor, c_cvig = [], [], [], []
    for fid in df["match_id"].to_numpy(np.int64):
        st = per_mid.get(int(fid), {})
        c_1x2.append(abs(np.mean(st["sharp_1x2"]) - np.mean(st["soft_1x2"])) if (st.get("sharp_1x2") and st.get("soft_1x2")) else np.nan)
        c_gl.append(float(np.mean(st["sharp_gl"]) - np.mean(st["soft_gl"])) if (st.get("sharp_gl") and st.get("soft_gl")) else np.nan)
        c_cor.append(float(np.mean(st["sharp_cor"]) - np.mean(st["soft_cor"])) if (st.get("sharp_cor") and st.get("soft_cor")) else np.nan)
        c_cvig.append(float(st["b365_card_po"][0]) if st.get("b365_card_po") else np.nan)

    return pd.DataFrame(
        {
            "M3_sharp_soft_1x2_gap_diff": c_1x2,
            "M3_sharp_soft_gl_diff": c_gl,
            "M3_sharp_soft_cor_diff": c_cor,
            "M3_b365_card_open_po": c_cvig,
        },
        index=df.index,
    ), dict(card_bm_cov)


def _mine4_pitchapi(con: sqlite3.Connection, df: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """矿区 4：PitchAPI stats & advanced 严格因果近 5 场滚动（对抗/过人/推进带球/xGOT 运气/犯规吃牌率）。"""
    sp = spine.loc[spine["pitch_id"].notna()].copy()
    pids = sorted(sp["pitch_id"].astype(str).unique().tolist())
    # 只读五大联赛已对齐的 PitchAPI stats 与 advanced
    stats_map: dict[str, dict[str, tuple[float, float]]] = {}
    adv_map: dict[str, tuple[float, float]] = {}

    wanted_stats = {
        "dribbles_succeeded",
        "ground_duels_won",
        "aerials_won",
        "matchstats.headers.tackles",
        "interceptions",
        "fouls",
        "yellow_cards",
        "expected_goals_on_target",
        "big_chance_missed_title",
        "shots_woodwork",
    }

    batch = 900
    for i in range(0, len(pids), batch):
        sub_ids = pids[i : i + batch]
        ph = ",".join("?" for _ in sub_ids)
        for mid, kind, pstr in con.execute(
            f"SELECT match_id, kind, payload FROM context_raw WHERE source='PitchAPI' AND kind IN ('stats','advanced') AND match_id IN ({ph})",
            sub_ids,
        ).fetchall():
            try:
                obj = decode_json(pstr)
            except Exception:
                continue
            data = (obj.get("raw") or {}).get("data") if isinstance(obj, dict) else None
            if not isinstance(data, dict):
                continue
            if kind == "stats":
                all_p = next((x for x in (data.get("periods") or []) if x.get("period") == "All"), None)
                if not all_p:
                    continue
                kv: dict[str, tuple[float, float]] = {}
                for grp in all_p.get("groups") or []:
                    for it in grp.get("items") or []:
                        k = it.get("key")
                        if k in wanted_stats:
                            hv, av = _to_float(it.get("home")), _to_float(it.get("away"))
                            if hv is not None and av is not None:
                                kv[str(k)] = (hv, av)
                if kv:
                    stats_map[str(mid)] = kv
            elif kind == "advanced":
                teams = data.get("teams") or []
                if len(teams) >= 2:
                    hid = str(obj.get("home_id") or "")
                    t_h = next((t for t in teams if str((t.get("team") or {}).get("id")) == hid), teams[0])
                    t_a = next((t for t in teams if t is not t_h), teams[1])
                    ch = t_h.get("carrying") or {}
                    ca = t_a.get("carrying") or {}
                    vh = (_to_float(ch.get("take_ons")) or 0.0) + (_to_float(ch.get("progressive_carries")) or 0.0)
                    va = (_to_float(ca.get("take_ons")) or 0.0) + (_to_float(ca.get("progressive_carries")) or 0.0)
                    if vh > 0 or va > 0:
                        adv_map[str(mid)] = (vh, va)

    # 按时间排序单趟因果滚动（150min 成熟门禁）
    sp = spine[["fixture_id", "kickoff_utc", "home_team", "away_team", "home_goals", "away_goals", "pitch_id"]].copy()
    sp["ko_sec"] = [_parse_ts_sec(x) for x in sp["kickoff_utc"]]
    sp = sp.dropna(subset=["ko_sec"]).sort_values(["ko_sec", "fixture_id"]).reset_index(drop=True)
    target_set = set(df["match_id"].to_numpy(np.int64))

    team_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=5))
    pending: list[tuple[float, str, dict[str, float]]] = []
    feat_by_fid: dict[int, dict[str, float]] = {}

    def _mean_key(dq: deque, k: str) -> float | None:
        vals = [x[k] for x in dq if k in x and x[k] is not None]
        return float(sum(vals) / len(vals)) if len(vals) >= 2 else None

    # 待刷新的完赛队列按 ready_at = ko + 9000s 排序释放
    import heapq

    heap: list[tuple[float, int, str, dict[str, float]]] = []
    seq_no = 0
    for r in sp.itertuples(index=False):
        fid = int(r.fixture_id)
        t_dec = float(r.ko_sec) - 1200.0
        while heap and heap[0][0] <= t_dec:
            _, _, tm, rec = heapq.heappop(heap)
            team_hist[tm].append(rec)

        if fid in target_set:
            dh, da = team_hist[str(r.home_team)], team_hist[str(r.away_team)]
            row_f: dict[str, float] = {}
            for fname, k in (
                ("M4_pa_dribbles_sum", "drib"),
                ("M4_pa_duels_sum", "duels"),
                ("M4_pa_tackles_int_sum", "tk_int"),
                ("M4_pa_takeons_carries_sum", "carry"),
                ("M4_pa_xgot_luck_sum", "xgot_luck"),
                ("M4_pa_foul_to_card_rate", "f2c"),
            ):
                vh, va = _mean_key(dh, k), _mean_key(da, k)
                row_f[fname] = (vh + va) if (vh is not None and va is not None) else np.nan
            feat_by_fid[fid] = row_f

        # 将本场完赛统计压入延迟堆（150min 后才可见）
        pid = str(r.pitch_id) if pd.notna(r.pitch_id) else ""
        st = stats_map.get(pid)
        av = adv_map.get(pid)
        if st or av:
            ready = float(r.ko_sec) + 9000.0
            for idx_side, tm, gls in ((0, str(r.home_team), _to_float(r.home_goals)), (1, str(r.away_team), _to_float(r.away_goals))):
                rec: dict[str, float] = {}
                if st:
                    if "dribbles_succeeded" in st:
                        rec["drib"] = st["dribbles_succeeded"][idx_side]
                    if "ground_duels_won" in st and "aerials_won" in st:
                        rec["duels"] = st["ground_duels_won"][idx_side] + st["aerials_won"][idx_side]
                    if "matchstats.headers.tackles" in st and "interceptions" in st:
                        rec["tk_int"] = st["matchstats.headers.tackles"][idx_side] + st["interceptions"][idx_side]
                    if "expected_goals_on_target" in st and gls is not None:
                        rec["xgot_luck"] = st["expected_goals_on_target"][idx_side] - gls
                    if "yellow_cards" in st and "fouls" in st and st["fouls"][idx_side] > 0:
                        rec["f2c"] = st["yellow_cards"][idx_side] / st["fouls"][idx_side]
                if av:
                    rec["carry"] = av[idx_side]
                if rec:
                    seq_no += 1
                    heapq.heappush(heap, (ready, seq_no, tm, rec))

    cols = [
        "M4_pa_dribbles_sum",
        "M4_pa_duels_sum",
        "M4_pa_tackles_int_sum",
        "M4_pa_takeons_carries_sum",
        "M4_pa_xgot_luck_sum",
        "M4_pa_foul_to_card_rate",
    ]
    data_out = {c: [feat_by_fid.get(int(m), {}).get(c, np.nan) for m in df["match_id"].to_numpy(np.int64)] for c in cols}
    return pd.DataFrame(data_out, index=df.index)


def _mine5_events_h2h(con: sqlite3.Connection, df: pd.DataFrame) -> pd.DataFrame:
    """矿区 5：fixture_events 历史 H2H 火药味、早牌升温倾向、主帅平均首次换人分钟（严格因果）。"""
    ph = ",".join("?" for _ in BIG5_IDS)
    rows = con.execute(
        f"""
        SELECT f.fixture_id, f.kickoff_utc, f.home_team, f.away_team,
               f.home_yellows, f.home_reds, f.away_yellows, f.away_reds, e.events_json
        FROM fixtures f
        LEFT JOIN fixture_events e ON e.fixture_id = f.fixture_id
        WHERE f.league_id IN ({ph}) AND f.status = 'finished'
        ORDER BY f.kickoff_utc, f.fixture_id
        """,
        BIG5_IDS,
    ).fetchall()

    target_set = set(df["match_id"].to_numpy(np.int64))
    h2h_cards: dict[tuple[str, str], list[float]] = defaultdict(list)
    h2h_reds: dict[tuple[str, str], list[float]] = defaultdict(list)
    # 球队「上半场有牌时下半场牌数」与「上半场无牌时下半场牌数」
    tm_h2_with_h1: dict[str, list[float]] = defaultdict(list)
    tm_h2_no_h1: dict[str, list[float]] = defaultdict(list)
    tm_first_sub: dict[str, deque] = defaultdict(lambda: deque(maxlen=8))

    import heapq

    heap: list[tuple[float, int, tuple]] = []
    seq = 0
    feat_by_fid: dict[int, dict[str, float]] = {}

    for fid, ko_s, ht, at, hy, hr, ay, ar, ejson in rows:
        ko = _parse_ts_sec(ko_s)
        if ko is None:
            continue
        t_dec = ko - 1200.0
        while heap and heap[0][0] <= t_dec:
            _, _, payload = heapq.heappop(heap)
            pair, tc, has_red, h_h1, h_h2, a_h1, a_h2, h_sub, a_sub, htm, atm = payload
            if tc is not None:
                h2h_cards[pair].append(tc)
                h2h_reds[pair].append(has_red)
            if h_h1 is not None:
                (tm_h2_with_h1 if h_h1 > 0 else tm_h2_no_h1)[htm].append(h_h2)
                (tm_h2_with_h1 if a_h1 > 0 else tm_h2_no_h1)[atm].append(a_h2)
            if h_sub is not None:
                tm_first_sub[htm].append(h_sub)
            if a_sub is not None:
                tm_first_sub[atm].append(a_sub)

        fid_i = int(fid)
        htm, atm = str(ht), str(at)
        pair = (htm, atm) if htm <= atm else (atm, htm)
        if fid_i in target_set:
            hc_list = h2h_cards.get(pair, [])
            hr_list = h2h_reds.get(pair, [])

            def _escal(tm: str) -> float | None:
                w1, w0 = tm_h2_with_h1.get(tm, []), tm_h2_no_h1.get(tm, [])
                if len(w1) >= 3 and len(w0) >= 3:
                    return float(np.mean(w1[-20:]) - np.mean(w0[-20:]))
                return None

            eh, ea = _escal(htm), _escal(atm)
            sh, sa = tm_first_sub.get(htm), tm_first_sub.get(atm)
            feat_by_fid[fid_i] = {
                "M5_h2h_cards_avg": float(np.mean(hc_list)) if len(hc_list) >= 1 else np.nan,
                "M5_h2h_red_rate": float(np.mean(hr_list)) if len(hr_list) >= 1 else np.nan,
                "M5_h2h_cnt": float(len(hc_list)),
                "M5_early_card_escal_sum": (eh + ea) if (eh is not None and ea is not None) else np.nan,
                "M5_first_sub_min_avg": (float(np.mean(sh)) + float(np.mean(sa))) / 2.0 if (sh and sa and len(sh) >= 2 and len(sa) >= 2) else np.nan,
            }

        # 解析本场事件，延迟 150min 入历史
        tc = None
        has_red = 0.0
        if hy is not None and ay is not None:
            hc = effective_cards(hy, hr or 0, ejson, "home")
            ac = effective_cards(ay, ar or 0, ejson, "away")
            if hc is not None and ac is not None:
                tc = float(hc + ac)
                has_red = 1.0 if ((hr or 0) + (ar or 0)) > 0 else 0.0
        h_h1 = h_h2 = a_h1 = a_h2 = None
        h_sub = a_sub = None
        if ejson:
            try:
                evs = decode_json(ejson)
            except Exception:
                evs = None
            if isinstance(evs, list) and evs:
                h_h1 = h_h2 = a_h1 = a_h2 = 0.0
                for ev in evs:
                    if not isinstance(ev, dict):
                        continue
                    et = str(ev.get("type") or "").lower()
                    mn = _to_float(ev.get("minute"))
                    sd = str(ev.get("team") or "").lower()
                    if mn is None:
                        continue
                    if "card" in et or et in ("yellow_card", "red_card", "second_yellow"):
                        pts = 2.0 if et == "red_card" else 1.0
                        if sd == "home":
                            if mn <= 45:
                                h_h1 += pts
                            else:
                                h_h2 += pts
                        elif sd == "away":
                            if mn <= 45:
                                a_h1 += pts
                            else:
                                a_h2 += pts
                    elif et == "substitution":
                        if sd == "home" and (h_sub is None or mn < h_sub):
                            h_sub = mn
                        elif sd == "away" and (a_sub is None or mn < a_sub):
                            a_sub = mn
        seq += 1
        heapq.heappush(heap, (ko + 9000.0, seq, (pair, tc, has_red, h_h1, h_h2, a_h1, a_h2, h_sub, a_sub, htm, atm)))

    cols = ["M5_h2h_cards_avg", "M5_h2h_red_rate", "M5_h2h_cnt", "M5_early_card_escal_sum", "M5_first_sub_min_avg"]
    return pd.DataFrame(
        {c: [feat_by_fid.get(int(m), {}).get(c, np.nan) for m in df["match_id"].to_numpy(np.int64)] for c in cols},
        index=df.index,
    )


def _mine6_players_and_jc(con: sqlite3.Connection, df: pd.DataFrame, spine: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """矿区 6：首发 Top-2 吃牌大户、同季 4/9 黄临界人数、首发身价占比(标星探索上限)、竞彩偏斜与 vote 覆盖。"""
    sp = spine.loc[spine["espn_event_id"].notna()].copy()
    eids = set(sp["espn_event_id"].astype(str).tolist())
    lineups = _load_espn_lineups(con.cursor(), eids)

    # 载入 player_links 与 tm_player_roster（仅用于身价探索上限）
    espn_to_tm: dict[str, str] = {}
    for eid_a, tid_a in con.execute(
        "SELECT espn_athlete_id, tm_player_id FROM player_links WHERE espn_athlete_id IS NOT NULL AND tm_player_id IS NOT NULL"
    ).fetchall():
        espn_to_tm[str(eid_a)] = str(tid_a)

    tm_vals: dict[str, list[tuple[str, float]]] = defaultdict(list)
    club_top11_val: dict[tuple[str, str], float] = {}
    club_pool: dict[tuple[str, str], list[float]] = defaultdict(list)
    for tmid, cid, ssn, mve in con.execute(
        "SELECT tm_player_id, tm_club_id, season, market_value_eur FROM tm_player_roster WHERE market_value_eur IS NOT NULL AND market_value_eur > 0"
    ).fetchall():
        yr_s = str(ssn or "")[:4]
        if yr_s.isdigit():
            tm_vals[str(tmid)].append((yr_s, float(mve)))
        if cid and ssn:
            club_pool[(str(cid), str(ssn))].append(float(mve))
    for k, arr in club_pool.items():
        arr.sort(reverse=True)
        club_top11_val[k] = float(sum(arr[:11])) if arr else 0.0

    # 按时间顺序单趟累计：每位球员历史场均吃牌率（贝叶斯平滑）、本季累计黄牌数、球队常规首发身价基准
    sp["ko_sec"] = [_parse_ts_sec(x) for x in sp["kickoff_utc"]]
    sp = sp.dropna(subset=["ko_sec"]).sort_values(["ko_sec", "fixture_id"]).reset_index(drop=True)
    target_set = set(df["match_id"].to_numpy(np.int64))

    pl_cards_sum: dict[str, float] = defaultdict(float)
    pl_apps: dict[str, int] = defaultdict(int)
    pl_ssn_yc: dict[tuple[str, str], int] = defaultdict(int)  # (season, athlete_id) -> 严格赛前累计黄牌近似
    tm_xi_val_hist: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=10))

    import heapq

    heap: list[tuple[float, int, tuple]] = []
    seq = 0
    feat_by_fid: dict[int, dict[str, float]] = {}

    for r in sp.itertuples(index=False):
        fid = int(r.fixture_id)
        ko = float(r.ko_sec)
        ssn = str(r.season)
        t_dec = ko - 1200.0

        while heap and heap[0][0] <= t_dec:
            _, _, payload = heapq.heappop(heap)
            p_ssn, p_stats_all, htm_u, hval_u, atm_u, aval_u = payload
            for aid, c_val in p_stats_all:
                pl_apps[aid] += 1
                pl_cards_sum[aid] += c_val
                if c_val >= 1.0:
                    # 1 计 1 黄；2 为直红不计入累计黄牌（近似）
                    pl_ssn_yc[(p_ssn, aid)] += 1 if c_val < 1.9 else 0
            if hval_u is not None:
                tm_xi_val_hist[(p_ssn, htm_u)].append(hval_u)
            if aval_u is not None:
                tm_xi_val_hist[(p_ssn, atm_u)].append(aval_u)

        eid = str(r.espn_event_id)
        lu = lineups.get(eid)
        h_val_sum = a_val_sum = None
        if lu:
            if fid in target_set:
                top2_sum = 0.0
                max_sum = 0.0
                crit_cnt = 0.0
                val_ratio_list = []
                valid_sides = 0
                for side_k, tm_nm in (("home", str(r.home_team)), ("away", str(r.away_team))):
                    starters = lu.get(side_k, {}).get("starters") or []
                    if len(starters) < 8:
                        continue
                    valid_sides += 1
                    # 贝叶斯收缩吃牌率（先验 0.18 / 场，强度 5 场）
                    rates = [
                        (pl_cards_sum[aid] + 0.18 * 5.0) / (pl_apps[aid] + 5.0)
                        for aid in starters
                    ]
                    rates.sort(reverse=True)
                    top2_sum += float(np.mean(rates[:2]))
                    max_sum += float(rates[0])
                    # 严格赛前累计 4 黄或 9 黄（英/西/德/意 5 黄停赛临界）
                    for aid in starters:
                        yc = pl_ssn_yc.get((ssn, aid), 0)
                        if yc in (4, 9):
                            crit_cnt += 1.0
                    # 首发身价占比（相对本队同季此前首发均值；标星探索上限）
                    svals = []
                    for aid in starters:
                        tmid = espn_to_tm.get(aid)
                        if tmid and tmid in tm_vals:
                            v = _select_tm_market_value(tm_vals[tmid], ssn)
                            if v and v > 0:
                                svals.append(v)
                    if len(svals) >= 7:
                        cur_v = float(sum(svals))
                        hist_v = tm_xi_val_hist.get((ssn, tm_nm))
                        if hist_v and len(hist_v) >= 2 and np.mean(hist_v) > 0:
                            val_ratio_list.append(cur_v / float(np.mean(hist_v)))
                if valid_sides == 2:
                    feat_by_fid[fid] = {
                        "M6_xi_top2_card_rate": top2_sum,
                        "M6_xi_card_max_sum": max_sum,
                        "M6_xi_yellow_4_9_cnt": crit_cnt,
                        "M6_xi_value_ratio_sum*": float(np.mean(val_ratio_list)) if len(val_ratio_list) == 2 else np.nan,
                    }

            # 准备完赛统计延迟入堆
            p_stats_all = []
            for side_k, is_home in (("home", True), ("away", False)):
                blk = lu.get(side_k) or {}
                starters = blk.get("starters") or []
                p_st = blk.get("p_stats") or {}
                for aid in starters:
                    st_t = p_st.get(aid)
                    c_v = float(st_t[1]) if (st_t is not None and st_t[1] is not None) else 0.0
                    p_stats_all.append((aid, c_v))
                svals = []
                for aid in starters:
                    tmid = espn_to_tm.get(aid)
                    if tmid and tmid in tm_vals:
                        v = _select_tm_market_value(tm_vals[tmid], ssn)
                        if v and v > 0:
                            svals.append(v)
                if len(svals) >= 7:
                    if is_home:
                        h_val_sum = float(sum(svals))
                    else:
                        a_val_sum = float(sum(svals))
            seq += 1
            heapq.heappush(heap, (ko + 9000.0, seq, (ssn, p_stats_all, str(r.home_team), h_val_sum, str(r.away_team), a_val_sum)))

    # 竞彩隔离库：初盘 HAD 强弱差 vs Bet365 偏斜 + vote 覆盖率审计
    jc_skew_map: dict[int, float] = {}
    jc_meta = {"bridge_matched": 0, "vote_matched": 0}
    if JC_DB.is_file():
        jcon = sqlite3.connect(f"file:{JC_DB}?mode=ro", uri=True)
        try:
            mids = sorted(df["match_id"].unique().tolist())
            ph = ",".join("?" for _ in mids)
            b_rows = jcon.execute(
                f"""
                SELECT b.main_fixture_id, m.match_id, m.opening_had_h, m.opening_had_d, m.opening_had_a
                FROM lottery_fixture_bridge b
                JOIN jc_matches m ON CAST(m.match_id AS TEXT) = b.source_key
                WHERE b.source_type = 'jc' AND b.main_fixture_id IN ({ph})
                """,
                mids,
            ).fetchall()
            jc_mids = set()
            for mfid, jmid, oh, od, oa in b_rows:
                jc_mids.add(str(jmid))
                g = _gap_1x2(oh, od, oa)
                if g is not None:
                    jc_skew_map[int(mfid)] = g
            jc_meta["bridge_matched"] = len(jc_skew_map)
            if jc_mids:
                ph_j = ",".join("?" for _ in jc_mids)
                v_cnt = jcon.execute(
                    f"SELECT COUNT(DISTINCT match_id) FROM jc_onsale_snapshots WHERE CAST(match_id AS TEXT) IN ({ph_j}) AND vote_json IS NOT NULL AND vote_json != ''",
                    list(jc_mids),
                ).fetchone()[0]
                jc_meta["vote_matched"] = int(v_cnt or 0)
        finally:
            jcon.close()

    cols = ["M6_xi_top2_card_rate", "M6_xi_card_max_sum", "M6_xi_yellow_4_9_cnt", "M6_xi_value_ratio_sum*"]
    out = pd.DataFrame(
        {c: [feat_by_fid.get(int(m), {}).get(c, np.nan) for m in df["match_id"].to_numpy(np.int64)] for c in cols},
        index=df.index,
    )
    out["M6_jc_open_1x2_gap"] = [jc_skew_map.get(int(m), np.nan) for m in df["match_id"].to_numpy(np.int64)]
    return out, jc_meta


def _partial_spearman_loss(x: np.ndarray, b_loss: np.ndarray, p_loss: np.ndarray) -> float:
    """控制现役 p_loss 后的黑单残差 Spearman 偏相关（>0 表示特征越大越易黑）。"""
    ok = np.isfinite(x) & np.isfinite(b_loss) & np.isfinite(p_loss)
    if ok.sum() < 20 or np.nanstd(x[ok]) < 1e-12:
        return float("nan")
    resid = b_loss[ok] - p_loss[ok]
    rho, _ = spearmanr(x[ok], resid)
    return float(rho) if np.isfinite(rho) else float("nan")


def _season_spearman(x: np.ndarray, b_loss: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(b_loss)
    if ok.sum() < 10 or np.nanstd(x[ok]) < 1e-12:
        return float("nan")
    rho, _ = spearmanr(x[ok], b_loss[ok])
    return float(rho) if np.isfinite(rho) else float("nan")


def _evaluate_feature_pool(df_all: pd.DataFrame, feat_cols: list[str], pool_mask: pd.Series) -> list[dict[str, Any]]:
    """对固定池子内的全部候选特征跑统一体检（覆盖、重叠、偏相关、四季同向、Top-15% 风险尾部砍单）。"""
    sub = df_all.loc[pool_mask].copy()
    is_dev = sub["season"].isin(DEV_SEASONS).to_numpy()
    is_26 = sub["season"].eq("2026-27").to_numpy()
    b_loss = (pd.to_numeric(sub["unit"], errors="coerce").to_numpy(float) < 0.0).astype(float)
    p_loss = (1.0 - pd.to_numeric(sub["p_unb"], errors="coerce").fillna(0.65).to_numpy(float))
    score_arr = pd.to_numeric(sub["score"], errors="coerce").to_numpy(float)
    unit_arr = pd.to_numeric(sub["unit"], errors="coerce").to_numpy(float)
    hk_arr = pd.to_numeric(sub["hk_odds"], errors="coerce").to_numpy(float)
    pnl_1u = np.where(unit_arr > 0, unit_arr * hk_arr, unit_arr)

    n_dev = int(is_dev.sum())
    n_26 = int(is_26.sum())

    rows = []
    for col in feat_cols:
        x = pd.to_numeric(sub[col], errors="coerce").to_numpy(float)
        ok_dev = is_dev & np.isfinite(x)
        ok_26 = is_26 & np.isfinite(x)
        cov_dev = 100.0 * ok_dev.sum() / max(n_dev, 1)
        cov_26 = 100.0 * ok_26.sum() / max(n_26, 1)

        # 与现役 score 重叠度
        r_sc = _season_spearman(x[ok_dev], score_arr[ok_dev]) if ok_dev.sum() >= 20 else float("nan")
        # Dev 控制 p_loss 后的残差偏相关
        prho_dev = _partial_spearman_loss(x[is_dev], b_loss[is_dev], p_loss[is_dev])

        # 四季逐季黑单相关
        s_rhos = {}
        for ssn in ALL_SEASONS:
            ms = sub["season"].eq(ssn).to_numpy()
            s_rhos[ssn] = _season_spearman(x[ms], b_loss[ms])

        # 按 Dev 残差偏相关符号判定“危险方向”，检验四季是否同向
        sgn = 1.0 if (np.isfinite(prho_dev) and prho_dev >= 0.0) else -1.0
        dev_same_3 = all(np.isfinite(s_rhos[s]) and (s_rhos[s] * sgn > 0.0) for s in DEV_SEASONS)
        all_same_4 = dev_same_3 and np.isfinite(s_rhos["2026-27"]) and (s_rhos["2026-27"] * sgn > 0.0)

        # 尾部 15% 风险模拟砍单（按 Dev 85% 分位冻结阈值，纯检验单调性与实盘避坑能力）
        cut_dev_str = cut_26_str = "—"
        cut_dev_pnl = cut_26_pnl = float("nan")
        dwr_dev = float("nan")
        if ok_dev.sum() >= 50 and np.nanstd(x[ok_dev]) > 1e-12:
            risk = sgn * x
            thr = float(np.nanquantile(risk[ok_dev], 0.85))
            # 离散特征若 85% 分位等于最大值导致全不切或切太多，改用 > thr（若太少则 >= thr）
            m_cut_dev = ok_dev & (risk > thr)
            if m_cut_dev.sum() < 10:
                m_cut_dev = ok_dev & (risk >= thr)
            if m_cut_dev.sum() > 0 and m_cut_dev.sum() < ok_dev.sum() * 0.5:
                w_c = int((unit_arr[m_cut_dev] > 0).sum())
                l_c = int((unit_arr[m_cut_dev] < 0).sum())
                p_c = int((unit_arr[m_cut_dev] == 0).sum())
                cut_dev_pnl = float(pnl_1u[m_cut_dev].sum())
                # 砍掉后的去走胜率变化（仅在有效样本上对比）
                keep = ok_dev & (~m_cut_dev)
                wr0 = (unit_arr[ok_dev] > 0).sum() / max((unit_arr[ok_dev] != 0).sum(), 1)
                wr1 = (unit_arr[keep] > 0).sum() / max((unit_arr[keep] != 0).sum(), 1)
                dwr_dev = (wr1 - wr0) * 100.0
                cut_dev_str = f"{w_c}/{l_c}/{p_c} ({cut_dev_pnl:+.1f}u)"

                m_cut_26 = ok_26 & (risk >= thr if (ok_dev & (risk > thr)).sum() < 10 else risk > thr)
                if m_cut_26.sum() > 0:
                    w2 = int((unit_arr[m_cut_26] > 0).sum())
                    l2 = int((unit_arr[m_cut_26] < 0).sum())
                    p2 = int((unit_arr[m_cut_26] == 0).sum())
                    cut_26_pnl = float(pnl_1u[m_cut_26].sum())
                    cut_26_str = f"{w2}/{l2}/{p2} ({cut_26_pnl:+.1f}u)"
                else:
                    cut_26_str = "0单"

        passed = (
            cov_dev >= 40.0
            and dev_same_3
            and np.isfinite(s_rhos["2026-27"])
            and (s_rhos["2026-27"] * sgn > 0.0)
            and np.isfinite(cut_dev_pnl)
            and cut_dev_pnl < 0.0
            and (not np.isfinite(cut_26_pnl) or cut_26_pnl <= 0.0)
        )
        rows.append({
            "feature": col,
            "cov_dev": cov_dev,
            "cov_26": cov_26,
            "r_score": r_sc,
            "prho_dev": prho_dev,
            "s23": s_rhos["2023-24"],
            "s24": s_rhos["2024-25"],
            "s25": s_rhos["2025-26"],
            "s26": s_rhos["2026-27"],
            "dev_same_3": dev_same_3,
            "all_same_4": all_same_4,
            "dwr_dev": dwr_dev,
            "cut_dev": cut_dev_str,
            "cut_dev_pnl": cut_dev_pnl,
            "cut_26": cut_26_str,
            "cut_26_pnl": cut_26_pnl,
            "passed": passed,
        })
    return rows


def _fmt_f(v: float, fmt: str = "+.3f") -> str:
    return format(v, fmt) if (v is not None and np.isfinite(v)) else "—"


def _render_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| 特征 | Dev覆盖 | 26/27覆盖 | 与原分r | Dev黑单偏ρ | 23/24 | 24/25 | 25/26 | 26/27 | 4季同向 | 砍最险15% Dev(红/黑/走, PnL) | Δ去走胜率 | 砍同线 26/27 | 体检初判 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- | ---: | --- | :---: |",
    ]
    for r in rows:
        flag = "✅ 值得深验" if r["passed"] else ("⚠️ Dev3季同向" if r["dev_same_3"] else "❌ 淘汰/噪声")
        same_s = "4/4" if r["all_same_4"] else ("3/3(Dev)" if r["dev_same_3"] else "断向")
        lines.append(
            f"| `{r['feature']}` | {r['cov_dev']:.1f}% | {r['cov_26']:.1f}% | {_fmt_f(r['r_score'])} | **{_fmt_f(r['prho_dev'])}** "
            f"| {_fmt_f(r['s23'])} | {_fmt_f(r['s24'])} | {_fmt_f(r['s25'])} | {_fmt_f(r['s26'])} | {same_s} "
            f"| {r['cut_dev']} | {_fmt_f(r['dwr_dev'], '+.2f')}pp | {r['cut_26']} | {flag} |"
        )
    return lines


def main() -> int:
    t0 = t_step = time.perf_counter()
    total_steps = 8
    print(f"[0/{total_steps}] 启动 6 大未用库存极速只读快筛（零 36 窗重训、只读 SQLite）...", flush=True)

    # 1. 加载现役原单 + 叠加方案 C 硬熔断
    sel = pd.read_parquet(SELECTED_PQ)
    sel["match_id"] = pd.to_numeric(sel["match_id"], errors="raise").astype(np.int64)
    con = open_readonly_db(DB)
    try:
        delta_map = _compute_plan_c_delta_map(con)
        blocked_flags = []
        for r in sel.itertuples(index=False):
            dl = delta_map.get(int(r.match_id), 0.0)
            blk, _, _ = evaluate_card_drift_breaker(
                mcat=str(r.mcat),
                market_key=str(r.market_key),
                side_tag=str(r.side_tag),
                league_delta=dl,
                threshold=CARD_BREAKER_THRESHOLD,
            )
            blocked_flags.append(blk)
        sel["plan_c_blocked"] = blocked_flags
        n_blk_dev = int(sel.loc[sel["season"].isin(DEV_SEASONS), "plan_c_blocked"].sum())
        n_blk_26 = int(sel.loc[sel["season"].eq("2026-27"), "plan_c_blocked"].sum())
        df = sel.loc[~sel["plan_c_blocked"]].copy().reset_index(drop=True)
        t_step = _log(
            1, total_steps,
            f"现役基线 B0 就绪（原 {len(sel)} 单，方案 C 拦 Dev {n_blk_dev} / 26-27 {n_blk_26} 单 → 剩余 {len(df)} 单）",
            t0, t_step,
        )

        # 2. 构建五大对齐脊柱与基础队名元数据
        spine = build_match_spine(DB, leagues=BIG5)
        spine["fixture_id"] = pd.to_numeric(spine["fixture_id"], errors="raise").astype(np.int64)
        fix_meta = spine[["fixture_id", "home_team", "away_team"]].drop_duplicates("fixture_id")
        t_step = _log(2, total_steps, f"五大比赛对齐脊柱构建完成（{len(spine)} 场）", t0, t_step)

        # 3. 矿区 1：跨市场实时变盘传导 + S1 第 0 关
        m1_df, m1_meta = _mine1_odds_history(con, df)
        t_step = _log(3, total_steps, "矿区 1（fixture_odds_history 变盘与 S1 第 0 关）提取完成", t0, t_step)

        # 4. 矿区 2：ClubElo 实力锚与 60d 动量
        m2_df = _mine2_clubelo(con, df, fix_meta, m1_df["M1_1x2_gap_t20"])
        t_step = _log(4, total_steps, "矿区 2（ClubElo 实力差与 60 天动量）提取完成", t0, t_step)

        # 5. 矿区 3：8 家多庄初盘结构（严禁 closing）
        m3_df, m3_card_cov = _mine3_multi_opening(con, df)
        t_step = _log(5, total_steps, "矿区 3（8 庄 opening 初盘结构）提取完成", t0, t_step)

        # 6. 矿区 4：PitchAPI 对抗/推进/运气因果近 5 场
        m4_df = _mine4_pitchapi(con, df, spine)
        t_step = _log(6, total_steps, "矿区 4（PitchAPI stats + advanced 近 5 场滚动）提取完成", t0, t_step)

        # 7. 矿区 5 + 6：H2H 事件流 + 首发 Top-2 吃牌/4-9黄临界/身价/竞彩
        m5_df = _mine5_events_h2h(con, df)
        m6_df, m6_jc_meta = _mine6_players_and_jc(con, df, spine)
        # 补一列：竞彩初盘 1X2 强弱差 vs Bet365 T-20 强弱差偏斜
        m6_df["M6_jc_vs_b365_gap_diff"] = np.abs(m6_df["M6_jc_open_1x2_gap"] - m1_df["M1_1x2_gap_t20"])
        t_step = _log(7, total_steps, "矿区 5（H2H/事件）与矿区 6（首发 Top-2/临界黄牌/身价/竞彩）提取完成", t0, t_step)
    finally:
        con.close()

    # 8. 合并体检并生成报告
    feat_df = pd.concat([m1_df, m2_df, m3_df, m4_df, m5_df, m6_df], axis=1)
    full = pd.concat([df, feat_df], axis=1)
    screen_cols = [
        # 矿区 1
        "M1_s1_1x2_gap_narrow",
        "M1_1x2_gap_move_6h",
        "M1_goal_move_6h",
        "M1_ah_move_6h",
        "M1_1x2_whipsaw_6h",
        # 矿区 2
        "M2_elo_diff_abs",
        "M2_elo_vs_mkt_gap",
        "M2_elo_mom60_diff_abs",
        "M2_elo_mom60_sum",
        # 矿区 3
        "M3_sharp_soft_1x2_gap_diff",
        "M3_sharp_soft_gl_diff",
        "M3_sharp_soft_cor_diff",
        "M3_b365_card_open_po",
        # 矿区 4
        "M4_pa_dribbles_sum",
        "M4_pa_duels_sum",
        "M4_pa_tackles_int_sum",
        "M4_pa_takeons_carries_sum",
        "M4_pa_xgot_luck_sum",
        "M4_pa_foul_to_card_rate",
        # 矿区 5
        "M5_h2h_cards_avg",
        "M5_h2h_red_rate",
        "M5_early_card_escal_sum",
        "M5_first_sub_min_avg",
        # 矿区 6
        "M6_xi_top2_card_rate",
        "M6_xi_card_max_sum",
        "M6_xi_yellow_4_9_cnt",
        "M6_xi_value_ratio_sum*",
        "M6_jc_vs_b365_gap_diff",
    ]

    pool_card_under = full["market_key"].astype(str).eq("card_line") & full["side_tag"].astype(str).str.lower().eq("under")
    pool_all_cards = full["mcat"].astype(str).eq("card")
    pool_all_bets = pd.Series(True, index=full.index)
    pool_corners = full["mcat"].astype(str).eq("corner")

    res_all = _evaluate_feature_pool(full, screen_cols, pool_all_bets)
    res_cards = _evaluate_feature_pool(full, screen_cols, pool_all_cards)
    res_cu = _evaluate_feature_pool(full, screen_cols, pool_card_under)
    res_cor = _evaluate_feature_pool(full, screen_cols, pool_corners)

    # 汇总报告
    dev_df = full.loc[full["season"].isin(DEV_SEASONS)]
    r26_df = full.loc[full["season"].eq("2026-27")]

    def _base_stat(d: pd.DataFrame) -> str:
        u = pd.to_numeric(d["unit"], errors="coerce").to_numpy(float)
        hk = pd.to_numeric(d["hk_odds"], errors="coerce").to_numpy(float)
        w, l, p = int((u > 0).sum()), int((u < 0).sum()), int((u == 0).sum())
        wr = 100.0 * w / max(w + l, 1)
        pnl = float(np.where(u > 0, u * hk, u).sum())
        return f"{len(d)} 单（{w}/{l}/{p}，去走胜率 {wr:.2f}%，1u 实水 {pnl:+.2f}u）"

    s1_dev_valid = sum(r["s1_valid"] for r in m1_meta["s1_qual_by_season"] if r["season"] in DEV_SEASONS)
    s1_dev_nz = sum(r["s1_nonzero"] for r in m1_meta["s1_qual_by_season"] if r["season"] in DEV_SEASONS)
    s1_26_valid = next(r["s1_valid"] for r in m1_meta["s1_qual_by_season"] if r["season"] == "2026-27")
    s1_26_nz = next(r["s1_nonzero"] for r in m1_meta["s1_qual_by_season"] if r["season"] == "2026-27")
    s1_min_dev_season = min(r["s1_valid"] for r in m1_meta["s1_qual_by_season"] if r["season"] in DEV_SEASONS)
    s1_qual_pass = (s1_dev_valid >= 300) and (s1_min_dev_season >= 50) and (s1_26_valid >= 20)

    winners_all = [r["feature"] for r in res_all if r["passed"]]
    winners_cards = [r["feature"] for r in res_cards if r["passed"]]
    winners_cu = [r["feature"] for r in res_cu if r["passed"]]
    winners_cor = [r["feature"] for r in res_cor if r["passed"]]

    lines: list[str] = [
        "# 五大 V3.3 C1 (L5b + 方案 C) 六大未用库存极速快筛体检报告",
        "",
        f"- 运行时间：2026-12-13 | 总耗时 `{time.perf_counter() - t0:.1f}s` | 零 36 窗重训、全程只读 SQLite",
        f"- 现役基线 `B0`（`V3.3 C1 + L5b + 方案 C > +0.06` 硬熔断）：",
        f"  - Dev 三季：{_base_stat(dev_df)}（方案 C 拦截 {n_blk_dev} 笔小牌）",
        f"  - `26/27` 开放参考：{_base_stat(r26_df)}（方案 C 拦截 {n_blk_26} 笔小牌）",
        f"- **快筛过关总结（覆盖 ≥40% + 四季 4/4 同向 + 砍最险 15% 在 Dev 与 26/27 均真避亏）**：",
        f"  - 全线（{len(full)} 单）：{', '.join(f'`{x}`' for x in winners_all) if winners_all else '**0 项通过**'}",
        f"  - 全部牌盘（{int(pool_all_cards.sum())} 单）：{', '.join(f'`{x}`' for x in winners_cards) if winners_cards else '**0 项通过**'}",
        f"  - 全场小牌 `card_line + under`（{int(pool_card_under.sum())} 单）：{', '.join(f'`{x}`' for x in winners_cu) if winners_cu else '**0 项通过**'}",
        f"  - 全部角球（{int(pool_corners.sum())} 单）：{', '.join(f'`{x}`' for x in winners_cor) if winners_cor else '**0 项通过**'}",
        "",
        "## 1. 专家 S1 第 0 关数据覆盖与时序资格核查（目标池：`card_line + under`）",
        "",
        f"- 专家预设门槛：Dev 三季有效 ≥ 300 笔、每季 ≥ 50 笔、`26/27` ≥ 20 笔。",
        f"- 实测结果：Dev 三季有效 **`{s1_dev_valid}`** 笔（其中非零 `x > 0` 仅 **`{s1_dev_nz}`** 笔）、单季最低 **`{s1_min_dev_season}`** 笔、`26/27` 有效 **`{s1_26_valid}`** 笔（非零 **`{s1_26_nz}`** 笔）→ **第 0 关资格：{'通过' if s1_qual_pass else '未通过（建议直接止损）'}**。",
        "",
        "| 赛季 | 现役 B0 总单 | 全场小牌原单 | S1 时序有效单 | S1 非零单 (`x>0`) | 目标牌盘最后报价中位年龄(h) | 有效观察窗中位长度(h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in m1_meta["s1_qual_by_season"]:
        lines.append(
            f"| {r['season']} | {r['all_bets']} | {r['card_under_bets']} | {r['s1_valid']} | {r['s1_nonzero']} "
            f"| {_fmt_f(r['med_card_age_h'], '.1f')} | {_fmt_f(r['med_win_len_h'], '.2f')} |"
        )

    lines.extend([
        "",
        "## 2. 补充库内物理覆盖事实核对",
        "",
        f"- **8 庄牌盘初盘覆盖（`fixture_odds_multi.opening.card_line`）**：`{m3_card_cov}`（确认除 Bet365 外其余 7 庄牌盘几乎为 0，不存在“锐庄 vs 软庄牌盘差”）。",
        f"- **竞彩隔离库覆盖**：目标 B0 原单桥接 `jc_matches` 初盘 `{m6_jc_meta['bridge_matched']}/{len(full)}` 笔；历史 `vote_json` 散户支持率命中 **`{m6_jc_meta['vote_matched']}`** 笔（历史积累几乎为 0，暂不可用于历史回测）。",
        "- **`M6_xi_value_ratio_sum*` 边界说明**：`tm_player_roster` 按赛季存身价、无逐日生效日，存在赛季内前视，仅作上限参考。",
        "",
        "## 3. 全线原单体检（球 + 角 + 牌，Dev + 26/27）",
        "",
        *_render_table(res_all),
        "",
        "## 4. 全部牌盘原单体检（占现役 ~79%）",
        "",
        *_render_table(res_cards),
        "",
        "## 5. 全场小牌原单体检（`card_line + under`，专家 S1 目标池）",
        "",
        *_render_table(res_cu),
        "",
        "## 6. 全部角球原单体检",
        "",
        *_render_table(res_cor),
        "",
    ])

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    _log(8, total_steps, f"全部体检完成，报告已写入 {REPORT_PATH}", t0, t_step)

    # 终端精简摘要
    print("\n=== 快筛核心摘要 ===", flush=True)
    print(f"B0 Dev: {_base_stat(dev_df)} | 26/27: {_base_stat(r26_df)}", flush=True)
    print(f"S1 第 0 关: Dev valid={s1_dev_valid} (nz={s1_dev_nz}), min_ssn={s1_min_dev_season}, 26/27 valid={s1_26_valid} (nz={s1_26_nz}) -> {'PASS' if s1_qual_pass else 'FAIL'}", flush=True)
    print(f"全线过关: {winners_all}", flush=True)
    print(f"全牌过关: {winners_cards}", flush=True)
    print(f"全场小牌过关: {winners_cu}", flush=True)
    print(f"角球过关: {winners_cor}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
