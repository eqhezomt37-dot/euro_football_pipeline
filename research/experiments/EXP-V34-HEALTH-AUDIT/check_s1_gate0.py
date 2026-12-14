"""五大临场 S1 第零关资格门（只看数据覆盖与非零频率，严禁读取赛果选优）。

按 2026-12-13 审查协议（第 5.3 / 6.1 节）：
1. 严格复放现役 V3.4 临场（F0_eq6 + zpen=0.15 @ 1.82 + watchlist_6 + min_hk=0.76 + R5+ + 同场 Top-1）的全部正式原单。
2. 筛出全场小牌原单（market_key == 'card_line' 且 side_tag == 'under'）。
3. 只读扫描主库 fixture_odds_history（bookmaker='bet365'，market IN ('cards', '1x2')），
   统计在目标牌盘最后有效报价 t_c 之后、临场 t = kickoff - 20min 之前（t_0 = max(t - 6h, t_c)），
   1X2 胜负强弱差收窄 x = max(0, g(t_0) - g(t)) / 0.10 的真实覆盖率、非零频率与月度成熟历史单数。
4. 对照四条预注册硬资格线输出 PASS / INCONCLUSIVE 裁决，不读取或报告任何赛果/盈亏。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(ROOT), str(ROOT / "code"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import DB, open_readonly_db
from core.picks_common import split_daily_tiers
from model.core.pools import POOL_ALIASES, filter_pool
import eval_benchmark as eb

OUT_JSON = EXP_DIR / "s1_gate0_summary.json"
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
ALL_SEASONS = (*DEV_SEASONS, REF_SEASON)


def _parse_ts(val) -> pd.Timestamp | None:
    if not val:
        return None
    ts = pd.to_datetime(val, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _parse_cards_ticks(ticks_json: str) -> list[tuple[pd.Timestamp, float, float, float]]:
    """解析 Bet365 全场大小牌逐笔有效报价，返回按时间排序的 (ts, line, over, under)。"""
    try:
        ticks = json.loads(ticks_json) if isinstance(ticks_json, str) else ticks_json
    except (TypeError, ValueError):
        return []
    out: list[tuple[pd.Timestamp, float, float, float]] = []
    if not isinstance(ticks, list):
        return out
    for tk in ticks:
        if not isinstance(tk, dict):
            continue
        # 严格过滤滚球 tick（minute 非空表示已开球）
        if tk.get("minute") is not None:
            continue
        ts = _parse_ts(tk.get("recorded_at"))
        if ts is None:
            continue
        try:
            line = float(tk.get("line"))
            ov = float(tk.get("over"))
            un = float(tk.get("under"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(line) and ov > 1.0 and un > 1.0:
            out.append((ts, line, ov, un))
    out.sort(key=lambda x: x[0])
    return out


def _parse_1x2_ticks(ticks_json: str) -> list[tuple[pd.Timestamp, float]]:
    """解析 Bet365 1X2 逐笔有效报价，计算固定比例去水后的强弱差 g(t)=|log(p_H/p_A)|。"""
    try:
        ticks = json.loads(ticks_json) if isinstance(ticks_json, str) else ticks_json
    except (TypeError, ValueError):
        return []
    out: list[tuple[pd.Timestamp, float]] = []
    if not isinstance(ticks, list):
        return out
    for tk in ticks:
        if not isinstance(tk, dict):
            continue
        if tk.get("minute") is not None:
            continue
        ts = _parse_ts(tk.get("recorded_at"))
        if ts is None:
            continue
        try:
            oh = float(tk.get("home"))
            od = float(tk.get("draw"))
            oa = float(tk.get("away"))
        except (TypeError, ValueError):
            continue
        if oh > 1.0 and od > 1.0 and oa > 1.0:
            ih, id_, ia = 1.0 / oh, 1.0 / od, 1.0 / oa
            s = ih + id_ + ia
            ph, pa = ih / s, ia / s
            g = abs(math.log(ph / pa))
            out.append((ts, g))
    out.sort(key=lambda x: x[0])
    return out


def _asof_last(ticks: list[tuple[pd.Timestamp, ...]], cutoff: pd.Timestamp):
    """严格向后 as-of 连接：取 recorded_at <= cutoff 的最后一条。"""
    best = None
    for item in ticks:
        if item[0] <= cutoff:
            best = item
        else:
            break
    return best


def replay_v34_live_picks() -> pd.DataFrame:
    """只读重放现役 V3.4 临场（F0_eq6 + zpen=0.15 @ 1.82）全部正式原单（不含赛果列）。"""
    t0 = time.perf_counter()
    print("[1/3] 重放现役 V3.4 临场 36 窗正式原单（严格不读取赛果）...", flush=True)
    replayed = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1")
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))
    min_round = int(active.get("min_season_round", 5))
    live_reg = float((active.get("track_thresholds") or {}).get("live", {}).get("regular", 1.82))

    # 严格剔除赛果列，防止第零关误触标签
    drop_label_cols = [c for c in ("outcome", "unit", "y_unb", "y_win", "y_push", "pnl", "real_pnl") if c in replayed.columns]
    df = replayed.drop(columns=drop_label_cols).copy()
    df["score"] = df["score_zpen_015"]

    df = df[pd.to_numeric(df["team_played_min"], errors="coerce") + 1 >= min_round].copy()
    resolved_pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    if "pool_tag" in df.columns:
        df["pool_tag"] = df["pool_tag"].astype(str).where(df["pool_tag"].astype(str) != "Real_Executable", "Real_Asian")
    df = filter_pool(df, resolved_pool)
    hk_col = "hk_odds" if "hk_odds" in df.columns else "hk"
    df = df[pd.to_numeric(df[hk_col], errors="coerce") >= min_hk].copy()
    if "market" in df.columns:
        df = df[~df["market"].isin(watch_markets)].copy()
    thresholds = {"reference": 1.6, "regular": live_reg, "high_confidence": 2.0, "super_signal": 2.2}
    actionable, _, _ = split_daily_tiers(
        df, score_col="score", thresholds=thresholds, watchlist_top_n=0, match_cap=1,
    )
    print(f"[1/3] 完成：现役 V3.4 临场正式原单 {len(actionable)} 笔（耗时 {time.perf_counter()-t0:.1f}s）", flush=True)
    return actionable


def main() -> int:
    t0 = time.perf_counter()
    picks = replay_v34_live_picks()
    picks["match_id"] = pd.to_numeric(picks["match_id"], errors="raise").astype(np.int64)
    picks["kickoff_ts"] = pd.to_datetime(picks["kickoff_utc"], utc=True, format="mixed")
    picks["month_id"] = picks["kickoff_ts"].dt.strftime("%Y-%m")

    # 识别全场小牌原单（Bet365 observed card_line under）
    mk = picks["market_key"].astype(str) if "market_key" in picks.columns else picks["market"].astype(str)
    st = picks["side_tag"].astype(str).str.lower()
    is_ft_under_card = mk.eq("card_line") & st.eq("under")
    target = picks.loc[is_ft_under_card].copy().reset_index(drop=True)
    print(
        f"[2/3] 筛选全场小牌原单：{len(target)} / {len(picks)} 笔"
        f"（Dev={int(target['season'].isin(DEV_SEASONS).sum())}，26-27={int(target['season'].eq(REF_SEASON).sum())}）",
        flush=True,
    )

    fids = sorted(target["match_id"].unique().tolist())
    cards_map: dict[int, list[tuple[pd.Timestamp, float, float, float]]] = {}
    x2_map: dict[int, list[tuple[pd.Timestamp, float]]] = {}
    if fids:
        with open_readonly_db(DB) as conn:
            ph = ",".join("?" for _ in fids)
            rows = conn.execute(
                f"SELECT fixture_id, market, ticks_json FROM fixture_odds_history "
                f"WHERE fixture_id IN ({ph}) AND lower(bookmaker) = 'bet365' AND market IN ('cards', '1x2')",
                fids,
            ).fetchall()
        for fid, mkt, tj in rows:
            fid_i = int(fid)
            if mkt == "cards":
                cards_map[fid_i] = _parse_cards_ticks(tj)
            elif mkt == "1x2":
                x2_map[fid_i] = _parse_1x2_ticks(tj)

    # 逐笔严格按协议计算 t_c, t_0, g(t_0), g(t), x
    records: list[dict] = []
    for r in target.itertuples(index=False):
        fid = int(r.match_id)
        t_dec = r.kickoff_ts - pd.Timedelta(minutes=20)
        c_ticks = cards_map.get(fid, [])
        x_ticks = x2_map.get(fid, [])
        last_c = _asof_last(c_ticks, t_dec)
        status = "ok"
        x_val = np.nan
        age_min = np.nan
        win_min = np.nan
        n_x2_in_win = 0
        if last_c is None:
            status = "no_card_tick"
        else:
            t_c = last_c[0]
            age_min = (t_dec - t_c).total_seconds() / 60.0
            t_0 = max(t_dec - pd.Timedelta(hours=6), t_c)
            win_min = (t_dec - t_0).total_seconds() / 60.0
            if win_min <= 0:
                status = "zero_window"
            else:
                # 要求 (t_0, t_dec] 内存在可核对的有效 1X2 记录，且 t_0 处存在已知基准状态
                x0 = _asof_last(x_ticks, t_0)
                in_win = [item for item in x_ticks if t_0 < item[0] <= t_dec]
                n_x2_in_win = len(in_win)
                if x0 is None:
                    status = "no_1x2_at_t0"
                elif n_x2_in_win == 0:
                    status = "no_1x2_in_window"
                else:
                    g0 = x0[1]
                    gt = in_win[-1][1]
                    x_val = max(0.0, g0 - gt) / 0.10
        records.append({
            "match_id": fid,
            "season": str(r.season),
            "league": str(r.league),
            "sales_day": str(r.sales_day),
            "sales_week": str(r.sales_week),
            "month_id": str(r.month_id),
            "kickoff_utc": str(r.kickoff_utc),
            "status": status,
            "valid": status == "ok",
            "x": x_val,
            "nonzero_x": bool(status == "ok" and x_val > 1e-12),
            "card_age_min": age_min,
            "window_min": win_min,
            "n_1x2_in_window": n_x2_in_win,
        })

    res = pd.DataFrame(records)
    print(f"[3/3] 逐笔历史报价扫描完成（总耗时 {time.perf_counter()-t0:.1f}s）", flush=True)

    # 分季汇总
    season_rows = []
    for label, sset in [("Dev 合计", set(DEV_SEASONS)), *((s, {s}) for s in ALL_SEASONS)]:
        p_all = picks[picks["season"].isin(sset)]
        sub = res[res["season"].isin(sset)]
        vsub = sub[sub["valid"]]
        nz = sub[sub["nonzero_x"]]
        season_rows.append({
            "区间": label,
            "全线正式原单": int(len(p_all)),
            "全场小牌原单": int(len(sub)),
            "有效可算原单": int(len(vsub)),
            "有效覆盖率": round(len(vsub) / max(len(sub), 1) * 100.0, 1),
            "非零x原单": int(len(nz)),
            "非零占比": round(len(nz) / max(len(vsub), 1) * 100.0, 1),
            "有效销售日": int(vsub["sales_day"].nunique()),
            "有效销售周": int(vsub["sales_week"].nunique()),
            "牌报价年龄P50(分)": round(float(vsub["card_age_min"].median()), 1) if len(vsub) else None,
            "观察窗长P50(分)": round(float(vsub["window_min"].median()), 1) if len(vsub) else None,
            "x>0均值": round(float(nz["x"].mean()), 3) if len(nz) else None,
            "x>0 P90": round(float(nz["x"].quantile(0.90)), 3) if len(nz) else None,
        })

    # 分联赛汇总（Dev）
    dev_res = res[res["season"].isin(DEV_SEASONS)]
    league_rows = []
    for lg, grp in dev_res.groupby("league", sort=True):
        v = grp[grp["valid"]]
        nz = grp[grp["nonzero_x"]]
        league_rows.append({
            "联赛": str(lg),
            "全场小牌原单": int(len(grp)),
            "有效可算原单": int(len(v)),
            "非零x原单": int(len(nz)),
            "非零占比": round(len(nz) / max(len(v), 1) * 100.0, 1),
        })

    # 不可算原因分布（全量）
    status_counts = res["status"].value_counts().to_dict()

    # 按预测月统计“当月开始前已成熟（kickoff + 150min < 月初）的历史有效全场小牌原单数”
    valid_ts = pd.to_datetime(res.loc[res["valid"], "kickoff_utc"], utc=True) + pd.Timedelta(minutes=150)
    monthly_mature = []
    for mid in sorted(res["month_id"].unique()):
        m_start = pd.Timestamp(f"{mid}-01T00:00:00Z")
        hist_n = int((valid_ts < m_start).sum())
        cur_v = int(((res["month_id"] == mid) & res["valid"]).sum())
        monthly_mature.append({"month": mid, "mature_hist_valid": hist_n, "cur_month_valid": cur_v})
    months_ge60 = sum(1 for m in monthly_mature if m["mature_hist_valid"] >= 60)

    # 严格对照第 6.1 节四条硬资格线裁决
    dev_valid = int(dev_res["valid"].sum())
    per_dev_season_valid = {s: int(res.loc[res["season"].eq(s), "valid"].sum()) for s in DEV_SEASONS}
    ref_valid = int(res.loc[res["season"].eq(REF_SEASON), "valid"].sum())
    dev_nz = int(dev_res["nonzero_x"].sum())
    max_season_nz_share = max(
        (int(res.loc[res["season"].eq(s), "nonzero_x"].sum()) / max(dev_nz, 1) for s in DEV_SEASONS),
        default=1.0,
    )
    max_league_nz_share = max(
        (int(dev_res.loc[dev_res["league"].eq(lg), "nonzero_x"].sum()) / max(dev_nz, 1) for lg in dev_res["league"].unique()),
        default=1.0,
    )
    checks = {
        "dev_total_ge_300": dev_valid >= 300,
        "each_dev_season_ge_50": all(v >= 50 for v in per_dev_season_valid.values()),
        "ref_2627_ge_20": ref_valid >= 20,
        "nonzero_not_single_season_or_league": (dev_nz >= 30 and max_season_nz_share < 0.80 and max_league_nz_share < 0.80),
        "has_months_with_mature_ge_60": months_ge60 > 0,
    }
    passed = all(checks.values())
    verdict = "PASS（满足第零关资格线，可进入下一步 1 参数拟合验证）" if passed else "INCONCLUSIVE（未通过第零关数据资格线，按预注册协议立即止损）"

    summary = {
        "verdict": verdict,
        "passed": passed,
        "checks": checks,
        "dev_valid": dev_valid,
        "per_dev_season_valid": per_dev_season_valid,
        "ref_valid": ref_valid,
        "dev_nonzero_x": dev_nz,
        "max_season_nz_share": round(max_season_nz_share, 3),
        "max_league_nz_share": round(max_league_nz_share, 3),
        "months_with_mature_ge_60": f"{months_ge60}/{len(monthly_mature)}",
        "status_counts": status_counts,
        "season_table": season_rows,
        "league_table_dev": league_rows,
        "monthly_mature": monthly_mature,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ S1 第零关资格门裁决 ================")
    print(f"裁决：{verdict}")
    print("硬资格线核对：", json.dumps(checks, ensure_ascii=False))
    print("状态分布：", json.dumps(status_counts, ensure_ascii=False))
    print("\n--- 按季覆盖表 ---")
    print(pd.DataFrame(season_rows).to_string(index=False))
    print("\n--- Dev 分联赛覆盖表 ---")
    print(pd.DataFrame(league_rows).to_string(index=False))
    print(f"\n月度成熟有效单 >= 60 的预测月数：{months_ge60}/{len(monthly_mature)}")
    print(f"摘要已保存：{OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
