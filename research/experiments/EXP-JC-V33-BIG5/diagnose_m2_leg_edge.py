"""M2 四联赛单腿级可救性深度解剖脚本（Sharpen 协议）。

不直接扫 2 串 1 阈值，回到最原始的单腿明细（主胜/客胜/让胜/让负/双平）：
1. 双源边际拆解：主任 vs 外庄价差 (ev_prior = p_prior * odds_jc - 1) 与模型纠偏 (delta_model = (p_model - p_prior) * odds_jc)；
2. 尾端单调性 + 按推单日聚类 Bootstrap 95% CI + 23/24~26/27 逐季一致性；
3. 按腿型（HAD / HHAD / 双平）与 4 联赛拆解；
4. 角色隔离原型：先锁死纯 M1+M1，仅在 M1 当日有落单好腿时，用 M2 高门槛单腿补位，检验净增量。
"""
from __future__ import annotations

import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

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
import run_m1_m2_jc_v33 as m12
import run_m2_fullfeat_jc_v33 as m2f
import margin_model as mm


def day_cluster_boot_ci(df_sub: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """按推单日聚类的块自助法，计算单腿真实 ROI 的 95% 置信区间。"""
    if len(df_sub) < 5:
        return (np.nan, np.nan)
    grp = df_sub.groupby("decision_date", sort=True).agg(n=("pnl", "size"), s=("pnl", "sum"))
    ns = grp["n"].to_numpy(dtype=float)
    ss = grp["s"].to_numpy(dtype=float)
    k = len(ns)
    if k < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    rois = ss[idx].sum(axis=1) / np.maximum(ns[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(rois, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_leg_slice(legs: pd.DataFrame, mask: np.ndarray, label: str) -> str:
    """输出单腿切片的 Dev / Bootstrap CI / 分季逐年 / 26-27 完整统计行。"""
    sub = legs.loc[mask]
    dev = sub[sub["season"].isin(m2f.DEV_SEASONS)]
    oos = sub[sub["season"] == m2f.REF_SEASON]
    n_d = len(dev)
    if n_d == 0:
        return f"| {label} | 0 | - | - | - | - | - | - | - | {len(oos)} | - |"
    theo_ev = float(dev["ev_prior"].mean()) * 100.0
    hr = float(dev["hit"].mean()) * 100.0
    roi = float(dev["pnl"].mean()) * 100.0
    lo, hi = day_cluster_boot_ci(dev)
    ci_s = f"[{lo*100:+.1f}%, {hi*100:+.1f}%]" if np.isfinite(lo) else "-"
    s_rois = []
    for s in m2f.DEV_SEASONS:
        gs = dev[dev["season"] == s]
        s_rois.append(f"{gs['pnl'].mean()*100:+.1f}%({len(gs)})" if len(gs) else "-")
    o_roi = f"{oos['pnl'].mean()*100:+.1f}%" if len(oos) else "-"
    return (
        f"| {label} | {n_d} | {theo_ev:+.2f}% | {hr:.1f}% | {roi:+.2f}% | {ci_s} | "
        f"{s_rois[0]} | {s_rois[1]} | {s_rois[2]} | {len(oos)} | {o_roi} |"
    )


def build_raw_m2_legs() -> pd.DataFrame:
    """展开 M2 四联赛 R5+ 为单腿原始明细表（同时挂 Prior_V2 与最优模型概率）。"""
    m2 = pd.read_parquet(m2f.CACHE_PATH)
    oof = pd.read_parquet(m2f.OOF_PATH)
    m2_eval = m2[m2["season"].isin((*m2f.DEV_SEASONS, m2f.REF_SEASON))].copy().reset_index(drop=True)
    m2_eval = m2_eval.merge(oof[["main_fixture_id", "M2F_slim16_l2_200"]], on="main_fixture_id", how="inner")
    m2_r5 = abl.apply_round_guard(m2_eval, 5).reset_index(drop=True)

    # 分别按 Prior_V2 与 M2F_slim16_l2_200 展开单腿（leg_min_odds=1.15）
    legs_pr = ex_cap.build_legs(m2_r5, "Prior_V2", "v2_lh", "v2_la", 1.15)
    legs_md = ex_cap.build_legs(m2_r5, "M2F_slim16_l2_200", "v2_lh", "v2_la", 1.15)
    # 两表行顺序严格一致（同一 match_id + option）
    assert len(legs_pr) == len(legs_md)
    lg_map = dict(zip(m2_r5["main_fixture_id"].to_numpy(np.int64), m2_r5["league_name"].to_numpy()))

    df = legs_pr.rename(columns={"probability": "p_prior", "ev": "ev_prior"}).copy()
    df["p_model"] = legs_md["probability"].to_numpy(dtype=float)
    df["ev_model"] = legs_md["ev"].to_numpy(dtype=float)
    df["delta_model"] = (df["p_model"] - df["p_prior"]) * df["odds"]
    df["pnl"] = np.where(df["hit"].to_numpy(dtype=bool), df["odds"].to_numpy(dtype=float) - 1.0, -1.0)
    df["league_name"] = df["main_fixture_id"].map(lg_map)
    return df


def test_orphan_rescue(m2_legs: pd.DataFrame) -> None:
    """角色隔离原型：先锁死纯 M1+M1，仅对 M1 当日落单好腿测试 M2 高门槛单腿补位。"""
    jc_raw = pd.read_parquet(ECO_DIR / "input/jc.parquet")
    m1_elig = (
        jc_raw.main_fixture_id.notna() & (jc_raw.domain == "M1")
        & jc_raw.season.isin((*m2f.DEV_SEASONS, m2f.REF_SEASON))
        & ~jc_raw.early_excluded.fillna(True) & ~jc_raw.sale_weekday_mismatch
        & ~jc_raw.bridge_duplicate & ~jc_raw.official_score_conflict
        & jc_raw.is_cancel.fillna(0).eq(0)
        & jc_raw[["home_goals", "away_goals"]].notna().all(axis=1)
        & (mm.quotes(jc_raw, "ww") > 1).all(axis=1)
        & ((mm.quotes(jc_raw, "cutoff_had") > 1).all(axis=1) | (mm.quotes(jc_raw, "cutoff_hhad") > 1).all(axis=1))
    )
    m1_jc = jc_raw.loc[m1_elig].copy()
    m1_jc["main_fixture_id"] = m1_jc["main_fixture_id"].astype(np.int64)
    m1_jc["match_id"] = m1_jc["match_id"].astype(np.int64)
    m1_jc = m1_jc.merge(m12.load_team_played_min_all_leagues(), on="main_fixture_id", how="left")

    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(
        oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner"
    ).rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "p7_v2"})
    m1_r5 = abl.apply_round_guard(m1_jc.merge(m1_map, on="main_fixture_id", how="inner"), 5).reset_index(drop=True)

    m1_legs = ex_cap.build_legs(m1_r5, "p7_v2", "v2_lh", "v2_la", 1.15)
    m1_books = m12.pair_days_with_domain(m1_legs.assign(domain="M1"), min_total_odds=1.80)
    rule = {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": None}

    # 先找出纯 M1+M1 已占用的 (decision_date, fixture_id)
    used_m1: dict[str, set[int]] = {}
    for date, pairs in m1_books.items():
        mask = ex_cap.pick_one_rule(pairs, rule)
        if mask.any():
            sel = pairs.loc[mask]
            used_m1[date] = set(sel["i"].tolist()) | set(sel["j"].tolist())

    # 找出 M1 当日未被 M1+M1 占用的落单腿
    m1_orphans = m1_legs[
        m1_legs.apply(lambda r: int(r["main_fixture_id"]) not in used_m1.get(r["decision_date"], set()), axis=1)
    ].copy()

    print("\n=== 四、角色隔离原型：先锁死 M1+M1，仅用 M2 高门槛单腿补 M1 落单 ===")
    print("| M2 补位单腿门槛（ev_prior） | Dev 补位注数 | Dev 补位命中 | Dev 补位 PnL | Dev 补位 ROI | 23/24 | 24/25 | 25/26 | 26/27 注数 | 26/27 PnL |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for ev_thr in (-0.06, -0.04, -0.02, 0.00, 0.02):
        m2_cand = m2_legs[m2_legs["ev_prior"] >= ev_thr].copy()
        rows = []
        for date, g1 in m1_orphans.groupby("decision_date", sort=True):
            g2 = m2_cand[m2_cand["decision_date"] == date]
            if g2.empty:
                continue
            # M1 落单腿 × M2 达标单腿笛卡尔配对，按同一规则 cap=1 贪心选
            cand_pairs = []
            for r1 in g1.itertuples(index=False):
                for r2 in g2.itertuples(index=False):
                    tot = float(r1.odds) * float(r2.odds)
                    ph = float(r1.probability) * float(r2.p_prior)
                    ev = tot * ph - 1.0
                    if 2.00 <= tot <= 2.70 and ph >= 0.35 and ev >= -0.08:
                        hit = bool(r1.hit) and bool(r2.hit)
                        cand_pairs.append({
                            "i": int(r1.main_fixture_id), "j": int(r2.main_fixture_id),
                            "season": r1.season, "decision_date": date,
                            "odds": tot, "p_hit": ph, "ev": ev, "hit": hit,
                            "profit": (tot - 1.0) if hit else -1.0,
                        })
            if not cand_pairs:
                continue
            pdf = pd.DataFrame(cand_pairs).sort_values("p_hit", ascending=False, kind="stable")
            used_i, used_j = set(), set()
            for r in pdf.itertuples(index=False):
                if r.i in used_i or r.j in used_j:
                    continue
                used_i.add(r.i)
                used_j.add(r.j)
                rows.append({"season": r.season, "decision_date": r.decision_date, "hit": r.hit, "profit": r.profit})
        led = pd.DataFrame(rows, columns=["season", "decision_date", "hit", "profit"])
        dev = led[led["season"].isin(m2f.DEV_SEASONS)]
        oos = led[led["season"] == m2f.REF_SEASON]
        if len(dev) == 0:
            print(f"| ev_prior >= {ev_thr:+.2f} | 0 | - | +0.00u | - | - | - | - | {len(oos)} | {oos['profit'].sum():+.2f}u |")
            continue
        s_p = [f"{dev[dev['season']==s]['profit'].sum():+.2f}u" for s in m2f.DEV_SEASONS]
        print(
            f"| ev_prior >= {ev_thr:+.2f} | {len(dev)} | {dev['hit'].mean()*100:.1f}% | "
            f"{dev['profit'].sum():+.2f}u | {dev['profit'].mean()*100:+.2f}% | "
            f"{s_p[0]} | {s_p[1]} | {s_p[2]} | {len(oos)} | {oos['profit'].sum():+.2f}u |"
        )


def main() -> None:
    t0 = time.perf_counter()
    legs = build_raw_m2_legs()
    print(f"[M2 单腿明细展开完成] 总腿数={len(legs)} (Dev={int(legs['season'].isin(m2f.DEV_SEASONS).sum())}, 26/27={int((legs['season']==m2f.REF_SEASON).sum())}, {time.perf_counter()-t0:.2f}s)\n")

    hdr = "| 切片 | Dev 腿数 | 理论 EV | Dev 命中 | Dev 真实 ROI | 日聚类 95% CI | 23/24 | 24/25 | 25/26 | 26/27 腿数 | 26/27 ROI |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    print("=== 一、双源边际尾端单调性检验：主任 vs 外庄价差 (ev_prior) 与总模型 (ev_model) ===")
    print(hdr)
    print(sep)
    print(summarize_leg_slice(legs, np.ones(len(legs), dtype=bool), "全量 M2 单腿 (odds>=1.15)"))
    for thr in (-0.08, -0.05, -0.02, 0.00, 0.02, 0.05):
        print(summarize_leg_slice(legs, legs["ev_prior"].to_numpy() >= thr, f"纯外庄价差 ev_prior >= {thr:+.2f}"))
    for thr in (-0.05, -0.02, 0.00, 0.02, 0.05):
        print(summarize_leg_slice(legs, legs["ev_model"].to_numpy() >= thr, f"带模型 ev_model >= {thr:+.2f}"))

    print("\n=== 二、纯模型纠偏斜率检验：delta_model = (p_model - p_prior) * odds_jc ===")
    print(hdr)
    print(sep)
    for lo_v, hi_v, lb in [(-9.0, -0.02, "模型看空 delta < -0.02"), (-0.02, 0.02, "模型中性 [-0.02, +0.02]"), (0.02, 9.0, "模型看多 delta > +0.02"), (0.04, 9.0, "模型强看多 delta > +0.04")]:
        m = (legs["delta_model"].to_numpy() >= lo_v) & (legs["delta_model"].to_numpy() < hi_v)
        print(summarize_leg_slice(legs, m, lb))

    print("\n=== 三、按腿型与联赛拆解（仅看相对高价值区 ev_prior >= -0.05 与 >= 0.00）===")
    print(hdr)
    print(sep)
    for k in ("HAD", "HHAD", "双平"):
        print(summarize_leg_slice(legs, (legs["kind"] == k).to_numpy() & (legs["ev_prior"].to_numpy() >= -0.05), f"腿型 {k} (ev_prior>=-0.05)"))
    for k in ("HAD", "HHAD", "双平"):
        print(summarize_leg_slice(legs, (legs["kind"] == k).to_numpy() & (legs["ev_prior"].to_numpy() >= 0.00), f"腿型 {k} (ev_prior>=0.00)"))
    for lg in m2f.M2_JC_LEAGUE_NAMES:
        print(summarize_leg_slice(legs, (legs["league_name"] == lg).to_numpy() & (legs["ev_prior"].to_numpy() >= -0.05), f"{lg} (ev_prior>=-0.05)"))

    test_orphan_rescue(legs)
    print(f"\n[全部解剖完成] 总耗时 {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
