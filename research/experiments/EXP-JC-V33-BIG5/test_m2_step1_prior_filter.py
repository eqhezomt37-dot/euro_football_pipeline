"""第一步快验：M2 改用零偏差纯 Prior_V2（不加 12 特征线性层）+ 玩法/联赛筛选，看拼入 M1 后 2 串 1 表现。"""
from __future__ import annotations

import sys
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
import run_m1_m2_jc_v33 as m12
import explore_cap_and_low_odds as ex_cap
import margin_model as mm


def run_variant(
    m1_r5: pd.DataFrame,
    m2_r5: pd.DataFrame,
    days_all: pd.DataFrame,
    m2_leagues: set[str] | None,
    m2_had_only: bool,
    m2_leg_ev_min: float | None,
    leg_min_odds: float,
    rule: dict,
) -> tuple[dict[str, dict], pd.DataFrame]:
    l1 = m12.build_legs_with_domain(m1_r5, "p7_v2", "v2_lh", "v2_la", leg_min_odds)
    if m2_leagues is None:
        legs = l1
    else:
        sub2 = m2_r5[m2_r5["league_name"].isin(m2_leagues)].reset_index(drop=True)
        l2 = m12.build_legs_with_domain(sub2, "p7_v2", "v2_lh", "v2_la", leg_min_odds)
        if m2_had_only:
            l2 = l2[l2["kind"] == "HAD"].reset_index(drop=True)
        if m2_leg_ev_min is not None:
            l2 = l2[l2["ev"] >= m2_leg_ev_min].reset_index(drop=True)
        legs = pd.concat([l1, l2], ignore_index=True)
    books = m12.pair_days_with_domain(legs, min_total_odds=1.80)
    return m12.eval_with_breakdown(books, rule, days_all)


def main() -> None:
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
    tpm = m12.load_team_played_min_all_leagues()
    jc = jc.merge(tpm, on="main_fixture_id", how="left")

    # M1: V2_lin_l2_120
    df_m1, _ = exp.load_or_build_explore_base()
    oof_m1 = pd.read_parquet(exp.OOF_OUT_PATH)
    m1_map = df_m1[["match_id", "prior_lh", "prior_la"]].merge(oof_m1[["match_id", "V2_lin_l2_120"]], on="match_id", how="inner")
    m1_map = m1_map.rename(columns={"match_id": "main_fixture_id", "prior_lh": "v2_lh", "prior_la": "v2_la", "V2_lin_l2_120": "p7_v2"})
    m1 = jc[jc["domain"] == "M1"].merge(m1_map, on="main_fixture_id", how="inner")

    # M2: 纯 Prior_V2（零 12 特征线性残差）
    m2 = jc[jc["domain"] == "M2"].copy().reset_index(drop=True)
    prior_v2_m2, lh_m2, la_m2, _ = m12.build_m2_prior_and_features(m2)
    m2["p7_v2"] = list(prior_v2_m2)
    m2["v2_lh"] = lh_m2
    m2["v2_la"] = la_m2

    m1 = m1[m1["season"].isin((*base.DEV_SEASONS, base.REF_SEASON))].reset_index(drop=True)
    m2 = m2[m2["season"].isin((*base.DEV_SEASONS, base.REF_SEASON))].reset_index(drop=True)
    m1_r5 = abl.apply_round_guard(m1, 5).reset_index(drop=True)
    m2_r5 = abl.apply_round_guard(m2, 5).reset_index(drop=True)

    days_all = pd.concat([m1[["decision_date", "season"]], m2[["decision_date", "season"]]]).drop_duplicates().copy()
    iso = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    ALL5 = {"英格兰冠军联赛", "葡萄牙超级联赛", "荷兰甲级联赛", "德国乙级联赛", "法国乙级联赛"}
    NO_L2 = ALL5 - {"法国乙级联赛"}
    TOP3 = {"英格兰冠军联赛", "葡萄牙超级联赛", "德国乙级联赛"}
    CHAMP = {"英格兰冠军联赛"}

    variants = [
        ("0. M1单独基准", None, False, None),
        ("A. M2纯Prior_V2(全5联赛+全玩法)", ALL5, False, None),
        ("B. M2纯Prior_V2(全5联赛+仅HAD)", ALL5, True, None),
        ("C. M2纯Prior_V2(去法乙4联赛+全玩法)", NO_L2, False, None),
        ("D. M2纯Prior_V2(英冠葡超德乙+全玩法)", TOP3, False, None),
        ("E. M2纯Prior_V2(英冠葡超德乙+仅HAD)", TOP3, True, None),
        ("F. M2纯Prior_V2(仅英冠+全玩法)", CHAMP, False, None),
        ("G. M2纯Prior_V2(全5联赛+单腿EV>=0)", ALL5, False, 0.00),
    ]

    for rlabel, lmin, rule in [
        ("规则1: 现役偏稳 (腿>=1.25, [1.80,3.50], p>=0.35, EV>=-0.08, cap=1)", 1.25,
         {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 3.50, "cap": 1, "ranking": "p_hit", "max_daily": None}),
        ("规则2: 稳胆配价值 (腿>=1.15, [2.00,2.70], p>=0.35, EV>=-0.08, cap=1)", 1.15,
         {"p_min": 0.35, "ev_min": -0.08, "ticket_odds_min": 2.00, "ticket_odds_max": 2.70, "cap": 1, "ranking": "p_hit", "max_daily": None}),
    ]:
        print(f"\n=== {rlabel} ===")
        for vname, lgs_set, had_only, ev_m2 in variants:
            res, ledger = run_variant(m1_r5, m2_r5, days_all, lgs_set, had_only, ev_m2, lmin, rule)
            print(ex_cap.fmt_row(f"{vname:34s}", res))
            if lgs_set is not None and len(ledger):
                dev_l = ledger[ledger["season"].isin(base.DEV_SEASONS)]
                m2_inv = dev_l[dev_l["combo"] != "M1+M1"]
                if len(m2_inv):
                    print(f"    -> 含M2票(Dev): {len(m2_inv):3d}注 | 命中{m2_inv['hit'].mean()*100:5.1f}% | PnL {m2_inv['profit'].sum():+6.2f} (ROI {m2_inv['profit'].mean()*100:+6.1f}%)")


if __name__ == "__main__":
    main()
