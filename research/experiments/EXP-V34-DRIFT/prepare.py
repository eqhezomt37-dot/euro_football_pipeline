"""V3.4 只读重建。底表仅用于同一批实验，输入变化时重新运行本脚本。"""

import json
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "EXP-V33-C0-C1"))
import run_strategy_plugin_matrix as m
from core.common import open_readonly_db
from core.settlement import effective_cards, load_finished_fixtures
from model.core.settlement_probability_head import SettlementProbabilityHead

c = m.c1exp
MARKETS = [
    "home_card_ft",
    "away_card_ft",
    "card_line",
    "corner_line",
    "away_corner_ft",
    "goal_line",
]
EXTRA = ("foul_supply_demand_edge",)


def early():
    path = HERE.parent / "EXP-V33-WATER-GATE/water_gate_scan_v33_picks.csv"
    t = pd.read_csv(path, encoding="utf-8-sig")
    return c._add_sday_week(
        t.loc[t.track.eq("early") & t.min_hk.eq(0.76)].copy()
    ).assign(stake_prod=1.0)


def results(ids):
    # 复用生产的两黄变红口径，实际计数只用于已完赛的历史环境。
    with closing(open_readonly_db()) as db:
        games = load_finished_fixtures(db, ids)
    rows = {}
    for fid, t in games.items():
        h, a = [
            effective_cards(t[k + "黄牌"], t[k + "红牌"], t["罚牌事件JSON"], side)
            for k, side in [("主队", "home"), ("客队", "away")]
        ]
        rows[int(fid)] = [
            h,
            a,
            t["主队全场角球"],
            t["客队全场角球"],
            t["主队全场进球"],
            t["客队全场进球"],
        ]
    r = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["home_card_ft", "away_card_ft", "hc", "away_corner_ft", "hg", "ag"],
    )
    r["card_line"] = r.home_card_ft + r.away_card_ft
    r["corner_line"] = r.hc + r.away_corner_ft
    r["goal_line"] = r.hg + r.ag
    return (
        r[MARKETS]
        .rename_axis("match_id")
        .reset_index()
        .melt("match_id", var_name="market_key", value_name="actual")
    )


def prior_season():
    # 2022–23 只提供盘口与实际均值。该季没有本实验 OOF，不构造预测误差。
    cols = [
        *c.KEY,
        "league",
        "season",
        "team_played_min",
        "kickoff_utc",
        "label_available_at",
        "unit",
        "eff_line",
    ]
    d = pd.read_parquet(
        c.LIVE_DS, columns=cols, filters=[("season", "=", "2022-23")], use_threads=False
    )
    d = d[
        d.market_key.isin(MARKETS) & d.side_tag.eq("over") & d.team_played_min.ge(4)
    ].copy()
    d.match_id = d.match_id.astype("int64")
    d["round_no"] = d.team_played_min + 1
    ko = pd.to_datetime(d.kickoff_utc, utc=True, format="mixed")
    la = pd.to_datetime(d.label_available_at, utc=True, format="mixed")
    d["ready_at"] = pd.concat([ko + pd.Timedelta(minutes=150), la], axis=1).max(axis=1)
    d = d.merge(
        results(d.match_id.unique().tolist()),
        on=["match_id", "market_key"],
        validate="1:1",
    )
    diff = d.actual - d.line
    valid = (
        d.eff_line.notna()
        & d.line.notna()
        & d.unit.notna()
        & np.isclose(np.sign(diff) * np.where(diff.abs().eq(0.25), 0.5, 1.0), d.unit)
    )
    print(f"前置季可复核 {valid.sum()}/{len(d)} 行", flush=True)
    return c._add_sday_week(d.loc[valid])


def main(trial=False):
    start = last = perf_counter()

    def log(i, label):
        nonlocal last
        now = perf_counter()
        print(
            f"[{i}/39] {label} 本步 {now - last:.1f}s 累计 {now - start:.1f}s 预计余 {(now - start) * (39 - i) / max(i, 1):.0f}s",
            flush=True,
        )
        last = now

    print("[0/39] 开始只读重放，预计 1–2 分钟，单窗试跑提前退出", flush=True)
    plugins = m.StrategyPlugins.from_active(
        json.loads(c.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    )
    lab = c._load_prob_lab()
    ds = pd.read_parquet(
        c.LIVE_DS,
        columns=[
            *c.KEY,
            "team_played_min",
            "league",
            "is_half",
            "label_available_at",
            "eff_line",
            "ref_cards_r5",
            "ref_cards_bayes",
            "games_7d_dir",
        ],
        use_threads=False,
    )
    ds.match_id = ds.match_id.astype("int64")
    windows = m.RawOOFStore(c.L0_RAW).list_windows("V32_clean_base_live")
    if trial:
        windows = windows[:5]  # 赛季初 R5 前可能为空，保留历史前缀，只预测最后一窗
    raw = c._replay_2seed_merged(
        m.RawOOFStore(c.EXP_RAW_DIR),
        "C1_live_s42",
        "C1_live_s2024",
        ds,
        fallback_full_mname="C1_live",
        window_ids=windows,
    )
    pool = m.filter_pool(raw.loc[raw.round_no.ge(5)], "excl_corner_hcap")
    pool = m._attach_live_f2(pool, m._DEFAULT_LIVE_F2_SIDECAR)
    pool["z"] = pool.score_raw_odd
    log(1, "双种子预测与 F2")
    # 全量历史拟合，只预测大小盘标准方向及原策略入选行。
    pick = lab._choose_simple(
        pool[~pool.market.isin(plugins.watchlist_only_markets)],
        plugins.score_threshold,
        min_hk=plugins.min_hk,
    )
    assert pool.index.is_unique and pick.match_id.is_unique
    pool["chosen"] = pool.index.isin(pick.index)
    pool["env"] = pool.market_key.isin(MARKETS) & pool.side_tag.eq("over")
    parts = []
    for i, (wid, t) in enumerate(pool.groupby("window_id", sort=True), 2):
        if trial and wid != windows[-1]:
            continue
        head = SettlementProbabilityHead().fit_prefix(
            pool, t.decision_as_of_utc.min(), extra_cols=EXTRA
        )
        pred = head.predict(t[t.env | t.chosen], extra_cols=EXTRA)
        parts.append(pred.drop(columns="states"))
        log(i, wid)
    frame = c._add_sday_week(pd.concat(parts, ignore_index=True))
    p = frame[frame.chosen].copy()
    p["is_vip_base"] = [
        m.is_vip_signal(x, y, z) for x, y, z in zip(p.p_unb, p.ev, p.cold_start)
    ]
    p["board_score_base"] = [
        m.compute_board_score(x, y, z) for x, y, z in zip(p.p_unb, p.ev, p.cold_start)
    ]
    p["ext_corner_open_edge"] = m._attach_corner_ext_open_edge(p)
    ep = early()
    f = m._eval_config(
        prob_all=p,
        early_mcat_map=dict(zip(ep.match_id, ep.mcat)),
        prob_lab=lab,
        plugins=plugins,
    )
    log(38, "原策略仓位")
    base = frame[frame.env].merge(
        ds[[*c.KEY, "eff_line", "ref_cards_r5", "ref_cards_bayes", "games_7d_dir"]],
        on=c.KEY,
        validate="1:1",
        suffixes=("_old", ""),
    )
    base = base.merge(
        results(base.match_id.unique().tolist()),
        on=["match_id", "market_key"],
        validate="1:1",
    )
    # 不接受盘口结算与当前主库矛盾的样本。
    diff = base.actual - base.line
    check = np.sign(diff) * np.where(diff.abs().eq(0.25), 0.5, 1.0)
    assert np.allclose(check, base.unit) and base.eff_line.notna().all()
    if not trial:
        assert len(windows) == 36 and len(f) == 1157
        assert (
            c._metrics_full(f[f.season.ne(c.REF_SEASON)], 102, "stake_prod")["pnl"]
            == 154.48
        )
        prior_season().to_parquet(HERE / "prior.parquet", index=False)
        base.to_parquet(HERE / "environment.parquet", index=False)
        f.to_parquet(HERE / "selected.parquet", index=False)
        c._add_sday_week(
            pool[["match_id", "season", "kickoff_utc"]].drop_duplicates()
        ).to_parquet(HERE / "games.parquet", index=False)
    log(39, f"校验完成 {len(base)} 行 / 入选 {len(f)} 单")


if __name__ == "__main__":
    main()
