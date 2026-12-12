"""V3.3 C1 策略插件开关「标准 14 列」一键消融对照表（全程只读，共用 strategy_plugins.py）。

输出严格遵循 docs/模型评估与实验规范.md 固定 14 列模板：
  1. 表一：逐层叠加表（从裸模型 1u 基线逐项打开插件至现役全开及候选插件）；
  2. 表二：单插件独立开关（Leave-One-Out / Add-One-In）+ 113 周配对 Bootstrap 95% CI + 三季逐季明细；
  3. 表三：现役组合与候选组合的 球 / 角 / 牌 三大类独立明细。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.settlement_probability_head import compute_board_score, is_vip_signal
from model.core.strategy_plugins import (
    StrategyPlugins,
    apply_corner_ext_vip_decision,
    resolve_stake_units,
)
from model.features.water_lines import de_vig_prob
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _attach_live_f2

import run_c0_c1_experiment as c1exp

REPORT_PATH = EXP_DIR / "V33_C1_strategy_plugin_matrix.md"
DB_URI = f"file:{(ROOT / 'data/europe_football.sqlite3').resolve().as_posix()}?mode=ro"


def _sf(val: Any) -> float | None:
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _parse_line_prob(quote: dict | None) -> tuple[float | None, float | None]:
    if not isinstance(quote, dict):
        return None, None
    ln = _sf(quote.get("line"))
    o1, o2 = _sf(quote.get("over")), _sf(quote.get("under"))
    if o1 is None or o2 is None or o1 <= 1.0 or o2 <= 1.0:
        return ln, None
    p1 = de_vig_prob(o1, o2)
    return ln, float(p1) if p1 is not None else None


def _attach_corner_ext_open_edge(df: pd.DataFrame) -> pd.Series:
    """按严格无泄露 opening 报价，为角球行批量计算皇冠/平博 vs Bet365 开盘价差。"""
    edges = np.full(len(df), np.nan)
    corner_mids = sorted(
        int(x) for x in df.loc[df["mcat"].astype(str).eq("corner"), "match_id"].dropna().unique()
    )
    if not corner_mids:
        return pd.Series(edges, index=df.index)
    multi: dict[int, dict[str, dict]] = {}
    conn = sqlite3.connect(DB_URI, uri=True)
    conn.execute("PRAGMA query_only=ON")
    try:
        for i in range(0, len(corner_mids), 800):
            chunk = corner_mids[i:i + 800]
            marks = ",".join("?" for _ in chunk)
            for fid, bm, oj in conn.execute(
                f"""SELECT fixture_id, lower(bookmaker), odds_json FROM fixture_odds_multi
                    WHERE lower(bookmaker) IN ('bet365', 'crown', 'pinnacle')
                      AND fixture_id IN ({marks}) AND odds_json IS NOT NULL""",
                chunk,
            ):
                multi.setdefault(int(fid), {})[str(bm)] = json.loads(oj)
    finally:
        conn.close()

    for idx, row in enumerate(df.to_dict(orient="records")):
        if str(row.get("mcat") or "") != "corner":
            continue
        bms = multi.get(int(row["match_id"]))
        if not bms or "bet365" not in bms:
            continue
        lb, pb = _parse_line_prob((bms["bet365"].get("corner_line") or {}).get("opening"))
        if pb is None:
            continue
        sgn = 1.0 if str(row.get("side_tag") or "").lower() in ("over", "home") else -1.0
        vals = []
        for ebm in ("pinnacle", "crown"):
            if ebm not in bms:
                continue
            le, pe = _parse_line_prob((bms[ebm].get("corner_line") or {}).get("opening"))
            if pe is None:
                continue
            ld = (le - lb) if (le is not None and lb is not None) else 0.0
            vals.append(sgn * ((pe - pb) + 0.30 * ld))
        if vals:
            edges[idx] = float(np.mean(vals))
    return pd.Series(edges, index=df.index)


def _season_pnl_line(df: pd.DataFrame, stake_col: str) -> str:
    parts = []
    for s in (*c1exp.DEV_SEASONS, c1exp.REF_SEASON):
        m = c1exp._metrics_full(df.loc[df["season"].eq(s)], 1, stake_col)
        parts.append(f"{s[2:]}:{m['pnl']:+.1f}u({m['roi']:+.1f}%)")
    return " / ".join(parts)


def _eval_config(
    *,
    prob_all: pd.DataFrame,
    early_mcat_map: dict[int, str],
    prob_lab: Any,
    plugins: StrategyPlugins,
    ext_bypass_layered_cap: bool = True,
) -> pd.DataFrame:
    """用统一 StrategyPlugins 配置重放一次选单与仓位分配，返回成交明细。"""
    df = prob_all
    if plugins.min_season_round is not None:
        df = df.loc[pd.to_numeric(df["round_no"], errors="coerce").ge(plugins.min_season_round)]
    df = df.loc[pd.to_numeric(df["hk_odds"], errors="coerce").ge(plugins.min_hk)]
    if plugins.watchlist_only_markets and "market" in df.columns:
        df = df.loc[~df["market"].isin(plugins.watchlist_only_markets)]
    main_df = prob_lab._choose_simple(df, plugins.score_threshold, min_hk=plugins.min_hk).copy()
    main_df["signal_track"] = "main"
    main_df["is_s2_core"] = [
        early_mcat_map.get(int(mid)) == str(mc) for mid, mc in zip(main_df["match_id"], main_df["mcat"])
    ]
    if plugins.live_confirm_policy == "same_category_swap":
        main_df = main_df.loc[main_df["is_s2_core"]].copy()

    stakes = []
    for row in main_df.to_dict(orient="records"):
        base_vip = bool(row["is_vip_base"]) if plugins.use_prob_head_vip else False
        bscore = float(row["board_score_base"])
        vip, _, boosted = apply_corner_ext_vip_decision(
            is_vip=base_vip,
            board_score=bscore,
            cold_start=bool(row["cold_start"]),
            ev=float(row["ev"]) if np.isfinite(row["ev"]) else float("nan"),
            ext_edge=float(row["ext_corner_open_edge"]) if np.isfinite(row["ext_corner_open_edge"]) else float("nan"),
            threshold=plugins.corner_ext_vip_threshold,
            signal_track="main",
            mcat=str(row["mcat"]),
            market_key=str(row["market_key"]),
            enable_corner_solo=plugins.enable_corner_solo,
        )
        stakes.append(resolve_stake_units(
            is_vip=vip,
            is_s2_core=bool(row["is_s2_core"]),
            live_confirm_policy=plugins.live_confirm_policy,
            use_prob_head_vip=plugins.use_prob_head_vip,
            boosted_by_ext=boosted,
            ext_bypass_layered_cap=ext_bypass_layered_cap,
        ))
    main_df["stake_prod"] = stakes

    if not plugins.enable_corner_solo:
        return main_df

    # 反面对照：开启独立角球副赛道（C1 路线 B 下实证已淘汰）
    ckey = lambda x: (
        x["match_id"].astype(str) + "|" + x["market_key"].astype(str) + "|"
        + x["side_tag"].astype(str) + "|" + x["line"].astype(float).round(3).astype(str)
    )
    excl = set(ckey(main_df)) if not main_df.empty else set()
    cp = prob_all
    if plugins.min_season_round is not None:
        cp = cp.loc[pd.to_numeric(cp["round_no"], errors="coerce").ge(plugins.min_season_round)]
    cp = cp.loc[
        pd.to_numeric(cp["hk_odds"], errors="coerce").ge(plugins.min_hk)
        & cp["market_key"].astype(str).isin(c1exp.CORNER_SOLO_MARKETS)
        & pd.to_numeric(cp["score"], errors="coerce").ge(plugins.corner_solo_threshold)
    ].copy()
    solo = cp.loc[~ckey(cp).isin(excl)].sort_values(
        ["score", "market_key", "side_tag", "line"], ascending=[False, True, True, True], kind="mergesort"
    ).drop_duplicates("match_id", keep="first").copy()
    solo["signal_track"] = "corner_solo"
    solo["stake_prod"] = np.where(solo["is_vip_base"] & plugins.use_prob_head_vip, 1.5, 1.0)
    return pd.concat([main_df, solo], ignore_index=True, sort=False)


def _format_14col_row(label: str, df: pd.DataFrame, n_dev_weeks: int) -> str:
    m_dev = c1exp._metrics_full(df.loc[df["season"].isin(c1exp.DEV_SEASONS)], n_dev_weeks, "stake_prod")
    m_ref = c1exp._metrics_full(df.loc[df["season"].eq(c1exp.REF_SEASON)], 1, "stake_prod")
    return (
        f"| {label} | {m_dev['bets']} | {m_dev['wpw']:.2f} | {m_dev['mix']} "
        f"| {m_dev['unb']:.2f}% | {m_dev['win_dec']:.2f}% | {m_dev['u_sum']:+.1f} | {m_dev['u_dd']:.1f} "
        f"| {m_dev['pnl']:+.2f}u | {m_dev['pnl_dd']:.2f}u | {m_dev['roi']:+.2f}% "
        f"| {m_dev['b_streak']} | {m_dev['d_streak']} | {m_ref['u_sum']:+.1f} |"
    )


def main() -> int:
    t0 = time.perf_counter()
    print("[1/3] 加载现役 V3.3 C1 双 seed 36 窗 OOF 与因果 H0+F2 概率头...", flush=True)
    prob_lab = c1exp._load_prob_lab()
    active = json.loads(c1exp.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    prod_plugins = StrategyPlugins.from_active(active)

    l0_store = RawOOFStore(c1exp.L0_RAW)
    early_base = RawOOFStore(c1exp.EARLY_RAW)
    exp_store = RawOOFStore(c1exp.EXP_RAW_DIR)
    wids = l0_store.list_windows("V32_clean_base_live")
    early_wids = early_base.list_windows("B0_early")

    ds_meta = pd.read_parquet(c1exp.LIVE_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
    ds_meta = ds_meta.drop_duplicates(list(c1exp.KEY))
    eds_meta = pd.read_parquet(c1exp.EARLY_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
    eds_meta = eds_meta.drop_duplicates(list(c1exp.KEY))

    raw_live = c1exp._replay_2seed_merged(exp_store, "C1_live_s42", "C1_live_s2024", ds_meta, fallback_full_mname="C1_live", window_ids=wids)
    raw_early = c1exp._replay_2seed_merged(exp_store, "C1_early_s42", "C1_early_s2024", eds_meta, window_ids=early_wids)

    # 严格按 R5+ 拟合现役因果 H0+F2（与生产 h0_f2_live_v33.joblib 逐位一致）；另备全轮版仅用于“关闭前4轮”对照
    lp_all = filter_pool(raw_live, "excl_corner_hcap")
    lf2_all = _attach_live_f2(lp_all, _DEFAULT_LIVE_F2_SIDECAR)
    lf2_r5 = lf2_all.loc[pd.to_numeric(lf2_all["round_no"], errors="coerce").ge(5)].copy()

    def _fit_prob_frame(frame_in: pd.DataFrame) -> pd.DataFrame:
        out = prob_lab.run_monthly_prob_head(frame_in, extra_cols=("foul_supply_demand_edge",))
        out["is_vip_base"] = [
            is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(out["p_unb"], out["ev"], out["cold_start"])
        ]
        out["board_score_base"] = [
            compute_board_score(pu, ev, cs) for pu, ev, cs in zip(out["p_unb"], out["ev"], out["cold_start"])
        ]
        out = c1exp._add_sday_week(out)
        out["ext_corner_open_edge"] = _attach_corner_ext_open_edge(out)
        return out

    prob_r5 = _fit_prob_frame(lf2_r5)
    prob_all = _fit_prob_frame(lf2_all)

    ep = filter_pool(raw_early, "excl_corner_hcap")
    ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(prod_plugins.min_season_round or 1)]
    if prod_plugins.watchlist_only_markets and "market" in ep.columns:
        ep = ep.loc[~ep["market"].isin(prod_plugins.watchlist_only_markets)]
    epk = prob_lab._choose_simple(ep, prod_plugins.score_threshold, min_hk=prod_plugins.min_hk)
    # 严禁在 Windows 下用 .astype(int)（默认 int32 会溢出截断 64 位 5Dollar match_id）
    early_mcat_map = {int(mid): str(mc) for mid, mc in zip(epk["match_id"].to_numpy(dtype=np.int64), epk["mcat"].astype(str))}

    dev_weeks = sorted(prob_r5.loc[prob_r5["season"].isin(c1exp.DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)
    watch_7 = prod_plugins.watchlist_only_markets

    print(f"[2/3] 运行全插件逐层叠加与单插件消融矩阵... ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 表一：逐层叠加（从最裸的 1u 基线一层层开插件）
    step_specs: list[tuple[str, StrategyPlugins, bool]] = [
        ("L0 裸模型基线 (全轮+全18池+hk>=0.76+1u均注)", StrategyPlugins(
            min_season_round=None, min_hk=0.76, watchlist_only_markets=frozenset(),
            live_confirm_policy="include_added", use_prob_head_vip=False,
            corner_ext_vip_threshold=None, enable_corner_solo=False,
        ), True),
        ("L1 + 前4轮停推 (R5+)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=frozenset(),
            live_confirm_policy="include_added", use_prob_head_vip=False,
            corner_ext_vip_threshold=None, enable_corner_solo=False,
        ), True),
        ("L2 + 踢7弱子玩法 (R5+现役纯1u主推)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="include_added", use_prob_head_vip=False,
            corner_ext_vip_threshold=None, enable_corner_solo=False,
        ), True),
        ("L3 + H0+F2重点1.5u (不限早临共识，全VIP)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="include_added", use_prob_head_vip=True,
            corner_ext_vip_threshold=None, enable_corner_solo=False,
        ), True),
        ("L4 + 路线B早临分层【现役线上组合】", prod_plugins, True),
        ("L5a + 角球跨庄强挺升1.5u (仅早临共识角球)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
            corner_ext_vip_threshold=0.02, enable_corner_solo=False,
        ), False),
        ("L5b + 角球跨庄强挺升1.5u (全部角球主推)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
            corner_ext_vip_threshold=0.02, enable_corner_solo=False,
        ), True),
    ]

    # 表二：围绕现役 L4 的单插件开关对照（关一个 / 换一个 / 加一个）
    toggle_specs: list[tuple[str, StrategyPlugins, bool]] = [
        ("关 round_guard (放开前4轮)", StrategyPlugins(
            min_season_round=None, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
        ), True),
        ("关 watchlist_filter (放回7个弱子玩法)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=frozenset(),
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
        ), True),
        ("关 prob_head_vip (全部锁1.0u均注)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=False,
        ), True),
        ("换 early_live_layer=严S2 (只打早临同大类共识)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="same_category_swap", use_prob_head_vip=True,
        ), True),
        ("开 corner_ext_vip=0.02 (仅早临共识角球升1.5u)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
            corner_ext_vip_threshold=0.02,
        ), False),
        ("开 corner_ext_vip=0.02 (全部角球主推升1.5u)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
            corner_ext_vip_threshold=0.02,
        ), True),
        ("开 corner_solo_track (反面：重开独立角球>=1.65)", StrategyPlugins(
            min_season_round=5, min_hk=0.76, watchlist_only_markets=watch_7,
            live_confirm_policy="route_b_layered", use_prob_head_vip=True,
            enable_corner_solo=True, corner_solo_threshold=1.65,
        ), True),
    ]

    step_frames = {
        lbl: _eval_config(
            prob_all=(prob_all if plg.min_season_round is None else prob_r5),
            early_mcat_map=early_mcat_map, prob_lab=prob_lab, plugins=plg, ext_bypass_layered_cap=byp,
        )
        for lbl, plg, byp in step_specs
    }
    toggle_frames = {
        lbl: _eval_config(
            prob_all=(prob_all if plg.min_season_round is None else prob_r5),
            early_mcat_map=early_mcat_map, prob_lab=prob_lab, plugins=plg, ext_bypass_layered_cap=byp,
        )
        for lbl, plg, byp in toggle_specs
    }
    prod_df = step_frames["L4 + 路线B早临分层【现役线上组合】"]
    l5b_df = step_frames["L5b + 角球跨庄强挺升1.5u (全部角球主推)"]

    print(f"[3/3] 写入标准 14 列报告 {REPORT_PATH.name}... ({time.perf_counter()-t0:.1f}s)", flush=True)
    header_14 = (
        "| 方案 / 版本 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |\n"
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    md: list[str] = [
        "# V3.3 C1 策略插件开关「标准 14 列」消融对照表",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，耗时 `{time.perf_counter()-t0:.1f}s`。",
        "- 数据底座：`V3.3 C1` 双 seed（`42 + 2024`）36 窗严格因果 OOF + 逐月因果 `H0+F2` 概率头；所有规则经 `model/core/strategy_plugins.py` 同源执行。",
        "- 说明：`live_steam_veto_threshold=-0.035` 依赖 6 小时赛前逐笔快照（在 `T-20` 实盘生效，此前已独立验证为正避雷针，离线 36 窗收盘代理表不做伪造重放）。",
        "",
        "## 一、逐层叠加对比表（从裸模型基线逐项打开插件，Dev 113 活跃周）",
        "",
        header_14,
    ]
    for lbl, _, _ in step_specs:
        md.append(_format_14col_row(lbl, step_frames[lbl], n_dev_w))

    md.extend([
        "",
        "## 二、单插件独立开关对比（以现役 L4 为基准：单独关闭或单独开启一项）",
        "",
        header_14,
        _format_14col_row("【基准】现役 L4 (R5+ / 踢7弱 / H0+F2 / 路线B分层)", prod_df, n_dev_w),
    ])
    for lbl, _, _ in toggle_specs:
        md.append(_format_14col_row(lbl, toggle_frames[lbl], n_dev_w))

    md.extend([
        "",
        "### 单插件边际净贡献（vs 现役 L4，113 周配对 Bootstrap 95% CI + 四季逐季实水 PnL）",
        "",
    ])
    for lbl, _, _ in toggle_specs:
        tf = toggle_frames[lbl]
        boot = c1exp._paired_week_boot(prod_df, tf, dev_weeks, "stake_prod")
        md.append(f"- **{lbl}**：{boot} | 分季 `{_season_pnl_line(tf, 'stake_prod')}`")

    md.extend([
        "",
        "## 三、球 / 角 / 牌 三大类独立明细（现役 L4 vs 候选 L5b）",
        "",
        "| 组合 / 大类 | Dev注数 | 占比 | 周均 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水回撤 | 实际 ROI | 连黑单 | 26-27 实水PnL(单) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for pname, pdf in (("现役 L4", prod_df), ("候选 L5b(+角球跨庄1.5u)", l5b_df)):
        dev_p = pdf.loc[pdf["season"].isin(c1exp.DEV_SEASONS)]
        ref_p = pdf.loc[pdf["season"].eq(c1exp.REF_SEASON)]
        tot_n = max(1, len(dev_p))
        for mc, mlbl in (("goal", "进球 goal"), ("corner", "角球 corner"), ("card", "罚牌 card")):
            dm = c1exp._metrics_full(dev_p.loc[dev_p["mcat"].eq(mc)], n_dev_w, "stake_prod")
            rm = c1exp._metrics_full(ref_p.loc[ref_p["mcat"].eq(mc)], 1, "stake_prod")
            md.append(
                f"| {pname} · {mlbl} | {dm['bets']} | {dm['bets']/tot_n*100:.1f}% | {dm['wpw']:.2f} "
                f"| {dm['unb']:.2f}% | {dm['win_dec']:.2f}% | {dm['u_sum']:+.1f} | {dm['pnl']:+.2f}u "
                f"| {dm['pnl_dd']:.2f}u | {dm['roi']:+.2f}% | {dm['b_streak']} | {rm['pnl']:+.2f}u ({rm['bets']}单) |"
            )

    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"标准 14 列消融对照表已生成：{REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
