"""现役完整 L5b 路线 B 全赛道严格模拟：验证联赛发牌动态漂移状态 delta_log_mkt 是否值得上线。

全程只读：
1. 严格复用 run_strategy_plugin_matrix.py 的现役 V3.3 C1 双 seed 36 窗 OOF、因果 H0+F2 与 L5b 插件配置；
2. 复用 V4.0 严格因果分层联赛对数漂移状态 delta_log_mkt（ready_at < kickoff - 20min，不依赖推单输赢）；
3. 输出 14 列标准对照表、4 季分季明细、113 周配对 Bootstrap 95% CI、精确新增/移除账，
   以及 2026-12-04 至 2026-12-12 深圳 ECS 线上最新实盘的逐单模拟复核。
"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V40_DIR = Path(__file__).resolve().parent
E1_DIR = ROOT / "research" / "experiments" / "EXP-V34-E1-CARD-ATTRIB"
C1_DIR = ROOT / "research" / "experiments" / "EXP-V33-C0-C1"
for _p in (ROOT, ROOT / "code", V40_DIR, E1_DIR, C1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.settlement_probability_head import compute_board_score, is_vip_signal
from model.core.strategy_plugins import StrategyPlugins
from model.features.water_lines import de_vig_prob, V31_WATER_KAPPAS
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _attach_live_f2

import run_c0_c1_experiment as c1exp
import run_e1_card_attribution as e1
import run_strategy_plugin_matrix as spm
import run_v40_card_count_mvp as v40

REPORT_PATH = V40_DIR / "l5b_full_sim_report.md"
ECS_DEC_JSON = Path(
    r"C:\Users\12626\.gemini\antigravity\brain\956cc396-eecb-4c4f-b159-aa7a86001581\scratch\ecs_dec4_12.json"
)
CARD_LEVEL_MARKETS = frozenset({"card_line", "home_card_ft", "away_card_ft"})


def _apply_delta_to_frame(
    df: pd.DataFrame,
    delta_map: dict[int, float],
    *,
    mode: str,
    alpha: float,
) -> pd.DataFrame:
    """按严格因果联赛漂移状态调整牌盘大小/单队牌分值（不改球/角与让牌）。"""
    out = df.copy()
    if alpha == 0.0 or mode == "none":
        return out
    mids = out["match_id"].to_numpy(dtype=np.int64)
    delta = np.array([delta_map.get(int(m), 0.0) for m in mids], dtype=np.float64)
    is_card_lvl = (
        out["mcat"].astype(str).eq("card").to_numpy()
        & out["market_key"].astype(str).isin(CARD_LEVEL_MARKETS).to_numpy()
    )
    side = out["side_tag"].astype(str).str.lower().to_numpy()
    score = pd.to_numeric(out["score"], errors="coerce").to_numpy(dtype=np.float64)

    adj = np.zeros_like(score)
    if mode == "brake_under":
        # 单边防逆风刹车：仅在联赛实际发牌明显高于盘口（delta > 0）时抑制小牌分值，绝不扩量
        mask = is_card_lvl & (side == "under") & (delta > 0.0)
        adj[mask] = -alpha * delta[mask]
    elif mode == "sym":
        # 双向温度计：上漂联赛压小牌、抬大牌；下漂联赛微抬小牌、压大牌
        mask_u = is_card_lvl & (side == "under")
        mask_o = is_card_lvl & (side == "over")
        adj[mask_u] = -alpha * delta[mask_u]
        adj[mask_o] = +alpha * delta[mask_o]
    elif mode == "under_only":
        # 仅调小牌（上漂压、下漂抬），不动大牌
        mask_u = is_card_lvl & (side == "under")
        adj[mask_u] = -alpha * delta[mask_u]
    else:
        raise ValueError(f"未知 mode: {mode}")

    out["score"] = score + adj
    return out


def _paired_week_boot_pnl_roi(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    weeks: list[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float, float, float, float]:
    """按 113 个开发周配对 Bootstrap 检验 ΔPnL 与 ΔROI 的 95% CI。"""
    w_idx = pd.Index(weeks, name="sales_week")

    def _agg(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        sub = d.loc[d["season"].isin(c1exp.DEV_SEASONS)].copy()
        u = pd.to_numeric(sub["unit"], errors="coerce").fillna(0.0).to_numpy(float)
        hk = pd.to_numeric(sub["hk_odds"], errors="coerce").fillna(0.0).to_numpy(float)
        st = pd.to_numeric(sub["stake_prod"], errors="coerce").fillna(1.0).to_numpy(float)
        sub["w_pnl"] = np.where(u > 0.0, u * hk, u) * st
        sub["w_st"] = st
        g = sub.groupby("sales_week")[["w_pnl", "w_st"]].sum().reindex(w_idx, fill_value=0.0)
        return g["w_pnl"].to_numpy(float), g["w_st"].to_numpy(float)

    bp, bs = _agg(base_df)
    cp, cs = _agg(cand_df)
    m = len(weeks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    dp_b = (cp[idx] - bp[idx]).sum(axis=1)
    roi_c = cp[idx].sum(axis=1) / np.maximum(cs[idx].sum(axis=1), 1e-9)
    roi_b = bp[idx].sum(axis=1) / np.maximum(bs[idx].sum(axis=1), 1e-9)
    dr_b = (roi_c - roi_b) * 100.0
    dp_obs = float((cp - bp).sum())
    dr_obs = float((cp.sum() / max(cs.sum(), 1e-9) - bp.sum() / max(bs.sum(), 1e-9)) * 100.0)
    return (
        dp_obs,
        float(np.quantile(dp_b, 0.025)),
        float(np.quantile(dp_b, 0.975)),
        dr_obs,
        float(np.quantile(dr_b, 0.025)),
        float(np.quantile(dr_b, 0.975)),
    )


def _pick_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["match_id"].astype(str) + "|" + df["market_key"].astype(str) + "|"
        + df["side_tag"].astype(str) + "|" + df["line"].astype(float).round(3).astype(str)
    )


def _diff_summary(base_df: pd.DataFrame, cand_df: pd.DataFrame, season_mask_fn) -> dict[str, Any]:
    b = base_df.loc[season_mask_fn(base_df)].copy()
    c = cand_df.loc[season_mask_fn(cand_df)].copy()
    bk = set(_pick_key(b)) if len(b) else set()
    ck = set(_pick_key(c)) if len(c) else set()
    add = c.loc[~_pick_key(c).isin(bk)] if len(c) else c
    drp = b.loc[~_pick_key(b).isin(ck)] if len(b) else b

    def _wlp_pnl(d: pd.DataFrame) -> tuple[str, float]:
        if len(d) == 0:
            return "0/0/0", 0.0
        u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(float)
        hk = pd.to_numeric(d["hk_odds"], errors="coerce").fillna(0.0).to_numpy(float)
        st = pd.to_numeric(d["stake_prod"], errors="coerce").fillna(1.0).to_numpy(float)
        pnl = float((np.where(u > 0.0, u * hk, u) * st).sum())
        w = int((u > 0).sum())
        l = int((u < 0).sum())
        p = int((u == 0).sum())
        return f"{w}/{l}/{p}", float(pnl)

    add_wlp, add_pnl = _wlp_pnl(add)
    drp_wlp, drp_pnl = _wlp_pnl(drp)
    return {
        "n_add": len(add),
        "add_wlp": add_wlp,
        "add_pnl": add_pnl,
        "n_drp": len(drp),
        "drp_wlp": drp_wlp,
        "drp_pnl": drp_pnl,
    }


def _eff_line_from_card_quote(q: dict | None) -> float | None:
    if not isinstance(q, dict):
        return None
    try:
        ln = float(q.get("line"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(ln):
        return None
    try:
        ov = float(q.get("over"))
        un = float(q.get("under"))
    except (TypeError, ValueError):
        return ln
    if np.isfinite(ov) and np.isfinite(un) and ov > 1.0 and un > 1.0:
        po = de_vig_prob(ov, un)
        if po is not None:
            return float(ln + V31_WATER_KAPPAS["card_line"] * (float(po) - 0.5))
    return ln


def _evaluate_dec4_12(hist_card_df: pd.DataFrame) -> list[str]:
    """将 delta_log_mkt 顺延到 2026-12-04 ~ 2026-12-12 并逐单核对 ECS 线上正式与边缘牌单。"""
    if not ECS_DEC_JSON.is_file():
        return ["- 未找到 ECS 12 月初暂存快照，跳过 12 月 4–12 日逐单复核。"]
    payload = json.loads(ECS_DEC_JSON.read_text(encoding="utf-8-sig"))
    post_big5 = payload.get("post_big5") or []
    dec_rows = payload.get("dec") or []

    # 仅取有真实完赛总牌数的场次；缺 card_line 报价时用同联赛本季历史中位线兜底（注明覆盖率）
    lg_med = hist_card_df.loc[hist_card_df["season"].astype(str).eq("2026-27")].groupby("league")["eff_line"].median().to_dict()
    ext_rows = []
    n_with_quote = 0
    for r in post_big5:
        if r.get("total_cards") is None:
            continue
        eff = _eff_line_from_card_quote(r.get("card_line"))
        if eff is not None:
            n_with_quote += 1
        else:
            eff = float(lg_med.get(r["league"], 4.2))
        ko = pd.Timestamp(r["kickoff_utc"]).tz_convert("UTC")
        ext_rows.append({
            "match_id": int(r["match_id"]),
            "league": str(r["league"]),
            "kickoff_utc": ko,
            "ready_at": ko + pd.Timedelta(minutes=150),
            "total_cards": float(r["total_cards"]),
            "eff_line": float(eff),
        })

    base_hist = hist_card_df[["match_id", "league", "kickoff_utc", "ready_at", "total_cards", "eff_line"]].copy()
    base_hist["kickoff_utc"] = pd.to_datetime(base_hist["kickoff_utc"], utc=True)
    base_hist["ready_at"] = pd.to_datetime(base_hist["ready_at"], utc=True)

    # 也把 12 月 4–12 日所有待评估的决策场次放进列表（保证即使未完赛也能算出精确开球前 delta_log_mkt）
    known_ids = set(base_hist["match_id"].astype(np.int64)) | {r["match_id"] for r in ext_rows}
    for d in dec_rows:
        mid_raw = str(d[17]).replace("5Dollar-", "")
        try:
            mid = int(mid_raw)
        except ValueError:
            continue
        if mid not in known_ids:
            ko = pd.Timestamp(d[18]).tz_convert("UTC")
            ext_rows.append({
                "match_id": mid,
                "league": str(d[3]),
                "kickoff_utc": ko,
                "ready_at": ko + pd.Timedelta(minutes=150),
                "total_cards": np.nan,
                "eff_line": float(lg_med.get(str(d[3]), 4.2)),
            })
            known_ids.add(mid)

    comb = pd.concat([base_hist, pd.DataFrame(ext_rows)], ignore_index=True)
    comb = comb.drop_duplicates("match_id", keep="first").sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    delta_arr, _ = v40.compute_causal_league_log_drift(comb, "eff_line")
    dmap = dict(zip(comb["match_id"].to_numpy(dtype=np.int64), delta_arr))

    # 统计 12-12 末期各联赛温度计读数
    tail_lg = comb.loc[comb["kickoff_utc"] >= pd.Timestamp("2026-12-04", tz="UTC")].copy()
    tail_lg["delta"] = tail_lg["match_id"].map(dmap)
    lg_last = tail_lg.groupby("league")["delta"].last().to_dict()

    lines = [
        f"- 12 月 4–12 日补入 {len(ext_rows)} 场五大完赛/决策场次（其中 {n_with_quote} 场含实时 Bet365 牌盘，其余按本季同联赛中位线近似，仅用于严格因果更新 `delta_log_mkt`）。",
        "- 截至 2026-12-12 各联赛最新 `delta_log_mkt`："
        + " / ".join(f"{k} `{v:+.4f}`" for k, v in sorted(lg_last.items())),
        "",
        "| 日期 | 联赛 | 对阵 | 玩法/方向 | 原分 | 仓位 | 赛果(1u) | `delta_log_mkt` | 单边刹车(α=2) | 双向(α=1) | 双向(α=2) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for d in dec_rows:
        run_date, role, track, lg, home, away, mcat, kind, mkey, side, tier, stake, hk, ln, sc, pnl, outcome, mid_s, ko = d
        if str(mcat) != "card" or str(mkey) not in CARD_LEVEL_MARKETS:
            continue
        if float(sc or 0.0) < 1.65:
            continue
        mid = int(str(mid_s).replace("5Dollar-", ""))
        dl = float(dmap.get(mid, 0.0))
        sgn = 1.0 if str(side).lower() == "over" else -1.0
        sc_f = float(sc)

        def _fmt_act(sc_new: float) -> str:
            was = sc_f >= 1.80
            now = sc_new >= 1.80
            if was and not now:
                return f"**拦掉** ({sc_new:.3f})"
            if not was and now:
                return f"**新增** ({sc_new:.3f})"
            return f"{'留' if now else '无'} ({sc_new:.3f})"

        sc_b2 = sc_f - (2.0 * max(dl, 0.0) if sgn < 0 else 0.0)
        sc_s1 = sc_f + 1.0 * sgn * dl
        sc_s2 = sc_f + 2.0 * sgn * dl
        pnl_s = f"{float(pnl):+.3f}u" if pnl is not None else "-"
        lines.append(
            f"| {run_date} | {lg} | {home} vs {away} | {mkey}/{side} ({ln}) | {sc_f:.3f} | {float(stake):.1f}u | {pnl_s} ({outcome}) "
            f"| {dl:+.4f} | {_fmt_act(sc_b2)} | {_fmt_act(sc_s1)} | {_fmt_act(sc_s2)} |"
        )
    return lines


def main() -> int:
    t0 = time.perf_counter()
    print("[1/4] 加载 E1 牌盘全历史底表并计算严格因果 delta_log_mkt...", flush=True)
    df_e1, _ = e1.load_e1_dataset()
    card_tot = df_e1.loc[df_e1["market_key"] == "card_line"].drop_duplicates("match_id").copy()
    card_tot = card_tot.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    delta_arr, _ = v40.compute_causal_league_log_drift(card_tot, "eff_line")
    delta_map = dict(zip(card_tot["match_id"].to_numpy(dtype=np.int64), delta_arr))
    print(f"  已完成 {len(delta_map)} 场严格因果 delta_log_mkt 计算 ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("[2/4] 加载现役 V3.3 C1 双 seed 36 窗 OOF 与 L5b 路线 B 完整上下文...", flush=True)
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

    lp_all = filter_pool(raw_live, "excl_corner_hcap")
    lf2_all = _attach_live_f2(lp_all, _DEFAULT_LIVE_F2_SIDECAR)
    lf2_r5 = lf2_all.loc[pd.to_numeric(lf2_all["round_no"], errors="coerce").ge(5)].copy()

    prob_r5 = prob_lab.run_monthly_prob_head(lf2_r5, extra_cols=("foul_supply_demand_edge",))
    prob_r5["is_vip_base"] = [is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(prob_r5["p_unb"], prob_r5["ev"], prob_r5["cold_start"])]
    prob_r5["board_score_base"] = [compute_board_score(pu, ev, cs) for pu, ev, cs in zip(prob_r5["p_unb"], prob_r5["ev"], prob_r5["cold_start"])]
    prob_r5 = c1exp._add_sday_week(prob_r5)
    prob_r5["ext_corner_open_edge"] = spm._attach_corner_ext_open_edge(prob_r5)

    ep_base = filter_pool(raw_early, "excl_corner_hcap")
    ep_base = ep_base.loc[pd.to_numeric(ep_base["round_no"], errors="coerce").ge(prod_plugins.min_season_round or 1)].copy()
    if prod_plugins.watchlist_only_markets and "market" in ep_base.columns:
        ep_base = ep_base.loc[~ep_base["market"].isin(prod_plugins.watchlist_only_markets)].copy()

    lf2_all_wk = c1exp._add_sday_week(lf2_all[["season", "kickoff_utc"]])
    dev_weeks = sorted(lf2_all_wk.loc[lf2_all_wk["season"].isin(c1exp.DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)
    print(f"  全赛道上下文就绪（Dev {n_dev_w} 活跃周），耗时 {time.perf_counter()-t0:.1f}s", flush=True)

    print("[3/4] 运行现役 L5b vs delta_log_mkt 全赛道 4 季消融矩阵...", flush=True)
    arms = [
        ("现役基线 V3.3 C1 (L5b)", "none", 0.0, False),
        ("单边防逆风刹车 α=1.0 (仅临场)", "brake_under", 1.0, False),
        ("单边防逆风刹车 α=2.0 (仅临场)", "brake_under", 2.0, False),
        ("单边防逆风刹车 α=3.0 (仅临场)", "brake_under", 3.0, False),
        ("单边防逆风刹车 α=2.0 (早临同步)", "brake_under", 2.0, True),
        ("双向温度计 α=0.5 (仅临场)", "sym", 0.5, False),
        ("双向温度计 α=1.0 (仅临场)", "sym", 1.0, False),
        ("双向温度计 α=1.5 (仅临场)", "sym", 1.5, False),
        ("双向温度计 α=2.0 (仅临场)", "sym", 2.0, False),
        ("双向温度计 α=1.0 (早临同步)", "sym", 1.0, True),
    ]

    results: dict[str, pd.DataFrame] = {}
    for label, mode, alpha, sync_early in arms:
        ep_use = _apply_delta_to_frame(ep_base, delta_map, mode=mode, alpha=alpha) if sync_early else ep_base
        epk = prob_lab._choose_simple(ep_use, prod_plugins.score_threshold, min_hk=prod_plugins.min_hk)
        early_mcat_map = {int(mid): str(mc) for mid, mc in zip(epk["match_id"].to_numpy(dtype=np.int64), epk["mcat"].astype(str))}
        live_use = _apply_delta_to_frame(prob_r5, delta_map, mode=mode, alpha=alpha)
        res_df = spm._eval_config(
            prob_all=live_use,
            early_mcat_map=early_mcat_map,
            prob_lab=prob_lab,
            plugins=prod_plugins,
        )
        results[label] = res_df

    base_label = arms[0][0]
    base_df = results[base_label]

    print("[4/4] 汇总 14 列总表、Bootstrap 检验、新增/移除账与 12 月初 ECS 实盘复核...", flush=True)
    lines: list[str] = [
        "# V3.3 C1 (L5b) 全赛道叠加 `delta_log_mkt` 4 季 + 12 月初实盘严格模拟报告",
        "",
        f"2026-12-13 · 全程只读复现现役 `L5b` 路线 B 完整规则（球/角/牌全赛道、`R5+`、`min_hk=0.76`、7 观察玩法剔除、早临共识 `1.5u` VIP + 角球跨庄 VIP），仅在牌盘总量/单队牌行（`card_line`/`home_card_ft`/`away_card_ft`）叠加严格因果联赛发牌漂移状态 `delta_log_mkt`（不改动任何模型包或现役配置）。",
        "",
        "## 1. 标准 14 列全赛道对照表（Dev 3 季 113 周 + 26/27 截至 12-03）",
        "",
        "| 方案 | Dev单数 | 周均 | 球/角/牌 | 不败% | 去走胜率% | 纯unit | unit回撤 | 实盘PnL | 日级DD | ROI% | 连黑 | 连亏日 | 26/27 pure_u |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, _, _, _ in arms:
        lines.append(spm._format_14col_row(label, results[label], n_dev_w))

    lines.extend([
        "",
        "## 2. 分季实盘 PnL (ROI) 与 113 周配对 Bootstrap 95% CI（相对现役 L5b）",
        "",
        "| 方案 | 四季逐季实盘 PnL (ROI) | 26/27 完整战绩 | ΔDev PnL [95% CI] | ΔDev ROI% [95% CI] |",
        "| --- | --- | --- | --- | --- |",
    ])
    for label, _, _, _ in arms:
        df_c = results[label]
        s_line = spm._season_pnl_line(df_c, "stake_prod")
        m26 = c1exp._metrics_full(df_c.loc[df_c["season"].eq(c1exp.REF_SEASON)], 1, "stake_prod")
        s26 = f"{m26['bets']}单 / {m26['win_dec']:.2f}% / {m26['pnl']:+.2f}u (DD {m26['pnl_dd']:.2f}u, {m26['roi']:+.1f}%)"
        if label == base_label:
            ci_p, ci_r = "—", "—"
        else:
            dp, dp_lo, dp_hi, dr, dr_lo, dr_hi = _paired_week_boot_pnl_roi(base_df, df_c, dev_weeks)
            ci_p = f"{dp:+.2f}u [{dp_lo:+.2f}, {dp_hi:+.2f}]"
            ci_r = f"{dr:+.2f}% [{dr_lo:+.2f}, {dr_hi:+.2f}]"
        lines.append(f"| {label} | {s_line} | {s26} | {ci_p} | {ci_r} |")

    lines.extend([
        "",
        "## 3. 精确新增 / 移除账（相对现役 L5b，含 VIP 仓位）",
        "",
        "| 方案 | Dev 新增(红/黑/走, PnL) | Dev 移除(红/黑/走, PnL) | 26/27 新增(红/黑/走, PnL) | 26/27 移除(红/黑/走, PnL) |",
        "| --- | --- | --- | --- | --- |",
    ])
    for label, _, _, _ in arms[1:]:
        df_c = results[label]
        d_dev = _diff_summary(base_df, df_c, lambda x: x["season"].isin(c1exp.DEV_SEASONS))
        d_26 = _diff_summary(base_df, df_c, lambda x: x["season"].eq(c1exp.REF_SEASON))
        lines.append(
            f"| {label} "
            f"| +{d_dev['n_add']} ({d_dev['add_wlp']}, {d_dev['add_pnl']:+.2f}u) "
            f"| -{d_dev['n_drp']} ({d_dev['drp_wlp']}, {d_dev['drp_pnl']:+.2f}u) "
            f"| +{d_26['n_add']} ({d_26['add_wlp']}, {d_26['add_pnl']:+.2f}u) "
            f"| -{d_26['n_drp']} ({d_26['drp_wlp']}, {d_26['drp_pnl']:+.2f}u) |"
        )

    lines.extend([
        "",
        "## 4. 真正盲测复核：2026-12-04 至 2026-12-12 深圳 ECS 线上牌单逐单核对",
        "",
    ])
    lines.extend(_evaluate_dec4_12(card_tot))
    lines.append("")
    lines.append(f"总运行耗时：{time.perf_counter()-t0:.1f}s。")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"报告已写入：{REPORT_PATH}，总耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
