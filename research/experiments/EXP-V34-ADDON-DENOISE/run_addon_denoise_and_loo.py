"""竞彩二串一（jc_big5_2x1）与外盘胜/双平（ww_win_dd）纯模型精简去噪 + 逐层叠插件与 LOO 体检。

严格遵循“先纯模型本体 PK、再逐层叠业务插件与单项 LOO”两阶段规范：
1. 第一层（纯模型本体，剥离业务门槛）：
   - 36 窗严格因果月窗（ready_ns < 月初），复用现有离线早盘底表缓存与 Prior_V2；
   - 对比现役 59 列 vs 去 TM 伤停(56列) vs 去 6h/24h 变盘(55列) vs 高纯度去噪(48列：去 move4+tm3+恒空跨庄4列)；
   - 对比纯线性(lin_avg 0.6/1.2/2.0) vs 三模型融合(lin_1.2 + LGB + CatBoost)；
   - 输出 Dev/逐季/26-27 7档 LogLoss、1X2 LogLoss、7档 Brier 及固定同注数 Top-K 裸选成绩。
2. 第二层（逐层叠业务插件 + 单项 LOO 留一验证）：
   - 二串一按 1,000 元一手实赔收益与推单日回撤为主尺，从裸池逐条叠加 Rule B 条件并做每条规则的 LOO；
   - ww_win_dd 拆胜单与双平分别逐层叠加条件并做每条规则的 LOO，且对比旧 V3.3 早盘去重 vs 新 V3.4 早盘去重影响。

全程绝对只读，不修改任何数据库、生产代码或模型包。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JC_DIR = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5"
ABL_DIR = ROOT / "research" / "experiments" / "EXP-ADDON-ABLATION-TIME-TM"
for _p in (str(ROOT), str(ROOT / "code"), str(ROOT / "scripts"), str(JC_DIR), str(ABL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_ablation as abl
import run_jc_v33_big5 as base
import run_jc_v33_ww_explore as exp
from core.common import open_readonly_db
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve
from model.pipelines import predict_addons as pa

BASE_CACHE = JC_DIR / "big5_jc_base_cache.parquet"
ODDS_CACHE = JC_DIR / "ww_explore_odds_cache.parquet"
JC_PARQUET_PATH = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "jc.parquet"

OUT_OOF = EXP_DIR / "denoise_oof.parquet"
OUT_JSON = EXP_DIR / "summary.json"
OUT_REPORT = EXP_DIR / "report.md"

MAX_WORKERS = 6
L2_GRID = (0.60, 1.20, 2.00)
DEV_SEASONS = ("23/24", "24/25", "25/26")
REF_SEASON = "26/27"
SCOPES = ("Dev", *DEV_SEASONS, REF_SEASON)

DROP_MOVE = {"line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h"}
DROP_TM = {"tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir"}
DROP_DEAD_XBM = {"open_bm_spread", "open_line_shift_abs", "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff"}
DROP_SHORT_FORM = {"r3_unit_mean", "r5_unit_mean", "trend_unit", "xg_edge_r5", "ev11_r5_edge"}

FEAT_SPECS: dict[str, set[str]] = {
    "F0_full59": set(),
    "F1_no_dead_xbm4": DROP_DEAD_XBM,
    "F2_no_tm3": DROP_TM,
    "F3_no_move4": DROP_MOVE,
    "F4_clean48": DROP_MOVE | DROP_TM | DROP_DEAD_XBM,
    "F5_clean43_no_r5": DROP_MOVE | DROP_TM | DROP_DEAD_XBM | DROP_SHORT_FORM,
}

_W: dict[str, Any] = {}


def _set_below_normal() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.SetPriorityClass.restype = wintypes.BOOL
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _load_cached_base() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(BASE_CACHE)
    extra = pd.read_parquet(ODDS_CACHE)
    if not df.match_id.is_unique or not extra.match_id.is_unique:
        raise ValueError("缓存 match_id 不唯一")
    extra = extra.set_index("match_id").reindex(df.match_id)
    for col in ("pin_1900_h", "pin_1900_d", "pin_1900_a", "crn_1900_h", "crn_1900_d", "crn_1900_a", "gl_opp_hk_odds"):
        df[col] = extra[col].to_numpy()
    ww_cols = base.BASE_EARLY_COLS + base.GL_EXTRA_COLS + base.AB_WW_COLS + base.ST_COLS
    if len(ww_cols) != 59 or any(c not in df for c in ww_cols):
        raise ValueError("59 列现役特征与缓存不匹配")
    return df, ww_cols


def _init_worker(payload: dict[str, Any]) -> None:
    _set_below_normal()
    _W.clear()
    _W.update(payload)
    abl.init_worker(payload)


def _solve_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    d = _W
    start_ns = int(d["win_start"][wid])
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}, time.perf_counter() - t0
    if int(d["ready_ns"][tr_idx].max()) >= start_ns or int(d["ko_ns"][va_idx].min()) < start_ns:
        raise AssertionError(f"{wid} 时间泄漏")

    logp_tr, logp_va = d["logp_v2"][tr_idx], d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    sw = compute_time_weights(
        d["rel_round"][tr_idx],
        ref_round=float(d["rel_round"][tr_idx].max()) + 1.0,
        decay=base.DECAY,
    )
    X_all = d["X_all"]
    preds: dict[str, np.ndarray] = {}

    for fname, cols in d["spec_indices"].items():
        X_tr_raw, X_va_raw = X_all[tr_idx][:, cols], X_all[va_idx][:, cols]
        X_tr_std, X_va_std = base.standardize_train_valid(X_tr_raw, X_va_raw)
        lins = abl.fit_linear_l2_path(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, L2_GRID)
        preds[f"{fname}__lin_avg"] = (lins[0.60] + lins[1.20] + lins[2.00]) / 3.0
        preds[f"{fname}__lin_120"] = lins[1.20]
        # 对核心特征组同时跑 ww 三模型融合（lin_1.2 + LGB + CatBoost），检验树模型增减益
        if fname in ("F0_full59", "F1_no_dead_xbm4", "F2_no_tm3", "F3_no_move4", "F4_clean48"):
            p_lgb = abl.fit_lgb_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
            p_cat = abl.fit_cat_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
            preds[f"{fname}__ens"] = base.blend_log_probs([lins[1.20], p_lgb, p_cat])

    return wid, va_idx, preds, time.perf_counter() - t0


def _leg_hit(opt: str, gl: int | None, gd: int) -> bool:
    gl_i = int(gl or 0)
    if opt == "had_h":
        return gd > 0
    if opt == "had_a":
        return gd < 0
    if opt == "hhad_h":
        return (gd + gl_i) > 0
    if opt == "hhad_a":
        return (gd + gl_i) < 0
    if opt == "double_draw":
        return gd == 0 or (gd + gl_i) == 0
    raise ValueError(f"未知竞彩选项: {opt}")


def _longest_true(values: np.ndarray) -> int:
    flags = np.asarray(values, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _longest_loss(hits: np.ndarray) -> int:
    return _longest_true(~np.asarray(hits, dtype=bool))


def _longest_loss_days(daily_pnl: np.ndarray) -> int:
    return _longest_true(np.asarray(daily_pnl, dtype=float) < 0.0)


def _calc_jc_metrics(df_led: pd.DataFrame, scope: str, weeks: int) -> dict[str, Any]:
    sub = df_led[df_led["season"].isin(DEV_SEASONS)] if scope == "Dev" else df_led[df_led["season"].eq(scope)]
    n = len(sub)
    if n == 0:
        return dict(bets=0, bpw=0.0, hit_rate=0.0, avg_odds=0.0, pnl_u=0.0, pnl_1000=0.0, roi=0.0, dd_u=0.0, dd_1000=0.0, lsb=0, lsd=0)
    sub = sub.sort_values(["sales_date", "pair_id"], kind="stable")
    hits = sub["ticket_hit"].to_numpy(dtype=bool)
    pnls = sub["pnl_u"].to_numpy(dtype=float)
    daily = sub.groupby("sales_date", sort=True)["pnl_u"].sum().to_numpy(dtype=float)
    dd_u = float(drawdown_curve(daily).max(initial=0.0))
    pnl_u = float(pnls.sum())
    return dict(
        bets=int(n),
        bpw=round(n / max(weeks, 1), 2),
        hit_rate=round(float(hits.mean()) * 100.0, 1),
        avg_odds=round(float(sub["combined_odds"].mean()), 3),
        pnl_u=round(pnl_u, 2),
        pnl_1000=round(pnl_u * 1000.0, 0),
        roi=round(pnl_u / n * 100.0, 2),
        dd_u=round(dd_u, 2),
        dd_1000=round(dd_u * 1000.0, 0),
        lsb=int(_longest_loss(hits)),
        lsd=int(_longest_loss_days(daily)),
    )


def _calc_ww_metrics(df_led: pd.DataFrame, scope: str, weeks: int) -> dict[str, Any]:
    sub = df_led[df_led["season"].isin(DEV_SEASONS)] if scope == "Dev" else df_led[df_led["season"].eq(scope)]
    n = len(sub)
    if n == 0:
        return dict(bets=0, bpw=0.0, hit_rate=0.0, avg_odds=0.0, pure_u=0.0, pnl_u=0.0, roi=0.0, dd_u=0.0, lsb=0, lsd=0)
    sub = sub.sort_values(["sales_date", "match_id"], kind="stable")
    hits = sub["hit"].to_numpy(dtype=bool)
    pnls = sub["pnl_u"].to_numpy(dtype=float)
    pure = np.where(hits, 1.0, -1.0)
    daily = sub.groupby("sales_date", sort=True)["pnl_u"].sum().to_numpy(dtype=float)
    dd_u = float(drawdown_curve(daily).max(initial=0.0))
    pnl_u = float(pnls.sum())
    return dict(
        bets=int(n),
        bpw=round(n / max(weeks, 1), 2),
        hit_rate=round(float(hits.mean()) * 100.0, 1),
        avg_odds=round(float(sub["display_odds"].mean()), 3),
        pure_u=round(float(pure.sum()), 1),
        pnl_u=round(pnl_u, 2),
        roi=round(pnl_u / n * 100.0, 2),
        dd_u=round(dd_u, 2),
        lsb=int(_longest_loss(hits)),
        lsd=int(_longest_loss_days(daily)),
    )


def build_jc_ledger_custom(
    df: pd.DataFrame,
    p7_arr: np.ndarray,
    jc_source: pd.DataFrame,
    fixtures_meta: dict[int, dict],
    *,
    min_round: int = 5,
    leg_min_odds: float = 1.25,
    ticket_min_odds: float = 2.00,
    ticket_max_odds: float = 2.70,
    p_min: float = 0.35,
    ev_min: float = -0.08,
    cap: int = 1,
    topk_dev: int | None = None,
) -> pd.DataFrame:
    """参数化复现线上 build_jc_parlays_rule_b，支持逐层叠插件、单项 LOO 与纯模型 Top-K 裸选。"""
    work = df[["match_id", "team_played_min", "league", "kickoff_utc"]].copy()
    work["p7"] = list(p7_arr)
    merged = jc_source.merge(work, left_on="main_fixture_id", right_on="match_id", how="inner", suffixes=("_jc", ""))
    merged = merged.loc[merged["season"].isin((*DEV_SEASONS, REF_SEASON))].copy()
    if min_round > 1:
        merged = abl.apply_round_guard(merged, min_round).reset_index(drop=True)

    rows_out: list[dict] = []
    for sdate, grp in merged.groupby("decision_date", sort=True):
        season = str(grp["season"].iloc[0])
        meta_by_id: dict[str, dict] = {}
        cands: list[dict] = []
        for r in grp.itertuples(index=False):
            p7 = r.p7
            if p7 is None or not np.isfinite(p7).all():
                continue
            mid_str = str(int(r.main_fixture_id))
            cands.append({
                "match_id": mid_str,
                "match_num_str": str(getattr(r, "match_num_str", "") or ""),
                "league": str(getattr(r, "league", "") or ""),
                "round_no": max(int(r.team_played_min) + 1, 5) if min_round <= 1 else int(r.team_played_min) + 1,
                "kickoff_utc": str(getattr(r, "kickoff_utc", "") or ""),
                "kickoff_bjt": "",
                "home_team": "",
                "away_team": "",
                "p7": list(p7),
                "had_h": None if pd.isna(r.cutoff_had_h) else float(r.cutoff_had_h),
                "had_d": None if pd.isna(r.cutoff_had_d) else float(r.cutoff_had_d),
                "had_a": None if pd.isna(r.cutoff_had_a) else float(r.cutoff_had_a),
                "hhad_goal_line": None if pd.isna(r.goal_line) else float(r.goal_line),
                "hhad_h": None if pd.isna(r.cutoff_hhad_h) else float(r.cutoff_hhad_h),
                "hhad_d": None if pd.isna(r.cutoff_hhad_d) else float(r.cutoff_hhad_d),
                "hhad_a": None if pd.isna(r.cutoff_hhad_a) else float(r.cutoff_hhad_a),
            })
            meta_by_id[mid_str] = {"gd": int(r.home_goals) - int(r.away_goals)}

        parlays = pa.build_jc_parlays_rule_b(
            cands,
            leg_min_odds=leg_min_odds,
            ticket_min_odds=ticket_min_odds,
            ticket_max_odds=ticket_max_odds,
            p_min=p_min,
            ev_min=ev_min,
            cap=cap,
        )
        for pr in parlays:
            l1, l2 = pr["legs"][0], pr["legs"][1]
            h1 = _leg_hit(l1["option"], l1.get("goal_line"), meta_by_id[l1["match_id"]]["gd"])
            h2 = _leg_hit(l2["option"], l2.get("goal_line"), meta_by_id[l2["match_id"]]["gd"])
            hit = h1 and h2
            tot_o = float(pr["combined_odds"])
            rows_out.append({
                "season": season,
                "sales_date": str(sdate),
                "pair_id": pr["pair_id"],
                "combined_odds": tot_o,
                "p_hit": float(pr["p_hit"]),
                "ev": float(pr["ev"]),
                "ticket_hit": int(hit),
                "pnl_u": round(tot_o - 1.0, 4) if hit else -1.0,
            })

    out = pd.DataFrame(rows_out)
    if topk_dev is not None and len(out):
        dev_part = out[out["season"].isin(DEV_SEASONS)].sort_values(["p_hit", "ev", "pair_id"], ascending=[False, False, True]).head(topk_dev)
        ref_part = out[out["season"].eq(REF_SEASON)].sort_values(["p_hit", "ev", "pair_id"], ascending=[False, False, True]).head(max(1, round(topk_dev * 9 / 91)))
        out = pd.concat([dev_part, ref_part], ignore_index=True)
    return out


def build_ww_ledger_custom(
    df: pd.DataFrame,
    p7_arr: np.ndarray,
    lh_mkt: np.ndarray,
    la_mkt: np.ndarray,
    early_dedup_ids: set[str],
    *,
    min_round: int = 5,
    ah_win_min: float = 1.0,
    p_win_min: float = 0.66,
    ev_win_min: float = -0.04,
    odds_win_min: float = 1.40,
    odds_win_max: float = 1.95,
    dedup_win: bool = True,
    ah_dd_max: float = 1.25,
    p_dd_min: float = 0.58,
    ev_dd_min: float = 0.00,
    odds_dd_min: float = 1.45,
    odds_dd_max: float = 2.20,
    dd_max_haircut: float = -0.06,
    only_kind: str | None = None,
    topk_dev: int | None = None,
) -> pd.DataFrame:
    """参数化复现线上 select_ww_win_dd_v2，支持胜单/双平逐层叠插件与单项 LOO。"""
    bjt = pd.to_datetime(df["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_dates = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    rows_out: list[dict] = []

    for i, r in enumerate(df.itertuples(index=False)):
        season = str(r.season_short)
        if season not in (*DEV_SEASONS, REF_SEASON):
            continue
        round_no = int(r.team_played_min) + 1
        if round_no < min_round:
            continue
        p7 = p7_arr[i]
        if p7 is None or not np.isfinite(p7).all():
            continue
        oh, od, oa = float(r.b365_1900_h), float(r.b365_1900_d), float(r.b365_1900_a)
        ah_line = float(r.line)
        if not (np.isfinite(oh) and np.isfinite(od) and np.isfinite(oa) and np.isfinite(ah_line)):
            continue
        if min(oh, od, oa) <= 1.0:
            continue

        mid = str(int(r.match_id))
        gd = int(r.gd)
        ah_abs = abs(ah_line)
        ph, pa_ = float(p7[4:].sum()), float(p7[:3].sum())
        best: dict | None = None

        if only_kind in (None, "胜负"):
            if ah_abs >= ah_win_min - 1e-6 and (not dedup_win or mid not in early_dedup_ids):
                for scode, prob, odds in (("win_home", ph, oh), ("win_away", pa_, oa)):
                    ev = prob * odds - 1.0
                    if odds_win_min <= odds <= odds_win_max and prob >= p_win_min and ev >= ev_win_min:
                        cand = dict(kind="胜负", option=scode, prob=prob, display_odds=odds, ev_trigger=ev)
                        if best is None or cand["ev_trigger"] > best["ev_trigger"]:
                            best = cand

        if only_kind in (None, "双平"):
            if ah_abs <= ah_dd_max + 1e-6 and np.isfinite(lh_mkt[i]) and np.isfinite(la_mkt[i]):
                p7_mkt = pa.lambdas_to_7probs(np.array([float(lh_mkt[i])]), np.array([float(la_mkt[i])]), rho=0.0)[0]
                r_b36 = 1.0 / (1.0 / oh + 1.0 / od + 1.0 / oa)
                r_eh_cons = float(np.clip(r_b36 - 0.025, 0.89, 0.945))
                r_eh_b365 = float(np.clip(r_b36 - 0.045, 0.89, 0.925))
                is_ah0 = ah_abs < 1e-6
                dirs = []
                if ah_line < -1e-6 or is_ah0:
                    dirs.append(("dd_home", float(p7[3] + p7[4]), float(np.clip(p7_mkt[4], 0.05, 0.45))))
                if ah_line > 1e-6 or is_ah0:
                    dirs.append(("dd_away", float(p7[3] + p7[2]), float(np.clip(p7_mkt[2], 0.05, 0.45))))
                for scode, p_dd, p_mw in dirs:
                    o_eh_cons = r_eh_cons / p_mw
                    o_dd_est = 1.0 / (1.0 / od + 1.0 / o_eh_cons)
                    ev_est = p_dd * o_dd_est - 1.0
                    if not (odds_dd_min <= o_dd_est <= odds_dd_max and p_dd >= p_dd_min and ev_est >= ev_dd_min):
                        continue
                    o_eh_disp = r_eh_b365 / p_mw
                    o_dd_disp = 1.0 / (1.0 / od + 1.0 / o_eh_disp)
                    if dd_max_haircut > -100.0 and (o_dd_disp < odds_dd_min or (o_dd_disp - o_dd_est) < dd_max_haircut):
                        continue
                    cand = dict(kind="双平", option=scode, prob=p_dd, display_odds=round(o_dd_disp, 3), ev_trigger=ev_est)
                    if best is None or cand["ev_trigger"] > best["ev_trigger"]:
                        best = cand

        if best is not None:
            opt = best["option"]
            won = (
                (opt == "win_home" and gd > 0)
                or (opt == "win_away" and gd < 0)
                or (opt == "dd_home" and gd in (0, 1))
                or (opt == "dd_away" and gd in (0, -1))
            )
            disp_o = float(best["display_odds"])
            rows_out.append({
                "season": season,
                "sales_date": str(sales_dates[i]),
                "match_id": int(r.match_id),
                "kind": best["kind"],
                "option": opt,
                "prob": float(best["prob"]),
                "display_odds": disp_o,
                "ev_trigger": float(best["ev_trigger"]),
                "hit": int(won),
                "pnl_u": round(disp_o - 1.0, 4) if won else -1.0,
            })

    out = pd.DataFrame(rows_out)
    if topk_dev is not None and len(out):
        dev_part = out[out["season"].isin(DEV_SEASONS)].sort_values(["ev_trigger", "prob", "match_id"], ascending=[False, False, True]).head(topk_dev)
        ref_part = out[out["season"].eq(REF_SEASON)].sort_values(["ev_trigger", "prob", "match_id"], ascending=[False, False, True]).head(max(1, round(topk_dev * 0.10)))
        out = pd.concat([dev_part, ref_part], ignore_index=True)
    return out


def load_early_main_ids(version: str) -> set[str]:
    """从 V3.3 或 V3.4 早盘 36 窗 OOF 提取官方早盘主推 match_id，零脆弱依赖。"""
    import eval_benchmark as eb
    from core.picks_common import split_daily_tiers
    from model.core.pools import POOL_ALIASES, filter_pool

    if version == "v34":
        oof_dir = ROOT / "research" / "experiments" / "EXP-T3-V34-FUSION" / "raw_oof"
        arm_name = "V34_early_F1_tree75_6view"
        reg_thr = 1.85
        drop_derived_corner = True
    else:
        oof_dir = eb.EARLY_OOF_DIR
        arm_name = eb.EARLY_NAME
        reg_thr = 1.80
        drop_derived_corner = False

    replayed = eb.replay_oof(oof_dir, arm_name, eb.EARLY_DS, "early")
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    df = replayed.copy()
    df["score"] = df["score_zpen_030"]
    df = df[pd.to_numeric(df["team_played_min"], errors="coerce") + 1 >= 5].copy()
    resolved_pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    if "pool_tag" in df.columns:
        df["pool_tag"] = df["pool_tag"].astype(str).where(df["pool_tag"].astype(str) != "Real_Executable", "Real_Asian")
    df = filter_pool(df, resolved_pool)
    hk_col = "hk_odds" if "hk_odds" in df.columns else "hk"
    df = df[pd.to_numeric(df[hk_col], errors="coerce") >= 0.76].copy()
    if "market" in df.columns:
        df = df[~df["market"].isin(watch_markets)].copy()
    if drop_derived_corner:
        is_dc = (df["mcat"].astype(str) == "corner") & (df["price_origin"].astype(str) == "model_derived")
        df = df[~is_dc].copy()
    act, _, _ = split_daily_tiers(
        df,
        score_col="score",
        thresholds={"reference": 1.6, "regular": reg_thr, "high_confidence": 2.0, "super_signal": 2.2},
        watchlist_top_n=0,
        match_cap=1,
    )
    return {str(int(x)) for x in act["match_id"].unique()}


def main() -> int:
    t0 = time.perf_counter()
    print("[0/5] 加载离线早盘缓存与 Prior_V2（严格只读）...", flush=True)
    df, ww_cols = _load_cached_base()
    exp_cols = exp.load_gl_opp_hk_odds()
    df["gl_opp_hk_odds"] = df["match_id"].map(exp_cols.set_index("match_id")["gl_opp_hk_odds"])
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(df)
    p7_ahgl_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(df)
    prior_v2 = base.blend_log_probs([p7_ahgl_dc, p7_cons])
    logp_v2 = np.log(np.clip(prior_v2, 1e-12, 1.0))

    # 检查 59 列在底表里的缺失率与零值率，明确识别真死列/低质量列
    col_diag = []
    for c in ww_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        nan_r = float(s.isna().mean())
        fin = s.dropna()
        zero_r = float((fin.abs() < 1e-9).mean()) if len(fin) else 1.0
        col_diag.append({"col": c, "nan_pct": round(nan_r * 100, 1), "zero_pct": round(zero_r * 100, 1), "std": round(float(fin.std()), 4) if len(fin) else 0.0})

    # 1. 运行或复用 36 窗严格因果 OOF
    eval_mask = df["season_short"].isin((*DEV_SEASONS, REF_SEASON))
    wids = sorted(df.loc[eval_mask, "window"].unique().tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in wids}
    win_indices = {w: df.index[df["window"].eq(w)].to_numpy() for w in wids}
    spec_indices = {
        fname: np.array([ww_cols.index(c) for c in ww_cols if c not in drop_set], dtype=int)
        for fname, drop_set in FEAT_SPECS.items()
    }
    model_names: list[str] = []
    for fname in FEAT_SPECS:
        model_names.extend([f"{fname}__lin_avg", f"{fname}__lin_120"])
        if fname in ("F0_full59", "F1_no_dead_xbm4", "F2_no_tm3", "F3_no_move4", "F4_clean48"):
            model_names.append(f"{fname}__ens")

    if OUT_OOF.exists():
        print(f"[1/5] 复用已落盘 36 窗 OOF：{OUT_OOF}", flush=True)
        oof_df = pd.read_parquet(OUT_OOF)
        preds_all = {m: np.stack(oof_df[m].to_numpy()) for m in model_names}
    else:
        print(f"[1/5] 启动 {MAX_WORKERS} 进程跑 {len(wids)} 窗严格因果纯模型对比（共 {len(model_names)} 个纯模型）...", flush=True)
        X_all = df[ww_cols].to_numpy(dtype=np.float32)
        payload = {
            "win_start": win_start,
            "win_indices": win_indices,
            "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
            "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
            "rel_round": df["rel_round"].to_numpy(dtype=float),
            "y": df["label7"].to_numpy(dtype=int),
            "logp_v2": logp_v2,
            "X_all": X_all,
            "spec_indices": spec_indices,
        }
        wids = sorted(wids, key=lambda w: int((payload["ready_ns"] < win_start[w]).sum()), reverse=True)
        preds_all = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}
        done = 0
        t_win = time.perf_counter()
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_init_worker, initargs=(payload,)) as pool:
            futs = [pool.submit(_solve_window, wid) for wid in wids]
            for fut in as_completed(futs):
                wid, va_idx, out_w, sec = fut.result()
                done += 1
                for m, arr in out_w.items():
                    preds_all[m][va_idx] = arr
                elapsed = time.perf_counter() - t_win
                eta = elapsed * (len(wids) - done) / max(done, 1)
                if done % 6 == 0 or done == len(wids):
                    print(f"  [{done}/{len(wids)}] 完成 {wid} ({sec:.1f}s), 累计 {elapsed:.1f}s, 预计剩余 {eta:.1f}s", flush=True)

        save_dict: dict[str, Any] = {"match_id": df["match_id"].astype(np.int64)}
        for m in model_names:
            save_dict[m] = list(preds_all[m])
        pd.DataFrame(save_dict).to_parquet(OUT_OOF, index=False)
        print(f"[1/5] 36 窗纯模型 OOF 已落盘：{OUT_OOF}（耗时 {time.perf_counter()-t0:.1f}s）", flush=True)

    # 2. 准备竞彩共同样本与早盘去重集合
    print("[2/5] 加载竞彩早盘报价与 V3.3 / V3.4 早盘去重集合...", flush=True)
    jc_raw = pd.read_parquet(JC_PARQUET_PATH)
    jc_m1 = jc_raw.loc[jc_raw["domain"].eq("M1")].copy()
    jc_m1["main_fixture_id_num"] = pd.to_numeric(jc_m1["main_fixture_id"], errors="coerce").astype("Int64")
    big5_ids = set(df.loc[df["season_short"].isin((*DEV_SEASONS, REF_SEASON)), "match_id"].astype(np.int64))
    jc_m1 = jc_m1.loc[jc_m1["main_fixture_id_num"].isin(big5_ids)].copy()
    had_ok = jc_m1[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1)
    hhad_ok = jc_m1[["cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1) & jc_m1["goal_line"].notna()
    jc_source = jc_m1.loc[
        (had_ok | hhad_ok)
        & ~jc_m1["is_cancel"].fillna(False)
        & ~jc_m1["early_excluded"].fillna(False)
        & ~jc_m1["sale_weekday_mismatch"].fillna(False)
        & ~jc_m1["bridge_duplicate"].fillna(False)
    ].drop_duplicates("main_fixture_id").copy()
    jc_source["main_fixture_id"] = jc_source["main_fixture_id_num"].astype(np.int64)

    fixtures_meta: dict[int, dict] = {}
    v33_early_ids = load_early_main_ids("v33")
    v34_early_ids = load_early_main_ids("v34")
    print(f"  早盘去重场次：V3.3={len(v33_early_ids)} 场，V3.4={len(v34_early_ids)} 场", flush=True)

    jc_week_map = jc_source.assign(_w=pd.to_datetime(jc_source["decision_date"]).dt.strftime("%G-%V")).groupby("season")["_w"].nunique().to_dict()
    bjt = pd.to_datetime(df["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    ww_week_map = pd.DataFrame({"season": df["season_short"], "w": (bjt - pd.Timedelta(hours=12)).dt.strftime("%G-%V")}).groupby("season")["w"].nunique().to_dict()
    jc_dev_weeks = sum(int(jc_week_map.get(s, 0)) for s in DEV_SEASONS)
    ww_dev_weeks = sum(int(ww_week_map.get(s, 0)) for s in DEV_SEASONS)
    jc_ref_weeks = int(jc_week_map.get(REF_SEASON, 14))
    ww_ref_weeks = int(ww_week_map.get(REF_SEASON, 14))

    # 3. 第一层：纯模型本体 PK（纯概率精度 + 剥离业务门槛的纯 Top-K 裸选）
    print("[3/5] 第一层：计算全部纯模型概率精度（LogLoss/Brier）与剥离门槛 Top-K 裸选...", flush=True)
    valid_mask = np.isfinite(preds_all["F0_full59__lin_avg"]).all(axis=1) & df["season_short"].isin((*DEV_SEASONS, REF_SEASON))
    eval_df = df.loc[valid_mask].reset_index(drop=True)
    eval_idx = np.flatnonzero(valid_mask.to_numpy())
    gd_eval = eval_df["gd"].to_numpy(dtype=int)

    prob_rows = []
    # 加一行纯市场先验 Prior_V2 作为零特征下限参考
    all_prob_models = {"Prior_V2_only": prior_v2, **preds_all}
    for mname, arr in all_prob_models.items():
        arr_e = arr[eval_idx]
        rec: dict[str, Any] = {"模型": mname}
        for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
            sm = eval_df["season_short"].isin(DEV_SEASONS).to_numpy() if scope == "Dev" else eval_df["season_short"].eq(scope).to_numpy()
            met = base.eval_prob_metrics(arr_e[sm], gd_eval[sm])
            if scope == "Dev":
                rec["Dev_LL7"] = round(met["ll7"], 5)
                rec["Dev_LL3"] = round(met["ll3"], 5)
                rec["Dev_Brier7"] = round(met["brier7"], 5)
            else:
                rec[f"LL7_{scope}"] = round(met["ll7"], 5)
        prob_rows.append(rec)

    # 纯模型 Top-K 裸选（固定同注数：二串一 Top-91、ww 胜 Top-196、ww 双平 Top-62）+ 标准线上门槛对照
    pure_jc_rows = []
    pure_ww_rows = []
    for mname in ("Prior_V2_only", *model_names):
        arr = all_prob_models[mname]
        # 二串一：纯模型 Top-91（放开 p/ev/odds 限制，只保留 R5+ 和 cap=1 按 p_hit 排） vs 完整 Rule B
        jc_bare_tk = build_jc_ledger_custom(
            df, arr, jc_source, fixtures_meta,
            min_round=5, leg_min_odds=1.01, ticket_min_odds=1.01, ticket_max_odds=99.0,
            p_min=0.0, ev_min=-9.0, cap=1, topk_dev=91,
        )
        jc_rb = build_jc_ledger_custom(df, arr, jc_source, fixtures_meta)
        m_tk = _calc_jc_metrics(jc_bare_tk, "Dev", jc_dev_weeks)
        m_rb = _calc_jc_metrics(jc_rb, "Dev", jc_dev_weeks)
        m_rb_ref = _calc_jc_metrics(jc_rb, REF_SEASON, jc_ref_weeks)
        m_rb_23 = _calc_jc_metrics(jc_rb, "23/24", int(jc_week_map.get("23/24", 39)))
        m_rb_24 = _calc_jc_metrics(jc_rb, "24/25", int(jc_week_map.get("24/25", 36)))
        m_rb_25 = _calc_jc_metrics(jc_rb, "25/26", int(jc_week_map.get("25/26", 36)))
        pure_jc_rows.append({
            "模型": mname,
            "裸Top91胜率%": m_tk["hit_rate"],
            "裸Top91实赔(元)": m_tk["pnl_1000"],
            "RuleB注数": m_rb["bets"],
            "RuleB胜率%": m_rb["hit_rate"],
            "RuleB实赔(元)": m_rb["pnl_1000"],
            "RuleB_ROI%": m_rb["roi"],
            "RuleB日DD(元)": m_rb["dd_1000"],
            "连黑/连亏日": f"{m_rb['lsb']}/{m_rb['lsd']}",
            "分季(23/24/25)u": f"{m_rb_23['pnl_u']:+.1f}/{m_rb_24['pnl_u']:+.1f}/{m_rb_25['pnl_u']:+.1f}",
            "26/27注数/u": f"{m_rb_ref['bets']}/{m_rb_ref['pnl_u']:+.2f}",
        })

        # ww：纯模型 Top-196 胜 + Top-62 双平（剥离 p/ev/odds/haircut/去重） vs 标准改良 2（V3.4 早盘去重）
        ww_bare_w = build_ww_ledger_custom(
            df, arr, lh_mkt, la_mkt, set(),
            min_round=5, ah_win_min=0.0, p_win_min=0.0, ev_win_min=-9.0, odds_win_min=1.01, odds_win_max=99.0,
            dedup_win=False, only_kind="胜负", topk_dev=196,
        )
        ww_bare_d = build_ww_ledger_custom(
            df, arr, lh_mkt, la_mkt, set(),
            min_round=5, ah_dd_max=9.0, p_dd_min=0.0, ev_dd_min=-9.0, odds_dd_min=1.01, odds_dd_max=99.0,
            dd_max_haircut=-999.0, only_kind="双平", topk_dev=62,
        )
        ww_std = build_ww_ledger_custom(df, arr, lh_mkt, la_mkt, v33_early_ids)
        mw_tk = _calc_ww_metrics(ww_bare_w, "Dev", ww_dev_weeks)
        md_tk = _calc_ww_metrics(ww_bare_d, "Dev", ww_dev_weeks)
        ms = _calc_ww_metrics(ww_std, "Dev", ww_dev_weeks)
        ms_ref = _calc_ww_metrics(ww_std, REF_SEASON, ww_ref_weeks)
        ms_23 = _calc_ww_metrics(ww_std, "23/24", int(ww_week_map.get("23/24", 39)))
        ms_24 = _calc_ww_metrics(ww_std, "24/25", int(ww_week_map.get("24/25", 37)))
        ms_25 = _calc_ww_metrics(ww_std, "25/26", int(ww_week_map.get("25/26", 37)))
        pure_ww_rows.append({
            "模型": mname,
            "裸胜Top196胜率/PnL": f"{mw_tk['hit_rate']}%/{mw_tk['pnl_u']:+.1f}u",
            "裸双平Top62胜率/PnL": f"{md_tk['hit_rate']}%/{md_tk['pnl_u']:+.1f}u",
            "现役规注数": ms["bets"],
            "现役规胜率%": ms["hit_rate"],
            "现役规PnL(u)": ms["pnl_u"],
            "现役规ROI%": ms["roi"],
            "现役规日DD": ms["dd_u"],
            "连黑/连亏日": f"{ms['lsb']}/{ms['lsd']}",
            "分季(23/24/25)u": f"{ms_23['pnl_u']:+.1f}/{ms_24['pnl_u']:+.1f}/{ms_25['pnl_u']:+.1f}",
            "26/27注数/u": f"{ms_ref['bets']}/{ms_ref['pnl_u']:+.2f}",
        })

    # 4. 第二层：逐层叠插件 + 单项 LOO（在现役底座和去噪候选上同步执行）
    print("[4/5] 第二层：执行二串一 Rule B 与 ww_win_dd 逐层叠插件及单项 LOO...", flush=True)

    jc_plugin_steps = [
        ("L0_裸池(R5+cap1)", dict(min_round=5, leg_min_odds=1.01, ticket_min_odds=1.01, ticket_max_odds=99.0, p_min=0.0, ev_min=-9.0, cap=1)),
        ("L1_+单腿>=1.25", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=1.01, ticket_max_odds=99.0, p_min=0.0, ev_min=-9.0, cap=1)),
        ("L2_+总赔[2.00,2.70]", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.0, ev_min=-9.0, cap=1)),
        ("L3_+p_hit>=0.35", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-9.0, cap=1)),
        ("L4_完整RuleB(+EV>=-0.08)", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-0.08, cap=1)),
        ("LOO - 去单腿>=1.25", dict(min_round=5, leg_min_odds=1.01, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-0.08, cap=1)),
        ("LOO - 去总赔下限2.00", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=1.01, ticket_max_odds=2.70, p_min=0.35, ev_min=-0.08, cap=1)),
        ("LOO - 去总赔上限2.70", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=99.0, p_min=0.35, ev_min=-0.08, cap=1)),
        ("LOO - 去p_hit>=0.35", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.0, ev_min=-0.08, cap=1)),
        ("LOO - 去EV>=-0.08", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-9.0, cap=1)),
        ("LOO - 放开cap=2", dict(min_round=5, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-0.08, cap=2)),
        ("LOO - 去前4轮停推(R1+)", dict(min_round=1, leg_min_odds=1.25, ticket_min_odds=2.00, ticket_max_odds=2.70, p_min=0.35, ev_min=-0.08, cap=1)),
    ]
    jc_layer_tables: dict[str, list[dict]] = {}
    for mkey in ("F0_full59__lin_avg", "F2_no_tm3__lin_avg", "F4_clean48__lin_avg"):
        rows = []
        for sname, kw in jc_plugin_steps:
            led = build_jc_ledger_custom(df, preds_all[mkey], jc_source, fixtures_meta, **kw)
            m_dev = _calc_jc_metrics(led, "Dev", jc_dev_weeks)
            m_ref = _calc_jc_metrics(led, REF_SEASON, jc_ref_weeks)
            rows.append({"步骤/LOO": sname, **m_dev, "ref_bets": m_ref["bets"], "ref_pnl_1000": m_ref["pnl_1000"]})
        jc_layer_tables[mkey] = rows

    # ww_win_dd 逐层叠插件与 LOO（胜池、双平池、合并池）
    ww_win_steps = [
        ("W0_裸池(R5+|AH|>=1)", dict(min_round=5, ah_win_min=1.0, p_win_min=0.0, ev_win_min=-9.0, odds_win_min=1.01, odds_win_max=99.0, dedup_win=False, only_kind="胜负")),
        ("W1_+赔率[1.40,1.95]", dict(min_round=5, ah_win_min=1.0, p_win_min=0.0, ev_win_min=-9.0, odds_win_min=1.40, odds_win_max=1.95, dedup_win=False, only_kind="胜负")),
        ("W2_+p>=0.66", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-9.0, odds_win_min=1.40, odds_win_max=1.95, dedup_win=False, only_kind="胜负")),
        ("W3_+EV>=-0.04", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=False, only_kind="胜负")),
        ("W4_完整(+去重V3.3早盘)", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负")),
        ("W4b_切V3.4早盘去重", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负", _use_v34=True)),
        ("LOO - 去|AH|>=1.0", dict(min_round=5, ah_win_min=0.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负")),
        ("LOO - 去p>=0.66", dict(min_round=5, ah_win_min=1.0, p_win_min=0.0, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负")),
        ("LOO - 去EV>=-0.04", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-9.0, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负")),
        ("LOO - 去早盘去重", dict(min_round=5, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=False, only_kind="胜负")),
        ("LOO - 去R5+(R1+)", dict(min_round=1, ah_win_min=1.0, p_win_min=0.66, ev_win_min=-0.04, odds_win_min=1.40, odds_win_max=1.95, dedup_win=True, only_kind="胜负")),
    ]
    ww_dd_steps = [
        ("D0_裸池(R5+|AH|<=1.25)", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.0, ev_dd_min=-9.0, odds_dd_min=1.01, odds_dd_max=99.0, dd_max_haircut=-999.0, only_kind="双平")),
        ("D1_+赔率[1.45,2.20]", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.0, ev_dd_min=-9.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-999.0, only_kind="双平")),
        ("D2_+p>=0.58", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=-9.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-999.0, only_kind="双平")),
        ("D3_+EV_est>=0.00", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-999.0, only_kind="双平")),
        ("D4_完整(+折价>=-0.06)", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-0.06, only_kind="双平")),
        ("LOO - 去|AH|<=1.25", dict(min_round=5, ah_dd_max=9.0, p_dd_min=0.58, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-0.06, only_kind="双平")),
        ("LOO - 去p>=0.58", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.0, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-0.06, only_kind="双平")),
        ("LOO - 去EV_est>=0.00", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=-9.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-0.06, only_kind="双平")),
        ("LOO - 去折价护栏(-0.06)", dict(min_round=5, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-999.0, only_kind="双平")),
        ("LOO - 去R5+(R1+)", dict(min_round=1, ah_dd_max=1.25, p_dd_min=0.58, ev_dd_min=0.0, odds_dd_min=1.45, odds_dd_max=2.20, dd_max_haircut=-0.06, only_kind="双平")),
    ]

    ww_layer_tables: dict[str, list[dict]] = {}
    for mkey in ("F0_full59__ens", "F0_full59__lin_avg", "F4_clean48__lin_avg"):
        rows_w, rows_d = [], []
        for sname, kw in ww_win_steps:
            kw2 = dict(kw)
            use_v34 = kw2.pop("_use_v34", False)
            dedup_set = v34_early_ids if use_v34 else v33_early_ids
            led = build_ww_ledger_custom(df, preds_all[mkey], lh_mkt, la_mkt, dedup_set, **kw2)
            m_dev = _calc_ww_metrics(led, "Dev", ww_dev_weeks)
            m_ref = _calc_ww_metrics(led, REF_SEASON, ww_ref_weeks)
            rows_w.append({"步骤/LOO": sname, **m_dev, "ref_bets": m_ref["bets"], "ref_pnl_u": m_ref["pnl_u"]})
        for sname, kw in ww_dd_steps:
            led = build_ww_ledger_custom(df, preds_all[mkey], lh_mkt, la_mkt, v33_early_ids, **kw)
            m_dev = _calc_ww_metrics(led, "Dev", ww_dev_weeks)
            m_ref = _calc_ww_metrics(led, REF_SEASON, ww_ref_weeks)
            rows_d.append({"步骤/LOO": sname, **m_dev, "ref_bets": m_ref["bets"], "ref_pnl_u": m_ref["pnl_u"]})
        ww_layer_tables[f"{mkey}__win"] = rows_w
        ww_layer_tables[f"{mkey}__dd"] = rows_d

    # 5. 保存 JSON 与 Markdown 报告
    print("[5/5] 写入报告与摘要 JSON...", flush=True)
    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "dead_or_sparse_cols": [c for c in col_diag if c["nan_pct"] > 50 or c["zero_pct"] > 80],
        "prob_table": prob_rows,
        "pure_jc_table": pure_jc_rows,
        "pure_ww_table": pure_ww_rows,
        "jc_layer_tables": jc_layer_tables,
        "ww_layer_tables": ww_layer_tables,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md: list[str] = [
        "# EXP-V34-ADDON-DENOISE：二串一与 ww_win_dd 纯模型去噪 + 逐层叠插件与 LOO 体检",
        "",
        "严格遵循「先看纯模型本体（概率精度 + 同注数 Top-K 裸选），再逐层叠业务插件与单项 LOO」流程，全部 36 窗严格因果月窗，零泄漏。",
        "",
        "## 一、59 列特征稀疏/恒零列盘点（自动检出）",
        "",
        pd.DataFrame(summary["dead_or_sparse_cols"]).to_markdown(index=False) if summary["dead_or_sparse_cols"] else "无 >50% NaN 或 >80% 恒零列",
        "",
        "## 二、第一层：纯模型本体 PK（剥离一切业务门槛）",
        "",
        "### 2.1 7 档与 1X2 纯概率精度（Dev 4,026+ 场与逐季）",
        "",
        pd.DataFrame(prob_rows).to_markdown(index=False),
        "",
        "### 2.2 竞彩二串一：纯模型 Top-91 裸选 vs 现役 Rule B（主尺：1,000 元一手实赔）",
        "",
        pd.DataFrame(pure_jc_rows).to_markdown(index=False),
        "",
        "### 2.3 外盘 ww_win_dd：纯模型 Top-K 裸选 vs 现役改良 2",
        "",
        pd.DataFrame(pure_ww_rows).to_markdown(index=False),
        "",
        "## 三、第二层：逐层叠业务插件与单项 LOO 留一验证",
        "",
    ]
    for mkey, rows in jc_layer_tables.items():
        md.extend([f"### 3.1 竞彩二串一（底座：`{mkey}`）", "", pd.DataFrame(rows).to_markdown(index=False), ""])
    for mkey, rows in ww_layer_tables.items():
        md.extend([f"### 3.2 外盘 ww_win_dd（底座：`{mkey}`）", "", pd.DataFrame(rows).to_markdown(index=False), ""])

    OUT_REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"完成！总耗时 {time.perf_counter()-t0:.1f}s，报告：{OUT_REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
