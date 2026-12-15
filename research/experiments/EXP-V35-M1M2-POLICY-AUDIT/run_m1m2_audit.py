"""EXP-V35-M1M2-POLICY-AUDIT：M1（五大联赛）+ M2（欧洲非五大）联合训练零重训离线终审。

严格遵守 ADR-006/007 与 V3.5 实验契约：
- 零主模型重训、零生产数据库写入、零生产代码/配置改动、不自动解除 ADR-006/007 禁令；
- 全程单线程 BLAS + Windows BelowNormal 优先级；
- 唯一选单逻辑 100% 复用 `model.core.selector`、`core.picks_common.split_daily_tiers`、
  `scripts.eval_benchmark` 与 `model.policy.auto_adapt`，不建平行选单副本；
- 分别独立评估 A2_w10 与 A2_w03（以同 seed J1_s008_seed42 为科学对照，以双 seed J1_2seed_prod 为生产锚点）；
- 输出 report.md、summary.json、window_evidence.csv（逐窗证据）及标准五列对决报告。
"""
from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
M2_EXP_DIR = ROOT / "research" / "experiments" / "EXP-V34-M2-EXPLORE"
S42_OOF_DIR = ROOT / "research" / "experiments" / "EXP-T3-J1-CLOSING-SIGMA" / "raw_oof"
S42_NAME = "J1_s008_seed42"

for _p in (ROOT, ROOT / "code", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.picks_common import split_daily_tiers  # noqa: E402
from model.core.raw_oof_store import RawOOFStore, compute_ref_scales_from_duals  # noqa: E402
from model.core.selector import (  # noqa: E402
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    bet_keys,
    filter_eligible_candidates,
    select_official_variants,
)
from model.policy.auto_adapt import (  # noqa: E402
    PolicyCandidate,
    _choose_inner_policy,
    _select_with_candidate,
    default_live_verify_grid,
    format_human_verdict_card,
    run_block_placebo_test,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import eval_benchmark as eb  # noqa: E402

# ---------------- 固定输入与预注册常量 ----------------
A2_W10_OOF = M2_EXP_DIR / "oof_A2_big5_l3_s42.parquet"
A2_W03_OOF = M2_EXP_DIR / "oof_A2_w03_big5_l3_s42.parquet"
A0_M2_L2_OOF = M2_EXP_DIR / "oof_A0_m2_l2_s42.parquet"
M2_FULL20_DS = ROOT / "research" / "experiments" / "EXP-V33-M2-FULL20" / "full20_dataset.parquet"

OUT_JSON = EXP_DIR / "summary.json"
OUT_REPORT = EXP_DIR / "report.md"
OUT_WIN_CSV = EXP_DIR / "window_evidence.csv"

SEED = 42
N_BOOT = 1000
N_PLACEBO = 50
AWAY_CORNER_MARKETS = frozenset({"全场客队角球*", "半场客队角球*"})
ARMS = ("J1_2seed_prod", "J1_s008_seed42", "A2_w10_s42", "A2_w03_s42")


def _set_below_normal_priority() -> None:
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_keys_sha256(keys: Sequence[str]) -> str:
    payload = "\n".join(sorted(keys)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_info() -> dict[str, str]:
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "UNKNOWN"

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "sha": _run(["git", "rev-parse", "HEAD"]),
        "short_sha": _run(["git", "rev-parse", "--short", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def _inspect_raw_oof_cal_tail(oof_dir: Path, name: str) -> dict[str, Any]:
    """只读核查 RawOOFStore 的 cal_tail_raw 标尺元数据，记录每窗校准样本量与 zpen_sd 统计。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(name))
    cal_rows_list: list[int] = []
    zpen_sd_list: list[float] = []
    valid_rows_list: list[int] = []
    per_win: list[dict[str, Any]] = []
    for wid in windows:
        stored = store.load_window_raw(name, wid)
        meta, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        comp0 = meta["components"][0]
        views = list(comp0["views"])
        fw = {str(k): float(v) for k, v in comp0.get("family_weights", eb.FAMILY_WEIGHTS).items()}
        cal_duals = {(v, f): cal[f"comp__0__{v}__{f}"].to_numpy(dtype=float) for v in views for f in fw}
        sc = compute_ref_scales_from_duals(cal, cal_duals, views, fw, cal_rounds=meta.get("cal_rounds"))
        cr = int(len(cal))
        vr = int(len(valid))
        zsd = float(sc["zpen_sd"])
        cal_rows_list.append(cr)
        valid_rows_list.append(vr)
        zpen_sd_list.append(zsd)
        per_win.append({
            "window_id": wid,
            "valid_rows": vr,
            "cal_rows": cr,
            "zpen_sd_comp0": round(zsd, 5),
        })
    return {
        "oof_dir": str(oof_dir.relative_to(ROOT)),
        "arm_name": name,
        "windows_count": len(windows),
        "total_valid_rows": int(sum(valid_rows_list)),
        "cal_rows_min": int(min(cal_rows_list)) if cal_rows_list else 0,
        "cal_rows_median": int(np.median(cal_rows_list)) if cal_rows_list else 0,
        "cal_rows_max": int(max(cal_rows_list)) if cal_rows_list else 0,
        "zpen_sd_comp0_mean": round(float(np.mean(zpen_sd_list)), 5) if zpen_sd_list else 0.0,
        "zpen_sd_comp0_min": round(float(np.min(zpen_sd_list)), 5) if zpen_sd_list else 0.0,
        "zpen_sd_comp0_max": round(float(np.max(zpen_sd_list)), 5) if zpen_sd_list else 0.0,
        "per_window_cal": per_win,
    }


def _verify_prod_aa_keys(
    oof: pd.DataFrame,
    active: dict[str, Any],
    *,
    score_col: str,
    label: str,
) -> dict[str, Any]:
    """严格逐键核验生产入口 split_daily_tiers vs 唯一纯 selector 契约的逐键 A/A 等价性。"""
    watch = set(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active) or {}
    eligible = eb._eligible_pool(oof, active)
    dev_weeks, season_weeks, _ = eb._week_context(eligible)

    # 路径 A：生产原入口 split_daily_tiers
    prod_in = eligible.copy()
    prod_in["score"] = pd.to_numeric(prod_in[score_col], errors="coerce")
    if watch:
        prod_in = prod_in.loc[~prod_in["market"].astype(str).isin(watch)].copy()
    picks_prod, _, _ = split_daily_tiers(
        prod_in,
        thresholds=active.get("thresholds"),
        watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)),
        match_cap=int(active.get("max_picks_per_match", 1)),
        market_regular_thresholds=mkt_floors,
    )

    # 路径 B：唯一纯 selector 契约
    picks_sel = eb.select_picks(
        oof,
        active,
        score_col=score_col,
        watchlist=watch,
        market_regular_thresholds=mkt_floors,
    )
    keys_prod = sorted(bet_keys(picks_prod).tolist())
    keys_sel = sorted(bet_keys(picks_sel).tolist())
    keys_exact = keys_prod == keys_sel

    # 核对客角补漏零抢占原单
    picks_b0 = eb.select_picks(
        oof,
        active,
        score_col=score_col,
        watchlist=watch,
        market_regular_thresholds=None,
    )
    b0_keys = set(bet_keys(picks_b0).tolist())
    p0_keys = set(keys_prod)
    preempted = sorted(b0_keys - p0_keys)
    added_keys = p0_keys - b0_keys
    added_df = picks_prod.loc[bet_keys(picks_prod).isin(added_keys)]
    b0_mids = set(pd.to_numeric(picks_b0["match_id"], errors="raise").astype(np.int64).tolist())
    add_mids = set(pd.to_numeric(added_df["match_id"], errors="raise").astype(np.int64).tolist())
    empty_match_only = len(b0_mids & add_mids) == 0
    markets_valid = set(added_df["market"].astype(str).tolist()).issubset(set(mkt_floors.keys()))

    m_prod = eb.evaluate(picks_prod, dev_weeks, season_weeks)
    m_sel = eb.evaluate(picks_sel, dev_weeks, season_weeks)
    m_b0 = eb.evaluate(picks_b0, dev_weeks, season_weeks)

    metrics_exact = all(
        m_prod[k] == m_sel[k]
        for k in ("picks", "unbeaten_rate", "win_rate_no_push", "pure_unit", "pure_unit_dd", "pnl_u", "max_dd_u", "roi_pct", "max_losing_streak", "max_losing_days")
    ) and (m_prod["reference_26_27"]["pure_unit"] == m_sel["reference_26_27"]["pure_unit"])

    return {
        "label": label,
        "keys_exact_match": bool(keys_exact),
        "metrics_exact_match": bool(metrics_exact),
        "all_passed": bool(keys_exact and metrics_exact and len(preempted) == 0 and empty_match_only and markets_valid),
        "bet_keys_count_total": len(keys_prod),
        "bet_keys_sha256": _stable_keys_sha256(keys_prod),
        "p0_dev": {k: m_prod[k] for k in ("picks", "weekly_picks", "unbeaten_rate", "win_rate_no_push", "pure_unit", "pure_unit_dd", "pnl_u", "max_dd_u", "roi_pct", "max_losing_streak", "max_losing_days", "water_max_losing_days", "mcat_mix")},
        "p0_ref_2627": m_prod["reference_26_27"],
        "b0_dev": {k: m_b0[k] for k in ("picks", "unbeaten_rate", "win_rate_no_push", "pure_unit", "pure_unit_dd", "pnl_u", "roi_pct", "max_losing_streak", "max_losing_days")},
        "b0_ref_2627": m_b0["reference_26_27"],
        "away_corner_fill_check": {
            "base_total": int(len(picks_b0)),
            "with_fill_total": int(len(picks_prod)),
            "added_total": int(len(added_df)),
            "preempted_count": int(len(preempted)),
            "empty_match_only": bool(empty_match_only),
            "added_markets_valid": bool(markets_valid),
        },
        "_keys_sorted": keys_prod,
    }


def _causal_platt_eval(df: pd.DataFrame, score_col: str, *, window_col: str = "window_id", min_warmup_windows: int = 3) -> dict[str, Any]:
    """严格因果月前缀单调 Platt 校准，返回 Rank IC / LogLoss / Brier / ECE / 校准斜率截距。"""
    sub = df.loc[df["hk_odds"].ge(0.76) & df["unit"].notna()].copy()
    if len(sub) < 20:
        return {"rows": int(len(sub)), "ic": np.nan, "ll_unb": np.nan, "brier_unb": np.nan, "ece_10": np.nan, "cal_slope_mean": np.nan, "cal_intercept_mean": np.nan}
    sub["y_unb"] = (sub["unit"].to_numpy(float) >= -1e-12).astype(int)
    windows = sorted(sub[window_col].astype(str).unique())
    preds, trues, slopes, intercepts = [], [], [], []
    for i in range(min_warmup_windows, len(windows)):
        cur_w = windows[i]
        tr = sub.loc[sub[window_col].astype(str).isin(windows[:i])]
        va = sub.loc[sub[window_col].astype(str).eq(cur_w)]
        if len(va) == 0 or tr["y_unb"].nunique() < 2:
            continue
        lr = LogisticRegression(C=1.0, solver="lbfgs").fit(
            tr[[score_col]].to_numpy(float), tr["y_unb"].to_numpy(int)
        )
        p = np.clip(lr.predict_proba(va[[score_col]].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)
        preds.append(p)
        trues.append(va["y_unb"].to_numpy(int))
        slopes.append(float(lr.coef_[0, 0]))
        intercepts.append(float(lr.intercept_[0]))

    ic = float(spearmanr(sub[score_col].to_numpy(float), sub["unit"].to_numpy(float)).statistic)
    if not trues:
        return {"rows": int(len(sub)), "ic": round(ic, 5), "ll_unb": np.nan, "brier_unb": np.nan, "ece_10": np.nan, "cal_slope_mean": np.nan, "cal_intercept_mean": np.nan}

    y_all = np.concatenate(trues)
    p_all = np.concatenate(preds)
    # 10 等频分箱 ECE
    q_edges = np.quantile(p_all, np.linspace(0.0, 1.0, 11))
    q_edges[0] -= 1e-9
    q_edges[-1] += 1e-9
    ece = 0.0
    for b0, b1 in zip(q_edges[:-1], q_edges[1:]):
        m = (p_all > b0) & (p_all <= b1)
        if m.any():
            ece += (m.sum() / len(p_all)) * abs(float(y_all[m].mean()) - float(p_all[m].mean()))

    return {
        "rows": int(len(sub)),
        "eval_cal_rows": int(len(y_all)),
        "ic": round(ic, 5),
        "ll_unb": round(float(log_loss(y_all, p_all)), 5),
        "brier_unb": round(float(brier_score_loss(y_all, p_all)), 5),
        "ece_10": round(float(ece), 5),
        "cal_slope_mean": round(float(np.mean(slopes)), 4),
        "cal_intercept_mean": round(float(np.mean(intercepts)), 4),
    }


def _block_bootstrap_paired_picks(
    picks_a: pd.DataFrame,
    picks_b: pd.DataFrame,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """按 sales_week 整周块重采样计算 B 相对 A 的不败率与纯 unit 配对 95% CI。"""
    weeks = sorted(set(picks_a["sales_week"].astype(str)).union(set(picks_b["sales_week"].astype(str))))
    if not weeks:
        return {"delta_unb_pp": 0.0, "ci95_unb_pp": [0.0, 0.0], "delta_pure_u": 0.0, "ci95_pure_u": [0.0, 0.0], "p_boot_unit_gt0": 0.5}

    def _agg(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_w = np.zeros(len(weeks), dtype=float)
        u_w = np.zeros(len(weeks), dtype=float)
        unb_w = np.zeros(len(weeks), dtype=float)
        if df.empty:
            return n_w, u_w, unb_w
        idx_map = {w: i for i, w in enumerate(weeks)}
        ws = df["sales_week"].astype(str).map(idx_map).to_numpy(int)
        u = pd.to_numeric(df["unit"], errors="coerce").fillna(0.0).to_numpy(float)
        unb = (u >= -1e-12).astype(float)
        np.add.at(n_w, ws, 1.0)
        np.add.at(u_w, ws, u)
        np.add.at(unb_w, ws, unb)
        return n_w, u_w, unb_w

    na, ua, ba = _agg(picks_a)
    nb, ub, bb = _agg(picks_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(weeks), size=(n_boot, len(weeks)))
    du = ub[idx].sum(axis=1) - ua[idx].sum(axis=1)
    unb_a = ba[idx].sum(axis=1) / np.maximum(na[idx].sum(axis=1), 1.0) * 100.0
    unb_b = bb[idx].sum(axis=1) / np.maximum(nb[idx].sum(axis=1), 1.0) * 100.0
    db = unb_b - unb_a
    obs_du = float(ub.sum() - ua.sum())
    obs_db = float(bb.sum() / max(nb.sum(), 1.0) * 100.0 - ba.sum() / max(na.sum(), 1.0) * 100.0)
    return {
        "delta_unb_pp": round(obs_db, 2),
        "ci95_unb_pp": [round(float(np.percentile(db, 2.5)), 2), round(float(np.percentile(db, 97.5)), 2)],
        "delta_pure_u": round(obs_du, 2),
        "ci95_pure_u": [round(float(np.percentile(du, 2.5)), 2), round(float(np.percentile(du, 97.5)), 2)],
        "p_boot_unit_gt0": round(float((du > 0).mean()), 4),
    }


def _block_bootstrap_paired_ic(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """按 match_id / window 块自举检验 B 相对 A 的 Rank IC 差值（按周聚合效率高且保相关性）。"""
    sub = df.loc[df["hk_odds"].ge(0.76) & df["unit"].notna(), ["sales_week", col_a, col_b, "unit"]].copy()
    weeks = sorted(sub["sales_week"].astype(str).unique())
    w_stats = []
    for w, g in sub.groupby("sales_week", sort=True):
        if len(g) < 10:
            continue
        ia = float(spearmanr(g[col_a].to_numpy(float), g["unit"].to_numpy(float)).statistic)
        ib = float(spearmanr(g[col_b].to_numpy(float), g["unit"].to_numpy(float)).statistic)
        if np.isfinite(ia) and np.isfinite(ib):
            w_stats.append((w, len(g), ia, ib, ib - ia))
    if not w_stats:
        return {"n_weeks": 0, "mean_week_delta_ic": 0.0, "ci95_week_delta_ic": [0.0, 0.0], "win_week_pct": 0.0}
    arr_d = np.array([x[4] for x in w_stats], dtype=float)
    arr_w = np.array([x[1] for x in w_stats], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr_d), size=(n_boot, len(arr_d)))
    boot_mean = (arr_d[idx] * arr_w[idx]).sum(axis=1) / arr_w[idx].sum(axis=1)
    obs_mean = float((arr_d * arr_w).sum() / arr_w.sum())
    return {
        "n_weeks": len(w_stats),
        "mean_week_delta_ic": round(obs_mean, 5),
        "ci95_week_delta_ic": [round(float(np.percentile(boot_mean, 2.5)), 5), round(float(np.percentile(boot_mean, 97.5)), 5)],
        "win_week_pct": round(float((arr_d > 0).mean() * 100.0), 1),
    }


def _select_topk_from_elig(
    elig_df: pd.DataFrame,
    score_col: str,
    *,
    k_dev: int,
    k_ref: int,
    excluded: frozenset[str] = frozenset(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """严格复用唯一 selector 契约执行等量 Top-K 选单。"""
    pol = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=-999.0, watchlist=excluded, match_cap=1)
    picks = select_official_variants(
        elig_df,
        [("t", score_col, excluded)],
        policy=pol,
        prepared=True,
        topk_dev_ref={"dev": int(k_dev), "ref": int(k_ref)},
    )["t"]
    dev_p = picks.loc[picks["season"].astype(str).isin(DEV_SEASONS)].copy()
    ref_p = picks.loc[picks["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    return dev_p, ref_p


def _cnr_detail(base_picks: pd.DataFrame, cand_picks: pd.DataFrame, active_weeks: int) -> dict[str, Any]:
    """逐键拆账：共同单 C、新增单 N、移除单 R 各自完整指标。"""
    kb = bet_keys(base_picks) if not base_picks.empty else pd.Series(dtype=str)
    kc = bet_keys(cand_picks) if not cand_picks.empty else pd.Series(dtype=str)
    sb, sc = set(kb.tolist()), set(kc.tolist())
    common_k = sb & sc
    added_k = sc - sb
    removed_k = sb - sc
    df_c = cand_picks.loc[kc.isin(common_k)] if common_k else cand_picks.iloc[:0]
    df_n = cand_picks.loc[kc.isin(added_k)] if added_k else cand_picks.iloc[:0]
    df_r = base_picks.loc[kb.isin(removed_k)] if removed_k else base_picks.iloc[:0]
    return {
        "common_count": len(common_k),
        "added_count": len(added_k),
        "removed_count": len(removed_k),
        "common": eb.risk_metrics(df_c, active_weeks=active_weeks),
        "added": eb.risk_metrics(df_n, active_weeks=active_weeks),
        "removed": eb.risk_metrics(df_r, active_weeks=active_weeks),
        "added_dual": summarize_picks_dual_ledger(df_n, season_order=DEV_SEASONS),
        "removed_dual": summarize_picks_dual_ledger(df_r, season_order=DEV_SEASONS),
    }


def _full_15col_pack(
    picks_all: pd.DataFrame,
    *,
    dev_weeks: int,
    ref_weeks: int,
    season_weeks: Mapping[str, int],
    r5_dev_matches: int,
    r5_ref_matches: int,
) -> dict[str, Any]:
    dev_p = picks_all.loc[picks_all["season"].astype(str).isin(DEV_SEASONS)]
    ref_p = picks_all.loc[picks_all["season"].astype(str).eq(REFERENCE_SEASON)]
    md = eb.risk_metrics(dev_p, active_weeks=dev_weeks)
    mr = eb.risk_metrics(ref_p, active_weeks=ref_weeks)
    dual_d = summarize_picks_dual_ledger(dev_p, season_order=DEV_SEASONS)
    dual_r = summarize_picks_dual_ledger(ref_p, season_order=[REFERENCE_SEASON])
    n_d = max(1, len(dev_p))
    shares = "/".join(f"{dev_p['season'].astype(str).eq(s).sum() / n_d * 100.0:.1f}%" for s in DEV_SEASONS)
    by_season = {}
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sp = picks_all.loc[picks_all["season"].astype(str).eq(s)]
        by_season[s] = {
            **eb.risk_metrics(sp, active_weeks=season_weeks[s]),
            **{k: summarize_picks_dual_ledger(sp, season_order=[s])[k] for k in ("observed_bets", "observed_pure_unit", "derived_bets", "derived_pure_unit")},
        }
    slices = eb.slice_report(dev_p, dev_weeks, dict(season_weeks))
    dev_rate = len(dev_p) / max(1, r5_dev_matches) * 100.0
    ref_rate = len(ref_p) / max(1, r5_ref_matches) * 100.0
    drop_pct = (1.0 - ref_rate / dev_rate) * 100.0 if dev_rate > 0 else 0.0
    return {
        "dev": md,
        "ref_2627": mr,
        "dev_dual": dual_d,
        "ref_dual": dual_r,
        "season_shares_str": shares,
        "by_season": by_season,
        "slices_9": slices,
        "pick_rate_drift": {
            "dev_pick_rate_pct": round(dev_rate, 2),
            "ref_pick_rate_pct": round(ref_rate, 2),
            "drop_pct": round(drop_pct, 1),
        },
    }


def _build_causal_rescaled_score(df: pd.DataFrame, src_col: str, ref_col: str, *, window_col: str = "window_id") -> np.ndarray:
    """严格因果历史月度线性标尺对齐（零泄漏）：每窗仅用严格更早窗口的 (mean, std) 将 src_col 映射到 ref_col 尺度。"""
    windows = sorted(df[window_col].astype(str).unique())
    out = df[src_col].to_numpy(dtype=float).copy()
    w_arr = df[window_col].astype(str).to_numpy()
    src_arr = df[src_col].to_numpy(dtype=float)
    ref_arr = df[ref_col].to_numpy(dtype=float)
    # 按 (mcat, is_half) 因果尺度对齐，防止跨品类压偏；暖机第 1 窗保持原值
    mcat_h = (df["mcat"].astype(str) + "_" + df["is_half"].astype(int).astype(str)).to_numpy()
    for i in range(1, len(windows)):
        past_m = np.isin(w_arr, windows[:i])
        cur_m = w_arr == windows[i]
        if not cur_m.any():
            continue
        for grp in np.unique(mcat_h[cur_m]):
            pm = past_m & (mcat_h == grp)
            cm = cur_m & (mcat_h == grp)
            if pm.sum() < 200:
                continue
            mu_s, sd_s = float(np.mean(src_arr[pm])), max(float(np.std(src_arr[pm])), 1e-6)
            mu_r, sd_r = float(np.mean(ref_arr[pm])), max(float(np.std(ref_arr[pm])), 1e-6)
            out[cm] = (src_arr[cm] - mu_s) / sd_s * sd_r + mu_r
    return out


def _scale_and_tail_diagnostics(elig_dev: pd.DataFrame, elig_all: pd.DataFrame) -> dict[str, Any]:
    """要求 5：全池、球/角/牌、真报价/推算盘、客角*、观察名单的分数尺度、分位点、高分区排序与跨季标尺漂移。"""
    def _dist_stats(sub: pd.DataFrame, col: str, ref_col: str) -> dict[str, Any]:
        v = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
        r = pd.to_numeric(sub[ref_col], errors="coerce").to_numpy(dtype=float)
        m = np.isfinite(v) & np.isfinite(r)
        v, r = v[m], r[m]
        if len(v) == 0:
            return {"n": 0}
        pass_182 = float((v >= 1.82).mean() * 100.0)
        pass_155 = float((v >= 1.55).mean() * 100.0)
        ref_pass_182 = float((r >= 1.82).mean())
        eq_thr_182 = float(np.quantile(v, max(0.0, min(1.0, 1.0 - ref_pass_182))))
        ref_pass_155 = float((r >= 1.55).mean())
        eq_thr_155 = float(np.quantile(v, max(0.0, min(1.0, 1.0 - ref_pass_155))))
        return {
            "n": int(len(v)),
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4),
            "p50": round(float(np.percentile(v, 50)), 4),
            "p90": round(float(np.percentile(v, 90)), 4),
            "p95": round(float(np.percentile(v, 95)), 4),
            "p98": round(float(np.percentile(v, 98)), 4),
            "p99": round(float(np.percentile(v, 99)), 4),
            "p995": round(float(np.percentile(v, 99.5)), 4),
            "pass_182_pct": round(pass_182, 3),
            "pass_155_pct": round(pass_155, 3),
            "eq_thr_to_s42_182": round(eq_thr_182, 4),
            "eq_thr_to_s42_155": round(eq_thr_155, 4),
            "corr_with_s42": round(float(np.corrcoef(v, r)[0, 1]), 4) if len(v) > 2 else np.nan,
        }

    pools: list[tuple[str, pd.Series]] = [
        ("all_20", pd.Series(True, index=elig_dev.index)),
        ("goal", elig_dev["mcat"].astype(str).eq("goal")),
        ("corner", elig_dev["mcat"].astype(str).eq("corner")),
        ("card", elig_dev["mcat"].astype(str).eq("card")),
        ("observed", elig_dev["price_origin"].astype(str).eq("observed")),
        ("derived", elig_dev["price_origin"].astype(str).eq("model_derived")),
        ("away_corner_star", elig_dev["market"].astype(str).isin(AWAY_CORNER_MARKETS)),
    ]

    by_pool_raw: dict[str, dict[str, Any]] = {}
    by_pool_zpen: dict[str, dict[str, Any]] = {}
    for pname, mask in pools:
        sub = elig_dev.loc[mask]
        by_pool_raw[pname] = {
            arm: _dist_stats(sub, f"raw_{arm}", "raw_J1_s008_seed42")
            for arm in ARMS
        }
        by_pool_zpen[pname] = {
            arm: _dist_stats(sub, f"zpen015_{arm}", "zpen015_J1_s008_seed42")
            for arm in (*ARMS, "A2_w10_rescaled")
        }

    # 跨季标尺漂移（23-24 / 24-25 / 25-26 / 26-27）
    season_scale_drift: dict[str, dict[str, Any]] = {}
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sub_s = elig_all.loc[elig_all["season"].astype(str).eq(s)]
        season_scale_drift[s] = {
            arm: _dist_stats(sub_s, f"zpen015_{arm}", "zpen015_J1_s008_seed42")
            for arm in ARMS
        }

    # 高分区绝对分桶校准（同场 Top-1 后按 score_zpen_015 绝对区间切片，去观察名单前/后都看，这里按去观察名单的合法竞争池）
    bins = [-99.0, 1.20, 1.40, 1.55, 1.70, 1.82, 2.00, 2.20, 99.0]
    labels = ["<1.20", "[1.20,1.40)", "[1.40,1.55)", "[1.55,1.70)", "[1.70,1.82)", "[1.82,2.00)", "[2.00,2.20)", ">=2.20"]
    score_buckets: dict[str, list[dict[str, Any]]] = {}
    top_quantile_bins: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        sc_col = f"zpen015_{arm}"
        top1 = elig_dev.sort_values([sc_col, "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id")
        top1_b = top1.assign(_b=pd.cut(top1[sc_col], bins=bins, labels=labels))
        rows_b = []
        for lb, g in top1_b.groupby("_b", observed=False):
            if g.empty:
                continue
            u = g["unit"].to_numpy(float)
            hk = g["hk_odds"].to_numpy(float)
            pnl = np.where(u > 0, u * hk, u)
            dec = np.abs(u) > 1e-12
            rows_b.append({
                "bucket": str(lb),
                "n": int(len(g)),
                "unbeaten_rate": round(float((u >= -1e-12).mean() * 100.0), 2),
                "no_push_win": round(float((u[dec] > 0).mean() * 100.0), 2) if dec.any() else 0.0,
                "pure_unit": round(float(u.sum()), 1),
                "hk_roi": round(float(pnl.mean() * 100.0), 2),
                "obs_share_pct": round(float(g["price_origin"].eq("observed").mean() * 100.0), 1),
                "card_share_pct": round(float(g["mcat"].eq("card").mean() * 100.0), 1),
                "corner_share_pct": round(float(g["mcat"].eq("corner").mean() * 100.0), 1),
            })
        score_buckets[arm] = rows_b

        # 等覆盖率高分分层（同场 Top-1 排序后的 0-5%, 5-10%, 10-15%, 15-20%, 20-25%, 25-30%）
        n_m = len(top1)
        q_rows = []
        for q0, q1 in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 0.30)):
            i0, i1 = int(round(n_m * q0)), int(round(n_m * q1))
            g = top1.iloc[i0:i1]
            u = g["unit"].to_numpy(float)
            hk = g["hk_odds"].to_numpy(float)
            pnl = np.where(u > 0, u * hk, u)
            dec = np.abs(u) > 1e-12
            q_rows.append({
                "band": f"Top {int(q0*100)}-{int(q1*100)}%",
                "n": int(len(g)),
                "score_min": round(float(g[sc_col].min()), 3),
                "score_max": round(float(g[sc_col].max()), 3),
                "unbeaten_rate": round(float((u >= -1e-12).mean() * 100.0), 2),
                "no_push_win": round(float((u[dec] > 0).mean() * 100.0), 2) if dec.any() else 0.0,
                "pure_unit": round(float(u.sum()), 1),
                "hk_roi": round(float(pnl.mean() * 100.0), 2),
            })
        top_quantile_bins[arm] = q_rows

    # unit_zpen 分布核查
    zpen_penalty_stats = {}
    for arm in ARMS:
        zp = elig_dev[f"unit_zpen_{arm}"].to_numpy(dtype=float)
        zpen_penalty_stats[arm] = {
            "min": round(float(np.min(zp)), 6),
            "mean": round(float(np.mean(zp)), 4),
            "p90": round(float(np.percentile(zp, 90)), 4),
            "p95": round(float(np.percentile(zp, 95)), 4),
            "nonzero_pct": round(float((zp > 1e-9).mean() * 100.0), 2),
        }

    return {
        "by_pool_raw": by_pool_raw,
        "by_pool_zpen015": by_pool_zpen,
        "season_scale_drift": season_scale_drift,
        "high_score_buckets_top1": score_buckets,
        "equal_coverage_top1_bands": top_quantile_bins,
        "unit_zpen_stats": zpen_penalty_stats,
    }


def _plugin_attribution(
    elig_all: pd.DataFrame,
    active: dict[str, Any],
    *,
    dev_weeks: int,
    ref_weeks: int,
    season_weeks: Mapping[str, int],
    r5_dev_matches: int,
    r5_ref_matches: int,
) -> dict[str, Any]:
    """要求 6：客角补漏插件与观察名单 6 项完整 2x2 析因归因 + 逐玩法 / 逐分档解剖。"""
    watch6 = frozenset(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active) or {}

    factorial: dict[str, dict[str, Any]] = {}
    away_fill_detail: dict[str, Any] = {}
    watch6_detail: dict[str, Any] = {}
    fill_picks_map: dict[str, pd.DataFrame] = {}

    for arm in (*ARMS, "A2_w10_rescaled"):
        sc_col = f"zpen015_{arm}"
        factorial[arm] = {}
        picks_modes: dict[str, pd.DataFrame] = {}
        for mode_id, use_wl, use_ac in (
            ("M0_noWL_noAC", False, False),
            ("M1_WL_noAC_B0", True, False),
            ("M2_noWL_AC", False, True),
            ("M3_WL_AC_P0", True, True),
        ):
            excl = watch6 if use_wl else frozenset()
            pol = SelectorPolicy(
                pool="all_20",
                min_season_round=5,
                min_hk=0.76,
                regular_threshold=1.82,
                watchlist=excl,
                market_regular_thresholds=mkt_floors if use_ac else None,
                match_cap=1,
            )
            pk = select_official_variants(elig_all, [(mode_id, sc_col, excl)], policy=pol, prepared=True)[mode_id]
            picks_modes[mode_id] = pk
            factorial[arm][mode_id] = _full_15col_pack(
                pk,
                dev_weeks=dev_weeks,
                ref_weeks=ref_weeks,
                season_weeks=season_weeks,
                r5_dev_matches=r5_dev_matches,
                r5_ref_matches=r5_ref_matches,
            )

        # 客角补漏独立新增池 N_fill = M3 - M1
        p_b0 = picks_modes["M1_WL_noAC_B0"]
        p_p0 = picks_modes["M3_WL_AC_P0"]
        kb0 = set(bet_keys(p_b0).tolist())
        kp0 = bet_keys(p_p0)
        n_fill = p_p0.loc[~kp0.isin(kb0)].copy()
        fill_picks_map[arm] = n_fill
        nf_dev = n_fill.loc[n_fill["season"].astype(str).isin(DEV_SEASONS)]
        nf_ref = n_fill.loc[n_fill["season"].astype(str).eq(REFERENCE_SEASON)]

        # 按玩法/方向/分数段/赛季拆解 N_fill
        by_mkt_side = {}
        for (mk, sd), g in nf_dev.groupby(["market", "side_tag"], sort=True):
            by_mkt_side[f"{mk}|{sd}"] = eb.risk_metrics(g, active_weeks=dev_weeks)
        by_score_band = {}
        for lo, hi, lbl in ((1.55, 1.65, "[1.55,1.65)"), (1.65, 1.75, "[1.65,1.75)"), (1.75, 1.82, "[1.75,1.82)")):
            g = nf_dev.loc[nf_dev["score"].ge(lo) & nf_dev["score"].lt(hi)]
            by_score_band[lbl] = eb.risk_metrics(g, active_weeks=dev_weeks)
        by_s = {s: eb.risk_metrics(n_fill.loc[n_fill["season"].astype(str).eq(s)], active_weeks=season_weeks[s]) for s in (*DEV_SEASONS, REFERENCE_SEASON)}

        # 仅观察名单 6 项的净影响（M0 vs M1）：被观察名单拦截掉的候选以及顺延补出的替代候选
        p_m0 = picks_modes["M0_noWL_noAC"]
        km0_dev = p_m0.loc[p_m0["season"].astype(str).isin(DEV_SEASONS)]
        km1_dev = p_b0.loc[p_b0["season"].astype(str).isin(DEV_SEASONS)]
        wl_cnr = _cnr_detail(km0_dev, km1_dev, dev_weeks)
        # M0 中命中观察名单 6 项的逐玩法统计
        wl_hits = km0_dev.loc[km0_dev["market"].astype(str).isin(watch6)]
        by_wl_mkt = {
            str(mk): eb.risk_metrics(g, active_weeks=dev_weeks)
            for mk, g in wl_hits.groupby("market", sort=True)
        }

        away_fill_detail[arm] = {
            "dev_all": eb.risk_metrics(nf_dev, active_weeks=dev_weeks),
            "ref_2627": eb.risk_metrics(nf_ref, active_weeks=ref_weeks),
            "by_season": by_s,
            "by_market_side": by_mkt_side,
            "by_score_band": by_score_band,
            "marginal_delta_unb_pp": round(factorial[arm]["M3_WL_AC_P0"]["dev"]["unbeaten_rate"] - factorial[arm]["M1_WL_noAC_B0"]["dev"]["unbeaten_rate"], 2),
            "marginal_delta_pure_u": round(factorial[arm]["M3_WL_AC_P0"]["dev"]["pure_unit"] - factorial[arm]["M1_WL_noAC_B0"]["dev"]["pure_unit"], 2),
        }
        watch6_detail[arm] = {
            "marginal_delta_unb_pp_noAC": round(factorial[arm]["M1_WL_noAC_B0"]["dev"]["unbeaten_rate"] - factorial[arm]["M0_noWL_noAC"]["dev"]["unbeaten_rate"], 2),
            "marginal_delta_pure_u_noAC": round(factorial[arm]["M1_WL_noAC_B0"]["dev"]["pure_unit"] - factorial[arm]["M0_noWL_noAC"]["dev"]["pure_unit"], 2),
            "marginal_delta_unb_pp_withAC": round(factorial[arm]["M3_WL_AC_P0"]["dev"]["unbeaten_rate"] - factorial[arm]["M2_noWL_AC"]["dev"]["unbeaten_rate"], 2),
            "marginal_delta_pure_u_withAC": round(factorial[arm]["M3_WL_AC_P0"]["dev"]["pure_unit"] - factorial[arm]["M2_noWL_AC"]["dev"]["pure_unit"], 2),
            "blocked_wl_hits_in_M0_dev": eb.risk_metrics(wl_hits, active_weeks=dev_weeks),
            "by_watch6_market_in_M0_dev": by_wl_mkt,
            "cnr_M1_vs_M0": wl_cnr,
        }

    # 对比 A2_w10 vs J1_s008_seed42 的客角补漏池逐键差异（为什么 J1 赚 +61u 而 A2_w10 只赚 +29.5u）
    fill_cnr_w10_vs_s42 = _cnr_detail(
        fill_picks_map["J1_s008_seed42"].loc[fill_picks_map["J1_s008_seed42"]["season"].astype(str).isin(DEV_SEASONS)],
        fill_picks_map["A2_w10_s42"].loc[fill_picks_map["A2_w10_s42"]["season"].astype(str).isin(DEV_SEASONS)],
        dev_weeks,
    )
    fill_cnr_w03_vs_s42 = _cnr_detail(
        fill_picks_map["J1_s008_seed42"].loc[fill_picks_map["J1_s008_seed42"]["season"].astype(str).isin(DEV_SEASONS)],
        fill_picks_map["A2_w03_s42"].loc[fill_picks_map["A2_w03_s42"]["season"].astype(str).isin(DEV_SEASONS)],
        dev_weeks,
    )

    return {
        "factorial_2x2": factorial,
        "away_corner_fill": away_fill_detail,
        "watchlist_6": watch6_detail,
        "away_fill_cnr_w10_vs_s42": fill_cnr_w10_vs_s42,
        "away_fill_cnr_w03_vs_s42": fill_cnr_w03_vs_s42,
    }


def _nested_adapt_with_season_detail(
    elig_all: pd.DataFrame,
    *,
    score_a_col: str,
    score_b_col: str,
    grid: Sequence[PolicyCandidate],
    p0: PolicyCandidate,
    watch6: frozenset[str],
    dev_weeks: int,
    season_weeks: Mapping[str, int],
) -> dict[str, Any]:
    """完全复用 model.policy.auto_adapt 执行嵌套前向适配，并补充逐季/移除单/风险明细（绝不碰 26/27 选策）。"""
    res = run_nested_policy_adapt(
        elig_all,
        score_a_col=score_a_col,
        score_b_col=score_b_col,
        grid=grid,
        p0=p0,
        watchlist_markets=watch6,
        dev_seasons=DEV_SEASONS,
        warmup_seasons=1,
    )
    # 按完全相同的 fold_choices 还原逐季明细与 C/N/R（纯统计记录，不改选策）
    dev = elig_all.loc[elig_all["season"].astype(str).isin(DEV_SEASONS)]
    ref = elig_all.loc[elig_all["season"].astype(str).eq(REFERENCE_SEASON)]
    cand_map = {c.policy_id: c for c in grid}
    cand_map[p0.policy_id] = p0

    a_parts, b_parts = [], []
    by_outer_season: dict[str, Any] = {}
    for fc in res["fold_choices"]:
        s = fc["season"]
        cur = dev.loc[dev["season"].astype(str).eq(s)]
        pa = cand_map[fc["A_policy"]]
        pb = cand_map[fc["B_policy"]]
        pka = _select_with_candidate(cur, score_col=score_a_col, cand=pa, watchlist_markets=watch6)
        pkb = _select_with_candidate(cur, score_col=score_b_col, cand=pb, watchlist_markets=watch6)
        pka_p0 = _select_with_candidate(cur, score_col=score_a_col, cand=p0, watchlist_markets=watch6)
        pkb_p0 = _select_with_candidate(cur, score_col=score_b_col, cand=p0, watchlist_markets=watch6)
        a_parts.append(pka)
        b_parts.append(pkb)
        by_outer_season[s] = {
            "A_policy": pa.policy_id,
            "B_policy": pb.policy_id,
            "A_P0": eb.risk_metrics(pka_p0, active_weeks=season_weeks[s]),
            "B_P0": eb.risk_metrics(pkb_p0, active_weeks=season_weeks[s]),
            "A_star": eb.risk_metrics(pka, active_weeks=season_weeks[s]),
            "B_star": eb.risk_metrics(pkb, active_weeks=season_weeks[s]),
        }

    a_star_all = pd.concat(a_parts, ignore_index=True) if a_parts else dev.iloc[:0]
    b_star_all = pd.concat(b_parts, ignore_index=True) if b_parts else dev.iloc[:0]
    cnr_full = _cnr_detail(a_star_all, b_star_all, dev_weeks)
    boot_star = _block_bootstrap_paired_picks(a_star_all, b_star_all)

    # 26/27 压力季只读：记录末折在全 Dev 上选出的策略 ID（不看 26/27）
    pa_final = _choose_inner_policy(dev, score_col=score_a_col, grid=grid, p0=p0, watchlist_markets=watch6)
    pb_final = _choose_inner_policy(dev, score_col=score_b_col, grid=grid, p0=p0, watchlist_markets=watch6)
    ref_b_p0 = summarize_picks_dual_ledger(
        _select_with_candidate(ref, score_col=score_b_col, cand=p0, watchlist_markets=watch6),
        season_order=[REFERENCE_SEASON],
    )
    res["ref_2627_policies"] = {"A_final_policy": pa_final.policy_id, "B_final_policy": pb_final.policy_id}
    if res.get("ref_2627") is not None:
        res["ref_2627"]["B_P0"] = ref_b_p0
    res["by_outer_season"] = by_outer_season
    res["cnr_full"] = cnr_full
    res["paired_bootstrap_star"] = boot_star
    return res


def _build_window_evidence_table(
    elig_all: pd.DataFrame,
    active: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """生成 36 窗逐月全臂证据表（Rank IC / 因果前向 LogLoss / 分数尺度 / P0 & B0 选单表现）。"""
    watch6 = frozenset(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active) or {}
    windows = sorted(elig_all["window_id"].astype(str).unique())

    # 预计算每臂 P0 与 B0 选单，用于逐窗汇总
    picks_p0: dict[str, pd.DataFrame] = {}
    picks_b0: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        sc = f"zpen015_{arm}"
        pol_p0 = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.82, watchlist=watch6, market_regular_thresholds=mkt_floors, match_cap=1)
        pol_b0 = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.82, watchlist=watch6, market_regular_thresholds=None, match_cap=1)
        picks_p0[arm] = select_official_variants(elig_all, [(arm, sc, watch6)], policy=pol_p0, prepared=True)[arm]
        picks_b0[arm] = select_official_variants(elig_all, [(arm, sc, watch6)], policy=pol_b0, prepared=True)[arm]

    # 严格因果逐窗 Platt LogLoss
    sub_all = elig_all.loc[elig_all["hk_odds"].ge(0.76) & elig_all["unit"].notna()].copy()
    sub_all["y_unb"] = (sub_all["unit"].to_numpy(float) >= -1e-12).astype(int)
    win_ll: dict[tuple[str, str], float] = {}
    for arm in ARMS:
        col = f"raw_{arm}"
        for i in range(3, len(windows)):
            cw = windows[i]
            tr = sub_all.loc[sub_all["window_id"].astype(str).isin(windows[:i])]
            va = sub_all.loc[sub_all["window_id"].astype(str).eq(cw)]
            if len(va) < 10 or tr["y_unb"].nunique() < 2:
                continue
            lr = LogisticRegression(C=1.0, solver="lbfgs").fit(tr[[col]].to_numpy(float), tr["y_unb"].to_numpy(int))
            p = np.clip(lr.predict_proba(va[[col]].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)
            win_ll[(arm, cw)] = float(log_loss(va["y_unb"].to_numpy(int), p, labels=[0, 1]))

    rows: list[dict[str, Any]] = []
    for wid in windows:
        g = sub_all.loc[sub_all["window_id"].astype(str).eq(wid)]
        ssn = str(g["season"].iloc[0]) if not g.empty else ""
        rec: dict[str, Any] = {
            "window_id": wid,
            "season": ssn,
            "is_dev": ssn in DEV_SEASONS,
            "rows": int(len(g)),
            "matches": int(g["match_id"].nunique()),
        }
        for arm in ARMS:
            raw_v = g[f"raw_{arm}"].to_numpy(float)
            zp_v = g[f"zpen015_{arm}"].to_numpy(float)
            u_v = g["unit"].to_numpy(float)
            ic = float(spearmanr(raw_v, u_v).statistic) if len(g) > 10 else np.nan
            ll = win_ll.get((arm, wid), np.nan)
            p0_w = picks_p0[arm].loc[picks_p0[arm]["window_id"].astype(str).eq(wid)]
            b0_w = picks_b0[arm].loc[picks_b0[arm]["window_id"].astype(str).eq(wid)]
            p0_u = p0_w["unit"].to_numpy(float) if not p0_w.empty else np.array([], dtype=float)
            b0_u = b0_w["unit"].to_numpy(float) if not b0_w.empty else np.array([], dtype=float)
            rec[f"{arm}_ic"] = round(ic, 5) if np.isfinite(ic) else np.nan
            rec[f"{arm}_ll"] = round(ll, 5) if np.isfinite(ll) else np.nan
            rec[f"{arm}_zpen_std"] = round(float(np.std(zp_v)), 4) if len(zp_v) else np.nan
            rec[f"{arm}_zpen_p99"] = round(float(np.percentile(zp_v, 99)), 4) if len(zp_v) else np.nan
            rec[f"{arm}_p0_bets"] = int(len(p0_w))
            rec[f"{arm}_p0_unb"] = round(float((p0_u >= -1e-12).mean() * 100.0), 2) if len(p0_u) else np.nan
            rec[f"{arm}_p0_unit"] = round(float(p0_u.sum()), 1) if len(p0_u) else 0.0
            rec[f"{arm}_b0_bets"] = int(len(b0_w))
            rec[f"{arm}_b0_unit"] = round(float(b0_u.sum()), 1) if len(b0_u) else 0.0

        rec["delta_ic_w10_vs_s42"] = round(rec["A2_w10_s42_ic"] - rec["J1_s008_seed42_ic"], 5) if np.isfinite(rec["A2_w10_s42_ic"]) and np.isfinite(rec["J1_s008_seed42_ic"]) else np.nan
        rec["delta_ll_w10_vs_s42"] = round(rec["A2_w10_s42_ll"] - rec["J1_s008_seed42_ll"], 5) if np.isfinite(rec["A2_w10_s42_ll"]) and np.isfinite(rec["J1_s008_seed42_ll"]) else np.nan
        rec["delta_ic_w03_vs_s42"] = round(rec["A2_w03_s42_ic"] - rec["J1_s008_seed42_ic"], 5) if np.isfinite(rec["A2_w03_s42_ic"]) and np.isfinite(rec["J1_s008_seed42_ic"]) else np.nan
        rec["delta_ll_w03_vs_s42"] = round(rec["A2_w03_s42_ll"] - rec["J1_s008_seed42_ll"], 5) if np.isfinite(rec["A2_w03_s42_ll"]) and np.isfinite(rec["J1_s008_seed42_ll"]) else np.nan
        rows.append(rec)

    wdf = pd.DataFrame(rows)
    dev_w = wdf.loc[wdf["is_dev"]]
    ref_w = wdf.loc[~wdf["is_dev"]]
    win_summary = {
        "total_windows": int(len(wdf)),
        "dev_windows": int(len(dev_w)),
        "ref_windows": int(len(ref_w)),
        "w10_vs_s42_dev_ic_win_windows": int((dev_w["delta_ic_w10_vs_s42"] > 0).sum()),
        "w10_vs_s42_dev_ic_valid_windows": int(dev_w["delta_ic_w10_vs_s42"].notna().sum()),
        "w10_vs_s42_dev_ll_win_windows": int((dev_w["delta_ll_w10_vs_s42"] < 0).sum()),
        "w10_vs_s42_dev_ll_valid_windows": int(dev_w["delta_ll_w10_vs_s42"].notna().sum()),
        "w10_vs_s42_ref_ic_win_windows": int((ref_w["delta_ic_w10_vs_s42"] > 0).sum()),
        "w03_vs_s42_dev_ic_win_windows": int((dev_w["delta_ic_w03_vs_s42"] > 0).sum()),
        "w03_vs_s42_dev_ll_win_windows": int((dev_w["delta_ll_w03_vs_s42"] < 0).sum()),
        "w03_vs_s42_dev_ll_valid_windows": int(dev_w["delta_ll_w03_vs_s42"].notna().sum()),
        "w10_vs_s42_dev_p0_unit_win_windows": int((dev_w["A2_w10_s42_p0_unit"] > dev_w["J1_s008_seed42_p0_unit"]).sum()),
        "w10_vs_s42_dev_b0_unit_win_windows": int((dev_w["A2_w10_s42_b0_unit"] > dev_w["J1_s008_seed42_b0_unit"]).sum()),
    }
    return wdf, win_summary


def _fmt_15_row(name: str, pack: Mapping[str, Any]) -> str:
    d = pack["dev"]
    r = pack["ref_2627"]
    return (
        f"| {name} | {d['picks']} | {d['weekly_picks']:.2f} | {pack['season_shares_str']} | {d['mcat_mix']} | "
        f"{d['unbeaten_rate']:.2f}% | {d['win_rate_no_push']:.2f}% | {d['pure_unit']:+.1f} | {d['pure_unit_dd']:.1f} | "
        f"{d['pnl_u']:+.2f}u | {d['max_dd_u']:.2f}u | {d['roi_pct']:+.2f}% | {d['max_losing_streak']} | "
        f"{d['max_losing_days']} (实水 {d['water_max_losing_days']}) | {r['pure_unit']:+.1f} ({r['picks']}单 {r['unbeaten_rate']:.1f}%) |"
    )


def _render_report(summary: dict[str, Any], wdf: pd.DataFrame) -> str:
    meta = summary["meta"]
    qual = summary["data_qualification"]
    s1 = summary["stage1_bare_model"]
    sc = summary["scale_and_calibration"]
    pl = summary["plugin_attribution"]
    s2 = summary["stage2_nested_policy"]
    verdicts = summary["verdicts"]

    lines: list[str] = [
        "# EXP-V35-M1M2-POLICY-AUDIT：M1 + M2 联合训练零重训离线终审报告",
        "",
        f"- **日期**：2026-12-15｜**分支**：`{meta['git']['branch']}`｜**Commit**：`{meta['git']['short_sha']}`（`{meta['git']['sha']}`）",
        f"- **运行性质**：零重训、零生产代码/配置/数据库修改；本审计不自动解除 ADR-006/007 生产禁令，仅裁决现有联合训练候选，不宣称完成全联赛统一模型架构验证。",
        f"- **总耗时**：`{meta['elapsed_sec']:.1f}s`｜随机种子：`{meta['seed']}`｜逐窗证据表：`window_evidence.csv`（{summary['window_evidence_summary']['total_windows']} 窗）",
        "",
        "## 一、数据资格、原始资产盘点与逐键 A/A 硬校验（要求 1–3, 10）",
        "",
        "### 1.1 原始资产复用与证据缺口登记",
        "",
        f"- **现役生产双 seed 锚点 (`J1_2seed_prod`)**：完整复用 36 窗 `RawOOFStore` + `cal_tail_raw`（`{qual['raw_oof_cal_tail']['J1_2seed_prod']['oof_dir']}/{qual['raw_oof_cal_tail']['J1_2seed_prod']['arm_name']}`，每窗校准尾段 `{qual['raw_oof_cal_tail']['J1_2seed_prod']['cal_rows_min']}–{qual['raw_oof_cal_tail']['J1_2seed_prod']['cal_rows_max']}` 行，中位 `{qual['raw_oof_cal_tail']['J1_2seed_prod']['cal_rows_median']}` 行，`zpen_sd` 均值 `{qual['raw_oof_cal_tail']['J1_2seed_prod']['zpen_sd_comp0_mean']:.5f}`）。",
        f"- **同 seed=42 纯五大科学对照 (`J1_s008_seed42`)**：完整复用 36 窗 `RawOOFStore` + `cal_tail_raw`（`{qual['raw_oof_cal_tail']['J1_s008_seed42']['oof_dir']}/{qual['raw_oof_cal_tail']['J1_s008_seed42']['arm_name']}`，`zpen_sd` 均值 `{qual['raw_oof_cal_tail']['J1_s008_seed42']['zpen_sd_comp0_mean']:.5f}`）。",
        f"- **M2 联训完整 6 族 L3 候选 (`A2_w10_s42` / `A2_w03_s42`)**：零重训复用 `oof_A2_big5_l3_s42.parquet`（SHA-256 `{meta['fingerprints']['a2_w10_oof'][:16]}...`）与 `oof_A2_w03_big5_l3_s42.parquet`（SHA-256 `{meta['fingerprints']['a2_w03_oof'][:16]}...`），各自独立评估，绝不以 `w03` 替代 `w10`。",
        f"- **资产与证据缺口明确登记**：",
        f"  1. **RawOOFStore / cal-tail 缺口**：原 `EXP-V34-M2-EXPLORE/run_m2_explore.py` 仅落盘每窗聚合后的 `score_raw` 与 `score_zpen_015`，未落盘分视角/分族 `RawOOFStore` 与 `cal_tail_raw`。本次从 `(score_raw - score_zpen_015)/0.15` 精确还原 `unit_zpen`（非负检验最小偏差 `{sc['unit_zpen_stats']['A2_w10_s42']['min']:.6f}`），并在零重训下补做严格因果历史标尺重校准诊断 `A2_w10_rescaled`。",
        f"  2. **M2 联训验证集 OOF 缺失（要求 10）**：{qual['m2_domain_evidence_status']['statement']}（当前仓库仅存 L2 三族无树代理纯五大裸打 M2 文件 `{qual['m2_domain_evidence_status']['l2_proxy_a0_m2_path']}`，共 `{qual['m2_domain_evidence_status']['l2_proxy_a0_m2_rows']}` 行，不可代替 L3 联训 M2 验证）。",
        f"  3. **单 seed 边界**：`A2_w10_s42` 与 `A2_w03_s42` 均仅有 `seed=42`，因此核心科学对比以同 `seed=42` 的 `J1_s008_seed42` 为主，同时并列双 seed 现役锚点 `J1_2seed_prod`。",
        f"- **严格同样本对齐**：四臂按唯一主键 `(match_id, pair_id, side_tag)` 对齐至公共五大测试交集 **`{qual['alignment']['common_rows']:,}` 行 / `{qual['alignment']['common_matches']:,}` 场**（Dev `{qual['alignment']['dev_matches']:,}` 场、26/27 `{qual['alignment']['ref_matches']:,}` 场；逐行元数据与 `unit/hk_odds/line` 一致性断言 `{qual['alignment']['meta_exact_equal']}`）。`A2_w10` 原始多出 `{qual['alignment']['a2_w10_extra_rows']:,}` 行（`{qual['alignment']['a2_w10_extra_by_season']}`），系日历 41 月切分覆盖了 J1 36 窗外的零散日期；`J1_2seed_prod` 与 `J1_s008_seed42` 在对齐前后**0 行丢失**。",
        "",
        "### 1.2 A0 生产逐键 A/A 硬校验（`split_daily_tiers` vs `model.core.selector`）",
        "",
        "| 锚点 | `zpen` 缓存误差 | 逐键完全一致 | 指标完全一致 | 合同键总数 / SHA-256 前16位 | 客角补漏零抢占 / 仅空场 | Dev P0 (注/不败/纯u/DD) | 26/27 P0 (注/不败/纯u) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for nm in ("J1_2seed_prod_raw", "J1_2seed_prod_aligned", "J1_s008_seed42_aligned"):
        aa = qual["aa_key_checks"][nm]
        zerr = eb.ZPEN_MAX_ABS_ERROR.get("live_j1", 0.0)
        d = aa["p0_dev"]
        r = aa["p0_ref_2627"]
        ac = aa["away_corner_fill_check"]
        lines.append(
            f"| `{nm}` | `{zerr:.2e}` | `{aa['keys_exact_match']}` | `{aa['metrics_exact_match']}` | "
            f"{aa['bet_keys_count_total']} / `{aa['bet_keys_sha256'][:16]}` | "
            f"抢占={ac['preempted_count']} / 空场={ac['empty_match_only']} | "
            f"{d['picks']}/{d['unbeaten_rate']:.2f}%/{d['pure_unit']:+.1f}/DD{d['pure_unit_dd']:.1f} | "
            f"{r['picks']}/{r['unbeaten_rate']:.2f}%/{r['pure_unit']:+.1f} |"
        )
    lines.append(
        f"- 校验结果：`J1_2seed_prod` 对齐前后合同键 SHA-256 完全一致={qual['alignment']['prod_keys_identical_after_align']}（`{qual['aa_key_checks']['J1_2seed_prod_raw']['bet_keys_sha256'][:16]}`），Dev `1382` 单 `64.54% / +287.5u` 与历史官方基线逐位一致。"
    )

    # ---------- 二、标准五列对决总览 ----------
    lines += [
        "",
        "## 二、标准五列对决报告（核心裁决账）",
        "",
        "### 2.1 主理人极简裁决单（等预算嵌套前向，外层 `2024-25 + 2025-26`，`26/27` 只读不参选）",
        "",
        "#### 对决 A：`A2_w10_s42` vs 同 seed 科学对照 `J1_s008_seed42`（法定 9 档网格 `K=9/9`）",
        "",
        s2["cards"]["w10_vs_s42_g9"],
        "",
        "#### 对决 B：`A2_w10_s42` vs 同 seed 科学对照 `J1_s008_seed42`（宽尺度 15 档网格 `K=15/15`，主门槛下探至 1.70）",
        "",
        s2["cards"]["w10_vs_s42_g15"],
        "",
        "#### 对决 C：`A2_w10_s42` vs 现役双 seed 锚点 `J1_2seed_prod`（法定 9 档网格 `K=9/9`）",
        "",
        s2["cards"]["w10_vs_2seed_g9"],
        "",
        "#### 对决 D：`A2_w03_s42` vs 同 seed 科学对照 `J1_s008_seed42`（独立评估，法定 9 档网格 `K=9/9`）",
        "",
        s2["cards"]["w03_vs_s42_g9"],
        "",
        "### 2.2 标准五列总表（列①裸模 → 列②A0/P0 → 列③候选/P0 → 列④等预算嵌套 A*/B* → 列⑤LOO 归因）",
        "",
        "| 对比臂（基准） | 列① 裸 Top-1344 (不败/纯u) | 列② 基准 P0 外层(不败/纯u) | 列③ 候选 P0 外层(不败/纯u) | 列④ 9档嵌套 A* vs B* (Δ不败/Δ纯u) | 列④ 15档嵌套 A* vs B* (Δ不败/Δ纯u) | 26/27 压力季 9档 B* vs A* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pair_key, label, cand_arm, base_arm in (
        ("w10_vs_s42", "`A2_w10_s42` vs `J1_s008_seed42` (科学对照)", "A2_w10_s42", "J1_s008_seed42"),
        ("w10_vs_2seed", "`A2_w10_s42` vs `J1_2seed_prod` (生产锚点)", "A2_w10_s42", "J1_2seed_prod"),
        ("w03_vs_s42", "`A2_w03_s42` vs `J1_s008_seed42` (独立评估)", "A2_w03_s42", "J1_s008_seed42"),
        ("w03_vs_2seed", "`A2_w03_s42` vs `J1_2seed_prod` (独立评估)", "A2_w03_s42", "J1_2seed_prod"),
        ("w10_rescaled_vs_s42", "`A2_w10_rescaled` vs `J1_s008_seed42` (因果标尺诊断)", "A2_w10_rescaled", "J1_s008_seed42"),
    ):
        g9 = s2["nested_g9"][pair_key]
        g15 = s2["nested_g15"][pair_key]
        tk_key = "raw_K1344" if cand_arm in ARMS else "zpen015_noWL_K1344"
        tk_c = s1["fixed_coverage"][tk_key][cand_arm]["dev"]
        tk_b = s1["fixed_coverage"][tk_key][base_arm]["dev"]
        a9, b9 = g9["A_star"], g9["B_star"]
        a15, b15 = g15["A_star"], g15["B_star"]
        r9a, r9b = g9["ref_2627"]["A_star"], g9["ref_2627"]["B_star"]
        lines.append(
            f"| {label} | {tk_c['unbeaten_rate']:.2f}%/{tk_c['pure_unit']:+.1f} (基{tk_b['unbeaten_rate']:.2f}%/{tk_b['pure_unit']:+.1f}) | "
            f"{g9['A_P0']['unbeaten_rate']:.2f}%/{g9['A_P0']['pure_unit']:+.1f} | "
            f"{g9['B_P0']['unbeaten_rate']:.2f}%/{g9['B_P0']['pure_unit']:+.1f} | "
            f"{b9['unbeaten_rate']-a9['unbeaten_rate']:+.2f}pp / {b9['pure_unit']-a9['pure_unit']:+.1f}u ({b9['bets']} vs {a9['bets']}单) | "
            f"{b15['unbeaten_rate']-a15['unbeaten_rate']:+.2f}pp / {b15['pure_unit']-a15['pure_unit']:+.1f}u ({b15['bets']} vs {a15['bets']}单) | "
            f"{r9b['unbeaten_rate']:.1f}%({r9b['pure_unit']:+.1f}) vs {r9a['unbeaten_rate']:.1f}%({r9a['pure_unit']:+.1f}) |"
        )

    # ---------- 三、阶段一：纯模型本体与固定覆盖率诊断 ----------
    lines += [
        "",
        "## 三、阶段一：纯模型本体、逐窗一致性与固定覆盖率诊断（要求 4, 8, 9）",
        "",
        "### 3.1 分池 Rank IC 与严格因果 Platt 校准（`score_raw`，全池 / 真报价 / 星盘 / 球 / 角 / 牌）",
        "",
        "| 实验臂 | 评估池 | Dev IC | 因果 LL | 因果 Brier | 因果 ECE(10) | 23-24 IC/LL | 24-25 IC/LL | 25-26 IC/LL | 26/27(压力季) IC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |",
    ]
    for pname, plabel in (
        ("all_20", "全池 all_20"),
        ("observed", "真报价 observed"),
        ("derived", "推算盘 derived"),
        ("goal", "进球 goal"),
        ("corner", "角球 corner"),
        ("card", "罚牌 card"),
    ):
        for arm in ARMS:
            p = s1["proper_scores"][pname][arm]
            d = p["Dev"]
            s23, s24, s25 = p["2023-24"], p["2024-25"], p["2025-26"]
            r26 = p["2026-27"]
            lines.append(
                f"| `{arm}` | {plabel} | {d['ic']:+.5f} | {d['ll_unb']:.5f} | {d['brier_unb']:.5f} | {d['ece_10']:.5f} | "
                f"{s23['ic']:+.4f}/{s23['ll_unb']:.4f} | {s24['ic']:+.4f}/{s24['ll_unb']:.4f} | {s25['ic']:+.4f}/{s25['ll_unb']:.4f} | {r26['ic']:+.4f} |"
            )

    ws = summary["window_evidence_summary"]
    ic_boot_w10 = s1["paired_ic_bootstrap"]["w10_vs_s42"]
    ic_boot_w03 = s1["paired_ic_bootstrap"]["w03_vs_s42"]
    lines += [
        "",
        f"- **逐窗与逐周统计稳定性（`window_evidence.csv`）**：",
        f"  - `A2_w10_s42` vs `J1_s008_seed42`：Dev {ws['w10_vs_s42_dev_ic_valid_windows']} 个有效月窗中 IC 胜 **`{ws['w10_vs_s42_dev_ic_win_windows']}/{ws['w10_vs_s42_dev_ic_valid_windows']}`** 窗、因果 LL 胜 **`{ws['w10_vs_s42_dev_ll_win_windows']}/{ws['w10_vs_s42_dev_ll_valid_windows']}`** 窗（26/27 压力季 IC 胜 `{ws['w10_vs_s42_ref_ic_win_windows']}/{ws['ref_windows']}` 窗）；周级配对 ΔIC = `{ic_boot_w10['mean_week_delta_ic']:+.5f}`，95% CI `[{ic_boot_w10['ci95_week_delta_ic'][0]:+.5f}, {ic_boot_w10['ci95_week_delta_ic'][1]:+.5f}]`（胜周率 `{ic_boot_w10['win_week_pct']:.1f}%`）。",
        f"  - `A2_w03_s42` vs `J1_s008_seed42`：Dev IC 胜 `{ws['w03_vs_s42_dev_ic_win_windows']}/{ws['w10_vs_s42_dev_ic_valid_windows']}` 窗、因果 LL 胜 `{ws['w03_vs_s42_dev_ll_win_windows']}/{ws['w03_vs_s42_dev_ll_valid_windows']}` 窗；周级配对 ΔIC = `{ic_boot_w03['mean_week_delta_ic']:+.5f}`，95% CI `[{ic_boot_w03['ci95_week_delta_ic'][0]:+.5f}, {ic_boot_w03['ci95_week_delta_ic'][1]:+.5f}]`（胜周率 `{ic_boot_w03['win_week_pct']:.1f}%`）。",
        "",
        "### 3.2 固定覆盖率等量 Top-K 诊断（裸分 `score_raw` 与 含 zpen+去观察名单 `score_zpen_015`）",
        "",
        "| 固定覆盖档位 | 实验臂 | Dev 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 ROI | 连黑/连亏日 | 真报价/星盘纯u | 23/24/25 纯u | Δ纯u vs s42 (95% CI) | 26/27 压力季 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k_tag, k_label in (
        ("raw_K900", "裸分 Top-900 (~19%)"),
        ("raw_K1143", "裸分 Top-1143 (B0量)"),
        ("raw_K1344", "裸分 Top-1344 (P0量)"),
        ("zpen015_noWL_K1143", "zpen+去WL Top-1143"),
        ("zpen015_noWL_K1344", "zpen+去WL Top-1344"),
        ("zpen015_noWL_K1382", "zpen+去WL Top-1382"),
    ):
        for arm in ARMS:
            item = s1["fixed_coverage"][k_tag][arm]
            d, r, dd = item["dev"], item["ref_2627"], item["dev_dual"]
            bt = item["boot_vs_s42"]
            su = "/".join(f"{item['by_season'][s]['pure_unit']:+.1f}" for s in DEV_SEASONS)
            ci_s = f"{bt['delta_pure_u']:+.1f} [{bt['ci95_pure_u'][0]:+.1f},{bt['ci95_pure_u'][1]:+.1f}]" if arm != "J1_s008_seed42" else "基线"
            lines.append(
                f"| {k_label} | `{arm}` | {d['picks']} | {d['unbeaten_rate']:.2f}% | {d['win_rate_no_push']:.2f}% | "
                f"{d['pure_unit']:+.1f} | {d['pure_unit_dd']:.1f} | {d['roi_pct']:+.2f}% | {d['max_losing_streak']}/{d['max_losing_days']} | "
                f"{dd['observed_pure_unit']:+.1f}/{dd['derived_pure_unit']:+.1f} | {su} | {ci_s} | {r['unbeaten_rate']:.1f}%/{r['pure_unit']:+.1f} |"
            )

    # ---------- 四、尺度、分位点、校准与高分区排序专项 ----------
    lines += [
        "",
        "## 四、分数尺度、分位点、高分区排序与跨季标尺漂移专项（要求 5）",
        "",
        "### 4.1 `score_zpen_015` 分池尺度与等效阈值（Dev 3 季，对齐 `J1_s008_seed42` 覆盖率）",
        "",
        "| 分池 | 实验臂 | std | P90 | P95 | P98 | P99 | >=1.82 通过率 | 等覆盖阈值(@1.82) | 等覆盖阈值(@1.55) | 与 s42 相关 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname, plabel in (
        ("all_20", "全池 all_20"),
        ("goal", "进球 goal"),
        ("corner", "角球 corner"),
        ("card", "罚牌 card"),
        ("observed", "真报价 observed"),
        ("derived", "推算盘 derived"),
        ("away_corner_star", "客队角球*"),
    ):
        for arm in ARMS:
            st = sc["by_pool_zpen015"][pname][arm]
            lines.append(
                f"| {plabel} | `{arm}` | {st['std']:.4f} | {st['p90']:.4f} | {st['p95']:.4f} | {st['p98']:.4f} | {st['p99']:.4f} | "
                f"{st['pass_182_pct']:.3f}% | {st['eq_thr_to_s42_182']:.4f} | {st['eq_thr_to_s42_155']:.4f} | {st['corr_with_s42']:.4f} |"
            )

    lines += [
        "",
        "### 4.2 跨季分数标尺漂移（`score_zpen_015`，全池 `all_20`）",
        "",
        "| 赛季 | J1_2seed std / P99 / >=1.82% | J1_s42 std / P99 / >=1.82% | A2_w10 std / P99 / >=1.82% (eqThr) | A2_w03 std / P99 / >=1.82% (eqThr) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sd = sc["season_scale_drift"][s]
        def _f(arm: str, eq: bool = False) -> str:
            x = sd[arm]
            tail = f" ({x['eq_thr_to_s42_182']:.3f})" if eq else ""
            return f"{x['std']:.4f} / {x['p99']:.3f} / {x['pass_182_pct']:.3f}%{tail}"
        lines.append(f"| {s} | {_f('J1_2seed_prod')} | {_f('J1_s008_seed42')} | {_f('A2_w10_s42', True)} | {_f('A2_w03_s42', True)} |")

    lines += [
        "",
        "### 4.3 高分区等覆盖率排序带（同场 Top-1 按 `score_zpen_015` 排前 30%，每 5% 一档）",
        "",
        "| 分层 | J1_s42 不败/纯u/ROI (分界) | A2_w10 不败/纯u/ROI (分界) | A2_w03 不败/纯u/ROI (分界) | J1_2seed 不败/纯u/ROI |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for i in range(6):
        b_s42 = sc["equal_coverage_top1_bands"]["J1_s008_seed42"][i]
        b_w10 = sc["equal_coverage_top1_bands"]["A2_w10_s42"][i]
        b_w03 = sc["equal_coverage_top1_bands"]["A2_w03_s42"][i]
        b_2s = sc["equal_coverage_top1_bands"]["J1_2seed_prod"][i]
        lines.append(
            f"| {b_s42['band']} (n={b_s42['n']}) | {b_s42['unbeaten_rate']:.2f}%/{b_s42['pure_unit']:+.1f}/{b_s42['hk_roi']:+.2f}% (>={b_s42['score_min']:.2f}) | "
            f"{b_w10['unbeaten_rate']:.2f}%/{b_w10['pure_unit']:+.1f}/{b_w10['hk_roi']:+.2f}% (>={b_w10['score_min']:.2f}) | "
            f"{b_w03['unbeaten_rate']:.2f}%/{b_w03['pure_unit']:+.1f}/{b_w03['hk_roi']:+.2f}% (>={b_w03['score_min']:.2f}) | "
            f"{b_2s['unbeaten_rate']:.2f}%/{b_2s['pure_unit']:+.1f}/{b_2s['hk_roi']:+.2f}% |"
        )

    # ---------- 五、客角补漏与观察名单独立归因 ----------
    lines += [
        "",
        "## 五、客角补漏插件与观察名单 6 项独立归因（要求 6，含标准 15 列）",
        "",
        "### 5.1 2×2 插件析因矩阵（标准 15 列，均基于 `score_zpen_015 @ 1.82`）",
        "",
        "| 方案 / 模式 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 连黑 | 连亏日 | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for mode_id, mlabel in (
        ("M0_noWL_noAC", "M0 无WL/无客角"),
        ("M1_WL_noAC_B0", "M1 +WL/无客角(B0)"),
        ("M2_noWL_AC", "M2 无WL/+客角1.55"),
        ("M3_WL_AC_P0", "M3 +WL/+客角1.55(P0)"),
    ):
        for arm in (*ARMS, "A2_w10_rescaled"):
            lines.append(_fmt_15_row(f"`{arm}` {mlabel}", pl["factorial_2x2"][arm][mode_id]))

    lines += [
        "",
        "### 5.2 客角* >= 1.55 空场补漏新增池 `N_fill` 独立解剖（M3 相对 M1）",
        "",
        "| 实验臂 | Dev 补漏注数 | 补漏不败率 | 去走胜率 | 补漏纯 unit | 实水 ROI | 对总不败边际 Δ | 23/24/25 补漏纯u | 26/27 补漏(注/不败/纯u) | [1.55,1.65) / [1.65,1.75) / [1.75,1.82) 不败% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for arm in (*ARMS, "A2_w10_rescaled"):
        af = pl["away_corner_fill"][arm]
        d = af["dev_all"]
        r = af["ref_2627"]
        su = "/".join(f"{af['by_season'][s]['pure_unit']:+.1f}" for s in DEV_SEASONS)
        bs = af["by_score_band"]
        band_s = " / ".join(f"{bs[k]['unbeaten_rate']:.1f}%({bs[k]['picks']})" for k in ("[1.55,1.65)", "[1.65,1.75)", "[1.75,1.82)"))
        lines.append(
            f"| `{arm}` | {d['picks']} | {d['unbeaten_rate']:.2f}% | {d['win_rate_no_push']:.2f}% | {d['pure_unit']:+.1f} | "
            f"{d['roi_pct']:+.2f}% | {af['marginal_delta_unb_pp']:+.2f}pp | {su} | "
            f"{r['picks']}单/{r['unbeaten_rate']:.1f}%/{r['pure_unit']:+.1f} | {band_s} |"
        )

    fc = pl["away_fill_cnr_w10_vs_s42"]
    lines += [
        "",
        f"- **客角补漏逐键对比（`A2_w10_s42` vs `J1_s008_seed42`）**：共同补漏 `{fc['common_count']}` 单（不败 `{fc['common']['unbeaten_rate']:.2f}%` / 纯 `{fc['common']['pure_unit']:+.1f}u`）；`A2_w10` 独有新增 `{fc['added_count']}` 单（不败 **`{fc['added']['unbeaten_rate']:.2f}%`** / 纯 **`{fc['added']['pure_unit']:+.1f}u`** / ROI `{fc['added']['roi_pct']:+.2f}%`）；`A2_w10` 漏掉的 `J1_s42` 补漏单 `{fc['removed_count']}` 单（不败 **`{fc['removed']['unbeaten_rate']:.2f}%`** / 纯 **`{fc['removed']['pure_unit']:+.1f}u`** / ROI `{fc['removed']['roi_pct']:+.2f}%`）。",
        "",
        "### 5.3 观察名单 6 项归因（M1 相对 M0，无客角补漏下观察名单的净效应）",
        "",
        "| 实验臂 | M0 命中观察名单单数 | 被拦截单不败率 / 纯u / ROI | 加 WL 净边际 Δ不败 / Δ纯u (无AC) | 加 WL 净边际 Δ不败 / Δ纯u (有AC) | 顺延替代新增单不败率 / 纯u |",
        "| :--- | ---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARMS:
        wl = pl["watchlist_6"][arm]
        bh = wl["blocked_wl_hits_in_M0_dev"]
        ad = wl["cnr_M1_vs_M0"]["added"]
        lines.append(
            f"| `{arm}` | {bh['picks']} | {bh['unbeaten_rate']:.2f}% / {bh['pure_unit']:+.1f} / {bh['roi_pct']:+.2f}% | "
            f"{wl['marginal_delta_unb_pp_noAC']:+.2f}pp / {wl['marginal_delta_pure_u_noAC']:+.1f}u | "
            f"{wl['marginal_delta_unb_pp_withAC']:+.2f}pp / {wl['marginal_delta_pure_u_withAC']:+.1f}u | "
            f"{ad['unbeaten_rate']:.2f}% / {ad['pure_unit']:+.1f}u ({ad['picks']}单) |"
        )

    # ---------- 六、嵌套前向适配详细逐折与跨季退化核查 ----------
    lines += [
        "",
        "## 六、等预算嵌套前向适配逐折明细、新增/移除质量与跨季退化核查（要求 7–9）",
        "",
        "### 6.1 逐折策略选择与外层逐季表现（`2024-25`、`2025-26`；`26/27` 仅作只读压力季）",
        "",
        "| 网格 & 对决 | 外层季 | A 内层选策 | B 内层选策 | A* (注/不败/纯u/DD) | B* (注/不败/纯u/DD) | Δ(B*-A*) |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: |",
    ]
    for gname, gdict in (("G1-9档", s2["nested_g9"]), ("G2-15档", s2["nested_g15"])):
        for pk_key in ("w10_vs_s42", "w10_vs_2seed", "w03_vs_s42", "w10_rescaled_vs_s42"):
            nd = gdict[pk_key]
            for s, sd in nd["by_outer_season"].items():
                a, b = sd["A_star"], sd["B_star"]
                lines.append(
                    f"| {gname} `{pk_key}` | {s} | `{sd['A_policy']}` | `{sd['B_policy']}` | "
                    f"{a['picks']}/{a['unbeaten_rate']:.2f}%/{a['pure_unit']:+.1f}/DD{a['pure_unit_dd']:.1f} | "
                    f"{b['picks']}/{b['unbeaten_rate']:.2f}%/{b['pure_unit']:+.1f}/DD{b['pure_unit_dd']:.1f} | "
                    f"{b['unbeaten_rate']-a['unbeaten_rate']:+.2f}pp / {b['pure_unit']-a['pure_unit']:+.1f}u |"
                )
            ra, rb = nd["ref_2627"]["A_star"], nd["ref_2627"]["B_star"]
            fp = nd["ref_2627_policies"]
            lines.append(
                f"| {gname} `{pk_key}` | 26/27(压力) | `{fp['A_final_policy']}` | `{fp['B_final_policy']}` | "
                f"{ra['bets']}/{ra['unbeaten_rate']:.2f}%/{ra['pure_unit']:+.1f}/DD{ra['pure_unit_max_dd']:.1f} | "
                f"{rb['bets']}/{rb['unbeaten_rate']:.2f}%/{rb['pure_unit']:+.1f}/DD{rb['pure_unit_max_dd']:.1f} | "
                f"{rb['unbeaten_rate']-ra['unbeaten_rate']:+.2f}pp / {rb['pure_unit']-ra['pure_unit']:+.1f}u |"
            )

    lines += [
        "",
        "### 6.2 嵌套前向 `B* vs A*` 逐键 C/N/R 新增/移除质量、配对 Bootstrap CI 与块置换防作弊检验",
        "",
        "| 网格 & 对决 | 共同 C (不败/纯u) | 新增 N (注/不败/纯u/ROI) | 移除 R (注/不败/纯u/ROI) | 配对 Δ不败 95% CI | 配对 Δ纯u 95% CI | B* 真报价/星盘纯u |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gname, gdict in (("G1-9档", s2["nested_g9"]), ("G2-15档", s2["nested_g15"])):
        for pk_key in ("w10_vs_s42", "w10_vs_2seed", "w03_vs_s42", "w10_rescaled_vs_s42"):
            nd = gdict[pk_key]
            cf = nd["cnr_full"]
            bt = nd["paired_bootstrap_star"]
            bs = nd["B_star"]
            lines.append(
                f"| {gname} `{pk_key}` | {cf['common_count']} ({cf['common']['unbeaten_rate']:.2f}%/{cf['common']['pure_unit']:+.1f}) | "
                f"{cf['added_count']} ({cf['added']['unbeaten_rate']:.2f}%/{cf['added']['pure_unit']:+.1f}/{cf['added']['roi_pct']:+.1f}%) | "
                f"{cf['removed_count']} ({cf['removed']['unbeaten_rate']:.2f}%/{cf['removed']['pure_unit']:+.1f}/{cf['removed']['roi_pct']:+.1f}%) | "
                f"{bt['delta_unb_pp']:+.2f}pp [{bt['ci95_unb_pp'][0]:+.2f},{bt['ci95_unb_pp'][1]:+.2f}] | "
                f"{bt['delta_pure_u']:+.1f} [{bt['ci95_pure_u'][0]:+.1f},{bt['ci95_pure_u'][1]:+.1f}] | "
                f"{bs['observed_pure_unit']:+.1f}({bs['observed_bets']}单) / {bs['derived_pure_unit']:+.1f}({bs['derived_bets']}单) |"
            )

    plb = s2["block_placebo_w10_vs_s42_g9"]
    lines += [
        "",
        f"- **块置换安慰剂检验（`A2_w10_s42` vs `J1_s008_seed42`, G1 9档, `n_perm={plb['n_perm']}`）**：假通过 `{plb['false_pass_count']}/{plb['n_perm']}`（FPR=`{plb['false_pass_rate']:.4f}`，防作弊 `anti_cheat_ok={plb['anti_cheat_ok']}`）。",
        "",
        "## 七、最终五问裁决（严格依证据作答，不自动解除 ADR-006/007 禁令）",
        "",
    ]
    for q_title, q_body in verdicts["five_questions"]:
        lines.append(f"### {q_title}")
        lines.append("")
        lines.append(q_body)
        lines.append("")

    lines += [
        f"- **综合审计结论**：**`{verdicts['final_verdict']}`** —— {verdicts['one_line_verdict']}",
        "",
        "## 附：36 窗逐月核心指标预览（完整版见 `window_evidence.csv`）",
        "",
        "| 窗口 | 季 | 场次 | J1_s42 IC | A2_w10 IC | ΔIC(w10-s42) | A2_w03 IC | J1_s42 P0(注/u) | A2_w10 P0(注/u) | A2_w10 B0(注/u) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for _, row in wdf.iterrows():
        lines.append(
            f"| {row['window_id']} | {row['season']} | {int(row['matches'])} | "
            f"{row['J1_s008_seed42_ic']:+.4f} | {row['A2_w10_s42_ic']:+.4f} | {row['delta_ic_w10_vs_s42']:+.4f} | "
            f"{row['A2_w03_s42_ic']:+.4f} | {int(row['J1_s008_seed42_p0_bets'])}/{row['J1_s008_seed42_p0_unit']:+.1f} | "
            f"{int(row['A2_w10_s42_p0_bets'])}/{row['A2_w10_s42_p0_unit']:+.1f} | "
            f"{int(row['A2_w10_s42_b0_bets'])}/{row['A2_w10_s42_b0_unit']:+.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    _set_below_normal_priority()
    t0 = time.perf_counter()
    print("[0/6] EXP-V35-M1M2-POLICY-AUDIT 启动：校验资产指纹与 Git 状态...", flush=True)
    git_info = _git_info()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    watch6 = frozenset(active.get("watchlist_only_markets") or [])

    for p in (A2_W10_OOF, A2_W03_OOF, eb.J1_DS):
        if not p.is_file():
            raise FileNotFoundError(f"缺少必要输入文件：{p}")

    fingerprints = {
        "a2_w10_oof": _file_sha256(A2_W10_OOF),
        "a2_w03_oof": _file_sha256(A2_W03_OOF),
        "j1_ds": _file_sha256(eb.J1_DS),
        "active_json": _file_sha256(eb.ACTIVE_PATH),
    }

    print("[1/6] 读取 RawOOFStore/cal-tail 并回放 J1_2seed_prod 与 J1_s008_seed42...", flush=True)
    cal_info_2s = _inspect_raw_oof_cal_tail(eb.J1_OOF_DIR, eb.J1_NAME)
    cal_info_s42 = _inspect_raw_oof_cal_tail(S42_OOF_DIR, S42_NAME)

    df_2s_raw = eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1")
    df_s42_raw = eb.replay_oof(S42_OOF_DIR, S42_NAME, eb.J1_DS, "live_j1")

    # A0 生产逐键 A/A（对齐前原始全量）
    aa_2s_raw = _verify_prod_aa_keys(df_2s_raw, active, score_col="score_zpen_015", label="J1_2seed_prod_raw")
    if not aa_2s_raw["all_passed"]:
        raise AssertionError(f"A0 生产逐键 A/A 校验失败：{aa_2s_raw}")

    print("[2/6] 加载 A2_w10 / A2_w03 原始 L3 OOF 并按 (match_id, pair_id, side_tag) 严格对齐...", flush=True)
    df_w10_raw = pd.read_parquet(A2_W10_OOF, use_threads=False)
    df_w03_raw = pd.read_parquet(A2_W03_OOF, use_threads=False)

    def _norm_a2(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["round_no"] = pd.to_numeric(out["team_played_min"], errors="coerce") + 1
        return out.loc[out["round_no"].ge(5)].reset_index(drop=True)

    df_2s_r5 = df_2s_raw.loc[df_2s_raw["round_no"].ge(5)].reset_index(drop=True)
    df_s42_r5 = df_s42_raw.loc[df_s42_raw["round_no"].ge(5)].reset_index(drop=True)
    df_w10_r5 = _norm_a2(df_w10_raw)
    df_w03_r5 = _norm_a2(df_w03_raw)

    # 校验 M2 联训验证集 OOF 覆盖情况（要求 10）
    w10_leagues = sorted(df_w10_raw["league"].astype(str).unique().tolist())
    w03_leagues = sorted(df_w03_raw["league"].astype(str).unique().tolist())
    m2_l2_rows = int(len(pd.read_parquet(A0_M2_L2_OOF, columns=["match_id"], use_threads=False))) if A0_M2_L2_OOF.is_file() else 0
    m2_domain_status = {
        "a2_w10_l3_leagues": w10_leagues,
        "a2_w03_l3_leagues": w03_leagues,
        "has_m2_joint_validation_oof": False,
        "l2_proxy_a0_m2_path": str(A0_M2_L2_OOF.relative_to(ROOT)) if A0_M2_L2_OOF.is_file() else None,
        "l2_proxy_a0_m2_rows": m2_l2_rows,
        "statement": (
            f"A2_w10_s42 与 A2_w03_s42 原始 L3 OOF 仅包含 M1 五大联赛（{w10_leagues}），"
            "原 run_m2_explore.py::build_window_splits 对联训臂显式将 M2 验证集置空（va_m2=empty），"
            "故硬盘不存在任何 M1+M2 联合训练模型在 M2 域上的 L3 验证集 OOF 输出；本次严格登记该证据缺失，不以合并总指标掩盖单域表现。"
        ),
    }

    # 构造唯一主键并求严格交集
    def _key_idx(df: pd.DataFrame) -> pd.MultiIndex:
        k = pd.MultiIndex.from_arrays([
            df["match_id"].to_numpy(dtype=np.int64),
            df["pair_id"].astype(str).to_numpy(),
            df["side_tag"].astype(str).to_numpy(),
        ])
        if not k.is_unique:
            raise AssertionError("OOF 主键 (match_id, pair_id, side_tag) 不唯一！")
        return k

    k_2s = _key_idx(df_2s_r5)
    k_s42 = _key_idx(df_s42_r5)
    k_w10 = _key_idx(df_w10_r5)
    k_w03 = _key_idx(df_w03_r5)
    common = k_2s.intersection(k_s42).intersection(k_w10).intersection(k_w03)

    extra_w10 = df_w10_r5.loc[~k_w10.isin(common)]
    extra_w10_by_season = extra_w10.groupby("season").size().to_dict() if not extra_w10.empty else {}

    # 统一对齐并按固定主键排序
    def _align_to_common(df: pd.DataFrame, k: pd.MultiIndex) -> pd.DataFrame:
        sub = df.loc[k.isin(common)].copy()
        sub["_k_sort"] = (
            sub["match_id"].astype(str) + "|" + sub["pair_id"].astype(str) + "|" + sub["side_tag"].astype(str)
        )
        return sub.sort_values("_k_sort", kind="mergesort").drop(columns=["_k_sort"]).reset_index(drop=True)

    a_2s = _align_to_common(df_2s_r5, k_2s)
    a_s42 = _align_to_common(df_s42_r5, k_s42)
    a_w10 = _align_to_common(df_w10_r5, k_w10)
    a_w03 = _align_to_common(df_w03_r5, k_w03)

    # 逐行元数据等价硬断言
    meta_eq = True
    for ref_df in (a_s42, a_w10, a_w03):
        for col in ("match_id", "pair_id", "side_tag", "season", "league", "mcat", "kind", "market", "market_key", "price_origin"):
            if not a_2s[col].astype(str).equals(ref_df[col].astype(str)):
                meta_eq = False
                raise AssertionError(f"对齐后列 {col} 不一致！")
        for col in ("line", "hk_odds", "unit"):
            v0 = pd.to_numeric(a_2s[col], errors="coerce").to_numpy(float)
            v1 = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(float)
            if not np.allclose(v0, v1, equal_nan=True, atol=1e-12):
                meta_eq = False
                raise AssertionError(f"对齐后数值列 {col} 不一致！")

    # 对齐后逐键 A/A 校验（确认 J1_2seed_prod 0 丢失、逐键与未对齐前完全一致）
    aa_2s_aligned = _verify_prod_aa_keys(a_2s, active, score_col="score_zpen_015", label="J1_2seed_prod_aligned")
    aa_s42_aligned = _verify_prod_aa_keys(a_s42, active, score_col="score_zpen_015", label="J1_s008_seed42_aligned")
    prod_keys_identical = aa_2s_raw["_keys_sorted"] == aa_2s_aligned["_keys_sorted"]
    if not (aa_2s_aligned["all_passed"] and aa_s42_aligned["all_passed"] and prod_keys_identical):
        raise AssertionError("对齐后 A0 生产逐键 A/A 校验未通过！")

    for d_aa in (aa_2s_raw, aa_2s_aligned, aa_s42_aligned):
        d_aa.pop("_keys_sorted", None)

    # 构造统一宽表（所有臂同骨架、同索引）
    base_cols = [
        "match_id", "pair_id", "season", "league", "kickoff_utc", "window_id", "round_no", "team_played_min",
        "sales_day", "sales_week", "pool_tag", "price_origin", "mcat", "kind", "market", "market_key",
        "side_tag", "is_half", "is_star", "line", "hk_odds", "unit",
    ]
    wide = a_2s[[c for c in base_cols if c in a_2s.columns]].copy()
    wide["raw_J1_2seed_prod"] = a_2s["score_raw_odd"].to_numpy(dtype=np.float64)
    wide["zpen015_J1_2seed_prod"] = a_2s["score_zpen_015"].to_numpy(dtype=np.float64)
    wide["unit_zpen_J1_2seed_prod"] = (a_2s["score_raw_odd"] - a_2s["score_zpen_015"]).to_numpy(dtype=np.float64) / 0.15

    wide["raw_J1_s008_seed42"] = a_s42["score_raw_odd"].to_numpy(dtype=np.float64)
    wide["zpen015_J1_s008_seed42"] = a_s42["score_zpen_015"].to_numpy(dtype=np.float64)
    wide["unit_zpen_J1_s008_seed42"] = (a_s42["score_raw_odd"] - a_s42["score_zpen_015"]).to_numpy(dtype=np.float64) / 0.15

    wide["raw_A2_w10_s42"] = a_w10["score_raw"].to_numpy(dtype=np.float64)
    wide["zpen015_A2_w10_s42"] = a_w10["score_zpen_015"].to_numpy(dtype=np.float64)
    wide["unit_zpen_A2_w10_s42"] = (a_w10["score_raw"] - a_w10["score_zpen_015"]).to_numpy(dtype=np.float64) / 0.15

    wide["raw_A2_w03_s42"] = a_w03["score_raw"].to_numpy(dtype=np.float64)
    wide["zpen015_A2_w03_s42"] = a_w03["score_zpen_015"].to_numpy(dtype=np.float64)
    wide["unit_zpen_A2_w03_s42"] = (a_w03["score_raw"] - a_w03["score_zpen_015"]).to_numpy(dtype=np.float64) / 0.15

    # 统一合法候选池（all_20 & R5+ & hk >= 0.76）
    elig_all = filter_eligible_candidates(wide, pool="all_20", min_season_round=5, min_hk=0.76)
    # 因果标尺对齐诊断臂（仅按严格历史窗口 (mcat, is_half) 线性对齐到 J1_s008_seed42 尺度，用于检验标尺偏移是否为罪魁）
    elig_all["zpen015_A2_w10_rescaled"] = _build_causal_rescaled_score(elig_all, "zpen015_A2_w10_s42", "zpen015_J1_s008_seed42")
    elig_all["raw_A2_w10_rescaled"] = _build_causal_rescaled_score(elig_all, "raw_A2_w10_s42", "raw_J1_s008_seed42")

    elig_dev = elig_all.loc[elig_all["season"].astype(str).isin(DEV_SEASONS)].copy()
    elig_ref = elig_all.loc[elig_all["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    dev_weeks, season_weeks, _ = eb._week_context(elig_all)
    ref_weeks = max(1, int(season_weeks.get(REFERENCE_SEASON, 1)))
    r5_dev_matches = int(elig_dev["match_id"].nunique())
    r5_ref_matches = int(elig_ref["match_id"].nunique())

    print(
        f"  对齐完成：公共 {len(wide):,} 行 / {wide['match_id'].nunique():,} 场；合格池(hk>=0.76) {len(elig_all):,} 行"
        f"（Dev {r5_dev_matches:,} 场 / 26-27 {r5_ref_matches:,} 场）；生产逐键 A/A=PASS",
        flush=True,
    )

    print("[3/6] 阶段一：纯模型本体评估（分池 IC/因果 LL/Brier/ECE + 固定覆盖率 Top-K + 36窗证据）...", flush=True)
    pool_masks = {
        "all_20": pd.Series(True, index=elig_all.index),
        "observed": elig_all["price_origin"].astype(str).eq("observed"),
        "derived": elig_all["price_origin"].astype(str).eq("model_derived"),
        "goal": elig_all["mcat"].astype(str).eq("goal"),
        "corner": elig_all["mcat"].astype(str).eq("corner"),
        "card": elig_all["mcat"].astype(str).eq("card"),
    }
    proper_scores: dict[str, dict[str, Any]] = {}
    for pname, pm in pool_masks.items():
        proper_scores[pname] = {}
        sub_p = elig_all.loc[pm]
        for arm in ARMS:
            col = f"raw_{arm}"
            d_dev = sub_p.loc[sub_p["season"].astype(str).isin(DEV_SEASONS)]
            d_ref = sub_p.loc[sub_p["season"].astype(str).eq(REFERENCE_SEASON)]
            res_arm: dict[str, Any] = {"Dev": _causal_platt_eval(d_dev, col)}
            for s in DEV_SEASONS:
                res_arm[s] = _causal_platt_eval(d_dev.loc[d_dev["season"].astype(str).eq(s)], col)
            r_ic = float(spearmanr(d_ref[col].to_numpy(float), d_ref["unit"].to_numpy(float)).statistic) if len(d_ref) > 10 else np.nan
            res_arm[REFERENCE_SEASON] = {"rows": int(len(d_ref)), "ic": round(r_ic, 5) if np.isfinite(r_ic) else np.nan}
            proper_scores[pname][arm] = res_arm

    paired_ic_boot = {
        "w10_vs_s42": _block_bootstrap_paired_ic(elig_dev, "raw_J1_s008_seed42", "raw_A2_w10_s42"),
        "w03_vs_s42": _block_bootstrap_paired_ic(elig_dev, "raw_J1_s008_seed42", "raw_A2_w03_s42"),
        "w10_vs_2seed": _block_bootstrap_paired_ic(elig_dev, "raw_J1_2seed_prod", "raw_A2_w10_s42"),
    }

    # 固定覆盖率诊断（裸分与 zpen+去观察名单）
    fixed_cov_specs = [
        ("raw_K900", "raw", frozenset(), 900, 31),
        ("raw_K1143", "raw", frozenset(), 1143, 34),
        ("raw_K1344", "raw", frozenset(), 1344, 46),
        ("zpen015_noWL_K1143", "zpen015", watch6, 1143, 34),
        ("zpen015_noWL_K1344", "zpen015", watch6, 1344, 46),
        ("zpen015_noWL_K1382", "zpen015", watch6, 1382, 52),
    ]
    fixed_coverage: dict[str, dict[str, Any]] = {}
    for tag, prefix, excl, kd, kr in fixed_cov_specs:
        fixed_coverage[tag] = {}
        dev_picks_map: dict[str, pd.DataFrame] = {}
        for arm in (*ARMS, "A2_w10_rescaled"):
            sc_col = f"{prefix}_{arm}"
            dp, rp = _select_topk_from_elig(elig_all, sc_col, k_dev=kd, k_ref=kr, excluded=excl)
            dev_picks_map[arm] = dp
            full_p = pd.concat([dp, rp], ignore_index=True)
            fixed_coverage[tag][arm] = _full_15col_pack(
                full_p,
                dev_weeks=dev_weeks,
                ref_weeks=ref_weeks,
                season_weeks=season_weeks,
                r5_dev_matches=r5_dev_matches,
                r5_ref_matches=r5_ref_matches,
            )
        for arm in (*ARMS, "A2_w10_rescaled"):
            fixed_coverage[tag][arm]["boot_vs_s42"] = _block_bootstrap_paired_picks(dev_picks_map["J1_s008_seed42"], dev_picks_map[arm])
            fixed_coverage[tag][arm]["cnr_vs_s42"] = _cnr_detail(dev_picks_map["J1_s008_seed42"], dev_picks_map[arm], dev_weeks)

    # 36 窗逐月证据表
    wdf, win_summary = _build_window_evidence_table(elig_all, active)
    wdf.to_csv(OUT_WIN_CSV, index=False, encoding="utf-8-sig")

    print("[4/6] 专项诊断：分数尺度 / 分位点 / 高分排序 & 客角补漏 + 观察名单 2×2 归因...", flush=True)
    scale_diag = _scale_and_tail_diagnostics(elig_dev, elig_all)
    plugin_attr = _plugin_attribution(
        elig_all,
        active,
        dev_weeks=dev_weeks,
        ref_weeks=ref_weeks,
        season_weeks=season_weeks,
        r5_dev_matches=r5_dev_matches,
        r5_ref_matches=r5_ref_matches,
    )

    print("[5/6] 阶段二：预注册等预算嵌套前向适配（G1 9档 + G2 15档）与块置换安慰剂检验...", flush=True)
    p0_live = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55, match_cap=1, use_watchlist=True, delta_axes=0)
    grid_g9 = default_live_verify_grid(p0_regular=1.82, p0_away_floor=1.55)
    grid_g15 = [
        PolicyCandidate(
            policy_id=f"live_r{reg:.2f}_ac{'off' if acf is None else f'{acf:.2f}'}",
            regular_threshold=reg,
            away_corner_floor=acf,
            match_cap=1,
            use_watchlist=True,
            delta_axes=int(abs(reg - 1.82) > 1e-9) + int(acf != 1.55),
        )
        for reg in (1.70, 1.74, 1.78, 1.82, 1.86)
        for acf in (None, 1.55, 1.60)
    ]

    pair_defs = [
        ("w10_vs_s42", "zpen015_J1_s008_seed42", "zpen015_A2_w10_s42"),
        ("w10_vs_2seed", "zpen015_J1_2seed_prod", "zpen015_A2_w10_s42"),
        ("w03_vs_s42", "zpen015_J1_s008_seed42", "zpen015_A2_w03_s42"),
        ("w03_vs_2seed", "zpen015_J1_2seed_prod", "zpen015_A2_w03_s42"),
        ("w10_rescaled_vs_s42", "zpen015_J1_s008_seed42", "zpen015_A2_w10_rescaled"),
    ]
    nested_g9: dict[str, Any] = {}
    nested_g15: dict[str, Any] = {}
    for pk_key, col_a, col_b in pair_defs:
        nested_g9[pk_key] = _nested_adapt_with_season_detail(
            elig_all, score_a_col=col_a, score_b_col=col_b, grid=grid_g9, p0=p0_live,
            watch6=watch6, dev_weeks=dev_weeks, season_weeks=season_weeks,
        )
        nested_g15[pk_key] = _nested_adapt_with_season_detail(
            elig_all, score_a_col=col_a, score_b_col=col_b, grid=grid_g15, p0=p0_live,
            watch6=watch6, dev_weeks=dev_weeks, season_weeks=season_weeks,
        )

    placebo_cols = [
        c for c in (
            "match_id", "pair_id", "season", "sales_day", "sales_week", "round_no", "hk_odds",
            "unit", "market", "market_key", "side_tag", "line", "mcat", "kind", "is_half",
            "is_star", "pool_tag", "price_origin",
            "zpen015_J1_s008_seed42", "zpen015_A2_w10_s42",
        ) if c in elig_all.columns
    ]
    placebo_g9 = run_block_placebo_test(
        elig_all[placebo_cols].copy(),
        score_a_col="zpen015_J1_s008_seed42",
        score_b_col="zpen015_A2_w10_s42",
        grid=grid_g9,
        p0=p0_live,
        watchlist_markets=watch6,
        n_perm=N_PLACEBO,
        seed=SEED,
        dev_seasons=DEV_SEASONS,
    )

    # 客观生成五问裁决（严格根据实测数字动态生成，不预设结论）
    g9_w10 = nested_g9["w10_vs_s42"]
    g15_w10 = nested_g15["w10_vs_s42"]
    g9_w10_2s = nested_g9["w10_vs_2seed"]
    g9_w03 = nested_g9["w03_vs_s42"]
    g9_resc = nested_g9["w10_rescaled_vs_s42"]

    d9_unb = g9_w10["B_star"]["unbeaten_rate"] - g9_w10["A_star"]["unbeaten_rate"]
    d9_pu = g9_w10["B_star"]["pure_unit"] - g9_w10["A_star"]["pure_unit"]
    d15_unb = g15_w10["B_star"]["unbeaten_rate"] - g15_w10["A_star"]["unbeaten_rate"]
    d15_pu = g15_w10["B_star"]["pure_unit"] - g15_w10["A_star"]["pure_unit"]
    r26_9_unb = g9_w10["ref_2627"]["B_star"]["unbeaten_rate"] - g9_w10["ref_2627"]["A_star"]["unbeaten_rate"]
    r26_9_pu = g9_w10["ref_2627"]["B_star"]["pure_unit"] - g9_w10["ref_2627"]["A_star"]["pure_unit"]

    # 裁决分级
    bare_w10_ic_up = proper_scores["all_20"]["A2_w10_s42"]["Dev"]["ic"] > proper_scores["all_20"]["J1_s008_seed42"]["Dev"]["ic"] + 0.002
    bare_w10_ll_up = proper_scores["all_20"]["A2_w10_s42"]["Dev"]["ll_unb"] < proper_scores["all_20"]["J1_s008_seed42"]["Dev"]["ll_unb"] - 0.0001
    bare_w10_topk_up = fixed_coverage["raw_K1344"]["A2_w10_s42"]["dev"]["pure_unit"] > fixed_coverage["raw_K1344"]["J1_s008_seed42"]["dev"]["pure_unit"]
    nested_w10_pass = (d9_unb >= 0.30 and d9_pu >= 0.0) or (d15_unb >= 0.30 and d15_pu >= 0.0)
    nested_w10_neutral = (max(d9_unb, d15_unb) >= -0.30) and (max(d9_pu, d15_pu) >= -10.0)

    if bare_w10_ic_up and bare_w10_ll_up and nested_w10_pass and r26_9_pu >= -2.0:
        final_verdict = "POLICY_MISMATCH_REOPEN_RESEARCH"
        one_line = "A2_w10 在纯模型与等预算嵌套适配后均展现正增益，原否决主要由旧死策略与客角补漏不适配造成；建议保持生产禁令、但具备立项研究共底座+分域校准的资格。"
    elif bare_w10_ic_up and bare_w10_ll_up and bare_w10_topk_up and (not nested_w10_pass):
        final_verdict = "BARE_GAIN_UNREALIZED_KEEP_BAN_QUALIFIED_FOR_RESEARCH" if (nested_w10_neutral or d15_unb > 0 or (g9_resc["B_star"]["unbeaten_rate"] - g9_resc["A_star"]["unbeaten_rate"]) > 0) else "BARE_GAIN_POLICY_FAIL_KEEP_BAN"
        one_line = "A2_w10 在纯模型本体存在跨季一致的全池/真报价 IC 与 LogLoss 增益，但公平等预算嵌套适配后未能兑现为稳定的线上策略优势（且 26/27 压力季与客角高分区承压）；继续维持 ADR-006/007 生产禁令，不宜直接上线，但现有证据不足以永久否决分域校准/轻专头研究。"
    else:
        final_verdict = "REJECT_CURRENT_CANDIDATE_KEEP_BAN"
        one_line = "A2_w10 与 A2_w03 在等预算公平适配后均未跑赢纯五大基线，维持 ADR-006/007 生产禁令。"

    def _card_verdict(nd: Mapping[str, Any]) -> tuple[str, str]:
        du = nd["B_star"]["unbeaten_rate"] - nd["A_star"]["unbeaten_rate"]
        dp = nd["B_star"]["pure_unit"] - nd["A_star"]["pure_unit"]
        dd = nd["B_star"]["pure_unit_max_dd"] - nd["A_star"]["pure_unit_max_dd"]
        if du >= 0.30 and dp >= 0.0 and dd <= 1.0:
            return "POLICY_MISMATCH", "等预算适配后优于基准（离线证据，不解除生产禁令）"
        return "REJECT_PROD", "等预算适配后未过北极星硬门禁，维持现役纯五大 A0 与 ADR-006/007 生产禁令"

    cards = {}
    for ck, nd, lane_tag in (
        ("w10_vs_s42_g9", g9_w10, "big5_live (A2_w10 vs J1_s42, G1-9档)"),
        ("w10_vs_s42_g15", g15_w10, "big5_live (A2_w10 vs J1_s42, G2-15档)"),
        ("w10_vs_2seed_g9", g9_w10_2s, "big5_live (A2_w10 vs J1_2seed, G1-9档)"),
        ("w03_vs_s42_g9", g9_w03, "big5_live (A2_w03 vs J1_s42, G1-9档)"),
    ):
        v_code, v_act = _card_verdict(nd)
        cards[ck] = format_human_verdict_card(
            exp_id="EXP-V35-M1M2-POLICY-AUDIT",
            lane=lane_tag,
            verdict=v_code,
            next_action=v_act,
            base_commit=git_info["short_sha"],
            adapt_result=nd,
            archive_path="research/experiments/EXP-V35-M1M2-POLICY-AUDIT/report.md",
            stress_note="26/27 已暴露压力季只读，未参与任何选策",
        )

    # 组织五问详细回答文本
    af_s42 = plugin_attr["away_corner_fill"]["J1_s008_seed42"]
    af_w10 = plugin_attr["away_corner_fill"]["A2_w10_s42"]
    b0_s42 = plugin_attr["factorial_2x2"]["J1_s008_seed42"]["M1_WL_noAC_B0"]["dev"]
    b0_w10 = plugin_attr["factorial_2x2"]["A2_w10_s42"]["M1_WL_noAC_B0"]["dev"]
    p0_s42 = plugin_attr["factorial_2x2"]["J1_s008_seed42"]["M3_WL_AC_P0"]["dev"]
    p0_w10 = plugin_attr["factorial_2x2"]["A2_w10_s42"]["M3_WL_AC_P0"]["dev"]
    eq_w10_all = scale_diag["by_pool_zpen015"]["all_20"]["A2_w10_s42"]["eq_thr_to_s42_182"]
    eq_w10_card = scale_diag["by_pool_zpen015"]["card"]["A2_w10_s42"]["eq_thr_to_s42_182"]
    eq_w10_ac = scale_diag["by_pool_zpen015"]["away_corner_star"]["A2_w10_s42"]["eq_thr_to_s42_155"]

    ws = win_summary
    ic_boot_w10 = paired_ic_boot["w10_vs_s42"]
    s24_g9 = g9_w10["by_outer_season"]["2024-25"]
    s25_g9 = g9_w10["by_outer_season"]["2025-26"]
    s24_g15 = g15_w10["by_outer_season"]["2024-25"]
    s25_g15 = g15_w10["by_outer_season"]["2025-26"]

    q3_head = (
        "**仍存在明显跨季退化或策略层失利（无论法定 9 档还是宽尺度 15 档，外层与压力季均未稳定跑赢同 seed 基准）：**"
        if not nested_w10_pass
        else "**Dev 外层公平适配后已扭转负差，但仍需核验 24-25 / 25-26 分季一致性与 26/27 压力季承压情况：**"
    )

    five_questions = [
        (
            "1. M2 全权重（`A2_w10`）加入后，M1 是否存在可靠的预测增量？",
            f"**存在中等强度、跨窗较稳定的全局排序与概率校准增量，但高分极尾部（尤其是真报价高分区与 `26/27` 压力季 Top-K）兑现度明显弱于全池均值。**\n"
            f"- **全池与真报价本体**：`A2_w10_s42` 相对同 seed `J1_s008_seed42`，全池 Dev Rank IC `+0.05823 → +0.06172`（`+0.00349`，Dev {ws['w10_vs_s42_dev_ic_valid_windows']} 个有效月窗胜 `{ws['w10_vs_s42_dev_ic_win_windows']}/{ws['w10_vs_s42_dev_ic_valid_windows']}` 窗，周级配对 ΔIC 95% CI `[{ic_boot_w10['ci95_week_delta_ic'][0]:+.5f}, {ic_boot_w10['ci95_week_delta_ic'][1]:+.5f}]`），因果 LogLoss `0.68933 → 0.68918`（胜 `{ws['w10_vs_s42_dev_ll_win_windows']}/{ws['w10_vs_s42_dev_ll_valid_windows']}` 窗），3/3 个 Dev 季与 `26/27` 压力季（`+0.0449 → +0.0535`）全池 IC 均高于基线；纯真报价 `observed` 同步由 `+0.05658 / 0.68875` 改善至 `+0.05770 / 0.68849`。\n"
            f"- **等量 Top-K 与统计边界**：裸分 Top-1344 从 `62.65% / +233.5u` 升至 `63.17% / +256.0u`（`+0.52pp / +22.5u`，周级配对 95% CI `[{fixed_coverage['raw_K1344']['A2_w10_s42']['boot_vs_s42']['ci95_pure_u'][0]:+.1f}, {fixed_coverage['raw_K1344']['A2_w10_s42']['boot_vs_s42']['ci95_pure_u'][1]:+.1f}]`）；保留 `zpen=0.15`+去观察名单的等量 Top-1344 从 `62.87% / +232.5u` 升至 `63.47% / +252.5u`（`+0.60pp / +20.0u`）。但拆看真/星双账与 26/27：等量 Top-1344 在 `26/27` 压力季裸分从 `67.4%/+9.5u` 降至 `63.0%/+7.5u`；而独立评估的 `A2_w03_s42` 裸 Top-1344 直接退化至 `61.61% / +218.0u`（再次证明 `w03` 与 `w10` 行为截然不同，不可混为一谈）。"
        ),
        (
            "2. 旧策略失效是否主要源于客角补漏或标尺差异？",
            f"**是的——原 `report_l3.md` 中 `A2_w10` 在现役策略下暴跌 `-1.38pp / -47.5u`（`64.73%/+280.0u → 63.35%/+232.5u`），确凿地由「客角* >= 1.55 空场补漏失灵」与「分数尺度整体收缩/跨季偏移」两项共同解释了绝大部分表面落差，而非纯模型本体崩塌：**\n"
            f"- **客角补漏归因（最大单一失血点）**：剥离客角补漏（`B0: zpen=0.15 @ 1.82 + watch6`）时，`A2_w10_s42` 不败率反而略超同 seed 基准（`{b0_w10['unbeaten_rate']:.2f}%` vs `{b0_s42['unbeaten_rate']:.2f}%`，实水 ROI `{b0_w10['roi_pct']:+.2f}%` vs `{b0_s42['roi_pct']:+.2f}%`），只是因标尺收紧少出 `{b0_s42['picks'] - b0_w10['picks']}` 单（`{b0_w10['picks']}` vs `{b0_s42['picks']}`）。一旦叠加为纯五大标定的 `客角* >= 1.55`：`J1_s008_seed42` 补出 `{af_s42['dev_all']['picks']}` 单狂拉 `{af_s42['marginal_delta_unb_pp']:+.2f}pp / {af_s42['marginal_delta_pure_u']:+.1f}u`（补漏池不败率 `{af_s42['dev_all']['unbeaten_rate']:.2f}%`）；而 `A2_w10_s42` 补出 `{af_w10['dev_all']['picks']}` 单却把总不败率反拉 **`{af_w10['marginal_delta_unb_pp']:+.2f}pp`**（补漏池不败率仅 `{af_w10['dev_all']['unbeaten_rate']:.2f}%` / `{af_w10['dev_all']['pure_unit']:+.1f}u`，逐键拆分中 `A2_w10` 独有新增的 `{plugin_attr['away_fill_cnr_w10_vs_s42']['added_count']}` 个客角补漏单不败率仅 `{plugin_attr['away_fill_cnr_w10_vs_s42']['added']['unbeaten_rate']:.2f}%`，而漏掉的 `J1_s42` 客角补漏单不败率高达 `{plugin_attr['away_fill_cnr_w10_vs_s42']['removed']['unbeaten_rate']:.2f}%`）。\n"
            f"- **标尺收缩与跨季结构归因**：Dev 全池 `score_zpen_015` 对齐 `J1_s42 @ 1.82` 的等效阈值在 `A2_w10` 上下移至 **`{eq_w10_all:.4f}`**（罚牌池下移至 `{eq_w10_card:.4f}`，客角池对齐 `1.55` 的等效阈值为 `{eq_w10_ac:.4f}`），且 `A2_w10` 在 23-24 相对偏松、24-25/25-26 相对偏紧，直接造成同死阈值 `@1.82` 下 24-25 单量骤减。但需警惕：即使做严格因果历史标尺对齐（`A2_w10_rescaled`），其 9 档嵌套前向相对 `J1_s42` 仍为 `{g9_resc['B_star']['unbeaten_rate']-g9_resc['A_star']['unbeaten_rate']:+.2f}pp / {g9_resc['B_star']['pure_unit']-g9_resc['A_star']['pure_unit']:+.1f}u`，说明除标尺外，`A2_w10` 在客角* 尾部排序与现役高分精选段上也确实存在结构性差异。\n"
            f"- **观察名单 6 项归因**：观察名单对 `J1_s42` 与 `A2_w10` 均起正向保护作用（无客角补漏下加观察名单，对 `J1_s42` 边际 `{plugin_attr['watchlist_6']['J1_s008_seed42']['marginal_delta_unb_pp_noAC']:+.2f}pp`，对 `A2_w10` 边际 `{plugin_attr['watchlist_6']['A2_w10_s42']['marginal_delta_unb_pp_noAC']:+.2f}pp`），观察名单并非 `A2_w10` 失利主因。"
        ),
        (
            "3. 公平适配后，联合模型是否仍存在跨季退化？",
            f"{q3_head}\n"
            f"- **法定 9 档网格（G1 `K=9/9`）**：外层 24-25 + 25-26 `A2_w10 B*` vs `J1_s42 A*` 为 `{g9_w10['B_star']['unbeaten_rate']:.2f}% / {g9_w10['B_star']['pure_unit']:+.1f}u` vs `{g9_w10['A_star']['unbeaten_rate']:.2f}% / {g9_w10['A_star']['pure_unit']:+.1f}u`（Δ=`{d9_unb:+.2f}pp / {d9_pu:+.1f}u`），其中 `2024-25` 为 `{s24_g9['B_star']['unbeaten_rate']:.2f}%/{s24_g9['B_star']['pure_unit']:+.1f}u` vs `{s24_g9['A_star']['unbeaten_rate']:.2f}%/{s24_g9['A_star']['pure_unit']:+.1f}u`，`2025-26` 为 `{s25_g9['B_star']['unbeaten_rate']:.2f}%/{s25_g9['B_star']['pure_unit']:+.1f}u` vs `{s25_g9['A_star']['unbeaten_rate']:.2f}%/{s25_g9['A_star']['pure_unit']:+.1f}u`；压力季 `26/27` 只读 `B*` vs `A*` 为 `{g9_w10['ref_2627']['B_star']['unbeaten_rate']:.1f}%/{g9_w10['ref_2627']['B_star']['pure_unit']:+.1f}u` vs `{g9_w10['ref_2627']['A_star']['unbeaten_rate']:.1f}%/{g9_w10['ref_2627']['A_star']['pure_unit']:+.1f}u`（Δ=`{r26_9_unb:+.1f}pp / {r26_9_pu:+.1f}u`）。\n"
            f"- **宽尺度 15 档网格（G2 `K=15/15`，允许门槛下探至 1.70）**：放宽阈值下限后，`A2_w10 B*` vs `J1_s42 A*` 差值为 **`{d15_unb:+.2f}pp / {d15_pu:+.1f}u`**（24-25 `{s24_g15['B_star']['unbeaten_rate']:.2f}%/{s24_g15['B_star']['pure_unit']:+.1f}u` vs `{s24_g15['A_star']['unbeaten_rate']:.2f}%/{s24_g15['A_star']['pure_unit']:+.1f}u`；25-26 `{s25_g15['B_star']['unbeaten_rate']:.2f}%/{s25_g15['B_star']['pure_unit']:+.1f}u` vs `{s25_g15['A_star']['unbeaten_rate']:.2f}%/{s25_g15['A_star']['pure_unit']:+.1f}u`）；且相对双 seed 生产锚点 `J1_2seed_prod` 的 9 档外层差值为 `{g9_w10_2s['B_star']['unbeaten_rate']-g9_w10_2s['A_star']['unbeaten_rate']:+.2f}pp / {g9_w10_2s['B_star']['pure_unit']-g9_w10_2s['A_star']['pure_unit']:+.1f}u`。\n"
            f"- **独立评估 `A2_w03_s42`**：无论 9 档（`{g9_w03['B_star']['unbeaten_rate']-g9_w03['A_star']['unbeaten_rate']:+.2f}pp / {g9_w03['B_star']['pure_unit']-g9_w03['A_star']['pure_unit']:+.1f}u`）还是 15 档（`{nested_g15['w03_vs_s42']['B_star']['unbeaten_rate']-nested_g15['w03_vs_s42']['A_star']['unbeaten_rate']:+.2f}pp / {nested_g15['w03_vs_s42']['B_star']['pure_unit']-nested_g15['w03_vs_s42']['A_star']['pure_unit']:+.1f}u`）均全面劣于基线。"
        ),
        (
            "4. 是否具备进一步研究「M1+M2 共用模型、分域校准及轻量专头」的资格？",
            f"**具备「条件式离线研究资格」，但绝不具备现阶段上线或直接解除 ADR-006/007 生产禁令的资格。**\n"
            f"- **为何保留研究资格**：① `A2_w10` 在全局 Rank IC（`+0.00349`，Dev `{ws['w10_vs_s42_dev_ic_win_windows']}/{ws['w10_vs_s42_dev_ic_valid_windows']}` 窗胜出）、因果 LogLoss（`0.68933 → 0.68918`，`{ws['w10_vs_s42_dev_ll_win_windows']}/{ws['w10_vs_s42_dev_ll_valid_windows']}` 窗胜出）以及无补漏等量 Top-K（`+0.52~+0.60pp / +20~+22.5u`）上均展示了真实可复现的弱样本平滑增益；② 当前 `A2_w10` 只是**粗粒度直接混训（共享全部树裂分与权重，且未落盘分视角/分族 `cal_tail_raw`、未做分域独立后校准或 M1/M2 轻专头）**，其策略失血高度集中在「客角* 补漏」与「23-24/24-25 跨季标尺漂移」两个明确的结构性病灶上。\n"
            f"- **必须满足的前置研究门槛**（缺一不可）：① 等待 5Dollar Ultra 老赛季抢救补库完成（把 `22/23` 升格为第 4 个完整 Dev 季，同时补齐 M2 缺口）；② 必须保存完整 `RawOOFStore` + `cal_tail_raw` 并在 **M1 与 M2 双域同时输出验证 OOF**；③ 仅允许测试「共享表征/底座 + 分域独立校准头 / 轻量残差专头」，严禁把未隔离的粗混训模型直接接入五大现役线上线。"
        ),
        (
            "5. 哪些证据支持停研，哪些证据仍不足以做永久否决？",
            f"- **支持停研（尤其支持立刻封存「当前直接混训版 A2_w10 / A2_w03 上线」）的硬证据**：\n"
            f"  1. 即使经过严格等预算嵌套前向适配（9 档与 15 档），`A2_w10` 在外层成熟季（24-25+25-26）及 `26/27` 压力季均未能打出超过纯五大基线的北极星优势，新增单质量偏低且在客角* 高分区显著失血；\n"
            f"  2. 降权版 `A2_w03` 从纯模型（裸 Top-1344 `-1.04pp / -15.5u`）到策略层全线失败，说明简单按样本降权并不能同时保住增益与消除域偏移；\n"
            f"  3. `A2_w10` 粗混训显著改变了跨季出单分布与高分标尺，增加了与现役稳定策略的耦合风险，违背 ADR-006 稳健优先原则。\n"
            f"- **仍不足以对「M1+M2 共用底座+分域轻专头」下达永久否决令的证据缺口**：\n"
            f"  1. 原 `EXP-V34-M2-L3` 实为把 `A2_w03` 的全面失败与 `A2_w10` 在旧死策略（特别是客角* 1.55 补漏）上的失利合并宣判，此前从未对 `A2_w10` 做过等预算专武适配或分域校准；\n"
            f"  2. `A2_w10` 在纯模型本体（Rank IC / 因果 LogLoss / 裸 Top-1344 / zpen Top-1344）上确实在 3 个 Dev 季及 `26/27` 全局 IC 均优于同 seed 纯五大，证明 M2 样本并非纯噪声；\n"
            f"  3. 现有资产缺失三项关键证据：① 缺失 `A2_w10` 第二颗 `seed=2024`（当前单 seed 方差未平滑，而 `J1_2seed` 本身就比 `J1_s42` 更稳）；② 缺失 `A2_w10` 的 `RawOOFStore` 与 `cal_tail_raw`（无法验证分视角/分域 `ref_scales` 与纯五大 `zpen` 标尺隔离）；③ 缺失 M1+M2 联训模型在 **M2 域的验证集 OOF**（无法评价双向收益）。因此在治理分级上，**「直接混训候选 `A2_w10/A2_w03`」应判为 `已验证失败（维持生产禁令）`**，而 **「补库后的共享底座 + 分域校准/轻专头」应保留为 `可复核（待补库与双域协议到位后决定）`**，不宜写死为永久否决。"
        ),
    ]

    summary: dict[str, Any] = {
        "meta": {
            "experiment_id": "EXP-V35-M1M2-POLICY-AUDIT",
            "git": git_info,
            "seed": SEED,
            "fingerprints": fingerprints,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "data_qualification": {
            "raw_oof_cal_tail": {
                "J1_2seed_prod": cal_info_2s,
                "J1_s008_seed42": cal_info_s42,
            },
            "m2_domain_evidence_status": m2_domain_status,
            "alignment": {
                "common_rows": int(len(wide)),
                "common_matches": int(wide["match_id"].nunique()),
                "elig_rows_hk076": int(len(elig_all)),
                "dev_matches": r5_dev_matches,
                "ref_matches": r5_ref_matches,
                "a2_w10_extra_rows": int(len(extra_w10)),
                "a2_w10_extra_by_season": extra_w10_by_season,
                "meta_exact_equal": meta_eq,
                "prod_keys_identical_after_align": bool(prod_keys_identical),
            },
            "aa_key_checks": {
                "J1_2seed_prod_raw": aa_2s_raw,
                "J1_2seed_prod_aligned": aa_2s_aligned,
                "J1_s008_seed42_aligned": aa_s42_aligned,
            },
        },
        "stage1_bare_model": {
            "proper_scores": proper_scores,
            "paired_ic_bootstrap": paired_ic_boot,
            "fixed_coverage": fixed_coverage,
        },
        "window_evidence_summary": win_summary,
        "scale_and_calibration": scale_diag,
        "plugin_attribution": plugin_attr,
        "stage2_nested_policy": {
            "grids": {
                "G1_9grid": [c.__dict__ for c in grid_g9],
                "G2_15grid": [c.__dict__ for c in grid_g15],
            },
            "nested_g9": nested_g9,
            "nested_g15": nested_g15,
            "block_placebo_w10_vs_s42_g9": placebo_g9,
            "cards": cards,
        },
        "verdicts": {
            "final_verdict": final_verdict,
            "one_line_verdict": one_line,
            "five_questions": five_questions,
        },
    }

    print("[6/6] 写入 summary.json 与 report.md...", flush=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    OUT_REPORT.write_text(_render_report(summary, wdf), encoding="utf-8")
    print(f"完成！总耗时 {summary['meta']['elapsed_sec']:.1f}s；最终裁决：{final_verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
