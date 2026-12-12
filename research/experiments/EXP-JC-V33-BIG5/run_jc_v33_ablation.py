"""五大联赛 JC-V3.3 特征瘦身、冷启动强正则与前 4 轮保护消融脚本。

严格复用 run_jc_v33_big5.py 的 19:00 真早盘底表与评估内核，同分母公平对比：
1. 特征子集：F0_full59（现役 59 特征）/ F1_core24 / F2_slim18 / +平手退盘(≠0→0) / +AB_JC_COLS；
2. 冷启动正则：线性 l2（0.10 / 0.60 / 1.20，热启动求解）+ 树模型强正则（min_child_samples=100, reg_lambda=50, l2_leaf_reg=60）；
3. 轮次保护：全轮 vs 每季前 4 轮停推（team_played_min + 1 >= 5），验证 23/24 冷启动回撤压降与 26/27 泛化表现；
4. 提速策略（严格数值等价）：底表本地缓存、复用 F0 旧基线 OOF、线性 l2 与树模型解耦、线性热启动、LPT 大窗优先调度；支持 --eval-only 复用已落盘 OOF 秒级重算评估。
"""

from __future__ import annotations

import os

# 多进程前锁死底层 BLAS/OpenMP 线程数，防止线程爆炸拖慢并行速度。
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
for _p in (str(EXP_DIR), str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base  # noqa: E402
from model.core.antisym import compute_time_weights  # noqa: E402
from model.core.evaluation import drawdown_curve  # noqa: E402

# ---------------- 顶部路径与核心常量 ----------------
BASE_CACHE_PATH = EXP_DIR / "big5_jc_base_cache.parquet"
OOF_OUT_PATH = EXP_DIR / "jc_v33_ablation_oof.parquet"
REPORT_PATH = EXP_DIR / "JC_V33_ablation_report.md"

DEV_SEASONS = base.DEV_SEASONS
REF_SEASON = base.REF_SEASON
DECAY = base.DECAY
MAX_WORKERS = 8
L2_GRID = (1.20, 0.60, 0.10)  # 从强到弱排序，便于 L-BFGS-B 热启动提速
MIN_ROUND_GUARD = 5

# F1_core24：盘口锚(6) + 24h/6h变盘与跨庄(5) + xG/xGA攻防差(5) + Elo/积分(3) + 赛程疲劳(2) + 滞后伤停/换帅(3)
F1_CORE24_COLS = [
    "line", "hk_odds", "water_edge_eff", "imp_1x2_h_prob", "imp_1x2_d_prob", "gl_line",
    "open_line_shift_abs", "line_move_24h", "line_move_6h", "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff",
    "xg_edge_all", "xga_edge_all", "xg_xga_matchup", "ad_attack_diff", "ad_defense_allow_edge",
    "elo_diff_dir", "elo_win_prob_gap", "pts_gap_dir",
    "rest_days_dir", "games_7d_dir",
    "tm_injury_lag1d_dir", "tm_susp_lag1d_dir", "new_coach_w5_dir",
]

# F2_slim18：在 F1_core24 基础上剔除 6 个高共线/稀疏项，仅保留正交核心信号
F2_SLIM18_COLS = [
    "line", "water_edge_eff", "imp_1x2_h_prob", "imp_1x2_d_prob", "gl_line",
    "open_line_shift_abs", "line_move_24h", "line_move_6h", "pin_vs_b365_prob_diff",
    "xg_edge_all", "xga_edge_all", "ad_attack_diff",
    "elo_diff_dir", "pts_gap_dir",
    "rest_days_dir", "games_7d_dir",
    "tm_injury_lag1d_dir", "new_coach_w5_dir",
]

FLAT_RETREAT_COL = "flat_retreat_0"

_WORKER_DATA: dict = {}


def set_below_normal_priority() -> None:
    """Windows 64 位下显式声明 ctypes 签名后设进程为 BelowNormal，避免卡顿桌面。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def fast_softmax(logits: np.ndarray) -> np.ndarray:
    """手写数值稳定行向 softmax，省去 scipy 包装开销。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=1, keepdims=True)
    return shifted


def add_flat_retreat_feature(df: pd.DataFrame) -> pd.DataFrame:
    """零泄漏构造平手退盘特征（≠0 → 0）：19:00 当前盘口为 0 且开盘以来盘口发生变动。"""
    line = df["line"].to_numpy(dtype=float)
    shift_abs = df["open_line_shift_abs"].to_numpy(dtype=float)
    flag = np.isfinite(line) & np.isfinite(shift_abs) & (np.abs(line) < 1e-6) & (shift_abs > 1e-6)
    df[FLAT_RETREAT_COL] = flag.astype(np.float32)
    return df


def build_feature_specs(ww_cols: list[str], jc_cols: list[str]) -> dict[str, list[str]]:
    """生成消融特征组字典，并执行防泄漏硬断言。"""
    specs = {
        "F0_full59": list(ww_cols),
        "F1_core24": list(F1_CORE24_COLS),
        "F2_slim18": list(F2_SLIM18_COLS),
        "F1_core24_flat": list(F1_CORE24_COLS) + [FLAT_RETREAT_COL],
        "F2_slim18_flat": list(F2_SLIM18_COLS) + [FLAT_RETREAT_COL],
        "F2_slim18_jc_flat": list(F2_SLIM18_COLS) + list(base.AB_JC_COLS) + [FLAT_RETREAT_COL],
    }
    assert len(specs["F0_full59"]) == 59
    assert len(specs["F1_core24"]) == 24
    assert len(specs["F2_slim18"]) == 18
    for name, cols in specs.items():
        assert len(cols) == len(set(cols)), f"{name} 存在重复特征列"
        for c in cols:
            assert not c.startswith(("live_xi", "outcome", "y_", "shift_")), f"疑似泄漏特征: {c}"
            assert c not in {"tm_injury_loss_dir", "tm_fresh_injury_loss_dir", "tm_susp_loss_dir"}, c
    return specs


def load_team_played_min() -> pd.DataFrame:
    """按需只读提取每场比赛赛季内两队最小已赛场次 team_played_min（用于真实前 4 轮停推）。"""
    raw = pd.read_parquet(base.EARLY_DS_PATH, columns=["match_id", "market_key", "side_tag", "team_played_min"])
    ah = raw[(raw["market_key"] == "asian_handicap") & (raw["side_tag"] == "home")][["match_id", "team_played_min"]]
    ah = ah.drop_duplicates("match_id").copy()
    ah["match_id"] = ah["match_id"].astype(np.int64)
    return ah


def load_or_build_base(*, refresh=False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """优先读本地底表缓存（~0.05s），缺失时调用基准脚本构建并落盘缓存。"""
    ww_cols = base.BASE_EARLY_COLS + base.GL_EXTRA_COLS + base.AB_WW_COLS + base.ST_COLS
    jc_cols = ww_cols + base.AB_JC_COLS
    if not refresh and BASE_CACHE_PATH.exists():
        t0 = time.time()
        df = pd.read_parquet(BASE_CACHE_PATH)
        dirty = False
        if FLAT_RETREAT_COL not in df.columns:
            df = add_flat_retreat_feature(df)
            dirty = True
        if "team_played_min" not in df.columns:
            df = df.merge(load_team_played_min(), on="match_id", how="left")
            dirty = True
        if dirty:
            df.to_parquet(BASE_CACHE_PATH, index=False)
        print(f"[复用底表缓存] 场数={len(df):,}, 耗时={time.time()-t0:.2f}s", flush=True)
        return df, ww_cols, jc_cols

    df, ww_cols, jc_cols = base.build_feature_table()
    df = add_flat_retreat_feature(df)
    df = df.merge(load_team_played_min(), on="match_id", how="left")
    df.to_parquet(BASE_CACHE_PATH, index=False)
    return df, ww_cols, jc_cols


def fit_linear_l2_path(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    l2_values: tuple[float, ...] = L2_GRID,
) -> dict[float, np.ndarray]:
    """沿正则路径热启动求解结构化 7 档线性残差（与单次独立求解数值等价，提速 3-5x）。"""
    n, p = X_tr.shape
    w_norm = sw / sw.sum()
    rows = np.arange(n)
    dir_v = base.DIR_VEC
    drw_v = base.DRAW_VEC
    spr_v = base.SPREAD_VEC
    bounds = [(0.6, 1.5), (-0.5, 0.5)] + [(-1.0, 1.0)] * (3 * p)

    x_init = np.zeros(2 + 3 * p, dtype=float)
    x_init[0] = 1.0
    out: dict[float, np.ndarray] = {}

    for l2 in l2_values:
        def loss_and_grad(theta: np.ndarray, _l2: float = l2) -> tuple[float, np.ndarray]:
            tau = theta[0]
            b_draw = theta[1]
            w_dir = theta[2 : 2 + p]
            w_drw = theta[2 + p : 2 + 2 * p]
            w_spr = theta[2 + 2 * p : 2 + 3 * p]

            logits = (
                tau * logp_tr
                + b_draw * drw_v
                + (X_tr @ w_dir)[:, None] * dir_v
                + (X_tr @ w_drw)[:, None] * drw_v
                + (X_tr @ w_spr)[:, None] * spr_v
            )
            probs = fast_softmax(logits)
            nll = -np.sum(w_norm * np.log(np.clip(probs[rows, y_tr], 1e-12, 1.0)))
            reg = 0.5 * _l2 * (np.dot(w_dir, w_dir) + np.dot(w_drw, w_drw) + np.dot(w_spr, w_spr))
            reg += 0.5 * 0.05 * ((tau - 1.0) ** 2 + b_draw ** 2)

            diff = probs
            diff[rows, y_tr] -= 1.0
            wdiff = diff * w_norm[:, None]

            g_tau = np.sum(wdiff * logp_tr) + 0.05 * (tau - 1.0)
            g_bdraw = np.sum(wdiff[:, 3]) + 0.05 * b_draw
            g_wdir = X_tr.T @ (wdiff @ dir_v) + _l2 * w_dir
            g_wdrw = X_tr.T @ wdiff[:, 3] + _l2 * w_drw
            g_wspr = X_tr.T @ (wdiff @ spr_v) + _l2 * w_spr
            return float(nll + reg), np.concatenate(([g_tau, g_bdraw], g_wdir, g_wdrw, g_wspr))

        res = minimize(
            loss_and_grad,
            x_init,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 120, "ftol": 1e-9, "gtol": 1e-6},
        )
        th = res.x
        x_init = th  # 下一档 l2 热启动
        logits_va = (
            th[0] * logp_va
            + th[1] * drw_v
            + (X_va @ th[2 : 2 + p])[:, None] * dir_v
            + (X_va @ th[2 + p : 2 + 2 * p])[:, None] * drw_v
            + (X_va @ th[2 + 2 * p : 2 + 3 * p])[:, None] * spr_v
        )
        out[l2] = fast_softmax(logits_va)
    return out


def fit_lgb_reg(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """收紧正则的浅树 LightGBM 7 档残差（min_child_samples=100, reg_lambda=50）。"""
    import lightgbm as lgb

    dtrain = lgb.Dataset(
        X_tr, label=y_tr, weight=sw, init_score=logp_tr.ravel(order="F"), free_raw_data=False
    )
    params = {
        "objective": "multiclass",
        "num_class": 7,
        "learning_rate": 0.03,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 50.0,
        "reg_alpha": 4.0,
        "seed": seed,
        "num_threads": 1,
        "verbose": -1,
    }
    bst = lgb.train(params, dtrain, num_boost_round=70)
    raw_va = bst.predict(X_va, raw_score=True)
    return fast_softmax(logp_va + raw_va)


def fit_cat_reg(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """收紧正则的浅树 CatBoost 7 档残差（l2_leaf_reg=60，使用默认 border_count=254 严格对齐）。"""
    from catboost import CatBoostClassifier, Pool

    tr_pool = Pool(X_tr, label=y_tr, weight=sw, baseline=logp_tr)
    va_pool = Pool(X_va, baseline=logp_va)
    clf = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=100,
        depth=3,
        learning_rate=0.04,
        l2_leaf_reg=60.0,
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    clf.fit(tr_pool)
    return clf.predict_proba(va_pool)


def init_worker(payload: dict) -> None:
    """多进程 worker 初始化：一次装载紧凑数值矩阵与列索引映射。"""
    set_below_normal_priority()
    _WORKER_DATA.clear()
    _WORKER_DATA.update(payload)


def solve_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray], float]:
    """单销售月严格因果滚动训练：线性按 l2 路径热启动，树模型按特征组只拟合一次再解耦融合。"""
    t0 = time.time()
    d = _WORKER_DATA
    start_ns = pd.Timestamp(f"{wid}-01", tz="UTC").value
    end_ns = (pd.Timestamp(f"{wid}-01", tz="UTC") + pd.offsets.MonthBegin(1)).value

    va_mask = (d["ko_ns"] >= start_ns) & (d["ko_ns"] < end_ns)
    tr_mask = d["ready_ns"] < start_ns
    va_idx = np.flatnonzero(va_mask)
    tr_idx = np.flatnonzero(tr_mask)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}, time.time() - t0

    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    logp_tr = d["logp"][tr_idx]
    logp_va = d["logp"][va_idx]
    y_tr = d["y"][tr_idx]
    ref_round = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_round, decay=DECAY)

    X_all = d["X_all"]
    preds: dict[str, np.ndarray] = {}

    for spec_name, col_idx in d["spec_indices"].items():
        X_tr_raw = X_all[tr_idx][:, col_idx]
        X_va_raw = X_all[va_idx][:, col_idx]
        X_tr_std, X_va_std = base.standardize_train_valid(X_tr_raw, X_va_raw)

        # 线性模型按 l2 路径热启动一次解出 3 档
        lin_map = fit_linear_l2_path(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, L2_GRID)
        # 树模型与 l2 无关，每特征组只拟合一次，再与各档线性零成本融合
        p_lgb = fit_lgb_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
        p_cat = fit_cat_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
        preds[f"{spec_name}_gbdt"] = base.blend_log_probs([p_lgb, p_cat])

        for l2, p_lin in lin_map.items():
            l2_tag = f"l2_{int(round(l2 * 100)):03d}"
            preds[f"{spec_name}_lin_{l2_tag}"] = p_lin
            preds[f"{spec_name}_ens_{l2_tag}"] = base.blend_log_probs([p_lin, p_lgb, p_cat])

    return wid, va_idx, preds, time.time() - t0


def longest_losing_bets(hits: np.ndarray) -> int:
    """计算逐单最长连黑（连续未命中票数）。"""
    max_ls = 0
    cur = 0
    for h in hits:
        if not h:
            cur += 1
            if cur > max_ls:
                max_ls = cur
        else:
            cur = 0
    return max_ls


def apply_round_guard(frame: pd.DataFrame, min_round: int) -> pd.DataFrame:
    """按赛季内真实轮次（team_played_min + 1 >= min_round）执行前 N 轮保护过滤，与生产 predict_daily 同源。"""
    if min_round <= 1:
        return frame
    if "team_played_min" not in frame.columns:
        raise ValueError("缺少 team_played_min，无法执行赛季前 4 轮停推保护")
    played = pd.to_numeric(frame["team_played_min"], errors="coerce")
    match_round = played + 1.0
    return frame.loc[match_round.ge(float(min_round))].reset_index(drop=True)


def eval_parlay_model(
    jc_frame: pd.DataFrame,
    model_col: str,
    lh_col: str,
    la_col: str,
    days_df: pd.DataFrame,
    round_tag: str,
) -> list[dict]:
    """评估主任 2 串 1 固定基准档与 Dev 优选档，同时输出最长连黑单与最长连亏日。"""
    legs_df = base.build_legs_no_single_draw(jc_frame, model_col, lh_col, la_col)
    books = base.tk.pair_days(legs_df)

    # 1. 固定先验对照档（零网格过拟合）
    fixed_specs = [
        ("固定基准(p≥0.35,EV≥-0.06,cap1)", {"p_min": 0.35, "ev_min": -0.06, "ticket_odds_min": 1.80, "ticket_odds_max": np.inf, "cap": 1, "ranking": "score"}),
        ("固定高赔(p≥0.32,EV≥-0.02,cap2)", {"p_min": 0.32, "ev_min": -0.02, "ticket_odds_min": 2.20, "ticket_odds_max": 3.20, "cap": 2, "ranking": "ev"}),
    ]

    # 2. Dev 网格优选两档（严格仅用 Dev 选档，冻结外推 26/27）
    grid_rows = [
        {"p_min": p_min, "ev_min": ev_min, "ticket_odds_min": o_lo, "ticket_odds_max": o_hi, "cap": cap, "ranking": rank}
        for p_min in (0.32, 0.35, 0.38, 0.40, 0.42)
        for ev_min in (-0.10, -0.08, -0.06, -0.04, -0.02, 0.00)
        for o_lo, o_hi in ((1.80, 2.60), (2.00, 2.70), (2.20, 3.20), (2.40, 3.50), (1.80, 3.50))
        for cap in (1, 2)
        for rank in ("score", "ev", "p_hit")
    ]
    rules_all = pd.DataFrame(grid_rows)
    dev_days = days_df[days_df["season"].isin(DEV_SEASONS)]
    dev_weeks = max(int(dev_days["week"].nunique()), 1)
    dev_books = {dt: df for dt, df in books.items() if df["season"].iloc[0] in DEV_SEASONS}

    best_by_tier: dict[str, dict] = {}
    for rank, r_sub in rules_all.groupby("ranking", sort=False):
        r_sub = r_sub.reset_index(drop=True)
        n_rules = len(r_sub)
        bets = np.zeros(n_rules, dtype=int)
        hits = np.zeros(n_rules, dtype=int)
        sum_o = np.zeros(n_rules, dtype=float)
        sum_p = np.zeros(n_rules, dtype=float)
        for pairs in dev_books.values():
            mask = base.tk.pick_grid(pairs, r_sub, rank)
            bets += mask.sum(axis=1)
            hits += mask @ pairs["hit"].to_numpy(dtype=int)
            sum_o += mask @ pairs["odds"].to_numpy(dtype=float)
            sum_p += mask @ pairs["profit"].to_numpy(dtype=float)
        r_sub = r_sub.assign(
            bets=bets,
            bpw=bets / dev_weeks,
            hit_rate=np.where(bets > 0, hits / np.maximum(bets, 1), np.nan),
            avg_odds=np.where(bets > 0, sum_o / np.maximum(bets, 1), np.nan),
            roi=np.where(bets > 0, sum_p / np.maximum(bets, 1), np.nan),
        )
        for tname, h_lo, h_hi, o_lo, o_hi in (
            ("Dev优选·偏稳价值", 0.42, 0.50, 2.20, 2.60),
            ("Dev优选·高赔价值", 0.38, 0.44, 2.60, 3.20),
        ):
            elig = r_sub[
                (r_sub["bpw"] >= 0.50)
                & (r_sub["hit_rate"].between(h_lo, h_hi))
                & (r_sub["avg_odds"].between(o_lo, o_hi))
            ]
            if len(elig) == 0:
                continue
            cand = elig.sort_values(["roi", "bets"], ascending=[False, False]).iloc[0]
            prev = best_by_tier.get(tname)
            if prev is None or cand["roi"] > prev["roi"]:
                best_by_tier[tname] = cand.to_dict()

    all_specs: list[tuple[str, dict | None]] = list(fixed_specs)
    for tname in ("Dev优选·偏稳价值", "Dev优选·高赔价值"):
        cand = best_by_tier.get(tname)
        if cand is None:
            all_specs.append((f"{tname}(无合格档)", None))
        else:
            rule = {k: cand[k] for k in ("p_min", "ev_min", "ticket_odds_min", "ticket_odds_max", "cap", "ranking")}
            rule["cap"] = int(rule["cap"])
            tag = f"{tname}[p≥{rule['p_min']:.2f},EV≥{rule['ev_min']:.2f},cap{rule['cap']}]"
            all_specs.append((tag, rule))

    rows: list[dict] = []
    for label, rule in all_specs:
        if rule is None:
            for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
                rows.append({
                    "model": model_col, "round_tag": round_tag, "tier": label, "scope": scope,
                    "bets": 0, "bets_per_week": 0.0, "hit_rate": np.nan, "average_odds": np.nan,
                    "roi": np.nan, "profit": 0.0, "max_daily_drawdown": 0.0,
                    "longest_losing_bets": 0, "longest_losing_days": 0,
                })
            continue
        ledger = base.tk.portfolio(books, rule)
        for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
            sub = ledger[base.tk.scope_mask(ledger["season"], scope)] if len(ledger) else ledger
            dsub = days_df[base.tk.scope_mask(days_df["season"], scope)]
            m = base.tk.ticket_metrics(sub, dsub)
            m["longest_losing_days"] = int(m.pop("longest_losing_streak"))
            m["longest_losing_bets"] = longest_losing_bets(sub["hit"].to_numpy(dtype=bool)) if len(sub) else 0
            m.update({"model": model_col, "round_tag": round_tag, "tier": label, "scope": scope})
            rows.append(m)
    return rows


def eval_ww_1x2_full(frame: pd.DataFrame, model_cols: list[str], active_weeks_map: dict[str, int]) -> list[dict]:
    """评估 ww 外盘 19:00 胜/客胜稳胆池，补齐纯 unit、实水 PnL/回撤、最长连黑单与最长连亏日。"""
    bh = frame["b365_1900_h"].to_numpy(dtype=float)
    ba = frame["b365_1900_a"].to_numpy(dtype=float)
    gd = frame["gd"].to_numpy(dtype=int)
    # 按北京时间 12:00 切销售日
    bjt = pd.to_datetime(frame["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = frame["season_short"].to_numpy()

    out = []
    for o_lo, o_hi, ev_min in ((1.50, 1.85, 0.00), (1.55, 1.85, 0.00)):
        band = f"{o_lo:.2f}-{o_hi:.2f}|EV>{ev_min:.2f}"
        for mcol in model_cols:
            p7 = np.stack(frame[mcol].to_numpy())
            ph, pa = p7[:, 4:].sum(axis=1), p7[:, :3].sum(axis=1)
            ev_h = np.where((bh >= o_lo) & (bh <= o_hi), ph * bh - 1.0, -9.0)
            ev_a = np.where((ba >= o_lo) & (ba <= o_hi), pa * ba - 1.0, -9.0)
            pick_h = ev_h >= ev_a
            bev = np.maximum(ev_h, ev_a)
            osel = np.where(pick_h, bh, ba)
            won = np.where(pick_h, gd > 0, gd < 0).astype(bool)
            unit = np.where(won, 1.0, -1.0)
            pnl = np.where(won, osel - 1.0, -1.0)
            sel = bev > ev_min

            for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
                smask = np.isin(seasons, DEV_SEASONS) if scope == "Dev" else (seasons == scope)
                mk = sel & smask
                n = int(mk.sum())
                weeks = max(active_weeks_map.get(scope, 1), 1)
                if n == 0:
                    out.append({
                        "band": band, "model": mcol, "scope": scope, "bets": 0, "bpw": 0.0,
                        "hit_rate": np.nan, "avg_odds": np.nan, "unit_sum": 0.0, "unit_dd": 0.0,
                        "pnl_sum": 0.0, "pnl_dd": 0.0, "roi": np.nan, "max_ls_bets": 0, "max_ls_days": 0,
                    })
                    continue
                sub_df = pd.DataFrame({"d": sales_date[mk], "u": unit[mk], "p": pnl[mk], "w": won[mk]})
                daily_u = sub_df.groupby("d", sort=True)["u"].sum().to_numpy(dtype=float)
                daily_p = sub_df.groupby("d", sort=True)["p"].sum().to_numpy(dtype=float)
                breaks = np.r_[-1, np.flatnonzero(daily_p >= -1e-12), len(daily_p)]
                out.append({
                    "band": band, "model": mcol, "scope": scope, "bets": n, "bpw": n / weeks,
                    "hit_rate": float(won[mk].mean()), "avg_odds": float(osel[mk].mean()),
                    "unit_sum": float(unit[mk].sum()), "unit_dd": float(drawdown_curve(daily_u).max(initial=0.0)),
                    "pnl_sum": float(pnl[mk].sum()), "pnl_dd": float(drawdown_curve(daily_p).max(initial=0.0)),
                    "roi": float(pnl[mk].mean()),
                    "max_ls_bets": longest_losing_bets(won[mk]),
                    "max_ls_days": int((np.diff(breaks) - 1).max(initial=0)),
                })
    return out


def fmt_pct(v: float, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100:+.2f}%" if signed else f"{v * 100:.1f}%"


def write_report(
    prob_df: pd.DataFrame,
    parlay_df: pd.DataFrame,
    ww_df: pd.DataFrame,
    selected_models: list[str],
    meta: dict,
) -> None:
    """按 docs/模型评估与实验规范.md 输出零括号混排单行横表 + 分季明细报告。"""
    lines = [
        "# EXP-JC-V33-BIG5：五大联赛特征瘦身与冷启动正则消融报告",
        "",
        "## 一、方案差异与运行摘要",
        "",
        "- 特征对照：`F0_full59`（现役 59 特征基准）、`F1_core24`（盘口锚/变盘/xG-xGA/Elo/赛程/滞后伤停换帅 24 特征）、`F2_slim18`（再剔除 6 项高共线特征的 18 特征）、`+flat`（增加平手退盘 `≠0→0` 特征）、`+jc`（增加 4 项主任赔率差特征）。",
        "- 正则对照：线性 `l2` 从 `0.10` 收紧到 `0.60 / 1.20`；树模型统一收紧到 `min_child_samples=100`、`reg_lambda=50`、`l2_leaf_reg=60`（对比旧基线 `F0_old` 的 `60/25/35`）。",
        "- 轮次保护对照：在主任 `2 串 1` 评估层并列对比 `全轮` 与 `R5+`（每季前 4 轮停推，`team_played_min + 1 >= 5`）。",
        f"- 样本与耗时：共同五大主任对齐 **{meta['n_common']:,}** 场（Dev {meta['n_common_dev']:,} / `26/27` {meta['n_common_oos']:,}），全量五大 ww 稳胆 **{meta['n_ww_eval']:,}** 场；36 窗并行训练耗时 **{meta['train_sec']:.1f}s**，总耗时 **{meta['total_sec']:.1f}s**。",
        "",
        "## 二、概率精度全景（共同五大，按 Dev 7 档 LogLoss 排序，越低越好）",
        "",
        "| 模型 | Dev 7档 LogLoss | Dev 1X2 LogLoss | Dev 7档 Brier | 26/27 7档 LogLoss | 26/27 1X2 LogLoss | 26/27 7档 Brier |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    dev_p = prob_df[prob_df["scope"] == "Dev"].set_index("model")
    oos_p = prob_df[prob_df["scope"] == REF_SEASON].set_index("model")
    order = dev_p.sort_values("ll7").index.tolist()
    best_dev_ll7 = dev_p["ll7"].min()
    best_oos_ll7 = oos_p["ll7"].min()
    for m in order:
        d, o = dev_p.loc[m], oos_p.loc[m]
        d_ll7 = f"**{d['ll7']:.5f}**" if abs(d["ll7"] - best_dev_ll7) < 1e-9 else f"{d['ll7']:.5f}"
        o_ll7 = f"**{o['ll7']:.5f}**" if abs(o["ll7"] - best_oos_ll7) < 1e-9 else f"{o['ll7']:.5f}"
        lines.append(
            f"| {m} | {d_ll7} | {d['ll3']:.5f} | {d['brier7']:.5f} | {o_ll7} | {o['ll3']:.5f} | {o['brier7']:.5f} |"
        )

    lines += [
        "",
        "## 三、主任 2 串 1 主对比（单腿 ≥ 1.25、总赔 ≥ 1.80、无单平，Dev 主体 + 26/27 右侧单列）",
        "",
        "| 模型 | 轮次 | 档位 | Dev 注数 | Dev 周均 | Dev 命中 | Dev 均赔 | Dev 实水 PnL | Dev 日回撤 | Dev ROI | Dev 最长连黑单 | Dev 最长连亏日 | 26/27 注数 | 26/27 实水 PnL |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (m, rtag, tier), g in parlay_df.groupby(["model", "round_tag", "tier"], sort=False):
        d = g[g["scope"] == "Dev"].iloc[0]
        o = g[g["scope"] == REF_SEASON].iloc[0]
        if d["bets"] == 0:
            lines.append(f"| {m} | {rtag} | {tier} | 0 | 0.00 | — | — | +0.00 | 0.00 | — | 0 | 0 | {int(o['bets'])} | {o['profit']:+.2f} |")
        else:
            lines.append(
                f"| {m} | {rtag} | {tier} | {int(d['bets'])} | {d['bets_per_week']:.2f} | "
                f"{fmt_pct(d['hit_rate'])} | {d['average_odds']:.2f} | {d['profit']:+.2f} | "
                f"{d['max_daily_drawdown']:.2f} | {fmt_pct(d['roi'], True)} | "
                f"{int(d['longest_losing_bets'])} | {int(d['longest_losing_days'])} | "
                f"{int(o['bets'])} | {o['profit']:+.2f} |"
            )

    # 分季逐年明细（无括号混排：每行一个模型×档位，展示四季净利 u 与 ROI）
    lines += [
        "",
        "### 3.1 主任 2 串 1 固定基准档分季逐年明细（`R5+` vs `全轮` 核查 `23/24` 冷启动）",
        "",
        "| 模型 | 轮次 | 23/24 注数 | 23/24 PnL | 23/24 日回撤 | 24/25 注数 | 24/25 PnL | 25/26 注数 | 25/26 PnL | 26/27 注数 | 26/27 PnL |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    base_p = parlay_df[parlay_df["tier"].str.startswith("固定基准")]
    for (m, rtag), g in base_p.groupby(["model", "round_tag"], sort=False):
        by_s = {r["scope"]: r for _, r in g.iterrows()}
        s23, s24, s25, s26 = by_s["23/24"], by_s["24/25"], by_s["25/26"], by_s["26/27"]
        lines.append(
            f"| {m} | {rtag} | {int(s23['bets'])} | {s23['profit']:+.2f} | {s23['max_daily_drawdown']:.2f} | "
            f"{int(s24['bets'])} | {s24['profit']:+.2f} | {int(s25['bets'])} | {s25['profit']:+.2f} | "
            f"{int(s26['bets'])} | {s26['profit']:+.2f} |"
        )

    lines += [
        "",
        "## 四、ww 外盘 19:00 胜平负稳胆池（全量五大，只买主/客胜，R5+ 保护）",
        "",
        "| 区间 | 模型 | Dev 注数 | Dev 周均 | Dev 胜率 | Dev 均赔 | Dev 纯 unit | Dev 纯 unit 回撤 | Dev 实水 PnL | Dev 实水回撤 | Dev ROI | Dev 最长连黑单 | Dev 最长连亏日 | 26/27 纯 unit | 26/27 实水 PnL |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (band, m), g in ww_df.groupby(["band", "model"], sort=False):
        d = g[g["scope"] == "Dev"].iloc[0]
        o = g[g["scope"] == REF_SEASON].iloc[0]
        if d["bets"] == 0:
            lines.append(f"| {band} | {m} | 0 | 0.00 | — | — | +0.0 | 0.0 | +0.00 | 0.00 | — | 0 | 0 | {o['unit_sum']:+.1f} | {o['pnl_sum']:+.2f} |")
        else:
            lines.append(
                f"| {band} | {m} | {int(d['bets'])} | {d['bpw']:.2f} | {fmt_pct(d['hit_rate'])} | {d['avg_odds']:.2f} | "
                f"{d['unit_sum']:+.1f} | {d['unit_dd']:.1f} | {d['pnl_sum']:+.2f} | {d['pnl_dd']:.2f} | "
                f"{fmt_pct(d['roi'], True)} | {int(d['max_ls_bets'])} | {int(d['max_ls_days'])} | "
                f"{o['unit_sum']:+.1f} | {o['pnl_sum']:+.2f} |"
            )

    # ww 稳胆 1.50-1.85 分季明细
    lines += [
        "",
        "### 4.1 ww 胜平负稳胆（1.50-1.85, EV>0, R5+）分季逐年明细",
        "",
        "| 模型 | 23/24 注数 | 23/24 实水 PnL | 24/25 注数 | 24/25 实水 PnL | 25/26 注数 | 25/26 实水 PnL | 26/27 注数 | 26/27 实水 PnL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ww_150 = ww_df[ww_df["band"] == "1.50-1.85|EV>0.00"]
    for m, g in ww_150.groupby("model", sort=False):
        by_s = {r["scope"]: r for _, r in g.iterrows()}
        s23, s24, s25, s26 = by_s["23/24"], by_s["24/25"], by_s["25/26"], by_s["26/27"]
        lines.append(
            f"| {m} | {int(s23['bets'])} | {s23['pnl_sum']:+.2f} | {int(s24['bets'])} | {s24['pnl_sum']:+.2f} | "
            f"{int(s25['bets'])} | {s25['pnl_sum']:+.2f} | {int(s26['bets'])} | {s26['pnl_sum']:+.2f} |"
        )

    # 五、各季有效场次与出单率漂移核查（规范第 2.5 节强制必附）
    lines += [
        "",
        "## 五、各季有效场次与出单率漂移核查（`R5+` 固定基准档）",
        "",
        "| 模型 | 23/24 有效场 | 23/24 出单 | 23/24 出单率 | 24/25 有效场 | 24/25 出单 | 24/25 出单率 | 25/26 有效场 | 25/26 出单 | 25/26 出单率 | 26/27 有效场 | 26/27 出单 | 26/27 出单率 | 漂移告警 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    r5_counts = meta["r5_counts"]
    r5_base = parlay_df[(parlay_df["round_tag"] == "R5+") & (parlay_df["tier"].str.startswith("固定基准"))]
    for m, g in r5_base.groupby("model", sort=False):
        by_s = {r["scope"]: int(r["bets"]) for _, r in g.iterrows()}
        rates = {s: (by_s[s] / max(r5_counts.get(s, 1), 1)) for s in (*DEV_SEASONS, REF_SEASON)}
        dev_avg_rate = float(np.mean([rates[s] for s in DEV_SEASONS]))
        oos_rate = rates[REF_SEASON]
        if dev_avg_rate > 0 and oos_rate < dev_avg_rate * 0.5:
            warn = "下滑超50%"
        elif dev_avg_rate > 0 and oos_rate > dev_avg_rate * 1.5:
            warn = "上浮超50%"
        else:
            warn = "正常"
        lines.append(
            f"| {m} | {r5_counts['23/24']} | {by_s['23/24']} | {rates['23/24']*100:.2f}% | "
            f"{r5_counts['24/25']} | {by_s['24/25']} | {rates['24/25']*100:.2f}% | "
            f"{r5_counts['25/26']} | {by_s['25/26']} | {rates['25/26']*100:.2f}% | "
            f"{r5_counts['26/27']} | {by_s['26/27']} | {rates['26/27']*100:.2f}% | {warn} |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[报告已写入] {REPORT_PATH}", flush=True)


def run_all(smoke: bool = False, eval_only: bool = False) -> None:
    set_below_normal_priority()
    t_start = time.time()
    df, ww_cols, jc_cols = load_or_build_base()
    specs = build_feature_specs(ww_cols, jc_cols)

    model_names: list[str] = []
    for spec_name in specs:
        model_names.append(f"{spec_name}_gbdt")
        for l2 in L2_GRID:
            l2_tag = f"l2_{int(round(l2 * 100)):03d}"
            model_names.append(f"{spec_name}_lin_{l2_tag}")
            model_names.append(f"{spec_name}_ens_{l2_tag}")

    eval_mask = df["season_short"].isin((*DEV_SEASONS, REF_SEASON))

    if eval_only and OOF_OUT_PATH.exists():
        # 直接复用已落盘 OOF 秒级重算下游评估与报告，零重训
        train_sec = 0.0
        ww_eval = pd.read_parquet(OOF_OUT_PATH)
        ww_eval["match_id"] = ww_eval["match_id"].astype(np.int64)
        extra_cols = [c for c in ("team_played_min", "prior_lh", "prior_la") if c not in ww_eval.columns]
        if extra_cols:
            ww_eval = ww_eval.merge(df[["match_id", *extra_cols]].drop_duplicates("match_id"), on="match_id", how="left")
        print(f"[复用消融 OOF] 场数={len(ww_eval):,}, 模型数={len(model_names)}, 跳过训练直接重算评估...", flush=True)
    else:
        # 将所有消融用到的唯一特征打包成一份紧凑 float32 矩阵，worker 按列索引切片（零重复复制）
        all_feat_cols = list(dict.fromkeys(c for cols in specs.values() for c in cols))
        col_to_idx = {c: i for i, c in enumerate(all_feat_cols)}
        spec_indices = {name: np.array([col_to_idx[c] for c in cols], dtype=np.int32) for name, cols in specs.items()}

        prior7 = df[[f"prior_{j}" for j in range(7)]].to_numpy(dtype=float)
        payload = {
            "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
            "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
            "rel_round": df["rel_round"].to_numpy(dtype=float),
            "logp": np.log(np.clip(prior7, 1e-12, 1.0)),
            "y": df["label7"].to_numpy(dtype=int),
            "X_all": df[all_feat_cols].to_numpy(dtype=np.float32),
            "spec_indices": spec_indices,
        }

        windows = sorted(df.loc[eval_mask, "window"].unique().tolist(), reverse=True)  # LPT：最新最大训练窗优先
        if smoke:
            windows = [windows[0]]
            print(f"[单窗试跑] 仅运行窗口 {windows[0]}（共 {len(specs)} 特征组 × {len(L2_GRID)} 档 l2）", flush=True)

        oof_store = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}

        t_train = time.time()
        if smoke:
            init_worker(payload)
            wid, va_idx, preds, sec = solve_window(windows[0])
            for m, arr in preds.items():
                oof_store[m][va_idx] = arr
            print(f"[单窗完成] {wid}: n={len(va_idx)}, 耗时={sec:.2f}s", flush=True)
            p_met = base.eval_prob_metrics(prior7[va_idx], df["gd"].to_numpy()[va_idx])
            print(f"  {'Prior_1900':26s}: LL7={p_met['ll7']:.5f} LL3={p_met['ll3']:.5f} Brier7={p_met['brier7']:.5f}", flush=True)
            for m in ("F0_full59_ens_l2_060", "F1_core24_ens_l2_060", "F2_slim18_ens_l2_060", "F2_slim18_flat_ens_l2_060"):
                met = base.eval_prob_metrics(oof_store[m][va_idx], df["gd"].to_numpy()[va_idx])
                print(f"  {m:26s}: LL7={met['ll7']:.5f} LL3={met['ll3']:.5f} Brier7={met['brier7']:.5f}", flush=True)
            return

        total_w = len(windows)
        done_w = 0
        print(f"[开始并行消融] 共 {total_w} 个月窗，{len(specs)} 特征组，{MAX_WORKERS} 进程 LPT 并行...", flush=True)
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker, initargs=(payload,)) as ex:
            futs = {ex.submit(solve_window, w): w for w in windows}
            for fut in as_completed(futs):
                wid, va_idx, preds, sec = fut.result()
                for m, arr in preds.items():
                    oof_store[m][va_idx] = arr
                done_w += 1
                if done_w % 6 == 0 or done_w == total_w:
                    elapsed = time.time() - t_train
                    eta = elapsed / done_w * (total_w - done_w)
                    print(f"[{done_w}/{total_w}] 窗口 {wid} ({sec:.1f}s) | 累计 {elapsed:.1f}s | 预计剩余 {eta:.1f}s", flush=True)
        train_sec = time.time() - t_train

        df["Prior_1900"] = list(prior7)
        for m in model_names:
            df[m] = list(oof_store[m])
        has_oof = np.isfinite(oof_store[model_names[0]]).all(axis=1)
        ww_eval = df.loc[has_oof & eval_mask].copy().reset_index(drop=True)

        # 复用已有 F0 旧基线 OOF（E0 零误差复用，无需重训）
        old_oof = pd.read_parquet(base.OOF_OUT_PATH, columns=["match_id", "J33_lin", "J33_ens"])
        old_oof = old_oof.rename(columns={"J33_lin": "F0_old_lin", "J33_ens": "F0_old_ens"})
        ww_eval = ww_eval.merge(old_oof, on="match_id", how="left")

        # 保存消融 OOF（含 team_played_min / prior_lh / prior_la）供后续 M2 扩池或 --eval-only 直接复用
        ww_eval[["match_id", "season_short", "kickoff_utc", "rel_round", "team_played_min", "gd",
                 "b365_1900_h", "b365_1900_d", "b365_1900_a", "prior_lh", "prior_la",
                 "Prior_1900", "F0_old_lin", "F0_old_ens", *model_names]].to_parquet(OOF_OUT_PATH, index=False)

    # 与 v31 主任真早盘表严格对齐
    v31 = pd.read_parquet(base.V31_OOF_PATH)
    v31["main_fixture_id"] = v31["main_fixture_id"].astype(np.int64)
    jc = v31.merge(
        ww_eval[["match_id", "rel_round", "team_played_min", "gd", "b365_1900_h", "b365_1900_d", "b365_1900_a",
                 "prior_lh", "prior_la", "Prior_1900", "F0_old_lin", "F0_old_ens", *model_names]],
        left_on="main_fixture_id",
        right_on="match_id",
        how="inner",
        suffixes=("", "_ww"),
    )
    jc["season_short"] = jc["season"].map(base.norm_season)
    jc["v31_M2_ww"] = jc["M2_ww"]

    # 1. 全量模型概率精度对照
    all_eval_models = ["Prior_1900", "v31_M2_ww", "F0_old_lin", "F0_old_ens", *model_names]
    prob_rows = []
    for mcol in all_eval_models:
        p7 = np.stack(jc[mcol].to_numpy())
        for scope in ("Dev", REF_SEASON):
            mask = jc["season_short"].isin(DEV_SEASONS) if scope == "Dev" else jc["season_short"].eq(REF_SEASON)
            met = base.eval_prob_metrics(p7[mask.to_numpy()], jc.loc[mask, "gd"].to_numpy())
            met.update({"model": mcol, "scope": scope})
            prob_rows.append(met)
    prob_df = pd.DataFrame(prob_rows)

    # 严格仅按 Dev 7 档 LogLoss 自动挑出每个特征组最优代表 + 基线进入下游交易评估（绝不用 26/27 挑模型）
    dev_rank = prob_df[prob_df["scope"] == "Dev"].set_index("model")["ll7"]
    selected_models = ["v31_M2_ww", "F0_old_ens"]
    for spec_name in specs:
        cands = [m for m in model_names if m.startswith(f"{spec_name}_ens_")]
        best_ens = min(cands, key=lambda x: dev_rank[x])
        selected_models.append(best_ens)
        lin_cands = [m for m in model_names if m.startswith(f"{spec_name}_lin_")]
        best_lin = min(lin_cands, key=lambda x: dev_rank[x])
        if spec_name in ("F1_core24", "F2_slim18", "F2_slim18_flat"):
            selected_models.append(best_lin)
    selected_models = list(dict.fromkeys(selected_models))

    # 2. 主任 2 串 1 对照（全轮 vs 真实 R5+，固定活跃销售周分母）
    days_all = jc[["decision_date", "season"]].drop_duplicates().copy()
    iso_all = pd.to_datetime(days_all["decision_date"]).dt.isocalendar()
    days_all["week"] = iso_all.year.astype(str) + "-" + iso_all.week.astype(str).str.zfill(2)

    jc_r5 = apply_round_guard(jc, MIN_ROUND_GUARD)
    r5_counts = {s: int(jc_r5["season_short"].eq(s).sum()) for s in (*DEV_SEASONS, REF_SEASON)}
    parlay_rows: list[dict] = []
    for rtag, frame_use in (("全轮", jc), ("R5+", jc_r5)):
        for mcol in selected_models:
            lh_c = "lh" if mcol.startswith("v31_") else "prior_lh"
            la_c = "la" if mcol.startswith("v31_") else "prior_la"
            parlay_rows.extend(eval_parlay_model(frame_use, mcol, lh_c, la_c, days_all, rtag))
    parlay_df = pd.DataFrame(parlay_rows)

    # 3. ww 外盘 19:00 胜平负稳胆池（全量五大真实 R5+，固定活跃销售周分母）
    ww_r5 = apply_round_guard(ww_eval, MIN_ROUND_GUARD)
    bjt_all = pd.to_datetime(ww_eval["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sdate_all = bjt_all - pd.Timedelta(hours=12)
    iso_ww = sdate_all.dt.isocalendar()
    ww_week = iso_ww.year.astype(str) + "-" + iso_ww.week.astype(str).str.zfill(2)
    active_weeks_map = {
        "Dev": int(ww_week[ww_eval["season_short"].isin(DEV_SEASONS)].nunique()),
        REF_SEASON: int(ww_week[ww_eval["season_short"].eq(REF_SEASON)].nunique()),
    }
    for s in DEV_SEASONS:
        active_weeks_map[s] = int(ww_week[ww_eval["season_short"].eq(s)].nunique())

    ww_models = ["F0_old_lin", "F0_old_ens"] + [m for m in selected_models if m != "v31_M2_ww"]
    ww_models = list(dict.fromkeys(ww_models))
    ww_df = pd.DataFrame(eval_ww_1x2_full(ww_r5, ww_models, active_weeks_map))

    meta = {
        "n_common": len(jc),
        "n_common_dev": int(jc["season_short"].isin(DEV_SEASONS).sum()),
        "n_common_oos": int(jc["season_short"].eq(REF_SEASON).sum()),
        "n_ww_eval": len(ww_eval),
        "r5_counts": r5_counts,
        "train_sec": train_sec,
        "total_sec": time.time() - t_start,
    }
    write_report(prob_df, parlay_df, ww_df, selected_models, meta)
    print(f"[全部完成] 训练 {train_sec:.1f}s | 总耗时 {meta['total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    run_all(smoke=("--smoke" in sys.argv), eval_only=("--eval-only" in sys.argv))
