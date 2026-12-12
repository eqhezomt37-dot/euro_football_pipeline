"""五大联赛 JC-V3.3（7 档净胜球残差集成）快速打擂评估脚本。

严格复用现役 V3.3 因果早盘特征缓存与 19:00 真实赛前赔率，对比老基线 v31 M2_ww：
1. 概率精度：7 档 LogLoss / 1X2 LogLoss / Brier；
2. 主任 2 串 1：单腿 >= 1.25、总赔 >= 1.80，彻底剔除单平（保留胜/让胜让负/双平）；
3. ww 外盘胜平负稳胆池：19:00 真实 Bet365 欧赔 1.50-1.85 / 1.55-1.85（只看胜/客胜）。
"""

from __future__ import annotations

import os

# 多进程前锁死底层 BLAS/OpenMP 线程数，防止线程爆炸拖慢并行速度。
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[3]
CODE_DIR = ROOT / "code"
for _p in (str(ROOT), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
JC32_DIR = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO"
if str(JC32_DIR) not in sys.path:
    sys.path.insert(0, str(JC32_DIR))

from core.common import open_readonly_db
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve
import margin_model as mm
import tickets as tk

# ---------------- 顶部路径与核心常量 ----------------
EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "model" / "artifacts" / "datasets"
EARLY_DS_PATH = DATA_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_AB_PATH = DATA_DIR / "big5_v32_early1900_ablation_cols.parquet"
EARLY_ST_PATH = DATA_DIR / "big5_v32_s_tier_early_cols.parquet"
V31_OOF_PATH = ROOT / "research" / "experiments" / "EXP-JC-v31" / "outputs" / "oof_probs.parquet"
MAIN_DB_PATH = ROOT / "data" / "europe_football.sqlite3"
REPORT_PATH = EXP_DIR / "JC_V33_big5_report.md"
OOF_OUT_PATH = EXP_DIR / "jc_v33_big5_oof.parquet"

DECAY = 0.991
MATURITY_MIN = 150
LEG_MIN_ODDS = 1.25
TICKET_MIN_ODDS = 1.80
DEV_SEASONS = ("23/24", "24/25", "25/26")
REF_SEASON = "26/27"
MAX_WORKERS = 8

# 7 档净胜球结构基底：[-3, -2, -1, 0, +1, +2, +3]
DIR_VEC = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=float) / 3.0
DRAW_VEC = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
# 离散度基底：正值偏向分差拉大（大胜/大负），负值偏向焦灼（平局/1 球小胜，直接刻画双平）
SPREAD_VEC = np.array([1.0, 0.35, -0.45, -0.80, -0.45, 0.35, 1.0], dtype=float)

# 严格 19:00 早盘零泄漏特征（禁用 live_xi_* 与未滞后伤停，只保留 lag1d）
BASE_EARLY_COLS = [
    "line", "hk_odds", "opp_hk_odds", "water_edge_eff", "mkt_water_skew",
    "open_bm_spread", "open_line_shift_abs", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    "season_win_bayes", "ha_win_bayes", "ewm_unit_mean", "r3_unit_mean", "r5_unit_mean",
    "trend_unit", "margin_mean", "margin_sharpe", "sos_edge_all",
    "xg_edge_all", "xg_edge_r5", "luck_overperf", "ppda_edge", "field_tilt_edge",
    "box_touches_edge", "ev11_rate_edge", "ev11_r5_edge",
    "pts_gap_dir", "rank_diff_dir", "relegation_pressure_dir", "euro_race_dir",
    "rest_days_dir", "games_7d_dir", "games_14d_dir", "sandwich_euro_dir",
    "fifa_callups_dir", "new_coach_w5_dir", "continuity_w_dir",
    "tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir",
]
AB_WW_COLS = [
    "luck_overperf_goal", "xga_edge_all", "xg_xga_matchup", "sos_edge_loo",
    "line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h",
    "elo_mean", "elo_diff_dir", "elo_win_prob_gap",
]
AB_JC_COLS = ["jc_had_home_prob", "jc_had_draw_prob", "jc_had_away_prob", "jc_ww_home_gap"]
ST_COLS = [
    "pin_vs_b365_prob_diff", "pin_vs_b365_line_diff",
    "ad_attack_diff", "ad_defense_allow_edge", "state_adj_event_edge",
]
GL_EXTRA_COLS = ["gl_line", "gl_hk_odds"]

# 主任可选腿型：彻底去掉单平（had_d / hhad_d），仅保留胜、客胜、让胜、让负、双平
NO_SINGLE_DRAW_IDX = (0, 2, 3, 5, 6)
NO_SINGLE_DRAW_OPTIONS = ("had_h", "had_a", "hhad_h", "hhad_a", "double_draw")
NO_SINGLE_DRAW_TYPES = ("HAD", "HAD", "HHAD", "HHAD", "双平")

_WORKER_DATA: dict = {}


def set_below_normal_priority() -> None:
    """Windows 下将进程优先级调为 BelowNormal，避免满载卡顿桌面。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
    except Exception:
        pass


def norm_season(s: str) -> str:
    """将 '2023-24' 统一为 '23/24' 便于与 v31 主任表对齐。"""
    s = str(s).strip()
    if len(s) == 7 and "-" in s:
        return f"{s[2:4]}/{s[5:7]}"
    return s


def extract_1900_bet365_1x2(match_ids: np.ndarray, cutoff_utc: pd.Series, kickoff_utc: pd.Series) -> pd.DataFrame:
    """从主库 fixture_odds_history 只读提取严格 <= min(cutoff_1900, kickoff-15m) 的 Bet365 1X2 真早盘。"""
    fids = [int(x) for x in np.unique(match_ids)]
    # 计算每场允许的最晚报价时间戳（ISO 字符串可直接字典序比较，先统一 UTC 格式）
    ko_ts = pd.to_datetime(kickoff_utc, utc=True)
    c19_ts = pd.to_datetime(cutoff_utc, utc=True)
    # 缺失 cutoff_1900_utc 时回退至 kickoff-15m；转为 UTC ISO 秒级字符串直接做字典序比较（提速 50x+）
    limit_ts = np.minimum(c19_ts.fillna(ko_ts - pd.Timedelta(minutes=15)), ko_ts - pd.Timedelta(minutes=15))
    limit_map = {int(fid): ts.strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in zip(match_ids, limit_ts)}

    rows = []
    with open_readonly_db(MAIN_DB_PATH) as conn:
        for i in range(0, len(fids), 800):
            chunk = fids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            sql = (
                f"SELECT fixture_id, ticks_json FROM fixture_odds_history "
                f"WHERE market='1x2' AND bookmaker='bet365' AND fixture_id IN ({ph})"
            )
            for fid, raw in conn.execute(sql, chunk).fetchall():
                if not raw:
                    continue
                lim_s = limit_map.get(int(fid))
                if lim_s is None:
                    continue
                ticks = json.loads(raw)
                best = None
                best_s = ""
                for tk_item in ticks:
                    if tk_item.get("minute") is not None:
                        continue
                    rec_str = tk_item.get("recorded_at")
                    if not rec_str:
                        continue
                    if rec_str.endswith("+00:00") or rec_str.endswith("Z"):
                        cur_s = rec_str[:19]
                    else:
                        cur_s = pd.Timestamp(rec_str).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
                    if cur_s <= lim_s and cur_s >= best_s:
                        h, d, a = tk_item.get("home"), tk_item.get("draw"), tk_item.get("away")
                        if h and d and a and h > 1.0 and d > 1.0 and a > 1.0:
                            best = (float(h), float(d), float(a))
                            best_s = cur_s
                if best is not None:
                    rows.append((np.int64(fid), best[0], best[1], best[2]))
    return pd.DataFrame(rows, columns=["match_id", "b365_1900_h", "b365_1900_d", "b365_1900_a"])


def load_fixture_scores(match_ids: np.ndarray) -> pd.DataFrame:
    """只读拉取全场 90 分钟赛果（供 22/23 冷启动及全量五大真值校验）。"""
    fids = [int(x) for x in np.unique(match_ids)]
    rows = []
    with open_readonly_db(MAIN_DB_PATH) as conn:
        for i in range(0, len(fids), 800):
            chunk = fids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            sql = f"SELECT fixture_id, home_goals, away_goals FROM fixtures WHERE fixture_id IN ({ph})"
            for fid, hg, ag in conn.execute(sql, chunk).fetchall():
                rows.append((np.int64(fid), hg, ag))
    return pd.DataFrame(rows, columns=["match_id", "home_goals", "away_goals"])


def build_feature_table() -> tuple[pd.DataFrame, list[str], list[str]]:
    """合并现成五大 19:00 早盘特征缓存、赛果、19:00 Bet365 真盘与 v31 主任表。"""
    t0 = time.time()
    need_base = ["match_id", "season", "league", "kickoff_utc", "label_available_at",
                 "cutoff_1900_utc", "rel_round", "market_key", "side_tag"] + BASE_EARLY_COLS
    raw = pd.read_parquet(EARLY_DS_PATH, columns=list(dict.fromkeys(need_base)))
    ah = raw[(raw["market_key"] == "asian_handicap") & (raw["side_tag"] == "home")].drop_duplicates("match_id").copy()
    gl = raw[(raw["market_key"] == "goal_line") & (raw["side_tag"] == "over")][["match_id", "line", "hk_odds"]].drop_duplicates("match_id")
    gl = gl.rename(columns={"line": "gl_line", "hk_odds": "gl_hk_odds"})
    ah = ah.merge(gl, on="match_id", how="left")

    ab = pd.read_parquet(EARLY_AB_PATH)
    ab_ah = ab[(ab["market_key"] == "asian_handicap") & (ab["side_tag"] == "home")][["match_id"] + AB_WW_COLS + AB_JC_COLS].drop_duplicates("match_id")
    st = pd.read_parquet(EARLY_ST_PATH)
    st_ah = st[(st["market_key"] == "asian_handicap") & (st["side_tag"] == "home")][["match_id"] + ST_COLS].drop_duplicates("match_id")

    df = ah.merge(ab_ah, on="match_id", how="left").merge(st_ah, on="match_id", how="left")
    df["match_id"] = df["match_id"].astype(np.int64)
    df["season_short"] = df["season"].map(norm_season)

    # 赛果与严格 19:00 Bet365 1X2 真盘
    scores = load_fixture_scores(df["match_id"].to_numpy())
    b365 = extract_1900_bet365_1x2(df["match_id"].to_numpy(), df["cutoff_1900_utc"], df["kickoff_utc"])
    df = df.merge(scores, on="match_id", how="inner").merge(b365, on="match_id", how="inner")
    df = df[df["home_goals"].notna() & df["away_goals"].notna()].copy()

    # 7 档净胜球标签：0:<=-3, 1:-2, 2:-1, 3:0, 4:+1, 5:+2, 6:>=+3
    df["gd"] = (df["home_goals"] - df["away_goals"]).astype(int)
    df["label7"] = df["gd"].clip(-3, 3) + 3

    # 计算 19:00 Power 去水 7 档先验（全向量化，~0.03s）
    odds_1900 = df[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    p_power_1x2 = mm.devig(odds_1900, power=True)
    prior7, prior_lm = mm.price_anchor(p_power_1x2)
    valid_prior = np.isfinite(prior7).all(axis=1)
    df = df.loc[valid_prior].reset_index(drop=True)
    prior7 = prior7[valid_prior]
    prior_lm = prior_lm[valid_prior]

    for j in range(7):
        df[f"prior_{j}"] = prior7[:, j]
    df["prior_lh"] = prior_lm[:, 0]
    df["prior_la"] = prior_lm[:, 1]

    # 严格时间轴：开赛时间、标签成熟时间（至少开赛后 150 分钟）与销售月窗口
    ko = pd.to_datetime(df["kickoff_utc"], utc=True)
    df["ko_ns"] = ko.astype("int64")
    df["ready_ns"] = (ko + pd.Timedelta(minutes=MATURITY_MIN)).astype("int64")
    # 销售月按 UTC/BJT 月份切分（与现役月窗一致）
    df["window"] = ko.dt.strftime("%Y-%m")

    ww_cols = BASE_EARLY_COLS + GL_EXTRA_COLS + AB_WW_COLS + ST_COLS
    jc_cols = ww_cols + AB_JC_COLS
    # 严禁任何未来/临场首发列混入特征清单
    for c in jc_cols:
        assert not c.startswith(("live_xi", "outcome", "y_", "shift_")), f"疑似泄漏特征: {c}"
    print(f"[底表就绪] 场数={len(df):,}, ww特征={len(ww_cols)}, +JC特征={len(jc_cols)}, 耗时={time.time()-t0:.2f}s", flush=True)
    return df, ww_cols, jc_cols


def standardize_train_valid(
    X_tr: np.ndarray, X_va: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """仅用训练集统计量做中位数填充、标准化与 [-5, 5] 截断，零泄漏。"""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(X_tr), X_tr, med)
    va = np.where(np.isfinite(X_va), X_va, med)
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return np.clip((tr - mu) / sd, -5.0, 5.0), np.clip((va - mu) / sd, -5.0, 5.0)


def fit_structured_linear(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    l2: float = 0.08,
) -> np.ndarray:
    """结构化 7 档对数先验线性残差模型（方向 + 平局 + 离散度三基底，L-BFGS-B 解析梯度）。"""
    n, p = X_tr.shape
    w_norm = sw / sw.sum()
    rows = np.arange(n)

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        tau = theta[0]
        b_draw = theta[1]
        w_dir = theta[2 : 2 + p]
        w_drw = theta[2 + p : 2 + 2 * p]
        w_spr = theta[2 + 2 * p : 2 + 3 * p]

        s_dir = X_tr @ w_dir
        s_drw = X_tr @ w_drw
        s_spr = X_tr @ w_spr
        logits = (
            tau * logp_tr
            + b_draw * DRAW_VEC
            + s_dir[:, None] * DIR_VEC
            + s_drw[:, None] * DRAW_VEC
            + s_spr[:, None] * SPREAD_VEC
        )
        probs = softmax(logits, axis=1)
        nll = -np.sum(w_norm * np.log(np.clip(probs[rows, y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * (np.dot(w_dir, w_dir) + np.dot(w_drw, w_drw) + np.dot(w_spr, w_spr))
        reg += 0.5 * 0.05 * ((tau - 1.0) ** 2 + b_draw ** 2)

        diff = probs.copy()
        diff[rows, y_tr] -= 1.0
        wdiff = diff * w_norm[:, None]

        g_tau = np.sum(wdiff * logp_tr) + 0.05 * (tau - 1.0)
        g_bdraw = np.sum(wdiff[:, 3]) + 0.05 * b_draw
        g_wdir = X_tr.T @ (wdiff @ DIR_VEC) + l2 * w_dir
        g_wdrw = X_tr.T @ wdiff[:, 3] + l2 * w_drw
        g_wspr = X_tr.T @ (wdiff @ SPREAD_VEC) + l2 * w_spr
        return float(nll + reg), np.concatenate(([g_tau, g_bdraw], g_wdir, g_wdrw, g_wspr))

    x0 = np.zeros(2 + 3 * p, dtype=float)
    x0[0] = 1.0
    bounds = [(0.6, 1.5), (-0.5, 0.5)] + [(-1.0, 1.0)] * (3 * p)
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
    th = res.x
    logits_va = (
        th[0] * logp_va
        + th[1] * DRAW_VEC
        + (X_va @ th[2 : 2 + p])[:, None] * DIR_VEC
        + (X_va @ th[2 + p : 2 + 2 * p])[:, None] * DRAW_VEC
        + (X_va @ th[2 + 2 * p : 2 + 3 * p])[:, None] * SPREAD_VEC
    )
    return softmax(logits_va, axis=1)


def fit_lgb_offset(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """浅树正则 LightGBM 7 档残差（init_score = 市场对数先验，单线程防争抢）。"""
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
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 25.0,
        "reg_alpha": 2.0,
        "seed": seed,
        "num_threads": 1,
        "verbose": -1,
    }
    bst = lgb.train(params, dtrain, num_boost_round=70)
    raw_va = bst.predict(X_va, raw_score=True)
    return softmax(logp_va + raw_va, axis=1)


def fit_cat_offset(
    logp_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    logp_va: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """浅树正则 CatBoost 7 档残差（baseline = 市场对数先验，单线程防争抢）。"""
    from catboost import CatBoostClassifier, Pool

    tr_pool = Pool(X_tr, label=y_tr, weight=sw, baseline=logp_tr)
    va_pool = Pool(X_va, baseline=logp_va)
    clf = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=100,
        depth=3,
        learning_rate=0.04,
        l2_leaf_reg=35.0,
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    clf.fit(tr_pool)
    return clf.predict_proba(va_pool)


def blend_log_probs(prob_list: list[np.ndarray]) -> np.ndarray:
    """对数概率等权融合（与温度/softmax 空间一致，避免极端尾部畸变）。"""
    avg_log = sum(np.log(np.clip(p, 1e-12, 1.0)) for p in prob_list) / len(prob_list)
    return softmax(avg_log, axis=1)


def init_worker(payload: dict) -> None:
    """多进程 worker 初始化：每进程仅加载一次压缩数组，禁止重复序列化。"""
    set_below_normal_priority()
    _WORKER_DATA.clear()
    _WORKER_DATA.update(payload)


def solve_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray], float]:
    """执行单个销售月的严格因果滚动训练与预测。"""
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

    # 严格不变量断言：任何训练样本成熟时间必须早于验证月起始时间
    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    logp_tr = d["logp"][tr_idx]
    logp_va = d["logp"][va_idx]
    y_tr = d["y"][tr_idx]
    ref_round = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_round, decay=DECAY)

    # 1. 纯外盘特征组（ww-only）
    X_tr_ww, X_va_ww = standardize_train_valid(d["X_ww"][tr_idx], d["X_ww"][va_idx])
    p_lin_ww = fit_structured_linear(logp_tr, X_tr_ww, y_tr, sw, logp_va, X_va_ww, l2=0.10)
    p_lgb_ww = fit_lgb_offset(logp_tr, d["X_ww"][tr_idx], y_tr, sw, logp_va, d["X_ww"][va_idx], seed=42)
    p_cat_ww = fit_cat_offset(logp_tr, d["X_ww"][tr_idx], y_tr, sw, logp_va, d["X_ww"][va_idx], seed=42)
    p_gbdt_ww = blend_log_probs([p_lgb_ww, p_cat_ww])
    p_ens_ww = blend_log_probs([p_lin_ww, p_lgb_ww, p_cat_ww])

    # 2. 外盘 + 主任赔率差消融组（+jc）
    X_tr_jc, X_va_jc = standardize_train_valid(d["X_jc"][tr_idx], d["X_jc"][va_idx])
    p_lin_jc = fit_structured_linear(logp_tr, X_tr_jc, y_tr, sw, logp_va, X_va_jc, l2=0.10)
    p_lgb_jc = fit_lgb_offset(logp_tr, d["X_jc"][tr_idx], y_tr, sw, logp_va, d["X_jc"][va_idx], seed=42)
    p_cat_jc = fit_cat_offset(logp_tr, d["X_jc"][tr_idx], y_tr, sw, logp_va, d["X_jc"][va_idx], seed=42)
    p_ens_jc = blend_log_probs([p_lin_jc, p_lgb_jc, p_cat_jc])

    preds = {
        "J33_lin": p_lin_ww,
        "J33_gbdt": p_gbdt_ww,
        "J33_ens": p_ens_ww,
        "J33_lin_jc": p_lin_jc,
        "J33_ens_jc": p_ens_jc,
    }
    return wid, va_idx, preds, time.time() - t0


def build_legs_no_single_draw(frame: pd.DataFrame, p7_col: str, lh_col: str, la_col: str) -> pd.DataFrame:
    """构建主任候选腿：彻底剔除单平（had_d / hhad_d），严格执行单腿赔率 >= 1.25。"""
    p7 = np.stack(frame[p7_col].to_numpy())
    line = frame["goal_line"].to_numpy(dtype=float, na_value=np.nan)
    lh = frame[lh_col].to_numpy(dtype=float)
    la = frame[la_col].to_numpy(dtype=float)
    prob_all = tk.option_probs(p7, line, lh, la)

    cutoff = frame[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a",
                    "cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]].to_numpy(dtype=float, na_value=np.nan)
    had_d, hhad_d = cutoff[:, 1], cutoff[:, 4]
    with np.errstate(invalid="ignore", divide="ignore"):
        dd_odds = np.where((np.abs(line) == 1) & (had_d > 1) & (hhad_d > 1), 1.0 / (1.0 / had_d + 1.0 / hhad_d), np.nan)
    odds_all = np.column_stack((cutoff, dd_odds))

    gd = (frame["home_goals"] - frame["away_goals"]).to_numpy(dtype=float)
    hcap = gd + line
    hit_all = np.column_stack((gd > 0, gd == 0, gd < 0, hcap > 0, hcap == 0, hcap < 0, (gd == 0) | (hcap == 0)))

    # 仅截取 5 个非单平选项：had_h, had_a, hhad_h, hhad_a, double_draw
    idx_arr = np.asarray(NO_SINGLE_DRAW_IDX, dtype=int)
    prob = prob_all[:, idx_arr]
    odds = odds_all[:, idx_arr]
    hit = hit_all[:, idx_arr]

    row, opt = np.nonzero(np.isfinite(prob) & np.isfinite(odds) & (odds >= LEG_MIN_ODDS))
    out = frame[["match_id", "main_fixture_id", "season", "decision_date"]].iloc[row].reset_index(drop=True)
    p_sel, o_sel = prob[row, opt], odds[row, opt]
    return out.assign(
        domain="M1",
        option=np.asarray(NO_SINGLE_DRAW_OPTIONS)[opt],
        kind=np.asarray(NO_SINGLE_DRAW_TYPES)[opt],
        probability=p_sel,
        odds=o_sel,
        ev=p_sel * o_sel - 1.0,
        hit=hit[row, opt],
        lag=False,
        dd_line=np.where(opt == 4, line[row], 0.0),
        opposed=False,
    )


def eval_prob_metrics(p7: np.ndarray, gd: np.ndarray) -> dict[str, float]:
    """计算 7 档 LogLoss、1X2 LogLoss 与 7 档多类 Brier。"""
    y7 = np.clip(gd, -3, 3).astype(int) + 3
    rows = np.arange(len(y7))
    ll7 = float(-np.mean(np.log(np.clip(p7[rows, y7], 1e-12, 1.0))))
    onehot = np.zeros_like(p7)
    onehot[rows, y7] = 1.0
    brier7 = float(np.mean(np.sum((p7 - onehot) ** 2, axis=1)))
    ph, pd_, pa = p7[:, 4:].sum(axis=1), p7[:, 3], p7[:, :3].sum(axis=1)
    p_true = np.where(gd > 0, ph, np.where(gd == 0, pd_, pa))
    ll3 = float(-np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))
    return {"ll7": ll7, "ll3": ll3, "brier7": brier7}


def eval_parlay_tiers(
    jc_frame: pd.DataFrame, model_col: str, lh_col: str, la_col: str, days_df: pd.DataFrame
) -> list[dict]:
    """按主任 2 串 1（单腿 >= 1.25、总赔 >= 1.80、无单平）评估固定规则档与扫描最优档。"""
    legs_df = build_legs_no_single_draw(jc_frame, model_col, lh_col, la_col)
    books = tk.pair_days(legs_df)

    # 1. 固定先验对照档（零网格过拟合）：偏稳价值档 & 高赔价值档 & 基准对照档
    fixed_specs = [
        ("固定基准(p≥0.35,EV≥-0.06,cap1)", {"p_min": 0.35, "ev_min": -0.06, "ticket_odds_min": 1.80, "ticket_odds_max": np.inf, "cap": 1, "ranking": "score"}),
        ("固定偏稳(p≥0.40,EV≥-0.08,1.8-2.6)", {"p_min": 0.40, "ev_min": -0.08, "ticket_odds_min": 1.80, "ticket_odds_max": 2.60, "cap": 1, "ranking": "p_hit"}),
        ("固定价值(p≥0.34,EV≥-0.04,2.4-3.6)", {"p_min": 0.34, "ev_min": -0.04, "ticket_odds_min": 2.40, "ticket_odds_max": 3.60, "cap": 1, "ranking": "ev"}),
    ]
    rows = []
    for label, rule in fixed_specs:
        ledger = tk.portfolio(books, rule)
        for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
            sub = ledger[tk.scope_mask(ledger["season"], scope)] if len(ledger) else ledger
            dsub = days_df[tk.scope_mask(days_df["season"], scope)]
            m = tk.ticket_metrics(sub, dsub)
            m.update({"model": model_col, "tier": label, "scope": scope})
            rows.append(m)

    # 2. 仅用 Dev 选出“偏稳价值档(命中42-50%,均赔2.2-2.6)”与“高赔价值档(命中38-44%,均赔2.6-3.2)”再冻结外推 26/27
    grid_rows = []
    for p_min in (0.32, 0.35, 0.38, 0.40, 0.42):
        for ev_min in (-0.10, -0.08, -0.06, -0.04, -0.02, 0.00):
            for o_lo, o_hi in ((1.80, 2.60), (2.00, 2.70), (2.20, 3.20), (2.40, 3.50), (1.80, 3.50)):
                for cap in (1, 2):
                    for rank in ("score", "ev", "p_hit"):
                        grid_rows.append({"p_min": p_min, "ev_min": ev_min, "ticket_odds_min": o_lo,
                                          "ticket_odds_max": o_hi, "cap": cap, "ranking": rank})
    rules_all = pd.DataFrame(grid_rows)
    dev_days = days_df[days_df["season"].isin(DEV_SEASONS)]
    dev_weeks = max(int(dev_days["week"].nunique()), 1)

    # 向量化一次性完成所有规则在 Dev 上的配对选择
    dev_books = {dt: df for dt, df in books.items() if df["season"].iloc[0] in DEV_SEASONS}
    best_by_tier = {}
    for rank, r_sub in rules_all.groupby("ranking", sort=False):
        r_sub = r_sub.reset_index(drop=True)
        n_rules = len(r_sub)
        bets = np.zeros(n_rules, dtype=int)
        hits = np.zeros(n_rules, dtype=int)
        sum_o = np.zeros(n_rules, dtype=float)
        sum_p = np.zeros(n_rules, dtype=float)
        for pairs in dev_books.values():
            mask = tk.pick_grid(pairs, r_sub, rank)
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
            ("Dev优选·偏稳价值(42-50%/2.2-2.6)", 0.42, 0.50, 2.20, 2.60),
            ("Dev优选·高赔价值(38-44%/2.6-3.2)", 0.38, 0.44, 2.60, 3.20),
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

    for tname in ("Dev优选·偏稳价值(42-50%/2.2-2.6)", "Dev优选·高赔价值(38-44%/2.6-3.2)"):
        cand = best_by_tier.get(tname)
        if cand is None:
            for scope in ("Dev", REF_SEASON):
                rows.append({"model": model_col, "tier": f"{tname}(无合格档)", "scope": scope,
                             "bets": 0, "bets_per_week": 0.0, "hit_rate": np.nan, "average_odds": np.nan,
                             "roi": np.nan, "profit": 0.0, "max_daily_drawdown": 0.0, "longest_losing_streak": 0})
            continue
        rule = {k: cand[k] for k in ("p_min", "ev_min", "ticket_odds_min", "ticket_odds_max", "cap", "ranking")}
        rule["cap"] = int(rule["cap"])
        ledger = tk.portfolio(books, rule)
        tag = f"{tname}[p≥{rule['p_min']:.2f},EV≥{rule['ev_min']:.2f},cap{rule['cap']}]"
        for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
            sub = ledger[tk.scope_mask(ledger["season"], scope)] if len(ledger) else ledger
            dsub = days_df[tk.scope_mask(days_df["season"], scope)]
            m = tk.ticket_metrics(sub, dsub)
            m.update({"model": model_col, "tier": tag, "scope": scope})
            rows.append(m)
    return rows


def eval_ww_1x2(frame: pd.DataFrame, model_cols: list[str]) -> list[dict]:
    """评估 ww 外盘 19:00 真实 Bet365 胜/客胜稳胆池（彻底剔除单平，1.50-1.85 & 1.55-1.85 两档）。"""
    bh = frame["b365_1900_h"].to_numpy(dtype=float)
    ba = frame["b365_1900_a"].to_numpy(dtype=float)
    gd = frame["gd"].to_numpy(dtype=int)
    dates = pd.to_datetime(frame["kickoff_utc"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = frame["season_short"].to_numpy()

    out = []
    for o_lo, o_hi, ev_min in ((1.50, 1.85, 0.00), (1.55, 1.85, 0.00), (1.50, 1.85, 0.02)):
        band = f"欧赔{o_lo:.2f}-{o_hi:.2f}|EV>{ev_min:.2f}"
        for mcol in model_cols:
            p7 = np.stack(frame[mcol].to_numpy())
            ph, pa = p7[:, 4:].sum(axis=1), p7[:, :3].sum(axis=1)
            ev_h = np.where((bh >= o_lo) & (bh <= o_hi), ph * bh - 1.0, -9.0)
            ev_a = np.where((ba >= o_lo) & (ba <= o_hi), pa * ba - 1.0, -9.0)
            pick_h = ev_h >= ev_a
            bev = np.maximum(ev_h, ev_a)
            osel = np.where(pick_h, bh, ba)
            won = np.where(pick_h, gd > 0, gd < 0).astype(float)
            pnl = np.where(won == 1.0, osel - 1.0, -1.0)
            sel = bev > ev_min

            for scope in ("Dev", *DEV_SEASONS, REF_SEASON):
                smask = np.isin(seasons, DEV_SEASONS) if scope == "Dev" else (seasons == scope)
                mk = sel & smask
                n = int(mk.sum())
                if n == 0:
                    out.append({"band": band, "model": mcol, "scope": scope, "bets": 0, "hit_rate": np.nan,
                                "avg_odds": np.nan, "roi": np.nan, "profit": 0.0, "max_dd": 0.0, "max_ls": 0})
                    continue
                sub_df = pd.DataFrame({"d": dates[mk], "p": pnl[mk], "w": won[mk]})
                daily = sub_df.groupby("d", sort=True)["p"].sum().to_numpy(dtype=float)
                # 逐单最长连黑
                losses = (sub_df["w"].to_numpy() == 0).astype(int)
                max_ls = 0
                cur = 0
                for v in losses:
                    cur = cur + 1 if v else 0
                    if cur > max_ls:
                        max_ls = cur
                out.append({
                    "band": band, "model": mcol, "scope": scope, "bets": n,
                    "hit_rate": float(won[mk].mean()),
                    "avg_odds": float(osel[mk].mean()),
                    "roi": float(pnl[mk].mean()),
                    "profit": float(pnl[mk].sum()),
                    "max_dd": float(drawdown_curve(daily).max(initial=0.0)),
                    "max_ls": int(max_ls),
                })
    return out


def format_pct(v: float, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v*100:+.2f}%" if signed else f"{v*100:.1f}%"


def write_report(
    prob_rows: list[dict],
    parlay_rows: list[dict],
    ww_jc_rows: list[dict],
    ww_all_rows: list[dict],
    meta: dict,
) -> None:
    """输出简洁标准的双口径对比报告。"""
    lines = [
        "# EXP-JC-V33-BIG5：五大联赛 7 档残差升级打擂报告",
        "",
        "## 口径与运行摘要",
        "",
        f"- 范围：五大联赛 `22/23` 冷启动（全量 {meta['n_all']:,} 场），Dev `23/24–25/26` 36 窗 + `26/27` 独立外推，严格按开赛后 `{MATURITY_MIN}` 分钟标签成熟切分。",
        f"- 共同打擂场次：与 `v31 M2_ww` 严格对齐 **{meta['n_common']:,}** 场（Dev {meta['n_common_dev']:,} / `26/27` {meta['n_common_oos']:,}）；全量五大 ww 稳胆评估 **{meta['n_ww_eval']:,}** 场（Dev {meta['n_ww_dev']:,} / `26/27` {meta['n_ww_oos']:,}）。",
        f"- 报价与规则：全部采用 `19:00` 真实赛前盘口（Bet365 + 主任 `cutoff`），零终盘补位、零临场首发特征；所有候选彻底**剔除单平**（仅留胜/客胜、让胜/让负、双平 `|H|=1`）；主任 `2 串 1` 锁死单腿 `≥ 1.25`、总赔 `≥ 1.80`；时间衰减 `decay = {DECAY}`。",
        f"- 耗时：底表加载与 19:00 真盘提取 {meta['load_sec']:.1f}s，{meta['n_windows']} 个滚动月窗并行训练（{MAX_WORKERS} 进程）耗时 **{meta['train_sec']:.1f}s**。",
        "",
        "## 一、概率精度对比（共同五大 4,479 场，越低越好）",
        "",
        "| 模型 | Dev 7档 LogLoss | Dev 1X2 LogLoss | Dev 7档 Brier | 26/27 7档 LogLoss | 26/27 1X2 LogLoss | 26/27 7档 Brier |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    p_df = pd.DataFrame(prob_rows)
    for mname in p_df["model"].unique():
        d_row = p_df[(p_df["model"] == mname) & (p_df["scope"] == "Dev")].iloc[0]
        o_row = p_df[(p_df["model"] == mname) & (p_df["scope"] == REF_SEASON)].iloc[0]
        lines.append(
            f"| {mname} | {d_row['ll7']:.5f} | {d_row['ll3']:.5f} | {d_row['brier7']:.5f} | "
            f"{o_row['ll7']:.5f} | {o_row['ll3']:.5f} | {o_row['brier7']:.5f} |"
        )

    lines += [
        "",
        "## 二、主任 2 串 1 对照（单腿 ≥ 1.25、总赔 ≥ 1.80、无单平）",
        "",
        "| 模型 | 档位 | 口径 | 注数 | 周均 | 命中 | 均赔 | ROI | 净利 u | 日回撤 u | 日连黑 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in parlay_rows:
        if r["scope"] not in ("Dev", REF_SEASON):
            continue
        lines.append(
            f"| {r['model']} | {r['tier']} | {r['scope']} | {int(r['bets'])} | {r['bets_per_week']:.2f} | "
            f"{format_pct(r['hit_rate'])} | {r['average_odds']:.2f} | {format_pct(r['roi'], True)} | "
            f"{r['profit']:+.2f} | {r['max_daily_drawdown']:.2f} | {int(r['longest_losing_streak'])} |"
            if r["bets"] > 0
            else f"| {r['model']} | {r['tier']} | {r['scope']} | 0 | 0.00 | — | — | — | +0.00 | 0.00 | 0 |"
        )

    # 附优选/固定基准四季拆解，方便检查是否单季赌运气
    lines += [
        "",
        "### 主任 2 串 1 固定基准档四季拆解（p≥0.35, EV≥-0.06, cap1）",
        "",
        "| 模型 | 23/24 (注/ROI) | 24/25 (注/ROI) | 25/26 (注/ROI) | Dev 合计 (注/ROI) | 26/27 (注/ROI) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    pdf_p = pd.DataFrame(parlay_rows)
    base_sub = pdf_p[pdf_p["tier"].str.startswith("固定基准")]
    for mname in base_sub["model"].unique():
        parts = []
        for sc in ("23/24", "24/25", "25/26", "Dev", REF_SEASON):
            rr = base_sub[(base_sub["model"] == mname) & (base_sub["scope"] == sc)].iloc[0]
            parts.append(f"{int(rr['bets'])} / {format_pct(rr['roi'], True)}")
        lines.append(f"| {mname} | " + " | ".join(parts) + " |")

    lines += [
        "",
        "## 三、ww 外盘 19:00 真盘胜平负稳胆池（只看胜/客胜，无单平）",
        "",
        "### 3.1 共同五大主任场次（同场公平对比 v31 基线）",
        "",
        "| 区间 | 模型 | Dev 注数 | Dev 胜率 | Dev 均赔 | Dev ROI | Dev 回撤 u | 26/27 注数 | 26/27 胜率 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    wdf1 = pd.DataFrame(ww_jc_rows)
    for (band, mcol), g in wdf1.groupby(["band", "model"], sort=False):
        d = g[g["scope"] == "Dev"].iloc[0]
        o = g[g["scope"] == REF_SEASON].iloc[0]
        lines.append(
            f"| {band} | {mcol} | {int(d['bets'])} | {format_pct(d['hit_rate'])} | "
            f"{d['avg_odds']:.2f} | {format_pct(d['roi'], True)} | {d['max_dd']:.2f} | "
            f"{int(o['bets'])} | {format_pct(o['hit_rate'])} | {format_pct(o['roi'], True)} |"
            if d["bets"] > 0 else f"| {band} | {mcol} | 0 | — | — | — | 0.00 | 0 | — | — |"
        )

    lines += [
        "",
        "### 3.2 全量五大联赛（含非主任场次，考察真实可补单量）",
        "",
        "| 区间 | 模型 | Dev 注数 | Dev 胜率 | Dev 均赔 | Dev ROI | Dev 回撤 u | 最长连黑 | 26/27 注数 | 26/27 胜率 | 26/27 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    wdf2 = pd.DataFrame(ww_all_rows)
    for (band, mcol), g in wdf2.groupby(["band", "model"], sort=False):
        d = g[g["scope"] == "Dev"].iloc[0]
        o = g[g["scope"] == REF_SEASON].iloc[0]
        lines.append(
            f"| {band} | {mcol} | {int(d['bets'])} | {format_pct(d['hit_rate'])} | "
            f"{d['avg_odds']:.2f} | {format_pct(d['roi'], True)} | {d['max_dd']:.2f} | {int(d['max_ls'])} | "
            f"{int(o['bets'])} | {format_pct(o['hit_rate'])} | {format_pct(o['roi'], True)} |"
            if d["bets"] > 0 else f"| {band} | {mcol} | 0 | — | — | — | 0.00 | 0 | 0 | — | — |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[报告已写入] {REPORT_PATH}", flush=True)


def run_all(smoke: bool = False) -> None:
    set_below_normal_priority()
    t_start = time.time()
    df, ww_cols, jc_cols = build_feature_table()
    load_sec = time.time() - t_start

    # 准备多进程共享的轻量纯数值载荷
    prior7 = df[[f"prior_{j}" for j in range(7)]].to_numpy(dtype=float)
    payload = {
        "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
        "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
        "rel_round": df["rel_round"].to_numpy(dtype=float),
        "logp": np.log(np.clip(prior7, 1e-12, 1.0)),
        "y": df["label7"].to_numpy(dtype=int),
        "X_ww": df[ww_cols].to_numpy(dtype=np.float32),
        "X_jc": df[jc_cols].to_numpy(dtype=np.float32),
    }

    eval_mask = df["season_short"].isin((*DEV_SEASONS, REF_SEASON))
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())
    if smoke:
        windows = [windows[-1]]
        print(f"[单窗试跑] 仅运行窗口 {windows[0]}", flush=True)

    model_names = ("J33_lin", "J33_gbdt", "J33_ens", "J33_lin_jc", "J33_ens_jc")
    oof_store = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}

    t_train = time.time()
    if smoke:
        init_worker(payload)
        wid, va_idx, preds, sec = solve_window(windows[0])
        for m, arr in preds.items():
            oof_store[m][va_idx] = arr
        print(f"[单窗完成] {wid}: n={len(va_idx)}, 耗时={sec:.2f}s", flush=True)
        for m in model_names:
            met = eval_prob_metrics(oof_store[m][va_idx], df["gd"].to_numpy()[va_idx])
            print(f"  {m:12s}: LL7={met['ll7']:.5f} LL3={met['ll3']:.5f} Brier7={met['brier7']:.5f}", flush=True)
        p_met = eval_prob_metrics(prior7[va_idx], df["gd"].to_numpy()[va_idx])
        print(f"  {'Prior_1900':12s}: LL7={p_met['ll7']:.5f} LL3={p_met['ll3']:.5f} Brier7={p_met['brier7']:.5f}", flush=True)
        return

    total_w = len(windows)
    done_w = 0
    print(f"[开始并行训练] 共 {total_w} 个月窗，{MAX_WORKERS} 进程并行...", flush=True)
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

    # 写入 OOF 概率缓存（仅保留 23/24–26/27 预测覆盖行）
    df["Prior_1900"] = list(prior7)
    for m in model_names:
        df[m] = list(oof_store[m])
    has_oof = np.isfinite(oof_store["J33_ens"]).all(axis=1)
    ww_eval = df.loc[has_oof & eval_mask].copy().reset_index(drop=True)
    ww_eval[["match_id", "season_short", "kickoff_utc", "gd", "b365_1900_h", "b365_1900_d", "b365_1900_a",
             "Prior_1900", *model_names]].to_parquet(OOF_OUT_PATH, index=False)

    # 与 v31 主任真早盘表严格对齐，做同场打擂
    v31 = pd.read_parquet(V31_OOF_PATH)
    v31["main_fixture_id"] = v31["main_fixture_id"].astype(np.int64)
    jc = v31.merge(
        ww_eval[["match_id", "gd", "b365_1900_h", "b365_1900_d", "b365_1900_a",
                 "prior_lh", "prior_la", "Prior_1900", *model_names]],
        left_on="main_fixture_id",
        right_on="match_id",
        how="inner",
        suffixes=("", "_ww"),
    )
    jc["season_short"] = jc["season"].map(norm_season)
    jc["v31_M2_ww"] = jc["M2_ww"]
    jc["v31_M2_mix"] = jc["M2_mix"]

    # 1. 概率精度对照
    compare_models = ["Prior_1900", "v31_M2_ww", "v31_M2_mix", *model_names]
    prob_rows = []
    for mcol in compare_models:
        p7 = np.stack(jc[mcol].to_numpy())
        for scope in ("Dev", REF_SEASON):
            mask = jc["season_short"].isin(DEV_SEASONS) if scope == "Dev" else jc["season_short"].eq(REF_SEASON)
            met = eval_prob_metrics(p7[mask.to_numpy()], jc.loc[mask, "gd"].to_numpy())
            met.update({"model": mcol, "scope": scope})
            prob_rows.append(met)

    # 2. 主任 2 串 1 对照（严格销售日去重与无单平）
    days_df = jc[["decision_date", "season"]].drop_duplicates().copy()
    dt = pd.to_datetime(days_df["decision_date"])
    iso = dt.dt.isocalendar()
    days_df["week"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)

    parlay_rows = []
    for mcol in ("v31_M2_ww", "v31_M2_mix", "Prior_1900", "J33_lin", "J33_gbdt", "J33_ens", "J33_lin_jc", "J33_ens_jc"):
        lh_c = "lh" if mcol.startswith("v31_") else "prior_lh"
        la_c = "la" if mcol.startswith("v31_") else "prior_la"
        parlay_rows.extend(eval_parlay_tiers(jc, mcol, lh_c, la_c, days_df))

    # 3. ww 外盘 19:00 真盘胜平负稳胆对照（共同主任场次 + 全量五大场次）
    ww_jc_rows = eval_ww_1x2(jc, compare_models)
    ww_all_rows = eval_ww_1x2(ww_eval, ["Prior_1900", *model_names])

    meta = {
        "n_all": len(df),
        "n_common": len(jc),
        "n_common_dev": int(jc["season_short"].isin(DEV_SEASONS).sum()),
        "n_common_oos": int(jc["season_short"].eq(REF_SEASON).sum()),
        "n_ww_eval": len(ww_eval),
        "n_ww_dev": int(ww_eval["season_short"].isin(DEV_SEASONS).sum()),
        "n_ww_oos": int(ww_eval["season_short"].eq(REF_SEASON).sum()),
        "load_sec": load_sec,
        "train_sec": train_sec,
        "n_windows": total_w,
    }
    write_report(prob_rows, parlay_rows, ww_jc_rows, ww_all_rows, meta)
    print(f"[全部完成] 总耗时 {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    run_all(smoke=("--smoke" in sys.argv))
