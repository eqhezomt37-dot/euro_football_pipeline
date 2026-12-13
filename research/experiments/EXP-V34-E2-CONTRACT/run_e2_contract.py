"""E2 实验：非边界条件胜率的合约基率修正与冻结高分加权四臂对照。

严格遵循 docs/模型评估与实验规范.md 与 research/audits/2026-12-13_五大联赛模型独立研究审查.md §6.2 / §7.2：
- 复用 EXP-V34-DRIFT 已核对的 30 个非冷启动月窗缓存（不重训六族模型）；
- 冻结现役边界概率 r，隔离非边界条件胜率 t 的结构贡献；
- 预设四臂：
  A（现役基准）：现役 H0+F2 因果前缀预测的 t；
  B（只修合约基率）：固定双泊松盘口非边界基率 offset logit(t_M) + 合约结构/残差项；
  C（只加冻结高分权重）：同现役特征，仅使用预测前确定的冻结高分有限权重（含同场去重）；
  D（组合臂 B+C）：合约基率修正 + 冻结高分权重。
- 预先锁定主比较为 D vs A，B 与 C 仅用于机制拆解；绝不按赛后结果挑参或逐格选赢家。
"""

from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.pipelines.paths import DATASETS_DIR

DRIFT_DIR = ROOT / "research/experiments/EXP-V34-DRIFT"
C0C1_DIR = ROOT / "research/experiments/EXP-V33-C0-C1"
OUT_DIR = Path(__file__).resolve().parent
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"

KEY = ["match_id", "market_key", "line"]
REF_SEASON = "2026-27"
ARMS = ["A_现役", "B_合约基率", "C_高分加权", "D_组合"]

# 固定全局正则与冻结权重超参（不按结果做网格搜索）
L2_REG = 10.0  # 等价于 sklearn LogisticRegression(C=0.1)，与生产 SettlementProbabilityHead 一致
HIGH_SCORE_CENTER = 1.4
HIGH_SCORE_SCALE = 0.3
HIGH_SCORE_MAX_BOOST = 3.0  # 原始权重范围 [1.0, 4.0]，有限有界

TOTAL_MARKETS = {"goal_line", "corner_line", "card_line"}


def market_non_boundary_t(line: np.ndarray | pd.Series, eff_line: np.ndarray | pd.Series) -> np.ndarray:
    """由双泊松连续等效线计算大小盘非边界条件大胜率 t_M = P(全赢) / (P(全赢) + P(全输))。"""
    line_arr = np.asarray(line, dtype=np.float64)
    mu_arr = np.clip(np.asarray(eff_line, dtype=np.float64), 1e-4, 200.0)
    win = poisson.sf(np.floor(line_arr + 0.25), mu_arr)
    loss = poisson.cdf(np.ceil(line_arr - 0.25) - 1, mu_arr)
    denom = np.clip(win + loss, 1e-12, None)
    return np.clip(win / denom, 1e-6, 1.0 - 1e-6)


def build_contract_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 A/C（现役特征）与 B/D（合约基率 offset + 合约残差特征）所需矩阵。

    返回：
    - x_base: 现役 t 特征 [cat_goal, cat_corner, cat_card, z, F2]
    - x_contract: 合约残差特征（在 x_base 上增加 .0/.25/.75 支撑哑变量与单队盘标记；.5 为参照）
    - offset_logit: 市场非边界条件胜率的对数几率 logit(t_M)
    """
    mcat = df["mcat"].astype(str)
    z = pd.to_numeric(df["z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    f2 = pd.to_numeric(df["foul_supply_demand_edge"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    cat_goal = mcat.eq("goal").to_numpy(dtype=np.float64)
    cat_corner = mcat.eq("corner").to_numpy(dtype=np.float64)
    cat_card = mcat.eq("card").to_numpy(dtype=np.float64)
    x_base = np.column_stack([cat_goal, cat_corner, cat_card, z, f2])

    # 盘口小数部分精确归入 {0, 1, 2, 3} -> {.0, .25, .5, .75}
    line_arr = pd.to_numeric(df["line"], errors="coerce").to_numpy(dtype=np.float64)
    frac_q = np.rint(line_arr * 4.0).astype(int) % 4
    is_int = (frac_q == 0).astype(np.float64)
    is_q25 = (frac_q == 1).astype(np.float64)
    is_q75 = (frac_q == 3).astype(np.float64)
    is_team = (~df["market_key"].astype(str).isin(TOTAL_MARKETS)).astype(np.float64).to_numpy()

    # 仅保留少量强结构特征与 2 项低维交互（z × 四分线方向），避免高维过拟合
    q_dir = is_q25 - is_q75
    x_contract = np.column_stack([
        cat_goal,
        cat_corner,
        cat_card,
        z,
        f2,
        is_int,
        is_q25,
        is_q75,
        is_team,
        z * q_dir,
    ])
    t_m = market_non_boundary_t(line_arr, df["eff_line"].to_numpy(dtype=np.float64))
    offset_logit = logit(t_m)
    return x_base, x_contract, offset_logit


def compute_frozen_weights(df: pd.DataFrame) -> np.ndarray:
    """计算预测前确定的有限高分权重，并做同场多玩法去重归一化。

    严格只使用冻结基线 OOF 分数 |z| 与该行所属 match_id 的候选条数，绝不触碰赛后标签。
    """
    abs_z = np.abs(pd.to_numeric(df["z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
    raw_w = 1.0 + HIGH_SCORE_MAX_BOOST * expit((abs_z - HIGH_SCORE_CENTER) / HIGH_SCORE_SCALE)
    match_counts = df.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=np.float64)
    w = raw_w / np.clip(match_counts, 1.0, None)
    mean_w = float(np.mean(w)) if len(w) else 1.0
    return w / max(mean_w, 1e-12)


def fit_offset_logistic(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    offset_tr: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    l2: float = L2_REG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """拟合带可选固定 offset 与样本权重的 L2 正则逻辑回归（严格凸优化，截距不惩罚）。

    返回：(mu, sd, coef, intercept)
    """
    n, d = x_tr.shape
    mu = np.mean(x_tr, axis=0)
    sd = np.std(x_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    xs = np.clip((x_tr - mu) / sd, -6.0, 6.0)

    off = np.zeros(n, dtype=np.float64) if offset_tr is None else np.asarray(offset_tr, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        coef = params[:-1]
        bias = params[-1]
        eta = off + xs @ coef + bias
        # 数值稳定的 log(1 + exp(eta)) - y * eta
        loss_vec = np.logaddexp(0.0, eta) - y * eta
        loss = float(np.dot(w, loss_vec) + 0.5 * l2 * np.dot(coef, coef))
        p = expit(eta)
        diff = w * (p - y)
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:-1] = xs.T @ diff + l2 * coef
        grad[-1] = float(np.sum(diff))
        return loss, grad

    res = minimize(
        obj_and_grad,
        np.zeros(d + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "ftol": 1e-12},
    )
    params = res.x
    return mu, sd, params[:-1], float(params[-1])


def predict_offset_logistic(
    x_va: np.ndarray,
    model_params: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    *,
    offset_va: np.ndarray | None = None,
) -> np.ndarray:
    """使用拟合参数预测概率，保证结果落在 (1e-6, 1-1e-6)。"""
    mu, sd, coef, bias = model_params
    xs = np.clip((x_va - mu) / sd, -6.0, 6.0)
    off = np.zeros(len(x_va), dtype=np.float64) if offset_va is None else np.asarray(offset_va, dtype=np.float64)
    return np.clip(expit(off + xs @ coef + bias), 1e-6, 1.0 - 1e-6)


def three_state_metrics(
    r: np.ndarray,
    t: np.ndarray,
    unit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """计算固定边界概率 r 下的三状态（全赢/边界/全输）逐行 Brier 与 NegLogLoss。"""
    r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
    t_arr = np.clip(np.asarray(t, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    u_arr = np.asarray(unit, dtype=np.float64)
    q = np.column_stack([(1.0 - r_arr) * t_arr, r_arr, (1.0 - r_arr) * (1.0 - t_arr)])
    y = np.column_stack([u_arr > 0.75, np.abs(u_arr) < 0.75, u_arr < -0.75]).astype(np.float64)
    brier = np.sum((q - y) ** 2, axis=1)
    ll = -np.log(np.clip(np.sum(q * y, axis=1), 1e-12, 1.0))
    return brier, ll


def state_moments_from_rt(
    r: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
    hk_odds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """由实际投注侧的 (r, t, c, hk_odds) 严格推导 (p_unb, W, L, ev)。"""
    r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
    t_arr = np.clip(np.asarray(t, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    c_arr = np.asarray(c, dtype=np.float64)
    hk = np.asarray(hk_odds, dtype=np.float64)

    p_win = (1.0 - r_arr) * t_arr
    p_loss = (1.0 - r_arr) * (1.0 - t_arr)
    # 边界态 c ∈ {0.0, +0.5, -0.5}：>=0 计入不败概率 p_unb
    p_unb = p_win + np.where(c_arr >= -1e-12, r_arr, 0.0)
    w_val = p_win + r_arr * np.maximum(c_arr, 0.0)
    l_val = p_loss + r_arr * np.maximum(-c_arr, 0.0)
    ev = hk * w_val - l_val
    return p_unb, w_val, l_val, ev


def paired_week_ci(
    weeks: pd.Series,
    delta: np.ndarray,
    *,
    seed: int = 3402,
    n_boot: int = 5000,
) -> tuple[float, float, float]:
    """按销售周整组配对重抽，保留同场/同日/同周相关性，返回 (均值, 2.5%, 97.5%)。"""
    grouped = (
        pd.DataFrame({"week": weeks.to_numpy(), "delta": np.asarray(delta, dtype=np.float64)})
        .groupby("week", sort=True)["delta"]
        .agg(["sum", "size"])
        .to_numpy(dtype=np.float64)
    )
    if len(grouped) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(grouped), size=(n_boot, len(grouped)))
    sampled = grouped[idx].sum(axis=1)
    means = sampled[:, 0] / np.clip(sampled[:, 1], 1.0, None)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(delta)), float(lo), float(hi)


def load_base_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """只读加载 EXP-V34-DRIFT 缓存并补齐 under 侧真实水位。"""
    env = pd.read_parquet(DRIFT_DIR / "environment.parquet")
    sel = pd.read_parquet(DRIFT_DIR / "selected.parquet")
    games = pd.read_parquet(DRIFT_DIR / "games.parquet")
    env["match_id"] = env["match_id"].astype(np.int64)
    sel["match_id"] = sel["match_id"].astype(np.int64)
    games["match_id"] = games["match_id"].astype(np.int64)

    under = pd.read_parquet(
        LIVE_DS,
        columns=["match_id", "market_key", "line", "side_tag", "hk_odds"],
        filters=[("side_tag", "=", "under")],
        use_threads=False,
    )
    under["match_id"] = under["match_id"].astype(np.int64)
    under = under.rename(columns={"hk_odds": "under_hk_odds"}).drop(columns=["side_tag"])
    env = env.merge(under, on=KEY, how="left", validate="1:1")
    assert env["under_hk_odds"].notna().all(), "under 侧真实水位存在缺失"
    return env, sel, games


def run_monthly_four_arms(env: pd.DataFrame) -> pd.DataFrame:
    """按 30 个非冷启动月窗严格因果拟合四臂非边界概率 t。"""
    t0 = perf_counter()
    x_base, x_contract, offset_logit = build_contract_features(env)
    decision_ts = pd.to_datetime(env["decision_as_of_utc"], utc=True)
    ready_ts = pd.to_datetime(env["ready_at"], utc=True)
    unit_arr = env["unit"].to_numpy(dtype=np.float64)
    non_boundary = np.abs(unit_arr) > 0.75
    y_win = (unit_arr > 0.75).astype(np.float64)

    windows = sorted(env.loc[env["t"].notna(), "window_id"].unique())
    assert len(windows) == 30, f"预期 30 个非冷启动月窗，实际 {len(windows)}"
    print(f"[0/{len(windows)}] 开始 E2 四臂按月因果拟合（共 {len(windows)} 窗）", flush=True)

    parts: list[pd.DataFrame] = []
    for idx, wid in enumerate(windows, 1):
        step_t0 = perf_counter()
        val_m = env["window_id"].eq(wid).to_numpy()
        cutoff = decision_ts[val_m].min()
        tr_m = (ready_ts <= cutoff).to_numpy() & (decision_ts < cutoff).to_numpy() & (~val_m) & non_boundary

        # 严格校验训练集与验证集无同场重叠
        tr_matches = set(env.loc[tr_m, "match_id"].tolist())
        va_matches = set(env.loc[val_m, "match_id"].tolist())
        assert not tr_matches.intersection(va_matches), f"窗 {wid} 存在场次泄漏"

        w_tr = compute_frozen_weights(env.loc[tr_m])

        # A：直接复用生产因果前缀 H0+F2 的 t
        t_a = env.loc[val_m, "t"].to_numpy(dtype=np.float64)

        # B：只修合约基率（等权 + 固定 logit(t_M) offset + 合约残差）
        m_b = fit_offset_logistic(
            x_contract[tr_m], y_win[tr_m], offset_tr=offset_logit[tr_m], sample_weight=None, l2=L2_REG
        )
        t_b = predict_offset_logistic(x_contract[val_m], m_b, offset_va=offset_logit[val_m])

        # C：只加冻结高分权重（同现役特征，无 offset）
        m_c = fit_offset_logistic(
            x_base[tr_m], y_win[tr_m], offset_tr=None, sample_weight=w_tr, l2=L2_REG
        )
        t_c = predict_offset_logistic(x_base[val_m], m_c, offset_va=None)

        # D：两者结合（合约基率 + 冻结高分权重）
        m_d = fit_offset_logistic(
            x_contract[tr_m], y_win[tr_m], offset_tr=offset_logit[tr_m], sample_weight=w_tr, l2=L2_REG
        )
        t_d = predict_offset_logistic(x_contract[val_m], m_d, offset_va=offset_logit[val_m])

        sub = env.loc[val_m, [
            *KEY, "season", "mcat", "sales_day", "sales_week", "window_id",
            "unit", "r", "t", "c", "z", "score", "score_raw_odd",
            "hk_odds", "under_hk_odds", "eff_line", "price_origin",
        ]].copy()
        sub["A_现役"] = t_a
        sub["B_合约基率"] = t_b
        sub["C_高分加权"] = t_c
        sub["D_组合"] = t_d
        assert np.isfinite(sub[ARMS].to_numpy()).all(), f"窗 {wid} 出现非有限概率"
        parts.append(sub)

        if idx % 5 == 0 or idx == len(windows):
            elapsed = perf_counter() - t0
            eta = elapsed * (len(windows) - idx) / idx
            print(
                f"[{idx}/{len(windows)}] 完成 {wid}（本步 {perf_counter()-step_t0:.2f}s，累计 {elapsed:.1f}s，预计余 {eta:.1f}s）",
                flush=True,
            )

    out = pd.concat(parts, ignore_index=True)
    assert len(out) == int(env["t"].notna().sum()) and not out.duplicated(KEY).any()
    return out


def expand_two_sides(pred_over: pd.DataFrame) -> pd.DataFrame:
    """将大侧 28,046 行按解析对偶展开为大/小双侧 56,092 行，计算各臂 (p_unb, W, L, ev)。"""
    over = pred_over.copy()
    over["side_tag"] = "over"
    over["side_hk"] = over["hk_odds"].astype(np.float64)
    over["side_unit"] = over["unit"].astype(np.float64)
    over["side_c"] = over["c"].astype(np.float64)
    over["side_score"] = over["score"].astype(np.float64)
    for arm in ARMS:
        p_unb, w_v, l_v, ev = state_moments_from_rt(over["r"], over[arm], over["side_c"], over["side_hk"])
        over[f"{arm}_t"] = over[arm]
        over[f"{arm}_p_unb"] = p_unb
        over[f"{arm}_eunit"] = w_v - l_v
        over[f"{arm}_ev"] = ev

    under = pred_over.copy()
    under["side_tag"] = "under"
    under["side_hk"] = under["under_hk_odds"].astype(np.float64)
    under["side_unit"] = -under["unit"].astype(np.float64)
    under["side_c"] = np.where(np.abs(under["c"]) < 1e-12, 0.0, -under["c"])
    under["side_score"] = -under["score"].astype(np.float64)
    for arm in ARMS:
        t_u = 1.0 - under[arm].to_numpy(dtype=np.float64)
        p_unb, w_v, l_v, ev = state_moments_from_rt(under["r"], t_u, under["side_c"], under["side_hk"])
        under[f"{arm}_t"] = t_u
        under[f"{arm}_p_unb"] = p_unb
        under[f"{arm}_eunit"] = w_v - l_v
        under[f"{arm}_ev"] = ev

    both = pd.concat([over, under], ignore_index=True)
    return both


def summarize_bets(df: pd.DataFrame, *, stake_col: str | None = None) -> dict[str, float | int]:
    """按生产实水口径汇总选单表现（赢半计红、输半计黑、走水不入去走胜率分母）。"""
    if df.empty:
        return dict(n=0, w=0, l=0, p=0, win_dec=0.0, u_sum=0.0, pnl=0.0, roi=0.0)
    u = df["side_unit"].to_numpy(dtype=np.float64)
    hk = df["side_hk"].to_numpy(dtype=np.float64)
    stake = np.ones(len(df), dtype=np.float64) if stake_col is None else df[stake_col].to_numpy(dtype=np.float64)
    real_u = np.where(u > 0.0, u * hk, u)
    w = int(np.sum(u > 0.0))
    l = int(np.sum(u < 0.0))
    p = int(np.sum(u == 0.0))
    dec = w + l
    pnl = float(np.sum(real_u * stake))
    tot_stake = float(np.sum(stake))
    return dict(
        n=int(len(df)),
        w=w,
        l=l,
        p=p,
        win_dec=round(100.0 * w / dec, 2) if dec else 0.0,
        u_sum=round(float(np.sum(u * stake)), 2),
        pnl=round(pnl, 2),
        roi=round(100.0 * pnl / tot_stake, 2) if tot_stake > 0 else 0.0,
    )


def diff_ledger(base_df: pd.DataFrame, cand_df: pd.DataFrame) -> tuple[dict, dict]:
    """计算候选选单相对基准的新增账单与移除账单（按 match_id + market_key + line + side_tag 唯一匹配）。"""
    ckey = lambda d: set(zip(d["match_id"], d["market_key"], d["line"], d["side_tag"]))
    k_base = ckey(base_df)
    k_cand = ckey(cand_df)
    added_mask = [k not in k_base for k in zip(cand_df["match_id"], cand_df["market_key"], cand_df["line"], cand_df["side_tag"])]
    removed_mask = [k not in k_cand for k in zip(base_df["match_id"], base_df["market_key"], base_df["line"], base_df["side_tag"])]
    return summarize_bets(cand_df.loc[added_mask]), summarize_bets(base_df.loc[removed_mask])


def select_match_top1(both: pd.DataFrame, rank_col: str, *, min_hk: float = 0.76, score_gate: float | None = None) -> pd.DataFrame:
    """在每场比赛内（水位 >= min_hk，可选评分门禁）按 rank_col 选唯一 Top-1 合约。"""
    pool = both.loc[both["side_hk"] >= min_hk].copy()
    if score_gate is not None:
        pool = pool.loc[pool["side_score"] >= score_gate]
    return (
        pool.sort_values([rank_col, "side_score", "market_key", "side_tag", "line"], ascending=[False, False, True, True, True], kind="mergesort")
        .drop_duplicates("match_id", keep="first")
        .reset_index(drop=True)
    )


def select_causal_matched_volume(both: pd.DataFrame, arm: str, base_picks: pd.DataFrame) -> pd.DataFrame:
    """严格因果月度阈值重选：每窗仅由历史前缀中 A 臂出单率决定本窗 EV 分位门槛。"""
    top1 = select_match_top1(both, f"{arm}_ev", min_hk=0.76)
    base_match_set = set(base_picks["match_id"].tolist())
    top1["is_base_selected"] = top1["match_id"].isin(base_match_set)
    windows = sorted(top1["window_id"].unique())
    picked_parts: list[pd.DataFrame] = []
    for i, wid in enumerate(windows):
        cur = top1.loc[top1["window_id"].eq(wid)]
        if i == 0:
            # 首个非冷启动窗无更早非冷启动 EV 前缀，保守使用自然正 EV 且高分门禁
            chosen = cur.loc[(cur[f"{arm}_ev"] >= 0.0) & (cur["side_score"] >= 1.80)]
        else:
            prev = top1.loc[top1["window_id"].isin(windows[:i])]
            target_rate = float(prev["is_base_selected"].mean())
            q_thr = float(np.quantile(prev[f"{arm}_ev"].to_numpy(dtype=np.float64), max(0.0, 1.0 - target_rate)))
            chosen = cur.loc[cur[f"{arm}_ev"] >= q_thr]
        picked_parts.append(chosen)
    return pd.concat(picked_parts, ignore_index=True)


def build_report(pred: pd.DataFrame, sel: pd.DataFrame) -> str:
    """生成 E2 完整机制消融与执行诊断报告。"""
    both = expand_two_sides(pred)

    # 匹配固定原单（955 笔覆盖非冷启动 30 窗 6 个全场大小盘）
    sel_cov = sel.merge(
        pred[[*KEY, *ARMS]],
        on=KEY,
        how="inner",
        validate="1:1",
    )
    sel_cov["side_hk"] = sel_cov["hk_odds"].astype(np.float64)
    sel_cov["side_unit"] = sel_cov["unit"].astype(np.float64)
    sel_cov["side_c"] = sel_cov["c"].astype(np.float64)
    for arm in ARMS:
        t_side = np.where(sel_cov["side_tag"].eq("over"), sel_cov[arm], 1.0 - sel_cov[arm])
        p_unb, w_v, l_v, ev = state_moments_from_rt(sel_cov["r"], t_side, sel_cov["side_c"], sel_cov["side_hk"])
        sel_cov[f"{arm}_t"] = t_side
        sel_cov[f"{arm}_p_unb"] = p_unb
        sel_cov[f"{arm}_eunit"] = w_v - l_v
        sel_cov[f"{arm}_ev"] = ev

    # 校验 A 臂复算的 t 和 ev 与原 selected.parquet 精确一致
    assert np.allclose(sel_cov["A_现役_t"], sel_cov["t"], atol=1e-6), "A 臂 t 与原单不一致"
    assert np.allclose(sel_cov["A_现役_ev"], sel_cov["ev"], atol=1e-5), "A 臂 EV 与原单不一致"

    dev_p = pred.loc[pred["season"].ne(REF_SEASON)].copy()
    cur_p = pred.loc[pred["season"].eq(REF_SEASON)].copy()
    dev_s = sel_cov.loc[sel_cov["season"].ne(REF_SEASON)].copy()
    cur_s = sel_cov.loc[sel_cov["season"].eq(REF_SEASON)].copy()

    lines: list[str] = [
        "# E2 实验报告 · 合约基率修正与冻结高分加权四臂对照",
        "",
        "2026-12-13 · 离线独立研究（未改动现役生产模型与配置）。主比较预先锁定为 **D_组合 vs A_现役**，B 与 C 拆解机制。",
        "",
        "## 1. 实验设置与硬口径",
        "",
        "- 数据复用：`EXP-V34-DRIFT` 30 个非冷启动月窗共 `28,046` 行（开发季 `2023-24`–`2025-26` 共 `25,585` 行；开放参考 `2026-27` 至 `12-03` 共 `2,461` 行），并从 `big5_v32_live_dataset.parquet` 100% 补齐 `under` 侧真实水位，覆盖现役原单 `955` 笔（开发 `905` / 开放 `50`）。",
        "- 四臂构造：全臂冻结现役边界概率 `r`，仅在 `ready_at <= cutoff & decision_as_of_utc < cutoff` 的非边界前缀上拟合 `t`，固定正则 `L2 = 10.0`（等价 `C = 0.1`）：",
        "  - `A_现役`：现役 `H0+F2` 因果前缀输出 `t`；",
        "  - `B_合约基率`：固定双泊松非边界基率 offset `logit(t_M)` + 合约支撑（`.0/.25/.75`、单队盘标记与低维交互）残差；",
        "  - `C_高分加权`：同现役特征，仅引入预测前冻结高分权重（基于基线 OOF `|z|`，`raw_w ∈ [1, 4]` 且按同场候选数归一）；",
        "  - `D_组合`：`B + C`。",
        "- 晋级红线：仅当 **D vs A** 在固定原单概率改善 **且** 到达接近原出单量的实际选择时，才具备进入下一阶段工程验证的资格；仅全池 Brier 改善一律不晋级。",
        "",
    ]

    def add_table(header: str, rows: list[list]) -> None:
        lines.append("| " + " | ".join(header.split("|")) + " |")
        lines.append("| " + " | ".join(["---"] * len(header.split("|"))) + " |")
        for r_row in rows:
            lines.append("| " + " | ".join(str(x) for x in r_row) + " |")
        lines.append("")

    # 2. 四臂机制消融（全池 & 固定原单）
    lines.extend(["## 2. 四臂机制消融表（全池 vs 固定原单）", ""])
    ablation_rows = []
    for scope_name, frame, is_sel in [
        ("开发全池", dev_p, False),
        ("开放全池", cur_p, False),
        ("开发固定原单", dev_s, True),
        ("开放固定原单", cur_s, True),
    ]:
        u_col = "side_unit" if is_sel else "unit"
        for arm in ARMS:
            t_col = f"{arm}_t" if is_sel else arm
            br, ll = three_state_metrics(frame["r"], frame[t_col], frame[u_col])
            # 条件校准：预测 E[unit] vs 实际 E[unit]
            if is_sel:
                pred_eu = float(frame[f"{arm}_eunit"].mean())
                act_eu = float(frame["side_unit"].mean())
            else:
                _, wv, lv, _ = state_moments_from_rt(frame["r"], frame[arm], frame["c"], frame["hk_odds"])
                pred_eu = float(np.mean(wv - lv))
                act_eu = float(frame["unit"].mean())
            ablation_rows.append([
                scope_name, arm, len(frame),
                f"{br.mean():.6f}", f"{ll.mean():.6f}",
                f"{pred_eu:+.4f}", f"{act_eu:+.4f}", f"{pred_eu - act_eu:+.4f}",
            ])
    add_table("范围|臂|样本|三状态 Brier|NegLogLoss|预测 E[u]|实际 E[u]|偏差", ablation_rows)

    # 配对比较（含主比较 D - A 与机制拆解）
    lines.extend(["### 开发季销售周配对差值（5,000 次重抽，负值表示前者更优）", ""])
    pair_specs = [
        ("D_组合 − A_现役（主比较）", "D_组合", "A_现役"),
        ("B_合约基率 − A_现役", "B_合约基率", "A_现役"),
        ("C_高分加权 − A_现役", "C_高分加权", "A_现役"),
        ("D_组合 − B_合约基率", "D_组合", "B_合约基率"),
        ("D_组合 − C_高分加权", "D_组合", "C_高分加权"),
    ]
    pair_rows = []
    for scope_name, frame, is_sel in [("开发全池", dev_p, False), ("开发固定原单", dev_s, True)]:
        u_col = "side_unit" if is_sel else "unit"
        briers = {}
        lls = {}
        for arm in ARMS:
            t_col = f"{arm}_t" if is_sel else arm
            briers[arm], lls[arm] = three_state_metrics(frame["r"], frame[t_col], frame[u_col])
        for label, a1, a2 in pair_specs:
            bm, blo, bhi = paired_week_ci(frame["sales_week"], briers[a1] - briers[a2])
            lm, llo, lhi = paired_week_ci(frame["sales_week"], lls[a1] - lls[a2], seed=3409)
            pair_rows.append([
                scope_name, label, len(frame),
                f"{bm:+.6f}", f"[{blo:+.6f}, {bhi:+.6f}]",
                f"{lm:+.6f}", f"[{llo:+.6f}, {lhi:+.6f}]",
            ])
    add_table("范围|对照|样本|Brier 差|Brier 95% CI|LL 差|LL 95% CI", pair_rows)

    # 分季拆解（固定原单 + 全池）
    lines.extend(["### 分季三状态 Brier（全池 / 固定原单）", ""])
    season_rows = []
    for season in sorted(pred["season"].unique()):
        sp = pred.loc[pred["season"].eq(season)]
        ss = sel_cov.loc[sel_cov["season"].eq(season)]
        for arm in ARMS:
            br_p, ll_p = three_state_metrics(sp["r"], sp[arm], sp["unit"])
            br_s, ll_s = three_state_metrics(ss["r"], ss[f"{arm}_t"], ss["side_unit"])
            season_rows.append([
                season, arm, len(sp), f"{br_p.mean():.6f}", f"{ll_p.mean():.6f}",
                len(ss), f"{br_s.mean():.6f}", f"{ll_s.mean():.6f}",
            ])
    add_table("赛季|臂|全池行|全池 Brier|全池 LL|原单行|原单 Brier|原单 LL", season_rows)

    # 3. 高分分层、合约小数与盘口类型诊断
    lines.extend(["## 3. 结构诊断（开发季全池，只解释机制、不逐格选赢家）", ""])
    dev_diag = dev_p.copy()
    for arm in ARMS:
        dev_diag[f"br_{arm}"], dev_diag[f"ll_{arm}"] = three_state_metrics(dev_diag["r"], dev_diag[arm], dev_diag["unit"])
    dev_diag["abs_band"] = pd.cut(dev_diag["score"].abs(), [0.0, 1.0, 1.4, 1.8, np.inf], right=False).astype(str)
    dev_diag["frac"] = (np.rint(dev_diag["line"] * 4.0).astype(int) % 4) * 0.25
    dev_diag["pool_type"] = np.where(dev_diag["market_key"].isin(TOTAL_MARKETS), "总盘", "单队盘")

    for title, col in [("按绝对评分分层", "abs_band"), ("按合约小数分拆", "frac"), ("按总盘 vs 单队盘", "pool_type")]:
        lines.extend([f"### {title}（相对 A_现役 的 Brier 差，负值更优）", ""])
        rows = []
        for g_val, g_df in dev_diag.groupby(col, sort=True):
            d_br, d_lo, d_hi = paired_week_ci(g_df["sales_week"], (g_df["br_D_组合"] - g_df["br_A_现役"]).to_numpy())
            b_br = float((g_df["br_B_合约基率"] - g_df["br_A_现役"]).mean())
            c_br = float((g_df["br_C_高分加权"] - g_df["br_A_现役"]).mean())
            d_ll = float((g_df["ll_D_组合"] - g_df["ll_A_现役"]).mean())
            rows.append([
                g_val, len(g_df),
                f"{b_br:+.6f}", f"{c_br:+.6f}", f"{d_br:+.6f}", f"[{d_lo:+.6f}, {d_hi:+.6f}]", f"{d_ll:+.6f}",
            ])
        add_table(f"{title}|样本|B−A Brier|C−A Brier|D−A Brier|D−A 95% CI|D−A LL", rows)

    # 4. 实际选择与执行评估（固定原单重估、VIP 分层、同场 Top-1、同季同量、因果阈值重选）
    lines.extend(["## 4. 实际推荐与执行层面评估", ""])

    # 4.1 固定原单 EV 转负过滤 + 生产真 VIP 分层检验（route_b_layered + L5b：is_s2_core & p_unb>=0.66 & ev>=0 或角球扩展提权）
    lines.extend(["### 4.1 固定原单 EV 转负过滤与生产真 VIP（route_b_layered + L5b）分层检验", ""])
    lines.extend(["注：生产真 VIP 须同时满足早临同大类共振（`is_s2_core`）且概率头达标（`p_unb>=0.66 & ev>=0`），或角球扩展开盘边际 `>=0.02` 提权；下表同步展示不败率与去走胜率。", ""])
    vip_rows = []
    for scope_name, frame in [("开发固定原单", dev_s), ("开放固定原单", cur_s)]:
        ext_boost = (
            frame["mcat"].astype(str).eq("corner")
            & pd.to_numeric(frame["ext_corner_open_edge"], errors="coerce").ge(0.02)
        )
        s2_core = frame["is_s2_core"].astype(bool)
        for arm in ARMS:
            # 仅移除原 EV>=0 但重估后转负的单
            rem_mask = (frame["ev"] >= 0.0) & (frame[f"{arm}_ev"] < 0.0)
            kept = frame.loc[~rem_mask]
            rem = frame.loc[rem_mask]
            s_kept = summarize_bets(kept, stake_col="stake_prod")
            s_rem = summarize_bets(rem)
            base_vip = (frame[f"{arm}_p_unb"] >= 0.66) & (frame[f"{arm}_ev"] >= 0.0)
            prod_vip = (s2_core & base_vip) | (ext_boost & (frame[f"{arm}_ev"] >= 0.0))
            v_df = frame.loc[prod_vip]
            r_df = frame.loc[~prod_vip]
            s_vip = summarize_bets(v_df)
            s_reg = summarize_bets(r_df)
            v_unb = 100.0 * (s_vip["w"] + s_vip["p"]) / s_vip["n"] if s_vip["n"] else 0.0
            r_unb = 100.0 * (s_reg["w"] + s_reg["p"]) / s_reg["n"] if s_reg["n"] else 0.0
            vip_rows.append([
                scope_name, arm,
                f"{s_kept['n']} ({s_kept['win_dec']:.2f}%)",
                f"{s_kept['pnl']:+.2f}u ({s_kept['roi']:+.2f}%)",
                f"{s_rem['n']} ({s_rem['w']}红/{s_rem['l']}黑/{s_rem['p']}走)",
                f"{s_vip['n']} (不败{v_unb:.1f}%, 胜{s_vip['win_dec']:.1f}%, {s_vip['roi']:+.1f}%)",
                f"{s_reg['n']} (不败{r_unb:.1f}%, 胜{s_reg['win_dec']:.1f}%, {s_reg['roi']:+.1f}%)",
            ])
    add_table("范围|臂|保留单(胜率)|保留 PnL(ROI)|EV转负移除(红/黑/走)|生产真VIP组(不败/去走/ROI)|常规组(不败/去走/ROI)", vip_rows)

    # 4.2 同场第一名（Top-1）对比：在 |score|>=1.8 & hk>=0.76 高分候选池内，按原 score vs 各臂 EV 选同场唯一 Top-1
    lines.extend(["### 4.2 高分池内同场第一名（side_score >= 1.80 & hk >= 0.76，每场至多 1 单）", ""])
    top1_rows = []
    base_top1_score = select_match_top1(both, "side_score", min_hk=0.76, score_gate=1.80)
    for scope_name, season_filter in [("开发季", lambda d: d["season"].ne(REF_SEASON)), ("开放季", lambda d: d["season"].eq(REF_SEASON))]:
        ref_t1 = base_top1_score.loc[season_filter(base_top1_score)]
        ref_s = summarize_bets(ref_t1)
        top1_rows.append([
            scope_name, "原分 score Top-1", ref_s["n"],
            f"{ref_s['w']}/{ref_s['l']}/{ref_s['p']}", f"{ref_s['win_dec']:.2f}%",
            f"{ref_s['u_sum']:+.1f}", f"{ref_s['pnl']:+.2f}u", f"{ref_s['roi']:+.2f}%", "—", "—",
        ])
        for arm in ARMS:
            cand_all = select_match_top1(both, f"{arm}_ev", min_hk=0.76, score_gate=1.80)
            cand = cand_all.loc[season_filter(cand_all)]
            cs = summarize_bets(cand)
            add_s, rem_s = diff_ledger(ref_t1, cand)
            top1_rows.append([
                scope_name, f"{arm} EV Top-1", cs["n"],
                f"{cs['w']}/{cs['l']}/{cs['p']}", f"{cs['win_dec']:.2f}%",
                f"{cs['u_sum']:+.1f}", f"{cs['pnl']:+.2f}u", f"{cs['roi']:+.2f}%",
                f"+{add_s['n']}({add_s['w']}红/{add_s['l']}黑/{add_s['p']}走)",
                f"-{rem_s['n']}({rem_s['w']}红/{rem_s['l']}黑/{rem_s['p']}走)",
            ])
    add_table("范围|同场选单规则|单数|红/黑/走|去走胜率|纯 unit|1u 实水 PnL|ROI|相对原分新增|相对原分移除", top1_rows)

    # 4.3 同季同量排序对照（诊断：全池每场按各臂 EV 取 Top-1，再按同季同量取 Top-K）
    lines.extend(["### 4.3 同季同量排序对照（诊断：不设 score>=1.8，每场按 EV 取 Top-1 后按季匹配原单量）", ""])
    eq_rows = []
    # 基准量：同池原分 Top-1 在各季的单数
    base_counts = base_top1_score.groupby("season").size().to_dict()
    for scope_name, season_filter in [("开发季", lambda d: d["season"].ne(REF_SEASON)), ("开放季", lambda d: d["season"].eq(REF_SEASON))]:
        ref_t1 = base_top1_score.loc[season_filter(base_top1_score)]
        ref_s = summarize_bets(ref_t1)
        eq_rows.append([
            scope_name, "原分 score Top-K", ref_s["n"],
            f"{ref_s['w']}/{ref_s['l']}/{ref_s['p']}", f"{ref_s['win_dec']:.2f}%",
            f"{ref_s['u_sum']:+.1f}", f"{ref_s['pnl']:+.2f}u", f"{ref_s['roi']:+.2f}%", "—", "—",
        ])
        for arm in ARMS:
            t1 = select_match_top1(both, f"{arm}_ev", min_hk=0.76)
            picked = pd.concat([
                g.nlargest(int(base_counts.get(s, 0)), f"{arm}_ev")
                for s, g in t1.groupby("season")
                if base_counts.get(s, 0) > 0
            ], ignore_index=True)
            cand = picked.loc[season_filter(picked)]
            cs = summarize_bets(cand)
            add_s, rem_s = diff_ledger(ref_t1, cand)
            eq_rows.append([
                scope_name, f"{arm} EV Top-K", cs["n"],
                f"{cs['w']}/{cs['l']}/{cs['p']}", f"{cs['win_dec']:.2f}%",
                f"{cs['u_sum']:+.1f}", f"{cs['pnl']:+.2f}u", f"{cs['roi']:+.2f}%",
                f"+{add_s['n']}({add_s['w']}红/{add_s['l']}黑/{add_s['p']}走)",
                f"-{rem_s['n']}({rem_s['w']}红/{rem_s['l']}黑/{rem_s['p']}走)",
            ])
    add_table("范围|同季同量规则|单数|红/黑/走|去走胜率|纯 unit|1u 实水 PnL|ROI|相对原分新增|相对原分移除", eq_rows)

    # 4.4 严格因果月度阈值重选（仅用历史前缀确定 EV 阈值，并对比 D vs A 的新增/移除账）
    lines.extend(["### 4.4 严格因果阈值重新选择与新增/移除账单（仅由历史前缀冻结当月 EV 门槛）", ""])
    causal_picks = {arm: select_causal_matched_volume(both, arm, base_top1_score) for arm in ARMS}
    causal_rows = []
    for scope_name, season_filter in [("开发季", lambda d: d["season"].ne(REF_SEASON)), ("开放季", lambda d: d["season"].eq(REF_SEASON))]:
        a_df = causal_picks["A_现役"].loc[season_filter(causal_picks["A_现役"])]
        for arm in ARMS:
            c_df = causal_picks[arm].loc[season_filter(causal_picks[arm])]
            cs = summarize_bets(c_df)
            if arm == "A_现役":
                add_txt, rem_txt = "基准", "基准"
            else:
                add_s, rem_s = diff_ledger(a_df, c_df)
                add_txt = f"+{add_s['n']}({add_s['w']}红/{add_s['l']}黑/{add_s['p']}走, {add_s['pnl']:+.2f}u)"
                rem_txt = f"-{rem_s['n']}({rem_s['w']}红/{rem_s['l']}黑/{rem_s['p']}走, {rem_s['pnl']:+.2f}u)"
            causal_rows.append([
                scope_name, arm, cs["n"],
                f"{cs['w']}/{cs['l']}/{cs['p']}", f"{cs['win_dec']:.2f}%",
                f"{cs['u_sum']:+.1f}", f"{cs['pnl']:+.2f}u", f"{cs['roi']:+.2f}%",
                add_txt, rem_txt,
            ])
    add_table("范围|因果阈值臂|单数|红/黑/走|去走胜率|纯 unit|1u 实水 PnL|ROI|相对 A 新增(PnL)|相对 A 移除(PnL)", causal_rows)

    # 4.5 严格因果执行：原高分门禁 + 各臂 EV >= 0
    lines.extend(["### 4.5 严格因果执行（原高分门禁 side_score >= 1.80 & hk >= 0.76 & EV >= 0，每场按 EV 取 Top-1）", ""])
    exec_rows = []
    exec_picks = {}
    for arm in ARMS:
        t1 = select_match_top1(both, f"{arm}_ev", min_hk=0.76, score_gate=1.80)
        exec_picks[arm] = t1.loc[t1[f"{arm}_ev"] >= 0.0].reset_index(drop=True)
    for scope_name, season_filter in [("开发季", lambda d: d["season"].ne(REF_SEASON)), ("开放季", lambda d: d["season"].eq(REF_SEASON))]:
        a_df = exec_picks["A_现役"].loc[season_filter(exec_picks["A_现役"])]
        for arm in ARMS:
            c_df = exec_picks[arm].loc[season_filter(exec_picks[arm])]
            cs = summarize_bets(c_df)
            if arm == "A_现役":
                add_txt, rem_txt = "基准", "基准"
            else:
                add_s, rem_s = diff_ledger(a_df, c_df)
                add_txt = f"+{add_s['n']}({add_s['w']}红/{add_s['l']}黑/{add_s['p']}走, {add_s['pnl']:+.2f}u)"
                rem_txt = f"-{rem_s['n']}({rem_s['w']}红/{rem_s['l']}黑/{rem_s['p']}走, {rem_s['pnl']:+.2f}u)"
            exec_rows.append([
                scope_name, arm, cs["n"],
                f"{cs['w']}/{cs['l']}/{cs['p']}", f"{cs['win_dec']:.2f}%",
                f"{cs['u_sum']:+.1f}", f"{cs['pnl']:+.2f}u", f"{cs['roi']:+.2f}%",
                add_txt, rem_txt,
            ])
    add_table("范围|执行臂|单数|红/黑/走|去走胜率|纯 unit|1u 实水 PnL|ROI|相对 A 新增(PnL)|相对 A 移除(PnL)", exec_rows)

    return "\n".join(lines) + "\n"


def main() -> int:
    t0 = perf_counter()
    print("[0/3] 读取 EXP-V34-DRIFT 缓存并补齐 under 侧真实水位...", flush=True)
    env, sel, _ = load_base_frames()
    print(f"[1/3] 输入准备完成（env={len(env)} 行，sel={len(sel)} 单，耗时 {perf_counter()-t0:.1f}s）", flush=True)

    pred = run_monthly_four_arms(env)
    pred_path = OUT_DIR / "e2_predictions.parquet"
    pred.to_parquet(pred_path, index=False)
    print(f"[2/3] 四臂预测已落盘：{pred_path.name}（累计 {perf_counter()-t0:.1f}s）", flush=True)

    report_md = build_report(pred, sel)
    report_path = OUT_DIR / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[3/3] 报告生成完成：{report_path}（总耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
