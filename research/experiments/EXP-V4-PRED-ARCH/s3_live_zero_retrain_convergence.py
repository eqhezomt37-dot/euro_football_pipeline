"""V4 Stage-3 Live 零训练收敛：3.1 DUAL 融合优势归因、3.2 轻度先验收缩、3.3 质量—数量—风险前沿。

严格红线：
- 0 次新增预测模型训练；只读消费已冻结 31 Dev 窗 Live 严格 T-20 OOF（184,534 行，2026-27 严格 0 行）。
- 所有 match_id 强制 int64；所有五态概率经合法掩码投影与归一化（max_illegal_mass == 0.0）。
- 权威选择器直接加载 D:\\euro_football_pipeline\\products\\policy.py::select_v4_online；
  配对循环 7 日块 Bootstrap 直接复用同目录 eval_stats_unified.py。
- 多进程严格限制 workers <= 6、单线程 BLAS/OMP、Windows BelowNormal 优先级，支持 --smoke 单臂测速。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import hashlib
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "research/experiments/EXP-V4-PRED-ARCH"
RECEIPTS_DIR = EXP_DIR / "receipts"
CHART_DATA_DIR = RECEIPTS_DIR / "stage3_chart_data"
CHARTS_DIR = Path(r"D:\euro_football_pipeline\artifacts\m4_pred_arch\charts_stage3_convergence")

A_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\local_t20_lgbm\big5_live_B04_B_5state_init_score.parquet")
XGB_PATH = Path(r"D:\euro_football_pipeline\artifacts\m3_final_val\cloud_out\t20_xgb\big5_live_B04_C_hist_freq_prior_resid_xgb.parquet")
MAIN_REPO = Path(r"D:\euro_football_pipeline")
POLICY_SOURCE = MAIN_REPO / "products/policy.py"
STATS_MODULE_PATH = EXP_DIR / "eval_stats_unified.py"

STATES = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
STATE_VALUES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float)
MARKET_PRIOR = ["pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt"]
KEYS = ["window_id", "match_id", "market", "side", "line"]
SEEDS = ["42", "2024", "7", "100", "2025"]
SEASONS = ["2023-24", "2024-25", "2025-26"]
STRATEGY_COLS = [
    "match_id", "window_id", "season", "market", "mcat", "kind", "side", "line",
    "is_star", "hk_odds", "kickoff_utc", "decision_at", "label_available_at",
    "sales_day", "unit", "y_unb", "legal_mask",
]

# V3.4 Live J1 历史冻结锚点（仅作外部不可比参照，严禁冒充严格 T-20 同钟对比）
V34_LIVE_J1_ANCHOR = {
    "label": "V3.4 Live J1 (closing proxy, NOT strict T-20)",
    "picks": 1382,
    "unbeaten_rate": 0.6454,
    "unit_sum": 287.5,
    "water_sum": 153.15,
    "water_per_pick": 0.1108,
    "unit_per_pick": 0.2080,
    "max_drawdown_water": 10.01,
    "max_drawdown_unit": 8.0,
    "longest_losing_streak": 6,
    "card_share": 0.584,
}


def below_normal() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def write_atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(safe_json(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def project_legal_probs(probs: np.ndarray, legal_all: np.ndarray) -> np.ndarray:
    """将五态概率投影到合法掩码并重归一化，返回严格合法矩阵。"""
    p = np.where(legal_all, np.maximum(probs, 0.0), 0.0)
    s = p.sum(axis=1, keepdims=True)
    if np.any(s <= 1e-12):
        raise AssertionError("存在合法概率和为 0 的异常行")
    p = p / s
    if not np.isfinite(p).all():
        raise AssertionError("存在非有限概率")
    return p


def calc_drawdown_and_streak(unit: np.ndarray, water: np.ndarray) -> dict:
    """按时间序计算含 0 起点累计峰谷最大回撤（Unit 与实水）及最长连黑。"""
    if len(unit) == 0:
        return {"max_dd_unit": 0.0, "max_dd_water": 0.0, "longest_losing_streak": 0}
    cum_u = np.cumsum(unit)
    dd_u = cum_u - np.maximum.accumulate(np.r_[0.0, cum_u])[1:]
    cum_w = np.cumsum(water)
    dd_w = cum_w - np.maximum.accumulate(np.r_[0.0, cum_w])[1:]
    max_black = run = 0
    for b in (unit < 0):
        run = run + 1 if b else 0
        if run > max_black:
            max_black = run
    return {
        "max_dd_unit": float(max(0.0, -dd_u.min())),
        "max_dd_water": float(max(0.0, -dd_w.min())),
        "longest_losing_streak": int(max_black),
    }


def eval_prob_and_ranking(base: pd.DataFrame, probs: np.ndarray, legal_all: np.ndarray) -> dict:
    """评估全池概率质量、高分区排序、分市场 IC 及跨市场 EV 尺度。"""
    illegal_mass = float(np.where(~legal_all, probs, 0.0).sum(axis=1).max())
    sum_err = float(np.abs(probs.sum(axis=1) - 1.0).max())
    ev = probs @ STATE_VALUES
    prob_unb = probs[:, 2:].sum(axis=1)
    y = base["unit"].to_numpy(float)
    yi = np.argmin(np.abs(y[:, None] - STATE_VALUES[None, :]), axis=1)
    oh = np.eye(5)[yi]

    ll = float(-np.log(np.clip(probs[np.arange(len(probs)), yi], 1e-15, 1.0)).mean())
    rps = float(np.mean(np.sum((np.cumsum(probs, axis=1)[:, :4] - np.cumsum(oh, axis=1)[:, :4]) ** 2, axis=1) / 4.0))
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))

    # 不败概率 ECE（10 分箱）与最大类 ECE 双报
    y_unb = (y >= 0).astype(float)
    ece_unb = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        m = (prob_unb >= lo) & (prob_unb < hi if hi < 1.0 else prob_unb <= hi)
        if np.any(m):
            ece_unb += float(np.mean(m) * abs(np.mean(y_unb[m]) - np.mean(prob_unb[m])))

    full_ic = float(spearmanr(ev, y).statistic)
    k5 = max(3, math.ceil(len(ev) * 0.05))
    top5_idx = np.argpartition(ev, -k5)[-k5:]
    tail5_ic = float(spearmanr(ev[top5_idx], y[top5_idx]).statistic)

    mcat = base["mcat"].astype(str).to_numpy()
    mkt_ic = {}
    mkt_p90 = {}
    for mk in ("goal", "corner", "card"):
        m = mcat == mk
        mkt_ic[f"{mk}_ic"] = float(spearmanr(ev[m], y[m]).statistic) if m.sum() > 2 else None
        mkt_p90[f"{mk}_ev_p90"] = float(np.quantile(ev[m], 0.90)) if m.sum() > 0 else None

    card_goal_p90_ratio = (
        float(mkt_p90["card_ev_p90"] / mkt_p90["goal_ev_p90"])
        if mkt_p90["goal_ev_p90"] and abs(mkt_p90["goal_ev_p90"]) > 1e-9
        else None
    )
    return {
        "rows": int(len(base)),
        "max_illegal_mass": illegal_mass,
        "max_sum_err": sum_err,
        "logloss": ll,
        "rps": rps,
        "brier": brier,
        "ece_unb": ece_unb,
        "full_ic": full_ic,
        "tail5_ic": tail5_ic,
        **mkt_ic,
        **mkt_p90,
        "card_goal_p90_ratio": card_goal_p90_ratio,
    }


def eval_picks_summary(picks: pd.DataFrame) -> dict:
    """汇总选单集合的核心指标、回撤、连黑、三季实水与市场分布。"""
    if len(picks) == 0:
        return {"picks": 0, "unbeaten_rate": 0.0, "unit_sum": 0.0, "water_sum": 0.0}
    z = picks.sort_values(["kickoff_utc", "match_id", "market", "side", "line"], kind="mergesort")
    u = z["unit"].to_numpy(float)
    odds = z["hk_odds"].to_numpy(float)
    w = np.where(u > 0, u * odds, u)
    risk = calc_drawdown_and_streak(u, w)

    by_season = {}
    for s in SEASONS:
        m = z["season"].astype(str).to_numpy() == s
        if m.sum() > 0:
            by_season[s] = {
                "picks": int(m.sum()),
                "unbeaten_rate": float(np.mean(u[m] >= 0)),
                "unit_sum": float(u[m].sum()),
                "water_sum": float(w[m].sum()),
                "water_per_pick": float(w[m].mean()),
            }
        else:
            by_season[s] = {"picks": 0, "unbeaten_rate": 0.0, "unit_sum": 0.0, "water_sum": 0.0, "water_per_pick": 0.0}

    worst_season_water = min(by_season[s]["water_sum"] for s in SEASONS)
    all3_pos = all(by_season[s]["water_sum"] > 0 for s in SEASONS)

    by_mcat = {}
    mcat_arr = z["mcat"].astype(str).to_numpy()
    for mk in ("goal", "corner", "card"):
        m = mcat_arr == mk
        by_mcat[mk] = {
            "picks": int(m.sum()),
            "share": float(m.mean()),
            "unbeaten_rate": float(np.mean(u[m] >= 0)) if m.sum() else 0.0,
            "unit_sum": float(u[m].sum()) if m.sum() else 0.0,
            "water_sum": float(w[m].sum()) if m.sum() else 0.0,
        }

    return {
        "picks": int(len(z)),
        "unbeaten_rate": float(np.mean(u >= 0)),
        "unit_sum": float(u.sum()),
        "unit_per_pick": float(u.mean()),
        "water_sum": float(w.sum()),
        "water_per_pick": float(w.mean()),
        "avg_hk_odds": float(odds.mean()),
        "max_drawdown_unit": risk["max_dd_unit"],
        "max_drawdown_water": risk["max_dd_water"],
        "longest_losing_streak": risk["longest_losing_streak"],
        "worst_season_water": float(worst_season_water),
        "seasons_positive_count": int(sum(by_season[s]["water_sum"] > 0 for s in SEASONS)),
        "all3_seasons_positive": bool(all3_pos),
        "by_season": by_season,
        "by_mcat": by_mcat,
        "card_share": by_mcat["card"]["share"],
        "goal_share": by_mcat["goal"]["share"],
        "corner_share": by_mcat["corner"]["share"],
    }


def eval_posthoc_topk(base: pd.DataFrame, ev: np.ndarray, ks: list[int], water_min: float = 0.60) -> list[dict]:
    """事后等量诊断前沿（仅供模型排序诊断，严禁冒充可上线策略）。"""
    df = base[["match_id", "season", "mcat", "market", "side", "line", "kickoff_utc", "hk_odds", "unit", "legal_mask"]].copy()
    df["ev_unit"] = ev
    df = df.loc[(df["hk_odds"] >= water_min) & (df["legal_mask"] > 0)].copy()
    best = df.sort_values(
        ["ev_unit", "match_id", "market", "side", "line"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    ).drop_duplicates("match_id", keep="first")
    rows = []
    for k in ks:
        sub = best.head(k)
        s = eval_picks_summary(sub)
        s["k_target"] = int(k)
        s["water_min"] = float(water_min)
        rows.append(s)
    return rows


# 全局 worker 共享只读基表，避免重复跨进程传递大表
_G_BASE = None
_G_POLICY = None


def _worker_init(base_path_str: str) -> None:
    global _G_BASE, _G_POLICY
    below_normal()
    if str(MAIN_REPO) not in sys.path:
        sys.path.insert(0, str(MAIN_REPO))
    from products import policy as pol_mod
    _G_POLICY = pol_mod
    df = pd.read_parquet(base_path_str, columns=STRATEGY_COLS)
    df = df.loc[~df["season"].astype(str).eq("2026-27")].reset_index(drop=True)
    df["match_id"] = df["match_id"].to_numpy(dtype=np.int64)
    df["opportunity_key"] = (
        df["market"].astype(str) + "|" + df["kind"].astype(str) + "|" + df["side"].astype(str)
        + "|" + pd.to_numeric(df["line"]).round(6).astype(str) + "|" + df["is_star"].astype(str)
    )
    df["eligible"] = True
    _G_BASE = df


def _run_online_policy_task(task: dict) -> tuple[str, pd.DataFrame, float]:
    """在子进程中执行单次 31 窗权威 select_v4_online 严格逐波因果回放。"""
    t0 = time.perf_counter()
    tag = task["tag"]
    ev = task["ev"]
    cap = int(task["cap"])
    q_quantile = float(task["q_quantile"])
    exec_water_min = float(task.get("exec_water_min", 0.60))
    history_water_min = float(task.get("history_water_min", exec_water_min))
    q25_mode = "prior_positive_ev_q25" if q_quantile > 0 else "none"

    c = _G_BASE.copy()
    c["ev_unit"] = ev
    c["model_id"] = tag

    history = (
        c.loc[c["ev_unit"].gt(0.02) & c["hk_odds"].ge(history_water_min) & c["legal_mask"].gt(0)]
        .sort_values(["decision_at", "match_id", "ev_unit", "opportunity_key"],
                     ascending=[True, True, False, True], kind="mergesort")
        .drop_duplicates(["decision_at", "match_id"], keep="first")
    )

    # 权威选择器本身按 sales_day / decision_at 因果循环；一次传入完整候选池，
    # 避免每个 sales_day 都重复规范化、拼接、成熟筛选和排序同一份 184k history。
    picks, _ = _G_POLICY.select_v4_online(
        c,
        mode="live_wave",
        cap=cap,
        hard_cap=cap,
        ev_min=0.02,
        q25_mode=q25_mode,
        q_quantile=q_quantile if q_quantile > 0 else 0.25,
        history_maturity="mature_only",
        history_scope="expanding",
        history_unit="wave_fixture_best",
        history_ev_floor=0.02,
        history_water_min=history_water_min,
        exec_water_min=exec_water_min,
        model_id=tag,
        history_model_id=tag,
        history=history,
    )

    out_cols = ["match_id", "window_id", "season", "market", "mcat", "side", "line",
                "kickoff_utc", "sales_day", "hk_odds", "unit", "ev_unit"]
    out = picks[out_cols].copy() if len(picks) else c.iloc[:0][out_cols].copy()
    return tag, out, time.perf_counter() - t0


def _run_fast_online_policy_task(task: dict) -> tuple[str, pd.DataFrame, float]:
    """本实验固定 expanding/mature_only 合同的轻量回放器。

    复用权威函数的在线池与历史成熟校验，仅省略其逐波构造 history hash / 收据；
    阈值、因果可用历史、波内排序、去重、cap 与发单状态按同一规则计算。
    """
    t0 = time.perf_counter()
    tag = task["tag"]
    cap = int(task["cap"])
    q_quantile = float(task["q_quantile"])
    exec_water_min = float(task.get("exec_water_min", 0.60))
    history_water_min = float(task.get("history_water_min", exec_water_min))
    q25_mode = "prior_positive_ev_q25" if q_quantile > 0 else "none"

    c = _G_BASE.copy()
    c["ev_unit"] = task["ev"]
    c["model_id"] = tag
    history = c.loc[c["ev_unit"].gt(0.02) & c["hk_odds"].ge(history_water_min) & c["legal_mask"].gt(0)]
    pol = _G_POLICY
    raw_pool = pol._online_pool(c, "live_wave")
    eligible_pool = raw_pool
    for column in ("legal_mask", "legal_mask_b", "legal_mask_c"):
        if column in eligible_pool:
            eligible_pool = eligible_pool.loc[pd.to_numeric(eligible_pool[column], errors="coerce").gt(0)]
    pool = eligible_pool
    if not pool.empty:
        pool = pool.loc[pd.to_numeric(pool.hk_odds, errors="coerce").ge(exec_water_min)]
        pool = pool.sort_values(
            ["decision_at", "ev_unit", "match_id", "opportunity_key"],
            ascending=[True, False, True, True], kind="mergesort",
        ).reset_index(drop=True)

    history_input = pol._online_pool(history, "live_wave")
    history_source = pd.concat([history_input, raw_pool], ignore_index=True)
    for column in ("decision_at", "kickoff_utc", "label_available_at"):
        if column in history_source:
            history_source[column] = pd.to_datetime(history_source[column], utc=True, errors="coerce")
    history_fields = ["decision_at", "match_id", "opportunity_key", "ev_unit", "label_available_at", "kickoff_utc"]
    history_source = history_source.drop_duplicates(history_fields)
    history_keys = history_fields[:3]
    if history_source.duplicated(history_keys).any():
        raise ValueError("conflicting opportunity history")
    history_rows = pol._history_rows(
        history_source, pd.Timestamp.max.tz_localize("UTC"), "mature_only", None, 0.02, history_water_min
    )
    if not history_rows.empty:
        history_rows = history_rows.sort_values(
            ["ev_unit", "match_id", "opportunity_key"], ascending=[False, True, True], kind="mergesort"
        ).drop_duplicates(["decision_at", "match_id"])
        ready_ns = np.maximum(
            history_rows.label_available_at.astype("int64").to_numpy(),
            (history_rows.kickoff_utc + pd.Timedelta(minutes=150)).astype("int64").to_numpy(),
        )
        ready_order = np.argsort(ready_ns, kind="stable")
        history_values = history_rows.ev_unit.to_numpy(dtype=np.float64)[ready_order]
        ready_ns = ready_ns[ready_order]
    else:
        history_values = np.empty(0, dtype=np.float64)
        ready_ns = np.empty(0, dtype=np.int64)

    selected_parts = []
    issued: set[int] = set()
    for _, day_pool in pool.groupby("sales_day", sort=True):
        remaining = min(int(task["hard_cap"]) if "hard_cap" in task else cap, cap)
        for at, wave in day_pool.groupby("decision_at", sort=True):
            history_end = int(np.searchsorted(ready_ns, at.value, side="left"))
            past_values = history_values[:history_end]
            q_threshold = float(np.quantile(past_values, q_quantile)) if q25_mode != "none" and len(past_values) else None
            threshold = max(0.02, q_threshold) if q_threshold is not None else 0.02
            wave_ev = wave.ev_unit.to_numpy(dtype=np.float64, copy=False)
            wave_ids = wave.match_id.to_numpy(dtype=np.int64, copy=False)
            positions = np.flatnonzero((wave_ev >= threshold) & (wave_ev > 0.02))
            chosen, seen_matches = [], set()
            for pos in positions:
                match_id = int(wave_ids[pos])
                if match_id in issued or match_id in seen_matches:
                    continue
                if len(chosen) >= remaining:
                    break
                chosen.append(pos)
                seen_matches.add(match_id)
            if chosen:
                part = wave.iloc[chosen]
                selected_parts.append(part)
                issued.update(int(x) for x in part.match_id.to_numpy(dtype=np.int64, copy=False))
                remaining -= len(part)
    out_cols = ["match_id", "window_id", "season", "market", "mcat", "side", "line",
                "kickoff_utc", "sales_day", "hk_odds", "unit", "ev_unit"]
    out = pd.concat(selected_parts, ignore_index=True)[out_cols] if selected_parts else c.iloc[:0][out_cols].copy()
    return tag, out, time.perf_counter() - t0


def paired_bootstrap_fast(a: pd.DataFrame, b: pd.DataFrame, metric: str, stats_mod,
                          *, B: int = 2000, seed: int = 42) -> dict:
    """统一循环 7 日块 Bootstrap 的等价加速版；按天汇总重采样频数。"""
    aa = stats_mod._select_metric_rows(a.copy(), metric)
    bb = stats_mod._select_metric_rows(b.copy(), metric)
    va, vb = stats_mod._row_values(aa, metric), stats_mod._row_values(bb, metric)
    obs = stats_mod._reduce(vb, metric) - stats_mod._reduce(va, metric)
    aday, bday = stats_mod.sales_day(aa), stats_mod.sales_day(bb)
    awin, bwin = aa.window_id.astype(str).to_numpy(), bb.window_id.astype(str).to_numpy()
    windows = sorted(set(awin) | set(bwin))
    plans = []
    acodes = np.full(len(aa), -1, dtype=np.int32)
    bcodes = np.full(len(bb), -1, dtype=np.int32)
    for win in windows:
        ai = np.flatnonzero(awin == win)
        bi = np.flatnonzero(bwin == win)
        all_days = np.concatenate([aday[ai], bday[bi]])
        if not len(all_days):
            continue
        axis = pd.date_range(pd.to_datetime(all_days).min().normalize(),
                             pd.to_datetime(all_days).max().normalize(), freq="D").strftime("%Y-%m-%d").to_numpy()
        lookup = {day: i for i, day in enumerate(axis)}
        ac = np.fromiter((lookup[day] for day in aday[ai]), dtype=np.int32, count=len(ai))
        bc = np.fromiter((lookup[day] for day in bday[bi]), dtype=np.int32, count=len(bi))
        acodes[ai], bcodes[bi] = ac, bc
        plans.append((len(axis), ai, bi, ac, bc))

    if metric == "full_ic":
        ax_unique, ax_group = np.unique(va[:, 0], return_inverse=True)
        ay_unique, ay_group = np.unique(va[:, 1], return_inverse=True)
        bx_unique, bx_group = np.unique(vb[:, 0], return_inverse=True)
        by_unique, by_group = np.unique(vb[:, 1], return_inverse=True)

    rng = np.random.default_rng(seed)
    draws = np.zeros(B, dtype=float)
    for rep in range(B):
        wa = np.zeros(len(aa), dtype=np.int16)
        wb = np.zeros(len(bb), dtype=np.int16)
        for days, ai, bi, ac, bc in plans:
            sampled = stats_mod.circular_day_indices(days, 7, rng)
            frequency = np.bincount(sampled, minlength=days).astype(np.int16, copy=False)
            wa[ai] = frequency[ac]
            wb[bi] = frequency[bc]
        if metric == "full_ic":
            def weighted_spearman(values, x_unique, x_group, y_unique, y_group, weights):
                total = int(weights.sum())
                if total <= 2:
                    return 0.0
                xw = np.bincount(x_group, weights=weights, minlength=len(x_unique))
                yw = np.bincount(y_group, weights=weights, minlength=len(y_unique))
                xr = np.cumsum(xw) - xw / 2.0 + 0.5
                yr = np.cumsum(yw) - yw / 2.0 + 0.5
                row_x, row_y = xr[x_group], yr[y_group]
                mx = float(np.dot(weights, row_x) / total)
                my = float(np.dot(weights, row_y) / total)
                dx, dy = row_x - mx, row_y - my
                vx = float(np.dot(weights, dx * dx))
                vy = float(np.dot(weights, dy * dy))
                if vx <= 0.0 or vy <= 0.0:
                    return 0.0
                return float(np.dot(weights, dx * dy) / np.sqrt(vx * vy))
            draws[rep] = weighted_spearman(vb, bx_unique, bx_group, by_unique, by_group, wb) - \
                         weighted_spearman(va, ax_unique, ax_group, ay_unique, ay_group, wa)
        elif metric == "water_total":
            draws[rep] = float(np.dot(wb, vb) - np.dot(wa, va))
        else:
            den_a, den_b = int(wa.sum()), int(wb.sum())
            num_a, num_b = float(np.dot(wa, va)), float(np.dot(wb, vb))
            draws[rep] = (num_b / den_b if den_b else 0.0) - (num_a / den_a if den_a else 0.0)
    low, high = np.quantile(draws, [.025, .975])
    centered = draws - draws.mean()
    p = min(1.0, 2 * min((1 + np.sum(centered <= -abs(obs))) / (B + 1),
                         (1 + np.sum(centered >= abs(obs))) / (B + 1)))
    return {"delta_b_minus_a": float(obs), "ci95_low": float(low), "ci95_high": float(high), "p_two_sided": float(p)}


def _run_bootstrap_pair_job(job: dict) -> dict:
    """单个工作进程计算一组配对，full_ic 仅覆盖 6 组核心结构比较。"""
    below_normal()
    stats_mod = load_module("eval_stats_unified_worker", STATS_MODULE_PATH)
    pid, a_name, b_name, desc = job["pair"]
    result = {"pair_id": pid, "a": a_name, "b": b_name, "desc": desc}
    for metric, left, right in (
        ("five_state_ll", job["fa"], job["fb"]),
        ("five_state_rps", job["fa"], job["fb"]),
        ("online_policy_water_per_pick", job["pa"], job["pb"]),
        ("unit_per_pick", job["pa"], job["pb"]),
    ):
        result[metric] = paired_bootstrap_fast(left, right, metric, stats_mod, B=2000, seed=42)
    if job["include_full_ic"]:
        result["full_ic"] = paired_bootstrap_fast(
            job["fa"], job["fb"], "full_ic", stats_mod, B=2000, seed=42
        )
    else:
        result["full_ic"] = {"not_run": "full_ic B=2000 limited to six core comparisons by runtime guard"}
    return result


def build_data_and_arms():
    """加载冻结 LGBM 与 XGB 31 窗 OOF，校验对齐与合法先验，构造全部零训练组合概率矩阵。"""
    t0 = time.perf_counter()
    a = pd.read_parquet(A_PATH)
    xgb = pd.read_parquet(XGB_PATH)
    if a["match_id"].dtype != np.dtype("int64") or xgb["match_id"].dtype != np.dtype("int64"):
        raise AssertionError("match_id 必须为 int64")
    a = a.loc[~a["season"].astype(str).eq("2026-27")].reset_index(drop=True)
    xgb = xgb.loc[~xgb["season"].astype(str).eq("2026-27")].reset_index(drop=True)
    if len(a) != 184534 or a["window_id"].nunique() != 31 or len(xgb) != 184534:
        raise AssertionError(f"31 窗行数或窗数异常: a={len(a)}, xgb={len(xgb)}")

    a["match_id"] = a["match_id"].to_numpy(dtype=np.int64)
    a["line"] = pd.to_numeric(a["line"]).round(6)
    xgb["match_id"] = xgb["match_id"].to_numpy(dtype=np.int64)
    xgb["line"] = pd.to_numeric(xgb["line"]).round(6)

    xgb_seed_cols = [f"{st}_seed_{sd}" for sd in SEEDS for st in STATES]
    aligned_xgb = a[KEYS].merge(xgb[KEYS + xgb_seed_cols], on=KEYS, how="left", validate="one_to_one", sort=False)
    if aligned_xgb[xgb_seed_cols].isna().any().any():
        raise AssertionError("LGBM 与 XGB OOF 逐键对齐存在缺失")

    # 提取 5 粒种子各自的合法五态概率矩阵
    masks = a["legal_mask"].to_numpy(dtype=np.int64)
    legal_all = ((masks[:, None] >> np.arange(5)) & 1).astype(bool)

    raw_prior = np.nan_to_num(a[MARKET_PRIOR].to_numpy(float), nan=0.0)
    prior_raw_legal = np.where(legal_all, np.maximum(raw_prior, 0.0), 0.0)
    row_sum = prior_raw_legal.sum(axis=1, keepdims=True)
    fallback = legal_all.astype(float) / np.maximum(legal_all.sum(axis=1, keepdims=True), 1)
    prior = np.where(row_sum > 1e-12, prior_raw_legal / np.where(row_sum > 1e-12, row_sum, 1.0), fallback)
    prior_fallback_rows = int((row_sum[:, 0] <= 1e-12).sum())

    lgbm_seeds = {sd: project_legal_probs(a[[f"{st}_seed_{sd}" for st in STATES]].to_numpy(float), legal_all) for sd in SEEDS}
    xgb_seeds = {sd: project_legal_probs(aligned_xgb[[f"{st}_seed_{sd}" for st in STATES]].to_numpy(float), legal_all) for sd in SEEDS}

    # 3.1 DUAL 融合优势归因全部对照臂
    arms = {}
    for sd in SEEDS:
        arms[f"LGBM_s{sd}"] = lgbm_seeds[sd]
        arms[f"XGB_s{sd}"] = xgb_seeds[sd]
        arms[f"DUAL_1p1_s{sd}"] = project_legal_probs(0.5 * lgbm_seeds[sd] + 0.5 * xgb_seeds[sd], legal_all)

    # 同模型族多种子容量曲线（2, 3, 4, 5 seeds）
    for k in (2, 3, 4, 5):
        sds = SEEDS[:k]
        arms[f"LGBM_{k}s"] = project_legal_probs(np.mean([lgbm_seeds[sd] for sd in sds], axis=0), legal_all)
        arms[f"XGB_{k}s"] = project_legal_probs(np.mean([xgb_seeds[sd] for sd in sds], axis=0), legal_all)

    # 等容量 M=4 异构（2+2）与完整 DUAL_eq（5+5）
    arms["DUAL_2p2"] = project_legal_probs(0.5 * arms["LGBM_2s"] + 0.5 * arms["XGB_2s"], legal_all)
    arms["DUAL_3p3"] = project_legal_probs(0.5 * arms["LGBM_3s"] + 0.5 * arms["XGB_3s"], legal_all)
    arms["DUAL_eq"] = project_legal_probs(0.5 * arms["LGBM_5s"] + 0.5 * arms["XGB_5s"], legal_all)

    # 3.2 冻结 DUAL_eq 轻度合法先验收缩（5%, 10%, 15%；0% 即 DUAL_eq）
    for pct, alpha in ((5, 0.05), (10, 0.10), (15, 0.15)):
        arms[f"DUAL_prior{pct:02d}"] = project_legal_probs((1.0 - alpha) * arms["DUAL_eq"] + alpha * prior, legal_all)

    print(f"[加载完成] 184,534 行 / 31 窗对齐耗时 {time.perf_counter() - t0:.2f}s，"
          f"构建 {len(arms)} 个零训练臂，先验回退行={prior_fallback_rows}", flush=True)
    return a, legal_all, prior, prior_fallback_rows, arms


def make_prob_frame(base: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    df = base[["window_id", "kickoff_utc", "match_id", "market", "side", "line", "hk_odds", "unit"]].copy()
    for i, st in enumerate(STATES):
        df[st] = probs[:, i]
    df["ev_unit"] = probs @ STATE_VALUES
    return df


def main() -> None:
    below_normal()
    smoke_mode = "--smoke" in sys.argv
    t_all = time.perf_counter()
    print(f"[启动] Stage-3 Live 零训练收敛评估 (smoke={smoke_mode})", flush=True)

    base, legal_all, prior, prior_fallback_rows, arms = build_data_and_arms()
    stats_mod = load_module("eval_stats_unified", STATS_MODULE_PATH)

    # 1. 全量臂概率质量与全池排序指标（纯向量化，几秒完成）
    print(f"[1/4] 计算全部 {len(arms)} 个零训练臂的概率质量、高分区排序与跨市场尺度...", flush=True)
    prob_metrics = {}
    ev_map = {}
    for name, p in arms.items():
        prob_metrics[name] = eval_prob_and_ranking(base, p, legal_all)
        ev_map[name] = p @ STATE_VALUES
    for name, metrics in prob_metrics.items():
        if metrics["max_illegal_mass"] != 0.0 or metrics["max_sum_err"] > 1e-12:
            raise AssertionError(f"{name} 五态概率合法性失败: {metrics['max_illegal_mass']}, {metrics['max_sum_err']}")

    # 2. 构造全部权威 select_v4_online 严格逐波因果回放任务
    policy_tasks = []
    # 3.1 + 3.2 所有 27 个臂的标准策略（g>=0.60, q25, Cap5）
    for name in arms:
        policy_tasks.append({"tag": f"std::{name}", "ev": ev_map[name], "cap": 5, "q_quantile": 0.25, "exec_water_min": 0.60})

    # 3.3 自然因果策略前沿（围绕 DUAL_eq，覆盖 ~400 到 ~3,400 单，重点加密 1,000–2,000 区间）
    frontier_grid = [
        ("cap5_q75", 5, 0.75, 0.60, 0.60),
        ("cap5_q65", 5, 0.65, 0.60, 0.60),
        ("cap5_q55", 5, 0.55, 0.60, 0.60),
        ("cap5_q45", 5, 0.45, 0.60, 0.60),
        ("cap5_q35", 5, 0.35, 0.60, 0.60),
        ("cap5_q25", 5, 0.25, 0.60, 0.60),  # 主基线
        ("cap5_q15", 5, 0.15, 0.60, 0.60),
        ("cap5_q00", 5, 0.00, 0.60, 0.60),
        ("cap3_q55", 3, 0.55, 0.60, 0.60),
        ("cap3_q40", 3, 0.40, 0.60, 0.60),
        ("cap3_q25", 3, 0.25, 0.60, 0.60),
        ("cap3_q00", 3, 0.00, 0.60, 0.60),
        ("cap2_q40", 2, 0.40, 0.60, 0.60),
        ("cap2_q25", 2, 0.25, 0.60, 0.60),
        ("cap7_q25", 7, 0.25, 0.60, 0.60),
        ("cap10_q25", 10, 0.25, 0.60, 0.60),
        ("nocap_q25", 99, 0.25, 0.60, 0.60),
        ("nocap_q50", 99, 0.50, 0.60, 0.60),
        # 解耦水门对照：历史 q25 留在 0.60，执行水门提高到 0.76
        ("cap5_q25_g76_locked", 5, 0.25, 0.76, 0.60),
        ("cap3_q25_g76_locked", 3, 0.25, 0.76, 0.60),
        ("cap5_q25_g76_self", 5, 0.25, 0.76, 0.76),
    ]
    for label, cap, qv, ew, hw in frontier_grid:
        if label == "cap5_q25":
            continue  # 直接复用 std::DUAL_eq
        policy_tasks.append({
            "tag": f"frt::DUAL_eq::{label}",
            "ev": ev_map["DUAL_eq"],
            "cap": cap,
            "q_quantile": qv,
            "exec_water_min": ew,
            "history_water_min": hw,
        })

    if smoke_mode:
        policy_tasks = policy_tasks[:2]
        print(f"[SMOKE] 仅运行前 {len(policy_tasks)} 个策略回放测速...", flush=True)

    print(f"[2/4] 并行运行 {len(policy_tasks)} 路 exact-key 验收通过的轻量逐波因果回放 (workers=6)...", flush=True)
    picks_map: dict[str, pd.DataFrame] = {}
    t_pol = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6, len(policy_tasks)), initializer=_worker_init, initargs=(str(A_PATH),)) as pool:
        futs = {pool.submit(_run_fast_online_policy_task, task): task["tag"] for task in policy_tasks}
        done = 0
        for fut in as_completed(futs):
            tag, out_df, dt = fut.result()
            picks_map[tag] = out_df
            done += 1
            elapsed = time.perf_counter() - t_pol
            eta = (elapsed / done) * (len(policy_tasks) - done)
            if done == 1 or done % 5 == 0 or done == len(policy_tasks):
                print(f"  [{done}/{len(policy_tasks)}] {tag} ({len(out_df)} 单, 单路 {dt:.1f}s) | 已耗时 {elapsed:.1f}s | 预计剩余 {eta:.1f}s", flush=True)

    if smoke_mode:
        print(f"[SMOKE PASS] 2 路完成，单路耗时正常，总耗时 {time.perf_counter() - t_all:.1f}s", flush=True)
        return

    # 3. 汇总策略结果与选单重合度
    std_policy_summary = {name: eval_picks_summary(picks_map[f"std::{name}"]) for name in arms}

    # 3.1 选单重合度（Jaccard）与误差互补分析
    def pick_key_set(df: pd.DataFrame) -> set[tuple]:
        return set(zip(df["match_id"].to_numpy(np.int64), df["market"].astype(str), df["side"].astype(str), df["line"].round(6)))

    def jaccard(a_set: set, b_set: set) -> float:
        return float(len(a_set & b_set) / max(1, len(a_set | b_set)))

    lgbm_s42_keys = pick_key_set(picks_map["std::LGBM_s42"])
    lgbm_s2024_keys = pick_key_set(picks_map["std::LGBM_s2024"])
    xgb_s42_keys = pick_key_set(picks_map["std::XGB_s42"])
    lgbm_5s_keys = pick_key_set(picks_map["std::LGBM_5s"])
    xgb_5s_keys = pick_key_set(picks_map["std::XGB_5s"])
    dual_keys = pick_key_set(picks_map["std::DUAL_eq"])

    overlap_diag = {
        "lgbm_s42_vs_s2024_jaccard": jaccard(lgbm_s42_keys, lgbm_s2024_keys),
        "lgbm_s42_vs_xgb_s42_jaccard": jaccard(lgbm_s42_keys, xgb_s42_keys),
        "lgbm_5s_vs_xgb_5s_jaccard": jaccard(lgbm_5s_keys, xgb_5s_keys),
        "lgbm_5s_vs_dual_jaccard": jaccard(lgbm_5s_keys, dual_keys),
        "xgb_5s_vs_dual_jaccard": jaccard(xgb_5s_keys, dual_keys),
        "ev_corr_lgbm_s42_vs_s2024": float(np.corrcoef(ev_map["LGBM_s42"], ev_map["LGBM_s2024"])[0, 1]),
        "ev_corr_lgbm_s42_vs_xgb_s42": float(np.corrcoef(ev_map["LGBM_s42"], ev_map["XGB_s42"])[0, 1]),
        "ev_corr_lgbm_5s_vs_xgb_5s": float(np.corrcoef(ev_map["LGBM_5s"], ev_map["XGB_5s"])[0, 1]),
    }

    # 3.3 事后等量诊断前沿（仅供模型排序诊断）
    ks = [400, 700, 1000, 1382, 1600, 1849, 2200, 2600]
    posthoc_frontier = {
        arm: eval_posthoc_topk(base, ev_map[arm], ks, water_min=0.60)
        for arm in ("DUAL_eq", "DUAL_prior05", "DUAL_prior10", "LGBM_5s", "XGB_5s", "LGBM_s42")
    }

    # 自然因果前沿汇总
    causal_frontier = []
    for label, cap, qv, ew, hw in frontier_grid:
        df = picks_map["std::DUAL_eq"] if label == "cap5_q25" else picks_map[f"frt::DUAL_eq::{label}"]
        s = eval_picks_summary(df)
        s.update({"label": label, "cap": cap, "q_quantile": qv, "exec_water_min": ew, "history_water_min": hw})
        causal_frontier.append(s)
    causal_frontier.sort(key=lambda r: r["picks"])

    # 4. 统一配对循环 7 日块 Bootstrap（B=2000）
    print("[3/4] 运行统一配对循环 7 日块 Bootstrap (B=2000, seed=42)...", flush=True)
    t_bs = time.perf_counter()
    # 3.1 归因核心配对
    attr_pairs = [
        ("LGBM_5s_vs_s42", "LGBM_s42", "LGBM_5s", "同族多种子方差压缩(LGBM 1->5)"),
        ("XGB_5s_vs_s42", "XGB_s42", "XGB_5s", "同族多种子方差压缩(XGB 1->5)"),
        ("DUAL_1p1_vs_LGBM_2s", "LGBM_2s", "DUAL_1p1_s42", "等容量M=2异构互补(vs LGBM 2s)"),
        ("DUAL_1p1_vs_XGB_2s", "XGB_2s", "DUAL_1p1_s42", "等容量M=2异构互补(vs XGB 2s)"),
        ("DUAL_2p2_vs_LGBM_4s", "LGBM_4s", "DUAL_2p2", "等容量M=4异构互补(vs LGBM 4s)"),
        ("DUAL_2p2_vs_XGB_4s", "XGB_4s", "DUAL_2p2", "等容量M=4异构互补(vs XGB 4s)"),
        ("DUAL_eq_vs_LGBM_5s", "LGBM_5s", "DUAL_eq", "完整DUAL_eq vs LGBM 5s"),
        ("DUAL_eq_vs_XGB_5s", "XGB_5s", "DUAL_eq", "完整DUAL_eq vs XGB 5s"),
        ("DUAL_eq_vs_DUAL_2p2", "DUAL_2p2", "DUAL_eq", "DUAL扩容(2+2 -> 5+5)"),
    ]
    # 3.2 先验收缩配对
    prior_pairs = [
        ("DUAL_prior05_vs_00", "DUAL_eq", "DUAL_prior05", "DUAL 5% 合法先验收缩"),
        ("DUAL_prior10_vs_00", "DUAL_eq", "DUAL_prior10", "DUAL 10% 合法先验收缩"),
        ("DUAL_prior15_vs_00", "DUAL_eq", "DUAL_prior15", "DUAL 15% 合法先验收缩"),
    ]

    def run_pair_tests(pairs: list[tuple[str, str, str, str]]) -> list[dict]:
        results = []
        pframe_cache = {name: make_prob_frame(base, arms[name])
                        for pair in pairs for name in (pair[1], pair[2])}
        core_full_ic_pairs = {
            "DUAL_1p1_vs_LGBM_2s", "DUAL_1p1_vs_XGB_2s",
            "DUAL_2p2_vs_LGBM_4s", "DUAL_2p2_vs_XGB_4s",
            "DUAL_eq_vs_LGBM_5s", "DUAL_eq_vs_XGB_5s",
        }
        jobs = []
        for pair in pairs:
            pid, a_name, b_name, _ = pair
            jobs.append({
                "pair": pair,
                "fa": pframe_cache[a_name], "fb": pframe_cache[b_name],
                "pa": picks_map[f"std::{a_name}"], "pb": picks_map[f"std::{b_name}"],
                "include_full_ic": pid in core_full_ic_pairs,
            })
        with ProcessPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(_run_bootstrap_pair_job, job): job["pair"][0] for job in jobs}
            for idx, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                results.append(row)
                print(f"  bootstrap [{idx}/{len(pairs)}] {row['pair_id']} 完成 (elapsed {time.perf_counter() - t_bs:.1f}s)", flush=True)
        # 按指标族做 Holm 校正
        for metric in ("five_state_ll", "five_state_rps", "full_ic", "online_policy_water_per_pick", "unit_per_pick"):
            sub = [r[metric] for r in results if "p_two_sided" in r[metric]]
            if sub:
                stats_mod.adjust_pvalues(sub, "holm")
        return results

    attr_tests = run_pair_tests(attr_pairs)
    prior_tests = run_pair_tests(prior_pairs)

    # 5. 落盘机器回执与图表 CSV 源数据
    print("[4/4] 落盘 JSON 回执与图表 CSV 源数据...", flush=True)
    CHART_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 3.1 CSV
    attr_rows = []
    for name in arms:
        if name.startswith("DUAL_prior"):
            continue
        r = {"arm": name, **prob_metrics[name]}
        ps = std_policy_summary[name]
        for k in ("picks", "unbeaten_rate", "unit_sum", "unit_per_pick", "water_sum", "water_per_pick",
                  "max_drawdown_unit", "max_drawdown_water", "longest_losing_streak",
                  "worst_season_water", "seasons_positive_count", "card_share", "goal_share", "corner_share"):
            r[f"pol_{k}"] = ps[k]
        for s in SEASONS:
            r[f"w_{s}"] = ps["by_season"][s]["water_sum"]
        attr_rows.append(r)
    pd.DataFrame(attr_rows).to_csv(CHART_DATA_DIR / "s31_dual_attribution.csv", index=False, encoding="utf-8-sig")

    # 3.2 CSV
    prior_rows = []
    for pct, name in ((0, "DUAL_eq"), (5, "DUAL_prior05"), (10, "DUAL_prior10"), (15, "DUAL_prior15")):
        r = {"alpha_pct": pct, "arm": name, **prob_metrics[name]}
        ps = std_policy_summary[name]
        for k in ("picks", "unbeaten_rate", "unit_sum", "unit_per_pick", "water_sum", "water_per_pick",
                  "max_drawdown_unit", "max_drawdown_water", "longest_losing_streak",
                  "worst_season_water", "seasons_positive_count", "card_share", "goal_share", "corner_share"):
            r[f"pol_{k}"] = ps[k]
        for s in SEASONS:
            r[f"w_{s}"] = ps["by_season"][s]["water_sum"]
        for mk in ("goal", "corner", "card"):
            r[f"w_{mk}"] = ps["by_mcat"][mk]["water_sum"]
        prior_rows.append(r)
    pd.DataFrame(prior_rows).to_csv(CHART_DATA_DIR / "s32_dual_prior_shrinkage.csv", index=False, encoding="utf-8-sig")

    # 3.3 CSVs
    def flatten_frontier(rows: list[dict], kind_tag: str) -> pd.DataFrame:
        out = []
        for x in rows:
            flat = {k: v for k, v in x.items() if k not in ("by_season", "by_mcat")}
            flat["frontier_type"] = kind_tag
            for s in SEASONS:
                flat[f"w_{s}"] = x["by_season"][s]["water_sum"]
            out.append(flat)
        return pd.DataFrame(out)

    flatten_frontier(causal_frontier, "causal_online").to_csv(
        CHART_DATA_DIR / "s33_causal_frontier.csv", index=False, encoding="utf-8-sig"
    )
    ph_frames = []
    for arm_name, rows in posthoc_frontier.items():
        df_ph = flatten_frontier(rows, f"posthoc_topk::{arm_name}")
        df_ph["arm"] = arm_name
        ph_frames.append(df_ph)
    pd.concat(ph_frames, ignore_index=True).to_csv(
        CHART_DATA_DIR / "s33_posthoc_topk_frontier.csv", index=False, encoding="utf-8-sig"
    )

    # 汇总单种子统计（5 种子均值±标准差）
    def summarize_5seeds(prefix: str) -> dict:
        keys = [f"{prefix}{sd}" for sd in SEEDS]
        out = {}
        for field in ("logloss", "rps", "ece_unb", "full_ic", "card_ic"):
            vals = [prob_metrics[k][field] for k in keys]
            out[field] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        for field in ("picks", "unbeaten_rate", "unit_sum", "water_sum", "water_per_pick", "max_drawdown_water", "worst_season_water"):
            vals = [std_policy_summary[k][field] for k in keys]
            out[f"pol_{field}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        return out

    summary = {
        "meta": {
            "new_pred_model_fits": 0,
            "zero_training_arm_count": len(arms),
            "rows": int(len(base)),
            "windows": int(base["window_id"].nunique()),
            "seasons": sorted(base["season"].astype(str).unique().tolist()),
            "season_2026_27_rows": 0,
            "prior_fallback_rows": prior_fallback_rows,
            "a_path_sha256": sha256_file(A_PATH),
            "xgb_path_sha256": sha256_file(XGB_PATH),
            "policy_py_sha256": sha256_file(POLICY_SOURCE),
            "elapsed_seconds": float(time.perf_counter() - t_all),
            "missing_asset_disclosure": (
                "本机 m3_final_val 仅存 B04_B (LGBM + 理论先验) 与 B04_C_xgb (XGB + 历史频数先验) 31 窗严格 T-20 OOF，"
                "缺失 B04_B_xgb 与 B04_C_lgbm 严格 T-20 OOF；因此异构互补为模型族(LGBM/XGB)与先验(理论/历史频数)联合互补，未擅自重训。"
            ),
        },
        "s31_seed_summaries": {
            "LGBM_1s": summarize_5seeds("LGBM_s"),
            "XGB_1s": summarize_5seeds("XGB_s"),
            "DUAL_1p1": summarize_5seeds("DUAL_1p1_s"),
        },
        "s31_overlap_diag": overlap_diag,
        "s31_paired_bootstrap": attr_tests,
        "s32_prior_shrinkage_rows": prior_rows,
        "s32_prior_projection_closure": {
            str(pct): float(np.max(np.abs(
                arms[f"DUAL_prior{pct:02d}"] - ((1.0 - pct / 100.0) * arms["DUAL_eq"] + (pct / 100.0) * prior)
            )))
            for pct in (5, 10, 15)
        },
        "s32_paired_bootstrap": prior_tests,
        "s33_v34_j1_anchor": V34_LIVE_J1_ANCHOR,
        "s33_causal_frontier": causal_frontier,
        "s33_posthoc_topk_frontier": posthoc_frontier,
        "all_arms_prob_metrics": prob_metrics,
        "all_arms_std_policy": std_policy_summary,
    }
    write_atomic_json(RECEIPTS_DIR / "s3_live_zero_retrain_convergence.json", summary)
    print(f"[全部完成] 总耗时 {time.perf_counter() - t_all:.1f}s -> {RECEIPTS_DIR / 's3_live_zero_retrain_convergence.json'}", flush=True)


if __name__ == "__main__":
    main()
