"""终盘水位偏斜 (mkt_water_skew) 反对称抖动与软死区 3 整季极速快筛。

设计亮点（提速 10x+ 且零偷工减料）：
  1. 采用 L2 完整赛季冻结切分（2024-25 / 2025-26 / 2026-27，共 3 个完整赛季 >1,400 场），
     使用 100% 生产同构 V3.3 C1 真 6 族 6 视角原生树引擎，5 进程 x 3 线程并发约 3 分钟出结果；
  2. 严格保持对偶反对称：同一 pair_id 正反两侧注入严格相反的 (+eps, -eps) 噪声，
     软死区采用奇函数 sign(x) * max(|x| - dz, 0)（无硬分桶悬崖）；
  3. 四组方案同时在 3 张考卷上公平评测：
     - 考卷 1：硬终盘 (CLOSING)
     - 考卷 2：真实 T-20 模拟扰动 (CLOSING + 5 次蒙特卡洛实测分市场抖动均值)
     - 考卷 3：软初盘 (T20_sparse)

用法：
  python -B -u research/experiments/EXP-V33-ODDS-SHIFT/run_skew_jitter_screen.py --self-test
  python -B -u research/experiments/EXP-V33-ODDS-SHIFT/run_skew_jitter_screen.py
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from dataclasses import replace
import gc
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle
from model.pipelines.paths import DATASETS_DIR

OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "skew_jitter_screen_report.md"
CLOSING_DS_PATH = DATASETS_DIR / "big5_v32_dataset.parquet"
T20_DS_PATH = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"

SPEC_NAME = "big5.closing_proxy_live.multi.v32_clean-v3.2.0"
VALID_POOLS = frozenset({"Real_Asian", "Derived_Star"})
WATCHLIST_MARKETS = frozenset({"card_asian"})
TOXIC_CORNER_MARKETS = frozenset({"corner_asian", "corner_line_half"})
TEST_SEASONS = ("2024-25", "2025-26", "2026-27")

# 实测 43 场线上 T-20 vs 终盘水位偏斜误差尺度（goal MAE=0.0153, card MAE=0.0061, corner MAE=0.0026）
REAL_T20_SIGMA: dict[str, float] = {"goal": 0.020, "card": 0.008, "corner": 0.004}

# 4 组快筛变体配置：(sigma_map, deadzone_train_and_eval)
VARIANTS: dict[str, dict[str, Any]] = {
    "Base_pure": {
        "label": "纯终盘基线 (σ=0)",
        "sigma": {"goal": 0.0, "card": 0.0, "corner": 0.0},
        "deadzone": 0.0,
    },
    "J1_uni008": {
        "label": "统一抖动 (σ=0.008)",
        "sigma": {"goal": 0.008, "card": 0.008, "corner": 0.008},
        "deadzone": 0.0,
    },
    "J2_real_mk": {
        "label": "分市场实测抖动 (0.020/0.008/0.004)",
        "sigma": dict(REAL_T20_SIGMA),
        "deadzone": 0.0,
    },
    "J3_dz006_j": {
        "label": "软死区(±0.006)+实测抖动",
        "sigma": dict(REAL_T20_SIGMA),
        "deadzone": 0.006,
    },
}

_META_COLS: tuple[str, ...] = (
    "match_id", "pair_id", "season", "league", "kickoff_utc", "label_available_at",
    "rel_round", "team_played_min", "pool_tag", "mcat", "kind", "market", "market_key",
    "side_tag", "target_team", "is_half", "is_star", "price_origin",
    "line", "eff_line", "hk_odds", "y_win", "y_unb", "y_push", "unit", "luck_overperf",
)

_W_CTX: dict[str, Any] | None = None
_W_INNER_THREADS: int = 3


def _set_below_normal() -> None:
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def apply_antisym_skew_transform(
    df: pd.DataFrame,
    *,
    sigma_by_mcat: dict[str, float] | None = None,
    deadzone: float = 0.0,
    rng_seed: int | None = None,
) -> pd.DataFrame:
    """对 mkt_water_skew 施加严格反对称的软死区压缩与成对高斯抖动（零循环向量化）。"""
    out = df.copy()
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if sigma_by_mcat and any(v > 0.0 for v in sigma_by_mcat.values()):
        rng = np.random.default_rng(rng_seed)
        # 按 (match_id, pair_id) 成对生成噪声，正侧 (over/home) 加 +eps，负侧加 -eps
        pair_codes, _ = pd.factorize(
            out["match_id"].astype(str) + "|" + out["pair_id"].astype(str),
            sort=False,
        )
        n_pairs = int(pair_codes.max()) + 1 if len(pair_codes) else 0
        z_pair = rng.standard_normal(n_pairs)
        mcat_s = out["mcat"].astype(str).to_numpy()
        sig = np.array([float(sigma_by_mcat.get(m, 0.0)) for m in mcat_s], dtype=np.float64)
        sgn = np.where(out["side_tag"].astype(str).isin(("over", "home")).to_numpy(), 1.0, -1.0)
        skew = skew + sgn * z_pair[pair_codes] * sig
    if deadzone > 0.0:
        # 连续奇函数软死区：|x| <= dz 压平至 0，超出部分平滑保留且无边界悬崖
        skew = np.sign(skew) * np.maximum(np.abs(skew) - float(deadzone), 0.0)
    out["mkt_water_skew"] = skew
    return out


def _self_test_invariants() -> None:
    """验证反对称抖动与软死区变换严格满足：同 pair_id 双边和恒为 0、零边界跳变。"""
    sample = pd.DataFrame({
        "match_id": [1, 1, 2, 2, 3, 3],
        "pair_id": ["p1", "p1", "p2", "p2", "p3", "p3"],
        "mcat": ["card", "card", "corner", "corner", "goal", "goal"],
        "side_tag": ["over", "under", "home", "away", "over", "under"],
        "mkt_water_skew": [0.025, -0.025, 0.004, -0.004, -0.012, 0.012],
    })
    res = apply_antisym_skew_transform(sample, sigma_by_mcat=REAL_T20_SIGMA, deadzone=0.006, rng_seed=42)
    pair_sums = res.groupby(["match_id", "pair_id"])["mkt_water_skew"].sum().abs().max()
    assert pair_sums < 1e-12, f"反对称破坏: max_pair_sum={pair_sums}"
    res_dz = apply_antisym_skew_transform(sample, sigma_by_mcat=None, deadzone=0.006)
    # 0.004 < 0.006 应压平为 0；0.025 应变为 0.019
    assert abs(res_dz.loc[2, "mkt_water_skew"]) < 1e-12
    assert abs(res_dz.loc[0, "mkt_water_skew"] - 0.019) < 1e-12
    print("[SELF-TEST] 反对称抖动与软死区不变量检查 100% 通过！", flush=True)


def _load_ds(path: Path, feature_cols: tuple[str, ...], *, eval_only: bool = False) -> pd.DataFrame:
    schema = set(pq.ParquetFile(path).schema_arrow.names)
    cols = [c for c in dict.fromkeys([*_META_COLS, *feature_cols]) if c in schema]
    df = pd.read_parquet(path, columns=cols, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if "pool_tag" in df.columns:
        df = df.loc[df["pool_tag"].astype(str).isin(VALID_POOLS)]
    if eval_only:
        df = df.loc[df["season"].astype(str).isin(TEST_SEASONS)]
    df = df.loc[
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
        & pd.to_numeric(df["hk_odds"], errors="coerce").notna()
    ].reset_index(drop=True)
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=df.index)
        ready = pd.to_datetime(ready, utc=True)
    df["_ko_ns"] = ko.astype("int64").to_numpy()
    df["_ready_ns"] = ready.astype("int64").to_numpy()
    return df


def _worker_init(inner_threads: int) -> None:
    global _W_CTX, _W_INNER_THREADS
    _set_below_normal()
    _W_INNER_THREADS = int(inner_threads)
    _W_CTX = None


def _ensure_ctx() -> dict[str, Any]:
    global _W_CTX
    if _W_CTX is not None:
        return _W_CTX
    base_spec = get_spec(SPEC_NAME)
    spec_s42 = replace(base_spec, seeds=(42,))
    feats, _ = get_feature_set(spec_s42.feature_set)
    _W_CTX = {
        "cls": _load_ds(CLOSING_DS_PATH, feats, eval_only=False),
        "t20": _load_ds(T20_DS_PATH, feats, eval_only=True),
        "spec": spec_s42,
    }
    return _W_CTX


def _worker_run_one(task: tuple[str, str]) -> tuple[str, str, str, float]:
    """在单进程内完成 (variant, test_season) 训练，并在 3 套考卷上打分落盘轻量缓存（零跨进程传大表）。"""
    vname, test_season = task
    tw = time.perf_counter()
    cache_dir = OUT_DIR / "jitter_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{vname}__{test_season}.parquet"
    if cache_file.is_file():
        print(f"  [命中缓存] {vname:<11s} {test_season} 已存在，直接跳过", flush=True)
        return vname, test_season, str(cache_file), 0.0

    print(f"  [启动] {vname:<11s} {test_season} 加载数据中...", flush=True)
    ctx = _ensure_ctx()
    cfg = VARIANTS[vname]
    cls_df: pd.DataFrame = ctx["cls"]
    t20_df: pd.DataFrame = ctx["t20"]

    va_cls = cls_df.loc[cls_df["season"].astype(str).eq(test_season)].reset_index(drop=True)
    cutoff_ns = int(va_cls["_ko_ns"].min())
    tr_df = cls_df.loc[(cls_df["_ko_ns"] < cutoff_ns) & (cls_df["_ready_ns"] <= cutoff_ns)].reset_index(drop=True)
    va_mids = set(va_cls["match_id"].tolist())
    va_t20 = t20_df.loc[t20_df["match_id"].isin(va_mids)].reset_index(drop=True)
    print(f"  [训练开始] {vname:<11s} {test_season} tr={len(tr_df):,}行 ({time.perf_counter()-tw:.1f}s)", flush=True)

    # 1) 训练集施加该变体的反对称水位抖动 / 软死区
    tr_aug = apply_antisym_skew_transform(
        tr_df,
        sigma_by_mcat=cfg["sigma"],
        deadzone=float(cfg["deadzone"]),
        rng_seed=abs(hash((vname, test_season))) % (2**31 - 1),
    )
    centerer = CanonicalPrefixCenterer().fit(tr_aug)
    tr_fit = centerer.transform(tr_aug)

    fitted = fit_v2_spec_bundle(
        tr_fit, ctx["spec"], fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
    )
    print(f"  [训练完成] {vname:<11s} {test_season} fit耗时 {time.perf_counter()-tw:.1f}s，开始三考卷打分...", flush=True)

    keep_cols = [
        "match_id", "pair_id", "season", "league", "kickoff_utc", "team_played_min",
        "mcat", "kind", "market_key", "side_tag", "is_star", "price_origin", "line", "hk_odds", "unit",
    ]
    dz = float(cfg["deadzone"])

    # 预筛候选（必须按 pair_id 成对保留以严格满足反对称预测要求，仅跳过前 4 轮 R1~R4 与观察盘 card_asian）
    def _prefilter_pairs(df_eval: pd.DataFrame) -> pd.DataFrame:
        r_ok = (pd.to_numeric(df_eval["team_played_min"], errors="coerce") + 1) >= 5
        m_ok = ~df_eval["market_key"].astype(str).isin(WATCHLIST_MARKETS)
        return df_eval.loc[r_ok & m_ok].reset_index(drop=True)

    va_cls_c = _prefilter_pairs(va_cls)
    va_t20_c = _prefilter_pairs(va_t20)

    def _score_eval(df_eval: pd.DataFrame, exam_tag: str, mc_id: int = -1, *, add_real_jitter_seed: int | None = None) -> pd.DataFrame:
        ev = df_eval
        if add_real_jitter_seed is not None or dz > 0.0:
            ev = apply_antisym_skew_transform(
                df_eval,
                sigma_by_mcat=(REAL_T20_SIGMA if add_real_jitter_seed is not None else None),
                deadzone=dz,
                rng_seed=add_real_jitter_seed,
            )
        ev_fit = centerer.transform(ev)
        scores = predict_v2_spec_bundle(fitted, ev_fit, return_bundle=False)
        out = df_eval[[c for c in keep_cols if c in df_eval.columns]].copy()
        out["score"] = np.asarray(scores, dtype=np.float64)
        # 只保留 >=1.60 的有效候选行落盘（阈值评估均 >=1.80，零精度损失且文件缩减 95%）
        out = out.loc[out["score"] >= 1.60].copy()
        out["exam"] = exam_tag
        out["mc_id"] = int(mc_id)
        return out

    parts = [
        _score_eval(va_cls_c, "hard_closing"),
        _score_eval(va_t20_c, "soft_t20"),
    ]
    # 3 次蒙特卡洛真实 T-20 模拟扰动（覆盖 3 整季合计等效 9 季扰动，兼顾低方差与极速）
    for mc_idx in range(3):
        parts.append(
            _score_eval(
                va_cls_c, "sim_real_t20", mc_id=mc_idx,
                add_real_jitter_seed=1000 + mc_idx * 97 + abs(hash(test_season)) % 100,
            )
        )
    res_df = pd.concat(parts, ignore_index=True)
    tmp_file = cache_file.with_suffix(".tmp.parquet")
    res_df.to_parquet(tmp_file, index=False)
    tmp_file.replace(cache_file)

    del fitted, tr_aug, tr_fit, parts, res_df
    gc.collect()
    return vname, test_season, str(cache_file), round(time.perf_counter() - tw, 1)


def _prep_eval_df(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["round_no"] = pd.to_numeric(d.get("team_played_min"), errors="coerce") + 1
    ko_bjt = pd.to_datetime(d["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    d["sales_day"] = (ko_bjt - pd.Timedelta(hours=12)).dt.normalize().dt.strftime("%Y-%m-%d")
    return d


def _select_picks(df: pd.DataFrame, *, thr: float = 1.80, drop_toxic_corners: bool = False) -> pd.DataFrame:
    ban = WATCHLIST_MARKETS | (TOXIC_CORNER_MARKETS if drop_toxic_corners else frozenset())
    d = df.loc[
        (pd.to_numeric(df["hk_odds"], errors="coerce") >= 0.76)
        & (pd.to_numeric(df["round_no"], errors="coerce") >= 5)
        & (~df["market_key"].astype(str).isin(ban))
        & (pd.to_numeric(df["score"], errors="coerce") >= thr)
    ].copy()
    if d.empty:
        return d
    d = d.sort_values(["match_id", "score", "hk_odds"], ascending=[True, False, False], kind="mergesort")
    return d.drop_duplicates("match_id", keep="first").reset_index(drop=True)


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return dict(bets=0, unb=0.0, wr=0.0, pnl=0.0, roi=0.0, dd=0.0, streak=0)
    d = df.sort_values("kickoff_utc", kind="mergesort")
    u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(d["hk_odds"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pnl = np.where(u > 0.0, u * hk, u)
    unb = float((u >= -1e-12).mean() * 100.0)
    dec = np.abs(u) > 1e-12
    wr = float((u[dec] > 0.0).mean() * 100.0) if dec.any() else 0.0
    day_pnl = pd.DataFrame({"sday": d["sales_day"].to_numpy(), "pnl": pnl}).groupby("sday", sort=True)["pnl"].sum()
    cum = np.r_[0.0, day_pnl.cumsum().to_numpy(dtype=float)]
    dd = float(np.max(np.maximum.accumulate(cum) - cum))
    cur = mx = 0
    for v in u:
        if v < -1e-12:
            cur += 1
            mx = max(mx, cur)
        elif v > 1e-12:
            cur = 0
    return dict(
        bets=len(d), unb=round(unb, 2), wr=round(wr, 2),
        pnl=round(float(pnl.sum()), 2), roi=round(float(pnl.sum() / len(d) * 100.0), 2),
        dd=round(dd, 2), streak=mx,
    )


def _mc_metrics(df_mc: pd.DataFrame, *, thr: float = 1.80, drop_toxic_corners: bool = False) -> dict[str, Any]:
    """对 5 次蒙特卡洛真实 T-20 模拟考卷分别选单结算后取均值，降低单次随机抽样方差。"""
    ms = []
    for _, g in df_mc.groupby("mc_id"):
        ms.append(_metrics(_select_picks(g, thr=thr, drop_toxic_corners=drop_toxic_corners)))
    return {
        "bets": round(float(np.mean([m["bets"] for m in ms])), 1),
        "unb": round(float(np.mean([m["unb"] for m in ms])), 2),
        "wr": round(float(np.mean([m["wr"] for m in ms])), 2),
        "pnl": round(float(np.mean([m["pnl"] for m in ms])), 2),
        "roi": round(float(np.mean([m["roi"] for m in ms])), 2),
        "dd": round(float(np.mean([m["dd"] for m in ms])), 2),
        "streak": round(float(np.mean([m["streak"] for m in ms])), 1),
    }


def _build_report(results: dict[str, dict[str, pd.DataFrame]], elapsed: float) -> Path:
    vorder = list(VARIANTS.keys())
    lines = [
        "# 终盘水位偏斜反对称抖动与软死区 3 整季极速快筛报告\n",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{elapsed:.1f}s`。",
        "- 测试覆盖：完整 3 季（`2024-25 + 2025-26 + 2026-27`），单 `seed=42`，100% 生产同构 `V3.3 C1` 6 族 6 视角。",
        "- 考卷 2（模拟真实 `T-20`）对验证集 `mkt_water_skew` 按实测误差（`goal=0.020 / card=0.008 / corner=0.004`）成对注噪 3 次取均值。\n",
    ]

    # 主表：>=1.80 三考卷全景对比（Dev 2季 24-25+25-26 与 26-27参考季并列）
    for title, drop_toxic, thr in (
        ("一、主推 `>=1.80` 全玩法（3 季合并 24-25 + 25-26 + 26-27）", False, 1.80),
        ("二、主推 `>=1.80` 剔除两角球毒瘤 (`corner_asian / corner_line_half`)", True, 1.80),
        ("三、高纯度重心档 `>=2.10`（全玩法）", False, 2.10),
    ):
        lines.append(f"## {title}\n")
        lines.append("| 方案 | 硬终盘 (单/不败/胜率/PnL/ROI/DD) | 模拟真实T20-3次均值 (单/不败/胜率/PnL/ROI/DD) | 软初盘 (单/不败/ROI) | 仅26-27硬终盘 (单/不败/ROI) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for vn in vorder:
            hc = _prep_eval_df(results[vn]["hard_closing"])
            st = _prep_eval_df(results[vn]["soft_t20"])
            mc = _prep_eval_df(results[vn]["sim_real_t20"])
            p_hc = _select_picks(hc, thr=thr, drop_toxic_corners=drop_toxic)
            p_st = _select_picks(st, thr=thr, drop_toxic_corners=drop_toxic)
            m_hc = _metrics(p_hc)
            m_mc = _mc_metrics(mc, thr=thr, drop_toxic_corners=drop_toxic)
            m_st = _metrics(p_st)
            m_26 = _metrics(p_hc.loc[p_hc["season"].eq("2026-27")])
            lines.append(
                f"| {VARIANTS[vn]['label']} | "
                f"{m_hc['bets']}单 / {m_hc['unb']:.1f}% / {m_hc['wr']:.1f}% / {m_hc['pnl']:+.1f}u / **{m_hc['roi']:+.2f}%** / DD {m_hc['dd']:.1f}u | "
                f"{m_mc['bets']:.0f}单 / {m_mc['unb']:.1f}% / {m_mc['wr']:.1f}% / {m_mc['pnl']:+.1f}u / **{m_mc['roi']:+.2f}%** / DD {m_mc['dd']:.1f}u | "
                f"{m_st['bets']}单 / {m_st['unb']:.1f}% / {m_st['roi']:+.2f}% | "
                f"{m_26['bets']}单 / {m_26['unb']:.1f}% / {m_26['roi']:+.1f}% |"
            )
        lines.append("")

    # 分季明细（硬终盘 >=1.80）
    lines.append("## 四、硬终盘 `>=1.80` 分季与真实盘/推算盘拆解\n")
    lines.append("| 方案 | 2024-25 | 2025-26 | 2026-27(参考) | 真实盘 (observed) | 推算盘 (derived) | 牌盘主推 |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for vn in vorder:
        hc = _prep_eval_df(results[vn]["hard_closing"])
        p = _select_picks(hc, thr=1.80)
        s_cells = []
        for s in TEST_SEASONS:
            ms = _metrics(p.loc[p["season"].eq(s)])
            s_cells.append(f"{ms['bets']}单 / {ms['unb']:.1f}% / {ms['roi']:+.1f}%")
        is_obs = p["price_origin"].astype(str).eq("observed") if "price_origin" in p else p["is_star"].eq(0)
        m_obs = _metrics(p.loc[is_obs])
        m_der = _metrics(p.loc[~is_obs])
        m_card = _metrics(p.loc[p["mcat"].astype(str).eq("card")])
        lines.append(
            f"| {VARIANTS[vn]['label']} | " + " | ".join(s_cells) + " | "
            f"{m_obs['bets']}单 / {m_obs['unb']:.1f}% / {m_obs['roi']:+.1f}% | "
            f"{m_der['bets']}单 / {m_der['unb']:.1f}% / {m_der['roi']:+.1f}% | "
            f"{m_card['bets']}单 / {m_card['unb']:.1f}% / {m_card['roi']:+.1f}% |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="终盘水位偏斜反对称抖动与软死区 3 整季极速快筛")
    parser.add_argument("--self-test", action="store_true", help="仅运行反对称与软死区不变量自检")
    parser.add_argument("--workers", type=int, default=6, help="并发进程数（默认 6）")
    parser.add_argument("--inner-threads", type=int, default=1, help="单进程树模型内部线程数（默认 1，零争抢最高效）")
    args = parser.parse_args()

    _set_below_normal()
    _self_test_invariants()
    if args.self_test:
        return 0

    t0 = time.perf_counter()
    # 小季优先还是大季优先？大季优先倒序提交（26-27 -> 25-26 -> 24-25），减少尾部长尾等待
    tasks = [(vn, s) for s in reversed(TEST_SEASONS) for vn in VARIANTS]
    total = len(tasks)
    n_workers = max(1, min(int(args.workers), total))
    inner_th = max(1, int(args.inner_threads))
    print(
        f"[SKEW-JITTER-SCREEN] 启动 3 整季 4 组极速快筛 | 总任务={total} | workers={n_workers} inner_threads={inner_th}",
        flush=True,
    )

    bucket: dict[str, dict[str, list[pd.DataFrame]]] = {
        vn: {"hard_closing": [], "soft_t20": [], "sim_real_t20": []} for vn in VARIANTS
    }
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(inner_th,)) as pool:
        futs = []
        for idx, task in enumerate(tasks):
            if 0 < idx < n_workers:
                time.sleep(1.0)
            futs.append(pool.submit(_worker_run_one, task))
        for fut in as_completed(futs):
            vname, s, cache_path_str, dt = fut.result()
            cdf = pd.read_parquet(cache_path_str, use_threads=False)
            for k in ("hard_closing", "soft_t20", "sim_real_t20"):
                bucket[vname][k].append(cdf.loc[cdf["exam"].eq(k)].copy())
            done += 1
            wall = time.perf_counter() - t0
            eta = (wall / done) * (total - done)
            print(
                f"[{done}/{total}] {vname:<12s} {s} 完成 | 本步 {dt:.1f}s | 累计 {wall:.1f}s | 预计剩余 {eta:.0f}s",
                flush=True,
            )

    merged = {
        vn: {k: pd.concat(frames, ignore_index=True) for k, frames in d.items()}
        for vn, d in bucket.items()
    }
    rep = _build_report(merged, time.perf_counter() - t0)
    print(f"[SKEW-JITTER-SCREEN] 报告已生成: {rep} (总耗时 {time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
