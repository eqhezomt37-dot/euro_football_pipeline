"""EXP-V34-M2-EXPLORE：现役 V3.4 临场模型跨打 M2 泛化（严格因果）与 M2 补训五大 36 窗快筛。

设计约束：
1. 严守两阶段：先剥离业务插件评估纯模型本体（Rank IC / 因果校准 LogLoss&Brier / 严格等量 Top-K），
   再叠加现役 V3.4 完整策略（zpen=0.15@1.82 + 观察名单 6 项 + 客队角球* 1.55 补漏）出标准 15 列与全切片；
2. 零生产侵入：全程只读本地 Parquet，不连主库、不修改任何生产代码与部署指针；
3. 防域污染：联训臂（A1/A2）采用分域独立 CanonicalPrefixCenterer，并用校准尾段的五大子集重算 ref_scales；
4. 严格因果：训练行满足 max(kickoff + 150m, label_available_at) <= window_start，match_id 一律 np.int64。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_benchmark as eb
from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.raw_oof_store import compute_ref_scales_from_duals
from model.core.resource_scheduler import set_process_priority_windows
from model.core.v2_engine import (
    _predict_view_family_duals,
    _ref_scale_split,
    fit_v2_spec_bundle,
    predict_v2_spec_bundle,
)

BIG5_DS = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
M2_DS = ROOT / "research/experiments/EXP-V33-M2-FULL20/full20_dataset.parquet"
ACTIVE_JSON = ROOT / "model/registry/deployments/active.json"

BIG5_LEAGUES = frozenset({"英超", "西甲", "德甲", "意甲", "法甲"})
M2_PE_LEAGUES = frozenset({"荷甲", "葡超"})
M2_ALL_LEAGUES = frozenset({"英冠", "西乙", "意乙", "法乙", "荷甲", "葡超"})

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
DEV_MONTHS = pd.period_range("2023-08", "2026-07", freq="M").astype(str).tolist()
REF_MONTHS = pd.period_range("2026-08", "2026-12", freq="M").astype(str).tolist()

ARM_DEFS: dict[str, str] = {
    "A0": "纯五大训练（现役 V3.4 单 seed 基准 + 严格因果裸打 M2）",
    "A1": "五大 + 荷甲/葡超全 20 玩法联训（仅评五大）",
    "A2": "五大 + M2 全 6 联赛纯真报价（Real_Asian & observed，w=1.0）联训（仅评五大）",
    "A2_w03": "五大 + M2 全 6 联赛纯真报价（Real_Asian & observed，w=0.30）联训（仅评五大）",
}

ARM_M2_WEIGHTS: dict[str, float] = {
    "A0": 0.0,
    "A1": 1.0,
    "A2": 1.0,
    "A2_w03": 0.30,
}

KEEP_OOF_COLS = [
    "match_id", "pair_id", "season", "league", "kickoff_utc", "team_played_min",
    "pool_tag", "price_origin", "mcat", "kind", "market", "market_key",
    "side_tag", "is_half", "is_star", "line", "hk_odds", "outcome", "unit",
]

_WORK: dict[str, Any] = {}


def _ready_time(df: pd.DataFrame) -> pd.Series:
    """统一标签成熟时间：max(kickoff + 150m, label_available_at)，严格防同波次泄漏。"""
    ko = pd.to_datetime(df["kickoff_utc"], utc=True, format="mixed")
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], utc=True, errors="coerce")
        ready = ready.where(la.isna() | (la <= ready), la)
    return ready


def _prepare_frame(path: Path, *, is_m2: bool) -> pd.DataFrame:
    """只读底表并统一 ID 类型与 zero_nongoal_luck 口径。"""
    df = pd.read_parquet(path, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str) != "goal", "luck_overperf"] = 0.0
    if is_m2:
        # 仅保留合法 M2 6 联赛（排除任何禁用联赛）
        df = df.loc[df["league"].isin(M2_ALL_LEAGUES)].copy()
    else:
        df = df.loc[df["league"].isin(BIG5_LEAGUES)].copy()
    return df


def select_m2_aux(m2_df: pd.DataFrame, arm: str) -> pd.DataFrame:
    """按实验臂切出要并入训练前缀的 M2 辅助行。"""
    if arm == "A0":
        return m2_df.iloc[0:0].copy()
    if arm == "A1":
        return m2_df.loc[m2_df["league"].isin(M2_PE_LEAGUES)].copy()
    if arm in ("A2", "A2_w03"):
        # 严格只取 M2 纯真报价（排除挂在 Real_Asian 名下的 model_derived 半场主让角*）
        return m2_df.loc[
            m2_df["pool_tag"].astype(str).eq("Real_Asian")
            & m2_df["price_origin"].astype(str).eq("observed")
        ].copy()
    raise ValueError(f"未知实验臂：{arm}")


def m2_rel_round_shift(weight: float, decay: float) -> float:
    """在指数衰减权重 decay^(age-1) 下，将 M2 行的 rel_round 左移以精确实现样本权重乘数 weight。"""
    if weight >= 1.0 or weight <= 0.0:
        return 0.0
    return math.log(1.0 / float(weight)) / math.log(1.0 / float(decay))


def build_window_splits(
    big5_df: pd.DataFrame,
    big5_ko: pd.Series,
    big5_ready: pd.Series,
    m2_df: pd.DataFrame,
    m2_ko: pd.Series,
    m2_ready: pd.Series,
    wid: str,
    arm: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按月窗严格因果切分五大/M2 的训练前缀与验证集。"""
    start = pd.Timestamp(f"{wid}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)

    tr_b5 = big5_df.loc[(big5_ko < start) & (big5_ready <= start) & big5_df["unit"].notna()].copy()
    va_b5 = big5_df.loc[(big5_ko >= start) & (big5_ko < end) & (big5_df["team_played_min"] >= 4)].copy()

    if arm == "A0":
        tr_m2 = m2_df.iloc[0:0].copy()
        va_m2 = m2_df.loc[(m2_ko >= start) & (m2_ko < end) & (m2_df["team_played_min"] >= 4)].copy()
    else:
        m2_mask = (m2_ko < start) & (m2_ready <= start) & m2_df["unit"].notna()
        tr_m2 = select_m2_aux(m2_df.loc[m2_mask], arm)
        va_m2 = m2_df.iloc[0:0].copy()
    return tr_b5, va_b5, tr_m2, va_m2


def recalibrate_big5_ref_scales(bundle: dict[str, Any], spec: Any) -> None:
    """联训臂用校准尾段中的纯五大子集覆写 ref_scales，确保五大验证集标尺不被 M2 拉偏。"""
    cal_list = bundle.get("_cal_artifacts") or []
    comps = bundle.get("components") or []
    if not cal_list or len(cal_list) != len(comps):
        return
    for comp, cal in zip(comps, cal_list):
        tail_df = cal.get("df")
        raw_duals = cal.get("raw_duals")
        if tail_df is None or raw_duals is None or tail_df.empty:
            continue
        b5_mask = tail_df["league"].isin(BIG5_LEAGUES).to_numpy(dtype=bool)
        if int(b5_mask.sum()) < 200:
            continue
        b5_tail = tail_df.loc[b5_mask].reset_index(drop=True)
        b5_duals = {k: np.asarray(v)[b5_mask] for k, v in raw_duals.items()}
        sub_b = comp["bundle"]
        sub_b["ref_scales"] = compute_ref_scales_from_duals(
            b5_tail, b5_duals, sub_b["views"], sub_b["family_weights"],
            cal_rounds=sub_b.get("ref_scales", {}).get("cal_rounds"),
        )


def _pack_oof(df: pd.DataFrame, scores_dict: dict[str, np.ndarray], wid: str) -> pd.DataFrame:
    """整理单窗验证预测输出，字段与 eval_benchmark 完全对齐。"""
    cols = [c for c in KEEP_OOF_COLS if c in df.columns]
    out = df[cols].copy().reset_index(drop=True)
    out["score_raw"] = np.asarray(scores_dict["score_raw_odd"], dtype=np.float64)
    out["score_zpen_015"] = np.asarray(scores_dict["score_post_odd"], dtype=np.float64)
    out["window_id"] = wid
    out["round_no"] = pd.to_numeric(out["team_played_min"], errors="coerce") + 1
    kickoff = pd.to_datetime(out["kickoff_utc"], utc=True, format="mixed")
    sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
    out["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
    iso_week = sale_day.dt.isocalendar()
    out["sales_week"] = iso_week["year"].astype(str) + "-W" + iso_week["week"].astype(str).str.zfill(2)
    return out


_L2_FAMILIES = {"lin_reg": 1.0, "cls_bt": 1.0, "krr_nys": 1.0}


def _init_worker(
    arm: str, seeds: tuple[int, ...], inner_threads: int, out_dir: str, m2_out_dir: str, level: str = "L2"
) -> None:
    set_process_priority_windows(True)
    _WORK.clear()
    _WORK["arm"] = arm
    _WORK["seeds"] = seeds
    _WORK["inner_threads"] = int(inner_threads)
    _WORK["out_dir"] = Path(out_dir)
    _WORK["m2_out_dir"] = Path(m2_out_dir) if m2_out_dir else None
    _WORK["level"] = level


def _ensure_loaded() -> None:
    if "big5" in _WORK:
        return
    big5 = _prepare_frame(BIG5_DS, is_m2=False)
    m2 = _prepare_frame(M2_DS, is_m2=True)
    _WORK["big5"] = big5
    _WORK["big5_ko"] = pd.to_datetime(big5["kickoff_utc"], utc=True, format="mixed")
    _WORK["big5_ready"] = _ready_time(big5)
    _WORK["m2"] = m2
    _WORK["m2_ko"] = pd.to_datetime(m2["kickoff_utc"], utc=True, format="mixed")
    _WORK["m2_ready"] = _ready_time(m2)
    base_spec = get_spec("big5.closing_proxy_live.multi.v34_clean-v3.4.0")
    if _WORK.get("level") == "L2":
        # L2 代理快筛：仅跑线性/核 3 族并关掉 fit_ref_scales 与树缓存，训练量削减 ~85%
        _WORK["spec"] = replace(base_spec, seeds=_WORK["seeds"], family_weights=dict(_L2_FAMILIES))
    else:
        _WORK["spec"] = replace(base_spec, seeds=_WORK["seeds"])


def _run_window(wid: str) -> tuple[str, int, int, int, float]:
    """训练单个因果月窗并对当月五大（及 A0 的 M2）打分落盘。"""
    t0 = time.perf_counter()
    _ensure_loaded()
    arm = _WORK["arm"]
    spec = _WORK["spec"]
    target = _WORK["out_dir"] / f"{wid}.parquet"
    m2_target = (_WORK["m2_out_dir"] / f"{wid}.parquet") if _WORK["m2_out_dir"] is not None else None

    tr_b5, va_b5, tr_m2, va_m2 = build_window_splits(
        _WORK["big5"], _WORK["big5_ko"], _WORK["big5_ready"],
        _WORK["m2"], _WORK["m2_ko"], _WORK["m2_ready"],
        wid, arm,
    )
    if va_b5.empty and va_m2.empty:
        pd.DataFrame(columns=[*KEEP_OOF_COLS, "score_raw", "score_zpen_015", "window_id"]).to_parquet(target, index=False)
        if m2_target is not None:
            pd.DataFrame(columns=[*KEEP_OOF_COLS, "score_raw", "score_zpen_015", "window_id"]).to_parquet(m2_target, index=False)
        return wid, len(tr_b5), 0, 0, time.perf_counter() - t0

    if len(tr_b5) < 500:
        raise RuntimeError(f"{arm}/{wid} 五大训练样本不足：{len(tr_b5)}")

    # 分域独立中心化：五大只由五大前缀拟合，彻底防止 M2 缺失特征拉偏五大父组均值
    b5_center = CanonicalPrefixCenterer().fit(tr_b5)
    tr_b5_c = b5_center.transform(tr_b5)
    va_b5_c = b5_center.transform(va_b5) if not va_b5.empty else va_b5

    m2_weight = float(ARM_M2_WEIGHTS.get(arm, 1.0))
    use_shifted_weight = (not tr_m2.empty) and (0.0 < m2_weight < 1.0)
    shift = m2_rel_round_shift(m2_weight, float(spec.decay)) if use_shifted_weight else 0.0

    if not tr_m2.empty:
        m2_center = CanonicalPrefixCenterer().fit(tr_m2)
        tr_m2_c = m2_center.transform(tr_m2)
        common_cols = list(tr_b5_c.columns)
        if use_shifted_weight:
            tr_b5_c["rel_round"] = pd.to_numeric(tr_b5_c["rel_round"], errors="raise").astype(np.float64)
            tr_m2_c["rel_round"] = pd.to_numeric(tr_m2_c["rel_round"], errors="raise").astype(np.float64) - shift
        tr_all = pd.concat([tr_b5_c, tr_m2_c[common_cols]], ignore_index=True)
    else:
        tr_m2_c = tr_m2
        tr_all = tr_b5_c

    use_ref = _WORK.get("level") != "L2"
    if use_ref and use_shifted_weight:
        # 降权联训臂：主模型直接训；校准尾段严格按纯五大自身 20% 切分（防 M2 唯一 rel_round 翻倍拉宽 tail）
        bundle = fit_v2_spec_bundle(
            tr_all, spec, fit_ref_scales=False,
            n_jobs=_WORK["inner_threads"], group_workers=1,
            tree_backend="native", matrix_cache=True, native_bin_cache=False,
            disk_cache=None, return_cal_artifacts=False,
        )
        head_b5, tail_b5, rounds_b5, cut_b5 = _ref_scale_split(tr_b5_c)
        if len(head_b5) >= 20 and len(tail_b5) >= 200:
            tail_earliest = pd.to_datetime(tail_b5["kickoff_utc"], utc=True, errors="coerce").min()
            m2_ko_c = pd.to_datetime(tr_m2_c["kickoff_utc"], utc=True, errors="coerce")
            m2_rd_c = _ready_time(tr_m2_c)
            head_m2 = tr_m2_c.loc[m2_ko_c.notna() & (m2_rd_c <= tail_earliest)]
            cal_head = pd.concat([head_b5, head_m2[list(head_b5.columns)]], ignore_index=True)
            calibrator = fit_v2_spec_bundle(
                cal_head, spec, fit_ref_scales=False,
                n_jobs=_WORK["inner_threads"], group_workers=1,
                tree_backend="native", matrix_cache=True, native_bin_cache=False,
                disk_cache=None, return_cal_artifacts=False,
            )
            cal_rounds = rounds_b5[rounds_b5 > cut_b5]
            for main_comp, cal_comp in zip(bundle["components"], calibrator["components"], strict=True):
                tail_prepared, raw_duals = _predict_view_family_duals(cal_comp["bundle"], tail_b5)
                sub_b = main_comp["bundle"]
                sub_b["ref_scales"] = compute_ref_scales_from_duals(
                    tail_prepared, raw_duals, sub_b["views"], sub_b["family_weights"],
                    cal_rounds=cal_rounds,
                )
    else:
        need_recal = use_ref and (not tr_m2.empty)
        bundle = fit_v2_spec_bundle(
            tr_all, spec, fit_ref_scales=use_ref,
            n_jobs=_WORK["inner_threads"], group_workers=1,
            tree_backend="native", matrix_cache=True, native_bin_cache=False,
            disk_cache=None, return_cal_artifacts=need_recal,
        )
        if need_recal:
            recalibrate_big5_ref_scales(bundle, spec)

    n_va_b5 = 0
    if not va_b5.empty:
        sc_b5 = predict_v2_spec_bundle(bundle, va_b5_c, return_bundle=True)
        if not np.isfinite(sc_b5["score_post_odd"]).all():
            raise RuntimeError(f"{arm}/{wid} 五大预测存在 NaN/Inf")
        out_b5 = _pack_oof(va_b5, sc_b5, wid)
        tmp = target.with_suffix(".tmp.parquet")
        out_b5.to_parquet(tmp, index=False)
        os.replace(tmp, target)
        n_va_b5 = len(out_b5)
    else:
        pd.DataFrame(columns=[*KEEP_OOF_COLS, "score_raw", "score_zpen_015", "window_id"]).to_parquet(target, index=False)

    n_va_m2 = 0
    if m2_target is not None:
        if not va_m2.empty:
            # 严格复刻生产包裸打 M2：用五大前缀 centerer（M2 联赛自动回退父组统计）
            va_m2_c = b5_center.transform(va_m2)
            sc_m2 = predict_v2_spec_bundle(bundle, va_m2_c, return_bundle=True)
            if not np.isfinite(sc_m2["score_post_odd"]).all():
                raise RuntimeError(f"{arm}/{wid} M2 预测存在 NaN/Inf")
            out_m2 = _pack_oof(va_m2, sc_m2, wid)
            tmp_m = m2_target.with_suffix(".tmp.parquet")
            out_m2.to_parquet(tmp_m, index=False)
            os.replace(tmp_m, m2_target)
            n_va_m2 = len(out_m2)
        else:
            pd.DataFrame(columns=[*KEEP_OOF_COLS, "score_raw", "score_zpen_015", "window_id"]).to_parquet(m2_target, index=False)

    return wid, len(tr_all), n_va_b5, n_va_m2, time.perf_counter() - t0


def run_smoke(arm: str = "A1", wid: str = "2025-11", inner_threads: int = 1, level: str = "L2", seed: int = 42) -> None:
    """单窗重负载冒烟，验证联训与防污染路径并标定单窗耗时。"""
    out_dir = EXP / f"windows_smoke_{arm}_{level}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    m2_dir = (EXP / f"windows_smoke_A0_m2_{level}_s{seed}") if arm == "A0" else ""
    if m2_dir:
        Path(m2_dir).mkdir(parents=True, exist_ok=True)
    _init_worker(arm, (seed,), inner_threads, str(out_dir), str(m2_dir), level=level)
    wid, ntr, nb5, nm2, dt = _run_window(wid)
    print(f"[冒烟通过] level={level} arm={arm} seed={seed} wid={wid} 训练={ntr:,} 五大验证={nb5:,} M2验证={nm2:,} 耗时={dt:.2f}s", flush=True)


def run_arms(arms: list[str], workers: int = 8, inner_threads: int = 1, level: str = "L2", seed: int = 42) -> None:
    """多进程并行跑指定实验臂的 36 窗 Dev + 5 窗 26/27 开放参考并合并 OOF。"""
    EXP.mkdir(parents=True, exist_ok=True)
    all_wids = DEV_MONTHS + REF_MONTHS
    timings_path = EXP / f"timings_{level}.json"
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.is_file() else {}
    tag = f"{level.lower()}_s{seed}"

    for arm in arms:
        win_dir = EXP / f"windows_{arm}_{tag}"
        win_dir.mkdir(parents=True, exist_ok=True)
        m2_dir = (EXP / f"windows_A0_m2_{tag}") if arm == "A0" else None
        if m2_dir is not None:
            m2_dir.mkdir(parents=True, exist_ok=True)

        todo = [
            w for w in all_wids
            if not (win_dir / f"{w}.parquet").is_file()
            or (m2_dir is not None and not (m2_dir / f"{w}.parquet").is_file())
        ]
        if not todo:
            print(f"[{level}/{arm}/s{seed}] 全部 {len(all_wids)} 窗命中缓存", flush=True)
        else:
            total = len(todo)
            t0 = time.perf_counter()
            print(f"[{level}/{arm}/s{seed}] 启动 {workers} 进程（每进程 {inner_threads} 线程），待跑 {total}/{len(all_wids)} 窗", flush=True)
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(arm, (seed,), inner_threads, str(win_dir), str(m2_dir) if m2_dir else "", level),
            ) as pool:
                futs = {}
                for idx_sub, wid in enumerate(reversed(todo)):
                    futs[pool.submit(_run_window, wid)] = wid
                    if idx_sub < workers:
                        time.sleep(0.5)
                for done, fut in enumerate(as_completed(futs), 1):
                    wid, ntr, nb5, nm2, dt = fut.result()
                    el = time.perf_counter() - t0
                    eta = el / done * (total - done)
                    print(
                        f"[{level}/{arm}/s{seed} {done}/{total}] {wid} 训练={ntr:,} 五大={nb5:,} M2={nm2:,} "
                        f"单窗={dt:.1f}s 累计={el:.1f}s ETA={eta:.0f}s",
                        flush=True,
                    )
            timings[f"{arm}_s{seed}_sec"] = round(time.perf_counter() - t0, 2)
            timings_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")

        parts = [pd.read_parquet(win_dir / f"{w}.parquet") for w in all_wids if (win_dir / f"{w}.parquet").is_file()]
        parts = [p for p in parts if not p.empty]
        oof = pd.concat(parts, ignore_index=True)
        oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
        oof.to_parquet(EXP / f"oof_{arm}_big5_{tag}.parquet", index=False)
        print(f"[{level}/{arm}] 合并完成 oof_{arm}_big5_{tag}.parquet，共 {len(oof):,} 行", flush=True)

        if m2_dir is not None:
            m2_parts = [pd.read_parquet(m2_dir / f"{w}.parquet") for w in all_wids if (m2_dir / f"{w}.parquet").is_file()]
            m2_parts = [p for p in m2_parts if not p.empty]
            m2_oof = pd.concat(m2_parts, ignore_index=True)
            m2_oof["match_id"] = pd.to_numeric(m2_oof["match_id"], errors="raise").astype(np.int64)
            m2_oof.to_parquet(EXP / f"oof_A0_m2_{tag}.parquet", index=False)
            print(f"[{level}/A0_m2] 合并完成 oof_A0_m2_{tag}.parquet，共 {len(m2_oof):,} 行", flush=True)


def _causal_platt_metrics(df: pd.DataFrame, score_col: str = "score_raw") -> dict[str, float]:
    """用严格因果月前缀单调 Platt 拟合 score -> P(不败)，避免样本内校准作弊。"""
    sub = df.loc[df["hk_odds"].ge(0.76) & df["unit"].notna()].copy()
    sub["y_unb"] = (sub["unit"].to_numpy(float) >= -1e-12).astype(int)
    months = sorted(sub["window_id"].astype(str).unique())
    preds, trues = [], []
    # 至少累积前 3 个已完赛月窗再开始打概率，保证因果
    for i in range(3, len(months)):
        cur_m = months[i]
        tr = sub.loc[sub["window_id"].isin(months[:i])]
        va = sub.loc[sub["window_id"].eq(cur_m)]
        if len(va) == 0 or tr["y_unb"].nunique() < 2:
            continue
        lr = LogisticRegression(C=1.0, solver="lbfgs").fit(
            tr[[score_col]].to_numpy(float), tr["y_unb"].to_numpy(int)
        )
        p = np.clip(lr.predict_proba(va[[score_col]].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)
        preds.append(p)
        trues.append(va["y_unb"].to_numpy(int))
    y_all = np.concatenate(trues) if trues else np.array([], dtype=int)
    p_all = np.concatenate(preds) if preds else np.array([], dtype=float)
    ic = float(spearmanr(sub[score_col].to_numpy(float), sub["unit"].to_numpy(float)).statistic) if len(sub) > 10 else np.nan
    return {
        "rows": int(len(sub)),
        "ic": round(ic, 5),
        "ll_unb": round(float(log_loss(y_all, p_all)), 5) if len(y_all) else np.nan,
        "brier_unb": round(float(brier_score_loss(y_all, p_all)), 5) if len(y_all) else np.nan,
    }


def _pure_topk_metrics(df: pd.DataFrame, k: int, score_col: str = "score_raw") -> dict[str, Any]:
    """剥离业务门槛/观察名单/zpen，仅保留 hk>=0.76 与同场 Top-1 预算约束的严格等量 Top-K 裸选。"""
    sub = df.loc[df["hk_odds"].ge(0.76) & df["unit"].notna()].copy()
    sub = sub.sort_values([score_col, "pair_id"], ascending=[False, True], kind="mergesort")
    top1 = sub.drop_duplicates("match_id", keep="first")
    picked = top1.head(k)
    m = eb.risk_metrics(picked, active_weeks=max(1, int(sub["sales_week"].nunique())))
    return m


def _fmt_15_row(name: str, dev_m: dict[str, Any], ref_m: dict[str, Any], s_shares: str) -> str:
    return (
        f"| {name} | {dev_m['picks']} | {dev_m['weekly_picks']:.2f} | {s_shares} | {dev_m['mcat_mix']} | "
        f"{dev_m['unbeaten_rate']:.2f}% | {dev_m['win_rate_no_push']:.2f}% | {dev_m['pure_unit']:+.1f} | "
        f"{dev_m['pure_unit_dd']:.1f} | {dev_m['pnl_u']:+.2f}u | {dev_m['max_dd_u']:.2f}u | "
        f"{dev_m['roi_pct']:+.2f}% | {dev_m['max_losing_streak']} | {dev_m['max_losing_days']} (实水 {dev_m['water_max_losing_days']}) | "
        f"{ref_m['pure_unit']:+.1f} ({ref_m['picks']}单 {ref_m['unbeaten_rate']:.1f}%) |"
    )


def generate_report(arms: list[str], level: str = "L2") -> str:
    """按两阶段铁律与标准 15 列规范生成完整报告。"""
    active = json.loads(ACTIVE_JSON.read_text(encoding="utf-8"))
    watch = set(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active)
    tag = f"{level.lower()}_s42"

    oofs: dict[str, pd.DataFrame] = {}
    for arm in arms:
        p = EXP / f"oof_{arm}_big5_{tag}.parquet"
        if p.is_file():
            oofs[arm] = pd.read_parquet(p, use_threads=False)
    m2_path = EXP / f"oof_A0_m2_{tag}.parquet"
    m2_oof = pd.read_parquet(m2_path, use_threads=False) if m2_path.is_file() else None

    lines: list[str] = [
        "# EXP-V34-M2-EXPLORE：V3.4 裸打 M2 严格因果复核与 M2 补训五大联训快筛",
        "",
        "- 口径：现役 `V34_LIVE_CLEAN`（`F0_eq6 + decay=0.991 + J1 σ=0.008 + CanonicalPrefixCenterer + zero_nongoal_luck`），单 seed=`42`，严格因果 36 窗 Dev（`2023-24`~`2025-26`）+ `2026-27` 开放参考。",
        "- 联训防污染：分域独立 `CanonicalPrefixCenterer`，且联训臂的 `ref_scales` 仅由校准尾段中的纯五大子集重算。",
        "- 汇报顺序固定：① 准（不败率 / 去走胜率 / 红黑走）→ ② 稳（最长连黑单 / 纯 unit 连亏日 / 日级回撤）→ ③ 收益与实盘港水护栏。",
        "",
    ]

    # ---------- 部分一：严格因果 V3.4 裸打 M2 ----------
    if m2_oof is not None and not m2_oof.empty:
        m2_sub = m2_oof.loc[m2_oof["hk_odds"].ge(0.76) & m2_oof["unit"].notna()].copy()
        m2_dev = m2_sub.loc[m2_sub["season"].isin(DEV_SEASONS)]
        m2_ref = m2_sub.loc[m2_sub["season"].eq(REF_SEASON)]

        lines += [
            "## 一、方向 A：现役 V3.4 纯五大模型「严格因果」跨打 M2（消除零训练跨时间前瞻）",
            "",
            "### 1.1 分数分桶校准（Dev 3 季，`score_zpen_015`）",
            "",
            "| 分数桶 | 行数 | 不败率 | 去走胜率 | 单均纯 unit | 实水 ROI |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        bins = [-99, 0.0, 0.8, 1.2, 1.5, 1.82, 2.2, 99]
        labels = ["<0", "[0,0.8)", "[0.8,1.2)", "[1.2,1.5)", "[1.5,1.82)", "[1.82,2.2)", ">=2.2"]
        m2_dev_b = m2_dev.assign(_b=pd.cut(m2_dev["score_zpen_015"], bins=bins, labels=labels))
        for lb, g in m2_dev_b.groupby("_b", observed=False):
            if g.empty:
                continue
            u = g["unit"].to_numpy(float)
            hk = g["hk_odds"].to_numpy(float)
            pnl = np.where(u > 0, u * hk, u)
            dec = (u > 1e-12) | (u < -1e-12)
            unb = (u >= -1e-12).mean() * 100
            wnp = (u > 1e-12).sum() / dec.sum() * 100 if dec.any() else 0.0
            lines.append(f"| {lb} | {len(g):,} | {unb:.2f}% | {wnp:.2f}% | {u.mean():+.4f} | {pnl.mean()*100:+.2f}% |")

        lines += [
            "",
            "### 1.2 按切片严格因果检验（同场 Top-1，`score_zpen_015 >= 1.82` & 纯裸选 Top-15%）",
            "",
            "| M2 切片 | Dev IC | Top-15% 不败 / 去走 / ROI | >=1.82 Top1 注数 | >=1.82 不败率 | >=1.82 去走胜率 | >=1.82 纯 unit | >=1.82 实水 ROI | 3 季纯 unit 明细 (23/24/25) | 26/27 >=1.82 (注/不败/纯u/ROI) |",
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
        slices_m2 = [
            ("全 M2 (6联赛)", lambda d: d),
            ("荷甲 + 葡超", lambda d: d[d["league"].isin(["荷甲", "葡超"])]),
            ("4 次级联赛", lambda d: d[~d["league"].isin(["荷甲", "葡超"])]),
            ("荷甲", lambda d: d[d["league"].eq("荷甲")]),
            ("葡超", lambda d: d[d["league"].eq("葡超")]),
            ("真报价 Real_Asian", lambda d: d[d["pool_tag"].eq("Real_Asian")]),
            ("真报价 - 牌", lambda d: d[d["pool_tag"].eq("Real_Asian") & d["mcat"].eq("card")]),
            ("真报价 - 角", lambda d: d[d["pool_tag"].eq("Real_Asian") & d["mcat"].eq("corner")]),
            ("推算盘 - 角", lambda d: d[d["pool_tag"].eq("Derived_Star") & d["mcat"].eq("corner")]),
            ("荷甲+葡超 真报价", lambda d: d[d["league"].isin(["荷甲", "葡超"]) & d["pool_tag"].eq("Real_Asian")]),
            ("荷甲+葡超 真牌", lambda d: d[d["league"].isin(["荷甲", "葡超"]) & d["pool_tag"].eq("Real_Asian") & d["mcat"].eq("card")]),
        ]
        for sname, fn in slices_m2:
            gd, gr = fn(m2_dev), fn(m2_ref)
            if gd.empty:
                continue
            ic = float(spearmanr(gd["score_raw"], gd["unit"]).statistic) if len(gd) > 10 else np.nan
            t15 = _pure_topk_metrics(gd, max(1, int(round(gd["match_id"].nunique() * 0.15))), "score_raw")
            hi_d = gd.loc[gd["score_zpen_015"] >= 1.82].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True]).drop_duplicates("match_id")
            md = eb.risk_metrics(hi_d, active_weeks=100)
            s_us = "/".join(
                f"{eb.risk_metrics(hi_d.loc[hi_d['season'].eq(s)], 1)['pure_unit']:+.1f}"
                for s in DEV_SEASONS
            )
            hi_r = gr.loc[gr["score_zpen_015"] >= 1.82].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True]).drop_duplicates("match_id")
            mr = eb.risk_metrics(hi_r, active_weeks=14)
            ref_str = f"{mr['picks']}单 / {mr['unbeaten_rate']:.1f}% / {mr['pure_unit']:+.1f} / {mr['roi_pct']:+.1f}%" if mr["picks"] else "0单"
            lines.append(
                f"| {sname} | {ic:+.4f} | {t15['unbeaten_rate']:.2f}% / {t15['win_rate_no_push']:.2f}% / {t15['roi_pct']:+.2f}% | "
                f"{md['picks']} | {md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | {md['pure_unit']:+.1f} | "
                f"{md['roi_pct']:+.2f}% | {s_us} | {ref_str} |"
            )
        lines.append("")

    # ---------- 部分二：方向 B（M2 补训五大，严格两阶段） ----------
    if "A0" in oofs:
        lines += [
            "## 二、方向 B：M2 补训五大联训对照（仅评估五大，严格两阶段）",
            "",
            "### 2.1 第一阶段：纯模型本体（剥离业务门槛 / 观察名单 / zpen）",
            "",
            "| 臂 | 评估池 | Dev Rank IC | 因果不败 LogLoss | 因果不败 Brier | 23-24 IC / LL | 24-25 IC / LL | 25-26 IC / LL | 26/27 IC |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
        ]
        for arm in arms:
            if arm not in oofs:
                continue
            df = oofs[arm]
            for pool_name, pmask in (
                ("全池 all_20", df["pool_tag"].notna()),
                ("真报价 Real_Asian", df["pool_tag"].astype(str).eq("Real_Asian")),
            ):
                d_dev = df.loc[pmask & df["season"].isin(DEV_SEASONS)]
                d_ref = df.loc[pmask & df["season"].eq(REF_SEASON)]
                m_all = _causal_platt_metrics(d_dev, "score_raw")
                s_parts = []
                for s in DEV_SEASONS:
                    ms = _causal_platt_metrics(d_dev.loc[d_dev["season"].eq(s)], "score_raw")
                    s_parts.append(f"{ms['ic']:+.4f} / {ms['ll_unb']:.4f}")
                ref_sub = d_ref.loc[d_ref["hk_odds"].ge(0.76) & d_ref["unit"].notna()]
                ref_ic = float(spearmanr(ref_sub["score_raw"], ref_sub["unit"]).statistic) if len(ref_sub) > 10 else np.nan
                lines.append(
                    f"| {arm} | {pool_name} | {m_all['ic']:+.5f} | {m_all['ll_unb']:.5f} | {m_all['brier_unb']:.5f} | "
                    f"{s_parts[0]} | {s_parts[1]} | {s_parts[2]} | {ref_ic:+.4f} |"
                )

        # 严格等量 Top-K 纯裸选（取与 A0 现役策略等量 K_dev / K_ref）
        picks_strat: dict[str, pd.DataFrame] = {}
        for arm in arms:
            if arm not in oofs:
                continue
            picks_strat[arm] = eb.select_picks(
                oofs[arm], active, score_col="score_zpen_015",
                watchlist=watch, market_regular_thresholds=mkt_floors,
            )
        k_dev = int(picks_strat["A0"]["season"].isin(DEV_SEASONS).sum())
        k_ref = int(picks_strat["A0"]["season"].eq(REF_SEASON).sum())

        lines += [
            "",
            f"### 2.2 第一阶段：纯模型严格等量 Top-K 裸选（`score_raw`，无观察名单/无 zpen/无补漏，Dev K={k_dev}，26/27 K={k_ref}）",
            "",
            "| 臂 | Dev 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑单 | 纯连亏日 | 23/24/25 纯 unit | 26/27 Top-K 不败 / 纯u |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
        for arm in arms:
            if arm not in oofs:
                continue
            df = oofs[arm]
            d_dev = df.loc[df["season"].isin(DEV_SEASONS)]
            d_ref = df.loc[df["season"].eq(REF_SEASON)]
            sub_d = d_dev.loc[d_dev["hk_odds"].ge(0.76) & d_dev["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
            sub_r = d_ref.loc[d_ref["hk_odds"].ge(0.76) & d_ref["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
            md = eb.risk_metrics(sub_d, active_weeks=int(d_dev["sales_week"].nunique()))
            mr = eb.risk_metrics(sub_r, active_weeks=max(1, int(d_ref["sales_week"].nunique())))
            s_us = " / ".join(f"{eb.risk_metrics(sub_d.loc[sub_d['season'].eq(s)], 1)['pure_unit']:+.1f}" for s in DEV_SEASONS)
            lines.append(
                f"| {arm} | {md['picks']} | {md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | "
                f"{md['pure_unit']:+.1f} | {md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['roi_pct']:+.2f}% | "
                f"{md['max_losing_streak']} | {md['max_losing_days']} | {s_us} | {mr['unbeaten_rate']:.1f}% / {mr['pure_unit']:+.1f} |"
            )

        # ---------- 第二阶段：现役 V3.4 完整策略标准 15 列 ----------
        dev_weeks = int(oofs["A0"].loc[oofs["A0"]["season"].isin(DEV_SEASONS), "sales_week"].nunique())
        ref_weeks = max(1, int(oofs["A0"].loc[oofs["A0"]["season"].eq(REF_SEASON), "sales_week"].nunique()))
        season_weeks = {
            s: max(1, int(oofs["A0"].loc[oofs["A0"]["season"].eq(s), "sales_week"].nunique()))
            for s in (*DEV_SEASONS, REF_SEASON)
        }

        lines += [
            "",
            "### 2.3 第二阶段：现役 V3.4 完整策略重放（标准 15 列，`zpen=0.15@1.82 + 观察名单6项 + 客角1.55补漏`）",
            "",
            "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
            "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
        for arm in arms:
            if arm not in picks_strat:
                continue
            pk = picks_strat[arm]
            pk_d = pk.loc[pk["season"].isin(DEV_SEASONS)]
            pk_r = pk.loc[pk["season"].eq(REF_SEASON)]
            md = eb.risk_metrics(pk_d, active_weeks=dev_weeks)
            mr = eb.risk_metrics(pk_r, active_weeks=ref_weeks)
            n_d = max(1, len(pk_d))
            shares = "/".join(f"{(pk_d['season'].eq(s).sum() / n_d * 100):.1f}%" for s in DEV_SEASONS)
            lines.append(_fmt_15_row(f"{arm} ({ARM_DEFS[arm][:10]})", md, mr, shares))

        # 相对 A0 新增 / 移除红黑走 + 分季明细 + 球角牌明细 + 真盘/推算盘 9 切片 + 漂移检查
        lines += [
            "",
            "### 2.4 相对 A0 基准新增 / 移除红黑走（Dev）与跨季出单率漂移",
            "",
        ]
        for arm in arms:
            if arm not in picks_strat:
                continue
            diff_str = eb.diff_rbp(picks_strat["A0"], picks_strat[arm])
            drift = eb.season_drift(oofs[arm], picks_strat[arm], season_weeks)
            lines.append(
                f"- **{arm}**：相对 A0 → `{diff_str}`；Dev 季均出单率 `{drift['dev_avg_pick_rate_pct']:.2f}%`，"
                f"26/27 降幅 `{drift['reference_drop_pct']:.1f}%`（alert=`{drift['alert']}`）"
            )

        lines += [
            "",
            "### 2.5 分季逐年明细（策略层）",
            "",
            "| 臂 | 赛季 | 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm in arms:
            if arm not in picks_strat:
                continue
            pk = picks_strat[arm]
            for s in (*DEV_SEASONS, REF_SEASON):
                ms = eb.risk_metrics(pk.loc[pk["season"].eq(s)], active_weeks=season_weeks[s])
                lines.append(
                    f"| {arm} | {s} | {ms['picks']} | {ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | "
                    f"{ms['pure_unit']:+.1f} | {ms['pure_unit_dd']:.1f} | {ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% | "
                    f"{ms['max_losing_streak']} | {ms['max_losing_days']} |"
                )

        lines += [
            "",
            "### 2.6 球 / 角 / 牌独立明细与真盘 / 推算盘 9 切片（Dev，策略层）",
            "",
            "| 臂 | 来源 | 品类 | 注数 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm in arms:
            if arm not in picks_strat:
                continue
            pk_d = picks_strat[arm].loc[picks_strat[arm]["season"].isin(DEV_SEASONS)]
            for sl in eb.slice_report(pk_d, dev_weeks, season_weeks):
                if sl["picks"] == 0:
                    continue
                lines.append(
                    f"| {arm} | {sl['origin']} | {sl['mcat']} | {sl['picks']} | {sl['unbeaten_rate']:.2f}% | "
                    f"{sl['win_rate_no_push']:.2f}% | {sl['pure_unit']:+.1f} | {sl['pnl_u']:+.2f}u | {sl['roi_pct']:+.2f}% |"
                )

    report_text = "\n".join(lines) + "\n"
    report_name = f"report_{level.lower()}.md"
    (EXP / report_name).write_text(report_text, encoding="utf-8")
    print(f"[报告已生成] {EXP / report_name}", flush=True)
    return report_text


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-V34-M2-EXPLORE 36 窗联训与跨打快筛")
    parser.add_argument("--mode", choices=("smoke", "run", "report"), default="run")
    parser.add_argument("--level", choices=("L2", "L3"), default="L2", help="L2=3族代理快筛, L3=完整6族")
    parser.add_argument("--arms", default="A0,A1,A2", help="逗号分隔实验臂")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--inner-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if args.mode == "smoke":
        run_smoke(arm=arms[0], inner_threads=args.inner_threads, level=args.level, seed=args.seed)
    elif args.mode == "run":
        run_arms(arms, workers=args.workers, inner_threads=args.inner_threads, level=args.level, seed=args.seed)
        if args.seed == 42 and all(a in ("A0", "A1", "A2") for a in arms):
            generate_report(arms, level=args.level)
    else:
        generate_report(arms, level=args.level)


if __name__ == "__main__":
    main()
