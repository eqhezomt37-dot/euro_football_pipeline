"""EXP-V34-M2-EXPLORE 极速真 6 族降权快筛（A0_q vs A3_NL_PT_w03 vs A2_w03）。

三项同口径无损提速（~12x，3 臂合计 ~5 分钟）：
1. 严格因果 14 季度窗（每 3 个月重训一次，100% 覆盖 4 季全部 5,041 场五大比赛，零泄漏）；
2. 复用硬盘现成 J1_s008_seed42 对应窗口的纯五大 ref_scales，省去 fit_ref_scales 二次重训（×2）；
3. 零改动生产代码实现精确样本权重 w=0.3：利用 decay=0.991 将 M2 训练行 rel_round 左移
   ln(1/0.3)/ln(1/0.991) = 133.1723045 轮，在 compute_time_weights 下数学精确等价于权重 ×0.3。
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

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", ROOT / "scripts", EXP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_benchmark as eb
import run_m2_explore as m2mod
from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.raw_oof_store import RawOOFStore, compute_ref_scales_from_duals
from model.core.resource_scheduler import set_process_priority_windows
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
S42_OOF_DIR = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
S42_NAME = "J1_s008_seed42"
M2_WEIGHT = 0.30
DECAY = 0.991
REL_SHIFT_W03 = math.log(1.0 / M2_WEIGHT) / math.log(1.0 / DECAY)

# 14 个严格因果季度窗，100% 覆盖 2023-08 ~ 2026-12 全 4 季
QUARTER_WINDOWS: list[tuple[str, str, str]] = [
    ("2023-08", "2023-08-01", "2023-11-01"),
    ("2023-11", "2023-11-01", "2024-02-01"),
    ("2024-02", "2024-02-01", "2024-05-01"),
    ("2024-05", "2024-05-01", "2024-08-01"),
    ("2024-08", "2024-08-01", "2024-11-01"),
    ("2024-11", "2024-11-01", "2025-02-01"),
    ("2025-02", "2025-02-01", "2025-05-01"),
    ("2025-05", "2025-05-01", "2025-08-01"),
    ("2025-08", "2025-08-01", "2025-11-01"),
    ("2025-11", "2025-11-01", "2026-02-01"),
    ("2026-02", "2026-02-01", "2026-05-01"),
    ("2026-05", "2026-05-01", "2026-08-01"),
    ("2026-08", "2026-08-01", "2026-11-01"),
    ("2026-11", "2026-11-01", "2027-01-01"),
]

ARM_SPECS: dict[str, str] = {
    "A0_q": "纯五大同口径季度基准（M2 权重 0）",
    "A3_NL_PT_w03": "五大 + 葡超/荷甲纯真报价 observed（M2 权重 0.30）",
    "A2_w03": "五大 + M2 全 6 联赛纯真报价 observed（M2 权重 0.30）",
}

_WORK: dict[str, Any] = {}


def load_j1_ref_scales_by_month() -> dict[str, list[dict[str, Any]]]:
    """从硬盘 J1_s008_seed42 RawOOFStore 提取各月窗纯五大 ref_scales（一次性 <3s）。"""
    store = RawOOFStore(S42_OOF_DIR)
    by_month: dict[str, list[dict[str, Any]]] = {}
    for wid in sorted(store.list_windows(S42_NAME)):
        ym = wid.split("_")[-1]
        stored = store.load_window_raw(S42_NAME, wid)
        meta, cal = stored["metadata"], stored["cal_tail_raw"]
        comp_scales: list[dict[str, Any]] = []
        for idx, comp in enumerate(meta["components"]):
            views = list(comp["views"])
            fw = {str(k): float(v) for k, v in comp.get("family_weights", eb.FAMILY_WEIGHTS).items()}
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in fw}
            comp_scales.append(compute_ref_scales_from_duals(cal, cal_duals, views, fw, cal_rounds=meta.get("cal_rounds")))
        by_month[ym] = comp_scales
    return by_month


def _pick_ref_scales(by_month: dict[str, list[dict[str, Any]]], start_ym: str) -> list[dict[str, Any]]:
    if start_ym in by_month:
        return by_month[start_ym]
    earlier = [k for k in sorted(by_month) if k <= start_ym]
    return by_month[earlier[-1]] if earlier else by_month[sorted(by_month)[0]]


def _select_m2(m2_df: pd.DataFrame, arm: str) -> pd.DataFrame:
    if arm == "A0_q":
        return m2_df.iloc[0:0].copy()
    obs = m2_df["pool_tag"].astype(str).eq("Real_Asian") & m2_df["price_origin"].astype(str).eq("observed")
    if arm == "A3_NL_PT_w03":
        return m2_df.loc[obs & m2_df["league"].isin(m2mod.M2_PE_LEAGUES)].copy()
    if arm == "A2_w03":
        return m2_df.loc[obs].copy()
    raise ValueError(f"未知实验臂：{arm}")


def _init_worker(arm: str, out_dir: str, ref_scales_map: dict[str, list[dict[str, Any]]]) -> None:
    set_process_priority_windows(True)
    _WORK.clear()
    _WORK["arm"] = arm
    _WORK["out_dir"] = Path(out_dir)
    _WORK["ref_scales_map"] = ref_scales_map


def _ensure_loaded() -> None:
    if "big5" in _WORK:
        return
    big5 = m2mod._prepare_frame(m2mod.BIG5_DS, is_m2=False)
    m2 = m2mod._prepare_frame(m2mod.M2_DS, is_m2=True)
    _WORK["big5"] = big5
    _WORK["big5_ko"] = pd.to_datetime(big5["kickoff_utc"], utc=True, format="mixed")
    _WORK["big5_ready"] = m2mod._ready_time(big5)
    _WORK["m2"] = m2
    _WORK["m2_ko"] = pd.to_datetime(m2["kickoff_utc"], utc=True, format="mixed")
    _WORK["m2_ready"] = m2mod._ready_time(m2)
    base_spec = get_spec("big5.closing_proxy_live.multi.v34_clean-v3.4.0")
    _WORK["spec"] = replace(base_spec, seeds=(42,))


def _run_quarter(item: tuple[str, str, str]) -> tuple[str, int, int, float]:
    qid, start_s, end_s = item
    t0 = time.perf_counter()
    _ensure_loaded()
    arm = _WORK["arm"]
    spec = _WORK["spec"]
    target = _WORK["out_dir"] / f"{qid}.parquet"

    start = pd.Timestamp(start_s, tz="UTC")
    end = pd.Timestamp(end_s, tz="UTC")
    b5 = _WORK["big5"]
    b5_ko, b5_rd = _WORK["big5_ko"], _WORK["big5_ready"]
    tr_b5 = b5.loc[(b5_ko < start) & (b5_rd <= start) & b5["unit"].notna()].copy()
    va_b5 = b5.loc[(b5_ko >= start) & (b5_ko < end) & (b5["team_played_min"] >= 4)].copy()
    if va_b5.empty:
        pd.DataFrame(columns=[*m2mod.KEEP_OOF_COLS, "score_raw", "score_zpen_015", "window_id"]).to_parquet(target, index=False)
        return qid, len(tr_b5), 0, time.perf_counter() - t0

    m2 = _WORK["m2"]
    m2_ko, m2_rd = _WORK["m2_ko"], _WORK["m2_ready"]
    tr_m2 = _select_m2(m2.loc[(m2_ko < start) & (m2_rd <= start) & m2["unit"].notna()], arm)

    b5_center = CanonicalPrefixCenterer().fit(tr_b5)
    tr_b5_c = b5_center.transform(tr_b5)
    va_b5_c = b5_center.transform(va_b5)

    if not tr_m2.empty:
        m2_center = CanonicalPrefixCenterer().fit(tr_m2)
        tr_m2_c = m2_center.transform(tr_m2)
        # 数学精确降权 w=0.30：在 decay=0.991 下将 M2 rel_round 左移 REL_SHIFT_W03 轮
        tr_m2_c["rel_round"] = pd.to_numeric(tr_m2_c["rel_round"], errors="raise").astype(np.float64) - REL_SHIFT_W03
        tr_b5_c["rel_round"] = pd.to_numeric(tr_b5_c["rel_round"], errors="raise").astype(np.float64)
        tr_all = pd.concat([tr_b5_c, tr_m2_c[list(tr_b5_c.columns)]], ignore_index=True)
    else:
        tr_all = tr_b5_c

    # 关 fit_ref_scales 省掉二次重训，直接注入同窗纯五大 J1 ref_scales
    bundle = fit_v2_spec_bundle(
        tr_all, spec, fit_ref_scales=False,
        n_jobs=1, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        disk_cache=None, return_cal_artifacts=False,
    )
    scales_list = _pick_ref_scales(_WORK["ref_scales_map"], qid)
    for comp, sc in zip(bundle["components"], scales_list):
        comp["bundle"]["ref_scales"] = sc

    sc_b5 = predict_v2_spec_bundle(bundle, va_b5_c, return_bundle=True)
    if not np.isfinite(sc_b5["score_post_odd"]).all():
        raise RuntimeError(f"{arm}/{qid} 预测含 NaN/Inf")
    out_b5 = m2mod._pack_oof(va_b5, sc_b5, qid)
    tmp = target.with_suffix(".tmp.parquet")
    out_b5.to_parquet(tmp, index=False)
    os.replace(tmp, target)
    return qid, len(tr_all), len(out_b5), time.perf_counter() - t0


def run_self_check() -> None:
    """1 秒不变量自检：验证 rel_round 左移在 compute_time_weights 下精确等于 ×0.30 且不入特征列。"""
    from model.core.antisym import compute_time_weights
    from model.core.v2_engine import get_feature_set
    spec = get_spec("big5.closing_proxy_live.multi.v34_clean-v3.4.0")
    feat_cols, dom_dict = get_feature_set(spec.feature_set)
    all_feats = set(feat_cols) | {c for v in (dom_dict or {}).values() for c in v}
    assert "rel_round" not in all_feats, "rel_round 不应作为特征列！"
    r_b5 = np.array([10.0, 20.0, 30.0, 40.0])
    r_m2 = np.array([10.0, 20.0, 30.0, 40.0]) - REL_SHIFT_W03
    ref_r = float(np.max(np.concatenate([r_b5, r_m2]))) + 1.0
    assert ref_r == 41.0
    w_all = compute_time_weights(np.concatenate([r_b5, r_m2]), ref_round=ref_r, decay=DECAY)
    ratios = w_all[4:] / w_all[:4]
    max_err = float(np.max(np.abs(ratios - M2_WEIGHT)))
    assert max_err < 1e-12, f"权重误差过大：{max_err}"
    print(f"[自检通过] rel_round 左移={REL_SHIFT_W03:.4f} 轮，精确权重比={ratios[0]:.8f}（误差 {max_err:.2e}），不在特征列。", flush=True)


def evaluate_and_write_report(arm_oofs: dict[str, Path]) -> None:
    """统一对齐公共样本，按两阶段铁律 + 早停判据 + 15 列生成快筛终审报告。"""
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch = set(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active)

    print("[评估] 加载 J1_s008_seed42 月度基准与 3 组季度快筛 OOF...", flush=True)
    df_s42 = eb.replay_oof(S42_OOF_DIR, S42_NAME, eb.J1_DS, "live_j1")
    df_s42["match_id"] = pd.to_numeric(df_s42["match_id"]).astype(np.int64)
    df_s42["score_raw"] = pd.to_numeric(df_s42["score_raw_odd"]).astype(np.float64)
    df_s42 = df_s42.loc[df_s42["round_no"].ge(5)].reset_index(drop=True)

    frames: dict[str, pd.DataFrame] = {"J1_s008_seed42(月度)": df_s42}
    for nm, p in arm_oofs.items():
        d = pd.read_parquet(p, use_threads=False)
        d["match_id"] = pd.to_numeric(d["match_id"]).astype(np.int64)
        d["round_no"] = pd.to_numeric(d["team_played_min"], errors="coerce") + 1
        frames[nm] = d.loc[d["round_no"].ge(5)].reset_index(drop=True)

    # 严格对齐到 (match_id, pair_id, side_tag) 公共交集
    common = None
    keys_map: dict[str, pd.MultiIndex] = {}
    for nm, fr in frames.items():
        k = pd.MultiIndex.from_arrays([fr["match_id"].to_numpy(), fr["pair_id"].astype(str).to_numpy(), fr["side_tag"].astype(str).to_numpy()])
        keys_map[nm] = k
        common = k if common is None else common.intersection(k)
    assert common is not None
    for nm in list(frames):
        frames[nm] = frames[nm].loc[keys_map[nm].isin(common)].reset_index(drop=True)
    print(f"  [严格对齐] 4 臂统一公共样本={len(common):,} 行 / {frames['A0_q']['match_id'].nunique():,} 场", flush=True)

    dev_weeks = int(frames["A0_q"].loc[frames["A0_q"]["season"].isin(DEV_SEASONS), "sales_week"].nunique())
    ref_weeks = max(1, int(frames["A0_q"].loc[frames["A0_q"]["season"].eq(REF_SEASON), "sales_week"].nunique()))
    season_weeks = {s: max(1, int(frames["A0_q"].loc[frames["A0_q"]["season"].eq(s), "sales_week"].nunique())) for s in (*DEV_SEASONS, REF_SEASON)}

    order = ["J1_s008_seed42(月度)", "A0_q", "A3_NL_PT_w03", "A2_w03"]
    picks_prod = {nm: eb.select_picks(frames[nm], active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=mkt_floors) for nm in order}
    picks_b0 = {nm: eb.select_picks(frames[nm], active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=None) for nm in order}

    k_dev = int(picks_prod["A0_q"]["season"].isin(DEV_SEASONS).sum())
    k_ref = int(picks_prod["A0_q"]["season"].eq(REF_SEASON).sum())
    k_by_s = {s: int(picks_prod["A0_q"]["season"].eq(s).sum()) for s in (*DEV_SEASONS, REF_SEASON)}

    lines: list[str] = [
        "# EXP-V34-M2-EXPLORE 极速真 6 族降权快筛报告（M2 权重 `w=0.30`：`A0_q` vs `A3_NL_PT_w03` vs `A2_w03`）",
        "",
        f"- **严格同口径**：完整 6 族 6 视角（`seed=42`），14 个严格因果季度窗全覆盖 4 季 `{len(common):,}` 行 / `{frames['A0_q']['match_id'].nunique():,}` 场，统一复用同窗纯五大 `J1` `ref_scales`，M2 行精确权重 `0.30`。",
        "- **对比锚点**：同口径主锚为 `A0_q`（纯五大季度基准），并附月度 `J1_s008_seed42(月度)` 作参照。",
        "",
        "## 一、第一阶段：纯模型本体（`score_raw`，无观察名单/无 zpen/无补漏）",
        "",
        "| 方案 | 评估池 | Dev Rank IC | 因果不败 LogLoss | 因果 Brier | 23-24 IC / LL | 24-25 IC / LL | 25-26 IC / LL | 26/27 IC |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
    ]
    ll_s: dict[tuple[str, str], float] = {}
    for nm in order:
        df = frames[nm]
        for pname, pm in (("全池 all_20", pd.Series(True, index=df.index)), ("纯真报价 observed", df["price_origin"].astype(str).eq("observed"))):
            dd = df.loc[pm & df["season"].isin(DEV_SEASONS)]
            dr = df.loc[pm & df["season"].eq(REF_SEASON)]
            ma = m2mod._causal_platt_metrics(dd, "score_raw")
            sp = []
            for s in DEV_SEASONS:
                ms = m2mod._causal_platt_metrics(dd.loc[dd["season"].eq(s)], "score_raw")
                sp.append(f"{ms['ic']:+.4f} / {ms['ll_unb']:.4f}")
                if pname == "全池 all_20":
                    ll_s[(nm, s)] = ms["ll_unb"]
            rsub = dr.loc[dr["hk_odds"].ge(0.76) & dr["unit"].notna()]
            ric = float(spearmanr(rsub["score_raw"], rsub["unit"]).statistic) if len(rsub) > 10 else np.nan
            lines.append(f"| {nm} | {pname} | {ma['ic']:+.5f} | {ma['ll_unb']:.5f} | {ma['brier_unb']:.5f} | {sp[0]} | {sp[1]} | {sp[2]} | {ric:+.4f} |")

    lines += [
        "",
        f"### 1.2 纯模型严格等量 Top-K 裸选（Dev K={k_dev} / 26-27 K={k_ref}）与分季早停判据（对 `A0_q`）",
        "",
        "| 方案 | Dev 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 | 26/27 Top-K 不败 / 纯u | 早停(对A0_q) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
    ]
    topk_s: dict[tuple[str, str], dict[str, Any]] = {}
    for nm in order:
        df = frames[nm]
        for s in (*DEV_SEASONS, REF_SEASON):
            ds_s = df.loc[df["season"].eq(s) & df["hk_odds"].ge(0.76) & df["unit"].notna()]
            ts = ds_s.sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_by_s[s])
            topk_s[(nm, s)] = eb.risk_metrics(ts, active_weeks=season_weeks[s])
    for nm in order:
        df = frames[nm]
        dd = df.loc[df["season"].isin(DEV_SEASONS) & df["hk_odds"].ge(0.76) & df["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
        dr = df.loc[df["season"].eq(REF_SEASON) & df["hk_odds"].ge(0.76) & df["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
        md = eb.risk_metrics(dd, dev_weeks)
        mr = eb.risk_metrics(dr, ref_weeks)
        if nm in ("A3_NL_PT_w03", "A2_w03"):
            cnt = sum((ll_s[(nm, s)] < ll_s[("A0_q", s)]) and (topk_s[(nm, s)]["unbeaten_rate"] > topk_s[("A0_q", s)]["unbeaten_rate"]) for s in DEV_SEASONS)
            verdict = f"{cnt}/3"
        else:
            verdict = "基准"
        lines.append(
            f"| {nm} | {md['picks']} | {md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | "
            f"{md['pure_unit']:+.1f} | {md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['roi_pct']:+.2f}% | "
            f"{md['max_losing_streak']} | {md['max_losing_days']} | {mr['unbeaten_rate']:.1f}% / {mr['pure_unit']:+.1f} | {verdict} |"
        )

    lines += ["", "| 对比臂 | 赛季 | K_s | ΔLL (vs A0_q) | A0_q Top-K 不败 | 试验臂 Top-K 不败 | Δ不败率 | 单季判定 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for nm in ("A3_NL_PT_w03", "A2_w03"):
        for s in DEV_SEASONS:
            dll = ll_s[(nm, s)] - ll_s[("A0_q", s)]
            u0, u1 = topk_s[("A0_q", s)]["unbeaten_rate"], topk_s[(nm, s)]["unbeaten_rate"]
            ok = (dll < 0) and (u1 > u0)
            lines.append(f"| {nm} | {s} | {k_by_s[s]} | {dll:+.5f} | {u0:.2f}% | {u1:.2f}% | {u1-u0:+.2f}pp | {'PASS' if ok else 'FAIL'} |")

    def _row15(title: str, pk: pd.DataFrame) -> str:
        pd_d = pk.loc[pk["season"].isin(DEV_SEASONS)]
        pd_r = pk.loc[pk["season"].eq(REF_SEASON)]
        md = eb.risk_metrics(pd_d, dev_weeks)
        mr = eb.risk_metrics(pd_r, ref_weeks)
        sh = "/".join(f"{pd_d['season'].eq(s).sum() / max(1, len(pd_d)) * 100:.1f}%" for s in DEV_SEASONS)
        return (
            f"| {title} | {md['picks']} | {md['weekly_picks']:.2f} | {sh} | {md['mcat_mix']} | "
            f"{md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | {md['pure_unit']:+.1f} | "
            f"{md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['max_dd_u']:.2f}u | "
            f"{md['roi_pct']:+.2f}% | {md['max_losing_streak']} | "
            f"{md['max_losing_days']} (实水 {md['water_max_losing_days']}) | "
            f"{mr['pure_unit']:+.1f} ({mr['picks']}单 {mr['unbeaten_rate']:.1f}%) |"
        )

    hdr15 = [
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    lines += ["", "## 二、第二阶段：现役 V3.4 完整策略重放（标准 15 列）", "", "### 2.1 现役线上全策略（`1.82 + 观察名单 6 项 + 客角* 1.55 补漏`）", "", *hdr15]
    for nm in order:
        lines.append(_row15(nm, picks_prod[nm]))

    lines += ["", "### 2.2 剥离客角补漏（纯 `@ 1.82 + 观察名单 6 项`）", "", *hdr15]
    for nm in order:
        lines.append(_row15(nm, picks_b0[nm]))

    lines += ["", "### 2.3 策略层相对 `A0_q` 新增 / 移除红黑走（Dev，现役全策略）", ""]
    for nm in ("A3_NL_PT_w03", "A2_w03"):
        dstr = eb.diff_rbp(
            picks_prod["A0_q"].loc[picks_prod["A0_q"]["season"].isin(DEV_SEASONS)],
            picks_prod[nm].loc[picks_prod[nm]["season"].isin(DEV_SEASONS)],
        )
        lines.append(f"- `{nm}` 相对 `A0_q` → `{dstr}`")

    lines += ["", "### 2.4 客角* 1.55 补漏区与真/推关键切片拆账（Dev）", "", "| 方案 | 切片 | 注数 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for nm in order:
        pk_d = picks_prod[nm].loc[picks_prod[nm]["season"].isin(DEV_SEASONS)]
        b0_d = picks_b0[nm].loc[picks_b0[nm]["season"].isin(DEV_SEASONS)]
        b0_ids = set(b0_d["match_id"].astype(np.int64))
        add_d = pk_d.loc[~pk_d["match_id"].astype(np.int64).isin(b0_ids)]
        for label, sub in (
            ("客角* 1.55 补漏新增", add_d),
            ("observed corner", pk_d.loc[pk_d["price_origin"].eq("observed") & pk_d["mcat"].eq("corner")]),
            ("derived corner", pk_d.loc[pk_d["price_origin"].ne("observed") & pk_d["mcat"].eq("corner")]),
            ("observed card", pk_d.loc[pk_d["price_origin"].eq("observed") & pk_d["mcat"].eq("card")]),
            ("derived card", pk_d.loc[pk_d["price_origin"].ne("observed") & pk_d["mcat"].eq("card")]),
        ):
            ms = eb.risk_metrics(sub, dev_weeks) if len(sub) else {"picks": 0, "unbeaten_rate": 0.0, "win_rate_no_push": 0.0, "pure_unit": 0.0, "pnl_u": 0.0, "roi_pct": 0.0}
            lines.append(f"| {nm} | {label} | {ms['picks']} | {ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | {ms['pure_unit']:+.1f} | {ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% |")

    lines += ["", "### 2.5 各底座逐层自适应门槛扫描（L2 无补漏 `@1.82~1.60` + L3 `@1.75/1.70 + 客角 1.55`，仅 Dev 标定）", "", *hdr15]
    for nm in order:
        for thr in (1.75, 1.70, 1.65, 1.60):
            cfg = json.loads(json.dumps(active))
            cfg["thresholds"]["regular"] = thr
            pk = eb.select_picks(frames[nm], cfg, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=None)
            lines.append(_row15(f"{nm} L2@{thr:.2f}(无补漏)", pk))
        for thr in (1.75, 1.70):
            cfg = json.loads(json.dumps(active))
            cfg["thresholds"]["regular"] = thr
            pk = eb.select_picks(frames[nm], cfg, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=mkt_floors)
            lines.append(_row15(f"{nm} L3@{thr:.2f}+客角1.55", pk))

    out = EXP / "report_fast_w03.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[极速报告已生成] {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--arms", nargs="+", default=["A0_q", "A3_NL_PT_w03", "A2_w03"])
    args = parser.parse_args()

    t_all = time.perf_counter()
    run_self_check()
    print("[0/3] 提取硬盘 J1_s008_seed42 纯五大 ref_scales...", flush=True)
    ref_scales_map = load_j1_ref_scales_by_month()
    print(f"  已加载 {len(ref_scales_map)} 个月窗 ref_scales（{time.perf_counter() - t_all:.1f}s）", flush=True)

    arm_oofs: dict[str, Path] = {}
    for arm in args.arms:
        win_dir = EXP / f"windows_fast_{arm}"
        win_dir.mkdir(parents=True, exist_ok=True)
        todo = [q for q in QUARTER_WINDOWS if not (win_dir / f"{q[0]}.parquet").is_file()]
        if not todo:
            print(f"[快筛/{arm}] 全部 {len(QUARTER_WINDOWS)} 季度窗命中缓存", flush=True)
        else:
            t0 = time.perf_counter()
            print(f"[快筛/{arm}] 启动 {args.workers} 进程，待跑 {len(todo)}/{len(QUARTER_WINDOWS)} 季度窗", flush=True)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(arm, str(win_dir), ref_scales_map),
            ) as pool:
                futs = {}
                for i, q in enumerate(reversed(todo)):
                    futs[pool.submit(_run_quarter, q)] = q[0]
                    if i < args.workers:
                        time.sleep(0.25)
                for done, fut in enumerate(as_completed(futs), 1):
                    qid, ntr, nva, dt = fut.result()
                    el = time.perf_counter() - t0
                    eta = el / done * (len(todo) - done)
                    print(f"[快筛/{arm} {done}/{len(todo)}] {qid} 训练={ntr:,} 验证={nva:,} 单窗={dt:.1f}s 累计={el:.1f}s ETA={eta:.0f}s", flush=True)
        parts = [pd.read_parquet(win_dir / f"{q[0]}.parquet") for q in QUARTER_WINDOWS if (win_dir / f"{q[0]}.parquet").is_file()]
        oof = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
        out_p = EXP / f"oof_fast_{arm}.parquet"
        oof.to_parquet(out_p, index=False)
        arm_oofs[arm] = out_p
        print(f"[快筛/{arm}] 合并完成 {out_p.name}（{len(oof):,} 行）", flush=True)

    evaluate_and_write_report(arm_oofs)
    print(f"[全部完成] 总耗时 {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
