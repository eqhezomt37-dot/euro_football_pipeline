"""C1 早盘 decay=0.991 vs 1.0 极速对照脚本（支持 --fast-l2 4季冻窗 ~40s 快筛 & 全量 36 窗）。

严格边界：
1. 100% 只读本地 Parquet 与既有 RawOOFStore，不触碰主库 europe_football.sqlite3（零干扰后台 5Dollar 补抓）；
2. 多进程前锁定 BLAS/OpenMP 单线程，Windows 进程降为 BelowNormal 优先级；
3. --fast-l2 在完全相同的 4 个完整赛季冻窗（2023-24/2024-25/2025-26/2026-27）上并行对照 C1_early(decay=1.0) vs C1_early(decay=0.991)，
   并与现役 2seed C1_live 配对输出完整早盘独立表现、早临一致率、路线 A/B 分层收益与 113 周配对 Bootstrap。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from dataclasses import replace
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[2]
for _p in (str(ROOT), str(ROOT / "code"), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.settlement_probability_head import is_vip_signal
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.features.v32_new_features import KEY
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _F2_SIDECAR_KEY

import run_c0_c1_experiment as base_exp

L2_SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
L2_CACHE_DIR = OUT_DIR / "l2_cache"
L2_REPORT_PATH = OUT_DIR / "C1_early_decay_l2_fast_report.md"

_W_DF: pd.DataFrame | None = None
_W_KO_NS: np.ndarray | None = None
_W_READY_NS: np.ndarray | None = None
_W_LABEL_OK: np.ndarray | None = None
_W_INNER_THREADS: int = 2


def _set_below_normal_priority() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _worker_init(inner_threads: int) -> None:
    global _W_INNER_THREADS, _W_DF
    _set_below_normal_priority()
    _W_INNER_THREADS = int(inner_threads)
    _W_DF = None


def _ensure_early_loaded() -> None:
    global _W_DF, _W_KO_NS, _W_READY_NS, _W_LABEL_OK
    if _W_DF is not None:
        return
    df = pd.read_parquet(base_exp.EARLY_DS, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=df.index)
        ready = pd.to_datetime(ready, utc=True)
    _W_DF = df
    _W_KO_NS = ko.astype("int64").to_numpy()
    _W_READY_NS = ready.astype("int64").to_numpy()
    _W_LABEL_OK = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
    ).to_numpy()


def _worker_run_l2_season(task: tuple[str, float, str]) -> tuple[str, float, str, str, int, float]:
    """在单进程中完成单个 (tag, decay, season) 完整赛季冻窗训练与预测，原子落盘缓存防重算。"""
    tag, decay, season = task
    tw = time.perf_counter()
    L2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = L2_CACHE_DIR / f"{tag}_{season}.parquet"
    if cache_path.exists():
        n_rows = len(pd.read_parquet(cache_path, columns=["match_id"], use_threads=False))
        return tag, decay, season, str(cache_path), int(n_rows), 0.0

    _ensure_early_loaded()
    va_mask = _W_DF["season"].astype(str).eq(season).to_numpy()
    va_df = _W_DF.loc[va_mask].reset_index(drop=True)
    cutoff_ns = int(_W_KO_NS[va_mask].min())
    tr_mask = _W_LABEL_OK & (_W_KO_NS < cutoff_ns) & (_W_READY_NS <= cutoff_ns)
    tr_df = _W_DF.loc[tr_mask].reset_index(drop=True)

    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)

    base_spec = get_spec(base_exp.EARLY_SPEC_NAME)
    spec = replace(base_spec, decay=float(decay), seeds=(42,), family_weights=dict(base_exp.EQUAL_6FAM))
    fitted = fit_v2_spec_bundle(
        tr_fit, spec, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=False,
    )
    scores, _ = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
    keep_cols = [
        c for c in (
            *KEY, "pair_id", "season", "kickoff_utc", "mcat", "market", "kind", "is_star",
            "price_origin", "pool_tag", "target_team", "exec_hk", "hk_odds",
            "unit", "y_win", "y_unb", "y_push", "team_played_min", "is_half", "league",
        )
        if c in va_df.columns
    ]
    out = va_df[keep_cols].copy()
    out["score"] = np.asarray(scores, dtype=float)
    out["round_no"] = pd.to_numeric(out["team_played_min"], errors="coerce") + 1
    tmp_path = cache_path.with_suffix(".parquet.tmp")
    out.to_parquet(tmp_path, index=False)
    tmp_path.replace(cache_path)
    return tag, decay, season, str(cache_path), int(len(out)), round(time.perf_counter() - tw, 1)


def _season_summary_str(df: pd.DataFrame, stake_col: str | None) -> str:
    parts = []
    for s in base_exp.DEV_SEASONS:
        sub = df.loc[df["season"].eq(s)]
        m = base_exp._metrics_full(sub, 1, stake_col)
        parts.append(f"{s[2:]}:{m['pnl']:+.1f}u({m['roi']:+.1f}%)")
    return " / ".join(parts)


def _early_picks_and_map(
    e_df: pd.DataFrame, prob_lab: Any, watch_markets: set[str], min_hk: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ep = filter_pool(e_df, "excl_corner_hcap")
    ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(5)].copy()
    if "pair_id" not in ep.columns:
        ep["pair_id"] = ep["match_id"].astype(str) + "|" + ep["market_key"].astype(str) + "|" + pd.to_numeric(ep["line"], errors="coerce").round(3).astype(str)
    if "market" in ep.columns and watch_markets:
        ep = ep.loc[~ep["market"].isin(watch_markets)]
    epk = prob_lab._choose_simple(ep, 1.8, min_hk=min_hk)
    epk = base_exp._add_sday_week(epk)
    em = epk[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}).drop_duplicates("match_id")
    return epk, em


def _build_main_routes(
    prob_cal: pd.DataFrame, em_df: pd.DataFrame, prob_lab: Any, watch_markets: set[str], min_hk: float,
) -> dict[str, pd.DataFrame]:
    d_hk = prob_cal.loc[pd.to_numeric(prob_cal["hk_odds"], errors="coerce").ge(min_hk)].copy()
    d_nw = d_hk.loc[~d_hk["market"].isin(watch_markets)] if "market" in d_hk.columns else d_hk
    main_pre = prob_lab._choose_simple(d_nw, 1.8, min_hk=min_hk)
    e_map = dict(zip(em_df["match_id"], em_df["e_mcat"].astype(str)))
    main_pre["is_s2_core"] = [e_map.get(mid) == str(mc) for mid, mc in zip(main_pre["match_id"], main_pre["mcat"])]

    route_a = main_pre.loc[main_pre["is_s2_core"]].copy()
    route_a["stake_prod"] = np.where(route_a["is_vip"], 1.5, 1.0)

    route_b = main_pre.copy()
    route_b["stake_prod"] = np.where(route_b["is_s2_core"] & route_b["is_vip"], 1.5, 1.0)
    return {"route_a": route_a, "route_b": route_b}


def _attach_f2_f5(frame: pd.DataFrame, sidecar: Path) -> pd.DataFrame:
    sc = pd.read_parquet(
        sidecar,
        columns=[*_F2_SIDECAR_KEY, "foul_supply_demand_edge", "shot_corner_conv_edge"],
        use_threads=False,
    )
    if sc.duplicated(list(_F2_SIDECAR_KEY)).any():
        raise ValueError("sidecar 在模型合同键上重复")
    sc["match_id"] = pd.to_numeric(sc["match_id"], errors="raise").astype(np.int64)
    out = frame.merge(sc, on=list(_F2_SIDECAR_KEY), how="left", validate="one_to_one")
    out["f5_all"] = pd.to_numeric(out["shot_corner_conv_edge"], errors="coerce").fillna(0.0)
    out["f5_corner_only"] = np.where(out["mcat"].astype(str).eq("corner"), out["f5_all"], 0.0)
    return out


def _fit_prob_variant(live_pool: pd.DataFrame, prob_lab: Any, extra_cols: tuple[str, ...]) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    pdf = prob_lab.run_monthly_prob_head(live_pool, extra_cols=extra_cols)
    pdf["is_vip"] = [is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(pdf["p_unb"], pdf["ev"], pdf["cold_start"])]
    pdf = base_exp._add_sday_week(pdf)
    cal_all = prob_lab._calibration_metrics(pdf)
    cal_cat = {mc: prob_lab._calibration_metrics(pdf.loc[pdf["mcat"].astype(str).eq(mc)]) for mc in ("card", "corner", "goal")}
    return pdf, cal_all, cal_cat


def main() -> int:
    _set_below_normal_priority()
    parser = argparse.ArgumentParser(description="C1 早盘 decay=0.991 vs 1.0 L2 极速对照")
    parser.add_argument("--workers", type=int, default=8, help="并行进程数（默认 8，一次性并行 4季×2decay）")
    parser.add_argument("--inner-threads", type=int, default=2, help="单进程树后端线程数（默认 2）")
    args = parser.parse_args()

    t0 = time.perf_counter()
    # 先投大赛季，减少长尾等待
    tasks = [
        (tag, dec, s)
        for s in reversed(L2_SEASONS)
        for tag, dec in (("C1_early_d10_L2", 1.0), ("C1_early_d991_L2", 0.991))
    ]
    print(
        f"[阶段 1/2] 启动 L2 4季冻窗极速对照 (8 任务并发, workers={args.workers}, inner_threads={args.inner_threads}, BelowNormal)...",
        flush=True,
    )
    by_tag_paths: dict[str, list[str]] = {"C1_early_d10_L2": [], "C1_early_d991_L2": []}
    done = 0
    with ProcessPoolExecutor(
        max_workers=min(int(args.workers), len(tasks)),
        initializer=_worker_init,
        initargs=(int(args.inner_threads),),
    ) as pool:
        futs = [pool.submit(_worker_run_l2_season, tk) for tk in tasks]
        for fut in as_completed(futs):
            tag, dec, season, cpath, n_rows, dt = fut.result()
            by_tag_paths[tag].append(cpath)
            done += 1
            wall = time.perf_counter() - t0
            print(f"[{done}/{len(tasks)}] {tag} {season} (decay={dec}) 完成 | 行={n_rows} | 单任务 {dt:.1f}s | 累计 {wall:.1f}s", flush=True)

    print(f"[阶段 2/2] 配对现役 C1_2seed 临场并输出对比报告... ({time.perf_counter()-t0:.1f}s)", flush=True)
    prob_lab = base_exp._load_prob_lab()
    active = json.loads(base_exp.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    exp_store = RawOOFStore(base_exp.EXP_RAW_DIR)
    l0_store = RawOOFStore(base_exp.L0_RAW)
    wids = l0_store.list_windows("V32_clean_base_live")

    ds_meta = pd.read_parquet(
        base_exp.LIVE_DS,
        columns=[*KEY, "team_played_min", "league", "is_half", "label_available_at"],
        use_threads=False,
    )
    ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
    ds_meta = ds_meta.drop_duplicates(list(KEY))

    raw_live_2s = base_exp._replay_2seed_merged(
        exp_store, "C1_live_s42", "C1_live_s2024", ds_meta, fallback_full_mname="C1_live", window_ids=wids,
    )
    pool_live_2s = _attach_f2_f5(
        filter_pool(raw_live_2s, "excl_corner_hcap").loc[lambda d: pd.to_numeric(d["round_no"], errors="coerce").ge(5)].copy(),
        _DEFAULT_LIVE_F2_SIDECAR,
    )
    prob_live_2s, _, _ = _fit_prob_variant(pool_live_2s, prob_lab, ("foul_supply_demand_edge",))
    dev_weeks = sorted(prob_live_2s.loc[prob_live_2s["season"].isin(base_exp.DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)

    df_d10 = pd.concat([pd.read_parquet(p, use_threads=False) for p in sorted(by_tag_paths["C1_early_d10_L2"])], ignore_index=True)
    df_d991 = pd.concat([pd.read_parquet(p, use_threads=False) for p in sorted(by_tag_paths["C1_early_d991_L2"])], ignore_index=True)
    epk_d10, em_d10 = _early_picks_and_map(df_d10, prob_lab, watch_markets, min_hk)
    epk_d991, em_d991 = _early_picks_and_map(df_d991, prob_lab, watch_markets, min_hk)

    pair_d10 = _build_main_routes(prob_live_2s, em_d10, prob_lab, watch_markets, min_hk)
    pair_d991 = _build_main_routes(prob_live_2s, em_d991, prob_lab, watch_markets, min_hk)

    md: list[str] = [
        "# C1 早盘 decay=1.0 vs decay=0.991 极速 L2（4 季冻窗）对照报告",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- 同口径说明：两组均在相同 4 季冻窗（`2023-24/2024-25/2025-26/2026-27`）、`seed=42`、非进球 `luck=0` + `CanonicalPrefixCenterer` 下唯一改动 `decay`，并统一配对现役 `C1_2seed` 临场。",
        "",
        "## 一、纯早盘 `>=1.80` 独立表现",
        "",
        "| 早盘版本 | Dev 注数 | Dev 不败 | Dev 1u PnL(ROI) | Dev DD | Dev 逐季 PnL(ROI) | Dev 买大% | 26-27 注数 | 26-27 不败 | 26-27 PnL(ROI) | 26-27 买大% |",
        "| :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: |",
    ]
    for lbl, epk in (("C1_early (decay=1.0, L2)", epk_d10), ("C1_early (decay=0.991, L2)", epk_d991)):
        edev = epk.loc[epk["season"].isin(base_exp.DEV_SEASONS)]
        eref = epk.loc[epk["season"].eq(base_exp.REF_SEASON)]
        md_d = base_exp._metrics_full(edev, n_dev_w, None)
        md_r = base_exp._metrics_full(eref, 14, None)
        od = float(edev["side_tag"].astype(str).eq("over").mean() * 100.0) if not edev.empty else 0.0
        or_ = float(eref["side_tag"].astype(str).eq("over").mean() * 100.0) if not eref.empty else 0.0
        md.append(
            f"| {lbl} | {md_d['bets']} | {md_d['unb']:.2f}% | {md_d['pnl']:+.2f}u({md_d['roi']:+.2f}%) | {md_d['pnl_dd']:.2f}u "
            f"| {_season_summary_str(edev, None)} | {od:.1f}% | {md_r['bets']} | {md_r['unb']:.2f}% | {md_r['pnl']:+.2f}u({md_r['roi']:+.2f}%) | {or_:.1f}% |"
        )

    md.extend([
        "",
        "## 二、配对现役 `C1_2seed` 临场：早临一致率与路线 A / 路线 B 分层纯主推",
        "",
        "| 早盘方案 | Dev 一致率 | 26-27 一致率 | 路线 | Dev 注数 | Dev 不败 | Dev 实盘 PnL(ROI) | Dev 实盘 DD | 连黑 | Dev 逐季实盘 | 26-27 实盘(单/PnL/ROI) |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- |",
    ])
    for plbl, pdict in (("早盘 decay=1.0 (L2)", pair_d10), ("早盘 decay=0.991 (L2)", pair_d991)):
        rb = pdict["route_b"]
        rb_d = rb.loc[rb["season"].isin(base_exp.DEV_SEASONS)]
        rb_r = rb.loc[rb["season"].eq(base_exp.REF_SEASON)]
        agr_d = f"{int(rb_d['is_s2_core'].sum())}/{len(rb_d)} ({rb_d['is_s2_core'].mean()*100:.1f}%)"
        agr_r = f"{int(rb_r['is_s2_core'].sum())}/{len(rb_r)} ({rb_r['is_s2_core'].mean()*100:.1f}%)"
        for rlbl, rkey in (("路线A(严S2)", "route_a"), ("路线B分层(现役)", "route_b")):
            rdf = pdict[rkey]
            rd = rdf.loc[rdf["season"].isin(base_exp.DEV_SEASONS)]
            rr = rdf.loc[rdf["season"].eq(base_exp.REF_SEASON)]
            m_d = base_exp._metrics_full(rd, n_dev_w, "stake_prod")
            m_r = base_exp._metrics_full(rr, 14, "stake_prod")
            md.append(
                f"| {plbl} | {agr_d} | {agr_r} | {rlbl} | {m_d['bets']} | {m_d['unb']:.2f}% "
                f"| {m_d['pnl']:+.2f}u({m_d['roi']:+.2f}%) | {m_d['pnl_dd']:.2f}u | {m_d['b_streak']} "
                f"| {_season_summary_str(rd, 'stake_prod')} | {m_r['bets']}单/{m_r['pnl']:+.2f}u({m_r['roi']:+.1f}%) |"
            )

    md.extend([
        "",
        f"- **113 周配对 Bootstrap（路线 B 分层，`d=0.991` vs `d=1.0`）**：{base_exp._paired_week_boot(pair_d10['route_b'], pair_d991['route_b'], dev_weeks, 'stake_prod')}",
        f"- **113 周配对 Bootstrap（路线 A 严 S2，`d=0.991` vs `d=1.0`）**：{base_exp._paired_week_boot(pair_d10['route_a'], pair_d991['route_a'], dev_weeks, 'stake_prod')}",
    ])
    L2_REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
