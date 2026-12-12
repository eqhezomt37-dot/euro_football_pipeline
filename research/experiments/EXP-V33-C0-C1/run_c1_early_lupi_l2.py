"""外盘 ww 早盘 LUPI 师生蒸馏极速 L2 对照（严格遵守 8.3 节四条防泄漏红线）。

四条红线硬约束：
1. Student 特征严格仅来自 19:00 早盘表 EARLY_DS，推理期零临场特征；
2. Teacher 与 Student 严格按 (match_id, market_key, side_tag, line) 精确匹配同一 19:00 合同，变盘合同不蒸馏（退回纯硬标签）；
3. Teacher 软目标 E_teacher[unit] 严格来自既有 36 窗因果月滚 OOF（C1_live 2seed + 逐月因果 H0+F2），且训练只取 ready_at <= cutoff；
4. 仅在训练集包含因果 Teacher OOF 的 3 个赛季（2024-25、2025-26、2026-27）上做 alpha=0.0 vs 0.20 vs 0.40 同口径对照（2022-23 无 Teacher OOF 保持纯硬标签）。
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
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.features.v32_new_features import KEY
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _F2_SIDECAR_KEY

import run_c0_c1_experiment as base_exp
import run_c1_early_decay_ab as decay_ab

LUPI_SEASONS = ("2024-25", "2025-26", "2026-27")
LUPI_DEV_SEASONS = ("2024-25", "2025-26")
L2_CACHE_DIR = OUT_DIR / "l2_cache"
TEACHER_CACHE = L2_CACHE_DIR / "teacher_c1_live_oof_eunit.parquet"
LUPI_REPORT_PATH = OUT_DIR / "C1_early_lupi_l2_fast_report.md"

_W_DF: pd.DataFrame | None = None
_W_KO_NS: np.ndarray | None = None
_W_READY_NS: np.ndarray | None = None
_W_LABEL_OK: np.ndarray | None = None
_W_TEACHER_U: np.ndarray | None = None
_W_INNER_THREADS: int = 2
_W_BASE_DECAY: float = 1.0


def _set_below_normal_priority() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _build_teacher_oof_table() -> tuple[Path, pd.DataFrame]:
    """从现成 36 窗 C1_live 2seed OOF + 逐月因果 H0+F2 构造严格因果 Teacher 软目标 E_teacher[unit]。"""
    L2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exp_store = RawOOFStore(base_exp.EXP_RAW_DIR)
    l0_store = RawOOFStore(base_exp.L0_RAW)
    wids = l0_store.list_windows("V32_clean_base_live")
    prob_lab = base_exp._load_prob_lab()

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
    pool_live_2s = decay_ab._attach_f2_f5(
        filter_pool(raw_live_2s, "excl_corner_hcap").loc[lambda d: pd.to_numeric(d["round_no"], errors="coerce").ge(5)].copy(),
        _DEFAULT_LIVE_F2_SIDECAR,
    )
    prob_live_2s, _, _ = decay_ab._fit_prob_variant(pool_live_2s, prob_lab, ("foul_supply_demand_edge",))

    # 从合法五态概率分布直接积分出精确期望 E_teacher[unit] ∈ [-1, 1]（仅对非冷启动因果 OOF 行生效）
    e_units = np.full(len(prob_live_2s), np.nan, dtype=float)
    for i, (cs, st_map) in enumerate(zip(prob_live_2s["cold_start"].astype(bool), prob_live_2s["states"])):
        if (not cs) and isinstance(st_map, dict) and st_map:
            e_units[i] = sum(float(k) * float(v) for k, v in st_map.items())

    tdf = prob_live_2s[[*_F2_SIDECAR_KEY, "ready_at"]].copy()
    tdf["match_id"] = pd.to_numeric(tdf["match_id"], errors="raise").astype(np.int64)
    tdf["line"] = pd.to_numeric(tdf["line"], errors="raise").round(4)
    tdf["teacher_e_unit"] = np.clip(e_units, -0.95, 0.95)
    tdf = tdf.loc[tdf["teacher_e_unit"].notna()].drop_duplicates(list(_F2_SIDECAR_KEY)).reset_index(drop=True)
    tmp = TEACHER_CACHE.with_suffix(".parquet.tmp")
    tdf.to_parquet(tmp, index=False)
    tmp.replace(TEACHER_CACHE)
    return TEACHER_CACHE, prob_live_2s


def _worker_init_lupi(inner_threads: int, base_decay: float) -> None:
    global _W_INNER_THREADS, _W_BASE_DECAY, _W_DF
    _set_below_normal_priority()
    _W_INNER_THREADS = int(inner_threads)
    _W_BASE_DECAY = float(base_decay)
    _W_DF = None


def _ensure_lupi_loaded() -> None:
    global _W_DF, _W_KO_NS, _W_READY_NS, _W_LABEL_OK, _W_TEACHER_U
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

    # 严格按同 19:00 合同键左连接因果 Teacher 软目标（变盘或 22/23 行保持 NaN -> 退回纯硬标签）
    tdf = pd.read_parquet(TEACHER_CACHE, columns=[*_F2_SIDECAR_KEY, "teacher_e_unit"], use_threads=False)
    df_key = df[[*_F2_SIDECAR_KEY]].copy()
    df_key["line"] = pd.to_numeric(df_key["line"], errors="coerce").round(4)
    merged = df_key.merge(tdf, on=list(_F2_SIDECAR_KEY), how="left", validate="many_to_one")

    _W_DF = df
    _W_KO_NS = ko.astype("int64").to_numpy()
    _W_READY_NS = ready.astype("int64").to_numpy()
    _W_LABEL_OK = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
    ).to_numpy()
    _W_TEACHER_U = merged["teacher_e_unit"].to_numpy(dtype=float)


def _worker_run_lupi_season(task: tuple[str, float, str]) -> tuple[str, float, str, str, int, float, float]:
    """训练单个 (tag, alpha, season) LUPI Student 冻窗并原子落盘缓存。"""
    tag, alpha, season = task
    tw = time.perf_counter()
    L2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = L2_CACHE_DIR / f"{tag}_{season}.parquet"
    if cache_path.exists():
        n_rows = len(pd.read_parquet(cache_path, columns=["match_id"], use_threads=False))
        return tag, alpha, season, str(cache_path), int(n_rows), 0.0, 0.0

    _ensure_lupi_loaded()
    va_mask = _W_DF["season"].astype(str).eq(season).to_numpy()
    va_df = _W_DF.loc[va_mask].reset_index(drop=True)
    cutoff_ns = int(_W_KO_NS[va_mask].min())
    tr_mask = _W_LABEL_OK & (_W_KO_NS < cutoff_ns) & (_W_READY_NS <= cutoff_ns)
    tr_df = _W_DF.loc[tr_mask].copy().reset_index(drop=True)
    tu = _W_TEACHER_U[tr_mask]

    # 仅在严格匹配到同 19:00 合同且有因果 Teacher OOF 的历史训练行上混合软目标，保持配对反对称
    matched = np.isfinite(tu)
    match_rate = float(matched.mean() * 100.0) if len(matched) else 0.0
    if alpha > 0.0 and matched.any():
        hard_u = pd.to_numeric(tr_df["unit"], errors="raise").to_numpy(dtype=float)
        blend_u = np.where(matched, (1.0 - alpha) * hard_u + alpha * tu, hard_u)
        tr_df["unit"] = np.clip(blend_u, -1.0, 1.0)

    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)

    base_spec = get_spec(base_exp.EARLY_SPEC_NAME)
    spec = replace(base_spec, decay=float(_W_BASE_DECAY), seeds=(42,), family_weights=dict(base_exp.EQUAL_6FAM))
    fitted = fit_v2_spec_bundle(
        tr_fit, spec, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=False,
    )
    # 推理期 100% 仅用 19:00 早盘特征，不接触任何 Teacher 数据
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
    return tag, alpha, season, str(cache_path), int(len(out)), round(match_rate, 1), round(time.perf_counter() - tw, 1)


def main() -> int:
    _set_below_normal_priority()
    parser = argparse.ArgumentParser(description="外盘 ww 早盘 LUPI 师生蒸馏极速 L2 对照")
    parser.add_argument("--base-decay", type=float, default=1.0, help="早盘基准 decay（默认 1.0，可随前序实验切 0.991）")
    parser.add_argument("--workers", type=int, default=6, help="并发进程数（默认 6，一次并行 3季×2alpha）")
    parser.add_argument("--inner-threads", type=int, default=2, help="单进程树线程数（默认 2）")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[阶段 1/3] 构造因果 Teacher 软目标表 (C1_live 2seed OOF + 逐月 H0+F2)...", flush=True)
    _, prob_live_2s = _build_teacher_oof_table()
    print(f"[阶段 1/3] Teacher 软目标落盘完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    base_tag = "C1_early_d991_L2" if abs(args.base_decay - 0.991) < 1e-6 else "C1_early_d10_L2"
    a20_tag = f"{base_tag}_LUPI_a20"
    a40_tag = f"{base_tag}_LUPI_a40"
    tasks = [
        (tag, alpha, s)
        for s in reversed(LUPI_SEASONS)
        for tag, alpha in ((base_tag, 0.0), (a20_tag, 0.20), (a40_tag, 0.40))
    ]
    print(
        f"[阶段 2/3] 启动 LUPI 极速 L2 对照 (base={base_tag}, decay={args.base_decay}, "
        f"workers={args.workers}, inner_threads={args.inner_threads})...",
        flush=True,
    )
    by_tag_paths: dict[str, list[str]] = {base_tag: [], a20_tag: [], a40_tag: []}
    match_rates: dict[tuple[str, str], float] = {}
    done = 0
    with ProcessPoolExecutor(
        max_workers=min(int(args.workers), len(tasks)),
        initializer=_worker_init_lupi,
        initargs=(int(args.inner_threads), float(args.base_decay)),
    ) as pool:
        futs = [pool.submit(_worker_run_lupi_season, tk) for tk in tasks]
        for fut in as_completed(futs):
            tag, alpha, season, cpath, n_rows, mrate, dt = fut.result()
            by_tag_paths[tag].append(cpath)
            if mrate > 0:
                match_rates[(tag, season)] = mrate
            done += 1
            wall = time.perf_counter() - t0
            print(
                f"[{done}/{len(tasks)}] {tag} {season} (alpha={alpha}) 完成 | 行={n_rows} | "
                f"同合同Teacher覆盖={mrate:.1f}% | 单任务 {dt:.1f}s | 累计 {wall:.1f}s",
                flush=True,
            )

    print(f"[阶段 3/3] 汇总 LUPI 早盘独立表现与早临协同对照... ({time.perf_counter()-t0:.1f}s)", flush=True)
    prob_lab = base_exp._load_prob_lab()
    active = json.loads(base_exp.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    live_sub = prob_live_2s.loc[prob_live_2s["season"].isin(LUPI_SEASONS)].copy()
    dev_weeks = sorted(live_sub.loc[live_sub["season"].isin(LUPI_DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)

    results: dict[str, dict[str, Any]] = {}
    for lbl, tag in (("Baseline (alpha=0.0)", base_tag), ("LUPI (alpha=0.20)", a20_tag), ("LUPI (alpha=0.40)", a40_tag)):
        edf = pd.concat([pd.read_parquet(p, use_threads=False) for p in sorted(by_tag_paths[tag])], ignore_index=True)
        epk, em = decay_ab._early_picks_and_map(edf, prob_lab, watch_markets, min_hk)
        routes = decay_ab._build_main_routes(live_sub, em, prob_lab, watch_markets, min_hk)
        results[lbl] = {"epk": epk, "routes": routes}

    def _sub_season_str(df: pd.DataFrame, scol: str | None) -> str:
        out = []
        for s in LUPI_DEV_SEASONS:
            m = base_exp._metrics_full(df.loc[df["season"].eq(s)], 1, scol)
            out.append(f"{s[2:]}:{m['pnl']:+.1f}u({m['roi']:+.1f}%)")
        return " / ".join(out)

    md: list[str] = [
        f"# 外盘 ww 早盘 LUPI 师生蒸馏极速 L2 对照报告（base_decay={args.base_decay}）",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- 评估区间：`2024-25 + 2025-26`（2 季 Dev，训练集含 `2023-24+` 严格因果 `C1_live` OOF Teacher）+ `2026-27` 参考季。",
        "- 合规核验：Student 100% 仅读 `19:00` 早盘特征，Teacher 严格按 `(match_id, market_key, side_tag, line)` 同合同精确匹配且 `ready_at <= cutoff`，推理零临场输入。",
        "",
        "## 一、纯早盘 `>=1.80` 独立表现（最直接检验 LUPI 是否提升早盘自身准度）",
        "",
        "| 早盘版本 | 24/25+25/26 注数 | 不败率 | 1u PnL(ROI) | DD | 逐季 PnL(ROI) | 26-27 注数 | 26-27 不败 | 26-27 PnL(ROI) |",
        "| :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: | :--- |",
    ]
    for lbl, r in results.items():
        epk = r["epk"]
        ed = epk.loc[epk["season"].isin(LUPI_DEV_SEASONS)]
        er = epk.loc[epk["season"].eq(base_exp.REF_SEASON)]
        md_d = base_exp._metrics_full(ed, n_dev_w, None)
        md_r = base_exp._metrics_full(er, 14, None)
        md.append(
            f"| {lbl} | {md_d['bets']} | {md_d['unb']:.2f}% | {md_d['pnl']:+.2f}u({md_d['roi']:+.2f}%) | {md_d['pnl_dd']:.2f}u "
            f"| {_sub_season_str(ed, None)} | {md_r['bets']} | {md_r['unb']:.2f}% | {md_r['pnl']:+.2f}u({md_r['roi']:+.2f}%) |"
        )

    md.extend([
        "",
        "## 二、配对现役 `C1_2seed` 临场：早临一致率与路线 A / 路线 B 分层纯主推",
        "",
        "| 早盘方案 | 24/25+25/26 一致率 | 26-27 一致率 | 路线 | Dev2 注数 | 不败率 | 实盘 PnL(ROI) | 实盘 DD | 逐季实盘 | 26-27 实盘(单/PnL/ROI) |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | :--- | ---: | :--- | :--- |",
    ])
    for lbl, r in results.items():
        rb = r["routes"]["route_b"]
        rb_d = rb.loc[rb["season"].isin(LUPI_DEV_SEASONS)]
        rb_r = rb.loc[rb["season"].eq(base_exp.REF_SEASON)]
        agr_d = f"{int(rb_d['is_s2_core'].sum())}/{len(rb_d)} ({rb_d['is_s2_core'].mean()*100:.1f}%)"
        agr_r = f"{int(rb_r['is_s2_core'].sum())}/{len(rb_r)} ({rb_r['is_s2_core'].mean()*100:.1f}%)"
        for rlbl, rkey in (("路线A(严S2)", "route_a"), ("路线B分层(现役)", "route_b")):
            rdf = r["routes"][rkey]
            rd = rdf.loc[rdf["season"].isin(LUPI_DEV_SEASONS)]
            rr = rdf.loc[rdf["season"].eq(base_exp.REF_SEASON)]
            m_d = base_exp._metrics_full(rd, n_dev_w, "stake_prod")
            m_r = base_exp._metrics_full(rr, 14, "stake_prod")
            md.append(
                f"| {lbl} | {agr_d} | {agr_r} | {rlbl} | {m_d['bets']} | {m_d['unb']:.2f}% "
                f"| {m_d['pnl']:+.2f}u({m_d['roi']:+.2f}%) | {m_d['pnl_dd']:.2f}u | {_sub_season_str(rd, 'stake_prod')} "
                f"| {m_r['bets']}单/{m_r['pnl']:+.2f}u({m_r['roi']:+.1f}%) |"
            )

    b_epk = results["Baseline (alpha=0.0)"]["epk"]
    b_rb = results["Baseline (alpha=0.0)"]["routes"]["route_b"]
    md.extend([
        "",
        "## 三、配对周块 Bootstrap（2024-25 + 2025-26，vs Baseline alpha=0.0）",
        "",
    ])
    for lbl in ("LUPI (alpha=0.20)", "LUPI (alpha=0.40)"):
        md.append(f"- **纯早盘 `>=1.80` (1u) · {lbl}**：{base_exp._paired_week_boot(b_epk, results[lbl]['epk'], dev_weeks, None)}")
        md.append(f"- **路线 B 分层主推 (实盘仓位) · {lbl}**：{base_exp._paired_week_boot(b_rb, results[lbl]['routes']['route_b'], dev_weeks, 'stake_prod')}")

    LUPI_REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
