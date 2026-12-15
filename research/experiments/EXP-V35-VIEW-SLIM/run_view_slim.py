"""EXP-V35-VIEW-SLIM：零重训 6 视角留一与精选瘦身子集消融（临场主线 + 早盘复核）。

目的：评估砍掉高度重叠或高算力视角（如 Lfh 12组 / L7d 7组 / L6c 6组）后的真实提速倍数与北极星损益。
严格遵循：
1. 逐窗重算冻结参考标尺（view_family_sd / zpen_sd / zpen_grp_sd）与真实 zpen（临场 0.15 / 早盘 0.30）；
2. A0_all6 与 RawOOFStore 原生重放做 <=1e-12 硬校验；
3. 同时输出裸模型（Dev IC / 26-27 IC / 等量锁死 Top-K）、现役 P0 自然出单、以及对 Top 瘦身方案做等预算嵌套前向适配；
4. 按 v2_engine 真实去重分组逻辑（unique_tasks 行数加权）估算各方案理论训练提速倍数。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import V34_EARLY_CLEAN, V34_LIVE_CLEAN  # noqa: E402
from model.core.antisym import add_view_group_columns  # noqa: E402
from model.core.postprocess import apply_zpen  # noqa: E402
from model.core.raw_oof_store import RawOOFStore, combine_spec_component_scores  # noqa: E402
from model.core.selector import (  # noqa: E402
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    filter_eligible_candidates,
    select_official_variants,
)
from model.core.v2_engine import VIEW_GROUPS  # noqa: E402
from model.policy.auto_adapt import (  # noqa: E402
    PolicyCandidate,
    default_live_verify_grid,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import eval_benchmark as eb  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")

# 12 个视角组合：基准 + 6 留一 + 5 精选瘦身组合
VIEW_CANDIDATES: list[tuple[str, tuple[str, ...]]] = [
    ("A0_all6", ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")),
    # 6 个逐一留一（LOO）
    ("drop_Lfh", ("L6d", "L6c", "L3c", "L7d", "L1c")),
    ("drop_L7d", ("L6d", "L6c", "L3c", "Lfh", "L1c")),
    ("drop_L6d", ("L6c", "L3c", "L7d", "Lfh", "L1c")),
    ("drop_L6c", ("L6d", "L3c", "L7d", "Lfh", "L1c")),
    ("drop_L3c", ("L6d", "L6c", "L7d", "Lfh", "L1c")),
    ("drop_L1c", ("L6d", "L6c", "L3c", "L7d", "Lfh")),
    # 5 个精选瘦身组合（3~4 视角）
    ("slim4_no_Lfh_L7d", ("L6d", "L6c", "L3c", "L1c")),
    ("slim4_no_L6d_L6c", ("L3c", "L7d", "Lfh", "L1c")),
    ("slim4_no_L6c_L7d", ("L6d", "L3c", "Lfh", "L1c")),
    ("slim3_L6d_L3c_L1c", ("L6d", "L3c", "L1c")),
    ("slim3_L7d_L3c_L1c", ("L7d", "L3c", "L1c")),
]


def _load_active_watchlist() -> frozenset[str]:
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    return frozenset(active.get("watchlist_only_markets") or [])


def _load_meta_dataset(ds_path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    cols = [
        "match_id", "pair_id", "season", "league", "kickoff_utc",
        "team_played_min", "pool_tag", "mcat", "kind", "market",
        "market_key", "side_tag", "is_half", "is_star", "price_origin",
        "line", "eff_line", "hk_odds", "y_win", "y_unb", "y_push", "unit",
    ]
    avail = set(pq.ParquetFile(ds_path).schema_arrow.names)
    df = pd.read_parquet(ds_path, columns=[c for c in cols if c in avail], use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df["round_no"] = pd.to_numeric(df["team_played_min"], errors="coerce").fillna(0) + 1
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    bjt = ko.dt.tz_convert("Asia/Shanghai")
    df["sales_day"] = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    return df


def _estimate_compute_cost(sample_df: pd.DataFrame, views: Sequence[str]) -> dict[str, Any]:
    """按 v2_engine.py unique_tasks 去重规则，统计唯一分组数与样本行数总量（精准衡量树/线性训练成本）。"""
    df = add_view_group_columns(sample_df)
    seen_tasks: dict[tuple, int] = {}
    for vtag in views:
        grp_col, use_dom = VIEW_GROUPS[vtag]
        for gname, gdf in df.groupby(grp_col, sort=False):
            mc = str(gdf["mcat"].iloc[0])
            # 同一原始行集合 + 同特征口径（专属 dom vs 通用 feature_cols）在 v2_engine 中只拟合一次
            row_sig = (len(gdf), int(gdf.index[0]), int(gdf.index[-1]))
            col_sig = ("dom", mc) if use_dom else ("common",)
            key = (row_sig, col_sig)
            if key not in seen_tasks:
                seen_tasks[key] = len(gdf)
    # 估算综合成本：固定每组开销（建树框架/线程同步）+ 线性行数开销
    n_groups = len(seen_tasks)
    total_rows = int(sum(seen_tasks.values()))
    # 经验加权：每组固定开销折合 ~1500 行 + 实际行数
    weighted_cost = float(total_rows + n_groups * 1500)
    return {
        "unique_groups": n_groups,
        "total_task_rows": total_rows,
        "weighted_cost": weighted_cost,
    }


def _compute_zpen_scales_from_cal(cal_df: pd.DataFrame, cal_raw: np.ndarray) -> dict[tuple, float]:
    zpen_sd = max(float(np.std(cal_raw)), 1e-6)
    keys = list(zip(cal_df["mcat"], cal_df["kind"], cal_df["is_half"].astype(int)))
    grp_sd_map: dict[tuple, float] = {}
    for key in set(keys):
        mask = np.asarray([k == key for k in keys], dtype=bool)
        grp_vals = cal_raw[mask]
        sd = float(np.std(grp_vals)) if len(grp_vals) >= 2 else 0.0
        grp_sd_map[key] = max(sd, 1e-6) if sd > 1e-6 else zpen_sd
    return grp_sd_map


def replay_view_subsets(
    *,
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    track_label: str,
    family_weights: Mapping[str, float],
    zpen_gamma: float,
) -> tuple[pd.DataFrame, float, dict[str, dict[str, Any]]]:
    """逐窗一次性读取 36 窗 OOF，重算 12 组视角子集的冻结标尺与真实 zpen。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    fw = {k: float(v) for k, v in family_weights.items() if float(v) > 0.0}
    fw_sum = sum(fw.values())

    frames: list[pd.DataFrame] = []
    max_aa_err = 0.0
    t0 = time.perf_counter()
    print(f"[{track_label}] 开始逐窗重算 {len(VIEW_CANDIDATES)} 个视角组合（36 窗，zpen={zpen_gamma}）...", flush=True)

    for idx_w, window_id in enumerate(windows, start=1):
        stored = store.load_window_raw(arm_name, window_id)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        valid = valid.reset_index(drop=True)
        cal = cal.reset_index(drop=True)
        components = metadata["components"]

        comp_va_views: list[dict[str, np.ndarray]] = []
        comp_cal_views: list[dict[str, np.ndarray]] = []
        comp_weights: list[float] = []
        for comp_idx, comp in enumerate(components):
            comp_weights.append(float(comp["weight"]))
            va_v: dict[str, np.ndarray] = {}
            cal_v: dict[str, np.ndarray] = {}
            for view in ALL_VIEWS:
                va_acc = np.zeros(len(valid), dtype=np.float64)
                cal_acc = np.zeros(len(cal), dtype=np.float64)
                for fam, w_fam in fw.items():
                    col = f"comp__{comp_idx}__{view}__{fam}"
                    raw_cal = cal[col].to_numpy(dtype=np.float64)
                    raw_va = valid[col].to_numpy(dtype=np.float64)
                    sd = max(float(np.std(raw_cal)), 1e-6)
                    cal_acc += w_fam * np.clip(raw_cal / sd, -3.0, 3.0)
                    va_acc += w_fam * np.clip(raw_va / sd, -3.0, 3.0)
                va_v[view] = va_acc / fw_sum
                cal_v[view] = cal_acc / fw_sum
            comp_va_views.append(va_v)
            comp_cal_views.append(cal_v)

        id_cols = [c for c in ("match_id", "mcat", "kind", "is_half", "side_tag", "target_team", "market_key", "market") if c in valid]
        base_meta = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        base_meta["match_id"] = pd.to_numeric(base_meta["match_id"], errors="raise").astype(np.int64)

        for tag, views in VIEW_CANDIDATES:
            pol_parts: list[tuple[float, np.ndarray]] = []
            for comp_idx, cw in enumerate(comp_weights):
                cal_raw = np.mean([comp_cal_views[comp_idx][v] for v in views], axis=0)
                va_raw = np.mean([comp_va_views[comp_idx][v] for v in views], axis=0)
                if zpen_gamma > 0.0:
                    grp_sd = _compute_zpen_scales_from_cal(cal, cal_raw)
                    zpen_sd_fallback = max(float(np.std(cal_raw)), 1e-6)
                    va_z = valid[id_cols].copy()
                    va_z["score_raw"] = va_raw
                    grp_map = {
                        key: grp_sd.get(key, zpen_sd_fallback)
                        for key in set(zip(va_z["mcat"], va_z["kind"], va_z["is_half"].astype(int)))
                    }
                    pol = apply_zpen(va_z, "score_raw", gamma=float(zpen_gamma), grp_sd_map=grp_map, return_bundle=False)
                else:
                    pol = va_raw
                pol_parts.append((cw, pol))
            base_meta[f"sc_{tag}"] = combine_spec_component_scores(pol_parts)

        # A0 硬校验
        ref_direct = store._replay_frame(
            valid, cal, metadata, family_weights=fw, views=ALL_VIEWS,
            families=None, zpen_gamma=float(zpen_gamma), mkt_zcal=False, component_weights=None,
        )
        err = float(np.max(np.abs(base_meta["sc_A0_all6"].to_numpy(dtype=float) - ref_direct))) if len(valid) else 0.0
        max_aa_err = max(max_aa_err, err)
        if err > 1e-12:
            raise AssertionError(f"{track_label} {window_id} A0 校验失败: {err:.3e}")

        frames.append(base_meta)
        if idx_w % 12 == 0 or idx_w == len(windows):
            elapsed = time.perf_counter() - t0
            print(f"  [{idx_w}/{len(windows)}] {track_label} 完成 ({elapsed:.1f}s), A/A max_err={max_aa_err:.2e}", flush=True)

    oof = pd.concat(frames, ignore_index=True)
    meta = _load_meta_dataset(ds_path)
    join_keys = ["match_id", "market_key", "side_tag", "line"]
    meta_dedup = meta.drop_duplicates(subset=join_keys, keep="first")
    extra_cols = [c for c in meta_dedup.columns if c not in oof.columns or c in join_keys]
    merged = oof.merge(meta_dedup[extra_cols], on=join_keys, how="left", validate="many_to_one")

    # 按真实底表抽一个典型训练窗口计算各组合的精确训练成本与理论提速倍数
    sample_tr = meta.loc[meta["season"].astype(str).isin(DEV_SEASONS[:2]), ["mcat", "kind", "is_half"]].reset_index(drop=True)
    raw_costs = {tag: _estimate_compute_cost(sample_tr, views) for tag, views in VIEW_CANDIDATES}
    base_cost = raw_costs["A0_all6"]["weighted_cost"]
    for tag, info in raw_costs.items():
        info["est_speedup"] = round(base_cost / max(info["weighted_cost"], 1.0), 2)
        info["cost_pct"] = round(info["weighted_cost"] / base_cost * 100.0, 1)

    return merged, max_aa_err, raw_costs


def evaluate_track(
    *,
    merged: pd.DataFrame,
    track_label: str,
    aa_err: float,
    costs: Mapping[str, dict[str, Any]],
    watchlist: frozenset[str],
    p0: PolicyCandidate,
    verify_grid: Sequence[PolicyCandidate],
    locked_k_per_season: int,
) -> dict[str, Any]:
    elig = filter_eligible_candidates(merged, pool="all_20", min_season_round=5, min_hk=0.76)
    dev_elig = elig.loc[elig["season"].astype(str).isin(DEV_SEASONS)]
    ref_elig = elig.loc[elig["season"].astype(str).eq(REFERENCE_SEASON)]

    bare_policy = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=p0.regular_threshold)
    bare_vars = [(tag, f"sc_{tag}", frozenset()) for tag, _ in VIEW_CANDIDATES]
    topk_map = select_official_variants(
        elig, bare_vars, policy=bare_policy, prepared=True,
        topk_by_season={s: int(locked_k_per_season) for s in DEV_SEASONS},
    )

    p0_overrides = (
        {"全场客队角球*": float(p0.away_corner_floor), "半场客队角球*": float(p0.away_corner_floor)}
        if p0.away_corner_floor is not None else None
    )
    p0_policy = SelectorPolicy(
        pool="all_20", min_season_round=5, min_hk=0.76,
        regular_threshold=float(p0.regular_threshold),
        watchlist=watchlist if p0.use_watchlist else frozenset(),
        market_regular_thresholds=p0_overrides,
        match_cap=int(p0.match_cap),
    )
    p0_vars = [(tag, f"sc_{tag}", watchlist if p0.use_watchlist else frozenset()) for tag, _ in VIEW_CANDIDATES]
    p0_map = select_official_variants(elig, p0_vars, policy=p0_policy, prepared=True)

    rows: list[dict[str, Any]] = []
    for tag, views in VIEW_CANDIDATES:
        sc = f"sc_{tag}"
        dev_ic = float(spearmanr(dev_elig[sc], dev_elig["unit"], nan_policy="omit").statistic)
        ref_ic = float(spearmanr(ref_elig[sc], ref_elig["unit"], nan_policy="omit").statistic) if len(ref_elig) > 20 else float("nan")
        tk = summarize_picks_dual_ledger(topk_map[tag])
        pk_all = p0_map[tag]
        p0_dev = summarize_picks_dual_ledger(pk_all.loc[pk_all["season"].astype(str).isin(DEV_SEASONS)])
        p0_ref = summarize_picks_dual_ledger(pk_all.loc[pk_all["season"].astype(str).eq(REFERENCE_SEASON)])

        rows.append({
            "tag": tag,
            "views": ",".join(views),
            "n_views": len(views),
            "unique_groups": costs[tag]["unique_groups"],
            "est_speedup": costs[tag]["est_speedup"],
            "dev_ic": round(dev_ic, 5),
            "ref_2627_ic": round(ref_ic, 5) if np.isfinite(ref_ic) else None,
            "topk_unb": tk["unbeaten_rate"],
            "topk_pu": tk["pure_unit"],
            "p0_bets": p0_dev["bets"],
            "p0_unb": p0_dev["unbeaten_rate"],
            "p0_np_win": p0_dev["no_push_win_rate"],
            "p0_dd": p0_dev["pure_unit_max_dd"],
            "p0_streak": p0_dev["max_loss_streak"],
            "p0_pu": p0_dev["pure_unit"],
            "p0_roi": p0_dev["hk_roi"],
            "ref_bets": p0_ref["bets"],
            "ref_unb": p0_ref["unbeaten_rate"],
            "ref_pu": p0_ref["pure_unit"],
        })

    # 对所有提速 >= 1.25x 的精简组合与表现最好的 LOO 跑等预算嵌套前向适配，排除门槛未对齐误差
    adapt_tags = [
        "drop_Lfh", "drop_L7d", "drop_L6c", "drop_L6d",
        "slim4_no_Lfh_L7d", "slim4_no_L6d_L6c", "slim4_no_L6c_L7d",
        "slim3_L6d_L3c_L1c", "slim3_L7d_L3c_L1c",
    ]
    nested: dict[str, Any] = {}
    for tag in adapt_tags:
        nested[tag] = run_nested_policy_adapt(
            elig, score_a_col="sc_A0_all6", score_b_col=f"sc_{tag}",
            grid=verify_grid, p0=p0, watchlist_markets=watchlist,
            dev_seasons=DEV_SEASONS, warmup_seasons=1,
        )

    return {
        "track": track_label,
        "aa_max_abs_error": aa_err,
        "rows": rows,
        "nested_adapt": nested,
    }


def _write_report(payload: dict[str, Any]) -> Path:
    lines = [
        "# EXP-V35-VIEW-SLIM：零重训 6 视角瘦身与训练提速消融报告",
        "",
        f"- 日期：2026-12-15｜性质：零重训 36 窗逐窗重算冻结标尺与真实 `zpen`（临场 0.15 / 早盘 0.30）",
        f"- A/A 硬校验误差：临场 `live_j1` = `{payload['live']['aa_max_abs_error']:.2e}`；早盘 `early_1900` = `{payload['early']['aa_max_abs_error']:.2e}`",
        "",
    ]
    for key, title in (("live", "一、临场主线（live_j1, F0_eq6, zpen=0.15）"), ("early", "二、早盘复核（early_1900, F1_tree75, zpen=0.30）")):
        tr = payload[key]
        lines.extend([
            f"## {title}",
            "",
            "### 1. 全 12 方案对比（速度 × 裸分 × 现役 P0 自然出单）",
            "",
            "| 方案 | 视角 | 唯一组数 | 理论提速 | Dev IC | 26/27 IC | 锁K不败/纯u | P0注数 | P0不败率 | 日回撤 | 连黑 | P0纯u | 港水ROI | 26/27不败/纯u |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for r in tr["rows"]:
            lines.append(
                f"| `{r['tag']}` | `{r['views']}` | {r['unique_groups']} | {r['est_speedup']:.2f}x | "
                f"{r['dev_ic']:.5f} | {r['ref_2627_ic']:.5f} | {r['topk_unb']:.2f}%/{r['topk_pu']:+.1f} | "
                f"{r['p0_bets']} | {r['p0_unb']:.2f}% | {r['p0_dd']:.1f} | {r['p0_streak']} | "
                f"{r['p0_pu']:+.1f} | {r['p0_roi']:+.2f}% | {r['ref_unb']:.2f}%/{r['ref_pu']:+.1f} |"
            )
        lines.extend([
            "",
            "### 2. 等预算嵌套前向专武适配（外层 24/25–25/26，严禁碰 26/27）",
            "",
            "| 瘦身方案 | 理论提速 | A* 不败/纯u/回撤 | B* 不败/纯u/回撤 | Δ不败 | Δ纯u | Δ回撤 | 港水ROI |",
            "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
        ])
        speed_map = {r["tag"]: r["est_speedup"] for r in tr["rows"]}
        for tag, ad in tr["nested_adapt"].items():
            a_s, b_s = ad["A_star"], ad["B_star"]
            lines.append(
                f"| `{tag}` | {speed_map[tag]:.2f}x | "
                f"{a_s['unbeaten_rate']:.2f}%/{a_s['pure_unit']:+.1f}/{a_s['pure_unit_max_dd']:.1f} | "
                f"{b_s['unbeaten_rate']:.2f}%/{b_s['pure_unit']:+.1f}/{b_s['pure_unit_max_dd']:.1f} | "
                f"{b_s['unbeaten_rate'] - a_s['unbeaten_rate']:+.2f}pp | "
                f"{b_s['pure_unit'] - a_s['pure_unit']:+.1f} | "
                f"{b_s['pure_unit_max_dd'] - a_s['pure_unit_max_dd']:+.1f} | {b_s['hk_roi']:+.2f}% |"
            )
        lines.append("")
    out = OUT_DIR / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    watchlist = _load_active_watchlist()

    live_df, live_err, live_costs = replay_view_subsets(
        oof_dir=eb.J1_OOF_DIR, arm_name=eb.J1_NAME, ds_path=eb.J1_DS,
        track_label="live_j1", family_weights=V34_LIVE_CLEAN.family_weights,
        zpen_gamma=float(V34_LIVE_CLEAN.zpen_gamma),
    )
    live_p0 = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55, match_cap=1, use_watchlist=True, delta_axes=0)
    live_res = evaluate_track(
        merged=live_df, track_label="live_j1", aa_err=live_err, costs=live_costs,
        watchlist=watchlist, p0=live_p0, verify_grid=default_live_verify_grid(p0_regular=1.82, p0_away_floor=1.55),
        locked_k_per_season=320,
    )

    early_df, early_err, early_costs = replay_view_subsets(
        oof_dir=eb.EARLY_OOF_DIR, arm_name=eb.EARLY_NAME, ds_path=eb.EARLY_DS,
        track_label="early_1900", family_weights=V34_EARLY_CLEAN.family_weights,
        zpen_gamma=float(V34_EARLY_CLEAN.zpen_gamma),
    )
    early_p0 = PolicyCandidate("early_r1.85_wl1", 1.85, None, match_cap=1, use_watchlist=True, delta_axes=0)
    early_grid = [
        PolicyCandidate(f"early_r{reg:.2f}_wl1", reg, None, 1, True, int(abs(reg - 1.85) > 1e-9))
        for reg in (1.79, 1.81, 1.83, 1.85, 1.87, 1.89, 1.91)
    ]
    early_res = evaluate_track(
        merged=early_df, track_label="early_1900", aa_err=early_err, costs=early_costs,
        watchlist=watchlist, p0=early_p0, verify_grid=early_grid, locked_k_per_season=300,
    )

    payload = {"experiment_id": "EXP-V35-VIEW-SLIM", "live": live_res, "early": early_res}
    (OUT_DIR / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    rp = _write_report(payload)
    print(f"\n=== EXP-V35-VIEW-SLIM 完成，报告：{rp} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
