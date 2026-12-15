"""EXP-V35-P1-L1C：零重训 L1c 共享视角收缩降权完整验证（临场主线 + 早盘复核）。

严格遵循 ADR-006 与 V3.5 终态契约：
1. 逐窗重算冻结参考标尺（view_family_sd / zpen_sd / zpen_grp_sd）与真实 zpen（临场 0.15 / 早盘 0.30）；
2. 硬校验 w_L1c=1/6 与现役 RawOOFStore 重放最大绝对误差 <= 1e-12（零误差 A/A 对齐）；
3. 两阶段评估：
   - 阶段 1（裸模型对裸模型）：Dev Rank IC、26/27 只读 IC、球/角/牌 IC、锁死等量 Top-K 裸选；
   - 阶段 2（等预算嵌套前向专武适配 + 块置换安慰剂 + 自由探索 + 标准 15 列与 6 项明细归档）；
4. 严禁碰 26/27 调参（26/27 仅作只读压力季监控），最终产出 <=8 行人类裁决单与完整归档报告。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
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
from model.core.postprocess import apply_zpen  # noqa: E402
from model.core.raw_oof_store import (  # noqa: E402
    RawOOFStore,
    combine_spec_component_scores,
)
from model.core.selector import (  # noqa: E402
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    bet_keys,
    filter_eligible_candidates,
    select_official_variants,
)
from model.policy.auto_adapt import (  # noqa: E402
    PolicyCandidate,
    default_live_verify_grid,
    format_human_verdict_card,
    run_block_placebo_test,
    run_free_explore,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import eval_benchmark as eb  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
SPEC_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh")

# 预设 5 档 L1c 权重（1/6 为现役等权 A0 基线）
L1C_WEIGHTS: list[tuple[str, float]] = [
    ("w_0", 0.0),
    ("w_1_12", 1.0 / 12.0),
    ("w_1_8", 1.0 / 8.0),
    ("w_1_6_A0", 1.0 / 6.0),
    ("w_1_4", 1.0 / 4.0),
]


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_active_watchlist() -> frozenset[str]:
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    return frozenset(active.get("watchlist_only_markets") or [])


def _load_meta_dataset(ds_path: Path) -> pd.DataFrame:
    """按需只读底表元数据，强制 match_id 为 int64 防 Windows int32 溢出。"""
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


def _make_view_weights(w_l1c: float) -> dict[str, float]:
    """给定 L1c 权重，其余 5 个专属视角等分剩余权重，总和严格为 1.0。"""
    w_other = (1.0 - float(w_l1c)) / float(len(SPEC_VIEWS))
    weights = {v: w_other for v in SPEC_VIEWS}
    weights["L1c"] = float(w_l1c)
    return weights


def _combine_weighted_views(
    frame: pd.DataFrame,
    view_matrix: Mapping[str, np.ndarray],
    view_weights: Mapping[str, float],
) -> np.ndarray:
    """按视角权重线性融合已按 cal_tail_raw 冻结标尺标准化后的视角分。"""
    out = np.zeros(len(frame), dtype=np.float64)
    total = 0.0
    for view, w in view_weights.items():
        if w > 0.0:
            out += float(w) * view_matrix[view]
            total += float(w)
    if total <= 0.0:
        raise ValueError("view_weights 总和必须为正")
    return out / total


def _compute_zpen_scales_from_cal(cal_df: pd.DataFrame, cal_raw: np.ndarray) -> dict[tuple, float]:
    """严格复刻 compute_ref_scales_from_duals 的逐组 zpen_grp_sd 口径。"""
    zpen_sd = max(float(np.std(cal_raw)), 1e-6)
    keys = list(zip(cal_df["mcat"], cal_df["kind"], cal_df["is_half"].astype(int)))
    grp_sd_map: dict[tuple, float] = {}
    for key in set(keys):
        mask = np.asarray([k == key for k in keys], dtype=bool)
        grp_vals = cal_raw[mask]
        sd = float(np.std(grp_vals)) if len(grp_vals) >= 2 else 0.0
        grp_sd_map[key] = max(sd, 1e-6) if sd > 1e-6 else zpen_sd
    return grp_sd_map


def replay_weighted_l1c_track(
    *,
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    track_label: str,
    family_weights: Mapping[str, float],
    zpen_gamma: float,
    weight_grid: Sequence[tuple[str, float]] = L1C_WEIGHTS,
) -> tuple[pd.DataFrame, float]:
    """逐窗一次性读取 36 窗 OOF，按各档 L1c 权重重算冻结标尺与 zpen，并做 A0 零误差校验。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    if len(windows) != 36:
        raise ValueError(f"{track_label} 期望 36 窗，实际 {len(windows)} 窗")

    fw = {k: float(v) for k, v in family_weights.items() if float(v) > 0.0}
    fw_sum = sum(fw.values())

    frames: list[pd.DataFrame] = []
    max_aa_err = 0.0
    t0 = time.perf_counter()
    print(f"[{track_label}] 开始逐窗重算 {len(weight_grid)} 档 L1c 权重（共 {len(windows)} 窗，zpen={zpen_gamma}）...", flush=True)

    for idx_w, window_id in enumerate(windows, start=1):
        stored = store.load_window_raw(arm_name, window_id)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        valid = valid.reset_index(drop=True)
        cal = cal.reset_index(drop=True)
        components = metadata["components"]

        # 预先按 component 计算每个 view 的标准化视角分（各 w_L1c 档位共享，避免重复算）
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

        for tag, w_l1c in weight_grid:
            vw = _make_view_weights(w_l1c)
            raw_parts: list[tuple[float, np.ndarray]] = []
            pol_parts: list[tuple[float, np.ndarray]] = []
            for comp_idx, cw in enumerate(comp_weights):
                cal_raw = _combine_weighted_views(cal, comp_cal_views[comp_idx], vw)
                va_raw = _combine_weighted_views(valid, comp_va_views[comp_idx], vw)
                raw_parts.append((cw, va_raw))
                if zpen_gamma > 0.0:
                    grp_sd = _compute_zpen_scales_from_cal(cal, cal_raw)
                    zpen_sd_fallback = max(float(np.std(cal_raw)), 1e-6)
                    va_z = valid[id_cols].copy()
                    va_z["score_raw"] = va_raw
                    # 匹配 combine_view_family_duals 的键查找回退逻辑
                    grp_map = {
                        key: grp_sd.get(key, zpen_sd_fallback)
                        for key in set(zip(va_z["mcat"], va_z["kind"], va_z["is_half"].astype(int)))
                    }
                    pol = apply_zpen(va_z, "score_raw", gamma=float(zpen_gamma), grp_sd_map=grp_map, return_bundle=False)
                else:
                    pol = va_raw
                pol_parts.append((cw, pol))
            base_meta[f"raw_{tag}"] = combine_spec_component_scores(raw_parts)
            base_meta[f"sc_{tag}"] = combine_spec_component_scores(pol_parts)

        # 严格 A/A 校验：w_1_6_A0 必须与 RawOOFStore 原生 _replay_frame 逐位一致（<=1e-12）
        ref_direct = store._replay_frame(
            valid,
            cal,
            metadata,
            family_weights=fw,
            views=ALL_VIEWS,
            families=None,
            zpen_gamma=float(zpen_gamma),
            mkt_zcal=False,
            component_weights=None,
        )
        err = float(np.max(np.abs(base_meta["sc_w_1_6_A0"].to_numpy(dtype=float) - ref_direct))) if len(valid) else 0.0
        if err > max_aa_err:
            max_aa_err = err
        if err > 1e-12:
            raise AssertionError(f"{track_label} 窗 {window_id} w=1/6 A/A 校验失败：max_abs_err={err:.3e}")

        frames.append(base_meta)
        if idx_w % 12 == 0 or idx_w == len(windows):
            elapsed = time.perf_counter() - t0
            eta = elapsed / idx_w * (len(windows) - idx_w)
            print(f"  [{idx_w}/{len(windows)}] {track_label} 完成，累计 {elapsed:.1f}s，预计剩余 {eta:.1f}s，A/A max_err={max_aa_err:.2e}", flush=True)

    oof = pd.concat(frames, ignore_index=True)
    meta = _load_meta_dataset(ds_path)
    join_keys = ["match_id", "market_key", "side_tag", "line"]
    meta_dedup = meta.drop_duplicates(subset=join_keys, keep="first")
    extra_cols = [c for c in meta_dedup.columns if c not in oof.columns or c in join_keys]
    merged = oof.merge(meta_dedup[extra_cols], on=join_keys, how="left", validate="many_to_one")
    return merged, max_aa_err


def _full_15col_metrics(picks_all: pd.DataFrame, *, label: str) -> dict[str, Any]:
    """按 AGENTS.md 标准 15 列口径汇总 Dev (23/24-25/26) 与 26/27 压力季，附球/角/牌与分季明细。"""
    dev = picks_all.loc[picks_all["season"].astype(str).isin(DEV_SEASONS)].copy()
    ref = picks_all.loc[picks_all["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    dev_m = summarize_picks_dual_ledger(dev)
    ref_m = summarize_picks_dual_ledger(ref)

    # 各季出单与分季明细
    by_season: dict[str, Any] = {}
    season_shares: list[str] = []
    dev_n = max(dev_m["bets"], 1)
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sub = picks_all.loc[picks_all["season"].astype(str).eq(s)]
        sm = summarize_picks_dual_ledger(sub)
        by_season[s] = sm
        if s in DEV_SEASONS:
            season_shares.append(f"{sm['bets'] / dev_n * 100.0:.0f}%")

    # 球 / 角 / 牌独立明细
    by_mcat: dict[str, Any] = {}
    mcat_shares: list[str] = []
    for cat in ("goal", "corner", "card"):
        sub = dev.loc[dev["mcat"].astype(str).eq(cat)]
        cm = summarize_picks_dual_ledger(sub)
        by_mcat[cat] = cm
        mcat_shares.append(f"{cm['bets'] / dev_n * 100.0:.0f}%")

    # 近似周均单数（3 个 Dev 季按 114 个有效五大联赛周计，与 eval_benchmark 同量纲）
    weeks = 114.0
    if not dev.empty and "sales_day" in dev:
        dt = pd.to_datetime(dev["sales_day"], errors="coerce").dropna()
        if len(dt) > 0:
            weeks = max(1.0, float(dt.dt.strftime("%G-%V").nunique()))

    # 跨季出单率漂移（最大季单数 / 最小季单数）
    dev_counts = [by_season[s]["bets"] for s in DEV_SEASONS]
    drift_ratio = round(max(dev_counts) / max(1, min(dev_counts)), 2) if dev_counts else 0.0

    # 真盘 / 推算盘 9 切片（{observed, derived} × {goal, corner, card} + 小计）
    slices_9: dict[str, Any] = {}
    for origin_lbl, mask in (
        ("observed", dev.get("price_origin", pd.Series("observed", index=dev.index)).astype(str).eq("observed")),
        ("derived", ~dev.get("price_origin", pd.Series("observed", index=dev.index)).astype(str).eq("observed")),
    ):
        for cat in ("goal", "corner", "card", "all"):
            sub = dev.loc[mask] if cat == "all" else dev.loc[mask & dev["mcat"].astype(str).eq(cat)]
            slices_9[f"{origin_lbl}_{cat}"] = summarize_picks_dual_ledger(sub)

    return {
        "label": label,
        "bets": dev_m["bets"],
        "weekly_bets": round(dev_m["bets"] / weeks, 2),
        "season_share_23_24_25": "/".join(season_shares),
        "mcat_share_g_c_k": "/".join(mcat_shares),
        "unbeaten_rate": dev_m["unbeaten_rate"],
        "no_push_win_rate": dev_m["no_push_win_rate"],
        "pure_unit": dev_m["pure_unit"],
        "pure_unit_max_dd": dev_m["pure_unit_max_dd"],
        "hk_pnl": dev_m["hk_pnl"],
        "hk_roi": dev_m["hk_roi"],
        "max_loss_streak": dev_m["max_loss_streak"],
        "max_losing_days": dev_m["max_losing_days"],
        "ref_2627_bets": ref_m["bets"],
        "ref_2627_unbeaten": ref_m["unbeaten_rate"],
        "ref_2627_pure_unit": ref_m["pure_unit"],
        "ref_2627_hk_roi": ref_m["hk_roi"],
        "observed_bets": dev_m["observed_bets"],
        "observed_pure_unit": dev_m["observed_pure_unit"],
        "derived_bets": dev_m["derived_bets"],
        "derived_pure_unit": dev_m["derived_pure_unit"],
        "season_volume_drift_ratio": drift_ratio,
        "by_season": by_season,
        "by_mcat": by_mcat,
        "slices_observed_derived": slices_9,
    }


def _cnr_breakdown(base_picks: pd.DataFrame, cand_picks: pd.DataFrame) -> dict[str, Any]:
    """计算相对基准 A0 的保留/新增/移除红黑走明细。"""
    dev_base = base_picks.loc[base_picks["season"].astype(str).isin(DEV_SEASONS)]
    dev_cand = cand_picks.loc[cand_picks["season"].astype(str).isin(DEV_SEASONS)]
    ka = set(bet_keys(dev_base).tolist()) if not dev_base.empty else set()
    kb = set(bet_keys(dev_cand).tolist()) if not dev_cand.empty else set()
    added_df = dev_cand.loc[bet_keys(dev_cand).isin(kb - ka)] if (kb - ka) else dev_cand.iloc[:0]
    removed_df = dev_base.loc[bet_keys(dev_base).isin(ka - kb)] if (ka - kb) else dev_base.iloc[:0]
    return {
        "common": len(ka & kb),
        "added": len(kb - ka),
        "removed": len(ka - kb),
        "added_summary": summarize_picks_dual_ledger(added_df),
        "removed_summary": summarize_picks_dual_ledger(removed_df),
    }


def _evaluate_track(
    *,
    merged: pd.DataFrame,
    track_label: str,
    aa_err: float,
    watchlist: frozenset[str],
    p0: PolicyCandidate,
    verify_grid: Sequence[PolicyCandidate],
    locked_k_per_season: int,
    run_placebo: bool = True,
) -> dict[str, Any]:
    """执行完整的阶段 1 裸模型 + 阶段 2 公平策略适配 + 15 列归档 + 自由探索。"""
    elig = filter_eligible_candidates(merged, pool="all_20", min_season_round=5, min_hk=0.76)
    dev_elig = elig.loc[elig["season"].astype(str).isin(DEV_SEASONS)]
    ref_elig = elig.loc[elig["season"].astype(str).eq(REFERENCE_SEASON)]

    # ---- 阶段 1：裸模型对裸模型（Rank IC + 严格锁死等量 Top-K 裸选，无观察名单/无专武） ----
    bare_policy = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=p0.regular_threshold)
    bare_variants = [(tag, f"sc_{tag}", frozenset()) for tag, _ in L1C_WEIGHTS]
    topk_picks = select_official_variants(
        elig,
        bare_variants,
        policy=bare_policy,
        prepared=True,
        topk_by_season={s: int(locked_k_per_season) for s in DEV_SEASONS},
    )

    stage1_bare: dict[str, Any] = {}
    for tag, w_val in L1C_WEIGHTS:
        sc_col = f"sc_{tag}"
        raw_col = f"raw_{tag}"
        dev_ic = float(spearmanr(dev_elig[sc_col], dev_elig["unit"], nan_policy="omit").statistic)
        dev_raw_ic = float(spearmanr(dev_elig[raw_col], dev_elig["unit"], nan_policy="omit").statistic)
        ref_ic = float(spearmanr(ref_elig[sc_col], ref_elig["unit"], nan_policy="omit").statistic) if len(ref_elig) > 20 else float("nan")
        cat_ic = {
            cat: round(float(spearmanr(dev_elig.loc[dev_elig["mcat"].eq(cat), sc_col], dev_elig.loc[dev_elig["mcat"].eq(cat), "unit"], nan_policy="omit").statistic), 5)
            for cat in ("goal", "corner", "card")
        }
        tk_m = summarize_picks_dual_ledger(topk_picks[tag])
        stage1_bare[tag] = {
            "w_l1c": round(w_val, 5),
            "dev_ic_policy_score": round(dev_ic, 5),
            "dev_ic_raw_score": round(dev_raw_ic, 5),
            "ref_2627_ic": round(ref_ic, 5) if np.isfinite(ref_ic) else None,
            "mcat_dev_ic": cat_ic,
            "locked_topk": tk_m,
        }

    # ---- 阶段 2A：所有档位在现役 P0 下的完整 15 列 + 6 项明细 ----
    p0_overrides = (
        {"全场客队角球*": float(p0.away_corner_floor), "半场客队角球*": float(p0.away_corner_floor)}
        if p0.away_corner_floor is not None
        else None
    )
    p0_policy = SelectorPolicy(
        pool="all_20",
        min_season_round=5,
        min_hk=0.76,
        regular_threshold=float(p0.regular_threshold),
        watchlist=watchlist if p0.use_watchlist else frozenset(),
        market_regular_thresholds=p0_overrides,
        match_cap=int(p0.match_cap),
    )
    p0_variants = [(tag, f"sc_{tag}", watchlist if p0.use_watchlist else frozenset()) for tag, _ in L1C_WEIGHTS]
    p0_picks_map = select_official_variants(elig, p0_variants, policy=p0_policy, prepared=True)

    stage2_p0_15col: dict[str, Any] = {}
    base_p0_picks = p0_picks_map["w_1_6_A0"]
    for tag, _ in L1C_WEIGHTS:
        row_15 = _full_15col_metrics(p0_picks_map[tag], label=f"{track_label}:{tag}@P0")
        row_15["cnr_vs_A0"] = _cnr_breakdown(base_p0_picks, p0_picks_map[tag])
        stage2_p0_15col[tag] = row_15

    # ---- 阶段 2B：等预算嵌套前向专武适配（各候选 vs A0） ----
    nested_results: dict[str, Any] = {}
    for tag, _ in L1C_WEIGHTS:
        if tag == "w_1_6_A0":
            continue
        nested_results[tag] = run_nested_policy_adapt(
            elig,
            score_a_col="sc_w_1_6_A0",
            score_b_col=f"sc_{tag}",
            grid=verify_grid,
            p0=p0,
            watchlist_markets=watchlist,
            dev_seasons=DEV_SEASONS,
            warmup_seasons=1,
        )

    # 选出 Dev 嵌套前向表现最优的非 A0 候选（按北极星：不败率 -> 负回撤 -> 纯 unit）
    best_tag = max(
        nested_results.keys(),
        key=lambda t: (
            nested_results[t]["B_star"]["unbeaten_rate"],
            -nested_results[t]["B_star"]["pure_unit_max_dd"],
            nested_results[t]["B_star"]["pure_unit"],
        ),
    )

    # ---- 阶段 2C：对最优候选跑 50 次块置换安慰剂防作弊检验 ----
    placebo_res = None
    if run_placebo:
        print(f"[{track_label}] 对最优候选 {best_tag} 运行 50 次整场块置换安慰剂检验...", flush=True)
        t_p = time.perf_counter()
        placebo_res = run_block_placebo_test(
            elig,
            score_a_col="sc_w_1_6_A0",
            score_b_col=f"sc_{best_tag}",
            grid=verify_grid,
            p0=p0,
            watchlist_markets=watchlist,
            n_perm=50,
            seed=42,
            dev_seasons=DEV_SEASONS,
        )
        print(f"  [{track_label}] 安慰剂完成 ({time.perf_counter() - t_p:.1f}s): fpr={placebo_res['false_pass_rate']}, ok={placebo_res['anti_cheat_ok']}", flush=True)

    # ---- 阶段 2D：自由探索模式（放开 cap & 20池 & 观察名单开关，仅作研究发现） ----
    reg_base = float(p0.regular_threshold)
    explore_a0 = run_free_explore(
        elig,
        score_col="sc_w_1_6_A0",
        watchlist_markets=watchlist,
        regular_grid=(round(reg_base - 0.06, 2), round(reg_base - 0.02, 2), reg_base, round(reg_base + 0.04, 2)),
        away_corner_grid=(None, 1.55, 1.60) if track_label == "live_j1" else (None,),
        cap_grid=(1, 2),
        watchlist_modes=(True, False),
        dev_seasons=DEV_SEASONS,
        top_n=5,
    )
    explore_best = run_free_explore(
        elig,
        score_col=f"sc_{best_tag}",
        watchlist_markets=watchlist,
        regular_grid=(round(reg_base - 0.06, 2), round(reg_base - 0.02, 2), reg_base, round(reg_base + 0.04, 2)),
        away_corner_grid=(None, 1.55, 1.60) if track_label == "live_j1" else (None,),
        cap_grid=(1, 2),
        watchlist_modes=(True, False),
        dev_seasons=DEV_SEASONS,
        top_n=5,
    )

    return {
        "track": track_label,
        "aa_max_abs_error": aa_err,
        "stage1_bare": stage1_bare,
        "stage2_p0_15col": stage2_p0_15col,
        "stage2_nested_adapt": nested_results,
        "best_candidate_tag": best_tag,
        "placebo_test": placebo_res,
        "explore_a0_top5": explore_a0["top_candidates"],
        "explore_best_top5": explore_best["top_candidates"],
    }


def _decide_verdict(track_res: dict[str, Any]) -> tuple[str, str, str]:
    """按 ADR-006 与北极星硬红线自动裁决（不夸大、不拍脑袋）。"""
    best_tag = track_res["best_candidate_tag"]
    adapt = track_res["stage2_nested_adapt"][best_tag]
    a_s, b_s = adapt["A_star"], adapt["B_star"]
    p0_a = track_res["stage2_p0_15col"]["w_1_6_A0"]
    p0_b = track_res["stage2_p0_15col"][best_tag]
    bare_a = track_res["stage1_bare"]["w_1_6_A0"]
    bare_b = track_res["stage1_bare"][best_tag]
    placebo = track_res.get("placebo_test") or {}

    d_unb = b_s["unbeaten_rate"] - a_s["unbeaten_rate"]
    d_dd = b_s["pure_unit_max_dd"] - a_s["pure_unit_max_dd"]
    d_pu = b_s["pure_unit"] - a_s["pure_unit"]
    ref_delta_pu = p0_b["ref_2627_pure_unit"] - p0_a["ref_2627_pure_unit"]
    ref_delta_unb = p0_b["ref_2627_unbeaten"] - p0_a["ref_2627_unbeaten"]
    ref_ic_a = bare_a["ref_2627_ic"]
    ref_ic_b = bare_b["ref_2627_ic"]
    stress_note = (
        f"26/27 只读：IC {ref_ic_a:.4f}→{ref_ic_b:.4f}，"
        f"P0 自然单 {p0_a['ref_2627_bets']}→{p0_b['ref_2627_bets']} 单，"
        f"不败 {p0_a['ref_2627_unbeaten']:.2f}%→{p0_b['ref_2627_unbeaten']:.2f}%（{ref_delta_unb:+.2f}pp），"
        f"纯 {p0_a['ref_2627_pure_unit']:+.1f}→{p0_b['ref_2627_pure_unit']:+.1f}u（{ref_delta_pu:+.1f}）"
    )

    anti_cheat_ok = bool(placebo.get("anti_cheat_ok", True))
    if (d_unb >= 0.30) and (d_dd <= 1.0) and (d_pu >= 0.0) and (b_s["hk_roi"] >= 0.0) and anti_cheat_ok:
        if ref_delta_pu >= -3.0 and ref_delta_unb >= -1.5:
            return "PROMOTE_SHADOW", f"准入 2–4 周实盘影子验证（候选 {best_tag}），暂不直接切主推", stress_note
        return "HOLD_REVIEW", f"Dev 嵌套前向占优（{best_tag}）但 26/27 压力季回落，留待 21/22+ 四季重训再定", stress_note
    if (d_unb >= 0.15) and (d_dd <= 1.0) and (d_pu > 0.0) and (b_s["hk_roi"] >= 0.0) and anti_cheat_ok:
        return "HOLD_MARGINAL", f"增益未过 +0.30pp 强阈值（{best_tag} Δ不败 {d_unb:+.2f}pp），维持现役 A0，等四季重训复核", stress_note
    return "REJECT", f"维持现役 A0（w_L1c=1/6），不采纳 {best_tag}（嵌套前向未过北极星硬门槛）", stress_note


def _write_markdown_report(summary: dict[str, Any], card_live: str, card_early: str) -> Path:
    """将标准 15 列、球/角/牌、分季、C/N/R、真盘/星盘 9 切片与自由探索完整静默归档到 report.md。"""
    lines: list[str] = [
        "# EXP-V35-P1-L1C：零重训 L1c 共享视角收缩降权完整实验报告",
        "",
        f"- 日期：2026-12-15｜基线提交：`{summary['base_commit']}`｜性质：零重训逐窗重算冻结标尺与真实 `zpen`",
        f"- A/A 硬校验误差：临场 `live_j1` = `{summary['live']['aa_max_abs_error']:.2e}`；早盘 `early_1900` = `{summary['early']['aa_max_abs_error']:.2e}`（均 `< 1e-12`）",
        "",
        "## 一、主理人极简裁决单（≤8 行）",
        "",
        "### 临场主线（`big5_live`）",
        "```text",
        card_live,
        "```",
        "",
        "### 早盘复核（`big5_early`）",
        "```text",
        card_early,
        "```",
        "",
    ]

    for key, title in (("live", "二、临场主线（live_j1, F0_eq6, zpen=0.15）"), ("early", "三、早盘复核（early_1900, F1_tree75, zpen=0.30）")):
        tr = summary[key]
        lines.extend([
            f"## {title}",
            "",
            "### 1. 阶段一：裸模型对裸模型（Rank IC + 严格等量锁死 Top-K 裸选）",
            "",
            "| 档位 | `w_L1c` | Dev Policy IC | Dev Raw IC | 26/27 只读 IC | 球/角/牌 Dev IC | 锁死 Top-K 单数 | 不败率 | 去走胜率 | 纯 unit | 港水 ROI |",
            "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tag, _ in L1C_WEIGHTS:
            b = tr["stage1_bare"][tag]
            tk = b["locked_topk"]
            cat = b["mcat_dev_ic"]
            ref_s = f"{b['ref_2627_ic']:.5f}" if b["ref_2627_ic"] is not None else "—"
            lines.append(
                f"| `{tag}` | {b['w_l1c']:.4f} | {b['dev_ic_policy_score']:.5f} | {b['dev_ic_raw_score']:.5f} | {ref_s} | "
                f"{cat['goal']:.4f}/{cat['corner']:.4f}/{cat['card']:.4f} | {tk['bets']} | "
                f"{tk['unbeaten_rate']:.2f}% | {tk['no_push_win_rate']:.2f}% | {tk['pure_unit']:+.1f} | {tk['hk_roi']:+.2f}% |"
            )

        lines.extend([
            "",
            "### 2. 阶段二 A：现役 P0 策略下标准 15 列（Dev 23/24–25/26 + 26/27 只读）",
            "",
            "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球/角/牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水 ROI | 最长连黑单 | 最长连亏日 | 26-27 纯 unit | 跨季漂移比 |",
            "| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tag, _ in L1C_WEIGHTS:
            r = tr["stage2_p0_15col"][tag]
            lines.append(
                f"| `{tag}@P0` | {r['bets']} | {r['weekly_bets']:.2f} | {r['season_share_23_24_25']} | {r['mcat_share_g_c_k']} | "
                f"{r['unbeaten_rate']:.2f}% | {r['no_push_win_rate']:.2f}% | {r['pure_unit']:+.1f} | {r['pure_unit_max_dd']:.1f} | "
                f"{r['hk_pnl']:+.1f} | {r['hk_roi']:+.2f}% | {r['max_loss_streak']} | {r['max_losing_days']} | "
                f"{r['ref_2627_pure_unit']:+.1f} | {r['season_volume_drift_ratio']:.2f}x |"
            )

        best_tag = tr["best_candidate_tag"]
        best_r = tr["stage2_p0_15col"][best_tag]
        lines.extend([
            "",
            f"### 3. 阶段二 B：等预算嵌套前向专武适配（外层 24/25–25/26，严禁碰 26/27）",
            "",
            "| 候选 | A/P0 (不败/纯u) | B/P0 (不败/纯u) | A* (不败/纯u/回撤) | B* (不败/纯u/回撤) | Δ不败 | Δ纯u | C/N/R | 新增单不败/纯u |",
            "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |",
        ])
        for tag, ad in tr["stage2_nested_adapt"].items():
            a0, b0, a_s, b_s, cnr = ad["A_P0"], ad["B_P0"], ad["A_star"], ad["B_star"], ad["cnr_b_vs_a_star"]
            lines.append(
                f"| `{tag}` | {a0['unbeaten_rate']:.2f}%/{a0['pure_unit']:+.1f} | {b0['unbeaten_rate']:.2f}%/{b0['pure_unit']:+.1f} | "
                f"{a_s['unbeaten_rate']:.2f}%/{a_s['pure_unit']:+.1f}/{a_s['pure_unit_max_dd']:.1f} | "
                f"{b_s['unbeaten_rate']:.2f}%/{b_s['pure_unit']:+.1f}/{b_s['pure_unit_max_dd']:.1f} | "
                f"{b_s['unbeaten_rate'] - a_s['unbeaten_rate']:+.2f}pp | {b_s['pure_unit'] - a_s['pure_unit']:+.1f} | "
                f"{cnr['common']}/{cnr['added']}/{cnr['removed']} | "
                f"{cnr['added_summary']['unbeaten_rate']:.2f}%/{cnr['added_summary']['pure_unit']:+.1f} |"
            )

        if tr["placebo_test"]:
            pl = tr["placebo_test"]
            lines.append(
                f"\n- 块置换安慰剂检验（`{best_tag}` vs `A0`, `n_perm={pl['n_perm']}`）：假通过 `{pl['false_pass_count']}/{pl['n_perm']}`（FPR=`{pl['false_pass_rate']:.4f}`，防作弊 `{'PASS' if pl['anti_cheat_ok'] else 'FAIL'}`）。"
            )

        lines.extend([
            "",
            f"### 4. 最优候选 `{best_tag}@P0` 分季 / 球角牌 / 真盘与推算盘 9 切片及增删明细",
            "",
            "- **分季明细**：" + "；".join(
                f"`{s}` {m['bets']}单 / 不败 {m['unbeaten_rate']:.2f}% / 纯 {m['pure_unit']:+.1f}u / ROI {m['hk_roi']:+.2f}%"
                for s, m in best_r["by_season"].items()
            ),
            "- **球/角/牌明细**：" + "；".join(
                f"`{c}` {m['bets']}单 / 不败 {m['unbeaten_rate']:.2f}% / 纯 {m['pure_unit']:+.1f}u"
                for c, m in best_r["by_mcat"].items()
            ),
            "- **真报价 vs 星盘双账**："
            f"真报价 `observed` {best_r['observed_bets']}单（不败 {best_r['slices_observed_derived']['observed_all']['unbeaten_rate']:.2f}% / 纯 {best_r['observed_pure_unit']:+.1f}u）；"
            f"推算星盘 `derived` {best_r['derived_bets']}单（不败 {best_r['slices_observed_derived']['derived_all']['unbeaten_rate']:.2f}% / 纯 {best_r['derived_pure_unit']:+.1f}u）。",
            "- **相对 A0@P0 增删单**："
            f"保留 {best_r['cnr_vs_A0']['common']} / 新增 {best_r['cnr_vs_A0']['added']}（不败 {best_r['cnr_vs_A0']['added_summary']['unbeaten_rate']:.2f}% / 纯 {best_r['cnr_vs_A0']['added_summary']['pure_unit']:+.1f}u） / "
            f"移除 {best_r['cnr_vs_A0']['removed']}（不败 {best_r['cnr_vs_A0']['removed_summary']['unbeaten_rate']:.2f}% / 纯 {best_r['cnr_vs_A0']['removed_summary']['pure_unit']:+.1f}u）。",
            "",
            "### 5. 自由探索 Top-3（`EXPLORE_ONLY`，放开 `cap ∈ {1,2}` 与观察名单，严禁直接上线）",
            "",
        ])
        for exp_lbl, rows in (("A0 (w=1/6)", tr["explore_a0_top5"][:3]), (f"最优 ({best_tag})", tr["explore_best_top5"][:3])):
            for r in rows:
                lines.append(
                    f"- `{exp_lbl}` `{r['policy_id']}`：{r['bets']}单 / 不败 {r['unbeaten_rate']:.2f}% / 日回撤 {r['pure_unit_max_dd']:.1f} / 纯 {r['pure_unit']:+.1f}u / ROI {r['hk_roi']:+.2f}%"
                )
        lines.append("")

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_commit = _git_short_head()
    watchlist = _load_active_watchlist()

    # 1. 临场主线 live_j1（F0_eq6 + zpen=0.15）
    live_df, live_aa_err = replay_weighted_l1c_track(
        oof_dir=eb.J1_OOF_DIR,
        arm_name=eb.J1_NAME,
        ds_path=eb.J1_DS,
        track_label="live_j1",
        family_weights=V34_LIVE_CLEAN.family_weights,
        zpen_gamma=float(V34_LIVE_CLEAN.zpen_gamma),
    )
    live_p0 = PolicyCandidate("live_r1.82_ac1.55", 1.82, 1.55, match_cap=1, use_watchlist=True, delta_axes=0)
    live_grid = default_live_verify_grid(p0_regular=1.82, p0_away_floor=1.55)
    live_res = _evaluate_track(
        merged=live_df,
        track_label="live_j1",
        aa_err=live_aa_err,
        watchlist=watchlist,
        p0=live_p0,
        verify_grid=live_grid,
        locked_k_per_season=320,
        run_placebo=True,
    )

    # 2. 早盘同步复核 early_1900（F1_tree75 + zpen=0.30）
    early_df, early_aa_err = replay_weighted_l1c_track(
        oof_dir=eb.EARLY_OOF_DIR,
        arm_name=eb.EARLY_NAME,
        ds_path=eb.EARLY_DS,
        track_label="early_1900",
        family_weights=V34_EARLY_CLEAN.family_weights,
        zpen_gamma=float(V34_EARLY_CLEAN.zpen_gamma),
    )
    early_p0 = PolicyCandidate("early_r1.85_wl1", 1.85, None, match_cap=1, use_watchlist=True, delta_axes=0)
    early_grid = [
        PolicyCandidate(
            policy_id=f"early_r{reg:.2f}_wl1",
            regular_threshold=reg,
            away_corner_floor=None,
            match_cap=1,
            use_watchlist=True,
            delta_axes=int(abs(reg - 1.85) > 1e-9),
        )
        for reg in (1.79, 1.81, 1.83, 1.85, 1.87, 1.89, 1.91)
    ]
    early_res = _evaluate_track(
        merged=early_df,
        track_label="early_1900",
        aa_err=early_aa_err,
        watchlist=watchlist,
        p0=early_p0,
        verify_grid=early_grid,
        locked_k_per_season=300,
        run_placebo=True,
    )

    live_verdict, live_action, live_stress = _decide_verdict(live_res)
    early_verdict, early_action, early_stress = _decide_verdict(early_res)

    archive_rel = "research/experiments/EXP-V35-P1-L1C/report.md"
    card_live = format_human_verdict_card(
        exp_id="EXP-V35-P1-L1C",
        lane="big5_live",
        verdict=live_verdict,
        next_action=live_action,
        base_commit=base_commit,
        adapt_result=live_res["stage2_nested_adapt"][live_res["best_candidate_tag"]],
        archive_path=archive_rel,
        stress_note=live_stress,
    )
    card_early = format_human_verdict_card(
        exp_id="EXP-V35-P1-L1C",
        lane="big5_early",
        verdict=early_verdict,
        next_action=early_action,
        base_commit=base_commit,
        adapt_result=early_res["stage2_nested_adapt"][early_res["best_candidate_tag"]],
        archive_path=archive_rel,
        stress_note=early_stress,
    )

    summary = {
        "experiment_id": "EXP-V35-P1-L1C",
        "base_commit": base_commit,
        "live": live_res,
        "early": early_res,
        "verdict_live": live_verdict,
        "verdict_early": early_verdict,
        "card_live": card_live,
        "card_early": card_early,
    }
    out_json = OUT_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = _write_markdown_report(summary, card_live, card_early)

    print("\n================ 临场极简裁决单 ================", flush=True)
    print(card_live, flush=True)
    print("\n================ 早盘极简裁决单 ================", flush=True)
    print(card_early, flush=True)
    print(f"\n完整归档已写入：{report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
