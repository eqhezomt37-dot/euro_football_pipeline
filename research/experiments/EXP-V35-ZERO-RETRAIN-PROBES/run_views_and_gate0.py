"""零重训高价值原型（第一部分）：六视角拆解 A/B/C + 五大总角 Gate-0 (H0/H1 联赛收缩校准)。

严格只读现役冻结 RawOOFStore 与数据集，不修改任何线上配置或训练新模型。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import V34_EARLY_CLEAN, V34_LIVE_CLEAN
from model.core.raw_oof_store import RawOOFStore
from model.core.selector import (
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    select_official_variants,
)
from scripts import eval_benchmark as eb

OUT_DIR = Path(__file__).resolve().parent
ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
NO_L1C_VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh")
ONLY_L1C_VIEWS = ("L1c",)
ONLY_L3C_VIEWS = ("L3c",)
BIG5_LEAGUES = ("英超", "西甲", "德甲", "意甲", "法甲")


def _load_meta_dataset(ds_path: Path) -> pd.DataFrame:
    """只读加载底表关键元信息，用于与 RawOOFStore 精确对齐。"""
    cols = [
        "match_id", "pair_id", "season", "league", "kickoff_utc",
        "team_played_min", "pool_tag", "mcat", "kind", "market",
        "market_key", "side_tag", "is_half", "is_star", "price_origin",
        "line", "eff_line", "hk_odds", "y_win", "y_unb", "y_push", "unit",
    ]
    import pyarrow.parquet as pq

    avail = set(pq.ParquetFile(ds_path).schema_arrow.names)
    use_cols = [c for c in cols if c in avail]
    df = pd.read_parquet(ds_path, columns=use_cols, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df["round_no"] = pd.to_numeric(df["team_played_min"], errors="coerce").fillna(0) + 1
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    bjt = ko.dt.tz_convert("Asia/Shanghai")
    sales_day = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    df["sales_day"] = sales_day
    return df


def _replay_track_views(
    oof_dir: Path,
    arm_name: str,
    ds_path: Path,
    track_label: str,
    family_weights: dict[str, float],
    regular_threshold: float,
) -> dict[str, Any]:
    """在指定轨道上按真实部署族权重零重训重放 A(6视角) / B(去L1c) / C(仅L1c) / L3c，并检验恒等式。"""
    t0 = time.perf_counter()
    print(f"[{track_label}] 开始加载 RawOOFStore ({arm_name}) 并按真实族权重重放 4 组视角...", flush=True)
    store = RawOOFStore(oof_dir)
    view_sets = {
        "A_all6": ALL_VIEWS,
        "B_no_L1c": NO_L1C_VIEWS,
        "C_only_L1c": ONLY_L1C_VIEWS,
        "D_only_L3c": ONLY_L3C_VIEWS,
    }

    replayed_scores: dict[str, np.ndarray] = {}
    base_df: pd.DataFrame | None = None
    windows = store.list_windows(arm_name)
    for idx, (tag, views) in enumerate(view_sets.items(), start=1):
        t_v = time.perf_counter()
        oof_df, _ = store.replay_model_oof(
            arm_name,
            family_weights=family_weights,
            views=views,
            zpen_gamma=0.0,
            mkt_zcal=False,
        )
        if base_df is None:
            base_df = oof_df.drop(columns=["score"]).copy()
            base_df["match_id"] = pd.to_numeric(base_df["match_id"], errors="raise").astype(np.int64)
        replayed_scores[tag] = oof_df["score"].to_numpy(dtype=float)
        print(
            f"  [{idx}/{len(view_sets)}] {track_label} {tag} 重放完成 ({len(windows)} 窗, 耗时 {time.perf_counter() - t_v:.1f}s)",
            flush=True,
        )

    assert base_df is not None
    # 恒等式检验：在同权重无 zpen 条件下，A 应严格等于 (5*B + C)/6
    expected_a = (5.0 * replayed_scores["B_no_L1c"] + replayed_scores["C_only_L1c"]) / 6.0
    max_identity_err = float(np.nanmax(np.abs(replayed_scores["A_all6"] - expected_a)))
    print(f"  [{track_label}] 恒等式检验 max|A - (5B+C)/6| = {max_identity_err:.3e}", flush=True)

    meta = _load_meta_dataset(ds_path)
    join_keys = ["match_id", "market_key", "side_tag", "line"]
    meta_dedup = meta.drop_duplicates(subset=join_keys, keep="first")
    # 避免重复列冲突
    extra_cols = [c for c in meta_dedup.columns if c not in base_df.columns or c in join_keys]
    merged = base_df.merge(meta_dedup[extra_cols], on=join_keys, how="left", validate="many_to_one")
    for tag, arr in replayed_scores.items():
        merged[f"sc_{tag}"] = arr

    # 筛选标准合法候选池（all_20, R5+, hk >= 0.76），自然出单按对应轨道现役主门槛评估
    policy = SelectorPolicy(
        pool="all_20",
        min_season_round=5,
        min_hk=0.76,
        regular_threshold=float(regular_threshold),
    )
    elig = merged.loc[
        merged["pool_tag"].astype(str).isin(("Real_Asian", "Derived_Star"))
        & pd.to_numeric(merged["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(merged["hk_odds"], errors="coerce").ge(0.76)
    ].copy()
    dev = elig.loc[elig["season"].astype(str).isin(DEV_SEASONS)].copy()
    ref = elig.loc[elig["season"].astype(str).eq(REFERENCE_SEASON)].copy()

    # 按品类与全池计算 Dev Rank IC 与逐季等量 Top-300 裸选
    variants = [(tag, f"sc_{tag}", frozenset()) for tag in view_sets]
    topk_picks = select_official_variants(
        elig,
        variants,
        policy=policy,
        prepared=True,
        topk_by_season={s: 300 for s in DEV_SEASONS},
    )
    nat_picks = select_official_variants(
        elig,
        variants,
        policy=policy,
        prepared=True,
    )

    summary_rows: dict[str, Any] = {}
    for tag in view_sets:
        sc_col = f"sc_{tag}"
        dev_ic = float(spearmanr(dev[sc_col], dev["unit"], nan_policy="omit").statistic)
        ref_ic = float(spearmanr(ref[sc_col], ref["unit"], nan_policy="omit").statistic) if len(ref) > 20 else float("nan")
        cat_ic = {}
        for cat in ("goal", "corner", "card"):
            sub = dev.loc[dev["mcat"].astype(str).eq(cat)]
            cat_ic[cat] = round(float(spearmanr(sub[sc_col], sub["unit"], nan_policy="omit").statistic), 5)

        pk_k = topk_picks[tag]
        u_k = pd.to_numeric(pk_k["unit"], errors="coerce").to_numpy(dtype=float)
        unb_k = round(float((u_k >= -1e-12).mean() * 100.0), 2) if len(u_k) else 0.0
        pu_k = round(float(u_k.sum()), 1)

        pk_n = nat_picks[tag]
        pk_n_dev = pk_n.loc[pk_n["season"].astype(str).isin(DEV_SEASONS)]
        u_n = pd.to_numeric(pk_n_dev["unit"], errors="coerce").to_numpy(dtype=float)
        unb_n = round(float((u_n >= -1e-12).mean() * 100.0), 2) if len(u_n) else 0.0
        pu_n = round(float(u_n.sum()), 1)

        summary_rows[tag] = {
            "dev_ic": round(dev_ic, 5),
            "ref_2627_ic": round(ref_ic, 5) if np.isfinite(ref_ic) else None,
            "mcat_dev_ic": cat_ic,
            "topk_900_picks": int(len(pk_k)),
            "topk_900_unbeaten": unb_k,
            "topk_900_pure_unit": pu_k,
            "nat_182_picks": int(len(pk_n_dev)),
            "nat_182_unbeaten": unb_n,
            "nat_182_pure_unit": pu_n,
        }

    print(f"[{track_label}] 视角拆解完成，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "track": track_label,
        "family_weights": {k: round(float(v), 6) for k, v in family_weights.items()},
        "regular_threshold": float(regular_threshold),
        "windows": len(windows),
        "identity_max_abs_error": max_identity_err,
        "identity_ok": bool(max_identity_err <= 1e-12),
        "variants": summary_rows,
        "merged_live": merged if track_label == "live_j1" else None,
    }


def _run_gate0_corner_league_calibration(live_oof: pd.DataFrame) -> dict[str, Any]:
    """五大全场真实总角 Gate-0：H0 全局逻辑校准 vs H1 联赛偏置收缩校准（严格因果按月前推）。"""
    print("[Gate-0] 开始五大全场真实总角 H0 / H1 联赛偏置校准回放...", flush=True)
    df = live_oof.copy()
    # 严格锁定：全场真实观察总角，每场仅留一条 canonical 侧（Over），杜绝双侧重复计数
    mask = (
        df["market_key"].astype(str).eq("corner_line")
        & df["price_origin"].astype(str).eq("observed")
        & pd.to_numeric(df["is_half"], errors="coerce").fillna(0).eq(0)
        & df["side_tag"].astype(str).str.lower().eq("over")
        & pd.to_numeric(df["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(df["hk_odds"], errors="coerce").ge(0.76)
        & df["league"].astype(str).isin(BIG5_LEAGUES)
        & df["y_unb"].notna()
    )
    sub = df.loc[mask].copy()
    sub = sub.drop_duplicates(subset=["match_id"], keep="first").reset_index(drop=True)
    sub["y_bin"] = (pd.to_numeric(sub["y_unb"], errors="coerce") >= 0.5).astype(int)
    sub["s"] = pd.to_numeric(sub["sc_A_all6"], errors="coerce").astype(float)
    ko = pd.to_datetime(sub["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    sub["ym"] = ko.dt.strftime("%Y-%m")
    sub = sub.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)

    months = sorted(sub["ym"].dropna().unique().tolist())
    leagues = list(BIG5_LEAGUES)

    # 严格因果前推：用过去全部已完赛月窗拟合，预测当前月窗（首批至少累积 250 场后开评）
    preds_rows: list[pd.DataFrame] = []
    within_league_rank_diffs: list[float] = []

    for m_idx, ym in enumerate(months):
        tr = sub.loc[sub["ym"] < ym]
        va = sub.loc[sub["ym"] == ym].copy()
        if len(tr) < 250 or va.empty:
            continue

        X_tr_h0 = tr[["s"]].to_numpy(dtype=float)
        X_va_h0 = va[["s"]].to_numpy(dtype=float)
        y_tr = tr["y_bin"].to_numpy(dtype=int)

        # H0：全局逻辑校准 logit(p) = a + b * s
        m_h0 = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
        m_h0.fit(X_tr_h0, y_tr)
        p_h0 = np.clip(m_h0.predict_proba(X_va_h0)[:, 1], 1e-6, 1.0 - 1e-6)
        va["p_h0"] = p_h0

        # H1：全局斜率 + 收缩联赛偏置（分别试 C=1.0 与强收缩 C=0.2）
        dum_tr = np.column_stack([(tr["league"].astype(str) == lg).to_numpy(dtype=float) for lg in leagues])
        dum_va = np.column_stack([(va["league"].astype(str) == lg).to_numpy(dtype=float) for lg in leagues])
        X_tr_h1 = np.column_stack([X_tr_h0, dum_tr])
        X_va_h1 = np.column_stack([X_va_h0, dum_va])

        for tag, c_val in (("h1_c10", 1.0), ("h1_c02", 0.2)):
            m_h1 = LogisticRegression(C=c_val, solver="lbfgs", max_iter=500)
            m_h1.fit(X_tr_h1, y_tr)
            p_h1 = np.clip(m_h1.predict_proba(X_va_h1)[:, 1], 1e-6, 1.0 - 1e-6)
            va[f"p_{tag}"] = p_h1
            # 校验同联赛内排序不变（单调正斜率下，同联赛内 H1 与 s 排序 Spearman 应为 1.0）
            if float(m_h1.coef_[0, 0]) > 0:
                for lg in leagues:
                    va_lg = va.loc[va["league"].astype(str).eq(lg)]
                    if len(va_lg) >= 5 and va_lg["s"].nunique() > 1:
                        rho_check = float(spearmanr(va_lg["s"], va_lg[f"p_{tag}"]).statistic)
                        within_league_rank_diffs.append(abs(1.0 - rho_check))

        preds_rows.append(va)

    eval_df = pd.concat(preds_rows, ignore_index=True)
    dev_df = eval_df.loc[eval_df["season"].astype(str).isin(DEV_SEASONS)]
    ref_df = eval_df.loc[eval_df["season"].astype(str).eq(REFERENCE_SEASON)]

    def _summarize_slice(frame: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {"n_matches": int(len(frame)), "models": {}}
        if frame.empty:
            return out
        y = frame["y_bin"].to_numpy(dtype=int)
        for col in ("p_h0", "p_h1_c10", "p_h1_c02"):
            p = frame[col].to_numpy(dtype=float)
            per_lg = {}
            for lg in leagues:
                fl = frame.loc[frame["league"].astype(str).eq(lg)]
                if len(fl) >= 10:
                    yl = fl["y_bin"].to_numpy(dtype=int)
                    pl = fl[col].to_numpy(dtype=float)
                    per_lg[lg] = {
                        "n": int(len(fl)),
                        "logloss": round(float(log_loss(yl, pl, labels=[0, 1])), 5),
                        "brier": round(float(brier_score_loss(yl, pl)), 5),
                    }
            macro_ll = round(float(np.mean([v["logloss"] for v in per_lg.values()])), 5) if per_lg else None
            macro_br = round(float(np.mean([v["brier"] for v in per_lg.values()])), 5) if per_lg else None
            worst_lg_ll = max(per_lg.items(), key=lambda kv: kv[1]["logloss"])[0] if per_lg else None
            out["models"][col] = {
                "micro_logloss": round(float(log_loss(y, p, labels=[0, 1])), 5),
                "micro_brier": round(float(brier_score_loss(y, p)), 5),
                "macro_logloss": macro_ll,
                "macro_brier": macro_br,
                "worst_league": worst_lg_ll,
                "per_league": per_lg,
            }
        return out

    max_rank_drift = float(max(within_league_rank_diffs)) if within_league_rank_diffs else 0.0
    print(f"[Gate-0] 完成：有效评估场次 Dev={len(dev_df)} / 26-27={len(ref_df)}，单联赛内排序偏差 max={max_rank_drift:.3e}", flush=True)
    return {
        "total_canonical_matches": int(len(sub)),
        "within_league_rank_max_drift": max_rank_drift,
        "dev": _summarize_slice(dev_df),
        "ref_2627": _summarize_slice(ref_df),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_res = _replay_track_views(
        eb.J1_OOF_DIR,
        eb.J1_NAME,
        eb.J1_DS,
        "live_j1",
        family_weights=dict(V34_LIVE_CLEAN.family_weights),
        regular_threshold=1.82,
    )
    early_res = _replay_track_views(
        eb.EARLY_OOF_DIR,
        eb.EARLY_NAME,
        eb.EARLY_DS,
        "early_1900",
        family_weights=dict(V34_EARLY_CLEAN.family_weights),
        regular_threshold=1.85,
    )
    gate0_res = _run_gate0_corner_league_calibration(live_res.pop("merged_live"))
    early_res.pop("merged_live", None)

    payload = {
        "live_views": live_res,
        "early_views": early_res,
        "gate0_corner_h0_h1": gate0_res,
    }
    out_json = OUT_DIR / "views_and_gate0_summary.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 结果已写入 {out_json} ===", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
