"""菜 B：P0-4 零泄露修复后 V3.2 临场 36 窗最终对拍验收。

严格分三阶段（不修改原底表与旧归档，独立落盘于 EXP-V32-P04-CLEAN-VERIFY）：
  - --stage features：用修复 P0-4 后的 build_s_tier_features(as_of_utc=逐场T-20, event_edge_only=True)
    重算 3 列 S 级特征，并与旧列逐行对拍量化真实改动范围；
  - --stage smoke：单窗试跑（默认最新 2026-27 窗），验证耗时、内存与协议一致性；
  - --stage full：6 进程多核并行跑满 36 窗 RawOOFStore（支持任务级断点续跑），
    按 14 列规范同分母对比旧版 V32_clean_base vs 新版 V32_p04_clean 的 S0 / S2 / 独立角球 / 合并 / VIP。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.configs import V31_LIVE_CLEAN
from model.core import v2_engine
from model.core.feature_sets import get_feature_set
from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.resource_scheduler import resolve_global_budget, set_process_priority_windows
from model.experiments import run_v31_b0_eval as b0_eval
from model.experiments import run_v31_wave4_pk as wave4
from model.experiments import run_v32_l3_pk as v32
from model.features.v31_ablation_features import KEY
from model.features.v32_new_features import build_s_tier_features
from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT

DATASET = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
EARLY_RAW = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_OOF = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_MODEL = "B0_early"

OLD_LIVE_RAW = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
OLD_LIVE_OOF = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/oof.parquet"
OLD_LIVE_MODEL = "V32_clean_base_live"

F2_SIDECAR = PROJECT_ROOT / "research/experiments/EXP-V33-FAST-LAB/v33_micro_sidecar_live.parquet"
F2_COL = "foul_supply_demand_edge"

OUT_DIR = PROJECT_ROOT / "research/experiments/EXP-V32-P04-CLEAN-VERIFY"
NEW_S_TIER_PARQUET = OUT_DIR / "p04_clean_s_tier_live.parquet"
FEATURE_DIFF_JSON = OUT_DIR / "p04_feature_diff.json"

SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
DROP = ("tgt_margin_mean", "tgt_vs_hist_gap")
F09_F14 = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
EQUAL_6FAM = {name: 1.0 for name in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
CORNER_MARKETS = {"corner_line", "away_corner_ft", "away_corner_h1"}
RECIPE_NAME = "V32_p04_clean"
RAW_MODEL_NAME = f"{RECIPE_NAME}_live"

_CTX: dict = v32._CTX


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _resolve_features(available: set[str]) -> tuple[list[str], dict[str, list[str]]]:
    core, dom = get_feature_set(V31_LIVE_CLEAN.feature_set)

    def clean(cols: list[str]) -> list[str]:
        return list(dict.fromkeys([*(c for c in cols if c not in DROP and c in available),
                                   *(c for c in F09_F14 if c in available)]))

    return clean(core), {name: clean(cols) for name, cols in dom.items()}


def _protocol_sha() -> str:
    return hashlib.sha256(f"v32_p04_clean|live|{RECIPE_NAME}|equal_6fam|0.991|z30".encode()).hexdigest()[:16]


def run_stage_features() -> dict:
    """用修复 P0-4 后的 build_s_tier_features 重算 3 列 S 级特征并量化旧/新差异。"""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[P0-4 特征 1/3] 读取训练底表决策时点与旧 3 列快照...", flush=True)
    meta_cols = [*KEY, "kickoff_utc", "live_cutoff_utc", "decision_as_of_utc", "season", *F09_F14]
    avail = set(pq.read_schema(DATASET).names)
    old_df = pd.read_parquet(DATASET, columns=[c for c in meta_cols if c in avail], use_threads=False)
    old_df["match_id"] = pd.to_numeric(old_df["match_id"], errors="raise").astype(np.int64)

    ko = pd.to_datetime(old_df["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    if "live_cutoff_utc" in old_df.columns:
        dec = pd.to_datetime(old_df["live_cutoff_utc"], format="mixed", utc=True, errors="coerce")
    elif "decision_as_of_utc" in old_df.columns:
        dec = pd.to_datetime(old_df["decision_as_of_utc"], format="mixed", utc=True, errors="coerce")
    else:
        dec = ko - pd.Timedelta(minutes=20)
    old_df["_eff_dec"] = dec.fillna(ko - pd.Timedelta(minutes=20))

    # 逐场决策时点字典（严格 T-20）
    match_dec = old_df.groupby("match_id", sort=False)["_eff_dec"].min().to_dict()
    print(f"[P0-4 特征 2/3] 调用新版 build_s_tier_features(event_edge_only=True)，覆盖 {len(match_dec)} 场 / {len(old_df):,} 行...", flush=True)
    build_s_tier_features(
        DATASET,
        out_path=NEW_S_TIER_PARQUET,
        include_live_xi=False,
        as_of_utc=match_dec,
        event_edge_only=True,
    )

    print("[P0-4 特征 3/3] 逐行对比旧 3 列 vs 修复 P0-4 后新 3 列差异...", flush=True)
    new_df = pd.read_parquet(NEW_S_TIER_PARQUET, columns=[*KEY, *F09_F14], use_threads=False)
    new_df["match_id"] = pd.to_numeric(new_df["match_id"], errors="raise").astype(np.int64)
    merged = old_df[[*KEY, "season", *F09_F14]].merge(
        new_df, on=list(KEY), how="inner", suffixes=("_old", "_new"), validate="one_to_one"
    )
    assert len(merged) == len(old_df), f"行数不一致：old={len(old_df)} vs merged={len(merged)}"

    diff_stats: dict[str, dict] = {}
    any_changed_mask = np.zeros(len(merged), dtype=bool)
    for col in F09_F14:
        a = pd.to_numeric(merged[f"{col}_old"], errors="coerce").fillna(0.0).to_numpy(float)
        b = pd.to_numeric(merged[f"{col}_new"], errors="coerce").fillna(0.0).to_numpy(float)
        abs_diff = np.abs(b - a)
        changed = abs_diff > 1e-9
        any_changed_mask |= changed
        changed_matches = int(merged.loc[changed, "match_id"].nunique())
        diff_stats[col] = {
            "changed_rows": int(changed.sum()),
            "changed_rows_pct": round(float(changed.mean() * 100.0), 4),
            "changed_matches": changed_matches,
            "total_matches": int(merged["match_id"].nunique()),
            "changed_matches_pct": round(changed_matches / max(1, int(merged["match_id"].nunique())) * 100.0, 3),
            "max_abs_diff": round(float(abs_diff.max()), 6) if len(abs_diff) else 0.0,
            "mean_abs_diff_on_changed": round(float(abs_diff[changed].mean()), 6) if changed.any() else 0.0,
            "p95_abs_diff_on_changed": round(float(np.quantile(abs_diff[changed], 0.95)), 6) if changed.any() else 0.0,
            "corr_old_new": round(float(np.corrcoef(a, b)[0, 1]), 6) if np.std(a) > 0 and np.std(b) > 0 else 1.0,
        }

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_rows": int(len(merged)),
        "total_matches": int(merged["match_id"].nunique()),
        "any_col_changed_rows": int(any_changed_mask.sum()),
        "any_col_changed_rows_pct": round(float(any_changed_mask.mean() * 100.0), 4),
        "any_col_changed_matches": int(merged.loc[any_changed_mask, "match_id"].nunique()),
        "columns": diff_stats,
    }
    FEATURE_DIFF_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(f"[P0-4 特征完成] 耗时 {summary['elapsed_sec']:.1f}s | 任意列变动: "
          f"{summary['any_col_changed_rows']:,}/{summary['total_rows']:,} 行 ({summary['any_col_changed_rows_pct']:.3f}%), "
          f"{summary['any_col_changed_matches']}/{summary['total_matches']} 场", flush=True)
    for col, st in diff_stats.items():
        print(f"  - {col}: 变动 {st['changed_rows']:,} 行 ({st['changed_rows_pct']:.3f}%) / "
              f"{st['changed_matches']} 场, max_diff={st['max_abs_diff']}, corr={st['corr_old_new']}", flush=True)
    return summary


def _init_worker(dataset: str, new_s_tier: str, raw_dir: str) -> None:
    """顶层 Windows initializer：强制剔除主表旧 3 列并合入修复 P0-4 后的新 3 列。"""
    set_process_priority_windows(True)
    ds_schema = set(pq.read_schema(dataset).names)
    new_schema = set(pq.read_schema(new_s_tier).names)
    available = ds_schema | new_schema
    features = _resolve_features(available)
    need = set(features[0]).union(*features[1].values())
    # 关键防错：主表里的旧 F09_F14 必须剔除，强制从 new_s_tier 合入！
    base_cols = (need - set(F09_F14)) & ds_schema
    meta_cols = {"match_id", "pair_id", "season", "kickoff_utc", "rel_round", "mcat", "kind", "market",
                 "is_half", "is_star", "hk_odds", "unit", "y_win", "y_unb", "y_push", "pool_tag",
                 "price_origin", "target_team", "opening_covered", "live_cutoff_utc", "available_at",
                 "actual_end_at", "label_available_at", *KEY, "decision_as_of_utc", "snapshot_id"}
    read_base = sorted((base_cols | (meta_cols & ds_schema)) - set(F09_F14))
    frame = pd.read_parquet(dataset, columns=read_base, use_threads=False)
    frame["track"] = "live"
    if "target_team" not in frame:
        market = frame["market_key"].fillna("").astype(str)
        frame["target_team"] = np.select([market.str.startswith("home_"), market.str.startswith("away_")],
                                          ["home", "away"], default="")
    if "opening_covered" in frame:
        frame = frame.loc[frame["opening_covered"].eq(True)].copy()
    frame = filter_pool(frame, "all_20")
    frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype(np.int64)
    frame["season"] = frame["season"].astype(str)

    # 强制合入全新 P0-4 零泄露 3 列
    new_s = pd.read_parquet(new_s_tier, columns=[*KEY, *F09_F14], use_threads=False)
    new_s["match_id"] = pd.to_numeric(new_s["match_id"], errors="raise").astype(np.int64)
    frame = frame.merge(new_s, on=list(KEY), how="left", sort=False, validate="one_to_one")
    for col in F09_F14:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)

    kickoff = pd.to_datetime(frame["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    decision = pd.to_datetime(frame.get("live_cutoff_utc", pd.Series(index=frame.index, dtype=object)),
                              format="mixed", utc=True, errors="coerce")
    frame["decision_as_of_utc"] = decision.fillna(kickoff - pd.Timedelta(minutes=20))
    frame["window_month"] = kickoff.dt.strftime("%Y-%m")
    mature = kickoff + pd.Timedelta(minutes=150)
    for col in ("available_at", "actual_end_at", "label_available_at"):
        if col in frame:
            stamp = pd.to_datetime(frame[col], format="mixed", utc=True, errors="coerce")
            mature = mature.where(stamp.isna() | mature.ge(stamp), stamp)
    frame["label_available_at"] = mature
    meta_out = sorted({*(meta_cols & set(frame.columns)), "window_month", "label_available_at"})
    spec = replace(V31_LIVE_CLEAN, name=RECIPE_NAME, family_weights=EQUAL_6FAM, decay=0.991, zpen_gamma=0.30)
    _CTX.clear()
    _CTX.update(
        frame=frame, spec=spec, features=features, meta=meta_out, track="live",
        recipe_name=RECIPE_NAME, raw_model_name=RAW_MODEL_NAME, raw_oof_dir=raw_dir,
        tree_backend="native", decision=frame["decision_as_of_utc"], mature=mature,
        labelled=frame[["unit", "y_win", "y_unb", "y_push", "rel_round"]].notna().all(axis=1),
        data_snapshot_sha=hashlib.sha256(f"{Path(new_s_tier).name}|{len(frame)}".encode()).hexdigest()[:16],
        protocol_sha=_protocol_sha(),
        budget=resolve_global_budget("eco", cpu_budget=1, outer_workers=1, inner_threads=1),
        cat_decay=None, engine_cache={"tree_data": {}, "scalers": {}, "fit_cache": {}},
    )


def _run_one_window(season: str, month: str, checkpoint_dir: str) -> tuple[str, int, float]:
    started = time.perf_counter()
    ctx = _CTX
    raw_dir = Path(ctx["raw_oof_dir"])
    raw_meta = RawOOFStore(raw_dir)._window_dir(ctx["raw_model_name"], f"{season}_{month}") / "metadata.json"
    checkpoint = Path(checkpoint_dir) / f"{season}_{month}.parquet"
    if raw_meta.is_file():
        meta = json.loads(raw_meta.read_text(encoding="utf-8"))
        if meta.get("protocol_sha") != ctx["protocol_sha"] or meta.get("data_snapshot_sha") != ctx["data_snapshot_sha"]:
            checkpoint.unlink(missing_ok=True)
    ctx["engine_cache"].clear()
    ctx["engine_cache"].update(tree_data={}, scalers={}, fit_cache={})
    original = v2_engine.fit_v2_spec_bundle

    def cached_fit(*args, **kwargs):
        kwargs.setdefault("ctx_cache", ctx["engine_cache"])
        kwargs.setdefault("matrix_cache", False)
        return original(*args, **kwargs)

    with patch.object(v2_engine, "fit_v2_spec_bundle", cached_fit):
        frame = v32._run_month_window(season, month, checkpoint_dir)
    n_rows = len(frame)
    del frame
    return f"{season}_{month}", n_rows, time.perf_counter() - started


def _eval_and_report(new_oof_path: Path, new_raw_dir: Path) -> None:
    """用 14 列规范同分母对比旧版 V32_clean_base vs 新版 V32_p04_clean。"""
    prob_path = PROJECT_ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
    spec = importlib.util.spec_from_file_location("v33_prob_lab", prob_path)
    assert spec is not None and spec.loader is not None
    prob_lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prob_lab)

    print("[P0-4 评估 1/3] 加载早盘 B0_early 与新/旧两版临场 36 窗 RawOOFStore...", flush=True)
    early_all = prob_lab._load_track_with_raw_odd(EARLY_RAW, EARLY_MODEL, EARLY_OOF, EARLY_DS, "early")
    old_all = prob_lab._load_track_with_raw_odd(OLD_LIVE_RAW, OLD_LIVE_MODEL, OLD_LIVE_OOF, DATASET, "live")
    new_all = prob_lab._load_track_with_raw_odd(new_raw_dir, RAW_MODEL_NAME, new_oof_path, DATASET, "live")

    early18 = b0_eval._pool_rows(early_all, "excl_corner_hcap")
    old18 = b0_eval._pool_rows(old_all, "excl_corner_hcap")
    new18 = b0_eval._pool_rows(new_all, "excl_corner_hcap")

    # 逐行 score 相关性检查
    cmp = old18[[*KEY, "score"]].merge(new18[[*KEY, "score"]], on=list(KEY), suffixes=("_old", "_new"), validate="one_to_one")
    score_diff = np.abs(cmp["score_new"].to_numpy(float) - cmp["score_old"].to_numpy(float))
    score_corr = float(np.corrcoef(cmp["score_old"], cmp["score_new"])[0, 1])

    # 挂载 F2 跑严格因果 H0+F2 概率头
    print("[P0-4 评估 2/3] 分别在旧/新版上运行严格因果 H0+F2 概率头并组装 14 列对拍表...", flush=True)
    sc = pd.read_parquet(F2_SIDECAR, columns=[*KEY, F2_COL], use_threads=False)
    sc["match_id"] = pd.to_numeric(sc["match_id"], errors="raise").astype(np.int64)
    sc = sc.drop_duplicates(list(KEY))

    def _attach_prob(df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(sc, on=list(KEY), how="left", validate="one_to_one")
        out[F2_COL] = pd.to_numeric(out[F2_COL], errors="coerce").fillna(0.0)
        return prob_lab.run_monthly_prob_head(out, extra_cols=(F2_COL,))

    old_p = _attach_prob(old18)
    new_p = _attach_prob(new18)

    dev_live = new18.loc[new18["season"].isin(prob_lab.DEV_SEASONS)]
    sd = pd.to_datetime(wave4._sale_day(dev_live))
    iso = sd.dt.isocalendar()
    dev_weeks = max(1, len(set(zip(dev_live["season"].astype(str), iso.year.astype(int), iso.week.astype(int)))))

    e0 = b0_eval._choose(early18, 1.80, min_hk=0.76)
    e0 = e0.loc[e0["round_no"].ge(5)].copy()

    def _ckey(df: pd.DataFrame) -> pd.Series:
        return (df["match_id"].astype(str) + "|" + df["market_key"].astype(str) + "|"
                + df["side_tag"].astype(str) + "|" + df["line"].astype(float).round(3).astype(str))

    def _build_tracks(lp: pd.DataFrame, tag: str) -> list[dict]:
        s0 = b0_eval._choose(lp, 1.80, min_hk=0.76)
        s0 = s0.loc[s0["round_no"].ge(5)].copy()
        s2 = s0.merge(e0[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}), on="match_id", how="inner")
        s2 = s2.loc[s2["mcat"].astype(str).eq(s2["e_mcat"].astype(str))].copy()
        s2_star = s2["cold_start"].astype(bool) | (s2["p_unb"].ge(0.66) & s2["ev"].ge(0.0))
        s2_vip = s2.assign(stake=np.where(s2_star, 1.5, 1.0))

        cn_pool = lp.loc[lp["market_key"].astype(str).isin(CORNER_MARKETS)].copy()
        cn = b0_eval._choose(cn_pool, 1.50, min_hk=0.76)
        cn = cn.loc[cn["round_no"].ge(5)].copy()

        comb = pd.concat([s2, cn], ignore_index=True, sort=False)
        comb["_ck"] = _ckey(comb)
        comb = comb.drop_duplicates("_ck", keep="first").drop(columns="_ck")

        out = []
        for nm, df in (
            (f"{tag} · 纯临场 S0", s0.assign(stake=1.0)),
            (f"{tag} · 主推 S2（均注1.0u）", s2.assign(stake=1.0)),
            (f"{tag} · 主推 S2+VIP（1.5u/1.0u）", s2_vip),
            (f"{tag} · 独立角球3池（纯临场≥1.50）", cn.assign(stake=1.0)),
            (f"{tag} · 合并看板 S2+角球（1.0u）", comb.assign(stake=1.0)),
        ):
            r = prob_lab._eval_14col(df, dev_weeks, nm)
            r["table_row"] = nm
            out.append(r)
        return out

    rows = [*_build_tracks(old_p, "旧版V32_clean"), *_build_tracks(new_p, "新版V32_p04_clean")]
    # 重新按赛道两两成对排列，方便肉眼直视差异
    paired_rows = []
    for i in range(5):
        paired_rows.append(rows[i])
        paired_rows.append(rows[i + 5])

    print("[P0-4 评估 3/3] 写入 14 列最终对拍报告...", flush=True)
    feat_diff = json.loads(FEATURE_DIFF_JSON.read_text(encoding="utf-8-sig")) if FEATURE_DIFF_JSON.is_file() else {}
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "p04_clean_eval_14col.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 菜 B：P0-4 零泄露修复后 V3.2 临场 36 窗最终对拍报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 模型全量 OOF 行级分数相关系数：`r = {score_corr:.6f}`；最大分差 `{float(score_diff.max()):.5f}`；平均绝对分差 `{float(score_diff.mean()):.5f}`（共 `{len(cmp):,}` 行同分母对拍）。",
    ]
    if feat_diff:
        lines += [
            f"- 特征层面实测变动：3 列 S 级特征在 `{feat_diff['total_rows']:,}` 行 / `{feat_diff['total_matches']}` 场中，"
            f"任意列发生变动共 `{feat_diff['any_col_changed_rows']:,}` 行（`{feat_diff['any_col_changed_rows_pct']:.3f}%`）、"
            f"`{feat_diff['any_col_changed_matches']}` 场。",
        ]
    lines += [
        "",
        "## 旧版 `V32_clean_base` vs 零泄露新版 `V32_p04_clean` 14 列同分母对拍",
        "",
        *prob_lab._format_table(paired_rows),
        "",
        "## 特征变动明细（旧 3 列 vs 修复 P0-4 新 3 列）",
        "",
        "| 特征列 | 变动行数 | 变动行占比 | 变动场数 | 变动场占比 | 最大绝对差 | 变动行均值差 | 旧/新相关系数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for col, st in (feat_diff.get("columns") or {}).items():
        lines.append(
            f"| `{col}` | {st['changed_rows']:,} | {st['changed_rows_pct']:.4f}% | "
            f"{st['changed_matches']} | {st['changed_matches_pct']:.3f}% | "
            f"{st['max_abs_diff']:.6f} | {st['mean_abs_diff_on_changed']:.6f} | {st['corr_old_new']:.6f} |"
        )

    rep_path = OUT_DIR / "p04_clean_verify_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT_DONE -> {rep_path}", flush=True)


def run_train_stage(*, smoke: bool, workers: int) -> None:
    set_process_priority_windows(True)
    if not NEW_S_TIER_PARQUET.is_file():
        raise FileNotFoundError(f"请先运行 --stage features 生成 {NEW_S_TIER_PARQUET}")

    windows = v32._discover_windows(DATASET, "live", SEASONS)
    if smoke:
        windows = [windows[-1]]
        workers = 1
    out_run = OUT_DIR / RECIPE_NAME
    ckpt_dir = out_run / "checkpoints"
    raw_dir = out_run / "raw_oof"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    total = len(windows)
    print(f"[P0-4 训练] stage={'smoke' if smoke else 'full'} 窗口数={total} workers={workers}", flush=True)

    done = 0
    if workers <= 1 or total <= 1:
        _init_worker(str(DATASET), str(NEW_S_TIER_PARQUET), str(raw_dir))
        try:
            for s, m in windows:
                wid, nrows, dt = _run_one_window(s, m, str(ckpt_dir))
                done += 1
                eta = (time.perf_counter() - t0) / done * (total - done)
                print(f"[{done}/{total}] {wid} 完成 ({nrows:,} 行, 本步 {dt:.1f}s, ETA {eta:.0f}s)", flush=True)
        finally:
            _CTX.clear()
    else:
        max_w = max(1, min(6, workers, total))
        with ProcessPoolExecutor(
            max_workers=max_w,
            initializer=_init_worker,
            initargs=(str(DATASET), str(NEW_S_TIER_PARQUET), str(raw_dir)),
        ) as pool:
            # 倒序提交，让大窗口先启动平衡长尾
            futs = [pool.submit(_run_one_window, s, m, str(ckpt_dir)) for s, m in reversed(windows)]
            for fut in as_completed(futs):
                wid, nrows, dt = fut.result()
                done += 1
                elapsed = time.perf_counter() - t0
                eta = elapsed / done * (total - done)
                print(f"[{done}/{total}] {wid} 完成 ({nrows:,} 行, 本步 {dt:.1f}s, 累计 {elapsed:.0f}s, ETA {eta:.0f}s)", flush=True)

    if not smoke:
        parts = [pd.read_parquet(ckpt_dir / f"{s}_{m}.parquet", use_threads=False) for s, m in windows]
        oof = pd.concat(parts, ignore_index=True)
        oof_path = out_run / "oof.parquet"
        _atomic_parquet(oof_path, oof)
        print(f"[P0-4 训练完成] 合并 36 窗 OOF={len(oof):,} 行 -> {oof_path} (总耗时 {time.perf_counter() - t0:.1f}s)", flush=True)
        _eval_and_report(oof_path, raw_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("features", "smoke", "full", "eval"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "features":
        run_stage_features()
    elif args.stage == "smoke":
        run_train_stage(smoke=True, workers=1)
    elif args.stage == "full":
        run_train_stage(smoke=False, workers=args.workers)
    elif args.stage == "eval":
        _eval_and_report(OUT_DIR / RECIPE_NAME / "oof.parquet", OUT_DIR / RECIPE_NAME / "raw_oof")


if __name__ == "__main__":
    main()
