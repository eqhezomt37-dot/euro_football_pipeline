"""菜 C：专家清单最后两项重训节奏闭环消融（V3.2 干净版 decay=0.991 临场底座）。

严格同分母对比三种重训节奏（覆盖 2023-24 ~ 2026-27 全量评估期，Dev 与 2026-27 分列）：
  1. monthly（现役自然月基准）：直接复用现役干净版 V32_clean_base 36 窗 OOF；
  2. early_season_14d（赛季初前 2 月 14 天加速）：每年 8/9 月在 15 号 00:00 UTC 补训覆盖下半月，10-6 月沿用月训；
  3. match_count_192（有效比赛数触发）：按开球顺序每累计 192 场切块重训（密集赛程加密、间歇期拉长），
     每块严格以该块首场 decision_as_of_utc 为截止线，仅用 mature_at <= cutoff 的已完赛历史训练。

用法：
  python -B -u run_retrain_cadence_final.py --stage smoke
  python -B -u run_retrain_cadence_final.py --stage full --workers 6
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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
from model.core.resource_scheduler import resolve_global_budget, set_process_priority_windows
from model.experiments import run_v31_b0_eval as b0_eval
from model.experiments import run_v31_wave4_pk as wave4
from model.experiments.run_v30_live_ab import _needed_groups
from model.features.v31_ablation_features import KEY
from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT

DATASET = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
EARLY_RAW = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_OOF = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_MODEL = "B0_early"

BASE_RAW = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
BASE_OOF = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/oof.parquet"
BASE_MODEL = "V32_clean_base_live"

OUT_DIR = PROJECT_ROOT / "research/experiments/EXP-V33-RETRAIN-CADENCE-FINAL"
SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
EARLY_MONTHS = {"08", "09"}
MATCH_STEP = 192
DROP = ("tgt_margin_mean", "tgt_vs_hist_gap")
F09_F14 = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")
EQUAL_6FAM = {name: 1.0 for name in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
CORNER_MARKETS = {"corner_line", "away_corner_ft", "away_corner_h1"}

_CTX: dict = {}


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


def _build_tasks(dataset: Path) -> tuple[list[dict], list[dict]]:
    """构造两路待训练块：赛季初 8/9 月下半月补训块 + 每 192 场有效比赛触发块。"""
    meta = pd.read_parquet(
        dataset,
        columns=["match_id", "season", "kickoff_utc", "live_cutoff_utc", "opening_covered",
                 "mcat", "kind", "is_star", "is_half", "pool_tag", "price_origin"],
        use_threads=False,
    )
    if "opening_covered" in meta.columns:
        meta = meta.loc[meta["opening_covered"].eq(True)].copy()
    meta = filter_pool(meta, "all_20")
    meta["match_id"] = pd.to_numeric(meta["match_id"], errors="raise").astype(np.int64)
    meta["season"] = meta["season"].astype(str)
    meta = meta.loc[meta["season"].isin(SEASONS)].copy()

    ko = pd.to_datetime(meta["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    dec = pd.to_datetime(meta["live_cutoff_utc"], format="mixed", utc=True, errors="coerce").fillna(ko - pd.Timedelta(minutes=20))
    meta["ko_ts"] = ko
    meta["dec_ts"] = dec
    meta["ym"] = ko.dt.strftime("%Y-%m")
    meta["mm"] = ko.dt.strftime("%m")
    meta["day"] = ko.dt.day

    # 1. 赛季初 8/9 月下半月（day >= 15）补训块
    early_tasks: list[dict] = []
    sub_e = meta.loc[meta["mm"].isin(EARLY_MONTHS) & meta["day"].ge(15)]
    for (ssn, ym), g in sub_e.groupby(["season", "ym"], sort=True):
        mids = sorted(g["match_id"].unique().tolist())
        mid_ts = pd.Timestamp(f"{ym}-15T00:00:00Z")
        cutoff = min(mid_ts, g["dec_ts"].min())
        early_tasks.append({
            "kind": "early14d",
            "task_id": f"early14d_{ssn}_{ym}_d15",
            "season": ssn,
            "cutoff_iso": cutoff.isoformat(),
            "match_ids": mids,
        })

    # 2. 有效比赛数每 192 场触发块（按开球时间严格升序分块，每季重置以便与赛季初节奏对齐，且防止跨休赛期拉扯）
    mc_tasks: list[dict] = []
    matches = (
        meta.groupby(["season", "match_id"], as_index=False)
        .agg(ko_ts=("ko_ts", "min"), dec_ts=("dec_ts", "min"))
        .sort_values(["season", "ko_ts", "match_id"], kind="stable")
        .reset_index(drop=True)
    )
    for ssn, sg in matches.groupby("season", sort=True):
        sg = sg.reset_index(drop=True)
        n = len(sg)
        idx = 0
        blk = 0
        while idx < n:
            end = min(idx + MATCH_STEP, n)
            # 若最后尾块不足 40 场，并入前一块，避免极端微小块造成无谓重训
            if 0 < (n - end) < 40:
                end = n
            chunk = sg.iloc[idx:end]
            mids = chunk["match_id"].astype(np.int64).tolist()
            cutoff = chunk["dec_ts"].min()
            mc_tasks.append({
                "kind": "mc192",
                "task_id": f"mc192_{ssn}_b{blk:02d}",
                "season": ssn,
                "cutoff_iso": cutoff.isoformat(),
                "match_ids": mids,
            })
            idx = end
            blk += 1

    return early_tasks, mc_tasks


def _init_worker(dataset: str) -> None:
    set_process_priority_windows(True)
    ds_schema = set(pq.read_schema(dataset).names)
    features = _resolve_features(ds_schema)
    need = set(features[0]).union(*features[1].values())
    meta_cols = {
        *KEY, "pair_id", "season", "kickoff_utc", "rel_round", "mcat", "kind", "market",
        "is_half", "is_star", "hk_odds", "unit", "y_win", "y_unb", "y_push", "pool_tag",
        "price_origin", "target_team", "opening_covered", "live_cutoff_utc", "available_at",
        "actual_end_at", "label_available_at",
    }
    read_cols = sorted((need | meta_cols) & ds_schema)
    frame = pd.read_parquet(dataset, columns=read_cols, use_threads=False)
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

    ko = pd.to_datetime(frame["kickoff_utc"], format="mixed", utc=True, errors="coerce")
    dec = pd.to_datetime(frame.get("live_cutoff_utc", pd.Series(index=frame.index, dtype=object)),
                         format="mixed", utc=True, errors="coerce").fillna(ko - pd.Timedelta(minutes=20))
    frame["decision_as_of_utc"] = dec
    mature = ko + pd.Timedelta(minutes=150)
    for col in ("available_at", "actual_end_at", "label_available_at"):
        if col in frame:
            st = pd.to_datetime(frame[col], format="mixed", utc=True, errors="coerce")
            mature = mature.where(st.isna() | mature.ge(st), st)
    frame["mature_at"] = mature

    spec = replace(V31_LIVE_CLEAN, name="V32_cadence", family_weights=EQUAL_6FAM, decay=0.991, zpen_gamma=0.30)
    _CTX.clear()
    _CTX.update(
        frame=frame, spec=spec, features=features,
        labelled=frame[["unit", "y_win", "y_unb", "y_push", "rel_round"]].notna().all(axis=1),
        budget=resolve_global_budget("eco", cpu_budget=1, outer_workers=1, inner_threads=1),
    )


def _run_block(task: dict, ckpt_dir: str) -> tuple[str, int, int, float]:
    """训练单个切点块并输出带断点续跑的 score parquet。"""
    t0 = time.perf_counter()
    tid = task["task_id"]
    ckpt_path = Path(ckpt_dir) / f"{tid}.parquet"
    if ckpt_path.is_file():
        df_old = pd.read_parquet(ckpt_path, columns=["match_id"], use_threads=False)
        return tid, len(df_old), int(df_old["match_id"].nunique()), 0.0

    ctx = _CTX
    frame = ctx["frame"]
    mids = set(int(x) for x in task["match_ids"])
    valid = frame.loc[frame["match_id"].isin(mids)].reset_index(drop=True)
    if valid.empty:
        return tid, 0, 0, time.perf_counter() - t0

    cutoff = pd.Timestamp(task["cutoff_iso"])
    train_mask = frame["mature_at"].le(cutoff) & ctx["labelled"]
    train = frame.loc[train_mask].reset_index(drop=True)
    spec = ctx["spec"]
    core_cols, dom_cols = ctx["features"]

    # 使用与现役 V3.2 完全一致的 native 后端与单窗内特征缓存
    engine_cache = {"tree_data": {}, "scalers": {}, "fit_cache": {}}
    orig_get_fs = v2_engine.get_feature_set
    with patch.object(v2_engine, "get_feature_set", lambda _name: (core_cols, dom_cols)):
        bundle = v2_engine.fit_v2_spec_bundle(
            train, spec=spec, fit_ref_scales=True, ref_round=float(valid["rel_round"].min()),
            budget=ctx["budget"], disk_cache=None, tree_backend="native",
            native_bin_cache=True, include_fallback=False,
            needed_groups=_needed_groups(valid, spec.views),
            ctx_cache=engine_cache, matrix_cache=False,
        )
        score = v2_engine.predict_v2_spec_bundle(bundle, valid, return_bundle=False)

    out = valid.loc[:, list(KEY)].copy()
    out["score"] = np.asarray(score, dtype=np.float64)
    out["task_id"] = tid
    out["cutoff_utc"] = task["cutoff_iso"]
    out["train_matches"] = int(train["match_id"].nunique())
    _atomic_parquet(ckpt_path, out)
    return tid, len(out), int(out["match_id"].nunique()), time.perf_counter() - t0


def _evaluate_all(early_tasks: list[dict], mc_tasks: list[dict], ckpt_dir: Path) -> None:
    prob_path = PROJECT_ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
    sp = importlib.util.spec_from_file_location("v33_prob_lab", prob_path)
    assert sp is not None and sp.loader is not None
    prob_lab = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(prob_lab)

    print("[菜C评估 1/3] 加载现役早盘 B0_early 与自然月基准 V32_clean_base...", flush=True)
    early_all = prob_lab._load_track_with_raw_odd(EARLY_RAW, EARLY_MODEL, EARLY_OOF, EARLY_DS, "early")
    base_all = prob_lab._load_track_with_raw_odd(BASE_RAW, BASE_MODEL, BASE_OOF, DATASET, "live")
    early18 = b0_eval._pool_rows(early_all, "excl_corner_hcap")
    base18 = b0_eval._pool_rows(base_all, "excl_corner_hcap")

    # 1. 组装 early_season_14d 分数（仅替换 8/9 月下半月行）
    e_parts = [pd.read_parquet(ckpt_dir / f"{t['task_id']}.parquet", columns=[*KEY, "score"], use_threads=False)
               for t in early_tasks if (ckpt_dir / f"{t['task_id']}.parquet").is_file()]
    e_df = pd.concat(e_parts, ignore_index=True).drop_duplicates(list(KEY))
    e_df["match_id"] = pd.to_numeric(e_df["match_id"], errors="raise").astype(np.int64)
    cand_e14 = base18.merge(e_df.rename(columns={"score": "_s_e14"}), on=list(KEY), how="left", validate="one_to_one")
    cand_e14["score"] = np.where(cand_e14["_s_e14"].notna(), cand_e14["_s_e14"], cand_e14["score"])
    cand_e14 = cand_e14.drop(columns="_s_e14")

    # 2. 组装 match_count_192 分数（全量替换）
    m_parts = [pd.read_parquet(ckpt_dir / f"{t['task_id']}.parquet", columns=[*KEY, "score"], use_threads=False)
               for t in mc_tasks if (ckpt_dir / f"{t['task_id']}.parquet").is_file()]
    m_df = pd.concat(m_parts, ignore_index=True).drop_duplicates(list(KEY))
    m_df["match_id"] = pd.to_numeric(m_df["match_id"], errors="raise").astype(np.int64)
    cand_mc = base18.merge(m_df.rename(columns={"score": "_s_mc"}), on=list(KEY), how="inner", validate="one_to_one")
    cand_mc["score"] = cand_mc["_s_mc"].to_numpy(float)
    cand_mc = cand_mc.drop(columns="_s_mc")

    # 同分母核验
    assert len(cand_mc) == len(base18), f"同分母校验失败：mc={len(cand_mc)} vs base={len(base18)}"

    print("[菜C评估 2/3] 计算 14 列标准成绩（纯临场 S0 / 主推 S2 / 独立角球 / 合并看板）与 Spearman 排序力...", flush=True)
    dev_live = base18.loc[base18["season"].isin(prob_lab.DEV_SEASONS)]
    sd = pd.to_datetime(wave4._sale_day(dev_live))
    iso = sd.dt.isocalendar()
    dev_weeks = max(1, len(set(zip(dev_live["season"].astype(str), iso.year.astype(int), iso.week.astype(int)))))
    week_keys = sorted(set(zip(dev_live["season"].astype(str), iso.year.astype(int), iso.week.astype(int))))

    e0 = b0_eval._choose(early18, 1.80, min_hk=0.76)
    e0 = e0.loc[e0["round_no"].ge(5)].copy()

    def _ckey(df: pd.DataFrame) -> pd.Series:
        return (df["match_id"].astype(str) + "|" + df["market_key"].astype(str) + "|"
                + df["side_tag"].astype(str) + "|" + df["line"].astype(float).round(3).astype(str))

    def _extract_picks(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        s0 = b0_eval._choose(df, 1.80, min_hk=0.76)
        s0 = s0.loc[s0["round_no"].ge(5)].copy()
        s2 = s0.merge(e0[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}), on="match_id", how="inner")
        s2 = s2.loc[s2["mcat"].astype(str).eq(s2["e_mcat"].astype(str))].copy()
        cn_pool = df.loc[df["market_key"].astype(str).isin(CORNER_MARKETS)].copy()
        cn = b0_eval._choose(cn_pool, 1.50, min_hk=0.76)
        cn = cn.loc[cn["round_no"].ge(5)].copy()
        comb = pd.concat([s2, cn], ignore_index=True, sort=False)
        comb["_ck"] = _ckey(comb)
        comb = comb.drop_duplicates("_ck", keep="first").drop(columns="_ck")
        return {"S0": s0, "S2": s2, "Corner": cn, "Combined": comb}

    picks_map = {
        "monthly": _extract_picks(base18),
        "early14d": _extract_picks(cand_e14),
        "mc192": _extract_picks(cand_mc),
    }

    rows_14 = []
    for track_key, track_cn in (("S2", "主推 S2"), ("S0", "纯临场 S0"), ("Corner", "独立角球3池"), ("Combined", "合并看板 S2+角球")):
        for mode, label in (("monthly", "自然月基准(36窗)"), ("early14d", "赛季初14天加速(8/9月)"), ("mc192", f"每{MATCH_STEP}场触发({len(mc_tasks)}窗)")):
            r = prob_lab._eval_14col(picks_map[mode][track_key].assign(stake=1.0), dev_weeks, f"{track_cn} · {label}")
            r["table_row"] = r["name"]
            rows_14.append(r)

    # 8/9 月赛季初专属切片（看 early14d 到底有没有在赛季初发力）
    ko_base = pd.to_datetime(base18["kickoff_utc"], format="mixed", utc=True)
    aug_sep_mids = set(base18.loc[ko_base.dt.month.isin([8, 9]), "match_id"].unique().tolist())
    early_slice_rows = []
    for mode, label in (("monthly", "自然月基准"), ("early14d", "赛季初14天加速"), ("mc192", f"每{MATCH_STEP}场触发")):
        sub = picks_map[mode]["S2"]
        sub_as = sub.loc[sub["match_id"].isin(aug_sep_mids)].assign(stake=1.0)
        r = prob_lab._eval_14col(sub_as, max(1, dev_weeks // 5), f"8/9月切片 S2 · {label}")
        r["table_row"] = r["name"]
        early_slice_rows.append(r)

    # 全量 Spearman 排序力 + 4 周区块配对 Bootstrap（S2 对比）
    spearman_rows = []
    for mode, label, df in (("monthly", "自然月基准", base18), ("early14d", "赛季初14天加速", cand_e14), ("mc192", f"每{MATCH_STEP}场触发", cand_mc)):
        dev_d = df.loc[df["season"].isin(prob_lab.DEV_SEASONS)]
        ref_d = df.loc[df["season"].eq(prob_lab.REF_SEASON)]
        as_d = dev_d.loc[dev_d["match_id"].isin(aug_sep_mids)]
        spearman_rows.append({
            "mode": label,
            "dev_all_spearman": round(float(dev_d["score"].corr(dev_d["unit"], method="spearman")), 5),
            "dev_aug_sep_spearman": round(float(as_d["score"].corr(as_d["unit"], method="spearman")), 5),
            "ref_2627_spearman": round(float(ref_d["score"].corr(ref_d["unit"], method="spearman")), 5),
        })

    boot_e14 = prob_lab._paired_week_bootstrap(picks_map["monthly"]["S2"], picks_map["early14d"]["S2"], week_keys, reps=2000, seed=42)
    boot_mc = prob_lab._paired_week_bootstrap(picks_map["monthly"]["S2"], picks_map["mc192"]["S2"], week_keys, reps=2000, seed=42)

    print("[菜C评估 3/3] 写入 14 列最终对比报告与明细 CSV...", flush=True)
    pd.DataFrame(rows_14).to_csv(OUT_DIR / "cadence_eval_14col.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(spearman_rows).to_csv(OUT_DIR / "cadence_spearman.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 菜 C：专家清单重训节奏消融终审报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 统一底座：现役干净版 `V3.2` 临场（`decay=0.991`、6 族等权、`zpen_gamma=0.30`、`R5+`、`hk ≥ 0.76`），3 组节奏严格同分母覆盖 2023-24 ~ 2026-27 全部 `{len(base18):,}` 行。",
        f"- 重训块数：自然月 `36` 窗；赛季初 14 天加速新增 `8/9 月下半月` 共 `{len(early_tasks)}` 窗；有效比赛数每 `{MATCH_STEP}` 场触发共 `{len(mc_tasks)}` 窗。",
        "",
        "## 一、核心赛道 14 列终审对比（Dev 113 周 vs 2026-27 单列）",
        "",
        *prob_lab._format_table(rows_14),
        "",
        "## 二、8/9 月赛季初专属切片（检验赛季初 14 天加速是否真实提效）",
        "",
        *prob_lab._format_table(early_slice_rows),
        "",
        "## 三、全量候选合同 Spearman 排序力（无选单偏差）",
        "",
        "| 节奏方案 | Dev 全量 Spearman | Dev 8/9 月切片 Spearman | 2026-27 封存季 Spearman |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for sr in spearman_rows:
        lines.append(f"| {sr['mode']} | {sr['dev_all_spearman']:.5f} | {sr['dev_aug_sep_spearman']:.5f} | {sr['ref_2627_spearman']:.5f} |")
    lines += [
        "",
        "## 四、主推 S2 · 4 周区块配对 Bootstrap（相对自然月基准，2,000 次）",
        "",
        f"- 赛季初 14 天加速 vs 自然月：Δ不败 `{boot_e14['d_unb']}`，Δ实水 PnL `{boot_e14['d_pnl']}`，ΔROI `{boot_e14['d_roi']}`。",
        f"- 每 {MATCH_STEP} 场触发 vs 自然月：Δ不败 `{boot_mc['d_unb']}`，Δ实水 PnL `{boot_mc['d_pnl']}`，ΔROI `{boot_mc['d_roi']}`。",
    ]

    rep = OUT_DIR / "cadence_final_report.md"
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CADENCE_REPORT_DONE -> {rep}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "full", "eval"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    set_process_priority_windows(True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    early_tasks, mc_tasks = _build_tasks(DATASET)
    print(f"[菜C计划] early_season_14d={len(early_tasks)} 块 | match_count_{MATCH_STEP}={len(mc_tasks)} 块", flush=True)

    if args.stage == "eval":
        _evaluate_all(early_tasks, mc_tasks, ckpt_dir)
        return

    all_tasks = early_tasks + mc_tasks
    if args.stage == "smoke":
        # 单窗试跑：挑最后 1 个 192 场块（训练集最大，实测最慢单窗耗时）
        tasks = [mc_tasks[-1]]
        workers = 1
    else:
        tasks = all_tasks
        workers = max(1, min(6, args.workers))

    t0 = time.perf_counter()
    total = len(tasks)
    done = 0
    if workers <= 1 or total <= 1:
        _init_worker(str(DATASET))
        try:
            for tk in tasks:
                tid, nr, nm, dt = _run_block(tk, str(ckpt_dir))
                done += 1
                eta = (time.perf_counter() - t0) / done * (total - done)
                print(f"[{done}/{total}] {tid} 完成 ({nm}场/{nr:,}行, 本步 {dt:.1f}s, ETA {eta:.0f}s)", flush=True)
        finally:
            _CTX.clear()
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(DATASET),)) as pool:
            # 倒序提交让大训练集块先起跑
            futs = [pool.submit(_run_block, tk, str(ckpt_dir)) for tk in reversed(tasks)]
            for fut in as_completed(futs):
                tid, nr, nm, dt = fut.result()
                done += 1
                el = time.perf_counter() - t0
                eta = el / done * (total - done)
                print(f"[{done}/{total}] {tid} 完成 ({nm}场/{nr:,}行, 本步 {dt:.1f}s, 累计 {el:.0f}s, ETA {eta:.0f}s)", flush=True)

    if args.stage == "full":
        _evaluate_all(early_tasks, mc_tasks, ckpt_dir)


if __name__ == "__main__":
    main()
